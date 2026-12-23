//! Output stage: internal-range YUV planes → displayable samples.
//!
//! Ports the tail of `CodingEngine.decompress` for the default colour pipeline:
//! `ColourTransformation.post_processing` (`Image.to_RGB_`, BT.709, then clip) and
//! `ImageIO.write_png` (range conversion, round half to even, clamp). Every step is the same
//! float32 operation the reference performs, in the same order, including the range
//! conversions that are mathematically identities but not numerically.
//!
//! Also here: `Image.to_format_` (coded → source chroma format; the only conversion the
//! reference can need at the decoder is bicubic up-sampling to 4:4:4, `align_corners=True`) and
//! YUV output for sources that were YUV (`colour_transform_idx = 0`).
//!
//! **Not ported:** the user-defined colour transform (`colour_transform_idx = 2`). At upstream
//! b9e573f the path is dead, self-inconsistent code: `pre_processing` *and* `post_processing`
//! both apply only the first row of the *inverse* matrix to all three components (so the
//! encoder codes the same mixture in all three planes), and both crash unpatched on
//! `Image.convert_range_(0, 1)` (the method takes one tuple). Patched, its decode of an
//! identity-matrix stream is three identical planes. There is no trustworthy oracle; such
//! streams are rejected (`scripts/ref_vectors/probe_colour_transform2.py`, PORTING.md).

#[cfg(not(feature = "std"))]
use crate::float_ext::FloatExt;

use alloc::vec::Vec;
use zenpixels::{
    AlphaMode, ChromaSiting, Cicp, ColorOrigin, ColorSpace, ContentLightLevel, HdrMetadata,
    ImageBuf, MasteringDisplay, MatrixCoefficients, PixelBuf, PixelFormat, PlanarBuf, PlaneBuf,
    PlaneFormat, PlaneRole, Primaries, SampleLayout, SampleType, SignalRange, Transfer,
};

use super::reconstruct::Planes;
use crate::error::{Error, Result};
use crate::header::{ColourTransform, PictureHeader, RenderingInfo};
use crate::pixels::{hdr_cicp, rgb16_lsb_layout, sample_packing, sample_vec};
use crate::tensor::Tensor;

// BT.709 (`YuvStd.params_dict['709']`), combined in f64 like the Python source, then narrowed
// to f32 where PyTorch multiplies a float32 tensor by a Python float.
const KR: f64 = 0.2126;
const KG: f64 = 0.7152;
const KB: f64 = 0.0722;
const KBY: f64 = 1.8556;
const KRY: f64 = 1.5748;

/// `RangesOps.convert_range` for ranges starting at zero: `(x / in_max) * out_max`.
#[inline]
fn convert_range(x: f32, in_max: f32, out_max: f32) -> f32 {
    ((x - 0.0) / in_max) * out_max + 0.0
}

/// Float RGB planes in `[0, 255]`, before rounding (what the reference hashes as its "MD5").
#[derive(Clone, Debug)]
pub struct RgbPlanes {
    pub width: usize,
    pub height: usize,
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

const CUBIC_A: f32 = -0.75;

// PyTorch's CPU build contracts these polynomials into fused multiply-adds (checked by probing
// `F.interpolate` with impulses: only the fused evaluation reproduces its weights to the bit).
#[inline]
fn cubic1(x: f32) -> f32 {
    // ((A + 2) x - (A + 3)) x x + 1
    let p = libm::fmaf(CUBIC_A + 2.0, x, -(CUBIC_A + 3.0));
    libm::fmaf(p * x, x, 1.0)
}

#[inline]
fn cubic2(x: f32) -> f32 {
    // ((A x - 5A) x + 8A) x - 4A
    let p = libm::fmaf(CUBIC_A, x, -5.0 * CUBIC_A);
    let p = libm::fmaf(p, x, 8.0 * CUBIC_A);
    libm::fmaf(p, x, -4.0 * CUBIC_A)
}

/// `x0 c0 + x1 c1 + x2 c2 + x3 c3` exactly as PyTorch's compiled kernel evaluates it:
/// `fma(x3, c3, fma(x2, c2, fma(x0, c0, x1 * c1)))`. Found by matching its output bit for bit
/// over all 24 orders, fused and unfused (`scripts/ref_vectors/gen_resize_vectors.py` has the
/// vectors); any other order is off by an ulp or two in a quarter of the samples.
#[inline]
fn dot4(x: [f32; 4], c: [f32; 4]) -> f32 {
    let acc = x[1] * c[1];
    let acc = libm::fmaf(x[0], c[0], acc);
    let acc = libm::fmaf(x[2], c[2], acc);
    libm::fmaf(x[3], c[3], acc)
}

/// Source index, taps and weights of one output coordinate (`align_corners = True`).
fn cubic_taps(dst: usize, in_len: usize, out_len: usize) -> ([usize; 4], [f32; 4]) {
    let scale = if out_len > 1 {
        (in_len - 1) as f32 / (out_len - 1) as f32
    } else {
        0.0
    };
    let real = scale * dst as f32;
    let base = libm::floorf(real);
    let t = real - base;
    let base = base as isize;
    let idx =
        core::array::from_fn(|k| (base - 1 + k as isize).clamp(0, in_len as isize - 1) as usize);
    let u = 1.0 - t;
    (
        idx,
        [cubic2(t + 1.0), cubic1(t), cubic1(u), cubic2(u + 1.0)],
    )
}

/// `F.interpolate(x, size, mode="bicubic", align_corners=True)` as PyTorch's CPU kernel
/// computes it: per output sample, four horizontal 4-tap sums, then one vertical 4-tap sum, each
/// accumulated left to right in single precision; out-of-range taps repeat the border sample.
pub fn resize_bicubic(src: &Tensor<f32>, out_h: usize, out_w: usize) -> Result<Tensor<f32>> {
    resize_bicubic_par(cfg!(feature = "parallel"), src, out_h, out_w)
}

/// [`resize_bicubic`], one task per output row when `parallel` holds.
pub(crate) fn resize_bicubic_par(
    parallel: bool,
    src: &Tensor<f32>,
    out_h: usize,
    out_w: usize,
) -> Result<Tensor<f32>> {
    if src.h == 0 || src.w == 0 {
        return Err(Error::InvalidArgument("resize: empty input"));
    }
    let mut out = Tensor::<f32>::zeros(src.c, out_h, out_w)?;
    let xs: Vec<([usize; 4], [f32; 4])> = (0..out_w).map(|x| cubic_taps(x, src.w, out_w)).collect();
    let ys: Vec<([usize; 4], [f32; 4])> = (0..out_h).map(|y| cubic_taps(y, src.h, out_h)).collect();
    crate::decoder::stats::for_each_chunk(parallel, &mut out.data, out_h * out_w, |c, plane| {
        let src_plane = src.plane(c);
        for (y, dst) in plane.chunks_exact_mut(out_w).enumerate() {
            let (iy, wy) = &ys[y];
            for (d, (ix, wx)) in dst.iter_mut().zip(&xs) {
                // Four horizontal sums (one per source row), then the vertical sum.
                let rows: [f32; 4] = core::array::from_fn(|k| {
                    let row = &src_plane[iy[k] * src.w..][..src.w];
                    dot4([row[ix[0]], row[ix[1]], row[ix[2]], row[ix[3]]], *wx)
                });
                *d = dot4(rows, *wy);
            }
        }
    });
    Ok(out)
}

/// `rec_img.to_format_(source format)`: the chroma planes arrive in the coded subsampling
/// (`c_ver`, `c_hor`) and leave in the source's (`s_ver`, `s_hor`). The encoder guarantees
/// `c >= s`, and the reference only implements the conversions to 4:4:4.
pub fn to_source_format(hdr: &PictureHeader, planes: Planes) -> Result<Planes> {
    to_source_format_par(cfg!(feature = "parallel"), hdr, planes)
}

/// [`to_source_format`], pooled resize + both planes at once when `parallel` holds.
pub(crate) fn to_source_format_par(
    parallel: bool,
    hdr: &PictureHeader,
    planes: Planes,
) -> Result<Planes> {
    let (c, s) = ((hdr.c_ver, hdr.c_hor), (hdr.s_ver, hdr.s_hor));
    if c == s {
        return Ok(planes);
    }
    let (h, w) = (planes.y.h, planes.y.w);
    // `Image.to_format_`: coded → source chroma format. `to_444_` upsamples
    // 420/422 with bicubic (`align_corners=True`, explicit luma size);
    // `to_420_`/`to_422_` downsample 444 with bilinear to
    // `calc_chroma_size_444_to_{420,422}` = `scale_size(0.5, comp_count)` —
    // `(ceil(h/2), ceil(w/2))` and `(h, ceil(w/2))` respectively. 420↔422 is a
    // `NotImplementedError` upstream.
    let (u, v) = match (c, s) {
        ((2, 2) | (1, 2), (1, 1)) => crate::decoder::stats::join2(
            parallel,
            || resize_bicubic_par(parallel, &planes.u, h, w),
            || resize_bicubic_par(parallel, &planes.v, h, w),
        ),
        ((1, 1), (2, 2)) => crate::decoder::stats::join2(
            parallel,
            || crate::nn::resize_bilinear(&planes.u, h.div_ceil(2), w.div_ceil(2)),
            || crate::nn::resize_bilinear(&planes.v, h.div_ceil(2), w.div_ceil(2)),
        ),
        ((1, 1), (1, 2)) => crate::decoder::stats::join2(
            parallel,
            || crate::nn::resize_bilinear(&planes.u, h, w.div_ceil(2)),
            || crate::nn::resize_bilinear(&planes.v, h, w.div_ceil(2)),
        ),
        _ => {
            return Err(Error::Unsupported(
                "chroma format conversion other than 4:2:0 / 4:2:2 to 4:4:4 or 4:4:4 to 4:2:0 / 4:2:2",
            ));
        }
    };
    Ok(Planes {
        u: u?,
        v: v?,
        y: planes.y,
    })
}

/// `colour_processing.post_processing` for `colour_transform_idx = 1` on 4:4:4 planes.
pub fn to_rgb_planes(hdr: &PictureHeader, planes: &Planes) -> Result<RgbPlanes> {
    to_rgb_planes_owned(hdr, planes.clone())
}

/// [`to_rgb_planes`] that converts in place: the three input planes become the output planes,
/// so no second set of full-size planes exists at any point.
pub fn to_rgb_planes_owned(hdr: &PictureHeader, planes: Planes) -> Result<RgbPlanes> {
    to_rgb_planes_owned_par(cfg!(feature = "parallel"), hdr, planes)
}

/// [`to_rgb_planes_owned`], chunked over the planes when `parallel` holds.
pub(crate) fn to_rgb_planes_owned_par(
    parallel: bool,
    hdr: &PictureHeader,
    planes: Planes,
) -> Result<RgbPlanes> {
    if hdr.colour_transform != ColourTransform::Bt709 {
        return Err(Error::Unsupported(
            "colour transforms other than BT.709 YCbCr to RGB",
        ));
    }
    let (h, w) = (planes.y.h, planes.y.w);
    if (planes.u.h, planes.u.w) != (h, w) || (planes.v.h, planes.v.w) != (h, w) {
        return Err(Error::InvalidArgument("4:4:4 planes must have equal sizes"));
    }
    let kry = KRY as f32;
    let kby = KBY as f32;
    let gu = (KB * KBY / KG) as f32;
    let gv = (KR * KRY / KG) as f32;
    // `into_parts` keeps the three plane buffers' charges alive until the `RgbPlanes` is
    // built below (the charges die at the end of the function, after the move).
    let (mut r, _r_charge) = planes.y.into_parts();
    let (mut g, _g_charge) = planes.u.into_parts();
    let (mut b, _b_charge) = planes.v.into_parts();
    convert_pixels(parallel, &mut r, &mut g, &mut b, |(y, u, v)| {
        // to_RGB_: [0, 255] -> [0, 1], convert, back to [0, 255]; then clip_data_.
        let y = convert_range(y, 255.0, 1.0);
        let u = convert_range(u, 255.0, 1.0) - 0.5;
        let v = convert_range(v, 255.0, 1.0) - 0.5;
        let rv = y + kry * v;
        let gvv = y - gu * u - gv * v;
        let bv = y + kby * u;
        (
            convert_range(rv, 1.0, 255.0).clamp(0.0, 255.0),
            convert_range(gvv, 1.0, 255.0).clamp(0.0, 255.0),
            convert_range(bv, 1.0, 255.0).clamp(0.0, 255.0),
        )
    });
    Ok(RgbPlanes {
        width: w,
        height: h,
        r,
        g,
        b,
    })
}

/// `f(r, g, b)` elementwise over three same-length planes; pooled in chunks when `parallel`.
fn convert_pixels(
    parallel: bool,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    f: impl Fn((f32, f32, f32)) -> (f32, f32, f32) + Sync + Send,
) {
    #[cfg(feature = "parallel")]
    if parallel {
        const BLK: usize = 16384;
        use rayon::prelude::*;
        r.par_chunks_mut(BLK)
            .zip(g.par_chunks_mut(BLK))
            .zip(b.par_chunks_mut(BLK))
            .for_each(|((rc, gc), bc)| {
                for ((py, pu), pv) in rc.iter_mut().zip(gc).zip(bc) {
                    (*py, *pu, *pv) = f((*py, *pu, *pv));
                }
            });
        return;
    }
    let _ = parallel;
    for ((py, pu), pv) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
        (*py, *pu, *pv) = f((*py, *pu, *pv));
    }
}

/// One plane: clip to the internal range, scale to `[0, 2^depth - 1]`, round half to even.
pub fn quantize_plane(data: &[f32], bit_depth: u8) -> Vec<u16> {
    quantize_plane_par(cfg!(feature = "parallel"), data, bit_depth)
}

/// [`quantize_plane`], chunked over the input when `parallel` holds.
pub(crate) fn quantize_plane_par(parallel: bool, data: &[f32], bit_depth: u8) -> Vec<u16> {
    let mut out = alloc::vec![0u16; data.len()];
    write_plane(parallel, data, bit_depth, &mut out, core::convert::identity);
    out
}

fn write_plane<T: Send>(
    parallel: bool,
    data: &[f32],
    bit_depth: u8,
    out: &mut [T],
    store: fn(u16) -> T,
) {
    let max = ((1u32 << bit_depth) - 1) as f32;
    let _out_charge = crate::mem::Charge::new(core::mem::size_of_val(out));
    crate::decoder::stats::for_each_chunk(parallel, out, 16384, |i, chunk| {
        let base = i * 16384;
        for (j, d) in chunk.iter_mut().enumerate() {
            let code = libm::rintf(convert_range(data[base + j].clamp(0.0, 255.0), 255.0, max))
                .clamp(0.0, max) as u16;
            *d = store(code);
        }
    });
}

/// Finalize reconstructed planes in the source chroma format as a native host image.
/// The planes are consumed so RGB reconstruction can reuse their allocations.
pub fn finish_image(
    parallel: bool,
    hdr: &PictureHeader,
    rendering: &RenderingInfo,
    planes: Planes,
    color_context: Option<&ColorSpace>,
) -> Result<ImageBuf> {
    let depth = hdr.bit_depth;
    output_storage(depth)?;
    let cicp = rendering_cicp(rendering);
    let color = if let Some(external) = color_context {
        let projected = hdr_cicp(external)?;
        if depth != 10
            || !cicp.is_some_and(|wire| {
                wire.color_primaries == projected.color_primaries
                    && wire.transfer_characteristics == projected.transfer_characteristics
                    && wire.full_range == projected.full_range
            })
        {
            return Err(Error::InvalidArgument(
                "external HDR color conflicts with the codestream",
            ));
        }
        external.clone()
    } else {
        output_color(cicp)
    };
    match hdr.colour_transform {
        ColourTransform::Bt709 => {
            if (hdr.s_ver, hdr.s_hor) != (1, 1) {
                return Err(Error::Unsupported(
                    "RGB output from a chroma-subsampled source",
                ));
            }
            let rgb = to_rgb_planes_owned_par(parallel, hdr, planes)?;
            let pixels = quantize_packed(parallel, &rgb, depth, color)?;
            Ok(tag_rgb(pixels, rendering))
        }
        ColourTransform::None => {
            let make_plane = |plane: &Tensor<f32>, role, horizontal, vertical| {
                let format = output_plane_format(depth, role, horizontal, vertical)?;
                let (width, height) = (plane.w as u32, plane.h as u32);
                let buf = if depth == 8 {
                    let mut samples = sample_vec(plane.data.len())?;
                    samples.resize(plane.data.len(), 0u8);
                    write_plane(parallel, &plane.data, depth, &mut samples, |v| v as u8);
                    PlaneBuf::from_samples(samples, width, height, format)
                } else {
                    let mut samples = sample_vec(plane.data.len())?;
                    samples.resize(plane.data.len(), 0u16);
                    write_plane(
                        parallel,
                        &plane.data,
                        depth,
                        &mut samples,
                        core::convert::identity,
                    );
                    PlaneBuf::from_samples(samples, width, height, format)
                };
                buf.map_err(|_| Error::InvalidData("invalid YUV output plane"))
            };
            let (y, uv) = crate::decoder::stats::join2(
                parallel,
                || make_plane(&planes.y, PlaneRole::Y, 1, 1),
                || {
                    (
                        make_plane(&planes.u, PlaneRole::Cb, hdr.s_hor, hdr.s_ver),
                        make_plane(&planes.v, PlaneRole::Cr, hdr.s_hor, hdr.s_ver),
                    )
                },
            );
            tag_planar(
                hdr,
                rendering,
                color,
                (planes.y.w as u32, planes.y.h as u32),
                alloc::vec![y?, uv.0?, uv.1?],
            )
        }
        ColourTransform::Custom { .. } => Err(Error::Unsupported("user-defined colour transform")),
    }
}

fn output_storage(depth: u8) -> Result<SampleType> {
    match depth {
        8 => Ok(SampleType::U8),
        10 => Ok(SampleType::U16),
        _ => Err(Error::InvalidData("bit depth must be 8 or 10")),
    }
}

fn output_plane_format(
    depth: u8,
    role: PlaneRole,
    horizontal: u8,
    vertical: u8,
) -> Result<PlaneFormat> {
    let storage = output_storage(depth)?;
    PlaneFormat::new(role, storage)
        .with_subsampling(horizontal, vertical)
        .try_with_packing(sample_packing(storage, depth)?)
        .map_err(|_| Error::InvalidData("invalid YUV output packing"))
}

fn tag_rgb(pixels: PixelBuf, rendering: &RenderingInfo) -> ImageBuf {
    let pixels = match rendering_cicp(rendering) {
        Some(cicp) => pixels.with_origin(ColorOrigin::from_cicp(cicp)),
        None => pixels,
    };
    ImageBuf::from_primary(pixels.with_hdr(output_hdr(rendering)))
}

fn tag_planar(
    hdr: &PictureHeader,
    rendering: &RenderingInfo,
    color: ColorSpace,
    (width, height): (u32, u32),
    planes: Vec<PlaneBuf>,
) -> Result<ImageBuf> {
    let mut image = PlanarBuf::new(width, height, planes)
        .map_err(|_| Error::InvalidData("invalid planar output geometry"))?;
    if let Some(cicp) = rendering_cicp(rendering) {
        image = image
            .with_color(color)
            .with_matrix_coefficients(MatrixCoefficients::from_code(cicp.matrix_coefficients))
            .with_range_override(cicp_range(cicp))
            .with_origin(ColorOrigin::from_cicp(cicp));
    }
    if (hdr.s_ver, hdr.s_hor) == (2, 2)
        && let Some(cicp) = rendering.cicp
    {
        let siting = match cicp.chroma420_sample_loc_type {
            0 => ChromaSiting::Left,
            1 => ChromaSiting::Center,
            2 => ChromaSiting::TopLeft,
            3 => ChromaSiting::Top,
            4 => ChromaSiting::BottomLeft,
            5 => ChromaSiting::Bottom,
            _ => ChromaSiting::Unknown,
        };
        image = image.with_chroma_siting(siting);
    }
    Ok(ImageBuf::from_primary(
        image.with_hdr(output_hdr(rendering)),
    ))
}

/// Adopt the sample readback from a GPU quantization stage using the same descriptors as
/// the CPU output. The readback holds one u16 per code, in RGB or Y/Cb/Cr order.
#[cfg(feature = "unstable-internals")]
pub fn image_from_quantized(
    hdr: &PictureHeader,
    rendering: &RenderingInfo,
    samples: Vec<u16>,
) -> Result<ImageBuf> {
    let depth = hdr.bit_depth;
    if !matches!((hdr.s_ver, hdr.s_hor), (1, 1) | (1, 2) | (2, 2)) {
        return Err(Error::InvalidData("invalid readback chroma subsampling"));
    }
    let storage = output_storage(depth)?;
    let color = output_color(rendering_cicp(rendering));
    let (width, height) = hdr.display_size();
    let size = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::InvalidData("output image size overflow"))?;
    match hdr.colour_transform {
        ColourTransform::Bt709 => {
            if (hdr.s_ver, hdr.s_hor) != (1, 1) || size.checked_mul(3) != Some(samples.len()) {
                return Err(Error::InvalidData("invalid RGB readback geometry"));
            }
            let format = rgb_output_format(depth, color)?;
            let pixels = if storage == SampleType::U8 {
                let mut bytes = sample_vec(samples.len())?;
                bytes.extend(samples.into_iter().map(|v| v as u8));
                PixelBuf::from_samples(bytes, width, height, format)
            } else {
                PixelBuf::from_samples(samples, width, height, format)
            }
            .map_err(|_| Error::InvalidData("invalid RGB readback"))?;
            Ok(tag_rgb(pixels, rendering))
        }
        ColourTransform::None => {
            let mut remaining = samples.as_slice();
            let mut plane = |role, horizontal: u8, vertical: u8| {
                let w = width.div_ceil(u32::from(horizontal));
                let h = height.div_ceil(u32::from(vertical));
                let n = (w as usize)
                    .checked_mul(h as usize)
                    .filter(|&len| len <= size)
                    .ok_or(Error::InvalidData("output plane size overflow"))?;
                let (src, rest) = remaining
                    .split_at_checked(n)
                    .ok_or(Error::InvalidData("short YUV readback"))?;
                remaining = rest;
                let format = output_plane_format(depth, role, horizontal, vertical)?;
                let buf = if storage == SampleType::U8 {
                    let mut bytes = sample_vec(n)?;
                    bytes.extend(src.iter().map(|&v| v as u8));
                    PlaneBuf::from_samples(bytes, w, h, format)
                } else {
                    let mut words = sample_vec(n)?;
                    words.extend_from_slice(src);
                    PlaneBuf::from_samples(words, w, h, format)
                };
                buf.map_err(|_| Error::InvalidData("invalid YUV readback"))
            };
            let y = plane(PlaneRole::Y, 1, 1)?;
            let cb = plane(PlaneRole::Cb, hdr.s_hor, hdr.s_ver)?;
            let cr = plane(PlaneRole::Cr, hdr.s_hor, hdr.s_ver)?;
            if !remaining.is_empty() {
                return Err(Error::InvalidData("trailing YUV readback"));
            }
            tag_planar(
                hdr,
                rendering,
                color,
                (width, height),
                alloc::vec![y, cb, cr],
            )
        }
        ColourTransform::Custom { .. } => Err(Error::Unsupported("user-defined colour transform")),
    }
}

pub(crate) fn rendering_cicp(rendering: &RenderingInfo) -> Option<Cicp> {
    rendering.cicp.map(|c| {
        Cicp::new(
            c.colour_primaries,
            c.transfer_characteristics,
            c.matrix_coefficients,
            c.full_range,
        )
    })
}

pub(crate) fn rgb_output_format(depth: u8, color: ColorSpace) -> Result<PixelFormat> {
    let layout = match depth {
        8 => SampleLayout::RGB8,
        10 => rgb16_lsb_layout(10),
        _ => return Err(Error::InvalidData("bit depth must be 8 or 10")),
    };
    PixelFormat::new(layout, color).map_err(|_| Error::InvalidData("invalid RGB output format"))
}

pub(crate) fn output_hdr(rendering: &RenderingInfo) -> HdrMetadata {
    let light = rendering.clli.map(|c| {
        ContentLightLevel::new(c.max_content_light_level, c.max_frame_average_light_level)
    });
    let mastering = rendering.mdcv.map(|m| {
        let chromaticity = |(x, y)| [f32::from(x) / 50_000.0, f32::from(y) / 50_000.0];
        MasteringDisplay::new(
            m.primaries.map(chromaticity),
            chromaticity(m.white_point),
            m.max_luminance as f32 / 10_000.0,
            m.min_luminance as f32 / 10_000.0,
        )
    });
    HdrMetadata::new(light, mastering)
}

fn cicp_range(cicp: Cicp) -> SignalRange {
    if cicp.full_range {
        SignalRange::Full
    } else {
        SignalRange::Narrow
    }
}

pub(crate) fn output_color(cicp: Option<Cicp>) -> ColorSpace {
    if let Some(cicp) = cicp
        && let (Some(primaries), Some(transfer)) = (
            Primaries::from_cicp(cicp.color_primaries),
            Transfer::from_cicp(cicp.transfer_characteristics),
        )
    {
        return ColorSpace::rgb(primaries, transfer, cicp_range(cicp), AlphaMode::None, None);
    }
    ColorSpace::untagged(3, AlphaMode::None)
}

/// Quantize diagnostic float RGB planes to a packed, untagged pixel buffer.
pub fn quantize(rgb: &RgbPlanes, bit_depth: u8) -> Result<PixelBuf> {
    quantize_packed(
        cfg!(feature = "parallel"),
        rgb,
        bit_depth,
        ColorSpace::untagged(3, AlphaMode::None),
    )
}

fn quantize_packed(
    parallel: bool,
    rgb: &RgbPlanes,
    depth: u8,
    color: ColorSpace,
) -> Result<PixelBuf> {
    let format = rgb_output_format(depth, color)?;
    let (width, height) = (rgb.width as u32, rgb.height as u32);
    let pixels = if depth == 8 {
        let samples = quantize_rgb(parallel, rgb, depth, |v| v as u8)?;
        PixelBuf::from_samples(samples, width, height, format)
    } else {
        let samples = quantize_rgb(parallel, rgb, depth, core::convert::identity)?;
        PixelBuf::from_samples(samples, width, height, format)
    };
    pixels.map_err(|_| Error::InvalidData("invalid RGB output buffer"))
}

fn quantize_rgb<T: Default + Copy + Send>(
    parallel: bool,
    rgb: &RgbPlanes,
    bit_depth: u8,
    store: fn(u16) -> T,
) -> Result<Vec<T>> {
    let max = ((1u32 << bit_depth) - 1) as f32;
    let q = |x: f32| -> u16 {
        convert_range(x, 255.0, max)
            .round_ties_even()
            .clamp(0.0, max) as u16
    };
    // The input planes and the output image coexist for the quantise — charge both.
    let _rgb_charge = crate::mem::Charge::new(
        crate::mem::vec_bytes(&rgb.r)
            + crate::mem::vec_bytes(&rgb.g)
            + crate::mem::vec_bytes(&rgb.b),
    );
    let len = rgb
        .r
        .len()
        .checked_mul(3)
        .ok_or(Error::LimitExceeded("RGB output size overflow"))?;
    let mut data = sample_vec(len)?;
    data.resize(len, T::default());
    let _data_charge = crate::mem::Charge::of_vec(&data);
    crate::decoder::stats::for_each_chunk(parallel, &mut data, 16384 * 3, |i, chunk| {
        let base = i * 16384;
        for (j, d) in chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let p = base + j;
            d.copy_from_slice(&[store(q(rgb.r[p])), store(q(rgb.g[p])), store(q(rgb.b[p]))]);
        }
    });
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PIH of a 560x888 8-bit stream; `s`/`c` chroma fields are overridden per case.
    fn hdr() -> PictureHeader {
        let bytes: alloc::vec::Vec<u8> = "011103401f00338000008a32c5001800"
            .as_bytes()
            .chunks(2)
            .map(|p| u8::from_str_radix(core::str::from_utf8(p).unwrap(), 16).unwrap())
            .collect();
        PictureHeader::parse(&bytes).unwrap()
    }

    fn planes(yh: usize, yw: usize, ch: usize, cw: usize) -> Planes {
        let mk = |h: usize, w: usize, seed: u32| {
            Tensor::<f32>::from_vec(
                1,
                h,
                w,
                (0..h * w)
                    .map(|i| ((i as u32 * 97 + seed) % 256) as f32)
                    .collect(),
            )
            .unwrap()
        };
        Planes {
            y: mk(yh, yw, 3),
            u: mk(ch, cw, 11),
            v: mk(ch, cw, 17),
        }
    }

    #[test]
    fn native_planar_codes_and_rendering_metadata() {
        let mut header = hdr();
        header.colour_transform = ColourTransform::None;
        header.bit_depth = 10;
        (header.s_ver, header.s_hor) = (2, 2);
        let planes = Planes {
            y: Tensor::from_vec(1, 2, 3, alloc::vec![0., 255., 127.5, 63.75, 191.25, 255.])
                .unwrap(),
            u: Tensor::from_vec(1, 1, 2, alloc::vec![0., 63.75]).unwrap(),
            v: Tensor::from_vec(1, 1, 2, alloc::vec![191.25, 255.]).unwrap(),
        };
        let rendering = RenderingInfo {
            cicp: Some(crate::header::Cicp {
                colour_primaries: 9,
                transfer_characteristics: 16,
                matrix_coefficients: 9,
                full_range: false,
                chroma420_sample_loc_type: 2,
            }),
            mdcv: Some(crate::header::Mdcv {
                primaries: [(34000, 16000), (13250, 34500), (7500, 3000)],
                white_point: (15635, 16450),
                max_luminance: 10_000_000,
                min_luminance: 50,
            }),
            clli: Some(crate::header::Clli {
                max_content_light_level: 1000,
                max_frame_average_light_level: 400,
            }),
            ..RenderingInfo::default()
        };
        let image = finish_image(false, &header, &rendering, planes, None).unwrap();
        let planar = image.as_view().primary().into_planar().unwrap();
        assert_eq!(planar.size(), (3, 2));
        assert_eq!(planar.chroma_siting(), ChromaSiting::TopLeft);
        assert_eq!(planar.matrix_coefficients().unwrap().code(), 9);
        assert_eq!(planar.effective_range(), Some(SignalRange::Narrow));
        assert_eq!(
            planar.origin().unwrap().cicp(),
            Some(Cicp::BT2100_PQ_YCBCR_LIMITED)
        );
        let metadata = planar.hdr_ref().unwrap();
        assert_eq!(
            metadata.content_light_level,
            Some(ContentLightLevel::new(1000, 400))
        );
        let mastering = metadata.mastering.unwrap();
        assert_eq!(mastering.primaries_xy[0], [0.68, 0.32]);
        assert_eq!(mastering.white_point_xy, [0.3127, 0.329]);
        assert_eq!(
            (mastering.max_luminance, mastering.min_luminance),
            (1000., 0.005)
        );
        for (role, expected) in [
            (PlaneRole::Y, &[0, 1023, 512, 256, 767, 1023][..]),
            (PlaneRole::Cb, &[0, 256][..]),
            (PlaneRole::Cr, &[767, 1023][..]),
        ] {
            let plane = planar.plane_by_role(role).unwrap();
            assert_eq!(plane.format().sample(), SampleType::U16);
            assert_eq!(plane.format().packing(), zenpixels::BitPacking::U10_LSB);
            let codes = plane.rows().flat_map(|row| {
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_ne_bytes)
            });
            assert!(codes.eq(expected.iter().copied()), "{role:?}");
        }
    }

    /// `to_source_format_par` covers every `Image.to_format_` arm the decoder's
    /// `decompress` can call: 420/422 → 444 (`to_444_` bicubic up to luma res),
    /// 444 → 420/422 (`to_420_`/`to_422_` bilinear to `scale_size(0.5,..)`),
    /// `c == s` no-op, and 420↔422 → `Unsupported` (`NotImplementedError` upstream).
    #[test]
    fn to_source_format_all_arms() {
        let mut h = hdr();
        // `c == s` → unchanged.
        (h.s_ver, h.s_hor, h.c_ver, h.c_hor) = (2, 2, 2, 2);
        let p = planes(32, 48, 16, 24);
        let out = to_source_format_par(false, &h, p).unwrap();
        assert_eq!((out.u.h, out.u.w), (16, 24));

        // coded 420 → source 444: `to_444_` bicubic up to luma res.
        (h.s_ver, h.s_hor, h.c_ver, h.c_hor) = (1, 1, 2, 2);
        let p = planes(32, 48, 16, 24);
        let out = to_source_format_par(false, &h, p).unwrap();
        assert_eq!((out.u.h, out.u.w), (32, 48));
        assert_eq!((out.v.h, out.v.w), (32, 48));

        // coded 444 → source 420: `to_420_` bilinear to `ceil(h/2), ceil(w/2)`
        // (`scale_size(0.5, comp_count=2)`), incl. odd dims.
        (h.s_ver, h.s_hor, h.c_ver, h.c_hor) = (2, 2, 1, 1);
        let p = planes(33, 47, 33, 47);
        let out = to_source_format_par(false, &h, p).unwrap();
        assert_eq!((out.u.h, out.u.w), (17, 24));
        assert_eq!((out.v.h, out.v.w), (17, 24));

        // coded 444 → source 422: `to_422_` bilinear to `h, ceil(w/2)`
        // (`scale_size(0.5, comp_count=1)`).
        (h.s_ver, h.s_hor, h.c_ver, h.c_hor) = (1, 2, 1, 1);
        let p = planes(32, 47, 32, 47);
        let out = to_source_format_par(false, &h, p).unwrap();
        assert_eq!((out.u.h, out.u.w), (32, 24));

        // 420↔422 is `NotImplementedError` upstream → `Unsupported` here.
        for (c, s) in [((2, 2), (1, 2)), ((1, 2), (2, 2))] {
            (h.s_ver, h.s_hor) = s;
            (h.c_ver, h.c_hor) = c;
            let p = planes(32, 48, 16, 24);
            assert!(matches!(
                to_source_format_par(false, &h, p),
                Err(Error::Unsupported(_))
            ));
        }
    }
}
