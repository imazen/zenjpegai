//! Encoder-side colour pre-processing: a source picture to the two tensors the analysis
//! transforms take.
//!
//! Ports `ref/src/codec/coding_tools/core_models/CCS_SGMM/ccs_sgmm_tool.py::compress` (its first
//! half) with `ref/src/codec/common/{image.py, colorspace.py}`: `to_YUV_`, `convert_range_`,
//! `pad_`, `to_format_` (chroma to the coded subsampling) and the `pixel_unshuffle` / row-split
//! / `repeat` packing that builds the 12-plane chroma input. Every step is plain `f32`
//! arithmetic in the order the reference evaluates it, which makes the result bit-exact against
//! its tensor dumps.
//!
//! Sources: interleaved RGB (`colour_transform_idx` 1, BT.709) and planar YUV
//! (`colour_transform_idx` 0), 4:4:4 / 4:2:2 / 4:2:0, with 8- or 10-bit samples.
//! Coded subsampling defaults to the source's and can be raised per axis (the reference's
//! `-c_ver_value` / `-c_hor_value`); a 4:2:2 source coded 4:2:0 is `NotImplementedError`
//! upstream and an [`Error::Unsupported`] here.

use alloc::vec::Vec;

use zenpixels::{
    ColorSpace, ImageSignalView, ImageView, Orientation, PlanarBuf, PlaneBuf, PlaneFormat,
    PlaneRole, SampleType,
};

use crate::error::{Error, Result};
use crate::header::{ColourTransform, RenderingInfo};
use crate::nn::resize_bilinear;
use crate::pixels::{code_depth, codes, sample_packing, sample_vec};
use crate::tensor::Tensor;

/// BT.709 luma weights and the two chroma denominators (`colorspace.py`).
const KR: f32 = 0.2126;
const KG: f32 = 0.7152;
const KB: f32 = 0.0722;
const KBY: f32 = 1.8556;
const KRY: f32 = 1.5748;

/// Luma and chroma inputs of the analysis transforms.
pub struct AnalysisInput {
    /// `[1, h, w]` in `[0, 255]`, the source's own size: `compress` pads luma to even only
    /// for the support-channel `pixel_unshuffle`; the analysis tiles run on the unpadded
    /// picture (`get_processed_img_shape`), so an odd-size picture is analysed as is.
    pub luma: Tensor<f32>,
    /// `[12, ph / 2, pw / 2]` (`ph`/`pw` even): the four luma phases (the "support
    /// information"), then eight chroma channels whose layout depends on the coded
    /// subsampling (see [`preprocess`]).
    pub chroma: Tensor<f32>,
}

/// The validated primary signal borrowed throughout an encode.
pub(crate) struct Source<'a>(ImageSignalView<'a>);

impl<'a> Source<'a> {
    pub(crate) fn new(image: ImageView<'a>) -> Result<Self> {
        if image.group_count() != 0 || image.orientation() != Orientation::Identity {
            return Err(Error::Unsupported("image groups or pending orientation"));
        }
        Ok(Self(image.primary()))
    }

    pub(crate) fn width(&self) -> usize {
        self.0.width() as usize
    }

    pub(crate) fn height(&self) -> usize {
        self.0.height() as usize
    }

    pub(crate) fn describe(
        &self,
        c_ver: Option<u8>,
        c_hor: Option<u8>,
        color_context: Option<&mut Option<ColorSpace>>,
    ) -> Result<(SourceMeta, RenderingInfo)> {
        match &self.0 {
            ImageSignalView::Packed(pixels) => {
                let (depth, rendering) = super::rendering::rgb_rendering(pixels, color_context)?;
                let meta = SourceMeta::resolve(1, 1, depth, ColourTransform::Bt709, c_ver, c_hor)?;
                Ok((meta, rendering))
            }
            ImageSignalView::Planar(planar) => {
                let planes = yuv_planes(planar)?;
                let [y, cb, cr] = planes.map(|plane| plane.format());
                let depth = code_depth(y.sample(), y.packing())?;
                let (horizontal, vertical) = cb.subsampling_divisors();
                if y.subsampling_divisors() != (1, 1)
                    || cr.subsampling_divisors() != (horizontal, vertical)
                    || !matches!((vertical, horizontal), (1, 1) | (1, 2) | (2, 2))
                    || code_depth(cb.sample(), cb.packing())? != depth
                    || code_depth(cr.sample(), cr.packing())? != depth
                {
                    return Err(Error::Unsupported(
                        "incompatible Y, Cb and Cr plane formats",
                    ));
                }
                let (x, y) = planar.crop_origin();
                if x % u32::from(horizontal) != 0 || y % u32::from(vertical) != 0 {
                    return Err(Error::Unsupported(
                        "crop origin is not aligned to the chroma grid",
                    ));
                }
                let meta = SourceMeta::resolve(
                    vertical,
                    horizontal,
                    depth,
                    ColourTransform::None,
                    c_ver,
                    c_hor,
                )?;
                let rendering = super::rendering::planar_rendering(
                    planar,
                    depth,
                    horizontal,
                    vertical,
                    color_context,
                )?;
                Ok((meta, rendering))
            }
        }
    }
}

fn yuv_planes<'a>(planar: &zenpixels::PlanarView<'a>) -> Result<[zenpixels::PlaneView<'a>; 3]> {
    if planar.planes().len() == 3
        && let (Some(y), Some(cb), Some(cr)) = (
            planar.plane_by_role(PlaneRole::Y),
            planar.plane_by_role(PlaneRole::Cb),
            planar.plane_by_role(PlaneRole::Cr),
        )
    {
        return Ok([y, cb, cr]);
    }
    Err(Error::Unsupported("expected separate Y, Cb and Cr planes"))
}

/// What the picture header carries about the source and the coded chroma format
/// (`coding_engine.py`'s `s_ver`, `s_hor`, `c_ver`, `c_hor`, `image_data_bits`,
/// `colour_transform_idx`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceMeta {
    /// Bits per sample of the source (`bit_depth_idc`'s decoded value).
    pub bit_depth: u8,
    /// Source chroma subsampling factors (1 or 2), vertical and horizontal.
    pub s_ver: u8,
    /// See [`SourceMeta::s_ver`], horizontal factor.
    pub s_hor: u8,
    /// Coded chroma subsampling factors after the `c_*_value` overrides.
    pub c_ver: u8,
    /// See [`SourceMeta::c_ver`], horizontal factor.
    pub c_hor: u8,
    /// `ColourTransform::None` for a YUV source, `Bt709` for RGB.
    pub colour_transform: ColourTransform,
}

impl SourceMeta {
    /// `c_ver`/`c_hor` resolved the way `coding_engine.py` does: the override when given,
    /// otherwise the source's own subsampling (`self.c_ver = max(1, s_ver)`), with its asserts.
    pub fn resolve(
        s_ver: u8,
        s_hor: u8,
        bit_depth: u8,
        colour_transform: ColourTransform,
        c_ver: Option<u8>,
        c_hor: Option<u8>,
    ) -> Result<Self> {
        let c_ver = c_ver.unwrap_or(s_ver);
        let c_hor = c_hor.unwrap_or(s_hor);
        if c_ver < s_ver || c_hor < s_hor {
            return Err(Error::InvalidArgument(
                "coded chroma subsampling must not be finer than the source's",
            ));
        }
        if !matches!((c_ver, c_hor), (1, 1) | (1, 2) | (2, 2)) {
            return Err(Error::Unsupported(
                "coded chroma format must be 4:4:4, 4:2:2 or 4:2:0",
            ));
        }
        // `Image.to_420_` only converts from 4:4:4; a 4:2:2 source coded 4:2:0 is
        // `NotImplementedError` upstream.
        if (s_ver, s_hor) == (1, 2) && (c_ver, c_hor) == (2, 2) {
            return Err(Error::Unsupported(
                "a 4:2:2 source cannot be coded as 4:2:0",
            ));
        }
        Ok(Self {
            bit_depth,
            s_ver,
            s_hor,
            c_ver,
            c_hor,
            colour_transform,
        })
    }
}

/// Read one planar YUV picture using the dimensions, precision and sampling in its filename.
/// The basename carries `WxH`, optionally `Nbit` and `444`, `422` or `420`. The default
/// is 8-bit 4:2:0. Wide samples are little-endian, with the signal in their low bits.
pub fn read_yuv(filename: &str, data: &[u8]) -> Result<PlanarBuf> {
    let name = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
    let (w, h) = find_dims(name).ok_or(Error::InvalidArgument(
        "yuv input: no <width>x<height> in the file name",
    ))?;
    let width = u32::try_from(w).map_err(|_| Error::InvalidArgument("yuv width overflow"))?;
    let height = u32::try_from(h).map_err(|_| Error::InvalidArgument("yuv height overflow"))?;
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument("empty YUV picture"));
    }
    let depth = find_bits(name).unwrap_or(8);
    if !(1..=16).contains(&depth) {
        return Err(Error::InvalidArgument(
            "yuv input: bit depth outside 1..=16",
        ));
    }
    let (horizontal, vertical) = if name.contains("444") {
        (1, 1)
    } else if name.contains("420") {
        (2, 2)
    } else if name.contains("422") {
        (2, 1)
    } else if name.contains("sRGB") {
        return Err(Error::InvalidArgument(
            "yuv input: unsupported chroma format",
        ));
    } else {
        (2, 2)
    };
    let storage = if depth <= 8 {
        SampleType::U8
    } else {
        SampleType::U16
    };
    let packing = sample_packing(storage, depth as u8)?;
    let mut remaining = data;
    let mut plane = |role, horizontal: u8, vertical: u8| {
        let pw = width.div_ceil(u32::from(horizontal));
        let ph = height.div_ceil(u32::from(vertical));
        let count = (pw as usize)
            .checked_mul(ph as usize)
            .ok_or(Error::InvalidArgument("yuv plane size overflow"))?;
        let len = count
            .checked_mul(usize::from(storage.bits()) / 8)
            .ok_or(Error::InvalidArgument("yuv plane size overflow"))?;
        let (bytes, rest) = remaining
            .split_at_checked(len)
            .ok_or(Error::InvalidArgument(
                "yuv input: file shorter than the planes",
            ))?;
        remaining = rest;
        let format = PlaneFormat::new(role, storage)
            .with_subsampling(horizontal, vertical)
            .try_with_packing(packing)
            .map_err(|_| Error::InvalidArgument("invalid YUV packing"))?;
        let out = if storage == SampleType::U8 {
            let mut samples = sample_vec(count)?;
            samples.extend_from_slice(bytes);
            PlaneBuf::from_samples(samples, pw, ph, format)
        } else {
            let mut samples = sample_vec(count)?;
            samples.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_le_bytes),
            );
            PlaneBuf::from_samples(samples, pw, ph, format)
        };
        out.map_err(|_| Error::InvalidArgument("invalid YUV plane"))
    };
    let y = plane(PlaneRole::Y, 1, 1)?;
    let cb = plane(PlaneRole::Cb, horizontal, vertical)?;
    let cr = plane(PlaneRole::Cr, horizontal, vertical)?;
    PlanarBuf::new(width, height, alloc::vec![y, cb, cr])
        .map_err(|_| Error::InvalidArgument("invalid YUV geometry"))
}

fn find_dims(name: &str) -> Option<(usize, usize)> {
    let b = name.as_bytes();
    for i in 0..b.len() {
        if b[i] != b'x' || i == 0 || !b[i - 1].is_ascii_digit() {
            continue;
        }
        let w_start = i - b[..i]
            .iter()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .count();
        let h_len = b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
        if h_len > 0
            && let (Ok(w), Ok(h)) = (name[w_start..i].parse(), name[i + 1..i + 1 + h_len].parse())
        {
            return Some((w, h));
        }
    }
    None
}

/// The first `<digits>bit` of `name` (`extract_info`'s `(?P<b>\d+)bit` — the regex scans the
/// whole name and takes the first match, so a "bit" that is not preceded by digits, like the
/// one in "bitrate", does not end the search).
fn find_bits(name: &str) -> Option<u32> {
    for (idx, _) in name.match_indices("bit") {
        let start = idx
            - name.as_bytes()[..idx]
                .iter()
                .rev()
                .take_while(|c| c.is_ascii_digit())
                .count();
        if start != idx {
            return name[start..idx].parse().ok();
        }
    }
    None
}

/// `F.pixel_unshuffle(plane, 2)` into `out`'s channels `base .. base + 4`.
fn unshuffle_into(out: &mut Tensor<f32>, base: usize, plane: &[f32], ph: usize, pw: usize) {
    let (ch, cw) = (ph / 2, pw / 2);
    for k in 0..4 {
        let (dy, dx) = (k / 2, k % 2);
        let dst = out.plane_mut(base + k);
        for y in 0..ch {
            let src = &plane[(2 * y + dy) * pw..][..pw];
            for x in 0..cw {
                dst[y * cw + x] = src[2 * x + dx];
            }
        }
    }
}

/// Replicate the last row / column so that the plane has an even size (`Image.pad_`).
fn replicate_pad(src: &[f32], w: usize, h: usize, pw: usize, ph: usize) -> Vec<f32> {
    let mut out = alloc::vec![0f32; ph * pw];
    for y in 0..ph {
        let sy = y.min(h - 1);
        let row = &mut out[y * pw..][..pw];
        row[..w].copy_from_slice(&src[sy * w..][..w]);
        row[w..].fill(src[sy * w + w - 1]);
    }
    out
}

/// `Image.to_format_(coded)`: the chroma planes at the source subsampling to the coded one.
/// The only conversion the reference's encoder can reach is 4:4:4 down-sampling.
pub(crate) fn to_coded_format(
    u: Vec<f32>,
    v: Vec<f32>,
    sch: usize,
    scw: usize,
    s: (u8, u8),
    c: (u8, u8),
) -> Result<(Vec<f32>, Vec<f32>, usize, usize)> {
    if s == c {
        return Ok((u, v, sch, scw));
    }
    let (tch, tcw) = match c {
        (1, 1) => (sch, scw),
        (1, 2) => (sch, scw.div_ceil(2)),
        (2, 2) => (sch.div_ceil(2), scw.div_ceil(2)),
        _ => {
            return Err(Error::Unsupported(
                "coded chroma format must be 4:4:4, 4:2:2 or 4:2:0",
            ));
        }
    };
    if s != (1, 1) {
        // `to_420_` / `to_422_` accept only a 4:4:4 source (and `to_444_` is unreachable:
        // c >= s is checked). `meta()` already rejected 4:2:2 -> 4:2:0.
        return Err(Error::Unsupported(
            "chroma conversion between subsampled formats",
        ));
    }
    let resample = |p: Vec<f32>| -> Result<Vec<f32>> {
        let t = Tensor::from_vec(1, sch, scw, p)?;
        Ok(resize_bilinear(&t, tch, tcw)?.data)
    };
    Ok((resample(u)?, resample(v)?, tch, tcw))
}

/// The source's components in `[0, 255]` at its own subsampling — `img.to_YUV_()` +
/// `convert_range_` of `EFElinear.compress`'s `org_img_i`.
pub(crate) struct SourcePlanes {
    pub luma: Vec<f32>,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub chroma_height: usize,
    pub chroma_width: usize,
}

/// `EFElinear.compress`'s `org_img_i` — see [`SourcePlanes`].
pub(crate) fn source_planes(src: &Source, meta: &SourceMeta) -> Result<SourcePlanes> {
    // The three components in `[0, 255]` (`convert_range_` to [0, 1], `to_YUV_`, then
    // `convert_range_` to the internal range). Chroma starts at the source's subsampling.
    let mut planes = source_planes_01(src, meta)?;
    for p in [&mut planes.luma, &mut planes.u, &mut planes.v] {
        for v in p.iter_mut() {
            *v *= 255.0;
        }
    }
    Ok(planes)
}

/// `eICCI.compress`'s `org_img_i` — the same conversion [`source_planes`] performs, but left
/// in the filter's internal `[0, 1]` range (its `convert_range_((0., 1.))` is the whole
/// normalization; scaling through `[0, 255]` first would double-round).
pub(crate) fn source_planes_01(src: &Source<'_>, meta: &SourceMeta) -> Result<SourcePlanes> {
    let (w, h) = (src.width(), src.height());
    let len = w
        .checked_mul(h)
        .ok_or(Error::InvalidArgument("image size overflow"))?;
    if !(1..=16).contains(&meta.bit_depth) {
        return Err(Error::InvalidArgument("bit depth outside 1..=16"));
    }
    let mask = ((1u32 << meta.bit_depth) - 1) as u16;
    let max = f32::from(mask);
    match &src.0 {
        ImageSignalView::Packed(rgb) => {
            let storage = rgb.format().layout().sample();
            rgb_planes(
                rgb.rows()
                    .flat_map(|row| crate::pixels::rgb_codes(row, storage, mask)),
                len,
                w,
                h,
                max,
            )
        }
        ImageSignalView::Planar(planar) => {
            let [y, cb, cr] = yuv_planes(planar)?;
            let (cw, ch) = (cb.width() as usize, cb.height() as usize);
            let clen = cw
                .checked_mul(ch)
                .ok_or(Error::InvalidArgument("chroma size overflow"))?;
            let scale = |plane: zenpixels::PlaneView<'_>, count| {
                let storage = plane.format().sample();
                scaled_plane(
                    plane.rows().flat_map(|row| codes(row, storage, mask)),
                    count,
                    max,
                )
            };
            Ok(SourcePlanes {
                luma: scale(y, len)?,
                u: scale(cb, clen)?,
                v: scale(cr, clen)?,
                chroma_height: ch,
                chroma_width: cw,
            })
        }
    }
}

fn scaled_plane(samples: impl Iterator<Item = u16>, len: usize, max: f32) -> Result<Vec<f32>> {
    let mut data = sample_vec(len)?;
    data.extend(samples.map(|sample| f32::from(sample) / max));
    Ok(data)
}

fn rgb_planes(
    samples: impl Iterator<Item = [u16; 3]>,
    len: usize,
    width: usize,
    height: usize,
    max: f32,
) -> Result<SourcePlanes> {
    let mut luma = sample_vec(len)?;
    let mut u = sample_vec(len)?;
    let mut v = sample_vec(len)?;
    for [r, g, b] in samples {
        // `to_YUV_`: [0, 1] -> BT.709.
        let (r, g, b) = (f32::from(r) / max, f32::from(g) / max, f32::from(b) / max);
        let y = KR * r + KG * g + KB * b;
        luma.push(y);
        u.push((b - y) / KBY + 0.5);
        v.push((r - y) / KRY + 0.5);
    }
    Ok(SourcePlanes {
        luma,
        u,
        v,
        chroma_height: height,
        chroma_width: width,
    })
}

/// RGB (4:4:4) or planar YUV (4:4:4 / 4:2:2 / 4:2:0) → the analysis transforms' inputs, with
/// the chroma at the requested coded subsampling. Returns the metadata for coding the latents.
///
/// The 12-plane chroma tensor is `ccs_sgmm_tool.py::compress`'s: channels 0..4 are the luma's
/// four pixel-unshuffle phases (its "support information"); 4..12 are the coded chroma —
/// four U phases then four V phases at 4:4:4, U and V each repeated four times at 4:2:0, and
/// each chroma row phase repeated twice at 4:2:2.
pub fn preprocess(
    image: ImageView<'_>,
    c_ver: Option<u8>,
    c_hor: Option<u8>,
) -> Result<(AnalysisInput, SourceMeta, RenderingInfo)> {
    let src = Source::new(image)?;
    let (meta, rendering) = src.describe(c_ver, c_hor, None)?;
    Ok((preprocess_source(&src, &meta)?, meta, rendering))
}

pub(crate) fn preprocess_source(src: &Source<'_>, meta: &SourceMeta) -> Result<AnalysisInput> {
    let (w, h) = (src.width(), src.height());
    let SourcePlanes {
        luma: yp,
        u: up,
        v: vp,
        chroma_height: sch,
        chroma_width: scw,
    } = source_planes(src, meta)?;

    // `pad_` luma to an even size for the four support-channel phases (`chroma_sup_info`);
    // the analysis transform itself sees the luma unpadded.
    let (pw, ph) = (w + w % 2, h + h % 2);
    let luma = Tensor::from_vec(1, h, w, yp)?;
    let yp = replicate_pad(&luma.data, w, h, pw, ph);
    let mut chroma = Tensor::<f32>::zeros(12, ph / 2, pw / 2)?;
    unshuffle_into(&mut chroma, 0, &yp, ph, pw);

    let (up, vp, cch, ccw) = to_coded_format(
        up,
        vp,
        sch,
        scw,
        (meta.s_ver, meta.s_hor),
        (meta.c_ver, meta.c_hor),
    )?;
    match (meta.c_ver, meta.c_hor) {
        (1, 1) => {
            // `pad_` the chroma to the padded luma size, `pixel_unshuffle` each component.
            if (cch, ccw) != (h, w) {
                return Err(Error::InvalidData("4:4:4 chroma is not at luma size"));
            }
            let up = replicate_pad(&up, w, h, pw, ph);
            let vp = replicate_pad(&vp, w, h, pw, ph);
            unshuffle_into(&mut chroma, 4, &up, ph, pw);
            unshuffle_into(&mut chroma, 8, &vp, ph, pw);
        }
        (2, 2) => {
            if (cch, ccw) != (ph / 2, pw / 2) {
                return Err(Error::InvalidData("4:2:0 chroma is not at half size"));
            }
            // `repeat(1, 4, 1, 1)`: each chroma plane occupies four consecutive channels.
            for k in 0..4 {
                chroma.plane_mut(4 + k).copy_from_slice(&up);
                chroma.plane_mut(8 + k).copy_from_slice(&vp);
            }
        }
        (1, 2) => {
            // `pad_(0, h % 2, ['b', 'c'])`, then the even and odd chroma rows, each repeated
            // twice: [U_even, U_even, U_odd, U_odd], same for V.
            if (cch, ccw) != (h, pw / 2) {
                return Err(Error::InvalidData("4:2:2 chroma is not at full height"));
            }
            for (base, p) in [(4, &up), (8, &vp)] {
                let padded = replicate_pad(p, ccw, cch, ccw, ph);
                for k in 0..4 {
                    let phase = k / 2;
                    let dst = chroma.plane_mut(base + k);
                    for y in 0..ph / 2 {
                        dst[y * ccw..][..ccw]
                            .copy_from_slice(&padded[(2 * y + phase) * ccw..][..ccw]);
                    }
                }
            }
        }
        _ => {
            return Err(Error::Unsupported(
                "coded chroma must be 4:4:4, 4:2:2 or 4:2:0",
            ));
        }
    }
    Ok(AnalysisInput { luma, chroma })
}
