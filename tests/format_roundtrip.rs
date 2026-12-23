//! Encode→decode roundtrips across the source-format matrix. The sources are
//! synthetic zenpixels images — no reference vectors needed, only the model
//! checkpoints (`ref_root()/models`, the same `ZENJPEGAI_REF` the other
//! reference tests use). Each case encodes at a fixed model/operating point and
//! decodes back, asserting the output format matches the source's
//! (`to_format_` / `to_source_format_par` coded→source on the decode side).
#![cfg(feature = "reference-tests")]

mod common;

use common::pixels::{image_codes, rgb_fixture, sample_codes};
use common::ref_root;
use zenjpegai::encoder::{EncodeParams, read_yuv};
use zenjpegai::{Decoder, Encoder};
use zenpixels::{ImageBuf, PlaneRole};

fn models() -> std::path::PathBuf {
    ref_root().join("models")
}

/// A deterministic gradient plane — lossy encode/decode only needs the format
/// to survive, but a non-trivial pattern exercises the chroma paths better than
/// a constant.
fn plane(len: usize, bit_depth: u8, seed: usize) -> Vec<u16> {
    let max = (1usize << bit_depth) - 1;
    (0..len)
        .map(|i| ((i * 7 + seed * 131 + i / 97 * 31) & max) as u16)
        .collect()
}

/// A planar YUV source at `w×h`, subsampling `s`, bit depth `bd`.
fn yuv(w: usize, h: usize, s: (u8, u8), bd: u8) -> ImageBuf {
    let (cw, ch) = (w.div_ceil(s.1 as usize), h.div_ceil(s.0 as usize));
    let codes = [
        plane(w * h, bd, 1),
        plane(cw * ch, bd, 2),
        plane(cw * ch, bd, 3),
    ]
    .concat();
    let raw: Vec<u8> = if bd == 8 {
        codes.into_iter().map(|v| v as u8).collect()
    } else {
        codes.into_iter().flat_map(u16::to_le_bytes).collect()
    };
    let chroma = match s {
        (1, 1) => 444,
        (1, 2) => 422,
        (2, 2) => 420,
        _ => panic!("unexpected subsampling"),
    };
    ImageBuf::from_primary(
        read_yuv(&format!("synthetic_{w}x{h}_{chroma}_{bd}bit.yuv"), &raw).unwrap(),
    )
}

fn rgb(w: usize, h: usize, bd: u8) -> ImageBuf {
    ImageBuf::from_primary(rgb_fixture(w as u32, h as u32, bd, plane(w * h * 3, bd, 4)))
}

fn roundtrip(src: ImageBuf, params: EncodeParams) -> ImageBuf {
    let stream = Encoder::new(models())
        .encode_image(src.as_view(), params)
        .expect("encode failed");
    Decoder::new(models())
        .decode_image(&stream)
        .expect("decode failed")
}

fn assert_yuv(pic: &ImageBuf, w: usize, h: usize, s: (u8, u8), bd: u8) {
    let view = pic
        .as_view()
        .primary()
        .into_planar()
        .expect("expected planar YUV");
    assert_eq!((pic.width() as usize, pic.height() as usize), (w, h));
    for (role, dims) in [
        (PlaneRole::Y, (w, h)),
        (
            PlaneRole::Cb,
            (w.div_ceil(s.1 as usize), h.div_ceil(s.0 as usize)),
        ),
        (
            PlaneRole::Cr,
            (w.div_ceil(s.1 as usize), h.div_ceil(s.0 as usize)),
        ),
    ] {
        let plane = view.plane_by_role(role).unwrap();
        assert_eq!((plane.width() as usize, plane.height() as usize), dims);
        assert_eq!(
            plane.format().packing().code_bits(plane.format().sample()),
            bd
        );
        assert_eq!(
            sample_codes(plane.format().sample(), plane.rows()).len(),
            dims.0 * dims.1
        );
    }
}

/// Every YUV source subsampling × both bit depths, even and odd dimensions.
#[test]
fn yuv_sources_roundtrip_at_source_format() {
    for &(w, h) in &[(96, 64), (203, 301)] {
        for &s in &[(1u8, 1u8), (1, 2), (2, 2)] {
            for &bd in &[8u8, 10] {
                let pic = roundtrip(yuv(w, h, s, bd), EncodeParams::default());
                assert_yuv(&pic, w, h, s, bd);
            }
        }
    }
}

/// 8-bit RGB sources decode to packed RGB (`colour_transform_idx = 1`).
#[test]
fn rgb_sources_roundtrip_to_rgb() {
    let pic = roundtrip(rgb(96, 72, 8), EncodeParams::default());
    let pixels = pic.as_view().primary().into_packed().unwrap();
    assert_eq!(pixels.size(), (96, 72));
    assert_eq!(pixels.format().layout().effective_bits(), 8);
    assert_eq!(image_codes(&pic).len(), 96 * 72 * 3);
}

#[test]
fn native_padded_rgb10_encodes_the_same_codes() {
    use zenpixels::{
        AlphaMode, BitPacking, ColorSpace, ImageView, PixelBuf, PixelFormat, PixelRect,
        SampleLayout,
    };

    let (w, h) = (97, 65);
    let tight = rgb(w, h, 10);
    let codes = image_codes(&tight);
    let padded_width = w + 3;
    let stride = padded_width * 3;
    let mut padded = vec![0xffff; stride * h];
    for (out, input) in padded
        .chunks_exact_mut(stride)
        .zip(codes.chunks_exact(w * 3))
    {
        for (out, &code) in out.iter_mut().zip(input) {
            *out = code | 0xfc00;
        }
    }
    let layout = SampleLayout::RGB16
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    let format = PixelFormat::new_const(layout, ColorSpace::untagged(3, AlphaMode::None));
    let padded = PixelBuf::from_samples(padded, padded_width as u32, h as u32, format).unwrap();
    let view = padded
        .crop_view(PixelRect::new(0, 0, w as u32, h as u32))
        .unwrap();
    let encoder = Encoder::new(models());
    let params = EncodeParams::default();
    let expected = encoder.encode_image(tight.as_view(), params).unwrap();
    let image = ImageView::from_primary(view);
    let stream = encoder.encode_image(image.clone(), params).unwrap();
    assert_eq!(stream, expected);

    let decoder = Decoder::new(models());
    let map =
        zenjpegai::QualityMap::from_roi_rects(&[(1, 1, 2, 2)], h.div_ceil(16), w.div_ceil(16))
            .unwrap();
    let (quality_stream, context, _) = encoder
        .encode_image_report(image, params, Some(&map), &enough::Unstoppable)
        .unwrap();
    assert!(context.is_none());
    assert_ne!(quality_stream, stream);
    assert!(
        decoder
            .read_headers(&quality_stream)
            .unwrap()
            .picture
            .quality_map
            .is_some()
    );
    assert_eq!(
        quality_stream,
        encoder
            .encode_image_report(tight.as_view(), params, Some(&map), &enough::Unstoppable)
            .unwrap()
            .0
    );

    let expected = decoder.decode_image(&expected).unwrap();
    let decoded = decoder.decode_image(&stream).unwrap();
    let pixels = decoded.as_view().primary().into_packed().unwrap();
    assert_eq!(pixels.format().layout(), layout);
    assert_eq!(pixels.size(), (w as u32, h as u32));
    let samples = pixels.rows().flat_map(|row| {
        row.as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_ne_bytes)
    });
    assert!(samples.eq(image_codes(&expected)));
}

#[test]
fn native_padded_planar_preserves_roles_and_subsampling() {
    use zenpixels::{
        ImageView, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
    };

    let (w, h) = (97, 65);
    let tight = yuv(w, h, (2, 2), 8);
    let tight_planes = tight.as_view().primary().into_planar().unwrap();
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let padded = |data: &[u16], width: usize, pad: usize| {
        let mut out = Vec::new();
        for row in data.chunks_exact(width) {
            out.extend(row.iter().map(|&v| v as u8));
            out.extend(std::iter::repeat_n(0xff, pad));
        }
        out
    };
    let [y, cb, cr] = [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr]
        .map(|role| tight_planes.plane_by_role(role).unwrap());
    let (y, cb, cr) = (
        padded(&sample_codes(y.format().sample(), y.rows()), w, 3),
        padded(&sample_codes(cb.format().sample(), cb.rows()), cw, 2),
        padded(&sample_codes(cr.format().sample(), cr.rows()), cw, 7),
    );
    let plane = |data, width, height, pad, role, div| {
        PlaneView::from_samples_strided(
            data,
            width as u32,
            height as u32,
            SampleStride(width + pad),
            PlaneFormat::new(role, SampleType::U8).with_subsampling(div, div),
        )
        .unwrap()
    };
    let view = PlanarView::new(
        w as u32,
        h as u32,
        &[
            plane(&cr, cw, ch, 7, PlaneRole::Cr, 2),
            plane(&cb, cw, ch, 2, PlaneRole::Cb, 2),
            plane(&y, w, h, 3, PlaneRole::Y, 1),
        ],
    )
    .unwrap();

    let encoder = Encoder::new(models());
    let params = EncodeParams::default();
    let expected = encoder.encode_image(tight.as_view(), params).unwrap();
    let stream = encoder
        .encode_image(ImageView::from_primary(view), params)
        .unwrap();
    assert_eq!(stream, expected);

    let decoder = Decoder::new(models());
    let picture = decoder.decode_image(&stream).unwrap();
    let planar = picture.as_view().primary().into_planar().unwrap();
    let tight_picture = decoder.decode_image(&expected).unwrap();
    let reference = tight_picture.as_view().primary().into_planar().unwrap();
    for (role, dims, subsampling) in [
        (PlaneRole::Y, (w, h), (1, 1)),
        (PlaneRole::Cb, (cw, ch), (2, 2)),
        (PlaneRole::Cr, (cw, ch), (2, 2)),
    ] {
        let expected_plane = reference.plane_by_role(role).unwrap();
        let values = sample_codes(expected_plane.format().sample(), expected_plane.rows());
        let plane = planar.plane_by_role(role).unwrap();
        assert_eq!((plane.width() as usize, plane.height() as usize), dims);
        assert_eq!(plane.format().subsampling_divisors(), subsampling);
        assert_eq!(plane.format().sample(), SampleType::U8);
        assert!(plane.rows().flatten().copied().map(u16::from).eq(values));
    }
}

/// Preserve the reference wire capability through the explicit latent encoder.
#[test]
fn rgb16_encodes_but_decoders_reject() {
    use zenjpegai::encoder::{LATENT_DOWNSCALE, SourceMeta};
    use zenjpegai::header::{ColourTransform, LATENT_CHANNELS, RenderingInfo};
    use zenjpegai::tensor::Tensor;

    let (width, height) = (96usize, 72usize);
    let params = EncodeParams::default();
    let meta = SourceMeta::resolve(1, 1, 16, ColourTransform::Bt709, None, None).unwrap();
    let [luma, chroma] = [0, 1].map(|i| {
        Tensor::<f32>::zeros(
            LATENT_CHANNELS[i],
            (height >> i).div_ceil(LATENT_DOWNSCALE[i]),
            (width >> i).div_ceil(LATENT_DOWNSCALE[i]),
        )
        .unwrap()
    });
    let (stream, _) = Encoder::new(models())
        .encode_latents_with(
            [&luma, &chroma],
            None,
            width,
            height,
            &meta,
            &RenderingInfo::default(),
            params,
            None,
        )
        .expect("the reference latent path can write a 16-bit stream");
    let err = Decoder::new(models())
        .decode_image(&stream)
        .expect_err("16-bit streams must be rejected, matching upstream's assert");
    assert!(format!("{err:?}").contains("8 and 10"));
}

#[test]
fn rgb16_image_encode_rejects_before_opening_models() {
    let input = rgb(96, 72, 16);
    let err = Encoder::new(ref_root().join("nonexistent-model-directory"))
        .encode_image(input.as_view(), EncodeParams::default())
        .unwrap_err();
    assert_eq!(
        *err.error(),
        zenjpegai::Error::Unsupported("JPEG AI image encoding supports 8- and 10-bit samples")
    );
}

/// A 4:4:4 source coded at 4:2:0 (`c_ver`/`c_hor` overrides) decodes back in
/// the source's 4:4:4 format — `to_format_`'s bicubic upsample arm.
#[test]
fn coded_below_source_upsamples_back() {
    let params = EncodeParams {
        c_ver: Some(2),
        c_hor: Some(2),
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(96, 64, (1, 1), 8), params);
    assert_yuv(&pic, 96, 64, (1, 1), 8);
}

/// The rejected coded-format combinations still error at encode time
/// (`SourceMeta::resolve`): 4:2:2 source coded 4:2:0 and coded chroma finer
/// than the source.
#[test]
fn rejected_coded_formats_error() {
    let enc = Encoder::new(models());
    // 4:2:2 source coded 4:2:0 — upstream `NotImplementedError`.
    assert!(
        enc.encode_image(
            yuv(64, 64, (1, 2), 8).as_view(),
            EncodeParams {
                c_ver: Some(2),
                c_hor: Some(2),
                ..EncodeParams::default()
            },
        )
        .is_err()
    );
    // Coded chroma finer than the source (4:2:0 source at 4:4:4).
    assert!(
        enc.encode_image(
            yuv(64, 64, (2, 2), 8).as_view(),
            EncodeParams {
                c_ver: Some(1),
                c_hor: Some(1),
                ..EncodeParams::default()
            },
        )
        .is_err()
    );
}

/// `tools_on()` — every coding tool on (RVS, GRFS, LSBS, LEF, EFE linear +
/// non-linear, eICCI) — roundtrips through the whole decoder's filter chain.
/// 176px clears both eICCI's MS-SSIM minimum (161) and its tile floor (176).
#[test]
fn tools_on_roundtrip() {
    let pic = roundtrip(yuv(176, 176, (1, 1), 8), EncodeParams::tools_on());
    assert_yuv(&pic, 176, 176, (1, 1), 8);
}

/// More than one ANS thread per residual substream and per `z` substream
/// (`num_threads_r`/`num_threads_z`) — the stream still decodes identically.
#[test]
fn threaded_ans_roundtrip() {
    let params = EncodeParams {
        num_threads_r: 4,
        num_threads_z: 2,
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(96, 64, (2, 2), 8), params);
    assert_yuv(&pic, 96, 64, (2, 2), 8);
}

/// `num_chs` below the model's channel count codes only the first N residual
/// channels per component — the decoder reconstructs the rest as zero residual.
#[test]
fn reduced_num_chs_roundtrip() {
    let params = EncodeParams {
        num_chs: [16, 16],
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(96, 64, (2, 2), 8), params);
    assert_yuv(&pic, 96, 64, (2, 2), 8);
}

/// A non-displayed border (`diff_display`) marks the last columns/rows as
/// coded-but-not-displayed — the decoder crops them, so the decoded picture is
/// `(w - diff_w) × (h - diff_h)`, not the source size.
#[test]
fn diff_display_roundtrip() {
    let params = EncodeParams {
        diff_display: (16, 8),
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(96, 64, (1, 1), 8), params);
    assert_yuv(&pic, 80, 56, (1, 1), 8);
}

/// Region partitioning (dependent and independent) on a picture above the
/// `NUM_SAMPLES_IN_REGION` threshold.
#[test]
fn regions_roundtrip() {
    for &mode in &[
        zenjpegai::encoder::RegionMode::Dependent,
        zenjpegai::encoder::RegionMode::Independent,
    ] {
        let params = EncodeParams {
            regions: Some(mode),
            ..EncodeParams::default()
        };
        let pic = roundtrip(yuv(1040, 1040, (1, 1), 8), params);
        assert_yuv(&pic, 1040, 1040, (1, 1), 8);
    }
}

/// The shipped luma RDLR (`numIteYLuma = 8`, `EncodeParams::rdlr`) produces a
/// conforming stream. 176px clears the mixed loss's MS-SSIM minimum (161).
#[test]
fn rdlr_roundtrip() {
    let params = EncodeParams {
        rdlr: true,
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(176, 176, (1, 1), 8), params);
    assert_yuv(&pic, 176, 176, (1, 1), 8);
}

/// The experimental knobs (`EncodeParams::experimental`) — chroma RDLR,
/// `process_z`, feature clipping — produce conforming streams when enabled.
#[test]
fn experimental_roundtrip() {
    let params = EncodeParams {
        rdlr: true,
        experimental: zenjpegai::encoder::Experimental {
            num_ite_uv: 2,
            num_ite_z: 2,
            clipping: true,
            ..zenjpegai::encoder::Experimental::default()
        },
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(176, 176, (1, 1), 8), params);
    assert_yuv(&pic, 176, 176, (1, 1), 8);
}

/// `encode_image_to_bpp` — the bitrate matcher's trial encodes land on a stream that
/// still decodes to the source format.
#[test]
fn rate_matched_roundtrip() {
    let (stream, _match) = Encoder::new(models())
        .encode_image_to_bpp(
            yuv(96, 64, (1, 1), 8).as_view(),
            0.5,
            EncodeParams::default(),
        )
        .expect("rate-matched encode failed");
    let pic = Decoder::new(models())
        .decode_image(&stream)
        .expect("rate-matched decode failed");
    assert_yuv(&pic, 96, 64, (1, 1), 8);
}

/// `encode_image_report` — a spatially varying quantisation map (one `qp`
/// per latent position) still produces a stream that decodes to the source
/// format.
#[test]
fn quality_map_roundtrip() {
    let (w, h) = (96usize, 64usize);
    // Luma latent grid for a 4:4:4 source is ceil(w/16) x ceil(h/16).
    let qp = zenjpegai::tensor::Tensor::<i32>::from_vec(
        1,
        h.div_ceil(16),
        w.div_ceil(16),
        vec![-2; (h.div_ceil(16)) * (w.div_ceil(16))],
    )
    .expect("qp map");
    let qm = zenjpegai::tools::qualmap::QualityMap::from_qp(&qp).expect("quality map");
    let (stream, context, _) = Encoder::new(models())
        .encode_image_report(
            yuv(w, h, (1, 1), 8).as_view(),
            EncodeParams::default(),
            Some(&qm),
            &enough::Unstoppable,
        )
        .expect("quality-map encode failed");
    assert!(context.is_none());
    let pic = Decoder::new(models())
        .decode_image(&stream)
        .expect("quality-map decode failed");
    assert_yuv(&pic, w, h, (1, 1), 8);
}

/// `Precision::Approximate` — the opt-in `f32` kernels (not reference-parity)
/// still produce a conforming stream.
#[test]
fn approximate_precision_roundtrip() {
    let params = EncodeParams {
        precision: zenjpegai::nn::fast::Precision::Approximate,
        ..EncodeParams::default()
    };
    let pic = roundtrip(yuv(96, 64, (1, 1), 8), params);
    assert_yuv(&pic, 96, 64, (1, 1), 8);
}

/// `read_yuv` — the `extract_info` filename convention drives the
/// parsed format (`<w>x<h>_<chroma>_<bit>bit`), then the planar source
/// roundtrips.
#[test]
fn read_yuv_source_roundtrip() {
    let (w, h) = (96usize, 64usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2)); // the default 4:2:0
    let mut data = plane(w * h, 8, 1);
    data.extend(plane(cw * ch, 8, 2));
    data.extend(plane(cw * ch, 8, 3));
    let bytes: Vec<u8> = data.iter().map(|&s| s as u8).collect();
    let src = read_yuv("synthetic_96x64_420_8bit.yuv", &bytes).expect("read_yuv failed");
    let pic = roundtrip(ImageBuf::from_primary(src), EncodeParams::default());
    assert_yuv(&pic, w, h, (2, 2), 8);
}
