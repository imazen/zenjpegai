//! RDI and reconstructed code values using the actual encoder and decoder checkpoints.
#![cfg(all(feature = "reference-tests", feature = "unstable-internals"))]

mod common;

use zenjpegai::container::{Codestream, CodestreamWriter, Marker};
use zenjpegai::{Decoder, EncodeParams, Encoder, QualityMap};
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, Cicp, ColorSpace, ContentLightLevel, DiffuseWhite,
    HdrMetadata, HlgMode, HlgRendering, ImageView, MasteringDisplay, MatrixCoefficients, PixelBuf,
    PixelFormat, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, Primaries, SampleLayout,
    SampleStride, SampleType, SignalRange, Transfer,
};

const LIGHT: ContentLightLevel = ContentLightLevel::new(1234, 456);
const MASTERING: MasteringDisplay = MasteringDisplay::new(
    [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
    [0.3127, 0.3290],
    4000.0,
    0.005,
);

fn hdr() -> HdrMetadata {
    HdrMetadata::new(Some(LIGHT), Some(MASTERING))
}

fn color(transfer: Transfer, range: SignalRange) -> ColorSpace {
    ColorSpace::rgb(Primaries::Bt2020, transfer, range, AlphaMode::None, None)
}

fn rgb10(color: ColorSpace) -> PixelFormat {
    let layout = SampleLayout::RGB16
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    PixelFormat::new(layout, color).unwrap()
}

fn signal(len: usize, seed: usize) -> Vec<u16> {
    // Include black, nominal video endpoints, adjacent codes and saturated RGB
    // alongside a varying 10-bit pattern. Varying luma and chroma exercise every plane.
    [0, 1023, 1, 64, 65, 940, 939, 1022, 1023]
        .into_iter()
        .chain((0..len).map(|i| ((i * 97 + seed * 61) & 1023) as u16))
        .take(len)
        .collect()
}

fn pad_rows(samples: &[u16], row: usize, pad: usize) -> Vec<u16> {
    samples
        .chunks_exact(row)
        .flat_map(|line| {
            line.iter()
                .map(|&v| v | 0xfc00)
                .chain(std::iter::repeat_n(0xffff, pad))
        })
        .collect()
}

fn rdi_payload(transfer: u8, matrix: u8, range_and_siting: u8) -> Vec<u8> {
    // Values are written independently of the production RDI writer. The scales
    // are 1/50000 for xy, 1/10000 cd/m² for mastering luminance, and 1 cd/m² for CLLI.
    let mut bytes = vec![0xe0, 9, transfer, matrix, range_and_siting];
    for xy in [35400u16, 14600, 8500, 39850, 6550, 2300, 15635, 16450] {
        bytes.extend(xy.to_be_bytes());
    }
    bytes.extend(40_000_000u32.to_be_bytes());
    bytes.extend(50u32.to_be_bytes());
    bytes.extend(1234u16.to_be_bytes());
    bytes.extend(456u16.to_be_bytes());
    bytes
}

fn replace_rdi(stream: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut writer = CodestreamWriter::new();
    for part in Codestream::parse(stream).unwrap().substreams {
        let bytes = if part.marker == Marker::Rdi {
            payload
        } else {
            part.payload
        };
        writer.substream(part.marker, bytes).unwrap();
    }
    writer.finish()
}

fn codes<'a>(rows: impl Iterator<Item = &'a [u8]>) -> Vec<u16> {
    rows.flat_map(|row| row.as_chunks::<2>().0.iter().copied())
        .map(u16::from_ne_bytes)
        .collect()
}

#[test]
fn padded_rgb10_writes_pq_and_hlg_and_preserves_signal_codes() {
    let models = common::ref_root().join("models");
    let encoder = Encoder::new(&models);
    let decoder = Decoder::new(&models);
    let (w, h) = (97, 65);
    let input = signal(w * h * 3, 0);
    let rgb = common::pixels::rgb_fixture(w as u32, h as u32, 10, input.clone());
    let params = EncodeParams::default();
    let untagged = encoder
        .encode_image(common::pixels::rgb_input(&rgb), params)
        .unwrap();
    let expected = common::pixels::image_codes(&decoder.decode_image(&untagged).unwrap());
    assert!(expected.iter().any(|&code| {
        let code = u32::from(code);
        ((code * 255 + 511) / 1023 * 1023 + 127) / 255 != code
    }));

    for (transfer, code, range, flags) in [
        (Transfer::Pq, 16, SignalRange::Full, 0xa0),
        (Transfer::Hlg(HlgMode::Scene), 18, SignalRange::Narrow, 0x20),
    ] {
        let format = rgb10(color(transfer, range));
        let buf =
            PixelBuf::from_samples(pad_rows(&input, w * 3, 9), w as u32 + 3, h as u32, &format)
                .unwrap()
                .with_hdr(hdr());
        let pixels = buf
            .crop_view(PixelRect::new(0, 0, w as u32, h as u32))
            .unwrap();
        let stream = encoder
            .encode_image(ImageView::from_primary(pixels), params)
            .unwrap();
        let wire = rdi_payload(code, 0, flags);
        assert!(
            stream == replace_rdi(&untagged, &wire),
            "{transfer:?} changed bytes outside RDI"
        );
        let image = decoder.decode_image(&stream).unwrap();
        let output = image.as_view().primary().into_packed().unwrap();
        assert_eq!(output.format(), &format);
        assert_eq!(output.hdr(), hdr());
        assert_eq!(
            output.origin().unwrap().cicp(),
            Some(Cicp::new(9, code, 0, flags == 0xa0))
        );
        assert_eq!(codes(output.rows()), expected);
    }
}

#[test]
fn padded_yuv10_preserves_pq_and_hlg_matrix_range_and_siting() {
    let models = common::ref_root().join("models");
    let encoder = Encoder::new(&models);
    let decoder = Decoder::new(&models);
    let (w, h) = (97usize, 65usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (y, u, v) = (signal(w * h, 0), signal(cw * ch, 1), signal(cw * ch, 2));
    let raw: Vec<u8> = [&y, &u, &v]
        .into_iter()
        .flat_map(|codes| codes.iter().copied().flat_map(u16::to_le_bytes))
        .collect();
    let yuv = zenjpegai::encoder::read_yuv("test_97x65_420_10bit.yuv", &raw).unwrap();
    let params = EncodeParams::default();
    let untagged = encoder
        .encode_image(ImageView::from_primary(yuv.as_view()), params)
        .unwrap();
    let expected_image = decoder.decode_image(&untagged).unwrap();
    let expected = expected_image.as_view().primary().into_planar().unwrap();
    let (y, u, v) = (pad_rows(&y, w, 1), pad_rows(&u, cw, 4), pad_rows(&v, cw, 3));
    let plane = |data, width, height, pad, role, div| {
        PlaneView::from_samples_strided(
            data,
            width as u32,
            height as u32,
            SampleStride(width + pad),
            PlaneFormat::new(role, SampleType::U16)
                .with_subsampling(div, div)
                .try_with_packing(BitPacking::U10_LSB)
                .unwrap(),
        )
        .unwrap()
    };
    let view = PlanarView::new(
        w as u32,
        h as u32,
        &[
            plane(&v, cw, ch, 3, PlaneRole::Cr, 2),
            plane(&y, w, h, 1, PlaneRole::Y, 1),
            plane(&u, cw, ch, 4, PlaneRole::Cb, 2),
        ],
    )
    .unwrap();

    for (transfer, code, range, siting, flags) in [
        (Transfer::Pq, 16, SignalRange::Narrow, ChromaSiting::Left, 0),
        (
            Transfer::Hlg(HlgMode::Scene),
            18,
            SignalRange::Full,
            ChromaSiting::Bottom,
            0xd0,
        ),
    ] {
        let active = color(transfer, range);
        let tagged = view
            .clone()
            .with_color(active.clone())
            .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
            .with_hdr(hdr());
        let err = encoder
            .encode_image(ImageView::from_primary(tagged.clone()), params)
            .unwrap_err();
        assert!(err.to_string().contains("requires chroma siting"));
        let tagged = tagged.with_chroma_siting(siting);
        let invalid = tagged
            .clone()
            .with_matrix_coefficients(MatrixCoefficients::BT709);
        let err = encoder
            .encode_image(ImageView::from_primary(invalid), params)
            .unwrap_err();
        assert!(err.to_string().contains("unsupported matrix"));

        let stream = encoder
            .encode_image(ImageView::from_primary(tagged.clone()), params)
            .unwrap();
        assert!(stream == replace_rdi(&untagged, &rdi_payload(code, 9, flags)));
        let image = decoder.decode_image(&stream).unwrap();
        let output = image.as_view().primary().into_planar().unwrap();
        assert_eq!(output.color(), Some(&active));
        assert_eq!(output.effective_range(), Some(range));
        assert_eq!(
            output.matrix_coefficients(),
            Some(MatrixCoefficients::BT2020_NCL)
        );
        assert_eq!(output.chroma_siting(), siting);
        assert_eq!(output.hdr(), hdr());
        assert_eq!(
            output.origin().unwrap().cicp(),
            Some(Cicp::new(9, code, 9, flags == 0xd0))
        );
        for (role, dims) in [
            (PlaneRole::Y, (w, h)),
            (PlaneRole::Cb, (cw, ch)),
            (PlaneRole::Cr, (cw, ch)),
        ] {
            let plane = output.plane_by_role(role).unwrap();
            assert_eq!((plane.width() as usize, plane.height() as usize), dims);
            assert_eq!(plane.format().packing(), BitPacking::U10_LSB);
            assert_eq!(
                codes(plane.rows()),
                codes(expected.plane_by_role(role).unwrap().rows())
            );
        }

        let map =
            QualityMap::from_roi_rects(&[(1, 1, 2, 2)], h.div_ceil(16), w.div_ceil(16)).unwrap();
        let (mapped, context, _) = encoder
            .encode_image_report(
                ImageView::from_primary(tagged),
                params,
                Some(&map),
                &enough::Unstoppable,
            )
            .unwrap();
        assert!(context.is_none());
        assert!(
            decoder
                .read_headers(&mapped)
                .unwrap()
                .picture
                .quality_map
                .is_some()
        );
        let cap = [Some(8), None];
        let (image, stats) = decoder
            .decode_image_stats(&mapped, cap, None, &enough::Unstoppable)
            .unwrap();
        let reference = Decoder::new(&models)
            .max_channels(cap[0], cap[1])
            .decode_image(&mapped)
            .unwrap();
        let reference = reference.as_view().primary().into_planar().unwrap();
        let progressive = image.as_view().primary().into_planar().unwrap();
        assert_eq!(progressive.color(), output.color());
        assert_eq!(progressive.origin(), output.origin());
        assert_eq!(progressive.hdr(), output.hdr());
        assert_eq!(progressive.effective_range(), output.effective_range());
        assert_eq!(
            progressive.matrix_coefficients(),
            output.matrix_coefficients()
        );
        assert_eq!(progressive.chroma_siting(), output.chroma_siting());
        assert!(!stats.total.is_zero());
        for role in [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr] {
            let samples = codes(reference.plane_by_role(role).unwrap().rows());
            let plane = progressive.plane_by_role(role).unwrap();
            assert_eq!(plane.format().packing(), BitPacking::U10_LSB);
            assert_eq!(codes(plane.rows()), samples);
        }
    }
}

#[test]
fn external_hdr_context_restores_reference_white_and_hlg_display_conditions() {
    let models = common::ref_root().join("models");
    let encoder = Encoder::new(&models);
    let decoder = Decoder::new(&models);
    let progressive_decoder = Decoder::new(&models).max_channels(None, Some(6));
    let stop = &enough::Unstoppable;
    for (raw_transfer, active_transfer) in [
        (Transfer::Pq, Transfer::Pq),
        (
            Transfer::Hlg(HlgMode::Scene),
            Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
        ),
    ] {
        let active = ColorSpace::rgb(
            Primaries::Bt2020,
            active_transfer,
            SignalRange::Full,
            AlphaMode::None,
            DiffuseWhite::new(203.0),
        );
        let buf =
            PixelBuf::from_samples(signal(64 * 64 * 3, 0), 64, 64, rgb10(active.clone())).unwrap();
        let input = ImageView::from_primary(buf.as_view());
        let params = EncodeParams::default();
        let error = encoder.encode_image(input.clone(), params).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("require encode_image_with_color_context")
        );
        let (stream, context) = encoder
            .encode_image_with_color_context(input.clone(), params, stop)
            .unwrap();
        assert_eq!(context.as_ref(), Some(&active));
        let (reported, reported_context, _) = encoder
            .encode_image_report(input, params, None, stop)
            .unwrap();
        assert_eq!(reported, stream);
        assert_eq!(reported_context, context);
        let raw = decoder.decode_image(&stream).unwrap();
        let restored = decoder
            .decode_image_with_color_context(&stream, context.as_ref(), stop)
            .unwrap();
        let raw = raw.as_view().primary().into_packed().unwrap();
        let restored = restored.as_view().primary().into_packed().unwrap();
        assert_eq!(
            raw.format().color(),
            &color(raw_transfer, SignalRange::Full)
        );
        assert_eq!(restored.format().color(), &active);
        assert_eq!(raw.origin(), restored.origin());
        assert!(raw.rows().eq(restored.rows()));
        let (progressive, stats) = progressive_decoder
            .decode_image_stats(&stream, [Some(8), None], context.as_ref(), stop)
            .unwrap();
        let expected = Decoder::new(&models)
            .max_channels(Some(8), Some(6))
            .decode_image(&stream)
            .unwrap();
        let expected = common::pixels::image_codes(&expected);
        let progressive = progressive.as_view().primary().into_packed().unwrap();
        assert_eq!(progressive.format(), restored.format());
        assert_eq!(progressive.origin(), restored.origin());
        assert_eq!(codes(progressive.rows()), expected);
        assert!(!progressive.rows().eq(restored.rows()));
        assert!(!stats.total.is_zero());
        let wrong = color(raw_transfer, SignalRange::Narrow);
        let error = decoder
            .decode_image_with_color_context(&stream, Some(&wrong), stop)
            .unwrap_err();
        assert!(error.to_string().contains("external HDR color conflicts"));
    }
}

#[cfg(feature = "zencodec")]
#[test]
fn adapter_job_metadata_writes_the_same_hdr_as_pixel_metadata() {
    use std::sync::Arc;
    use zencodec::Metadata;
    use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
    use zencodec::encode::{EncodeJob, Encoder as _, EncoderConfig};
    use zenjpegai::codec::{JpegAiDecoderConfig, JpegAiEncoderConfig};
    use zenjpegai::{Engine, model::ModelDir};
    use zenpixels::ColorOrigin;

    let root = common::ref_root().join("models");
    let models = Arc::new(ModelDir::new(root.clone()));
    let encoder = Encoder::new(&root);
    let config = JpegAiEncoderConfig::new(models.clone(), Engine::new());
    let decode = JpegAiDecoderConfig::new(models, Engine::new());
    let caps = JpegAiEncoderConfig::capabilities();
    assert!(caps.hdr() && caps.cicp() && caps.content_light_level() && caps.mastering_display());
    assert!(!caps.icc() && !caps.exif() && !caps.xmp());
    let (w, h) = (97, 65);
    for (transfer, code, range, full) in [
        (Transfer::Pq, 16, SignalRange::Full, true),
        (
            Transfer::Hlg(HlgMode::Scene),
            18,
            SignalRange::Narrow,
            false,
        ),
    ] {
        let cicp = Cicp::new(9, code, 0, full);
        let pixels = PixelBuf::from_samples(
            signal(w * h * 3, 0),
            w as u32,
            h as u32,
            rgb10(color(transfer, range)),
        )
        .unwrap();
        let with_hdr = pixels.as_view().with_hdr(hdr());
        let native = encoder
            .encode_image(
                ImageView::from_primary(with_hdr.clone()),
                EncodeParams::default(),
            )
            .unwrap();
        let meta = Metadata::none()
            .with_cicp(cicp)
            .with_mastering_display(MASTERING)
            .with_content_light_level(LIGHT);
        let untagged = pixels
            .as_view()
            .with_format(rgb10(ColorSpace::untagged(3, AlphaMode::None)))
            .unwrap();
        let from_yuv = ColorOrigin::from_cicp(Cicp::new(9, code, 9, full));
        let wrong_origin = ColorOrigin::from_cicp(Cicp::new(9, code, 9, !full));
        let split = pixels
            .as_view()
            .with_origin(&from_yuv)
            .with_hdr(HdrMetadata::new(Some(LIGHT), None));
        let encode = |pixels, metadata| {
            config
                .clone()
                .job()
                .with_unfiltered_metadata(metadata)
                .encoder()
                .unwrap()
                .encode(pixels)
        };
        for (input, meta) in [
            (pixels.as_view(), meta.clone()),
            (untagged.clone(), meta.clone()),
            (with_hdr.clone(), meta.clone()),
            (split, Metadata::none().with_mastering_display(MASTERING)),
        ] {
            let out = encode(input, meta).unwrap();
            assert!(
                out.data() == native,
                "adapter and native metadata differ, {} vs {} bytes",
                out.len(),
                native.len()
            );
        }
        let job = decode.clone().job();
        let probe = job.probe(&native).unwrap();
        let predicted = job.output_info(&native).unwrap();
        let output = job
            .decoder(std::borrow::Cow::Borrowed(&native), &[])
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(probe.source_color.cicp, Some(cicp));
        assert_eq!(probe.source_color.mastering_display, Some(MASTERING));
        assert_eq!(probe.source_color.content_light_level, Some(LIGHT));
        assert_eq!(output.pixels().format(), &predicted.native_format);
        assert_eq!(output.pixels().hdr(), hdr());

        let error = encode(
            with_hdr.clone(),
            Metadata::none().with_cicp(Cicp::new(9, code, 0, !full)),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("conflicts with active RGB color")
        );
        let error = encode(
            with_hdr.clone(),
            Metadata::none().with_content_light_level(ContentLightLevel::new(1234, 457)),
        )
        .unwrap_err();
        assert!(error.to_string().contains("content light level conflicts"));
        let mut other_mastering = MASTERING;
        other_mastering.max_luminance = 1000.0;
        let error = encode(
            with_hdr,
            Metadata::none().with_mastering_display(other_mastering),
        )
        .unwrap_err();
        assert!(error.to_string().contains("mastering display conflicts"));
        let error = encode(
            untagged.clone(),
            Metadata::none().with_cicp(Cicp::new(9, code, 9, full)),
        )
        .unwrap_err();
        assert!(error.to_string().contains("identity CICP matrix"));
        let error = encode(untagged.clone().with_origin(&wrong_origin), meta.clone()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("CICP origin conflicts with active color")
        );
        let error = encode(untagged, Metadata::none().with_content_light_level(LIGHT)).unwrap_err();
        assert!(error.to_string().contains("requires active color"));
        let error = encode(
            pixels.as_view(),
            Metadata::none().with_diffuse_white(DiffuseWhite::new(203.0).unwrap()),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("reference white requires encode_image_with_color_context")
        );
        let mut invalid = MASTERING;
        invalid.min_luminance = -1.0;
        let error = encode(
            pixels.as_view(),
            Metadata::none().with_mastering_display(invalid),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mastering display metadata is outside the RDI range")
        );
    }
}

#[test]
fn rate_matching_budgets_the_hdr_header_and_keeps_it_in_the_final_stream() {
    let encoder = Encoder::new(common::ref_root().join("models"));
    let buf = PixelBuf::from_samples(
        signal(64 * 64 * 3, 0),
        64,
        64,
        rgb10(color(Transfer::Pq, SignalRange::Full)),
    )
    .unwrap()
    .with_hdr(hdr());
    let (stream, matched) = encoder
        .encode_image_to_bpp_with(
            ImageView::from_primary(buf.as_view()),
            1.5,
            EncodeParams::default(),
            &enough::Unstoppable,
        )
        .unwrap();
    assert_eq!(
        Codestream::parse(&stream)
            .unwrap()
            .find(Marker::Rdi)
            .unwrap(),
        rdi_payload(16, 0, 0xa0)
    );
    assert_eq!(matched.bpp, (8 * stream.len()) as f64 / (64 * 64) as f64);
    let plain = encoder
        .encode_image(
            ImageView::from_primary(buf.as_view()),
            EncodeParams {
                model_id: matched.model_id,
                beta_displacement_log: [matched.beta_displacement_log; 2],
                ..EncodeParams::default()
            },
        )
        .unwrap();
    assert!(stream == plain);
}
