//! `zencodec` trait bridge (`src/codec.rs`) against real streams: the zencodec-driven decode
//! must produce exactly the same pixels as `Decoder::decode` directly, and the zencodec-driven
//! encode exactly the same bytes as `Encoder::encode`.
#![cfg(all(feature = "zencodec", feature = "reference-tests"))]

mod common;
use std::sync::Arc;

use common::{ref_root, vector_dir};
use zencodec::decode::{ColorAuthority, Decode, DecodeJob, DecoderConfig};
use zencodec::encode::{EncodeJob, Encoder as _, EncoderConfig as _, Fidelity};
use zencodec::errors::CategorizedError;
use zenjpegai::codec::{JpegAiDecoderConfig, JpegAiEncoderConfig};
use zenjpegai::container::{Codestream, CodestreamWriter, Marker};
use zenjpegai::header::{Cicp, Clli, RenderingInfo};
use zenjpegai::model::ModelDir;
use zenjpegai::nn::fast::Engine;
use zenjpegai::{EncodeLimits, EncodeParams};
use zenpixels::{AlphaMode, ColorSpace, PixelFormat, SampleLayout};

const UNTAGGED_RGB: ColorSpace = ColorSpace::untagged(3, AlphaMode::None);

#[test]
fn decode_matches_the_plain_api_bit_for_bit() {
    let stream = std::fs::read(vector_dir("img01_base_off_bpp050").join("stream.bits")).unwrap();

    let direct = zenjpegai::Decoder::new(ref_root().join("models"));
    let want = direct.decode_image(&stream).unwrap();
    let want = want.as_view().primary().into_packed().unwrap();
    let models: Arc<dyn zenjpegai::model::ModelSource + Send + Sync> =
        Arc::new(ModelDir::new(ref_root().join("models")));
    let config = JpegAiDecoderConfig::new(models, Engine::new());
    let job = config.clone().job();
    let info = job.probe(&stream).unwrap();
    let predicted = job.output_info(&stream).unwrap();
    assert_eq!((info.width, info.height), (want.width(), want.height()));

    let job = config.job();
    let output = job
        .decoder(std::borrow::Cow::Borrowed(stream.as_slice()), &[])
        .unwrap()
        .decode()
        .unwrap();
    let pixels = output.pixels();
    assert_eq!(
        predicted.native_format,
        PixelFormat::new_const(SampleLayout::RGB8, UNTAGGED_RGB)
    );
    assert_eq!(pixels.format(), &predicted.native_format);
    assert_eq!(pixels.width(), want.width());
    assert_eq!(pixels.height(), want.height());

    assert_eq!(want.format().layout().effective_bits(), 8);
    assert!(pixels.rows().eq(want.rows()));
}

#[test]
fn rgb10_output_info_matches_cropped_decode_and_signaled_color() {
    use zenpixels::{BitPacking, Cicp as PixelCicp, ContentLightLevel};

    let encoder = zenjpegai::Encoder::new(ref_root().join("models"));
    let input = common::pixels::rgb_fixture(
        97,
        65,
        10,
        (0..97 * 65 * 3).map(|i| ((i * 97) % 1024) as u16).collect(),
    );
    let stream = encoder
        .encode_image(
            common::pixels::rgb_input(&input),
            EncodeParams {
                diff_display: (5, 3),
                ..EncodeParams::default()
            },
        )
        .unwrap();

    let parsed = Codestream::parse(&stream).unwrap();
    let mut writer = CodestreamWriter::new();
    for part in parsed.substreams {
        if part.marker != Marker::Rdi {
            writer.substream(part.marker, part.payload).unwrap();
        }
    }
    let tag = Cicp {
        colour_primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 9,
        full_range: false,
        chroma420_sample_loc_type: 0,
    };
    let rendering = RenderingInfo {
        cicp: Some(tag),
        clli: Some(Clli {
            max_content_light_level: 1000,
            max_frame_average_light_level: 400,
        }),
        ..RenderingInfo::default()
    };
    writer
        .substream(Marker::Rdi, &rendering.write().unwrap())
        .unwrap();
    let tagged = writer.finish();
    let config = JpegAiDecoderConfig::new(models(), Engine::new());
    let rgb10 = SampleLayout::RGB16
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    let mut decoded = Vec::new();
    for (data, cicp) in [
        (stream.as_slice(), None),
        (tagged.as_slice(), Some(PixelCicp::BT2100_PQ_YCBCR_LIMITED)),
    ] {
        let job = config.clone().job();
        let predicted = job.output_info(data).unwrap();
        assert_eq!(predicted.native_format.layout(), rgb10);
        assert_eq!((predicted.width, predicted.height), (92, 62));
        let probe = job.probe(data).unwrap();
        assert_eq!((probe.width, probe.height), (97, 65));
        assert_eq!(probe.source_color.bit_depth, Some(10));
        assert_eq!(probe.source_color.cicp, cicp);
        let output = job
            .decoder(std::borrow::Cow::Borrowed(data), &[])
            .unwrap()
            .decode()
            .unwrap();
        let pixels = output.pixels();
        assert_eq!(pixels.format(), &predicted.native_format);
        assert_eq!(pixels.size(), (92, 62));
        assert_eq!((output.info().width, output.info().height), (92, 62));
        assert_eq!(output.info().source_color, probe.source_color);
        assert_eq!(pixels.origin().and_then(zenpixels::ColorOrigin::cicp), cicp);
        if cicp.is_some() {
            assert_eq!(probe.source_color.color_authority, ColorAuthority::Cicp);
            assert_eq!(
                pixels.format().color().project_cicp().unwrap(),
                PixelCicp::new(9, 16, 0, false)
            );
            assert_eq!(
                pixels.hdr_ref().unwrap().content_light_level,
                Some(ContentLightLevel::new(1000, 400))
            );
            assert_eq!(
                probe.source_color.content_light_level,
                pixels.hdr_ref().unwrap().content_light_level
            );
        } else {
            assert_eq!(pixels.format().color(), &UNTAGGED_RGB);
            assert!(JpegAiDecoderConfig::supported_pixel_formats().contains(pixels.format()));
        }
        decoded.push(pixels.rows().flatten().copied().collect::<Vec<_>>());
    }
    assert_eq!(decoded[0], decoded[1]);
}

#[test]
fn yuv_is_probeable_but_rgb_adapter_refuses_it_before_model_load() {
    use zencodec::errors::{ErrorCategory, ImageError, UnsupportedImageKind};

    let stream =
        std::fs::read(vector_dir("img30yuv420b10_base_off_bpp050").join("stream.bits")).unwrap();
    let job = JpegAiDecoderConfig::default().job();
    assert_eq!(job.probe(&stream).unwrap().source_color.bit_depth, Some(10));
    let expected = ErrorCategory::Image(ImageError::Unsupported(UnsupportedImageKind::Feature));
    assert_eq!(job.output_info(&stream).unwrap_err().category(), expected);
    let err = job
        .decoder(std::borrow::Cow::Borrowed(&stream), &[])
        .err()
        .unwrap();
    assert_eq!(err.category(), expected);
}

#[test]
fn advertised_rgb_encodings_preserve_the_expected_precision() {
    use zenpixels::{PixelBuf, SampleType};

    let formats = JpegAiEncoderConfig::supported_pixel_formats();
    let mut precision: Vec<_> = formats
        .iter()
        .map(|f| (f.layout().sample().bits(), f.layout().effective_bits()))
        .collect();
    precision.sort_unstable();
    assert_eq!(
        precision,
        [
            (8, 8),
            (8, 8),
            (16, 8),
            (16, 8),
            (16, 10),
            (16, 10),
            (16, 10),
            (16, 10),
            (16, 10),
            (16, 10),
        ]
    );

    let (width, height) = (64, 64);
    let encoder = zenjpegai::Encoder::new(ref_root().join("models"));
    let config = JpegAiEncoderConfig::new(models(), Engine::new());
    for format in formats {
        let bit_depth = format.layout().effective_bits();
        let mask = (1u32 << bit_depth) - 1;
        let data: Vec<u16> = (0..width * height * 3)
            .map(|i| ((i * 97) & mask) as u16)
            .collect();
        let pixels = if format.layout().sample() == SampleType::U8 {
            PixelBuf::from_samples(
                data.iter().map(|&v| v as u8).collect(),
                width,
                height,
                format,
            )
        } else {
            PixelBuf::from_samples(data.clone(), width, height, format)
        }
        .unwrap();
        let untagged = common::pixels::rgb_fixture(width, height, bit_depth, data);
        let expected = encoder
            .encode_image(
                common::pixels::rgb_input(&untagged),
                EncodeParams::default(),
            )
            .unwrap();
        let output = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(pixels.as_view())
            .unwrap();
        let expected = if let Ok(tag) = format.color().project_cicp() {
            let flags = if tag.full_range { 0xa0 } else { 0x20 };
            let rdi = [
                0x80,
                tag.color_primaries,
                tag.transfer_characteristics,
                0,
                flags,
            ];
            let mut writer = CodestreamWriter::new();
            for part in Codestream::parse(&expected).unwrap().substreams {
                let payload = if part.marker == Marker::Rdi {
                    &rdi
                } else {
                    part.payload
                };
                writer.substream(part.marker, payload).unwrap();
            }
            writer.finish()
        } else {
            expected
        };
        assert_eq!(output.as_ref(), expected, "{format:?}");
    }
}

/// `estimate_decode_resources` should at least be in the right ballpark of the calibrated
/// `Decoder::estimate_memory` for the same stream (see `src/codec.rs`'s second documented
/// mismatch — it cannot call the calibrated model directly, so this only checks order of
/// magnitude, not tight agreement).
#[test]
fn resource_estimate_is_same_order_of_magnitude_as_the_calibrated_one() {
    let stream = std::fs::read(vector_dir("img01_base_off_bpp050").join("stream.bits")).unwrap();
    let direct = zenjpegai::Decoder::new(ref_root().join("models"));
    let calibrated = direct.estimate_memory(&stream).unwrap();

    let models: Arc<dyn zenjpegai::model::ModelSource + Send + Sync> =
        Arc::new(ModelDir::new(ref_root().join("models")));
    let config = JpegAiDecoderConfig::new(models, Engine::new());
    let image = zencodec::estimate::ImageCharacteristics::new(
        2096,
        1400,
        zenpixels::PixelFormat::RGB8_SRGB,
    );
    let compute = zencodec::estimate::ComputeEnvironment::conservative();
    let est = config.estimate_decode_resources(&image, &compute);
    let structural = est.peak_memory_bytes_est().unwrap();
    let calibrated_live = calibrated.live_bytes;
    let ratio = structural as f64 / calibrated_live as f64;
    assert!(
        (0.1..10.0).contains(&ratio),
        "structural estimate {structural} vs calibrated {calibrated_live} (ratio {ratio})"
    );
}

// ===========================================================================
// Encode side
// ===========================================================================

fn models() -> Arc<dyn zenjpegai::model::ModelSource + Send + Sync> {
    Arc::new(ModelDir::new(ref_root().join("models")))
}

/// Decode `img01_base_off_bpp050` once and hand its 8-bit interleaved RGB bytes back — the
/// encode source every test below shares, so no PNG reader is needed.
fn decoded_rgb8() -> zenpixels::ImageBuf {
    let stream = std::fs::read(vector_dir("img01_base_off_bpp050").join("stream.bits")).unwrap();
    let img = zenjpegai::Decoder::new(ref_root().join("models"))
        .decode_image(&stream)
        .unwrap();
    assert_eq!(rgb8_view(&img).format().layout().effective_bits(), 8);
    img
}

fn rgb8_view(img: &zenpixels::ImageBuf) -> zenpixels::PixelView<'_> {
    img.as_view().primary().into_packed().unwrap()
}

/// The E9 gate: the trait path encodes byte-for-byte what `Encoder::encode` does.
#[test]
fn encode_matches_the_plain_api_byte_for_byte() {
    let img = decoded_rgb8();
    let params = EncodeParams::default();

    let direct = zenjpegai::Encoder::new(ref_root().join("models"))
        .encode_image(img.as_view(), params)
        .unwrap();

    let out = JpegAiEncoderConfig::new(models(), Engine::new())
        .params(params)
        .job()
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap();
    assert_eq!(out.data(), direct.as_slice());
    // JPEG AI codestream: JPEG XS-style SOC/SOT markers 0xFF80 / 0xFF82.
    assert_eq!(&out.data()[..4], &[0xFF, 0x80, 0xFF, 0x82]);
}

/// `with_generic_quality` selects the rate matcher: the trait path must then return what
/// `Encoder::encode_to_bpp` returns, and surface the search's choice as a `RateMatch`
/// extension.
#[test]
fn rate_matched_encode_matches_the_plain_api() {
    let img = decoded_rgb8();
    let params = EncodeParams::default();

    let (direct, matched) = zenjpegai::Encoder::new(ref_root().join("models"))
        .encode_image_to_bpp(img.as_view(), 0.5, params)
        .unwrap();

    let config = JpegAiEncoderConfig::new(models(), Engine::new())
        .params(params)
        .with_fidelity(Fidelity::codec_quality(50.0)); // 50 / 100 = 0.5 bpp
    assert_eq!(
        config.resolved_target_fidelity(),
        Some(Fidelity::codec_quality(50.0))
    );
    let out = config
        .job()
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap();
    assert_eq!(out.data(), direct.as_slice());
    let reported = out
        .extensions()
        .get::<zenjpegai::encoder::RateMatch>()
        .unwrap();
    assert_eq!(*reported, matched);
}

/// The adapter must preserve 10-bit codes in u16 storage, matching the direct encoder.
#[test]
fn encode_rgb10_matches_the_plain_api() {
    let img = decoded_rgb8();
    let samples = common::pixels::image_codes(&img)
        .into_iter()
        .map(|v| (v << 2) | 1)
        .collect();
    let input = common::pixels::rgb_fixture(img.width(), img.height(), 10, samples);
    let params = EncodeParams::default();
    let direct = zenjpegai::Encoder::new(ref_root().join("models"))
        .encode_image(common::pixels::rgb_input(&input), params)
        .unwrap();
    let out = JpegAiEncoderConfig::new(models(), Engine::new())
        .params(params)
        .job()
        .encoder()
        .unwrap()
        .encode(input.as_view())
        .unwrap();
    assert_eq!(out.data(), direct.as_slice());
}

/// A stop token that is already cancelled aborts the encode as `Stopped` — the same
/// `enough` mechanism the decode side uses.
#[test]
fn stop_token_cancels_encode() {
    struct Cancelled;
    impl enough::Stop for Cancelled {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }

    let img = decoded_rgb8();
    let err = JpegAiEncoderConfig::new(models(), Engine::new())
        .job()
        .with_pulse(zencodec::SharedPulse::new(
            zencodec::how_far::StopOnly::new(Cancelled),
        ))
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap_err();
    assert_eq!(
        err.category(),
        zencodec::ErrorCategory::Stopped(enough::StopReason::Cancelled)
    );
}

/// `with_limits` layers a per-job check on top of the config's: `max_pixels` below the
/// source refuses before any model work, `max_output_bytes` below the coded size refuses
/// after it, and generous limits leave the bytes alone.
#[test]
fn encode_job_limits_are_enforced() {
    let img = decoded_rgb8();
    let pixels = u64::from(img.width()) * u64::from(img.height());
    let config = JpegAiEncoderConfig::new(models(), Engine::new());

    let err = config
        .clone()
        .job()
        .with_limits(zencodec::ResourceLimits::none().with_max_pixels(pixels - 1))
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap_err();
    assert_eq!(
        err.category(),
        zencodec::ErrorCategory::Resource(zencodec::errors::ResourceError::Limits(
            zencodec::errors::LimitKind::Pixels
        ))
    );

    // Smaller than any valid codestream → refused after coding.
    let err = config
        .clone()
        .job()
        .with_limits(zencodec::ResourceLimits::none().with_max_output(64))
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap_err();
    assert_eq!(
        err.category(),
        zencodec::ErrorCategory::Resource(zencodec::errors::ResourceError::Limits(
            zencodec::errors::LimitKind::OutputSize
        ))
    );

    // Generous limits are a pass-through.
    let direct = zenjpegai::Encoder::new(ref_root().join("models"))
        .encode_image(img.as_view(), EncodeParams::default())
        .unwrap();
    let out = config
        .job()
        .with_limits(
            zencodec::ResourceLimits::none()
                .with_max_pixels(pixels)
                .with_max_output(u64::MAX),
        )
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap();
    assert_eq!(out.data(), direct.as_slice());
}

/// The config's own `EncodeLimits` bake into the shared `Encoder` and refuse on their own.
#[test]
fn encode_config_limits_are_enforced() {
    let img = decoded_rgb8();
    let config = JpegAiEncoderConfig::with_limits(
        models(),
        Engine::new(),
        EncodeLimits::none().with_max_pixels(1024),
    );
    let err = config
        .job()
        .encoder()
        .unwrap()
        .encode(rgb8_view(&img))
        .unwrap_err();
    assert_eq!(
        err.category(),
        zencodec::ErrorCategory::Resource(zencodec::errors::ResourceError::Limits(
            zencodec::errors::LimitKind::Pixels
        ))
    );
}

/// Refuse unsupported channel layouts, narrow sRGB and HDR outside 10-bit storage.
#[test]
fn encode_refuses_unsupported_descriptors() {
    use zenpixels::PixelFormat;
    let config = JpegAiEncoderConfig::new(models(), Engine::new());
    for format in [
        PixelFormat::GRAY8_SRGB,
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGB8_SRGB
            .with_range(zenpixels::SignalRange::Narrow)
            .unwrap(),
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB16_SRGB,
    ] {
        // `PixelBuf` (not a raw `Vec<u8>`) so 16-bit formats pass its alignment check.
        let buf = zenpixels::PixelBuf::new(8, 8, format.clone()).unwrap();
        let pixels = buf.as_view();
        let err = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(pixels)
            .unwrap_err();
        assert_eq!(
            err.category(),
            zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Unsupported(
                zencodec::UnsupportedOperation::PixelFormat
            )),
            "{format:?}"
        );
    }
}

/// `estimate_encode_resources` reports the calibrated [`estimate_encode_memory`] model
/// verbatim (E8's live-vs-pool split maps onto est vs max).
#[test]
fn encode_resource_estimate_is_the_calibrated_model() {
    let img = decoded_rgb8();
    let image = zencodec::estimate::ImageCharacteristics::new(
        img.width(),
        img.height(),
        zenpixels::PixelFormat::RGB8_SRGB,
    );
    let compute = zencodec::estimate::ComputeEnvironment::conservative();
    let calibrated = zenjpegai::estimate_encode_memory(
        u64::from(img.width()),
        u64::from(img.height()),
        zenjpegai::header::OperatingPoint::Bop,
        false,
    );

    let est = JpegAiEncoderConfig::new(models(), Engine::new())
        .estimate_encode_resources(&image, &compute);
    assert_eq!(est.peak_memory_bytes_est(), Some(calibrated.live_bytes));
    assert_eq!(
        est.peak_memory_bytes_max(),
        Some(calibrated.live_bytes + calibrated.pool_bytes)
    );

    // A rate-matched encode estimates the rate-matched model and a much larger wall time.
    let est_rm = JpegAiEncoderConfig::new(models(), Engine::new())
        .target_bpp(Some(0.5))
        .estimate_encode_resources(&image, &compute);
    let calibrated_rm = zenjpegai::estimate_encode_memory(
        u64::from(img.width()),
        u64::from(img.height()),
        zenjpegai::header::OperatingPoint::Bop,
        true,
    );
    assert_eq!(
        est_rm.peak_memory_bytes_est(),
        Some(calibrated_rm.live_bytes)
    );
    assert!(est_rm.wall_ms().unwrap() > est.wall_ms().unwrap());
}
