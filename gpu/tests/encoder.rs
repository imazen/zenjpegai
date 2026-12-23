//! `GpuEncoder` (GPU analysis + CPU entropy) against the all-CPU `Encoder`: both produce a
//! valid stream, and their decoded pictures agree within the tolerance the GPU analysis
//! transform adds (`analysis_matches_cpu`, amplified through synthesis — not bit-exact).
#![cfg(feature = "gpu-tests")]

mod common;
use common::pixels::{image_codes, rgb_fixture, rgb_input};
use common::{context_arc, models_dir};
use zenjpegai::encoder::{EncodeParams, Encoder};
use zenjpegai::header::OperatingPoint;
use zenjpegai::model::ModelDir;
use zenjpegai::zenpixels::{ImageView, PixelBuf};
use zenjpegai::{Decoder, Engine};
use zenjpegai_gpu::GpuEncoder;

/// A deterministic small RGB picture (a smooth ramp, so codec error is exercised too).
fn source(w: u32, h: u32) -> PixelBuf {
    rgb_fixture(
        w,
        h,
        8,
        (0..w * h * 3)
            .map(|i| ((i / 3 + i % 3 * 64) % 256) as u16)
            .collect(),
    )
}

fn decode_rgb(stream: &[u8]) -> Vec<u16> {
    let image = Decoder::new(models_dir()).decode_image(stream).unwrap();
    assert!(image.as_view().primary().into_packed().is_some());
    image_codes(&image)
}

#[test]
fn gpu_encode_matches_cpu_encode() {
    let _ = Engine::new();
    let src = source(128, 96);
    let params = EncodeParams {
        model_id: 1,
        op: OperatingPoint::Bop,
        ..EncodeParams::default()
    };

    let cpu = Encoder::new(models_dir());
    let gpu = GpuEncoder::new(
        context_arc(),
        Encoder::new(models_dir()),
        Box::new(ModelDir::new(models_dir())),
    );

    let s_cpu = cpu.encode_image(rgb_input(&src), params).unwrap();
    let s_gpu = gpu.encode_image(rgb_input(&src), params).unwrap();

    // Both are conformant streams (the GPU one decodes at all).
    let (a, b) = (decode_rgb(&s_cpu), decode_rgb(&s_gpu));
    assert_eq!(a.len(), b.len());
    let (differing, worst) = a.iter().zip(&b).fold((0usize, 0u32), |(n, m), (x, y)| {
        let d = x.abs_diff(*y) as u32;
        (n + (d > 0) as usize, m.max(d))
    });
    println!(
        "gpu_encode vs cpu_encode: {differing}/{} samples differ, worst {worst}",
        a.len()
    );
    // GPU analysis ~3e-3 in [0,1] feeds the same CPU entropy path; the decoded
    // 8-bit reconstruction can move a few steps. Loose bound, measured on llvmpipe.
    assert!(worst <= 24, "worst {worst} over the gpu-analysis bound");
    assert!(
        differing < a.len() / 3,
        "{differing} samples differ — more than a small bound"
    );
}

/// `encode_image` on a planar YUV input keeps the source's `colour_transform_idx`/`s_ver`/`s_hor`
/// (the `encode_latents_with` fix): the GPU stream's header matches the CPU encode's, and the
/// decoded pictures agree within the GPU analysis bound.
#[test]
fn gpu_encode_yuv_source_matches_cpu() {
    let _ = Engine::new();
    let vecroot = std::env::var_os("ZENJPEGAI_VECTORS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/mnt/v/output/zenjpegai/reference/vectors"));
    let raw = std::fs::read(vecroot.join("_inputs/img30_560x888_8bit_444.yuv")).unwrap();
    let src = zenjpegai::encoder::read_yuv("img30_560x888_8bit_444.yuv", &raw).unwrap();
    let view = ImageView::from_primary(src.as_view());
    let params = EncodeParams {
        model_id: 1,
        op: OperatingPoint::Bop,
        ..EncodeParams::default()
    };
    let cpu = Encoder::new(models_dir());
    let gpu = GpuEncoder::new(
        context_arc(),
        Encoder::new(models_dir()),
        Box::new(ModelDir::new(models_dir())),
    );
    let s_cpu = cpu.encode_image(view.clone(), params).unwrap();
    let s_gpu = gpu.encode_image(view, params).unwrap();
    // Both headers must preserve the planar source and its subsampling.
    let decoder = Decoder::new(models_dir());
    let pic = |stream: &[u8]| {
        let image = decoder.decode_image(stream).unwrap();
        let planes = image.as_view().primary().into_planar().unwrap();
        assert_eq!(planes.size(), (560, 888));
        assert!(
            planes
                .planes()
                .iter()
                .all(|p| p.format().subsampling_divisors() == (1, 1))
        );
        image_codes(&image)
    };
    let (a, b) = (pic(&s_cpu), pic(&s_gpu));
    assert_eq!(a.len(), b.len());
    let (differing, worst) = a.iter().zip(&b).fold((0usize, 0u32), |(n, m), (x, y)| {
        let d = x.abs_diff(*y) as u32;
        (n + (d > 0) as usize, m.max(d))
    });
    println!(
        "gpu_encode(yuv444) vs cpu_encode: {differing}/{} differ, worst {worst}",
        a.len()
    );
    assert!(
        worst <= 24,
        "worst {worst} — the Yuv header is wrong if this is ~244"
    );
    assert!(
        differing < a.len() / 3,
        "{differing} differ — header mismatch, not the analysis gap"
    );
}

#[test]
fn gpu_host_rgb10_carries_pq_and_hlg() {
    use zenjpegai::zenpixels::{
        BitPacking, Cicp, ColorSpace, ContentLightLevel, HdrMetadata, MasteringDisplay,
        PixelFormat, Primaries, SampleLayout, Transfer,
    };
    use zenjpegai_gpu::{GpuDecoder, GpuOut};

    let gpu = GpuEncoder::new(
        context_arc(),
        Encoder::new(models_dir()),
        Box::new(ModelDir::new(models_dir())),
    );
    let decoder = GpuDecoder::new(context_arc(), Box::new(ModelDir::new(models_dir())));
    let layout = SampleLayout::RGB16
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    let hdr = HdrMetadata::new(
        Some(ContentLightLevel::new(1000, 400)),
        Some(MasteringDisplay::HDR10_REFERENCE),
    );
    for transfer in [16, 18] {
        let cicp = Cicp::new(9, transfer, 0, true);
        let color = ColorSpace::rgb_full(Primaries::Bt2020, Transfer::from_cicp(transfer).unwrap());
        let format = PixelFormat::new_const(layout, color);
        let pixels = PixelBuf::from_samples(
            (0..64 * 64 * 3).map(|i| (i * 97 % 1024) as u16).collect(),
            64,
            64,
            &format,
        )
        .unwrap()
        .with_hdr(hdr.clone());
        let stream = gpu
            .encode_image(rgb_input(&pixels), EncodeParams::default())
            .unwrap();
        let quantized = decoder
            .decode_to_gpu_with(&stream, GpuOut::Quantized)
            .unwrap();
        let (quantized, _) = pollster::block_on(decoder.finish_image(quantized)).unwrap();
        let planes = decoder.decode_to_gpu(&stream).unwrap();
        let (planes, _) = pollster::block_on(decoder.finish_image(planes)).unwrap();
        for image in [&quantized, &planes] {
            let output = image.as_view().primary().into_packed().unwrap();
            assert_eq!(output.format(), &format);
            assert_eq!(output.origin().unwrap().cicp(), Some(cicp));
            assert_eq!(output.hdr(), hdr);
        }
        let quantized = image_codes(&quantized);
        let reference = image_codes(&planes);
        assert_eq!(quantized.len(), reference.len());
        assert!(
            quantized
                .into_iter()
                .zip(reference)
                .all(|(a, b)| a.abs_diff(b) <= 1)
        );
    }
}
