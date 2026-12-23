#![allow(dead_code)]

use zenjpegai::zenpixels::{
    AlphaMode, BitPacking, ColorSpace, ImageBuf, ImageSignalView, ImageView, PixelBuf, PixelFormat,
    SampleLayout, SampleType,
};

pub fn rgb_fixture(width: u32, height: u32, depth: u8, codes: Vec<u16>) -> PixelBuf {
    let untagged = ColorSpace::untagged(3, AlphaMode::None);
    if depth == 8 {
        PixelBuf::from_samples(
            codes
                .into_iter()
                .map(|code| u8::try_from(code).unwrap())
                .collect(),
            width,
            height,
            PixelFormat::new_const(SampleLayout::RGB8, untagged),
        )
    } else {
        let layout = if depth == 10 {
            SampleLayout::RGB16
                .try_with_packing(BitPacking::U10_LSB)
                .unwrap()
        } else {
            assert_eq!(depth, 16);
            SampleLayout::RGB16
        };
        PixelBuf::from_samples(
            codes,
            width,
            height,
            PixelFormat::new_const(layout, untagged),
        )
    }
    .unwrap()
}

pub fn sample_codes<'a>(storage: SampleType, rows: impl Iterator<Item = &'a [u8]>) -> Vec<u16> {
    match storage {
        SampleType::U8 => rows.flatten().copied().map(u16::from).collect(),
        SampleType::U16 => rows
            .flat_map(|row| row.as_chunks::<2>().0)
            .copied()
            .map(u16::from_ne_bytes)
            .collect(),
        _ => panic!("unexpected sample type {storage:?}"),
    }
}

pub fn image_codes(image: &ImageBuf) -> Vec<u16> {
    match image.as_view().primary() {
        ImageSignalView::Packed(pixels) => {
            sample_codes(pixels.format().layout().sample(), pixels.rows())
        }
        ImageSignalView::Planar(planes) => planes
            .planes()
            .iter()
            .flat_map(|plane| sample_codes(plane.format().sample(), plane.rows()))
            .collect(),
    }
}

pub fn rgb_input(pixels: &PixelBuf) -> ImageView<'_> {
    ImageView::from_primary(pixels.as_view())
}

pub fn pixel_codes(pixels: &PixelBuf) -> Vec<u16> {
    sample_codes(pixels.format().layout().sample(), pixels.as_view().rows())
}
