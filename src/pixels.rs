//! Storage conventions shared by the native image input and output.

use alloc::vec::Vec;
use zenpixels::{
    BitPacking, ChannelOrder, ColorSpace, Orientation, PixelView, Primaries, SampleLayout,
    SampleType, SignalRange, Transfer,
};

use crate::error::{Error, Result};
use crate::header::BIT_DEPTHS;

pub(crate) const IMAGE_ALLOCATION_FAILURE: &str = "cannot allocate image samples";

pub(crate) const fn rgb16_lsb_layout(bits: u8) -> SampleLayout {
    let Some(packing) = BitPacking::lsb(bits) else {
        panic!("invalid RGB sample precision");
    };
    match SampleLayout::RGB16.try_with_packing(packing) {
        Ok(layout) => layout,
        Err(_) => panic!("invalid packed RGB layout"),
    }
}

/// Read unsigned scalar codes in native byte order. LSB packing leaves the
/// high bits outside the sample; ignore them as zenpixels specifies.
pub(crate) fn codes(row: &[u8], storage: SampleType, mask: u16) -> impl Iterator<Item = u16> + '_ {
    let (bytes, words) = match storage {
        SampleType::U8 => (row, &[][..]),
        _ => (&[][..], row.as_chunks::<2>().0),
    };
    bytes.iter().map(move |&byte| u16::from(byte) & mask).chain(
        words
            .iter()
            .map(move |&word| u16::from_ne_bytes(word) & mask),
    )
}

pub(crate) fn rgb_codes(
    row: &[u8],
    storage: SampleType,
    mask: u16,
) -> impl Iterator<Item = [u16; 3]> + '_ {
    let (bytes, words) = match storage {
        SampleType::U8 => (row.as_chunks::<3>().0, &[][..]),
        _ => (&[][..], row.as_chunks::<6>().0),
    };
    bytes
        .iter()
        .map(move |rgb| rgb.map(|v| u16::from(v) & mask))
        .chain(words.iter().map(move |&[r0, r1, g0, g1, b0, b1]| {
            [[r0, r1], [g0, g1], [b0, b1]].map(|word| u16::from_ne_bytes(word) & mask)
        }))
}

pub(crate) fn code_depth(storage: SampleType, packing: BitPacking) -> Result<u8> {
    let depth = match (storage, packing) {
        (SampleType::U8 | SampleType::U16, BitPacking::Full) => storage.bits(),
        (SampleType::U8 | SampleType::U16, BitPacking::Lsb { bits }) => bits.get(),
        _ => {
            return Err(Error::Unsupported(
                "expected full-width or LSB-packed unsigned 8- or 16-bit samples",
            ));
        }
    };
    if !BIT_DEPTHS.contains(&depth) {
        return Err(Error::Unsupported("sample precision cannot be signaled"));
    }
    Ok(depth)
}

pub(crate) fn sample_vec<T>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::LimitExceeded(IMAGE_ALLOCATION_FAILURE))?;
    Ok(data)
}

pub(crate) fn sample_packing(storage: SampleType, depth: u8) -> Result<BitPacking> {
    if depth == storage.bits() {
        Ok(BitPacking::Full)
    } else {
        BitPacking::lsb(depth).ok_or(Error::InvalidData("invalid sample precision"))
    }
}

/// Validate the RGB contract shared by the native encoder and its adapter.
pub(crate) fn rgb_code_depth(pixels: &PixelView<'_>) -> Result<u8> {
    let format = pixels.format();
    let layout = format.layout();
    let color_ok = matches!(
        format.color(),
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Srgb,
            range: SignalRange::Full,
            ..
        } | ColorSpace::Untagged { .. }
    );
    if layout.order() != ChannelOrder::Rgb || !color_ok {
        return Err(Error::Unsupported(
            "expected full-range sRGB or untagged RGB",
        ));
    }
    if pixels.hdr_ref().is_some()
        || pixels.origin().is_some_and(|origin| {
            origin.icc().is_some()
                || origin
                    .cicp()
                    .is_some_and(|cicp| cicp != zenpixels::Cicp::SRGB)
        })
    {
        return Err(Error::Unsupported("RGB color signaling cannot be encoded"));
    }
    if pixels.orientation() != Orientation::Identity {
        return Err(Error::Unsupported("pending RGB orientation"));
    }
    code_depth(layout.sample(), layout.packing())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::{Cicp, ColorOrigin, PixelFormat, SampleLayout};

    #[test]
    fn rgb_input_rejects_msb_packing_and_conflicting_color() {
        let samples = [0u16; 6];
        let layout = SampleLayout::RGB16
            .try_with_packing(BitPacking::P010)
            .unwrap();
        let format = PixelFormat::RGB16_SRGB.with_layout(layout).unwrap();
        let pixels = PixelView::from_samples(&samples, 2, 1, format).unwrap();
        assert!(rgb_code_depth(&pixels).is_err());

        let pixels = PixelView::from_samples(&samples, 2, 1, PixelFormat::RGB16_SRGB)
            .unwrap()
            .with_origin_owned(ColorOrigin::from_cicp(Cicp::DISPLAY_P3));
        assert!(rgb_code_depth(&pixels).is_err());
    }
}
