//! Storage conventions shared by the native image input and output.

use alloc::vec::Vec;
use zenpixels::{
    AlphaMode, BitPacking, ChannelOrder, Cicp, ColorSpace, HlgMode, Orientation, PixelView,
    SampleLayout, SampleType, Transfer,
};

use crate::error::{Error, Result};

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
    if !matches!(depth, 8 | 10) {
        return Err(Error::Unsupported(
            "JPEG AI image encoding supports 8- and 10-bit samples",
        ));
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

/// Check packed RGB storage independently of its color interpretation.
pub(crate) fn rgb_code_depth(pixels: &PixelView<'_>) -> Result<u8> {
    let layout = pixels.format().layout();
    if layout.order() != ChannelOrder::Rgb {
        return Err(Error::Unsupported("expected interleaved RGB"));
    }
    if pixels.orientation() != Orientation::Identity {
        return Err(Error::Unsupported("pending RGB orientation"));
    }
    code_depth(layout.sample(), layout.packing())
}

/// CICP describes the transmitted HLG signal. Display conditions and reference white
/// require an explicit color context when present on the caller's descriptor.
pub(crate) fn hdr_cicp(color: &ColorSpace) -> Result<Cicp> {
    let ColorSpace::Rgb {
        primaries,
        transfer,
        range,
        alpha: AlphaMode::None,
        ..
    } = *color
    else {
        return Err(Error::Unsupported("expected RGB HDR color description"));
    };
    if !transfer.is_hdr() {
        return Err(Error::Unsupported("expected a PQ or HLG transfer"));
    }
    let transfer = match transfer {
        Transfer::Hlg(_) => Transfer::Hlg(HlgMode::Scene),
        _ => transfer,
    };
    ColorSpace::rgb(primaries, transfer, range, AlphaMode::None, None)
        .project_cicp()
        .map_err(|_| Error::Unsupported("HDR color description is not representable in CICP"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::{PixelFormat, SampleLayout};

    #[test]
    fn rgb_input_rejects_msb_packing() {
        let samples = [0u16; 6];
        let layout = SampleLayout::RGB16
            .try_with_packing(BitPacking::P010)
            .unwrap();
        let format = PixelFormat::RGB16_SRGB.with_layout(layout).unwrap();
        let pixels = PixelView::from_samples(&samples, 2, 1, format).unwrap();
        assert!(rgb_code_depth(&pixels).is_err());
    }
}
