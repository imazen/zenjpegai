//! Validate active image signaling and project it to the existing RDI header.

use zenpixels::{
    ChromaSiting, ColorOrigin, ColorSpace, HdrMetadata, MatrixCoefficients, PixelView, PlanarView,
    SignalRange,
};

use crate::error::{Error, Result};
use crate::header::{Cicp, Clli, Mdcv, RenderingInfo};
use crate::pixels::{hdr_cicp, rgb_code_depth};

pub(crate) fn rgb_rendering(
    pixels: &PixelView<'_>,
    context: Option<&mut Option<ColorSpace>>,
) -> Result<(u8, RenderingInfo)> {
    let depth = rgb_code_depth(pixels)?;
    let format = pixels.format();
    // The projected identity matrix describes the reconstructed RGB. PIH separately
    // selects the internal BT.709 decorrelation transform.
    let rendering = rendering(
        Some(format.color()),
        pixels.origin(),
        pixels.hdr_ref(),
        depth,
        context,
    )?;
    Ok((depth, rendering))
}

pub(super) fn planar_rendering(
    planar: &PlanarView<'_>,
    depth: u8,
    horizontal: u8,
    vertical: u8,
    context: Option<&mut Option<ColorSpace>>,
) -> Result<RenderingInfo> {
    let color = match (planar.color(), planar.range_override()) {
        (
            Some(&ColorSpace::Rgb {
                primaries,
                transfer,
                alpha,
                diffuse_white,
                ..
            }),
            Some(range),
        ) => Some(ColorSpace::rgb(
            primaries,
            transfer,
            range,
            alpha,
            diffuse_white,
        )),
        (color, _) => color.cloned(),
    };
    let mut rendering = rendering(
        color.as_ref(),
        planar.origin(),
        planar.hdr_ref(),
        depth,
        context,
    )?;
    if let Some(cicp) = &mut rendering.cicp {
        let matrix = planar.matrix_coefficients().ok_or(Error::InvalidArgument(
            "tagged YUV requires matrix coefficients",
        ))?;
        let expected = if cicp.colour_primaries == 9 {
            MatrixCoefficients::BT2020_NCL
        } else {
            MatrixCoefficients::BT709
        };
        if matrix != expected {
            return Err(Error::Unsupported("unsupported matrix for tagged YUV"));
        }
        if let Some(origin) = planar.origin().and_then(ColorOrigin::cicp)
            && origin.matrix_coefficients != matrix.code()
        {
            return Err(Error::InvalidArgument(
                "YUV CICP origin conflicts with the active matrix",
            ));
        }
        cicp.matrix_coefficients = matrix.code();
        if (horizontal, vertical) == (2, 2) {
            cicp.chroma420_sample_loc_type = match planar.chroma_siting() {
                ChromaSiting::Left => 0,
                ChromaSiting::Center => 1,
                ChromaSiting::TopLeft => 2,
                ChromaSiting::Top => 3,
                ChromaSiting::BottomLeft => 4,
                ChromaSiting::Bottom => 5,
                _ => {
                    return Err(Error::InvalidArgument(
                        "tagged 4:2:0 requires chroma siting",
                    ));
                }
            };
        } else if planar.chroma_siting() != ChromaSiting::Unknown {
            return Err(Error::Unsupported(
                "RDI can signal chroma siting only for 4:2:0",
            ));
        }
    } else if planar.effective_range() == Some(SignalRange::Narrow)
        || planar.matrix_coefficients().is_some()
        || planar.chroma_siting() != ChromaSiting::Unknown
    {
        return Err(Error::Unsupported(
            "YUV matrix, range and siting require a color description",
        ));
    }
    Ok(rendering)
}

fn rendering(
    color: Option<&ColorSpace>,
    origin: Option<&ColorOrigin>,
    hdr: Option<&HdrMetadata>,
    depth: u8,
    context: Option<&mut Option<ColorSpace>>,
) -> Result<RenderingInfo> {
    if origin.is_some_and(|origin| origin.icc().is_some()) {
        return Err(Error::Unsupported("RDI cannot carry ICC profiles"));
    }
    let origin_cicp = origin.and_then(ColorOrigin::cicp);
    let Some(color) = color.filter(|c| !matches!(c, ColorSpace::Untagged { .. })) else {
        if origin_cicp.is_some() || hdr.is_some() {
            return Err(Error::InvalidArgument(
                "HDR metadata or CICP origin requires active color",
            ));
        }
        return Ok(RenderingInfo::default());
    };

    let cicp = if color == &ColorSpace::SRGB {
        if hdr.is_some() {
            return Err(Error::InvalidArgument(
                "sRGB cannot carry HDR mastering metadata",
            ));
        }
        zenpixels::Cicp::SRGB
    } else {
        let projected = hdr_cicp(color)?;
        if projected.color_primaries != 9 || depth != 10 {
            return Err(Error::Unsupported(
                "JPEG AI HDR encoding requires 10-bit BT.2020",
            ));
        }
        if color.project_cicp().is_err() {
            let context = context.ok_or(Error::Unsupported(
                "reference white or HLG display conditions require encode_image_with_color_context",
            ))?;
            *context = Some(color.clone());
        }
        projected
    };

    if origin_cicp.is_some_and(|origin| {
        origin.color_primaries != cicp.color_primaries
            || origin.transfer_characteristics != cicp.transfer_characteristics
            || origin.full_range != cicp.full_range
    }) {
        return Err(Error::InvalidArgument(
            "CICP origin conflicts with active color",
        ));
    }

    Ok(RenderingInfo {
        cicp: Some(Cicp {
            colour_primaries: cicp.color_primaries,
            transfer_characteristics: cicp.transfer_characteristics,
            matrix_coefficients: cicp.matrix_coefficients,
            full_range: cicp.full_range,
            chroma420_sample_loc_type: 2, // unused unless source chroma is 4:2:0
        }),
        clli: hdr.and_then(|h| h.content_light_level).map(|c| Clli {
            max_content_light_level: c.max_content_light_level,
            max_frame_average_light_level: c.max_frame_average_light_level,
        }),
        mdcv: hdr
            .and_then(|h| h.mastering)
            .map(|m| {
                if m.min_luminance > m.max_luminance {
                    return Err(Error::InvalidArgument(
                        "mastering luminance minimum exceeds maximum",
                    ));
                }
                let [r, g, b] = m.primaries_xy;
                Ok(Mdcv {
                    primaries: [chromaticity(r)?, chromaticity(g)?, chromaticity(b)?],
                    white_point: chromaticity(m.white_point_xy)?,
                    max_luminance: fixed_code(m.max_luminance, 10_000.0, u32::MAX)?,
                    min_luminance: fixed_code(m.min_luminance, 10_000.0, u32::MAX)?,
                })
            })
            .transpose()?,
        display_mapping: None,
    })
}

fn chromaticity([x, y]: [f32; 2]) -> Result<(u16, u16)> {
    let x = fixed_code(x, 50_000.0, 50_000)?;
    let y = fixed_code(y, 50_000.0, 50_000)?;
    if x + y > 50_000 {
        return Err(Error::InvalidArgument(
            "mastering chromaticity lies outside the CIE xy triangle",
        ));
    }
    Ok((x as u16, y as u16))
}

fn fixed_code(value: f32, scale: f64, max: u32) -> Result<u32> {
    let code = (f64::from(value) * scale).round_ties_even();
    if !value.is_finite() || value < 0.0 || code > f64::from(max) {
        return Err(Error::InvalidArgument(
            "mastering display metadata is outside the RDI range",
        ));
    }
    Ok(code as u32)
}
