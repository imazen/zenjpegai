//! Resource limits and the decoder's memory model.
//!
//! The model is calibrated on heaptrack measurements (`benchmarks/memory_2026-09-17.tsv`,
//! recycling off) and checked against the tracked-heap ledger (`src/mem.rs`,
//! `benchmarks/memory_tracked_*.tsv`): 560x888 and 2096x1400 streams at every operating point,
//! all 8-bit 4:4:4 without post-filters, the larger picture on 1024-sample synthesis tiles
//! decoded on a 32-thread pool. It reproduces those points with 20-50 % headroom; other sizes
//! are predictions of the model, not measurements. `live_bytes` is additionally floored at the
//! cold model-load peak of the stream's `model_id` (65-76 MiB tracked, margined), which a
//! fresh decoder transiently holds while packing the networks. `tests/memory_ref.rs` asserts
//! the estimate covers the tracked peak of every reference stream.

use crate::error::{Error, Result};
use crate::header::{OperatingPoint, PictureHeader, ToolHeader};
use crate::tools::tiles::SYNTHESIS_DOWNSCALE;

use super::reconstruct::picture_synthesis_tiles;

/// Caller-set bounds on what a decode may consume. `None` means unlimited.
///
/// Every bound is checked against the picture header before any network runs or any
/// picture-sized buffer is allocated; a violation is [`Error::LimitExceeded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    /// Most luma samples (coded width x height).
    pub max_pixels: Option<u64>,
    /// Largest coded width.
    pub max_width: Option<u32>,
    /// Largest coded height.
    pub max_height: Option<u32>,
    /// Most bytes of codestream accepted.
    pub max_input_bytes: Option<u64>,
    /// Most heap the decode may hold at once, by the estimate of [`estimate_memory`]. The
    /// decoder also shrinks the process-wide buffer pool
    /// ([`crate::nn::fast::set_pool_limit`]) so that recycled buffers fit under this bound too.
    pub max_memory_bytes: Option<u64>,
}

impl Limits {
    /// Default pixel bound: 120 megapixels, the same as the other zen codecs.
    pub const DEFAULT_MAX_PIXELS: u64 = 120_000_000;
    /// Default memory bound: 4 GiB, the same as the other zen codecs.
    pub const DEFAULT_MAX_MEMORY: u64 = 4 << 30;

    /// No bounds at all. Only for trusted input.
    pub const fn none() -> Self {
        Self {
            max_pixels: None,
            max_width: None,
            max_height: None,
            max_input_bytes: None,
            max_memory_bytes: None,
        }
    }

    /// Bound the luma sample count.
    pub const fn with_max_pixels(mut self, pixels: u64) -> Self {
        self.max_pixels = Some(pixels);
        self
    }

    /// Bound width and height separately.
    pub const fn with_max_dimensions(mut self, width: u32, height: u32) -> Self {
        self.max_width = Some(width);
        self.max_height = Some(height);
        self
    }

    /// Bound the codestream size.
    pub const fn with_max_input_bytes(mut self, bytes: u64) -> Self {
        self.max_input_bytes = Some(bytes);
        self
    }

    /// Bound the estimated peak heap use.
    pub const fn with_max_memory(mut self, bytes: u64) -> Self {
        self.max_memory_bytes = Some(bytes);
        self
    }

    /// Check the codestream size.
    pub fn check_input(&self, len: usize) -> Result<()> {
        match self.max_input_bytes {
            Some(max) if len as u64 > max => Err(Error::LimitExceeded(
                "codestream larger than max_input_bytes",
            )),
            _ => Ok(()),
        }
    }

    /// Check a picture header against every bound; returns the memory estimate it was judged by.
    pub fn check_header(
        &self,
        hdr: &PictureHeader,
        tools: &ToolHeader,
        op: OperatingPoint,
    ) -> Result<MemoryEstimate> {
        if self.max_width.is_some_and(|m| hdr.width > m) {
            return Err(Error::LimitExceeded("picture wider than max_width"));
        }
        if self.max_height.is_some_and(|m| hdr.height > m) {
            return Err(Error::LimitExceeded("picture taller than max_height"));
        }
        let pixels = hdr.width as u64 * hdr.height as u64;
        if self.max_pixels.is_some_and(|m| pixels > m) {
            return Err(Error::LimitExceeded(
                "picture has more than max_pixels samples",
            ));
        }
        let est = estimate_memory(hdr, tools, op);
        if self.max_memory_bytes.is_some_and(|m| est.live_bytes > m) {
            return Err(Error::LimitExceeded(
                "estimated decode memory exceeds max_memory_bytes",
            ));
        }
        Ok(est)
    }
}

impl Default for Limits {
    /// [`Self::DEFAULT_MAX_PIXELS`] and [`Self::DEFAULT_MAX_MEMORY`]; nothing else bounded.
    fn default() -> Self {
        Self::none()
            .with_max_pixels(Self::DEFAULT_MAX_PIXELS)
            .with_max_memory(Self::DEFAULT_MAX_MEMORY)
    }
}

/// Predicted heap use of one decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryEstimate {
    /// Peak of the memory the decode itself holds: packed networks, entropy-stage tensors,
    /// latents, the feature maps of the largest synthesis tile, output planes and the result.
    pub live_bytes: u64,
    /// Upper bound of what the recycled-buffer pool may hold on top of that: its limit at the
    /// time of the call ([`crate::nn::fast::pool_limit`], 1 GiB by default).
    pub pool_bytes: u64,
}

impl MemoryEstimate {
    /// `live_bytes + pool_bytes`: upper bound of the heap held while decoding.
    pub const fn peak_bytes(&self) -> u64 {
        self.live_bytes.saturating_add(self.pool_bytes)
    }
}

/// Estimate the heap one decode of a picture with header `hdr` needs when synthesised with `op`.
///
/// The estimate includes fixed model memory, 20 bytes per picture sample, and synthesis
/// workspace. The ordinary grid uses calibrated per-sample costs of 50/105/1050 bytes for the
/// largest tile and 50/70/650 bytes for additional concurrent tile samples in SOP/BOP/HOP.
/// Independent-region tiling uses the actual extended and padded tiles. With nested Rayon
/// work every tile can hold workspace while waiting, so the estimate charges the full
/// per-tile cost for each of those jobs and also accounts for buffered tile outputs.
///
/// On top of that, `live` is at least `MODEL_LOAD_PEAK[model_id]`: a cold decoder loads and
/// packs the networks inside the decode, which transiently holds the checkpoint bytes plus
/// their parsed and packed copies — tracked peaks of ~65 MiB for the small-β models
/// (ids 0-1) and ~76 MiB for the large ones (ids 2-3, whose common checkpoints are
/// 50-61 MiB files). A decoder whose cache is already warm doesn't pay this, but the
/// estimate cannot know the cache state, so it covers the cold case.
pub fn estimate_memory(
    hdr: &PictureHeader,
    tools: &ToolHeader,
    op: OperatingPoint,
) -> MemoryEstimate {
    /// Cold-start model-load peaks per `model_id` (β 0.002/0.012/0.075/0.5), measured
    /// tracked + ~13 % margin.
    const MODEL_LOAD_PEAK: [u64; 4] = [70 << 20, 70 << 20, 96 << 20, 96 << 20];
    const PER_PICTURE_SAMPLE: u64 = 20;
    let (fixed, per_tile_sample, extra_tile_sample): (u64, u64, u64) = match op {
        OperatingPoint::Sop => (40 << 20, 50, 50),
        OperatingPoint::Bop => (52 << 20, 105, 70),
        OperatingPoint::Hop => (52 << 20, 1050, 650),
    };
    let (w, h) = (hdr.width as u64, hdr.height as u64);
    let independent_tiles =
        hdr.components[0].synthesis_tiling.is_some() && hdr.regions.is_some_and(|r| r.independent);
    let (lat_h, lat_w) = hdr.latent_size(0);
    let padded_sample_area = (SYNTHESIS_DOWNSCALE * SYNTHESIS_DOWNSCALE) as u64;
    let (largest, total) = picture_synthesis_tiles(hdr, (lat_h as usize, lat_w as usize))
        .map(|tiles| {
            tiles.iter().fold((0u64, 0u64), |(largest, total), tile| {
                let area = if independent_tiles {
                    tile.latent.width as u64 * tile.latent.height as u64 * padded_sample_area
                } else {
                    tile.image.width as u64 * tile.image.height as u64
                };
                (largest.max(area), total.saturating_add(area))
            })
        })
        .unwrap_or_else(|_| {
            let whole = if independent_tiles {
                u64::from(lat_h) * u64::from(lat_w) * padded_sample_area
            } else {
                w * h
            };
            (whole, whole)
        });
    let synthesis = if independent_tiles {
        // A tile enters nested Rayon work while its tensors are live. A worker waiting
        // there may start another tile, so the worker count cannot cap live tile jobs.
        let working_samples = if cfg!(feature = "parallel") {
            total
        } else {
            largest
        };
        // Each component collects every output before stitching its tiles. The luma
        // phase emits one plane per tile and the later chroma phase emits two.
        let output = total.saturating_mul(core::mem::size_of::<[f32; 2]>() as u64);
        per_tile_sample
            .saturating_mul(working_samples)
            .saturating_add(output)
    } else {
        #[cfg(feature = "parallel")]
        let par = rayon::current_num_threads() as u64;
        #[cfg(not(feature = "parallel"))]
        let par = 1u64;
        let extra = (total - largest).min(largest.saturating_mul(par.saturating_sub(1)));
        per_tile_sample
            .saturating_mul(largest)
            .saturating_add(extra_tile_sample.saturating_mul(extra))
    };
    let model_load = MODEL_LOAD_PEAK
        .get(hdr.model_id as usize)
        .copied()
        .unwrap_or(MODEL_LOAD_PEAK[MODEL_LOAD_PEAK.len() - 1]);
    // Post-filter working sets the picture geometry alone doesn't express: eICCI runs its
    // own tile-parallel coefficient solve + filtered planes, a fixed per-picture cost plus
    // a per-sample term. The tool header says whether it's on (the PIH only says whether it
    // *could* be signalled — `icci_flag_coded` — which is also true of plain 4:4:4).
    let icci = if tools.icci.is_some() {
        (20u64 << 20).saturating_add(8 * w * h)
    } else {
        0
    };
    let live_bytes = fixed
        .saturating_add(PER_PICTURE_SAMPLE.saturating_mul(w * h))
        .saturating_add(synthesis)
        .saturating_add(icci)
        .max(model_load);
    MemoryEstimate {
        live_bytes,
        pool_bytes: crate::nn::fast::pool_limit() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PIH of a 560x888 8-bit 4:4:4 stream (BOP, SOP), cut from a reference-encoder stream.
    fn header() -> PictureHeader {
        let bytes: alloc::vec::Vec<u8> = "011103401f00338000008a32c5001800"
            .as_bytes()
            .chunks(2)
            .map(|p| u8::from_str_radix(core::str::from_utf8(p).unwrap(), 16).unwrap())
            .collect();
        PictureHeader::parse(&bytes).unwrap()
    }

    #[test]
    fn header_is_judged_against_every_bound() {
        let hdr = header();
        let tools = ToolHeader::default();
        let op = OperatingPoint::Bop;
        assert!(Limits::default().check_header(&hdr, &tools, op).is_ok());
        assert!(Limits::none().check_header(&hdr, &tools, op).is_ok());
        let px = 560 * 888;
        assert!(
            Limits::none()
                .with_max_pixels(px)
                .check_header(&hdr, &tools, op)
                .is_ok()
        );
        for l in [
            Limits::none().with_max_pixels(px - 1),
            Limits::none().with_max_dimensions(559, 888),
            Limits::none().with_max_dimensions(560, 887),
            Limits::none().with_max_memory(50 << 20),
        ] {
            assert!(matches!(
                l.check_header(&hdr, &tools, op),
                Err(Error::LimitExceeded(_))
            ));
        }
        assert!(
            Limits::none()
                .with_max_input_bytes(10)
                .check_input(10)
                .is_ok()
        );
        assert!(
            Limits::none()
                .with_max_input_bytes(10)
                .check_input(11)
                .is_err()
        );
    }

    #[test]
    fn estimate_orders_operating_points_and_honours_tiling() {
        let mut hdr = header();
        let tools = ToolHeader::default();
        let e = |h: &PictureHeader, op| estimate_memory(h, &tools, op).live_bytes;
        assert!(e(&hdr, OperatingPoint::Sop) < e(&hdr, OperatingPoint::Bop));
        assert!(e(&hdr, OperatingPoint::Bop) < e(&hdr, OperatingPoint::Hop));
        let untiled = e(&hdr, OperatingPoint::Hop);
        // A few big tiles still beats one whole-picture working set; many small ones do not —
        // they synthesise concurrently, each with its own working set, which the estimate
        // counts. Both directions are the point: tiling does not simply divide memory.
        hdr.components[0].synthesis_tiling = Some(crate::header::SynthesisTiling {
            tile_size: 512,
            overlap: 64,
        });
        assert!(e(&hdr, OperatingPoint::Hop) < untiled);
        hdr.components[0].synthesis_tiling = Some(crate::header::SynthesisTiling {
            tile_size: 128,
            overlap: 64,
        });
        assert!(e(&hdr, OperatingPoint::Hop) > e(&hdr, OperatingPoint::Sop));
    }

    #[test]
    fn independent_region_bound_includes_extended_tiles_and_their_outputs() {
        let mut hdr = header();
        hdr.width = 2096;
        hdr.height = 1400;
        hdr.regions = Some(crate::header::Regions {
            num_ver: 1,
            num_hor: 2,
            independent: true,
            hyper_decoder_overlap: 0,
            mcm_overlap: 0,
        });
        for component in &mut hdr.components {
            component.synthesis_tiling = Some(crate::header::SynthesisTiling {
                tile_size: 640,
                overlap: 128,
            });
        }

        // The padded extended tiles include a 768x768 tile and have a combined area
        // of 3,749,888 samples. Even the serial path collects every tile's output.
        let total = 3_749_888;
        let active = if cfg!(feature = "parallel") {
            total
        } else {
            768 * 768
        };
        let expected = (52 << 20) + 20 * 2096 * 1400 + 105 * active + 8 * total;
        assert_eq!(
            estimate_memory(&hdr, &ToolHeader::default(), OperatingPoint::Bop).live_bytes,
            expected
        );
    }
}
