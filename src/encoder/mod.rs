//! Encoder: an RGB picture in, a JPEG AI codestream out.
//!
//! Ports the compress / encode direction of
//! `ref/src/codec/coding_tools/core_models/CCS_SGMM/` (`ccs_sgmm_tool.py::compress`,
//! `sep_chan_tool.py::compress`, `common_modules.py::{compress, _compress_z,
//! encoder_get_scales, _compress_ar_scale, encoder_skip_and_cubeflag_for_tiles, encode,
//! encode_z, encode_y, _ac_encode_y, _ac_encode_z}`).
//!
//! What is ported: any model and operating point, analysis tiling above ~1 MP, dependent and
//! independent regions, rate matching (`--bpp`), RVS / GRFS / LSBS / quality maps and 1..16
//! ANS threads per substream; RGB or planar-YUV sources at 4:4:4 / 4:2:2 / 4:2:0, coded at any
//! of them, 8- and 10-bit (16-bit sources parse and code `bit_depth_idc` 4 but have no parity
//! vectors yet), and `num_chs` below the model's channel count (`EncodeParams::num_chs`). What
//! is not: the EFE / eICCI post-filters on the encode side (the LEF is signalled,
//! `EncodeParams::lef`). The rate matcher's hyperopt displacement search
//! (`find_UV_beta_with_hyperopt`) is unreachable in the pinned reference commit — it needs the
//! uninstalled `hyperopt` package and an `MSSSIM` that module never imports (see `PORTING.md`);
//! the `ECLibLH` likelihood measure IS ported as `RateEstimate::Likelihood`.

// The per-channel loops index several parallel arrays with one counter, like the reference's
// tensor expressions; an iterator chain over one of them would hide that.
#![allow(clippy::needless_range_loop)]

mod colour;
#[cfg(feature = "unstable-internals")]
pub mod filters;
#[cfg(not(feature = "unstable-internals"))]
pub(crate) mod filters;
mod lh;
pub mod limits;
#[cfg(feature = "unstable-internals")]
pub mod msssim;
#[cfg(not(feature = "unstable-internals"))]
pub(crate) mod msssim;
mod rate;
mod rdlr;
pub(crate) mod rendering;
mod tiles;

pub use colour::{AnalysisInput, SourceImage, SourceMeta, preprocess, preprocess_rgb};
pub use filters::icci::{EicciConfig, EicciLoss};
pub use limits::{EncodeLimits, estimate_encode_memory};
pub use rate::{BDL_SEARCH_RANGE, RateEstimate, RateMatch, search_beta};
pub use tiles::{
    AnalysisTile, HYPER_DOWNSCALE, LATENT_DOWNSCALE, analysis_tiles, analysis_tiles_with,
};

use alloc::vec::Vec;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use whereat::{At, at};
use zenpixels::{ColorSpace, ImageView};

use self::colour::{Source, preprocess_source};

use crate::container::{CodestreamWriter, Marker, join_dependent_regions, join_threads};
use crate::decoder::entropy::{
    ComponentScales, GrfsFlags, channel_step, component_scales_with, distribution_index,
};
#[cfg(feature = "cli")]
use crate::decoder::output::RgbImage;
use crate::decoder::reconstruct::{HD_MCM_TILE_OVERLAP, hyper_crop};
use crate::error::{Error, Result};
use crate::header::{
    ColourTransform, ComponentHeader, LATENT_CHANNELS, OperatingPoint, PictureHeader, Regions,
    RenderingInfo, ToolHeader,
};
use crate::mans::AnsTables;
use crate::model::analysis::{AnalysisPrimary, AnalysisSecondary};
use crate::model::common::Z_OFFSET;
use crate::model::hyper_encoder::HyperEncoder;
use crate::model::mcm::{self, upshuffle_psi};
use crate::model::{self, CommonModel, ModelDir, ModelSource};
use crate::nn::fast::{BTensor, Engine};
use crate::tensor::Tensor;
use crate::tools::qualmap::QualityMap;
use crate::tools::regions::{Area, Plane, region_grid};
use crate::tools::skip::skip_mask;

/// `skip_cube_thr`: a cube may be skipped while every latent sample in it is reconstructed
/// within this. **3, not the tool's Python default of 1**: `cfg/oper_point/common.json` sets it
/// on `model.CCS_SGMM.tools_common.model_common.common_modules.skip_mode`, which does reach
/// `SkipModeParams` (unlike `sigma_quant_level`, see `PORTING.md`). Checked against the
/// reference encoder's own cube flags: with 1 two cubes of `enc_img30_bop_m1_b0` would be
/// flagged (their reconstruction error is 1.01 and 1.13) and the reference flags none.
const SKIP_CUBE_THR: f32 = 3.0;
/// `level_idc` the reference encoder defaults to (`coding_engine/params.py`): the largest
/// picture-size level and the model set that permits every model.
const LEVEL_IDC: u8 = 52;

/// What a single encode is asked to do. The rate is set by `beta_displacement_log`, in
/// sigma-index units (Q7): lower is a lower rate. The reference clips it to `[-1069, 702]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncodeParams {
    /// Trained model, 0..=3 (`cfg/pipeline.json`'s betas 0.002, 0.012, 0.075, 0.5).
    pub model_id: u8,
    /// Quantiser displacement per component (luma, chroma).
    pub beta_displacement_log: [i32; 2],
    /// Operating point to code for: it selects the analysis transform (BOP for simple and base,
    /// HOP for high), the decoder profile, and the synthesis transforms the stream lists.
    pub op: OperatingPoint,
    /// Residual variance scaling (`cfg/tools/ResVarScale.json`'s `rvs_enabled`): the quantiser
    /// step follows the block-wise sigma map.
    pub rvs: bool,
    /// Channel gain flags (`cwg_enabled`); the encoder picks the channels (`analyzeCWG`).
    pub grfs: bool,
    /// Latent scaling before synthesis (`cfg/tools/LSBS.json`). A decoder-side tool: it is
    /// signalled in the tool header and changes no coded symbol.
    pub lsbs: bool,
    /// ANS threads of the `z` substream and of each residual substream (1, 2, 4, 8 or 16).
    pub num_threads_z: u8,
    pub num_threads_r: u8,
    /// Region partitioning (`cfg/tools/{Dependent,Independent}Regions.json`). The grid itself is
    /// derived from the picture size (`calc_numHor_numVer_regions`); a picture of at most
    /// `NumSamplesInRegion` samples gets no regions whatever this says.
    pub regions: Option<RegionMode>,
    /// `c_ver` override (`-c_ver_value`): code the chroma at half vertical resolution. `None`
    /// codes it at the source's subsampling (4:2:2 / 4:2:0 sources cannot be coded finer).
    pub c_ver: Option<u8>,
    /// `c_hor` override (`-c_hor_value`), horizontal axis of [`EncodeParams::c_ver`].
    pub c_hor: Option<u8>,
    /// Non-displayed columns / rows on the right / bottom (`diff_display_img_width` /
    /// `_height`): coded but cropped on output.
    pub diff_display: (u8, u8),
    /// LEF, the luma edge post-filter (`cfg/tools/LEF.json`). The encoder's share of it is the
    /// reference channel `LEF_chIdx`, signalled in the tool header; the filter itself is
    /// decoder-side only (`crate::filters::lef`) — the reference applies it to the
    /// reconstruction once, after the rate loop (`coding_engine.py::compress`).
    pub lef: bool,
    /// How `encode_to_bpp` measures a rate-matching trial: the real codestream
    /// ([`RateEstimate::Coded`], default) or the reference's `ECLibLH` likelihood estimate
    /// ([`RateEstimate::Likelihood`]), which picks the same `(model, beta)` the reference does.
    pub rate_estimate: RateEstimate,
    /// EFE linear post-filter (`cfg/tools/EFElinear.json`). The encoder searches the
    /// candidate splits and filter lengths on the reconstruction once, after the rate loop
    /// (never per trial, so the trials' stream sizes do not carry the tool header).
    pub efe_linear: bool,
    /// eICCI enhancement-filter selection (`cfg/tools/eICCI.json`): per filter tile the
    /// encoder tries the candidate networks on the reconstruction and signals the winners
    /// (`icci_enable_flag` + the per-tile model indices). `None` keeps the tool off. Like the
    /// reference's `EfficientICCIFilter.compress`, a chroma-subsampled source disables it.
    pub eicci: Option<EicciConfig>,
    /// `EFElinearParams.DCTIF_only`: signal the EFE linear tool with both filter sets empty
    /// (the header then carries only the enable flag and the two `minSymbol`/`maxSymbol`
    /// pairs).
    pub efe_dctif_only: bool,
    /// `EFEnonlinear.enabled` of the reference's tool config. With it on, the EFE linear
    /// search also fits the up-sampled-picture filter set (`filtersBest2`, the first set in
    /// the tool header) that `EFEnonlinear` needs.
    pub efe_nonlinear: bool,
    /// `num_chs` per component (`common_modules.py::_params_loaded`): the residual substream
    /// codes only the first N latent channels and the header signals N, so a decoder that
    /// honours it reconstructs the rest from the mean alone (the same mechanism progressive
    /// decode truncates to `num_decode_chs` at playback). Clamped to the model's channel
    /// count (160 luma / 96 chroma); 0 codes no residual at all.
    pub num_chs: [u16; 2],
    /// Rate-Distortion Latent Refinement (`rdlr`/`process_y`): Adagrad+StepLR iterations on the
    /// luma latent toward a better rate/distortion point, then the residual is re-derived for
    /// the refined latent. Single-tile / whole-picture only (no overlap handling yet).
    pub rdlr: bool,
    /// Float-math precision of the heavy kernels (the TAM attention and the RDLR
    /// synthesis backward). [`Precision::Exact`] (default) is `f64` accumulation —
    /// tier- and reference-bit-identical; [`Precision::Approximate`] is `f32`
    /// accumulation — faster, opt-in, and *not* reference-parity.
    pub precision: crate::nn::fast::Precision,
    /// Opt-in knobs for upstream's shipped-disabled research paths
    /// (`numIteYChroma`, `numIteZLuma`/`numIteZChroma`, `independent_beta_UV`,
    /// `clipping_mode` — all `0`/`false` in the shipped `cfg/`). These refine
    /// the encoded latent beyond the shipped encoder's behavior; every one is
    /// dead or crash-dead code upstream. `Experimental::default()` is all-off —
    /// a stock `EncodeParams` reproduces the shipped encoder exactly.
    pub experimental: Experimental,
}

/// The upstream shipped-disabled research paths, ported. Upstream ships every
/// one at `0`/`false` (`cfg/tools/RDLR.json`, `independent_beta_UV`,
/// `clipping_mode`) and most are crash-dead on top of that — these are
/// *intended-semantics* ports, not stream-parity defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Experimental {
    /// `numIteYChroma` of `cfg/tools/RDLR.json` (shipped `0`, arg default `40`): chroma
    /// `process_y` — `RDLRCompUV` refining the chroma latent by the same Adagrad loop the
    /// luma `rdlr` uses, but scoring per-plane PSNR and a joined luma+chroma rate term
    /// (`sup_info` = the refined luma `y_hat` inside the secondary synthesis). `0` (the
    /// default) disables it, matching the shipped config. Ignored without the source planes
    /// (a `with_source`/`encode` path supplies them; `rate_match` trial encodes have none).
    pub num_ite_uv: usize,
    /// `numIteZLuma`/`numIteZChroma` (shipped `0`, arg default `14`): `process_z`
    /// hyper-latent refinement iterations on `z_Y` and `z_UV`. `0` disables it,
    /// matching the shipped config.
    pub num_ite_z: usize,
    /// `independent_beta_UV = 0` of the reference bitrate matcher (`--bpp` only): search a
    /// chroma quantiser displacement independently of the luma's, by
    /// `find_UV_beta_with_hyperopt`'s objective — a deterministic sweep over encode+decode
    /// trials minimising `10·distortion·(βY+2048)/2048·base_beta + bpp`. When `false`
    /// (default) the chroma displacement equals the luma's, as `independent_beta_UV = 1`
    /// ships. Ignored without a rate target and needs a `models_dir` [`Encoder`].
    pub uv_beta_search: bool,
    /// `clipping_mode` of the reference encoder (shipped `0`): when the checkpoint carries `clip_thres`
    /// (no shipped model does), clamp each analysis / hyper-encoder conv output channel to
    /// its `MinList`/`MaxList` — `base_layers/utils.py::feature_clipping`. A no-op on
    /// shipped weights.
    pub clipping: bool,
}

/// How a region's residual reaches the codestream
/// (`region_residual_in_its_own_substream_flag`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionMode {
    /// One SORP / SORS substream for all regions, with their sizes at its head. Regions overlap
    /// and their contexts see each other.
    Dependent,
    /// One substream per region, each starting with its index: every region decodes on its own.
    Independent,
}

/// `NumSamplesInRegion` (`cfg/tools/*Regions.json`): a picture at most this large is not
/// partitioned.
pub const NUM_SAMPLES_IN_REGION: usize = 1_048_576;
/// `hyper_decoder_overlap_in_latent_samples` / `mcm_overlap_in_latent_samples`, as signalled.
pub const HYPER_DECODER_OVERLAP: u8 = 2;
pub const MCM_OVERLAP: u8 = 8;

/// `calc_numHor_numVer_regions`: `(num_ver, num_hor)`, or `None` when the picture is small
/// enough that the reference clears `region_partitioning_flag` again.
pub fn region_counts(height: usize, width: usize) -> Option<(u8, u8)> {
    if height * width <= NUM_SAMPLES_IN_REGION {
        return None;
    }
    let step = libm::sqrt(NUM_SAMPLES_IN_REGION as f64) as usize;
    let num_hor = (width / step).clamp(1, width.div_ceil(512));
    let num_ver = (height / step).clamp(1, height.div_ceil(256));
    Some((num_ver as u8, num_hor as u8))
}

impl Default for EncodeParams {
    fn default() -> Self {
        Self {
            model_id: 1,
            beta_displacement_log: [0, 0],
            op: OperatingPoint::Bop,
            rvs: false,
            grfs: false,
            lsbs: false,
            num_threads_z: 1,
            num_threads_r: 1,
            regions: None,
            c_ver: None,
            c_hor: None,
            diff_display: (0, 0),
            lef: false,
            rate_estimate: RateEstimate::Coded,
            efe_linear: false,
            efe_dctif_only: false,
            efe_nonlinear: false,
            eicci: None,
            num_chs: LATENT_CHANNELS.map(|c| c as u16),
            rdlr: false,
            precision: crate::nn::fast::Precision::Exact,
            experimental: Experimental::default(),
        }
    }
}

impl EncodeParams {
    /// The reference's `cfg/tools_on.json`: every coding tool on. That is `Default`
    /// (`tools_off.json`) plus residual variance scaling and the channel gain flags
    /// (`tools/ResVarScale.json`), latent scaling (`tools/LSBS.json`) and the four
    /// post-filters of `tools/EnhancementFilters.json`: EFE linear, eICCI with the shipped
    /// [`EicciConfig`], EFE non-linear and LEF. `tools_on.json` also points the bitrate
    /// matcher at `betas_tools_on.txt`, which is only the reference's file of pregenerated
    /// picks — the search itself is unchanged, so [`RateEstimate`] is left to the caller.
    pub fn tools_on() -> Self {
        Self {
            rvs: true,
            grfs: true,
            lsbs: true,
            lef: true,
            efe_linear: true,
            efe_nonlinear: true,
            eicci: Some(EicciConfig::default()),
            ..Self::default()
        }
    }
}

/// `BDL_clipping_range` (`CCS_SGMM/params.py`).
pub const BDL_RANGE: (i32, i32) = (-1069, 702);

struct ModelSet {
    common: [CommonModel; 2],
    analysis_y: AnalysisPrimary,
    analysis_uv: AnalysisSecondary,
    hyper: [HyperEncoder; 2],
    /// `ECLibLH` likelihood tables (the factorized `z` model), for [`RateEstimate::Likelihood`].
    lh: [lh::Likelihood; 2],
}

/// A JPEG AI encoder bound to a directory of upstream checkpoints.
///
/// Checkpoints are parsed and packed on first use and kept, so encoding many pictures pays the
/// model load once per (model, operating point). `Encoder` is `Sync`; share it between threads.
pub struct Encoder {
    models: Box<dyn ModelSource + Send + Sync>,
    engine: Engine,
    /// The `models_dir` an `Encoder::{new,with_engine}` was built from — kept so a
    /// [`Decoder`](crate::decoder::Decoder) can be spun up for the UV-beta search's
    /// decode trials. `None` for `with_source` encoders (no directory to reopen).
    models_dir: Option<std::path::PathBuf>,
    tables: AnsTables,
    limits: EncodeLimits,
    budget: Option<crate::decoder::MemoryBudget>,
    cache: Mutex<HashMap<(usize, OperatingPoint), Arc<ModelSet>>>,
    /// eICCI networks loaded for the selection search, shared between encodes.
    icci_nets: crate::model::icci::NetCache,
}

impl Drop for Encoder {
    fn drop(&mut self) {
        crate::nn::fast::release_buffers();
    }
}

/// One model's analysis output for a whole picture: the two latents and the two hyper-latents.
/// They do not depend on the quantiser displacement, so rate matching computes them once.
type ModelLatents = ([Tensor<f32>; 2], [Tensor<i8>; 2]);

/// Everything one component contributes to the codestream.
struct Component {
    z_hat: Tensor<i8>,
    psi: Tensor<f32>,
    scales: ComponentScales,
    residual_q: Tensor<i16>,
    mask: Tensor<bool>,
    cube_flag: Vec<bool>,
    /// `cube_flag`'s bytes in the tracked ledger (see [`crate::mem`]).
    _charge: crate::mem::Charge,
    /// The header's `num_chs`: the residual substream's coded channel count.
    num_chs: usize,
}

/// What one component's compress pass produced: the [`Component`] for the stream plus the
/// per-component header fields and post-filter inputs, returned instead of written so the
/// two components' passes can run concurrently (their header writes only ever touch the
/// pass's own `hdr.components[ccs]` slot, applied in ccs order by the caller).
struct ComponentPass {
    component: Component,
    payload: Vec<Vec<u8>>,
    /// The reconstruction `compress` already produced (`mu + resi_dq`), kept only
    /// when post-filters will need it — the post-filters path would otherwise
    /// rebuild it in `reconstruct_latent_with`. `None` otherwise.
    y_hat: Option<Tensor<f32>>,
    rvs_enabled: bool,
    grfs_channel_flags: Option<Vec<bool>>,
    cube_flags: Option<Vec<bool>>,
    /// `get_luma_tile_rate` per UV tile — the co-located luma-tile rate for each
    /// chroma RDLR tile (`additional_rate` per `latent_UV_tile`); one entry per
    /// `numSamplesPerChromaTile` tile. `Some` only on the luma pass with
    /// `num_ite_uv > 0`.
    y_rate_parts: Option<Vec<f64>>,
    efe_residual: Option<Tensor<f32>>,
    efe_likely: Option<Tensor<u16>>,
    lef_channel: Option<u8>,
}

/// Dev-only stage timing: set ZENJPEGAI_STAGE_TIMES=1 to print `name ms` on stderr.
macro_rules! stage {
    ($name:expr, $e:expr) => {{
        let t0 = std::time::Instant::now();
        let r = $e;
        if std::env::var_os("ZENJPEGAI_STAGE_TIMES").is_some() {
            eprintln!("{}	{:.1} ms", $name, t0.elapsed().as_secs_f64() * 1e3);
        }
        r
    }};
}
pub(crate) use stage;

/// What one component committed to the codestream: exactly the tensors
/// `scripts/ref_vectors/dump_encode.py` records, for parity tests and diagnostics.
#[derive(Clone, Debug)]
pub struct ComponentTrace {
    pub z_hat: Tensor<i8>,
    pub skip_scale_log: Tensor<i32>,
    pub scale_log: Tensor<i32>,
    pub residual_q: Tensor<i16>,
    /// Dequantised residual: what the decoder recovers.
    pub residual: Tensor<f32>,
    /// `[phase][cube_y][cube_x]`, `true` = the cube may be skipped.
    pub cube_flag: Vec<bool>,
    /// `true` where a residual symbol is written.
    pub mask: Tensor<bool>,
    /// The merged hyper-decoder output the context model saw.
    pub psi: Tensor<f32>,
}

impl Encoder {
    /// `models_dir` is laid out like the reference repository's `models/` directory.
    pub fn new(models_dir: impl Into<std::path::PathBuf>) -> Self {
        Self::with_engine(models_dir, Engine::new())
    }

    pub fn with_engine(models_dir: impl Into<std::path::PathBuf>, engine: Engine) -> Self {
        let dir = models_dir.into();
        let mut enc = Self::with_source(Box::new(ModelDir::new(dir.clone())), engine);
        enc.models_dir = Some(dir);
        enc
    }

    pub fn with_source(models: Box<dyn ModelSource + Send + Sync>, engine: Engine) -> Self {
        Self {
            models,
            engine,
            models_dir: None,
            tables: AnsTables::new(),
            limits: EncodeLimits::default(),
            budget: None,
            cache: Mutex::new(HashMap::new()),
            icci_nets: Default::default(),
        }
    }

    /// Resource limits for every encode of this encoder (default: [`EncodeLimits::default`]).
    pub fn limits(mut self, limits: EncodeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// A shared byte budget every encode of this encoder draws its [`estimate_encode_memory`]
    /// from before starting (default: none). The same [`crate::decoder::MemoryBudget`] type the
    /// decoder uses: one budget shared by decoders and encoders bounds their *combined* heap.
    pub fn budget(mut self, budget: Option<crate::decoder::MemoryBudget>) -> Self {
        self.budget = budget;
        self
    }

    /// The process's tracked-heap counters so far — see [`crate::MemoryReport`] and
    /// [`crate::Decoder::memory_report`].
    pub fn memory_report(&self) -> crate::MemoryReport {
        crate::mem::cumulative()
    }

    /// Predicted heap use of encoding a `width` x `height` picture at operating point `op`
    /// (see [`estimate_encode_memory`]). `rate_matched` is what [`Encoder::encode_to_bpp`] does.
    pub fn estimate_memory(
        &self,
        width: u64,
        height: u64,
        op: OperatingPoint,
        rate_matched: bool,
    ) -> crate::MemoryEstimate {
        estimate_encode_memory(width, height, op, rate_matched)
    }

    /// Free the feature-map buffers kept for reuse between encodes.
    ///
    /// Encoding recycles its large intermediate buffers through the same process-wide pool
    /// the decoder uses (at most 24 buffers and 1 GiB). The pool is also emptied when an
    /// `Encoder` is dropped.
    pub fn release_buffers(&self) {
        crate::nn::fast::release_buffers();
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Judge `limits` against the source size, acquire the encode's share of the configured
    /// [`crate::decoder::MemoryBudget`] (the grant lives in the returned guard) and, when a
    /// memory bound is set, shrink the recycled-buffer pool to fit under what is left (the
    /// decoder does the same in `decode_inner`).
    fn check_limits(
        &self,
        w: usize,
        h: usize,
        op: OperatingPoint,
        rate_matched: bool,
        stop: &dyn enough::Stop,
    ) -> Result<Option<crate::decoder::budget::BudgetGuard>> {
        let estimate = self.limits.check(w, h, op, rate_matched)?;
        let grant = self
            .budget
            .as_ref()
            .map(|b| b.acquire(estimate.live_bytes, stop))
            .transpose()?;
        if let Some(max) = self.limits.max_memory_bytes {
            let room = usize::try_from(max - estimate.live_bytes).unwrap_or(usize::MAX);
            if crate::nn::fast::pool_limit() > room {
                crate::nn::fast::set_pool_limit(room);
            }
        }
        Ok(grant)
    }

    fn model_set(&self, id: usize, op: OperatingPoint) -> Result<Arc<ModelSet>> {
        if let Some(set) = self
            .cache
            .lock()
            .ok()
            .and_then(|c| c.get(&(id, op)).cloned())
        {
            return Ok(set);
        }
        let eng = &self.engine;
        // Simple-profile streams are encoded with the BOP analysis transform
        // (`cfg/oper_point/bopEnc_sopDec.json`); only the synthesis side is SOP.
        let analysis_op = match op {
            OperatingPoint::Sop => OperatingPoint::Bop,
            other => other,
        };
        let set = Arc::new(ModelSet {
            common: [
                model::load_common(&*self.models, id, 0, eng)?,
                model::load_common(&*self.models, id, 1, eng)?,
            ],
            analysis_y: model::load_analysis_primary(&*self.models, id, analysis_op, eng)?,
            analysis_uv: model::load_analysis_secondary(&*self.models, id, analysis_op, eng)?,
            hyper: [
                model::load_hyper_encoder(&*self.models, id, 0, eng)?,
                model::load_hyper_encoder(&*self.models, id, 1, eng)?,
            ],
            lh: [
                model::with_checkpoint(&*self.models, &model::common_path(id, 0)?, |ck| {
                    lh::Likelihood::load(ck)
                })?,
                model::with_checkpoint(&*self.models, &model::common_path(id, 1)?, |ck| {
                    lh::Likelihood::load(ck)
                })?,
            ],
        });
        if let Ok(mut c) = self.cache.lock() {
            c.insert((id, op), set.clone());
        }
        Ok(set)
    }

    /// Encode a source picture using the sample containers [`crate::RgbImage`] and
    /// [`crate::YuvImage`]. RGB uses the BT.709 transform. For planar YUV, the chroma
    /// plane sizes determine the source subsampling and the encoder keeps the YUV codes.
    pub fn encode(
        &self,
        src: impl Into<SourceImage>,
        params: EncodeParams,
    ) -> core::result::Result<Vec<u8>, At<Error>> {
        self.encode_with(src, params, &enough::Unstoppable)
    }

    /// Encode a borrowed zenpixels image. Accepts interleaved RGB or separate Y, Cb and Cr
    /// planes (4:4:4, 4:2:2 or 4:2:0), with full-width or LSB-aligned unsigned codes in
    /// 8- or 16-bit native-endian storage. Supported precisions are 8, 10, 12, 14
    /// and 16 bits. The decoder supports 8 and 10 bits. Each row uses its own stride.
    ///
    /// RGB uses the same BT.709 transform as [`Self::encode`]. YUV codes are used at their
    /// supplied subsampling. Tagged inputs carry their color description in RDI.
    /// Supports full-range sRGB and 10-bit BT.2020 PQ or HLG at full or narrow range.
    /// Tagged YUV needs its matrix and, for 4:2:0, its chroma siting. Untagged inputs
    /// keep their codes without assigning a color space.
    ///
    /// Use [`Self::encode_image_with_color_context`] when the HDR descriptor includes
    /// explicit reference white or HLG display conditions.
    pub fn encode_image(
        &self,
        image: ImageView<'_>,
        params: EncodeParams,
    ) -> core::result::Result<Vec<u8>, At<Error>> {
        self.encode_image_with(image, params, &enough::Unstoppable)
    }

    /// [`Self::encode_image`] with cooperative cancellation.
    pub fn encode_image_with(
        &self,
        image: ImageView<'_>,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<Vec<u8>, At<Error>> {
        self.encode_native(image, params, None, stop, None)
    }

    /// Encode an image and return any external HDR color context required for rendering.
    ///
    /// RDI carries the ordinary PQ or HLG signal description. An explicit reference white
    /// or HLG display rendering travels in the returned `ColorSpace`. Retain it alongside
    /// the bytes and pass it to [`crate::Decoder::decode_image_with_color_context`]. The
    /// context carries interpretation only. Encoding does not transform the signal values.
    pub fn encode_image_with_color_context(
        &self,
        image: ImageView<'_>,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<(Vec<u8>, Option<ColorSpace>), At<Error>> {
        let mut context = None;
        let stream = self.encode_native(image, params, None, stop, Some(&mut context))?;
        Ok((stream, context))
    }

    /// Encode a borrowed image with an optional spatial quality map and report tracked memory.
    ///
    /// The map has one quality index per `ceil(width / 16)` by `ceil(height / 16)`
    /// latent position, shared by both components. Use [`QualityMap::from_indices`]
    /// for explicit indices or [`QualityMap::from_roi_rects`] for rectangles in latent coordinates.
    ///
    /// Returns the codestream, optional external HDR color context as described by
    /// [`Self::encode_image_with_color_context`], and a tracked-heap report. The report
    /// covers the process when calls overlap, as in [`Self::encode_report`].
    pub fn encode_image_report(
        &self,
        image: ImageView<'_>,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<(Vec<u8>, Option<ColorSpace>, crate::MemoryReport), At<Error>> {
        let watch = crate::mem::MemoryWatch::new();
        let mut context = None;
        let stream = self.encode_native(image, params, quality_map, stop, Some(&mut context))?;
        Ok((stream, context, watch.report()))
    }

    fn encode_native(
        &self,
        image: ImageView<'_>,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
        stop: &dyn enough::Stop,
        color_context: Option<&mut Option<ColorSpace>>,
    ) -> core::result::Result<Vec<u8>, At<Error>> {
        let signal = Source::image_signal(image).map_err(|e| at!(e))?;
        self.encode_inner(
            &Source::Native(&signal),
            params,
            quality_map,
            stop,
            false,
            color_context,
        )
        .map(|(stream, _)| stream)
        .map_err(|e| at!(e))
    }

    /// [`Encoder::encode`] with a quality map: one `qp` in `-8..=8` per *latent* position
    /// (`ceil(height / 16) x ceil(width / 16)`), shared by both components. A positive `qp`
    /// spends more bits there. [`QualityMap::from_indices`] and [`QualityMap::from_roi_rects`]
    /// build maps from explicit indices or rectangles in latent coordinates.
    pub fn encode_with_quality_map(
        &self,
        src: impl Into<SourceImage>,
        params: EncodeParams,
        quality_map: &QualityMap,
    ) -> core::result::Result<Vec<u8>, At<Error>> {
        self.encode_inner(
            &Source::Legacy(&src.into()),
            params,
            Some(quality_map),
            &enough::Unstoppable,
            false,
            None,
        )
        .map(|(stream, _)| stream)
        .map_err(|e| at!(e))
    }

    /// [`Encoder::encode`] with cooperative cancellation. `stop` is checked between network
    /// layers and stages, never per sample.
    pub fn encode_with(
        &self,
        src: impl Into<SourceImage>,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<Vec<u8>, At<Error>> {
        self.encode_inner(
            &Source::Legacy(&src.into()),
            params,
            None,
            stop,
            false,
            None,
        )
        .map(|(stream, _)| stream)
        .map_err(|e| at!(e))
    }

    /// [`Encoder::encode_with`] that also reports the tracked heap the call used (see
    /// [`crate::MemoryReport`], [`crate::MemoryWatch`] — under concurrent callers the number
    /// is the process's, an upper bound of this call's).
    pub fn encode_report(
        &self,
        src: impl Into<SourceImage>,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<(Vec<u8>, crate::MemoryReport), At<Error>> {
        let watch = crate::mem::MemoryWatch::new();
        let stream = self.encode_with(src, params, stop)?;
        Ok((stream, watch.report()))
    }

    /// [`Encoder::encode`] that also returns the intermediates of both components (luma,
    /// chroma). Used by the parity tests against the reference encoder's own dumps.
    pub fn encode_traced(
        &self,
        src: impl Into<SourceImage>,
        params: EncodeParams,
    ) -> core::result::Result<(Vec<u8>, [ComponentTrace; 2]), At<Error>> {
        self.encode_traced_with(src, params, None)
    }

    /// [`Encoder::encode_traced`] with a quality map.
    pub fn encode_traced_with(
        &self,
        src: impl Into<SourceImage>,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
    ) -> core::result::Result<(Vec<u8>, [ComponentTrace; 2]), At<Error>> {
        let (stream, components) = self
            .encode_inner(
                &Source::Legacy(&src.into()),
                params,
                quality_map,
                &enough::Unstoppable,
                true,
                None,
            )
            .map_err(|e| at!(e))?;
        Self::trace(stream, components, quality_map).map_err(|e| at!(e))
    }

    fn trace(
        stream: Vec<u8>,
        components: Vec<Component>,
        quality_map: Option<&QualityMap>,
    ) -> Result<(Vec<u8>, [ComponentTrace; 2])> {
        let traces = components
            .into_iter()
            .map(|c| {
                let residual = crate::decoder::entropy::dequantize_residual(
                    &c.scales,
                    quality_map,
                    &c.residual_q,
                )?;
                Ok(ComponentTrace {
                    z_hat: c.z_hat,
                    skip_scale_log: c.scales.skip_scale_log,
                    scale_log: c.scales.scale_log,
                    residual_q: c.residual_q,
                    residual,
                    cube_flag: c.cube_flag,
                    mask: c.mask,
                    psi: c.psi,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let [y, uv] = <[ComponentTrace; 2]>::try_from(traces)
            .map_err(|_| Error::InvalidData("internal: component count"))?;
        Ok((stream, [y, uv]))
    }

    /// Everything after the analysis transforms, from the two latents on
    /// (`common_modules.py::compress` + `encode`). Exposed so that the parity tests can feed the
    /// reference encoder's own `y` and compare the integer decisions exactly: our analysis
    /// transform agrees with PyTorch's only to about 1e-4 (`PORTING.md`), which is enough to
    /// move a residual symbol that sits on a rounding boundary.
    ///
    /// `z_hats` supplies the hyper-latents. Pass `None` to derive them here, which is what the
    /// encoder does for a picture small enough to be one analysis tile; for a tiled picture each
    /// tile's `z` comes from that tile's own (un-merged) latent, so the merged `y` alone cannot
    /// reproduce it and the caller must hand them over.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_latents(
        &self,
        latents: [&Tensor<f32>; 2],
        z_hats: Option<[&Tensor<i8>; 2]>,
        width: usize,
        height: usize,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
    ) -> core::result::Result<(Vec<u8>, [ComponentTrace; 2]), At<Error>> {
        // Latents carry no source metadata: the reference's default (8 bit, 4:4:4, BT.709).
        let meta = SourceMeta::resolve(1, 1, 8, ColourTransform::Bt709, params.c_ver, params.c_hor)
            .map_err(|e| at!(e))?;
        self.encode_latents_with(latents, z_hats, width, height, &meta, params, quality_map)
    }

    /// [`Self::encode_latents`] with an explicit [`SourceMeta`]: callers that ran the analysis
    /// on a non-BT.709 source (e.g. `GpuEncoder` on a `SourceImage::Yuv`) keep the source's
    /// `s_ver`/`s_hor`/`colour_transform_idx` in the stream header instead of the 4:4:4 default.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_latents_with(
        &self,
        latents: [&Tensor<f32>; 2],
        z_hats: Option<[&Tensor<i8>; 2]>,
        width: usize,
        height: usize,
        meta: &SourceMeta,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
    ) -> core::result::Result<(Vec<u8>, [ComponentTrace; 2]), At<Error>> {
        let _grant = self
            .check_limits(width, height, params.op, false, &enough::Unstoppable)
            .map_err(|e| at!(e))?;
        let (stream, components) = self
            .encode_from_latents(
                latents,
                z_hats.map(|z| [z[0].clone(), z[1].clone()]),
                width,
                height,
                meta,
                &RenderingInfo::default(),
                params,
                quality_map,
                &enough::Unstoppable,
                true,
                None,
                None,
                None,
                None,
            )
            .map_err(|e| at!(e))?;
        Self::trace(stream, components, quality_map).map_err(|e| at!(e))
    }

    fn encode_inner(
        &self,
        src: &Source<'_>,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
        stop: &dyn enough::Stop,
        keep_trace: bool,
        color_context: Option<&mut Option<ColorSpace>>,
    ) -> Result<(Vec<u8>, Vec<Component>)> {
        stop.check()?;
        let _grant = self.check_limits(src.width(), src.height(), params.op, false, stop)?;
        let (meta, rendering) = src.describe(params.c_ver, params.c_hor, color_context)?;
        let set = self.model_set(
            self.check_params(src.width(), src.height(), params)?,
            params.op,
        )?;
        // 1. Colour pre-processing, then the analysis transform and the hyper-encoder, tile by
        //    tile (`sep_chan_tool.py::analysis_and_hyper_encoder`).
        let independent = (params.regions == Some(RegionMode::Independent))
            .then(|| region_counts(src.height(), src.width()))
            .flatten()
            .map(|(v, h)| (v as usize, h as usize));
        let input = preprocess_source(src, &meta)?;
        let planes = [&input.luma, &input.chroma];
        // The two analyses are independent (the chroma transform reads its own plane and its
        // own checkpoints); the luma and chroma passes run concurrently.
        let analyse = |ccs| {
            self.analyse_component(
                &set,
                ccs,
                planes[ccs],
                independent,
                params.experimental.clipping,
                stop,
            )
        };
        #[cfg(feature = "parallel")]
        let (a, b) = rayon::join(|| analyse(0), || analyse(1));
        #[cfg(not(feature = "parallel"))]
        let (a, b) = (analyse(0), analyse(1));
        let ((y0, z0), (y1, z1)) = (a?, b?);
        let ys = [y0, y1];
        let z = [z0, z1];
        // `org_img_i` of the post-filters' `compress`: EFE linear reads the source's planes
        // in `[0, 255]` at its own subsampling, eICCI the same planes in its internal
        // `[0, 1]` range (`filters::icci::org_planes`).
        let efe_org = (params.efe_linear || params.efe_nonlinear)
            .then(|| efe_source_planes(src, &meta))
            .transpose()?;
        let icci_org = params
            .eicci
            .is_some()
            .then(|| filters::icci::org_source_planes(src, &meta))
            .transpose()?;
        // RDLR's distortion metric reads the source luma (`org_img_i`), the same
        // planes EFE uses — reuse them when the post-filters already built them.
        let rdlr_planes = (params.rdlr && efe_org.is_none())
            .then(|| efe_source_planes(src, &meta))
            .transpose()?;
        // The chroma RDLR's `org_img_i` (`to_420_()`) — the chroma planes at 4:2:0.
        let uv_org = (params.experimental.num_ite_uv > 0)
            .then(|| Self::uv_rdlr_planes(src, &meta))
            .transpose()?;
        self.encode_from_latents(
            [&ys[0], &ys[1]],
            Some(z),
            src.width(),
            src.height(),
            &meta,
            &rendering,
            params,
            quality_map,
            stop,
            keep_trace,
            efe_org.as_ref(),
            icci_org.as_ref(),
            rdlr_planes.as_ref().or(efe_org.as_ref()).map(|p| &p.y),
            uv_org.as_ref(),
        )
    }

    /// Encode to a target rate in bits per (luma) pixel, choosing the trained model and the
    /// quantiser displacement (`bitrate_matcher`; see [`rate`] for what is and is not ported).
    ///
    /// The analysis transform and the hyper-encoder do not depend on the displacement, so each
    /// model's latents are computed once and every trial re-codes from them; the reference
    /// re-runs the whole analysis per trial.
    /// `params.model_id` and `params.beta_displacement_log` are ignored (that is what the search
    /// decides); every other field applies.
    pub fn encode_to_bpp(
        &self,
        src: impl Into<SourceImage>,
        target_bpp: f64,
        params: EncodeParams,
    ) -> core::result::Result<(Vec<u8>, RateMatch), At<Error>> {
        self.encode_to_bpp_with(src, target_bpp, params, &enough::Unstoppable)
    }

    /// [`Encoder::encode_to_bpp`] with cooperative cancellation.
    pub fn encode_to_bpp_with(
        &self,
        src: impl Into<SourceImage>,
        target_bpp: f64,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<(Vec<u8>, RateMatch), At<Error>> {
        self.rate_match(&Source::Legacy(&src.into()), target_bpp, params, stop)
            .map_err(|e| at!(e))
    }

    /// [`Self::encode_to_bpp_with`] for a borrowed zenpixels image. The image contract
    /// is the same as [`Self::encode_image`].
    pub fn encode_image_to_bpp_with(
        &self,
        image: ImageView<'_>,
        target_bpp: f64,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> core::result::Result<(Vec<u8>, RateMatch), At<Error>> {
        stop.check().map_err(|e| at!(Error::from(e)))?;
        let signal = Source::image_signal(image).map_err(|e| at!(e))?;
        let source = Source::Native(&signal);
        self.rate_match(&source, target_bpp, params, stop)
            .map_err(|e| at!(e))
    }

    fn rate_match(
        &self,
        src: &Source<'_>,
        target_bpp: f64,
        params: EncodeParams,
        stop: &dyn enough::Stop,
    ) -> Result<(Vec<u8>, RateMatch)> {
        let op = params.op;
        if !(target_bpp.is_finite() && target_bpp > 0.0) {
            return Err(Error::InvalidArgument("target bpp must be positive"));
        }
        let _grant = self.check_limits(src.width(), src.height(), op, true, stop)?;
        let (meta, rendering) = src.describe(params.c_ver, params.c_hor, None)?;
        let pixels = (src.width() * src.height()) as f64;
        let input = preprocess_source(src, &meta)?;
        let base_params = EncodeParams { op, ..params };
        let independent = (params.regions == Some(RegionMode::Independent))
            .then(|| region_counts(src.height(), src.width()))
            .flatten()
            .map(|(v, h)| (v as usize, h as usize));
        let mut trials = 0usize;
        // `org_img_i` of the post-filters' `compress`, computed once for the final encode;
        // the rate trials leave the tools off so their stream sizes never carry a tool
        // header.
        let efe_org = (params.efe_linear || params.efe_nonlinear)
            .then(|| efe_source_planes(src, &meta))
            .transpose()?;
        let icci_org = params
            .eicci
            .is_some()
            .then(|| filters::icci::org_source_planes(src, &meta))
            .transpose()?;
        let rdlr_planes = base_params
            .rdlr
            .then(|| efe_source_planes(src, &meta))
            .transpose()?;
        // One model's analysis pass: the luma and chroma transforms run concurrently (the
        // chroma path reads only its own plane and checkpoints).
        let analyse_model = |ccs_model: usize| -> Result<ModelLatents> {
            let set = self.model_set(ccs_model, op)?;
            let analyse = |ccs| {
                self.analyse_component(
                    &set,
                    ccs,
                    [&input.luma, &input.chroma][ccs],
                    independent,
                    params.experimental.clipping,
                    stop,
                )
            };
            #[cfg(feature = "parallel")]
            let (a, b) = rayon::join(|| analyse(0), || analyse(1));
            #[cfg(not(feature = "parallel"))]
            let (a, b) = (analyse(0), analyse(1));
            let ((y0, z0), (y1, z1)) = (a?, b?);
            Ok(([y0, y1], [z0, z1]))
        };
        // A trial encode on a model's already-computed latents.
        let code_with = |ccs_model: usize,
                         beta: [i32; 2],
                         final_run: bool,
                         lats: &ModelLatents|
         -> Result<(Vec<u8>, f64)> {
            let set = self.model_set(ccs_model, op)?;
            let (y, z) = lats;
            let params = EncodeParams {
                model_id: ccs_model as u8,
                beta_displacement_log: beta,
                efe_linear: final_run && base_params.efe_linear,
                efe_nonlinear: final_run && base_params.efe_nonlinear,
                eicci: if final_run { base_params.eicci } else { None },
                rdlr: final_run && base_params.rdlr,
                experimental: Experimental {
                    num_ite_uv: if final_run {
                        base_params.experimental.num_ite_uv
                    } else {
                        0
                    },
                    num_ite_z: if final_run {
                        base_params.experimental.num_ite_z
                    } else {
                        0
                    },
                    ..base_params.experimental
                },
                ..base_params
            };
            let uv_org = (params.experimental.num_ite_uv > 0)
                .then(|| Self::uv_rdlr_planes(src, &meta))
                .transpose()?;
            let (stream, components) = self.encode_from_latents(
                [&y[0], &y[1]],
                Some([z[0].clone(), z[1].clone()]),
                src.width(),
                src.height(),
                &meta,
                &rendering,
                params,
                None,
                stop,
                // The likelihood measure reads `scale_log`/`residual_q` off the trace;
                // the coded measure sheds them for the early-drop memory win.
                params.rate_estimate == RateEstimate::Likelihood,
                efe_org.as_ref().filter(|_| final_run),
                icci_org.as_ref().filter(|_| final_run),
                rdlr_planes
                    .as_ref()
                    .or(efe_org.as_ref())
                    .map(|p| &p.y)
                    .filter(|_| final_run),
                uv_org.as_ref().filter(|_| final_run),
            )?;
            let bpp = match params.rate_estimate {
                RateEstimate::Likelihood => {
                    set.lh
                        .iter()
                        .zip(&components)
                        .map(|(lh, c)| {
                            lh.bits(&c.z_hat, &c.scales.scale_log, &c.residual_q, c.num_chs)
                        })
                        .sum::<f64>()
                        / pixels
                }
                RateEstimate::Coded => stream.len() as f64 * 8.0 / pixels,
            };
            Ok((stream, bpp))
        };

        // `match_luma`: the model whose rate at displacement 0 is relatively closest. The
        // trials are independent full encodes on different checkpoint sets, so the sweep
        // runs in parallel; every trial's latents come back with it and the losers are
        // dropped once the winner is known (the winner's are reused for the beta trials).
        let trial = |id: usize| -> Result<(usize, ModelLatents, f64)> {
            stop.check()?;
            let l = analyse_model(id)?;
            let (_stream, bpp) = code_with(id, [0; 2], false, &l)?;
            Ok((id, l, bpp))
        };
        #[cfg(feature = "parallel")]
        let results: Vec<Result<(usize, ModelLatents, f64)>> = {
            use rayon::iter::{IntoParallelIterator, ParallelIterator};
            (0..model::MODEL_BETAS.len())
                .into_par_iter()
                .map(trial)
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let results: Vec<Result<(usize, ModelLatents, f64)>> =
            (0..model::MODEL_BETAS.len()).map(trial).collect();
        trials += model::MODEL_BETAS.len();
        let mut best_model = 0usize;
        let mut best_diff = f64::INFINITY;
        let mut base_bpp = 0.0;
        let mut best_lats = None;
        for r in results {
            let (id, l, bpp) = r?;
            let diff = (bpp - target_bpp).abs() / bpp;
            if diff < best_diff {
                best_diff = diff;
                best_model = id;
                base_bpp = bpp;
                best_lats = Some(l);
            }
        }
        let best_lats = best_lats.expect("a winning model");

        let mut cache: std::collections::HashMap<i32, f64> = std::collections::HashMap::new();
        cache.insert(0, base_bpp);
        let beta = {
            let mut cached = |b: i32| -> Result<f64> {
                if let Some(&v) = cache.get(&b) {
                    return Ok(v);
                }
                stop.check()?;
                let bpp = code_with(best_model, [b; 2], false, &best_lats)?.1;
                trials += 1;
                cache.insert(b, bpp);
                Ok(bpp)
            };
            // The likelihood estimate searches with the reference's own tolerances and its
            // unclamped +/-100 window so it picks the same displacements; the coded path keeps
            // this port's tighter tolerance and range-clipped window.
            let (tol, clamp_window) = match params.rate_estimate {
                RateEstimate::Likelihood => (rate::TOLERANCE_LH, false),
                RateEstimate::Coded => ((rate::TOLERANCE_MIN, rate::TOLERANCE_MAX), true),
            };
            rate::search_beta_with(
                target_bpp,
                rate::BDL_SEARCH_RANGE[best_model],
                tol,
                clamp_window,
                &mut cached,
            )?
        };
        // `find_UV_beta_with_hyperopt` (`independent_beta_UV = 0`): an independent chroma
        // displacement, searched over decode-scored trials — the reference's path crashes on
        // `import hyperopt`, so this deterministic sweep completes it. Off by default; the
        // chroma beta then equals the luma's (`independent_beta_UV = 1`, shipped).
        let beta_uv = if params.experimental.uv_beta_search {
            let mut trial = |b: [i32; 2]| -> Result<(Vec<u8>, f64)> {
                stop.check()?;
                let r = code_with(best_model, b, false, &best_lats)?;
                trials += 1;
                Ok(r)
            };
            self.find_uv_beta(src, &meta, target_bpp, beta, best_model, &mut trial, stop)?
        } else {
            beta
        };
        let (stream, estimate) = code_with(best_model, [beta, beta_uv], true, &best_lats)?;
        trials += 1;
        let bpp = stream.len() as f64 * 8.0 / pixels;
        Ok((
            stream,
            RateMatch {
                model_id: best_model as u8,
                beta_displacement_log: beta.clamp(BDL_RANGE.0, BDL_RANGE.1),
                bpp,
                estimated_bpp: (params.rate_estimate == RateEstimate::Likelihood)
                    .then_some(estimate),
                trials,
            },
        ))
    }

    /// `find_UV_beta_with_hyperopt` + `find_loss`: the chroma displacement search
    /// `independent_beta_UV = 0` asks for. Upstream drives a hyperopt `fmin` that crashes on
    /// `import hyperopt`; this is the same objective searched deterministically — up to nine
    /// (`max_iterations_stage2`) evenly spread integer displacements inside
    /// `[min(beta_min_mult·βY, 0.1·βY), max(beta_max_mult·βY, 3·βY)]`
    /// (`beta_min_mult` = 1/32, `beta_max_mult` = 5).
    ///
    /// Each trial encodes at `[βY, βUV]`, decodes the stream and scores the reference's
    /// `find_loss`: `10·distortion·(βY+2048)/2048·base_model_beta + bpp`, where `distortion`
    /// is the 0.8/0.1/0.1 Y/U/V-weighted MSE against the source (the reference's
    /// `_calculate_mssim_distortion` collapses to weighted MSE at `MSSSIMweight = 0`), times
    /// 5000. The best loss under `bits_mismatch < 0.09` wins; when nothing qualifies the
    /// coupled luma beta is kept.
    #[allow(clippy::too_many_arguments)]
    fn find_uv_beta(
        &self,
        src: &Source<'_>,
        meta: &SourceMeta,
        target_bpp: f64,
        beta_y: i32,
        model: usize,
        trial: &mut impl FnMut([i32; 2]) -> Result<(Vec<u8>, f64)>,
        stop: &dyn enough::Stop,
    ) -> Result<i32> {
        let dir = self.models_dir.as_ref().ok_or(Error::Unsupported(
            "uv_beta_search: the decoder needs an Encoder built from a models directory",
        ))?;
        let decoder = crate::decoder::Decoder::new(dir);
        let source = colour::source_planes(src, meta)?;
        let base_beta: f64 = model::MODEL_BETAS[model]
            .parse()
            .map_err(|_| Error::InvalidData("model beta"))?;
        // `best_beta_Y == 0 -> -0.01`: keep the bounds non-degenerate.
        let beta_y = if beta_y == 0 { -0.01 } else { beta_y as f64 };
        let v1 = (beta_y / 32.0).max(0.1 * beta_y);
        let v2 = (5.0 * beta_y).min(3.0 * beta_y);
        let (lo, hi) = (v1.min(v2).ceil() as i32, v1.max(v2).floor() as i32);
        let span = (hi - lo + 1).max(1) as usize;
        let cand: Vec<i32> = if span <= 9 {
            (lo..=hi).collect()
        } else {
            (0..9).map(|k| lo + ((hi - lo) * k + 4) / 8).collect()
        };
        let mut best = (beta_y as i32, f64::INFINITY);
        for b in cand {
            stop.check()?;
            let (stream, bpp) = trial([beta_y as i32, b])?;
            let reco = match decoder
                .decode_picture(&stream)
                .map_err(|_| Error::InvalidData("uv_beta_search: trial decode failed"))?
            {
                crate::Picture::Yuv(y) => SourceImage::Yuv(y),
                crate::Picture::Rgb(r) => SourceImage::Rgb(r),
            };
            let reco = colour::source_planes(&Source::Legacy(&reco), meta)?;
            let mse = |a: &[f32], b: &[f32]| -> f64 {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| {
                        let d = *x as f64 - *y as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / a.len().max(1) as f64
            };
            if reco.luma.len() != source.luma.len() || reco.u.len() != source.u.len() {
                return Err(Error::InvalidData(
                    "uv_beta_search: decoded plane size mismatch",
                ));
            }
            let distortion = 5000.0
                * (0.8 * mse(&source.luma, &reco.luma)
                    + 0.1 * mse(&source.u, &reco.u)
                    + 0.1 * mse(&source.v, &reco.v));
            let mismatch = (bpp - target_bpp) / target_bpp;
            let loss = 10.0 * distortion * (beta_y + 2048.0) / 2048.0 * base_beta + bpp;
            // `bits_mismatch < 0.09` — the reference's signed bound.
            if mismatch < 0.09 && loss < best.1 {
                best = (b, loss);
            }
        }
        Ok(best.0)
    }

    /// The analysis tile grid [`Encoder::encode`] would use for component `ccs` of a
    /// `width x height` picture. Exposed for the parity tests and for diagnostics.
    pub fn analysis_tile_grid(
        width: usize,
        height: usize,
        ccs: usize,
        params: EncodeParams,
    ) -> Result<Vec<AnalysisTile>> {
        let (pw, ph) = (width + width % 2, height + height % 2);
        let (ph, pw) = if ccs == 0 { (ph, pw) } else { (ph / 2, pw / 2) };
        let d = tiles::LATENT_DOWNSCALE[ccs];
        let independent = (params.regions == Some(RegionMode::Independent))
            .then(|| region_counts(height, width))
            .flatten()
            .map(|(v, h)| (v as usize, h as usize));
        let region_areas;
        let regions = match independent {
            None => None,
            Some((num_ver, num_hor)) => {
                let scale = if ccs == 0 { 1 } else { 2 };
                let size =
                    tiles::conformance_tile_size(ph * scale, pw * scale, num_ver, num_hor) / scale;
                region_areas = region_area_grid(ph, pw, num_ver, num_hor);
                Some((region_areas.as_slice(), size))
            }
        };
        tiles::analysis_tiles_with(
            ccs,
            ph,
            pw,
            ph.div_ceil(d),
            pw.div_ceil(d),
            ph.div_ceil(4 * d),
            pw.div_ceil(4 * d),
            regions,
        )
    }

    /// `compress_colocated_tiles` over every analysis tile of one component: the analysis
    /// transform and the hyper-encoder run per tile and only each tile's core is kept.
    fn analyse_component(
        &self,
        set: &ModelSet,
        ccs: usize,
        plane: &Tensor<f32>,
        independent_regions: Option<(usize, usize)>,
        clip: bool,
        stop: &dyn enough::Stop,
    ) -> Result<(Tensor<f32>, Tensor<i8>)> {
        let (ph, pw) = (plane.h, plane.w);
        let d = tiles::LATENT_DOWNSCALE[ccs];
        let (lh, lw) = (ph.div_ceil(d), pw.div_ceil(d));
        let (hz, wz) = (ph.div_ceil(4 * d), pw.div_ceil(4 * d));
        let chs = LATENT_CHANNELS[ccs];
        let eng = &self.engine;
        // With independent regions the tile size is forced by `cfg_update_for_conformance` and
        // tiles grow only towards neighbours inside their own region.
        let region_areas;
        let regions = match independent_regions {
            None => None,
            Some((num_ver, num_hor)) => {
                // The conformance tile size is computed on the luma picture; chroma halves it.
                let scale = if ccs == 0 { 1 } else { 2 };
                let size =
                    tiles::conformance_tile_size(ph * scale, pw * scale, num_ver, num_hor) / scale;
                region_areas = region_area_grid(ph, pw, num_ver, num_hor);
                Some((region_areas.as_slice(), size))
            }
        };
        let grid = tiles::analysis_tiles_with(ccs, ph, pw, lh, lw, hz, wz, regions)?;
        let mut y = Tensor::<f32>::zeros(chs, lh, lw)?;
        let mut z_hat = Tensor::<i8>::zeros(chs, hz, wz)?;
        // The tiles are independent analyses on disjoint picture windows — their forwards and
        // hyper encodes run in parallel; the merged assignments below stay in grid order.
        let tile_pass = |t: &AnalysisTile| -> Result<(Tensor<f32>, Tensor<i8>)> {
            stop.check()?;
            let tile = if grid.len() == 1 {
                plane.clone()
            } else {
                plane.window(t.image.x, t.image.y, t.image.width, t.image.height)?
            };
            let yt = stage!(
                "analysis",
                match ccs {
                    0 => set.analysis_y.forward_clip(eng, &tile, clip, stop)?,
                    _ => set.analysis_uv.forward_clip(eng, &tile, clip, stop)?,
                }
            );
            stop.check()?;
            let zt = stage!(
                "hyper_enc",
                set.hyper[ccs].forward_clip(eng, &yt, t.image.height, t.image.width, d, clip, stop)
            )?
            .to_planar()?;
            let yt = yt.to_planar()?;
            if (yt.h, yt.w) != (t.latent.height, t.latent.width)
                || (zt.h, zt.w) != (t.hyper.height, t.hyper.width)
            {
                return Err(Error::InvalidData("analysis tile: unexpected latent size"));
            }
            let max = (Z_OFFSET - 1) as f32;
            Ok((
                yt,
                Tensor::from_vec(
                    zt.c,
                    zt.h,
                    zt.w,
                    zt.data
                        .iter()
                        .map(|&v| v.clamp(-(Z_OFFSET as f32), max).round_ties_even() as i8)
                        .collect(),
                )?,
            ))
        };
        #[cfg(feature = "parallel")]
        let outs: Vec<Result<(Tensor<f32>, Tensor<i8>)>> = {
            use rayon::iter::{IntoParallelIterator, ParallelIterator};
            (0..grid.len())
                .into_par_iter()
                .map(|i| tile_pass(&grid[i]))
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let outs: Vec<Result<(Tensor<f32>, Tensor<i8>)>> = grid.iter().map(tile_pass).collect();
        for (t, out) in grid.iter().zip(outs) {
            let (yt, quantised) = out?;
            assign(&mut y, t.latent_core, &yt, t.latent_core_offset);
            assign(&mut z_hat, t.hyper_core, &quantised, t.hyper_core_offset);
        }
        Ok((y, z_hat))
    }

    fn check_params(&self, w: usize, h: usize, params: EncodeParams) -> Result<usize> {
        if params.model_id as usize >= model::MODEL_BETAS.len() {
            return Err(Error::InvalidArgument("model_id out of range"));
        }
        if !(64..=65599).contains(&w) || !(64..=65599).contains(&h) {
            return Err(Error::Unsupported(
                "picture dimensions outside the format's 64..65599",
            ));
        }
        if w * h > 120_000_000 {
            return Err(Error::Unsupported("picture above 120 MP"));
        }
        Ok(params.model_id as usize)
    }

    /// `keep_trace` retains each component's scales / masks / quantised residual for
    /// `encode_traced*`; the plain encode paths shed them as soon as the residual payload is
    /// coded (they are ~10 B per picture sample of dead weight while the second component and
    /// the container are still being built).
    /// `efe_org` / `icci_org`: the source's YUV planes for `params.efe_linear` /
    /// `params.eicci` — `[0, 255]` (`colour::source_planes`) for EFE, the filter's internal
    /// `[0, 1]` range (`filters::icci::org_planes`) for eICCI; `None` on rate-search trials
    /// (the reference decides the filters once on the final reconstruction, so trials never
    /// carry the tool header).
    #[allow(clippy::too_many_arguments)]
    fn encode_from_latents(
        &self,
        latents: [&Tensor<f32>; 2],
        z_hats: Option<[Tensor<i8>; 2]>,
        w: usize,
        h: usize,
        meta: &SourceMeta,
        rendering: &RenderingInfo,
        params: EncodeParams,
        quality_map: Option<&QualityMap>,
        stop: &dyn enough::Stop,
        keep_trace: bool,
        efe_org: Option<&crate::decoder::reconstruct::Planes>,
        icci_org: Option<&crate::decoder::reconstruct::Planes>,
        rdlr_org: Option<&Tensor<f32>>,
        uv_org: Option<&Tensor<f32>>,
    ) -> Result<(Vec<u8>, Vec<Component>)> {
        let set = self.model_set(self.check_params(w, h, params)?, params.op)?;
        let eng_owned = self.engine.with_precision(params.precision);
        let eng = &eng_owned;
        let beta = params
            .beta_displacement_log
            .map(|b| b.clamp(BDL_RANGE.0, BDL_RANGE.1));
        // Component plane sizes: the luma plane padded to an even size, and half of that.
        let (pw, ph) = (w + w % 2, h + h % 2);
        let sizes = [(ph, pw), (ph / 2, pw / 2)];

        // 2. Hyper-encoder and `z` quantisation, per component (already done when the caller
        //    supplied the hyper-latents, which a tiled analysis must).
        let mut z_hats = match z_hats {
            Some(z) => z.into_iter().collect(),
            None => Vec::with_capacity(2),
        };
        let need_z = z_hats.len() < 2;
        for (ccs, latent) in latents.iter().enumerate().filter(|_| need_z) {
            stop.check()?;
            let (ph, pw) = sizes[ccs];
            let divider = if ccs == 0 { 16 } else { 8 };
            let latent = BTensor::from_planar(latent, eng.tier.block())?;
            let z = set.hyper[ccs]
                .forward_clip(
                    eng,
                    &latent,
                    ph,
                    pw,
                    divider,
                    params.experimental.clipping,
                    stop,
                )?
                .to_planar()?;
            let max = (Z_OFFSET - 1) as f32;
            let data = z
                .data
                .iter()
                .map(|&v| v.clamp(-(Z_OFFSET as f32), max).round_ties_even() as i8)
                .collect();
            z_hats.push(Tensor::from_vec(z.c, z.h, z.w, data)?);
        }

        // 3. A provisional header: everything the scale derivation reads is known now; the
        //    cube flags are filled in once the residual has been quantised.
        let mut hdr = picture_header(w as u32, h as u32, params.model_id, beta, params, meta);
        if let Some(m) = quality_map {
            let (lh, lw) = hdr.latent_size(0);
            if (m.qp.h, m.qp.w) != (lh as usize, lw as usize) {
                return Err(Error::InvalidArgument(
                    "quality map: one qp per luma latent position expected",
                ));
            }
            hdr.quality_map = Some(crate::header::QualityMapHeader {
                num_threads: params.num_threads_z,
                entropy_index: m.entropy_index(),
            });
        }
        hdr.check_conformance()?;

        let mut components = Vec::with_capacity(2);
        let mut residual_payloads = Vec::with_capacity(2);
        let mut payloads_charge = crate::mem::Charge::EMPTY;
        // The post-filters decide on the decoded picture: keep the masked dequantised
        // residual (and the `likely` map for LSBS) so `reconstruct_latent` can rebuild
        // `y_hat`.
        let post_filters = params.efe_linear || params.efe_nonlinear || params.eicci.is_some();
        // The two components' compresses share nothing — the chroma residual derives from its
        // own latent, `z_hat` and `psi` (luma's reconstruction only enters the chroma
        // *synthesis* later, on the decode side) — so the luma pass's context model and ANS
        // payload run concurrently with the whole chroma pass. Results come back in
        // `ComponentPass`es; header fields are applied in ccs order afterwards, exactly the
        // sequential values.
        let pass = |ccs: usize, uv: Option<(&BTensor, &[f64], &Tensor<f32>)>| {
            self.component_pass(
                eng,
                &set,
                &hdr,
                latents[ccs],
                &z_hats[ccs],
                &params,
                quality_map,
                ccs,
                post_filters,
                keep_trace,
                stop,
                (ccs == 0).then_some(rdlr_org).flatten(),
                uv,
            )
        };
        // `RDLRCompUV`: chroma RDLR (`num_ite_uv > 0`) needs the *refined* luma's
        // `y_hat` (`sup_info`) and `test_bpp_Y` (`additional_rate`), so the luma
        // pass must finish first — run sequentially instead of `rayon::join`.
        let uv_gates =
            params.experimental.num_ite_uv > 0 && hdr.regions.is_none() && uv_org.is_some();
        let (a, b) = if uv_gates {
            let a = pass(0, None)?;
            let sup = BTensor::from_planar(
                a.y_hat
                    .as_ref()
                    .ok_or(Error::InvalidArgument("RDLR: no luma y_hat for sup"))?,
                eng.tier.block(),
            )?;
            let y_rate_parts = a
                .y_rate_parts
                .as_deref()
                .ok_or(Error::InvalidArgument("RDLR: no luma tile rates for UV"))?;
            let b = pass(1, Some((&sup, y_rate_parts, uv_org.unwrap())))?;
            (a, b)
        } else {
            #[cfg(feature = "parallel")]
            let (a, b) = rayon::join(|| pass(0, None), || pass(1, None));
            #[cfg(not(feature = "parallel"))]
            let (a, b) = (pass(0, None), pass(1, None));
            (a?, b?)
        };
        hdr.components[0].rvs_enabled = a.rvs_enabled;
        hdr.components[0].grfs_channel_flags = a.grfs_channel_flags;
        hdr.components[0].cube_flags = a.cube_flags;
        hdr.components[1].rvs_enabled = b.rvs_enabled;
        hdr.components[1].grfs_channel_flags = b.grfs_channel_flags;
        hdr.components[1].cube_flags = b.cube_flags;
        let efe_residuals = vec![a.efe_residual, b.efe_residual];
        let efe_likely = vec![a.efe_likely, b.efe_likely];
        // `compress` already rebuilt each component's `y_hat` (`mu + resi_dq`) —
        // the same values `reconstruct_latent_with` would re-derive (the masked
        // residual equals `e.residual`: `quantise(coded=false)` → `dq = 0`).
        // Reusing them skips a whole hyper-decoder + context-model pass.
        let recon_y_hats = [a.y_hat, b.y_hat];
        let lef_channel = a.lef_channel;
        residual_payloads.push(a.payload);
        residual_payloads.push(b.payload);
        payloads_charge.resize(
            residual_payloads
                .iter()
                .flatten()
                .map(crate::mem::vec_bytes)
                .sum(),
        );
        components.push(a.component);
        components.push(b.component);

        // 7b. Entropy coding of `z`. The encoder runs the decoder's call order backwards, so
        //     the chroma `z` is written before the luma `z` into the one SOZ payload.
        stop.check()?;
        let mut z_enc = self.tables.encoder(hdr.num_threads_z as usize)?;
        for ccs in [1usize, 0] {
            let z = &components[ccs].z_hat;
            let symbols: Vec<u8> = z
                .data
                .iter()
                .map(|&v| (v as i32 + Z_OFFSET) as u8)
                .collect();
            z_enc.encode_z(&set.common[ccs].z_cdfs, z.h * z.w, &symbols)?;
        }
        let soz_threads = z_enc.finish();
        let soz = join_threads(&soz_threads.iter().map(|t| t.as_slice()).collect::<Vec<_>>());
        let _soz_charge = crate::mem::Charge::of_vec(&soz);

        // 7c. The post-filters' `compress` (`EFElinear`, `eICCI`): each runs once on the
        //     decoded picture (never inside a rate trial). `reconstruct_latent` +
        //     `synthesize` rebuild exactly what the decoder produces, then
        //     `to_source_format` lands it on the source's chroma lattice.
        let mut efe_linear = None;
        let mut efe_nonlinear = None;
        let mut icci = None;
        if post_filters {
            let need =
                || Error::InvalidArgument("post-filters: the encode needs the source planes");
            // The synthesis transform the decoder runs: the stream's first listed one
            // (`pick_operating_point`), which `picture_header` sets to `params.op`.
            let synth_op = hdr
                .synthesis_transforms
                .first()
                .copied()
                .unwrap_or(params.op);
            let synth_y = model::load_synthesis_primary(
                &*self.models,
                params.model_id as usize,
                synth_op,
                eng,
            )?;
            let synth_uv = model::load_synthesis_secondary(
                &*self.models,
                params.model_id as usize,
                synth_op,
                eng,
            )?;
            let mut y_hat: [Option<Tensor<f32>>; 2] = [None, None];
            let mut it = efe_residuals.into_iter().zip(efe_likely).enumerate();
            for (ccs, (residual, likely)) in &mut it {
                stop.check()?;
                let ent = crate::decoder::entropy::ComponentEntropy {
                    z_hat: components[ccs].z_hat.clone(),
                    skip_scale_log: Tensor::zeros(0, 0, 0)?,
                    scale_log: Tensor::zeros(0, 0, 0)?,
                    likely: likely.unwrap_or(Tensor::zeros(0, 0, 0)?),
                    mask: Tensor::zeros(0, 0, 0)?,
                    residual_q: Tensor::zeros(0, 0, 0)?,
                    residual: residual.ok_or(Error::InvalidData("internal: EFE residual"))?,
                };
                // `reconstruct_latent_with` would rebuild `psi` + `y_hat` here —
                // `compress` already produced them (`mu + resi_dq`), so reuse
                // `recon_y_hats` and skip a whole hyper-decoder + MCM pass.
                let mut lat = crate::decoder::reconstruct::Latent {
                    psi: Tensor::zeros(0, 0, 0)?,
                    y_hat: recon_y_hats[ccs]
                        .clone()
                        .ok_or(Error::InvalidData("internal: post-filters y_hat"))?,
                };
                // `ls_processing.post_processing` before synthesis, as the decoder does.
                let tools = ToolHeader {
                    lsbs_enabled: [params.lsbs; 2],
                    ..ToolHeader::default()
                };
                crate::decoder::reconstruct::post_process_latent(
                    &hdr, &tools, ccs, &ent, &mut lat,
                )?;
                y_hat[ccs] = Some(lat.y_hat);
            }
            let planes = crate::decoder::reconstruct::synthesize_with(
                eng,
                &hdr,
                &synth_y,
                &synth_uv,
                [
                    y_hat[0].as_ref().expect("component 0"),
                    y_hat[1].as_ref().expect("component 1"),
                ],
                stop,
            )?;
            let rec = crate::decoder::output::to_source_format(&hdr, planes)?;
            // `FiltersComposite.compress` chains `current_images[0]` through the enabled tools
            // in factory order (`EFElinear`, `eICCI`, `EFEnonlinear`); `current_images[1]`
            // (the EFE linear filter's up-sampled picture) passes through untouched.
            let mut filtered = None;
            let mut upsampled = None;
            if params.efe_linear {
                let org = efe_org.ok_or_else(need)?;
                let out = filters::efe_linear::decide(&filters::efe_linear::EfeLinearInput {
                    eng,
                    meta,
                    model_id: params.model_id as usize,
                    dctif_only: params.efe_dctif_only,
                    efe_nonlinear: params.efe_nonlinear,
                    org,
                    rec: &rec,
                })?;
                upsampled = out.upsampled;
                filtered = Some(out.filtered);
                efe_linear = Some(out.header);
            }
            // `eICCI.compress`: the per-tile model search on the (possibly filtered)
            // reconstruction.
            if let Some(cfg) = &params.eicci {
                icci = filters::icci::select(
                    eng,
                    &*self.models,
                    &self.icci_nets,
                    &hdr,
                    synth_op,
                    icci_org.ok_or_else(need)?,
                    filtered.as_ref().unwrap_or(&rec),
                    cfg,
                    stop,
                )?;
                // The non-linear search sees eICCI's output picture: replay the selected
                // models with the decoder-side apply.
                if let Some(h) = &icci {
                    filtered = Some(crate::filters::icci::filter(
                        eng,
                        &hdr,
                        h,
                        synth_op,
                        &*self.models,
                        &self.icci_nets,
                        filtered.unwrap_or_else(|| rec.clone()),
                        stop,
                    )?);
                }
            }
            // `EFEnonlinear.compress`: the per-tile weight fit and the on/off mask search.
            if params.efe_nonlinear {
                let org = efe_org.ok_or_else(need)?;
                let out =
                    filters::efe_nonlinear::decide(&filters::efe_nonlinear::EfeNonlinearInput {
                        eng,
                        meta,
                        model_id: params.model_id as usize,
                        org,
                        rec: filtered.as_ref().unwrap_or(&rec),
                        upsampled: upsampled.as_ref(),
                    })?;
                efe_nonlinear = Some(out.header);
            }
        }

        // 8. Container. The reference writes the residual substreams before SOZ.
        let mut out = CodestreamWriter::new();
        out.substream(Marker::Pih, &hdr.write()?)?;
        let tools = ToolHeader {
            lsbs_enabled: [params.lsbs; 2],
            efe_linear,
            icci,
            efe_nonlinear,
            // `LEF.compress` -> `analyze`: the channel of the luma scale map with the highest
            // mean. The filter itself runs on the decoder; nothing else about it is coded.
            lef_channel,
        };
        out.substream(Marker::Ton, &tools.write(&hdr)?)?;
        out.substream(Marker::Rdi, &rendering.write()?)?;
        for (ccs, marker) in [Marker::Sorp, Marker::Sors].into_iter().enumerate() {
            let regions = &residual_payloads[ccs];
            if hdr.regions.is_some_and(|r| r.independent) {
                // One substream per region, each introduced by its index.
                for (i, payload) in regions.iter().enumerate() {
                    let mut body = alloc::vec![i as u8];
                    body.extend_from_slice(payload);
                    let _body_charge = crate::mem::Charge::of_vec(&body);
                    out.substream(marker, &body)?;
                }
            } else {
                let refs: Vec<&[u8]> = regions.iter().map(|p| p.as_slice()).collect();
                let joined = join_dependent_regions(&refs);
                let _joined_charge = crate::mem::Charge::of_vec(&joined);
                out.substream(marker, &joined)?;
            }
        }
        out.substream(Marker::Soz, &soz)?;
        if let (Some(m), Some(qh)) = (quality_map, &hdr.quality_map) {
            out.substream(Marker::Soq, &m.encode(&self.tables, qh)?)?;
        }
        Ok((out.finish(), components))
    }

    /// The chroma RDLR's `org_img_i` (`to_420_()`): the source chroma planes at
    /// 4:2:0 resolution, stacked into a `[2, h/2, w/2]` tensor at `0..255`.
    fn uv_rdlr_planes(src: &Source<'_>, meta: &SourceMeta) -> Result<Tensor<f32>> {
        let p = colour::source_planes(src, meta)?;
        let (mut u, v, tch, tcw) = colour::to_coded_format(
            p.u,
            p.v,
            p.chroma_height,
            p.chroma_width,
            (meta.s_ver, meta.s_hor),
            (2, 2),
        )?;
        u.extend(v);
        Tensor::from_vec(2, tch, tcw, u)
    }

    /// Steps 4–7a of the encode for one component: scales, the threshold skip mask, the
    /// residual quantisation with its cube-flag decision, the final mask, and the entropy
    /// coding of the residual payload. Everything a parallel sibling pass could observe
    /// stays in the returned `ComponentPass`.
    #[allow(clippy::too_many_arguments)]
    fn component_pass(
        &self,
        eng: &Engine,
        set: &ModelSet,
        hdr: &PictureHeader,
        latent: &Tensor<f32>,
        z_hat: &Tensor<i8>,
        params: &EncodeParams,
        quality_map: Option<&QualityMap>,
        ccs: usize,
        post_filters: bool,
        keep_trace: bool,
        stop: &dyn enough::Stop,
        rdlr_org: Option<&Tensor<f32>>,
        uv_ctx: Option<(&BTensor, &[f64], &Tensor<f32>)>,
    ) -> Result<ComponentPass> {
        stop.check()?;
        let model = &set.common[ccs];
        let (lh, lw) = hdr.latent_size(ccs);
        let (lh, lw) = (lh as usize, lw as usize);
        if latent.h != lh || latent.w != lw || latent.c != model.chs {
            return Err(Error::InvalidData("analysis transform: unexpected latent"));
        }

        // 4. Scales, exactly as the decoder derives them, and the threshold skip mask.
        let scales = stage!(
            "scales",
            component_scales_with(
                hdr,
                ccs,
                model,
                z_hat,
                quality_map,
                params.rvs,
                GrfsFlags::Derive(params.grfs),
            )
        )?;
        let mask = skip_mask(&scales.skip_scale_log, None)?;

        // 5. psi, then the residual quantisation with its cube-flag decision, region by
        //    region (`compress`'s two `iter_colocated_grids` loops).
        let q = EncoderQuantiser {
            scales: &scales,
            quality_map,
        };
        let num_chs = hdr.components[ccs].num_chs as usize;
        // RDLR (`rdlr/process_y`): refine the latent through `numIteY{Luma,Chroma}`
        // Adagrad iterations toward a better rate/distortion point, then quantise
        // the refined latent's residual as usual.
        let refined;
        let refined_uv;
        // `RDLR._process` gates on `num_samples < numSamples` (30,000,001):
        // larger pictures return their decisions unchanged — no RDLR at all.
        let latent = if ccs == 0
            && params.rdlr
            && hdr.regions.is_none()
            && rdlr_org.map(|s| s.w * s.h < 30_000_001).unwrap_or(true)
        {
            let source = rdlr_org.ok_or(Error::InvalidArgument(
                "RDLR: the encode needs the source planes",
            ))?;
            let synth_op = hdr
                .synthesis_transforms
                .first()
                .copied()
                .unwrap_or(params.op);
            refined = rdlr::luma(
                eng,
                &*self.models,
                params.model_id,
                synth_op,
                hdr,
                model,
                &set.lh[ccs],
                latent,
                z_hat,
                &scales.scale_log,
                &mask,
                &q,
                num_chs,
                source,
                (source.w * source.h) as f64,
                rdlr::NUM_ITE_Y,
                stop,
            )?;
            &refined
        } else if ccs == 1
            && params.experimental.num_ite_uv > 0
            && hdr.regions.is_none()
            && (hdr.width as usize) * (hdr.height as usize) < 30_000_001
            && let Some((sup, y_rate_parts, original)) = uv_ctx
        {
            // `RDLRCompUV.process_y` — chroma RDLR scoring per-plane PSNR against the
            // source chroma plus the joined luma rate term (`get_luma_tile_rate`).
            let synth_op = hdr
                .synthesis_transforms
                .first()
                .copied()
                .unwrap_or(params.op);
            refined_uv = rdlr::chroma(
                eng,
                &*self.models,
                params.model_id,
                synth_op,
                hdr,
                model,
                &set.lh[ccs],
                sup,
                latent,
                z_hat,
                &scales.scale_log,
                &mask,
                &q,
                num_chs,
                original,
                y_rate_parts,
                (hdr.width as f64) * (hdr.height as f64),
                params.experimental.num_ite_uv,
                stop,
            )?;
            &refined_uv
        } else {
            latent
        };

        // `process_z` (numIteZLuma / numIteZChroma): refine `z_hat` toward
        // `encode_z + encode_y` total bits, then re-derive `scales`/`mask`/`q`
        // for the optimized hyper-latent — `del cur_decision['scale_log']` →
        // `component_scales` inside the residual coding sees only the new `z_hat`.
        let z_opt;
        let scales_opt;
        let (z_hat, scales, mask) = if params.experimental.num_ite_z > 0
            && hdr.regions.is_none()
            && (hdr.width as usize) * (hdr.height as usize) < 30_000_001
        {
            z_opt = rdlr::optimize_z(
                eng,
                ccs,
                model,
                &set.lh[ccs],
                latent,
                z_hat,
                &mask,
                &q,
                num_chs,
                lh,
                lw,
                params.experimental.num_ite_z,
                stop,
            )?;
            scales_opt = stage!(
                "scales-zrdlr",
                component_scales_with(
                    hdr,
                    ccs,
                    model,
                    &z_opt,
                    quality_map,
                    params.rvs,
                    GrfsFlags::Derive(params.grfs),
                )
            )?;
            let mask = skip_mask(&scales_opt.skip_scale_log, None)?;
            (&z_opt, scales_opt, mask)
        } else {
            (z_hat, scales, mask)
        };
        let q = EncoderQuantiser {
            scales: &scales,
            quality_map,
        };
        // `get_luma_tile_rate` — each UV tile's co-located luma-tile rate
        // (`additional_rate`), for chroma RDLR's joint-rate loss. Computed on
        // the luma pass (ccs == 0) over the UV tile grid upscaled 2x to luma
        // res; `latent`/`z_hat`/`scales`/`mask`/`q` are the refined decisions.
        let y_rate_parts =
            if ccs == 0 && params.experimental.num_ite_uv > 0 && hdr.regions.is_none() {
                let (uh, uw) = hdr.component_size(1);
                let (ulh, ulw) = hdr.latent_size(1);
                let uv_tiles = crate::tools::tiles::rdlr_tiles(
                    uh as usize,
                    uw as usize,
                    ulh as usize,
                    ulw as usize,
                    (ulh / 4) as usize,
                    (ulw / 4) as usize,
                    rdlr::NUM_SAMPLES_PER_CHROMA_TILE,
                    rdlr::RDLR_TILE_OVERLAP,
                    rdlr::CHROMA_LATENT_FACTOR,
                    None,
                )?;
                let mut parts = Vec::with_capacity(uv_tiles.len());
                for t in &uv_tiles {
                    // The chroma "picture" is the half-res view, so `t.image` is
                    // upscaled 2x to the luma-image tile. The UV latent and z
                    // tiles are *already* at luma res (`latent_size`/`hyper_latent_size`
                    // are picture/16 and picture/64 for both components) —
                    // `t.latent`/`t.z` slice the luma tensors directly.
                    let iy = Area::new(
                        t.image.x * 2,
                        t.image.y * 2,
                        t.image.width * 2,
                        t.image.height * 2,
                    );
                    parts.push(rdlr::luma_tile_rate(
                        eng,
                        hdr,
                        model,
                        &set.lh[0],
                        &latent.window(t.latent.x, t.latent.y, t.latent.width, t.latent.height)?,
                        &z_hat.window(t.z.x, t.z.y, t.z.width, t.z.height)?,
                        &scales.scale_log.window(
                            t.latent.x,
                            t.latent.y,
                            t.latent.width,
                            t.latent.height,
                        )?,
                        &mask.window(t.latent.x, t.latent.y, t.latent.width, t.latent.height)?,
                        &q,
                        num_chs,
                        iy.height,
                        iy.width,
                        (t.core_img_rel.width * t.core_img_rel.height * 4) as f64,
                        stop,
                    )?);
                }
                Some(parts)
            } else {
                None
            };
        let (ch, cw) = hdr.component_size(ccs);
        let out = stage!(
            "compress",
            compress_regions(
                eng,
                hdr,
                ccs,
                model,
                z_hat,
                latent,
                &mask,
                &q,
                num_chs,
                if ccs == 0 { ch } else { ch * 2 } as usize,
                if ccs == 0 { cw } else { cw * 2 } as usize,
                lh,
                lw,
                None,
                stop,
            )
        )?;
        let mcm::Compressed {
            mut residual_q,
            residual,
            cube_flag,
            psi,
            y_hat,
            tape: _,
        } = out;

        // 6. `encoder_skip_and_cubeflag_for_tiles`: the final mask is the threshold mask
        //    widened by the cubes that must not be skipped; everything else is dropped.
        let all_skippable = cube_flag.iter().all(|&f| f);
        let cube_flags = (!all_skippable).then(|| cube_flag.clone());
        let mask = skip_mask(&scales.skip_scale_log, cube_flags.as_deref())?;
        for (q, &m) in residual_q.data.iter_mut().zip(&mask.data) {
            if !m {
                *q = 0;
            }
        }
        // Masked positions carry no residual symbol, so the decoder's dequantised
        // residual is `dequantize(0) = 0` there — masking this tensor gives exactly it.
        let efe_residual = if post_filters {
            let mut residual = residual;
            for (v, &m) in residual.data.iter_mut().zip(&mask.data) {
                if !m {
                    *v = 0.0;
                }
            }
            Some(residual)
        } else {
            None
        };
        let efe_likely = (post_filters && params.lsbs).then(|| scales.likely.clone());
        // `ResVarScale.encode_header` writes `cwgf[:num_chs]` — the derived flags keep
        // their full length inside `scales` (`analyzeCWG` ranks all channels, so a flag
        // can land on an uncoded channel and is then simply not written).
        let grfs_channel_flags = scales
            .grfs_flags
            .clone()
            .map(|f| f[..num_chs.min(f.len())].to_vec());
        let mut c = Component {
            z_hat: z_hat.clone(),
            psi,
            scales,
            residual_q,
            mask,
            _charge: crate::mem::Charge::of_vec(&cube_flag),
            cube_flag,
            num_chs,
        };
        // 7a. This component's residual payload is coded now so that the big tensors it is
        //     built from can die here instead of after the other component's compress.
        let payload = stage!("ans", self.encode_residual(hdr, ccs, &c))?;
        let lef_channel = (ccs == 0 && params.lef)
            .then(|| filters::lef::reference_channel(&c.scales.scale_log))
            .transpose()?;
        if !keep_trace {
            c.psi = Tensor::zeros(0, 0, 0)?;
            c.scales.skip_scale_log = Tensor::zeros(0, 0, 0)?;
            c.scales.scale_log = Tensor::zeros(0, 0, 0)?;
            c.scales.likely = Tensor::zeros(0, 0, 0)?;
            c.residual_q = Tensor::zeros(0, 0, 0)?;
            c.mask = Tensor::zeros(0, 0, 0)?;
            c.cube_flag = Vec::new();
            c._charge.resize(0);
        }
        Ok(ComponentPass {
            component: c,
            payload,
            // `sup_info` for the chroma RDLR is this y_hat too.
            y_hat: (post_filters || params.experimental.num_ite_uv > 0).then_some(y_hat),
            rvs_enabled: params.rvs,
            grfs_channel_flags,
            cube_flags,
            y_rate_parts,
            efe_residual,
            efe_likely,
            lef_channel,
        })
    }

    /// `encode_y` / `_ac_encode_y` for one component: one payload per region, each walking the
    /// decoder's channel-chunk loop backwards (ANS is last-in-first-out).
    fn encode_residual(
        &self,
        hdr: &PictureHeader,
        ccs: usize,
        c: &Component,
    ) -> Result<Vec<Vec<u8>>> {
        let comp = &hdr.components[ccs];
        let (lh, lw) = hdr.latent_size(ccs);
        let (lh, lw) = (lh as usize, lw as usize);
        let num_chs = (comp.num_chs as usize).min(c.residual_q.c);
        let threads = comp.num_threads_r as usize;
        let grid = region_grid(hdr, ccs, Plane::Latent);
        let mut out = Vec::with_capacity(grid.core.len());
        let mut out_charge = crate::mem::Charge::EMPTY;
        let mut scratch_charge = crate::mem::Charge::EMPTY;
        let (mut sigma, mut coded, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for area in &grid.core {
            let (rh, rw) = (
                area.height.min(lh - area.y.min(lh)),
                area.width.min(lw - area.x.min(lw)),
            );
            let mut enc = self.tables.encoder(threads)?;
            if rh != 0 && rw != 0 {
                let step = channel_step(rh, rw, num_chs, threads);
                let chunks: Vec<usize> = (0..num_chs).step_by(step).collect();
                for &c0 in chunks.iter().rev() {
                    let c1 = (c0 + step).min(num_chs);
                    sigma.clear();
                    coded.clear();
                    values.clear();
                    for ch in c0..c1 {
                        for y in area.y..area.y + rh {
                            let row = (ch * lh + y) * lw + area.x;
                            sigma.extend(
                                c.scales.scale_log.data[row..row + rw]
                                    .iter()
                                    .map(|&s| distribution_index(s)),
                            );
                            coded.extend_from_slice(&c.mask.data[row..row + rw]);
                            values.extend_from_slice(&c.residual_q.data[row..row + rw]);
                        }
                    }
                    enc.encode_residual(&sigma, &coded, &values)?;
                }
            }
            scratch_charge.resize(
                crate::mem::vec_bytes(&sigma)
                    + crate::mem::vec_bytes(&coded)
                    + crate::mem::vec_bytes(&values),
            );
            let parts = enc.finish();
            out.push(join_threads(
                &parts.iter().map(|t| t.as_slice()).collect::<Vec<_>>(),
            ));
            out_charge.resize(out.iter().map(crate::mem::vec_bytes).sum());
        }
        Ok(out)
    }
}

/// Read a PNG into the 8-bit RGB picture [`Encoder::encode`] takes (`cli` feature, zenpng).
///
/// 16-bit and paletted PNGs are reduced to 8-bit RGB by zenpng; alpha is dropped, as the
/// reference's own PNG reader does.
#[cfg(feature = "cli")]
pub fn read_png_rgb8(bytes: &[u8]) -> Result<RgbImage> {
    let info = zenpng::probe(bytes).map_err(|e| Error::InvalidArgument(png_err(e)))?;
    let (w, h) = (info.width as usize, info.height as usize);
    if w == 0 || h == 0 {
        return Err(Error::InvalidArgument("empty PNG"));
    }
    let mut buf = alloc::vec![rgb::Rgb { r: 0u8, g: 0, b: 0 }; w * h];
    zenpng::PngDecoderConfig::new()
        .decode_into_rgb8(bytes, imgref::ImgRefMut::new(&mut buf, w, h))
        .map_err(|e| Error::InvalidArgument(png_err(e)))?;
    let mut data = Vec::with_capacity(w * h * 3);
    for p in &buf {
        data.extend_from_slice(&[p.r as u16, p.g as u16, p.b as u16]);
    }
    Ok(RgbImage {
        width: w,
        height: h,
        bit_depth: 8,
        data,
    })
}

/// Read a PNG at its own bit depth (`cli` feature, zenpng): an 8-bit file decodes to
/// `bit_depth` 8 as in [`read_png_rgb8`], a 16-bit file to `bit_depth` 16 — the reference's
/// `read_png` does the same (`uint16` -> `bit_depth` 16). Paletted and <16-bit PNGs still
/// decode to 8-bit RGB; alpha is dropped.
#[cfg(feature = "cli")]
pub fn read_png_rgb(bytes: &[u8]) -> Result<RgbImage> {
    let info = zenpng::probe(bytes).map_err(|e| Error::InvalidArgument(png_err(e)))?;
    if info.bit_depth != 16 {
        return read_png_rgb8(bytes);
    }
    let (w, h) = (info.width as usize, info.height as usize);
    if w == 0 || h == 0 {
        return Err(Error::InvalidArgument("empty PNG"));
    }
    let mut buf = alloc::vec![rgb::Rgb { r: 0u16, g: 0, b: 0 }; w * h];
    zenpng::PngDecoderConfig::new()
        .decode_into_rgb16(bytes, imgref::ImgRefMut::new(&mut buf, w, h))
        .map_err(|e| Error::InvalidArgument(png_err(e)))?;
    let mut data = Vec::with_capacity(w * h * 3);
    for p in &buf {
        data.extend_from_slice(&[p.r, p.g, p.b]);
    }
    Ok(RgbImage {
        width: w,
        height: h,
        bit_depth: 16,
        data,
    })
}

#[cfg(feature = "cli")]
fn png_err<E>(_e: E) -> &'static str {
    "the input is not a readable PNG"
}

/// `common_modules.py::compress`: the hyper-decoder and the context model region by region,
/// merged the way `merge_psi_overlaps_of_tiles` / `compress_ar_scale_tile` merge them. The
/// mirror of `decoder::reconstruct::reconstruct_latent_with`, and it must stay one.
/// `num_chs` is the header's coded channel count (`common_modules.num_chs`).
#[allow(clippy::too_many_arguments)]
fn compress_regions<Q: mcm::Quantiser>(
    eng: &Engine,
    hdr: &PictureHeader,
    ccs: usize,
    model: &CommonModel,
    z_hat: &Tensor<i8>,
    y: &Tensor<f32>,
    mask: &Tensor<bool>,
    q: &Q,
    num_chs: usize,
    img_h: usize,
    img_w: usize,
    lh: usize,
    lw: usize,
    psi_in: Option<&Tensor<f32>>,
    stop: &dyn enough::Stop,
) -> Result<mcm::Compressed> {
    let chs = model.chs;
    let independent = hdr.regions.is_some_and(|r| r.independent);
    // `regions == None` (the RDLR/per-tile path) is a single region covering the
    // caller's tensors — `y`/`z_hat` may be a picture tile, so the grids come
    // from the passed dims, not `hdr`'s picture dims.
    let (img_tiles, z_tiles, p_tiles, l_tiles) = if hdr.regions.is_some() {
        (
            region_grid(hdr, ccs, Plane::Image).extended,
            region_grid(hdr, ccs, Plane::HyperLatent).extended,
            region_grid(hdr, ccs, Plane::Psi).extended,
            region_grid(hdr, ccs, Plane::Latent).extended,
        )
    } else {
        (
            vec![Area::new(0, 0, img_w, img_h)],
            vec![Area::new(0, 0, z_hat.w, z_hat.h)],
            vec![Area::new(0, 0, lw.div_ceil(2), lh.div_ceil(2))],
            vec![Area::new(0, 0, lw, lh)],
        )
    };
    let n = img_tiles.len();
    let v = eng.tier.block();
    let (pic_h, pic_w) = (hdr.height as usize, hdr.width as usize);

    // 1. psi per region, merged (identical to the decoder's first loop). `psi_in`
    // is a precomputed `psi` — `z_hat` is fixed across RDLR iterations, so the
    // hyper-decoder is skipped when the caller passes its first iteration's `psi`.
    let mut psi = match psi_in {
        Some(p) => p.clone(),
        None => Tensor::<f32>::zeros(4 * chs, lh.div_ceil(2), lw.div_ceil(2))?,
    };
    let mut psi_single = None;
    for r in 0..n {
        if psi_in.is_some() {
            break;
        }
        stop.check()?;
        let (it, zt) = (img_tiles[r], z_tiles[r]);
        let (th, tw, divider) = if ccs == 0 {
            (it.height, it.width, 32)
        } else {
            (it.height.div_ceil(2), it.width.div_ceil(2), 16)
        };
        let out_h = (2 * zt.height)
            .checked_sub(hyper_crop(th, divider))
            .ok_or(Error::InvalidData("region geometry"))?;
        let out_w = (2 * zt.width)
            .checked_sub(hyper_crop(tw, divider))
            .ok_or(Error::InvalidData("region geometry"))?;
        let z_tile;
        let z = if n == 1 {
            z_hat
        } else {
            z_tile = z_hat.window(zt.x, zt.y, zt.width, zt.height)?;
            &z_tile
        };
        let t = model
            .hyper_decoder
            .forward_with(eng, z, out_h, out_w, stop)?;
        if n == 1 && t.h == psi.h && t.w == psi.w {
            psi_single = Some(t);
        } else {
            assign(&mut psi, p_tiles[r], &t.to_planar()?, (0, 0));
        }
        if let Some(p) = &psi_single {
            psi = p.to_planar()?;
        }
    }

    // 2. the residual per region, merged by cores.
    let mut residual_q = Tensor::<i16>::zeros(chs, lh, lw)?;
    let mut residual = Tensor::<f32>::zeros(chs, lh, lw)?;
    let mut y_hat = Tensor::<f32>::zeros(chs, lh, lw)?;
    let (cube_h, cube_w) = (
        lh.div_ceil(2).div_ceil(mcm::CUBE_SIZE),
        lw.div_ceil(2).div_ceil(mcm::CUBE_SIZE),
    );
    let mut cube_flag = alloc::vec![true; 4 * cube_h * cube_w];
    let mut tape = Vec::new();
    for r in 0..n {
        stop.check()?;
        let (lt, pt, it) = (l_tiles[r], p_tiles[r], img_tiles[r]);
        let (y_tile, mask_tile, psi_tile);
        let (yt, mt, psi_b) = match psi_single.take() {
            Some(p) => (y, mask, p),
            None => {
                y_tile = y.window(lt.x, lt.y, lt.width, lt.height)?;
                mask_tile = mask.window(lt.x, lt.y, lt.width, lt.height)?;
                psi_tile = psi.window(pt.x, pt.y, pt.width, pt.height)?;
                (&y_tile, &mask_tile, BTensor::from_planar(&psi_tile, v)?)
            }
        };
        let mut out = match &model.context {
            Some(ctx) => ctx.compress(eng, yt, &psi_b, q, mt, num_chs, SKIP_CUBE_THR, stop)?,
            None => compress_context_free(yt, &psi_b, q, mt, num_chs, SKIP_CUBE_THR)?,
        };
        // `compress`'s per-stage tape is the single region's whole-latent tape
        // when `n == 1` — `compress_backward` consumes it. n > 1 never calls the
        // backward, so the per-region tapes are dropped.
        if n == 1 {
            tape = std::mem::take(&mut out.tape);
        }
        // `compress_ar_scale_tile`: independent regions keep their whole tile, dependent ones
        // drop the half-overlap on every side facing another region.
        let (core, offset) = if independent || n == 1 {
            (lt, (0, 0))
        } else {
            let cut = HD_MCM_TILE_OVERLAP / 2 / 16;
            let left = if it.x == 0 { 0 } else { cut };
            let top = if it.y == 0 { 0 } else { cut };
            let right = if it.x + it.width >= pic_w { 0 } else { cut };
            let bottom = if it.y + it.height >= pic_h { 0 } else { cut };
            let (cw, ch) = (
                lt.width.checked_sub(left + right),
                lt.height.checked_sub(top + bottom),
            );
            let (Some(cw), Some(ch)) = (cw, ch) else {
                return Err(Error::InvalidData("region smaller than its overlap"));
            };
            (Area::new(lt.x + left, lt.y + top, cw, ch), (left, top))
        };
        assign(&mut residual_q, core, &out.residual_q, offset);
        assign(&mut residual, core, &out.residual, offset);
        assign(&mut y_hat, core, &out.y_hat, offset);
        // The cube flags of a region are merged whole, at the latent area downscaled by 16.
        let (rh, rw) = (
            lt.height.div_ceil(2).div_ceil(mcm::CUBE_SIZE),
            lt.width.div_ceil(2).div_ceil(mcm::CUBE_SIZE),
        );
        let (cx, cy) = (lt.x.div_ceil(16), lt.y.div_ceil(16));
        for phase in 0..4 {
            for y in 0..rh.min(cube_h.saturating_sub(cy)) {
                for x in 0..rw.min(cube_w.saturating_sub(cx)) {
                    cube_flag[(phase * cube_h + cy + y) * cube_w + cx + x] =
                        out.cube_flag[(phase * rh + y) * rw + x];
                }
            }
        }
    }
    Ok(mcm::Compressed {
        residual_q,
        residual,
        cube_flag,
        psi,
        y_hat,
        tape,
    })
}

/// The regions of one component's plane, in that plane's coordinates
/// (`calculate_region_coordinates` at depth 0, on the half-size plane for chroma).
fn region_area_grid(h: usize, w: usize, num_ver: usize, num_hor: usize) -> Vec<Area> {
    let axis = |size: usize, n: usize| -> Vec<(usize, usize)> {
        let region = (size.div_ceil(128) / n) * 128;
        (0..n)
            .map(|i| (i * region, if i + 1 < n { (i + 1) * region } else { size }))
            .collect()
    };
    let (ver, hor) = (axis(h, num_ver), axis(w, num_hor));
    let mut out = Vec::with_capacity(ver.len() * hor.len());
    for &(y0, y1) in &ver {
        for &(x0, x1) in &hor {
            out.push(Area::new(x0, y0, x1 - x0, y1 - y0));
        }
    }
    out
}

/// `quant_dequant` with the tools the encoder supports: the gain unit and RVS / GRFS.
pub(crate) struct EncoderQuantiser<'a> {
    scales: &'a ComponentScales,
    quality_map: Option<&'a QualityMap>,
}

impl mcm::Quantiser for EncoderQuantiser<'_> {
    #[inline]
    fn quantise(&self, ch: usize, index: usize, x: f32, coded: bool) -> (i16, f32) {
        let q = if coded {
            self.scales
                .quantize(self.quality_map, ch, index, x)
                .clamp(-32768.0, 32767.0)
                .round_ties_even()
        } else {
            0.0
        };
        (
            q as i16,
            self.scales.dequantize(self.quality_map, ch, index, q),
        )
    }

    /// The STE gain `d(quantize_resi(x))/dx` — `quantize_resi` is multiplicative,
    /// so the derivative is `quantize_resi(1.0)` at the position.
    #[inline]
    fn ste_gain(&self, ch: usize, index: usize) -> f32 {
        self.scales.quantize(self.quality_map, ch, index, 1.0)
    }

    /// `d(dequantize_resi(x))/dx` — `dequantize_resi(1.0)` at the position.
    #[inline]
    fn deq_gain(&self, ch: usize, index: usize) -> f32 {
        self.scales.dequantize(self.quality_map, ch, index, 1.0)
    }
}

/// `tiling.get_data` + `tiling.assign_data`: copy `src[:, oy.., ox..]` into `dst` at `core`,
/// clamped the way tensor slicing clamps (the same helper `decoder::reconstruct` uses for
/// regions, over any element type).
fn assign<T: Copy + Default>(
    dst: &mut Tensor<T>,
    core: Area,
    src: &Tensor<T>,
    (ox, oy): (usize, usize),
) {
    let h = core
        .height
        .min(src.h.saturating_sub(oy))
        .min(dst.h.saturating_sub(core.y));
    let w = core
        .width
        .min(src.w.saturating_sub(ox))
        .min(dst.w.saturating_sub(core.x));
    let (dw, sw) = (dst.w, src.w);
    for c in 0..dst.c.min(src.c) {
        for y in 0..h {
            let s: &[T] = &src.plane(c)[(oy + y) * sw + ox..][..w];
            let d = (core.y + y) * dw + core.x;
            dst.plane_mut(c)[d..d + w].copy_from_slice(s);
        }
    }
}

/// `_compress_ar_scale`'s branch for a component without a context model (chroma): the mean is
/// `psi` up-shuffled, and the cube flags come from the whole reconstruction
/// (`skip_mode.gen_skip_cubeflag`) rather than stage by stage. `num_chs` channels are coded;
/// the reference reconstructs the rest from `psi` alone (`y_rec_resi[:, num_chs:] = 0`), so
/// the tail channels' cube-flag error is their full residual `|y - psi|`, not the quantiser's.
pub(crate) fn compress_context_free<Q: mcm::Quantiser>(
    y: &Tensor<f32>,
    psi: &BTensor,
    q: &Q,
    mask: &Tensor<bool>,
    num_chs: usize,
    cube_thr: f32,
) -> Result<mcm::Compressed> {
    let (c, h, w) = (y.c, y.h, y.w);
    let mean = upshuffle_psi(psi, h, w)?;
    let mut residual_q = Tensor::<i16>::zeros(c, h, w)?;
    let mut residual = Tensor::<f32>::zeros(c, h, w)?;
    // Pass 1: the threshold mask alone; the error decides the cube flags.
    let (hh, hw) = (h.div_ceil(2), w.div_ceil(2));
    let (cube_h, cube_w) = (hh.div_ceil(mcm::CUBE_SIZE), hw.div_ceil(mcm::CUBE_SIZE));
    let mut cube_flag = alloc::vec![true; 4 * cube_h * cube_w];
    for ch in 0..c {
        let coded = ch < num_chs;
        for i in 0..h * w {
            let d = y.plane(ch)[i] - mean.plane(ch)[i];
            let e = if coded {
                let (_, dq) = q.quantise(ch, i, d, mask.plane(ch)[i]);
                (dq - d).abs()
            } else {
                d.abs()
            };
            if e > cube_thr {
                let (yy, xx) = (i / w, i % w);
                let phase = (yy % 2) * 2 + xx % 2;
                cube_flag[(phase * cube_h + yy / 2 / mcm::CUBE_SIZE) * cube_w
                    + xx / 2 / mcm::CUBE_SIZE] = false;
            }
        }
    }
    // Pass 2: with the cubes that must not be skipped. Uncoded channels stay zero
    // (`resi_q_full[:, num_chs:] = 0` / `resi_dq_full[:, num_chs:] = 0`).
    let mask2 = skip_mask_or_cubes(mask, &cube_flag, cube_h, cube_w);
    let mut y_hat = Tensor::<f32>::zeros(c, h, w)?;
    for ch in 0..num_chs.min(c) {
        for i in 0..h * w {
            let d = y.plane(ch)[i] - mean.plane(ch)[i];
            let (sym, dq) = q.quantise(ch, i, d, mask2.plane(ch)[i]);
            residual_q.plane_mut(ch)[i] = sym;
            residual.plane_mut(ch)[i] = dq;
            y_hat.plane_mut(ch)[i] = mean.plane(ch)[i] + dq;
        }
    }
    Ok(mcm::Compressed {
        residual_q,
        residual,
        cube_flag,
        y_hat,
        psi: Tensor::<f32>::zeros(1, 1, 1)?,
        tape: Vec::new(),
    })
}

/// `compress_context_free`'s input gradient (chroma RDLR VJP): the context-free
/// path's `y_hat = mean + resi_dq` with `mean = upshuffle_psi(psi)` — `mean`
/// carries no `y` dependence (psi is hyper-decoder output on fixed `z_hat`), so
/// `d(y)` is only the STE-gated `resi` path `ste_gain·(d_resi + d(y_hat)·deq_gain)`
/// under `mask2 = skip_mask_or_cubes`; `d(mean)` would feed `psi`/`z`, which
/// `process_y` does not optimise.
pub(crate) fn compress_context_free_backward<Q: mcm::Quantiser>(
    y: &Tensor<f32>,
    mask: &Tensor<bool>,
    cube_flag: &[bool],
    num_chs: usize,
    q: &Q,
    d_out_yhat: &Tensor<f32>,
    d_out_resihat: &Tensor<f32>,
) -> Result<Tensor<f32>> {
    let (c, h, w) = (y.c, y.h, y.w);
    let (hh, hw) = (h.div_ceil(2), w.div_ceil(2));
    let (cube_h, cube_w) = (hh.div_ceil(mcm::CUBE_SIZE), hw.div_ceil(mcm::CUBE_SIZE));
    let mask2 = skip_mask_or_cubes(mask, cube_flag, cube_h, cube_w);
    let mut d_y = Tensor::<f32>::zeros(c, h, w)?;
    for ch in 0..num_chs.min(c) {
        let (dyh, dr, m) = (
            d_out_yhat.plane(ch),
            d_out_resihat.plane(ch),
            mask2.plane(ch),
        );
        for i in 0..h * w {
            if m[i] {
                d_y.plane_mut(ch)[i] = q.ste_gain(ch, i) * (dr[i] + dyh[i] * q.deq_gain(ch, i));
            }
        }
    }
    Ok(d_y)
}

/// `torch.logical_or(mask2, cube_flags_full)` at latent resolution.
fn skip_mask_or_cubes(
    mask: &Tensor<bool>,
    cube_flag: &[bool],
    cube_h: usize,
    cube_w: usize,
) -> Tensor<bool> {
    let mut out = mask.clone();
    let (c, h, w) = (mask.c, mask.h, mask.w);
    for y in 0..h {
        for x in 0..w {
            let phase = (y % 2) * 2 + x % 2;
            let flag = cube_flag
                [(phase * cube_h + y / 2 / mcm::CUBE_SIZE) * cube_w + x / 2 / mcm::CUBE_SIZE];
            if !flag {
                for ch in 0..c {
                    out.data[(ch * h + y) * w + x] = true;
                }
            }
        }
    }
    out
}

/// `EFElinear.compress`'s `org_img_i`: the source's planes in `[0, 255]` at its own
/// chroma subsampling (`img.to_YUV_()` + `convert_range_`), as decoder-side `Planes`.
fn efe_source_planes(
    src: &Source<'_>,
    meta: &SourceMeta,
) -> Result<crate::decoder::reconstruct::Planes> {
    let sp = colour::source_planes(src, meta)?;
    Ok(crate::decoder::reconstruct::Planes {
        y: Tensor::from_vec(1, src.height(), src.width(), sp.luma)?,
        u: Tensor::from_vec(1, sp.chroma_height, sp.chroma_width, sp.u)?,
        v: Tensor::from_vec(1, sp.chroma_height, sp.chroma_width, sp.v)?,
    })
}

/// The picture header of a fixed-model, single-region, tools-off encode.
fn picture_header(
    width: u32,
    height: u32,
    model_id: u8,
    beta_displacement_log: [i32; 2],
    params: EncodeParams,
    meta: &SourceMeta,
) -> PictureHeader {
    use OperatingPoint::{Bop, Hop, Sop};
    let op = params.op;
    let regions = params.regions.and_then(|mode| {
        let (num_ver, num_hor) = region_counts(height as usize, width as usize)?;
        let independent = mode == RegionMode::Independent;
        Some(Regions {
            num_ver,
            num_hor,
            independent,
            hyper_decoder_overlap: if independent {
                0
            } else {
                HYPER_DECODER_OVERLAP
            },
            mcm_overlap: if independent { 0 } else { MCM_OVERLAP },
        })
    });
    let independent = regions.filter(|r| r.independent);
    // `cfg/profiles/{simple,base,high}.json`.
    let (decoder_profile_id, synthesis_transforms) = match op {
        Sop => (0, alloc::vec![Sop]),
        Bop => (1, alloc::vec![Bop, Sop]),
        Hop => (2, alloc::vec![Hop, Bop, Sop]),
    };
    PictureHeader {
        stream_profile_idc: 0,
        decoder_profile_id,
        synthesis_transforms,
        level_idc: LEVEL_IDC,
        width,
        height,
        diff_display_width: params.diff_display.0,
        diff_display_height: params.diff_display.1,
        bit_depth: meta.bit_depth,
        s_ver: meta.s_ver,
        s_hor: meta.s_hor,
        c_ver: meta.c_ver,
        c_hor: meta.c_hor,
        colour_transform: meta.colour_transform.clone(),
        model_id,
        num_threads_z: params.num_threads_z,
        beta_displacement_log,
        regions,
        // `tile_manager_synthesis` is set up from the coded luma size for both components.
        components: [0, 1].map(|ccs| ComponentHeader {
            num_threads_r: params.num_threads_r,
            num_chs: params.num_chs[ccs].min(LATENT_CHANNELS[ccs] as u16),
            cube_flags: None,
            rvs_enabled: false,
            grfs_channel_flags: None,
            synthesis_tiling: tiles::synthesis_tiling(
                height as usize,
                width as usize,
                independent.map(|r| (r.num_ver as usize, r.num_hor as usize)),
            ),
        }),
        quality_map: None,
    }
}
