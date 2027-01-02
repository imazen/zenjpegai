//! Command line front end: `zenjpegai encode in.png out.bits`, `zenjpegai decode in.bits
//! out.png`, `zenjpegai info in.bits`.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use jpegai::header::OperatingPoint;
use jpegai::model::{self, ModelDir};
use jpegai::nn::fast::{Engine, Tier};
use jpegai::weights::packed::{PackedBundle, Recorder};

/// The upstream licence travels inside every bundle: the weights are upstream's.
const UPSTREAM_NOTICE: &str = concat!(
    "Model weights: JPEG AI reference software (https://gitlab.com/wg1/jpeg-ai/jpeg-ai-reference-software), ",
    "repacked without modification by zenjpegai.\n\n",
    include_str!("../../upstream-notices/LICENSE")
);
use jpegai::zenpixels::{ImageBuf, ImageSignal, PixelBuf, PixelFormat, SampleLayout, SampleType};
use jpegai::{Decoder, EncodeParams, Encoder};
use zencodec::encode::{EncodeJob, Encoder as _, EncoderConfig as _};

const USAGE: &str = "\
zenjpegai - JPEG AI (ISO/IEC 6048) codec

USAGE:
    zenjpegai encode <in.png | in.yuv> <out.bits> [--model <0..3>] [--beta-disp <n>] [--op <sop|bop|hop>]
    zenjpegai encode <in.png | in.yuv> <out.bits> --bpp <r> [--op <sop|bop|hop>]
    zenjpegai decode <in.bits> <out.png | out.yuv> [options]
    zenjpegai info <in.bits>
    zenjpegai pack-models --models <dir> --out <file.zjb> [--model <0..3>]... [--op <sop|bop|hop>]...
                          [--only <common|synthesis>] [--f16]
    zenjpegai preload <in.bits>      load the networks the stream needs, decode nothing

OPTIONS:
    --models <path>    directory of upstream checkpoints (the reference software's models/), or a
                       packed bundle written by `pack-models`; default: $ZENJPEGAI_MODELS
    --op <sop|bop|hop> encode: the operating point to code for (default: bop). decode: the
                       synthesis transform to use (default: the stream's first listed one)
    --beta-disp <n>    encode: quantiser displacement, -1069..702 (default 0; lower = lower rate)
    --bpp <r>          encode: target bits per pixel; searches the model and the displacement
                       (rate matching) instead of taking --model / --beta-disp
    --rate-estimate <coded|likelihood>
                       encode: what --bpp measures each trial with; `likelihood` is the
                       reference's `ECLibLH` estimate and picks the same (model, beta)
    --c-ver <1|2>      encode: code the chroma at half vertical resolution
                       (-c_ver_value; default: the source's subsampling)
    --c-hor <1|2>      encode: the same, horizontally (-c_hor_value)
    --diff-display <w,h>  encode: do not display the last w columns / h rows
    --rvs --grfs       encode: residual variance scaling / channel gain flags
    --lsbs             encode: latent scaling before synthesis (a decoder-side tool)
    --lef              encode: signal the luma edge post-filter (LEF_chIdx is derived)
    --eicci            encode: search and signal the eICCI post-filter (4:4:4 sources)
    --eicci-loss <mse|ms-ssim|mixed>
                       encode: eICCI selection loss (default: the shipped `mixed`)
    --eicci-long-list  encode: eICCI candidates from the whole bank, not the short lists
    --eicci-tile-samples <n>
                       encode: eICCI tile budget (numSamplesPerTile; default 4194304,
                       -1 tiles never)
    --efe-linear       encode: search and signal the EFE linear post-filter
    --efe-dctif-only   encode: signal EFE linear with no filters (DCTIF_only)
    --efe-nonlinear    encode: search and signal the EFE non-linear post-filter
    --tools-on         encode: every coding tool (the reference's cfg/tools_on.json:
                       --rvs --grfs --lsbs --lef --efe-linear --efe-nonlinear --eicci)
    --ans-threads <n>  encode: ANS threads per substream (1, 2, 4, 8 or 16)
    --regions <mode>   encode: region partitioning, `dependent` or `independent` (large
                       pictures only; the grid follows the picture size)
    --quality-map <p>  encode: grayscale or RGB mask PNG; white areas get higher quality
                       (the reference's qp_map_type 3)
    --num-chs <y,uv>   encode: code only the first y / uv latent channels (the stream's
                       num_chs; the decoder reconstructs the rest from the mean)
    --precision <p>    encode: float-math precision, `exact` (default; f64 accumulation,
                       bit-identical to the reference) or `fast` (f32 accumulation in the
                       heavy kernels — the TAM attention and the RDLR backward — opt-in,
                       quicker, and not bit-matched to the reference)
    --clipping         encode: the reference's `clipping_mode` — apply the checkpoint's
                       `clip_thres` per-channel clamp after every analysis and
                       hyper-encoder conv (a no-op on shipped weights, which carry none)
    --uv-beta-search   encode --bpp only: the reference's `independent_beta_UV = 0` — search
                       a chroma quantiser displacement independently of the luma's by the
                       decode-scored `find_loss` objective (deterministic; upstream's
                       hyperopt run crashes)
    --max-channels <y,uv>  progressive decode: read only the first latent channels
    --single-thread    do not use the thread pool
    --scalar           no SIMD (for debugging; every tier produces identical pixels)
    --repeat <n>       decode n times and print per-run timing (models stay loaded)
    --time             print timing
    --stats            print the per-stage decode breakdown (TSV on stderr)
    --pool-mb <n>      cap the recycled-buffer pool at n MiB (default 1024; 0 = no recycling)
    --memory-budget <n>
                       cap the heap all decodes/encodes may hold at once, in bytes: a job
                       whose estimate does not fit waits for room (admission control; see
                       MemoryBudget in the library docs)
    --memory-report    print the tracked-heap MemoryReport after the run (stderr, TSV)
    --discard          decode only, write no file (profiling; <out.png> is ignored)

pack-models writes a ZJB1 bundle holding only the tensors the decoder reads for the given models
(default: all four) and operating points (default: all three), byte for byte: pixels decoded
from a bundle are identical to pixels decoded from the .pth files. `--only common` keeps the
per-model entropy / latent networks, `--only synthesis` the per-(model, operating point) synthesis
transforms: a client that has the common part of a model fetches only the other for a new
operating point (`PackedBundle::add` merges them). `--f16` writes a ZJB2 bundle instead: the
float network weights are stored as f16 (round to nearest even), halving their bytes; integer
tensors and the `vr_vec.c` gain table stay exact, and the loader upcasts to f32 on read, so
decode output differs from f32 bundles only by the f16 rounding of the float weights.
";

struct Args {
    positional: Vec<String>,
    models: Option<PathBuf>,
    op: Option<OperatingPoint>,
    max_channels: (Option<u16>, Option<u16>),
    ops: Vec<OperatingPoint>,
    model_ids: Vec<usize>,
    out: Option<PathBuf>,
    only: Option<String>,
    beta_disp: i32,
    bpp: Option<f64>,
    rate_estimate: jpegai::encoder::RateEstimate,
    c_ver: Option<u8>,
    c_hor: Option<u8>,
    diff_display: (u8, u8),
    rvs: bool,
    grfs: bool,
    lsbs: bool,
    lef: bool,
    eicci: Option<jpegai::encoder::EicciConfig>,
    efe_linear: bool,
    efe_dctif_only: bool,
    efe_nonlinear: bool,
    tools_on: bool,
    ans_threads: u8,
    regions: Option<jpegai::encoder::RegionMode>,
    rdlr: bool,
    clipping: bool,
    uv_beta_search: bool,
    /// `numIteYChroma` — chroma RDLR iterations (`RDLRCompUV`).
    num_ite_uv: usize,
    num_ite_z: usize,
    precision: jpegai::nn::fast::Precision,
    num_chs: Option<(u16, u16)>,
    quality_map: Option<PathBuf>,
    qp_map: Option<String>,
    single_thread: bool,
    scalar: bool,
    f16: bool,
    mlz: bool,
    repeat: usize,
    time: bool,
    stats: bool,
    discard: bool,
    pool_mb: Option<usize>,
    memory_budget: Option<u64>,
    memory_report: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        positional: Vec::new(),
        models: std::env::var_os("ZENJPEGAI_MODELS").map(PathBuf::from),
        op: None,
        max_channels: (None, None),
        ops: Vec::new(),
        model_ids: Vec::new(),
        out: None,
        only: None,
        beta_disp: 0,
        bpp: None,
        rate_estimate: jpegai::encoder::RateEstimate::Coded,
        c_ver: None,
        c_hor: None,
        diff_display: (0, 0),
        rvs: false,
        grfs: false,
        lsbs: false,
        lef: false,
        eicci: None,
        efe_linear: false,
        efe_dctif_only: false,
        efe_nonlinear: false,
        tools_on: false,
        ans_threads: 1,
        regions: None,
        rdlr: false,
        clipping: false,
        uv_beta_search: false,
        num_ite_uv: 0,
        num_ite_z: 0,
        precision: jpegai::nn::fast::Precision::Exact,
        num_chs: None,
        quality_map: None,
        qp_map: None,
        single_thread: false,
        scalar: false,
        f16: false,
        mlz: false,
        repeat: 1,
        time: false,
        stats: false,
        discard: false,
        pool_mb: None,
        memory_budget: None,
        memory_report: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--models" => a.models = Some(PathBuf::from(value("--models")?)),
            "--op" => {
                let op = match value("--op")?.as_str() {
                    "sop" => OperatingPoint::Sop,
                    "bop" => OperatingPoint::Bop,
                    "hop" => OperatingPoint::Hop,
                    other => return Err(format!("unknown operating point `{other}`")),
                };
                a.op = Some(op);
                a.ops.push(op);
            }
            "--model" => {
                let id: usize = value("--model")?
                    .parse()
                    .map_err(|e| format!("--model: {e}"))?;
                if id >= jpegai::model::MODEL_BETAS.len() {
                    return Err(format!("--model: {id} is not one of 0..=3"));
                }
                a.model_ids.push(id);
            }
            "--only" => {
                let v = value("--only")?;
                if v != "common" && v != "synthesis" {
                    return Err(format!("--only: `{v}` is not `common` or `synthesis`"));
                }
                a.only = Some(v);
            }
            "--out" => a.out = Some(PathBuf::from(value("--out")?)),
            "--regions" => {
                a.regions = Some(match value("--regions")?.as_str() {
                    "dependent" => jpegai::encoder::RegionMode::Dependent,
                    "independent" => jpegai::encoder::RegionMode::Independent,
                    other => return Err(format!("--regions: unknown mode `{other}`")),
                });
            }
            "--quality-map" => a.quality_map = Some(PathBuf::from(value("--quality-map")?)),
            "--qp-map" => a.qp_map = Some(value("--qp-map")?),
            "--rdlr" => a.rdlr = true,
            "--clipping" => a.clipping = true,
            "--uv-beta-search" => a.uv_beta_search = true,
            "--num-ite-uv" => {
                a.num_ite_uv = value("--num-ite-uv")?
                    .parse()
                    .map_err(|_| "--num-ite-uv <int>")?;
            }
            "--num-ite-z" => {
                a.num_ite_z = value("--num-ite-z")?
                    .parse()
                    .map_err(|_| "--num-ite-z <int>")?;
            }
            "--rvs" => a.rvs = true,
            "--grfs" => a.grfs = true,
            "--lsbs" => a.lsbs = true,
            "--lef" => a.lef = true,
            "--eicci" => a.eicci = Some(Default::default()),
            "--eicci-loss" => {
                let cfg = a.eicci.get_or_insert_with(Default::default);
                cfg.loss = match value("--eicci-loss")?.as_str() {
                    "mse" => jpegai::encoder::EicciLoss::Mse,
                    "ms-ssim" => jpegai::encoder::EicciLoss::MsSsim,
                    "mixed" => jpegai::encoder::EicciLoss::Mixed,
                    other => return Err(format!("--eicci-loss: unknown loss `{other}`")),
                };
            }
            "--eicci-long-list" => {
                a.eicci.get_or_insert_with(Default::default).short_list = false;
            }
            "--eicci-tile-samples" => {
                let v = value("--eicci-tile-samples")?;
                let cfg = a.eicci.get_or_insert_with(Default::default);
                cfg.tile_samples = if v == "-1" {
                    u32::MAX
                } else {
                    v.parse()
                        .map_err(|e| format!("--eicci-tile-samples: {e}"))?
                };
            }
            "--tools-on" => a.tools_on = true,
            "--efe-linear" => a.efe_linear = true,
            "--efe-dctif-only" => {
                a.efe_linear = true;
                a.efe_dctif_only = true;
            }
            "--efe-nonlinear" => a.efe_nonlinear = true,
            "--ans-threads" => {
                a.ans_threads = value("--ans-threads")?
                    .parse()
                    .map_err(|e| format!("--ans-threads: {e}"))?;
            }
            "--bpp" => {
                a.bpp = Some(value("--bpp")?.parse().map_err(|e| format!("--bpp: {e}"))?);
            }
            "--rate-estimate" => {
                a.rate_estimate = match value("--rate-estimate")?.as_str() {
                    "coded" => jpegai::encoder::RateEstimate::Coded,
                    "likelihood" => jpegai::encoder::RateEstimate::Likelihood,
                    other => return Err(format!("--rate-estimate: unknown mode `{other}`")),
                };
            }
            "--c-ver" | "--c-hor" => {
                let v: u8 = value(&arg)?.parse().map_err(|e| format!("{arg}: {e}"))?;
                if v != 1 && v != 2 {
                    return Err(format!("{arg}: {v} is not 1 or 2"));
                }
                if arg == "--c-ver" {
                    a.c_ver = Some(v);
                } else {
                    a.c_hor = Some(v);
                }
            }
            "--diff-display" => {
                let v = value("--diff-display")?;
                let (w, h) = v
                    .split_once(',')
                    .ok_or("--diff-display wants <width>,<height>")?;
                let parse = |s: &str| s.parse::<u8>().map_err(|e| format!("--diff-display: {e}"));
                let (w, h) = (parse(w)?, parse(h)?);
                if w > 63 || h > 63 {
                    return Err("--diff-display: each component is a 6-bit field, below 64".into());
                }
                a.diff_display = (w, h);
            }
            "--beta-disp" => {
                a.beta_disp = value("--beta-disp")?
                    .parse()
                    .map_err(|e| format!("--beta-disp: {e}"))?;
            }
            "--precision" => {
                a.precision = match value("--precision")?.as_str() {
                    "exact" => jpegai::nn::fast::Precision::Exact,
                    "fast" => jpegai::nn::fast::Precision::Approximate,
                    other => return Err(format!("--precision: unknown mode '{other}'")),
                };
            }
            "--num-chs" => {
                let v = value("--num-chs")?;
                let (y, uv) = v.split_once(',').ok_or("--num-chs wants <y,uv>")?;
                let parse = |s: &str| s.parse::<u16>().map_err(|e| format!("--num-chs: {e}"));
                a.num_chs = Some((parse(y)?, parse(uv)?));
            }
            "--max-channels" => {
                let v = value("--max-channels")?;
                let (y, uv) = v.split_once(',').ok_or("--max-channels wants <y,uv>")?;
                let parse = |s: &str| s.parse::<u16>().map_err(|e| format!("--max-channels: {e}"));
                a.max_channels = (Some(parse(y)?), Some(parse(uv)?));
            }
            "--single-thread" => a.single_thread = true,
            "--scalar" => a.scalar = true,
            "--f16" => a.f16 = true,
            "--mlz" => a.mlz = true,
            "--repeat" => {
                a.repeat = value("--repeat")?
                    .parse()
                    .map_err(|e| format!("--repeat: {e}"))?;
                a.time = true;
            }
            "--time" => a.time = true,
            "--stats" => a.stats = true,
            "--discard" => a.discard = true,
            "--pool-mb" => {
                a.pool_mb = Some(
                    value("--pool-mb")?
                        .parse()
                        .map_err(|e| format!("--pool-mb: {e}"))?,
                )
            }
            "--memory-budget" => {
                a.memory_budget = Some(
                    value("--memory-budget")?
                        .parse()
                        .map_err(|e| format!("--memory-budget: {e}"))?,
                )
            }
            "--memory-report" => a.memory_report = true,
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown option `{s}`")),
            _ => a.positional.push(arg),
        }
    }
    Ok(a)
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let pos: Vec<&str> = args.positional.iter().map(String::as_str).collect();
    match pos.as_slice() {
        ["info", input] => {
            let stream = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
            // Headers need no checkpoints.
            let headers = Decoder::new("")
                .read_headers(&stream)
                .map_err(|e| format!("{e:?}"))?;
            println!("{headers:#?}");
            Ok(())
        }
        ["pack-models"] => {
            let models = args
                .models
                .ok_or("no checkpoint directory: pass --models or set ZENJPEGAI_MODELS")?;
            let out = args.out.ok_or("pack-models needs --out <file>")?;
            let ids = if args.model_ids.is_empty() {
                (0..jpegai::model::MODEL_BETAS.len()).collect()
            } else {
                args.model_ids
            };
            let ops = if args.ops.is_empty() {
                vec![
                    OperatingPoint::Sop,
                    OperatingPoint::Bop,
                    OperatingPoint::Hop,
                ]
            } else {
                args.ops
            };
            // Loading is where the decoder reads tensors; the tier does not change which.
            let eng = Engine::with(Tier::Scalar, false);
            let rec = Recorder::new(ModelDir::new(&models));
            let (common, synthesis) = match args.only.as_deref() {
                Some("common") => (true, false),
                Some(_) => (false, true),
                None => (true, true),
            };
            for &id in &ids {
                for ccs in 0..2 {
                    if common {
                        model::load_common(&rec, id, ccs, &eng).map_err(|e| format!("{e:?}"))?;
                    }
                }
                for &op in ops.iter().filter(|_| synthesis) {
                    model::load_synthesis_primary(&rec, id, op, &eng)
                        .map_err(|e| format!("{e:?}"))?;
                    model::load_synthesis_secondary(&rec, id, op, &eng)
                        .map_err(|e| format!("{e:?}"))?;
                }
            }
            if args.f16 && args.mlz {
                return Err("pack-models: --f16 and --mlz are mutually exclusive".into());
            }
            let bundle = if args.mlz {
                rec.pack_mlz(UPSTREAM_NOTICE)
                    .map_err(|e| format!("{e:?}"))?
            } else if args.f16 {
                rec.pack_f16(UPSTREAM_NOTICE)
                    .map_err(|e| format!("{e:?}"))?
            } else {
                rec.pack(UPSTREAM_NOTICE).map_err(|e| format!("{e:?}"))?
            };
            let packed = PackedBundle::parse(bundle.clone()).map_err(|e| format!("{e:?}"))?;
            let mut source_bytes = 0u64;
            for rel in packed.paths() {
                source_bytes += std::fs::metadata(models.join(rel)).map_or(0, |m| m.len());
            }
            std::fs::write(&out, &bundle).map_err(|e| format!("{out:?}: {e}"))?;
            eprintln!(
                "{}: {} files, {} bytes (from {} bytes of .pth)",
                out.display(),
                packed.paths().count(),
                bundle.len(),
                source_bytes
            );
            Ok(())
        }
        ["preload", input] => {
            let models = args
                .models
                .ok_or("no checkpoint directory: pass --models or set ZENJPEGAI_MODELS")?;
            let stream = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
            let t = Instant::now();
            Decoder::new(models)
                .operating_point(args.op)
                .preload(&stream)
                .map_err(|e| format!("{e:?}"))?;
            eprintln!("models loaded: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            Ok(())
        }
        ["encode", input, output] => {
            let models = args
                .models
                .ok_or("no checkpoint directory: pass --models or set ZENJPEGAI_MODELS")?;
            if models.is_file() {
                return Err(
                    "the encoder needs the checkpoint directory, not a packed bundle \
                            (bundles hold decoder tensors only)"
                        .into(),
                );
            }
            let tier = if args.scalar {
                Tier::Scalar
            } else {
                Tier::detect()
            };
            let engine = Engine::with(tier, !args.single_thread && cfg!(feature = "parallel"));
            if let Some(mb) = args.pool_mb {
                jpegai::nn::fast::set_pool_limit(mb << 20);
            }
            let bytes = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
            // `read_file`: ".yuv" is planar YUV, size/depth/format from the file name;
            // anything else is PNG.
            let image = if input.to_lowercase().ends_with("yuv") {
                ImageBuf::from_primary(
                    jpegai::encoder::read_yuv(input, &bytes).map_err(|e| format!("{e:?}"))?,
                )
            } else {
                ImageBuf::from_primary(
                    jpegai::encoder::read_png(&bytes).map_err(|e| format!("{e:?}"))?,
                )
            };
            // The tool set comes from `EncodeParams::tools_on` itself, so a tool added to
            // the preset reaches `--tools-on` without another list to keep in sync; the
            // individual `--rvs`/`--eicci`/… flags then layer on top.
            let mut params = if args.tools_on {
                EncodeParams::tools_on()
            } else {
                EncodeParams::default()
            };
            params.model_id = args.model_ids.first().copied().unwrap_or(1) as u8;
            params.beta_displacement_log = [args.beta_disp; 2];
            params.op = args.op.unwrap_or(OperatingPoint::Bop);
            params.rvs |= args.rvs;
            params.grfs |= args.grfs;
            params.lsbs |= args.lsbs;
            params.lef |= args.lef;
            params.eicci = args.eicci.or(params.eicci);
            params.efe_linear |= args.efe_linear;
            params.efe_dctif_only |= args.efe_dctif_only;
            params.efe_nonlinear |= args.efe_nonlinear;
            params.num_threads_z = args.ans_threads;
            params.num_threads_r = args.ans_threads;
            params.regions = args.regions;
            params.rdlr |= args.rdlr;
            params.experimental.clipping |= args.clipping;
            params.experimental.uv_beta_search |= args.uv_beta_search;
            params.experimental.num_ite_uv = params.experimental.num_ite_uv.max(args.num_ite_uv);
            params.experimental.num_ite_z = params.experimental.num_ite_z.max(args.num_ite_z);
            if args.num_ite_uv > 0 {
                params.experimental.num_ite_uv = args.num_ite_uv;
            }
            params.precision = args.precision;
            params.c_ver = args.c_ver;
            params.c_hor = args.c_hor;
            params.diff_display = args.diff_display;
            params.rate_estimate = args.rate_estimate;
            if let Some((y, uv)) = args.num_chs {
                params.num_chs = [y, uv];
            }
            // `--quality-map` (a PNG mask, `qp_map_type` 3) or `--qp-map` (the other
            // generators: `noise:`/`roi:`/`variance`, upstream's qp_map_type 2/1/0).
            if args.quality_map.is_some() && args.qp_map.is_some() {
                return Err("--quality-map and --qp-map are mutually exclusive".into());
            }
            let latent_hw = (
                (image.height() as usize).div_ceil(16),
                (image.width() as usize).div_ceil(16),
            );
            let quality_map = match &args.qp_map {
                None => None,
                Some(spec) => {
                    let (h, w) = latent_hw;
                    let parse_i = |s: &str| s.parse::<i32>();
                    let parse_u = |s: &str| s.parse::<usize>();
                    let m = if spec == "variance" {
                        let (input, _, _) = jpegai::encoder::preprocess(
                            image.as_view(),
                            params.c_ver,
                            params.c_hor,
                        )
                        .map_err(|e| format!("{e:?}"))?;
                        let luma = input.luma;
                        jpegai::tools::qualmap::QualityMap::from_variance(&luma, 16)
                    } else if let Some(body) = spec.strip_prefix("noise:") {
                        let p: Vec<&str> = body.split(',').collect();
                        if p.len() != 3 {
                            return Err("--qp-map noise:<block>,<min>,<max>".into());
                        }
                        jpegai::tools::qualmap::QualityMap::from_noise(
                            parse_u(p[0]).map_err(|_| "--qp-map noise: bad block")?,
                            parse_i(p[1]).map_err(|_| "--qp-map noise: bad min")?,
                            parse_i(p[2]).map_err(|_| "--qp-map noise: bad max")?,
                            h,
                            w,
                        )
                    } else if let Some(body) = spec.strip_prefix("roi:") {
                        let mut rois = Vec::new();
                        for rect in body.split(';') {
                            let p: Vec<usize> = rect
                                .split(',')
                                .map(|s| s.parse::<usize>())
                                .collect::<std::result::Result<_, _>>()
                                .map_err(|_| "--qp-map roi:<x>,<y>,<wid>,<hei>;...")?;
                            if p.len() != 4 {
                                return Err("--qp-map roi:<x>,<y>,<wid>,<hei>;...".into());
                            }
                            rois.push((p[0], p[1], p[2], p[3]));
                        }
                        jpegai::tools::qualmap::QualityMap::from_roi_rects(&rois, h, w)
                    } else {
                        return Err(
                            "--qp-map: `variance`, `noise:<block>,<min>,<max>` or `roi:<x>,<y>,<wid>,<hei>;...`"
                                .into(),
                        );
                    };
                    Some(m.map_err(|e| format!("{e:?}"))?)
                }
            };
            // `--quality-map`: a grayscale or RGB mask at picture resolution, white = region of interest.
            let quality_map = match (quality_map, &args.quality_map) {
                (Some(m), _) => Some(m),
                (None, None) => None,
                (None, Some(path)) => {
                    let bytes = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
                    let mask = jpegai::encoder::read_png(&bytes).map_err(|e| format!("{e:?}"))?;
                    Some(
                        jpegai::QualityMap::from_roi_mask(mask.as_view(), latent_hw.0, latent_hw.1)
                            .map_err(|e| format!("{e:?}"))?,
                    )
                }
            };
            let encoder = Encoder::with_engine(models, engine)
                .budget(args.memory_budget.map(jpegai::MemoryBudget::new));
            let mut stream = Vec::new();
            for run in 0..args.repeat.max(1) {
                let t = Instant::now();
                stream = match args.bpp {
                    None if args.memory_report || quality_map.is_some() => {
                        let (stream, context, _) = encoder
                            .encode_image_report(
                                image.as_view(),
                                params,
                                quality_map.as_ref(),
                                &enough::Unstoppable,
                            )
                            .map_err(|e| format!("{e:?}"))?;
                        if context.is_some() {
                            return Err(
                                "the output file cannot carry the external HDR color context"
                                    .into(),
                            );
                        }
                        stream
                    }
                    None => encoder
                        .encode_image(image.as_view(), params)
                        .map_err(|e| format!("{e:?}"))?,
                    Some(bpp) => {
                        let (s, m) = encoder
                            .encode_image_to_bpp(image.as_view(), bpp, params)
                            .map_err(|e| format!("{e:?}"))?;
                        if run == 0 {
                            eprintln!(
                                "rate matching: model {} beta-disp {} -> {:.4} bpp{} \
                                 (target {bpp}, {} trial encodes)",
                                m.model_id,
                                m.beta_displacement_log,
                                m.bpp,
                                m.estimated_bpp
                                    .map(|e| format!(", estimated {e:.4}"))
                                    .unwrap_or_default(),
                                m.trials
                            );
                        }
                        s
                    }
                };
                if args.time {
                    eprintln!(
                        "encode {run}: {:.1} ms ({}x{}, {:?}{})",
                        t.elapsed().as_secs_f64() * 1e3,
                        image.width(),
                        image.height(),
                        engine.tier,
                        if run == 0 {
                            ", includes model load"
                        } else {
                            ""
                        },
                    );
                }
            }
            std::fs::write(output, &stream).map_err(|e| format!("{output}: {e}"))?;
            eprintln!(
                "{output}: {} bytes ({:.4} bpp)",
                stream.len(),
                stream.len() as f64 * 8.0 / (f64::from(image.width()) * f64::from(image.height()))
            );
            if args.memory_report {
                let est = encoder.estimate_memory(
                    image.width() as u64,
                    image.height() as u64,
                    params.op,
                    args.bpp.is_some(),
                );
                eprintln!("estimate_live_bytes\t{}", est.live_bytes);
                eprintln!("estimate_peak_bytes\t{}", est.peak_bytes());
                print_memory_report(&encoder.memory_report());
            }
            Ok(())
        }
        ["decode", input, output] => {
            let models = args
                .models
                .ok_or("no checkpoint directory: pass --models or set ZENJPEGAI_MODELS")?;
            let tier = if args.scalar {
                Tier::Scalar
            } else {
                Tier::detect()
            };
            let engine = Engine::with(tier, !args.single_thread && cfg!(feature = "parallel"));
            let stream = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
            if let Some(mb) = args.pool_mb {
                jpegai::nn::fast::set_pool_limit(mb << 20);
            }
            let decoder = if models.is_file() {
                let bytes = std::fs::read(&models).map_err(|e| format!("{models:?}: {e}"))?;
                let bundle = PackedBundle::parse(bytes).map_err(|e| format!("{e:?}"))?;
                Decoder::with_source(Box::new(bundle), engine)
            } else {
                Decoder::with_engine(models, engine)
            }
            .operating_point(args.op)
            .max_channels(args.max_channels.0, args.max_channels.1)
            .budget(args.memory_budget.map(jpegai::MemoryBudget::new));
            let mut image = None;
            for run in 0..args.repeat.max(1) {
                let t = Instant::now();
                let (img, stats) = if args.stats {
                    let (img, s) = decoder
                        .decode_image_stats(&stream, [None; 2], None, &enough::Unstoppable)
                        .map_err(|e| format!("{e:?}"))?;
                    (img, Some(s))
                } else {
                    (
                        decoder
                            .decode_image(&stream)
                            .map_err(|e| format!("{e:?}"))?,
                        None,
                    )
                };
                if let Some(s) = &stats {
                    print_decode_stats(run, s);
                }
                if args.time {
                    eprintln!(
                        "decode {run}: {:.1} ms ({}x{}, {:?}{})",
                        t.elapsed().as_secs_f64() * 1e3,
                        img.width(),
                        img.height(),
                        engine.tier,
                        if run == 0 {
                            ", includes model load"
                        } else {
                            ""
                        },
                    );
                }
                image = Some(img);
            }
            let image = image.ok_or("nothing decoded")?;
            if args.memory_report {
                if let Ok(est) = decoder.estimate_memory(&stream) {
                    eprintln!("estimate_live_bytes\t{}", est.live_bytes);
                    eprintln!("estimate_peak_bytes\t{}", est.peak_bytes());
                }
                print_memory_report(&decoder.memory_report());
            }
            // The PNG encoder needs memory of its own: hand the decoder's recycled buffers back.
            decoder.release_buffers();
            if args.discard {
                return Ok(());
            }
            let t = Instant::now();
            let bytes = match image.into_parts().0 {
                ImageSignal::Packed(pixels) => write_png(pixels)?,
                // Raw YUV is planar Y, Cb, Cr in the source subsampling and precision.
                ImageSignal::Planar(planes) => {
                    let y = &planes.planes()[0];
                    let cb = &planes.planes()[1];
                    if !output.to_ascii_lowercase().ends_with(".yuv") {
                        return Err(format!(
                            "{input} decodes to YUV {}x{} (chroma {}x{}, {} bit). Give an output name ending in .yuv.",
                            y.width(),
                            y.height(),
                            cb.width(),
                            cb.height(),
                            y.format().packing().code_bits(y.format().sample())
                        ));
                    }
                    if planes.color().is_some() || !planes.hdr().is_empty() {
                        return Err(
                            "raw .yuv cannot carry the stream's color or HDR metadata".into()
                        );
                    }
                    let mut raw = Vec::new();
                    for plane in planes.planes() {
                        for row in plane.rows() {
                            if cfg!(target_endian = "little")
                                || plane.format().sample() == SampleType::U8
                            {
                                raw.extend_from_slice(row);
                            } else {
                                for &word in row.as_chunks::<2>().0 {
                                    raw.extend_from_slice(&u16::from_ne_bytes(word).to_le_bytes());
                                }
                            }
                        }
                    }
                    raw
                }
            };
            std::fs::write(output, bytes).map_err(|e| format!("{output}: {e}"))?;
            if args.time {
                eprintln!("output write: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
            Ok(())
        }
        _ => Err(String::new()),
    }
}

/// Expand 10-bit JPEG AI codes to the full 16-bit PNG scale and record sBIT.
fn write_png(mut pixels: PixelBuf) -> Result<Vec<u8>, String> {
    let depth = pixels.format().layout().effective_bits();
    let hdr = pixels.hdr();
    let mut config = zenpng::PngEncoderConfig::new()
        .with_compression(zenpng::Compression::Fast)
        .with_cicp(pixels.format().color().to_cicp_lossy())
        .with_content_light_level(hdr.content_light_level);
    if depth == 10 {
        config = config.with_unknown_chunks(vec![zenpng::OwnedAncillaryChunk {
            tag: *b"sBIT",
            data: vec![depth; 3],
            position: zenpng::AncillaryPosition::BeforeIdat,
        }]);
    }
    let mut job = config.job();
    if let Some(mastering) = hdr.mastering {
        job = job
            .with_unfiltered_metadata(zencodec::Metadata::none().with_mastering_display(mastering));
    }
    if depth == 10 {
        for row in pixels.as_view_mut().rows_mut() {
            for word in row.as_chunks_mut::<2>().0 {
                let code = u32::from(u16::from_ne_bytes(*word));
                *word = (((code * 65_535 + 511) / 1_023) as u16).to_ne_bytes();
            }
        }
        let format = PixelFormat::new_const(SampleLayout::RGB16, pixels.format().color().clone());
        pixels = pixels
            .reinterpret_bytes(format)
            .map_err(|e| format!("png: {e:?}"))?;
    }
    job.encoder()
        .map_err(|e| format!("png: {e:?}"))?
        .encode(pixels.as_view())
        .map(|output| output.into_vec())
        .map_err(|e| format!("png: {e:?}"))
}

/// `decode --stats`: one `run<TAB>stage<TAB>ms` row per measured section, on stderr so it
/// mixes freely with `--time`. Per-component sections carry the component index; their task
/// times overlap when the pool is in use (they can sum past `chains`).
fn print_decode_stats(run: usize, s: &jpegai::DecodeStats) {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let row = |name: &str, d: std::time::Duration| {
        eprintln!("{run}\t{name}\t{:.4}", ms(d));
    };
    row("headers", s.headers);
    row("models", s.models);
    row("entropy_z_0", s.entropy_z[0]);
    row("entropy_z_1", s.entropy_z[1]);
    row("entropy_quality_map", s.entropy_quality_map);
    row("entropy_body_0", s.entropy_body[0]);
    row("entropy_body_1", s.entropy_body[1]);
    row("entropy_scales_0", s.entropy_scales[0]);
    row("entropy_scales_1", s.entropy_scales[1]);
    row("entropy_mask_0", s.entropy_mask[0]);
    row("entropy_mask_1", s.entropy_mask[1]);
    row("entropy_gather_0", s.entropy_gather[0]);
    row("entropy_gather_1", s.entropy_gather[1]);
    row("entropy_residual_0", s.entropy_residual[0]);
    row("entropy_residual_1", s.entropy_residual[1]);
    row("entropy_dequantize_0", s.entropy_dequantize[0]);
    row("entropy_dequantize_1", s.entropy_dequantize[1]);
    row("latent_0", s.latent[0]);
    row("latent_1", s.latent[1]);
    row("latent_hyper_0", s.latent_hyper[0]);
    row("latent_hyper_1", s.latent_hyper[1]);
    row("latent_mcm_0", s.latent_mcm[0]);
    row("latent_mcm_1", s.latent_mcm[1]);
    row("post_process_0", s.post_process[0]);
    row("post_process_1", s.post_process[1]);
    row("chains", s.chains);
    row("synthesis_luma", s.synthesis_luma);
    row("synthesis", s.synthesis);
    row("chroma_convert", s.chroma_convert);
    row("filters", s.filters);
    row("output", s.output);
    row("total", s.total);
}

/// `--memory-report`: the cumulative tracked-heap counters, `name<TAB>bytes` on stderr.
fn print_memory_report(r: &jpegai::MemoryReport) {
    eprintln!("tracked_peak_bytes\t{}", r.tracked_peak_bytes);
    eprintln!("tracked_live_bytes\t{}", r.tracked_live_bytes);
    eprintln!("pool_bytes\t{}", r.pool_bytes);
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) if msg.is_empty() => {
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpegai::zenpixels::{
        BitPacking, Cicp, ColorSpace, ContentLightLevel, HdrMetadata, MasteringDisplay, Primaries,
        Transfer,
    };

    #[test]
    fn png_rgb10_roundtrips_precision_color_and_hdr() {
        let codes: Vec<u16> = (0..=1023).flat_map(|code| [code; 3]).collect();
        let layout = SampleLayout::RGB16
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap();
        for transfer in [16, 18] {
            let signal = Cicp::new(9, transfer, 0, true);
            let color =
                ColorSpace::rgb_full(Primaries::Bt2020, Transfer::from_cicp(transfer).unwrap());
            let format = PixelFormat::new_const(layout, color);
            let hdr = HdrMetadata::new(
                Some(ContentLightLevel::new(1000, 400)),
                Some(MasteringDisplay::HDR10_REFERENCE),
            );
            let input = PixelBuf::from_samples(codes.clone(), 1024, 1, format)
                .unwrap()
                .with_hdr(hdr.clone());
            let png = write_png(input.clone()).unwrap();
            let decoded = zenpng::decode(
                &png,
                &zenpng::PngDecodeConfig::strict(),
                &enough::Unstoppable,
            )
            .unwrap();
            assert_eq!(
                decoded.info.significant_bits,
                Some(zenpng::SignificantBits::Rgb(10, 10, 10))
            );
            assert_eq!(decoded.info.cicp, Some(signal));
            assert_eq!(decoded.info.content_light_level, hdr.content_light_level);
            assert_eq!(decoded.info.mastering_display, hdr.mastering);
            let full = decoded.pixels.as_view();
            let full_codes: Vec<u16> = full
                .row(0)
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_ne_bytes)
                .collect();
            assert_eq!(full_codes.first(), Some(&0));
            assert_eq!(full_codes.last(), Some(&65535));
            let expansion = codes
                .iter()
                .map(|&v| (f64::from(v) * 65535.0 / 1023.0).round() as u16);
            assert!(full_codes.into_iter().eq(expansion));
            let restored = jpegai::encoder::read_png(&png).unwrap();
            assert_eq!(restored.format().layout(), layout);
            assert_eq!(restored.hdr(), hdr);
            assert_eq!(restored.as_view().row(0), input.as_view().row(0));
        }
    }
}
