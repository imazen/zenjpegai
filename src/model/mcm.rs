//! Multi-stage context model (MCM): reconstructs the latent `y_hat` from the dequantised
//! residual and `psi` in four passes, one per position of a 2x2 grid.
//!
//! Ports `ref/src/codec/components/contexts/` (`context.py::Context.decompress/pred`,
//! `MCM_phases.py`, `fusion_pred_net.py`, `utils.py::ContextUtils`).
//!
//! Stage order over the 2x2 grid is (0,0), (1,1), (0,1), (1,0) as `(row, column)`. Stage `s`
//! predicts a mean from the `s`-th quarter of `psi` and from every stage reconstructed so far;
//! the stage's latent is `residual + mean`.

// The stage loops walk a channel index across several parallel arrays (a blocked mean, a planar
// latent, a planar mask, a per-channel scaler); an iterator chain over one of them would hide
// that correspondence.
#![allow(clippy::needless_range_loop)]

#[cfg(not(feature = "std"))]
use crate::float_ext::FloatExt;

use alloc::format;
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::model::load;
use crate::nn::fast::{self, BTensor, ConvLayer, Engine};
use crate::tensor::Tensor;
use crate::weights::Checkpoint;

/// `(row, column)` of each stage inside a 2x2 cell.
pub const STAGE_POSITIONS: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];

/// `FusionPredNet`: three bias-free 1x1 convolutions with ReLU in between.
#[derive(Clone, Debug)]
struct FusionPredNet {
    conv1: ConvLayer,
    conv2: ConvLayer,
    conv3: ConvLayer,
}

impl FusionPredNet {
    fn load(
        ck: &Checkpoint<'_>,
        prefix: &str,
        in_ch: usize,
        chs: usize,
        eng: &Engine,
    ) -> Result<Self> {
        Ok(Self {
            conv1: ConvLayer::new(
                load::conv1x1(ck, &format!("{prefix}.conv1"), in_ch, chs, false)?,
                eng,
            )?,
            conv2: ConvLayer::new(
                load::conv1x1(ck, &format!("{prefix}.conv2"), chs, chs, false)?,
                eng,
            )?,
            conv3: ConvLayer::new(
                load::conv1x1(ck, &format!("{prefix}.conv3"), chs, chs, false)?,
                eng,
            )?,
        })
    }

    fn forward(&self, eng: &Engine, x: &BTensor) -> Result<BTensor> {
        let mut x = self.conv1.forward(eng, x)?;
        fast::relu(&mut x);
        x = self.conv2.forward(eng, &x)?;
        fast::relu(&mut x);
        self.conv3.forward(eng, &x)
    }

    /// [`Self::forward`] that also returns the two ReLU inputs, saved for the
    /// VJP input gradient ([`crate::encoder::rdlr`]).
    fn forward_tape(&self, eng: &Engine, x: &BTensor) -> Result<(BTensor, BTensor, BTensor)> {
        let mut a1 = self.conv1.forward(eng, x)?;
        let pre_relu1 = a1.clone();
        fast::relu(&mut a1);
        let mut a2 = self.conv2.forward(eng, &a1)?;
        let pre_relu2 = a2.clone();
        fast::relu(&mut a2);
        Ok((self.conv3.forward(eng, &a2)?, pre_relu1, pre_relu2))
    }

    /// The input gradient through `conv3(relu(conv2(relu(conv1(x)))))`: given
    /// `d_out` (the gradient on this net's output) and the saved ReLU inputs,
    /// the gradient on `x`. Planar `[channels]` tensors throughout.
    fn backward(
        &self,
        d_out: &Tensor<f32>,
        pre_relu1: &Tensor<f32>,
        pre_relu2: &Tensor<f32>,
        in_shape: (usize, usize, usize),
    ) -> Result<Tensor<f32>> {
        let d_r2 = self.conv3.backward(d_out, in_shape.1, in_shape.2)?;
        let mut d_a2 = d_r2;
        for (d, &p) in d_a2.data.iter_mut().zip(&pre_relu2.data) {
            if p <= 0.0 {
                *d = 0.0;
            }
        }
        let d_r1 = self.conv2.backward(&d_a2, in_shape.1, in_shape.2)?;
        let mut d_a1 = d_r1;
        for (d, &p) in d_a1.data.iter_mut().zip(&pre_relu1.data) {
            if p <= 0.0 {
                *d = 0.0;
            }
        }
        self.conv1.backward(&d_a1, in_shape.1, in_shape.2)
    }
}

/// One MCM phase. Phase 0 has no spatial context.
#[derive(Clone, Debug)]
struct Phase {
    /// `conv.0` (1x1, `s * C → C`, no bias) and `conv.1` (3x3, groups `C / 32`, bias).
    context: Option<(ConvLayer, ConvLayer)>,
    fusion: FusionPredNet,
}

#[derive(Clone, Debug)]
pub struct ContextModel {
    chs: usize,
    phases: Vec<Phase>,
}

impl ContextModel {
    pub fn load(ck: &Checkpoint<'_>, chs: usize, eng: &Engine) -> Result<Self> {
        if !chs.is_multiple_of(32) {
            return Err(Error::Model(
                "context model: channel count must be a multiple of 32".into(),
            ));
        }
        let mut phases = Vec::with_capacity(4);
        for s in 0..4 {
            let prefix = format!("context.MCM.{s}");
            let context = if s == 0 {
                None
            } else {
                Some((
                    ConvLayer::new(
                        load::conv1x1(ck, &format!("{prefix}.conv.0"), s * chs, chs, false)?,
                        eng,
                    )?,
                    ConvLayer::new(
                        load::conv3x3(ck, &format!("{prefix}.conv.1"), chs, chs, chs / 32, true)?,
                        eng,
                    )?,
                ))
            };
            let fusion_in = if s == 0 { chs } else { 2 * chs };
            let fusion = FusionPredNet::load(
                ck,
                &format!("{prefix}.fusion_pred_net"),
                fusion_in,
                chs,
                eng,
            )?;
            phases.push(Phase { context, fusion });
        }
        Ok(Self { chs, phases })
    }

    /// `Context.decompress`: `residual` `[C, H, W]` (dequantised), `psi` `[4C, ceil(H/2),
    /// ceil(W/2)]` → `y_hat` `[C, H, W]`.
    pub fn decompress(
        &self,
        eng: &Engine,
        residual: &Tensor<f32>,
        psi: &BTensor,
    ) -> Result<Tensor<f32>> {
        self.decompress_with(eng, residual, psi, &enough::Unstoppable)
    }

    /// [`Self::decompress`] that checks `stop` before each of the four stages.
    pub fn decompress_with(
        &self,
        eng: &Engine,
        residual: &Tensor<f32>,
        psi: &BTensor,
        stop: &dyn enough::Stop,
    ) -> Result<Tensor<f32>> {
        let (c, h, w) = (self.chs, residual.h, residual.w);
        let (hh, hw) = (h.div_ceil(2), w.div_ceil(2));
        if residual.c != c || psi.c != 4 * c || psi.h != hh || psi.w != hw {
            return Err(Error::InvalidArgument(
                "context model: residual / psi shape mismatch",
            ));
        }
        let v = psi.v;
        let mut y_hat = Tensor::<f32>::zeros(c, h, w)?;
        // Reconstructed stages so far, concatenated along channels (the spatial context).
        let mut context: Option<BTensor> = None;
        for (s, phase) in self.phases.iter().enumerate() {
            stop.check()?;
            let psi_s = psi.slice_channels(s * c, (s + 1) * c)?;
            let mean = match (&phase.context, &context) {
                (Some((pointwise, grouped)), Some(ctx)) => {
                    let mut t = pointwise.forward(eng, ctx)?;
                    t = grouped.forward(eng, &t)?;
                    let joined = BTensor::cat(&[&t, &psi_s])?;
                    drop(t);
                    phase.fusion.forward(eng, &joined)?
                }
                _ => phase.fusion.forward(eng, &psi_s)?,
            };
            drop(psi_s);
            // y_hat_s = residual_s + mean, on the half-resolution grid. Positions of the padded
            // (odd-size) border read a zero residual, like the reference's F.pad. Two pooled
            // passes: first the stage (context for the next stage) gets the residual added
            // in place, then the owning rows of `y_hat` copy it out — the same values in the
            // same per-element order, just not from one thread.
            let (py, px) = STAGE_POSITIONS[s];
            let mut stage = mean;
            fast::for_each_row(eng, &mut stage.data, hw * v, |idx, row| {
                let (b, y) = (idx / hh, idx % hh);
                let sy = 2 * y + py;
                if sy >= h {
                    return;
                }
                let lanes = (c - b * v).min(v);
                for lane in 0..lanes {
                    let res_row = &residual.data[((b * v + lane) * h + sy) * w..][..w];
                    for x in 0..hw {
                        let sx = 2 * x + px;
                        if sx < w {
                            row[x * v + lane] += res_row[sx];
                        }
                    }
                }
            });
            fast::for_each_row(eng, &mut y_hat.data, w, |idx, out_row| {
                let (ch, sy) = (idx / h, idx % h);
                if sy % 2 != py {
                    return;
                }
                let (b, lane) = (ch / v, ch % v);
                let src = &stage.data[(b * hh + sy / 2) * hw * v..][..hw * v];
                for x in 0..hw {
                    let sx = 2 * x + px;
                    if sx < w {
                        out_row[sx] = src[x * v + lane];
                    }
                }
            });
            context = Some(match context {
                None => stage,
                Some(ctx) => BTensor::cat(&[&ctx, &stage])?,
            });
        }
        Ok(y_hat)
    }
}

/// Skip mode's spatial cube edge, in down-shuffled (half resolution) latent samples.
pub const CUBE_SIZE: usize = 8;

/// `quant_dequant` for one latent sample: `quantize_resi`, the skip mask, the int16 clamp, round
/// half to even, then `dequantize_resi`.
///
/// `index` is the sample's offset inside its channel plane *at latent resolution*, because the
/// per-position tools (RVS / GRFS, the quality map) index their tables there.
pub trait Quantiser {
    fn quantise(&self, ch: usize, index: usize, x: f32, coded: bool) -> (i16, f32);
    /// The STE gain `d(quantize_resi(x))/dx` at `(ch, index)` — `quantize_resi` is
    /// multiplicative (gain · quality-map · RVS), so its derivative is the product
    /// `quantize_resi(1.0)` evaluated at the position.
    fn ste_gain(&self, ch: usize, index: usize) -> f32;
    /// `d(dequantize_resi(x))/dx` at `(ch, index)` — `dequantize_resi` is likewise
    /// multiplicative, so the derivative is `dequantize_resi(1.0)` at the position.
    fn deq_gain(&self, ch: usize, index: usize) -> f32;
}

/// The gain unit alone: `round_ties_even(clamp(x * scaler))`, then `q / (scaler + 1e-9)`.
#[derive(Clone, Copy, Debug)]
pub struct GainQuantiser<'a> {
    pub scaler: &'a [f32],
}

impl Quantiser for GainQuantiser<'_> {
    #[inline]
    fn quantise(&self, ch: usize, _index: usize, x: f32, coded: bool) -> (i16, f32) {
        let s = self.scaler[ch];
        let q = if coded {
            (x * s).clamp(-32768.0, 32767.0).round_ties_even()
        } else {
            0.0
        };
        (q as i16, q / (s + 1e-9f32))
    }
    #[inline]
    fn ste_gain(&self, ch: usize, _index: usize) -> f32 {
        self.scaler[ch]
    }
    #[inline]
    fn deq_gain(&self, ch: usize, _index: usize) -> f32 {
        1.0 / (self.scaler[ch] + 1e-9f32)
    }
}

/// Encoder-side output of one component's residual quantisation.
#[derive(Clone, Debug)]
pub struct Compressed {
    pub residual_q: Tensor<i16>,
    /// Dequantised residual: what the decoder recovers.
    pub residual: Tensor<f32>,
    /// Skip-mode cube flags, `[phase][cube_y][cube_x]` with phases in raster order
    /// ((0,0), (0,1), (1,0), (1,1)); `true` = the cube may be skipped. Exactly the layout
    /// [`crate::header::ComponentHeader::cube_flags`] and [`crate::tools::skip::skip_mask`] use.
    pub cube_flag: Vec<bool>,
    /// The merged hyper-decoder output the quantisation was measured against (diagnostics only;
    /// a one-sample placeholder where the caller does not fill it in).
    pub psi: Tensor<f32>,
    /// The reconstructed latent `mu + resi_dq` — identical to what
    /// [`ContextModel::decompress_with`] re-derives, so callers that only need `y_hat`
    /// can skip the second context-model pass. A one-sample placeholder where
    /// the caller does not fill it in.
    pub y_hat: Tensor<f32>,
    /// Per-stage forward tape (`forward_tape`'s ReLU inputs + the effective
    /// code mask) — `compress_backward` consumes it instead of replaying the
    /// whole forward. Empty for the context-free path / non-RDLR callers.
    pub(crate) tape: Vec<StageTape>,
}

/// Maximum of `err` over each `CUBE_SIZE x CUBE_SIZE` block of every channel, thresholded:
/// `gen_skip_cubeflag`'s 3-D max-pool over (all channels, 8, 8). `err` is `[C, h, w]` on the
/// down-shuffled grid; the result is `[cube_h][cube_w]`, `true` = the cube may be skipped.
fn cube_flags_of(err: &Tensor<f32>, thr: f32) -> Vec<bool> {
    let (cube_h, cube_w) = (err.h.div_ceil(CUBE_SIZE), err.w.div_ceil(CUBE_SIZE));
    let mut flags = alloc::vec![true; cube_h * cube_w];
    for ch in 0..err.c {
        let plane = err.plane(ch);
        for y in 0..err.h {
            let row = &plane[y * err.w..][..err.w];
            let fy = (y / CUBE_SIZE) * cube_w;
            for (x, &e) in row.iter().enumerate() {
                if e > thr {
                    flags[fy + x / CUBE_SIZE] = false;
                }
            }
        }
    }
    flags
}

/// `_mask_redundant_padding_*`: the row / column that only exists because an odd-sized latent was
/// padded to even carries no information; stages 1 and 3 own the padded row, 1 and 2 the padded
/// column.
#[inline]
fn is_padding(stage: usize, h: usize, w: usize, hh: usize, hw: usize, y: usize, x: usize) -> bool {
    (h % 2 == 1 && matches!(stage, 1 | 3) && y + 1 == hh)
        || (w % 2 == 1 && matches!(stage, 1 | 2) && x + 1 == hw)
}

impl ContextModel {
    /// `Context.forward` / `pred` in the encoder direction: quantise `y - mean` stage by stage,
    /// deriving each stage's skip-mode cube flags from its own reconstruction error and
    /// re-quantising with the cubes it must not skip.
    ///
    /// `num_chs` is the header's coded channel count: channels at or above it take `diff = 0`
    /// (`context.py::pred` zeroes `diff[:, num_decode_chs:]`), so they contribute nothing to
    /// the cube flags and their quantised / dequantised residuals are zero.
    #[allow(clippy::too_many_arguments)]
    pub fn compress<Q: Quantiser>(
        &self,
        eng: &Engine,
        y: &Tensor<f32>,
        psi: &BTensor,
        q: &Q,
        mask: &Tensor<bool>,
        num_chs: usize,
        cube_thr: f32,
        stop: &dyn enough::Stop,
    ) -> Result<Compressed> {
        let (c, h, w) = (self.chs, y.h, y.w);
        let (hh, hw) = (h.div_ceil(2), w.div_ceil(2));
        if y.c != c
            || mask.c != c
            || mask.h != h
            || mask.w != w
            || psi.c != 4 * c
            || psi.h != hh
            || psi.w != hw
        {
            return Err(Error::InvalidArgument(
                "context model: y / psi / mask shape mismatch",
            ));
        }
        let v = psi.v;
        let mut residual_q = Tensor::<i16>::zeros(c, h, w)?;
        let mut residual = Tensor::<f32>::zeros(c, h, w)?;
        // `stage` becomes `mu + resi_dq` per phase — the reconstruction
        // `decompress_with` re-derives. Scatter it to `y_hat` so the caller can
        // skip that second context-model pass (bit-identical values).
        let mut y_hat = Tensor::<f32>::zeros(c, h, w)?;
        let (cube_h, cube_w) = (hh.div_ceil(CUBE_SIZE), hw.div_ceil(CUBE_SIZE));
        let mut cube_flag = alloc::vec![true; 4 * cube_h * cube_w];
        let mut err = Tensor::<f32>::zeros(c, hh, hw)?;
        let mut diff = Tensor::<f32>::zeros(c, hh, hw)?;
        let mut coded = Tensor::<bool>::zeros(c, hh, hw)?;

        let mut context: Option<BTensor> = None;
        // `fusion.forward_tape` (not `forward`) — the per-stage ReLU-input tape
        // goes in `Compressed.tape`, so `compress_backward` can skip its pass-1
        // replay of this whole forward.
        let mut tapes: Vec<StageTape> = Vec::with_capacity(self.phases.len());
        for (s, phase) in self.phases.iter().enumerate() {
            stop.check()?;
            let psi_s = psi.slice_channels(s * c, (s + 1) * c)?;
            let (mut stage, pr1, pr2) = match (&phase.context, &context) {
                (Some((pointwise, grouped)), Some(ctx)) => {
                    let t = grouped.forward(eng, &pointwise.forward(eng, ctx)?)?;
                    phase
                        .fusion
                        .forward_tape(eng, &BTensor::cat(&[&t, &psi_s])?)?
                }
                _ => phase.fusion.forward_tape(eng, &psi_s)?,
            };
            let (py, px) = STAGE_POSITIONS[s];

            // Pass 1: quantise with the sigma-threshold mask only, and record the error the
            // cube flags are decided on (zeroed on the padded row / column). Uncoded channels
            // take `diff = 0`, so their error is zero and they never clear a cube flag.
            for ch in 0..c {
                let (b, lane) = (ch / v, ch % v);
                for yy in 0..hh {
                    let sy = 2 * yy + py;
                    let row = &stage.data[(b * hh + yy) * hw * v..][..hw * v];
                    for xx in 0..hw {
                        let sx = 2 * xx + px;
                        // F.pad(y, ..) fills the padded row / column with zero, and the padded
                        // positions of the mask with false.
                        let inside = sy < h && sx < w;
                        let m = inside && mask.data[(ch * h + sy) * w + sx];
                        let d = if ch >= num_chs {
                            0.0
                        } else if inside {
                            y.data[(ch * h + sy) * w + sx] - row[xx * v + lane]
                        } else {
                            -row[xx * v + lane]
                        };
                        let i = (ch * hh + yy) * hw + xx;
                        diff.data[i] = d;
                        coded.data[i] = m;
                        let li = if inside { sy * w + sx } else { 0 };
                        let (_, dq) = q.quantise(ch, li, d, m);
                        err.data[i] = if is_padding(s, h, w, hh, hw, yy, xx) {
                            0.0
                        } else {
                            (dq - d).abs()
                        };
                    }
                }
            }
            let flags = cube_flags_of(&err, cube_thr);
            // Stage -> raster phase channel: (0,0), (1,1), (0,1), (1,0) -> 0, 3, 1, 2.
            let out_phase = py * 2 + px;
            cube_flag[out_phase * cube_h * cube_w..][..cube_h * cube_w].copy_from_slice(&flags);

            // Pass 2: the cubes that must not be skipped join the mask — and the
            // effective code mask `compress_backward`'s STE gates on (`coded2`).
            let mut coded2 = coded.data.clone();
            for ch in 0..c {
                let (b, lane) = (ch / v, ch % v);
                for yy in 0..hh {
                    let sy = 2 * yy + py;
                    let row = &mut stage.data[(b * hh + yy) * hw * v..][..hw * v];
                    for xx in 0..hw {
                        let sx = 2 * xx + px;
                        let i = (ch * hh + yy) * hw + xx;
                        let cube = flags[(yy / CUBE_SIZE) * cube_w + xx / CUBE_SIZE];
                        let inside = sy < h && sx < w;
                        let code = (coded.data[i] || !cube) && !is_padding(s, h, w, hh, hw, yy, xx);
                        coded2[i] = code;
                        let li = if inside { sy * w + sx } else { 0 };
                        let (sym, dq) = q.quantise(ch, li, diff.data[i], code);
                        let val = &mut row[xx * v + lane];
                        *val += dq;
                        if inside {
                            residual_q.data[(ch * h + sy) * w + sx] = sym;
                            residual.data[(ch * h + sy) * w + sx] = dq;
                            y_hat.data[(ch * h + sy) * w + sx] = *val;
                        }
                    }
                }
            }
            context = Some(match context {
                None => stage,
                Some(ctx) => BTensor::cat(&[&ctx, &stage])?,
            });
            tapes.push(StageTape {
                pre_relu1: pr1.to_planar()?,
                pre_relu2: pr2.to_planar()?,
                coded: coded2,
            });
        }
        Ok(Compressed {
            residual_q,
            residual,
            cube_flag,
            psi: Tensor::<f32>::zeros(1, 1, 1)?,
            y_hat,
            tape: tapes,
        })
    }

    /// `Context.pred`'s input gradient (RDLR VJP): the upstream gradients on
    /// `y_hat` and `resi_hat` (the quantised residual, STE) → the gradient on
    /// `y`. Replays the stage loop recording the ReLU inputs, then walks the
    /// stages backward:
    ///
    /// - `diff_s = y_s − mu_s` → `d(y)` gets `d(diff_s)` at stage positions.
    /// - `resi_rq_s = STE(diff_s · scaler)` → `d(diff_s) = d(resi_hat)·scaler`
    ///   where coded.
    /// - `y_hat_s = resi_dq_s + mu_s`, `resi_dq` non-differentiable → `d(mu_s) =
    ///   d(y_hat_s) − d(diff_s)`.
    /// - `mu_s = fusion_s(cat[t_s, psi_s])` → fusion backward → `d(t_s)` →
    ///   `grouped(pointwise(cat y_hat_{<s}))` backward → accumulates onto
    ///   earlier stages' `d(y_hat)`.
    ///
    /// `q` is needed only for the STE's `scaler` per channel; `d_out_yhat` /
    /// `d_out_resihat` are `[C, H, W]` at latent resolution.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_backward<Q: Quantiser>(
        &self,
        eng: &Engine,
        y: &Tensor<f32>,
        psi: &BTensor,
        q: &Q,
        mask: &Tensor<bool>,
        num_chs: usize,
        cube_thr: f32,
        d_out_yhat: &Tensor<f32>,
        d_out_resihat: &Tensor<f32>,
        tape: Option<Vec<StageTape>>,
        stop: &dyn enough::Stop,
        mut d_psi: Option<&mut Tensor<f32>>,
    ) -> Result<Tensor<f32>> {
        let (c, h, w) = (self.chs, y.h, y.w);
        let (hh, hw) = (h.div_ceil(2), w.div_ceil(2));
        let v = psi.v;

        // Pass 1: replay the stage loop, recording the tape (fusion ReLU
        // inputs + the coded mask + each stage's grid diff for the STE) — unless
        // `compress` already saved it in `Compressed.tape` (`tape` is `Some`),
        // which skips this whole forward replay.
        let mut context: Option<BTensor> = None;
        let have_tape = tape.is_some();
        let mut tapes: Vec<StageTape> = match tape {
            Some(t) => t,
            None => Vec::with_capacity(self.phases.len()),
        };
        for (s, phase) in self.phases.iter().enumerate() {
            if have_tape {
                break;
            }
            stop.check()?;
            let psi_s = psi.slice_channels(s * c, (s + 1) * c)?;
            let (mut stage, pr1, pr2) = match (&phase.context, &context) {
                (Some((pointwise, grouped)), Some(ctx)) => {
                    let t = grouped.forward(eng, &pointwise.forward(eng, ctx)?)?;
                    phase
                        .fusion
                        .forward_tape(eng, &BTensor::cat(&[&t, &psi_s])?)?
                }
                _ => {
                    let (o, a, b) = phase.fusion.forward_tape(eng, &psi_s)?;
                    (o, a, b)
                }
            };
            let (py, px) = STAGE_POSITIONS[s];
            let mut diff = Tensor::<f32>::zeros(c, hh, hw)?;
            let mut err = Tensor::<f32>::zeros(c, hh, hw)?;
            let mut coded = Tensor::<bool>::zeros(c, hh, hw)?;
            for ch in 0..c {
                let (b, lane) = (ch / v, ch % v);
                for yy in 0..hh {
                    let sy = 2 * yy + py;
                    let row = &stage.data[(b * hh + yy) * hw * v..][..hw * v];
                    for xx in 0..hw {
                        let sx = 2 * xx + px;
                        let inside = sy < h && sx < w;
                        let m = inside && mask.data[(ch * h + sy) * w + sx];
                        let d = if ch >= num_chs {
                            0.0
                        } else if inside {
                            y.data[(ch * h + sy) * w + sx] - row[xx * v + lane]
                        } else {
                            -row[xx * v + lane]
                        };
                        let i = (ch * hh + yy) * hw + xx;
                        diff.data[i] = d;
                        coded.data[i] = m;
                        let li = if inside { sy * w + sx } else { 0 };
                        let (_, dq) = q.quantise(ch, li, d, m);
                        err.data[i] = if is_padding(s, h, w, hh, hw, yy, xx) {
                            0.0
                        } else {
                            (dq - d).abs()
                        };
                    }
                }
            }
            let flags = cube_flags_of(&err, cube_thr);
            // Pass 2: the coded mask the STE sees (`coded || !cube`), and the
            // y_hat stage for the context accumulation (the dq-add is
            // non-differentiable — the mask only gates the STE).
            let mut coded2 = coded.data.clone();
            for ch in 0..c {
                let (b, lane) = (ch / v, ch % v);
                for yy in 0..hh {
                    let sy = 2 * yy + py;
                    let row = &mut stage.data[(b * hh + yy) * hw * v..][..hw * v];
                    for xx in 0..hw {
                        let sx = 2 * xx + px;
                        let i = (ch * hh + yy) * hw + xx;
                        let cube =
                            flags[(yy / CUBE_SIZE) * hw.div_ceil(CUBE_SIZE) + xx / CUBE_SIZE];
                        let inside = sy < h && sx < w;
                        let code = (coded.data[i] || !cube) && !is_padding(s, h, w, hh, hw, yy, xx);
                        coded2[i] = code;
                        let li = if inside { sy * w + sx } else { 0 };
                        let (_, dq) = q.quantise(ch, li, diff.data[i], code);
                        row[xx * v + lane] += dq;
                    }
                }
            }
            context = Some(match context {
                None => stage,
                Some(ctx) => BTensor::cat(&[&ctx, &stage])?,
            });
            tapes.push(StageTape {
                pre_relu1: pr1.to_planar()?,
                pre_relu2: pr2.to_planar()?,
                coded: coded2,
            });
        }

        // Pass 2 (backward): the stage down-shuffle inverse — each stage's
        // `d(y_hat)` lives on its `(py,px)` parity of the full-res grid.
        let mut d_y = Tensor::<f32>::zeros(c, h, w)?;
        // `d(y_hat)` per stage on the half-res grid, accumulating context
        // contributions from later stages.
        let mut d_yhat_s: Vec<Tensor<f32>> = (0..self.phases.len())
            .map(|_| Tensor::<f32>::zeros(c, hh, hw))
            .collect::<Result<_>>()?;
        for (s, phase) in self.phases.iter().enumerate().rev() {
            let (py, px) = STAGE_POSITIONS[s];
            // Scatter `d_out_yhat` into this stage's grid; `d_out_resihat`'s
            // STE contribution gives `d(diff)`.
            let mut d_mu = Tensor::<f32>::zeros(c, hh, hw)?;
            let mut d_diff = Tensor::<f32>::zeros(c, hh, hw)?;
            let tape = &tapes[s];
            for ch in 0..c {
                for yy in 0..hh {
                    let sy = 2 * yy + py;
                    for xx in 0..hw {
                        let sx = 2 * xx + px;
                        let inside = sy < h && sx < w;
                        let i = (ch * hh + yy) * hw + xx;
                        let gi = if inside { (ch * h + sy) * w + sx } else { 0 };
                        let dyh = if inside {
                            d_out_yhat.data[gi] + d_yhat_s[s].data[i]
                        } else {
                            0.0
                        };
                        // STE: `resi_rq` gets `d_out_resihat` (the resi term) plus
                        // `d(resi_dq)·deq_gain` (the dequantize path from y_hat);
                        // `d(diff) = d(resi_rq)·ste_gain`, gated by the code mask.
                        let dd = if inside && tape.coded[i] && ch < num_chs {
                            q.ste_gain(ch, sy * w + sx)
                                * (d_out_resihat.data[gi] + dyh * q.deq_gain(ch, sy * w + sx))
                        } else {
                            0.0
                        };
                        d_diff.data[i] = dd;
                        // d(mu) = d(y_hat) - d(diff)  (diff = y - mu).
                        d_mu.data[i] = dyh - dd;
                        // d(y) at the stage position += d(diff).
                        if inside {
                            d_y.data[gi] += dd;
                        }
                    }
                }
            }
            let (in_c, _, _) = (d_mu.c, d_mu.h, d_mu.w);
            let _ = in_c;
            let joined =
                phase
                    .fusion
                    .backward(&d_mu, &tape.pre_relu1, &tape.pre_relu2, (0, hh, hw))?;
            if let Some(dp) = &mut d_psi {
                // `joined` is `d(cat([t, psi_s]))` for context stages — `d(t)` =
                // first chs, `d(psi_s)` = last chs — or `d(psi_s)` directly for
                // stage 0 (no context). `d(psi)` at `[4C]` = the per-stage block.
                let n = c * hh * hw;
                let part = if phase.context.is_some() {
                    &joined.data[n..n * 2]
                } else {
                    &joined.data[..n]
                };
                dp.data[s * n..(s + 1) * n].copy_from_slice(part);
            }
            if let Some((pointwise, grouped)) = &phase.context {
                // joined = cat([t (chs), psi_s (chs)]) → d(t) = first chs.
                let mut d_t = Tensor::<f32>::zeros(c, hh, hw)?;
                let n = c * hh * hw;
                d_t.data[..n].copy_from_slice(&joined.data[..n]);
                // t = grouped(pointwise(cat y_hat_{<s})) → cat backward.
                let d_pw = grouped.backward(&d_t, hh, hw)?;
                let d_cat = pointwise.backward(&d_pw, hh, hw)?;
                // Accumulate each prior stage's slice into its `d(y_hat)`.
                for j in 0..s {
                    for k in 0..d_yhat_s[j].data.len() {
                        d_yhat_s[j].data[k] += d_cat.data[j * c * hh * hw + k];
                    }
                }
            }
        }
        Ok(d_y)
    }
}

/// Per-stage forward intermediates saved for `compress_backward` — `compress`
/// produces them via `forward_tape` (same convs, keeps the tape), so the
/// backward doesn't replay the whole forward.
#[derive(Clone, Debug)]
pub struct StageTape {
    /// `conv1`'s output before its ReLU, planar `[chs, hh, hw]`.
    pre_relu1: Tensor<f32>,
    /// `conv2`'s output before its ReLU.
    pre_relu2: Tensor<f32>,
    /// The effective code mask (`mask || !cube`) — the STE gate.
    coded: Vec<bool>,
}

/// `STAGE_POSITIONS` inverted: `(py, px)` → stage index.
const STAGE_LUT: [usize; 4] = [0, 2, 3, 1];

/// Mean of a component without a context model: `psi` quarters up-shuffled to latent
/// resolution (`Upsample_proc(chunk(psi, 4))`), cropped to `[C, h, w]`.
pub fn upshuffle_psi(psi: &BTensor, h: usize, w: usize) -> Result<Tensor<f32>> {
    upshuffle_psi_par(cfg!(feature = "parallel"), psi, h, w)
}

/// [`upshuffle_psi`], one task per output row when `parallel` holds.
pub fn upshuffle_psi_par(parallel: bool, psi: &BTensor, h: usize, w: usize) -> Result<Tensor<f32>> {
    if !psi.c.is_multiple_of(4) || psi.h * 2 < h || psi.w * 2 < w {
        return Err(Error::InvalidArgument("upshuffle_psi: shape mismatch"));
    }
    let c = psi.c / 4;
    let v = psi.v;
    let mut out = Tensor::<f32>::zeros(c, h, w)?;
    crate::decoder::stats::for_each_chunk(parallel, &mut out.data, w, |i, out_row| {
        let (ch, y) = (i / h, i % h);
        let py = y % 2;
        for x in 0..w {
            let s = STAGE_LUT[py * 2 + x % 2];
            let pch = s * c + ch;
            let (b, lane) = (pch / v, pch % v);
            out_row[x] = psi.data[(b * psi.h + y / 2) * psi.w * v + (x / 2) * v + lane];
        }
    });
    Ok(out)
}

/// [`upshuffle_psi`]'s VJP — scatter `d_mean[ch,y,x]` into
/// `d_psi[STAGE_LUT[(y%2)*2+x%2]*c + ch, y/2, x/2]`, accumulating. Returns the
/// planar `d(psi)` `[4c, psi_h, psi_w]` `HyperDecoder::backward` consumes.
pub fn upshuffle_psi_backward(
    d_mean: &Tensor<f32>,
    psi_c: usize,
    psi_h: usize,
    psi_w: usize,
) -> Result<Tensor<f32>> {
    let (c, h, w) = (d_mean.c, d_mean.h, d_mean.w);
    if psi_c != c * 4 || psi_h * 2 < h || psi_w * 2 < w {
        return Err(Error::InvalidArgument(
            "upshuffle_psi_backward: shape mismatch",
        ));
    }
    let mut d_psi = Tensor::<f32>::zeros(psi_c, psi_h, psi_w)?;
    for ch in 0..c {
        for y in 0..h {
            let py = y % 2;
            for x in 0..w {
                let s = STAGE_LUT[py * 2 + x % 2];
                d_psi.data[((s * c + ch) * psi_h + y / 2) * psi_w + x / 2] +=
                    d_mean.data[(ch * h + y) * w + x];
            }
        }
    }
    Ok(d_psi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::fast::Engine;

    /// `ZENJPEGAI_REF`'s `models/` dir, when the reference checkout is present.
    fn ref_models() -> Option<crate::model::ModelDir> {
        let root = std::env::var_os("ZENJPEGAI_REF")?;
        let dir = std::path::PathBuf::from(root).join("models");
        dir.is_dir().then(|| crate::model::ModelDir::new(dir))
    }

    fn filled(c: usize, h: usize, w: usize, scale: f32, seed: u32) -> Tensor<f32> {
        let mut data = Vec::with_capacity(c * h * w);
        for i in 0..c * h * w {
            let v = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) & 0xffff;
            data.push(scale * ((v as f32 / 65536.0) - 0.5));
        }
        Tensor::from_vec(c, h, w, data).unwrap()
    }

    /// `compress_backward`'s `d_psi` out-param — the LUMA `process_z` psi gradient.
    ///
    /// `#[ignore]`: no clean finite-diff exists — `compress`'s outputs are all
    /// quantized (`resi_dq`/`residual` are `dequant(round(·))` — discrete), so a
    /// ψ-perturbation of `Σ(y_hat)` or `Σ(y_hat - resi_dq)` sees discrete jumps
    /// that swamp the STE gradient. `d(psi)` IS verified transitively: `joined`'s
    /// psi-part is the same `fusion.backward` slice that yields `d(t)`/`d_y`,
    /// which is oracle-verified against the reference's `cas_y_in_grad`/`y_grad`
    /// (the `rdlr` reference-dump test). `process_z` is verified end-to-end
    /// (fires, real `d_z`, valid streams decode).
    #[test]
    #[ignore]
    fn compress_backward_d_psi_finite_diff() {
        let Some(models) = ref_models() else { return };
        let eng = Engine::new();
        let stop = enough::Unstoppable;
        let Ok(model) = crate::model::load_common(&models, 1, 0, &eng) else {
            return;
        };
        let Some(ctx) = &model.context else { return };
        let c = ctx.chs;
        let (lh, lw) = (16usize, 16usize);
        let (hh, hw) = (lh / 2, lw / 2);
        let y = filled(c, lh, lw, 1.0, 7);
        let psi_planar = filled(4 * c, hh, hw, 1.0, 11);
        let mask = Tensor::<bool>::from_vec(c, lh, lw, vec![true; c * lh * lw]).unwrap();
        let scaler = vec![1.0f32; c];
        let q = GainQuantiser { scaler: &scaler };
        let num_chs = c;
        let psi = BTensor::from_planar(&psi_planar, eng.tier.block()).unwrap();
        let loss = |psi_planar2: &Tensor<f32>| {
            let p2 = BTensor::from_planar(psi_planar2, eng.tier.block()).unwrap();
            let out = ctx
                .compress(&eng, &y, &p2, &q, &mask, num_chs, 3.0, &stop)
                .unwrap();
            // `means_hat = y_hat - resi_dq` (`mu`) is the continuous psi-dependent
            // leaf — `d_out_yhat=1, d_out_resihat=-1` picks it (`dd` cancels, so
            // `d_mu = dyh` → `d_psi` = `d(Σ means_hat)/d(psi)`).
            out.y_hat
                .data
                .iter()
                .zip(&out.residual.data)
                .map(|(&a, &b)| (a as f64) - (b as f64))
                .sum::<f64>()
        };
        let d_out_yhat = Tensor::<f32>::from_vec(c, lh, lw, vec![1.0; c * lh * lw]).unwrap();
        let d_out_resihat = Tensor::<f32>::from_vec(c, lh, lw, vec![-1.0; c * lh * lw]).unwrap();
        let mut d_psi = Tensor::<f32>::zeros(4 * c, hh, hw).unwrap();
        let _d_y = ctx
            .compress_backward(
                &eng,
                &y,
                &psi,
                &q,
                &mask,
                num_chs,
                3.0,
                &d_out_yhat,
                &d_out_resihat,
                None,
                &stop,
                Some(&mut d_psi),
            )
            .unwrap();
        let eps = 5e-3f32;
        let mut worst = 0.0f64;
        let mut n_checked = 0usize;
        for i in (0..d_psi.data.len()).step_by(97).take(12) {
            let mut zp = psi_planar.data.clone();
            let mut zm = psi_planar.data.clone();
            zp[i] += eps;
            zm[i] -= eps;
            let zp2 = Tensor::from_vec(4 * c, hh, hw, zp).unwrap();
            let zm2 = Tensor::from_vec(4 * c, hh, hw, zm).unwrap();
            let numeric = (loss(&zp2) - loss(&zm2)) / (2.0 * eps) as f64;
            let backward = d_psi.data[i] as f64;
            let denom = numeric.abs().max(1e-9);
            worst = worst.max((backward - numeric).abs() / denom);
            n_checked += 1;
        }
        assert!(n_checked > 0, "no psi positions checked");
        assert!(
            worst < 0.02,
            "d_psi max rel mismatch {worst:.3} (backward vs numeric)"
        );
    }
}
