//! WebGPU (wgpu) synthesis backend for the `zenjpegai` JPEG AI decoder.
//!
//! The entropy stage and the small latent-domain networks stay on the CPU (the former must be
//! bit-exact); the synthesis transforms, where nearly all decode time goes, run as WGSL compute
//! shaders. See `README.md` for the API a browser build should call.
#![forbid(unsafe_code)]

mod analysis;
mod context;
mod decoder;
// The image encoder blocks on native GPU readback.
#[cfg(not(target_arch = "wasm32"))]
mod encoder;
mod error;
pub mod kernels;
pub mod layers;
pub mod plan;
mod present;
mod synthesis;

pub use analysis::GpuAnalysis;
pub use context::{ContextOptions, GpuContext};
pub use decoder::{GpuDecoded, GpuDecoder, GpuOut};
#[cfg(not(target_arch = "wasm32"))]
pub use encoder::GpuEncoder;
pub use error::GpuError;
pub use present::{Blitter, read_rgba8};
pub use synthesis::{GpuPicture, GpuSynthesis, Timing, Workspace};
