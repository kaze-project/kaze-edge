#![forbid(unsafe_code)]
//! Cohesive pure-safe runtime orchestration layer sitting between `kaze-edge-exec`/`kaze-edge-mem`
//! and the thin `kaze-edge-cli` binary shell:
//! - [`sampler`]: deterministic CPU logits sampling, penalties, and top-k/top-p/min-p filtering.
//! - [`engine_load`]: `Protocol`-driven engine loading, tokenizer/chat discovery, logits readback,
//!   buffer dumps, and RAII `SpillCost` checks.
//! - [`fill_staging`]: zero-alloc pre-projected async step staging (`StepFillPlan`, `RaggedBatchFills`).
//! - [`spec_decode`]: unified speculative decode verification (`SpecDecodeStep`) for single & batched `B >= 1`.
//! - [`vmm_controller`]: live physical VMM bounds projection and `ElasticCliVmmController`.
//! - [`snapshot_io`]: streaming zero-double-buffer `O_DIRECT` NVMe spill/restore and `SnapshotCatalog`.
//! - [`serve_backend`]: [`EngineServeBackend`] implementing the lean 12-method `ServeBackend` trait
//!   with split `RwLock<SnapshotCatalog>` + `Mutex<GpuExecState>` locking so async I/O never stalls decode.

pub mod engine_load;
pub mod fill_staging;
pub mod sampler;
pub mod serve_backend;
pub mod snapshot_io;
pub mod spec_decode;
pub mod vmm_controller;

pub use engine_load::*;
pub use fill_staging::*;
pub use sampler::{
    sample_logits, sample_logits_with_scratch, splitmix64_mix, Rng, SampledToken, SamplerScratch, SamplingContext,
    SamplingParams,
};
pub use serve_backend::{EngineServeBackend, ServeBackendConfig};
pub use spec_decode::*;
pub use vmm_controller::*;
