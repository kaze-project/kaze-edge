//! Regression and verification harness for `kaze-edge`:
//! - Element-wise tensor comparison (cosine similarity, max/mean abs diff, relative L2 error).
//! - Logits distribution comparison (forward/reverse/symmetric KL divergence, top-k overlap,
//!   logit margins, top-1 regret, median & percentile summaries).
//! - Boundary tensor dump, `.npy`/`.bin` oracle directory comparator, and SHA-256 pinned
//!   `LogitsRecording` (`record` / `check`) format.
//! - Pure-CPU static Span Diff between `edge-1` manifests (`src/diff.rs`) and span-by-span
//!   replay harness on reference boundary pre-images with self-noise floor (`src/span_replay.rs`).
//! - Built-in reference-free mathematical invariants suite (`src/invariants.rs`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

pub mod compare;
pub mod diff;
pub mod dump;
pub mod invariants;
pub mod span_replay;

pub use compare::{
    bf16_to_f32, compare_f64_slices, compare_logits_bytes, compare_logits_f64, compare_tensors_bytes, compute_median,
    compute_percentile, decode_int_to_i128, decode_to_f64, f16_to_f32, f32_to_bf16, fp4_e2m1_to_f32, fp8_e4m3_to_f32,
    fp8_e5m2_to_f32, fp8_e8m0_to_f32, i4_to_i8, u4_to_u8, LogitsMetrics, TensorMetrics,
};
pub use diff::{
    align_calls, align_program_calls, call_access, diff_manifests, frontier_inputs, frontier_outputs, op_changes,
    unverified_state_writes, worker_changes, worker_mailbox_buffers, AccessSet, NamedDiff, ProgramSpanDiff, Span,
    SpanDiff,
};
pub use dump::{
    check_logits_recording, check_logits_recording_with_thresholds, compare_dump_dirs, evaluate_e2e_logits_gate,
    evaluate_e2e_logits_gate_in_memory, evaluate_e2e_logits_gate_in_memory_with_thresholds,
    evaluate_e2e_logits_gate_with_thresholds, evaluate_e2e_logits_recordings,
    evaluate_e2e_logits_recordings_with_thresholds, load_named_tensor_f64, load_npy_to_f64, load_npy_to_f64_with_dtype,
    read_dump_index, read_logits_recording, write_dump_index, write_logits_recording, write_tensor_dump,
    DirCompareReport, DumpIndex, E2eLogitsGateReport, LogitsGateSummary, LogitsGateThresholds, LogitsRecording,
    LogitsRecordingMeta, LogitsRecordingStepMeta, TensorDumpEntry, LOGITS_RECORDING_META_FILE,
    LOGITS_RECORDING_VERSION,
};
pub use invariants::{
    check_batch_isolation_invariance, check_eager_vs_graph_invariance, check_eager_vs_graph_sequence_invariance,
    check_forced_lru_eviction_invariance, check_prefill_chunk_invariance, check_program_equivalence_invariance,
    check_ram_budget_overflow_invariance, check_spill_cost_admissibility_invariant, check_vmm_resize_invariance,
    InvariantResult, InvariantStatus, InvariantTolerances, InvariantsReport, DEFAULT_INVARIANT_COS_TOL,
    DEFAULT_INVARIANT_KL_TOL,
};
pub use span_replay::{
    aggregate_verdicts, capture_span_reference, capture_span_reference_with_setup, evaluate_span_output,
    replay_span_candidate, run_span_replay, CapturedSpanReference, SpanOutputComparison, SpanReplayConfig,
    SpanReplayItem, SpanReplayReport, SpanReplayVerdict,
};

use kaze_edge_manifest::{Call, ConstValue, Manifest};
use thiserror::Error;

/// Errors emitted by test and verification harnesses.
#[derive(Debug, Error)]
pub enum TestError {
    #[error("execution error: {0}")]
    Exec(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("invalid test input: {0}")]
    Invalid(String),
}

/// Read/write buffer I/O handle exposed inside [`ReplayTarget::run_program_with_hook`]
/// callbacks for capturing post-images and injecting boundary pre-images.
pub trait BufferAccess {
    /// Copies bytes from buffer `buf_name` into `dst`.
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError>;
    /// Copies `src` bytes into buffer `buf_name`.
    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError>;
    /// Returns `true` if this target supports direct host-side snapshots of persistent state
    /// `state_name` via [`Self::copy_state_d2h`]. Defaults to `false`.
    fn supports_state_capture(&self, _state_name: &str) -> bool {
        false
    }
    /// Optionally copies the active bytes of persistent state `state_name` to host memory for
    /// direct verification of unconsumed `state_writes` during span replay. Returns `Ok(None)`
    /// when direct state capture is not supported.
    fn copy_state_d2h(&self, _state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
        Ok(None)
    }
}

/// Pure-CPU execution abstraction consumed by [`span_replay`] and [`invariants`],
/// keeping `kaze-edge-test` completely free of GPU driver and runtime dependencies.
///
/// Inherits [`BufferAccess`] (`copy_d2h` / `copy_h2d`) so both targets and hook handles
/// share one unambiguous buffer I/O contract.
pub trait ReplayTarget: BufferAccess {
    /// Returns the verified manifest executed by this target.
    fn manifest(&self) -> &Manifest;

    /// Returns the runtime-resolved `calib` symbol table for dynamic shape evaluation.
    fn resolved_calib(&self) -> &BTreeMap<String, ConstValue>;

    /// Returns the allocated byte capacity of buffer `name`.
    fn buffer_size(&self, name: &str) -> Result<usize, TestError>;

    /// Returns whether eager execution is currently forced (used to restore prior state).
    fn force_eager(&self) -> bool {
        false
    }

    /// Forces or unforces eager execution (bypassing CUDA Graph capture/replay when `true`).
    fn set_force_eager(&mut self, force: bool);

    /// Executes program `name` with runtime `vars`.
    fn run_program(&mut self, name: &str, vars: &BTreeMap<String, u64>) -> Result<(), TestError>;

    /// Executes program `name` eagerly, invoking `hook(call_idx, call, buffers)` after each call.
    fn run_program_with_hook(
        &mut self,
        name: &str,
        vars: &BTreeMap<String, u64>,
        hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
    ) -> Result<(), TestError>;

    /// Resets per-sequence state buffers and runs `init: true` programs.
    fn reset_sequence_state(&mut self, preserve_expert_cache: bool) -> Result<(), TestError>;

    /// Returns `(base_dev_ptr, active_bytes)` for `state_name`, if allocated.
    fn state_info(&self, state_name: &str) -> Option<(u64, u64)>;

    /// Resizes `state_name`'s active physical capacity to `target_bytes`, returning the actual active bytes.
    fn set_state_active_bytes(&mut self, state_name: &str, target_bytes: u64) -> Result<u64, TestError>;

    /// Returns cumulative `(graph_captures, graph_launches, host_func_calls)` counters.
    fn graph_stats(&self) -> (u64, u64, u64);
}

/// Static span comparison summary between a reference and candidate manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanDiffSummary {
    pub ref_model: String,
    pub cand_model: String,
    pub programs_compared: usize,
    pub total_spans: usize,
    pub frontier_mismatch: bool,
}

/// Computes a structural summary between two manifests using full Span Diff.
pub fn summarize_pair(reference: &Manifest, candidate: &Manifest) -> SpanDiffSummary {
    let d = diff_manifests(reference, candidate);
    let total_spans = d.programs.iter().map(|p| p.spans.len()).sum();
    SpanDiffSummary {
        ref_model: d.ref_model,
        cand_model: d.cand_model,
        programs_compared: d.programs.len(),
        total_spans,
        frontier_mismatch: d.frontier_mismatch,
    }
}
