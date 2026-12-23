//! Pluggable pure-CPU execution backend seam for `kaze-edge-serve`:
//! - [`ServeBackend`]: clean execution seam receiving pool actions (`VmmResize`, `DemoteToDram`,
//!   `PromoteFromDram`, `SpillToNvme`, `PromoteFromNvme`), dynamic `offload_policy` updates,
//!   bounded 2K-4K `prefill_chunk` calls, and single-token `decode_step` calls.
//! - [`SimBackend`]: deterministic pure-CPU backend for loopback HTTP/SSE + multi-session
//!   / subagent / prefill-interleaving / VMM-sliding / `SpillCost` integration tests.

use crate::chat::ChatRenderer;
use crate::parsers::ParserDelimiters;
use crate::tokenizer::EdgeTokenizer;
use crate::ServeError;
use kaze_edge_manifest::ChatConfig;
use kaze_edge_pool::{FinishReason, PrefixKey, SessionPhysicalBinding};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Internal synthetic token marker used only by [`SimBackend`] tests to trigger `ToolCalls`.
const SIM_TOOL_CALL_MARKER_TOKEN: u32 = u32::MAX - 1;

/// Per-request sampling parameters passed to both [`ServeBackend::prefill_chunk`] (for final-chunk
/// token-0 sampling) and [`ServeBackend::decode_batch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingRequest {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: Option<i64>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub logprobs: bool,
    pub top_logprobs: usize,
}

impl Default for SamplingRequest {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            min_tokens: 0,
            ignore_eos: false,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

/// One candidate entry in a token's `top_logprobs` distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopLogprobEntry {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
}

/// Optional per-token log-probability metadata emitted when `logprobs` is requested and the
/// backend exposes a logits output buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobEntry>,
}

/// Execution capabilities advertised by a [`ServeBackend`] implementation so the scheduler
/// actor enforces physical slot/batching constraints without thrashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Maximum number of concurrent sequence slots physically resident in GPU state (`1` = single-slot).
    pub max_resident_slots: usize,
    /// Whether the backend supports batched multi-session decode without slot eviction.
    pub supports_batched_decode: bool,
    /// Whether `DemoteToDram` / `PromoteToVram` serialize full device sequence state.
    pub supports_device_state_demote: bool,
    /// Whether the backend supports multimodal vision encoding (`encode_vision`).
    pub supports_vision: bool,
}

impl Default for BackendCapabilities {
    fn default() -> Self {
        Self {
            max_resident_slots: usize::MAX,
            supports_batched_decode: true,
            supports_device_state_demote: true,
            supports_vision: false,
        }
    }
}

/// Output produced by a single decode step for one active session.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeStepOutput {
    pub token_id: u32,
    pub text: String,
    pub finish_reason: Option<FinishReason>,
    pub logprob: Option<TokenLogprob>,
}

/// One active sequence entry submitted to [`ServeBackend::decode_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct BatchDecodeItem {
    pub session_id: String,
    pub slot_id: Option<u32>,
    pub page_table: Vec<u32>,
    pub step_idx: usize,
    pub max_tokens: usize,
    pub sampling: SamplingRequest,
    pub max_burst: usize,
}

/// Fixed-size zero-allocation step trace sample emitted from [`ServeBackend`] to an optional
/// [`StepTraceSink`] (zero heap allocation, `Copy`, skipped when tracing is disabled or on
/// zero-GPU-launch `tok0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTraceSample {
    pub program: [u8; 32],
    pub program_len: u8,
    pub shape: [u8; 32],
    pub shape_len: u8,
    pub vars: [u8; 88],
    pub vars_len: u8,
    pub kv: i64,
    pub graph: bool,
    pub start_mono_ns: i64,
    pub end_mono_ns: i64,
    pub accept_len: i32,
    /// Exact sum across all sequences, even when the legacy integer mean rounds down.
    pub accepted_total: i64,
    /// Complete per-sequence counts for small batches, or all zeros if they do not fit.
    pub accept_lengths: [u8; 8],
    pub vmm_kv_mib: f32,
    pub vmm_expert_mib: f32,
    pub expert_cache_hit_permille: i32,
    pub pcie_h2d_bytes: i64,
    pub nvme_read_bytes: i64,
    pub cpu_worker_ms: f32,
    pub cpu_dispatches: u32,
    pub dma_ms: f32,
    pub nvme_io_ms: f32,
    pub nvme_sectors: u32,
}

impl Default for StepTraceSample {
    fn default() -> Self {
        Self {
            program: [0u8; 32],
            program_len: 0,
            shape: [0u8; 32],
            shape_len: 0,
            vars: [0u8; 88],
            vars_len: 0,
            kv: 0,
            graph: false,
            start_mono_ns: 0,
            end_mono_ns: 0,
            accept_len: 0,
            accepted_total: 0,
            accept_lengths: [0; 8],
            vmm_kv_mib: 0.0,
            vmm_expert_mib: 0.0,
            expert_cache_hit_permille: 0,
            pcie_h2d_bytes: 0,
            nvme_read_bytes: 0,
            cpu_worker_ms: 0.0,
            cpu_dispatches: 0,
            dma_ms: 0.0,
            nvme_io_ms: 0.0,
            nvme_sectors: 0,
        }
    }
}

impl StepTraceSample {
    pub fn set_spec_acceptance(&mut self, counts: impl ExactSizeIterator<Item = usize>) {
        let n = counts.len();
        self.accept_lengths.fill(0);
        self.accepted_total = 0;
        let mut fits = n <= self.accept_lengths.len();
        for (i, count) in counts.enumerate() {
            self.accepted_total += count as i64;
            fits &= (1..=usize::from(u8::MAX)).contains(&count);
            if fits {
                self.accept_lengths[i] = count as u8;
            }
        }
        if !fits {
            self.accept_lengths.fill(0);
        }
        self.accept_len = (self.accepted_total / n.max(1) as i64) as i32;
    }

    pub fn set_program(&mut self, s: &str) {
        (self.program, self.program_len) = copy_utf8_truncated(s);
    }

    pub fn set_shape(&mut self, s: &str) {
        (self.shape, self.shape_len) = copy_utf8_truncated(s);
    }

    pub fn set_vars(&mut self, s: &str) {
        (self.vars, self.vars_len) = copy_utf8_truncated(s);
    }
}

fn copy_utf8_truncated<const N: usize>(src: &str) -> ([u8; N], u8) {
    let mut buf = [0u8; N];
    let mut len = src.len().min(N);
    while len > 0 && !src.is_char_boundary(len) {
        len -= 1;
    }
    buf[..len].copy_from_slice(&src.as_bytes()[..len]);
    (buf, len as u8)
}

/// Optional zero-dependency trace sink injected by `kaze-edge-cli` (implemented over
/// `kaze-edge-trace`'s lock-free SPSC ring) so `kaze-edge-serve` stays lean.
pub trait StepTraceSink: Send + Sync {
    /// Records one completed GPU step without blocking decode.
    fn record_step(&self, sample: &StepTraceSample);
    /// Rotates and flushes the current Parquet trace file (`POST /kaze/trace/rotate`).
    fn rotate_now(&self) -> Result<String, String>;
}

/// Execution accounting metadata for one decode/speculative step (zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeExecutionMeta {
    /// `true` when this step executed a GPU/device forward launch; `false` when emitting
    /// zero-GPU-launch `tok0` sampled at prefill end.
    pub gpu_launched: bool,
    /// `true` when this step executed a speculative verification round (`spec_decode`).
    pub is_speculative: bool,
    /// Accepted token count reported by the speculative verifier (`0` when non-speculative).
    pub spec_accepted_tokens: u32,
    /// Optional zero-allocation step trace sample populated only when online tracing is active
    /// and `gpu_launched == true`.
    pub step_trace: Option<StepTraceSample>,
}

impl Default for DecodeExecutionMeta {
    fn default() -> Self {
        Self { gpu_launched: true, is_speculative: false, spec_accepted_tokens: 0, step_trace: None }
    }
}

/// Batched decode outputs for one sequence returned by [`ServeBackend::decode_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct BatchDecodeResult {
    pub session_id: String,
    pub outputs: Vec<DecodeStepOutput>,
    pub exec_meta: DecodeExecutionMeta,
}

/// Content-addressed multimodal media attachment extracted from an OpenAI or Anthropic request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaAttachment {
    /// Deterministic SHA-256-derived 64-bit content fingerprint.
    pub content_hash: u64,
    /// Media MIME type (e.g. `"image/png"`, `"image/jpeg"`, or `"text/uri-list"`).
    pub mime_type: String,
    /// Raw decoded media bytes (or UTF-8 URL bytes for external URLs).
    pub data: Vec<u8>,
}

/// Output produced by [`ServeBackend::encode_vision`] prior to multimodal prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionEncodeOutput {
    /// Total number of projected visual tokens generated across the request's attachments.
    pub media_tokens: usize,
    /// Optional per-token 3D multimodal positional coordinates (`[t, h, w]`).
    pub positions_3d: Option<Vec<[i32; 3]>>,
}

/// Static metadata & frontend hooks advertised once by a [`ServeBackend`].
#[derive(Clone)]
pub struct BackendDescriptor {
    pub model_name: String,
    pub total_routed_expert_bytes: Option<u64>,
    pub capabilities: BackendCapabilities,
    pub supports_logprobs: bool,
    pub max_context_tokens: Option<usize>,
    pub default_speculative_draft_tokens: usize,
    pub base_frac_q16: u32,
    pub chat_config: ChatConfig,
    pub chat_renderer: Option<Arc<ChatRenderer>>,
    pub edge_tokenizer: Option<Arc<EdgeTokenizer>>,
}

impl BackendDescriptor {
    pub fn minimal(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
            total_routed_expert_bytes: None,
            capabilities: BackendCapabilities::default(),
            supports_logprobs: false,
            max_context_tokens: None,
            default_speculative_draft_tokens: 1,
            base_frac_q16: 65_536,
            chat_config: ChatConfig::default(),
            chat_renderer: None,
            edge_tokenizer: None,
        }
    }
}

/// Request arguments for [`ServeBackend::prefill_chunk`].
#[derive(Debug, Clone, Copy)]
pub struct PrefillChunkRequest<'a> {
    pub session_id: &'a str,
    pub expected_prefix: &'a [u32],
    pub tokens: &'a [u32],
    pub token_offset: usize,
    pub is_final_chunk: bool,
    pub sampling: SamplingRequest,
    pub cancel: &'a AtomicBool,
}

/// Prefix reuse status reported in a single lookup by [`ServeBackend::query_prefix_reuse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixReuseInfo {
    /// Tokens reusable across live VRAM + cold DRAM/NVMe snapshots.
    pub reusable_len: usize,
    /// Tokens reusable strictly from live VRAM (or inline carry) without another cold promotion.
    pub live_reusable_len: usize,
    /// Cold (`DramCold` / `NvmeSpilled`) donor session ID when live VRAM does not cover the prefix.
    pub cold_donor: Option<String>,
}

impl PrefixReuseInfo {
    pub fn full(len: usize) -> Self {
        Self { reusable_len: len, live_reusable_len: len, cold_donor: None }
    }
}

/// Session DRAM/NVMe transfer operation executed by [`ServeBackend::transfer_session`].
#[derive(Debug, Clone, Copy)]
pub enum SessionTransferOp<'a> {
    WriteThroughDram {
        session_id: &'a str,
        kv_bytes: u64,
        gdn_bytes: u64,
        binding: Option<&'a SessionPhysicalBinding>,
    },
    DemoteToDram {
        session_id: &'a str,
        kv_bytes: u64,
        gdn_bytes: u64,
        already_written_through: bool,
        binding: Option<&'a SessionPhysicalBinding>,
    },
    PromoteToVram {
        session_id: &'a str,
        kv_bytes: u64,
        gdn_bytes: u64,
        binding: Option<&'a SessionPhysicalBinding>,
    },
    SpillToNvme {
        session_id: &'a str,
        path: &'a Path,
        total_bytes: u64,
        binding: Option<&'a SessionPhysicalBinding>,
    },
    RestoreFromNvme {
        session_id: &'a str,
        path: &'a Path,
        total_bytes: u64,
        binding: Option<&'a SessionPhysicalBinding>,
    },
}

/// Elastic VMM resize / scalar sync / dynamic offload operation executed by [`ServeBackend::apply_vmm_op`].
#[derive(Debug, Clone, Copy)]
pub enum VmmBackendOp<'a> {
    ResizeState {
        state_name: &'a str,
        target_bytes: u64,
        shrink_tail_first: bool,
    },
    SyncStateCapacity {
        state_name: &'a str,
        active_bytes: u64,
    },
    SetOffloadPolicy {
        frac_q16: u32,
        promote_min_k: u32,
    },
    /// Updates externally reserved VRAM bytes (from `POST /v1/vram {"reserve_mib": N}`) so
    /// transient VMM borrow planning never consumes VRAM reserved for external workloads.
    SetExternalVramReserved {
        reserved_bytes: u64,
    },
}

/// Physical slot & KV page-table layout operation executed by [`ServeBackend::apply_physical_op`].
#[derive(Debug, Clone, Copy)]
pub enum PhysicalLayoutOp<'a> {
    /// Binds `session_id`'s live physical slot and KV page table into the backend catalog.
    /// `cow_copies` carries `(old_page, new_page)` CoW heritage pairs whose GPU D2D copies have
    /// already been executed via [`PhysicalLayoutOp::CowCopyKvPages`].
    BindSession {
        session_id: &'a str,
        binding: &'a SessionPhysicalBinding,
        cow_copies: &'a [(u32, u32)],
    },
    /// Executes GPU D2D Copy-on-Write KV page copies `(src_page, dst_page)` in strict causal order
    /// (after any required `GrowState`, before any `CompactKvPages` / `ShrinkState`).
    CowCopyKvPages {
        copies: &'a [(u32, u32)],
    },
    CompactKvPages {
        moves: &'a [(u32, u32)],
    },
    CompactRecurrentSlots {
        moves: &'a [(String, u32, u32)],
    },
}

/// Per-session lifecycle/hint notification executed by [`ServeBackend::session_control`].
#[derive(Debug)]
pub enum SessionControlOp<'a> {
    Release {
        session_id: &'a str,
    },
    /// Drop request-scoped media once decode (including any residency rebuilds) is over.
    FinishTurn {
        session_id: &'a str,
    },
    AbortPrefill {
        session_id: &'a str,
    },
    TruncateGeneration {
        session_id: &'a str,
        discarded_tokens: usize,
    },
    SetPendingPrefixHint {
        session_id: &'a str,
        prefix_tokens: &'a [u32],
    },
    ClearPendingPrefixHint {
        session_id: &'a str,
    },
    SetPositions3d {
        session_id: &'a str,
        positions_3d: Option<Vec<[i32; 3]>>,
    },
}

/// Minimal 13-method execution, transfer, VMM, and trace seam driven by the central `kaze-edge-serve`
/// scheduler actor (`kaze-edge-pool::SessionPoolManager` is the single source of truth for slot
/// ownership, prefix reuse, and host DRAM cache budgeting).
pub trait ServeBackend: Send + Sync {
    /// Static metadata, capabilities, and frontend tokenizer/chat hooks for this backend.
    fn descriptor(&self) -> BackendDescriptor;

    /// Encodes a prompt string into token IDs.
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError>;

    /// Decodes a single generated token ID into UTF-8 text.
    fn detokenize(&self, token_id: u32) -> String;

    /// Executes one bounded prefill chunk (and samples `tok0` when `req.is_final_chunk`).
    fn prefill_chunk(&self, req: &PrefillChunkRequest<'_>) -> Result<(), ServeError>;

    /// Executes a decode step across `items.len() >= 1` concurrent resident sessions (supporting
    /// single-sequence and batched `spec_decode` via `item.max_burst`).
    fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError>;

    /// Executes one DRAM/NVMe session transfer (`WriteThroughDram`, `DemoteToDram`,
    /// `PromoteToVram`, `SpillToNvme`, `RestoreFromNvme`), returning bytes transferred when applicable.
    fn transfer_session(&self, op: SessionTransferOp<'_>) -> Result<u64, ServeError>;

    /// Applies an elastic VMM resize, `state_capacity` scalar sync, or dynamic `offload_policy`
    /// update, returning the actual mapped bytes on `ResizeState` (or `0` otherwise).
    fn apply_vmm_op(&self, op: VmmBackendOp<'_>) -> Result<u64, ServeError>;

    /// Queries the backend's actual live physically mapped VMM bytes
    /// `(kv_active_bytes, gdn_active_bytes, expert_active_bytes)` for mid-plan error resync.
    fn query_vmm_active_bytes(&self) -> Option<(u64, u64, u64)> {
        None
    }

    /// Applies physical slot/page-table binding, CoW page copies, or pre-shrink compaction moves.
    fn apply_physical_op(&self, _op: PhysicalLayoutOp<'_>) -> Result<(), ServeError> {
        Ok(())
    }

    /// Queries reusable prefix lengths (overall + live VRAM only) and optional cold donor in one call.
    fn query_prefix_reuse(&self, _session_id: &str, prefix_tokens: &[u32]) -> PrefixReuseInfo {
        PrefixReuseInfo::full(prefix_tokens.len())
    }

    /// Limits the initial physical reuse candidate using the prompt's content identity.
    fn query_prompt_reuse(&self, session_id: &str, prefix_tokens: &[u32], _keys: &[PrefixKey]) -> PrefixReuseInfo {
        self.query_prefix_reuse(session_id, prefix_tokens)
    }

    /// Checks a specific radix-matched KV donor before sharing its pages. Backends that track
    /// physical validity independently of the pool must check the slot owner and computed tip.
    fn live_kv_covers(&self, _session_id: &str, _prefix_tokens: &[u32]) -> bool {
        true
    }

    /// Applies per-session lifecycle, truncation, prefix hint, or 3D mRoPE metadata updates.
    fn session_control(&self, _op: SessionControlOp<'_>) -> Result<(), ServeError> {
        Ok(())
    }

    /// Prepares multimodal inputs once per turn using the same content-addressed spans as
    /// the radix cache. Backends with shared device storage encode under the prefill lock.
    fn encode_vision(
        &self,
        _session_id: &str,
        _attachments: &[MediaAttachment],
        _prompt_keys: &[PrefixKey],
    ) -> Result<VisionEncodeOutput, ServeError> {
        Err(ServeError::Backend("vision encoding unsupported".into()))
    }

    /// Pops the next queued prefill/vision [`StepTraceSample`] (FIFO) when online tracing is active.
    fn take_last_step_trace(&self) -> Option<StepTraceSample> {
        None
    }
}

// ---------------------------------------------------------------------------
// Pure-CPU Deterministic Simulation Backend: `SimBackend`
// ---------------------------------------------------------------------------

/// Recorded execution trace from [`SimBackend`] for asserting interleaving, VMM sliding,
/// dynamic offload policy updates, demotion, promotion, sampling plumbing, batched decode,
/// physical binding handoff, vision encoding, and NVMe `SpillCost` behavior.
#[derive(Debug, Clone, Default)]
pub struct SimTrace {
    pub vmm_resizes: Vec<(String, u64, bool)>,
    pub scalar_syncs: Vec<(String, u64)>,
    pub offload_policies: Vec<(u32, u32)>,
    pub write_throughs: Vec<(String, u64, u64)>,
    pub demotes: Vec<(String, u64, u64, bool)>,
    pub promotes: Vec<(String, u64, u64)>,
    pub nvme_spills: Vec<(String, String, u64)>,
    pub nvme_restores: Vec<(String, String, u64)>,
    pub released_sessions: Vec<String>,
    pub aborted_prefills: Vec<String>,
    /// Chronological execution events: `("prefill", sid, chunk_tokens, us)` or `("decode", sid, step_idx, us)`.
    pub timeline: Vec<(String, String, usize, u64)>,
    /// Recorded `(kind, session_id, sampling)` entries for prefill/decode calls.
    pub sampling_calls: Vec<(String, String, SamplingRequest)>,
    /// Recorded batched multi-slot decode invocations (`decode_batch`).
    pub batch_decodes: Vec<Vec<BatchDecodeItem>>,
    /// Recorded `(session_id, binding, cow_copies)` calls to `bind_session_physical`.
    pub physical_bindings: Vec<(String, SessionPhysicalBinding, Vec<(u32, u32)>)>,
    /// Recorded causal GPU D2D Copy-on-Write KV page copy batches (`CowCopyKvPages`).
    pub cow_copies: Vec<Vec<(u32, u32)>>,
    /// Recorded KV page compaction move batches (`apply_kv_compaction`).
    pub kv_compactions: Vec<Vec<(u32, u32)>>,
    /// Recorded recurrent slot compaction move batches (`apply_slot_compaction`).
    pub slot_compactions: Vec<Vec<(String, u32, u32)>>,
    /// Recorded `(session_id, binding)` passed to `demote_session_to_dram_with_binding`.
    pub demote_bindings: Vec<(String, Option<SessionPhysicalBinding>)>,
    /// Recorded `(session_id, binding)` passed to `promote_session_to_vram_with_binding`.
    pub promote_bindings: Vec<(String, Option<SessionPhysicalBinding>)>,
    /// Recorded `(session_id, binding)` passed to `spill_session_to_nvme_with_binding`.
    pub spill_bindings: Vec<(String, Option<SessionPhysicalBinding>)>,
    /// Recorded `(session_id, binding)` passed to `restore_session_from_nvme_with_binding`.
    pub restore_bindings: Vec<(String, Option<SessionPhysicalBinding>)>,
    /// Recorded `(session_id, attachments)` passed to `encode_vision`.
    pub vision_encodes: Vec<(String, Vec<MediaAttachment>)>,
    /// Recorded `positions_3d` stored directly on session state by `encode_vision`.
    pub vision_positions_3d: BTreeMap<String, Vec<[i32; 3]>>,
    /// Recorded `(session_id, positions_3d)` passed to `SessionControlOp::SetPositions3d`.
    pub positions_3d_calls: Vec<(String, Option<Vec<[i32; 3]>>)>,
}

/// Deterministic pure-CPU backend for loopback HTTP/SSE + multi-session/subagent tests.
///
/// Prompt conventions understood by `SimBackend`:
/// - `"[tokens:N]"` inside prompt expands deterministically to `N` synthetic tokens (optionally
///   prefixed with `"[prefix:K]"` so multiple sessions share an exact `K`-token Radix prefix).
/// - `"[tool_call]"` causes generation to end with `FinishReason::ToolCalls` instead of `Stop`.
pub struct SimBackend {
    model_name: String,
    max_context_tokens: Option<usize>,
    total_routed_expert_bytes: Option<u64>,
    base_frac_q16: u32,
    capabilities: BackendCapabilities,
    chat_config: ChatConfig,
    chat_renderer: Option<Arc<ChatRenderer>>,
    edge_tokenizer: Option<Arc<EdgeTokenizer>>,
    prefill_chunk_delay: Duration,
    decode_step_delay: Duration,
    default_reply_tokens: usize,
    reply_chunks: Option<Vec<String>>,
    t0: Instant,
    session_modes: Mutex<BTreeMap<String, FinishReason>>,
    session_step_counts: Mutex<BTreeMap<String, usize>>,
    trace: Mutex<SimTrace>,
}

impl SimBackend {
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
            max_context_tokens: None,
            total_routed_expert_bytes: Some(30 * 1024 * 1024 * 1024),
            base_frac_q16: 16_384,
            capabilities: BackendCapabilities::default(),
            chat_config: ChatConfig::default(),
            chat_renderer: None,
            edge_tokenizer: None,
            prefill_chunk_delay: Duration::from_millis(0),
            decode_step_delay: Duration::from_millis(0),
            default_reply_tokens: 6,
            reply_chunks: None,
            t0: Instant::now(),
            session_modes: Mutex::new(BTreeMap::new()),
            session_step_counts: Mutex::new(BTreeMap::new()),
            trace: Mutex::new(SimTrace::default()),
        }
    }

    pub fn with_capabilities(mut self, capabilities: BackendCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    pub fn with_vision_support(mut self, supports_vision: bool) -> Self {
        self.capabilities.supports_vision = supports_vision;
        self
    }

    pub fn with_delays(mut self, prefill_chunk_delay: Duration, decode_step_delay: Duration) -> Self {
        self.prefill_chunk_delay = prefill_chunk_delay;
        self.decode_step_delay = decode_step_delay;
        self
    }

    pub fn with_default_reply_tokens(mut self, n: usize) -> Self {
        self.default_reply_tokens = n.max(1);
        self
    }

    pub fn with_total_experts_bytes(mut self, bytes: u64) -> Self {
        self.total_routed_expert_bytes = (bytes > 0).then_some(bytes);
        self
    }

    pub fn with_total_experts_bytes_opt(mut self, bytes: Option<u64>) -> Self {
        self.total_routed_expert_bytes = bytes.filter(|&b| b > 0);
        self
    }

    pub fn with_base_frac_q16(mut self, frac_q16: u32) -> Self {
        self.base_frac_q16 = frac_q16;
        self
    }

    pub fn with_chat_config(mut self, cfg: ChatConfig) -> Self {
        self.chat_config = cfg;
        self
    }

    pub fn with_chat_renderer(mut self, renderer: Arc<ChatRenderer>) -> Self {
        self.chat_renderer = Some(renderer);
        self
    }

    pub fn with_edge_tokenizer(mut self, tokenizer: Arc<EdgeTokenizer>) -> Self {
        self.edge_tokenizer = Some(tokenizer);
        self
    }

    pub fn with_max_context_tokens(mut self, max_context_tokens: usize) -> Self {
        self.max_context_tokens = (max_context_tokens > 0).then_some(max_context_tokens);
        self
    }

    /// Configures deterministic text chunks emitted across decode steps (useful for testing
    /// reasoning/tool-call SSE and JSON parsing end-to-end).
    pub fn with_reply_chunks(mut self, chunks: Vec<String>) -> Self {
        self.default_reply_tokens = chunks.len().max(1);
        self.reply_chunks = Some(chunks);
        self
    }

    pub fn trace_snapshot(&self) -> SimTrace {
        self.trace.lock().expect("trace mutex").clone()
    }

    /// Configures a deterministic finish reason for `session_id` (used in tests).
    pub fn set_session_finish_reason(&self, session_id: &str, reason: FinishReason) {
        self.session_modes.lock().expect("modes mutex").insert(session_id.to_string(), reason);
    }

    fn parse_tag_usize(text: &str, tag: &str) -> Option<usize> {
        let idx = text.find(tag)?;
        let rest = &text[idx + tag.len()..];
        let end = rest.find(']')?;
        rest[..end].trim().parse::<usize>().ok()
    }

    fn word_token_id(word: &str) -> u32 {
        let mut h: u32 = 1000;
        for b in word.as_bytes() {
            h = h.wrapping_mul(31).wrapping_add(*b as u32);
        }
        (h % 100_000) + 10
    }
}

impl ServeBackend for SimBackend {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            model_name: self.model_name.clone(),
            total_routed_expert_bytes: self.total_routed_expert_bytes,
            capabilities: self.capabilities,
            supports_logprobs: true,
            max_context_tokens: self.max_context_tokens,
            default_speculative_draft_tokens: 1,
            base_frac_q16: self.base_frac_q16,
            chat_config: self.chat_config.clone(),
            chat_renderer: self.chat_renderer.clone(),
            edge_tokenizer: self.edge_tokenizer.clone(),
        }
    }

    fn encode_vision(
        &self,
        session_id: &str,
        attachments: &[MediaAttachment],
        _prompt_keys: &[PrefixKey],
    ) -> Result<VisionEncodeOutput, ServeError> {
        if !self.capabilities.supports_vision {
            return Err(ServeError::Backend("vision encoding unsupported".into()));
        }
        let positions_3d: Vec<[i32; 3]> = (0..attachments.len()).map(|i| [0, i as i32, 0]).collect();
        {
            let mut trace = self.trace.lock().expect("trace mutex");
            trace.vision_encodes.push((session_id.to_string(), attachments.to_vec()));
            trace.vision_positions_3d.insert(session_id.to_string(), positions_3d.clone());
        }
        Ok(VisionEncodeOutput { media_tokens: attachments.len(), positions_3d: Some(positions_3d) })
    }

    fn session_control(&self, op: SessionControlOp<'_>) -> Result<(), ServeError> {
        match op {
            SessionControlOp::Release { session_id } => {
                self.session_step_counts.lock().expect("step counts mutex").remove(session_id);
                self.trace.lock().expect("trace mutex").released_sessions.push(session_id.to_string());
            }
            SessionControlOp::AbortPrefill { session_id } => {
                self.trace.lock().expect("trace mutex").aborted_prefills.push(session_id.to_string());
            }
            SessionControlOp::SetPositions3d { session_id, positions_3d } => {
                self.trace.lock().expect("trace mutex").positions_3d_calls.push((session_id.to_string(), positions_3d));
            }
            SessionControlOp::FinishTurn { .. }
            | SessionControlOp::TruncateGeneration { .. }
            | SessionControlOp::SetPendingPrefixHint { .. }
            | SessionControlOp::ClearPendingPrefixHint { .. } => {}
        }
        Ok(())
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
        let prefix_len = Self::parse_tag_usize(text, "[prefix:").unwrap_or(0);
        let extra_tokens = Self::parse_tag_usize(text, "[tokens:").unwrap_or(0);
        let mut out = Vec::new();
        if prefix_len > 0 {
            out.extend((1..=prefix_len).map(|i| i as u32));
        }
        if extra_tokens > 0 {
            let mut h: u32 = 2_166_136_261;
            for b in text.as_bytes() {
                h ^= *b as u32;
                h = h.wrapping_mul(16_777_619);
            }
            let base = 1_000_000u32 + (h % 500_000) * 100;
            out.extend((0..extra_tokens).map(|i| base + i as u32));
        }
        if out.is_empty() {
            let media_ph = self.chat_config.media_placeholder_token.as_deref().filter(|s| !s.is_empty());
            if let Some(ph) = media_ph {
                let mut rest = text;
                while let Some(pos) = rest.find(ph) {
                    for word in rest[..pos].split_whitespace() {
                        out.push(Self::word_token_id(word));
                    }
                    out.push(Self::word_token_id(ph));
                    rest = &rest[pos + ph.len()..];
                }
                for word in rest.split_whitespace() {
                    out.push(Self::word_token_id(word));
                }
            } else {
                for word in text.split_whitespace() {
                    out.push(Self::word_token_id(word));
                }
            }
            if out.is_empty() {
                out.push(42);
            }
        }
        if text.contains("[tool_call]") {
            out.push(SIM_TOOL_CALL_MARKER_TOKEN);
        }
        Ok(out)
    }

    fn detokenize(&self, token_id: u32) -> String {
        format!("tok{token_id} ")
    }

    fn apply_vmm_op(&self, op: VmmBackendOp<'_>) -> Result<u64, ServeError> {
        match op {
            VmmBackendOp::ResizeState { state_name, target_bytes, shrink_tail_first } => {
                self.trace.lock().expect("trace mutex").vmm_resizes.push((
                    state_name.to_string(),
                    target_bytes,
                    shrink_tail_first,
                ));
                Ok(target_bytes)
            }
            VmmBackendOp::SyncStateCapacity { state_name, active_bytes } => {
                self.trace.lock().expect("trace mutex").scalar_syncs.push((state_name.to_string(), active_bytes));
                Ok(0)
            }
            VmmBackendOp::SetOffloadPolicy { frac_q16, promote_min_k } => {
                self.trace.lock().expect("trace mutex").offload_policies.push((frac_q16, promote_min_k));
                Ok(0)
            }
            VmmBackendOp::SetExternalVramReserved { .. } => Ok(0),
        }
    }

    fn transfer_session(&self, op: SessionTransferOp<'_>) -> Result<u64, ServeError> {
        let mut trace = self.trace.lock().expect("trace mutex");
        match op {
            SessionTransferOp::WriteThroughDram { session_id, kv_bytes, gdn_bytes, .. } => {
                trace.write_throughs.push((session_id.to_string(), kv_bytes, gdn_bytes));
                Ok(kv_bytes.saturating_add(gdn_bytes))
            }
            SessionTransferOp::DemoteToDram { session_id, kv_bytes, gdn_bytes, already_written_through, binding } => {
                trace.demote_bindings.push((session_id.to_string(), binding.cloned()));
                trace.demotes.push((session_id.to_string(), kv_bytes, gdn_bytes, already_written_through));
                Ok(kv_bytes.saturating_add(gdn_bytes))
            }
            SessionTransferOp::PromoteToVram { session_id, kv_bytes, gdn_bytes, binding } => {
                trace.promote_bindings.push((session_id.to_string(), binding.cloned()));
                trace.promotes.push((session_id.to_string(), kv_bytes, gdn_bytes));
                Ok(kv_bytes.saturating_add(gdn_bytes))
            }
            SessionTransferOp::SpillToNvme { session_id, path, total_bytes, binding } => {
                trace.spill_bindings.push((session_id.to_string(), binding.cloned()));
                trace.nvme_spills.push((session_id.to_string(), path.display().to_string(), total_bytes));
                Ok(total_bytes)
            }
            SessionTransferOp::RestoreFromNvme { session_id, path, total_bytes, binding } => {
                trace.restore_bindings.push((session_id.to_string(), binding.cloned()));
                trace.nvme_restores.push((session_id.to_string(), path.display().to_string(), total_bytes));
                Ok(total_bytes)
            }
        }
    }

    fn apply_physical_op(&self, op: PhysicalLayoutOp<'_>) -> Result<(), ServeError> {
        let mut trace = self.trace.lock().expect("trace mutex");
        match op {
            PhysicalLayoutOp::BindSession { session_id, binding, cow_copies } => {
                trace.physical_bindings.push((session_id.to_string(), binding.clone(), cow_copies.to_vec()));
            }
            PhysicalLayoutOp::CowCopyKvPages { copies } => {
                if !copies.is_empty() {
                    trace.cow_copies.push(copies.to_vec());
                }
            }
            PhysicalLayoutOp::CompactKvPages { moves } => {
                if !moves.is_empty() {
                    trace.kv_compactions.push(moves.to_vec());
                }
            }
            PhysicalLayoutOp::CompactRecurrentSlots { moves } => {
                if !moves.is_empty() {
                    trace.slot_compactions.push(moves.to_vec());
                }
            }
        }
        Ok(())
    }

    fn prefill_chunk(&self, req: &PrefillChunkRequest<'_>) -> Result<(), ServeError> {
        if req.cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        if req.token_offset == 0 || req.is_final_chunk {
            self.session_step_counts.lock().expect("step counts mutex").insert(req.session_id.to_string(), 0);
        }
        if req.tokens.contains(&SIM_TOOL_CALL_MARKER_TOKEN) {
            self.session_modes.lock().expect("modes mutex").insert(req.session_id.to_string(), FinishReason::ToolCalls);
        }
        if !self.prefill_chunk_delay.is_zero() {
            std::thread::sleep(self.prefill_chunk_delay);
        }
        let elapsed_us = self.t0.elapsed().as_micros() as u64;
        let mut trace = self.trace.lock().expect("trace mutex");
        trace.timeline.push(("prefill".to_string(), req.session_id.to_string(), req.tokens.len(), elapsed_us));
        trace.sampling_calls.push(("prefill".to_string(), req.session_id.to_string(), req.sampling));
        Ok(())
    }

    fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
        if items.len() > 1 {
            self.trace.lock().expect("trace mutex").batch_decodes.push(items.to_vec());
        }
        let mut results = Vec::with_capacity(items.len());
        for item in items {
            let step_idx = self
                .session_step_counts
                .lock()
                .expect("step counts mutex")
                .get(&item.session_id)
                .copied()
                .unwrap_or(item.step_idx);
            let out = self.decode_step_sim(&item.session_id, step_idx, item.max_tokens, item.sampling)?;
            results.push(BatchDecodeResult {
                session_id: item.session_id.clone(),
                outputs: vec![out],
                exec_meta: DecodeExecutionMeta::default(),
            });
        }
        Ok(results)
    }
}

impl SimBackend {
    /// Deterministic single-step decode helper for [`SimBackend`] and test wrappers.
    pub fn decode_step_sim(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
    ) -> Result<DecodeStepOutput, ServeError> {
        self.session_step_counts.lock().expect("step counts mutex").insert(session_id.to_string(), step_idx + 1);
        if !self.decode_step_delay.is_zero() {
            std::thread::sleep(self.decode_step_delay);
        }
        let elapsed_us = self.t0.elapsed().as_micros() as u64;
        {
            let mut trace = self.trace.lock().expect("trace mutex");
            trace.timeline.push(("decode".to_string(), session_id.to_string(), step_idx, elapsed_us));
            trace.sampling_calls.push(("decode".to_string(), session_id.to_string(), sampling));
        }

        let configured_finish =
            self.session_modes.lock().expect("modes mutex").get(session_id).copied().unwrap_or(FinishReason::Stop);

        let target_len = if sampling.ignore_eos {
            max_tokens.max(1)
        } else {
            max_tokens.min(self.default_reply_tokens.max(sampling.min_tokens)).max(1)
        };
        let is_last = step_idx + 1 >= target_len;
        let finish_reason = if is_last {
            if sampling.ignore_eos || max_tokens < self.default_reply_tokens {
                Some(FinishReason::Length)
            } else {
                Some(configured_finish)
            }
        } else {
            None
        };

        let token_id = 100 + step_idx as u32;
        let text = if let Some(ref chunks) = self.reply_chunks {
            chunks.get(step_idx).cloned().unwrap_or_default()
        } else if finish_reason == Some(FinishReason::ToolCalls) {
            let delims = ParserDelimiters::from_config(&self.chat_config);
            format!("{}{{\"name\":\"read_file\"}}{}", delims.tool_open, delims.tool_close)
        } else {
            format!("chunk_{step_idx} ")
        };

        let logprob = if sampling.logprobs {
            let mut top = Vec::new();
            let top_n = sampling.top_logprobs;
            if top_n > 0 {
                top.push(TopLogprobEntry { token_id, token: text.clone(), logprob: -0.1 });
                for k in 1..top_n {
                    top.push(TopLogprobEntry {
                        token_id: token_id.saturating_add(k as u32),
                        token: format!("alt_{k}"),
                        logprob: -0.1 - (k as f32) * 0.5,
                    });
                }
            }
            Some(TokenLogprob { token_id, token: text.clone(), logprob: -0.1, top_logprobs: top })
        } else {
            None
        };

        Ok(DecodeStepOutput { token_id, text, finish_reason, logprob })
    }
}

#[test]
fn spec_trace_preserves_totals_without_truncating_large_batches() {
    let mut sample = StepTraceSample::default();
    sample.set_spec_acceptance([4, 1].into_iter());
    assert_eq!(sample.accepted_total, 5);
    assert_eq!(sample.accept_lengths, [4, 1, 0, 0, 0, 0, 0, 0]);
    sample.set_spec_acceptance([2; 9].into_iter());
    assert_eq!(sample.accepted_total, 18);
    assert_eq!(sample.accept_lengths, [0; 8]);
    sample.set_spec_acceptance([1, 256].into_iter());
    assert_eq!(sample.accepted_total, 257);
    assert_eq!(sample.accept_lengths, [0; 8]);
}
