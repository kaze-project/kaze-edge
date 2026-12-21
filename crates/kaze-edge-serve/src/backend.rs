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
use kaze_edge_pool::{FinishReason, SessionPhysicalBinding};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Internal synthetic token marker used only by [`SimBackend`] tests to trigger `ToolCalls`.
const SIM_TOOL_CALL_MARKER_TOKEN: u32 = u32::MAX - 1;

/// Per-request sampling parameters passed to both [`ServeBackend::prefill_chunk`] (for final-chunk
/// token-0 sampling) and [`ServeBackend::decode_step`] / [`ServeBackend::decode_step_batch`].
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
    /// Whether `demote_session_to_dram` / `promote_session_to_vram` serialize full device sequence state.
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

/// Execution accounting metadata for one decode/speculative step (zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeExecutionMeta {
    /// `true` when this step executed a GPU/device forward launch; `false` when emitting
    /// zero-GPU-launch `tok0` sampled at prefill end.
    pub gpu_launched: bool,
    /// `true` when this step executed a speculative verification round (`spec_decode`).
    pub is_speculative: bool,
    /// Accepted token count reported by the speculative verifier (`0` when non-speculative).
    pub spec_accepted_tokens: u32,
}

impl Default for DecodeExecutionMeta {
    fn default() -> Self {
        Self { gpu_launched: true, is_speculative: false, spec_accepted_tokens: 0 }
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

/// Pluggable execution backend driven by the central `kaze-edge-serve` scheduler actor.
pub trait ServeBackend: Send + Sync {
    /// Model identifier exposed in `/v1/models`, `/health`, and completion responses.
    fn model_name(&self) -> &str;

    /// Total routed MoE expert weight size in bytes (used with live `expert_cache` bytes
    /// to compute `expert_residency_ratio` for concurrency gating). Returns `None` when
    /// unknown or omitted (`StateSpec::BytePool::max_bytes` absent / dense model) so the
    /// pool never mistakes an omitted ceiling for 100% residency.
    fn total_routed_expert_bytes(&self) -> Option<u64>;

    /// Encodes a prompt string into token IDs.
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError>;

    /// Decodes a single generated token ID into UTF-8 text.
    fn detokenize(&self, token_id: u32) -> String;

    /// Resizes a `vram_vmm` state's physically mapped bytes while keeping `base_dev_ptr` invariant.
    fn resize_vmm_state(&self, state_name: &str, target_bytes: u64, shrink_tail_first: bool)
        -> Result<u64, ServeError>;

    /// Refreshes `fill: "state_capacity"` scalars after VMM resize before next graph launch.
    fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError>;

    /// Schedules asynchronous D2H write-through of KV + GDN state while `ToolCallsPinned`.
    fn schedule_dram_write_through(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError>;

    /// Demotes session KV + GDN state from VRAM to Host DRAM.
    fn demote_session_to_dram(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        already_written_through: bool,
    ) -> Result<(), ServeError>;

    /// Promotes session KV + GDN state from Host DRAM back into VRAM.
    fn promote_session_to_vram(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError>;

    /// Zero-double-buffer `O_DIRECT` spill of a cold DRAM session to NVMe (`SpillCost` admitted).
    fn spill_session_to_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError>;

    /// Zero-double-buffer `O_DIRECT` restore of an NVMe-spilled session into Host DRAM backing.
    fn restore_session_from_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError>;

    /// Executes one bounded 2K-4K prefill chunk for `session_id` starting at `token_offset`.
    /// `expected_prefix` contains the exact prompt tokens `[0..token_offset]` so single-slot
    /// backends can verify token equality before reusing resident/checkpointed state and fall
    /// back to clean re-prefill on mismatch.
    /// `cancel` combines per-request client disconnect cancellation and actor shutdown so
    /// multi-pass backend prefill loops can halt promptly between sub-chunks.
    /// When `is_final_chunk` is `true`, `sampling` controls sampling of generated token 0.
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk(
        &self,
        session_id: &str,
        expected_prefix: &[u32],
        tokens: &[u32],
        token_offset: usize,
        is_final_chunk: bool,
        sampling: SamplingRequest,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError>;

    /// Execution capabilities advertised by this backend (defaults to multi-slot simulation).
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }

    /// Whether this backend can populate [`TokenLogprob`] on decode outputs (e.g. when the
    /// manifest exposes a `Fill::Logits` output buffer).
    fn supports_logprobs(&self) -> bool {
        false
    }

    /// Maximum supported total sequence length (`prompt + completion`), if enforced by the manifest.
    fn max_context_tokens(&self) -> Option<usize> {
        None
    }

    /// Notifies the backend when a multi-token [`Self::decode_step_batch`] burst was truncated
    /// early by a client `stop_sequence`, `max_tokens`, or cancellation, passing the exact count
    /// of un-emitted tail tokens `discarded_tokens = total_emitted - consumed` so resident token
    /// history and GPU slot state can be reconciled accurately.
    fn on_generation_truncated(&self, _session_id: &str, _discarded_tokens: usize) {}

    /// Releases any backend-side metadata, snapshots, or spill artifacts tracked for `session_id`
    /// when the pool drops or evicts that session (`DropColdSession`).
    fn release_session(&self, _session_id: &str) {}

    /// Clears any in-progress prefill cursor state for `session_id` when prefill is aborted or
    /// cancelled mid-flight so subsequent turns re-initialize RNG / stream decoder cleanly.
    fn abort_prefill(&self, _session_id: &str) {}

    /// Supplies the target prompt prefix tokens for `session_id` ahead of DRAM/NVMe promotion so
    /// the backend can select the longest matching donor snapshot or embedded recurrent checkpoint
    /// (e.g. anonymous cross-session reuse or `<think>`-stripped multi-turn rewinds).
    fn set_pending_prefix_hint(&self, _session_id: &str, _prefix_tokens: &[u32]) {}

    /// Clears any pending prefix hint previously supplied via [`Self::set_pending_prefix_hint`].
    fn clear_pending_prefix_hint(&self, _session_id: &str) {}

    /// Queries the backend's actual live physically mapped VMM bytes
    /// `(kv_active_bytes, gdn_active_bytes, expert_active_bytes)` so the scheduler can resync
    /// [`kaze_edge_pool::ElasticVmmLedger`] and re-issue `state_capacity` scalars +
    /// `offload_policy` after any mid-plan `execute_pool_actions` failure.
    fn query_vmm_active_bytes(&self) -> Option<(u64, u64, u64)> {
        None
    }

    /// Return how many tokens of `prefix_tokens` (`0..=prefix_tokens.len()`) are physically
    /// resident or restorable for `session_id` without re-prefilling from token 0 (spanning live
    /// VRAM residency, live checkpoints, cold DRAM snapshots, and NVMe spill metadata).
    fn reusable_prefix_len(&self, _session_id: &str, prefix_tokens: &[u32]) -> usize {
        prefix_tokens.len()
    }

    /// Return how many tokens of `prefix_tokens` are currently reusable from live VRAM residency
    /// (or inline-restorable carry-only snapshots) WITHOUT performing another cold DRAM/NVMe
    /// restore. Used post-promotion so `cached_tokens` never over-reports unpromoted cold state.
    fn live_reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
        self.reusable_prefix_len(session_id, prefix_tokens)
    }

    /// Returns the `session_id` of the cold (`DramCold` / `NvmeSpilled`) donor holding the
    /// snapshot or embedded recurrent checkpoint matching `prefix_tokens` when live VRAM does not
    /// already cover `prefix_tokens`.
    fn preferred_cold_prefix_donor(&self, _session_id: &str, _prefix_tokens: &[u32]) -> Option<String> {
        None
    }

    /// Executes one decode step for `session_id` and returns the sampled token + optional stop reason.
    fn decode_step(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
    ) -> Result<DecodeStepOutput, ServeError>;

    /// Executes one decode step that may emit `1..=K` accepted tokens (e.g. lossless speculative
    /// `spec_decode` rounds). Defaults to delegating to [`Self::decode_step`].
    fn decode_step_batch(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
        _speculative_draft_tokens: usize,
    ) -> Result<Vec<DecodeStepOutput>, ServeError> {
        Ok(vec![self.decode_step(session_id, step_idx, max_tokens, sampling)?])
    }

    /// Executes a true batched decode step across `items.len() >= 1` concurrent resident sessions
    /// (`slot_id`, `page_table`, per-sequence `sampling` and `max_burst`). Defaults to looping
    /// over [`Self::decode_step_batch`] for single-slot/mock backends.
    fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
        let mut results = Vec::with_capacity(items.len());
        for item in items {
            let outputs = self.decode_step_batch(
                &item.session_id,
                item.step_idx,
                item.max_tokens,
                item.sampling,
                item.max_burst,
            )?;
            let is_spec = item.max_burst > 1 && outputs.len() > 1;
            results.push(BatchDecodeResult {
                session_id: item.session_id.clone(),
                exec_meta: DecodeExecutionMeta {
                    gpu_launched: true,
                    is_speculative: is_spec,
                    spec_accepted_tokens: if is_spec { outputs.len() as u32 } else { 0 },
                },
                outputs,
            });
        }
        Ok(results)
    }

    /// Supplies updated physical slot and KV page-table bindings (plus any Copy-on-Write
    /// `(src_page, dst_page)` copies) assigned by `kaze-edge-pool` for `session_id`.
    fn bind_session_physical(
        &self,
        _session_id: &str,
        _binding: &SessionPhysicalBinding,
        _cow_copies: &[(u32, u32)],
    ) -> Result<(), ServeError> {
        Ok(())
    }

    /// Executes `(old_high_page, new_low_free_page)` KV page copies prior to a VMM tail shrink.
    fn apply_kv_compaction(&self, _moves: &[(u32, u32)]) -> Result<(), ServeError> {
        Ok(())
    }

    /// Executes `(session_id, old_high_slot, new_low_free_slot)` recurrent slot copies prior to
    /// a `PerSeq` VMM tail shrink.
    fn apply_slot_compaction(&self, _moves: &[(String, u32, u32)]) -> Result<(), ServeError> {
        Ok(())
    }

    /// Schedules asynchronous D2H write-through with the session's live physical binding.
    fn schedule_dram_write_through_with_binding(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        _binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        self.schedule_dram_write_through(session_id, kv_bytes, gdn_bytes)
    }

    /// Demotes session KV + GDN state from VRAM to Host DRAM using the pre-release physical
    /// binding (`slot_id`, `page_table`). Defaults to [`Self::demote_session_to_dram`].
    fn demote_session_to_dram_with_binding(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        already_written_through: bool,
        _binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        self.demote_session_to_dram(session_id, kv_bytes, gdn_bytes, already_written_through)
    }

    /// Promotes session KV + GDN state from Host DRAM back into VRAM at the newly assigned
    /// physical binding (`slot_id`, `page_table`). Defaults to [`Self::promote_session_to_vram`].
    fn promote_session_to_vram_with_binding(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        _binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        self.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
    }

    /// Zero-double-buffer `O_DIRECT` spill of a cold DRAM session to NVMe with optional released
    /// physical binding metadata. Defaults to [`Self::spill_session_to_nvme`].
    fn spill_session_to_nvme_with_binding(
        &self,
        session_id: &str,
        path: &Path,
        total_bytes: u64,
        _binding: Option<&SessionPhysicalBinding>,
    ) -> Result<u64, ServeError> {
        self.spill_session_to_nvme(session_id, path, total_bytes)
    }

    /// Zero-double-buffer `O_DIRECT` restore of an NVMe-spilled session into Host DRAM backing
    /// with optional target physical binding metadata. Defaults to [`Self::restore_session_from_nvme`].
    fn restore_session_from_nvme_with_binding(
        &self,
        session_id: &str,
        path: &Path,
        total_bytes: u64,
        _binding: Option<&SessionPhysicalBinding>,
    ) -> Result<u64, ServeError> {
        self.restore_session_from_nvme(session_id, path, total_bytes)
    }

    /// Whether this backend supports multimodal vision encoding (`encode_vision`).
    fn supports_vision(&self) -> bool {
        false
    }

    /// Encodes multimodal `attachments` for `session_id` prior to prefill.
    fn encode_vision(
        &self,
        _session_id: &str,
        _attachments: &[MediaAttachment],
    ) -> Result<VisionEncodeOutput, ServeError> {
        Err(ServeError::Backend("vision encoding unsupported".into()))
    }

    /// Supplies optional 3D multimodal positional coordinates (`[t, h, w]`) for `session_id`.
    fn set_session_positions_3d(
        &self,
        _session_id: &str,
        _positions_3d: Option<Vec<[i32; 3]>>,
    ) -> Result<(), ServeError> {
        Ok(())
    }

    /// Default speculative block width advertised by the loaded manifest (`1` = standard
    /// single-token decode, `> 1` = multi-token `spec_decode` step width).
    fn default_speculative_draft_tokens(&self) -> usize {
        1
    }

    /// Updates dynamic offload policy (`[frac_q16, promote_min_k]`) outside CUDA Graph on VMM resize.
    fn set_offload_policy(&self, _frac_q16: u32, _promote_min_k: u32) -> Result<(), ServeError> {
        Ok(())
    }

    /// Calibrated baseline `FRAC_Q16` offload fraction (`0..=65536`).
    fn base_frac_q16(&self) -> u32 {
        65_536
    }

    /// Declarative frontend parser configuration projected from `manifest.chat`.
    fn chat_config(&self) -> ChatConfig {
        ChatConfig::default()
    }

    /// Optional compiled Jinja2 chat template renderer for `/v1/chat/completions` & `/v1/messages`.
    fn chat_renderer(&self) -> Option<Arc<ChatRenderer>> {
        None
    }

    /// Optional HuggingFace [`EdgeTokenizer`] used for prompt tokenization and delta caching.
    fn edge_tokenizer(&self) -> Option<Arc<EdgeTokenizer>> {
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
    /// Recorded `(session_id, positions_3d)` passed to `set_session_positions_3d`.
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
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn total_routed_expert_bytes(&self) -> Option<u64> {
        self.total_routed_expert_bytes
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn supports_vision(&self) -> bool {
        self.capabilities.supports_vision
    }

    fn encode_vision(
        &self,
        session_id: &str,
        attachments: &[MediaAttachment],
    ) -> Result<VisionEncodeOutput, ServeError> {
        if !self.capabilities.supports_vision {
            return Err(ServeError::Backend("vision encoding unsupported".into()));
        }
        self.trace.lock().expect("trace mutex").vision_encodes.push((session_id.to_string(), attachments.to_vec()));
        let positions_3d: Vec<[i32; 3]> = (0..attachments.len()).map(|i| [0, i as i32, 0]).collect();
        Ok(VisionEncodeOutput { media_tokens: attachments.len(), positions_3d: Some(positions_3d) })
    }

    fn set_session_positions_3d(
        &self,
        session_id: &str,
        positions_3d: Option<Vec<[i32; 3]>>,
    ) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").positions_3d_calls.push((session_id.to_string(), positions_3d));
        Ok(())
    }

    fn release_session(&self, session_id: &str) {
        self.session_step_counts.lock().expect("step counts mutex").remove(session_id);
        self.trace.lock().expect("trace mutex").released_sessions.push(session_id.to_string());
    }

    fn abort_prefill(&self, session_id: &str) {
        self.trace.lock().expect("trace mutex").aborted_prefills.push(session_id.to_string());
    }

    fn base_frac_q16(&self) -> u32 {
        self.base_frac_q16
    }

    fn chat_config(&self) -> ChatConfig {
        self.chat_config.clone()
    }

    fn chat_renderer(&self) -> Option<Arc<ChatRenderer>> {
        self.chat_renderer.clone()
    }

    fn edge_tokenizer(&self) -> Option<Arc<EdgeTokenizer>> {
        self.edge_tokenizer.clone()
    }

    fn set_offload_policy(&self, frac_q16: u32, promote_min_k: u32) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").offload_policies.push((frac_q16, promote_min_k));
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

    fn resize_vmm_state(
        &self,
        state_name: &str,
        target_bytes: u64,
        shrink_tail_first: bool,
    ) -> Result<u64, ServeError> {
        self.trace.lock().expect("trace mutex").vmm_resizes.push((
            state_name.to_string(),
            target_bytes,
            shrink_tail_first,
        ));
        Ok(target_bytes)
    }

    fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").scalar_syncs.push((state_name.to_string(), active_bytes));
        Ok(())
    }

    fn schedule_dram_write_through(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").write_throughs.push((session_id.to_string(), kv_bytes, gdn_bytes));
        Ok(())
    }

    fn demote_session_to_dram(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        already_written_through: bool,
    ) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").demotes.push((
            session_id.to_string(),
            kv_bytes,
            gdn_bytes,
            already_written_through,
        ));
        Ok(())
    }

    fn demote_session_to_dram_with_binding(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        already_written_through: bool,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").demote_bindings.push((session_id.to_string(), binding.cloned()));
        self.demote_session_to_dram(session_id, kv_bytes, gdn_bytes, already_written_through)
    }

    fn promote_session_to_vram(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").promotes.push((session_id.to_string(), kv_bytes, gdn_bytes));
        Ok(())
    }

    fn promote_session_to_vram_with_binding(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").promote_bindings.push((session_id.to_string(), binding.cloned()));
        self.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
    }

    fn spill_session_to_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError> {
        self.trace.lock().expect("trace mutex").nvme_spills.push((
            session_id.to_string(),
            path.display().to_string(),
            total_bytes,
        ));
        Ok(total_bytes)
    }

    fn spill_session_to_nvme_with_binding(
        &self,
        session_id: &str,
        path: &Path,
        total_bytes: u64,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<u64, ServeError> {
        self.trace.lock().expect("trace mutex").spill_bindings.push((session_id.to_string(), binding.cloned()));
        self.spill_session_to_nvme(session_id, path, total_bytes)
    }

    fn restore_session_from_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError> {
        self.trace.lock().expect("trace mutex").nvme_restores.push((
            session_id.to_string(),
            path.display().to_string(),
            total_bytes,
        ));
        Ok(total_bytes)
    }

    fn restore_session_from_nvme_with_binding(
        &self,
        session_id: &str,
        path: &Path,
        total_bytes: u64,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<u64, ServeError> {
        self.trace.lock().expect("trace mutex").restore_bindings.push((session_id.to_string(), binding.cloned()));
        self.restore_session_from_nvme(session_id, path, total_bytes)
    }

    fn bind_session_physical(
        &self,
        session_id: &str,
        binding: &SessionPhysicalBinding,
        cow_copies: &[(u32, u32)],
    ) -> Result<(), ServeError> {
        self.trace.lock().expect("trace mutex").physical_bindings.push((
            session_id.to_string(),
            binding.clone(),
            cow_copies.to_vec(),
        ));
        Ok(())
    }

    fn apply_kv_compaction(&self, moves: &[(u32, u32)]) -> Result<(), ServeError> {
        if !moves.is_empty() {
            self.trace.lock().expect("trace mutex").kv_compactions.push(moves.to_vec());
        }
        Ok(())
    }

    fn apply_slot_compaction(&self, moves: &[(String, u32, u32)]) -> Result<(), ServeError> {
        if !moves.is_empty() {
            self.trace.lock().expect("trace mutex").slot_compactions.push(moves.to_vec());
        }
        Ok(())
    }

    fn prefill_chunk(
        &self,
        session_id: &str,
        _expected_prefix: &[u32],
        tokens: &[u32],
        token_offset: usize,
        is_final_chunk: bool,
        sampling: SamplingRequest,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        if token_offset == 0 || is_final_chunk {
            self.session_step_counts.lock().expect("step counts mutex").insert(session_id.to_string(), 0);
        }
        if tokens.contains(&SIM_TOOL_CALL_MARKER_TOKEN) {
            self.session_modes.lock().expect("modes mutex").insert(session_id.to_string(), FinishReason::ToolCalls);
        }
        if !self.prefill_chunk_delay.is_zero() {
            std::thread::sleep(self.prefill_chunk_delay);
        }
        let elapsed_us = self.t0.elapsed().as_micros() as u64;
        let mut trace = self.trace.lock().expect("trace mutex");
        trace.timeline.push(("prefill".to_string(), session_id.to_string(), tokens.len(), elapsed_us));
        trace.sampling_calls.push(("prefill".to_string(), session_id.to_string(), sampling));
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
            let out = self.decode_step(&item.session_id, step_idx, item.max_tokens, item.sampling)?;
            results.push(BatchDecodeResult {
                session_id: item.session_id.clone(),
                outputs: vec![out],
                exec_meta: DecodeExecutionMeta::default(),
            });
        }
        Ok(results)
    }

    fn decode_step(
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
