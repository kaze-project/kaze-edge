//! Production [`kaze_edge_serve::ServeBackend`] implementation (`EngineServeBackend`),
//! 100% driven by [`kaze_edge_manifest::Protocol`], HuggingFace [`EdgeTokenizer`],
//! [`ChatRenderer`], and `manifest.chat` (zero hardcoded model names, token IDs, or
//! VMM floor bypasses).
//!
//! Locking discipline:
//! - `catalog: RwLock<SnapshotCatalog>` guards pure-CPU cold DRAM snapshots, NVMe spill metadata,
//!   prefix hints, active slot cursors, checkpoints, and the warm `PageAlignedBytes` slab recycler.
//! - `gpu: Mutex<GpuExecState>` guards the live CUDA `Engine`, `StepFillPlan`, and scratch buffers.
//! - Strict lock hierarchy: **`gpu` -> `catalog`** only (NEVER acquire `gpu` while holding
//!   `catalog`, and NEVER hold `catalog` across `engine.run_program`, CUDA D2H/H2D copies, or
//!   NVMe `O_DIRECT` I/O). Consequently `AsyncIoWorker` NVMe spills/restores and prefix-reuse
//!   queries never stall active decode.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use kaze_edge_exec::Engine;
use kaze_edge_manifest::{
    BufferKind, CalibRole, ChatConfig, Fill, LogitsLayout, Manifest, Protocol, ReasoningParser, StateInfo, ToolParser,
};
use kaze_edge_mem::{PageAlignedBytes, RamBudgetLedger};
use kaze_edge_pool::{FinishReason, PrefixKey, SessionPhysicalBinding};
use kaze_edge_serve::{
    BackendCapabilities, BackendDescriptor, BatchDecodeItem, BatchDecodeResult, ChatRenderer, DecodeExecutionMeta,
    DecodeStepOutput, EdgeTokenizer, MediaAttachment, ParserDelimiters, PhysicalLayoutOp, PrefillChunkRequest,
    PrefixReuseInfo, SamplingRequest, ServeBackend, ServeError, SessionControlOp, SessionTransferOp, StepTraceSample,
    StreamDecoder, TokenLogprob, VisionEncodeOutput, VmmBackendOp,
};

use crate::engine_load::{
    calib_name_for_role, find_decode_program, find_device_output_tokens_buffer,
    find_device_output_tokens_buffer_for_batch, find_logits_buffer, find_prefill_program, max_total_tokens,
    program_supports_device_sampling, program_writes_buffer, read_device_output_tokens_batch, read_int_buffer,
    read_logits_last_row_into, read_logits_rows_into,
};
use crate::fill_staging::{
    build_step_vars_for_program, build_step_vars_for_program_with_media, build_vision_vars,
    ensure_paged_backings_pinned_if_overflow, HistoryTail, RaggedBatchFills, StepFillPlan,
};
use crate::sampler::{
    sample_logits_with_scratch, splitmix64_mix, Rng, SamplerScratch, SamplingContext, SamplingParams,
};
use crate::snapshot_io::*;
use crate::spec_decode::{SpecBatchRoundEntry, SpecDecodeStep, SpecRoundRagged};

/// Configuration bundle for [`EngineServeBackend::new`].
pub struct ServeBackendConfig {
    pub derive_already_completed: bool,
    pub already_initialized: bool,
    /// Unified host DRAM cache budget (bytes). When `supports_device_state_demote == true`,
    /// `kaze-edge-pool::SessionPoolManager` is the single source of truth for cold DRAM session
    /// budgeting; `SnapshotCatalog` uses this ceiling only for auxiliary checkpoints/recycled slabs.
    pub dram_budget_bytes: u64,
    pub ram_budget: Option<Arc<RamBudgetLedger>>,
    pub tool_parser_override: Option<ToolParser>,
    pub reasoning_parser_override: Option<ReasoningParser>,
    pub tokenizer: Option<Arc<EdgeTokenizer>>,
    pub chat_renderer: Option<Arc<ChatRenderer>>,
    /// Enables zero-allocation per-step trace sample capture for `kaze-edge serve --trace`.
    pub trace_enabled: bool,
    /// Enables hardware 4-engine span timing (`--trace-spans`) on DMA/CPU/NVMe workers.
    pub trace_spans: bool,
}

struct GpuExecState {
    engine: Engine,
    fill_plan: StepFillPlan,
    sampler_scratch: SamplerScratch,
    logits_row_buf: Vec<u8>,
    batch_logits_rows: Vec<Vec<u8>>,
    positions_scratch: Vec<i32>,
    chunk_i64_scratch: Vec<i64>,
    ngram_tail_scratch: Vec<i64>,
    batch_ngram_tails: Vec<Vec<i64>>,
}

enum PrefillRunOutcome {
    Completed { last_chunk_len: usize },
    Cancelled { completed_tokens: usize },
}

enum SlotResolution {
    ExactAdopt,
    PureKvTruncate(usize),
    CowShareFromSlot { donor_slot_id: u32, exact_match: bool },
    RewindCheckpoint,
    FillGap { prev_resident: usize },
    Rebuild,
}

#[derive(Clone, Copy)]
struct SpecStepQuery {
    pos: usize,
    remaining_max_tokens: usize,
    requested_draft_tokens: usize,
    sampling: SamplingParams,
    slot_id: u32,
    available_kv_tokens: Option<usize>,
}

impl SpecStepQuery {
    #[cfg(test)]
    fn single(
        pos: usize,
        remaining_max_tokens: usize,
        requested_draft_tokens: usize,
        sampling: SamplingParams,
    ) -> Self {
        Self { pos, remaining_max_tokens, requested_draft_tokens, sampling, slot_id: 1, available_kv_tokens: None }
    }
}

struct PrefillRangeCtx<'a> {
    session_id: &'a str,
    prefix_before: &'a [i64],
    prior_media_tokens: usize,
    start_offset: usize,
    tokens: &'a [i64],
    sampling: SamplingParams,
    cancel: Option<&'a AtomicBool>,
}

struct FinishPrefillCtx<'a> {
    session_id: &'a str,
    slot_id: u32,
    expected_prefix: &'a [u32],
    tokens: &'a [u32],
    token_offset: usize,
    is_final_chunk: bool,
    sampling_params: SamplingParams,
    prefill_dev_out: Option<String>,
    cancel: &'a AtomicBool,
}

/// Precomputed per-program device sampling capabilities cached once at [`EngineServeBackend::new`]
/// so per-token decode steps avoid full-manifest graph walks on every generated token.
#[derive(Debug, Clone)]
struct ProgramSamplingCaps {
    output_tokens_buf: Option<String>,
    output_tokens_stride: usize,
    reads_temp_and_seed: bool,
    reads_top_k: bool,
    reads_top_p: bool,
    reads_min_p: bool,
    supports_multislot: bool,
}

impl ProgramSamplingCaps {
    fn probe(manifest: &Manifest, protocol: Option<&Protocol>, prog_name: &str, supports_multislot: bool) -> Self {
        let greedy = SamplingParams { temperature: 0.0, ..Default::default() };
        let output_tokens_buf =
            find_device_output_tokens_buffer(manifest, protocol, prog_name, greedy, true).ok().flatten();
        let output_tokens_stride = output_tokens_buf
            .as_deref()
            .map_or(1, |obuf| crate::engine_load::output_tokens_row_stride(manifest, protocol, obuf).max(1));
        let reads_temp_and_seed = program_supports_device_sampling(
            manifest,
            protocol,
            prog_name,
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() },
            true,
        )
        .unwrap_or(false);
        let reads_top_k = reads_temp_and_seed
            && program_supports_device_sampling(
                manifest,
                protocol,
                prog_name,
                SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, ..Default::default() },
                true,
            )
            .unwrap_or(false);
        let reads_top_p = reads_temp_and_seed
            && program_supports_device_sampling(
                manifest,
                protocol,
                prog_name,
                SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0, ..Default::default() },
                true,
            )
            .unwrap_or(false);
        let reads_min_p = reads_temp_and_seed
            && program_supports_device_sampling(
                manifest,
                protocol,
                prog_name,
                SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.1, ..Default::default() },
                true,
            )
            .unwrap_or(false);
        Self {
            output_tokens_buf,
            output_tokens_stride,
            reads_temp_and_seed,
            reads_top_k,
            reads_top_p,
            reads_min_p,
            supports_multislot,
        }
    }

    #[inline]
    fn fast_supports_device_sampling(&self, sampling: SamplingParams) -> bool {
        if sampling.requires_cpu_logits() {
            return false;
        }
        if sampling.is_greedy() {
            return true;
        }
        if !self.reads_temp_and_seed {
            return false;
        }
        if sampling.top_k > 1 && !self.reads_top_k {
            return false;
        }
        if sampling.top_p.is_finite() && sampling.top_p > 0.0 && sampling.top_p < 1.0 && !self.reads_top_p {
            return false;
        }
        if sampling.min_p.is_finite() && sampling.min_p > 0.0 && !self.reads_min_p {
            return false;
        }
        true
    }

    #[inline]
    fn check_device_sampling(
        &self,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        prog_name: &str,
        sampling: SamplingParams,
        has_logits_fallback: bool,
    ) -> Result<bool, String> {
        if self.fast_supports_device_sampling(sampling) {
            return Ok(true);
        }
        if has_logits_fallback {
            return Ok(false);
        }
        program_supports_device_sampling(manifest, protocol, prog_name, sampling, false)
    }

    #[inline]
    fn resolve_output_tokens_buf(
        &self,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        prog_name: &str,
        sampling: SamplingParams,
        has_logits_fallback: bool,
    ) -> Result<Option<String>, String> {
        let Some(ref obuf) = self.output_tokens_buf else {
            return Ok(None);
        };
        if self.check_device_sampling(manifest, protocol, prog_name, sampling, has_logits_fallback)? {
            Ok(Some(obuf.clone()))
        } else {
            Ok(None)
        }
    }
}

/// Minimum prompt length (tokens) before saving a synchronous `PerSeq` recurrent checkpoint or
/// splitting prefill at `<|im_end|>` / `<think>` boundaries.
const MIN_RECURRENT_CHECKPOINT_TOKENS: usize = 256;

/// Live GPU/CPU heterogeneous multi-slot serving backend for `kaze-edge serve`.
pub struct EngineServeBackend {
    manifest: Manifest,
    protocol: Protocol,
    model_name: String,
    total_routed_expert_bytes: Option<u64>,
    base_frac_q16: u32,
    chat_config: ChatConfig,
    /// Primary elastic (`vram_vmm`) state names for live `query_vmm_active_bytes()` resync.
    vmm_kv_state_name: Option<String>,
    vmm_gdn_state_name: Option<String>,
    vmm_expert_state_name: Option<String>,
    kv_states: Vec<String>,
    per_seq_states: Vec<String>,
    sequence_state_names: BTreeSet<String>,
    /// Declarative minimum physical byte floor per state (projected from `StateInfo` & live engine).
    state_min_active_bytes: BTreeMap<String, u64>,
    sequence_carry_buffers: Vec<String>,
    capabilities: BackendCapabilities,
    /// Tokenized trailing open-reasoning suffixes derived from `ParserDelimiters::from_config`.
    think_suffix_candidates: Vec<Vec<u32>>,
    /// Open-reasoning boundary prefixes for chunk-straddling splits.
    think_boundary_prefixes: Vec<Vec<u32>>,
    /// Declarative `StateInfo::anchor_tokens` sequences projected from `PerSeq` states.
    anchor_token_sequences: Vec<Vec<u32>>,
    /// Token IDs matching `ChatConfig::media_placeholder_token` (used to populate `Fill::MediaMask`).
    media_placeholder_token_ids: BTreeSet<i64>,
    max_prefill_chunk: usize,
    prefill_prog: Option<String>,
    prefill_emits_logits: bool,
    prefill_sampling_caps: Option<ProgramSamplingCaps>,
    decode_prog: Option<String>,
    decode_emits_logits: bool,
    decode_sampling_caps: Option<ProgramSamplingCaps>,
    /// All compatible speculative decode steps sorted ascending by `block_k > 1`.
    spec_decode_steps: Vec<SpecDecodeStep>,
    spec_sampling_caps: Vec<ProgramSamplingCaps>,
    logits_buf: Option<String>,
    eos_token_ids: Vec<u32>,
    tokenizer: Option<Arc<EdgeTokenizer>>,
    chat_renderer: Option<Arc<ChatRenderer>>,
    seed_base: u64,
    next_seed_seq: AtomicU64,
    /// Pure-CPU snapshot catalog, NVMe spill metadata, prefix hints, active slot cursors,
    /// checkpoints, and warm slab recycler — decoupled from `gpu` so `AsyncIoWorker` NVMe I/O
    /// and prefix queries never stall active decode.
    catalog: RwLock<SnapshotCatalog>,
    /// Live GPU engine, fill staging plan, and reusable scratch buffers.
    gpu: Mutex<GpuExecState>,
    /// Zero-cost trace toggle (`1 branch` when false).
    trace_enabled: bool,
    /// Bounded FIFO queue of prefill/vision [`StepTraceSample`]s when `trace_enabled == true`.
    pending_step_traces: Mutex<std::collections::VecDeque<StepTraceSample>>,
}

impl EngineServeBackend {
    /// Projects [`BackendCapabilities`] purely from [`Protocol`] (used both by
    /// [`EngineServeBackend::new`] and `cmd_serve` before budget sizing).
    pub fn capabilities_for_protocol(protocol: &Protocol) -> BackendCapabilities {
        let mut max_slots = protocol.num_seqs.as_ref().map_or(1, |v| v.max).max(1);
        for sname in &protocol.per_seq_states {
            if let Some(ms) = protocol.state_info(sname).and_then(|s| s.max_seqs_resolved) {
                max_slots = max_slots.min(ms.max(1));
            }
        }
        let max_resident_slots = usize::try_from(max_slots).unwrap_or(1).max(1);
        let supports_batched_decode =
            max_resident_slots > 1 && protocol.decode.as_ref().is_some_and(|d| d.max_seqs > 1);
        let supports_device_state_demote = !protocol.paged_states.is_empty() || !protocol.per_seq_states.is_empty();
        let supports_vision = protocol.encode_vision_program().is_some();
        BackendCapabilities {
            max_resident_slots,
            supports_batched_decode,
            supports_device_state_demote,
            supports_vision,
        }
    }

    /// Initializes the backend from a verified `Engine`, its projected `Protocol`, and
    /// [`ServeBackendConfig`].
    pub fn new(mut engine: Engine, protocol: Protocol, cfg: ServeBackendConfig) -> Result<Self, String> {
        let manifest = engine.manifest().clone();
        engine.set_record_step_timing(cfg.trace_enabled && cfg.trace_spans);

        if !cfg.already_initialized {
            engine
                .run_derive_programs(cfg.derive_already_completed)
                .map_err(|e| format!("serve derive init failed: {e}"))?;
            engine.run_init_programs().map_err(|e| format!("serve init program failed: {e}"))?;
        }

        let model_name = manifest.model.clone();
        let total_routed_expert_bytes =
            protocol.byte_pool_state_info().and_then(|s| s.max_bytes_resolved).filter(|&b| b > 0);

        let base_frac_q16 = calib_name_for_role(&manifest, Some(&protocol), CalibRole::OffloadFracQ16)
            .and_then(|cname| engine.resolved_calib.get(cname))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or_else(|| engine.offload_policy()[0]);

        let mut chat_config = manifest.chat.clone().unwrap_or_default();
        if let Some(tp) = cfg.tool_parser_override {
            chat_config.tool_parser = Some(tp);
        }
        if let Some(rp) = cfg.reasoning_parser_override {
            chat_config.reasoning_parser = Some(rp);
        }

        let vmm_kv_state_name = protocol
            .kv_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| protocol.paged_states.iter().find_map(|n| protocol.state_info(n).filter(|s| s.is_elastic())))
            .map(|s| s.name.clone());
        let vmm_gdn_state_name = protocol
            .per_seq_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| protocol.per_seq_states.iter().find_map(|n| protocol.state_info(n).filter(|s| s.is_elastic())))
            .map(|s| s.name.clone());
        let vmm_expert_state_name = protocol
            .byte_pool_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| {
                protocol.byte_pool_states.iter().find_map(|n| protocol.state_info(n).filter(|s| s.is_elastic()))
            })
            .map(|s| s.name.clone());

        let kv_states = protocol.paged_states.clone();
        let per_seq_states = protocol.per_seq_states.clone();
        let mut sequence_state_names = BTreeSet::new();
        for s in &kv_states {
            sequence_state_names.insert(s.clone());
        }
        for s in &per_seq_states {
            sequence_state_names.insert(s.clone());
        }

        let capabilities = Self::capabilities_for_protocol(&protocol);

        let delims = ParserDelimiters::from_config(&chat_config);
        let open_tag = delims.reasoning_open;
        let mut think_suffix_candidates = Vec::new();
        let mut think_boundary_prefixes = Vec::new();
        if matches!(chat_config.reasoning_parser, Some(ReasoningParser::ThinkTags | ReasoningParser::Auto)) {
            if let Some(ref tok) = cfg.tokenizer {
                let candidates = [
                    format!("\n{open_tag}\n\n"),
                    format!("\n{open_tag}\n"),
                    format!("{open_tag}\n\n"),
                    format!("{open_tag}\n"),
                    format!("\n{open_tag}"),
                    open_tag.clone(),
                ];
                for cand in &candidates {
                    encode_suffix_variants(tok, cand, &mut think_suffix_candidates);
                }
                for marker in [format!("\n{open_tag}"), open_tag] {
                    encode_suffix_variants(tok, &marker, &mut think_boundary_prefixes);
                }
            }
        }

        let mut anchor_token_sequences = Vec::new();
        if let Some(ref tok) = cfg.tokenizer {
            for sname in &per_seq_states {
                if let Some(info) = protocol.state_info(sname) {
                    for anchor_str in &info.anchor_tokens {
                        if !anchor_str.is_empty() {
                            encode_suffix_variants(tok, anchor_str, &mut anchor_token_sequences);
                        }
                    }
                }
            }
        }

        let mut media_placeholder_token_ids = BTreeSet::new();
        if let (Some(ph), Some(ref tok)) =
            (chat_config.media_placeholder_token.as_deref().filter(|s| !s.is_empty()), &cfg.tokenizer)
        {
            if let Some(id) = tok.inner().token_to_id(ph) {
                media_placeholder_token_ids.insert(i64::from(id));
            } else if let Ok(ids) = tok.encode(ph, false) {
                for id in ids {
                    media_placeholder_token_ids.insert(i64::from(id));
                }
            }
        }

        let has_device_sequence_states = sequence_state_names
            .iter()
            .any(|sname| engine.memory().state(sname).is_some_and(|st| st.base_dev_ptr != 0));

        let mut state_min_active_bytes = BTreeMap::new();
        for (sname, info) in &protocol.state_infos {
            let live_min = engine.state_min_bytes(sname).unwrap_or(info.min_bytes_resolved);
            let floor = info.min_bytes_resolved.max(live_min);
            if floor > 0 {
                state_min_active_bytes.insert(sname.clone(), floor);
            }
        }

        let sequence_carry_buffers: Vec<String> = manifest
            .buffers
            .iter()
            .filter(|(bname, bspec)| {
                bspec.kind == BufferKind::Carry && !protocol.preserved_carry_buffers.contains(*bname)
            })
            .map(|(bname, _)| bname.clone())
            .collect();

        let max_prefill_chunk = max_total_tokens(&manifest, Some(&protocol)).unwrap_or(2048);

        let prefill_prog = find_prefill_program(&manifest, Some(&protocol));
        let decode_prog = find_decode_program(&manifest, Some(&protocol));
        let spec_decode_steps = SpecDecodeStep::discover_all(&manifest, Some(&protocol));
        let logits_buf = find_logits_buffer(&manifest, Some(&protocol));
        let prefill_emits_logits = prefill_prog
            .as_deref()
            .zip(logits_buf.as_deref())
            .is_some_and(|(p, l)| program_writes_buffer(&manifest, p, l));
        let decode_emits_logits = decode_prog
            .as_deref()
            .zip(logits_buf.as_deref())
            .is_some_and(|(p, l)| program_writes_buffer(&manifest, p, l));
        let prefill_sampling_caps =
            prefill_prog.as_deref().map(|p| ProgramSamplingCaps::probe(&manifest, Some(&protocol), p, true));
        let decode_sampling_caps =
            decode_prog.as_deref().map(|p| ProgramSamplingCaps::probe(&manifest, Some(&protocol), p, true));
        let spec_sampling_caps: Vec<ProgramSamplingCaps> = spec_decode_steps
            .iter()
            .map(|step| {
                let multislot = step.supports_multislot(&manifest, Some(&protocol));
                ProgramSamplingCaps::probe(&manifest, Some(&protocol), &step.spec_prog, multislot)
            })
            .collect();

        let is_pure_kv = has_device_sequence_states && per_seq_states.is_empty() && sequence_carry_buffers.is_empty();

        let eos_token_ids = cfg.tokenizer.as_ref().map(|t| t.eos_token_ids().to_vec()).unwrap_or_default();
        let fill_plan = StepFillPlan::from_engine(&engine);

        let now_nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0x5A5A_5A5A, |d| d.as_nanos() as u64);
        let seed_base = splitmix64_mix(now_nanos ^ (u64::from(std::process::id()) << 32));

        let mut catalog =
            SnapshotCatalog::new(cfg.dram_budget_bytes, cfg.ram_budget, has_device_sequence_states, is_pure_kv)
                .with_pool_managed_dram(capabilities.supports_device_state_demote);
        for sname in &kv_states {
            if let Some(info) = protocol.state_info(sname) {
                if let (Some(pt), Some(pb)) = (
                    info.page_tokens.and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0),
                    info.page_bytes().and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0),
                ) {
                    catalog.kv_state_geometry.insert(sname.clone(), (pt, pb));
                }
            }
        }

        Ok(Self {
            manifest,
            protocol,
            model_name,
            total_routed_expert_bytes,
            base_frac_q16,
            chat_config,
            vmm_kv_state_name,
            vmm_gdn_state_name,
            vmm_expert_state_name,
            kv_states,
            per_seq_states,
            sequence_state_names,
            state_min_active_bytes,
            sequence_carry_buffers,
            capabilities,
            think_suffix_candidates,
            think_boundary_prefixes,
            anchor_token_sequences,
            media_placeholder_token_ids,
            max_prefill_chunk,
            prefill_prog,
            prefill_emits_logits,
            prefill_sampling_caps,
            decode_prog,
            decode_emits_logits,
            decode_sampling_caps,
            spec_decode_steps,
            spec_sampling_caps,
            logits_buf,
            eos_token_ids,
            tokenizer: cfg.tokenizer,
            chat_renderer: cfg.chat_renderer,
            seed_base,
            next_seed_seq: AtomicU64::new(1),
            catalog: RwLock::new(catalog),
            gpu: Mutex::new(GpuExecState {
                engine,
                fill_plan,
                sampler_scratch: SamplerScratch::new(),
                logits_row_buf: Vec::new(),
                batch_logits_rows: Vec::new(),
                positions_scratch: Vec::new(),
                chunk_i64_scratch: Vec::new(),
                ngram_tail_scratch: Vec::new(),
                batch_ngram_tails: Vec::new(),
            }),
            trace_enabled: cfg.trace_enabled,
            pending_step_traces: Mutex::new(std::collections::VecDeque::new()),
        })
    }

    fn push_pending_step_trace(&self, sample: StepTraceSample) {
        const MAX_PENDING_STEP_TRACES: usize = 256;
        if let Ok(mut q) = self.pending_step_traces.lock() {
            if q.len() >= MAX_PENDING_STEP_TRACES {
                let _ = q.pop_front();
            }
            q.push_back(sample);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_step_trace(
        &self,
        engine: &Engine,
        program: &str,
        rows_per_seq: u64,
        seqs: u64,
        kv_tokens: u64,
        vars: &BTreeMap<String, u64>,
        graph_used: bool,
        dur_ns: i64,
        accept_len: i32,
    ) -> StepTraceSample {
        use std::fmt::Write;
        struct StackFmt<const N: usize> {
            buf: [u8; N],
            len: usize,
        }
        impl<const N: usize> StackFmt<N> {
            fn new() -> Self {
                Self { buf: [0u8; N], len: 0 }
            }
            fn as_str(&self) -> &str {
                std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
            }
        }
        impl<const N: usize> Write for StackFmt<N> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let rem = N.saturating_sub(self.len);
                if rem == 0 {
                    return Ok(());
                }
                let mut take = s.len().min(rem);
                while take > 0 && !s.is_char_boundary(take) {
                    take -= 1;
                }
                self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
                self.len += take;
                Ok(())
            }
        }

        let mut s = StepTraceSample {
            kv: kv_tokens.min(i64::MAX as u64) as i64,
            graph: graph_used,
            start_mono_ns: 0,
            end_mono_ns: dur_ns.max(0),
            accept_len,
            ..StepTraceSample::default()
        };
        s.set_program(program);
        let mut shape_buf = StackFmt::<64>::new();
        let _ = write!(&mut shape_buf, "rows={rows_per_seq},seqs={seqs}");
        s.set_shape(shape_buf.as_str());
        let mut vars_buf = StackFmt::<128>::new();
        for (i, (k, v)) in vars.iter().enumerate() {
            if i > 0 {
                let _ = vars_buf.write_str(",");
            }
            let _ = write!(&mut vars_buf, "{k}={v}");
        }
        s.set_vars(vars_buf.as_str());

        let kv_bytes =
            self.vmm_kv_state_name.as_deref().and_then(|n| engine.memory().state(n)).map_or(0, |st| st.active_bytes);
        let expert_bytes = self
            .vmm_expert_state_name
            .as_deref()
            .and_then(|n| engine.memory().state(n))
            .map_or(0, |st| st.active_bytes);
        s.vmm_kv_mib = (kv_bytes as f64 / (1024.0 * 1024.0)) as f32;
        s.vmm_expert_mib = (expert_bytes as f64 / (1024.0 * 1024.0)) as f32;
        s.expert_cache_hit_permille = match self.total_routed_expert_bytes {
            Some(total) if total > 0 => ((expert_bytes.min(total) * 1000) / total) as i32,
            _ => 1000,
        };
        let tel = engine.last_telemetry();
        s.pcie_h2d_bytes = tel.pcie_bytes.min(i64::MAX as u64) as i64;
        s.nvme_read_bytes = tel.nvme_bytes.min(i64::MAX as u64) as i64;
        s.cpu_worker_ms = tel.cpu_worker_ms as f32;
        s.cpu_dispatches = tel.cpu_dispatches.min(u32::MAX as u64) as u32;
        s.dma_ms = tel.pcie_transfer_ms as f32;
        s.nvme_io_ms = tel.nvme_io_ms as f32;
        s.nvme_sectors = tel.nvme_unique_sectors.min(u32::MAX as u64) as u32;
        s
    }

    /// Configures a deterministic base seed for unseeded (`seed: None`) requests.
    pub fn with_base_seed(mut self, seed: u64) -> Self {
        self.seed_base = seed;
        self
    }

    /// Returns the projected backend capabilities (lock-free).
    pub fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    /// Resolves a per-request seed (`Some(s)` preserved verbatim; `None` mixed from monotonic
    /// `AtomicU64` + SplitMix64 so concurrent/repeated unseeded turns sample distinctly).
    fn resolve_request_seed(&self, requested: Option<i64>) -> u64 {
        resolve_seed_with_counter(self.seed_base, &self.next_seed_seq, requested)
    }

    /// Total active `vram_vmm` bytes currently mapped across all elastic states in the engine.
    pub fn total_vmm_active_bytes(&self) -> u64 {
        let Ok(gpu) = self.gpu.lock() else {
            return 0;
        };
        gpu.engine.memory().vram_vmm_active_bytes()
    }

    fn lock_gpu(&self) -> Result<MutexGuard<'_, GpuExecState>, ServeError> {
        self.gpu.lock().map_err(|_| ServeError::Backend("serve backend GPU mutex poisoned".into()))
    }

    fn read_catalog(&self) -> Result<RwLockReadGuard<'_, SnapshotCatalog>, ServeError> {
        self.catalog.read().map_err(|_| ServeError::Backend("serve backend catalog RwLock poisoned".into()))
    }

    fn write_catalog(&self) -> Result<RwLockWriteGuard<'_, SnapshotCatalog>, ServeError> {
        self.catalog.write().map_err(|_| ServeError::Backend("serve backend catalog RwLock poisoned".into()))
    }

    fn carry_buffers_total_bytes(&self, engine: &Engine) -> u64 {
        let mut needed_bytes = 0u64;
        for bname in &self.sequence_carry_buffers {
            if let Some(addr) = engine.memory().buffer(bname) {
                needed_bytes = needed_bytes.saturating_add(addr.bytes);
            }
        }
        needed_bytes
    }

    fn read_carry_buffers(&self, engine: &Engine) -> Result<BTreeMap<String, Arc<PageAlignedBytes>>, ServeError> {
        let mut carry_buffers = BTreeMap::new();
        for bname in &self.sequence_carry_buffers {
            if let Some(addr) = engine.memory().buffer(bname) {
                let len = usize::try_from(addr.bytes).map_err(|_| {
                    ServeError::Backend(format!("carry buffer `{bname}` size {} exceeds usize", addr.bytes))
                })?;
                let mut host_buf = alloc_prefaulted_buf(len);
                engine.memory().copy_d2h(bname, &mut host_buf).map_err(|e| ServeError::Backend(e.to_string()))?;
                carry_buffers.insert(bname.clone(), Arc::new(host_buf));
            }
        }
        Ok(carry_buffers)
    }

    /// Zeroes ONLY `slot_id` inside every `PerSeq` persistent state without touching sibling slots.
    fn reset_per_seq_slot(&self, engine: &mut Engine, slot_id: u32) -> Result<(), ServeError> {
        if slot_id == 0 {
            return Ok(());
        }
        for sname in &self.per_seq_states {
            let Some(bps) = self.protocol.state_info(sname).and_then(|s| s.bytes_per_seq).filter(|&b| b > 0) else {
                continue;
            };
            let Some(sr) = engine.memory().state(sname) else {
                continue;
            };
            let end = u64::from(slot_id).saturating_add(1).saturating_mul(bps);
            if sr.base_dev_ptr != 0 && end <= sr.active_bytes {
                engine.reset_state_slot(sname, slot_id as usize).map_err(|e| ServeError::Backend(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// Copies all `PerSeq` state slices from `src_slot` into `dst_slot`.
    fn copy_per_seq_slot_between(&self, engine: &mut Engine, src_slot: u32, dst_slot: u32) -> Result<(), ServeError> {
        if src_slot == dst_slot {
            return Ok(());
        }
        for sname in &self.per_seq_states {
            let info = self.protocol.state_info(sname);
            let Some(sr) = engine.memory().state(sname) else {
                continue;
            };
            if sr.base_dev_ptr == 0 || sr.active_bytes == 0 {
                continue;
            }
            let (src_off, src_len) = per_seq_slot_slice(info, sr.active_bytes, src_slot);
            let (dst_off, dst_len) = per_seq_slot_slice(info, sr.active_bytes, dst_slot);
            if src_len == 0 || src_len != dst_len {
                continue;
            }
            engine
                .copy_state_slices_d2d(sname, &[(src_off, dst_off, src_len)])
                .map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    /// Evicts any outgoing session occupying `slot_id` and resets sequence state (caller holds `gpu`).
    fn evict_slot_and_reset(&self, gpu: &mut GpuExecState, slot_id: u32) -> Result<(), ServeError> {
        let needed_bytes = self.carry_buffers_total_bytes(&gpu.engine);
        let engine = &gpu.engine;
        {
            let mut cat = self.write_catalog()?;
            let _ = cat.evict_slot(slot_id, needed_bytes, || self.read_carry_buffers(engine))?;
        }
        if self.capabilities.max_resident_slots <= 1 {
            gpu.engine.reset_sequence_state(true).map_err(|e| ServeError::Backend(e.to_string()))?;
            gpu.fill_plan.invalidate_cache();
        } else {
            self.reset_per_seq_slot(&mut gpu.engine, slot_id)?;
        }
        Ok(())
    }

    /// Resolves the physical page IDs owned by `session_id` for `kv_state_name`.
    fn resolve_session_kv_pages(
        &self,
        engine: &Engine,
        cat: &SnapshotCatalog,
        session_id: &str,
        state_name: &str,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Vec<u32> {
        let explicit = binding.filter(|b| !b.page_table.is_empty()).map(|b| b.page_table.as_slice()).or_else(|| {
            cat.active_slots.get(session_id).filter(|s| !s.page_table.is_empty()).map(|s| s.page_table.as_slice())
        });
        if let Some(pages) = explicit {
            return pages.to_vec();
        }
        let Some(info) = self.protocol.state_info(state_name) else {
            return Vec::new();
        };
        let Some(page_bytes) = info.page_bytes().filter(|&b| b > 0) else {
            return Vec::new();
        };
        let Some(sr) = engine
            .memory()
            .state(state_name)
            .filter(|r| (r.base_dev_ptr != 0 && r.active_bytes > 0) || r.backing_bytes > 0)
        else {
            return Vec::new();
        };
        let total_pages = (sr.active_bytes / page_bytes).saturating_add(sr.backing_bytes / page_bytes);
        let resident_toks = cat
            .active_slots
            .get(session_id)
            .filter(|s| s.resident || cat.slot_owners.get(&s.slot_id).map(String::as_str) == Some(session_id))
            .map(|s| if s.resident_tokens > 0 { s.resident_tokens } else { cat.slot_valid_tokens(s.slot_id) })
            .unwrap_or(0) as u64;
        if resident_toks == 0 {
            return Vec::new();
        }
        let page_tokens = info.page_tokens.unwrap_or(1).max(1);
        let needed_pages = resident_toks.div_ceil(page_tokens).min(total_pages);
        (0..needed_pages as u32).collect()
    }

    /// Serializes ONLY `session_id`'s `PagedTokens` pages + ONLY its `PerSeq` slot into a fresh
    /// [`DramSessionSnapshot`] (caller holds `gpu`; `catalog` is NOT held during D2H copies).
    fn capture_session_snapshot_data(
        &self,
        gpu: &GpuExecState,
        session_id: &str,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<Option<DramSessionSnapshot>, ServeError> {
        let (plan, kv_jobs, per_seq_jobs) = {
            let mut cat = self.write_catalog()?;
            let slot_id = binding
                .and_then(|b| b.slot_id)
                .or_else(|| cat.active_slots.get(session_id).map(|s| s.slot_id))
                .unwrap_or(1)
                .max(1);

            let Some(plan) = cat.plan_snapshot_capture(session_id, slot_id) else {
                return Ok(None);
            };
            if !self.capabilities.supports_device_state_demote {
                if cat.has_device_sequence_states {
                    return Ok(None);
                }
                (plan, Vec::new(), Vec::new())
            } else {
                let tip_len = plan.token_history.len();
                let mut kv_jobs: Vec<(String, Vec<u32>, usize, PageAlignedBytes)> = Vec::new();
                for sname in &self.kv_states {
                    let info = self.protocol.state_info(sname);
                    let Some(page_bytes) = info.and_then(StateInfo::page_bytes).filter(|&b| b > 0) else {
                        continue;
                    };
                    let Some(sr) = gpu.engine.memory().state(sname) else {
                        continue;
                    };
                    if (sr.base_dev_ptr == 0 || sr.active_bytes == 0) && sr.backing_bytes == 0 {
                        continue;
                    }
                    let mut pages = self.resolve_session_kv_pages(&gpu.engine, &cat, session_id, sname, binding);
                    // Even a normal tip may end before the last sampled token or before
                    // reserved decode headroom. Only persist pages covering this state's tip.
                    let page_tokens = info.and_then(|s| s.page_tokens).unwrap_or(0) as usize;
                    pages.truncate(snapshot_kv_page_count(tip_len, page_tokens, pages.len()));
                    if pages.is_empty() {
                        continue;
                    }
                    let total_bytes = (pages.len() as u64)
                        .checked_mul(page_bytes)
                        .and_then(|b| usize::try_from(b).ok())
                        .ok_or_else(|| ServeError::Backend(format!("state `{sname}` snapshot size overflow")))?;
                    let buf = cat.take_or_alloc_buf(total_bytes);
                    kv_jobs.push((sname.clone(), pages, page_tokens, buf));
                }

                let mut per_seq_jobs: Vec<(String, u64, PageAlignedBytes)> = Vec::new();
                if plan.promoted_tip.is_none() {
                    for sname in &self.per_seq_states {
                        let info = self.protocol.state_info(sname);
                        let Some(sr) = gpu.engine.memory().state(sname) else {
                            continue;
                        };
                        if sr.base_dev_ptr == 0 || sr.active_bytes == 0 {
                            continue;
                        }
                        let (off, len_u64) = per_seq_slot_slice(info, sr.active_bytes, slot_id);
                        if len_u64 == 0 {
                            continue;
                        }
                        let len = usize::try_from(len_u64).map_err(|_| {
                            ServeError::Backend(format!("state `{sname}` slot size {len_u64} exceeds usize"))
                        })?;
                        let buf = cat.take_or_alloc_buf(len);
                        per_seq_jobs.push((sname.clone(), off, buf));
                    }
                }
                (plan, kv_jobs, per_seq_jobs)
            }
        };

        let SnapshotCapturePlan { token_history, prompt_len, positions_3d, mrope_pos_delta, checkpoints, promoted_tip } =
            plan;

        if !self.capabilities.supports_device_state_demote {
            let carry_buffers = match promoted_tip {
                Some((_, carry)) => carry,
                None => self.read_carry_buffers(&gpu.engine)?,
            };
            let mut snap = DramSessionSnapshot {
                kv_pages: BTreeMap::new(),
                kv_page_count: 0,
                kv_page_tokens: 0,
                per_seq_slots: BTreeMap::new(),
                carry_buffers,
                checkpoints,
                token_history,
                prompt_len,
                positions_3d,
                mrope_pos_delta,
                covers_full_sequence_state: true,
                bytes: 0,
                last_used_seq: 0,
                _budget_guard: None,
            };
            snap.bytes = snap.payload_bytes();
            return Ok(Some(snap));
        }

        let mut kv_pages = BTreeMap::new();
        let mut kv_page_count = 0usize;
        let mut kv_page_tokens = 0usize;
        for (sname, pages, page_tokens, mut buf) in kv_jobs {
            gpu.engine
                .copy_state_pages_d2h(&sname, &pages, &mut buf)
                .map_err(|e| ServeError::Backend(e.to_string()))?;
            if kv_page_count == 0 {
                // Keep the fallback count and token geometry from the same state.
                kv_page_count = pages.len();
                kv_page_tokens = page_tokens;
            }
            kv_pages.insert(sname, Arc::new(buf));
        }

        let (per_seq_slots, carry_buffers) = if let Some((ps, carry)) = promoted_tip {
            (ps, carry)
        } else {
            let mut per_seq_slots = BTreeMap::new();
            for (sname, off, mut buf) in per_seq_jobs {
                gpu.engine
                    .memory()
                    .copy_state_slice_d2h(&sname, off, &mut buf)
                    .map_err(|e| ServeError::Backend(e.to_string()))?;
                per_seq_slots.insert(sname, Arc::new(buf));
            }
            let carry_buffers = if self.capabilities.max_resident_slots <= 1 && !self.sequence_carry_buffers.is_empty()
            {
                self.read_carry_buffers(&gpu.engine)?
            } else {
                BTreeMap::new()
            };
            (per_seq_slots, carry_buffers)
        };

        let mut snap = DramSessionSnapshot {
            kv_pages,
            kv_page_count,
            kv_page_tokens,
            per_seq_slots,
            carry_buffers,
            checkpoints,
            token_history,
            prompt_len,
            positions_3d,
            mrope_pos_delta,
            covers_full_sequence_state: true,
            bytes: 0,
            last_used_seq: 0,
            _budget_guard: None,
        };
        snap.bytes = snap.payload_bytes();
        Ok(Some(snap))
    }

    /// Snapshots ONLY `slot_id`'s mutable `PerSeq` recurrent states plus non-preserved `Carry`
    /// buffers into budgeted Host RAM (caller holds `gpu`; `catalog` NOT held during D2H).
    fn save_recurrent_checkpoint(
        &self,
        gpu: &GpuExecState,
        slot_id: u32,
        token_history: Vec<i64>,
        is_anchor: bool,
    ) -> Result<bool, ServeError> {
        if token_history.is_empty() || (self.per_seq_states.is_empty() && self.sequence_carry_buffers.is_empty()) {
            return Ok(false);
        }
        let mut total_bytes =
            if self.capabilities.max_resident_slots <= 1 { self.carry_buffers_total_bytes(&gpu.engine) } else { 0 };
        let mut slices: Vec<(String, u64, u64)> = Vec::with_capacity(self.per_seq_states.len());
        for sname in &self.per_seq_states {
            if let Some(sr) = gpu.engine.memory().state(sname) {
                if sr.base_dev_ptr != 0 && sr.active_bytes > 0 {
                    let (off, len) = per_seq_slot_slice(self.protocol.state_info(sname), sr.active_bytes, slot_id);
                    if len > 0 {
                        total_bytes = total_bytes.saturating_add(len);
                        slices.push((sname.clone(), off, len));
                    }
                }
            }
        }
        if total_bytes == 0 {
            return Ok(false);
        }

        let slice_bufs: Vec<(String, u64, PageAlignedBytes)> = {
            let mut cat = self.write_catalog()?;
            if cat.dram_budget_bytes > 0 && total_bytes > cat.dram_budget_bytes {
                return Ok(false);
            }
            if let Some(ref ledger) = cat.ram_budget {
                if !ledger.is_unrestricted() && total_bytes > ledger.limit_bytes() {
                    return Ok(false);
                }
            }
            let kv_gen = cat.slot_generation(slot_id);
            if let Some(pos) = cat.checkpoints.iter().position(|cp| {
                cp.slot_id == slot_id && cp.kv_generation == kv_gen && cp.token_history.len() == token_history.len()
            }) {
                let old = cat.checkpoints.remove(pos);
                cat.checkpoint_bytes = cat.checkpoint_bytes.saturating_sub(old.bytes);
                cat.recycle_checkpoint(old);
            }
            let mut bufs = Vec::with_capacity(slices.len());
            for (sname, off, len_u64) in slices {
                let len = usize::try_from(len_u64).map_err(|_| {
                    ServeError::Backend(format!("state `{sname}` slot {slot_id} size {len_u64} exceeds usize"))
                })?;
                bufs.push((sname, off, cat.take_or_alloc_buf(len)));
            }
            bufs
        };

        let mut per_seq_map = BTreeMap::new();
        for (sname, off, mut host_buf) in slice_bufs {
            gpu.engine
                .memory()
                .copy_state_slice_d2h(&sname, off, &mut host_buf)
                .map_err(|e| ServeError::Backend(e.to_string()))?;
            per_seq_map.insert(sname, Arc::new(host_buf));
        }
        let carry_buffers = if self.capabilities.max_resident_slots <= 1 {
            self.read_carry_buffers(&gpu.engine)?
        } else {
            BTreeMap::new()
        };

        let mut cat = self.write_catalog()?;
        Ok(cat.store_checkpoint(slot_id, token_history, per_seq_map, carry_buffers, total_bytes, is_anchor))
    }

    /// Uploads a [`SnapshotRestoreData`] into `session_id`'s assigned `(slot_id, page_table)` on GPU
    /// (caller holds `gpu`; `catalog` is NOT held across H2D copies). When `remove_own_snapshot_on_success`
    /// is `true` and `restored.matched_own_snapshot` is `true`, removes the DRAM snapshot ONLY AFTER
    /// every H2D copy succeeds so transient H2D errors never destroy cold DRAM state.
    fn upload_snapshot_to_vram(
        &self,
        gpu: &mut GpuExecState,
        session_id: &str,
        restored: SnapshotRestoreData,
        binding: Option<&SessionPhysicalBinding>,
        remove_own_snapshot_on_success: bool,
    ) -> Result<(), ServeError> {
        let (target_slot, target_page_table) = {
            let cat = self.read_catalog()?;
            let target_slot = binding
                .and_then(|b| b.slot_id)
                .or_else(|| cat.active_slots.get(session_id).map(|s| s.slot_id))
                .unwrap_or(1)
                .max(1);
            let target_page_table = binding
                .filter(|b| !b.page_table.is_empty())
                .map(|b| b.page_table.clone())
                .or_else(|| {
                    cat.active_slots.get(session_id).filter(|s| !s.page_table.is_empty()).map(|s| s.page_table.clone())
                })
                .unwrap_or_default();
            (target_slot, target_page_table)
        };

        for (sname, data, keep_bytes) in &restored.kv_pages {
            let state_pages = restored.kv_state_page_counts.get(sname).copied().unwrap_or(restored.kv_page_count);
            let slice = &data[..(*keep_bytes).min(data.len())];
            if slice.is_empty() || state_pages == 0 {
                continue;
            }
            let page_ids: Vec<u32> = if !target_page_table.is_empty() {
                if target_page_table.len() < state_pages {
                    return Err(ServeError::Backend(format!(
                        "promote session `{session_id}` state `{sname}`: target page_table ({}) < snapshot pages ({state_pages})",
                        target_page_table.len(),
                    )));
                }
                target_page_table[..state_pages].to_vec()
            } else {
                (0..state_pages as u32).collect()
            };
            gpu.engine.copy_state_pages_h2d(sname, &page_ids, slice).map_err(|e| ServeError::Backend(e.to_string()))?;
        }

        for (sname, data) in &restored.per_seq_slots {
            if data.is_empty() {
                continue;
            }
            let info = self.protocol.state_info(sname);
            let Some(sr) = gpu.engine.memory().state(sname) else {
                continue;
            };
            let (off, expected_len) = per_seq_slot_slice(info, sr.active_bytes, target_slot);
            if expected_len != data.len() as u64 {
                return Err(ServeError::Backend(format!(
                    "promote session `{session_id}` state `{sname}` slot {target_slot}: snapshot {} B != expected {} B",
                    data.len(),
                    expected_len
                )));
            }
            gpu.engine
                .memory_mut()
                .copy_state_slice_h2d(sname, off, data)
                .map_err(|e| ServeError::Backend(e.to_string()))?;
        }

        for (bname, data) in &restored.carry_buffers {
            gpu.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
        }

        let mut cat = self.write_catalog()?;
        let removed_snap = if remove_own_snapshot_on_success && restored.matched_own_snapshot {
            cat.remove_snapshot(session_id)
        } else {
            None
        };
        cat.bump_slot_generation(target_slot);
        cat.mark_restored(
            session_id,
            MarkRestoredParams {
                slot_id: target_slot,
                page_table: target_page_table,
                restored_tokens: restored.token_history,
                prompt_len: restored.prompt_len,
                positions_3d: restored.positions_3d,
                mrope_pos_delta: restored.mrope_pos_delta,
            },
        );
        for cp in restored.surviving_checkpoints {
            let cp_bytes = cp.payload_bytes();
            let _ = cat.store_checkpoint(
                target_slot,
                cp.token_history,
                cp.per_seq_states,
                cp.carry_buffers,
                cp_bytes,
                cp.is_anchor,
            );
        }
        for (_, buf) in restored.per_seq_slots {
            cat.recycle_arc_buf(buf);
        }
        for (_, buf, _) in restored.kv_pages {
            cat.recycle_arc_buf(buf);
        }
        for (_, buf) in restored.carry_buffers {
            cat.recycle_arc_buf(buf);
        }
        if let Some(old_snap) = removed_snap {
            cat.recycle_snapshot(old_snap);
        }
        Ok(())
    }

    fn try_restore_snapshot_u32(
        &self,
        gpu: &mut GpuExecState,
        session_id: &str,
        expected_prefix: Option<&[u32]>,
        binding: Option<&SessionPhysicalBinding>,
        remove_on_hit: bool,
    ) -> Result<bool, ServeError> {
        let restored = {
            let mut cat = self.write_catalog()?;
            // Always defer DRAM removal until `upload_snapshot_to_vram` H2D succeeds.
            cat.prepare_restore_snapshot_u32(session_id, expected_prefix, false)
        };
        let Some(restored) = restored else {
            return Ok(false);
        };
        self.upload_snapshot_to_vram(gpu, session_id, restored, binding, remove_on_hit)?;
        Ok(true)
    }

    fn restore_or_rebuild_prefix_u32(
        &self,
        gpu: &mut GpuExecState,
        session_id: &str,
        slot_id: u32,
        expected_prefix: &[u32],
        sampling_params: SamplingParams,
        cancel: &AtomicBool,
    ) -> Result<bool, ServeError> {
        let token_offset = expected_prefix.len();
        self.evict_slot_and_reset(gpu, slot_id)?;
        if cancel.load(Ordering::Relaxed) {
            gpu.engine.request_cancel();
            return Ok(true);
        }
        let restored = self.try_restore_snapshot_u32(gpu, session_id, Some(expected_prefix), None, false)?;
        if !restored {
            if self.prefill_prog.is_some() {
                let prefix_i64: Vec<i64> = expected_prefix.iter().map(|&t| i64::from(t)).collect();
                match self.run_prefill_range(
                    gpu,
                    PrefillRangeCtx {
                        session_id,
                        prefix_before: &[],
                        prior_media_tokens: 0,
                        start_offset: 0,
                        tokens: &prefix_i64,
                        sampling: sampling_params,
                        cancel: Some(cancel),
                    },
                )? {
                    PrefillRunOutcome::Cancelled { completed_tokens } => {
                        let mut cat = self.write_catalog()?;
                        if completed_tokens > 0 {
                            cat.slot_owners.insert(slot_id, session_id.to_string());
                        }
                        cat.set_slot_valid_tokens(slot_id, completed_tokens);
                        if let Some(cur) = cat.active_slots.get_mut(session_id) {
                            cur.token_history.clear();
                            cur.token_history.extend_from_slice(&prefix_i64[..completed_tokens]);
                            cur.resident = completed_tokens > 0;
                            cur.resident_tokens = completed_tokens;
                            cur.in_prefill = false;
                        }
                        return Ok(true);
                    }
                    PrefillRunOutcome::Completed { .. } => {
                        let mut cat = self.write_catalog()?;
                        cat.slot_owners.insert(slot_id, session_id.to_string());
                        cat.set_slot_valid_tokens(slot_id, token_offset);
                        if let Some(cur) = cat.active_slots.get_mut(session_id) {
                            cur.token_history = prefix_i64;
                            cur.resident = true;
                            cur.resident_tokens = token_offset;
                        }
                    }
                }
            } else {
                let mut cat = self.write_catalog()?;
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.in_prefill = false;
                }
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` requested prefill at token_offset={token_offset} without resident or restorable sequence state"
                )));
            }
        }
        Ok(false)
    }

    fn requires_ragged_staging(&self, slot_id: u32, page_table: &[u32], has_pos3d: bool, has_media: bool) -> bool {
        slot_id != 1
            || !page_table.is_empty()
            || has_pos3d
            || has_media
            || self.capabilities.max_resident_slots > 1
            || self.protocol.fills.contains_key(&Fill::PageTable)
            || self.protocol.fills.contains_key(&Fill::LineTable)
            || self.protocol.fills.contains_key(&Fill::TokenToSeq)
            || !self.protocol.page_tables.is_empty()
            || !self.protocol.line_tables.is_empty()
    }

    /// Runs `ctx.tokens` through the manifest's prefill program starting at `ctx.start_offset`.
    /// `catalog` is read only once upfront for slot metadata and NEVER held during `engine.run_program`.
    fn run_prefill_range(
        &self,
        gpu: &mut GpuExecState,
        ctx: PrefillRangeCtx<'_>,
    ) -> Result<PrefillRunOutcome, ServeError> {
        let Some(ref prefill_prog) = self.prefill_prog else {
            return Ok(PrefillRunOutcome::Completed { last_chunk_len: ctx.tokens.len().max(1) });
        };
        let (slot_id, page_table, stored_pos3d, media_tokens, base_mrope_delta) = {
            let cat = self.read_catalog()?;
            cat.active_slots
                .get(ctx.session_id)
                .map(|c| {
                    (c.slot_id.max(1), c.page_table.clone(), c.positions_3d.clone(), c.media_tokens, c.mrope_pos_delta)
                })
                .unwrap_or_else(|| (1, Vec::new(), None, 0, 0))
        };
        let pos_delta = if ctx.start_offset > 0 { base_mrope_delta } else { 0 };

        let mut local_off = 0usize;
        let mut last_chunk_len = 1usize;
        let ngram_w = gpu.fill_plan.ngram_width();
        let mut carry_tail: Vec<i64> = Vec::new();
        let mut prior_media_tokens = ctx.prior_media_tokens;

        while local_off < ctx.tokens.len() {
            if ctx.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                gpu.engine.request_cancel();
                return Ok(PrefillRunOutcome::Cancelled { completed_tokens: local_off });
            }
            gpu.engine.reset_cancel();

            let end = (local_off + self.max_prefill_chunk).min(ctx.tokens.len());
            let slice = &ctx.tokens[local_off..end];
            let abs_start = ctx.start_offset + local_off;
            gpu.positions_scratch.clear();
            gpu.positions_scratch.reserve(slice.len());
            for i in 0..slice.len() {
                gpu.positions_scratch.push(((abs_start + i) as i32).saturating_add(pos_delta));
            }
            let seq_len = (abs_start + slice.len()) as i32;

            let hist_tail = if local_off == 0 {
                let take = ctx.prefix_before.len().min(ngram_w);
                HistoryTail {
                    base_pos: abs_start.saturating_sub(take),
                    prefix: &ctx.prefix_before[ctx.prefix_before.len().saturating_sub(take)..],
                    extra: slice,
                }
            } else {
                let take = ngram_w.min(abs_start);
                carry_tail.clear();
                let from_tokens = local_off.min(take);
                let from_prefix = take.saturating_sub(from_tokens).min(ctx.prefix_before.len());
                if from_prefix > 0 {
                    carry_tail.extend_from_slice(&ctx.prefix_before[ctx.prefix_before.len() - from_prefix..]);
                }
                if from_tokens > 0 {
                    carry_tail.extend_from_slice(&ctx.tokens[local_off - from_tokens..local_off]);
                }
                HistoryTail { base_pos: abs_start.saturating_sub(carry_tail.len()), prefix: &carry_tail, extra: slice }
            };

            let media_mask_opt: Option<Vec<u8>> = if !self.media_placeholder_token_ids.is_empty()
                && (media_tokens > 0 || gpu.fill_plan.has_fill(Fill::MediaMask))
            {
                let mask: Vec<u8> =
                    slice.iter().map(|t| u8::from(self.media_placeholder_token_ids.contains(t))).collect();
                if mask.iter().any(|&v| v != 0) {
                    Some(mask)
                } else {
                    None
                }
            } else {
                None
            };
            let chunk_pos3d: Option<Vec<[i32; 3]>> = stored_pos3d.as_ref().map(|p3| {
                build_chunk_positions_3d(
                    p3,
                    abs_start,
                    slice.len(),
                    media_mask_opt.as_deref(),
                    prior_media_tokens,
                    pos_delta,
                )
            });
            if let Some(ref c3) = chunk_pos3d {
                let chunk_max = c3.iter().flat_map(|v| v.iter().copied()).max().unwrap_or(0);
                if let Ok(mut cat) = self.write_catalog() {
                    if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                        if let Some(MropePositions::VisionSpan { ref mut max_applied_coord, .. }) = cur.positions_3d {
                            *max_applied_coord = (*max_applied_coord).max(chunk_max);
                        }
                    }
                }
            }
            if let Some(ref mm) = media_mask_opt {
                prior_media_tokens += mm.iter().filter(|&&v| v != 0).count();
            }

            let vars = if self.protocol.num_media.is_some() || self.protocol.media_tokens.is_some() {
                build_step_vars_for_program_with_media(
                    &self.manifest,
                    Some(&self.protocol),
                    Some(prefill_prog),
                    slice.len() as u64,
                    1,
                    seq_len as u64,
                    Some(u64::from(media_tokens > 0)),
                    Some(media_tokens as u64),
                )
            } else {
                build_step_vars_for_program(
                    &self.manifest,
                    Some(&self.protocol),
                    Some(prefill_prog),
                    slice.len() as u64,
                    1,
                    seq_len as u64,
                )
            };

            if self.requires_ragged_staging(slot_id, &page_table, chunk_pos3d.is_some(), media_mask_opt.is_some()) {
                let slots = [slot_id as i32];
                let seq_lens = [seq_len];
                let cu_seqlens = [0i32, slice.len() as i32];
                let pt_slices: [&[u32]; 1] = [&page_table];
                let histories = [hist_tail];
                let samplings = [ctx.sampling];
                let ragged = RaggedBatchFills {
                    tokens: slice,
                    positions: &gpu.positions_scratch,
                    positions_3d: chunk_pos3d.as_deref(),
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables: &pt_slices,
                    line_tables: &slots,
                    token_to_seq: &[],
                    histories: &histories,
                    samplings: &samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: media_mask_opt.as_deref(),
                };
                gpu.fill_plan.stage_ragged_batch_async(&mut gpu.engine, &ragged).map_err(ServeError::Backend)?;
            } else {
                gpu.fill_plan
                    .stage_async(
                        &mut gpu.engine,
                        slice,
                        &gpu.positions_scratch,
                        seq_len,
                        1,
                        slice.len(),
                        hist_tail,
                        ctx.sampling,
                    )
                    .map_err(ServeError::Backend)?;
            }

            let (trace_t0, graph_before) =
                if self.trace_enabled { (Some(Instant::now()), gpu.engine.stats().graph_launches) } else { (None, 0) };
            if let Err(e) = gpu.engine.run_program(prefill_prog, &vars) {
                if let Ok(mut cat) = self.write_catalog() {
                    cat.invalidate_slot(slot_id);
                }
                return Err(ServeError::Backend(e.to_string()));
            }
            if let Some(t0) = trace_t0 {
                let dur_ns = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                let graph_used = gpu.engine.stats().graph_launches > graph_before;
                let sample = self.capture_step_trace(
                    &gpu.engine,
                    prefill_prog,
                    slice.len() as u64,
                    1,
                    seq_len.max(0) as u64,
                    &vars,
                    graph_used,
                    dur_ns,
                    0,
                );
                self.push_pending_step_trace(sample);
            }

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(PrefillRunOutcome::Completed { last_chunk_len })
    }

    /// Runs `tokens` starting at `start_offset` by copying ONLY the tiny `<= ngram_w` tail
    /// into reusable scratch under a brief `catalog.read()` so `catalog` is 100% unlocked during
    /// `engine.run_program` and ZERO full-history clone ever occurs.
    fn run_prefill_range_for_session(
        &self,
        gpu: &mut GpuExecState,
        session_id: &str,
        start_offset: usize,
        tokens: &[i64],
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefillRunOutcome, ServeError> {
        let ngram_w = gpu.fill_plan.ngram_width();
        let mut prefix_tail = std::mem::take(&mut gpu.ngram_tail_scratch);
        prefix_tail.clear();
        let prior_media_tokens = {
            let cat = self.read_catalog()?;
            if let Some(cur) = cat.active_slots.get(session_id) {
                let take = cur.token_history.len().min(ngram_w);
                prefix_tail.extend_from_slice(&cur.token_history[cur.token_history.len() - take..]);
                if !self.media_placeholder_token_ids.is_empty() {
                    cur.token_history.iter().filter(|t| self.media_placeholder_token_ids.contains(t)).count()
                } else {
                    0
                }
            } else {
                0
            }
        };

        let res = self.run_prefill_range(
            gpu,
            PrefillRangeCtx {
                session_id,
                prefix_before: &prefix_tail,
                prior_media_tokens,
                start_offset,
                tokens,
                sampling,
                cancel,
            },
        );
        gpu.ngram_tail_scratch = prefix_tail;
        res
    }

    fn check_token_finish(
        &self,
        tok_u32: u32,
        emitted_idx: usize,
        max_tokens: usize,
        sampling: SamplingParams,
    ) -> Option<FinishReason> {
        check_token_finish_inner(&self.eos_token_ids, tok_u32, emitted_idx, max_tokens, sampling)
    }

    fn decode_token_text(
        &self,
        cat: &mut SnapshotCatalog,
        session_id: &str,
        tok_u32: u32,
        finish_reason: Option<FinishReason>,
    ) -> Result<String, ServeError> {
        if finish_reason == Some(FinishReason::Stop) {
            match cat.active_slots.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
                Some(dec) => dec.finish(),
                None => Ok(String::new()),
            }
        } else if let Some(dec) = cat.active_slots.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
            let mut piece = dec.push(tok_u32)?;
            if finish_reason.is_some() {
                piece.push_str(&dec.finish()?);
            }
            Ok(piece)
        } else {
            Ok(self.detokenize(tok_u32))
        }
    }

    fn ensure_slot_resident(
        &self,
        gpu: &mut GpuExecState,
        session_id: &str,
        sampling_params: SamplingParams,
    ) -> Result<(), ServeError> {
        let (slot_id, pos, needs_rebuild) = {
            let cat = self.read_catalog()?;
            let cur = cat.active_slots.get(session_id).ok_or_else(|| {
                ServeError::Backend(format!("ensure_slot_resident called for unknown session `{session_id}`"))
            })?;
            let pos = cur.token_history.len();
            let resident = cur.resident
                && cat.slot_owners.get(&cur.slot_id).map(String::as_str) == Some(session_id)
                && cur.resident_tokens == pos;
            (cur.slot_id.max(1), pos, !resident)
        };
        if !needs_rebuild {
            return Ok(());
        }

        let history_before = {
            let cat = self.read_catalog()?;
            cat.active_slots.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default()
        };
        self.evict_slot_and_reset(gpu, slot_id)?;
        let expected_u32: Vec<u32> = history_before.iter().map(|&t| t.max(0) as u32).collect();
        let restored = self.try_restore_snapshot_u32(gpu, session_id, Some(&expected_u32), None, false)?;
        if !restored {
            if !history_before.is_empty() && self.prefill_prog.is_some() {
                let _ = self.run_prefill_range(
                    gpu,
                    PrefillRangeCtx {
                        session_id,
                        prefix_before: &[],
                        prior_media_tokens: 0,
                        start_offset: 0,
                        tokens: &history_before,
                        sampling: sampling_params,
                        cancel: None,
                    },
                )?;
                let mut cat = self.write_catalog()?;
                cat.slot_owners.insert(slot_id, session_id.to_string());
                cat.set_slot_valid_tokens(slot_id, pos);
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.resident = true;
                    cur.resident_tokens = pos;
                }
            } else if pos > 0 {
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` is not resident in GPU slot {slot_id} and has no restorable snapshot"
                )));
            } else {
                let mut cat = self.write_catalog()?;
                cat.slot_owners.insert(slot_id, session_id.to_string());
                cat.set_slot_valid_tokens(slot_id, 0);
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.resident = true;
                    cur.resident_tokens = 0;
                }
            }
        }
        Ok(())
    }

    fn select_spec_decode_step(&self, q: &SpecStepQuery) -> Result<Option<&SpecDecodeStep>, ServeError> {
        if q.requested_draft_tokens <= 1 || q.remaining_max_tokens < 2 || self.spec_decode_steps.is_empty() {
            return Ok(None);
        }
        let has_decode_fallback = self.decode_prog.is_some();
        let mut last_err: Option<String> = None;
        for (step, caps) in self.spec_decode_steps.iter().zip(self.spec_sampling_caps.iter()).rev() {
            if step.block_k > q.requested_draft_tokens || !step.fits_context(q.pos) {
                continue;
            }
            if q.slot_id > 1 && !caps.supports_multislot {
                continue;
            }
            if let Some(avail_toks) = q.available_kv_tokens {
                if q.pos.saturating_add(step.block_k) > avail_toks {
                    continue;
                }
            }
            match caps.check_device_sampling(
                &self.manifest,
                Some(&self.protocol),
                &step.spec_prog,
                q.sampling,
                has_decode_fallback,
            ) {
                Ok(true) => return Ok(Some(step)),
                Ok(false) => continue,
                Err(e) => last_err = Some(e),
            }
        }
        if let Some(err) = last_err {
            if !has_decode_fallback {
                return Err(ServeError::Http(err));
            }
        }
        Ok(None)
    }

    fn select_spec_decode_step_for_batch(
        &self,
        mem: &dyn kaze_edge_exec::ExecMemory,
        entries: &[SpecStepQuery],
    ) -> Result<Option<&SpecDecodeStep>, ServeError> {
        let batch_b = entries.len();
        if batch_b == 0 || self.spec_decode_steps.is_empty() {
            return Ok(None);
        }
        let min_burst = entries.iter().map(|e| e.requested_draft_tokens).min().unwrap_or(1);
        let min_remaining = entries.iter().map(|e| e.remaining_max_tokens).min().unwrap_or(0);
        if min_burst <= 1 || min_remaining < 2 {
            return Ok(None);
        }
        let has_decode_fallback = self.decode_prog.is_some();
        let all_greedy = entries.iter().all(|e| e.sampling.is_greedy());
        let mut last_err: Option<String> = None;

        for (step, caps) in self.spec_decode_steps.iter().zip(self.spec_sampling_caps.iter()).rev() {
            if step.block_k > min_burst {
                continue;
            }
            if batch_b > 1 && (!self.protocol.per_seq_sampling && !all_greedy) {
                continue;
            }
            if !step.supports_ragged_batch(&self.manifest, Some(&self.protocol), mem, batch_b) {
                continue;
            }
            let mut all_fit = true;
            for q in entries {
                if !step.fits_context(q.pos) || (q.slot_id > 1 && !caps.supports_multislot) {
                    all_fit = false;
                    break;
                }
                if let Some(avail_toks) = q.available_kv_tokens {
                    if q.pos.saturating_add(step.block_k) > avail_toks {
                        all_fit = false;
                        break;
                    }
                }
                match caps.check_device_sampling(
                    &self.manifest,
                    Some(&self.protocol),
                    &step.spec_prog,
                    q.sampling,
                    has_decode_fallback,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        all_fit = false;
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        all_fit = false;
                        break;
                    }
                }
            }
            if all_fit {
                return Ok(Some(step));
            }
        }
        if let Some(err) = last_err {
            if !has_decode_fallback {
                return Err(ServeError::Http(err));
            }
        }
        Ok(None)
    }

    fn decode_single_session_with_meta(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
        speculative_draft_tokens: usize,
    ) -> Result<BatchDecodeResult, ServeError> {
        let (slot_id, page_table_len, emit_tok, emit_logprob, pos, first_emitted, active_seed, mrope_pos_delta) = {
            let mut cat = self.write_catalog()?;
            let cur = cat.active_slots.get_mut(session_id).ok_or_else(|| {
                ServeError::Backend(format!("decode_batch called for unknown session `{session_id}`"))
            })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_batch called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (
                cur.slot_id.max(1),
                cur.page_table.len(),
                cur.pending_token,
                cur.pending_logprob.take(),
                cur.token_history.len(),
                cur.first_token_emitted,
                cur.active_seed,
                cur.mrope_pos_delta,
            )
        };
        let sampling_params = SamplingParams::try_from_serve_request(sampling, active_seed)
            .map_err(|e| ServeError::Http(e.to_string()))?;

        // Immediately stream `tok0` sampled at prefill end with ZERO GPU launch (no `gpu` lock!).
        if !first_emitted && self.prefill_prog.is_some() {
            let tok0_u32 = emit_tok.max(0) as u32;
            let finish0 = self.check_token_finish(tok0_u32, step_idx, max_tokens, sampling_params);
            let text0 = {
                let mut cat = self.write_catalog()?;
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.first_token_emitted = true;
                    if finish0.is_some() {
                        cur.token_history.push(emit_tok);
                        cur.has_pending = false;
                    }
                }
                self.decode_token_text(&mut cat, session_id, tok0_u32, finish0)?
            };
            return Ok(BatchDecodeResult {
                session_id: session_id.to_string(),
                outputs: vec![DecodeStepOutput {
                    token_id: tok0_u32,
                    text: text0,
                    finish_reason: finish0,
                    logprob: emit_logprob,
                }],
                exec_meta: DecodeExecutionMeta {
                    gpu_launched: false,
                    is_speculative: false,
                    spec_accepted_tokens: 0,
                    step_trace: None,
                },
            });
        }

        let kv_page_tokens = self
            .kv_states
            .iter()
            .filter_map(|sname| self.protocol.state_info(sname).and_then(|info| info.page_tokens))
            .filter(|&pt| pt > 0)
            .min()
            .unwrap_or(0) as usize;
        let available_kv_tokens =
            (page_table_len > 0 && kv_page_tokens > 0).then(|| page_table_len.saturating_mul(kv_page_tokens));

        let remaining_max_tokens = max_tokens.saturating_sub(step_idx);
        let selected_spec = self.select_spec_decode_step(&SpecStepQuery {
            pos,
            remaining_max_tokens,
            requested_draft_tokens: speculative_draft_tokens,
            sampling: sampling_params,
            slot_id,
            available_kv_tokens,
        })?;
        let Some(spec_step) = selected_spec else {
            {
                let mut cat = self.write_catalog()?;
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.pending_logprob = emit_logprob;
                }
            }
            let (out, step_trace) = self.decode_single_step_gpu(session_id, step_idx, max_tokens, sampling)?;
            return Ok(BatchDecodeResult {
                session_id: session_id.to_string(),
                outputs: vec![out],
                exec_meta: DecodeExecutionMeta {
                    gpu_launched: true,
                    is_speculative: false,
                    spec_accepted_tokens: 0,
                    step_trace,
                },
            });
        };

        let emit_new = first_emitted && self.prefill_prog.is_some();
        if !emit_new {
            let tok0_u32 = emit_tok.max(0) as u32;
            let finish0 = self.check_token_finish(tok0_u32, step_idx, max_tokens, sampling_params);
            if finish0.is_some() {
                let text0 = {
                    let mut cat = self.write_catalog()?;
                    if let Some(cur) = cat.active_slots.get_mut(session_id) {
                        cur.token_history.push(emit_tok);
                        cur.has_pending = false;
                    }
                    self.decode_token_text(&mut cat, session_id, tok0_u32, finish0)?
                };
                return Ok(BatchDecodeResult {
                    session_id: session_id.to_string(),
                    outputs: vec![DecodeStepOutput {
                        token_id: tok0_u32,
                        text: text0,
                        finish_reason: finish0,
                        logprob: emit_logprob,
                    }],
                    exec_meta: DecodeExecutionMeta {
                        gpu_launched: false,
                        is_speculative: false,
                        spec_accepted_tokens: 0,
                        step_trace: None,
                    },
                });
            }
        }

        let mut gpu = self.lock_gpu()?;
        self.ensure_slot_resident(&mut gpu, session_id, sampling_params)?;

        // Copy only tiny `<= ngram_w` tail + page table under microsecond `catalog.read()` so
        // `catalog` is 100% unlocked during GPU speculative verification!
        let ngram_w = gpu.fill_plan.ngram_width();
        let (live_slot_id, live_mrope_delta, live_page_table, hist_tail_copy) = {
            let cat = self.read_catalog()?;
            if let Some(cur) = cat.active_slots.get(session_id) {
                let take = cur.token_history.len().min(ngram_w.max(16));
                (
                    cur.slot_id.max(1),
                    cur.mrope_pos_delta,
                    cur.page_table.clone(),
                    cur.token_history[cur.token_history.len() - take..].to_vec(),
                )
            } else {
                (slot_id, mrope_pos_delta, Vec::new(), Vec::new())
            }
        };

        let step_fill_sampling = SamplingParams {
            seed: active_seed.wrapping_add((if emit_new { step_idx } else { step_idx + 1 }) as u64),
            ..sampling_params
        };
        let (spec_res, spec_trace) = {
            let gpu_ref: &mut GpuExecState = &mut gpu;
            gpu_ref.engine.reset_cancel();
            let (trace_t0, graph_before) = if self.trace_enabled {
                (Some(Instant::now()), gpu_ref.engine.stats().graph_launches)
            } else {
                (None, 0)
            };
            let use_ragged = self.requires_ragged_staging(live_slot_id, &live_page_table, live_mrope_delta != 0, false);
            let res = if use_ragged {
                spec_step.execute_round_ragged(
                    &mut gpu_ref.engine,
                    &self.manifest,
                    Some(&self.protocol),
                    &mut gpu_ref.fill_plan,
                    pos,
                    emit_tok,
                    &hist_tail_copy,
                    step_fill_sampling,
                    SpecRoundRagged {
                        slot_id: live_slot_id,
                        page_table: &live_page_table,
                        mrope_pos_delta: live_mrope_delta,
                    },
                )
            } else {
                spec_step.execute_round(
                    &mut gpu_ref.engine,
                    &self.manifest,
                    Some(&self.protocol),
                    &mut gpu_ref.fill_plan,
                    pos,
                    emit_tok,
                    &hist_tail_copy,
                    step_fill_sampling,
                )
            };
            match res {
                Ok(r) => {
                    let st = trace_t0.map(|t0| {
                        let dur_ns = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                        let graph_used = gpu_ref.engine.stats().graph_launches > graph_before;
                        let kv_now = (pos + spec_step.block_k) as u64;
                        let spec_vars = build_step_vars_for_program(
                            &self.manifest,
                            Some(&self.protocol),
                            Some(&spec_step.spec_prog),
                            spec_step.block_k as u64,
                            1,
                            kv_now,
                        );
                        self.capture_step_trace(
                            &gpu_ref.engine,
                            &spec_step.spec_prog,
                            spec_step.block_k as u64,
                            1,
                            kv_now,
                            &spec_vars,
                            graph_used,
                            dur_ns,
                            r.accepted_tokens.len().max(1) as i32,
                        )
                    });
                    (r, st)
                }
                Err(e) => {
                    if let Ok(mut cat) = self.write_catalog() {
                        cat.invalidate_slot(live_slot_id);
                    }
                    return Err(ServeError::Backend(e));
                }
            }
        };
        drop(gpu);

        let accepted = spec_res.accepted_tokens;
        let n_acc = accepted.len().max(1);
        let exec_meta = DecodeExecutionMeta {
            gpu_launched: true,
            is_speculative: true,
            spec_accepted_tokens: n_acc as u32,
            step_trace: spec_trace,
        };

        let mut cat = self.write_catalog()?;
        let mut outputs = Vec::with_capacity(n_acc);
        let mut hit_terminal = false;
        let mut emitted_accepted = 0usize;
        if emit_new {
            for (k, &tok) in accepted.iter().take(n_acc).enumerate() {
                let tok_u32 = tok.max(0) as u32;
                let fr = self.check_token_finish(tok_u32, step_idx + k, max_tokens, sampling_params);
                let text = self.decode_token_text(&mut cat, session_id, tok_u32, fr)?;
                outputs.push(DecodeStepOutput { token_id: tok_u32, text, finish_reason: fr, logprob: None });
                emitted_accepted += 1;
                if fr.is_some() {
                    hit_terminal = true;
                    break;
                }
            }
            let device_overshot = hit_terminal && emitted_accepted < n_acc;
            let committed_end = if device_overshot { pos + 1 + emitted_accepted } else { pos + n_acc };
            let is_pure_kv = cat.is_pure_kv;
            if let Some(cur) = cat.active_slots.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                let hist_take = if hit_terminal { emitted_accepted } else { n_acc.saturating_sub(1) };
                for &tok in accepted.iter().take(hist_take) {
                    cur.token_history.push(tok);
                }
                if !hit_terminal {
                    cur.resident_tokens = pos + n_acc;
                    cur.pending_token = *accepted.last().unwrap_or(&emit_tok);
                    cur.has_pending = true;
                    cur.first_token_emitted = true;
                } else {
                    cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { committed_end };
                    cur.has_pending = false;
                    cur.first_token_emitted = false;
                }
            }
            if !hit_terminal {
                cat.set_slot_valid_tokens(live_slot_id, pos + n_acc);
            } else if device_overshot && !is_pure_kv {
                cat.set_slot_valid_tokens(live_slot_id, committed_end);
                cat.prune_checkpoints_after(live_slot_id, committed_end);
            } else {
                cat.set_slot_valid_tokens(live_slot_id, committed_end);
            }
            return Ok(BatchDecodeResult { session_id: session_id.to_string(), outputs, exec_meta });
        }

        let tok0_u32 = emit_tok.max(0) as u32;
        let text0 = self.decode_token_text(&mut cat, session_id, tok0_u32, None)?;
        outputs.push(DecodeStepOutput { token_id: tok0_u32, text: text0, finish_reason: None, logprob: emit_logprob });

        for (k, &tok) in accepted.iter().take(n_acc.saturating_sub(1)).enumerate() {
            let tok_u32 = tok.max(0) as u32;
            let fr = self.check_token_finish(tok_u32, step_idx + 1 + k, max_tokens, sampling_params);
            let text = self.decode_token_text(&mut cat, session_id, tok_u32, fr)?;
            outputs.push(DecodeStepOutput { token_id: tok_u32, text, finish_reason: fr, logprob: None });
            emitted_accepted += 1;
            if fr.is_some() {
                hit_terminal = true;
                break;
            }
        }

        let device_overshot = hit_terminal && emitted_accepted < n_acc.saturating_sub(1);
        let final_hist_len = pos + 1 + emitted_accepted;
        let is_pure_kv = cat.is_pure_kv;
        if let Some(cur) = cat.active_slots.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            for &tok in accepted.iter().take(emitted_accepted) {
                cur.token_history.push(tok);
            }
            if !hit_terminal {
                cur.resident_tokens = pos + n_acc;
                cur.pending_token = *accepted.last().unwrap_or(&emit_tok);
                cur.has_pending = true;
            } else {
                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { final_hist_len };
                cur.has_pending = false;
            }
        }
        if !hit_terminal {
            cat.set_slot_valid_tokens(live_slot_id, pos + n_acc);
        } else if device_overshot && !is_pure_kv {
            cat.set_slot_valid_tokens(live_slot_id, final_hist_len);
            cat.prune_checkpoints_after(live_slot_id, final_hist_len);
        } else {
            cat.set_slot_valid_tokens(live_slot_id, final_hist_len);
        }

        Ok(BatchDecodeResult { session_id: session_id.to_string(), outputs, exec_meta })
    }

    fn decode_single_step_gpu(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
    ) -> Result<(DecodeStepOutput, Option<StepTraceSample>), ServeError> {
        let mut gpu = self.lock_gpu()?;

        let (slot_id, emit_tok, emit_logprob, pos, first_emitted, active_seed, mrope_pos_delta) = {
            let mut cat = self.write_catalog()?;
            let cur = cat
                .active_slots
                .get_mut(session_id)
                .ok_or_else(|| ServeError::Backend(format!("decode_step called for unknown session `{session_id}`")))?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (
                cur.slot_id.max(1),
                cur.pending_token,
                cur.pending_logprob.take(),
                cur.token_history.len(),
                cur.first_token_emitted,
                cur.active_seed,
                cur.mrope_pos_delta,
            )
        };

        let sampling_params = SamplingParams::try_from_serve_request(sampling, active_seed)
            .map_err(|e| ServeError::Http(e.to_string()))?;

        if !first_emitted && self.prefill_prog.is_some() {
            let tok_u32 = emit_tok.max(0) as u32;
            let finish_reason = self.check_token_finish(tok_u32, step_idx, max_tokens, sampling_params);
            let mut cat = self.write_catalog()?;
            if let Some(cur) = cat.active_slots.get_mut(session_id) {
                cur.first_token_emitted = true;
                if finish_reason.is_some() {
                    cur.token_history.push(emit_tok);
                    cur.has_pending = false;
                }
            }
            let text = self.decode_token_text(&mut cat, session_id, tok_u32, finish_reason)?;
            return Ok((DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob }, None));
        }

        let emit_new = first_emitted && self.prefill_prog.is_some();
        let step_fill_sampling = SamplingParams {
            seed: active_seed.wrapping_add((if emit_new { step_idx } else { step_idx + 1 }) as u64),
            ..sampling_params
        };

        let tok_u32 = emit_tok.max(0) as u32;
        let finish_reason =
            if emit_new { None } else { self.check_token_finish(tok_u32, step_idx, max_tokens, sampling_params) };

        if emit_new || finish_reason.is_none() || self.prefill_prog.is_none() {
            let dev_out = match (self.decode_prog.as_deref(), self.decode_sampling_caps.as_ref()) {
                (Some(p), Some(caps)) => caps
                    .resolve_output_tokens_buf(
                        &self.manifest,
                        Some(&self.protocol),
                        p,
                        step_fill_sampling,
                        self.decode_emits_logits,
                    )
                    .map_err(ServeError::Http)?,
                _ => None,
            };

            self.ensure_slot_resident(&mut gpu, session_id, sampling_params)?;

            let ngram_w = gpu.fill_plan.ngram_width();
            let mut tail_scratch = std::mem::take(&mut gpu.ngram_tail_scratch);
            tail_scratch.clear();
            let (live_slot_id, live_mrope_delta, live_page_table) = {
                let cat = self.read_catalog()?;
                if let Some(cur) = cat.active_slots.get(session_id) {
                    let take = cur.token_history.len().min(ngram_w);
                    tail_scratch.extend_from_slice(&cur.token_history[cur.token_history.len() - take..]);
                    (cur.slot_id.max(1), cur.mrope_pos_delta, cur.page_table.clone())
                } else {
                    (slot_id, mrope_pos_delta, Vec::new())
                }
            };

            let seq_len = (pos + 1) as i32;
            let logical_pos = pos as i32;
            let eff_pos = logical_pos.saturating_add(live_mrope_delta);
            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                self.decode_prog.as_deref(),
                1,
                1,
                seq_len as u64,
            );
            let tok_arr = [emit_tok];
            let logical_pos_arr = [logical_pos];
            let eff_pos_arr = [eff_pos];
            let hist_tail = HistoryTail {
                base_pos: pos.saturating_sub(tail_scratch.len()),
                prefix: &tail_scratch,
                extra: &tok_arr,
            };
            if self.requires_ragged_staging(live_slot_id, &live_page_table, live_mrope_delta != 0, false) {
                let pos3d = (live_mrope_delta != 0).then_some([[eff_pos, eff_pos, eff_pos]]);
                let slots = [live_slot_id as i32];
                let seq_lens = [seq_len];
                let cu_seqlens = [0i32, 1];
                let pt_slices: [&[u32]; 1] = [&live_page_table];
                let histories = [hist_tail];
                let samplings = [step_fill_sampling];
                let ragged = RaggedBatchFills {
                    tokens: &tok_arr,
                    positions: &logical_pos_arr,
                    positions_3d: pos3d.as_ref().map(|a| a.as_slice()),
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables: &pt_slices,
                    line_tables: &slots,
                    token_to_seq: &[],
                    histories: &histories,
                    samplings: &samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: None,
                };
                let gpu_ref: &mut GpuExecState = &mut gpu;
                gpu_ref
                    .fill_plan
                    .stage_ragged_batch_async(&mut gpu_ref.engine, &ragged)
                    .map_err(ServeError::Backend)?;
            } else {
                let gpu_ref: &mut GpuExecState = &mut gpu;
                gpu_ref
                    .fill_plan
                    .stage_async(
                        &mut gpu_ref.engine,
                        &tok_arr,
                        &eff_pos_arr,
                        seq_len,
                        1,
                        1,
                        hist_tail,
                        step_fill_sampling,
                    )
                    .map_err(ServeError::Backend)?;
            }
            gpu.ngram_tail_scratch = tail_scratch;

            let mut step_trace = None;
            if let Some(ref decode_prog) = self.decode_prog {
                gpu.engine.reset_cancel();
                let (trace_t0, graph_before) = if self.trace_enabled {
                    (Some(Instant::now()), gpu.engine.stats().graph_launches)
                } else {
                    (None, 0)
                };
                if let Err(e) = gpu.engine.run_program(decode_prog, &vars) {
                    if let Ok(mut cat) = self.write_catalog() {
                        cat.invalidate_slot(live_slot_id);
                    }
                    return Err(ServeError::Backend(e.to_string()));
                }
                if let Some(t0) = trace_t0 {
                    let dur_ns = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                    let graph_used = gpu.engine.stats().graph_launches > graph_before;
                    step_trace = Some(self.capture_step_trace(
                        &gpu.engine,
                        decode_prog,
                        1,
                        1,
                        seq_len.max(0) as u64,
                        &vars,
                        graph_used,
                        dur_ns,
                        1,
                    ));
                }
            }

            {
                let mut cat = self.write_catalog()?;
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.token_history.push(emit_tok);
                    cur.resident = true;
                    cur.resident_tokens = pos + 1;
                }
                cat.set_slot_valid_tokens(live_slot_id, pos + 1);
            }

            let (next_tok, next_lp) = if let Some(ref obuf) = dev_out {
                let tok = read_int_buffer(&self.manifest, gpu.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
                (tok, None)
            } else if let Some(ref lbuf) = self.logits_buf {
                let gpu_ref: &mut GpuExecState = &mut gpu;
                read_logits_last_row_into(&self.manifest, &gpu_ref.engine, lbuf, 1, &mut gpu_ref.logits_row_buf)
                    .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;
                let mut cat = self.write_catalog()?;
                let (mut rng, prompt_len, hist_len) = cat
                    .active_slots
                    .get(session_id)
                    .map(|c| (c.rng, c.prompt_len, c.token_history.len()))
                    .unwrap_or_else(|| (Rng::new(active_seed), 0, 0));
                let p_split = prompt_len.min(hist_len);
                let sampled = {
                    let hist: &[i64] =
                        cat.active_slots.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    let ctx = SamplingContext {
                        prompt_tokens: &hist[..p_split],
                        generated_tokens: &hist[p_split..],
                        eos_token_ids: &self.eos_token_ids,
                    };
                    sample_logits_with_scratch(
                        dtype,
                        &gpu_ref.logits_row_buf,
                        sampling_params,
                        ctx,
                        &mut rng,
                        &mut gpu_ref.sampler_scratch,
                    )
                    .map_err(|e| ServeError::Backend(e.to_string()))?
                };
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    cur.rng = rng;
                }
                let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                (sampled.token_id as i64, lp)
            } else {
                (0i64, None)
            };

            let mut cat = self.write_catalog()?;
            if emit_new {
                let next_u32 = next_tok.max(0) as u32;
                let next_fr = self.check_token_finish(next_u32, step_idx, max_tokens, sampling_params);
                if let Some(cur) = cat.active_slots.get_mut(session_id) {
                    if next_fr.is_some() {
                        cur.token_history.push(next_tok);
                        cur.has_pending = false;
                        cur.first_token_emitted = false;
                        cur.pending_logprob = None;
                    } else {
                        cur.pending_token = next_tok;
                        cur.pending_logprob = None;
                        cur.has_pending = true;
                        cur.first_token_emitted = true;
                    }
                }
                let text = self.decode_token_text(&mut cat, session_id, next_u32, next_fr)?;
                return Ok((
                    DecodeStepOutput { token_id: next_u32, text, finish_reason: next_fr, logprob: next_lp },
                    step_trace,
                ));
            }

            if let Some(cur) = cat.active_slots.get_mut(session_id) {
                cur.pending_token = next_tok;
                cur.pending_logprob = next_lp;
                cur.has_pending = true;
            }
            let text = self.decode_token_text(&mut cat, session_id, tok_u32, finish_reason)?;
            return Ok((
                DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob },
                step_trace,
            ));
        }

        let mut cat = self.write_catalog()?;
        if let Some(cur) = cat.active_slots.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            cur.has_pending = false;
        }
        let text = self.decode_token_text(&mut cat, session_id, tok_u32, finish_reason)?;
        Ok((DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob }, None))
    }
}

fn resolve_seed_with_counter(seed_base: u64, counter: &AtomicU64, requested: Option<i64>) -> u64 {
    match requested {
        Some(s) => s as u64,
        None => {
            let seq = counter.fetch_add(1, Ordering::Relaxed);
            splitmix64_mix(seed_base.wrapping_add(seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        }
    }
}

fn check_token_finish_inner(
    eos_token_ids: &[u32],
    tok_u32: u32,
    emitted_idx: usize,
    max_tokens: usize,
    sampling: SamplingParams,
) -> Option<FinishReason> {
    let allow_eos = !sampling.ignore_eos && emitted_idx >= sampling.min_tokens;
    if allow_eos && eos_token_ids.contains(&tok_u32) {
        Some(FinishReason::Stop)
    } else if emitted_idx + 1 >= max_tokens {
        Some(FinishReason::Length)
    } else {
        None
    }
}

#[cfg(test)]
fn select_compatible_spec_step<'a>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    steps: &'a [SpecDecodeStep],
    has_decode_fallback: bool,
    q: &SpecStepQuery,
) -> Result<Option<&'a SpecDecodeStep>, String> {
    if q.requested_draft_tokens <= 1 || q.remaining_max_tokens < 2 || steps.is_empty() {
        return Ok(None);
    }
    let mut last_err: Option<String> = None;
    for step in steps.iter().rev() {
        if step.block_k > q.requested_draft_tokens || !step.fits_context(q.pos) {
            continue;
        }
        if q.slot_id > 1 && !step.supports_multislot(manifest, protocol) {
            continue;
        }
        if let Some(avail_toks) = q.available_kv_tokens {
            if q.pos.saturating_add(step.block_k) > avail_toks {
                continue;
            }
        }
        match program_supports_device_sampling(manifest, protocol, &step.spec_prog, q.sampling, has_decode_fallback) {
            Ok(true) => return Ok(Some(step)),
            Ok(false) => continue,
            Err(e) => last_err = Some(e),
        }
    }
    if let Some(err) = last_err {
        if !has_decode_fallback {
            return Err(err);
        }
    }
    Ok(None)
}

impl ServeBackend for EngineServeBackend {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            model_name: self.model_name.clone(),
            total_routed_expert_bytes: self.total_routed_expert_bytes,
            capabilities: self.capabilities,
            supports_logprobs: self.logits_buf.is_some(),
            max_context_tokens: self
                .protocol
                .max_context
                .as_ref()
                .and_then(|v| usize::try_from(v.max).ok())
                .filter(|&n| n > 0),
            default_speculative_draft_tokens: self.spec_decode_steps.last().map_or(1, |s| s.block_k),
            base_frac_q16: self.base_frac_q16,
            chat_config: self.chat_config.clone(),
            chat_renderer: self.chat_renderer.clone(),
            edge_tokenizer: self.tokenizer.clone(),
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
        if let Some(ref tok) = self.tokenizer {
            tok.encode(text, false)
        } else {
            Ok(text.as_bytes().iter().map(|&b| (b as u32) + 1).collect())
        }
    }

    fn detokenize(&self, token_id: u32) -> String {
        if let Some(ref tok) = self.tokenizer {
            tok.decode_token(token_id)
        } else if (1..=128).contains(&token_id) {
            ((token_id - 1) as u8 as char).to_string()
        } else {
            format!("<tok_{token_id}>")
        }
    }

    fn query_vmm_active_bytes(&self) -> Option<(u64, u64, u64)> {
        let gpu = self.gpu.lock().ok()?;
        let live = gpu.engine.memory().query_vmm_active_bytes();
        let kv = self.vmm_kv_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        let gdn = self.vmm_gdn_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        let expert = self.vmm_expert_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        Some((kv, gdn, expert))
    }

    fn apply_vmm_op(&self, op: VmmBackendOp<'_>) -> Result<u64, ServeError> {
        match op {
            VmmBackendOp::SetOffloadPolicy { frac_q16, promote_min_k } => {
                let mut gpu = self.lock_gpu()?;
                gpu.engine.set_offload_policy(frac_q16, promote_min_k);
                gpu.engine.sync_offload_policy_buffers().map_err(|e| ServeError::Backend(e.to_string()))?;
                Ok(0)
            }
            VmmBackendOp::SetExternalVramReserved { reserved_bytes } => {
                let mut gpu = self.lock_gpu()?;
                gpu.engine.set_external_vram_reserved_bytes(reserved_bytes);
                Ok(0)
            }
            VmmBackendOp::SyncStateCapacity { .. } => {
                let mut gpu = self.lock_gpu()?;
                gpu.engine.sync_state_capacity_buffers().map_err(|e| ServeError::Backend(e.to_string()))?;
                Ok(0)
            }
            VmmBackendOp::ResizeState { state_name, target_bytes, .. } => {
                let mut gpu = self.lock_gpu()?;
                if !gpu.engine.memory().is_state_vmm(state_name) {
                    return Ok(gpu.engine.memory().state(state_name).map_or(target_bytes, |r| r.active_bytes));
                }
                let Some(region) = gpu.engine.memory().state(state_name) else {
                    return Ok(target_bytes);
                };
                let prev_active = region.active_bytes;
                let floor = self.state_min_active_bytes.get(state_name).copied().unwrap_or(0);
                let clamped = target_bytes.max(floor).min(region.reserved_bytes);
                if clamped == prev_active {
                    return Ok(clamped);
                }
                let actual = gpu
                    .engine
                    .set_state_active_bytes(state_name, clamped)
                    .map_err(|e| ServeError::Backend(e.to_string()))?;

                let state_has_backing = gpu.engine.memory().state(state_name).is_some_and(|sr| sr.backing_bytes > 0);
                if self.sequence_state_names.contains(state_name)
                    && (actual < prev_active || (state_has_backing && actual != prev_active))
                {
                    let mut cat = self.write_catalog()?;
                    if let Some(info) = self.protocol.state_info(state_name) {
                        if let Some(page_bytes) = info.page_bytes().filter(|&b| b > 0) {
                            let surviving_pages =
                                u32::try_from(actual.min(prev_active) / page_bytes).unwrap_or(u32::MAX);
                            cat.invalidate_kv_pages_above(surviving_pages);
                        } else if actual < prev_active {
                            if let Some(bps) = info.bytes_per_seq.filter(|&b| b > 0) {
                                let surviving_slots = actual / bps;
                                cat.invalidate_slots_at_or_above(surviving_slots);
                            } else {
                                cat.invalidate_all_residency();
                            }
                        }
                    } else if actual < prev_active {
                        cat.invalidate_all_residency();
                    }
                }
                Ok(actual)
            }
        }
    }

    fn apply_physical_op(&self, op: PhysicalLayoutOp<'_>) -> Result<(), ServeError> {
        match op {
            PhysicalLayoutOp::CowCopyKvPages { copies } => {
                if copies.is_empty() {
                    return Ok(());
                }
                let mut gpu = self.lock_gpu()?;
                for sname in &self.kv_states {
                    if !self.protocol.state_info(sname).and_then(StateInfo::page_bytes).is_some_and(|b| b > 0) {
                        continue;
                    }
                    let Some(sr) = gpu.engine.memory().state(sname) else {
                        continue;
                    };
                    if (sr.base_dev_ptr == 0 || sr.active_bytes == 0) && sr.backing_bytes == 0 {
                        continue;
                    }
                    gpu.engine.copy_state_pages_d2d(sname, copies).map_err(|e| ServeError::Backend(e.to_string()))?;
                }
                Ok(())
            }
            PhysicalLayoutOp::BindSession { session_id, binding, cow_copies } => {
                let mut gpu = self.lock_gpu()?;
                if let Some(max_pid) = binding.page_table.iter().copied().max() {
                    ensure_paged_backings_pinned_if_overflow(&mut gpu.engine, None, Some(max_pid))
                        .map_err(ServeError::Backend)?;
                }
                let mut cat = self.write_catalog()?;
                cat.bind_session_physical(session_id, binding, cow_copies);
                Ok(())
            }
            PhysicalLayoutOp::CompactKvPages { moves } => {
                if moves.is_empty() {
                    return Ok(());
                }
                let mut gpu = self.lock_gpu()?;
                for sname in &self.kv_states {
                    if !self.protocol.state_info(sname).and_then(StateInfo::page_bytes).is_some_and(|b| b > 0) {
                        continue;
                    }
                    let Some(sr) = gpu.engine.memory().state(sname) else {
                        continue;
                    };
                    if (sr.base_dev_ptr == 0 || sr.active_bytes == 0) && sr.backing_bytes == 0 {
                        continue;
                    }
                    gpu.engine.copy_state_pages_d2d(sname, moves).map_err(|e| ServeError::Backend(e.to_string()))?;
                }
                let mut cat = self.write_catalog()?;
                cat.remap_kv_pages(moves);
                Ok(())
            }
            PhysicalLayoutOp::CompactRecurrentSlots { moves } => {
                if moves.is_empty() {
                    return Ok(());
                }
                let mut gpu = self.lock_gpu()?;
                for (session_id, old_slot, new_slot) in moves {
                    if old_slot == new_slot {
                        continue;
                    }
                    for sname in &self.per_seq_states {
                        let info = self.protocol.state_info(sname);
                        let Some(sr) = gpu.engine.memory().state(sname) else {
                            continue;
                        };
                        if sr.base_dev_ptr == 0 || sr.active_bytes == 0 {
                            continue;
                        }
                        let (old_off, old_len) = per_seq_slot_slice(info, sr.active_bytes, *old_slot);
                        let (new_off, new_len) = per_seq_slot_slice(info, sr.active_bytes, *new_slot);
                        if old_len == 0 || old_len != new_len {
                            continue;
                        }
                        gpu.engine
                            .copy_state_slices_d2d(sname, &[(old_off, new_off, old_len)])
                            .map_err(|e| ServeError::Backend(e.to_string()))?;
                        gpu.engine
                            .reset_state_slot(sname, *old_slot as usize)
                            .map_err(|e| ServeError::Backend(e.to_string()))?;
                    }
                    let mut cat = self.write_catalog()?;
                    cat.remap_slot(session_id, *old_slot, *new_slot);
                }
                Ok(())
            }
        }
    }

    fn transfer_session(&self, op: SessionTransferOp<'_>) -> Result<u64, ServeError> {
        match op {
            SessionTransferOp::WriteThroughDram { session_id, binding, .. } => {
                if self.read_catalog()?.active_slots.get(session_id).is_some_and(|s| s.in_prefill) {
                    return Ok(0);
                }
                let snap = {
                    let gpu = self.lock_gpu()?;
                    if self.read_catalog()?.active_slots.get(session_id).is_some_and(|s| s.in_prefill) {
                        return Ok(0);
                    }
                    self.capture_session_snapshot_data(&gpu, session_id, binding)?
                };
                if let Some(snap) = snap {
                    let bytes = snap.bytes;
                    let mut cat = self.write_catalog()?;
                    let _ = cat.insert_dram_snapshot(session_id, snap);
                    return Ok(bytes);
                }
                Ok(0)
            }
            SessionTransferOp::DemoteToDram { session_id, already_written_through, binding, .. } => {
                let has_cached =
                    already_written_through && self.read_catalog()?.dram_snapshots.contains_key(session_id);
                if has_cached && !self.capabilities.supports_device_state_demote {
                    return Ok(0);
                }
                let (captured, bytes) = {
                    let mut gpu = self.lock_gpu()?;
                    let still_cached =
                        already_written_through && self.read_catalog()?.dram_snapshots.contains_key(session_id);
                    let captured = if !still_cached {
                        self.capture_session_snapshot_data(&gpu, session_id, binding)?
                    } else {
                        None
                    };
                    let bytes = captured.as_ref().map_or(0, |s| s.bytes);
                    if self.capabilities.supports_device_state_demote {
                        let released_slot = {
                            let cat = self.read_catalog()?;
                            binding
                                .and_then(|b| b.slot_id)
                                .or_else(|| cat.active_slots.get(session_id).map(|s| s.slot_id))
                                .filter(|slot_id| cat.slot_owners.get(slot_id).map(String::as_str) == Some(session_id))
                        };
                        if let Some(slot_id) = released_slot {
                            self.reset_per_seq_slot(&mut gpu.engine, slot_id)?;
                        }
                    }
                    (captured, bytes)
                };
                let mut cat = self.write_catalog()?;
                if let Some(snap) = captured {
                    let _ = cat.insert_dram_snapshot(session_id, snap);
                }
                if self.capabilities.supports_device_state_demote {
                    cat.detach_session_from_vram(session_id);
                }
                Ok(bytes)
            }
            SessionTransferOp::PromoteToVram { session_id, binding, .. } => {
                let remove_on_hit = self.capabilities.supports_device_state_demote;
                let (target_slot, restored) = {
                    let mut cat = self.write_catalog()?;
                    if cat.active_slots.get(session_id).is_some_and(|s| s.resident) && binding.is_none() {
                        return Ok(0);
                    }
                    if let Some(b) = binding {
                        cat.bind_session_physical(session_id, b, &[]);
                    }
                    let target_slot = binding
                        .and_then(|b| b.slot_id)
                        .or_else(|| cat.active_slots.get(session_id).map(|s| s.slot_id))
                        .unwrap_or(1)
                        .max(1);
                    // Defer DRAM snapshot removal until GPU H2D succeeds inside `upload_snapshot_to_vram`.
                    let restored = cat.prepare_restore_snapshot_u32(session_id, None, false);
                    (target_slot, restored)
                };
                let Some(restored) = restored else {
                    return Ok(0);
                };
                let mut gpu = self.lock_gpu()?;
                if !self.capabilities.supports_device_state_demote {
                    self.evict_slot_and_reset(&mut gpu, target_slot)?;
                }
                self.upload_snapshot_to_vram(&mut gpu, session_id, restored, binding, remove_on_hit)?;
                Ok(0)
            }
            SessionTransferOp::SpillToNvme { session_id, path, binding, .. } => {
                // Fast path (ZERO `gpu` lock!): extract an already-demoted DRAM snapshot directly
                // from `catalog` and stream to NVMe with ZERO locks held!
                let snap = {
                    let mut cat = self.write_catalog()?;
                    if let Some(existing) = cat.remove_snapshot(session_id) {
                        cat.record_nvme_spill(session_id, &existing, path.to_path_buf());
                        Some(existing)
                    } else if cat.active_slots.get(session_id).is_some_and(|s| s.in_prefill || s.has_pending) {
                        return Err(ServeError::Conflict(format!(
                            "cannot spill active session `{session_id}` to NVMe while prefill or pending output is in flight"
                        )));
                    } else {
                        None
                    }
                };
                let snap = match snap {
                    Some(s) => s,
                    None => {
                        let captured = {
                            let mut gpu = self.lock_gpu()?;
                            let captured = self.capture_session_snapshot_data(&gpu, session_id, binding)?;
                            if captured.is_some() && self.capabilities.supports_device_state_demote {
                                let released_slot = {
                                    let cat = self.read_catalog()?;
                                    binding
                                        .and_then(|b| b.slot_id)
                                        .or_else(|| cat.active_slots.get(session_id).map(|s| s.slot_id))
                                        .filter(|slot_id| {
                                            cat.slot_owners.get(slot_id).map(String::as_str) == Some(session_id)
                                        })
                                };
                                if let Some(slot_id) = released_slot {
                                    self.reset_per_seq_slot(&mut gpu.engine, slot_id)?;
                                }
                            }
                            captured
                        };
                        let Some(captured) = captured else {
                            return Err(ServeError::Backend(format!(
                                "no serializable per-session state found to spill for session `{session_id}`"
                            )));
                        };
                        let mut cat = self.write_catalog()?;
                        if self.capabilities.supports_device_state_demote {
                            cat.detach_session_from_vram(session_id);
                        }
                        cat.record_nvme_spill(session_id, &captured, path.to_path_buf());
                        captured
                    }
                };

                let written = match spill_session_snapshot_odirect(path, &snap) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        if let Ok(mut cat) = self.write_catalog() {
                            cat.rollback_nvme_spill_if_path(session_id, path);
                            cat.recycle_snapshot(snap);
                        }
                        return Err(e);
                    }
                };
                if let Ok(mut cat) = self.write_catalog() {
                    cat.spill_files.register(session_id, path.to_path_buf());
                    cat.recycle_snapshot(snap);
                }
                Ok(written)
            }
            SessionTransferOp::RestoreFromNvme { session_id, path, .. } => {
                // Streaming zero-double-buffer `O_DIRECT` read with ZERO locks held and ZERO `gpu` lock!
                let (snap, restored_bytes) = restore_session_snapshot_odirect(path)?;
                let should_unlink = {
                    let mut cat = self.write_catalog()?;
                    cat.restore_nvme_spill_snapshot(session_id, path, snap)?
                };
                if should_unlink {
                    let _ = std::fs::remove_file(path);
                }
                Ok(restored_bytes)
            }
        }
    }

    fn query_prefix_reuse(&self, session_id: &str, prefix_tokens: &[u32]) -> PrefixReuseInfo {
        let Ok(cat) = self.catalog.read() else {
            return PrefixReuseInfo::full(0);
        };
        cat.query_prefix_reuse(session_id, prefix_tokens)
    }

    fn query_prompt_reuse(&self, session_id: &str, prefix_tokens: &[u32], keys: &[PrefixKey]) -> PrefixReuseInfo {
        let Some(first_media) = keys.iter().position(|key| key.is_media()) else {
            return self.query_prefix_reuse(session_id, prefix_tokens);
        };
        let Ok(cat) = self.catalog.read() else {
            return PrefixReuseInfo::full(0);
        };
        // Recurrent checkpoints and cold snapshots only carry token IDs. The pool alone can
        // prove media identity, and only for a live KV page donor checked by live_kv_covers.
        let text = cat.query_prefix_reuse(session_id, &prefix_tokens[..first_media.min(prefix_tokens.len())]);
        if cat.is_pure_kv {
            let live = cat.live_reusable_prefix_len(session_id, prefix_tokens);
            if live > text.reusable_len {
                return PrefixReuseInfo::full(live);
            }
        }
        text
    }

    fn live_kv_covers(&self, session_id: &str, prefix_tokens: &[u32]) -> bool {
        self.catalog.read().is_ok_and(|cat| cat.live_kv_covers(session_id, prefix_tokens))
    }

    fn session_control(&self, op: SessionControlOp<'_>) -> Result<(), ServeError> {
        match op {
            SessionControlOp::Release { session_id } => {
                let maybe_owned_slot = {
                    let cat = self.read_catalog()?;
                    cat.active_slots
                        .get(session_id)
                        .map(|s| s.slot_id)
                        .filter(|slot_id| cat.slot_owners.get(slot_id).map(String::as_str) == Some(session_id))
                };
                if maybe_owned_slot.is_some() {
                    let mut gpu = self.lock_gpu()?;
                    let still_owned = {
                        let cat = self.read_catalog()?;
                        cat.active_slots
                            .get(session_id)
                            .map(|s| s.slot_id)
                            .filter(|slot_id| cat.slot_owners.get(slot_id).map(String::as_str) == Some(session_id))
                    };
                    if let Some(slot_id) = still_owned {
                        let _ = self.reset_per_seq_slot(&mut gpu.engine, slot_id);
                    }
                }
                if let Ok(mut cat) = self.write_catalog() {
                    cat.release_session(session_id);
                }
                Ok(())
            }
            SessionControlOp::AbortPrefill { session_id } => {
                if let Ok(mut cat) = self.write_catalog() {
                    cat.clear_pending_prefix_hint(session_id);
                    if let Some(cur) = cat.active_slots.get_mut(session_id) {
                        cur.in_prefill = false;
                        cur.has_pending = false;
                        cur.pending_logprob = None;
                    }
                }
                Ok(())
            }
            SessionControlOp::TruncateGeneration { session_id, discarded_tokens } => {
                if let Ok(mut cat) = self.write_catalog() {
                    cat.on_generation_truncated(session_id, discarded_tokens);
                }
                Ok(())
            }
            SessionControlOp::SetPendingPrefixHint { session_id, prefix_tokens } => {
                if let Ok(mut cat) = self.write_catalog() {
                    cat.set_pending_prefix_hint(session_id, prefix_tokens);
                }
                Ok(())
            }
            SessionControlOp::ClearPendingPrefixHint { session_id } => {
                if let Ok(mut cat) = self.write_catalog() {
                    cat.clear_pending_prefix_hint(session_id);
                }
                Ok(())
            }
            SessionControlOp::SetPositions3d { session_id, positions_3d } => {
                let mut cat = self.write_catalog()?;
                let cur = cat.ensure_slot_entry(session_id, self.seed_base, self.tokenizer.as_ref());
                cur.positions_3d = positions_3d.map(MropePositions::FullPrompt);
                cur.mrope_pos_delta = 0;
                cur.vision_fresh_for_next_prefill = cur.positions_3d.is_some();
                Ok(())
            }
        }
    }

    fn encode_vision(
        &self,
        session_id: &str,
        attachments: &[MediaAttachment],
    ) -> Result<VisionEncodeOutput, ServeError> {
        let Some(vision_prog) = self.protocol.encode_vision_program() else {
            return Err(ServeError::Http("vision encoding unsupported by active manifest".into()));
        };
        if attachments.is_empty() {
            return Ok(VisionEncodeOutput { media_tokens: 0, positions_3d: None });
        }

        let (media_tokens, positions_3d) = {
            let mut gpu = self.lock_gpu()?;
            let num_media_cap = self.protocol.num_media.as_ref().map_or(attachments.len(), |v| v.max as usize).max(1);
            if attachments.len() > num_media_cap {
                return Err(ServeError::Http(format!(
                    "request attached {} media items exceeding manifest num_media max ({num_media_cap})",
                    attachments.len()
                )));
            }
            let media_tokens_cap =
                self.protocol.media_tokens.as_ref().map_or(attachments.len(), |v| v.max as usize).max(1);
            let grid_width = gpu.fill_plan.fill_width(Fill::MediaGrid).unwrap_or(3);
            let generate_3d = gpu.fill_plan.position_axes() >= 3;
            let patch_size = self
                .manifest
                .constants
                .get("VISION_PATCH_SIZE")
                .or_else(|| self.manifest.constants.get("PATCH_SIZE"))
                .and_then(|c| c.as_u64())
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .unwrap_or(16);

            let (pixel_bytes, grid_flat, media_tokens, positions_3d) =
                build_vision_media_inputs(attachments, media_tokens_cap, grid_width, patch_size, generate_3d);

            let pixel_opt = if !pixel_bytes.is_empty() && gpu.fill_plan.has_fill(Fill::MediaPixels) {
                if let Some(cap) = gpu.fill_plan.fill_capacity_bytes(Fill::MediaPixels).filter(|&c| c > 0) {
                    if (pixel_bytes.len() as u64) > cap {
                        return Err(ServeError::Http(format!(
                            "media payload ({} B) exceeds Fill::MediaPixels buffer capacity ({cap} B)",
                            pixel_bytes.len()
                        )));
                    }
                }
                Some(pixel_bytes.as_slice())
            } else {
                None
            };
            let grid_opt =
                (!grid_flat.is_empty() && gpu.fill_plan.has_fill(Fill::MediaGrid)).then_some(grid_flat.as_slice());

            let gpu_ref: &mut GpuExecState = &mut gpu;
            gpu_ref
                .fill_plan
                .stage_vision_async(&mut gpu_ref.engine, pixel_opt, grid_opt)
                .map_err(ServeError::Backend)?;

            let vision_vars = build_vision_vars(
                &self.manifest,
                Some(&self.protocol),
                Some(vision_prog),
                attachments.len() as u64,
                media_tokens as u64,
            );
            let (trace_t0, graph_before) = if self.trace_enabled {
                (Some(Instant::now()), gpu_ref.engine.stats().graph_launches)
            } else {
                (None, 0)
            };
            gpu_ref.engine.reset_cancel();
            gpu_ref.engine.run_program(vision_prog, &vision_vars).map_err(|e| ServeError::Backend(e.to_string()))?;
            if let Some(t0) = trace_t0 {
                let dur_ns = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                let graph_used = gpu_ref.engine.stats().graph_launches > graph_before;
                let sample = self.capture_step_trace(
                    &gpu_ref.engine,
                    vision_prog,
                    media_tokens as u64,
                    attachments.len() as u64,
                    0,
                    &vision_vars,
                    graph_used,
                    dur_ns,
                    0,
                );
                self.push_pending_step_trace(sample);
            }
            (media_tokens, positions_3d)
        };

        let mut cat = self.write_catalog()?;
        let cur = cat.ensure_slot_entry(session_id, self.seed_base, self.tokenizer.as_ref());
        cur.media_tokens = media_tokens;
        cur.positions_3d = positions_3d
            .as_ref()
            .map(|coords| MropePositions::VisionSpan { coords: coords.clone(), max_applied_coord: 0 });
        cur.vision_fresh_for_next_prefill = true;

        Ok(VisionEncodeOutput { media_tokens, positions_3d })
    }

    fn prefill_chunk(&self, req: &PrefillChunkRequest<'_>) -> Result<(), ServeError> {
        let PrefillChunkRequest { session_id, expected_prefix, tokens, token_offset, is_final_chunk, sampling, cancel } =
            *req;
        if tokens.is_empty() {
            return Err(ServeError::Backend(format!(
                "prefill_chunk called with empty token slice for session `{session_id}`"
            )));
        }
        if expected_prefix.len() != token_offset {
            return Err(ServeError::Backend(format!(
                "prefill_chunk expected_prefix len {} != token_offset {token_offset} for session `{session_id}`",
                expected_prefix.len()
            )));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }

        let mut gpu = self.lock_gpu()?;

        let (sampling_params, slot_id, prev_resident) = {
            let mut cat = self.write_catalog()?;
            let lru_seq = cat.next_lru_seq();
            let needs_new_turn = cat.active_slots.get(session_id).is_none_or(|c| !c.in_prefill || token_offset == 0);
            let turn_seed = if needs_new_turn {
                self.resolve_request_seed(sampling.seed)
            } else {
                cat.active_slots
                    .get(session_id)
                    .map(|c| c.active_seed)
                    .unwrap_or_else(|| self.resolve_request_seed(sampling.seed))
            };
            let validated_params = SamplingParams::try_from_serve_request(sampling, turn_seed)
                .map_err(|e| ServeError::Http(e.to_string()))?;

            let cur = cat.active_slots.entry(session_id.to_string()).or_insert_with(|| ActiveSlot {
                slot_id: 1,
                page_table: Vec::new(),
                resident: false,
                resident_tokens: 0,
                token_history: Vec::new(),
                prompt_len: 0,
                positions_3d: None,
                mrope_pos_delta: 0,
                media_tokens: 0,
                vision_fresh_for_next_prefill: false,
                pending_token: 0,
                pending_logprob: None,
                has_pending: false,
                first_token_emitted: false,
                in_prefill: false,
                active_seed: validated_params.seed,
                rng: Rng::new(validated_params.seed),
                stream_decoder: self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t))),
                last_used_seq: lru_seq,
            });
            cur.last_used_seq = lru_seq;
            if !cur.in_prefill || token_offset == 0 {
                cur.in_prefill = true;
                cur.has_pending = false;
                cur.first_token_emitted = false;
                cur.pending_logprob = None;
                cur.active_seed = validated_params.seed;
                cur.rng = Rng::new(validated_params.seed);
                cur.stream_decoder = self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t)));
                if token_offset == 0 {
                    cur.mrope_pos_delta = 0;
                }
                if cur.vision_fresh_for_next_prefill {
                    cur.vision_fresh_for_next_prefill = false;
                    if let Some(MropePositions::VisionSpan { ref mut max_applied_coord, .. }) = cur.positions_3d {
                        *max_applied_coord = 0;
                    }
                } else {
                    cur.positions_3d = None;
                    cur.media_tokens = 0;
                }
            }
            let out = (validated_params, cur.slot_id.max(1), cur.resident_tokens);
            cat.enforce_session_cap();
            out
        };

        let prefill_dev_out = if is_final_chunk {
            match (self.prefill_prog.as_deref(), self.prefill_sampling_caps.as_ref()) {
                (Some(p), Some(caps)) => caps
                    .resolve_output_tokens_buf(
                        &self.manifest,
                        Some(&self.protocol),
                        p,
                        sampling_params,
                        self.prefill_emits_logits,
                    )
                    .map_err(ServeError::Http)?,
                _ => None,
            }
        } else {
            None
        };

        if token_offset == 0 {
            self.evict_slot_and_reset(&mut gpu, slot_id)?;
            let mut cat = self.write_catalog()?;
            if let Some(old) = cat.remove_snapshot(session_id) {
                cat.recycle_snapshot(old);
            }
            cat.slot_owners.insert(slot_id, session_id.to_string());
            cat.set_slot_valid_tokens(slot_id, 0);
            if let Some(cur) = cat.active_slots.get_mut(session_id) {
                cur.token_history.clear();
                cur.resident = true;
                cur.resident_tokens = 0;
                cur.mrope_pos_delta = 0;
            }
        } else {
            let resolution = {
                let cat = self.read_catalog()?;
                if let Some((active_sid, slot_toks)) = cat.slot_resident_tokens(slot_id) {
                    if eq_i64_u32(slot_toks, expected_prefix) {
                        SlotResolution::ExactAdopt
                    } else if cat.is_pure_kv
                        && slot_toks.len() > expected_prefix.len()
                        && starts_with_i64_u32(slot_toks, expected_prefix)
                    {
                        SlotResolution::PureKvTruncate(expected_prefix.len())
                    } else if cat.slot_valid_tokens(slot_id) >= expected_prefix.len()
                        && cat.checkpoints.iter().any(|c| {
                            c.slot_id == slot_id
                                && c.kv_generation == cat.slot_generation(slot_id)
                                && eq_i64_u32(&c.token_history, expected_prefix)
                        })
                    {
                        SlotResolution::RewindCheckpoint
                    } else if active_sid == session_id
                        && prev_resident < token_offset
                        && starts_with_u32_i64(expected_prefix, slot_toks)
                    {
                        SlotResolution::FillGap { prev_resident }
                    } else if let Some((donor_slot_id, _, exact_match)) =
                        cat.find_resident_donor_for_prefix(session_id, expected_prefix)
                    {
                        SlotResolution::CowShareFromSlot { donor_slot_id, exact_match }
                    } else if cat.checkpoints.iter().any(|c| {
                        cat.slot_generation(c.slot_id) == c.kv_generation
                            && cat.slot_valid_tokens(c.slot_id) >= expected_prefix.len()
                            && eq_i64_u32(&c.token_history, expected_prefix)
                    }) {
                        SlotResolution::RewindCheckpoint
                    } else {
                        SlotResolution::Rebuild
                    }
                } else if cat.slot_valid_tokens(slot_id) >= expected_prefix.len()
                    && cat.checkpoints.iter().any(|c| {
                        c.slot_id == slot_id
                            && c.kv_generation == cat.slot_generation(slot_id)
                            && eq_i64_u32(&c.token_history, expected_prefix)
                    })
                {
                    SlotResolution::RewindCheckpoint
                } else if let Some((donor_slot_id, _, exact_match)) =
                    cat.find_resident_donor_for_prefix(session_id, expected_prefix)
                {
                    SlotResolution::CowShareFromSlot { donor_slot_id, exact_match }
                } else if cat.checkpoints.iter().any(|c| {
                    cat.slot_generation(c.slot_id) == c.kv_generation
                        && cat.slot_valid_tokens(c.slot_id) >= expected_prefix.len()
                        && eq_i64_u32(&c.token_history, expected_prefix)
                }) {
                    SlotResolution::RewindCheckpoint
                } else {
                    SlotResolution::Rebuild
                }
            };

            match resolution {
                SlotResolution::ExactAdopt => {
                    self.write_catalog()?.adopt_slot_len(slot_id, session_id, token_offset);
                }
                SlotResolution::PureKvTruncate(len) => {
                    self.write_catalog()?.adopt_slot_len(slot_id, session_id, len);
                }
                SlotResolution::CowShareFromSlot { donor_slot_id, exact_match } => {
                    let is_pure_kv = self.read_catalog()?.is_pure_kv;
                    if !is_pure_kv {
                        if exact_match {
                            self.copy_per_seq_slot_between(&mut gpu.engine, donor_slot_id, slot_id)?;
                        } else {
                            let cancelled = self.restore_or_rebuild_prefix_u32(
                                &mut gpu,
                                session_id,
                                slot_id,
                                expected_prefix,
                                sampling_params,
                                cancel,
                            )?;
                            if cancelled {
                                return Ok(());
                            }
                            return self.finish_prefill_chunk_body(
                                &mut gpu,
                                FinishPrefillCtx {
                                    session_id,
                                    slot_id,
                                    expected_prefix,
                                    tokens,
                                    token_offset,
                                    is_final_chunk,
                                    sampling_params,
                                    prefill_dev_out,
                                    cancel,
                                },
                            );
                        }
                    }
                    let mut cat = self.write_catalog()?;
                    if let Some(old_sid) = cat.slot_owners.get(&slot_id).cloned() {
                        if old_sid != session_id {
                            if let Some(old_cur) = cat.active_slots.get_mut(&old_sid) {
                                old_cur.resident = false;
                                old_cur.resident_tokens = 0;
                                old_cur.has_pending = false;
                            }
                        }
                    }
                    if slot_id != donor_slot_id {
                        cat.bump_slot_generation(slot_id);
                    }
                    cat.slot_owners.insert(slot_id, session_id.to_string());
                    cat.set_slot_valid_tokens(slot_id, token_offset);
                    if let Some(cur) = cat.active_slots.get_mut(session_id) {
                        cur.token_history.clear();
                        cur.token_history.extend(expected_prefix.iter().map(|&t| i64::from(t)));
                        cur.resident = true;
                        cur.resident_tokens = token_offset;
                    }
                }
                SlotResolution::RewindCheckpoint => {
                    let cp_opt = self.write_catalog()?.find_checkpoint_for_rewind_u32(slot_id, expected_prefix);
                    let Some(cp) = cp_opt else {
                        let cancelled = self.restore_or_rebuild_prefix_u32(
                            &mut gpu,
                            session_id,
                            slot_id,
                            expected_prefix,
                            sampling_params,
                            cancel,
                        )?;
                        if cancelled {
                            return Ok(());
                        }
                        return self.finish_prefill_chunk_body(
                            &mut gpu,
                            FinishPrefillCtx {
                                session_id,
                                slot_id,
                                expected_prefix,
                                tokens,
                                token_offset,
                                is_final_chunk,
                                sampling_params,
                                prefill_dev_out,
                                cancel,
                            },
                        );
                    };
                    for (sname, data) in &cp.per_seq_states {
                        let info = self.protocol.state_info(sname);
                        if let Some(sr) = gpu.engine.memory().state(sname) {
                            let (off, _) = per_seq_slot_slice(info, sr.active_bytes, slot_id);
                            gpu.engine
                                .memory_mut()
                                .copy_state_slice_h2d(sname, off, data)
                                .map_err(|e| ServeError::Backend(e.to_string()))?;
                        }
                    }
                    for (bname, data) in &cp.carry_buffers {
                        gpu.engine
                            .memory_mut()
                            .copy_h2d(bname, data)
                            .map_err(|e| ServeError::Backend(e.to_string()))?;
                    }
                    let cp_len = cp.token_history.len();
                    let mut cat = self.write_catalog()?;
                    if let Some(old_sid) = cat.slot_owners.get(&slot_id).cloned() {
                        if old_sid != session_id {
                            if let Some(old_cur) = cat.active_slots.get_mut(&old_sid) {
                                old_cur.resident = false;
                                old_cur.resident_tokens = 0;
                                old_cur.has_pending = false;
                            }
                        }
                    }
                    if cp.source_slot_id != slot_id {
                        cat.bump_slot_generation(slot_id);
                    }
                    cat.slot_owners.insert(slot_id, session_id.to_string());
                    cat.set_slot_valid_tokens(slot_id, cp_len);
                    if let Some(cur) = cat.active_slots.get_mut(session_id) {
                        cur.token_history = cp.token_history;
                        cur.resident = true;
                        cur.resident_tokens = cp_len;
                    }
                    cat.prune_checkpoints_after(slot_id, cp_len);
                }
                SlotResolution::FillGap { prev_resident } => {
                    let gap_i64: Vec<i64> =
                        expected_prefix[prev_resident..token_offset].iter().map(|&t| i64::from(t)).collect();
                    match self.run_prefill_range_for_session(
                        &mut gpu,
                        session_id,
                        prev_resident,
                        &gap_i64,
                        sampling_params,
                        Some(cancel),
                    )? {
                        PrefillRunOutcome::Cancelled { completed_tokens } => {
                            let res_len = prev_resident + completed_tokens;
                            let mut cat = self.write_catalog()?;
                            cat.set_slot_valid_tokens(slot_id, res_len);
                            if let Some(cur) = cat.active_slots.get_mut(session_id) {
                                cur.token_history.extend_from_slice(&gap_i64[..completed_tokens]);
                                cur.resident_tokens = res_len;
                                cur.in_prefill = false;
                            }
                            return Ok(());
                        }
                        PrefillRunOutcome::Completed { .. } => {
                            let mut cat = self.write_catalog()?;
                            cat.set_slot_valid_tokens(slot_id, token_offset);
                            if let Some(cur) = cat.active_slots.get_mut(session_id) {
                                cur.token_history.extend_from_slice(&gap_i64);
                                cur.resident = true;
                                cur.resident_tokens = token_offset;
                            }
                            cat.prune_checkpoints_after(slot_id, token_offset);
                        }
                    }
                }
                SlotResolution::Rebuild => {
                    let cancelled = self.restore_or_rebuild_prefix_u32(
                        &mut gpu,
                        session_id,
                        slot_id,
                        expected_prefix,
                        sampling_params,
                        cancel,
                    )?;
                    if cancelled {
                        return Ok(());
                    }
                }
            }
        }

        self.finish_prefill_chunk_body(
            &mut gpu,
            FinishPrefillCtx {
                session_id,
                slot_id,
                expected_prefix,
                tokens,
                token_offset,
                is_final_chunk,
                sampling_params,
                prefill_dev_out,
                cancel,
            },
        )
    }

    fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            let item = &items[0];
            let step_idx = {
                let mut cat = self.write_catalog()?;
                if item.slot_id.is_some() || !item.page_table.is_empty() {
                    let b = SessionPhysicalBinding { slot_id: item.slot_id, page_table: item.page_table.clone() };
                    cat.bind_session_physical(&item.session_id, &b, &[]);
                }
                cat.active_slots
                    .get(&item.session_id)
                    .map(|c| {
                        c.token_history
                            .len()
                            .saturating_sub(c.prompt_len)
                            .saturating_add(usize::from(c.first_token_emitted && c.has_pending))
                    })
                    .unwrap_or(0)
            };
            let res = self.decode_single_session_with_meta(
                &item.session_id,
                step_idx,
                item.max_tokens,
                item.sampling,
                item.max_burst,
            )?;
            return Ok(vec![res]);
        }

        struct ActiveBatchEntry {
            orig_idx: usize,
            session_id: String,
            slot_id: u32,
            page_table: Vec<u32>,
            emit_tok: i64,
            emit_logprob: Option<TokenLogprob>,
            pos: usize,
            emitted_idx: usize,
            max_tokens: usize,
            max_burst: usize,
            active_seed: u64,
            mrope_pos_delta: i32,
            sampling_params: SamplingParams,
            step_fill_sampling: SamplingParams,
        }

        let mut results: Vec<Option<BatchDecodeResult>> = vec![None; items.len()];
        let mut active: Vec<ActiveBatchEntry> = Vec::with_capacity(items.len());

        {
            let mut cat = self.write_catalog()?;
            for (orig_idx, item) in items.iter().enumerate() {
                if item.slot_id.is_some() || !item.page_table.is_empty() {
                    let b = SessionPhysicalBinding { slot_id: item.slot_id, page_table: item.page_table.clone() };
                    cat.bind_session_physical(&item.session_id, &b, &[]);
                }
                let (
                    slot_id,
                    page_table,
                    emit_tok,
                    emit_logprob,
                    pos,
                    emitted_idx,
                    first_emitted,
                    active_seed,
                    mrope_pos_delta,
                ) = {
                    let cur = cat.active_slots.get_mut(&item.session_id).ok_or_else(|| {
                        ServeError::Backend(format!("decode_batch called for unknown session `{}`", item.session_id))
                    })?;
                    if !cur.has_pending {
                        return Err(ServeError::Backend(format!(
                            "decode_batch called for session `{}` without a pending token from prefill",
                            item.session_id
                        )));
                    }
                    let pos = cur.token_history.len();
                    let emitted_idx =
                        pos.saturating_sub(cur.prompt_len).saturating_add(usize::from(cur.first_token_emitted));
                    (
                        cur.slot_id.max(1),
                        cur.page_table.clone(),
                        cur.pending_token,
                        cur.pending_logprob.take(),
                        pos,
                        emitted_idx,
                        cur.first_token_emitted,
                        cur.active_seed,
                        cur.mrope_pos_delta,
                    )
                };

                let sampling_params = SamplingParams::try_from_serve_request(item.sampling, active_seed)
                    .map_err(|e| ServeError::Http(e.to_string()))?;

                if !first_emitted && self.prefill_prog.is_some() {
                    let tok_u32 = emit_tok.max(0) as u32;
                    let finish_reason = self.check_token_finish(tok_u32, emitted_idx, item.max_tokens, sampling_params);
                    if let Some(cur) = cat.active_slots.get_mut(&item.session_id) {
                        cur.first_token_emitted = true;
                        if finish_reason.is_some() {
                            cur.token_history.push(emit_tok);
                            cur.has_pending = false;
                        }
                    }
                    let text = self.decode_token_text(&mut cat, &item.session_id, tok_u32, finish_reason)?;
                    results[orig_idx] = Some(BatchDecodeResult {
                        session_id: item.session_id.clone(),
                        outputs: vec![DecodeStepOutput {
                            token_id: tok_u32,
                            text,
                            finish_reason,
                            logprob: emit_logprob,
                        }],
                        exec_meta: DecodeExecutionMeta {
                            gpu_launched: false,
                            is_speculative: false,
                            spec_accepted_tokens: 0,
                            step_trace: None,
                        },
                    });
                    continue;
                }

                let step_fill_sampling = SamplingParams {
                    seed: active_seed.wrapping_add((if first_emitted { emitted_idx } else { emitted_idx + 1 }) as u64),
                    ..sampling_params
                };
                active.push(ActiveBatchEntry {
                    orig_idx,
                    session_id: item.session_id.clone(),
                    slot_id,
                    page_table,
                    emit_tok,
                    emit_logprob,
                    pos,
                    emitted_idx,
                    max_tokens: item.max_tokens,
                    max_burst: item.max_burst.max(1),
                    active_seed,
                    mrope_pos_delta,
                    sampling_params,
                    step_fill_sampling,
                });
            }
        }

        if !active.is_empty() {
            let mut gpu = self.lock_gpu()?;
            let batch_b = active.len();
            for entry in &active {
                self.ensure_slot_resident(&mut gpu, &entry.session_id, entry.sampling_params)?;
            }
            // Refresh live slot/page_table/mrope metadata AFTER `ensure_slot_resident` (in case
            // a cold snapshot restore updated `slot_id`, `page_table`, or `mrope_pos_delta`).
            {
                let cat = self.read_catalog()?;
                for entry in &mut active {
                    if let Some(c) = cat.active_slots.get(&entry.session_id) {
                        entry.slot_id = c.slot_id.max(1);
                        entry.page_table = c.page_table.clone();
                        entry.mrope_pos_delta = c.mrope_pos_delta;
                    }
                }
            }

            let kv_page_tokens = self
                .kv_states
                .iter()
                .filter_map(|sname| self.protocol.state_info(sname).and_then(|info| info.page_tokens))
                .filter(|&pt| pt > 0)
                .min()
                .unwrap_or(0) as usize;
            let spec_probe: Vec<SpecStepQuery> = {
                let cat = self.read_catalog()?;
                active
                    .iter()
                    .map(|e| {
                        let live_pt_len =
                            cat.active_slots.get(&e.session_id).map_or(e.page_table.len(), |c| c.page_table.len());
                        let avail_kv =
                            (live_pt_len > 0 && kv_page_tokens > 0).then(|| live_pt_len.saturating_mul(kv_page_tokens));
                        SpecStepQuery {
                            pos: e.pos,
                            remaining_max_tokens: e.max_tokens.saturating_sub(e.emitted_idx),
                            requested_draft_tokens: e.max_burst,
                            sampling: e.sampling_params,
                            slot_id: e.slot_id,
                            available_kv_tokens: avail_kv,
                        }
                    })
                    .collect()
            };
            let batch_spec_step = self.select_spec_decode_step_for_batch(gpu.engine.memory(), &spec_probe)?;

            if let Some(spec_step) = batch_spec_step {
                let ngram_w = gpu.fill_plan.ngram_width().max(16);
                let mut batch_tails = std::mem::take(&mut gpu.batch_ngram_tails);
                batch_tails.resize_with(batch_b, Vec::new);
                let mut live_meta: Vec<(u32, i32, Vec<u32>)> = Vec::with_capacity(batch_b);
                {
                    let cat = self.read_catalog()?;
                    for (i, e) in active.iter().enumerate() {
                        batch_tails[i].clear();
                        if let Some(c) = cat.active_slots.get(&e.session_id) {
                            let take = c.token_history.len().min(ngram_w);
                            batch_tails[i].extend_from_slice(&c.token_history[c.token_history.len() - take..]);
                            live_meta.push((c.slot_id.max(1), c.mrope_pos_delta, c.page_table.clone()));
                        } else {
                            live_meta.push((e.slot_id, e.mrope_pos_delta, e.page_table.clone()));
                        }
                    }
                }

                let (spec_res, mut batch_spec_trace) = {
                    let gpu_ref: &mut GpuExecState = &mut gpu;
                    gpu_ref.engine.reset_cancel();
                    let (trace_t0, graph_before) = if self.trace_enabled {
                        (Some(Instant::now()), gpu_ref.engine.stats().graph_launches)
                    } else {
                        (None, 0)
                    };
                    let round_entries: Vec<SpecBatchRoundEntry<'_>> = active
                        .iter()
                        .enumerate()
                        .map(|(i, e)| SpecBatchRoundEntry {
                            base_pos: e.pos,
                            seed_token: e.emit_tok,
                            history_before: &batch_tails[i],
                            sampling: e.step_fill_sampling,
                            slot_id: live_meta[i].0,
                            page_table: &live_meta[i].2,
                            mrope_pos_delta: live_meta[i].1,
                        })
                        .collect();
                    match spec_step.execute_round_ragged_batch(
                        &mut gpu_ref.engine,
                        &self.manifest,
                        Some(&self.protocol),
                        &mut gpu_ref.fill_plan,
                        &round_entries,
                    ) {
                        Ok(r) => {
                            let st = trace_t0.map(|t0| {
                                let dur_ns = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                                let graph_used = gpu_ref.engine.stats().graph_launches > graph_before;
                                let max_kv = active
                                    .iter()
                                    .map(|e| (e.pos + spec_step.block_k) as u64)
                                    .max()
                                    .unwrap_or(spec_step.block_k as u64);
                                let spec_vars = build_step_vars_for_program(
                                    &self.manifest,
                                    Some(&self.protocol),
                                    Some(&spec_step.spec_prog),
                                    (spec_step.block_k * batch_b) as u64,
                                    batch_b as u64,
                                    max_kv,
                                );
                                let avg_acc = (r.per_seq_accepted.iter().map(|v| v.len().max(1)).sum::<usize>()
                                    / batch_b.max(1)) as i32;
                                self.capture_step_trace(
                                    &gpu_ref.engine,
                                    &spec_step.spec_prog,
                                    spec_step.block_k as u64,
                                    batch_b as u64,
                                    max_kv,
                                    &spec_vars,
                                    graph_used,
                                    dur_ns,
                                    avg_acc.max(1),
                                )
                            });
                            (r, st)
                        }
                        Err(e) => {
                            gpu_ref.batch_ngram_tails = batch_tails;
                            if let Ok(mut cat) = self.write_catalog() {
                                for entry in &active {
                                    cat.invalidate_slot(entry.slot_id);
                                }
                            }
                            return Err(ServeError::Backend(e));
                        }
                    }
                };
                gpu.batch_ngram_tails = batch_tails;
                drop(gpu);

                let mut cat = self.write_catalog()?;
                let emit_new = self.prefill_prog.is_some();
                let is_pure_kv = cat.is_pure_kv;
                for (entry, accepted) in active.into_iter().zip(spec_res.per_seq_accepted) {
                    let n_acc = accepted.len().max(1);
                    let exec_meta = DecodeExecutionMeta {
                        gpu_launched: true,
                        is_speculative: true,
                        spec_accepted_tokens: n_acc as u32,
                        step_trace: batch_spec_trace.take(),
                    };
                    let mut outputs = Vec::with_capacity(n_acc);
                    let mut hit_terminal = false;
                    let mut emitted_accepted = 0usize;
                    if emit_new {
                        for (k, &tok) in accepted.iter().take(n_acc).enumerate() {
                            let tok_u32 = tok.max(0) as u32;
                            let fr = self.check_token_finish(
                                tok_u32,
                                entry.emitted_idx + k,
                                entry.max_tokens,
                                entry.sampling_params,
                            );
                            let text = self.decode_token_text(&mut cat, &entry.session_id, tok_u32, fr)?;
                            outputs.push(DecodeStepOutput {
                                token_id: tok_u32,
                                text,
                                finish_reason: fr,
                                logprob: None,
                            });
                            emitted_accepted += 1;
                            if fr.is_some() {
                                hit_terminal = true;
                                break;
                            }
                        }
                        let device_overshot = hit_terminal && emitted_accepted < n_acc;
                        let committed_end =
                            if device_overshot { entry.pos + 1 + emitted_accepted } else { entry.pos + n_acc };
                        if let Some(cur) = cat.active_slots.get_mut(&entry.session_id) {
                            cur.token_history.push(entry.emit_tok);
                            let hist_take = if hit_terminal { emitted_accepted } else { n_acc.saturating_sub(1) };
                            for &tok in accepted.iter().take(hist_take) {
                                cur.token_history.push(tok);
                            }
                            if !hit_terminal {
                                cur.resident = true;
                                cur.resident_tokens = entry.pos + n_acc;
                                cur.pending_token = *accepted.last().unwrap_or(&entry.emit_tok);
                                cur.has_pending = true;
                                cur.first_token_emitted = true;
                            } else {
                                cur.resident = true;
                                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { committed_end };
                                cur.has_pending = false;
                                cur.first_token_emitted = false;
                            }
                        }
                        if !hit_terminal {
                            cat.set_slot_valid_tokens(entry.slot_id, entry.pos + n_acc);
                        } else if device_overshot && !is_pure_kv {
                            cat.set_slot_valid_tokens(entry.slot_id, committed_end);
                            cat.prune_checkpoints_after(entry.slot_id, committed_end);
                        } else {
                            cat.set_slot_valid_tokens(entry.slot_id, committed_end);
                        }
                    } else {
                        let tok0_u32 = entry.emit_tok.max(0) as u32;
                        let fr0 = self.check_token_finish(
                            tok0_u32,
                            entry.emitted_idx,
                            entry.max_tokens,
                            entry.sampling_params,
                        );
                        let text0 = self.decode_token_text(&mut cat, &entry.session_id, tok0_u32, fr0)?;
                        outputs.push(DecodeStepOutput {
                            token_id: tok0_u32,
                            text: text0,
                            finish_reason: fr0,
                            logprob: entry.emit_logprob,
                        });
                        if fr0.is_some() {
                            hit_terminal = true;
                        } else {
                            for (k, &tok) in accepted.iter().take(n_acc.saturating_sub(1)).enumerate() {
                                let tok_u32 = tok.max(0) as u32;
                                let fr = self.check_token_finish(
                                    tok_u32,
                                    entry.emitted_idx + 1 + k,
                                    entry.max_tokens,
                                    entry.sampling_params,
                                );
                                let text = self.decode_token_text(&mut cat, &entry.session_id, tok_u32, fr)?;
                                outputs.push(DecodeStepOutput {
                                    token_id: tok_u32,
                                    text,
                                    finish_reason: fr,
                                    logprob: None,
                                });
                                emitted_accepted += 1;
                                if fr.is_some() {
                                    hit_terminal = true;
                                    break;
                                }
                            }
                        }
                        let device_overshot = hit_terminal && emitted_accepted < n_acc.saturating_sub(1);
                        let final_hist_len = entry.pos + 1 + emitted_accepted;
                        if let Some(cur) = cat.active_slots.get_mut(&entry.session_id) {
                            cur.token_history.push(entry.emit_tok);
                            for &tok in accepted.iter().take(emitted_accepted) {
                                cur.token_history.push(tok);
                            }
                            cur.resident = true;
                            if !hit_terminal {
                                cur.resident_tokens = entry.pos + n_acc;
                                cur.pending_token = *accepted.last().unwrap_or(&entry.emit_tok);
                                cur.has_pending = true;
                            } else {
                                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { final_hist_len };
                                cur.has_pending = false;
                            }
                        }
                        if !hit_terminal {
                            cat.set_slot_valid_tokens(entry.slot_id, entry.pos + n_acc);
                        } else if device_overshot && !is_pure_kv {
                            cat.set_slot_valid_tokens(entry.slot_id, final_hist_len);
                            cat.prune_checkpoints_after(entry.slot_id, final_hist_len);
                        } else {
                            cat.set_slot_valid_tokens(entry.slot_id, final_hist_len);
                        }
                    }
                    results[entry.orig_idx] =
                        Some(BatchDecodeResult { session_id: entry.session_id, outputs, exec_meta });
                }
                return Ok(results.into_iter().flatten().collect());
            }

            let logits_layout = self.protocol.logits_layout.unwrap_or(LogitsLayout::PerToken);
            let has_batch_logits_fallback = self.decode_emits_logits
                && self.logits_buf.is_some()
                && (batch_b == 1 || logits_layout != LogitsLayout::SingleRow);

            let step_samplings: Vec<SamplingParams> = active.iter().map(|e| e.step_fill_sampling).collect();
            let dev_out = match (self.decode_prog.as_deref(), self.decode_sampling_caps.as_ref()) {
                (Some(p), Some(caps)) if batch_b == 1 => caps
                    .resolve_output_tokens_buf(
                        &self.manifest,
                        Some(&self.protocol),
                        p,
                        step_samplings[0],
                        has_batch_logits_fallback,
                    )
                    .map_err(ServeError::Http)?,
                (Some(_p), Some(caps))
                    if caps.output_tokens_buf.as_ref().is_some_and(|obuf| {
                        let required_elems =
                            (batch_b - 1).saturating_mul(caps.output_tokens_stride.max(1)).saturating_add(1);
                        self.manifest.buffers.get(obuf).zip(gpu.engine.memory().buffer(obuf)).is_some_and(
                            |(spec, addr)| {
                                crate::engine_load::dtype_elems_for_bytes(spec.dtype, addr.bytes) >= required_elems
                            },
                        )
                    }) && (self.protocol.per_seq_sampling || step_samplings.iter().all(|s| s.is_greedy()))
                        && step_samplings.iter().all(|&sp| caps.fast_supports_device_sampling(sp)) =>
                {
                    caps.output_tokens_buf.clone()
                }
                (Some(p), _) => find_device_output_tokens_buffer_for_batch(
                    &self.manifest,
                    Some(&self.protocol),
                    gpu.engine.memory(),
                    p,
                    &step_samplings,
                    has_batch_logits_fallback,
                )
                .map_err(ServeError::Http)?,
                (None, _) => None,
            };

            let tokens: Vec<i64> = active.iter().map(|e| e.emit_tok).collect();
            let logical_positions: Vec<i32> = active.iter().map(|e| e.pos as i32).collect();
            let any_mrope = active.iter().any(|e| e.mrope_pos_delta != 0);
            let positions_3d: Option<Vec<[i32; 3]>> = any_mrope.then(|| {
                active
                    .iter()
                    .map(|e| {
                        let eff = (e.pos as i32).saturating_add(e.mrope_pos_delta);
                        [eff, eff, eff]
                    })
                    .collect()
            });
            let slots: Vec<i32> = active.iter().map(|e| e.slot_id as i32).collect();
            let seq_lens: Vec<i32> = active.iter().map(|e| (e.pos + 1) as i32).collect();
            let cu_seqlens: Vec<i32> = (0..=batch_b as i32).collect();
            let token_to_seq: Vec<i32> = (0..batch_b as i32).collect();
            let page_table_refs: Vec<&[u32]> = active.iter().map(|e| e.page_table.as_slice()).collect();
            let max_ctx_needed = seq_lens.iter().copied().max().unwrap_or(1) as u64;

            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                self.decode_prog.as_deref(),
                batch_b as u64,
                batch_b as u64,
                max_ctx_needed,
            );

            let ngram_w = gpu.fill_plan.ngram_width();
            let mut batch_tails = std::mem::take(&mut gpu.batch_ngram_tails);
            batch_tails.resize_with(batch_b, Vec::new);
            {
                let cat = self.read_catalog()?;
                for (i, entry) in active.iter().enumerate() {
                    batch_tails[i].clear();
                    if let Some(c) = cat.active_slots.get(&entry.session_id) {
                        let take = c.token_history.len().min(ngram_w);
                        batch_tails[i].extend_from_slice(&c.token_history[c.token_history.len() - take..]);
                    }
                }
            }
            {
                let histories: Vec<HistoryTail<'_>> = active
                    .iter()
                    .enumerate()
                    .map(|(i, e)| HistoryTail {
                        base_pos: e.pos.saturating_sub(batch_tails[i].len()),
                        prefix: &batch_tails[i],
                        extra: &tokens[i..i + 1],
                    })
                    .collect();
                let ragged = RaggedBatchFills {
                    tokens: &tokens,
                    positions: &logical_positions,
                    positions_3d: positions_3d.as_deref(),
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables: &page_table_refs,
                    line_tables: &slots,
                    token_to_seq: &token_to_seq,
                    histories: &histories,
                    samplings: &step_samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: None,
                };
                let gpu_ref: &mut GpuExecState = &mut gpu;
                gpu_ref
                    .fill_plan
                    .stage_ragged_batch_async(&mut gpu_ref.engine, &ragged)
                    .map_err(ServeError::Backend)?;
            }
            gpu.batch_ngram_tails = batch_tails;

            let mut batch_decode_trace = None;
            if let Some(ref decode_prog) = self.decode_prog {
                gpu.engine.reset_cancel();
                let (trace_t0, graph_before) = if self.trace_enabled {
                    (Some(Instant::now()), gpu.engine.stats().graph_launches)
                } else {
                    (None, 0)
                };
                if let Err(e) = gpu.engine.run_program(decode_prog, &vars) {
                    if let Ok(mut cat) = self.write_catalog() {
                        for entry in &active {
                            cat.invalidate_slot(entry.slot_id);
                        }
                    }
                    return Err(ServeError::Backend(e.to_string()));
                }
                if let Some(t0) = trace_t0 {
                    let dur_ns = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                    let graph_used = gpu.engine.stats().graph_launches > graph_before;
                    let max_kv = active.iter().map(|e| (e.pos + 1) as u64).max().unwrap_or(1);
                    batch_decode_trace = Some(self.capture_step_trace(
                        &gpu.engine,
                        decode_prog,
                        1,
                        batch_b as u64,
                        max_kv,
                        &vars,
                        graph_used,
                        dur_ns,
                        1,
                    ));
                }
            }

            {
                let mut cat = self.write_catalog()?;
                for entry in &active {
                    if let Some(cur) = cat.active_slots.get_mut(&entry.session_id) {
                        cur.token_history.push(entry.emit_tok);
                        cur.resident = true;
                        cur.resident_tokens = entry.pos + 1;
                    }
                    cat.set_slot_valid_tokens(entry.slot_id, entry.pos + 1);
                }
            }

            let mut next_tokens_out: Vec<(i64, Option<TokenLogprob>)> = Vec::with_capacity(batch_b);
            if let Some(ref obuf) = dev_out {
                let next_toks = read_device_output_tokens_batch(
                    &self.manifest,
                    Some(&self.protocol),
                    gpu.engine.memory(),
                    obuf,
                    batch_b,
                )
                .map_err(ServeError::Backend)?;
                for next_tok in next_toks {
                    next_tokens_out.push((next_tok, None));
                }
            } else if let Some(ref lbuf) = self.logits_buf {
                if gpu.batch_logits_rows.len() < batch_b {
                    gpu.batch_logits_rows.resize_with(batch_b, Vec::new);
                }
                let row_indices: Vec<usize> = (0..batch_b).collect();
                let gpu_ref: &mut GpuExecState = &mut gpu;
                read_logits_rows_into(
                    &self.manifest,
                    &gpu_ref.engine,
                    lbuf,
                    logits_layout,
                    &row_indices,
                    &mut gpu_ref.batch_logits_rows[..batch_b],
                )
                .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;

                let mut cat = self.write_catalog()?;
                for (i, entry) in active.iter().enumerate() {
                    let (mut rng, prompt_len, hist_len) = cat
                        .active_slots
                        .get(&entry.session_id)
                        .map(|c| (c.rng, c.prompt_len, c.token_history.len()))
                        .unwrap_or_else(|| (Rng::new(entry.active_seed), 0, 0));
                    let p_split = prompt_len.min(hist_len);
                    let sampled = {
                        let hist: &[i64] =
                            cat.active_slots.get(&entry.session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                        let ctx = SamplingContext {
                            prompt_tokens: &hist[..p_split],
                            generated_tokens: &hist[p_split..],
                            eos_token_ids: &self.eos_token_ids,
                        };
                        sample_logits_with_scratch(
                            dtype,
                            &gpu_ref.batch_logits_rows[i],
                            entry.sampling_params,
                            ctx,
                            &mut rng,
                            &mut gpu_ref.sampler_scratch,
                        )
                        .map_err(|e| ServeError::Backend(e.to_string()))?
                    };
                    let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                    if let Some(cur) = cat.active_slots.get_mut(&entry.session_id) {
                        cur.rng = rng;
                    }
                    next_tokens_out.push((sampled.token_id as i64, lp));
                }
            } else {
                for _ in 0..batch_b {
                    next_tokens_out.push((0i64, None));
                }
            }
            drop(gpu);

            let mut cat = self.write_catalog()?;
            let emit_new = self.prefill_prog.is_some();
            for (entry, (next_tok, next_lp)) in active.into_iter().zip(next_tokens_out) {
                let (out_tok, out_lp, carry_lp) =
                    if emit_new { (next_tok, next_lp, None) } else { (entry.emit_tok, entry.emit_logprob, next_lp) };
                let tok_u32 = out_tok.max(0) as u32;
                let finish_reason =
                    self.check_token_finish(tok_u32, entry.emitted_idx, entry.max_tokens, entry.sampling_params);
                if let Some(cur) = cat.active_slots.get_mut(&entry.session_id) {
                    if emit_new && finish_reason.is_some() {
                        cur.token_history.push(next_tok);
                        cur.has_pending = false;
                        cur.first_token_emitted = false;
                        cur.pending_logprob = None;
                    } else {
                        cur.pending_token = next_tok;
                        cur.pending_logprob = carry_lp;
                        cur.has_pending = true;
                        cur.first_token_emitted = emit_new;
                    }
                }
                let text = self.decode_token_text(&mut cat, &entry.session_id, tok_u32, finish_reason)?;
                results[entry.orig_idx] = Some(BatchDecodeResult {
                    session_id: entry.session_id,
                    outputs: vec![DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: out_lp }],
                    exec_meta: DecodeExecutionMeta {
                        gpu_launched: true,
                        is_speculative: false,
                        spec_accepted_tokens: 0,
                        step_trace: batch_decode_trace.take(),
                    },
                });
            }
        }

        Ok(results.into_iter().flatten().collect())
    }

    fn take_last_step_trace(&self) -> Option<StepTraceSample> {
        if !self.trace_enabled {
            return None;
        }
        self.pending_step_traces.lock().ok().and_then(|mut q| q.pop_front())
    }
}

impl EngineServeBackend {
    fn finish_prefill_chunk_body(&self, gpu: &mut GpuExecState, ctx: FinishPrefillCtx<'_>) -> Result<(), ServeError> {
        gpu.chunk_i64_scratch.clear();
        gpu.chunk_i64_scratch.reserve(ctx.tokens.len());
        for &t in ctx.tokens {
            gpu.chunk_i64_scratch.push(i64::from(t));
        }
        let chunk_i64 = std::mem::take(&mut gpu.chunk_i64_scratch);
        let result = self.finish_prefill_chunk_inner(gpu, &ctx, &chunk_i64);
        gpu.chunk_i64_scratch = chunk_i64;
        result
    }

    fn finish_prefill_chunk_inner(
        &self,
        gpu: &mut GpuExecState,
        ctx: &FinishPrefillCtx<'_>,
        chunk_i64: &[i64],
    ) -> Result<(), ServeError> {
        let has_recurrent = !self.per_seq_states.is_empty();
        let total_end = ctx.token_offset + chunk_i64.len();

        let mut splits: BTreeMap<usize, bool> = BTreeMap::new();
        let mut has_pre_think_checkpoint = false;

        if has_recurrent {
            for end_abs in find_anchor_end_offsets(ctx.expected_prefix, ctx.tokens, &self.anchor_token_sequences) {
                if end_abs >= MIN_RECURRENT_CHECKPOINT_TOKENS && end_abs > ctx.token_offset && end_abs <= total_end {
                    splits.insert(end_abs, true);
                }
            }
            if ctx.is_final_chunk {
                if let Some(split_abs) =
                    find_full_prompt_suffix_split(ctx.expected_prefix, ctx.tokens, &self.think_suffix_candidates)
                {
                    if split_abs >= MIN_RECURRENT_CHECKPOINT_TOKENS
                        && split_abs >= ctx.token_offset
                        && split_abs < total_end
                    {
                        splits.entry(split_abs).or_insert(false);
                        has_pre_think_checkpoint = true;
                    } else if split_abs < ctx.token_offset
                        && self.read_catalog()?.has_checkpoint_at(ctx.slot_id, split_abs)
                    {
                        has_pre_think_checkpoint = true;
                    }
                }
            } else if let Some(split_abs) =
                find_full_prompt_suffix_split(ctx.expected_prefix, ctx.tokens, &self.think_boundary_prefixes)
            {
                if split_abs >= MIN_RECURRENT_CHECKPOINT_TOKENS
                    && split_abs >= ctx.token_offset
                    && split_abs < total_end
                {
                    splits.entry(split_abs).or_insert(false);
                }
            }
        }

        let mut cursor_rel = 0usize;
        let mut last_chunk_len = 1usize;

        for (split_abs, is_anchor) in splits {
            let split_rel = split_abs.saturating_sub(ctx.token_offset).min(chunk_i64.len());
            if split_rel > cursor_rel {
                match self.run_prefill_range_for_session(
                    gpu,
                    ctx.session_id,
                    ctx.token_offset + cursor_rel,
                    &chunk_i64[cursor_rel..split_rel],
                    ctx.sampling_params,
                    Some(ctx.cancel),
                )? {
                    PrefillRunOutcome::Cancelled { completed_tokens } => {
                        let done_end = cursor_rel + completed_tokens;
                        let new_res = ctx.token_offset + done_end;
                        let mut cat = self.write_catalog()?;
                        cat.set_slot_valid_tokens(ctx.slot_id, new_res);
                        if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                            cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..done_end]);
                            cur.resident_tokens = new_res;
                            cur.in_prefill = false;
                        }
                        return Ok(());
                    }
                    PrefillRunOutcome::Completed { last_chunk_len: lcl } => {
                        last_chunk_len = lcl;
                        let new_res = ctx.token_offset + split_rel;
                        let mut cat = self.write_catalog()?;
                        cat.set_slot_valid_tokens(ctx.slot_id, new_res);
                        if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                            cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..split_rel]);
                            cur.resident = true;
                            cur.resident_tokens = new_res;
                        }
                        cursor_rel = split_rel;
                    }
                }
            }
            if split_abs > 0 {
                let hist_snap = {
                    let cat = self.read_catalog()?;
                    cat.active_slots.get(ctx.session_id).map(|c| c.token_history.clone()).unwrap_or_default()
                };
                let _ = self.save_recurrent_checkpoint(gpu, ctx.slot_id, hist_snap, is_anchor)?;
            }
        }

        if cursor_rel < chunk_i64.len() {
            match self.run_prefill_range_for_session(
                gpu,
                ctx.session_id,
                ctx.token_offset + cursor_rel,
                &chunk_i64[cursor_rel..],
                ctx.sampling_params,
                Some(ctx.cancel),
            )? {
                PrefillRunOutcome::Cancelled { completed_tokens } => {
                    let done_end = cursor_rel + completed_tokens;
                    let new_res = ctx.token_offset + done_end;
                    let mut cat = self.write_catalog()?;
                    cat.set_slot_valid_tokens(ctx.slot_id, new_res);
                    if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                        cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..done_end]);
                        cur.resident_tokens = new_res;
                        cur.in_prefill = false;
                    }
                    return Ok(());
                }
                PrefillRunOutcome::Completed { last_chunk_len: lcl } => {
                    last_chunk_len = lcl;
                    let mut cat = self.write_catalog()?;
                    cat.set_slot_valid_tokens(ctx.slot_id, total_end);
                    if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                        cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..]);
                        cur.resident = true;
                        cur.resident_tokens = total_end;
                    }
                }
            }
        }

        if ctx.is_final_chunk {
            if has_recurrent
                && total_end >= MIN_RECURRENT_CHECKPOINT_TOKENS
                && !has_pre_think_checkpoint
                && !self.read_catalog()?.has_checkpoint_at(ctx.slot_id, total_end)
            {
                let hist_snap = {
                    let cat = self.read_catalog()?;
                    cat.active_slots.get(ctx.session_id).map(|c| c.token_history.clone()).unwrap_or_default()
                };
                let _ = self.save_recurrent_checkpoint(gpu, ctx.slot_id, hist_snap, false)?;
            }

            {
                let mut cat = self.write_catalog()?;
                if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                    cur.prompt_len = cur.token_history.len();
                    if let Some(ref p3) = cur.positions_3d {
                        cur.mrope_pos_delta = cur.mrope_pos_delta.max(compute_mrope_pos_delta(p3, cur.prompt_len));
                    }
                }
            }

            let (predicted, pending_lp) = if let Some(ref obuf) = ctx.prefill_dev_out {
                let tok = read_int_buffer(&self.manifest, gpu.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
                (tok, None)
            } else if let Some(ref lbuf) = self.logits_buf {
                read_logits_last_row_into(&self.manifest, &gpu.engine, lbuf, last_chunk_len, &mut gpu.logits_row_buf)
                    .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;
                let mut cat = self.write_catalog()?;
                let mut rng = cat
                    .active_slots
                    .get(ctx.session_id)
                    .map(|c| c.rng)
                    .unwrap_or_else(|| Rng::new(ctx.sampling_params.seed));
                let sampled = {
                    let prompt_hist: &[i64] =
                        cat.active_slots.get(ctx.session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    let sctx = SamplingContext {
                        prompt_tokens: prompt_hist,
                        generated_tokens: &[],
                        eos_token_ids: &self.eos_token_ids,
                    };
                    sample_logits_with_scratch(
                        dtype,
                        &gpu.logits_row_buf,
                        ctx.sampling_params,
                        sctx,
                        &mut rng,
                        &mut gpu.sampler_scratch,
                    )
                    .map_err(|e| ServeError::Backend(e.to_string()))?
                };
                if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                    cur.rng = rng;
                }
                let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                (sampled.token_id as i64, lp)
            } else {
                (0i64, None)
            };

            let mut cat = self.write_catalog()?;
            if let Some(cur) = cat.active_slots.get_mut(ctx.session_id) {
                cur.pending_token = predicted;
                cur.pending_logprob = pending_lp;
                cur.has_pending = true;
                cur.first_token_emitted = false;
                cur.in_prefill = false;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{verify, ArenaTier, StateKind};

    fn make_slot(
        slot_id: u32,
        page_table: Vec<u32>,
        tokens: &[i64],
        resident_tokens: usize,
        lru_seq: u64,
    ) -> ActiveSlot {
        ActiveSlot {
            slot_id,
            page_table,
            resident: resident_tokens > 0,
            resident_tokens,
            token_history: tokens.to_vec(),
            prompt_len: tokens.len(),
            positions_3d: None,
            mrope_pos_delta: 0,
            media_tokens: 0,
            vision_fresh_for_next_prefill: false,
            pending_token: 0,
            pending_logprob: None,
            has_pending: false,
            first_token_emitted: false,
            in_prefill: false,
            active_seed: 42,
            rng: Rng::new(42),
            stream_decoder: None,
            last_used_seq: lru_seq,
        }
    }

    fn pab(v: Vec<u8>) -> Arc<PageAlignedBytes> {
        Arc::new(PageAlignedBytes::from(v))
    }

    #[test]
    fn session_store_enforces_lru_dram_eviction_oversized_rejection_and_bounded_sessions() {
        let mut store = SnapshotCatalog::new(200, None, false, false);

        store.active_slots.insert("sess_10".into(), make_slot(1, vec![], &[1, 2, 3], 3, 1));
        store.slot_owners.insert(1, "sess_10".into());
        assert!(store
            .store_carry_only_snapshot("sess_10", 100, || Ok(BTreeMap::from([("carry0".into(), pab(vec![1u8; 100]))])))
            .expect("store sess_10"));

        store.active_slots.insert("sess_2".into(), make_slot(1, vec![], &[4, 5], 2, 2));
        store.slot_owners.insert(1, "sess_2".into());
        assert!(store
            .store_carry_only_snapshot("sess_2", 100, || Ok(BTreeMap::from([("carry0".into(), pab(vec![2u8; 100]))])))
            .expect("store sess_2"));
        assert_eq!(store.dram_snapshot_bytes, 200);

        // Touch "sess_10" so "sess_2" becomes the LRU victim.
        assert!(store.prepare_restore_snapshot_u32("sess_10", Some(&[1, 2, 3]), false).is_some());

        store.active_slots.insert("sess_3".into(), make_slot(1, vec![], &[9], 1, 3));
        store.slot_owners.insert(1, "sess_3".into());
        assert!(store
            .store_carry_only_snapshot("sess_3", 100, || Ok(BTreeMap::from([("carry0".into(), pab(vec![3u8; 100]))])))
            .expect("store sess_3"));
        assert_eq!(store.dram_snapshot_bytes, 200);
        assert!(store.dram_snapshots.contains_key("sess_10"), "recently used sess_10 must survive LRU eviction");
        assert!(!store.dram_snapshots.contains_key("sess_2"), "LRU sess_2 must be evicted first");
        assert!(store.dram_snapshots.contains_key("sess_3"));

        // Over-budget snapshot rejected fail-closed without evicting.
        store.active_slots.insert("sess_big".into(), make_slot(1, vec![], &[7, 8], 2, 4));
        store.slot_owners.insert(1, "sess_big".into());
        let stored_d = store
            .store_carry_only_snapshot("sess_big", 250, || {
                panic!("reader must not run when snapshot exceeds total budget")
            })
            .expect("over-budget skip");
        assert!(!stored_d);
        assert_eq!(store.dram_snapshot_bytes, 200);

        store.release_session("sess_10");
        assert!(!store.active_slots.contains_key("sess_10"));
        assert!(!store.dram_snapshots.contains_key("sess_10"));
        assert_eq!(store.dram_snapshot_bytes, 100);
    }

    #[test]
    fn device_state_store_skips_dead_carry_snapshots_and_uses_ram_budget_lru_checkpoints() {
        let ledger = RamBudgetLedger::new(100);
        let mut store = SnapshotCatalog::new(100, Some(Arc::clone(&ledger)), true, false);
        store.active_slots.insert("s1".into(), make_slot(1, vec![0], &[1, 2, 3, 4, 5, 6, 7], 7, 1));
        store.slot_owners.insert(1, "s1".into());
        store.set_slot_valid_tokens(1, 7);

        let snap_stored = store
            .store_carry_only_snapshot("s1", 16, || panic!("must not snapshot dead carry on device-state model"))
            .expect("skip dead carry");
        assert!(!snap_stored);
        assert_eq!(store.dram_snapshot_bytes, 0);

        for len in 1..=6 {
            let hist: Vec<i64> = (1..=len as i64).collect();
            assert!(store.store_checkpoint(
                1,
                hist,
                BTreeMap::from([("gdn".into(), pab(vec![len as u8; 15]))]),
                BTreeMap::new(),
                15,
                false,
            ));
        }
        assert_eq!(store.checkpoints.len(), 6);
        assert_eq!(ledger.used_bytes(), 90);

        assert!(store.find_checkpoint_for_rewind_u32(1, &[1]).is_some());

        assert!(store.store_checkpoint(
            1,
            vec![1, 2, 3, 4, 5, 6, 7],
            BTreeMap::from([("gdn".into(), pab(vec![7u8; 15]))]),
            BTreeMap::new(),
            15,
            false,
        ));
        assert_eq!(ledger.used_bytes(), 90);
        assert!(store.find_checkpoint_for_rewind_u32(1, &[1]).is_some(), "touched checkpoint len=1 must survive LRU");
        assert!(store.find_checkpoint_for_rewind_u32(1, &[1, 2]).is_none(), "LRU checkpoint len=2 must be evicted");

        store.clear_checkpoints();
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn multi_slot_state_isolation_compaction_and_selective_vmm_shrink() {
        let mut store = SnapshotCatalog::new(1024, None, true, true);

        // Bind 3 concurrent sessions to distinct slots (1, 2, 3) sharing prefix pages [0, 1].
        store.bind_session_physical("A", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2] }, &[]);
        store.bind_session_physical("B", &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1, 5] }, &[]);
        store.bind_session_physical("C", &SessionPhysicalBinding { slot_id: Some(3), page_table: vec![0, 1, 6] }, &[]);

        for (sid, suffix) in [("A", 100i64), ("B", 200), ("C", 300)] {
            let s = store.active_slots.get_mut(sid).unwrap();
            s.token_history = vec![10, 20, 30, suffix];
            s.resident = true;
            s.resident_tokens = 4;
        }
        assert_eq!(store.slot_owners.len(), 3);

        // Detaching session A leaves B and C 100% resident and untouched!
        store.detach_session_from_vram("A");
        assert!(!store.active_slots["A"].resident);
        assert!(store.active_slots["B"].resident && store.active_slots["B"].resident_tokens == 4);
        assert!(store.active_slots["C"].resident && store.active_slots["C"].resident_tokens == 4);

        // Compact high pages (5 -> 2, 6 -> 3) and high slot (3 -> 1), then shrink tail above page 4 / slot 3!
        store.remap_kv_pages(&[(5, 2), (6, 3)]);
        store.remap_slot("C", 3, 1);
        assert_eq!(store.active_slots["B"].page_table, vec![0, 1, 2]);
        assert_eq!(store.active_slots["C"].page_table, vec![0, 1, 3]);
        assert_eq!(store.active_slots["C"].slot_id, 1);

        // Shrink KV tail to 4 surviving pages (`0..4`) and GDN tail to 3 surviving slots (`0..3`):
        // BOTH compacted sessions B and C MUST survive intact!
        store.invalidate_kv_pages_above(4);
        store.invalidate_slots_at_or_above(3);
        assert!(store.active_slots["B"].resident, "compacted session B must survive KV/GDN tail shrink");
        assert!(store.active_slots["C"].resident, "compacted session C must survive KV/GDN tail shrink");

        // Shrinking below page 3 invalidates ONLY session C (page 3), leaving B (pages 0, 1, 2) alive!
        store.invalidate_kv_pages_above(3);
        assert!(store.active_slots["B"].resident, "session B within surviving pages 0..3 must remain alive");
        assert!(!store.active_slots["C"].resident, "session C with unmapped page 3 must be invalidated");
    }

    #[test]
    fn per_session_snapshot_serialization_checksum_atomic_spill_and_lru_eviction() {
        let ledger = RamBudgetLedger::new(2048);
        let mut store = SnapshotCatalog::new(1024, Some(Arc::clone(&ledger)), true, false);

        let snap_a = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![0x11u8; 256]))]),
            kv_page_count: 2,
            kv_page_tokens: 2,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), pab(vec![0x22u8; 128]))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: vec![1, 2, 3, 4],
            prompt_len: 3,
            positions_3d: Some(MropePositions::FullPrompt(vec![[0, 0, 0], [1, 0, 1], [1, 1, 0], [2, 2, 2]])),
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 384,
            last_used_seq: 0,
            _budget_guard: None,
        };

        // Roundtrip streaming O_DIRECT serialization + atomic write + checksum validation.
        let dir = std::env::temp_dir();
        let spill_path = dir.join(format!("kaze-edge-snap-roundtrip-{}.spill", std::process::id()));
        spill_session_snapshot_odirect(&spill_path, &snap_a).expect("streaming O_DIRECT spill");
        assert!(spill_path.exists());
        let (decoded, _) = restore_session_snapshot_odirect(&spill_path).expect("streaming O_DIRECT restore");
        assert_eq!(decoded.kv_page_count, 2);
        assert_eq!(decoded.kv_pages["kv_cache"].as_slice(), &vec![0x11u8; 256]);
        assert_eq!(decoded.per_seq_slots["gdn_rec"].as_slice(), &vec![0x22u8; 128]);
        assert_eq!(decoded.token_history, vec![1, 2, 3, 4]);
        assert_eq!(decoded.prompt_len, 3);
        assert_eq!(decoded.positions_3d, snap_a.positions_3d);
        assert!(decoded.covers_full_sequence_state);

        // Single-bit interior corruption MUST fail closed on checksum!
        let mut raw_corrupt = std::fs::read(&spill_path).expect("read spill for tamper test");
        let mid = raw_corrupt.len() / 2;
        raw_corrupt[mid] ^= 0x01;
        std::fs::write(&spill_path, &raw_corrupt).expect("write tampered spill");
        assert!(restore_session_snapshot_odirect(&spill_path).is_err(), "corrupted spill snapshot must fail checksum");
        let _ = std::fs::remove_file(&spill_path);

        // Verify budgeted LRU eviction across per-session device snapshots (`dram_budget_bytes = 1024`).
        assert!(store.insert_dram_snapshot("A", decoded));
        assert_eq!(store.dram_snapshot_bytes, 384);
        assert_eq!(ledger.used_bytes(), 384);
        assert_eq!(store.reusable_prefix_len("A", &[1, 2, 3, 4, 5]), 4);
        // Anonymous session "Z" with matching token prefix adopts cold DRAM donor "A";
        // an unrelated prompt still gets 0.
        assert_eq!(store.reusable_prefix_len("Z", &[1, 2, 3, 4, 5]), 4);
        assert_eq!(store.reusable_prefix_len("Z", &[9, 9, 9, 9]), 0);

        let make_snap = |fill: u8, sz: usize| DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![fill; sz]))]),
            kv_page_count: 1,
            kv_page_tokens: 2,
            per_seq_slots: BTreeMap::new(),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: vec![10, 20],
            prompt_len: 2,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: sz as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };
        assert!(store.insert_dram_snapshot("B", make_snap(0x33, 512)));
        assert_eq!(store.dram_snapshot_bytes, 896);
        // Touch "A" via prepare_restore_snapshot_u32 so "B" is now LRU!
        assert!(store.prepare_restore_snapshot_u32("A", Some(&[1, 2, 3, 4]), false).is_some());
        // Inserting "C" (512 B) -> 896 + 512 > 1024 -> MUST evict LRU "B" and KEEP "A"!
        assert!(store.insert_dram_snapshot("C", make_snap(0x44, 512)));
        assert!(store.dram_snapshots.contains_key("A"), "recently touched A must survive LRU");
        assert!(!store.dram_snapshots.contains_key("B"), "LRU B must be evicted");
        assert!(store.dram_snapshots.contains_key("C"));
        assert_eq!(store.dram_snapshot_bytes, 896);
        assert_eq!(ledger.used_bytes(), 896);
    }

    #[test]
    fn vlm_media_grid_3d_mrope_positions_and_png_header_probe_work() {
        // Minimal 28x42 PNG header (IHDR: width=28 -> gw=2, height=42 -> gh=3 => 6 visual tokens).
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, b'I', b'H', b'D', b'R'];
        png.extend_from_slice(&28u32.to_be_bytes());
        png.extend_from_slice(&42u32.to_be_bytes());
        assert_eq!(parse_image_dimensions(&png), Some((28, 42)));

        let att = MediaAttachment { content_hash: 0xABCD, mime_type: "image/png".into(), data: png.clone() };
        let (pix, grid, mtoks, pos3d_opt) = build_vision_media_inputs(&[att], 64, 3, 14, true);
        assert_eq!(pix, png);
        assert_eq!(grid, vec![1, 3, 2]);
        assert_eq!(mtoks, 6);
        let pos3d = pos3d_opt.expect("3D mRoPE coordinates generated");
        assert_eq!(pos3d, vec![[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 2, 0], [0, 2, 1]]);

        // Align 2 visual coords inside a 4-token chunk (`text, media, media, text`) via explicit `VisionSpan`.
        let vision_p3 = MropePositions::VisionSpan { coords: vec![[0, 0, 0], [0, 0, 1]], max_applied_coord: 0 };
        let aligned = build_chunk_positions_3d(&vision_p3, 10, 4, Some(&[0, 1, 1, 0]), 0, 0);
        assert_eq!(aligned, vec![[10, 10, 10], [11, 0, 0], [12, 0, 1], [13, 13, 13]]);
        // Non-zero prior turn `pos_delta` shifts subsequent turn coordinates monotonically without stepping backward.
        let aligned_turn2 = build_chunk_positions_3d(&vision_p3, 10, 4, Some(&[0, 1, 1, 0]), 0, 5);
        assert_eq!(aligned_turn2, vec![[15, 15, 15], [16, 0, 0], [17, 0, 1], [18, 18, 18]]);
        // Even when `vision_coords.len() >= abs_start + slice_len`, `VisionSpan` MUST NOT be misread as `FullPrompt`!
        let vision_p3_large = MropePositions::VisionSpan { coords: pos3d, max_applied_coord: 13 };
        let aligned0 = build_chunk_positions_3d(&vision_p3_large, 0, 3, Some(&[0, 1, 0]), 0, 0);
        assert_eq!(aligned0, vec![[0, 0, 0], [1, 0, 0], [2, 2, 2]]);
        assert_eq!(compute_mrope_pos_delta(&vision_p3_large, 4), 10);

        // Full-prompt explicit `positions_3d` slices directly by `[abs_start..abs_start + slice_len]`.
        let full_p3 = MropePositions::FullPrompt(vec![[0, 0, 0], [1, 2, 3], [4, 5, 6], [7, 7, 7]]);
        assert_eq!(build_chunk_positions_3d(&full_p3, 1, 2, None, 0, 0), vec![[1, 2, 3], [4, 5, 6]]);
        assert_eq!(compute_mrope_pos_delta(&full_p3, 4), 4);

        // `mark_restored` preserves freshly staged Turn-2 `VisionSpan` while restoring Turn-1 `mrope_pos_delta`.
        let mut cat = SnapshotCatalog::new(1024, None, true, true);
        let cur = cat.ensure_slot_entry("mm_s", 42, None);
        cur.positions_3d = Some(vision_p3.clone());
        cur.media_tokens = 2;
        cur.vision_fresh_for_next_prefill = true;
        cat.mark_restored(
            "mm_s",
            MarkRestoredParams {
                slot_id: 1,
                page_table: vec![0],
                restored_tokens: vec![1, 2, 3],
                prompt_len: 3,
                positions_3d: None,
                mrope_pos_delta: 7,
            },
        );
        let restored = &cat.active_slots["mm_s"];
        assert!(matches!(restored.positions_3d, Some(MropePositions::VisionSpan { .. })));
        assert_eq!(restored.media_tokens, 2);
        assert_eq!(restored.mrope_pos_delta, 7);
    }

    #[test]
    fn generation_truncation_fixes_history_and_preserves_pure_kv_and_recurrent_checkpoints() {
        let mut kv_store = SnapshotCatalog::new(1024, None, true, true);
        let hist: Vec<i64> = (0..1004).collect();
        kv_store.active_slots.insert("s1".into(), make_slot(1, vec![0], &hist, 1004, 1));
        kv_store.slot_owners.insert(1, "s1".into());
        kv_store.set_slot_valid_tokens(1, 1004);

        kv_store.on_generation_truncated("s1", 2);
        assert_eq!(kv_store.active_slots["s1"].token_history.len(), 1002);
        assert_eq!(kv_store.active_slots["s1"].resident_tokens, 1002);
        let probe: Vec<u32> = (0..1002).map(|i| i as u32).collect();
        assert_eq!(kv_store.reusable_prefix_len("anon_t2", &probe), 1002);

        let mut rec_store = SnapshotCatalog::new(1024, None, true, false);
        rec_store.active_slots.insert("r1".into(), make_slot(1, vec![0], &hist, 1004, 1));
        rec_store.slot_owners.insert(1, "r1".into());
        rec_store.set_slot_valid_tokens(1, 1004);
        assert!(rec_store.store_checkpoint(
            1,
            (0..998).collect(),
            BTreeMap::from([("gdn".into(), pab(vec![0xCC; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        assert!(rec_store.store_checkpoint(
            1,
            (0..1003).collect(),
            BTreeMap::from([("gdn".into(), pab(vec![0xDD; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));

        rec_store.on_generation_truncated("r1", 2);
        assert_eq!(rec_store.active_slots["r1"].token_history.len(), 1002);
        assert_eq!(rec_store.active_slots["r1"].resident_tokens, 0);
        assert_eq!(rec_store.slot_valid_tokens(1), 1002);
        assert_eq!(rec_store.checkpoints.len(), 1);
        let probe_998: Vec<u32> = (0..998).map(|i| i as u32).collect();
        assert_eq!(rec_store.reusable_prefix_len("anon_r2", &probe_998), 998);
        assert!(rec_store.find_checkpoint_for_rewind_u32(1, &probe_998).is_some());
    }

    #[test]
    fn check_token_finish_never_stops_on_tool_call_end_and_honors_ignore_eos_and_min_tokens() {
        let eos = [2u32];
        let tool_end = 99u32;
        let default_p = SamplingParams::default();

        assert_eq!(check_token_finish_inner(&eos, tool_end, 0, 10, default_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 0, 10, default_p), Some(FinishReason::Stop));

        let ignore_eos_p = SamplingParams { ignore_eos: true, ..Default::default() };
        assert_eq!(check_token_finish_inner(&eos, 2, 0, 10, ignore_eos_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 9, 10, ignore_eos_p), Some(FinishReason::Length));

        let min_tok_p = SamplingParams { min_tokens: 3, ..Default::default() };
        assert_eq!(check_token_finish_inner(&eos, 2, 0, 10, min_tok_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 2, 10, min_tok_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 3, 10, min_tok_p), Some(FinishReason::Stop));
    }

    #[test]
    fn chunk_straddling_think_suffix_anchor_offsets_and_slot_slice_work() {
        let think_full = vec![vec![100u32, 101]];
        let think_prefix = vec![vec![100u32]];

        assert_eq!(find_full_prompt_suffix_split(&[], &[10, 20, 30, 100], &think_prefix), Some(3));
        assert_eq!(find_full_prompt_suffix_split(&[10, 20, 30, 100], &[101], &think_full), Some(3));

        let anchors = vec![vec![50u32, 51]];
        assert_eq!(find_anchor_end_offsets(&[1, 2, 3, 50], &[51, 9, 50, 51], &anchors), vec![5, 8]);

        let bps = 64 * 1024 * 1024u64;
        let info = StateInfo {
            name: "gdn".into(),
            kind: StateKind::PerSeq,
            dtype: None,
            arena: "elastic".into(),
            arena_tier: ArenaTier::VramVmm,
            device: 0,
            uma_fold: false,
            vmm_chunk_mib: Some(64),
            bytes_per_token: None,
            page_tokens: None,
            min_pages_resolved: None,
            initial_pages_resolved: None,
            max_pages_resolved: None,
            backing_pages_resolved: None,
            bytes_per_seq: Some(bps),
            initial_seqs_resolved: Some(4),
            max_seqs_resolved: Some(8),
            min_bytes: None,
            max_bytes_resolved: None,
            min_bytes_resolved: 0,
            initial_bytes_resolved: 5 * bps,
            max_reserved_bytes_resolved: Some(9 * bps),
            shrink_tail_first: false,
            backing_arena: None,
            spill_arena: None,
            spill_policy: None,
            anchor_tokens: Vec::new(),
        };
        assert_eq!(per_seq_slot_slice(Some(&info), 9 * bps, 1), (bps, bps));
        assert_eq!(per_seq_slot_slice(Some(&info), 9 * bps, 3), (3 * bps, bps));
    }

    #[test]
    fn resolve_seed_generates_distinct_unseeded_and_identical_seeded_values() {
        let counter = AtomicU64::new(1);
        let s1 = resolve_seed_with_counter(0x1234_5678, &counter, None);
        let s2 = resolve_seed_with_counter(0x1234_5678, &counter, None);
        let s3 = resolve_seed_with_counter(0x1234_5678, &counter, None);
        assert_ne!(s1, s2);
        assert_ne!(s2, s3);
        assert_ne!(s1, s3);

        assert_eq!(resolve_seed_with_counter(0x1234_5678, &counter, Some(123)), 123);
        assert_eq!(resolve_seed_with_counter(0x1234_5678, &counter, Some(123)), 123);
    }

    #[test]
    fn spec_decode_selection_respects_max_context_width_and_remaining_tokens() {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "spec-select-test",
            "constants": { "VOCAB": 64 },
            "vars": {
                "t": { "role": "total_tokens", "max": 8, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 1, "graph_mode": "bucket", "buckets": [1] },
                "ctx": { "role": "max_context", "max": 16, "graph_mode": "bucket", "buckets": [16] }
            },
            "arenas": { "vram": { "tier": "vram_static" } },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "out_toks": { "arena": "vram", "kind": "output", "fill": "output_tokens", "dtype": "i32", "shape": ["t"] },
                "out_cnt": { "arena": "vram", "kind": "output", "fill": "accepted_count", "dtype": "i32", "shape": [1] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["t", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_spec": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<f32>", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 1 },
                    "calls": [{ "label": "c0", "op": "op_spec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_toks" }, { "buf": "out_cnt" }, { "buf": "out_logits" }, { "var": "ctx" }] }]
                },
                "spec2": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 2 },
                    "calls": [{ "label": "c0", "op": "op_spec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_toks" }, { "buf": "out_cnt" }, { "buf": "out_logits" }, { "var": "ctx" }] }]
                },
                "spec4": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 4 },
                    "calls": [{ "label": "c0", "op": "op_spec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_toks" }, { "buf": "out_cnt" }, { "buf": "out_logits" }, { "var": "ctx" }] }]
                }
            }
        });
        let m = Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse");
        let ver = verify(&m, None).expect("verify");
        let proto = Protocol::check(&ver).expect("proto");
        let steps = SpecDecodeStep::discover_all(&m, Some(&proto));
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].block_k, 2);
        assert_eq!(steps[1].block_k, 4);

        let greedy = SamplingParams { temperature: 0.0, ..Default::default() };
        assert_eq!(
            select_compatible_spec_step(&m, Some(&proto), &steps, true, &SpecStepQuery::single(10, 8, 4, greedy))
                .unwrap()
                .map(|s| s.block_k),
            Some(4)
        );
        assert_eq!(
            select_compatible_spec_step(&m, Some(&proto), &steps, true, &SpecStepQuery::single(13, 8, 4, greedy))
                .unwrap()
                .map(|s| s.block_k),
            Some(2)
        );
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, &SpecStepQuery::single(15, 8, 4, greedy))
            .unwrap()
            .is_none());
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, &SpecStepQuery::single(4, 1, 4, greedy))
            .unwrap()
            .is_none());
        let stoch = SamplingParams { temperature: 0.8, ..Default::default() };
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, &SpecStepQuery::single(4, 8, 4, stoch))
            .unwrap()
            .is_none());
    }

    #[test]
    fn capabilities_project_multi_slot_batched_decode_demote_and_vision_from_protocol() {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "multi-slot-vlm-cap-test",
            "constants": { "VOCAB": 64 },
            "vars": {
                "t": { "role": "total_tokens", "max": 32, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 8, "graph_mode": "bucket", "buckets": [1, 4, 8] },
                "ctx": { "role": "max_context", "max": 128, "graph_mode": "bucket", "buckets": [128] },
                "nm": { "role": "num_media", "max": 2, "graph_mode": "dynamic" },
                "mt": { "role": "media_tokens", "max": 16, "graph_mode": "dynamic" }
            },
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 0 }
            },
            "states": {
                "kv": { "kind": "paged_tokens", "arena": "elastic", "bytes_per_token": 64, "page_tokens": 16, "min_pages": 0, "initial_pages": 16, "max_pages": 64 },
                "rec": { "kind": "per_seq", "arena": "elastic", "bytes_per_seq": 65536, "initial_seqs": 2, "max_seqs": 4 }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": [3, "t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "in_pix": { "arena": "vram", "kind": "input", "fill": "media_pixels", "dtype": "u8", "shape": [64] },
                "in_grid": { "arena": "vram", "kind": "input", "fill": "media_grid", "dtype": "i32", "shape": ["nm", 3] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["b", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_step": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "inout state", "inout state", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                },
                "op_vision": {
                    "params": ["in buffer<u8>", "in buffer<i32>", "out buffer<f32>", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "kv", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [{ "label": "c0", "op": "op_step", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_logits" }, { "state": "kv" }, { "state": "rec" }, { "var": "ctx" }] }]
                },
                "vision": {
                    "graph": false,
                    "role": "encode_vision",
                    "calls": [{ "label": "v0", "op": "op_vision", "args": [{ "buf": "in_pix" }, { "buf": "in_grid" }, { "buf": "out_logits" }, { "var": "mt" }] }]
                }
            }
        });
        let m = Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse");
        let ver = verify(&m, None).expect("verify");
        let proto = Protocol::check(&ver).expect("proto");
        let caps = EngineServeBackend::capabilities_for_protocol(&proto);
        assert_eq!(caps.max_resident_slots, 4, "per_seq.max_seqs_resolved=4 must clamp num_seqs.max=8");
        assert!(caps.supports_batched_decode);
        assert!(caps.supports_device_state_demote);
        assert!(caps.supports_vision);
    }

    #[test]
    fn spill_file_registry_unlinks_tracked_files_on_drop() {
        let dir = std::env::temp_dir();
        let f1 = dir.join(format!("kaze-edge-spill-reg-1-{}.spill", std::process::id()));
        let f2 = dir.join(format!("kaze-edge-spill-reg-2-{}.spill", std::process::id()));
        std::fs::write(&f1, b"a").expect("write f1");
        std::fs::write(&f2, b"b").expect("write f2");
        {
            let mut reg = SpillFileRegistry::default();
            reg.register("s1", f1.clone());
            reg.register("s2", f2.clone());
            reg.unlink_session("s1");
            assert!(!f1.exists(), "unlink_session must delete session's spill file");
            assert!(f2.exists());
        }
        assert!(!f2.exists(), "Drop must delete all remaining tracked spill files");
    }

    #[test]
    fn nvme_spill_metadata_reusable_prefix_restore_release_and_drop() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let make_snap = |toks: &[i64], kv_len: usize, gdn_len: usize| DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![0x5Au8; kv_len]))]),
            kv_page_count: 1,
            kv_page_tokens: toks.len().max(1),
            per_seq_slots: if gdn_len > 0 {
                BTreeMap::from([("gdn_rec".into(), pab(vec![0xA5u8; gdn_len]))])
            } else {
                BTreeMap::new()
            },
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: toks.to_vec(),
            prompt_len: toks.len(),
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: (kv_len + gdn_len) as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };

        // 1. Hybrid recurrent store (`is_pure_kv = false`): exact prefix match while NVMe-spilled.
        let spill_a = dir.join(format!("kaze-edge-nvme-meta-a-{pid}.spill"));
        let mut hybrid = SnapshotCatalog::new(1024, None, true, false);
        assert!(hybrid.insert_dram_snapshot("sess_a", make_snap(&[10, 20, 30, 40], 256, 128)));
        assert_eq!(hybrid.reusable_prefix_len("sess_a", &[10, 20, 30, 40, 50]), 4);

        // Spill removes from DRAM and records compact `nvme_spills` metadata.
        let extracted = hybrid.remove_snapshot("sess_a").expect("dram snapshot");
        hybrid.record_nvme_spill("sess_a", &extracted, spill_a.clone());
        spill_session_snapshot_odirect(&spill_a, &extracted).expect("write spill_a");
        hybrid.spill_files.register("sess_a", spill_a.clone());

        assert!(hybrid.dram_snapshots.is_empty(), "DRAM snapshot must be cleared on spill");
        assert_eq!(hybrid.dram_snapshot_bytes, 0);
        assert_eq!(hybrid.nvme_spills["sess_a"].kv_bytes, 256);
        assert_eq!(hybrid.nvme_spills["sess_a"].gdn_bytes, 128);
        assert_eq!(hybrid.nvme_spills["sess_a"].spill_path, spill_a);
        assert_eq!(
            hybrid.reusable_prefix_len("sess_a", &[10, 20, 30, 40, 50]),
            4,
            "NvmeSpilled session must report exact reusable prefix length instead of 0"
        );
        assert_eq!(
            hybrid.reusable_prefix_len("sess_a", &[10, 20]),
            0,
            "hybrid recurrent session must require exact full stored prefix"
        );
        assert_eq!(
            hybrid.reusable_prefix_len("other_sess", &[10, 20, 30, 40, 50]),
            4,
            "anonymous session with matching prefix must discover NVMe-spilled donor"
        );
        assert_eq!(
            hybrid.reusable_prefix_len("other_sess", &[99, 98, 97]),
            0,
            "unrelated prompt must not match NVMe-spilled donor"
        );

        // Restore with corrupted/mismatched metadata fails closed; exact restore moves metadata -> DRAM.
        let bad_snap = make_snap(&[10, 20, 30, 40], 128, 128);
        assert!(hybrid.restore_nvme_spill_snapshot("sess_a", &spill_a, bad_snap).is_err());
        assert!(hybrid.nvme_spills.contains_key("sess_a"), "failed restore must preserve donor metadata");

        // Restore cleanly from streaming O_DIRECT spill file.
        let (decoded, _) = restore_session_snapshot_odirect(&spill_a).expect("restore spill_a");
        let should_unlink = hybrid.restore_nvme_spill_snapshot("sess_a", &spill_a, decoded).expect("restore spill_a");
        assert!(should_unlink, "same-session NVMe restore should signal unlink");
        let _ = std::fs::remove_file(&spill_a);
        assert!(!hybrid.nvme_spills.contains_key("sess_a"), "restore must clear nvme_spills metadata");
        assert!(hybrid.dram_snapshots.contains_key("sess_a"));
        assert_eq!(hybrid.reusable_prefix_len("sess_a", &[10, 20, 30, 40, 50]), 4);

        // 2. Pure-KV store (`is_pure_kv = true`): supports LCP prefix match while NVMe-spilled,
        //    plus cleanup on `release_session` and `Drop`.
        let spill_rel = dir.join(format!("kaze-edge-nvme-meta-rel-{pid}.spill"));
        let spill_drop = dir.join(format!("kaze-edge-nvme-meta-drop-{pid}.spill"));
        {
            let mut pure_kv = SnapshotCatalog::new(1024, None, true, true);
            let snap_rel = make_snap(&[1, 2, 3, 4], 128, 0);
            let snap_drop = make_snap(&[5, 6, 7, 8], 128, 0);
            std::fs::write(&spill_rel, b"rel").expect("write spill_rel");
            std::fs::write(&spill_drop, b"drop").expect("write spill_drop");
            pure_kv.record_nvme_spill("sess_rel", &snap_rel, spill_rel.clone());
            pure_kv.record_nvme_spill("sess_drop", &snap_drop, spill_drop.clone());

            assert_eq!(pure_kv.reusable_prefix_len("sess_rel", &[1, 2, 99, 100]), 2);
            pure_kv.release_session("sess_rel");
            assert!(!pure_kv.nvme_spills.contains_key("sess_rel"));
            assert_eq!(pure_kv.reusable_prefix_len("sess_rel", &[1, 2, 3, 4]), 0);
            assert!(!spill_rel.exists(), "release_session must unlink nvme_spills file");
            assert!(spill_drop.exists());
        }
        assert!(!spill_drop.exists(), "Drop of SnapshotCatalog must unlink remaining nvme_spills files");
    }

    #[test]
    fn cold_snapshot_persists_recurrent_checkpoints_and_supports_anonymous_think_rewind() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let spill_path = dir.join(format!("kaze-edge-ckpt-rewind-{pid}.spill"));

        // Construct a 3-page KV snapshot (`page_tokens = 4`, `page_bytes = 32` -> 96 B total)
        // representing 12 tokens `[1..=12]`: tokens `1..=6` precede `<think>`, tokens `7..=12`
        // are `<think>` + answer. Embedded checkpoint at `[1..=6]` carries pre-`<think>` GDN state `0x55`,
        // while terminal GDN state at `[1..=12]` carries `0xFF`.
        let mut kv_bytes = Vec::with_capacity(96);
        kv_bytes.extend_from_slice(&[0xA0u8; 32]); // logical page 0 (tokens 1..=4)
        kv_bytes.extend_from_slice(&[0xA1u8; 32]); // logical page 1 (tokens 5..=8)
        kv_bytes.extend_from_slice(&[0xA2u8; 32]); // logical page 2 (tokens 9..=12)

        let pre_think_cp = SnapshotRecurrentCheckpoint {
            token_history: vec![1, 2, 3, 4, 5, 6],
            per_seq_states: BTreeMap::from([("gdn_rec".into(), pab(vec![0x55u8; 64]))]),
            carry_buffers: BTreeMap::new(),
            is_anchor: true,
        };
        let mut snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(kv_bytes.clone()))]),
            kv_page_count: 3,
            kv_page_tokens: 4,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), pab(vec![0xFFu8; 64]))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: vec![pre_think_cp],
            token_history: (1..=12).collect(),
            prompt_len: 6,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 0,
            last_used_seq: 0,
            _budget_guard: None,
        };
        snap.bytes = snap.payload_bytes();
        assert_eq!(snap.bytes, 96 + 64 + 64);

        // 1. O_DIRECT `.spill` streaming roundtrip preserves `kv_page_tokens` & embedded checkpoints.
        spill_session_snapshot_odirect(&spill_path, &snap).expect("write O_DIRECT spill");
        let (decoded, _) = restore_session_snapshot_odirect(&spill_path).expect("read O_DIRECT spill");
        assert_eq!(decoded.kv_page_count, 3);
        assert_eq!(decoded.kv_page_tokens, 4);
        assert_eq!(decoded.checkpoints.len(), 1);
        assert!(decoded.checkpoints[0].is_anchor);
        assert_eq!(decoded.checkpoints[0].token_history, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(decoded.checkpoints[0].per_seq_states["gdn_rec"].as_slice(), &vec![0x55u8; 64]);

        // 2. DRAM-cold anonymous `<think>`-stripped Turn 2 (`sess_2`) adopts `sess_1`'s embedded
        //    checkpoint, slices ONLY the first 2 KV pages (`ceil(6/4) = 2`), restores `0x55` GDN
        //    state, and leaves donor `sess_1` untouched in DRAM!
        let mut store = SnapshotCatalog::new(4096, None, true, false);
        assert!(store.insert_dram_snapshot("sess_1", decoded));
        assert_eq!(
            store.reusable_prefix_len("sess_2", &[1, 2, 3, 4, 5, 6, 99, 100]),
            6,
            "anonymous sess_2 must discover embedded pre-think checkpoint in DRAM"
        );
        store.set_pending_prefix_hint("sess_2", &[1, 2, 3, 4, 5, 6]);
        let restored_dram =
            store.prepare_restore_snapshot_u32("sess_2", None, true).expect("restore embedded checkpoint from DRAM");
        assert_eq!(restored_dram.token_history, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(restored_dram.kv_page_count, 2, "must slice KV to ceil(6/4)=2 pages, dropping page 2");
        let mut expected_2pages = Vec::with_capacity(64);
        expected_2pages.extend_from_slice(&[0xA0u8; 32]);
        expected_2pages.extend_from_slice(&[0xA1u8; 32]);
        assert_eq!(&restored_dram.kv_pages[0].1[..restored_dram.kv_pages[0].2], expected_2pages.as_slice());
        assert_eq!(
            restored_dram.per_seq_slots[0].1.as_slice(),
            &vec![0x55u8; 64],
            "must restore pre-think checkpoint GDN state"
        );
        assert_eq!(restored_dram.surviving_checkpoints.len(), 1);
        assert!(store.dram_snapshots.contains_key("sess_1"), "donor sess_1 must stay intact after anonymous read");

        // 3. NVMe-spilled anonymous `<think>`-stripped Turn 3 (`sess_3`): discovers checkpoint via
        //    `SpilledSessionMeta.checkpoint_prefixes`, restores non-destructively (`should_unlink = false`),
        //    consumes only `sess_3`'s temporary DRAM staging copy, and unlinks only when donor `sess_1` releases!
        let extracted = store.remove_snapshot("sess_1").expect("extract sess_1");
        store.record_nvme_spill("sess_1", &extracted, spill_path.clone());
        store.spill_files.register("sess_1", spill_path.clone());
        assert_eq!(
            store.reusable_prefix_len("sess_3", &[1, 2, 3, 4, 5, 6, 88]),
            6,
            "anonymous sess_3 must discover embedded pre-think checkpoint while donor is NVMe-spilled"
        );
        let (dec3, _) = restore_session_snapshot_odirect(&spill_path).expect("read donor spill for sess_3");
        let should_unlink =
            store.restore_nvme_spill_snapshot("sess_3", &spill_path, dec3).expect("cross-session NVMe restore");
        assert!(!should_unlink, "cross-session NVMe restore MUST NOT unlink donor's .spill file");
        assert!(spill_path.exists(), "donor .spill file must remain on disk");
        assert!(store.nvme_spills.contains_key("sess_1"), "donor nvme_spills entry must stay tracked");

        store.set_pending_prefix_hint("sess_3", &[1, 2, 3, 4, 5, 6]);
        let restored_nvme =
            store.prepare_restore_snapshot_u32("sess_3", None, true).expect("restore staged NVMe snapshot");
        assert_eq!(restored_nvme.kv_page_count, 2);
        assert_eq!(&restored_nvme.kv_pages[0].1[..restored_nvme.kv_pages[0].2], expected_2pages.as_slice());
        assert_eq!(restored_nvme.per_seq_slots[0].1.as_slice(), &vec![0x55u8; 64]);
        assert!(!store.dram_snapshots.contains_key("sess_3"), "temporary staging copy for sess_3 must be consumed");

        // Donor release cleans up the NVMe spill file cleanly.
        store.release_session("sess_1");
        assert!(!spill_path.exists(), "releasing donor sess_1 must unlink its .spill file");

        // 4. Pure-KV anonymous partial LCP slices only the needed leading page(s).
        let mut pure_kv = SnapshotCatalog::new(4096, None, true, true);
        let pure_snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(kv_bytes))]),
            kv_page_count: 3,
            kv_page_tokens: 4,
            per_seq_slots: BTreeMap::new(),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: (1..=12).collect(),
            prompt_len: 12,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 96,
            last_used_seq: 0,
            _budget_guard: None,
        };
        assert!(pure_kv.insert_dram_snapshot("kv_donor", pure_snap));
        pure_kv.set_pending_prefix_hint("kv_anon", &[1, 2, 3, 4]);
        let restored_kv = pure_kv.prepare_restore_snapshot_u32("kv_anon", None, true).expect("pure-KV anonymous LCP");
        assert_eq!(restored_kv.token_history, vec![1, 2, 3, 4]);
        assert_eq!(restored_kv.kv_page_count, 1);
        assert_eq!(&restored_kv.kv_pages[0].1[..restored_kv.kv_pages[0].2], &vec![0xA0u8; 32]);
        assert!(pure_kv.dram_snapshots.contains_key("kv_donor"));
    }

    #[test]
    fn full_snapshot_restore_discards_legacy_decode_headroom() {
        for geometry in [BTreeMap::new(), BTreeMap::from([("kv".into(), (4, 32))])] {
            let mut store = SnapshotCatalog::new(4096, None, true, true);
            store.kv_state_geometry = geometry;
            let snap = DramSessionSnapshot {
                kv_pages: BTreeMap::from([("kv".into(), pab(vec![0x12; 96]))]),
                kv_page_count: 3,
                kv_page_tokens: 4,
                per_seq_slots: BTreeMap::new(),
                carry_buffers: BTreeMap::new(),
                checkpoints: Vec::new(),
                token_history: vec![1, 2],
                prompt_len: 2,
                positions_3d: None,
                mrope_pos_delta: 0,
                covers_full_sequence_state: true,
                bytes: 96,
                last_used_seq: 0,
                _budget_guard: None,
            };
            assert!(store.insert_dram_snapshot("A", snap));
            let restored = store.prepare_restore_snapshot_u32("A", None, true).unwrap();
            assert_eq!(restored.token_history, [1, 2]);
            assert_eq!(restored.kv_page_count, 1);
            assert_eq!(restored.kv_state_page_counts["kv"], 1);
            assert_eq!(restored.kv_pages[0].2, 32);
        }
    }

    #[test]
    fn live_kv_covers_requires_ownership_and_a_computed_prefix() {
        let mut store = SnapshotCatalog::new(4096, None, true, true);
        let slot = store.ensure_slot_entry("A", 42, None);
        slot.slot_id = 1;
        slot.resident = true;
        slot.resident_tokens = 2;
        slot.token_history = vec![1, 2, 3];
        store.slot_owners.insert(1, "A".into());
        store.set_slot_valid_tokens(1, 2);
        assert!(store.live_kv_covers("A", &[1, 2]));
        assert!(!store.live_kv_covers("A", &[1, 2, 3]));
        assert!(!store.live_kv_covers("A", &[1, 4]));
        store.set_slot_valid_tokens(1, 1);
        assert!(!store.live_kv_covers("A", &[1, 2]));
        store.slot_owners.insert(1, "B".into());
        assert!(!store.live_kv_covers("A", &[1]));
    }

    #[test]
    fn live_reusable_prefix_len_excludes_cold_snapshots_and_multi_paged_kv_slices_per_state() {
        // 1. Live VRAM session A has `[1..=12]` with NO checkpoint at 6, while NVMe-spilled
        //    session B carries a `<think>` checkpoint at `[1..=6]`:
        //    - `reusable_prefix_len` discovers 6 from B,
        //    - `live_reusable_prefix_len` strictly returns 0 (never counts unpromoted cold state),
        //    - `preferred_cold_prefix_donor` pinpoints `"sess_b"`.
        let mut store = SnapshotCatalog::new(8192, None, true, false);
        store.kv_state_geometry.insert("kv_main".into(), (4, 32));
        store.kv_state_geometry.insert("kv_sparse".into(), (8, 16));

        let slot_a = store.ensure_slot_entry("sess_a", 42, None);
        slot_a.slot_id = 1;
        slot_a.resident = true;
        slot_a.resident_tokens = 12;
        slot_a.token_history = (1..=12).collect();
        store.slot_owners.insert(1, "sess_a".into());
        store.set_slot_valid_tokens(1, 12);

        let mut kv_main = Vec::with_capacity(96);
        kv_main.extend_from_slice(&[0x10u8; 32]); // page 0 (tokens 1..=4)
        kv_main.extend_from_slice(&[0x11u8; 32]); // page 1 (tokens 5..=8)
        kv_main.extend_from_slice(&[0x12u8; 32]); // page 2 (tokens 9..=12)

        let mut kv_sparse = Vec::with_capacity(32);
        kv_sparse.extend_from_slice(&[0x20u8; 16]); // page 0 (tokens 1..=8)
        kv_sparse.extend_from_slice(&[0x21u8; 16]); // page 1 (tokens 9..=16)

        let cp6 = SnapshotRecurrentCheckpoint {
            token_history: vec![1, 2, 3, 4, 5, 6],
            per_seq_states: BTreeMap::from([("gdn_rec".into(), pab(vec![0x77u8; 32]))]),
            carry_buffers: BTreeMap::new(),
            is_anchor: true,
        };
        let snap_b = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_main".into(), pab(kv_main)), ("kv_sparse".into(), pab(kv_sparse))]),
            kv_page_count: 3,
            kv_page_tokens: 4,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), pab(vec![0xEEu8; 32]))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: vec![cp6],
            token_history: (1..=12).collect(),
            prompt_len: 6,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 192,
            last_used_seq: 0,
            _budget_guard: None,
        };

        let spill_b = std::env::temp_dir().join(format!("kaze-edge-multi-paged-{}.spill", std::process::id()));
        store.record_nvme_spill("sess_b", &snap_b, spill_b);

        assert_eq!(store.reusable_prefix_len("sess_c", &[1, 2, 3, 4, 5, 6, 99]), 6);
        assert_eq!(
            store.live_reusable_prefix_len("sess_c", &[1, 2, 3, 4, 5, 6, 99]),
            0,
            "live_reusable_prefix_len must ignore unpromoted NVMe checkpoint"
        );
        assert_eq!(store.preferred_cold_prefix_donor("sess_c", &[1, 2, 3, 4, 5, 6]).as_deref(), Some("sess_b"));

        // 2. Multi-`PagedTokens` checkpoint restore slices each KV state independently by its own
        //    `(page_tokens, page_bytes)` geometry (`restore_len = 6`: `kv_main` -> 2 pages = 64 B,
        //    `kv_sparse` -> 1 page = 16 B, NOT 2 pages!), with zero byte copies via `Arc`.
        assert!(store.insert_dram_snapshot("sess_b", snap_b));
        store.set_pending_prefix_hint("sess_c", &[1, 2, 3, 4, 5, 6]);
        let restored = store.prepare_restore_snapshot_u32("sess_c", None, true).expect("restore multi-paged");
        assert_eq!(restored.kv_state_page_counts.get("kv_main").copied(), Some(2));
        assert_eq!(restored.kv_state_page_counts.get("kv_sparse").copied(), Some(1));
        let restored_map: BTreeMap<String, Vec<u8>> =
            restored.kv_pages.into_iter().map(|(k, b, n)| (k, b[..n].to_vec())).collect();
        let mut expected_main = Vec::with_capacity(64);
        expected_main.extend_from_slice(&[0x10u8; 32]);
        expected_main.extend_from_slice(&[0x11u8; 32]);
        assert_eq!(restored_map["kv_main"], expected_main);
        assert_eq!(restored_map["kv_sparse"], vec![0x20u8; 16]);
    }

    #[test]
    fn bind_session_physical_in_place_handoff_preserves_exact_checkpoint_and_cow_boundary() {
        // Hybrid GDN+KV store (`is_pure_kv = false`) with `page_tokens = 16`.
        let mut store = SnapshotCatalog::new(64 * 1024 * 1024, None, true, false);
        store.kv_state_geometry.insert("kv_cache".into(), (16, 1024));

        // Seed Turn 1 (`t1`) resident on slot 1 with 40 tokens (pages `[0, 1, 2]`) plus a `<think>`
        // checkpoint at 24 tokens (covered by pages `[0, 1]` = 32 tokens).
        let t1_hist: Vec<i64> = (1..=40).collect();
        store.bind_session_physical("t1", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2] }, &[]);
        if let Some(s) = store.active_slots.get_mut("t1") {
            s.resident = true;
            s.resident_tokens = 40;
            s.token_history = t1_hist.clone();
        }
        store.set_slot_valid_tokens(1, 40);
        let gen0 = store.slot_generation(1);
        assert!(store.store_checkpoint(
            1,
            (1..=24).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xABu8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));

        // 1. Exact follow-up `t2` adopts `t1`'s slot 1 sharing all 3 pages `[0, 1, 2, 3]`:
        //    MUST inherit `t1`'s live resident history (`ExactAdopt`) without bumping generation!
        store.bind_session_physical(
            "t2",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2, 3] },
            &[],
        );
        assert_eq!(store.slot_generation(1), gen0);
        assert_eq!(store.slot_resident_tokens(1).map(|(sid, toks)| (sid, toks.len())), Some(("t2", 40)));
        let prompt_exact: Vec<u32> = (1..=45).collect();
        assert_eq!(store.live_reusable_prefix_len("t2", &prompt_exact), 40);

        // 2. `<think>`-stripped follow-up `t3` adopts `t2`'s slot 1 keeping `[0, 9]` where page `1`
        //    was CoW-copied to `9` (`cow_copies = &[(1, 9)]`) and tail pages `[2, 3]` were freed:
        //    MUST keep generation unbumped, cap `slot_valid_tokens(1)` to `2 * 16 = 32`, NOT falsely
        //    claim full 40-token GDN residency, and STILL expose the 24-token `<think>` checkpoint!
        store.bind_session_physical(
            "t3",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 9] },
            &[(1, 9)],
        );
        assert_eq!(store.slot_generation(1), gen0, "shared handoff must preserve slot generation for checkpoints");
        assert_eq!(store.slot_valid_tokens(1), 32, "CoW-cloned boundary page 1->9 must count toward valid KV");
        assert!(store.slot_resident_tokens(1).is_none(), "truncated hybrid handoff must not expose stale 40-tok GDN");
        let mut prompt_stripped: Vec<u32> = (1..=24).collect();
        prompt_stripped.extend(900..910);
        assert_eq!(store.live_reusable_prefix_len("t3", &prompt_stripped), 24);
        assert!(store.find_checkpoint_for_rewind_u32(1, &prompt_stripped[..24]).is_some());

        // 3. Unrelated takeover `t4` with disjoint pages `[7, 8]` (zero shared pages):
        //    MUST bump slot generation and clear stale checkpoints on slot 1!
        store.bind_session_physical("t4", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![7, 8] }, &[]);
        assert_ne!(store.slot_generation(1), gen0);
        assert_eq!(store.live_reusable_prefix_len("t4", &prompt_stripped), 0);

        // 4. Adopted `VramIdle` slot compaction (`remap_slot("b", 2 -> 1)` BEFORE `bind_session_physical("b")`)
        //    followed by same-session page-table truncation (`[0, 1, 2]` -> `[0, 1]`):
        //    MUST migrate `a`'s live history onto `b` at slot 1, cap `slot_valid_tokens(1)` to 32,
        //    preserve checkpoint <= 32, and refuse checkpoint > 32 whose page 2 was freed!
        store.bind_session_physical("a", &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1, 2] }, &[]);
        if let Some(s) = store.active_slots.get_mut("a") {
            s.resident = true;
            s.resident_tokens = 48;
            s.token_history = (101..=148).collect();
        }
        store.set_slot_valid_tokens(2, 48);
        assert!(store.store_checkpoint(
            2,
            (101..=124).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x11u8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));
        assert!(store.store_checkpoint(
            2,
            (101..=140).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x22u8; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        let gen2 = store.slot_generation(2);
        store.remap_slot("b", 2, 1);
        assert!(!store.active_slots.contains_key("a"), "adopted donor `a` must migrate cleanly to `b`");
        assert_eq!(store.slot_resident_tokens(1).map(|(sid, toks)| (sid, toks.len())), Some(("b", 48)));
        assert_eq!(store.slot_generation(1), gen2);

        // Same-session trim on `b` frees page 2 (`[0, 1]` covers 32 tokens):
        // checkpoint at 24 stays valid, checkpoint at 40 (> 32) must NOT match!
        store.bind_session_physical("b", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1] }, &[]);
        assert_eq!(store.slot_generation(1), gen2);
        assert_eq!(store.slot_valid_tokens(1), 32);
        assert!(store.slot_resident_tokens(1).is_none());
        let p40: Vec<u32> = (101..=145).collect();
        assert_eq!(store.live_reusable_prefix_len("b", &p40), 24);
    }

    #[test]
    fn bind_session_physical_preserves_checkpoints_across_spec_decode_device_overshot_handoff() {
        // Reproduces speculative decode `device_overshot` on a hybrid GDN+KV model (`is_pure_kv = false`):
        // Turn 1 hits EOS/max_tokens mid-burst, setting `resident = true`, `resident_tokens = 0`,
        // `slot_valid_tokens(1) = 48`, while preserving prompt/pre-`<think>` checkpoints at 24 & 40 tokens.
        let mut store = SnapshotCatalog::new(64 * 1024 * 1024, None, true, false);
        store.kv_state_geometry.insert("kv_cache".into(), (16, 1024));

        store.bind_session_physical(
            "spec_t1",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2] },
            &[],
        );
        if let Some(s) = store.active_slots.get_mut("spec_t1") {
            s.resident = true;
            s.resident_tokens = 0; // speculative `device_overshot` invalidates GPU tip GDN only!
            s.token_history = (1..=48).collect();
        }
        store.set_slot_valid_tokens(1, 48);
        let gen0 = store.slot_generation(1);
        assert!(store.store_checkpoint(
            1,
            (1..=24).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xAAu8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));
        assert!(store.store_checkpoint(
            1,
            (1..=40).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xBBu8; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));

        // 1. Anonymous follow-up `spec_t2` adopts slot 1 in-place sharing all 3 pages `[0, 1, 2, 3]`:
        //    MUST keep `slot_generation(1) == gen0` and `slot_valid_tokens(1) == 48` so the 40-token
        //    prompt checkpoint survives (224K / 512K / Agent sub-second follow-up!), while NEVER
        //    falsely exposing the overshot GPU GDN tip via `slot_resident_tokens(1)`!
        store.bind_session_physical(
            "spec_t2",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2, 3] },
            &[],
        );
        assert_eq!(store.slot_generation(1), gen0, "device_overshot handoff must not wipe slot checkpoints");
        assert_eq!(store.slot_valid_tokens(1), 48);
        assert!(store.slot_resident_tokens(1).is_none(), "must never adopt overshot GPU GDN as exact tip");
        let p45: Vec<u32> = (1..=45).collect();
        assert_eq!(store.live_reusable_prefix_len("spec_t2", &p45), 40);
        assert!(store.live_kv_covers("spec_t2", &p45[..40]));
        assert!(!store.live_kv_covers("spec_t2", &p45));
        let rewound = store.find_checkpoint_for_rewind_u32(1, &p45[..40]).expect("40-tok checkpoint must survive");
        assert_eq!(rewound.per_seq_states[0].1.as_slice(), &vec![0xBBu8; 64]);

        // 2. Same-session trim on `spec_t2` (after another `device_overshot` with `resident = true,
        //    resident_tokens = 0`) releasing page 2 (`[0, 1]` -> 32 tokens): MUST cap
        //    `slot_valid_tokens(1)` to 32, preserving checkpoint at 24 and blocking checkpoint at 40!
        if let Some(s) = store.active_slots.get_mut("spec_t2") {
            s.resident = true;
            s.resident_tokens = 0;
            s.token_history = (1..=48).collect();
        }
        store.bind_session_physical(
            "spec_t2",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1] },
            &[],
        );
        assert_eq!(store.slot_generation(1), gen0);
        assert_eq!(store.slot_valid_tokens(1), 32);
        assert_eq!(store.live_reusable_prefix_len("spec_t2", &p45), 24);

        // 3. Cross-session CoW handoff `[0, 9]` with `cow_copies = &[(1, 9)]` after `device_overshot`
        //    and unrelated takeover `[7, 8]` (zero shared pages -> MUST bump generation!).
        if let Some(s) = store.active_slots.get_mut("spec_t2") {
            s.resident = true;
            s.resident_tokens = 0;
        }
        store.bind_session_physical(
            "spec_t3",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 9] },
            &[(1, 9)],
        );
        assert_eq!(store.slot_generation(1), gen0);
        assert_eq!(store.slot_valid_tokens(1), 32);
        assert_eq!(store.live_reusable_prefix_len("spec_t3", &p45), 24);

        if let Some(s) = store.active_slots.get_mut("spec_t3") {
            s.resident = true;
            s.resident_tokens = 0;
        }
        store.bind_session_physical(
            "unrelated",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![7, 8] },
            &[],
        );
        assert_ne!(store.slot_generation(1), gen0, "disjoint takeover after device_overshot must bump generation");
        assert_eq!(store.live_reusable_prefix_len("unrelated", &p45), 0);

        // 4. Demoting a `device_overshot` hybrid session (`resident = true, resident_tokens = 0`)
        //    via `plan_snapshot_capture` MUST promote the longest valid checkpoint (`<= slot_valid`)
        //    zero-copy as the snapshot tip instead of capturing overshot GPU GDN, and return `None`
        //    when no valid checkpoint exists!
        store.bind_session_physical(
            "ov_demote",
            &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1] },
            &[],
        );
        if let Some(s) = store.active_slots.get_mut("ov_demote") {
            s.resident = true;
            s.resident_tokens = 0;
            s.token_history = (1..=36).collect();
            s.prompt_len = 24;
        }
        store.set_slot_valid_tokens(2, 32);
        // No checkpoints yet -> must refuse to snapshot overshot GPU GDN!
        assert!(store.plan_snapshot_capture("ov_demote", 2).is_none());

        let cp16_buf = pab(vec![0x16u8; 64]);
        let cp24_buf = pab(vec![0x24u8; 64]);
        let cp24_ptr = cp24_buf.as_ptr();
        assert!(store.store_checkpoint(
            2,
            (1..=16).collect(),
            BTreeMap::from([("gdn_rec".into(), cp16_buf)]),
            BTreeMap::new(),
            64,
            true,
        ));
        assert!(store.store_checkpoint(
            2,
            (1..=24).collect(),
            BTreeMap::from([("gdn_rec".into(), cp24_buf)]),
            BTreeMap::new(),
            64,
            false,
        ));
        // Checkpoint past `slot_valid_tokens(2) = 32` must be ignored!
        assert!(store.store_checkpoint(
            2,
            (1..=34).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x34u8; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        let plan = store.plan_snapshot_capture("ov_demote", 2).expect("must promote valid checkpoint tip");
        assert_eq!(plan.token_history, (1..=24).collect::<Vec<i64>>());
        assert_eq!(snapshot_kv_page_count(plan.token_history.len(), 16, 4), 2);
        assert_eq!(snapshot_kv_page_count(plan.token_history.len(), 8, 4), 3);
        let (tip_ps, _) = plan.promoted_tip.expect("overshot hybrid session must promote checkpoint tip");
        assert_eq!(tip_ps["gdn_rec"].as_ptr(), cp24_ptr, "promoted tip must share Arc zero-copy");
        assert_eq!(plan.checkpoints.len(), 1);
        assert_eq!(plan.checkpoints[0].token_history, (1..=16).collect::<Vec<i64>>());

        // 5. `invalidate_kv_pages_above` & `invalidate_slots_at_or_above` MUST still invalidate a
        //    checkpoint-only handoff slot (`resident == false`, `slot_valid_tokens > 0`, active
        //    `slot_owners`) when VMM tail shrink unmaps its pages or slot!
        store.bind_session_physical(
            "ov_handoff_kv",
            &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1] },
            &[],
        );
        let gen_s2 = store.slot_generation(2);
        assert!(!store.active_slots["ov_handoff_kv"].resident);
        assert_eq!(store.slot_valid_tokens(2), 32);
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_kv", &p45), 24);
        // Shrink KV to 1 surviving page (`0..1`): unmaps page 1 -> MUST bump slot 2 generation!
        store.invalidate_kv_pages_above(1);
        assert_ne!(store.slot_generation(2), gen_s2, "KV shrink must invalidate checkpoint-only handoff slot");
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_kv", &p45), 0);

        // Same check for `invalidate_slots_at_or_above` on a checkpoint-only handoff slot!
        store.bind_session_physical(
            "ov_slot_src",
            &SessionPhysicalBinding { slot_id: Some(3), page_table: vec![0] },
            &[],
        );
        if let Some(s) = store.active_slots.get_mut("ov_slot_src") {
            s.resident = true;
            s.resident_tokens = 0;
            s.token_history = (1..=16).collect();
        }
        store.set_slot_valid_tokens(3, 16);
        assert!(store.store_checkpoint(
            3,
            (1..=12).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x12u8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));
        let gen_s3 = store.slot_generation(3);
        store.bind_session_physical(
            "ov_handoff_slot",
            &SessionPhysicalBinding { slot_id: Some(3), page_table: vec![0] },
            &[],
        );
        assert!(!store.active_slots["ov_handoff_slot"].resident);
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_slot", &p45), 12);
        store.invalidate_slots_at_or_above(3);
        assert_ne!(store.slot_generation(3), gen_s3, "PerSeq shrink must invalidate checkpoint-only handoff slot");
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_slot", &p45), 0);
    }

    #[test]
    fn warm_buffer_recycler_reuses_prefaulted_slabs_and_respects_ram_budget() {
        let buf_len = PREFAULT_THRESHOLD_BYTES; // 4 MiB
        let ledger = RamBudgetLedger::new((buf_len * 2) as u64);
        let mut store = SnapshotCatalog::new((buf_len * 2) as u64, Some(Arc::clone(&ledger)), true, false);

        // 1. Store a 4 MiB checkpoint and verify `find_checkpoint_for_rewind_u32` shares the
        //    exact underlying `Arc<Vec<u8>>` allocation (zero bytes copied!).
        let slab = store.take_or_alloc_buf(buf_len);
        let orig_ptr = slab.as_ptr();
        assert!(slab.iter().step_by(4096).all(|&b| b == 0));
        assert!(store.store_checkpoint(
            1,
            vec![1, 2, 3, 4],
            BTreeMap::from([("gdn_rec".into(), Arc::new(slab))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        store.set_slot_valid_tokens(1, 4);
        assert_eq!(ledger.used_bytes(), buf_len as u64);
        let rewound = store.find_checkpoint_for_rewind_u32(1, &[1, 2, 3, 4]).expect("rewind hit");
        assert_eq!(rewound.per_seq_states[0].1.as_ptr(), orig_ptr, "checkpoint rewind must share Arc without copying");
        drop(rewound);

        // 2. Clearing slot 1 recycles the sole-owner 4 MiB slab instead of unmapping it, and
        //    the next `take_or_alloc_buf(buf_len)` returns the EXACT SAME warm allocation!
        store.clear_checkpoints_for_slot(1);
        assert_eq!(store.recycled_bufs.len(), 1);
        assert_eq!(store.recycled_bytes, buf_len as u64);
        assert_eq!(ledger.used_bytes(), buf_len as u64, "recycled slab must remain accounted in RamBudgetLedger");

        let reused = store.take_or_alloc_buf(buf_len);
        assert_eq!(reused.as_ptr(), orig_ptr, "recycler must return the exact warm pre-faulted Vec allocation");
        assert_eq!(store.recycled_bufs.len(), 0);
        assert_eq!(ledger.used_bytes(), 0);

        // 3. Re-store & recycle two 4 MiB slabs, then verify `reserve_dram_for_allocation` evicts
        //    recycled slabs FIRST before ever touching a live checkpoint, and `clear_checkpoints`
        //    drains all budget back to 0!
        assert!(store.store_checkpoint(
            1,
            vec![10, 20],
            BTreeMap::from([("gdn_rec".into(), Arc::new(reused))]),
            BTreeMap::new(),
            buf_len as u64,
            false,
        ));
        store.clear_checkpoints_for_slot(1);
        assert_eq!(store.recycled_bufs.len(), 1);

        let live1 = store.take_or_alloc_buf(buf_len);
        assert!(store.store_checkpoint(
            1,
            vec![30, 40],
            BTreeMap::from([("gdn_rec".into(), Arc::new(live1))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        let live2 = alloc_prefaulted_buf(buf_len);
        assert!(store.store_checkpoint(
            2,
            vec![50, 60],
            BTreeMap::from([("gdn_rec".into(), Arc::new(live2))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        // Recycle slot 2 -> 1 live (4 MiB) + 1 recycled (4 MiB) = 8 MiB (at cap).
        store.clear_checkpoints_for_slot(2);
        assert_eq!(store.checkpoints.len(), 1);
        assert_eq!(store.recycled_bufs.len(), 1);
        assert_eq!(ledger.used_bytes(), (buf_len * 2) as u64);

        // Storing a new 4 MiB checkpoint MUST evict the recycled slab FIRST and KEEP live slot 1!
        let live3 = alloc_prefaulted_buf(buf_len);
        assert!(store.store_checkpoint(
            2,
            vec![70, 80],
            BTreeMap::from([("gdn_rec".into(), Arc::new(live3))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        assert_eq!(store.recycled_bufs.len(), 0, "recycled slab must be evicted before live checkpoints");
        assert_eq!(store.checkpoints.len(), 2, "live slot 1 checkpoint must survive when recycled slab frees budget");
        assert_eq!(ledger.used_bytes(), (buf_len * 2) as u64);

        store.clear_checkpoints();
        assert_eq!(ledger.used_bytes(), 0);
        assert_eq!(store.recycled_bytes, 0);

        // 4. Oversized recycled slab (+50%) MUST NOT be pinned into a smaller request (tight 12.5%
        //    slack cap), and misaligned tail allocations fault cleanly without panicking.
        let big_len = buf_len + buf_len / 2; // 6 MiB
        let mut unbounded = SnapshotCatalog::new(0, None, true, false);
        let big_slab = alloc_prefaulted_buf(big_len);
        let big_ptr = big_slab.as_ptr();
        unbounded.recycle_vec_buf(big_slab);
        assert_eq!(unbounded.recycled_bufs.len(), 1);
        let small = unbounded.take_or_alloc_buf(buf_len);
        assert_ne!(small.as_ptr(), big_ptr, "4 MiB request must not pin a 6 MiB recycled slab");
        assert_eq!(unbounded.recycled_bufs.len(), 1, "6 MiB slab stays available for a matching ~6 MiB request");
        let misaligned = alloc_prefaulted_buf(buf_len + 17);
        assert_eq!(misaligned.len(), buf_len + 17);
        assert_eq!(*misaligned.last().unwrap(), 0);
    }

    #[test]
    fn snapshot_capture_session_cap_remap_and_cross_slot_rewind_invariants() {
        // 1. `plan_snapshot_capture` MUST fail closed on invalidated, detached, foreign-owned, and
        //    zero-resident pure-KV slots so corrupted GPU state can NEVER enter `dram_snapshots`.
        let mut store = SnapshotCatalog::new(1024 * 1024, None, true, false);
        store.kv_state_geometry.insert("kv_cache".into(), (16, 64));
        store.active_slots.insert("err_sess".into(), make_slot(1, vec![0], &[1, 2, 3, 4], 4, 1));
        store.slot_owners.insert(1, "err_sess".into());
        store.set_slot_valid_tokens(1, 4);

        // Simulate `run_program` failure -> `invalidate_slot(1)`: `token_history` stays non-empty,
        // `resident` becomes false, and `slot_owners[1]` is removed.
        store.invalidate_slot(1);
        assert!(
            store.plan_snapshot_capture("err_sess", 1).is_none(),
            "invalidated slot MUST NOT produce a DRAM snapshot capture plan"
        );

        // Foreign owner on slot 1 must also fail closed.
        store.active_slots.insert("victim".into(), make_slot(1, vec![0], &[5, 6], 2, 2));
        store.slot_owners.insert(1, "real_owner".into());
        assert!(store.plan_snapshot_capture("victim", 1).is_none(), "foreign slot owner MUST block snapshot capture");

        // Pure-KV slot with `resident_tokens == 0` must fail closed even if `token_history` is non-empty.
        let mut pure_store = SnapshotCatalog::new(1024 * 1024, None, true, true);
        let mut zero_slot = make_slot(1, vec![0], &[1, 2, 3], 0, 1);
        zero_slot.resident = true;
        pure_store.active_slots.insert("zero_kv".into(), zero_slot);
        pure_store.slot_owners.insert(1, "zero_kv".into());
        assert!(
            pure_store.plan_snapshot_capture("zero_kv", 1).is_none(),
            "pure-KV slot with 0 resident tokens MUST NOT snapshot stale token_history"
        );

        // 2. Hybrid checkpoint-only handoff slot (`resident == false`, `slot_owners[2] == "handoff"`,
        //    `slot_valid_tokens(2) == 3`) MUST be protected from `enforce_session_cap` AND if
        //    demoted before `prefill_chunk` MUST promote its valid checkpoint without GPU PerSeq D2H.
        let mut hstore = SnapshotCatalog::new(1024 * 1024, None, true, false);
        hstore.max_sessions = 1;
        hstore.kv_state_geometry.insert("kv_cache".into(), (16, 64));
        let mut donor = make_slot(2, vec![0], &[10, 20, 30, 40], 0, 1);
        donor.resident = true; // device_overshot
        hstore.active_slots.insert("donor".into(), donor);
        hstore.slot_owners.insert(2, "donor".into());
        hstore.set_slot_valid_tokens(2, 3);
        assert!(hstore.store_checkpoint(
            2,
            vec![10, 20, 30],
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xABu8; 32]))]),
            BTreeMap::new(),
            32,
            false,
        ));
        hstore.bind_session_physical("handoff", &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0] }, &[]);
        assert!(!hstore.active_slots["handoff"].resident);
        assert_eq!(hstore.slot_owners.get(&2).map(String::as_str), Some("handoff"));

        // `enforce_session_cap()` (max_sessions = 1) must evict stale `donor` and KEEP `handoff`!
        hstore.enforce_session_cap();
        assert!(hstore.active_slots.contains_key("handoff"), "checkpoint-only handoff owner must survive session cap");
        assert!(!hstore.active_slots.contains_key("donor"));

        // `plan_snapshot_capture` on checkpoint-only handoff promotes the valid checkpoint cleanly.
        let hplan = hstore.plan_snapshot_capture("handoff", 2).expect("handoff checkpoint promotes cleanly");
        assert_eq!(hplan.token_history, vec![10, 20, 30]);
        assert_eq!(snapshot_kv_page_count(hplan.token_history.len(), 2, 3), 2);
        assert_eq!(snapshot_kv_page_count(hplan.token_history.len(), 4, 3), 1);
        assert!(hplan.promoted_tip.is_some());

        // 3. `remap_slot` MUST clear stale checkpoints on `new_slot` and preserve existing vision
        //    metadata (`positions_3d`, `media_tokens`) on `session_id` during cross-session migration.
        let mut rstore = SnapshotCatalog::new(1024 * 1024, None, true, false);
        rstore.active_slots.insert("old_s".into(), make_slot(2, vec![5], &[1, 2, 3], 3, 1));
        rstore.slot_owners.insert(2, "old_s".into());
        rstore.set_slot_valid_tokens(2, 3);
        assert!(rstore.store_checkpoint(
            2,
            vec![1, 2],
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x22u8; 16]))]),
            BTreeMap::new(),
            16,
            false,
        ));
        // Plant a stale checkpoint on target `new_slot = 1` with matching kv_gen = 0!
        assert!(rstore.store_checkpoint(
            1,
            vec![9, 9],
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x99u8; 16]))]),
            BTreeMap::new(),
            16,
            false,
        ));
        // Pre-populate vision metadata on incoming `new_s` (as `encode_vision` does before bind).
        let mut vis_slot = make_slot(1, vec![], &[], 0, 2);
        vis_slot.positions_3d = Some(MropePositions::FullPrompt(vec![[0, 1, 2]]));
        vis_slot.media_tokens = 7;
        rstore.active_slots.insert("new_s".into(), vis_slot);

        rstore.remap_slot("new_s", 2, 1);
        assert_eq!(rstore.active_slots["new_s"].slot_id, 1);
        assert_eq!(rstore.active_slots["new_s"].token_history, vec![1, 2, 3]);
        assert_eq!(rstore.active_slots["new_s"].positions_3d, Some(MropePositions::FullPrompt(vec![[0, 1, 2]])));
        assert_eq!(rstore.active_slots["new_s"].media_tokens, 7);
        assert!(
            rstore.find_checkpoint_for_rewind_u32(1, &[9, 9]).is_none(),
            "stale checkpoint previously on new_slot=1 must be cleared by remap_slot"
        );
        let migrated_cp =
            rstore.find_checkpoint_for_rewind_u32(1, &[1, 2]).expect("migrated checkpoint on new_slot=1 must match");
        assert_eq!(migrated_cp.source_slot_id, 1);

        // 4. Cross-slot checkpoint lookup reports the exact donor `source_slot_id` so callers know
        //    to bump the destination slot's generation before adopting the checkpoint.
        let cross_cp = rstore
            .find_checkpoint_for_rewind_u32(3, &[1, 2])
            .expect("cross-slot lookup finds live checkpoint on slot 1");
        assert_eq!(cross_cp.source_slot_id, 1);

        // 5. Removing own DRAM snapshot while rewinding to an embedded `<think>` checkpoint MUST
        //    recycle the discarded terminal `per_seq_slots` slab immediately without unmapping it.
        let slab_len = PREFAULT_THRESHOLD_BYTES;
        let term_buf = alloc_prefaulted_buf(slab_len);
        let term_ptr = term_buf.as_ptr();
        let cp_buf = alloc_prefaulted_buf(slab_len);
        let snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![1u8; 64]))]),
            kv_page_count: 1,
            kv_page_tokens: 16,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), Arc::new(term_buf))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: vec![SnapshotRecurrentCheckpoint {
                token_history: vec![1, 2],
                per_seq_states: BTreeMap::from([("gdn_rec".into(), Arc::new(cp_buf))]),
                carry_buffers: BTreeMap::new(),
                is_anchor: false,
            }],
            token_history: vec![1, 2, 3, 4],
            prompt_len: 2,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: (slab_len * 2 + 64) as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };
        let mut pstore = SnapshotCatalog::new(0, None, true, false);
        assert!(pstore.insert_dram_snapshot("own_s", snap));
        pstore.set_pending_prefix_hint("own_s", &[1, 2, 99]);
        let restored =
            pstore.prepare_restore_snapshot_u32("own_s", None, true).expect("embedded checkpoint restore succeeds");
        assert_eq!(restored.token_history, vec![1, 2]);
        assert_eq!(pstore.recycled_bufs.len(), 1, "discarded terminal per_seq_slots slab must be recycled");
        let reused_term = pstore.take_or_alloc_buf(slab_len);
        assert_eq!(reused_term.as_ptr(), term_ptr, "recycler must hand back the exact warm terminal slab");
    }

    #[test]
    fn streaming_nvme_spill_restore_avoids_double_buffering_rss_spike() {
        // Build a 48 MiB KV + 16 MiB GDN session snapshot (64 MiB total) backed by 4096B-aligned
        // `PageAlignedBytes`, spill to disk via streaming O_DIRECT, verify spill RSS HWM delta is
        // <= 0.2 MiB (no `wire_bytes: Vec<u8>` double-buffering), drop original, and restore
        // directly verifying peak RSS stays at ~1x (no `raw: Vec<u8>` double-buffering) and exact
        // byte fidelity across every page.
        let kv_len = 48 * 1024 * 1024;
        let gdn_len = 16 * 1024 * 1024;
        let mut kv_buf = PageAlignedBytes::zeroed(kv_len).expect("alloc 48 MiB KV");
        let mut gdn_buf = PageAlignedBytes::zeroed(gdn_len).expect("alloc 16 MiB GDN");
        assert_eq!((kv_buf.as_ptr() as usize) % 4096, 0);
        assert_eq!((gdn_buf.as_ptr() as usize) % 4096, 0);
        for (i, b) in kv_buf.as_mut_slice().iter_mut().step_by(4096).enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        for (i, b) in gdn_buf.as_mut_slice().iter_mut().step_by(4096).enumerate() {
            *b = ((i * 17 + 3) & 0xFF) as u8;
        }
        let kv_first_last = (kv_buf[0], kv_buf[kv_len - 4096]);
        let gdn_first_last = (gdn_buf[0], gdn_buf[gdn_len - 4096]);

        let snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), Arc::new(kv_buf))]),
            kv_page_count: 48,
            kv_page_tokens: 16,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), Arc::new(gdn_buf))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: (1..=768).collect(),
            prompt_len: 512,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: (kv_len + gdn_len) as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };

        let spill_path = std::env::temp_dir().join(format!("kaze-edge-zero-dblbuf-{}.spill", std::process::id()));
        let hwm_before_spill = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let written = spill_session_snapshot_odirect(&spill_path, &snap).expect("streaming spill 64 MiB");
        let hwm_after_spill = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        assert!(written >= (kv_len + gdn_len) as u64);
        let spill_hwm_delta_mib = hwm_after_spill.saturating_sub(hwm_before_spill) as f64 / (1024.0 * 1024.0);
        assert!(
            spill_hwm_delta_mib <= 0.25,
            "streaming O_DIRECT spill HWM delta {spill_hwm_delta_mib:.3} MiB must stay near 0 (<= 0.25 MiB)"
        );

        // Drop original 64 MiB snapshot before restoring so peak RSS across restore proves single-copy (1x).
        drop(snap);
        let (restored, _) = restore_session_snapshot_odirect(&spill_path).expect("streaming restore 64 MiB");
        let hwm_after_restore = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let _ = std::fs::remove_file(&spill_path);

        let restore_hwm_delta_mib = hwm_after_restore.saturating_sub(hwm_after_spill) as f64 / (1024.0 * 1024.0);
        assert!(
            restore_hwm_delta_mib <= 1.0,
            "streaming O_DIRECT restore HWM delta {restore_hwm_delta_mib:.3} MiB must not double-buffer 64 MiB"
        );
        assert_eq!(restored.kv_pages["kv_cache"].len(), kv_len);
        assert_eq!(restored.per_seq_slots["gdn_rec"].len(), gdn_len);
        assert_eq!((restored.kv_pages["kv_cache"][0], restored.kv_pages["kv_cache"][kv_len - 4096]), kv_first_last);
        assert_eq!(
            (restored.per_seq_slots["gdn_rec"][0], restored.per_seq_slots["gdn_rec"][gdn_len - 4096]),
            gdn_first_last
        );
    }

    #[test]
    fn pool_managed_dram_catalog_never_silently_evicts_cold_sessions_against_competing_budget() {
        let mut cat = SnapshotCatalog::new(512, None, true, false).with_pool_managed_dram(true);
        let mk = |fill: u8, len: usize| DramSessionSnapshot {
            kv_pages: BTreeMap::from([(
                "kv".into(),
                Arc::new(PageAlignedBytes::from_slice(&vec![fill; len]).unwrap()),
            )]),
            kv_page_count: 1,
            kv_page_tokens: 16,
            per_seq_slots: BTreeMap::new(),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: vec![1, 2, 3],
            prompt_len: 3,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: len as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };
        assert!(cat.insert_dram_snapshot("s1", mk(0x11, 400)));
        assert!(cat.insert_dram_snapshot("s2", mk(0x22, 400)));
        assert!(cat.dram_snapshots.contains_key("s1"), "pool-owned s1 must not be silently evicted");
        assert!(cat.dram_snapshots.contains_key("s2"), "pool-owned s2 must be admitted");
    }

    #[test]
    fn split_catalog_rwlock_allows_async_nvme_spill_restore_and_prefix_query_while_gpu_mutex_held() {
        use std::sync::{Barrier, RwLock};
        use std::time::{Duration, Instant};

        let gpu_lock = Arc::new(Mutex::new(()));
        let catalog =
            Arc::new(RwLock::new(SnapshotCatalog::new(4 * 1024 * 1024, None, true, true).with_pool_managed_dram(true)));
        let snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([(
                "kv".into(),
                Arc::new(PageAlignedBytes::from_slice(&vec![0x5Au8; 64 * 1024]).unwrap()),
            )]),
            kv_page_count: 4,
            kv_page_tokens: 16,
            per_seq_slots: BTreeMap::new(),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: vec![10, 20, 30, 40],
            prompt_len: 4,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 64 * 1024,
            last_used_seq: 0,
            _budget_guard: None,
        };
        assert!(catalog.write().unwrap().insert_dram_snapshot("cold_s", snap));

        let gpu_held = Arc::new(Barrier::new(2));
        let io_done = Arc::new(Barrier::new(2));
        let gpu_lock_t = Arc::clone(&gpu_lock);
        let gpu_held_t = Arc::clone(&gpu_held);
        let io_done_t = Arc::clone(&io_done);
        let decode_thread = std::thread::spawn(move || {
            let _guard = gpu_lock_t.lock().unwrap();
            gpu_held_t.wait();
            io_done_t.wait();
        });

        gpu_held.wait();
        let t0 = Instant::now();

        let info = catalog.read().unwrap().query_prefix_reuse("cold_s", &[10, 20, 30, 40]);
        assert_eq!(info.reusable_len, 4);

        let spill_path = std::env::temp_dir().join(format!(
            "kaze_edge_split_lock_spill_{}_{}.spill",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let extracted = {
            let mut cat = catalog.write().unwrap();
            let s = cat.remove_snapshot("cold_s").expect("snapshot present");
            cat.record_nvme_spill("cold_s", &s, spill_path.clone());
            s
        };
        let written = spill_session_snapshot_odirect(&spill_path, &extracted).expect("spill");
        assert!(written > 0);
        let (restored, _) = restore_session_snapshot_odirect(&spill_path).expect("restore");
        let unlink =
            catalog.write().unwrap().restore_nvme_spill_snapshot("cold_s", &spill_path, restored).expect("admit");
        assert!(unlink);
        let _ = std::fs::remove_file(&spill_path);
        catalog.write().unwrap().release_session("cold_s");

        assert!(t0.elapsed() < Duration::from_secs(2), "catalog + NVMe I/O must never stall on held GPU mutex");
        io_done.wait();
        decode_thread.join().unwrap();
    }
}
