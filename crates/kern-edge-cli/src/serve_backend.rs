//! Production [`kern_edge_serve::ServeBackend`] implementation for `kern-edge serve`,
//! 100% driven by [`kern_edge_manifest::Protocol`], HuggingFace [`EdgeTokenizer`],
//! [`ChatRenderer`], and `manifest.chat` (zero hardcoded model names, token IDs, or
//! VMM floor bypasses).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use kern_edge_exec::Engine;
use kern_edge_manifest::{
    BufferKind, CalibRole, ChatConfig, EvalEnv, Fill, Manifest, Protocol, ReasoningParser, StateSpec, ToolParser,
};
use kern_edge_pool::FinishReason;
use kern_edge_serve::{
    BackendCapabilities, ChatRenderer, DecodeStepOutput, EdgeTokenizer, SamplingRequest, ServeBackend, ServeError,
    StreamDecoder, REASONING_OPEN_TAG,
};

use crate::common::{
    build_step_vars, calib_name_for_role, find_auxiliary_draft_program, find_decode_program,
    find_device_output_tokens_buffer, find_fill_buffer, find_logits_buffer, find_prefill_program,
    find_spec_decode_program, max_total_tokens, populate_step_fills, program_supports_device_sampling,
    program_tokens_per_seq, program_writes_buffer, read_int_buffer, read_logits_last_row,
};
use crate::sampler::{sample_logits, Rng, SamplingParams};

const MAX_RECURRENT_CHECKPOINTS: usize = 4;

struct SessionSnapshot {
    carry_buffers: BTreeMap<String, Vec<u8>>,
    token_history: Vec<i64>,
    /// `true` only when `carry_buffers` captures the complete mutable sequence state
    /// (i.e. the manifest has no uncopyable device-resident `PagedTokens` / `PerSeq` states).
    covers_full_sequence_state: bool,
    bytes: u64,
}

/// Lightweight host-RAM checkpoint of mutable recurrent states (`PerSeq`) and non-preserved
/// `Carry` buffers tied to an unbroken live GPU `kv_generation` (never duplicating multi-GiB
/// `PagedTokens` KV pages, which remain intact in-place for positions `0..token_history.len()`).
struct RecurrentCheckpoint {
    kv_generation: u64,
    token_history: Vec<i64>,
    per_seq_states: BTreeMap<String, Vec<u8>>,
    carry_buffers: BTreeMap<String, Vec<u8>>,
    bytes: u64,
}

struct SessionCursor {
    token_history: Vec<i64>,
    /// Number of prefix tokens currently physically valid in GPU slot 1 for this session.
    resident_tokens: usize,
    pending_token: i64,
    has_pending: bool,
    in_prefill: bool,
    rng: Rng,
    rng_seed: Option<i64>,
    stream_decoder: Option<StreamDecoder>,
}

/// Pure-CPU session residency, DRAM snapshot accounting, recurrent checkpoint rewind,
/// budget eviction, and anonymous exact-prefix reuse ledger owned by [`CliServeBackend`].
struct SessionStore {
    active_gpu_session: Option<String>,
    kv_generation: u64,
    dram_snapshots: BTreeMap<String, SessionSnapshot>,
    dram_snapshot_bytes: u64,
    checkpoints: Vec<RecurrentCheckpoint>,
    checkpoint_bytes: u64,
    dram_budget_bytes: u64,
    has_device_sequence_states: bool,
    /// `true` when the manifest has only rewindable `PagedTokens` KV (no `PerSeq` recurrent states
    /// and no non-preserved `Carry` buffers), permitting free longest-common-prefix KV truncation.
    is_pure_kv: bool,
    sessions: BTreeMap<String, SessionCursor>,
}

impl SessionStore {
    fn new(dram_budget_bytes: u64, has_device_sequence_states: bool, is_pure_kv: bool) -> Self {
        Self {
            active_gpu_session: None,
            kv_generation: 0,
            dram_snapshots: BTreeMap::new(),
            dram_snapshot_bytes: 0,
            checkpoints: Vec::new(),
            checkpoint_bytes: 0,
            dram_budget_bytes,
            has_device_sequence_states,
            is_pure_kv,
            sessions: BTreeMap::new(),
        }
    }

    fn clear_checkpoints(&mut self) {
        self.checkpoints.clear();
        self.checkpoint_bytes = 0;
    }

    fn prune_checkpoints_after(&mut self, max_len: usize) {
        let mut freed = 0u64;
        self.checkpoints.retain(|cp| {
            let keep = cp.kv_generation == self.kv_generation && cp.token_history.len() <= max_len;
            if !keep {
                freed = freed.saturating_add(cp.bytes);
            }
            keep
        });
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(freed);
    }

    fn remove_snapshot(&mut self, session_id: &str) {
        if let Some(old) = self.dram_snapshots.remove(session_id) {
            self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_sub(old.bytes);
        }
    }

    /// Stores a lightweight recurrent checkpoint (`PerSeq` + non-preserved `Carry`) for the
    /// current unbroken GPU `kv_generation`, respecting `dram_budget_bytes`.
    fn store_checkpoint(
        &mut self,
        token_history: Vec<i64>,
        per_seq_states: BTreeMap<String, Vec<u8>>,
        carry_buffers: BTreeMap<String, Vec<u8>>,
        bytes: u64,
    ) -> bool {
        if token_history.is_empty() || (per_seq_states.is_empty() && carry_buffers.is_empty()) {
            return false;
        }
        if self.dram_budget_bytes > 0 && bytes > self.dram_budget_bytes {
            return false;
        }
        let target_len = token_history.len();
        if let Some(pos) = self
            .checkpoints
            .iter()
            .position(|cp| cp.kv_generation == self.kv_generation && cp.token_history.len() == target_len)
        {
            let old = self.checkpoints.remove(pos);
            self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
        }
        while self.checkpoints.len() >= MAX_RECURRENT_CHECKPOINTS {
            let old = self.checkpoints.remove(0);
            self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
        }
        if self.dram_budget_bytes > 0 {
            while self.dram_snapshot_bytes.saturating_add(self.checkpoint_bytes).saturating_add(bytes)
                > self.dram_budget_bytes
            {
                if !self.checkpoints.is_empty() {
                    let old = self.checkpoints.remove(0);
                    self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
                } else if let Some(evict_id) = self.dram_snapshots.keys().next().cloned() {
                    self.remove_snapshot(&evict_id);
                } else {
                    return false;
                }
            }
        }
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(bytes);
        self.checkpoints.push(RecurrentCheckpoint {
            kv_generation: self.kv_generation,
            token_history,
            per_seq_states,
            carry_buffers,
            bytes,
        });
        true
    }

    fn active_slot_tokens(&self) -> Option<(&str, &[i64])> {
        let active_sid = self.active_gpu_session.as_deref()?;
        let cur = self.sessions.get(active_sid)?;
        let r = cur.resident_tokens.min(cur.token_history.len());
        (r > 0).then_some((active_sid, &cur.token_history[..r]))
    }

    /// Transfers GPU slot-1 ownership to `new_session_id` with `adopted_tokens` (used on
    /// anonymous multi-turn prefix reuse without resetting device KV state).
    fn adopt_active_slot(&mut self, new_session_id: &str, adopted_tokens: Vec<i64>) {
        let len = adopted_tokens.len();
        if let Some(old_sid) = self.active_gpu_session.clone() {
            if old_sid != new_session_id {
                if let Some(old_cur) = self.sessions.get_mut(&old_sid) {
                    old_cur.resident_tokens = 0;
                    old_cur.has_pending = false;
                }
            }
        }
        self.active_gpu_session = Some(new_session_id.to_string());
        if let Some(cur) = self.sessions.get_mut(new_session_id) {
            cur.token_history = adopted_tokens;
            cur.resident_tokens = len;
        }
        self.prune_checkpoints_after(len);
    }

    /// Returns a cloned matching checkpoint whose token sequence equals `expected_prefix` if the
    /// live GPU slot still belongs to `self.kv_generation` and holds at least `expected_prefix.len()`
    /// KV positions.
    fn find_checkpoint_for_rewind(
        &self,
        expected_prefix: &[i64],
    ) -> Option<(Vec<i64>, Vec<(String, Vec<u8>)>, Vec<(String, Vec<u8>)>)> {
        let (_, slot_toks) = self.active_slot_tokens()?;
        if expected_prefix.is_empty() || slot_toks.len() < expected_prefix.len() {
            return None;
        }
        let cp = self
            .checkpoints
            .iter()
            .rev()
            .find(|c| c.kv_generation == self.kv_generation && c.token_history.as_slice() == expected_prefix)?;
        Some((
            cp.token_history.clone(),
            cp.per_seq_states.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            cp.carry_buffers.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ))
    }

    /// Snapshots `session_id` into Host DRAM when it is currently resident in GPU slot 1 and
    /// fits within `dram_budget_bytes` (evicting existing snapshots deterministically if needed).
    /// Returns `Ok(true)` if a snapshot was stored, `Ok(false)` if skipped/over-budget.
    fn store_active_snapshot<F>(
        &mut self,
        session_id: &str,
        needed_bytes: u64,
        read_buffers: F,
    ) -> Result<bool, ServeError>
    where
        F: FnOnce() -> Result<BTreeMap<String, Vec<u8>>, ServeError>,
    {
        if self.active_gpu_session.as_deref() != Some(session_id) {
            return Ok(false);
        }
        self.remove_snapshot(session_id);

        if self.dram_budget_bytes > 0 && needed_bytes > self.dram_budget_bytes {
            // Exceeds DRAM budget -> leave session unbacked (fail-closed / re-prefill on return).
            return Ok(false);
        }

        if self.dram_budget_bytes > 0 {
            while self.dram_snapshot_bytes.saturating_add(self.checkpoint_bytes).saturating_add(needed_bytes)
                > self.dram_budget_bytes
            {
                if let Some(evict_id) = self.dram_snapshots.keys().next().cloned() {
                    self.remove_snapshot(&evict_id);
                } else if !self.checkpoints.is_empty() {
                    let old = self.checkpoints.remove(0);
                    self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
                } else {
                    return Ok(false);
                }
            }
        }

        let token_history = self
            .sessions
            .get(session_id)
            .map(|cur| cur.token_history[..cur.resident_tokens.min(cur.token_history.len())].to_vec())
            .unwrap_or_default();
        let carry_buffers = read_buffers()?;

        self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_add(needed_bytes);
        self.dram_snapshots.insert(
            session_id.to_string(),
            SessionSnapshot {
                carry_buffers,
                token_history,
                covers_full_sequence_state: !self.has_device_sequence_states,
                bytes: needed_bytes,
            },
        );
        Ok(true)
    }

    /// Snapshots and clears whichever session currently occupies GPU slot 1.
    fn evict_active<F>(&mut self, needed_bytes: u64, read_buffers: F) -> Result<Option<String>, ServeError>
    where
        F: FnOnce() -> Result<BTreeMap<String, Vec<u8>>, ServeError>,
    {
        let Some(outgoing) = self.active_gpu_session.clone() else {
            self.kv_generation = self.kv_generation.wrapping_add(1);
            self.clear_checkpoints();
            return Ok(None);
        };
        let _ = self.store_active_snapshot(&outgoing, needed_bytes, read_buffers)?;
        if let Some(cur) = self.sessions.get_mut(&outgoing) {
            cur.resident_tokens = 0;
        }
        self.active_gpu_session = None;
        self.kv_generation = self.kv_generation.wrapping_add(1);
        self.clear_checkpoints();
        Ok(Some(outgoing))
    }

    /// Invalidates live GPU slot-1 residency (e.g. after sequence-scoped VMM shrink).
    fn invalidate_active_residency(&mut self) {
        if let Some(active_sid) = self.active_gpu_session.take() {
            if let Some(cur) = self.sessions.get_mut(&active_sid) {
                cur.resident_tokens = 0;
            }
        }
        self.kv_generation = self.kv_generation.wrapping_add(1);
        self.clear_checkpoints();
    }

    /// Returns `(restored_len, token_history, buffers)` ONLY when a complete physical DRAM
    /// snapshot (`covers_full_sequence_state == true`) matches `session_id` (or anonymously when
    /// `expected_prefix` is given) with exact token-sequence equality.
    fn prepare_restore_snapshot(
        &self,
        session_id: &str,
        expected_prefix: Option<&[i64]>,
    ) -> Option<(usize, Vec<i64>, Vec<(String, Vec<u8>)>)> {
        let pick = |snap: &SessionSnapshot| -> Option<(usize, Vec<i64>, Vec<(String, Vec<u8>)>)> {
            if !snap.covers_full_sequence_state {
                return None;
            }
            if let Some(exp) = expected_prefix {
                if snap.token_history.as_slice() != exp {
                    return None;
                }
            }
            let buffers = snap.carry_buffers.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            Some((snap.token_history.len(), snap.token_history.clone(), buffers))
        };
        if let Some(snap) = self.dram_snapshots.get(session_id) {
            if let Some(hit) = pick(snap) {
                return Some(hit);
            }
        }
        if expected_prefix.is_some() {
            for snap in self.dram_snapshots.values() {
                if let Some(hit) = pick(snap) {
                    return Some(hit);
                }
            }
        }
        None
    }

    /// Records that `session_id`'s snapshot was restored into GPU slot 1 at `restored_len`.
    fn mark_restored(&mut self, session_id: &str, restored_tokens: Vec<i64>) {
        let restored_len = restored_tokens.len();
        self.active_gpu_session = Some(session_id.to_string());
        if let Some(cur) = self.sessions.get_mut(session_id) {
            cur.token_history = restored_tokens;
            cur.resident_tokens = restored_len;
        }
    }

    /// Exact reusable prefix length for `session_id` against `prefix_tokens`, supporting:
    /// 1. Anonymous live GPU slot-1 adoption when `slot_tokens` is an exact prefix of `prefix_tokens`,
    /// 2. Free longest-common-prefix KV rewind on pure-KV (`is_pure_kv`) models,
    /// 3. Live GPU slot-1 rewind to any matching [`RecurrentCheckpoint`] in the current `kv_generation`,
    /// 4. Complete DRAM snapshots (carry-only manifests without device sequence states).
    fn reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
        if prefix_tokens.is_empty() {
            return 0;
        }
        let matches_exact = |stored: &[i64]| -> usize {
            let r = stored.len();
            if r == 0 || prefix_tokens.len() < r {
                return 0;
            }
            if stored.iter().zip(prefix_tokens.iter()).all(|(&h, &t)| h == i64::from(t)) {
                r
            } else {
                0
            }
        };

        // 1. Live GPU slot-1 residency (exact tail match, pure-KV LCP rewind, OR matching
        //    recurrent checkpoint rewind), matched anonymously by token sequence.
        if let Some((_, slot_toks)) = self.active_slot_tokens() {
            let mut best = if self.is_pure_kv {
                slot_toks.iter().zip(prefix_tokens.iter()).take_while(|&(&h, &t)| h == i64::from(t)).count()
            } else {
                matches_exact(slot_toks)
            };
            for cp in &self.checkpoints {
                if cp.kv_generation == self.kv_generation && cp.token_history.len() <= slot_toks.len() {
                    best = best.max(matches_exact(&cp.token_history));
                }
            }
            if best > 0 {
                return best;
            }
        }

        // 2. Complete restorable DRAM snapshot (only when the manifest has no uncopyable
        //    device-resident sequence states).
        if let Some(snap) = self.dram_snapshots.get(session_id) {
            if snap.covers_full_sequence_state {
                let m = matches_exact(&snap.token_history);
                if m > 0 {
                    return m;
                }
            }
        }
        let mut best_snap = 0usize;
        for snap in self.dram_snapshots.values() {
            if snap.covers_full_sequence_state {
                best_snap = best_snap.max(matches_exact(&snap.token_history));
            }
        }
        best_snap
    }
}

struct BackendState {
    engine: Engine,
    store: SessionStore,
}

/// Live GPU/CPU heterogeneous serving backend for `kern-edge serve`.
pub struct CliServeBackend {
    manifest: Manifest,
    protocol: Protocol,
    model_name: String,
    total_routed_expert_bytes: u64,
    base_frac_q16: u32,
    chat_config: ChatConfig,
    kv_state_name: Option<String>,
    per_seq_state_names: Vec<String>,
    sequence_state_names: BTreeSet<String>,
    /// Hard non-shrinkable floor (`initial active_bytes`) for states lacking `fill: "state_capacity"`.
    state_min_active_bytes: BTreeMap<String, u64>,
    sequence_carry_buffers: Vec<String>,
    /// Tokenized trailing open-reasoning suffixes derived from `kern_edge_serve::REASONING_OPEN_TAG`
    /// when `manifest.chat.reasoning_parser` is `ThinkTags | Auto`, so prefill checkpoints
    /// recurrent state right before generation-only reasoning tags.
    think_suffix_candidates: Vec<Vec<i64>>,
    has_device_sequence_states: bool,
    max_prefill_chunk: usize,
    prefill_prog: Option<String>,
    decode_prog: Option<String>,
    spec_decode_prog: Option<String>,
    spec_block_k: usize,
    draft_prog: Option<String>,
    output_tokens_buf: Option<String>,
    accepted_count_buf: Option<String>,
    logits_buf: Option<String>,
    eos_token_ids: Vec<u32>,
    tool_call_end_token_id: Option<u32>,
    tokenizer: Option<Arc<EdgeTokenizer>>,
    chat_renderer: Option<Arc<ChatRenderer>>,
    state: Mutex<BackendState>,
}

impl CliServeBackend {
    /// Initializes the backend from a verified `Engine` and its projected `Protocol`, running any
    /// `derive: true` (unless `derive_already_completed`) and `init: true` programs once.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut engine: Engine,
        protocol: Protocol,
        derive_already_completed: bool,
        dram_budget_bytes: u64,
        tool_parser_override: Option<ToolParser>,
        reasoning_parser_override: Option<ReasoningParser>,
        tokenizer: Option<Arc<EdgeTokenizer>>,
        chat_renderer: Option<Arc<ChatRenderer>>,
    ) -> Result<Self, String> {
        let manifest = engine.manifest().clone();

        engine.run_derive_programs(derive_already_completed).map_err(|e| format!("serve derive init failed: {e}"))?;
        engine.run_init_programs().map_err(|e| format!("serve init program failed: {e}"))?;

        let model_name = manifest.model.clone();
        let empty_vars = BTreeMap::new();
        let eval_env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: &engine.resolved_calib };

        // Derive routed expert footprint strictly from `Protocol::byte_pool_state` (`StateSpec::BytePool::max_bytes`
        // or allocated reserved capacity) — never sniffing constant names.
        let total_routed_expert_bytes = protocol
            .byte_pool_state
            .as_deref()
            .and_then(|sname| {
                if let Some(StateSpec::BytePool { max_bytes: Some(expr), .. }) = manifest.states.get(sname) {
                    if let Ok(v) = expr.eval(&eval_env) {
                        return Some(v);
                    }
                }
                engine.memory().state(sname).map(|s| s.reserved_bytes)
            })
            .unwrap_or(0);

        let base_frac_q16 = calib_name_for_role(&manifest, Some(&protocol), CalibRole::OffloadFracQ16)
            .and_then(|cname| engine.resolved_calib.get(cname))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or_else(|| engine.offload_policy()[0]);

        let mut chat_config = manifest.chat.clone().unwrap_or_default();
        if let Some(tp) = tool_parser_override {
            chat_config.tool_parser = Some(tp);
        }
        if let Some(rp) = reasoning_parser_override {
            chat_config.reasoning_parser = Some(rp);
        }

        let kv_state_name = protocol.kv_state.clone();
        let per_seq_state_names = protocol.per_seq_states.clone();
        let mut sequence_state_names = BTreeSet::new();
        for s in &protocol.paged_states {
            sequence_state_names.insert(s.clone());
        }
        for s in &protocol.per_seq_states {
            sequence_state_names.insert(s.clone());
        }

        let mut think_suffix_candidates = Vec::new();
        if matches!(chat_config.reasoning_parser, Some(ReasoningParser::ThinkTags | ReasoningParser::Auto)) {
            if let Some(ref tok) = tokenizer {
                let open_nl = format!("{REASONING_OPEN_TAG}\n");
                for candidate in [open_nl.as_str(), REASONING_OPEN_TAG] {
                    if let Ok(ids) = tok.encode(candidate, false) {
                        if !ids.is_empty() {
                            let ids_i64: Vec<i64> = ids.into_iter().map(i64::from).collect();
                            if !think_suffix_candidates.contains(&ids_i64) {
                                think_suffix_candidates.push(ids_i64);
                            }
                        }
                    }
                }
            }
        }

        let has_device_sequence_states = sequence_state_names
            .iter()
            .any(|sname| engine.memory().state(sname).is_some_and(|st| st.base_dev_ptr != 0));

        let mut state_min_active_bytes = BTreeMap::new();
        for sname in protocol.states.keys() {
            if !protocol.state_capacities.contains_key(sname) {
                if let Some(region) = engine.memory().state(sname) {
                    state_min_active_bytes.insert(sname.clone(), region.active_bytes);
                }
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
        let spec_decode_prog = find_spec_decode_program(&manifest, Some(&protocol));
        let spec_block_k = spec_decode_prog.as_deref().map_or(1, |p| program_tokens_per_seq(&manifest, p));
        let draft_prog = find_auxiliary_draft_program(&manifest, Some(&protocol));
        let output_tokens_buf = protocol
            .fills
            .get(&Fill::OutputTokens)
            .map(|f| f.name.clone())
            .or_else(|| find_fill_buffer(&manifest, Fill::OutputTokens));
        let accepted_count_buf = protocol
            .fills
            .get(&Fill::AcceptedCount)
            .map(|f| f.name.clone())
            .or_else(|| find_fill_buffer(&manifest, Fill::AcceptedCount));
        let logits_buf = find_logits_buffer(&manifest, Some(&protocol));
        let is_pure_kv =
            has_device_sequence_states && per_seq_state_names.is_empty() && sequence_carry_buffers.is_empty();

        let eos_token_ids = tokenizer.as_ref().map(|t| t.eos_token_ids().to_vec()).unwrap_or_default();
        let tool_call_end_token_id = chat_config
            .tool_call_end_token
            .as_deref()
            .and_then(|tok_str| tokenizer.as_ref().and_then(|t| t.token_to_id(tok_str)));

        Ok(Self {
            manifest,
            protocol,
            model_name,
            total_routed_expert_bytes,
            base_frac_q16,
            chat_config,
            kv_state_name,
            per_seq_state_names,
            sequence_state_names,
            state_min_active_bytes,
            sequence_carry_buffers,
            think_suffix_candidates,
            has_device_sequence_states,
            max_prefill_chunk,
            prefill_prog,
            decode_prog,
            spec_decode_prog,
            spec_block_k,
            draft_prog,
            output_tokens_buf,
            accepted_count_buf,
            logits_buf,
            eos_token_ids,
            tool_call_end_token_id,
            tokenizer,
            chat_renderer,
            state: Mutex::new(BackendState {
                engine,
                store: SessionStore::new(dram_budget_bytes, has_device_sequence_states, is_pure_kv),
            }),
        })
    }

    /// Total active `vram_vmm` bytes currently mapped across all states in the engine.
    pub fn total_vmm_active_bytes(&self) -> u64 {
        let Ok(st) = self.state.lock() else {
            return 0;
        };
        st.engine.memory().vram_vmm_active_bytes()
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, BackendState>, ServeError> {
        self.state.lock().map_err(|_| ServeError::Backend("serve backend mutex poisoned".into()))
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

    fn read_carry_buffers(&self, engine: &Engine) -> Result<BTreeMap<String, Vec<u8>>, ServeError> {
        let mut carry_buffers = BTreeMap::new();
        for bname in &self.sequence_carry_buffers {
            if let Some(addr) = engine.memory().buffer(bname) {
                let len = usize::try_from(addr.bytes).map_err(|_| {
                    ServeError::Backend(format!("carry buffer `{bname}` size {} exceeds usize", addr.bytes))
                })?;
                let mut host_buf = vec![0u8; len];
                engine.memory().copy_d2h(bname, &mut host_buf).map_err(|e| ServeError::Backend(e.to_string()))?;
                carry_buffers.insert(bname.clone(), host_buf);
            }
        }
        Ok(carry_buffers)
    }

    /// Snapshots non-preserved sequence carry buffers for `session_id` into Host DRAM when it
    /// is currently resident in GPU slot 1 and fits within `dram_budget_bytes`.
    fn snapshot_active_session(&self, st: &mut BackendState, session_id: &str) -> Result<(), ServeError> {
        let needed_bytes = self.carry_buffers_total_bytes(&st.engine);
        let engine = &st.engine;
        let _ = st.store.store_active_snapshot(session_id, needed_bytes, || self.read_carry_buffers(engine))?;
        Ok(())
    }

    /// Evicts any outgoing session occupying GPU slot 1 (snapshotting its carry buffers first),
    /// then resets per-sequence state while preserving `preserve_on_reset` expert cache metadata.
    fn evict_active_and_reset(&self, st: &mut BackendState) -> Result<(), ServeError> {
        let needed_bytes = self.carry_buffers_total_bytes(&st.engine);
        let engine = &st.engine;
        let _ = st.store.evict_active(needed_bytes, || self.read_carry_buffers(engine))?;
        st.engine.reset_sequence_state(true).map_err(|e| ServeError::Backend(e.to_string()))?;
        Ok(())
    }

    /// Snapshots lightweight mutable recurrent states (`PerSeq`) and non-preserved `Carry` buffers
    /// at `token_history` into Host RAM without duplicating multi-GiB `PagedTokens` KV pages.
    fn save_recurrent_checkpoint(&self, st: &mut BackendState, token_history: Vec<i64>) -> Result<(), ServeError> {
        if token_history.is_empty() || (self.per_seq_state_names.is_empty() && self.sequence_carry_buffers.is_empty()) {
            return Ok(());
        }
        let mut total_bytes = self.carry_buffers_total_bytes(&st.engine);
        for sname in &self.per_seq_state_names {
            if let Some(sr) = st.engine.memory().state(sname) {
                if sr.base_dev_ptr != 0 {
                    total_bytes = total_bytes.saturating_add(sr.active_bytes);
                }
            }
        }
        if total_bytes == 0 || (st.store.dram_budget_bytes > 0 && total_bytes > st.store.dram_budget_bytes) {
            return Ok(());
        }

        let mut per_seq_states = BTreeMap::new();
        for sname in &self.per_seq_state_names {
            if let Some(sr) = st.engine.memory().state(sname) {
                if sr.base_dev_ptr != 0 && sr.active_bytes > 0 {
                    let len = usize::try_from(sr.active_bytes).map_err(|_| {
                        ServeError::Backend(format!("state `{sname}` size {} exceeds usize", sr.active_bytes))
                    })?;
                    let mut host_buf = vec![0u8; len];
                    st.engine
                        .memory()
                        .copy_state_d2h(sname, &mut host_buf)
                        .map_err(|e| ServeError::Backend(e.to_string()))?;
                    per_seq_states.insert(sname.clone(), host_buf);
                }
            }
        }
        let carry_buffers = self.read_carry_buffers(&st.engine)?;
        let _ = st.store.store_checkpoint(token_history, per_seq_states, carry_buffers, total_bytes);
        Ok(())
    }

    /// Attempts to restore a complete physical DRAM snapshot for `session_id` into GPU slot 1.
    /// Returns `Ok(true)` ONLY when the snapshot faithfully covers ALL sequence state and matches
    /// `expected_prefix` (when specified).
    fn try_restore_snapshot(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: Option<&[i64]>,
    ) -> Result<bool, ServeError> {
        let Some((_restored_len, restored_tokens, buffers_to_restore)) =
            st.store.prepare_restore_snapshot(session_id, expected_prefix)
        else {
            return Ok(false);
        };
        for (bname, data) in &buffers_to_restore {
            st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        st.store.mark_restored(session_id, restored_tokens);
        Ok(true)
    }

    /// Evicts slot 1, resets device sequence state, and either restores a matching complete DRAM
    /// snapshot or rebuilds `expected_prefix` cleanly from position 0.
    fn restore_or_rebuild_prefix(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: &[i64],
        sampling_params: SamplingParams,
    ) -> Result<(), ServeError> {
        let token_offset = expected_prefix.len();
        self.evict_active_and_reset(st)?;
        let restored = self.try_restore_snapshot(st, session_id, Some(expected_prefix))?;
        if !restored {
            if self.prefill_prog.is_some() {
                let _ = self.run_prefill_range(st, &[], 0, expected_prefix, sampling_params)?;
                st.store.active_gpu_session = Some(session_id.to_string());
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.token_history = expected_prefix.to_vec();
                    cur.resident_tokens = token_offset;
                }
            } else {
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.in_prefill = false;
                }
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` requested prefill at token_offset={token_offset} without resident or restorable sequence state"
                )));
            }
        }
        Ok(())
    }

    /// Runs `tokens` through the manifest's prefill program starting at `start_offset`,
    /// automatically chunking by `max_prefill_chunk`.
    fn run_prefill_range(
        &self,
        st: &mut BackendState,
        full_history_prefix: &[i64],
        start_offset: usize,
        tokens: &[i64],
        sampling: SamplingParams,
    ) -> Result<usize, ServeError> {
        let Some(ref prefill_prog) = self.prefill_prog else {
            return Ok(tokens.len().max(1));
        };
        let mut local_off = 0usize;
        let mut last_chunk_len = 1usize;
        let mut running_hist = full_history_prefix.to_vec();
        while local_off < tokens.len() {
            let end = (local_off + self.max_prefill_chunk).min(tokens.len());
            let slice = &tokens[local_off..end];
            let abs_start = start_offset + local_off;
            let positions: Vec<i32> = (0..slice.len()).map(|i| (abs_start + i) as i32).collect();
            let seq_len = (abs_start + slice.len()) as i32;
            running_hist.extend_from_slice(slice);

            let vars = build_step_vars(&self.manifest, slice.len() as u64, 1, seq_len as u64);
            populate_step_fills(
                &self.manifest,
                Some(&self.protocol),
                st.engine.memory_mut(),
                slice,
                &positions,
                seq_len,
                &running_hist,
                sampling,
            )
            .map_err(ServeError::Backend)?;
            if let Err(e) = st.engine.run_program(prefill_prog, &vars) {
                st.store.invalidate_active_residency();
                return Err(ServeError::Backend(e.to_string()));
            }

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(last_chunk_len)
    }

    fn check_token_finish(&self, tok_u32: u32, emitted_idx: usize, max_tokens: usize) -> Option<FinishReason> {
        if self.eos_token_ids.contains(&tok_u32) {
            Some(FinishReason::Stop)
        } else if self.tool_call_end_token_id == Some(tok_u32) {
            Some(FinishReason::ToolCalls)
        } else if emitted_idx + 1 >= max_tokens {
            Some(FinishReason::Length)
        } else {
            None
        }
    }

    fn decode_token_text(
        &self,
        st: &mut BackendState,
        session_id: &str,
        tok_u32: u32,
        finish_reason: Option<FinishReason>,
    ) -> Result<String, ServeError> {
        if finish_reason == Some(FinishReason::Stop) {
            match st.store.sessions.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
                Some(dec) => dec.finish(),
                None => Ok(String::new()),
            }
        } else if let Some(dec) = st.store.sessions.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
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
        st: &mut BackendState,
        session_id: &str,
        history_before: &[i64],
        resident_before: usize,
        sampling_params: SamplingParams,
    ) -> Result<(), ServeError> {
        let pos = history_before.len();
        if st.store.active_gpu_session.as_deref() != Some(session_id) || resident_before != pos {
            self.evict_active_and_reset(st)?;
            let restored = self.try_restore_snapshot(st, session_id, Some(history_before))?;
            if !restored {
                if !history_before.is_empty() && self.prefill_prog.is_some() {
                    let _ = self.run_prefill_range(st, &[], 0, history_before, sampling_params)?;
                    st.store.active_gpu_session = Some(session_id.to_string());
                    if let Some(cur) = st.store.sessions.get_mut(session_id) {
                        cur.resident_tokens = pos;
                    }
                } else if pos > 0 {
                    return Err(ServeError::Backend(format!(
                        "session `{session_id}` is not resident in GPU slot 1 and has no restorable snapshot"
                    )));
                } else {
                    st.store.active_gpu_session = Some(session_id.to_string());
                }
            }
        }
        Ok(())
    }

    fn can_run_speculative(&self, sampling: SamplingParams, requested_draft_tokens: usize) -> bool {
        if requested_draft_tokens == 1 || self.spec_block_k <= 1 {
            return false;
        }
        let Some(ref spec_prog) = self.spec_decode_prog else {
            return false;
        };
        let (Some(ref out_buf), Some(ref cnt_buf)) = (&self.output_tokens_buf, &self.accepted_count_buf) else {
            return false;
        };
        if !program_writes_buffer(&self.manifest, spec_prog, out_buf)
            || !program_writes_buffer(&self.manifest, spec_prog, cnt_buf)
        {
            return false;
        }
        program_supports_device_sampling(&self.manifest, Some(&self.protocol), spec_prog, sampling)
            || self.decode_prog.is_none()
    }
}

impl ServeBackend for CliServeBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn total_routed_expert_bytes(&self) -> u64 {
        self.total_routed_expert_bytes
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
        self.tokenizer.clone()
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
        if let Some(ref tok) = self.tokenizer {
            // Chat templates already emit BOS / special tokens.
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

    fn set_offload_policy(&self, frac_q16: u32, promote_min_k: u32) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        st.engine.set_offload_policy(frac_q16, promote_min_k);
        st.engine.sync_offload_policy_buffers().map_err(|e| ServeError::Backend(e.to_string()))?;
        Ok(())
    }

    fn resize_vmm_state(
        &self,
        state_name: &str,
        target_bytes: u64,
        _shrink_tail_first: bool,
    ) -> Result<u64, ServeError> {
        let mut st = self.lock_state()?;
        let Some(region) = st.engine.memory().state(state_name) else {
            return Ok(target_bytes);
        };
        let prev_active = region.active_bytes;
        let floor = self.state_min_active_bytes.get(state_name).copied().unwrap_or(0);
        let clamped = target_bytes.max(floor).min(region.reserved_bytes);
        if clamped == prev_active {
            return Ok(clamped);
        }
        let actual =
            st.engine.set_state_active_bytes(state_name, clamped).map_err(|e| ServeError::Backend(e.to_string()))?;
        // Unmapping sequence-scoped VRAM invalidates any live slot-1 residency.
        if self.sequence_state_names.contains(state_name) && actual < prev_active {
            st.store.invalidate_active_residency();
        }
        Ok(actual)
    }

    fn sync_state_capacity_scalar(&self, _state_name: &str, _active_bytes: u64) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        st.engine.sync_state_capacity_buffers().map_err(|e| ServeError::Backend(e.to_string()))?;
        Ok(())
    }

    fn schedule_dram_write_through(&self, session_id: &str, _kv_bytes: u64, _gdn_bytes: u64) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        self.snapshot_active_session(&mut st, session_id)
    }

    fn demote_session_to_dram(
        &self,
        session_id: &str,
        _kv_bytes: u64,
        _gdn_bytes: u64,
        already_written_through: bool,
    ) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        if st.store.active_gpu_session.as_deref() == Some(session_id)
            && (!already_written_through || !st.store.dram_snapshots.contains_key(session_id))
        {
            self.snapshot_active_session(&mut st, session_id)?;
        }
        // Lazy keep-warm: retain GPU slot 1 intact until an incompatible prompt evicts it or
        // elastic VMM unmaps sequence pages (which calls `invalidate_active_residency`), so
        // subsequent turns reuse the warm prefix anonymously with sub-second TTFT.
        Ok(())
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            max_resident_slots: 1,
            supports_batched_decode: false,
            supports_device_state_demote: !self.has_device_sequence_states,
        }
    }

    fn max_context_tokens(&self) -> Option<usize> {
        self.protocol.max_context.as_ref().and_then(|v| usize::try_from(v.max).ok()).filter(|&n| n > 0)
    }

    fn on_generation_truncated(&self, session_id: &str, accepted_tokens: usize) {
        if let Ok(mut st) = self.state.lock() {
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                let drop_excess = cur.resident_tokens.saturating_sub(accepted_tokens);
                if drop_excess > 0 && cur.token_history.len() >= drop_excess {
                    let keep = cur.token_history.len() - drop_excess;
                    cur.token_history.truncate(keep);
                }
                cur.has_pending = false;
            }
            st.store.invalidate_active_residency();
        }
    }

    fn promote_session_to_vram(&self, session_id: &str, _kv_bytes: u64, _gdn_bytes: u64) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        if st.store.active_gpu_session.as_deref() == Some(session_id) {
            return Ok(());
        }
        // Only evict and restore when a complete carry-only DRAM snapshot actually exists for
        // `session_id`; otherwise preserve lazy keep-warm slot 1 and `RecurrentCheckpoint`s so
        // `reusable_prefix_len` and `prefill_chunk` can adopt or rewind anonymously.
        if st.store.prepare_restore_snapshot(session_id, None).is_some() {
            self.evict_active_and_reset(&mut st)?;
            let _ = self.try_restore_snapshot(&mut st, session_id, None)?;
        }
        Ok(())
    }

    fn spill_session_to_nvme(&self, _session_id: &str, path: &Path, _total_bytes: u64) -> Result<u64, ServeError> {
        let st = self.lock_state()?;
        let Some(ref kv_name) = self.kv_state_name else {
            return Ok(0);
        };
        let has_backing = st.engine.memory().state(kv_name).is_some_and(|s| s.backing_host_ptr.is_some());
        if !has_backing {
            return Ok(0);
        }
        st.engine.memory().spill_state_backing_odirect(kv_name, path).map_err(|e| ServeError::Backend(e.to_string()))
    }

    fn restore_session_from_nvme(&self, _session_id: &str, path: &Path, _total_bytes: u64) -> Result<u64, ServeError> {
        let mut st = self.lock_state()?;
        let Some(ref kv_name) = self.kv_state_name else {
            return Ok(0);
        };
        let has_backing = st.engine.memory().state(kv_name).is_some_and(|s| s.backing_host_ptr.is_some());
        if !has_backing {
            return Ok(0);
        }
        st.engine
            .memory_mut()
            .restore_state_backing_odirect(kv_name, path)
            .map_err(|e| ServeError::Backend(e.to_string()))
    }

    fn reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
        let Ok(st) = self.state.lock() else {
            return 0;
        };
        st.store.reusable_prefix_len(session_id, prefix_tokens)
    }

    fn prefill_chunk(
        &self,
        session_id: &str,
        expected_prefix: &[u32],
        tokens: &[u32],
        token_offset: usize,
        is_final_chunk: bool,
        sampling: SamplingRequest,
    ) -> Result<(), ServeError> {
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

        let sampling_params = SamplingParams::from_serve_request(sampling, 42);
        let expected_i64: Vec<i64> = expected_prefix.iter().map(|&t| i64::from(t)).collect();
        let chunk_i64: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();

        let mut st = self.lock_state()?;

        // Ensure cursor exists and initialize turn state on first chunk of a turn.
        let prev_resident = {
            let cur = st.store.sessions.entry(session_id.to_string()).or_insert_with(|| SessionCursor {
                token_history: Vec::new(),
                resident_tokens: 0,
                pending_token: 0,
                has_pending: false,
                in_prefill: false,
                rng: Rng::new(sampling_params.seed),
                rng_seed: sampling.seed,
                stream_decoder: self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t))),
            });
            if !cur.in_prefill || token_offset == 0 {
                cur.in_prefill = true;
                cur.has_pending = false;
                cur.stream_decoder = self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t)));
                if sampling.seed.is_some() || cur.rng_seed.is_some() {
                    cur.rng = Rng::new(sampling_params.seed);
                    cur.rng_seed = sampling.seed;
                }
            }
            cur.resident_tokens
        };

        // Guarantee single-slot GPU isolation and exact token-verified residency at `token_offset`.
        if token_offset == 0 {
            self.evict_active_and_reset(&mut st)?;
            st.store.remove_snapshot(session_id);
            st.store.active_gpu_session = Some(session_id.to_string());
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.clear();
                cur.resident_tokens = 0;
            }
        } else if let Some((active_sid, slot_toks)) =
            st.store.active_slot_tokens().map(|(s, t)| (s.to_string(), t.to_vec()))
        {
            if slot_toks.as_slice() == expected_i64.as_slice() {
                // Fast path 1: GPU slot 1 holds the exact expected token prefix -> zero-copy adoption.
                st.store.adopt_active_slot(session_id, slot_toks);
            } else if st.store.is_pure_kv
                && slot_toks.len() > expected_i64.len()
                && slot_toks.starts_with(&expected_i64)
            {
                // Fast path 2: Pure-KV model (`PagedTokens` only, no recurrent/carry state) ->
                // free KV truncation/rewind to any matching prefix.
                st.store.adopt_active_slot(session_id, expected_i64.clone());
            } else if let Some((cp_tokens, cp_states, cp_carries)) = st.store.find_checkpoint_for_rewind(&expected_i64)
            {
                // Fast path 3: GPU slot 1 holds intact `PagedTokens` KV for `0..token_offset`
                // and a matching lightweight `RecurrentCheckpoint` exists for `expected_i64` ->
                // restore only the small `PerSeq` + `Carry` state H2D and resume incrementally.
                for (sname, data) in &cp_states {
                    st.engine
                        .memory_mut()
                        .copy_state_h2d(sname, data)
                        .map_err(|e| ServeError::Backend(e.to_string()))?;
                }
                for (bname, data) in &cp_carries {
                    st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
                }
                st.store.adopt_active_slot(session_id, cp_tokens);
            } else if active_sid == session_id && prev_resident < token_offset && expected_i64.starts_with(&slot_toks) {
                // Fast path 4: Same session still active in slot 1, missing only the small tail
                // `[prev_resident..token_offset]`.
                let gap = &expected_i64[prev_resident..token_offset];
                let _ = self.run_prefill_range(&mut st, &slot_toks, prev_resident, gap, sampling_params)?;
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.token_history = expected_i64.clone();
                    cur.resident_tokens = token_offset;
                }
                st.store.prune_checkpoints_after(token_offset);
            } else {
                // Incompatible slot residency -> evict, reset, and restore exact snapshot or rebuild.
                self.restore_or_rebuild_prefix(&mut st, session_id, &expected_i64, sampling_params)?;
            }
        } else {
            // GPU slot 1 is currently empty -> restore exact DRAM snapshot or rebuild.
            self.restore_or_rebuild_prefix(&mut st, session_id, &expected_i64, sampling_params)?;
        }

        let prefix_before = st.store.sessions.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
        // When `is_final_chunk` ends with a reasoning open-tag generation suffix (e.g. `<think>\n`)
        // and the model has mutable `PerSeq` recurrent states, split the final prefill right before
        // that suffix so Turn 2 (which omits `<think>...</think>`) hits a 100% exact checkpoint.
        let split_before_think = if is_final_chunk && !self.per_seq_state_names.is_empty() {
            self.think_suffix_candidates
                .iter()
                .find(|suf| chunk_i64.len() >= suf.len() && chunk_i64.ends_with(suf.as_slice()))
                .map(|suf| chunk_i64.len() - suf.len())
        } else {
            None
        };

        let last_chunk_len = if let Some(split) = split_before_think {
            if split == 0 {
                if !prefix_before.is_empty() {
                    self.save_recurrent_checkpoint(&mut st, prefix_before.clone())?;
                }
                self.run_prefill_range(&mut st, &prefix_before, token_offset, &chunk_i64, sampling_params)?
            } else {
                let _ = self.run_prefill_range(
                    &mut st,
                    &prefix_before,
                    token_offset,
                    &chunk_i64[..split],
                    sampling_params,
                )?;
                let mut mid_hist = prefix_before.clone();
                mid_hist.extend_from_slice(&chunk_i64[..split]);
                self.save_recurrent_checkpoint(&mut st, mid_hist.clone())?;
                self.run_prefill_range(&mut st, &mid_hist, token_offset + split, &chunk_i64[split..], sampling_params)?
            }
        } else {
            self.run_prefill_range(&mut st, &prefix_before, token_offset, &chunk_i64, sampling_params)?
        };

        let new_len = token_offset + chunk_i64.len();
        let full_hist_after = if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.token_history.extend_from_slice(&chunk_i64);
            cur.resident_tokens = new_len;
            cur.token_history.clone()
        } else {
            Vec::new()
        };

        if is_final_chunk {
            if !self.per_seq_state_names.is_empty() {
                self.save_recurrent_checkpoint(&mut st, full_hist_after)?;
            }
            let mut predicted = 0i64;
            let dev_out = self.prefill_prog.as_deref().and_then(|p| {
                find_device_output_tokens_buffer(
                    &self.manifest,
                    Some(&self.protocol),
                    p,
                    sampling_params,
                    self.logits_buf.is_some(),
                )
            });
            if let Some(ref obuf) = dev_out {
                predicted = read_int_buffer(&self.manifest, st.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
            } else if let Some(ref lbuf) = self.logits_buf {
                let row = read_logits_last_row(&self.manifest, &st.engine, lbuf, last_chunk_len)
                    .map_err(ServeError::Backend)?;
                let mut rng =
                    st.store.sessions.get(session_id).map(|c| c.rng).unwrap_or_else(|| Rng::new(sampling_params.seed));
                predicted = sample_logits(self.manifest.buffers[lbuf].dtype, &row, sampling_params, &mut rng) as i64;
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.rng = rng;
                }
            }
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.pending_token = predicted;
                cur.has_pending = true;
                cur.in_prefill = false;
            }
        }
        Ok(())
    }

    fn default_speculative_draft_tokens(&self) -> usize {
        if let (Some(ref spec_prog), Some(ref out_buf), Some(ref cnt_buf)) =
            (&self.spec_decode_prog, &self.output_tokens_buf, &self.accepted_count_buf)
        {
            if self.spec_block_k > 1
                && program_writes_buffer(&self.manifest, spec_prog, out_buf)
                && program_writes_buffer(&self.manifest, spec_prog, cnt_buf)
            {
                return self.spec_block_k;
            }
        }
        1
    }

    fn decode_step_batch(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
        speculative_draft_tokens: usize,
    ) -> Result<Vec<DecodeStepOutput>, ServeError> {
        let sampling_params = SamplingParams::from_serve_request(sampling, 42);
        if !self.can_run_speculative(sampling_params, speculative_draft_tokens) {
            return Ok(vec![self.decode_step(session_id, step_idx, max_tokens, sampling)?]);
        }

        let step_fill_sampling =
            SamplingParams { seed: sampling_params.seed.wrapping_add((step_idx + 1) as u64), ..sampling_params };
        let spec_prog = self.spec_decode_prog.as_deref().expect("checked in can_run_speculative");
        let out_buf = self.output_tokens_buf.as_deref().expect("checked in can_run_speculative");
        let cnt_buf = self.accepted_count_buf.as_deref().expect("checked in can_run_speculative");
        let block_k = self.spec_block_k;

        let mut st = self.lock_state()?;
        let (emit_tok, history_before, resident_before) = {
            let cur = st.store.sessions.get(session_id).ok_or_else(|| {
                ServeError::Backend(format!("decode_step_batch called for unknown session `{session_id}`"))
            })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step_batch called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (cur.pending_token, cur.token_history.clone(), cur.resident_tokens)
        };

        let pos = history_before.len();
        let tok0_u32 = emit_tok.max(0) as u32;
        let finish0 = self.check_token_finish(tok0_u32, step_idx, max_tokens);
        if finish0.is_some() {
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                cur.has_pending = false;
            }
            let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, finish0)?;
            return Ok(vec![DecodeStepOutput { token_id: tok0_u32, text: text0, finish_reason: finish0 }]);
        }

        self.ensure_slot_resident(&mut st, session_id, &history_before, resident_before, sampling_params)?;

        let mut round_in_tokens = vec![0i64; block_k];
        round_in_tokens[0] = emit_tok;
        let positions: Vec<i32> = (0..block_k).map(|i| (pos + i) as i32).collect();
        let seq_len = (pos + 1) as i32;
        let mut hist_with_seed = history_before;
        hist_with_seed.push(emit_tok);

        let vars = build_step_vars(&self.manifest, block_k as u64, 1, (pos + block_k) as u64);
        populate_step_fills(
            &self.manifest,
            Some(&self.protocol),
            st.engine.memory_mut(),
            &round_in_tokens,
            &positions,
            seq_len,
            &hist_with_seed,
            step_fill_sampling,
        )
        .map_err(ServeError::Backend)?;

        if let Some(ref dprog) = self.draft_prog {
            if let Err(e) = st.engine.run_program(dprog, &vars) {
                st.store.invalidate_active_residency();
                return Err(ServeError::Backend(e.to_string()));
            }
        }
        if let Err(e) = st.engine.run_program(spec_prog, &vars) {
            st.store.invalidate_active_residency();
            return Err(ServeError::Backend(e.to_string()));
        }

        let raw_cnt = read_int_buffer(&self.manifest, st.engine.memory(), cnt_buf)
            .map_err(ServeError::Backend)?
            .first()
            .copied()
            .unwrap_or(1);
        let n_acc = (raw_cnt.clamp(1, block_k as i64)) as usize;
        let all_toks = read_int_buffer(&self.manifest, st.engine.memory(), out_buf).map_err(ServeError::Backend)?;
        let accepted: Vec<i64> = all_toks.into_iter().take(n_acc).collect();
        let n_acc = accepted.len().max(1);

        let mut outputs = Vec::with_capacity(n_acc);
        let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, None)?;
        outputs.push(DecodeStepOutput { token_id: tok0_u32, text: text0, finish_reason: None });

        let mut hit_terminal = false;
        let mut emitted_accepted = 0usize;
        for (k, &tok) in accepted.iter().take(n_acc.saturating_sub(1)).enumerate() {
            let tok_u32 = tok.max(0) as u32;
            let fr = self.check_token_finish(tok_u32, step_idx + 1 + k, max_tokens);
            let text = self.decode_token_text(&mut st, session_id, tok_u32, fr)?;
            outputs.push(DecodeStepOutput { token_id: tok_u32, text, finish_reason: fr });
            emitted_accepted += 1;
            if fr.is_some() {
                hit_terminal = true;
                break;
            }
        }

        // Record only the emitted tokens (`emit_tok` + `accepted[0..emitted_accepted]`). If the
        // burst stopped early before consuming all `n_acc` device-stepped tokens, invalidate live
        // GPU slot residency because device KV/GDN stepped past the stop boundary.
        let device_overshot = hit_terminal && emitted_accepted < n_acc.saturating_sub(1);
        if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            for &tok in accepted.iter().take(emitted_accepted) {
                cur.token_history.push(tok);
            }
            if !hit_terminal {
                cur.resident_tokens = pos + n_acc;
                cur.pending_token = *accepted.last().unwrap_or(&emit_tok);
                cur.has_pending = true;
            } else {
                cur.resident_tokens = if device_overshot { 0 } else { pos + 1 + emitted_accepted };
                cur.has_pending = false;
            }
        }
        if device_overshot {
            st.store.invalidate_active_residency();
        }

        Ok(outputs)
    }

    fn decode_step(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
    ) -> Result<DecodeStepOutput, ServeError> {
        let sampling_params = SamplingParams::from_serve_request(sampling, 42);
        let step_fill_sampling =
            SamplingParams { seed: sampling_params.seed.wrapping_add((step_idx + 1) as u64), ..sampling_params };

        let mut st = self.lock_state()?;

        let (emit_tok, history_before, resident_before) = {
            let cur =
                st.store.sessions.get(session_id).ok_or_else(|| {
                    ServeError::Backend(format!("decode_step called for unknown session `{session_id}`"))
                })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (cur.pending_token, cur.token_history.clone(), cur.resident_tokens)
        };

        let pos = history_before.len();
        let tok_u32 = emit_tok.max(0) as u32;
        let finish_reason = self.check_token_finish(tok_u32, step_idx, max_tokens);

        if finish_reason.is_none() || self.prefill_prog.is_none() {
            self.ensure_slot_resident(&mut st, session_id, &history_before, resident_before, sampling_params)?;

            let mut history_after = history_before;
            history_after.push(emit_tok);
            let seq_len = (pos + 1) as i32;
            let vars = build_step_vars(&self.manifest, 1, 1, seq_len as u64);
            populate_step_fills(
                &self.manifest,
                Some(&self.protocol),
                st.engine.memory_mut(),
                &[emit_tok],
                &[pos as i32],
                seq_len,
                &history_after,
                step_fill_sampling,
            )
            .map_err(ServeError::Backend)?;

            if let Some(ref decode_prog) = self.decode_prog {
                if let Err(e) = st.engine.run_program(decode_prog, &vars) {
                    st.store.invalidate_active_residency();
                    return Err(ServeError::Backend(e.to_string()));
                }
            }

            let mut next_tok = 0i64;
            let dev_out = self.decode_prog.as_deref().and_then(|p| {
                find_device_output_tokens_buffer(
                    &self.manifest,
                    Some(&self.protocol),
                    p,
                    step_fill_sampling,
                    self.logits_buf.is_some(),
                )
            });
            if let Some(ref obuf) = dev_out {
                next_tok = read_int_buffer(&self.manifest, st.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
            } else if let Some(ref lbuf) = self.logits_buf {
                let row = read_logits_last_row(&self.manifest, &st.engine, lbuf, 1).map_err(ServeError::Backend)?;
                let mut rng =
                    st.store.sessions.get(session_id).map(|c| c.rng).unwrap_or_else(|| Rng::new(sampling_params.seed));
                next_tok = sample_logits(self.manifest.buffers[lbuf].dtype, &row, sampling_params, &mut rng) as i64;
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.rng = rng;
                }
            }
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                cur.pending_token = next_tok;
                cur.has_pending = true;
                cur.resident_tokens = pos + 1;
            }
        } else if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            cur.has_pending = false;
        }

        let text = self.decode_token_text(&mut st, session_id, tok_u32, finish_reason)?;
        Ok(DecodeStepOutput { token_id: tok_u32, text, finish_reason })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cursor(tokens: &[i64], resident_tokens: usize) -> SessionCursor {
        SessionCursor {
            token_history: tokens.to_vec(),
            resident_tokens,
            pending_token: 0,
            has_pending: false,
            in_prefill: false,
            rng: Rng::new(42),
            rng_seed: None,
            stream_decoder: None,
        }
    }

    #[test]
    fn session_store_enforces_dram_budget_eviction_and_oversized_rejection() {
        let mut store = SessionStore::new(200, false, false);

        // Session A active with 100 bytes -> stored cleanly.
        store.sessions.insert("s_a".into(), make_cursor(&[1, 2, 3], 3));
        store.active_gpu_session = Some("s_a".into());
        let stored_a = store
            .store_active_snapshot("s_a", 100, || Ok(BTreeMap::from([("carry0".into(), vec![1u8; 100])])))
            .expect("store s_a");
        assert!(stored_a);
        assert_eq!(store.dram_snapshot_bytes, 100);

        // Session B active with 100 bytes -> fills budget to exact 200 bytes.
        store.sessions.insert("s_b".into(), make_cursor(&[4, 5], 2));
        store.active_gpu_session = Some("s_b".into());
        let stored_b = store
            .store_active_snapshot("s_b", 100, || Ok(BTreeMap::from([("carry0".into(), vec![2u8; 100])])))
            .expect("store s_b");
        assert!(stored_b);
        assert_eq!(store.dram_snapshot_bytes, 200);
        assert!(store.dram_snapshots.contains_key("s_a"));
        assert!(store.dram_snapshots.contains_key("s_b"));

        // Session C needs 120 bytes -> deterministically evicts oldest key ("s_a"), keeping "s_b" would exceed 200 -> evicts both.
        store.sessions.insert("s_c".into(), make_cursor(&[9], 1));
        store.active_gpu_session = Some("s_c".into());
        let stored_c = store
            .store_active_snapshot("s_c", 120, || Ok(BTreeMap::from([("carry0".into(), vec![3u8; 120])])))
            .expect("store s_c");
        assert!(stored_c);
        assert_eq!(store.dram_snapshot_bytes, 120);
        assert!(!store.dram_snapshots.contains_key("s_a"));
        assert!(!store.dram_snapshots.contains_key("s_b"));
        assert!(store.dram_snapshots.contains_key("s_c"));

        // Session D exceeds total DRAM budget (250 > 200) -> rejected fail-closed without evicting "s_c".
        store.sessions.insert("s_d".into(), make_cursor(&[7, 8], 2));
        store.active_gpu_session = Some("s_d".into());
        let stored_d = store
            .store_active_snapshot("s_d", 250, || panic!("reader must not run when snapshot exceeds total budget"))
            .expect("over-budget skip");
        assert!(!stored_d);
        assert_eq!(store.dram_snapshot_bytes, 120);
        assert!(store.dram_snapshots.contains_key("s_c"));
    }

    #[test]
    fn session_store_reusable_prefix_len_and_restore_respect_exact_prefix_and_device_state() {
        // 1. Carry-only manifest (`has_device_sequence_states = false`): DRAM snapshots are fully restorable.
        let mut store = SessionStore::new(1024, false, false);
        store.sessions.insert("s1".into(), make_cursor(&[10, 20, 30, 40], 3));
        store.active_gpu_session = Some("s1".into());

        // Live GPU slot-1 has 3 resident tokens [10, 20, 30]:
        assert_eq!(store.reusable_prefix_len("s1", &[10, 20, 30, 99]), 3);
        assert_eq!(store.reusable_prefix_len("s1", &[10, 20, 30]), 3);
        // Shorter prefix or token mismatch MUST return 0 (never rewind/truncate non-rewindable states).
        assert_eq!(store.reusable_prefix_len("s1", &[10, 20]), 0);
        assert_eq!(store.reusable_prefix_len("s1", &[10, 21, 30, 99]), 0);
        assert_eq!(store.reusable_prefix_len("s1", &[]), 0);

        // Evict s1 -> snapshots [10, 20, 30], clears resident_tokens & active_gpu_session.
        let evicted =
            store.evict_active(32, || Ok(BTreeMap::from([("carry".into(), vec![0xAA; 32])]))).expect("evict s1");
        assert_eq!(evicted.as_deref(), Some("s1"));
        assert!(store.active_gpu_session.is_none());
        assert_eq!(store.sessions["s1"].resident_tokens, 0);

        // Reusable via complete DRAM snapshot (both by session_id and anonymously), restorable ONLY
        // when token sequence matches exactly (never length-only!).
        assert_eq!(store.reusable_prefix_len("s1", &[10, 20, 30, 50]), 3);
        assert_eq!(store.reusable_prefix_len("anon_turn2", &[10, 20, 30, 50]), 3);
        assert!(store.prepare_restore_snapshot("s1", Some(&[10, 20])).is_none());
        assert!(store.prepare_restore_snapshot("anon_turn2", Some(&[10, 99, 30])).is_none());
        let (restored_len, restored_toks, bufs) =
            store.prepare_restore_snapshot("s1", Some(&[10, 20, 30])).expect("restorable at exact prefix");
        assert_eq!(restored_len, 3);
        assert_eq!(restored_toks, vec![10, 20, 30]);
        assert_eq!(bufs, vec![("carry".to_string(), vec![0xAA; 32])]);
        store.mark_restored("s1", restored_toks);
        assert_eq!(store.active_gpu_session.as_deref(), Some("s1"));
        assert_eq!(store.sessions["s1"].resident_tokens, 3);

        // Sequence-state VMM shrink invalidates live GPU slot-1 residency.
        store.invalidate_active_residency();
        assert!(store.active_gpu_session.is_none());
        assert_eq!(store.sessions["s1"].resident_tokens, 0);

        // 2. Device-state manifest (`has_device_sequence_states = true`) with lightweight
        //    `RecurrentCheckpoint` rewind + anonymous multi-turn adoption:
        let mut dev_store = SessionStore::new(1024, true, false);
        dev_store.sessions.insert("s2".into(), make_cursor(&[1, 2, 3, 99, 100], 5));
        dev_store.active_gpu_session = Some("s2".into());
        // Checkpoint taken right before `<think>` at len=3 (tokens [1, 2, 3]) before decode added [99, 100].
        assert!(dev_store.store_checkpoint(
            vec![1, 2, 3],
            BTreeMap::from([("gdn".into(), vec![0xCC; 16])]),
            BTreeMap::new(),
            16,
        ));
        // Anonymous Turn-2 request with `<think>` stripped matches checkpoint at exact tokens [1, 2, 3]!
        assert_eq!(dev_store.reusable_prefix_len("anon_s3", &[1, 2, 3, 77, 88]), 3);
        // Same length but DIFFERENT tokens MUST NOT match checkpoint!
        assert!(dev_store.find_checkpoint_for_rewind(&[1, 9, 3]).is_none());
        let (cp_toks, cp_states, _) = dev_store.find_checkpoint_for_rewind(&[1, 2, 3]).expect("checkpoint hit");
        assert_eq!(cp_toks, vec![1, 2, 3]);
        assert_eq!(cp_states, vec![("gdn".to_string(), vec![0xCC; 16])]);

        // Eviction / reset bumps `kv_generation` and clears checkpoints so stale KV is NEVER reused!
        let _ =
            dev_store.evict_active(16, || Ok(BTreeMap::from([("carry".into(), vec![0xBB; 16])]))).expect("evict s2");
        assert_eq!(
            dev_store.reusable_prefix_len("s2", &[1, 2, 3, 4]),
            0,
            "evicted device KV/GDN state must NOT advertise reusable prefix or stale checkpoints"
        );
        assert!(dev_store.find_checkpoint_for_rewind(&[1, 2, 3]).is_none());
        assert!(dev_store.prepare_restore_snapshot("s2", Some(&[1, 2, 3])).is_none());

        // 3. Pure-KV Transformer (`is_pure_kv = true`) supports free LCP rewind <= slot_toks.len().
        let mut kv_store = SessionStore::new(1024, true, true);
        kv_store.sessions.insert("k1".into(), make_cursor(&[1, 2, 3, 4, 5], 5));
        kv_store.active_gpu_session = Some("k1".into());
        assert_eq!(kv_store.reusable_prefix_len("anon_k2", &[1, 2, 3, 99]), 3);
        assert_eq!(kv_store.reusable_prefix_len("anon_k3", &[9, 2, 3]), 0);
    }
}
