//! Production [`kern_edge_serve::ServeBackend`] implementation for `kern-edge serve`,
//! 100% driven by [`kern_edge_manifest::Protocol`], HuggingFace [`EdgeTokenizer`],
//! [`ChatRenderer`], and `manifest.chat` (zero hardcoded model names, token IDs, or
//! VMM floor bypasses).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use kern_edge_exec::Engine;
use kern_edge_manifest::{
    BufferKind, CalibRole, ChatConfig, EvalEnv, Manifest, Protocol, ReasoningParser, StateSpec, ToolParser,
};
use kern_edge_pool::FinishReason;
use kern_edge_serve::{
    ChatRenderer, DecodeStepOutput, EdgeTokenizer, SamplingRequest, ServeBackend, ServeError, StreamDecoder,
};

use crate::common::{
    build_step_vars, calib_name_for_role, find_decode_program, find_logits_buffer, find_prefill_program,
    max_total_tokens, populate_step_fills, read_logits_last_row,
};
use crate::sampler::{sample_logits, Rng, SamplingParams};

struct SessionSnapshot {
    carry_buffers: BTreeMap<String, Vec<u8>>,
    token_history: Vec<i64>,
    /// `true` only when `carry_buffers` captures the complete mutable sequence state
    /// (i.e. the manifest has no uncopyable device-resident `PagedTokens` / `PerSeq` states).
    covers_full_sequence_state: bool,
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

/// Pure-CPU session residency, DRAM snapshot accounting, budget eviction, and
/// exact-prefix reuse ledger owned by [`CliServeBackend`].
struct SessionStore {
    active_gpu_session: Option<String>,
    dram_snapshots: BTreeMap<String, SessionSnapshot>,
    dram_snapshot_bytes: u64,
    dram_budget_bytes: u64,
    has_device_sequence_states: bool,
    sessions: BTreeMap<String, SessionCursor>,
}

impl SessionStore {
    fn new(dram_budget_bytes: u64, has_device_sequence_states: bool) -> Self {
        Self {
            active_gpu_session: None,
            dram_snapshots: BTreeMap::new(),
            dram_snapshot_bytes: 0,
            dram_budget_bytes,
            has_device_sequence_states,
            sessions: BTreeMap::new(),
        }
    }

    fn remove_snapshot(&mut self, session_id: &str) {
        if let Some(old) = self.dram_snapshots.remove(session_id) {
            self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_sub(old.bytes);
        }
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
            while self.dram_snapshot_bytes.saturating_add(needed_bytes) > self.dram_budget_bytes {
                let Some(evict_id) = self.dram_snapshots.keys().next().cloned() else {
                    return Ok(false);
                };
                self.remove_snapshot(&evict_id);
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
            return Ok(None);
        };
        let _ = self.store_active_snapshot(&outgoing, needed_bytes, read_buffers)?;
        if let Some(cur) = self.sessions.get_mut(&outgoing) {
            cur.resident_tokens = 0;
        }
        self.active_gpu_session = None;
        Ok(Some(outgoing))
    }

    /// Invalidates live GPU slot-1 residency (e.g. after sequence-scoped VMM shrink).
    fn invalidate_active_residency(&mut self) {
        if let Some(active_sid) = self.active_gpu_session.take() {
            if let Some(cur) = self.sessions.get_mut(&active_sid) {
                cur.resident_tokens = 0;
            }
        }
    }

    /// Returns `(restored_len, buffers)` ONLY when `session_id` has a complete physical DRAM
    /// snapshot (`covers_full_sequence_state == true`) matching `expected_len` (when specified).
    fn prepare_restore_snapshot(
        &self,
        session_id: &str,
        expected_len: Option<usize>,
    ) -> Option<(usize, Vec<(String, Vec<u8>)>)> {
        let snap = self.dram_snapshots.get(session_id)?;
        if !snap.covers_full_sequence_state {
            return None;
        }
        if let Some(exp) = expected_len {
            if snap.token_history.len() != exp {
                return None;
            }
        }
        let buffers = snap.carry_buffers.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        Some((snap.token_history.len(), buffers))
    }

    /// Records that `session_id`'s snapshot was restored into GPU slot 1 at `restored_len`.
    fn mark_restored(&mut self, session_id: &str, restored_len: usize) {
        self.active_gpu_session = Some(session_id.to_string());
        if let Some(cur) = self.sessions.get_mut(session_id) {
            cur.resident_tokens = restored_len;
        }
    }

    /// Exact reusable prefix length for `session_id` against `prefix_tokens`:
    /// never truncates a resident or restorable prefix so non-rewindable recurrent/GDN
    /// and paged KV states stay consistent.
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
        // 1. Live GPU slot-1 residency for `session_id`.
        if self.active_gpu_session.as_deref() == Some(session_id) {
            if let Some(cur) = self.sessions.get(session_id) {
                let r = cur.resident_tokens.min(cur.token_history.len());
                return matches_exact(&cur.token_history[..r]);
            }
            return 0;
        }
        // 2. Complete restorable DRAM snapshot (only when the manifest has no uncopyable
        //    device-resident sequence states).
        if let Some(snap) = self.dram_snapshots.get(session_id) {
            if snap.covers_full_sequence_state {
                return matches_exact(&snap.token_history);
            }
        }
        0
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
    sequence_state_names: BTreeSet<String>,
    /// Hard non-shrinkable floor (`initial active_bytes`) for states lacking `fill: "state_capacity"`.
    state_min_active_bytes: BTreeMap<String, u64>,
    sequence_carry_buffers: Vec<String>,
    max_prefill_chunk: usize,
    prefill_prog: Option<String>,
    decode_prog: Option<String>,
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
        let mut sequence_state_names = BTreeSet::new();
        for s in &protocol.paged_states {
            sequence_state_names.insert(s.clone());
        }
        for s in &protocol.per_seq_states {
            sequence_state_names.insert(s.clone());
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
        let logits_buf = find_logits_buffer(&manifest, Some(&protocol));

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
            sequence_state_names,
            state_min_active_bytes,
            sequence_carry_buffers,
            max_prefill_chunk,
            prefill_prog,
            decode_prog,
            logits_buf,
            eos_token_ids,
            tool_call_end_token_id,
            tokenizer,
            chat_renderer,
            state: Mutex::new(BackendState {
                engine,
                store: SessionStore::new(dram_budget_bytes, has_device_sequence_states),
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

    /// Attempts to restore a complete physical DRAM snapshot for `session_id` into GPU slot 1.
    /// Returns `Ok(true)` ONLY when the snapshot faithfully covers ALL sequence state and matches
    /// `expected_len` (when specified).
    fn try_restore_snapshot(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_len: Option<usize>,
    ) -> Result<bool, ServeError> {
        let Some((restored_len, buffers_to_restore)) = st.store.prepare_restore_snapshot(session_id, expected_len)
        else {
            return Ok(false);
        };
        for (bname, data) in &buffers_to_restore {
            st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        st.store.mark_restored(session_id, restored_len);
        Ok(true)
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
            st.engine.run_program(prefill_prog, &vars).map_err(|e| ServeError::Backend(e.to_string()))?;

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(last_chunk_len)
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
        if st.store.active_gpu_session.as_deref() == Some(session_id) {
            if !already_written_through || !st.store.dram_snapshots.contains_key(session_id) {
                self.snapshot_active_session(&mut st, session_id)?;
            }
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.resident_tokens = 0;
            }
            st.store.active_gpu_session = None;
            st.engine.reset_sequence_state(true).map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    fn promote_session_to_vram(&self, session_id: &str, _kv_bytes: u64, _gdn_bytes: u64) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        if st.store.active_gpu_session.as_deref() == Some(session_id) {
            return Ok(());
        }
        self.evict_active_and_reset(&mut st)?;
        let _ = self.try_restore_snapshot(&mut st, session_id, None)?;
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

        let sampling_params = SamplingParams::from_serve_request(sampling, 42);
        let chunk_i64: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();

        let mut st = self.lock_state()?;

        // Ensure cursor exists and initialize turn state on first chunk of a turn.
        let (was_in_prefill, prev_history, prev_resident) = {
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
            let was = cur.in_prefill;
            if !was || token_offset == 0 {
                cur.in_prefill = true;
                cur.has_pending = false;
                cur.stream_decoder = self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t)));
                if sampling.seed.is_some() || cur.rng_seed.is_some() {
                    cur.rng = Rng::new(sampling_params.seed);
                    cur.rng_seed = sampling.seed;
                }
            }
            (was, cur.token_history.clone(), cur.resident_tokens)
        };
        let _ = was_in_prefill;

        // Guarantee single-slot GPU isolation and exact state residency at `token_offset`.
        if token_offset == 0 {
            self.evict_active_and_reset(&mut st)?;
            st.store.remove_snapshot(session_id);
            st.store.active_gpu_session = Some(session_id.to_string());
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.clear();
                cur.resident_tokens = 0;
            }
        } else if st.store.active_gpu_session.as_deref() == Some(session_id) && prev_resident == token_offset {
            // Fast path: GPU slot 1 is already physically resident for `session_id` at `token_offset`.
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.truncate(token_offset);
            }
        } else if st.store.active_gpu_session.as_deref() == Some(session_id)
            && prev_resident < token_offset
            && prev_history.len() >= token_offset
        {
            // Session is still active in slot 1, missing only the small tail `[prev_resident..token_offset]`
            // (e.g. closing tag token not fed at end of previous turn). Catch up incrementally.
            let gap = &prev_history[prev_resident..token_offset];
            let _ =
                self.run_prefill_range(&mut st, &prev_history[..prev_resident], prev_resident, gap, sampling_params)?;
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.truncate(token_offset);
                cur.resident_tokens = token_offset;
            }
        } else {
            // Session switch, demoted/evicted state, VMM shrink, or offset rewind:
            // never attend over another session's or uninitialized VRAM.
            self.evict_active_and_reset(&mut st)?;
            let restored = self.try_restore_snapshot(&mut st, session_id, Some(token_offset))?;
            if restored {
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.token_history.truncate(token_offset);
                    cur.resident_tokens = token_offset;
                }
            } else if prev_history.len() >= token_offset && self.prefill_prog.is_some() {
                // Cleanly rebuild prefix `[0..token_offset]` from position 0.
                let prefix = &prev_history[..token_offset];
                let _ = self.run_prefill_range(&mut st, &[], 0, prefix, sampling_params)?;
                st.store.active_gpu_session = Some(session_id.to_string());
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.token_history.truncate(token_offset);
                    cur.resident_tokens = token_offset;
                }
            } else {
                // Fail closed: we have neither a valid physical snapshot nor the prefix tokens.
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.in_prefill = false;
                }
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` requested prefill at token_offset={token_offset} without resident or restorable sequence state"
                )));
            }
        }

        let prefix_before = st.store.sessions.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
        let last_chunk_len =
            self.run_prefill_range(&mut st, &prefix_before, token_offset, &chunk_i64, sampling_params)?;

        let new_len = token_offset + chunk_i64.len();
        if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.token_history.extend_from_slice(&chunk_i64);
            cur.resident_tokens = new_len;
        }

        if is_final_chunk {
            let mut predicted = 0i64;
            if let Some(ref lbuf) = self.logits_buf {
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

    fn decode_step(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
    ) -> Result<DecodeStepOutput, ServeError> {
        let sampling_params = SamplingParams::from_serve_request(sampling, 42);
        let step_fill_sampling =
            SamplingParams { seed: sampling_params.seed.wrapping_add(step_idx as u64), ..sampling_params };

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
        let finish_reason = if self.eos_token_ids.contains(&tok_u32) {
            Some(FinishReason::Stop)
        } else if self.tool_call_end_token_id == Some(tok_u32) {
            Some(FinishReason::ToolCalls)
        } else if step_idx + 1 >= max_tokens {
            Some(FinishReason::Length)
        } else {
            None
        };

        if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.token_history.push(emit_tok);
        }

        if finish_reason.is_none() || self.prefill_prog.is_none() {
            // Ensure GPU slot 1 holds exact sequence state for `session_id` at `pos`.
            if st.store.active_gpu_session.as_deref() != Some(session_id) || resident_before != pos {
                self.evict_active_and_reset(&mut st)?;
                let restored = self.try_restore_snapshot(&mut st, session_id, Some(pos))?;
                if !restored {
                    if !history_before.is_empty() && self.prefill_prog.is_some() {
                        let _ = self.run_prefill_range(&mut st, &[], 0, &history_before, sampling_params)?;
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

            let history_after = st.store.sessions.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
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
                st.engine.run_program(decode_prog, &vars).map_err(|e| ServeError::Backend(e.to_string()))?;
            }

            let mut next_tok = 0i64;
            if let Some(ref lbuf) = self.logits_buf {
                let row = read_logits_last_row(&self.manifest, &st.engine, lbuf, 1).map_err(ServeError::Backend)?;
                let mut rng =
                    st.store.sessions.get(session_id).map(|c| c.rng).unwrap_or_else(|| Rng::new(sampling_params.seed));
                next_tok = sample_logits(self.manifest.buffers[lbuf].dtype, &row, sampling_params, &mut rng) as i64;
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.rng = rng;
                }
            }
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.pending_token = next_tok;
                cur.has_pending = true;
                cur.resident_tokens = pos + 1;
            }
        } else if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.has_pending = false;
        }

        let text = if finish_reason == Some(FinishReason::Stop) {
            match st.store.sessions.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
                Some(dec) => dec.finish()?,
                None => String::new(),
            }
        } else if let Some(dec) = st.store.sessions.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
            let mut piece = dec.push(tok_u32)?;
            if finish_reason.is_some() {
                piece.push_str(&dec.finish()?);
            }
            piece
        } else {
            self.detokenize(tok_u32)
        };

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
        let mut store = SessionStore::new(200, false);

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
        let mut store = SessionStore::new(1024, false);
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

        // Reusable via complete DRAM snapshot, and restorable ONLY at matching expected_len.
        assert_eq!(store.reusable_prefix_len("s1", &[10, 20, 30, 50]), 3);
        assert!(store.prepare_restore_snapshot("s1", Some(2)).is_none());
        let (restored_len, bufs) = store.prepare_restore_snapshot("s1", Some(3)).expect("restorable at len 3");
        assert_eq!(restored_len, 3);
        assert_eq!(bufs, vec![("carry".to_string(), vec![0xAA; 32])]);
        store.mark_restored("s1", restored_len);
        assert_eq!(store.active_gpu_session.as_deref(), Some("s1"));
        assert_eq!(store.sessions["s1"].resident_tokens, 3);

        // Sequence-state VMM shrink invalidates live GPU slot-1 residency.
        store.invalidate_active_residency();
        assert!(store.active_gpu_session.is_none());
        assert_eq!(store.sessions["s1"].resident_tokens, 0);

        // 2. Device-state manifest (`has_device_sequence_states = true`): DRAM snapshot cannot cover full state.
        let mut dev_store = SessionStore::new(1024, true);
        dev_store.sessions.insert("s2".into(), make_cursor(&[1, 2, 3], 3));
        dev_store.active_gpu_session = Some("s2".into());
        assert_eq!(dev_store.reusable_prefix_len("s2", &[1, 2, 3, 4]), 3);

        let _ =
            dev_store.evict_active(16, || Ok(BTreeMap::from([("carry".into(), vec![0xBB; 16])]))).expect("evict s2");
        assert_eq!(
            dev_store.reusable_prefix_len("s2", &[1, 2, 3, 4]),
            0,
            "partial carry snapshot with uncopyable device KV/GDN state must NOT advertise reusable prefix"
        );
        assert!(dev_store.prepare_restore_snapshot("s2", Some(3)).is_none());
    }
}
