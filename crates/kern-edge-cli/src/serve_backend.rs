//! Production [`kern_edge_serve::ServeBackend`] implementation for `kern-edge serve`,
//! 100% driven by [`kern_edge_manifest::Protocol`], HuggingFace [`EdgeTokenizer`],
//! [`ChatRenderer`], and `manifest.chat` (zero hardcoded model names, token IDs, or
//! VMM floor bypasses).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use kern_edge_exec::Engine;
use kern_edge_manifest::{
    BufferKind, CalibRole, ChatConfig, Manifest, Protocol, ReasoningParser, StateInfo, ToolParser,
};
use kern_edge_mem::{RamBudgetGuard, RamBudgetLedger};
use kern_edge_pool::{FinishReason, DEFAULT_MAX_TRACKED_SESSIONS};
use kern_edge_serve::{
    BackendCapabilities, ChatRenderer, DecodeStepOutput, EdgeTokenizer, SamplingRequest, ServeBackend, ServeError,
    StreamDecoder, TokenLogprob, REASONING_OPEN_TAG,
};

use crate::common::{
    build_step_vars_for_program, calib_name_for_role, find_decode_program, find_device_output_tokens_buffer,
    find_logits_buffer, find_prefill_program, max_total_tokens, program_supports_device_sampling,
    program_writes_buffer, read_int_buffer, read_logits_last_row_into, HistoryTail, SpecDecodeStep, StepFillPlan,
};
use crate::sampler::{
    sample_logits_with_scratch, splitmix64_mix, Rng, SamplerScratch, SamplingContext, SamplingParams,
};

/// Safety fallback checkpoint count cap ONLY when both `dram_budget_bytes == 0` and no
/// `RamBudgetLedger` cap exists (e.g. if OS RAM probing fails).
const UNBOUNDED_CHECKPOINT_FALLBACK_CAP: usize = 32;

/// Compares `&[i64]` against `&[u32]` without allocating a temporary `Vec<i64>`.
#[inline]
fn eq_i64_u32(a: &[i64], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x == i64::from(y))
}

/// Checks whether `a` starts with `prefix` without allocating a temporary `Vec<i64>`.
#[inline]
fn starts_with_i64_u32(a: &[i64], prefix: &[u32]) -> bool {
    a.len() >= prefix.len() && a.iter().zip(prefix.iter()).all(|(&x, &y)| x == i64::from(y))
}

/// Checks whether `prefix` (as `&[u32]`) starts with `a` (as `&[i64]`) without allocating.
#[inline]
fn starts_with_u32_i64(prefix: &[u32], a: &[i64]) -> bool {
    prefix.len() >= a.len() && prefix.iter().zip(a.iter()).all(|(&y, &x)| i64::from(y) == x)
}

/// Computes `(byte_offset, byte_len)` for slot 1 of a `PerSeq` state (`[max_seqs + 1, bytes_per_seq]`),
/// transferring ONLY slot 1 (`1 * bytes_per_seq`) instead of `(max_seqs + 1) * bytes_per_seq`.
fn per_seq_slot1_slice(info: Option<&StateInfo>, active_bytes: u64) -> (u64, u64) {
    if active_bytes == 0 {
        return (0, 0);
    }
    if let Some(bps) = info.and_then(|s| s.bytes_per_seq).filter(|&b| b > 0) {
        if bps.checked_mul(2).is_some_and(|end| end <= active_bytes) {
            return (bps, bps);
        }
        return (0, active_bytes.min(bps));
    }
    (0, active_bytes)
}

/// Drop-guarded registry of any `.spill` files tracked on disk so teardown/release never leaks
/// SSD files.
#[derive(Default)]
struct SpillFileRegistry {
    paths_by_session: BTreeMap<String, BTreeSet<PathBuf>>,
}

impl SpillFileRegistry {
    #[cfg(test)]
    fn register(&mut self, session_id: &str, path: PathBuf) {
        self.paths_by_session.entry(session_id.to_string()).or_default().insert(path);
    }

    fn unlink_session(&mut self, session_id: &str) {
        if let Some(paths) = self.paths_by_session.remove(session_id) {
            for p in paths {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

impl Drop for SpillFileRegistry {
    fn drop(&mut self) {
        for paths in self.paths_by_session.values() {
            for p in paths {
                let _ = std::fs::remove_file(p);
            }
        }
        self.paths_by_session.clear();
    }
}

struct SessionSnapshot {
    carry_buffers: BTreeMap<String, Vec<u8>>,
    token_history: Vec<i64>,
    /// `true` only when `carry_buffers` captures the complete mutable sequence state
    /// (i.e. the manifest has no uncopyable device-resident `PagedTokens` / `PerSeq` states).
    covers_full_sequence_state: bool,
    bytes: u64,
    last_used_seq: u64,
    _budget_guard: Option<RamBudgetGuard>,
}

/// Lightweight host-RAM checkpoint of slot-1 mutable recurrent states (`PerSeq`) and non-preserved
/// `Carry` buffers tied to an unbroken live GPU `kv_generation` (never duplicating multi-GiB
/// `PagedTokens` KV pages, which remain intact in-place for positions `0..kv_valid_tokens`).
struct RecurrentCheckpoint {
    kv_generation: u64,
    token_history: Vec<i64>,
    /// `state_name -> (byte_offset, slot1_bytes)` copied via `copy_state_slice_d2h`.
    per_seq_states: BTreeMap<String, (u64, Vec<u8>)>,
    carry_buffers: BTreeMap<String, Vec<u8>>,
    bytes: u64,
    last_used_seq: u64,
    is_anchor: bool,
    _budget_guard: Option<RamBudgetGuard>,
}

struct SessionCursor {
    token_history: Vec<i64>,
    /// Number of prompt tokens for the active turn (used to slice `generated_tokens` for penalties).
    prompt_len: usize,
    /// Number of prefix tokens currently physically valid in GPU slot 1 for this session.
    resident_tokens: usize,
    pending_token: i64,
    pending_logprob: Option<TokenLogprob>,
    has_pending: bool,
    in_prefill: bool,
    /// Per-request seed resolved once at turn start and shared across CPU `Rng` and device `Fill::Seed`.
    active_seed: u64,
    rng: Rng,
    rng_seed: Option<i64>,
    stream_decoder: Option<StreamDecoder>,
    last_used_seq: u64,
}

struct CheckpointRestoreData {
    token_history: Vec<i64>,
    per_seq_states: Vec<(String, u64, Vec<u8>)>,
    carry_buffers: Vec<(String, Vec<u8>)>,
}

struct SnapshotRestoreData {
    token_history: Vec<i64>,
    carry_buffers: Vec<(String, Vec<u8>)>,
}

/// Pure-CPU session residency, DRAM snapshot accounting, recurrent checkpoint rewind,
/// byte-budgeted LRU eviction, and anonymous exact-prefix reuse ledger owned by [`CliServeBackend`].
struct SessionStore {
    active_gpu_session: Option<String>,
    kv_generation: u64,
    /// Number of KV prefix positions physically intact in GPU slot 1 for `kv_generation`
    /// (may remain `> 0` on recurrent models after truncation while `resident_tokens == 0`,
    /// preserving earlier `RecurrentCheckpoint`s `<= kv_valid_tokens`).
    kv_valid_tokens: usize,
    dram_snapshots: BTreeMap<String, SessionSnapshot>,
    dram_snapshot_bytes: u64,
    checkpoints: Vec<RecurrentCheckpoint>,
    checkpoint_bytes: u64,
    dram_budget_bytes: u64,
    ram_budget: Option<Arc<RamBudgetLedger>>,
    has_device_sequence_states: bool,
    /// `true` when the manifest has only rewindable `PagedTokens` KV (no `PerSeq` recurrent states
    /// and no non-preserved `Carry` buffers), permitting free longest-common-prefix KV truncation.
    is_pure_kv: bool,
    max_sessions: usize,
    lru_clock: u64,
    sessions: BTreeMap<String, SessionCursor>,
    spill_files: SpillFileRegistry,
}

impl SessionStore {
    fn new(
        dram_budget_bytes: u64,
        ram_budget: Option<Arc<RamBudgetLedger>>,
        has_device_sequence_states: bool,
        is_pure_kv: bool,
    ) -> Self {
        Self {
            active_gpu_session: None,
            kv_generation: 0,
            kv_valid_tokens: 0,
            dram_snapshots: BTreeMap::new(),
            dram_snapshot_bytes: 0,
            checkpoints: Vec::new(),
            checkpoint_bytes: 0,
            dram_budget_bytes,
            ram_budget,
            has_device_sequence_states,
            is_pure_kv,
            max_sessions: DEFAULT_MAX_TRACKED_SESSIONS,
            lru_clock: 0,
            sessions: BTreeMap::new(),
            spill_files: SpillFileRegistry::default(),
        }
    }

    fn next_lru_seq(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_clock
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

    fn has_checkpoint_at(&self, token_len: usize) -> bool {
        self.checkpoints.iter().any(|cp| cp.kv_generation == self.kv_generation && cp.token_history.len() == token_len)
    }

    fn remove_snapshot(&mut self, session_id: &str) {
        if let Some(old) = self.dram_snapshots.remove(session_id) {
            self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_sub(old.bytes);
        }
    }

    /// Evicts the least-recently-used DRAM snapshot (replacing lexicographical `keys().next()`).
    fn evict_lru_snapshot(&mut self) -> bool {
        let victim = self.dram_snapshots.iter().min_by_key(|(_, s)| s.last_used_seq).map(|(k, _)| k.clone());
        if let Some(vid) = victim {
            self.remove_snapshot(&vid);
            true
        } else {
            false
        }
    }

    /// Evicts the least-recently-used `RecurrentCheckpoint` (preferring non-anchor checkpoints
    /// before anchor checkpoints).
    fn evict_lru_checkpoint(&mut self) -> bool {
        let victim_idx =
            self.checkpoints.iter().enumerate().min_by_key(|(_, cp)| (cp.is_anchor, cp.last_used_seq)).map(|(i, _)| i);
        if let Some(idx) = victim_idx {
            let old = self.checkpoints.remove(idx);
            self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
            true
        } else {
            false
        }
    }

    /// Releases backend cursor, snapshot, and tracked spill files for `session_id`.
    fn release_session(&mut self, session_id: &str) {
        self.remove_snapshot(session_id);
        self.spill_files.unlink_session(session_id);
        if self.active_gpu_session.as_deref() == Some(session_id) {
            self.active_gpu_session = None;
            self.kv_valid_tokens = 0;
            self.kv_generation = self.kv_generation.wrapping_add(1);
            self.clear_checkpoints();
        }
        self.sessions.remove(session_id);
    }

    /// Bounds `sessions.len()` to `max_sessions` via LRU eviction (never evicting the live GPU slot).
    fn enforce_session_cap(&mut self) {
        if self.max_sessions == 0 {
            return;
        }
        while self.sessions.len() > self.max_sessions {
            let active = self.active_gpu_session.as_deref();
            let victim = self
                .sessions
                .iter()
                .filter(|(k, c)| Some(k.as_str()) != active && !c.in_prefill)
                .min_by_key(|(_, c)| c.last_used_seq)
                .map(|(k, _)| k.clone());
            let Some(vid) = victim else {
                break;
            };
            self.remove_snapshot(&vid);
            self.spill_files.unlink_session(&vid);
            self.sessions.remove(&vid);
        }
    }

    /// Reserves `bytes` against both `dram_budget_bytes` and optional shared `RamBudgetLedger`,
    /// evicting LRU checkpoints / snapshots until space fits.
    fn reserve_dram_for_allocation(
        &mut self,
        bytes: u64,
        prefer_evict_snapshots: bool,
    ) -> Option<Option<RamBudgetGuard>> {
        if self.dram_budget_bytes > 0 && bytes > self.dram_budget_bytes {
            return None;
        }
        if let Some(ref ledger) = self.ram_budget {
            if !ledger.is_unrestricted() && bytes > ledger.limit_bytes() {
                return None;
            }
        }

        // First enforce `dram_budget_bytes` via LRU eviction.
        if self.dram_budget_bytes > 0 {
            while self.dram_snapshot_bytes.saturating_add(self.checkpoint_bytes).saturating_add(bytes)
                > self.dram_budget_bytes
            {
                if !self.evict_one(prefer_evict_snapshots) {
                    return None;
                }
            }
        }

        // Next atomically reserve from the single shared `RamBudgetLedger` (when `--ram-budget` is active).
        if let Some(ledger) = self.ram_budget.clone() {
            if !ledger.is_unrestricted() {
                loop {
                    match ledger.try_reserve(bytes) {
                        Ok(guard) => return Some(Some(guard)),
                        Err(_) => {
                            if !self.evict_one(prefer_evict_snapshots) {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        Some(None)
    }

    fn evict_one(&mut self, prefer_evict_snapshots: bool) -> bool {
        if prefer_evict_snapshots {
            if self.evict_lru_snapshot() {
                return true;
            }
            return self.evict_lru_checkpoint();
        }
        if self.evict_lru_checkpoint() {
            return true;
        }
        self.evict_lru_snapshot()
    }

    /// Stores a lightweight slot-1 recurrent checkpoint (`PerSeq` + non-preserved `Carry`) for the
    /// current unbroken GPU `kv_generation`, using byte-budgeted LRU retention (no hardcoded
    /// `MAX_RECURRENT_CHECKPOINTS = 4` FIFO cliff).
    fn store_checkpoint(
        &mut self,
        token_history: Vec<i64>,
        per_seq_states: BTreeMap<String, (u64, Vec<u8>)>,
        carry_buffers: BTreeMap<String, Vec<u8>>,
        bytes: u64,
        is_anchor: bool,
    ) -> bool {
        if token_history.is_empty() || (per_seq_states.is_empty() && carry_buffers.is_empty()) {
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

        let has_byte_cap = self.dram_budget_bytes > 0 || self.ram_budget.as_ref().is_some_and(|l| !l.is_unrestricted());
        if !has_byte_cap {
            while self.checkpoints.len() >= UNBOUNDED_CHECKPOINT_FALLBACK_CAP {
                if !self.evict_lru_checkpoint() {
                    break;
                }
            }
        }

        let Some(budget_guard) = self.reserve_dram_for_allocation(bytes, false) else {
            return false;
        };
        let lru_seq = self.next_lru_seq();
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(bytes);
        self.checkpoints.push(RecurrentCheckpoint {
            kv_generation: self.kv_generation,
            token_history,
            per_seq_states,
            carry_buffers,
            bytes,
            last_used_seq: lru_seq,
            is_anchor,
            _budget_guard: budget_guard,
        });
        true
    }

    fn active_slot_tokens(&self) -> Option<(&str, &[i64])> {
        let active_sid = self.active_gpu_session.as_deref()?;
        let cur = self.sessions.get(active_sid)?;
        let r = cur.resident_tokens.min(cur.token_history.len());
        (r > 0).then_some((active_sid, &cur.token_history[..r]))
    }

    /// Transfers GPU slot-1 ownership to `new_session_id` with zero full-history cloning when
    /// adopting or truncating in place.
    fn adopt_active_slot_len(&mut self, new_session_id: &str, adopted_len: usize) {
        let lru_seq = self.next_lru_seq();
        let old_sid = self.active_gpu_session.clone();
        if let Some(ref osid) = old_sid {
            if osid == new_session_id {
                if let Some(cur) = self.sessions.get_mut(new_session_id) {
                    cur.token_history.truncate(adopted_len);
                    cur.resident_tokens = cur.token_history.len();
                    cur.last_used_seq = lru_seq;
                }
            } else {
                // Transfer ownership of the `Vec<i64>` from the outgoing anonymous slot holder
                // without reallocating or copying 1M tokens.
                let mut transferred = if let Some(old_cur) = self.sessions.get_mut(osid) {
                    old_cur.resident_tokens = 0;
                    old_cur.has_pending = false;
                    old_cur.pending_logprob = None;
                    std::mem::take(&mut old_cur.token_history)
                } else {
                    Vec::new()
                };
                transferred.truncate(adopted_len);
                if let Some(cur) = self.sessions.get_mut(new_session_id) {
                    cur.token_history = transferred;
                    cur.resident_tokens = cur.token_history.len();
                    cur.last_used_seq = lru_seq;
                }
            }
        }
        self.active_gpu_session = Some(new_session_id.to_string());
        self.kv_valid_tokens = adopted_len;
        self.prune_checkpoints_after(adopted_len);
    }

    /// Looks up a matching checkpoint whose token sequence equals `expected_prefix` (`&[u32]`),
    /// touching its LRU timestamp and returning cloned state/carry slices for H2D restore.
    fn find_checkpoint_for_rewind_u32(&mut self, expected_prefix: &[u32]) -> Option<CheckpointRestoreData> {
        if expected_prefix.is_empty() || self.kv_valid_tokens < expected_prefix.len() {
            return None;
        }
        let kv_gen = self.kv_generation;
        let idx = self
            .checkpoints
            .iter()
            .enumerate()
            .rev()
            .find(|(_, c)| c.kv_generation == kv_gen && eq_i64_u32(&c.token_history, expected_prefix))
            .map(|(i, _)| i)?;
        let lru_seq = self.next_lru_seq();
        let cp = &mut self.checkpoints[idx];
        cp.last_used_seq = lru_seq;
        Some(CheckpointRestoreData {
            token_history: cp.token_history.clone(),
            per_seq_states: cp.per_seq_states.iter().map(|(k, (off, v))| (k.clone(), *off, v.clone())).collect(),
            carry_buffers: cp.carry_buffers.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        })
    }

    /// Snapshots `session_id` into Host DRAM ONLY for carry-only manifests without uncopyable
    /// device-resident sequence states (never takes dead `covers_full_sequence_state == false`
    /// carry snapshots). Uses true LRU eviction.
    fn store_active_snapshot<F>(
        &mut self,
        session_id: &str,
        needed_bytes: u64,
        read_buffers: F,
    ) -> Result<bool, ServeError>
    where
        F: FnOnce() -> Result<BTreeMap<String, Vec<u8>>, ServeError>,
    {
        if self.has_device_sequence_states {
            // Never waste DRAM/D2H taking unreadable carry-only snapshots on device-state models.
            return Ok(false);
        }
        if self.active_gpu_session.as_deref() != Some(session_id) {
            return Ok(false);
        }
        self.remove_snapshot(session_id);

        let Some(budget_guard) = self.reserve_dram_for_allocation(needed_bytes, true) else {
            return Ok(false);
        };

        let token_history = self
            .sessions
            .get(session_id)
            .map(|cur| cur.token_history[..cur.resident_tokens.min(cur.token_history.len())].to_vec())
            .unwrap_or_default();
        let carry_buffers = read_buffers()?;
        let lru_seq = self.next_lru_seq();

        self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_add(needed_bytes);
        self.dram_snapshots.insert(
            session_id.to_string(),
            SessionSnapshot {
                carry_buffers,
                token_history,
                covers_full_sequence_state: true,
                bytes: needed_bytes,
                last_used_seq: lru_seq,
                _budget_guard: budget_guard,
            },
        );
        Ok(true)
    }

    /// Evicts whichever session currently occupies GPU slot 1 (snapshotting carry-only manifests
    /// when applicable) and bumps `kv_generation`.
    fn evict_active<F>(&mut self, needed_bytes: u64, read_buffers: F) -> Result<Option<String>, ServeError>
    where
        F: FnOnce() -> Result<BTreeMap<String, Vec<u8>>, ServeError>,
    {
        let Some(outgoing) = self.active_gpu_session.clone() else {
            self.kv_valid_tokens = 0;
            self.kv_generation = self.kv_generation.wrapping_add(1);
            self.clear_checkpoints();
            return Ok(None);
        };
        if !self.has_device_sequence_states {
            let _ = self.store_active_snapshot(&outgoing, needed_bytes, read_buffers)?;
        }
        if let Some(cur) = self.sessions.get_mut(&outgoing) {
            cur.resident_tokens = 0;
        }
        self.active_gpu_session = None;
        self.kv_valid_tokens = 0;
        self.kv_generation = self.kv_generation.wrapping_add(1);
        self.clear_checkpoints();
        Ok(Some(outgoing))
    }

    /// Invalidates live GPU slot-1 residency (e.g. after sequence-scoped VMM shrink or exec error).
    fn invalidate_active_residency(&mut self) {
        if let Some(active_sid) = self.active_gpu_session.take() {
            if let Some(cur) = self.sessions.get_mut(&active_sid) {
                cur.resident_tokens = 0;
            }
        }
        self.kv_valid_tokens = 0;
        self.kv_generation = self.kv_generation.wrapping_add(1);
        self.clear_checkpoints();
    }

    /// Reconciles `token_history` and GPU residency after speculative burst truncation by
    /// `discarded_tokens = total_emitted - consumed`:
    /// - Truncates `cur.token_history` by exact `discarded_tokens` (never wiping the prompt!).
    /// - On `is_pure_kv` models: preserves live GPU KV residency at `cur.token_history.len()`
    ///   without calling `invalidate_active_residency()`.
    /// - On recurrent models: marks live tip non-resident (`resident_tokens = 0`) while keeping
    ///   `kv_valid_tokens` and retaining earlier `RecurrentCheckpoint`s `<= cur.token_history.len()`.
    fn on_generation_truncated(&mut self, session_id: &str, discarded_tokens: usize) {
        let mut new_len = 0usize;
        if let Some(cur) = self.sessions.get_mut(session_id) {
            let keep = cur.token_history.len().saturating_sub(discarded_tokens);
            cur.token_history.truncate(keep);
            cur.has_pending = false;
            cur.pending_logprob = None;
            new_len = cur.token_history.len();
            if self.is_pure_kv && self.active_gpu_session.as_deref() == Some(session_id) {
                cur.resident_tokens = new_len;
            } else if !self.is_pure_kv {
                cur.resident_tokens = 0;
            }
        }
        if self.active_gpu_session.as_deref() == Some(session_id) {
            if self.is_pure_kv {
                self.kv_valid_tokens = new_len;
            } else {
                self.kv_valid_tokens = self.kv_valid_tokens.min(new_len);
                self.prune_checkpoints_after(new_len);
            }
        }
    }

    /// Returns restorable token history and carry buffers ONLY when a complete physical DRAM
    /// snapshot (`covers_full_sequence_state == true`) matches `session_id` (or anonymously when
    /// `expected_prefix` is given) with exact token-sequence equality.
    fn prepare_restore_snapshot_u32(
        &mut self,
        session_id: &str,
        expected_prefix: Option<&[u32]>,
    ) -> Option<SnapshotRestoreData> {
        let matched_key = if let Some(snap) = self.dram_snapshots.get(session_id) {
            if snap.covers_full_sequence_state && expected_prefix.is_none_or(|exp| eq_i64_u32(&snap.token_history, exp))
            {
                Some(session_id.to_string())
            } else {
                None
            }
        } else {
            None
        }
        .or_else(|| {
            let exp = expected_prefix?;
            self.dram_snapshots
                .iter()
                .find(|(_, snap)| snap.covers_full_sequence_state && eq_i64_u32(&snap.token_history, exp))
                .map(|(k, _)| k.clone())
        })?;

        let lru_seq = self.next_lru_seq();
        let snap = self.dram_snapshots.get_mut(&matched_key)?;
        snap.last_used_seq = lru_seq;
        let carry_buffers = snap.carry_buffers.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        Some(SnapshotRestoreData { token_history: snap.token_history.clone(), carry_buffers })
    }

    /// Records that `session_id`'s snapshot was restored into GPU slot 1 at `restored_len`.
    fn mark_restored(&mut self, session_id: &str, restored_tokens: Vec<i64>) {
        let restored_len = restored_tokens.len();
        let lru_seq = self.next_lru_seq();
        self.active_gpu_session = Some(session_id.to_string());
        self.kv_valid_tokens = restored_len;
        if let Some(cur) = self.sessions.get_mut(session_id) {
            cur.token_history = restored_tokens;
            cur.resident_tokens = restored_len;
            cur.last_used_seq = lru_seq;
        }
    }

    /// Exact reusable prefix length for `session_id` against `prefix_tokens`, supporting:
    /// 1. Anonymous live GPU slot-1 adoption when `slot_tokens` is an exact prefix of `prefix_tokens`,
    /// 2. Free longest-common-prefix KV rewind on pure-KV (`is_pure_kv`) models,
    /// 3. Live GPU slot-1 rewind to any matching [`RecurrentCheckpoint`] in `kv_generation`
    ///    (`<= kv_valid_tokens`, even after recurrent tip truncation),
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

        // 1. Live GPU slot-1 residency (exact tail match or pure-KV LCP rewind).
        let mut best = 0usize;
        if let Some((_, slot_toks)) = self.active_slot_tokens() {
            best = if self.is_pure_kv {
                slot_toks.iter().zip(prefix_tokens.iter()).take_while(|&(&h, &t)| h == i64::from(t)).count()
            } else {
                matches_exact(slot_toks)
            };
        }
        // 2. Live GPU KV-backed `RecurrentCheckpoint` rewind (valid for any `cp <= kv_valid_tokens`).
        if self.kv_valid_tokens > 0 {
            for cp in &self.checkpoints {
                if cp.kv_generation == self.kv_generation && cp.token_history.len() <= self.kv_valid_tokens {
                    best = best.max(matches_exact(&cp.token_history));
                }
            }
        }
        if best > 0 {
            return best;
        }

        // 3. Complete restorable DRAM snapshot (carry-only manifests only).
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

/// Tokenizes a string candidate both standalone and prefixed with a sentinel word so BPE
/// merges (e.g. `\n<think>`) are captured cleanly without hardcoding token IDs.
fn encode_suffix_variants(tok: &EdgeTokenizer, text: &str, out: &mut Vec<Vec<u32>>) {
    if let Ok(ids) = tok.encode(text, false) {
        if !ids.is_empty() && !out.contains(&ids) {
            out.push(ids);
        }
    }
    // Capture BPE merge variants where preceding context influences tokenization.
    const SENTINEL: &str = "kern_edge_ctx";
    if let (Ok(base), Ok(combined)) = (tok.encode(SENTINEL, false), tok.encode(&format!("{SENTINEL}{text}"), false)) {
        let lcp = base.iter().zip(combined.iter()).take_while(|(a, b)| a == b).count();
        if lcp == base.len() && combined.len() > lcp {
            let tail = combined[lcp..].to_vec();
            if !tail.is_empty() && !out.contains(&tail) {
                out.push(tail);
            }
        }
    }
}

/// Checks if the logical concatenation `expected_prefix ++ chunk` ends with `suffix`
/// without allocating.
fn full_prompt_ends_with(expected_prefix: &[u32], chunk: &[u32], suffix: &[u32]) -> bool {
    let total = expected_prefix.len() + chunk.len();
    if suffix.is_empty() || total < suffix.len() {
        return false;
    }
    let start = total - suffix.len();
    let p_len = expected_prefix.len();
    for (i, &want) in suffix.iter().enumerate() {
        let abs = start + i;
        let got = if abs < p_len { expected_prefix[abs] } else { chunk[abs - p_len] };
        if got != want {
            return false;
        }
    }
    true
}

/// Finds the earliest (longest-suffix) split offset inside the FULL prompt `expected_prefix ++ chunk`
/// matching any candidate suffix.
fn find_full_prompt_suffix_split(expected_prefix: &[u32], chunk: &[u32], candidates: &[Vec<u32>]) -> Option<usize> {
    let total = expected_prefix.len() + chunk.len();
    candidates
        .iter()
        .filter(|suf| full_prompt_ends_with(expected_prefix, chunk, suf.as_slice()))
        .max_by_key(|suf| suf.len())
        .map(|suf| total - suf.len())
}

/// Finds all ascending absolute end offsets inside `[token_offset + 1 ..= token_offset + chunk.len()]`
/// where any declarative `StateInfo::anchor_tokens` sequence completes.
fn find_anchor_end_offsets(expected_prefix: &[u32], chunk: &[u32], anchors: &[Vec<u32>]) -> Vec<usize> {
    if anchors.is_empty() || chunk.is_empty() {
        return Vec::new();
    }
    let p_len = expected_prefix.len();
    let total = p_len + chunk.len();
    let mut ends = BTreeSet::new();
    for end_abs in (p_len + 1)..=total {
        for anc in anchors {
            let m = anc.len();
            if m == 0 || end_abs < m {
                continue;
            }
            let start_abs = end_abs - m;
            let mut matched = true;
            for (i, &want) in anc.iter().enumerate() {
                let abs = start_abs + i;
                let got = if abs < p_len { expected_prefix[abs] } else { chunk[abs - p_len] };
                if got != want {
                    matched = false;
                    break;
                }
            }
            if matched {
                ends.insert(end_abs);
                break;
            }
        }
    }
    ends.into_iter().collect()
}

struct BackendState {
    engine: Engine,
    store: SessionStore,
    fill_plan: StepFillPlan,
    sampler_scratch: SamplerScratch,
    logits_row_buf: Vec<u8>,
    positions_scratch: Vec<i32>,
    chunk_i64_scratch: Vec<i64>,
}

enum PrefillRunOutcome {
    Completed { last_chunk_len: usize },
    Cancelled { completed_tokens: usize },
}

enum SlotResolution {
    ExactAdopt,
    PureKvTruncate(usize),
    RewindCheckpoint,
    FillGap { prev_resident: usize },
    Rebuild,
}

/// Live GPU/CPU heterogeneous serving backend for `kern-edge serve`.
pub struct CliServeBackend {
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
    per_seq_state_names: Vec<String>,
    sequence_state_names: BTreeSet<String>,
    /// Hard non-shrinkable floor (`initial active_bytes`) for states lacking `fill: "state_capacity"`.
    state_min_active_bytes: BTreeMap<String, u64>,
    sequence_carry_buffers: Vec<String>,
    /// Tokenized trailing open-reasoning suffixes (including BPE-merged variants) for pre-`<think>`
    /// checkpointing across chunk boundaries.
    think_suffix_candidates: Vec<Vec<u32>>,
    /// Open-tag prefix markers (e.g. `<think>`) checked at non-final chunk boundaries so
    /// chunk-straddling `<think>\n` still hits a checkpoint before `<think>`.
    think_boundary_prefixes: Vec<Vec<u32>>,
    /// Declarative `StateInfo::anchor_tokens` sequences projected from `PerSeq` states.
    anchor_token_sequences: Vec<Vec<u32>>,
    max_prefill_chunk: usize,
    prefill_prog: Option<String>,
    prefill_emits_logits: bool,
    decode_prog: Option<String>,
    decode_emits_logits: bool,
    /// All compatible speculative decode steps sorted ascending by `block_k > 1`.
    spec_decode_steps: Vec<SpecDecodeStep>,
    logits_buf: Option<String>,
    eos_token_ids: Vec<u32>,
    tokenizer: Option<Arc<EdgeTokenizer>>,
    chat_renderer: Option<Arc<ChatRenderer>>,
    /// Base seed + monotonic request counter for distinct unseeded stochastic completions.
    seed_base: u64,
    next_seed_seq: AtomicU64,
    state: Mutex<BackendState>,
}

impl CliServeBackend {
    /// Initializes the backend from a verified `Engine` and its projected `Protocol`.
    ///
    /// When `already_initialized` is `false`, executes any `derive: true` (unless
    /// `derive_already_completed`) and `init: true` programs once; when `true`, assumes the caller
    /// (`cmd_serve`) already ran derive+init before reading post-`derive` VMM and RAM budgets.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut engine: Engine,
        protocol: Protocol,
        derive_already_completed: bool,
        already_initialized: bool,
        dram_budget_bytes: u64,
        ram_budget: Option<Arc<RamBudgetLedger>>,
        tool_parser_override: Option<ToolParser>,
        reasoning_parser_override: Option<ReasoningParser>,
        tokenizer: Option<Arc<EdgeTokenizer>>,
        chat_renderer: Option<Arc<ChatRenderer>>,
    ) -> Result<Self, String> {
        let manifest = engine.manifest().clone();

        if !already_initialized {
            engine
                .run_derive_programs(derive_already_completed)
                .map_err(|e| format!("serve derive init failed: {e}"))?;
            engine.run_init_programs().map_err(|e| format!("serve init program failed: {e}"))?;
        }

        let model_name = manifest.model.clone();

        // Read routed expert footprint strictly from `StateInfo::max_bytes_resolved`
        // (`None` when omitted — NEVER fall back to `s.reserved_bytes`!).
        let total_routed_expert_bytes =
            protocol.byte_pool_state_info().and_then(|s| s.max_bytes_resolved).filter(|&b| b > 0);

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

        let per_seq_state_names = protocol.per_seq_states.clone();
        let mut sequence_state_names = BTreeSet::new();
        for s in &protocol.paged_states {
            sequence_state_names.insert(s.clone());
        }
        for s in &protocol.per_seq_states {
            sequence_state_names.insert(s.clone());
        }

        // Build comprehensive open-reasoning suffix candidates (including `\n<think>\n`,
        // `<think>\n\n`, and BPE-merged variants) plus boundary prefixes for chunk-straddling splits.
        let mut think_suffix_candidates = Vec::new();
        let mut think_boundary_prefixes = Vec::new();
        if matches!(chat_config.reasoning_parser, Some(ReasoningParser::ThinkTags | ReasoningParser::Auto)) {
            if let Some(ref tok) = tokenizer {
                let candidates = [
                    format!("\n{REASONING_OPEN_TAG}\n\n"),
                    format!("\n{REASONING_OPEN_TAG}\n"),
                    format!("{REASONING_OPEN_TAG}\n\n"),
                    format!("{REASONING_OPEN_TAG}\n"),
                    format!("\n{REASONING_OPEN_TAG}"),
                    REASONING_OPEN_TAG.to_string(),
                ];
                for cand in &candidates {
                    encode_suffix_variants(tok, cand, &mut think_suffix_candidates);
                }
                for marker in [format!("\n{REASONING_OPEN_TAG}"), REASONING_OPEN_TAG.to_string()] {
                    encode_suffix_variants(tok, &marker, &mut think_boundary_prefixes);
                }
            }
        }

        // Project declarative `StateInfo::anchor_tokens` from all `PerSeq` states.
        let mut anchor_token_sequences = Vec::new();
        if let Some(ref tok) = tokenizer {
            for sname in &per_seq_state_names {
                if let Some(info) = protocol.state_info(sname) {
                    for anchor_str in &info.anchor_tokens {
                        if !anchor_str.is_empty() {
                            encode_suffix_variants(tok, anchor_str, &mut anchor_token_sequences);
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

        let is_pure_kv =
            has_device_sequence_states && per_seq_state_names.is_empty() && sequence_carry_buffers.is_empty();

        let eos_token_ids = tokenizer.as_ref().map(|t| t.eos_token_ids().to_vec()).unwrap_or_default();
        let fill_plan = StepFillPlan::new(&manifest, Some(&protocol), engine.memory());

        let now_nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0x5A5A_5A5A, |d| d.as_nanos() as u64);
        let seed_base = splitmix64_mix(now_nanos ^ (u64::from(std::process::id()) << 32));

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
            per_seq_state_names,
            sequence_state_names,
            state_min_active_bytes,
            sequence_carry_buffers,
            think_suffix_candidates,
            think_boundary_prefixes,
            anchor_token_sequences,
            max_prefill_chunk,
            prefill_prog,
            prefill_emits_logits,
            decode_prog,
            decode_emits_logits,
            spec_decode_steps,
            logits_buf,
            eos_token_ids,
            tokenizer,
            chat_renderer,
            seed_base,
            next_seed_seq: AtomicU64::new(1),
            state: Mutex::new(BackendState {
                engine,
                store: SessionStore::new(dram_budget_bytes, ram_budget, has_device_sequence_states, is_pure_kv),
                fill_plan,
                sampler_scratch: SamplerScratch::new(),
                logits_row_buf: Vec::new(),
                positions_scratch: Vec::new(),
                chunk_i64_scratch: Vec::new(),
            }),
        })
    }

    /// Configures a deterministic base seed for unseeded (`seed: None`) requests.
    pub fn with_base_seed(mut self, seed: u64) -> Self {
        self.seed_base = seed;
        self
    }

    /// Resolves a per-request seed (`Some(s)` preserved verbatim; `None` mixed from monotonic
    /// `AtomicU64` + SplitMix64 so concurrent/repeated unseeded turns sample distinctly).
    fn resolve_request_seed(&self, requested: Option<i64>) -> u64 {
        resolve_seed_with_counter(self.seed_base, &self.next_seed_seq, requested)
    }

    /// Total active `vram_vmm` bytes currently mapped across all elastic states in the engine.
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

    /// Snapshots carry buffers ONLY on carry-only manifests without device sequence states.
    fn snapshot_active_session(&self, st: &mut BackendState, session_id: &str) -> Result<(), ServeError> {
        if st.store.has_device_sequence_states {
            return Ok(());
        }
        let needed_bytes = self.carry_buffers_total_bytes(&st.engine);
        let engine = &st.engine;
        let _ = st.store.store_active_snapshot(session_id, needed_bytes, || self.read_carry_buffers(engine))?;
        Ok(())
    }

    /// Evicts any outgoing session occupying GPU slot 1, resets per-sequence state while
    /// preserving `preserve_on_reset` expert cache metadata, and invalidates cached scalar fills.
    fn evict_active_and_reset(&self, st: &mut BackendState) -> Result<(), ServeError> {
        let needed_bytes = self.carry_buffers_total_bytes(&st.engine);
        let engine = &st.engine;
        let _ = st.store.evict_active(needed_bytes, || self.read_carry_buffers(engine))?;
        st.engine.reset_sequence_state(true).map_err(|e| ServeError::Backend(e.to_string()))?;
        st.fill_plan.invalidate_cache();
        Ok(())
    }

    /// Snapshots ONLY slot 1 (`bytes_per_seq` via `copy_state_slice_d2h`) of mutable `PerSeq`
    /// recurrent states plus non-preserved `Carry` buffers into budgeted Host RAM.
    fn save_recurrent_checkpoint(
        &self,
        st: &mut BackendState,
        token_history: Vec<i64>,
        is_anchor: bool,
    ) -> Result<bool, ServeError> {
        if token_history.is_empty() || (self.per_seq_state_names.is_empty() && self.sequence_carry_buffers.is_empty()) {
            return Ok(false);
        }
        let mut total_bytes = self.carry_buffers_total_bytes(&st.engine);
        let mut slices: Vec<(String, u64, u64)> = Vec::with_capacity(self.per_seq_state_names.len());
        for sname in &self.per_seq_state_names {
            if let Some(sr) = st.engine.memory().state(sname) {
                if sr.base_dev_ptr != 0 && sr.active_bytes > 0 {
                    let (off, len) = per_seq_slot1_slice(self.protocol.state_info(sname), sr.active_bytes);
                    if len > 0 {
                        total_bytes = total_bytes.saturating_add(len);
                        slices.push((sname.clone(), off, len));
                    }
                }
            }
        }
        if total_bytes == 0 || (st.store.dram_budget_bytes > 0 && total_bytes > st.store.dram_budget_bytes) {
            return Ok(false);
        }
        if let Some(ref ledger) = st.store.ram_budget {
            if !ledger.is_unrestricted() && total_bytes > ledger.limit_bytes() {
                return Ok(false);
            }
        }

        let mut per_seq_states = BTreeMap::new();
        for (sname, off, len_u64) in slices {
            let len = usize::try_from(len_u64)
                .map_err(|_| ServeError::Backend(format!("state `{sname}` slot1 size {len_u64} exceeds usize")))?;
            let mut host_buf = vec![0u8; len];
            st.engine
                .memory()
                .copy_state_slice_d2h(&sname, off, &mut host_buf)
                .map_err(|e| ServeError::Backend(e.to_string()))?;
            per_seq_states.insert(sname, (off, host_buf));
        }
        let carry_buffers = self.read_carry_buffers(&st.engine)?;
        Ok(st.store.store_checkpoint(token_history, per_seq_states, carry_buffers, total_bytes, is_anchor))
    }

    /// Attempts to restore a complete physical DRAM snapshot for `session_id` into GPU slot 1.
    fn try_restore_snapshot_u32(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: Option<&[u32]>,
    ) -> Result<bool, ServeError> {
        let Some(restored) = st.store.prepare_restore_snapshot_u32(session_id, expected_prefix) else {
            return Ok(false);
        };
        for (bname, data) in &restored.carry_buffers {
            st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        st.store.mark_restored(session_id, restored.token_history);
        Ok(true)
    }

    /// Evicts slot 1, resets device sequence state, and either restores a matching complete DRAM
    /// snapshot or rebuilds `expected_prefix` cleanly from position 0 (checking `cancel` between
    /// every sub-chunk). Returns `Ok(true)` if cancelled mid-rebuild.
    fn restore_or_rebuild_prefix_u32(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: &[u32],
        sampling_params: SamplingParams,
        cancel: &AtomicBool,
    ) -> Result<bool, ServeError> {
        let token_offset = expected_prefix.len();
        self.evict_active_and_reset(st)?;
        if cancel.load(Ordering::Relaxed) {
            st.engine.request_cancel();
            return Ok(true);
        }
        let restored = self.try_restore_snapshot_u32(st, session_id, Some(expected_prefix))?;
        if !restored {
            if self.prefill_prog.is_some() {
                let prefix_i64: Vec<i64> = expected_prefix.iter().map(|&t| i64::from(t)).collect();
                match self.run_prefill_range(st, &[], 0, &prefix_i64, sampling_params, Some(cancel))? {
                    PrefillRunOutcome::Cancelled { completed_tokens } => {
                        st.store.active_gpu_session = (completed_tokens > 0).then(|| session_id.to_string());
                        st.store.kv_valid_tokens = completed_tokens;
                        if let Some(cur) = st.store.sessions.get_mut(session_id) {
                            cur.token_history.clear();
                            cur.token_history.extend_from_slice(&prefix_i64[..completed_tokens]);
                            cur.resident_tokens = completed_tokens;
                            cur.in_prefill = false;
                        }
                        return Ok(true);
                    }
                    PrefillRunOutcome::Completed { .. } => {
                        st.store.active_gpu_session = Some(session_id.to_string());
                        st.store.kv_valid_tokens = token_offset;
                        if let Some(cur) = st.store.sessions.get_mut(session_id) {
                            cur.token_history = prefix_i64;
                            cur.resident_tokens = token_offset;
                        }
                    }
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
        Ok(false)
    }

    /// Runs `tokens` through the manifest's prefill program starting at `start_offset`,
    /// automatically chunking by `max_prefill_chunk`, passing zero-copy [`HistoryTail`] for
    /// `Fill::NgramIds`, staging asynchronously via [`StepFillPlan::stage_async`],
    /// and checking `cancel` before every sub-chunk.
    fn run_prefill_range(
        &self,
        st: &mut BackendState,
        prefix_before: &[i64],
        start_offset: usize,
        tokens: &[i64],
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefillRunOutcome, ServeError> {
        let Some(ref prefill_prog) = self.prefill_prog else {
            return Ok(PrefillRunOutcome::Completed { last_chunk_len: tokens.len().max(1) });
        };
        let mut local_off = 0usize;
        let mut last_chunk_len = 1usize;
        let ngram_w = st.fill_plan.ngram_width();
        let mut carry_tail: Vec<i64> = Vec::new();

        while local_off < tokens.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                st.engine.request_cancel();
                return Ok(PrefillRunOutcome::Cancelled { completed_tokens: local_off });
            }
            st.engine.reset_cancel();

            let end = (local_off + self.max_prefill_chunk).min(tokens.len());
            let slice = &tokens[local_off..end];
            let abs_start = start_offset + local_off;
            st.positions_scratch.clear();
            st.positions_scratch.reserve(slice.len());
            for i in 0..slice.len() {
                st.positions_scratch.push((abs_start + i) as i32);
            }
            let seq_len = (abs_start + slice.len()) as i32;

            // Zero-copy rolling history tail: borrows `prefix_before` on sub-chunk 0 or a tiny
            // `<= ngram_w` tail slice across subsequent sub-chunks (`O(ngram_w)`, never `O(N^2)`).
            let hist_tail = if local_off == 0 {
                let take = prefix_before.len().min(ngram_w);
                HistoryTail {
                    base_pos: abs_start.saturating_sub(take),
                    prefix: &prefix_before[prefix_before.len().saturating_sub(take)..],
                    extra: slice,
                }
            } else {
                let take = ngram_w.min(abs_start);
                carry_tail.clear();
                let from_tokens = local_off.min(take);
                let from_prefix = take.saturating_sub(from_tokens).min(prefix_before.len());
                if from_prefix > 0 {
                    carry_tail.extend_from_slice(&prefix_before[prefix_before.len() - from_prefix..]);
                }
                if from_tokens > 0 {
                    carry_tail.extend_from_slice(&tokens[local_off - from_tokens..local_off]);
                }
                HistoryTail { base_pos: abs_start.saturating_sub(carry_tail.len()), prefix: &carry_tail, extra: slice }
            };

            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                Some(prefill_prog),
                slice.len() as u64,
                1,
                seq_len as u64,
            );
            st.fill_plan
                .stage_async(&mut st.engine, slice, &st.positions_scratch, seq_len, 1, slice.len(), hist_tail, sampling)
                .map_err(ServeError::Backend)?;
            if let Err(e) = st.engine.run_program(prefill_prog, &vars) {
                st.store.invalidate_active_residency();
                return Err(ServeError::Backend(e.to_string()));
            }

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(PrefillRunOutcome::Completed { last_chunk_len })
    }

    /// Runs `tokens` starting at `start_offset` while borrowing `cur.token_history` directly
    /// (splitting borrows of `BackendState` so ZERO full-history clone ever occurs).
    fn run_prefill_range_for_session(
        &self,
        st: &mut BackendState,
        session_id: &str,
        start_offset: usize,
        tokens: &[i64],
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefillRunOutcome, ServeError> {
        let Some(ref prefill_prog) = self.prefill_prog else {
            return Ok(PrefillRunOutcome::Completed { last_chunk_len: tokens.len().max(1) });
        };
        let mut local_off = 0usize;
        let mut last_chunk_len = 1usize;
        let ngram_w = st.fill_plan.ngram_width();
        let mut carry_tail: Vec<i64> = Vec::new();

        while local_off < tokens.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                st.engine.request_cancel();
                return Ok(PrefillRunOutcome::Cancelled { completed_tokens: local_off });
            }
            st.engine.reset_cancel();

            let end = (local_off + self.max_prefill_chunk).min(tokens.len());
            let slice = &tokens[local_off..end];
            let abs_start = start_offset + local_off;
            st.positions_scratch.clear();
            st.positions_scratch.reserve(slice.len());
            for i in 0..slice.len() {
                st.positions_scratch.push((abs_start + i) as i32);
            }
            let seq_len = (abs_start + slice.len()) as i32;

            let prefix_before: &[i64] =
                st.store.sessions.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
            let hist_tail = if local_off == 0 {
                let take = prefix_before.len().min(ngram_w);
                HistoryTail {
                    base_pos: abs_start.saturating_sub(take),
                    prefix: &prefix_before[prefix_before.len().saturating_sub(take)..],
                    extra: slice,
                }
            } else {
                let take = ngram_w.min(abs_start);
                carry_tail.clear();
                let from_tokens = local_off.min(take);
                let from_prefix = take.saturating_sub(from_tokens).min(prefix_before.len());
                if from_prefix > 0 {
                    carry_tail.extend_from_slice(&prefix_before[prefix_before.len() - from_prefix..]);
                }
                if from_tokens > 0 {
                    carry_tail.extend_from_slice(&tokens[local_off - from_tokens..local_off]);
                }
                HistoryTail { base_pos: abs_start.saturating_sub(carry_tail.len()), prefix: &carry_tail, extra: slice }
            };

            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                Some(prefill_prog),
                slice.len() as u64,
                1,
                seq_len as u64,
            );
            st.fill_plan
                .stage_async(&mut st.engine, slice, &st.positions_scratch, seq_len, 1, slice.len(), hist_tail, sampling)
                .map_err(ServeError::Backend)?;
            if let Err(e) = st.engine.run_program(prefill_prog, &vars) {
                st.store.invalidate_active_residency();
                return Err(ServeError::Backend(e.to_string()));
            }

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(PrefillRunOutcome::Completed { last_chunk_len })
    }

    /// Evaluates token stop condition (no `tool_call_end_token_id` early halt; honors
    /// `ignore_eos` and `min_tokens`).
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
        sampling_params: SamplingParams,
    ) -> Result<(), ServeError> {
        let (pos, needs_rebuild) = {
            let cur = st.store.sessions.get(session_id).ok_or_else(|| {
                ServeError::Backend(format!("ensure_slot_resident called for unknown session `{session_id}`"))
            })?;
            let pos = cur.token_history.len();
            let resident = st.store.active_gpu_session.as_deref() == Some(session_id) && cur.resident_tokens == pos;
            (pos, !resident)
        };
        if !needs_rebuild {
            return Ok(());
        }

        // Only clone `token_history` on the rare cold rebuild path (never in steady-state decode).
        let history_before = st.store.sessions.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
        self.evict_active_and_reset(st)?;
        let expected_u32: Vec<u32> = history_before.iter().map(|&t| t.max(0) as u32).collect();
        let restored = self.try_restore_snapshot_u32(st, session_id, Some(&expected_u32))?;
        if !restored {
            if !history_before.is_empty() && self.prefill_prog.is_some() {
                let _ = self.run_prefill_range(st, &[], 0, &history_before, sampling_params, None)?;
                st.store.active_gpu_session = Some(session_id.to_string());
                st.store.kv_valid_tokens = pos;
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.resident_tokens = pos;
                }
            } else if pos > 0 {
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` is not resident in GPU slot 1 and has no restorable snapshot"
                )));
            } else {
                st.store.active_gpu_session = Some(session_id.to_string());
                st.store.kv_valid_tokens = 0;
            }
        }
        Ok(())
    }

    /// Selects the widest compatible [`SpecDecodeStep`] fitting `(pos, remaining_max_tokens,
    /// requested_draft_tokens, sampling)`, falling back cleanly to 1-token `decode_step` whenever
    /// `pos + block_k > max_ctx`, `remaining_max_tokens < 2`, or sampling requires CPU logits
    ///.
    fn select_spec_decode_step(
        &self,
        pos: usize,
        remaining_max_tokens: usize,
        requested_draft_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<Option<&SpecDecodeStep>, ServeError> {
        select_compatible_spec_step(
            &self.manifest,
            Some(&self.protocol),
            &self.spec_decode_steps,
            self.decode_prog.is_some(),
            pos,
            remaining_max_tokens,
            requested_draft_tokens,
            sampling,
        )
        .map_err(ServeError::Http)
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

#[allow(clippy::too_many_arguments)]
fn select_compatible_spec_step<'a>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    steps: &'a [SpecDecodeStep],
    has_decode_fallback: bool,
    pos: usize,
    remaining_max_tokens: usize,
    requested_draft_tokens: usize,
    sampling: SamplingParams,
) -> Result<Option<&'a SpecDecodeStep>, String> {
    if requested_draft_tokens <= 1 || remaining_max_tokens < 2 || steps.is_empty() {
        return Ok(None);
    }
    let mut last_err: Option<String> = None;
    for step in steps.iter().rev() {
        if step.block_k > requested_draft_tokens || !step.fits_context(pos) {
            continue;
        }
        match program_supports_device_sampling(manifest, protocol, &step.spec_prog, sampling, has_decode_fallback) {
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

impl ServeBackend for CliServeBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn total_routed_expert_bytes(&self) -> Option<u64> {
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

    fn supports_logprobs(&self) -> bool {
        self.logits_buf.is_some()
    }

    fn release_session(&self, session_id: &str) {
        if let Ok(mut st) = self.state.lock() {
            st.store.release_session(session_id);
        }
    }

    fn abort_prefill(&self, session_id: &str) {
        if let Ok(mut st) = self.state.lock() {
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.in_prefill = false;
                cur.has_pending = false;
                cur.pending_logprob = None;
            }
        }
    }

    fn query_vmm_active_bytes(&self) -> Option<(u64, u64, u64)> {
        let st = self.state.lock().ok()?;
        let live = st.engine.memory().query_vmm_active_bytes();
        let kv = self.vmm_kv_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        let gdn = self.vmm_gdn_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        let expert = self.vmm_expert_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        Some((kv, gdn, expert))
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
        if !st.engine.memory().is_state_vmm(state_name) {
            return Ok(st.engine.memory().state(state_name).map_or(target_bytes, |r| r.active_bytes));
        }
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
        if !st.store.has_device_sequence_states
            && st.store.active_gpu_session.as_deref() == Some(session_id)
            && (!already_written_through || !st.store.dram_snapshots.contains_key(session_id))
        {
            self.snapshot_active_session(&mut st, session_id)?;
        }
        // Lazy keep-warm: retain GPU slot 1 intact until an incompatible prompt evicts it or
        // elastic VMM unmaps sequence pages (which calls `invalidate_active_residency`).
        Ok(())
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            max_resident_slots: 1,
            supports_batched_decode: false,
            // Single-slot v1 backend preserves warm VRAM (`VramIdle`) rather than
            // serializing full device KV/GDN states to DRAM.
            supports_device_state_demote: false,
        }
    }

    fn max_context_tokens(&self) -> Option<usize> {
        self.protocol.max_context.as_ref().and_then(|v| usize::try_from(v.max).ok()).filter(|&n| n > 0)
    }

    fn on_generation_truncated(&self, session_id: &str, discarded_tokens: usize) {
        if let Ok(mut st) = self.state.lock() {
            st.store.on_generation_truncated(session_id, discarded_tokens);
        }
    }

    fn promote_session_to_vram(&self, session_id: &str, _kv_bytes: u64, _gdn_bytes: u64) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        if st.store.active_gpu_session.as_deref() == Some(session_id) {
            return Ok(());
        }
        if st.store.prepare_restore_snapshot_u32(session_id, None).is_some() {
            self.evict_active_and_reset(&mut st)?;
            let _ = self.try_restore_snapshot_u32(&mut st, session_id, None)?;
        }
        Ok(())
    }

    fn spill_session_to_nvme(&self, _session_id: &str, _path: &Path, _total_bytes: u64) -> Result<u64, ServeError> {
        // Never overwrite or dump the shared global `kv_state.backing_host_ptr` slice.
        Err(ServeError::Backend(
            "per-session NVMe state spill is unsupported until per-session backing slices are implemented".into(),
        ))
    }

    fn restore_session_from_nvme(&self, _session_id: &str, _path: &Path, _total_bytes: u64) -> Result<u64, ServeError> {
        // Never blindly overwrite the shared global `kv_state.backing_host_ptr` pool.
        Err(ServeError::Backend(
            "per-session NVMe state restore is unsupported until per-session backing slices are implemented".into(),
        ))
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
        cancel: &AtomicBool,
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
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }

        let mut st = self.lock_state()?;

        // Initialize or resume cursor; resolve a fresh per-request seed at turn start.
        let (sampling_params, prev_resident) = {
            let lru_seq = st.store.next_lru_seq();
            let needs_new_turn = st.store.sessions.get(session_id).is_none_or(|c| !c.in_prefill || token_offset == 0);
            let turn_seed = if needs_new_turn {
                self.resolve_request_seed(sampling.seed)
            } else {
                st.store
                    .sessions
                    .get(session_id)
                    .map(|c| c.active_seed)
                    .unwrap_or_else(|| self.resolve_request_seed(sampling.seed))
            };
            let validated_params = SamplingParams::try_from_serve_request(sampling, turn_seed)
                .map_err(|e| ServeError::Http(e.to_string()))?;

            let cur = st.store.sessions.entry(session_id.to_string()).or_insert_with(|| SessionCursor {
                token_history: Vec::new(),
                prompt_len: 0,
                resident_tokens: 0,
                pending_token: 0,
                pending_logprob: None,
                has_pending: false,
                in_prefill: false,
                active_seed: validated_params.seed,
                rng: Rng::new(validated_params.seed),
                rng_seed: sampling.seed,
                stream_decoder: self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t))),
                last_used_seq: lru_seq,
            });
            cur.last_used_seq = lru_seq;
            if !cur.in_prefill || token_offset == 0 {
                cur.in_prefill = true;
                cur.has_pending = false;
                cur.pending_logprob = None;
                cur.active_seed = validated_params.seed;
                cur.rng = Rng::new(validated_params.seed);
                cur.rng_seed = sampling.seed;
                cur.stream_decoder = self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t)));
            }
            (validated_params, cur.resident_tokens)
        };
        st.store.enforce_session_cap();

        // Fail closed upfront on final chunk if requested sampling cannot be satisfied.
        let prefill_dev_out = if is_final_chunk {
            match self.prefill_prog.as_deref() {
                Some(p) => find_device_output_tokens_buffer(
                    &self.manifest,
                    Some(&self.protocol),
                    p,
                    sampling_params,
                    self.prefill_emits_logits,
                )
                .map_err(ServeError::Http)?,
                None => None,
            }
        } else {
            None
        };

        // Guarantee single-slot GPU isolation and exact token-verified residency at `token_offset`
        // WITHOUT cloning `expected_prefix` or `slot_toks`.
        if token_offset == 0 {
            self.evict_active_and_reset(&mut st)?;
            st.store.remove_snapshot(session_id);
            st.store.active_gpu_session = Some(session_id.to_string());
            st.store.kv_valid_tokens = 0;
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.clear();
                cur.resident_tokens = 0;
            }
        } else {
            let resolution =
                if let Some((active_sid, slot_toks)) = st.store.active_slot_tokens() {
                    if eq_i64_u32(slot_toks, expected_prefix) {
                        SlotResolution::ExactAdopt
                    } else if st.store.is_pure_kv
                        && slot_toks.len() > expected_prefix.len()
                        && starts_with_i64_u32(slot_toks, expected_prefix)
                    {
                        SlotResolution::PureKvTruncate(expected_prefix.len())
                    } else if st.store.kv_valid_tokens >= expected_prefix.len()
                        && st.store.checkpoints.iter().any(|c| {
                            c.kv_generation == st.store.kv_generation && eq_i64_u32(&c.token_history, expected_prefix)
                        })
                    {
                        SlotResolution::RewindCheckpoint
                    } else if active_sid == session_id
                        && prev_resident < token_offset
                        && starts_with_u32_i64(expected_prefix, slot_toks)
                    {
                        SlotResolution::FillGap { prev_resident }
                    } else {
                        SlotResolution::Rebuild
                    }
                } else if st.store.kv_valid_tokens >= expected_prefix.len()
                    && st.store.checkpoints.iter().any(|c| {
                        c.kv_generation == st.store.kv_generation && eq_i64_u32(&c.token_history, expected_prefix)
                    })
                {
                    // Recurrent model whose tip was invalidated by truncation (`resident_tokens == 0`)
                    // still holds valid KV `[0..kv_valid_tokens)` and a matching checkpoint!
                    SlotResolution::RewindCheckpoint
                } else {
                    SlotResolution::Rebuild
                };

            match resolution {
                SlotResolution::ExactAdopt => {
                    st.store.adopt_active_slot_len(session_id, token_offset);
                }
                SlotResolution::PureKvTruncate(len) => {
                    st.store.adopt_active_slot_len(session_id, len);
                }
                SlotResolution::RewindCheckpoint => {
                    let Some(cp) = st.store.find_checkpoint_for_rewind_u32(expected_prefix) else {
                        let cancelled = self.restore_or_rebuild_prefix_u32(
                            &mut st,
                            session_id,
                            expected_prefix,
                            sampling_params,
                            cancel,
                        )?;
                        if cancelled {
                            return Ok(());
                        }
                        // Proceed with chunk below.
                        return self.finish_prefill_chunk_body(
                            &mut st,
                            session_id,
                            expected_prefix,
                            tokens,
                            token_offset,
                            is_final_chunk,
                            sampling_params,
                            prefill_dev_out,
                            cancel,
                        );
                    };
                    for (sname, off, data) in &cp.per_seq_states {
                        st.engine
                            .memory_mut()
                            .copy_state_slice_h2d(sname, *off, data)
                            .map_err(|e| ServeError::Backend(e.to_string()))?;
                    }
                    for (bname, data) in &cp.carry_buffers {
                        st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
                    }
                    let cp_len = cp.token_history.len();
                    if let Some(old_sid) = st.store.active_gpu_session.clone() {
                        if old_sid != session_id {
                            if let Some(old_cur) = st.store.sessions.get_mut(&old_sid) {
                                old_cur.resident_tokens = 0;
                                old_cur.has_pending = false;
                            }
                        }
                    }
                    st.store.active_gpu_session = Some(session_id.to_string());
                    st.store.kv_valid_tokens = cp_len;
                    if let Some(cur) = st.store.sessions.get_mut(session_id) {
                        cur.token_history = cp.token_history;
                        cur.resident_tokens = cp_len;
                    }
                    st.store.prune_checkpoints_after(cp_len);
                }
                SlotResolution::FillGap { prev_resident } => {
                    let gap_i64: Vec<i64> =
                        expected_prefix[prev_resident..token_offset].iter().map(|&t| i64::from(t)).collect();
                    match self.run_prefill_range_for_session(
                        &mut st,
                        session_id,
                        prev_resident,
                        &gap_i64,
                        sampling_params,
                        Some(cancel),
                    )? {
                        PrefillRunOutcome::Cancelled { completed_tokens } => {
                            let res_len = prev_resident + completed_tokens;
                            st.store.kv_valid_tokens = res_len;
                            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                                cur.token_history.extend_from_slice(&gap_i64[..completed_tokens]);
                                cur.resident_tokens = res_len;
                                cur.in_prefill = false;
                            }
                            return Ok(());
                        }
                        PrefillRunOutcome::Completed { .. } => {
                            st.store.kv_valid_tokens = token_offset;
                            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                                cur.token_history.extend_from_slice(&gap_i64);
                                cur.resident_tokens = token_offset;
                            }
                            st.store.prune_checkpoints_after(token_offset);
                        }
                    }
                }
                SlotResolution::Rebuild => {
                    let cancelled = self.restore_or_rebuild_prefix_u32(
                        &mut st,
                        session_id,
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
            &mut st,
            session_id,
            expected_prefix,
            tokens,
            token_offset,
            is_final_chunk,
            sampling_params,
            prefill_dev_out,
            cancel,
        )
    }

    fn default_speculative_draft_tokens(&self) -> usize {
        self.spec_decode_steps.last().map_or(1, |s| s.block_k)
    }

    fn decode_step_batch(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
        speculative_draft_tokens: usize,
    ) -> Result<Vec<DecodeStepOutput>, ServeError> {
        let mut st = self.lock_state()?;
        let (emit_tok, emit_logprob, pos, active_seed) = {
            let cur = st.store.sessions.get_mut(session_id).ok_or_else(|| {
                ServeError::Backend(format!("decode_step_batch called for unknown session `{session_id}`"))
            })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step_batch called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (cur.pending_token, cur.pending_logprob.take(), cur.token_history.len(), cur.active_seed)
        };
        let sampling_params = SamplingParams::try_from_serve_request(sampling, active_seed)
            .map_err(|e| ServeError::Http(e.to_string()))?;

        let remaining_max_tokens = max_tokens.saturating_sub(step_idx);
        let selected_spec =
            self.select_spec_decode_step(pos, remaining_max_tokens, speculative_draft_tokens, sampling_params)?;
        let Some(spec_step) = selected_spec else {
            // Restore `pending_logprob` before delegating to 1-token `decode_step`.
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.pending_logprob = emit_logprob;
            }
            drop(st);
            return Ok(vec![self.decode_step(session_id, step_idx, max_tokens, sampling)?]);
        };

        let tok0_u32 = emit_tok.max(0) as u32;
        let finish0 = self.check_token_finish(tok0_u32, step_idx, max_tokens, sampling_params);
        if finish0.is_some() {
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                cur.has_pending = false;
            }
            let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, finish0)?;
            return Ok(vec![DecodeStepOutput {
                token_id: tok0_u32,
                text: text0,
                finish_reason: finish0,
                logprob: emit_logprob,
            }]);
        }

        self.ensure_slot_resident(&mut st, session_id, sampling_params)?;

        let step_fill_sampling =
            SamplingParams { seed: active_seed.wrapping_add((step_idx + 1) as u64), ..sampling_params };
        let spec_res = {
            let st_ref: &mut BackendState = &mut st;
            let hist_slice: &[i64] =
                st_ref.store.sessions.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
            match spec_step.execute_round(
                &mut st_ref.engine,
                &self.manifest,
                Some(&self.protocol),
                &mut st_ref.fill_plan,
                pos,
                emit_tok,
                hist_slice,
                step_fill_sampling,
            ) {
                Ok(r) => r,
                Err(e) => {
                    st_ref.store.invalidate_active_residency();
                    return Err(ServeError::Backend(e));
                }
            }
        };

        let accepted = spec_res.accepted_tokens;
        let n_acc = accepted.len().max(1);

        let mut outputs = Vec::with_capacity(n_acc);
        let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, None)?;
        outputs.push(DecodeStepOutput { token_id: tok0_u32, text: text0, finish_reason: None, logprob: emit_logprob });

        let mut hit_terminal = false;
        let mut emitted_accepted = 0usize;
        for (k, &tok) in accepted.iter().take(n_acc.saturating_sub(1)).enumerate() {
            let tok_u32 = tok.max(0) as u32;
            let fr = self.check_token_finish(tok_u32, step_idx + 1 + k, max_tokens, sampling_params);
            let text = self.decode_token_text(&mut st, session_id, tok_u32, fr)?;
            outputs.push(DecodeStepOutput { token_id: tok_u32, text, finish_reason: fr, logprob: None });
            emitted_accepted += 1;
            if fr.is_some() {
                hit_terminal = true;
                break;
            }
        }

        // Record only emitted tokens (`emit_tok` + `accepted[0..emitted_accepted]`).
        // On `device_overshot`:
        // - `is_pure_kv`: keep GPU slot-1 residency at `cur.token_history.len()` (NO invalidate!).
        // - recurrent (`!is_pure_kv`): mark tip non-resident (`resident_tokens = 0`) while keeping
        //   KV pages valid and retaining earlier `RecurrentCheckpoint`s `<= cur.token_history.len()`.
        let device_overshot = hit_terminal && emitted_accepted < n_acc.saturating_sub(1);
        let final_hist_len = pos + 1 + emitted_accepted;
        let is_pure_kv = st.store.is_pure_kv;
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
                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { final_hist_len };
                cur.has_pending = false;
            }
        }
        if !hit_terminal {
            st.store.kv_valid_tokens = pos + n_acc;
        } else if device_overshot && !is_pure_kv {
            st.store.kv_valid_tokens = final_hist_len;
            st.store.prune_checkpoints_after(final_hist_len);
        } else {
            st.store.kv_valid_tokens = final_hist_len;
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
        let mut st_guard = self.lock_state()?;
        let st: &mut BackendState = &mut st_guard;

        let (emit_tok, emit_logprob, pos, active_seed) = {
            let cur =
                st.store.sessions.get_mut(session_id).ok_or_else(|| {
                    ServeError::Backend(format!("decode_step called for unknown session `{session_id}`"))
                })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (cur.pending_token, cur.pending_logprob.take(), cur.token_history.len(), cur.active_seed)
        };

        let sampling_params = SamplingParams::try_from_serve_request(sampling, active_seed)
            .map_err(|e| ServeError::Http(e.to_string()))?;
        let step_fill_sampling =
            SamplingParams { seed: active_seed.wrapping_add((step_idx + 1) as u64), ..sampling_params };

        let tok_u32 = emit_tok.max(0) as u32;
        let finish_reason = self.check_token_finish(tok_u32, step_idx, max_tokens, sampling_params);

        if finish_reason.is_none() || self.prefill_prog.is_none() {
            // Fail closed BEFORE executing decode if sampling cannot be satisfied.
            let dev_out = match self.decode_prog.as_deref() {
                Some(p) => find_device_output_tokens_buffer(
                    &self.manifest,
                    Some(&self.protocol),
                    p,
                    step_fill_sampling,
                    self.decode_emits_logits,
                )
                .map_err(ServeError::Http)?,
                None => None,
            };

            self.ensure_slot_resident(st, session_id, sampling_params)?;

            // Zero-copy `HistoryTail` borrowing `&cur.token_history` + `&[emit_tok]` (eliminates
            // `16 MiB/tok` `token_history.clone()+push` churn) + async fill staging.
            let seq_len = (pos + 1) as i32;
            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                self.decode_prog.as_deref(),
                1,
                1,
                seq_len as u64,
            );
            let tok_arr = [emit_tok];
            let pos_arr = [pos as i32];
            {
                let hist_slice: &[i64] =
                    st.store.sessions.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                let hist_tail = HistoryTail::tail_with_extra(hist_slice, &tok_arr, st.fill_plan.ngram_width());
                st.fill_plan
                    .stage_async(&mut st.engine, &tok_arr, &pos_arr, seq_len, 1, 1, hist_tail, step_fill_sampling)
                    .map_err(ServeError::Backend)?;
            }

            if let Some(ref decode_prog) = self.decode_prog {
                st.engine.reset_cancel();
                if let Err(e) = st.engine.run_program(decode_prog, &vars) {
                    st.store.invalidate_active_residency();
                    return Err(ServeError::Backend(e.to_string()));
                }
            }

            // Commit `emit_tok` to history BEFORE sampling token `step_idx + 1` so penalties and
            // `min_tokens` see exact `generated_tokens` (length == `step_idx + 1`).
            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                cur.resident_tokens = pos + 1;
            }
            st.store.kv_valid_tokens = pos + 1;

            let (next_tok, next_lp) = if let Some(ref obuf) = dev_out {
                let tok = read_int_buffer(&self.manifest, st.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
                (tok, None)
            } else if let Some(ref lbuf) = self.logits_buf {
                read_logits_last_row_into(&self.manifest, &st.engine, lbuf, 1, &mut st.logits_row_buf)
                    .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;
                let (mut rng, prompt_len, hist_len) = st
                    .store
                    .sessions
                    .get(session_id)
                    .map(|c| (c.rng, c.prompt_len, c.token_history.len()))
                    .unwrap_or_else(|| (Rng::new(active_seed), 0, 0));
                let p_split = prompt_len.min(hist_len);
                let sampled = {
                    let hist: &[i64] =
                        st.store.sessions.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    let ctx = SamplingContext {
                        prompt_tokens: &hist[..p_split],
                        generated_tokens: &hist[p_split..],
                        eos_token_ids: &self.eos_token_ids,
                    };
                    sample_logits_with_scratch(
                        dtype,
                        &st.logits_row_buf,
                        sampling_params,
                        ctx,
                        &mut rng,
                        &mut st.sampler_scratch,
                    )
                    .map_err(|e| ServeError::Backend(e.to_string()))?
                };
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.rng = rng;
                }
                let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                (sampled.token_id as i64, lp)
            } else {
                (0i64, None)
            };

            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.pending_token = next_tok;
                cur.pending_logprob = next_lp;
                cur.has_pending = true;
            }
        } else if let Some(cur) = st.store.sessions.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            cur.has_pending = false;
        }

        let text = self.decode_token_text(st, session_id, tok_u32, finish_reason)?;
        Ok(DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob })
    }
}

impl CliServeBackend {
    /// Executes the current prefill chunk body, splitting cleanly at:
    /// 1. Declarative `StateInfo::anchor_tokens` boundaries,
    /// 2. Full-prompt `<think>` / open-reasoning suffixes (including chunk-straddling suffixes
    ///    and BPE merges),
    ///
    /// while skipping the redundant `+2`-token post-`<think>` checkpoint and checking `cancel`
    /// before every sub-chunk.
    #[allow(clippy::too_many_arguments)]
    fn finish_prefill_chunk_body(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: &[u32],
        tokens: &[u32],
        token_offset: usize,
        is_final_chunk: bool,
        sampling_params: SamplingParams,
        prefill_dev_out: Option<String>,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError> {
        st.chunk_i64_scratch.clear();
        st.chunk_i64_scratch.reserve(tokens.len());
        for &t in tokens {
            st.chunk_i64_scratch.push(i64::from(t));
        }
        let chunk_i64 = std::mem::take(&mut st.chunk_i64_scratch);
        let result = self.finish_prefill_chunk_inner(
            st,
            session_id,
            expected_prefix,
            tokens,
            &chunk_i64,
            token_offset,
            is_final_chunk,
            sampling_params,
            prefill_dev_out,
            cancel,
        );
        st.chunk_i64_scratch = chunk_i64;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_prefill_chunk_inner(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: &[u32],
        tokens: &[u32],
        chunk_i64: &[i64],
        token_offset: usize,
        is_final_chunk: bool,
        sampling_params: SamplingParams,
        prefill_dev_out: Option<String>,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError> {
        let has_recurrent = !self.per_seq_state_names.is_empty();
        let total_end = token_offset + chunk_i64.len();

        // Collect all checkpoint split offsets `(abs_offset, is_anchor)` inside this chunk.
        let mut splits: BTreeMap<usize, bool> = BTreeMap::new();
        let mut has_pre_think_checkpoint = false;

        if has_recurrent {
            // 1. Declarative `StateInfo::anchor_tokens` boundaries.
            for end_abs in find_anchor_end_offsets(expected_prefix, tokens, &self.anchor_token_sequences) {
                if end_abs > token_offset && end_abs <= total_end {
                    splits.insert(end_abs, true);
                }
            }
            // 2. Full-prompt `<think>` suffix splitting (handles BPE merges & chunk boundaries).
            if is_final_chunk {
                if let Some(split_abs) =
                    find_full_prompt_suffix_split(expected_prefix, tokens, &self.think_suffix_candidates)
                {
                    if split_abs >= token_offset && split_abs < total_end {
                        splits.entry(split_abs).or_insert(false);
                        has_pre_think_checkpoint = true;
                    } else if split_abs < token_offset && st.store.has_checkpoint_at(split_abs) {
                        // Already checkpointed right before `<think>` in the preceding chunk!
                        has_pre_think_checkpoint = true;
                    }
                }
            } else if let Some(split_abs) =
                find_full_prompt_suffix_split(expected_prefix, tokens, &self.think_boundary_prefixes)
            {
                // Chunk ends with `<think>` (may straddle `<think>\n` across chunks):
                // checkpoint right BEFORE `<think>` so the next chunk's `\n` still hits exact reuse!
                if split_abs >= token_offset && split_abs < total_end {
                    splits.entry(split_abs).or_insert(false);
                }
            }
        }

        // Execute sub-ranges separated by checkpoint split offsets, updating `cur.token_history`
        // incrementally so we NEVER clone full history except inside `save_recurrent_checkpoint`.
        let mut cursor_rel = 0usize;
        let mut last_chunk_len = 1usize;

        for (split_abs, is_anchor) in splits {
            let split_rel = split_abs.saturating_sub(token_offset).min(chunk_i64.len());
            if split_rel > cursor_rel {
                match self.run_prefill_range_for_session(
                    st,
                    session_id,
                    token_offset + cursor_rel,
                    &chunk_i64[cursor_rel..split_rel],
                    sampling_params,
                    Some(cancel),
                )? {
                    PrefillRunOutcome::Cancelled { completed_tokens } => {
                        let done_end = cursor_rel + completed_tokens;
                        let new_res = token_offset + done_end;
                        st.store.kv_valid_tokens = new_res;
                        if let Some(cur) = st.store.sessions.get_mut(session_id) {
                            cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..done_end]);
                            cur.resident_tokens = new_res;
                            cur.in_prefill = false;
                        }
                        return Ok(());
                    }
                    PrefillRunOutcome::Completed { last_chunk_len: lcl } => {
                        last_chunk_len = lcl;
                        let new_res = token_offset + split_rel;
                        st.store.kv_valid_tokens = new_res;
                        if let Some(cur) = st.store.sessions.get_mut(session_id) {
                            cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..split_rel]);
                            cur.resident_tokens = new_res;
                        }
                        cursor_rel = split_rel;
                    }
                }
            }
            if split_abs > 0 {
                let hist_snap = st.store.sessions.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
                let _ = self.save_recurrent_checkpoint(st, hist_snap, is_anchor)?;
            }
        }

        if cursor_rel < chunk_i64.len() {
            match self.run_prefill_range_for_session(
                st,
                session_id,
                token_offset + cursor_rel,
                &chunk_i64[cursor_rel..],
                sampling_params,
                Some(cancel),
            )? {
                PrefillRunOutcome::Cancelled { completed_tokens } => {
                    let done_end = cursor_rel + completed_tokens;
                    let new_res = token_offset + done_end;
                    st.store.kv_valid_tokens = new_res;
                    if let Some(cur) = st.store.sessions.get_mut(session_id) {
                        cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..done_end]);
                        cur.resident_tokens = new_res;
                        cur.in_prefill = false;
                    }
                    return Ok(());
                }
                PrefillRunOutcome::Completed { last_chunk_len: lcl } => {
                    last_chunk_len = lcl;
                    st.store.kv_valid_tokens = total_end;
                    if let Some(cur) = st.store.sessions.get_mut(session_id) {
                        cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..]);
                        cur.resident_tokens = total_end;
                    }
                }
            }
        }

        if is_final_chunk {
            // Drop the redundant `+2`-token post-`<think>` checkpoint when a pre-`<think>`
            // checkpoint was already captured for this turn!
            if has_recurrent && !has_pre_think_checkpoint && !st.store.has_checkpoint_at(total_end) {
                let hist_snap = st.store.sessions.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
                let _ = self.save_recurrent_checkpoint(st, hist_snap, false)?;
            }

            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.prompt_len = cur.token_history.len();
            }

            let (predicted, pending_lp) = if let Some(ref obuf) = prefill_dev_out {
                let tok = read_int_buffer(&self.manifest, st.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
                (tok, None)
            } else if let Some(ref lbuf) = self.logits_buf {
                read_logits_last_row_into(&self.manifest, &st.engine, lbuf, last_chunk_len, &mut st.logits_row_buf)
                    .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;
                let mut rng =
                    st.store.sessions.get(session_id).map(|c| c.rng).unwrap_or_else(|| Rng::new(sampling_params.seed));
                let sampled = {
                    let prompt_hist: &[i64] =
                        st.store.sessions.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    let ctx = SamplingContext {
                        prompt_tokens: prompt_hist,
                        generated_tokens: &[],
                        eos_token_ids: &self.eos_token_ids,
                    };
                    sample_logits_with_scratch(
                        dtype,
                        &st.logits_row_buf,
                        sampling_params,
                        ctx,
                        &mut rng,
                        &mut st.sampler_scratch,
                    )
                    .map_err(|e| ServeError::Backend(e.to_string()))?
                };
                if let Some(cur) = st.store.sessions.get_mut(session_id) {
                    cur.rng = rng;
                }
                let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                (sampled.token_id as i64, lp)
            } else {
                (0i64, None)
            };

            if let Some(cur) = st.store.sessions.get_mut(session_id) {
                cur.pending_token = predicted;
                cur.pending_logprob = pending_lp;
                cur.has_pending = true;
                cur.in_prefill = false;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::{verify, ArenaTier, StateKind};

    fn make_cursor(tokens: &[i64], resident_tokens: usize, lru_seq: u64) -> SessionCursor {
        SessionCursor {
            token_history: tokens.to_vec(),
            prompt_len: tokens.len(),
            resident_tokens,
            pending_token: 0,
            pending_logprob: None,
            has_pending: false,
            in_prefill: false,
            active_seed: 42,
            rng: Rng::new(42),
            rng_seed: None,
            stream_decoder: None,
            last_used_seq: lru_seq,
        }
    }

    #[test]
    fn session_store_enforces_lru_dram_eviction_oversized_rejection_and_bounded_sessions() {
        let mut store = SessionStore::new(200, None, false, false);

        // Session "sess_10" inserted FIRST (oldest LRU), "sess_2" SECOND (newer LRU).
        // Under lexicographical BTreeMap eviction "sess_10" < "sess_2"; touch "sess_10" to verify true LRU!
        store.sessions.insert("sess_10".into(), make_cursor(&[1, 2, 3], 3, 1));
        store.active_gpu_session = Some("sess_10".into());
        assert!(store
            .store_active_snapshot("sess_10", 100, || Ok(BTreeMap::from([("carry0".into(), vec![1u8; 100])])))
            .expect("store sess_10"));

        store.sessions.insert("sess_2".into(), make_cursor(&[4, 5], 2, 2));
        store.active_gpu_session = Some("sess_2".into());
        assert!(store
            .store_active_snapshot("sess_2", 100, || Ok(BTreeMap::from([("carry0".into(), vec![2u8; 100])])))
            .expect("store sess_2"));
        assert_eq!(store.dram_snapshot_bytes, 200);

        // Touch "sess_10" via prepare_restore_snapshot_u32 so "sess_2" is now the LRU victim!
        assert!(store.prepare_restore_snapshot_u32("sess_10", Some(&[1, 2, 3])).is_some());

        // Session "sess_3" needs 100 bytes -> MUST evict LRU "sess_2" and KEEP fresher "sess_10"!
        store.sessions.insert("sess_3".into(), make_cursor(&[9], 1, 3));
        store.active_gpu_session = Some("sess_3".into());
        assert!(store
            .store_active_snapshot("sess_3", 100, || Ok(BTreeMap::from([("carry0".into(), vec![3u8; 100])])))
            .expect("store sess_3"));
        assert_eq!(store.dram_snapshot_bytes, 200);
        assert!(store.dram_snapshots.contains_key("sess_10"), "recently used sess_10 must survive LRU eviction");
        assert!(!store.dram_snapshots.contains_key("sess_2"), "LRU sess_2 must be evicted first");
        assert!(store.dram_snapshots.contains_key("sess_3"));

        // Session "sess_big" exceeds total DRAM budget (250 > 200) -> rejected fail-closed without evicting.
        store.sessions.insert("sess_big".into(), make_cursor(&[7, 8], 2, 4));
        store.active_gpu_session = Some("sess_big".into());
        let stored_d = store
            .store_active_snapshot("sess_big", 250, || panic!("reader must not run when snapshot exceeds total budget"))
            .expect("over-budget skip");
        assert!(!stored_d);
        assert_eq!(store.dram_snapshot_bytes, 200);

        // `release_session` removes cursor + snapshot cleanly.
        store.release_session("sess_10");
        assert!(!store.sessions.contains_key("sess_10"));
        assert!(!store.dram_snapshots.contains_key("sess_10"));
        assert_eq!(store.dram_snapshot_bytes, 100);
    }

    #[test]
    fn device_state_store_skips_dead_carry_snapshots_and_uses_ram_budget_lru_checkpoints() {
        // On device-state models, carry-only snapshots are never taken;
        // checkpoints use byte-budgeted LRU (NO `MAX_RECURRENT_CHECKPOINTS = 4` FIFO cliff!).
        let ledger = RamBudgetLedger::new(100);
        let mut store = SessionStore::new(100, Some(Arc::clone(&ledger)), true, false);
        store.sessions.insert("s1".into(), make_cursor(&[1, 2, 3, 4, 5, 6, 7], 7, 1));
        store.active_gpu_session = Some("s1".into());
        store.kv_valid_tokens = 7;

        // Carry snapshot MUST be skipped on device-state models (0 bytes wasted).
        let snap_stored = store
            .store_active_snapshot("s1", 16, || panic!("must not snapshot dead carry on device-state model"))
            .expect("skip dead carry");
        assert!(!snap_stored);
        assert_eq!(store.dram_snapshot_bytes, 0);

        // Store 6 checkpoints of 15 bytes each (= 90 <= 100): ALL 6 survive (no 4-entry FIFO cap!).
        for len in 1..=6 {
            let hist: Vec<i64> = (1..=len as i64).collect();
            assert!(store.store_checkpoint(
                hist,
                BTreeMap::from([("gdn".into(), (15, vec![len as u8; 15]))]),
                BTreeMap::new(),
                15,
                false,
            ));
        }
        assert_eq!(store.checkpoints.len(), 6, "byte-budgeted LRU must retain > 4 checkpoints when budget allows");
        assert_eq!(ledger.used_bytes(), 90, "RamBudgetLedger must track checkpoint bytes atomically");

        // Touch checkpoint len=1 so len=2 becomes the LRU victim.
        assert!(store.find_checkpoint_for_rewind_u32(&[1]).is_some());

        // Adding checkpoint len=7 (15 bytes -> 105 > 100) MUST evict LRU len=2 and KEEP touched len=1!
        assert!(store.store_checkpoint(
            vec![1, 2, 3, 4, 5, 6, 7],
            BTreeMap::from([("gdn".into(), (15, vec![7u8; 15]))]),
            BTreeMap::new(),
            15,
            false,
        ));
        assert_eq!(ledger.used_bytes(), 90);
        assert!(store.find_checkpoint_for_rewind_u32(&[1]).is_some(), "touched checkpoint len=1 must survive LRU");
        assert!(store.find_checkpoint_for_rewind_u32(&[1, 2]).is_none(), "LRU checkpoint len=2 must be evicted");

        // Clearing checkpoints refunds `RamBudgetLedger` automatically via `RamBudgetGuard::drop`.
        store.clear_checkpoints();
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn generation_truncation_fixes_history_and_preserves_pure_kv_and_recurrent_checkpoints() {
        // Case 1: Pure-KV model (`P=1000`, burst=4 -> `len=1004`, `consumed=2` -> `discarded=2`).
        let mut kv_store = SessionStore::new(1024, None, true, true);
        let hist: Vec<i64> = (0..1004).collect();
        kv_store.sessions.insert("s1".into(), make_cursor(&hist, 1004, 1));
        kv_store.active_gpu_session = Some("s1".into());
        kv_store.kv_valid_tokens = 1004;

        kv_store.on_generation_truncated("s1", 2);
        assert_eq!(kv_store.sessions["s1"].token_history.len(), 1002, "must keep 1002 tokens, NOT truncate to 2!");
        assert_eq!(kv_store.sessions["s1"].resident_tokens, 1002, "pure-KV must keep resident_tokens == 1002");
        assert_eq!(kv_store.active_gpu_session.as_deref(), Some("s1"));
        let probe: Vec<u32> = (0..1002).map(|i| i as u32).collect();
        assert_eq!(kv_store.reusable_prefix_len("anon_t2", &probe), 1002, "pure-KV must preserve 100% prefix reuse");

        // Case 2: Recurrent model (`P=1000`, checkpoint at 998, burst=4 -> 1004, `discarded=2`).
        let mut rec_store = SessionStore::new(1024, None, true, false);
        rec_store.sessions.insert("r1".into(), make_cursor(&hist, 1004, 1));
        rec_store.active_gpu_session = Some("r1".into());
        rec_store.kv_valid_tokens = 1004;
        assert!(rec_store.store_checkpoint(
            (0..998).collect(),
            BTreeMap::from([("gdn".into(), (64, vec![0xCC; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        assert!(rec_store.store_checkpoint(
            (0..1003).collect(),
            BTreeMap::from([("gdn".into(), (64, vec![0xDD; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));

        rec_store.on_generation_truncated("r1", 2);
        assert_eq!(rec_store.sessions["r1"].token_history.len(), 1002);
        assert_eq!(rec_store.sessions["r1"].resident_tokens, 0, "recurrent tip must be invalidated");
        assert_eq!(rec_store.kv_valid_tokens, 1002, "underlying KV pages remain valid to 1002");
        // Checkpoint at 1003 (> 1002) pruned; checkpoint at 998 (<= 1002) RETAINED and reusable!
        assert_eq!(rec_store.checkpoints.len(), 1);
        let probe_998: Vec<u32> = (0..998).map(|i| i as u32).collect();
        assert_eq!(rec_store.reusable_prefix_len("anon_r2", &probe_998), 998);
        assert!(rec_store.find_checkpoint_for_rewind_u32(&probe_998).is_some());
    }

    #[test]
    fn check_token_finish_never_stops_on_tool_call_end_and_honors_ignore_eos_and_min_tokens() {
        // Only EOS (when allowed) and `max_tokens` terminate generation.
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
    fn chunk_straddling_think_suffix_anchor_offsets_and_slot1_slice_work() {
        // Prompt `[10, 20, 30, 100, 101]` where `<think>\n` = `[100, 101]` straddles
        // Chunk 1 `[10, 20, 30, 100]` and Chunk 2 `[101]`.
        let think_full = vec![vec![100u32, 101]];
        let think_prefix = vec![vec![100u32]];

        // Chunk 1 (`expected_prefix = []`, `chunk = [10, 20, 30, 100]`): prefix marker fires at abs offset 3!
        assert_eq!(find_full_prompt_suffix_split(&[], &[10, 20, 30, 100], &think_prefix), Some(3));
        // Chunk 2 (`expected_prefix = [10, 20, 30, 100]`, `chunk = [101]`): full prompt suffix fires at abs offset 3!
        assert_eq!(find_full_prompt_suffix_split(&[10, 20, 30, 100], &[101], &think_full), Some(3));

        // Anchor token sequence `[50, 51]` straddling boundary completes at abs offset 5.
        let anchors = vec![vec![50u32, 51]];
        assert_eq!(find_anchor_end_offsets(&[1, 2, 3, 50], &[51, 9, 50, 51], &anchors), vec![5, 8]);

        // `per_seq_slot1_slice` copies ONLY slot 1 (`bytes_per_seq` at offset `bytes_per_seq`).
        let info = StateInfo {
            name: "gdn".into(),
            kind: StateKind::PerSeq,
            arena: "elastic".into(),
            arena_tier: ArenaTier::VramVmm,
            vmm_chunk_mib: Some(64),
            bytes_per_token: None,
            page_tokens: None,
            initial_pages_resolved: None,
            backing_pages_resolved: None,
            bytes_per_seq: Some(64 * 1024 * 1024),
            min_bytes: None,
            max_bytes_resolved: None,
            shrink_tail_first: false,
            backing_arena: None,
            spill_arena: None,
            spill_policy: None,
            anchor_tokens: Vec::new(),
        };
        // 9 slots total (`max_seqs = 8`, `active_bytes = 9 * 64 MiB`): slot 1 is `[64 MiB .. 128 MiB)`.
        assert_eq!(per_seq_slot1_slice(Some(&info), 9 * 64 * 1024 * 1024), (64 * 1024 * 1024, 64 * 1024 * 1024));
    }

    #[test]
    fn resolve_seed_generates_distinct_unseeded_and_identical_seeded_values() {
        // Unseeded requests must draw distinct seeds; explicit seeds stay bit-identical.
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
        // Select widest compatible spec program fitting `pos + block_k <= max_ctx`
        // and `remaining_max_tokens >= 2`, falling back to `None` (1-token decode) cleanly.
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
        // `pos = 10`, `max_ctx = 16` -> `spec4` fits (`10 + 4 <= 16`).
        assert_eq!(
            select_compatible_spec_step(&m, Some(&proto), &steps, true, 10, 8, 4, greedy).unwrap().map(|s| s.block_k),
            Some(4)
        );
        // `pos = 13`, `max_ctx = 16` -> `spec4` overflows (`17 > 16`), falls down cleanly to `spec2` (`15 <= 16`)!
        assert_eq!(
            select_compatible_spec_step(&m, Some(&proto), &steps, true, 13, 8, 4, greedy).unwrap().map(|s| s.block_k),
            Some(2)
        );
        // `pos = 15`, `max_ctx = 16` -> even `spec2` overflows (`17 > 16`), falls back cleanly to 1-token decode!
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, 15, 8, 4, greedy).unwrap().is_none());
        // `remaining_max_tokens == 1` -> falls back cleanly to 1-token decode!
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, 4, 1, 4, greedy).unwrap().is_none());
        // Stochastic on greedy-only `spec` program falls back cleanly to 1-token decode!
        let stoch = SamplingParams { temperature: 0.8, ..Default::default() };
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, 4, 8, 4, stoch).unwrap().is_none());
    }

    #[test]
    fn spill_file_registry_unlinks_tracked_files_on_drop() {
        let dir = std::env::temp_dir();
        let f1 = dir.join(format!("kern-edge-spill-reg-1-{}.spill", std::process::id()));
        let f2 = dir.join(format!("kern-edge-spill-reg-2-{}.spill", std::process::id()));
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
}
