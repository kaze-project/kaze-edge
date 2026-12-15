//! Single-user multi-session / subagent KV lifecycle state machine and `SpillCost`
//! DRAM -> NVMe persistence gate.
//!
//! Solves the VRAM zero-sum game on single-user edge workstations:
//! - `FinishReason::ToolCalls` -> pins session in VRAM for a short TTL (default 20 s) while
//!   scheduling async DRAM write-through.
//! - `FinishReason::Stop` / `on_tab_blur` -> **immediately** demotes session KV + recurrent state
//!   to Host DRAM and returns every freed `vram_vmm` chunk to `expert_cache`.
//! - `POST /v1/kv/warm` (`on_kv_warm`) -> proactively promotes a cold DRAM or NVMe-spilled
//!   session ahead of user submission.
//! - DRAM pressure (`--ram-budget`) -> gates DRAM -> NVMe spilling with `SpillCost`
//!   (`T_recompute > 1.25 * (T_write + T_read)`), dropping tiny sessions instead of wasting SSD I/O.

use crate::radix::{AnchorCheckpoint, NodeId, PrefixKey, PrefixMatch, RadixPrefixTree, StorageTier};
use crate::vmm::{ElasticVmmLedger, VmmLedgerConfig, VmmResizeAction};
use crate::{ElasticBudget, PoolError};
use kern_edge_manifest::{align_up, MachineConfig, Protocol, SpillPolicy};
use std::collections::{BTreeMap, BTreeSet};

/// Unique identifier for a user conversation tab or subagent session.
pub type SessionId = String;

/// Default `FinishReason::ToolCalls` VRAM pin TTL (`20 seconds`).
pub const DEFAULT_TOOL_CALLS_TTL_MS: u64 = 20_000;

/// Default `SessionState::Warming` VRAM pin TTL (`15 seconds`).
pub const DEFAULT_WARMING_TTL_MS: u64 = 15_000;

/// Default maximum number of tracked sessions retained across VRAM/DRAM/NVMe (`1024`).
pub const DEFAULT_MAX_TRACKED_SESSIONS: usize = 1024;

/// Default `SpillCost` minimum recompute-to-I/O advantage ratio (`1.25x`).
pub const DEFAULT_SPILL_COST_MIN_RATIO: f64 = 1.25;

/// Completion reason reported when a session finishes a generation turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// Human reading phase (Increasing Failure Rate): demote to DRAM immediately.
    Stop,
    /// Tool execution phase (short turnaround): keep pinned in VRAM for TTL + write-through.
    ToolCalls,
    /// Hit max token limit: treat like `Stop` and release VRAM immediately.
    Length,
    /// User aborted generation: release VRAM immediately.
    Cancelled,
}

/// Why a cold or idle session was dropped instead of kept or spilled to NVMe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    /// Failed `SpillCost` gate (`T_recompute <= 1.25 * (T_write + T_read)`).
    SpillCostRejected,
    /// Explicitly removed by the caller.
    ExplicitDrop,
    /// Manifest disabled NVMe spilling (`SpillPolicy::Never` or no `spill_arena` declared).
    SpillPolicyDisabled,
    /// Evicted from VRAM under capacity pressure (e.g. lazy-warm session or `/v1/vram` shrink).
    VramEvicted,
    /// Evicted via LRU to enforce `LifecycleConfig::max_tracked_sessions`.
    SessionLimitExceeded,
    /// Evicted via LRU to enforce `LifecycleConfig::nvme_budget_bytes`.
    NvmeBudgetExceeded,
}

/// Current lifecycle state of a tracked session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionState {
    /// Actively prefilling or decoding in GPU VRAM.
    Active,
    /// Waiting for tool output: pinned in VRAM until `ttl_until_ms` with optional DRAM write-through.
    ToolCallsPinned { ttl_until_ms: u64, write_through_done: bool },
    /// Lazily warm in GPU VRAM on a backend where `supports_device_state_demote == false`:
    /// unpinned (immediately evictable by new sessions or `/v1/vram`) without destructive
    /// `DemoteToDram` / `ShrinkState -> 0` or phantom DRAM billing.
    VramIdle { idle_since_ms: u64 },
    /// Demoted to `host_pinned` DRAM; VRAM chunks returned to `expert_cache`.
    DramCold { demoted_at_ms: u64 },
    /// Persisted to NVMe via `O_DIRECT` after passing `SpillPolicy` / `SpillCost` admission.
    NvmeSpilled { path: String, bytes: u64, spilled_at_ms: u64 },
    /// Proactively warming back into VRAM via `POST /v1/kv/warm`.
    Warming { target_ready_by_ms: Option<u64>, from_nvme: bool },
}

/// Parameters for the `SpillCost` DRAM -> NVMe admission gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpillCostParams {
    /// Minimum ratio `T_recompute / (T_write + T_read)` required to admit NVMe spill (default `1.25`).
    pub min_ratio: f64,
    /// Measured sequential `O_DIRECT` NVMe write bandwidth in GB/s (e.g. `5.2`).
    pub nvme_write_gbps: f64,
    /// Measured sequential `O_DIRECT` NVMe read bandwidth in GB/s (e.g. `6.8`).
    pub nvme_read_gbps: f64,
    /// Estimated linear prefill throughput in tokens/s (e.g. `1200.0`).
    pub prefill_tokens_per_sec: f64,
    /// Optional mild quadratic attention recompute cost in ms per `(1K tokens)^2`.
    pub quadratic_ms_per_ktoken_sq: f64,
}

impl Default for SpillCostParams {
    fn default() -> Self {
        Self {
            min_ratio: DEFAULT_SPILL_COST_MIN_RATIO,
            nvme_write_gbps: 5.2,
            nvme_read_gbps: 6.8,
            prefill_tokens_per_sec: 1200.0,
            quadratic_ms_per_ktoken_sq: 0.02,
        }
    }
}

impl SpillCostParams {
    /// Pure `SpillCost` predicate:
    /// returns `true` iff `recompute_ms > min_ratio * (write_ms + read_ms)`.
    pub fn spill_cost_admit(recompute_ms: f64, bytes: u64, write_gbps: f64, read_gbps: f64, min_ratio: f64) -> bool {
        if bytes == 0 || write_gbps <= 0.0 || read_gbps <= 0.0 || min_ratio <= 0.0 {
            return false;
        }
        let gb = bytes as f64 / 1e9;
        let write_ms = (gb / write_gbps) * 1e3;
        let read_ms = (gb / read_gbps) * 1e3;
        recompute_ms > min_ratio * (write_ms + read_ms)
    }

    /// Estimated combined NVMe write + read roundtrip duration in milliseconds.
    pub fn io_roundtrip_ms(&self, bytes: u64) -> f64 {
        if bytes == 0 || self.nvme_write_gbps <= 0.0 || self.nvme_read_gbps <= 0.0 {
            return f64::INFINITY;
        }
        let gb = bytes as f64 / 1e9;
        ((gb / self.nvme_write_gbps) + (gb / self.nvme_read_gbps)) * 1e3
    }

    /// Estimates recompute latency `T_recompute(tokens)` in milliseconds.
    pub fn estimate_recompute_ms(&self, tokens: usize) -> f64 {
        if tokens == 0 || self.prefill_tokens_per_sec <= 0.0 {
            return 0.0;
        }
        let linear_ms = (tokens as f64 / self.prefill_tokens_per_sec) * 1e3;
        let ktok = tokens as f64 / 1000.0;
        let quad_ms = self.quadratic_ms_per_ktoken_sq * ktok * ktok;
        linear_ms + quad_ms
    }

    /// Evaluates whether a cold session of `(tokens, bytes)` should spill to NVMe.
    /// Returns `(admitted, recompute_ms, io_roundtrip_ms)`.
    pub fn evaluate(&self, tokens: usize, bytes: u64, recompute_ms_override: Option<f64>) -> (bool, f64, f64) {
        let recompute_ms = recompute_ms_override.unwrap_or_else(|| self.estimate_recompute_ms(tokens));
        let io_ms = self.io_roundtrip_ms(bytes);
        let admitted =
            Self::spill_cost_admit(recompute_ms, bytes, self.nvme_write_gbps, self.nvme_read_gbps, self.min_ratio);
        (admitted, recompute_ms, io_ms)
    }
}

/// Configuration for [`SessionPoolManager`].
#[derive(Debug, Clone)]
pub struct LifecycleConfig {
    /// TTL for `FinishReason::ToolCalls` VRAM pinning (default `20_000 ms`).
    pub tool_calls_ttl_ms: u64,
    /// TTL for `SessionState::Warming` VRAM pinning after `on_kv_warm` (default `15_000 ms`).
    pub warming_ttl_ms: u64,
    /// Whether the underlying execution backend supports full per-session device-state
    /// demote/promote (`DemoteToDram` / `PromoteFromDram`).
    ///
    /// Set to `false` for single-slot lazy-warm backends (`BackendCapabilities::supports_device_state_demote`)
    /// so `on_finish(Stop|Length|Cancelled)` and `on_tab_blur` preserve warm VRAM state instead
    /// of emitting destructive `ShrinkState -> 0` or phantom `DramCold` accounting, and
    /// `/v1/kv/warm` fails cleanly without shrinking `expert_cache`.
    pub supports_device_state_demote: bool,
    /// Host DRAM budget reserved for cold KV + GDN backing (`0` = unrestricted).
    /// Typically derived from `--ram-budget` minus pinned model weights.
    pub dram_budget_bytes: u64,
    /// Optional NVMe spill storage cap in bytes (`0` = unrestricted). When `> 0`, oldest
    /// `NvmeSpilled` sessions are evicted via LRU to stay within budget.
    pub nvme_budget_bytes: u64,
    /// Maximum total tracked sessions retained across VRAM/DRAM/NVMe (`0` = unrestricted;
    /// default `1024`) so monotonic anonymous serving traffic never leaks memory without bound.
    pub max_tracked_sessions: usize,
    /// Manifest spill policy controlling DRAM -> NVMe spilling (`SpillCost`, `Always`, `Never`).
    pub spill_policy: SpillPolicy,
    /// Whether the manifest declares an `nvme_direct` `spill_arena` for KV/recurrent state.
    /// When `false`, `enforce_dram_budget` NEVER emits `SpillToNvme`.
    pub has_spill_arena: bool,
    /// Directory prefix used when constructing deterministic NVMe spill paths.
    pub spill_dir: String,
    /// `SpillCost` admission parameters.
    pub spill_cost: SpillCostParams,
    /// Physical KV cache bytes per token across all attention layers (default `0`; derived from `Protocol`).
    pub bytes_per_kv_token: u64,
    /// Tokens per KV page (default `1`; derived from `Protocol`).
    pub page_tokens: usize,
    /// Recurrent state size per sequence in bytes (single-slot stride `bytes_per_seq`, NOT `2 * bytes_per_seq`;
    /// VRAM accounting adds null slot 0 once for the pool as `(resident_count + 1) * gdn_bytes_per_seq`).
    pub gdn_bytes_per_seq: u64,
    /// Token ID -> semantic anchor label map (e.g. `</think>`, `</tool_call>`, `</tool_output>`).
    pub anchor_token_ids: BTreeMap<u32, String>,
}

impl Default for LifecycleConfig {
    fn default() -> Self {
        Self {
            tool_calls_ttl_ms: DEFAULT_TOOL_CALLS_TTL_MS,
            warming_ttl_ms: DEFAULT_WARMING_TTL_MS,
            supports_device_state_demote: true,
            dram_budget_bytes: 0,
            nvme_budget_bytes: 0,
            max_tracked_sessions: DEFAULT_MAX_TRACKED_SESSIONS,
            spill_policy: SpillPolicy::SpillCost,
            has_spill_arena: true,
            spill_dir: std::env::temp_dir().join("kern-edge-spill").to_string_lossy().into_owned(),
            spill_cost: SpillCostParams::default(),
            bytes_per_kv_token: 0,
            page_tokens: 1,
            gdn_bytes_per_seq: 0,
            anchor_token_ids: BTreeMap::new(),
        }
    }
}

impl LifecycleConfig {
    /// Derives exact KV page bytes (`bytes_per_token`, `page_tokens`), single-session recurrent
    /// footprint (`bytes_per_seq`), `spill_policy`, and `has_spill_arena` purely from a projected
    /// [`Protocol`].
    ///
    /// When `proto.kv_state` or `proto.per_seq_state` is `None`, the corresponding footprint
    /// is set to `0` so pure-attention models never reserve phantom recurrent state.
    pub fn from_protocol(proto: &Protocol) -> Self {
        Self::from_protocol_with_machine(proto, None)
    }

    /// Derives [`LifecycleConfig`] purely from a projected [`Protocol`] and optional
    /// `machine.toml` hardware parameters (applying calibrated NVMe `O_DIRECT` read/write
    /// bandwidths to [`SpillCostParams`] when available).
    pub fn from_protocol_with_machine(proto: &Protocol, machine: Option<&MachineConfig>) -> Self {
        let mut cfg = Self::default();
        if let Some(m) = machine {
            if m.bandwidth.nvme_odirect_write_gbps > 0.0 && m.bandwidth.nvme_odirect_write_gbps.is_finite() {
                cfg.spill_cost.nvme_write_gbps = m.bandwidth.nvme_odirect_write_gbps;
            }
            if m.bandwidth.nvme_odirect_read_gbps > 0.0 && m.bandwidth.nvme_odirect_read_gbps.is_finite() {
                cfg.spill_cost.nvme_read_gbps = m.bandwidth.nvme_odirect_read_gbps;
            }
        }
        let kv_info = proto.kv_state_info();
        let ps_info = proto.per_seq_state_info();

        if let Some(kv) = kv_info {
            cfg.bytes_per_kv_token = kv.bytes_per_token.unwrap_or(0).max(1);
            cfg.page_tokens = (kv.page_tokens.unwrap_or(1) as usize).max(1);
        } else {
            cfg.bytes_per_kv_token = 0;
        }
        if let Some(ps) = ps_info {
            // Single-slot stride: DRAM bills `bytes_per_seq` per session, while VRAM bills
            // `(resident_count + 1) * bytes_per_seq` (adding null slot 0 once for the pool).
            cfg.gdn_bytes_per_seq = ps.bytes_per_seq.unwrap_or(0);
        } else {
            cfg.gdn_bytes_per_seq = 0;
        }
        cfg.spill_policy = kv_info
            .and_then(|s| s.spill_policy)
            .or_else(|| ps_info.and_then(|s| s.spill_policy))
            .unwrap_or(SpillPolicy::SpillCost);
        cfg.has_spill_arena =
            kv_info.is_some_and(|s| s.spill_arena.is_some()) || ps_info.is_some_and(|s| s.spill_arena.is_some());
        cfg
    }
}

/// Deterministic control-plane action emitted by [`SessionPoolManager`] for the runtime
/// (`kern-edge-exec` / `kern-edge-mem` / `kern-edge-serve`) to execute.
#[derive(Debug, Clone, PartialEq)]
pub enum PoolAction {
    /// Elastic `vram_vmm` chunk resize (`kv_vram` / `gdn_rec` <-> `expert_cache`).
    VmmResize(VmmResizeAction),
    /// Background async D2H write-through scheduled while a session is `ToolCallsPinned`.
    ScheduleDramWriteThrough { session_id: SessionId, kv_bytes: u64, gdn_bytes: u64 },
    /// Immediate demotion of session KV + GDN from VRAM to Host DRAM.
    /// If `already_written_through` is `true`, D2H copy was already completed during TTL.
    DemoteToDram { session_id: SessionId, kv_bytes: u64, gdn_bytes: u64, already_written_through: bool },
    /// `SpillCost`-admitted 16 MiB `O_DIRECT` spill of a cold DRAM session to NVMe.
    SpillToNvme { session_id: SessionId, path: String, total_bytes: u64, recompute_ms: f64, io_ms: f64 },
    /// Drops a cold DRAM session instead of spilling to NVMe (e.g. failed `SpillCost` gate).
    DropColdSession { session_id: SessionId, freed_dram_bytes: u64, reason: DropReason },
    /// Zero-double-buffer `O_DIRECT` restore of an NVMe-spilled session into Host DRAM backing.
    PromoteFromNvme { session_id: SessionId, path: String, total_bytes: u64 },
    /// Async H2D promotion of a session's KV + GDN state from Host DRAM back into VRAM.
    PromoteFromDram { session_id: SessionId, kv_bytes: u64, gdn_bytes: u64 },
    /// Evicts a Union-Find connected component (`reclaimable_bytes > 0`) from the Radix tree.
    EvictRadixComponent { node_ids: Vec<NodeId>, tier: StorageTier, reclaimed_bytes: u64 },
}

/// Read-only view of a managed session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    pub session_id: SessionId,
    pub state: SessionState,
    pub leaf_node: NodeId,
    pub token_count: usize,
    pub pending_prefill_tokens: usize,
    pub gdn_bytes: u64,
    pub vram_pinned: bool,
    pub last_active_ms: u64,
}

#[derive(Debug, Clone)]
struct SessionEntry {
    session_id: SessionId,
    state: SessionState,
    leaf_node: NodeId,
    token_count: usize,
    /// Uncommitted prompt tokens reserved in VRAM during chunked prefill before they are
    /// inserted into [`RadixPrefixTree`] via [`SessionPoolManager::commit_session_tokens`].
    pending_prefill_tokens: usize,
    /// Extra decode token headroom reserved in VRAM for an active/warming generation turn
    /// (`max_tokens + 1` so `kv_vram` never under-maps across VMM chunk boundaries).
    decode_headroom_tokens: usize,
    gdn_bytes: u64,
    vram_pinned: bool,
    /// Whether this session owns genuinely computed KV/recurrent state (either from a prior
    /// completed turn or from at least one committed prefill/decode chunk).
    has_committed_state: bool,
    /// Mirror bytes reserved in DRAM during `ToolCallsPinned` write-through (cleared once demoted).
    dram_mirror_bytes: u64,
    /// Whether this session currently owns a GDN copy in Host DRAM (`DramCold` or written-through).
    dram_has_gdn: bool,
    last_active_ms: u64,
}

/// Outcome returned by [`SessionPoolManager::activate_session`] and
/// [`SessionPoolManager::activate_session_for_prefill`].
#[derive(Debug, Clone)]
pub struct ActivationResult {
    pub prefix_match: PrefixMatch,
    pub actions: Vec<PoolAction>,
    /// Uncommitted prompt tokens still awaiting prefill execution (`0` for immediate activation).
    pub pending_prefill_tokens: usize,
}

/// Unified pure-CPU deterministic pool manager combining:
/// 1. [`ElasticVmmLedger`] (`kv_vram` / `gdn_rec` <-> `expert_cache` chunk sliding),
/// 2. [`RadixPrefixTree`] (shared prefix pages, GDN anchors, Union-Find component eviction), and
/// 3. Single-user multi-session KV lifecycle and `SpillCost` NVMe gating.
#[derive(Debug, Clone)]
pub struct SessionPoolManager {
    vmm: ElasticVmmLedger,
    radix: RadixPrefixTree,
    cfg: LifecycleConfig,
    sessions: BTreeMap<SessionId, SessionEntry>,
    spill_seq: u64,
}

impl SessionPoolManager {
    /// Creates a new [`SessionPoolManager`].
    pub fn new(vmm_cfg: VmmLedgerConfig, lifecycle_cfg: LifecycleConfig) -> Result<Self, PoolError> {
        let vmm = ElasticVmmLedger::new(vmm_cfg)?;
        let bytes_per_page = lifecycle_cfg.bytes_per_kv_token.saturating_mul(lifecycle_cfg.page_tokens.max(1) as u64);
        let radix =
            RadixPrefixTree::new(lifecycle_cfg.page_tokens, bytes_per_page, lifecycle_cfg.anchor_token_ids.clone());
        Ok(Self { vmm, radix, cfg: lifecycle_cfg, sessions: BTreeMap::new(), spill_seq: 0 })
    }

    pub fn vmm(&self) -> &ElasticVmmLedger {
        &self.vmm
    }

    pub fn radix(&self) -> &RadixPrefixTree {
        &self.radix
    }

    pub fn config(&self) -> &LifecycleConfig {
        &self.cfg
    }

    pub fn budget(&self) -> ElasticBudget {
        self.vmm.budget()
    }

    /// Returns whether this pool assumes backend support for full per-session device-state
    /// demote/promote (`DemoteToDram` / `PromoteFromDram`).
    pub fn supports_device_state_demote(&self) -> bool {
        self.cfg.supports_device_state_demote
    }

    /// Updates whether the backend supports full per-session device-state demote/promote
    /// (typically wired from `BackendCapabilities::supports_device_state_demote`).
    pub fn set_supports_device_state_demote(&mut self, supported: bool) {
        self.cfg.supports_device_state_demote = supported;
    }

    /// Resynchronizes the underlying [`ElasticVmmLedger`] to live GPU VMM active bytes
    /// (e.g. after any partial mid-plan `GrowState` failure).
    pub fn resync_vmm_active_bytes(&mut self, kv_active: u64, gdn_active: u64, expert_active: u64) {
        self.vmm.resync_active_bytes(kv_active, gdn_active, expert_active);
    }

    pub fn session(&self, session_id: &str) -> Option<SessionInfo> {
        self.sessions.get(session_id).map(|e| SessionInfo {
            session_id: e.session_id.clone(),
            state: e.state.clone(),
            leaf_node: e.leaf_node,
            token_count: e.token_count,
            pending_prefill_tokens: e.pending_prefill_tokens,
            gdn_bytes: e.gdn_bytes,
            vram_pinned: e.vram_pinned,
            last_active_ms: e.last_active_ms,
        })
    }

    pub fn sessions(&self) -> Vec<SessionInfo> {
        self.sessions
            .values()
            .map(|e| SessionInfo {
                session_id: e.session_id.clone(),
                state: e.state.clone(),
                leaf_node: e.leaf_node,
                token_count: e.token_count,
                pending_prefill_tokens: e.pending_prefill_tokens,
                gdn_bytes: e.gdn_bytes,
                vram_pinned: e.vram_pinned,
                last_active_ms: e.last_active_ms,
            })
            .collect()
    }

    /// Computes exact shared token prefix length between two tracked sessions for concurrency gating.
    pub fn shared_prefix_tokens(&self, session_a: &str, session_b: &str) -> usize {
        match (self.sessions.get(session_a), self.sessions.get(session_b)) {
            (Some(a), Some(b)) => self.radix.shared_prefix_tokens(a.leaf_node, b.leaf_node),
            _ => 0,
        }
    }

    /// Live total VRAM KV + GDN bytes currently required across all VRAM-resident branches/sessions
    /// (including pending prefill reservations and active decode headroom so `kv_vram` never writes
    /// past an unmapped VMM tail).
    ///
    /// For `PerSeq` recurrent states, VRAM bills `(resident_count + 1) * bytes_per_seq` (adding
    /// null slot 0 once for the VRAM pool, NOT `2 * B` per session), returning `0` when no
    /// sessions are resident in VRAM.
    pub fn live_vram_usage(&self) -> (u64, u64) {
        let (radix_vram_kv, radix_vram_anchor_gdn) = self.radix.total_bytes_in_tier(StorageTier::Vram);
        let mut headroom_vram_kv = 0u64;
        let mut vram_gdn_sessions = 0u64;
        let mut session_vram_gdn = 0u64;
        for s in self.sessions.values() {
            if matches!(
                s.state,
                SessionState::Active
                    | SessionState::ToolCallsPinned { .. }
                    | SessionState::Warming { .. }
                    | SessionState::VramIdle { .. }
            ) && s.gdn_bytes > 0
            {
                vram_gdn_sessions += 1;
                session_vram_gdn = session_vram_gdn.saturating_add(s.gdn_bytes);
            }
            if matches!(s.state, SessionState::Active | SessionState::Warming { .. }) {
                let reserved_extra = s.pending_prefill_tokens.saturating_add(s.decode_headroom_tokens);
                if reserved_extra > 0 {
                    let base_kv = self.session_kv_bytes(s.token_count);
                    let total_kv = self.session_kv_bytes(s.token_count.saturating_add(reserved_extra));
                    headroom_vram_kv = headroom_vram_kv.saturating_add(total_kv.saturating_sub(base_kv));
                }
            }
        }
        if vram_gdn_sessions > 0 {
            // Reserve null slot 0 once for the VRAM PerSeq pool: `(count + 1) * bytes_per_seq`.
            session_vram_gdn = session_vram_gdn.saturating_add(self.cfg.gdn_bytes_per_seq);
        }
        (radix_vram_kv.saturating_add(headroom_vram_kv), session_vram_gdn.saturating_add(radix_vram_anchor_gdn))
    }

    /// Live total Host DRAM bytes occupied by cold sessions, anchors, and write-through mirrors.
    ///
    /// Bills `bytes_per_seq` per DRAM-resident session (without a VRAM null slot 0 surcharge).
    pub fn live_dram_usage(&self) -> u64 {
        let (radix_dram_kv, radix_dram_anchor_gdn) = self.radix.total_bytes_in_tier(StorageTier::Dram);
        let session_dram_gdn: u64 = self.sessions.values().filter(|s| s.dram_has_gdn).map(|s| s.gdn_bytes).sum();
        let mirror_kv: u64 = self.sessions.values().map(|s| s.dram_mirror_bytes).sum();
        radix_dram_kv + radix_dram_anchor_gdn + session_dram_gdn + mirror_kv
    }

    /// Live total NVMe bytes occupied by tracked `NvmeSpilled` sessions.
    pub fn live_nvme_usage(&self) -> u64 {
        self.sessions
            .values()
            .filter_map(|s| match s.state {
                SessionState::NvmeSpilled { bytes, .. } => Some(bytes),
                _ => None,
            })
            .sum()
    }

    /// Prunes orphaned Radix nodes (not referenced by any tracked session or active pin) in
    /// `target_tier`, returning any emitted `EvictRadixComponent` action.
    pub fn prune_orphaned_radix_nodes(&mut self, target_tier: StorageTier) -> Vec<PoolAction> {
        let mut actions = Vec::new();
        self.prune_orphaned_radix_nodes_into(target_tier, &mut actions);
        actions
    }

    fn prune_orphaned_radix_nodes_into(&mut self, target_tier: StorageTier, actions: &mut Vec<PoolAction>) {
        let live_leaves: BTreeSet<NodeId> = self.sessions.values().map(|s| s.leaf_node).collect();
        let (removed, reclaimed) = self.radix.prune_orphaned_nodes(target_tier, &live_leaves);
        if !removed.is_empty() && reclaimed > 0 {
            actions.push(PoolAction::EvictRadixComponent {
                node_ids: removed,
                tier: target_tier,
                reclaimed_bytes: reclaimed,
            });
        }
    }

    fn warming_expires_at_ms(&self, entry: &SessionEntry) -> Option<u64> {
        let SessionState::Warming { target_ready_by_ms, .. } = entry.state else {
            return None;
        };
        let base_deadline = entry.last_active_ms.saturating_add(self.cfg.warming_ttl_ms);
        Some(match target_ready_by_ms {
            Some(ready_by) => base_deadline.max(ready_by),
            None => base_deadline,
        })
    }

    fn session_kv_bytes(&self, token_count: usize) -> u64 {
        let pages = token_count.div_ceil(self.radix.page_tokens()) as u64;
        pages.saturating_mul(self.radix.bytes_per_page())
    }

    fn non_vram_anchor_gdn_bytes(&self) -> u64 {
        let (_, dram_gdn) = self.radix.total_bytes_in_tier(StorageTier::Dram);
        let (_, nvme_gdn) = self.radix.total_bytes_in_tier(StorageTier::Nvme);
        dram_gdn.saturating_add(nvme_gdn)
    }

    fn next_spill_path(&mut self, session_id: &str) -> String {
        self.spill_seq += 1;
        let safe: String = session_id.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        format!("{}/session_{}_{}.spill", self.cfg.spill_dir.trim_end_matches('/'), safe, self.spill_seq)
    }

    /// Activates (or resumes/extends) `session_id` with its full text token prefix `tokens`
    /// (wrapper converting each token via [`PrefixKey::text`]).
    pub fn activate_session(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        self.activate_session_with_headroom(session_id, tokens, 0, now_ms)
    }

    /// Activates (or resumes/extends) `session_id` with its full [`PrefixKey`] sequence
    /// (supporting mixed text tokens and content-addressed multimodal patch keys).
    pub fn activate_session_keys(
        &mut self,
        session_id: &str,
        keys: &[PrefixKey],
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        self.activate_session_keys_with_headroom(session_id, keys, 0, now_ms)
    }

    /// Activates (or resumes/extends) `session_id` with its full text token prefix `tokens` PLUS
    /// `decode_headroom_tokens` (e.g. bounded initial lookahead), ensuring `kv_vram` is mapped
    /// before generation begins.
    pub fn activate_session_with_headroom(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        decode_headroom_tokens: usize,
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        let keys: Vec<PrefixKey> = tokens.iter().copied().map(PrefixKey::text).collect();
        self.activate_session_keys_with_headroom(session_id, &keys, decode_headroom_tokens, now_ms)
    }

    /// Updates external VRAM reservation (`reserve_bytes`, e.g. from `POST /v1/vram`),
    /// demoting or evicting expired/unpinned/idle sessions if needed to make headroom,
    /// atomically reconciling the elastic VMM ledger, and returning ordered [`PoolAction`]s
    /// (`DemoteToDram` / `EvictRadixComponent` -> `VmmResize` shrink-before-grow -> DRAM spill).
    ///
    /// Fails closed with [`PoolError::OutOfCapacity`] (rolling back all session & Radix
    /// changes atomically) if active sessions plus `expert_cache_min_bytes` cannot fit inside
    /// `total_aligned_bytes - align_up(reserve_bytes, chunk_bytes)`.
    pub fn set_reserved_vram_bytes(&mut self, reserve_bytes: u64, now_ms: u64) -> Result<Vec<PoolAction>, PoolError> {
        let chunk = self.vmm.config().chunk_bytes;
        let total = self.vmm.total_aligned_bytes();
        let reserved_aligned = if reserve_bytes == 0 {
            0
        } else {
            align_up(reserve_bytes, chunk)
                .ok_or(PoolError::OutOfCapacity { requested_bytes: reserve_bytes, available_bytes: total })?
        };
        if reserved_aligned > total {
            return Err(PoolError::OutOfCapacity { requested_bytes: reserved_aligned, available_bytes: total });
        }
        let new_effective = total - reserved_aligned;
        let expert_min = self.vmm.expert_min_aligned_bytes();
        let min_required = expert_min.saturating_add(self.vmm.min_state_bytes());
        if new_effective < min_required {
            return Err(PoolError::OutOfCapacity { requested_bytes: min_required, available_bytes: new_effective });
        }
        let target_max_state =
            new_effective.saturating_sub(expert_min).saturating_sub(self.vmm.secondary_vmm_fixed_bytes());

        let rollback = self.clone();
        let mut actions = Vec::new();
        if let Err(err) = self.reclaim_vram_to_budget(target_max_state, now_ms, &mut actions, true, None) {
            *self = rollback;
            return Err(err);
        }

        let (vram_kv, vram_gdn) = self.live_vram_usage();
        match self.vmm.set_reserved_and_reconcile(reserve_bytes, vram_kv, vram_gdn) {
            Ok(resizes) => {
                for r in resizes {
                    actions.push(PoolAction::VmmResize(r));
                }
                self.enforce_dram_budget(now_ms, &mut actions);
                Ok(actions)
            }
            Err(err) => {
                *self = rollback;
                Err(err)
            }
        }
    }

    /// Activates (or resumes) `session_id` for chunked prefill WITHOUT inserting the uncomputed
    /// prompt suffix into [`RadixPrefixTree`] (wrapper converting each token via [`PrefixKey::text`]).
    ///
    /// - Reuses any existing cached prefix (`matched_tokens`) and pins only that already-computed prefix.
    /// - Reserves VRAM for `pending_prefill_tokens + headroom_tokens` via [`ElasticVmmLedger`].
    /// - Callers commit computed tokens incrementally via [`Self::commit_session_tokens`] as prefill
    ///   chunks complete, or roll back cleanly on mid-prefill cancel/error via
    ///   [`Self::abort_prefill_session`].
    pub fn activate_session_for_prefill(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        headroom_tokens: usize,
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        let keys: Vec<PrefixKey> = prompt_tokens.iter().copied().map(PrefixKey::text).collect();
        self.activate_session_keys_for_prefill_with_reusable(session_id, &keys, headroom_tokens, None, now_ms)
    }

    /// Same as [`Self::activate_session_for_prefill`], bounding the reusable prefix to
    /// `max_reusable_prefix` (e.g. queried from `ServeBackend::reusable_prefix_len` prior to
    /// activation) so `token_count`, `pending_prefill_tokens`, and incremental commits match
    /// physical backend residency from Chunk 0 without stale `token_count` drift.
    pub fn activate_session_for_prefill_with_reusable(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        headroom_tokens: usize,
        max_reusable_prefix: Option<usize>,
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        let keys: Vec<PrefixKey> = prompt_tokens.iter().copied().map(PrefixKey::text).collect();
        self.activate_session_keys_for_prefill_with_reusable(
            session_id,
            &keys,
            headroom_tokens,
            max_reusable_prefix,
            now_ms,
        )
    }

    /// Multimodal [`PrefixKey`] variant of [`Self::activate_session_for_prefill`].
    pub fn activate_session_keys_for_prefill(
        &mut self,
        session_id: &str,
        prompt_keys: &[PrefixKey],
        headroom_tokens: usize,
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        self.activate_session_keys_for_prefill_with_reusable(session_id, prompt_keys, headroom_tokens, None, now_ms)
    }

    /// Multimodal [`PrefixKey`] variant of [`Self::activate_session_for_prefill_with_reusable`].
    pub fn activate_session_keys_for_prefill_with_reusable(
        &mut self,
        session_id: &str,
        prompt_keys: &[PrefixKey],
        headroom_tokens: usize,
        max_reusable_prefix: Option<usize>,
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        let prev = self.sessions.get(session_id).cloned();
        let (cur_kv, cur_gdn) = self.live_vram_usage();
        let prev_kv = prev.as_ref().map_or(0, |p| self.session_kv_bytes(p.token_count));
        let worst_kv = cur_kv
            .saturating_add(self.session_kv_bytes(prompt_keys.len().saturating_add(headroom_tokens)))
            .saturating_add(prev_kv);
        let worst_gdn = cur_gdn
            .saturating_add(self.cfg.gdn_bytes_per_seq.saturating_mul(2))
            .saturating_add(self.non_vram_anchor_gdn_bytes());
        let rollback = if self.aligned_need(worst_kv, worst_gdn) > self.vmm.max_kv_plus_gdn_bytes() {
            Some(self.clone())
        } else {
            None
        };

        // Read-only prefix lookup BEFORE mutating RadixPrefixTree so uncomputed tokens are never inserted.
        let lookup = self.radix.longest_prefix_keys(prompt_keys);
        let effective_matched = match max_reusable_prefix {
            Some(cap) => lookup.matched_tokens.min(cap),
            None => lookup.matched_tokens,
        };
        if let Some(ref p) = prev {
            if p.vram_pinned {
                self.radix.unpin_node(p.leaf_node);
            }
        }

        let mut actions = Vec::new();
        let mut promote_actions = Vec::new();

        let (prefix_match, leaf_node, vram_pinned, token_count, pending_prefill_tokens, has_committed_state) =
            if effective_matched == 0 {
                let root = self.radix.root();
                let pm = PrefixMatch {
                    matched_tokens: 0,
                    matched_pages: 0,
                    matched_node: root,
                    leaf_node: root,
                    reused_kv_bytes: 0,
                    reused_vram_kv_bytes: 0,
                    reused_dram_kv_bytes: 0,
                    reused_nvme_kv_bytes: 0,
                    newly_allocated_kv_bytes: 0,
                    latest_shared_anchor: None,
                    detected_new_anchors: Vec::new(),
                };
                (pm, root, false, 0, prompt_keys.len(), false)
            } else {
                // Only touch the already-computed matched prefix (splits an existing edge at most).
                let pm = self.radix.insert_keys(&prompt_keys[..effective_matched], now_ms, StorageTier::Vram);
                let (promoted_kv, _) = self.radix.promote_branch(pm.leaf_node, StorageTier::Vram, now_ms);
                let matched = pm.matched_tokens;
                if self.cfg.supports_device_state_demote {
                    match prev.as_ref().map(|p| (&p.state, p.token_count, p.gdn_bytes)) {
                        Some((SessionState::NvmeSpilled { path, bytes, .. }, prev_toks, prev_gdn)) => {
                            promote_actions.push(PoolAction::PromoteFromNvme {
                                session_id: session_id.to_string(),
                                path: path.clone(),
                                total_bytes: *bytes,
                            });
                            promote_actions.push(PoolAction::PromoteFromDram {
                                session_id: session_id.to_string(),
                                kv_bytes: promoted_kv.max(self.session_kv_bytes(matched.min(prev_toks))),
                                gdn_bytes: if matched >= prev_toks { prev_gdn } else { 0 },
                            });
                        }
                        Some((SessionState::DramCold { .. }, prev_toks, prev_gdn)) => {
                            promote_actions.push(PoolAction::PromoteFromDram {
                                session_id: session_id.to_string(),
                                kv_bytes: promoted_kv.max(self.session_kv_bytes(matched.min(prev_toks))),
                                gdn_bytes: if matched >= prev_toks { prev_gdn } else { 0 },
                            });
                        }
                        _ if promoted_kv > 0 => {
                            promote_actions.push(PoolAction::PromoteFromDram {
                                session_id: session_id.to_string(),
                                kv_bytes: promoted_kv,
                                gdn_bytes: 0,
                            });
                        }
                        _ => {}
                    }
                }
                self.radix.pin_node(pm.leaf_node);
                let leaf = pm.leaf_node;
                let pending = prompt_keys.len().saturating_sub(matched);
                let committed = prev.as_ref().is_some_and(|p| p.has_committed_state && matched > 0);
                (pm, leaf, true, matched, pending, committed)
            };

        self.sessions.insert(
            session_id.to_string(),
            SessionEntry {
                session_id: session_id.to_string(),
                state: SessionState::Active,
                leaf_node,
                token_count,
                pending_prefill_tokens,
                decode_headroom_tokens: headroom_tokens,
                gdn_bytes: self.cfg.gdn_bytes_per_seq,
                vram_pinned,
                has_committed_state,
                dram_mirror_bytes: 0,
                dram_has_gdn: false,
                last_active_ms: now_ms,
            },
        );

        if prev.is_some() {
            self.prune_orphaned_radix_nodes_into(StorageTier::Vram, &mut actions);
        }

        if let Err(err) = self.ensure_vram_fits_inner(now_ms, &mut actions, None) {
            if let Some(prev_state) = rollback {
                *self = prev_state;
            }
            return Err(err);
        }
        self.enforce_nvme_and_session_limits(&mut actions);
        actions.extend(promote_actions);

        Ok(ActivationResult { prefix_match, actions, pending_prefill_tokens })
    }

    /// Downgrades an active prefill session's tracked reusable prefix to `new_prefix_tokens`
    /// (e.g. when a physical backend reports fewer reusable tokens than the Radix tree matched)
    /// without leaving a stale high `token_count` that would make subsequent
    /// [`Self::commit_session_tokens`] calls return early.
    pub fn downgrade_session_prefix_tokens(
        &mut self,
        session_id: &str,
        new_prefix_tokens: &[u32],
        now_ms: u64,
    ) -> Result<(), PoolError> {
        let keys: Vec<PrefixKey> = new_prefix_tokens.iter().copied().map(PrefixKey::text).collect();
        self.downgrade_session_prefix(session_id, &keys, now_ms)
    }

    /// Multimodal [`PrefixKey`] variant of [`Self::downgrade_session_prefix_tokens`].
    pub fn downgrade_session_prefix(
        &mut self,
        session_id: &str,
        new_prefix_keys: &[PrefixKey],
        now_ms: u64,
    ) -> Result<(), PoolError> {
        let Some((old_leaf, was_pinned, cur_len, state)) =
            self.sessions.get(session_id).map(|e| (e.leaf_node, e.vram_pinned, e.token_count, e.state.clone()))
        else {
            return Err(PoolError::UnknownSession(session_id.to_string()));
        };
        if new_prefix_keys.len() >= cur_len {
            return Ok(());
        }
        if was_pinned {
            self.radix.unpin_node(old_leaf);
        }
        let lost = cur_len - new_prefix_keys.len();
        let (new_leaf, should_pin, has_committed) = if new_prefix_keys.is_empty() {
            (self.radix.root(), false, false)
        } else {
            let pm = self.radix.insert_keys(new_prefix_keys, now_ms, StorageTier::Vram);
            let _ = self.radix.promote_branch(pm.leaf_node, StorageTier::Vram, now_ms);
            let pin = matches!(
                state,
                SessionState::Active | SessionState::ToolCallsPinned { .. } | SessionState::Warming { .. }
            ) && pm.leaf_node != self.radix.root();
            if pin {
                self.radix.pin_node(pm.leaf_node);
            }
            (pm.leaf_node, pin, true)
        };
        if let Some(e) = self.sessions.get_mut(session_id) {
            e.leaf_node = new_leaf;
            e.vram_pinned = should_pin;
            e.token_count = new_prefix_keys.len();
            e.pending_prefill_tokens = e.pending_prefill_tokens.saturating_add(lost);
            e.has_committed_state = has_committed;
            e.last_active_ms = now_ms;
        }
        Ok(())
    }

    /// Aborts an in-flight prefill session without inserting or demoting any uncomputed suffix.
    ///
    /// - If the session has 0 committed tokens of its own (e.g. cancelled before chunk 1
    ///   completed), unpins any temporarily shared prefix, returns it to DRAM if unused (when
    ///   `supports_device_state_demote == true`), removes the session cleanly, and reclaims
    ///   all VRAM chunks back to `expert_cache`.
    /// - If the session already owns genuinely committed tokens (from prior turns or completed
    ///   prefill chunks), releases pending prefill/decode reservations and either demotes ONLY
    ///   the committed prefix to `DramCold` (when `supports_device_state_demote == true`) or
    ///   parks it lazily warm in `VramIdle` (when `supports_device_state_demote == false`).
    pub fn abort_prefill_session(&mut self, session_id: &str, now_ms: u64) -> Result<Vec<PoolAction>, PoolError> {
        let (has_committed, leaf, was_pinned, token_count) = {
            let e = self.sessions.get(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
            (e.has_committed_state, e.leaf_node, e.vram_pinned, e.token_count)
        };

        let mut actions = Vec::new();
        if !has_committed || token_count == 0 {
            self.sessions.remove(session_id);
            if was_pinned {
                self.radix.unpin_node(leaf);
            }
            if leaf != self.radix.root() && self.cfg.supports_device_state_demote {
                let _ = self.radix.demote_exclusive_branch(leaf, StorageTier::Vram, StorageTier::Dram);
            }
            self.reconcile_vmm(&mut actions)?;
            self.enforce_dram_budget(now_ms, &mut actions);
            return Ok(actions);
        }

        if self.cfg.supports_device_state_demote {
            self.demote_session_to_dram_inner(session_id, now_ms, &mut actions)?;
        } else {
            self.park_session_vram_idle_inner(session_id, now_ms)?;
        }
        self.reconcile_vmm(&mut actions)?;
        self.enforce_dram_budget(now_ms, &mut actions);
        Ok(actions)
    }

    /// Activates (or resumes/extends) `session_id` with its full [`PrefixKey`] prefix PLUS
    /// `decode_headroom_tokens`:
    ///
    /// - Reuses shared Radix KV pages and discovers the latest shared GDN anchor checkpoint.
    /// - Automatically promotes from NVMe/DRAM if previously cold/spilled.
    /// - Runs expired-TTL demotion + Union-Find connected-component eviction + idle-pin
    ///   preemption if VRAM is tight.
    /// - Emits ordered `VmmResize` actions (shrinking `expert_cache` tail before growing KV/GDN).
    pub fn activate_session_keys_with_headroom(
        &mut self,
        session_id: &str,
        keys: &[PrefixKey],
        decode_headroom_tokens: usize,
        now_ms: u64,
    ) -> Result<ActivationResult, PoolError> {
        let prev = self.sessions.get(session_id).cloned();
        // Guard transactional atomicity if this activation might press against VRAM capacity.
        let (cur_kv, cur_gdn) = self.live_vram_usage();
        let prev_kv = prev.as_ref().map_or(0, |p| self.session_kv_bytes(p.token_count));
        let worst_kv = cur_kv
            .saturating_add(self.session_kv_bytes(keys.len().saturating_add(decode_headroom_tokens)))
            .saturating_add(prev_kv);
        let worst_gdn = cur_gdn
            .saturating_add(self.cfg.gdn_bytes_per_seq.saturating_mul(2))
            .saturating_add(self.non_vram_anchor_gdn_bytes());
        let rollback = if self.aligned_need(worst_kv, worst_gdn) > self.vmm.max_kv_plus_gdn_bytes() {
            Some(self.clone())
        } else {
            None
        };

        let mut actions = Vec::new();
        let mut promote_actions = Vec::new();

        // Check prior session state before mutating the Radix tree.
        if let Some(ref p) = prev {
            if p.vram_pinned {
                self.radix.unpin_node(p.leaf_node);
            }
            if self.cfg.supports_device_state_demote {
                match &p.state {
                    SessionState::NvmeSpilled { path, bytes, .. } => {
                        promote_actions.push(PoolAction::PromoteFromNvme {
                            session_id: session_id.to_string(),
                            path: path.clone(),
                            total_bytes: *bytes,
                        });
                        let (kv_p, _) = self.radix.promote_branch(p.leaf_node, StorageTier::Vram, now_ms);
                        promote_actions.push(PoolAction::PromoteFromDram {
                            session_id: session_id.to_string(),
                            kv_bytes: kv_p.max(self.session_kv_bytes(p.token_count)),
                            gdn_bytes: p.gdn_bytes,
                        });
                    }
                    SessionState::DramCold { .. } => {
                        let (kv_p, _) = self.radix.promote_branch(p.leaf_node, StorageTier::Vram, now_ms);
                        promote_actions.push(PoolAction::PromoteFromDram {
                            session_id: session_id.to_string(),
                            kv_bytes: kv_p.max(self.session_kv_bytes(p.token_count)),
                            gdn_bytes: p.gdn_bytes,
                        });
                    }
                    SessionState::Warming { .. }
                    | SessionState::ToolCallsPinned { .. }
                    | SessionState::VramIdle { .. }
                    | SessionState::Active => {}
                }
            }
        }

        // Insert/match full prefix in Radix tree and pin the new leaf in VRAM.
        let prefix_match = self.radix.insert_keys(keys, now_ms, StorageTier::Vram);
        let (promoted_kv, _) = self.radix.promote_branch(prefix_match.leaf_node, StorageTier::Vram, now_ms);
        if self.cfg.supports_device_state_demote && prev.is_none() && promoted_kv > 0 {
            // Reused prefix lived in DRAM/NVMe: promote shared pages into VRAM.
            promote_actions.push(PoolAction::PromoteFromDram {
                session_id: session_id.to_string(),
                kv_bytes: promoted_kv,
                gdn_bytes: 0,
            });
        }
        let vram_pinned = prefix_match.leaf_node != self.radix.root();
        if vram_pinned {
            self.radix.pin_node(prefix_match.leaf_node);
        }

        let gdn_bytes = self.cfg.gdn_bytes_per_seq;
        self.sessions.insert(
            session_id.to_string(),
            SessionEntry {
                session_id: session_id.to_string(),
                state: SessionState::Active,
                leaf_node: prefix_match.leaf_node,
                token_count: keys.len(),
                pending_prefill_tokens: 0,
                decode_headroom_tokens,
                gdn_bytes,
                vram_pinned,
                has_committed_state: true,
                dram_mirror_bytes: 0,
                dram_has_gdn: false,
                last_active_ms: now_ms,
            },
        );

        if prev.is_some() {
            self.prune_orphaned_radix_nodes_into(StorageTier::Vram, &mut actions);
        }

        // Ensure VRAM capacity fits (reclaim expired TTLs + VramIdle + Union-Find + idle pins if needed).
        // Roll back atomically if all VRAM is held by active sessions and cannot fit.
        if let Err(err) = self.ensure_vram_fits_inner(now_ms, &mut actions, None) {
            if let Some(prev_state) = rollback {
                *self = prev_state;
            }
            return Err(err);
        }
        self.enforce_nvme_and_session_limits(&mut actions);
        actions.extend(promote_actions);

        Ok(ActivationResult { prefix_match, actions, pending_prefill_tokens: 0 })
    }

    /// Ensures `kv_vram` covers at least `total_tokens` for an active/warming session during
    /// decode (e.g. if decode advances across a VMM chunk boundary). Returns any required
    /// `VmmResize` actions (empty on the fast path when already covered!).
    pub fn ensure_session_kv_capacity(
        &mut self,
        session_id: &str,
        total_tokens: usize,
        now_ms: u64,
    ) -> Result<Vec<PoolAction>, PoolError> {
        let needs_grow = {
            let entry =
                self.sessions.get(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
            let current_covered = entry
                .token_count
                .saturating_add(entry.pending_prefill_tokens)
                .saturating_add(entry.decode_headroom_tokens);
            total_tokens > current_covered
        };
        if !needs_grow {
            return Ok(Vec::new());
        }
        let rollback = self.clone();
        if let Some(entry) = self.sessions.get_mut(session_id) {
            let base = entry.token_count.saturating_add(entry.pending_prefill_tokens);
            entry.decode_headroom_tokens = total_tokens.saturating_sub(base);
        }
        let mut actions = Vec::new();
        if let Err(err) = self.ensure_vram_fits_inner(now_ms, &mut actions, None) {
            *self = rollback;
            return Err(err);
        }
        Ok(actions)
    }

    /// Commits computed tokens (`prompt` prefix after a prefill chunk, or `prompt + generated`
    /// at the end of a generation turn) into [`RadixPrefixTree`].
    pub fn commit_session_tokens(
        &mut self,
        session_id: &str,
        full_tokens: &[u32],
        now_ms: u64,
    ) -> Result<(), PoolError> {
        let keys: Vec<PrefixKey> = full_tokens.iter().copied().map(PrefixKey::text).collect();
        self.commit_session_keys(session_id, &keys, now_ms)
    }

    /// Commits computed [`PrefixKey`] tokens into [`RadixPrefixTree`], incrementally converting
    /// reserved `pending_prefill_tokens` (and then `decode_headroom_tokens`) into committed Radix nodes.
    pub fn commit_session_keys(
        &mut self,
        session_id: &str,
        full_keys: &[PrefixKey],
        now_ms: u64,
    ) -> Result<(), PoolError> {
        let Some((old_leaf, was_pinned, cur_len, state)) =
            self.sessions.get(session_id).map(|e| (e.leaf_node, e.vram_pinned, e.token_count, e.state.clone()))
        else {
            return Err(PoolError::UnknownSession(session_id.to_string()));
        };
        if full_keys.len() <= cur_len {
            if let Some(e) = self.sessions.get_mut(session_id) {
                if !full_keys.is_empty() {
                    e.has_committed_state = true;
                }
                e.last_active_ms = now_ms;
            }
            return Ok(());
        }
        if was_pinned {
            self.radix.unpin_node(old_leaf);
        }
        let pm = self.radix.insert_keys(full_keys, now_ms, StorageTier::Vram);
        let _ = self.radix.promote_branch(pm.leaf_node, StorageTier::Vram, now_ms);
        let should_pin =
            matches!(state, SessionState::Active | SessionState::ToolCallsPinned { .. } | SessionState::Warming { .. })
                && pm.leaf_node != self.radix.root();
        if should_pin {
            self.radix.pin_node(pm.leaf_node);
        }
        if let Some(e) = self.sessions.get_mut(session_id) {
            let delta = full_keys.len().saturating_sub(cur_len);
            let from_pending = delta.min(e.pending_prefill_tokens);
            e.pending_prefill_tokens -= from_pending;
            let from_headroom = delta - from_pending;
            e.decode_headroom_tokens = e.decode_headroom_tokens.saturating_sub(from_headroom);
            e.leaf_node = pm.leaf_node;
            e.token_count = full_keys.len();
            e.vram_pinned = should_pin;
            e.has_committed_state = true;
            e.last_active_ms = now_ms;
        }
        Ok(())
    }

    /// Stamps an explicit recurrent / auxiliary-state anchor checkpoint on `session_id`'s current branch
    /// (e.g. at `</think>`, `</tool_call>`, or `</tool_output>`).
    pub fn record_anchor(&mut self, session_id: &str, checkpoint: AnchorCheckpoint) -> Result<bool, PoolError> {
        let entry = self.sessions.get(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
        Ok(self.radix.record_anchor_on_branch(entry.leaf_node, checkpoint))
    }

    /// Handles turn completion (`FinishReason::ToolCalls` vs `Stop`/`Length`/`Cancelled`).
    ///
    /// - When `supports_device_state_demote == true`:
    ///   - `ToolCalls`: pins in VRAM until `now_ms + tool_calls_ttl_ms` and schedules DRAM write-through.
    ///   - `Stop` / `Length` / `Cancelled`: immediately demotes KV + GDN to Host DRAM and returns
    ///     freed chunks to `expert_cache`.
    /// - When `supports_device_state_demote == false` (single-slot lazy-warm backend):
    ///   - `ToolCalls`: keeps pinned in VRAM until `now_ms + tool_calls_ttl_ms` WITHOUT emitting
    ///     `ScheduleDramWriteThrough` or billing phantom DRAM bytes.
    ///   - `Stop` / `Length` / `Cancelled`: parks committed state lazily warm in `SessionState::VramIdle`
    ///     (unpinned, evictable by new sessions or `/v1/vram`) WITHOUT emitting destructive
    ///     `DemoteToDram` / `ShrinkState -> 0` or phantom `DramCold` bytes!
    pub fn on_finish(
        &mut self,
        session_id: &str,
        reason: FinishReason,
        now_ms: u64,
    ) -> Result<Vec<PoolAction>, PoolError> {
        let mut actions = Vec::new();
        let page_tokens = self.radix.page_tokens();
        let bytes_per_page = self.radix.bytes_per_page();
        let (has_committed, token_count) = {
            let entry =
                self.sessions.get_mut(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
            entry.last_active_ms = now_ms;
            (entry.has_committed_state, entry.token_count)
        };

        if reason == FinishReason::Cancelled && (!has_committed || token_count == 0) {
            return self.abort_prefill_session(session_id, now_ms);
        }

        match reason {
            FinishReason::ToolCalls => {
                let entry = self.sessions.get_mut(session_id).expect("session exists");
                let ttl_until_ms = now_ms.saturating_add(self.cfg.tool_calls_ttl_ms);
                entry.pending_prefill_tokens = 0;
                entry.decode_headroom_tokens = 0;
                let kv_bytes = (entry.token_count.div_ceil(page_tokens) as u64).saturating_mul(bytes_per_page);
                let gdn_bytes = entry.gdn_bytes;
                entry.state = SessionState::ToolCallsPinned { ttl_until_ms, write_through_done: false };
                if self.cfg.supports_device_state_demote {
                    entry.dram_mirror_bytes = kv_bytes;
                    entry.dram_has_gdn = true;
                    actions.push(PoolAction::ScheduleDramWriteThrough {
                        session_id: session_id.to_string(),
                        kv_bytes,
                        gdn_bytes,
                    });
                } else {
                    entry.dram_mirror_bytes = 0;
                    entry.dram_has_gdn = false;
                }
                self.reconcile_vmm(&mut actions)?;
                self.enforce_dram_budget(now_ms, &mut actions);
            }
            FinishReason::Stop | FinishReason::Length | FinishReason::Cancelled => {
                if self.cfg.supports_device_state_demote {
                    self.demote_session_to_dram_inner(session_id, now_ms, &mut actions)?;
                } else if !has_committed || token_count == 0 {
                    return self.abort_prefill_session(session_id, now_ms);
                } else {
                    self.park_session_vram_idle_inner(session_id, now_ms)?;
                }
                self.reconcile_vmm(&mut actions)?;
                self.enforce_dram_budget(now_ms, &mut actions);
            }
        }
        Ok(actions)
    }

    /// Marks the background DRAM write-through for a `ToolCallsPinned` session as complete.
    pub fn on_write_through_complete(&mut self, session_id: &str) -> Result<(), PoolError> {
        let entry =
            self.sessions.get_mut(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
        if let SessionState::ToolCallsPinned { write_through_done, .. } = &mut entry.state {
            *write_through_done = true;
        }
        Ok(())
    }

    /// Handles UI tab blur / switch-away:
    /// - When `supports_device_state_demote == true`: immediately demotes the session to Host DRAM
    ///   and returns freed VMM chunks to `expert_cache`.
    /// - When `supports_device_state_demote == false`: unpins the session into `SessionState::VramIdle`
    ///   without destructive `DemoteToDram` / `ShrinkState -> 0` or phantom DRAM billing.
    pub fn on_tab_blur(&mut self, session_id: &str, now_ms: u64) -> Result<Vec<PoolAction>, PoolError> {
        if !self.sessions.contains_key(session_id) {
            return Err(PoolError::UnknownSession(session_id.to_string()));
        }
        let mut actions = Vec::new();
        let needs_transition = matches!(
            self.sessions[session_id].state,
            SessionState::Active | SessionState::ToolCallsPinned { .. } | SessionState::Warming { .. }
        );
        if needs_transition {
            if self.cfg.supports_device_state_demote {
                self.demote_session_to_dram_inner(session_id, now_ms, &mut actions)?;
            } else {
                self.park_session_vram_idle_inner(session_id, now_ms)?;
            }
            self.reconcile_vmm(&mut actions)?;
            self.enforce_dram_budget(now_ms, &mut actions);
        }
        Ok(actions)
    }

    /// Handles `POST /v1/kv/warm` (front-end `onFocus` / first-keystroke oracle):
    /// proactively schedules NVMe -> DRAM and/or DRAM -> VRAM promotion ahead of generation.
    ///
    /// Fails closed with [`PoolError::UnsupportedOperation`] (without shrinking `expert_cache` or
    /// pinning phantom `Warming` VRAM) when `supports_device_state_demote == false`.
    pub fn on_kv_warm(&mut self, session_id: &str, now_ms: u64) -> Result<Vec<PoolAction>, PoolError> {
        self.on_kv_warm_with_deadline(session_id, now_ms, None)
    }

    /// Same as [`Self::on_kv_warm`], allowing the caller to specify an explicit
    /// `target_ready_by_ms` hint honored by `Warming` TTL expiration.
    pub fn on_kv_warm_with_deadline(
        &mut self,
        session_id: &str,
        now_ms: u64,
        target_ready_by_ms: Option<u64>,
    ) -> Result<Vec<PoolAction>, PoolError> {
        if !self.cfg.supports_device_state_demote {
            return Err(PoolError::UnsupportedOperation(
                "kv/warm requires backend device-state demote/promote support".to_string(),
            ));
        }
        let entry =
            self.sessions.get(session_id).cloned().ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
        let mut actions = Vec::new();

        match entry.state {
            SessionState::Active | SessionState::Warming { .. } | SessionState::VramIdle { .. } => {
                // Already hot or warming; touch recency.
                self.radix.touch_branch(entry.leaf_node, now_ms);
                if let Some(e) = self.sessions.get_mut(session_id) {
                    e.last_active_ms = now_ms;
                    if let SessionState::Warming { target_ready_by_ms: ref mut existing_deadline, .. } = e.state {
                        if target_ready_by_ms.is_some() {
                            *existing_deadline = target_ready_by_ms;
                        }
                    }
                }
            }
            SessionState::ToolCallsPinned { write_through_done, .. } => {
                // Extend TTL while user focuses tab.
                if let Some(e) = self.sessions.get_mut(session_id) {
                    e.state = SessionState::ToolCallsPinned {
                        ttl_until_ms: now_ms.saturating_add(self.cfg.tool_calls_ttl_ms),
                        write_through_done,
                    };
                    e.last_active_ms = now_ms;
                }
            }
            SessionState::DramCold { .. } => {
                let rollback = self.clone();
                let (kv_p, _) = self.radix.promote_branch(entry.leaf_node, StorageTier::Vram, now_ms);
                self.radix.pin_node(entry.leaf_node);
                let kv_bytes = kv_p.max(self.session_kv_bytes(entry.token_count));
                if let Some(e) = self.sessions.get_mut(session_id) {
                    e.state = SessionState::Warming {
                        target_ready_by_ms: target_ready_by_ms.or(Some(now_ms.saturating_add(1_000))),
                        from_nvme: false,
                    };
                    e.vram_pinned = true;
                    e.dram_has_gdn = false;
                    e.dram_mirror_bytes = 0;
                    e.last_active_ms = now_ms;
                }
                if let Err(err) = self.ensure_vram_fits_inner(now_ms, &mut actions, Some(session_id)) {
                    *self = rollback;
                    return Err(err);
                }
                actions.push(PoolAction::PromoteFromDram {
                    session_id: session_id.to_string(),
                    kv_bytes,
                    gdn_bytes: entry.gdn_bytes,
                });
            }
            SessionState::NvmeSpilled { path, bytes, .. } => {
                let rollback = self.clone();
                let (kv_p, _) = self.radix.promote_branch(entry.leaf_node, StorageTier::Vram, now_ms);
                self.radix.pin_node(entry.leaf_node);
                let kv_bytes = kv_p.max(self.session_kv_bytes(entry.token_count));
                if let Some(e) = self.sessions.get_mut(session_id) {
                    e.state = SessionState::Warming {
                        target_ready_by_ms: target_ready_by_ms.or(Some(now_ms.saturating_add(3_000))),
                        from_nvme: true,
                    };
                    e.vram_pinned = true;
                    e.dram_has_gdn = false;
                    e.dram_mirror_bytes = 0;
                    e.last_active_ms = now_ms;
                }
                if let Err(err) = self.ensure_vram_fits_inner(now_ms, &mut actions, Some(session_id)) {
                    *self = rollback;
                    return Err(err);
                }
                actions.push(PoolAction::PromoteFromNvme {
                    session_id: session_id.to_string(),
                    path,
                    total_bytes: bytes,
                });
                actions.push(PoolAction::PromoteFromDram {
                    session_id: session_id.to_string(),
                    kv_bytes,
                    gdn_bytes: entry.gdn_bytes,
                });
            }
        }
        Ok(actions)
    }

    /// Periodic clock tick: expires overdue `ToolCallsPinned` and `Warming` sessions -> demotes
    /// to DRAM (or transitions/evicts cleanly when `!supports_device_state_demote`) -> grows
    /// `expert_cache` -> prunes orphaned DRAM Radix nodes & enforces DRAM/NVMe/session limits.
    pub fn on_tick(&mut self, now_ms: u64) -> Result<Vec<PoolAction>, PoolError> {
        let mut actions = Vec::new();
        let expired_tool_calls: Vec<SessionId> = self
            .sessions
            .values()
            .filter_map(|s| match s.state {
                SessionState::ToolCallsPinned { ttl_until_ms, .. } if now_ms >= ttl_until_ms => {
                    Some(s.session_id.clone())
                }
                _ => None,
            })
            .collect();
        let expired_warming: Vec<SessionId> = self
            .sessions
            .values()
            .filter_map(|s| {
                self.warming_expires_at_ms(s).filter(|&deadline| now_ms >= deadline).map(|_| s.session_id.clone())
            })
            .collect();

        let mut vmm_changed = false;
        if self.cfg.supports_device_state_demote {
            for sid in expired_tool_calls.into_iter().chain(expired_warming) {
                self.demote_session_to_dram_inner(&sid, now_ms, &mut actions)?;
                vmm_changed = true;
            }
        } else {
            for sid in expired_tool_calls {
                self.park_session_vram_idle_inner(&sid, now_ms)?;
            }
            for sid in expired_warming {
                self.evict_vram_session_inner(&sid, DropReason::VramEvicted, &mut actions);
                vmm_changed = true;
            }
        }

        if vmm_changed {
            self.reconcile_vmm(&mut actions)?;
        }

        self.enforce_dram_budget(now_ms, &mut actions);
        Ok(actions)
    }

    /// Runs Union-Find connected-component eviction on `target_tier` to reclaim at least
    /// `needed_bytes`, skipping all 0-byte pinned subtrees and preserving colder descendant
    /// sessions (`DramCold` / `NvmeSpilled`) when an unpinned `Vram` ancestor is demoted.
    pub fn evict_radix_components(&mut self, target_tier: StorageTier, needed_bytes: u64) -> Vec<PoolAction> {
        if needed_bytes == 0 {
            return Vec::new();
        }
        let (components, _stats) = self.radix.find_evictable_components(target_tier);
        let mut actions = Vec::new();
        let mut reclaimed_total = 0u64;

        for comp in components {
            if reclaimed_total >= needed_bytes {
                break;
            }
            let reclaimed = self.radix.evict_component(&comp);
            if reclaimed > 0 {
                reclaimed_total += reclaimed;
                // Only remove unpinned sessions whose leaf node was actually deleted from the
                // Radix tree; colder descendants (and nodes demoted to Dram instead of deleted)
                // stay intact!
                let removed_sids: Vec<SessionId> = self
                    .sessions
                    .values()
                    .filter(|s| !s.vram_pinned && !self.radix.contains_node(s.leaf_node))
                    .map(|s| s.session_id.clone())
                    .collect();
                for sid in removed_sids {
                    self.sessions.remove(&sid);
                    actions.push(PoolAction::DropColdSession {
                        session_id: sid,
                        freed_dram_bytes: 0,
                        reason: if target_tier == StorageTier::Vram {
                            DropReason::VramEvicted
                        } else {
                            DropReason::ExplicitDrop
                        },
                    });
                }
                actions.push(PoolAction::EvictRadixComponent {
                    node_ids: comp.node_ids,
                    tier: target_tier,
                    reclaimed_bytes: reclaimed,
                });
            }
        }
        actions
    }

    fn park_session_vram_idle_inner(&mut self, session_id: &str, now_ms: u64) -> Result<(), PoolError> {
        let e = self.sessions.get_mut(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
        if e.vram_pinned {
            self.radix.unpin_node(e.leaf_node);
            e.vram_pinned = false;
        }
        e.state = SessionState::VramIdle { idle_since_ms: now_ms };
        e.pending_prefill_tokens = 0;
        e.decode_headroom_tokens = 0;
        e.dram_mirror_bytes = 0;
        e.dram_has_gdn = false;
        e.last_active_ms = now_ms;
        Ok(())
    }

    fn evict_vram_session_inner(&mut self, session_id: &str, reason: DropReason, actions: &mut Vec<PoolAction>) {
        let Some(entry) = self.sessions.remove(session_id) else {
            return;
        };
        if entry.vram_pinned {
            self.radix.unpin_node(entry.leaf_node);
        }
        let other_leaves: BTreeSet<NodeId> = self.sessions.values().map(|s| s.leaf_node).collect();
        let (removed, reclaimed) = self.radix.evict_exclusive_branch(entry.leaf_node, StorageTier::Vram, &other_leaves);
        if !removed.is_empty() && reclaimed > 0 {
            actions.push(PoolAction::EvictRadixComponent {
                node_ids: removed,
                tier: StorageTier::Vram,
                reclaimed_bytes: reclaimed,
            });
        }
        actions.push(PoolAction::DropColdSession { session_id: session_id.to_string(), freed_dram_bytes: 0, reason });
    }

    fn demote_session_to_dram_inner(
        &mut self,
        session_id: &str,
        now_ms: u64,
        actions: &mut Vec<PoolAction>,
    ) -> Result<(), PoolError> {
        let (leaf, gdn_bytes, already_written_through, token_count) = {
            let e =
                self.sessions.get_mut(session_id).ok_or_else(|| PoolError::UnknownSession(session_id.to_string()))?;
            let wt_done = matches!(e.state, SessionState::ToolCallsPinned { write_through_done: true, .. });
            if e.vram_pinned {
                self.radix.unpin_node(e.leaf_node);
                e.vram_pinned = false;
            }
            e.state = SessionState::DramCold { demoted_at_ms: now_ms };
            e.pending_prefill_tokens = 0;
            e.decode_headroom_tokens = 0;
            e.dram_mirror_bytes = 0;
            e.dram_has_gdn = true;
            e.last_active_ms = now_ms;
            (e.leaf_node, e.gdn_bytes, wt_done, e.token_count)
        };

        let (demoted_kv, demoted_anchor_gdn) =
            self.radix.demote_exclusive_branch(leaf, StorageTier::Vram, StorageTier::Dram);
        let reported_kv = if demoted_kv > 0 { demoted_kv } else { self.session_kv_bytes(token_count) };
        actions.push(PoolAction::DemoteToDram {
            session_id: session_id.to_string(),
            kv_bytes: reported_kv,
            gdn_bytes: gdn_bytes + demoted_anchor_gdn,
            already_written_through,
        });
        Ok(())
    }

    fn reconcile_vmm(&mut self, actions: &mut Vec<PoolAction>) -> Result<(), PoolError> {
        let (vram_kv, vram_gdn) = self.live_vram_usage();
        let resizes = self.vmm.reconcile(vram_kv, vram_gdn)?;
        for r in resizes {
            actions.push(PoolAction::VmmResize(r));
        }
        Ok(())
    }

    fn vram_fits_budget(&self, max_state: u64) -> bool {
        let (kv, gdn) = self.live_vram_usage();
        self.aligned_need(kv, gdn) <= max_state
    }

    fn ensure_vram_fits_inner(
        &mut self,
        now_ms: u64,
        actions: &mut Vec<PoolAction>,
        exclude_warming_sid: Option<&str>,
    ) -> Result<(), PoolError> {
        let max_state = self.vmm.max_kv_plus_gdn_bytes();
        if self.vram_fits_budget(max_state) {
            return self.reconcile_vmm(actions);
        }
        // Always allow preempting idle `Warming` pins so active generation requests never 409
        // behind abandoned `/v1/kv/warm` tabs (excluding the session currently being warmed).
        self.reclaim_vram_to_budget(max_state, now_ms, actions, true, exclude_warming_sid)?;
        self.reconcile_vmm(actions)?;
        self.enforce_dram_budget(now_ms, actions);
        Ok(())
    }

    fn reclaim_vram_to_budget(
        &mut self,
        max_state: u64,
        now_ms: u64,
        actions: &mut Vec<PoolAction>,
        demote_warming: bool,
        exclude_warming_sid: Option<&str>,
    ) -> Result<(), PoolError> {
        // Step 1: Already within budget.
        if self.vram_fits_budget(max_state) {
            return Ok(());
        }

        // Step 2: Expire overdue `ToolCallsPinned` and overdue `Warming` sessions.
        let overdue: Vec<SessionId> = self
            .sessions
            .values()
            .filter_map(|s| match s.state {
                SessionState::ToolCallsPinned { ttl_until_ms, .. } if now_ms >= ttl_until_ms => {
                    Some(s.session_id.clone())
                }
                SessionState::Warming { .. } if exclude_warming_sid != Some(s.session_id.as_str()) => {
                    self.warming_expires_at_ms(s).filter(|&d| now_ms >= d).map(|_| s.session_id.clone())
                }
                _ => None,
            })
            .collect();
        for sid in overdue {
            if self.cfg.supports_device_state_demote {
                self.demote_session_to_dram_inner(&sid, now_ms, actions)?;
            } else {
                self.evict_vram_session_inner(&sid, DropReason::VramEvicted, actions);
            }
        }
        if self.vram_fits_budget(max_state) {
            return Ok(());
        }

        // Step 3: Evict unpinned `VramIdle` sessions (oldest first).
        let mut vram_idle: Vec<(u64, SessionId)> = self
            .sessions
            .values()
            .filter_map(|s| match s.state {
                SessionState::VramIdle { idle_since_ms } => Some((idle_since_ms, s.session_id.clone())),
                _ => None,
            })
            .collect();
        vram_idle.sort();
        for (_, sid) in vram_idle {
            self.evict_vram_session_inner(&sid, DropReason::VramEvicted, actions);
            if self.vram_fits_budget(max_state) {
                return Ok(());
            }
        }

        // Step 4: Run Union-Find connected-component eviction on unpinned VRAM Radix subtrees.
        let (kv1, gdn1) = self.live_vram_usage();
        let kv_excess = self
            .vmm
            .config()
            .kv_max_bytes
            .filter(|_| !self.vmm.config().kv_has_dram_backing)
            .map_or(0, |max| kv1.saturating_sub(max));
        let gdn_excess = self
            .vmm
            .config()
            .gdn_max_bytes
            .filter(|_| !self.vmm.config().gdn_has_dram_backing)
            .map_or(0, |max| gdn1.saturating_sub(max));
        let total_excess = match self.vmm.plan_kv_gdn_targets(kv1, gdn1) {
            Ok((wk, wg)) => wk.saturating_add(wg).saturating_sub(max_state),
            Err(_) => kv_excess.saturating_add(gdn_excess).max(1),
        };
        let excess = total_excess.max(kv_excess).max(gdn_excess);
        let evict_actions = self.evict_radix_components(StorageTier::Vram, excess);
        actions.extend(evict_actions);
        if self.vram_fits_budget(max_state) {
            return Ok(());
        }

        // Step 5: Demote/evict oldest `ToolCallsPinned` sessions early so active decode / VRAM reserve fits.
        let mut pinned_idle: Vec<(u64, SessionId)> = self
            .sessions
            .values()
            .filter_map(|s| match s.state {
                SessionState::ToolCallsPinned { ttl_until_ms, .. } => Some((ttl_until_ms, s.session_id.clone())),
                _ => None,
            })
            .collect();
        pinned_idle.sort();
        for (_, sid) in pinned_idle {
            if self.cfg.supports_device_state_demote {
                self.demote_session_to_dram_inner(&sid, now_ms, actions)?;
            } else {
                self.evict_vram_session_inner(&sid, DropReason::VramEvicted, actions);
            }
            if self.vram_fits_budget(max_state) {
                return Ok(());
            }
        }

        // Step 6: Preempt proactively warmed (non-running) sessions so active requests or
        // external `/v1/vram` reservations never 409 behind idle `Warming` tabs.
        if demote_warming {
            let mut warming_idle: Vec<(u64, SessionId)> = self
                .sessions
                .values()
                .filter_map(|s| match s.state {
                    SessionState::Warming { .. } if exclude_warming_sid != Some(s.session_id.as_str()) => {
                        Some((s.last_active_ms, s.session_id.clone()))
                    }
                    _ => None,
                })
                .collect();
            warming_idle.sort();
            for (_, sid) in warming_idle {
                if self.cfg.supports_device_state_demote {
                    self.demote_session_to_dram_inner(&sid, now_ms, actions)?;
                } else {
                    self.evict_vram_session_inner(&sid, DropReason::VramEvicted, actions);
                }
                if self.vram_fits_budget(max_state) {
                    return Ok(());
                }
            }
        }

        Ok(())
    }

    fn aligned_need(&self, kv: u64, gdn: u64) -> u64 {
        self.vmm.planned_state_bytes(kv, gdn)
    }

    fn drop_cold_session_inner(
        &mut self,
        sid: String,
        fallback_gdn: u64,
        tier: StorageTier,
        reason: DropReason,
        actions: &mut Vec<PoolAction>,
    ) {
        let before_dram = self.live_dram_usage();
        if let Some(e) = self.sessions.remove(&sid) {
            if e.vram_pinned {
                self.radix.unpin_node(e.leaf_node);
            }
            let other_leaves: BTreeSet<NodeId> = self.sessions.values().map(|s| s.leaf_node).collect();
            let (removed, reclaimed) = self.radix.evict_exclusive_branch(e.leaf_node, tier, &other_leaves);
            if !removed.is_empty() && reclaimed > 0 {
                actions.push(PoolAction::EvictRadixComponent { node_ids: removed, tier, reclaimed_bytes: reclaimed });
            }
        }
        let freed = before_dram.saturating_sub(self.live_dram_usage());
        actions.push(PoolAction::DropColdSession {
            session_id: sid,
            freed_dram_bytes: if tier == StorageTier::Dram { freed.max(fallback_gdn) } else { freed },
            reason,
        });
    }

    /// Enforces orphaned Radix DRAM pruning, `cfg.dram_budget_bytes` (`--ram-budget`) respecting
    /// `SpillPolicy::{SpillCost, Always, Never}` and `has_spill_arena`, plus bounded
    /// `nvme_budget_bytes` / `max_tracked_sessions` LRU caps.
    fn enforce_dram_budget(&mut self, now_ms: u64, actions: &mut Vec<PoolAction>) {
        // Step 0: Always prune orphaned `StorageTier::Dram` Radix nodes (e.g. from diverged
        // `<think>`-stripped turns) BEFORE spilling or dropping any live cold session!
        self.prune_orphaned_radix_nodes_into(StorageTier::Dram, actions);

        if self.cfg.dram_budget_bytes > 0 && self.live_dram_usage() > self.cfg.dram_budget_bytes {
            let mut cold_candidates: Vec<(u64, SessionId)> = self
                .sessions
                .values()
                .filter_map(|s| match s.state {
                    SessionState::DramCold { demoted_at_ms } => Some((demoted_at_ms, s.session_id.clone())),
                    _ => None,
                })
                .collect();
            cold_candidates.sort();

            for (_, sid) in cold_candidates {
                if self.live_dram_usage() <= self.cfg.dram_budget_bytes {
                    break;
                }
                let Some(entry) = self.sessions.get(&sid).cloned() else {
                    continue;
                };
                let est_kv = self.session_kv_bytes(entry.token_count);
                let total_bytes = est_kv.saturating_add(entry.gdn_bytes);
                let (spill_cost_ok, recompute_ms, io_ms) =
                    self.cfg.spill_cost.evaluate(entry.token_count, total_bytes, None);

                let decision = if !self.cfg.has_spill_arena {
                    Err(DropReason::SpillPolicyDisabled)
                } else {
                    match self.cfg.spill_policy {
                        SpillPolicy::Never => Err(DropReason::SpillPolicyDisabled),
                        SpillPolicy::Always => Ok(()),
                        SpillPolicy::SpillCost => {
                            if spill_cost_ok {
                                Ok(())
                            } else {
                                Err(DropReason::SpillCostRejected)
                            }
                        }
                    }
                };

                match decision {
                    Ok(()) => {
                        let path = self.next_spill_path(&sid);
                        let (kv_moved, anchor_moved) =
                            self.radix.demote_exclusive_branch(entry.leaf_node, StorageTier::Dram, StorageTier::Nvme);
                        let spill_bytes = kv_moved.max(est_kv) + entry.gdn_bytes + anchor_moved;
                        if let Some(e) = self.sessions.get_mut(&sid) {
                            e.state = SessionState::NvmeSpilled {
                                path: path.clone(),
                                bytes: spill_bytes,
                                spilled_at_ms: now_ms,
                            };
                            e.dram_has_gdn = false;
                            e.dram_mirror_bytes = 0;
                        }
                        actions.push(PoolAction::SpillToNvme {
                            session_id: sid,
                            path,
                            total_bytes: spill_bytes,
                            recompute_ms,
                            io_ms,
                        });
                    }
                    Err(reason) => {
                        self.drop_cold_session_inner(sid, entry.gdn_bytes, StorageTier::Dram, reason, actions);
                    }
                }
            }
        }

        self.enforce_nvme_and_session_limits(actions);
    }

    fn enforce_nvme_and_session_limits(&mut self, actions: &mut Vec<PoolAction>) {
        // 1. Enforce optional `nvme_budget_bytes` cap via oldest-spilled LRU eviction.
        if self.cfg.nvme_budget_bytes > 0 {
            while self.live_nvme_usage() > self.cfg.nvme_budget_bytes {
                let oldest_nvme = self
                    .sessions
                    .values()
                    .filter_map(|s| match s.state {
                        SessionState::NvmeSpilled { spilled_at_ms, .. } => {
                            Some((spilled_at_ms, s.last_active_ms, s.session_id.clone()))
                        }
                        _ => None,
                    })
                    .min();
                let Some((_, _, sid)) = oldest_nvme else {
                    break;
                };
                self.drop_cold_session_inner(sid, 0, StorageTier::Nvme, DropReason::NvmeBudgetExceeded, actions);
            }
        }

        // 2. Enforce optional `max_tracked_sessions` cap (coldest tier first, then LRU timestamp),
        //    never evicting `SessionState::Active`.
        if self.cfg.max_tracked_sessions > 0 && self.sessions.len() > self.cfg.max_tracked_sessions {
            let mut evicted_vram = false;
            while self.sessions.len() > self.cfg.max_tracked_sessions {
                let victim = self
                    .sessions
                    .values()
                    .filter_map(|s| {
                        let (rank, ts, tier) = match s.state {
                            SessionState::NvmeSpilled { spilled_at_ms, .. } => (0u8, spilled_at_ms, StorageTier::Nvme),
                            SessionState::DramCold { demoted_at_ms } => (1u8, demoted_at_ms, StorageTier::Dram),
                            SessionState::VramIdle { idle_since_ms } => (2u8, idle_since_ms, StorageTier::Vram),
                            SessionState::Warming { .. } => (3u8, s.last_active_ms, StorageTier::Vram),
                            SessionState::ToolCallsPinned { ttl_until_ms, .. } => {
                                (4u8, ttl_until_ms, StorageTier::Vram)
                            }
                            SessionState::Active => return None,
                        };
                        Some(((rank, ts, s.last_active_ms, s.session_id.clone()), tier, s.gdn_bytes))
                    })
                    .min_by(|a, b| a.0.cmp(&b.0));

                let Some(((_, _, _, sid), tier, gdn_bytes)) = victim else {
                    break;
                };
                if tier == StorageTier::Vram {
                    evicted_vram = true;
                }
                self.drop_cold_session_inner(sid, gdn_bytes, tier, DropReason::SessionLimitExceeded, actions);
            }
            if evicted_vram {
                let _ = self.reconcile_vmm(actions);
            }
        }
    }
}
