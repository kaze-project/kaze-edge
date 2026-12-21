//! Live physical GPU `vram_vmm` bounds projection and [`ElasticCliVmmController`]
//! driving chunk-aligned elastic KV/GDN <-> ExpertCache sliding for CLI commands.

use std::collections::BTreeMap;

use kaze_edge_exec::Engine;
use kaze_edge_manifest::{CalibRole, Protocol, StateInfo, StateKind};
use kaze_edge_pool::{
    ElasticVmmLedger, OffloadPolicy, VmmLedgerConfig, VmmResizeAction, DEFAULT_VMM_GRANULARITY_BYTES,
};

use crate::engine_load::calib_name_for_role;
use crate::fill_staging::ensure_paged_backings_pinned_if_overflow;

// ---------------------------------------------------------------------------
// Shared Live VMM Bounds Projection & Elastic CLI Controller (`serve`/`bench`/`run`)
// ---------------------------------------------------------------------------

/// Resolves hardware VMM granularity, falling back to [`DEFAULT_VMM_GRANULARITY_BYTES`] ONLY when
/// the driver returned `0` (preserving sub-2 MiB granularities on embedded/`aarch64`/UMA GPUs).
pub fn resolve_vmm_granularity(probed: u64) -> u64 {
    match probed {
        0 => DEFAULT_VMM_GRANULARITY_BYTES,
        g => g,
    }
}

/// Live physical GPU VMM allocation snapshot for one elastic state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveVmmStateBounds {
    pub active_bytes: u64,
    pub reserved_bytes: u64,
    pub min_bytes: Option<u64>,
    pub backing_bytes: u64,
}

/// Derives `(min_bytes, initial_bytes, max_bytes)` directly from `Protocol::StateInfo`
/// (`min_bytes_resolved`, `initial_bytes_resolved`, `max_reserved_bytes_resolved`) intersected
/// with live GPU VMM `reserved_bytes` and `state_min_bytes()` (zero `state_capacities` heuristics).
pub fn resolve_live_state_bounds(
    info: Option<&StateInfo>,
    live: LiveVmmStateBounds,
    chunk_bytes: u64,
) -> (u64, u64, u64) {
    let initial_bytes = live.active_bytes;
    let live_cap = live.reserved_bytes.max(live.active_bytes);
    let max_bytes = info
        .and_then(|s| s.max_reserved_bytes_resolved)
        .map_or(live_cap, |decl_max| decl_max.min(live_cap))
        .max(live.active_bytes);

    let proto_min = info.map_or(live.active_bytes, |s| s.min_bytes_resolved);
    let raw_min = match live.min_bytes {
        Some(live_min) => proto_min.max(live_min),
        None => {
            if info.is_some_and(|s| {
                matches!(s.kind, StateKind::PagedTokens | StateKind::PerSeq)
                    && s.min_pages_resolved.is_none()
                    && s.min_bytes_resolved > 0
                    && s.min_bytes_resolved == s.initial_bytes_resolved
            }) {
                live.active_bytes
            } else {
                proto_min
            }
        }
    };
    let capped_min = raw_min.min(live.active_bytes);
    let min_bytes =
        if chunk_bytes.is_power_of_two() && chunk_bytes > 0 { capped_min & !(chunk_bytes - 1) } else { capped_min };
    (min_bytes, initial_bytes, max_bytes)
}

/// Synchronizes a [`VmmLedgerConfig`] against live physical GPU Pass A/B `vram_vmm` state regions
/// (`live_states`, filtered strictly to `is_state_vmm`), shared across `serve`, `bench`, and `run`.
pub fn apply_live_vmm_bounds_to_config(
    vmm_config: &mut VmmLedgerConfig,
    protocol: &Protocol,
    live_states: &BTreeMap<String, LiveVmmStateBounds>,
    live_chunk_bytes: Option<u64>,
    min_vmm_chunk: u64,
) {
    if let Some(chunk) = live_chunk_bytes {
        if chunk.is_power_of_two() && chunk > 0 {
            vmm_config.chunk_bytes = chunk;
            if vmm_config.total_vmm_bytes < chunk {
                vmm_config.total_vmm_bytes = chunk;
            }
        }
    }
    let chunk = vmm_config.chunk_bytes;

    if let Some(kv_name) = vmm_config.kv_state_name.clone() {
        if let Some(&live) = live_states.get(&kv_name) {
            let (min_b, init_b, max_b) = resolve_live_state_bounds(protocol.state_info(&kv_name), live, chunk);
            vmm_config.kv_min_bytes = min_b;
            vmm_config.kv_initial_bytes = Some(init_b);
            vmm_config.kv_max_bytes = Some(max_b);
            vmm_config.kv_backing_bytes = live.backing_bytes;
            if live.backing_bytes > 0 {
                vmm_config.kv_has_dram_backing = true;
            }
        } else {
            vmm_config.kv_state_name = None;
            vmm_config.kv_initial_bytes = None;
            vmm_config.kv_max_bytes = None;
            vmm_config.kv_min_bytes = 0;
            vmm_config.kv_backing_bytes = 0;
        }
    }

    if let Some(gdn_name) = vmm_config.gdn_state_name.clone() {
        if let Some(&live) = live_states.get(&gdn_name) {
            let (min_b, init_b, max_b) = resolve_live_state_bounds(protocol.state_info(&gdn_name), live, chunk);
            vmm_config.gdn_min_bytes = min_b;
            vmm_config.gdn_initial_bytes = Some(init_b);
            vmm_config.gdn_max_bytes = Some(max_b);
        } else {
            vmm_config.gdn_state_name = None;
            vmm_config.gdn_initial_bytes = None;
            vmm_config.gdn_max_bytes = None;
            vmm_config.gdn_min_bytes = 0;
        }
    }

    if !vmm_config.secondary_vmm_state_names.is_empty() {
        let mut live_sec = 0u64;
        for sname in &vmm_config.secondary_vmm_state_names {
            if let Some(live) = live_states.get(sname) {
                live_sec = live_sec.saturating_add(live.active_bytes);
            }
        }
        vmm_config.secondary_vmm_fixed_bytes = live_sec;
    }

    if vmm_config.kv_min_bytes == 0
        && vmm_config.gdn_min_bytes == 0
        && vmm_config.total_vmm_bytes < vmm_config.chunk_bytes
        && min_vmm_chunk.is_power_of_two()
        && min_vmm_chunk <= vmm_config.total_vmm_bytes
    {
        vmm_config.chunk_bytes = min_vmm_chunk;
    }

    if let Some(ep_name) = vmm_config.expert_cache_state_name.clone() {
        if let Some(&live) = live_states.get(&ep_name) {
            let (ep_min, _, ep_max) =
                resolve_live_state_bounds(protocol.state_info(&ep_name), live, vmm_config.chunk_bytes);
            vmm_config.expert_cache_max_bytes = Some(match vmm_config.expert_cache_max_bytes {
                Some(existing) => existing.min(ep_max).max(live.active_bytes),
                None => ep_max,
            });
            vmm_config.expert_cache_min_bytes = ep_min;
        } else {
            vmm_config.expert_cache_state_name = None;
            vmm_config.expert_cache_min_bytes = 0;
            vmm_config.expert_cache_max_bytes = Some(0);
        }
    }
}

/// Probes live `vram_vmm` state regions on `engine` and returns
/// `(live_states, live_chunk_bytes, vmm_gran, min_vmm_chunk, total_vmm_bytes)`.
pub fn probe_live_vmm_states(
    engine: &Engine,
    protocol: &Protocol,
) -> (BTreeMap<String, LiveVmmStateBounds>, Option<u64>, u64, u64, u64) {
    let vmm_gran = resolve_vmm_granularity(engine.memory().vmm_granularity_bytes());
    let live_states: BTreeMap<String, LiveVmmStateBounds> = protocol
        .state_infos
        .keys()
        .filter(|sname| engine.memory().is_state_vmm(sname))
        .filter_map(|sname| {
            engine.memory().state(sname).map(|st| {
                (
                    sname.clone(),
                    LiveVmmStateBounds {
                        active_bytes: st.active_bytes,
                        reserved_bytes: st.reserved_bytes,
                        min_bytes: engine.state_min_bytes(sname),
                        backing_bytes: st.backing_bytes,
                    },
                )
            })
        })
        .collect();
    let live_chunk_bytes = live_states.keys().filter_map(|sname| engine.memory().state_vmm_chunk_bytes(sname)).max();
    let min_vmm_chunk = live_chunk_bytes.unwrap_or(vmm_gran);
    let managed_vmm_active: u64 = live_states.values().map(|b| b.active_bytes).sum();
    let live_vmm_active =
        if managed_vmm_active > 0 { managed_vmm_active } else { engine.memory().vram_vmm_active_bytes() };
    let total_vmm_bytes = if live_vmm_active > 0 { live_vmm_active.max(min_vmm_chunk) } else { min_vmm_chunk };
    (live_states, live_chunk_bytes, vmm_gran, min_vmm_chunk, total_vmm_bytes)
}

/// Shared elastic `vram_vmm` controller for offline CLI subcommands (`kaze-edge bench` and
/// `kaze-edge run`), reusing [`ElasticVmmLedger`] (`Shrink-Before-Grow` +
/// `sync_state_capacity_buffers` + dynamic `offload_policy`) whenever `--kv-resident` is not
/// explicitly pinned.
pub struct ElasticCliVmmController {
    ledger: ElasticVmmLedger,
    kv_page_tokens: u64,
    kv_page_bytes: u64,
    kv_initial_bytes: u64,
    gdn_bytes_per_seq: u64,
    total_routed_expert_bytes: Option<u64>,
    base_frac_q16: u32,
    last_policy: Option<OffloadPolicy>,
}

impl ElasticCliVmmController {
    /// Builds a pure-CPU controller directly from a validated [`VmmLedgerConfig`] and state
    /// geometry (used by [`Self::try_from_engine`] and deterministic unit tests).
    pub fn from_config(
        vmm_cfg: VmmLedgerConfig,
        kv_page_tokens: u64,
        kv_page_bytes: u64,
        gdn_bytes_per_seq: u64,
        total_routed_expert_bytes: Option<u64>,
        base_frac_q16: u32,
    ) -> Result<Self, String> {
        let kv_initial_bytes = vmm_cfg.kv_initial_bytes.unwrap_or(vmm_cfg.kv_min_bytes);
        let ledger = ElasticVmmLedger::new(vmm_cfg).map_err(|e| format!("elastic VMM ledger init failed: {e}"))?;
        Ok(Self {
            ledger,
            kv_page_tokens: kv_page_tokens.max(1),
            kv_page_bytes,
            kv_initial_bytes,
            gdn_bytes_per_seq,
            total_routed_expert_bytes: total_routed_expert_bytes.filter(|&b| b > 0),
            base_frac_q16: base_frac_q16.min(65_536),
            last_policy: None,
        })
    }

    /// Creates an elastic VMM controller for `engine` when `--kv-resident` was not explicitly
    /// locked and the manifest exposes an elastic `vram_vmm` KV or `PerSeq` sequence state.
    pub fn try_from_engine(engine: &Engine, kv_resident_locked: bool, preserve_expert_cache: bool) -> Option<Self> {
        if kv_resident_locked {
            return None;
        }
        let protocol = engine.protocol()?;
        let (live_states, live_chunk_bytes, vmm_gran, min_vmm_chunk, total_vmm_bytes) =
            probe_live_vmm_states(engine, protocol);
        if live_states.is_empty() {
            return None;
        }

        let mut vmm_cfg =
            VmmLedgerConfig::from_protocol_with_machine(protocol, engine.machine.as_ref(), total_vmm_bytes, vmm_gran);
        if let Some(ref mcfg) = engine.machine {
            vmm_cfg = vmm_cfg
                .with_overlap_bandwidths(mcfg.bandwidth.pcie_h2d_overlap_gbps, mcfg.bandwidth.cpu_moe_overlap_gbps);
        }
        apply_live_vmm_bounds_to_config(&mut vmm_cfg, protocol, &live_states, live_chunk_bytes, min_vmm_chunk);
        vmm_cfg.preserve_expert_cache_before_kv_grow = preserve_expert_cache;

        let kv_elastic = vmm_cfg
            .kv_state_name
            .as_ref()
            .is_some_and(|_| vmm_cfg.kv_max_bytes.is_none_or(|mx| mx > vmm_cfg.kv_min_bytes));
        let gdn_elastic = vmm_cfg
            .gdn_state_name
            .as_ref()
            .is_some_and(|_| vmm_cfg.gdn_max_bytes.is_none_or(|mx| mx > vmm_cfg.gdn_min_bytes));
        if !kv_elastic && !gdn_elastic {
            return None;
        }

        let kv_info = vmm_cfg.kv_state_name.as_deref().and_then(|n| protocol.state_info(n));
        let gdn_info = vmm_cfg.gdn_state_name.as_deref().and_then(|n| protocol.state_info(n));
        let kv_page_tokens = kv_info.and_then(|s| s.page_tokens).unwrap_or(1).max(1);
        let kv_page_bytes = kv_info.and_then(StateInfo::page_bytes).unwrap_or(0);
        let gdn_bytes_per_seq = gdn_info.and_then(|s| s.bytes_per_seq).unwrap_or(0);
        let total_routed_expert_bytes = vmm_cfg
            .expert_cache_state_name
            .as_deref()
            .and_then(|n| protocol.state_info(n))
            .and_then(|s| s.max_reserved_bytes_resolved)
            .filter(|&b| b > 0);
        let base_frac_q16 = calib_name_for_role(engine.manifest(), Some(protocol), CalibRole::OffloadFracQ16)
            .and_then(|n| engine.resolved_calib.get(n))
            .and_then(|v| v.as_u64())
            .map(|v| v.min(65_536) as u32)
            .unwrap_or(65_536);

        Self::from_config(
            vmm_cfg,
            kv_page_tokens,
            kv_page_bytes,
            gdn_bytes_per_seq,
            total_routed_expert_bytes,
            base_frac_q16,
        )
        .ok()
    }

    pub fn ledger(&self) -> &ElasticVmmLedger {
        &self.ledger
    }

    /// Pure-CPU planner computing ordered shrink-before-grow [`VmmResizeAction`]s and optional
    /// updated [`OffloadPolicy`] for `(required_tokens, seqs)`.
    pub fn plan_for_tokens(
        &mut self,
        required_tokens: u64,
        seqs: u64,
    ) -> Result<(Vec<VmmResizeAction>, Option<OffloadPolicy>), String> {
        let seqs = seqs.max(1);
        let cfg = self.ledger.config().clone();
        let chunk = cfg.chunk_bytes;

        let raw_gdn = if cfg.gdn_state_name.is_some() && self.gdn_bytes_per_seq > 0 {
            seqs.saturating_add(1).saturating_mul(self.gdn_bytes_per_seq)
        } else {
            0
        };
        let eff_gdn = if cfg.gdn_has_dram_backing {
            let max_gdn_avail = self.ledger.max_kv_plus_gdn_bytes().saturating_sub(cfg.kv_min_bytes);
            let gdn_cap = if max_gdn_avail <= cfg.gdn_min_bytes {
                cfg.gdn_min_bytes
            } else {
                cfg.gdn_min_bytes + ((max_gdn_avail - cfg.gdn_min_bytes) & !(chunk - 1))
            };
            raw_gdn.min(gdn_cap)
        } else {
            raw_gdn
        };

        let (_, want_gdn) = self
            .ledger
            .plan_kv_gdn_targets(0, eff_gdn)
            .map_err(|e| format!("elastic VMM GDN target planning failed: {e}"))?;

        let raw_kv = if cfg.kv_state_name.is_some() && self.kv_page_bytes > 0 {
            required_tokens.max(1).div_ceil(self.kv_page_tokens).saturating_mul(seqs).saturating_mul(self.kv_page_bytes)
        } else {
            0
        };

        // Avoid redundant unmap/remap churn below `kv_initial_bytes` when `expert_cache` is
        // already capped at 100% (`expert_cache_max_bytes`), while still shrinking below
        // `kv_initial_bytes` whenever freed VRAM directly grows `expert_cache`.
        let free_kv_floor = if cfg.kv_state_name.is_some() {
            match (cfg.expert_cache_state_name.as_ref(), cfg.expert_cache_max_bytes) {
                (Some(_), Some(ep_max)) => {
                    let ep_cap_aligned =
                        if chunk.is_power_of_two() && chunk > 0 { ep_max & !(chunk - 1) } else { ep_max };
                    let headroom = self
                        .ledger
                        .effective_total_bytes()
                        .saturating_sub(ep_cap_aligned)
                        .saturating_sub(cfg.secondary_vmm_fixed_bytes)
                        .saturating_sub(want_gdn);
                    self.kv_initial_bytes.min(headroom)
                }
                (None, _) => self.kv_initial_bytes,
                (Some(_), None) => 0,
            }
        } else {
            0
        };

        let desired_kv = raw_kv.max(free_kv_floor);
        let eff_kv = if cfg.kv_has_dram_backing && !cfg.preserve_expert_cache_before_kv_grow {
            let avail_kv = self.ledger.max_kv_plus_gdn_bytes().saturating_sub(want_gdn);
            let kv_cap = if avail_kv <= cfg.kv_min_bytes {
                cfg.kv_min_bytes
            } else {
                cfg.kv_min_bytes + ((avail_kv - cfg.kv_min_bytes) & !(chunk - 1))
            };
            desired_kv.min(kv_cap)
        } else {
            desired_kv
        };

        let actions = self
            .ledger
            .reconcile(eff_kv, eff_gdn)
            .map_err(|e| format!("elastic VMM reconcile for {required_tokens} tokens x {seqs} seqs failed: {e}"))?;

        let policy_update = if self.total_routed_expert_bytes.is_some() && !actions.is_empty() {
            let pol = self.ledger.recommended_offload_policy(self.base_frac_q16, self.total_routed_expert_bytes);
            if self.last_policy != Some(pol) {
                self.last_policy = Some(pol);
                Some(pol)
            } else {
                None
            }
        } else {
            None
        };
        Ok((actions, policy_update))
    }

    /// Executes ordered shrink-before-grow VMM resizing on `engine`, syncing `state_capacity`
    /// scalars and dynamic `offload_policy` buffers. Returns `Ok(true)` if any VMM state changed.
    pub fn ensure_capacity(&mut self, engine: &mut Engine, required_tokens: u64, seqs: u64) -> Result<bool, String> {
        let (actions, policy_update) = self.plan_for_tokens(required_tokens, seqs)?;
        if actions.is_empty() {
            ensure_paged_backings_pinned_if_overflow(engine, Some(required_tokens.saturating_mul(seqs.max(1))), None)?;
            return Ok(false);
        }

        let mut res_err: Option<String> = None;
        let mut capacity_dirty = false;
        for act in &actions {
            match act {
                VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
                | VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                    if let Err(e) = engine.set_state_active_bytes(state_name, *target_bytes) {
                        res_err = Some(format!("elastic VMM resize `{state_name}` -> {target_bytes} B failed: {e}"));
                        break;
                    }
                    capacity_dirty = true;
                }
                VmmResizeAction::UpdateStateCapacityScalar { .. } => {
                    capacity_dirty = true;
                }
            }
        }

        if let Some(err) = res_err {
            // Resync ledger to actual live physical GPU mappings so subsequent steps never drift.
            let live = engine.memory().query_vmm_active_bytes();
            let kv = self.ledger.config().kv_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
            let gdn = self.ledger.config().gdn_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
            let ep =
                self.ledger.config().expert_cache_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
            self.ledger.resync_active_bytes(kv, gdn, ep);
            let _ = engine.sync_state_capacity_buffers();
            return Err(err);
        }

        if capacity_dirty {
            engine
                .sync_state_capacity_buffers()
                .map_err(|e| format!("elastic VMM sync_state_capacity_buffers failed: {e}"))?;
        }
        if let Some(pol) = policy_update {
            engine.set_offload_policy(pol.frac_q16, pol.promote_min_k);
            engine
                .sync_offload_policy_buffers()
                .map_err(|e| format!("elastic VMM sync_offload_policy_buffers failed: {e}"))?;
        }
        ensure_paged_backings_pinned_if_overflow(engine, Some(required_tokens.saturating_mul(seqs.max(1))), None)?;
        Ok(true)
    }
}
