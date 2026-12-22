//! Unified elastic `vram_vmm` ledger sliding physical chunks seamlessly between
//! `kv_vram` / `gdn_rec` and `expert_cache` between decode steps.
//!
//! Guarantees:
//! - Every mapped state size stays aligned to `chunk_bytes` (e.g. 2 MiB VMM granularity
//!   or manifest `chunk_mib`).
//! - `kv_mapped + gdn_mapped + expert_mapped <= effective_total_bytes`
//!   (`total_aligned_bytes - reserved_vram_bytes`) at EVERY intermediate step of an emitted
//!   resize plan (shrinks ALWAYS precede grows so GPU VRAM never oversubscribes).
//! - `expert_cache` never shrinks below `expert_cache_min_bytes` and immediately reclaims
//!   every MiB freed when a session demotes.

use crate::{ElasticBudget, PoolError};
use kaze_edge_manifest::{align_up, MachineConfig, Protocol, SpillPolicy};

/// Default CUDA VMM granularity (`2 MiB`).
pub const DEFAULT_VMM_GRANULARITY_BYTES: u64 = 2 * 1024 * 1024;

/// Dynamic GPU/CPU MoE offload policy linked to live `expert_cache` VMM residency.
///
/// Written between steps into the manifest `fill: "offload_policy"` scalar buffer so
/// captured CUDA Graphs adapt without recapture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffloadPolicy {
    /// Q0.16 fixed-point fraction (`0..=65536`, where `65536 == 1.0`) of missed experts
    /// promoted over PCIe rather than executed on the CPU worker.
    pub frac_q16: u32,
    /// Minimum missed-expert count required to promote over PCIe (`0`, `1`, or `2`),
    /// avoiding high-residency hybrid crossover and small-`m` CPU starvation.
    pub promote_min_k: u32,
}

#[inline]
fn align_down(value: u64, align: u64) -> u64 {
    if align == 0 || !align.is_power_of_two() {
        return value;
    }
    value & !(align - 1)
}

#[inline]
fn overlap_share_q16(pcie_gbps: f64, cpu_gbps: f64) -> Option<u32> {
    if !pcie_gbps.is_finite() || !cpu_gbps.is_finite() || pcie_gbps <= 0.0 || cpu_gbps <= 0.0 {
        return None;
    }
    let ratio = (pcie_gbps / (pcie_gbps + cpu_gbps)).clamp(0.0, 1.0);
    Some((ratio * 65_536.0).round() as u32)
}

/// Configuration for [`ElasticVmmLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmmLedgerConfig {
    /// Total elastic `vram_vmm` pool capacity in bytes (e.g. 16-20 GiB on a 24 GB GPU).
    pub total_vmm_bytes: u64,
    /// Physical map/unmap granularity in bytes (power of two, typically 2 MiB or 64 MiB).
    pub chunk_bytes: u64,
    /// Minimum guaranteed VRAM bytes reserved for `expert_cache`.
    pub expert_cache_min_bytes: u64,
    /// Optional upper bound for `expert_cache` (derived from `StateSpec::BytePool::max_bytes`).
    pub expert_cache_max_bytes: Option<u64>,
    /// Minimum non-shrinkable VRAM bytes kept mapped for `kv_state` (default `0`).
    ///
    /// Set to the initialized physical `active_bytes` when the manifest does not declare a
    /// `fill: "state_capacity"` scalar for `kv_state`, ensuring fixed-layout device kernels
    /// never fault on unmapped tail pages.
    pub kv_min_bytes: u64,
    /// Optional initial physically mapped VRAM bytes for `kv_state` at startup (`None` uses
    /// `kv_min_bytes`).
    ///
    /// Set to live GPU `region.active_bytes` when `kv_state` is elastic (`fill: "state_capacity"`)
    /// so [`ElasticVmmLedger`] starts synchronized with physical GPU Pass A allocations and always
    /// emits `ShrinkState` before any `GrowState`.
    pub kv_initial_bytes: Option<u64>,
    /// Optional upper bound for `kv_state` physical VRAM bytes (e.g. `reserved_bytes`).
    pub kv_max_bytes: Option<u64>,
    /// Whether `kv_state` declares a host DRAM `backing_arena`.
    ///
    /// - `false` (VRAM-only): exceeding `kv_max_bytes` fails closed with [`PoolError::OutOfCapacity`].
    /// - `true` (hybrid DRAM-backed): `kv_max_bytes` acts as the VRAM resident window ceiling while
    ///   logical demand overflows into host DRAM backing.
    pub kv_has_dram_backing: bool,
    /// Physical host DRAM backing capacity in bytes allocated for `kv_state` overflow pages
    /// (`0` when no `backing_arena` is configured).
    ///
    /// Physical page IDs `0..vram_pages` reside in GPU VRAM while
    /// `vram_pages..vram_pages + backing_pages` reside in host DRAM backing at offset
    /// `(pid - vram_pages) * page_bytes`.
    pub kv_backing_bytes: u64,
    /// Minimum non-shrinkable VRAM bytes kept mapped for `gdn_state` (default `0`).
    ///
    /// Set to the initialized physical `active_bytes` when the manifest does not declare a
    /// `fill: "state_capacity"` scalar for `gdn_state`.
    pub gdn_min_bytes: u64,
    /// Optional initial physically mapped VRAM bytes for `gdn_state` at startup (`None` uses
    /// `gdn_min_bytes`).
    ///
    /// Set to live GPU `region.active_bytes` when `gdn_state` is elastic (`fill: "state_capacity"`)
    /// so [`ElasticVmmLedger`] starts synchronized with physical GPU Pass A allocations.
    pub gdn_initial_bytes: Option<u64>,
    /// Optional upper bound for `gdn_state` physical VRAM bytes (e.g. `reserved_bytes`).
    pub gdn_max_bytes: Option<u64>,
    /// Whether `gdn_state` declares a host DRAM `backing_arena`.
    ///
    /// - `false` (VRAM-only): exceeding `gdn_max_bytes` fails closed with [`PoolError::OutOfCapacity`].
    /// - `true` (hybrid DRAM-backed): `gdn_max_bytes` acts as the VRAM resident window ceiling.
    pub gdn_has_dram_backing: bool,
    /// Manifest state name for elastic `vram_vmm` paged KV cache (`None` when absent or `vram_static`).
    pub kv_state_name: Option<String>,
    /// Manifest state name for elastic `vram_vmm` recurrent GDN/SSM state (`None` when absent or `vram_static`).
    pub gdn_state_name: Option<String>,
    /// Manifest state name for elastic `vram_vmm` MoE expert cache byte pool (`None` when absent or `vram_static`).
    pub expert_cache_state_name: Option<String>,
    /// Secondary elastic `vram_vmm` states beyond the primary `(kv, gdn, expert_cache)` trio.
    pub secondary_vmm_state_names: Vec<String>,
    /// Combined non-shrinkable physical VRAM bytes occupied by `secondary_vmm_state_names`.
    pub secondary_vmm_fixed_bytes: u64,
    /// Whether shrinking `expert_cache` unmaps high-address tail chunks first so hot
    /// low-address experts survive intact (default `true`).
    pub shrink_tail_first: bool,
    /// When `true` and `kv_has_dram_backing && kv_backing_bytes > 0`, `kv_vram` grows ONLY into
    /// slack VRAM above `expert_cache` (up to `expert_cache_max_bytes` / live residency) and
    /// spills excess KV pages into host DRAM `kv_backing_bytes` before shrinking `expert_cache`.
    /// Falls back to borrowing minimal chunks from `expert_cache` only if `required_kv_bytes`
    /// exceeds `slack_kv_vram + kv_backing_bytes` (default `false`).
    pub preserve_expert_cache_before_kv_grow: bool,
    /// Spill policy reported in [`ElasticBudget`].
    pub spill_policy: SpillPolicy,
    /// Optional calibrated PCIe-vs-CPU overlap share in Q0.16 (`round(65536 * p_ov / (p_ov + c_ov))`),
    /// populated from `MachineConfig::bandwidth` to prevent dynamic offload scaling from overriding
    /// fast-CPU hosts.
    pub calibrated_overlap_frac_q16: Option<u32>,
}

impl Default for VmmLedgerConfig {
    fn default() -> Self {
        Self {
            total_vmm_bytes: DEFAULT_VMM_GRANULARITY_BYTES,
            chunk_bytes: DEFAULT_VMM_GRANULARITY_BYTES,
            expert_cache_min_bytes: 0,
            expert_cache_max_bytes: None,
            kv_min_bytes: 0,
            kv_initial_bytes: None,
            kv_max_bytes: None,
            kv_has_dram_backing: false,
            kv_backing_bytes: 0,
            gdn_min_bytes: 0,
            gdn_initial_bytes: None,
            gdn_max_bytes: None,
            gdn_has_dram_backing: false,
            kv_state_name: None,
            gdn_state_name: None,
            expert_cache_state_name: None,
            secondary_vmm_state_names: Vec::new(),
            secondary_vmm_fixed_bytes: 0,
            shrink_tail_first: true,
            preserve_expert_cache_before_kv_grow: false,
            spill_policy: SpillPolicy::SpillCost,
            calibrated_overlap_frac_q16: None,
        }
    }
}

impl VmmLedgerConfig {
    /// Builds a validated config purely from a projected [`Protocol`], measured
    /// `total_vmm_bytes`, and hardware VMM granularity (`vmm_granularity_bytes`, typically
    /// 2 MiB on CUDA GPUs).
    pub fn from_protocol(proto: &Protocol, total_vmm_bytes: u64, vmm_granularity_bytes: u64) -> Self {
        Self::from_protocol_with_machine(proto, None, total_vmm_bytes, vmm_granularity_bytes)
    }

    /// Builds a validated config purely from a projected [`Protocol`] and optional
    /// `machine.toml` bandwidth profile, plus measured `total_vmm_bytes` and hardware VMM
    /// granularity (`vmm_granularity_bytes`).
    ///
    /// - Strictly filters managed VMM pools to `ArenaTier::VramVmm` states
    ///   ([`StateInfo::is_elastic`]) so `vram_static` states are NEVER resized or accounted as
    ///   elastic VMM pools.
    /// - Accounts for any secondary `vram_vmm` states in `secondary_vmm_state_names` and
    ///   `secondary_vmm_fixed_bytes`.
    /// - Reads `min_bytes_resolved`, `initial_bytes_resolved`, `max_reserved_bytes_resolved`,
    ///   `shrink_tail_first`, `backing_arena`, and `spill_policy` directly from `proto.state_infos`
    ///   for `PagedTokens`, `PerSeq`, `BytePool`, and secondary elastic states (zero heuristics).
    /// - Sets `chunk_bytes = align_up(manifest_chunk.max(gran), gran)` across all elastic
    ///   `vram_vmm` states so ledger shrink/grow steps match GPU `VramVmmPool::chunk_bytes()`.
    pub fn from_protocol_with_machine(
        proto: &Protocol,
        machine: Option<&MachineConfig>,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
    ) -> Self {
        let gran = vmm_granularity_bytes.max(4096);
        let mut chunk_bytes = gran;

        let kv_info = proto
            .kv_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| proto.paged_states.iter().find_map(|n| proto.state_info(n).filter(|s| s.is_elastic())));
        let gdn_info = proto
            .per_seq_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| proto.per_seq_states.iter().find_map(|n| proto.state_info(n).filter(|s| s.is_elastic())));
        let ep_info = proto
            .byte_pool_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| proto.byte_pool_states.iter().find_map(|n| proto.state_info(n).filter(|s| s.is_elastic())));

        for info in proto.state_infos.values().filter(|s| s.is_elastic()) {
            if let Some(manifest_chunk) = info.vmm_chunk_bytes() {
                let aligned = align_up(manifest_chunk.max(gran), gran).unwrap_or_else(|| manifest_chunk.max(gran));
                chunk_bytes = chunk_bytes.max(aligned);
            }
        }

        let mut secondary_vmm_state_names = Vec::new();
        let mut secondary_vmm_fixed_bytes = 0u64;
        for info in proto.state_infos.values().filter(|s| s.is_elastic()) {
            let is_primary = kv_info.is_some_and(|k| k.name == info.name)
                || gdn_info.is_some_and(|g| g.name == info.name)
                || ep_info.is_some_and(|e| e.name == info.name);
            if is_primary {
                continue;
            }
            secondary_vmm_state_names.push(info.name.clone());
            secondary_vmm_fixed_bytes = secondary_vmm_fixed_bytes.saturating_add(info.initial_bytes_resolved);
        }

        let kv_min_bytes = kv_info.map_or(0, |s| s.min_bytes_resolved);
        let kv_initial_bytes = kv_info.map(|s| s.initial_bytes_resolved);
        let kv_max_bytes = kv_info.and_then(|s| s.max_reserved_bytes_resolved);
        let gdn_min_bytes = gdn_info.map_or(0, |s| s.min_bytes_resolved);
        let gdn_initial_bytes = gdn_info.map(|s| s.initial_bytes_resolved);
        let gdn_max_bytes = gdn_info.and_then(|s| s.max_reserved_bytes_resolved);
        let expert_min = ep_info.map_or(0, |e| e.min_bytes_resolved);
        let expert_max = match ep_info {
            Some(e) => e.max_reserved_bytes_resolved,
            None => Some(0),
        };
        let shrink_tail_first = ep_info.is_none_or(|e| e.shrink_tail_first);
        let spill_policy = kv_info
            .and_then(|s| s.spill_policy)
            .or_else(|| proto.kv_state_info().and_then(|s| s.spill_policy))
            .or_else(|| gdn_info.and_then(|s| s.spill_policy))
            .or_else(|| proto.per_seq_state_info().and_then(|s| s.spill_policy))
            .unwrap_or(SpillPolicy::SpillCost);

        let calibrated_overlap_frac_q16 = machine
            .and_then(|m| overlap_share_q16(m.bandwidth.pcie_h2d_overlap_gbps, m.bandwidth.cpu_moe_overlap_gbps));

        let kv_backing_bytes = kv_info.filter(|s| s.backing_arena.is_some()).map_or(0, |s| {
            s.backing_pages_resolved
                .and_then(|bp| s.page_bytes().and_then(|pb| bp.checked_mul(pb)))
                .unwrap_or(s.initial_bytes_resolved)
        });

        Self {
            total_vmm_bytes,
            chunk_bytes,
            expert_cache_min_bytes: expert_min,
            expert_cache_max_bytes: expert_max,
            kv_min_bytes,
            kv_initial_bytes,
            kv_max_bytes,
            kv_has_dram_backing: kv_info.is_some_and(|s| s.backing_arena.is_some()),
            kv_backing_bytes,
            gdn_min_bytes,
            gdn_initial_bytes,
            gdn_max_bytes,
            gdn_has_dram_backing: gdn_info.is_some_and(|s| s.backing_arena.is_some()),
            kv_state_name: kv_info.map(|s| s.name.clone()),
            gdn_state_name: gdn_info.map(|s| s.name.clone()),
            expert_cache_state_name: ep_info.map(|s| s.name.clone()),
            secondary_vmm_state_names,
            secondary_vmm_fixed_bytes,
            shrink_tail_first,
            preserve_expert_cache_before_kv_grow: false,
            spill_policy,
            calibrated_overlap_frac_q16,
        }
    }

    /// Configures calibrated PCIe-vs-CPU overlap bandwidths (GB/s) for dynamic
    /// [`ElasticVmmLedger::recommended_offload_policy`] scaling.
    pub fn with_overlap_bandwidths(mut self, pcie_overlap_gbps: f64, cpu_overlap_gbps: f64) -> Self {
        self.calibrated_overlap_frac_q16 = overlap_share_q16(pcie_overlap_gbps, cpu_overlap_gbps);
        self
    }
}

/// Deterministic between-step CUDA VMM resize command emitted by [`ElasticVmmLedger`].
///
/// The execution runtime applies these actions in exact order before the next CUDA Graph
/// launch (`MemoryManager::set_state_active_bytes` + updating `fill: "state_capacity"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmmResizeAction {
    /// Unmaps physical VMM chunks from `state_name` down to `target_bytes`.
    ShrinkState { state_name: String, from_bytes: u64, target_bytes: u64, shrink_tail_first: bool },
    /// Maps physical VMM chunks into `state_name` up to `target_bytes`.
    GrowState { state_name: String, from_bytes: u64, target_bytes: u64 },
    /// Updates the GPU/CPU `fill: "state_capacity"` scalar for `state_name` so captured
    /// CUDA Graphs see the exact live `active_bytes` with invariant `base_dev_ptr`.
    UpdateStateCapacityScalar { state_name: String, active_bytes: u64 },
}

/// Request to temporarily map physical VRAM for one transient `vram_vmm` state
/// (e.g. `encode_vision` scratch or transient KV).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransientStateRequest {
    pub state_name: String,
    pub current_bytes: u64,
    pub target_bytes: u64,
    pub reclaim_bytes: u64,
}

/// Ordered shrink-before-grow VMM resize plans for borrowing and reclaiming transient VMM states.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransientBorrowPlan {
    /// Executed before launching the transient program (`ShrinkState(expert_cache)` ->
    /// `GrowState(transient)` -> `UpdateStateCapacityScalar`).
    pub borrow_actions: Vec<VmmResizeAction>,
    /// Executed after the transient program completes or unwinds (`ShrinkState(transient)` ->
    /// `GrowState(expert_cache)` -> `UpdateStateCapacityScalar`).
    pub reclaim_actions: Vec<VmmResizeAction>,
    /// Net VRAM bytes borrowed from inside the ledger's `effective_total_bytes()` (excluding any
    /// `external_free_bytes` outside the ledger) that remain pinned until `apply_transient_reclaim`.
    pub borrowed_bytes: u64,
}

/// Pure-CPU deterministic ledger for elastic `vram_vmm` budget partitioning.
#[derive(Debug, Clone)]
pub struct ElasticVmmLedger {
    cfg: VmmLedgerConfig,
    total_aligned_bytes: u64,
    reserved_vram_bytes: u64,
    borrowed_transient_bytes: u64,
    expert_min_aligned_bytes: u64,
    kv_mapped_bytes: u64,
    gdn_mapped_bytes: u64,
    expert_mapped_bytes: u64,
    kv_used_bytes: u64,
    gdn_used_bytes: u64,
}

impl ElasticVmmLedger {
    /// Creates a new elastic VMM ledger with initial `kv_used_bytes = 0`, `gdn_used_bytes = 0`,
    /// `reserved_vram_bytes = 0`, `kv_mapped_bytes` initialized from `kv_initial_bytes` (defaulting
    /// to `kv_min_bytes`, clamped to `[kv_min_bytes, kv_max_bytes]`), `gdn_mapped_bytes` initialized
    /// from `gdn_initial_bytes` (defaulting to `gdn_min_bytes`, clamped to `[gdn_min_bytes, gdn_max_bytes]`),
    /// and remaining physical VRAM assigned to `expert_cache` (floored via `align_down` to
    /// `expert_cache_max_bytes`).
    pub fn new(cfg: VmmLedgerConfig) -> Result<Self, PoolError> {
        if cfg.chunk_bytes == 0 || !cfg.chunk_bytes.is_power_of_two() {
            return Err(PoolError::InvalidConfig(format!(
                "vmm chunk_bytes ({}) must be a non-zero power of two",
                cfg.chunk_bytes
            )));
        }
        let kv_enabled = cfg.kv_state_name.is_some();
        let gdn_enabled = cfg.gdn_state_name.is_some();
        let expert_enabled = cfg.expert_cache_state_name.is_some();

        if kv_enabled {
            if let Some(max) = cfg.kv_max_bytes {
                if cfg.kv_min_bytes > max {
                    return Err(PoolError::InvalidConfig(format!(
                        "kv_min_bytes ({}) exceeds kv_max_bytes ({max})",
                        cfg.kv_min_bytes
                    )));
                }
            }
        }
        if gdn_enabled {
            if let Some(max) = cfg.gdn_max_bytes {
                if cfg.gdn_min_bytes > max {
                    return Err(PoolError::InvalidConfig(format!(
                        "gdn_min_bytes ({}) exceeds gdn_max_bytes ({max})",
                        cfg.gdn_min_bytes
                    )));
                }
            }
        }
        if expert_enabled {
            if let Some(max) = cfg.expert_cache_max_bytes {
                if cfg.expert_cache_min_bytes > max {
                    return Err(PoolError::InvalidConfig(format!(
                        "expert_cache_min_bytes ({}) exceeds expert_cache_max_bytes ({max})",
                        cfg.expert_cache_min_bytes
                    )));
                }
            }
        }

        let kv_min = if kv_enabled { cfg.kv_min_bytes } else { 0 };
        let gdn_min = if gdn_enabled { cfg.gdn_min_bytes } else { 0 };
        let secondary_fixed = cfg.secondary_vmm_fixed_bytes;
        let floor_state_bytes = kv_min
            .checked_add(gdn_min)
            .and_then(|s| s.checked_add(secondary_fixed))
            .ok_or_else(|| PoolError::InvalidConfig("kv_min_bytes + gdn_min_bytes + secondary overflow".into()))?;
        if floor_state_bytes > cfg.total_vmm_bytes {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: floor_state_bytes,
                available_bytes: cfg.total_vmm_bytes,
            });
        }
        let elastic_above_floor = align_down(cfg.total_vmm_bytes - floor_state_bytes, cfg.chunk_bytes);
        let total_aligned = floor_state_bytes + elastic_above_floor;
        if total_aligned == 0 {
            return Err(PoolError::InvalidConfig(format!(
                "total_vmm_bytes ({}) is smaller than chunk_bytes ({})",
                cfg.total_vmm_bytes, cfg.chunk_bytes
            )));
        }

        let effective_expert_max = if expert_enabled { cfg.expert_cache_max_bytes } else { Some(0) };
        let expert_min_aligned = if expert_enabled {
            let raw = align_up(cfg.expert_cache_min_bytes, cfg.chunk_bytes)
                .ok_or_else(|| PoolError::InvalidConfig("expert_cache_min_bytes overflow".into()))?;
            match effective_expert_max {
                Some(cap) => raw.min(align_down(cap, cfg.chunk_bytes)),
                None => raw,
            }
        } else {
            0
        };
        let min_required_total = floor_state_bytes
            .checked_add(expert_min_aligned)
            .ok_or_else(|| PoolError::InvalidConfig("minimum VMM footprint overflow".into()))?;
        if min_required_total > total_aligned {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: min_required_total,
                available_bytes: total_aligned,
            });
        }

        let kv_mapped_bytes = if kv_enabled {
            let raw = cfg.kv_initial_bytes.unwrap_or(kv_min).max(kv_min);
            match cfg.kv_max_bytes {
                Some(max) => raw.min(max),
                None => raw,
            }
        } else {
            0
        };
        let gdn_mapped_bytes = if gdn_enabled {
            let raw = cfg.gdn_initial_bytes.unwrap_or(gdn_min).max(gdn_min);
            match cfg.gdn_max_bytes {
                Some(max) => raw.min(max),
                None => raw,
            }
        } else {
            0
        };
        let init_state_bytes = kv_mapped_bytes
            .checked_add(gdn_mapped_bytes)
            .and_then(|s| s.checked_add(secondary_fixed))
            .ok_or_else(|| PoolError::InvalidConfig("kv_initial_bytes + gdn_initial_bytes overflow".into()))?;
        let init_total_with_expert_min = init_state_bytes
            .checked_add(expert_min_aligned)
            .ok_or_else(|| PoolError::InvalidConfig("initial VMM footprint overflow".into()))?;
        if init_total_with_expert_min > total_aligned {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: init_total_with_expert_min,
                available_bytes: total_aligned,
            });
        }

        // Derive initial `expert_cache` strictly from `total_aligned` (not unaligned
        // `total_vmm_bytes`) so `kv + gdn + secondary + expert <= total_aligned` holds at startup
        // and `expert_mapped_bytes >= expert_min_aligned` is strictly preserved.
        let remaining_for_experts = total_aligned - init_state_bytes;
        let initial_expert = Self::cap_expert_bytes(remaining_for_experts, cfg.chunk_bytes, effective_expert_max);

        Ok(Self {
            cfg,
            total_aligned_bytes: total_aligned,
            reserved_vram_bytes: 0,
            borrowed_transient_bytes: 0,
            expert_min_aligned_bytes: expert_min_aligned,
            kv_mapped_bytes,
            gdn_mapped_bytes,
            expert_mapped_bytes: initial_expert,
            kv_used_bytes: 0,
            gdn_used_bytes: 0,
        })
    }

    fn cap_expert_bytes(avail: u64, chunk: u64, max_cap: Option<u64>) -> u64 {
        let aligned_avail = align_down(avail, chunk);
        match max_cap {
            Some(cap) => {
                let cap_aligned = align_down(cap, chunk);
                aligned_avail.min(cap_aligned)
            }
            None => aligned_avail,
        }
    }

    fn plan_target_bytes(
        required: u64,
        min_bytes: u64,
        max_bytes: Option<u64>,
        chunk: u64,
        has_dram_backing: bool,
    ) -> Result<u64, PoolError> {
        if !has_dram_backing {
            if let Some(max) = max_bytes {
                if required > max {
                    return Err(PoolError::OutOfCapacity { requested_bytes: required, available_bytes: max });
                }
            }
        }
        let raw = if required <= min_bytes {
            min_bytes
        } else {
            // Globally align grow targets to `chunk` so CUDA VMM chunk boundaries are always honored.
            let aligned =
                align_up(required, chunk).ok_or_else(|| PoolError::InvalidConfig("vmm state align overflow".into()))?;
            aligned.max(min_bytes)
        };
        Ok(match max_bytes {
            Some(max) => raw.min(max).max(min_bytes),
            None => raw,
        })
    }

    /// Minimum non-shrinkable VRAM bytes combined across declared `kv_state`, `gdn_state`,
    /// and any fixed secondary `vram_vmm` states.
    pub fn min_state_bytes(&self) -> u64 {
        let kv_min = if self.cfg.kv_state_name.is_some() { self.cfg.kv_min_bytes } else { 0 };
        let gdn_min = if self.cfg.gdn_state_name.is_some() { self.cfg.gdn_min_bytes } else { 0 };
        kv_min.saturating_add(gdn_min).saturating_add(self.cfg.secondary_vmm_fixed_bytes)
    }

    /// Fixed non-shrinkable VRAM bytes accounted for secondary `vram_vmm` states.
    pub fn secondary_vmm_fixed_bytes(&self) -> u64 {
        self.cfg.secondary_vmm_fixed_bytes
    }

    /// Plans target mapped `(kv_bytes, gdn_bytes)` for `(required_kv_bytes, required_gdn_bytes)`
    /// while respecting non-shrinkable floors, fail-closed VRAM-only ceilings (or explicit hybrid
    /// DRAM-backing window caps), declared state presence, and `chunk_bytes`.
    pub fn plan_kv_gdn_targets(
        &self,
        required_kv_bytes: u64,
        required_gdn_bytes: u64,
    ) -> Result<(u64, u64), PoolError> {
        let chunk = self.cfg.chunk_bytes;
        let want_kv = if self.cfg.kv_state_name.is_some() {
            Self::plan_target_bytes(
                required_kv_bytes,
                self.cfg.kv_min_bytes,
                self.cfg.kv_max_bytes,
                chunk,
                self.cfg.kv_has_dram_backing,
            )?
        } else {
            0
        };
        let want_gdn = if self.cfg.gdn_state_name.is_some() {
            Self::plan_target_bytes(
                required_gdn_bytes,
                self.cfg.gdn_min_bytes,
                self.cfg.gdn_max_bytes,
                chunk,
                self.cfg.gdn_has_dram_backing,
            )?
        } else {
            0
        };
        Ok((want_kv, want_gdn))
    }

    fn clamp_to_state_budget(&self, want_kv: u64, want_gdn: u64, max_state: u64) -> u64 {
        if !self.cfg.kv_has_dram_backing || self.cfg.kv_state_name.is_none() {
            return want_kv;
        }
        if want_kv.saturating_add(want_gdn) <= max_state {
            return want_kv;
        }
        let avail_for_kv = max_state.saturating_sub(want_gdn);
        if avail_for_kv < self.cfg.kv_min_bytes {
            return want_kv;
        }
        align_down(avail_for_kv, self.cfg.chunk_bytes).max(self.cfg.kv_min_bytes).min(want_kv)
    }

    /// Clamps `want_kv` down to fit within `max_state - want_gdn` (aligned down to `chunk_bytes`
    /// above `kv_min_bytes`) ONLY when `kv_has_dram_backing == true` and
    /// `kv_min_bytes + want_gdn <= max_state`.
    ///
    /// When `preserve_expert_cache_before_kv_grow == true` and `kv_backing_bytes > 0`, applies a
    /// 3-tier waterfall on KV growth:
    /// 1. Grow `kv_vram` into free slack VRAM above `expert_cache` (preserving 100% of
    ///    `expert_cache` residency up to `expert_cache_max_bytes` / live mapped bytes).
    /// 2. Spill excess KV pages into host DRAM `kv_backing_bytes` while keeping `expert_cache`
    ///    untouched.
    /// 3. Borrow only the minimal extra chunks from `expert_cache` if `required_kv_bytes` exceeds
    ///    `grow_cap + kv_backing_bytes`, never rejecting a feasible request.
    ///
    /// Never shrinks `kv_vram` below `self.kv_mapped_bytes.min(hard_cap)` when holding/growing so
    /// live DRAM-backed overflow page offsets remain invariant.
    pub(crate) fn clamp_hybrid_kv_target_for(
        &self,
        want_kv: u64,
        want_gdn: u64,
        max_state: u64,
        required_kv_bytes: u64,
    ) -> u64 {
        let hard_cap = self.clamp_to_state_budget(want_kv, want_gdn, max_state);
        if !self.cfg.preserve_expert_cache_before_kv_grow
            || !self.cfg.kv_has_dram_backing
            || self.cfg.kv_backing_bytes == 0
            || self.cfg.kv_state_name.is_none()
            || self.cfg.expert_cache_state_name.is_none()
        {
            return hard_cap;
        }
        let chunk = self.cfg.chunk_bytes;
        let effective_total =
            max_state.saturating_add(self.expert_min_aligned_bytes).saturating_add(self.cfg.secondary_vmm_fixed_bytes);
        let max_possible_expert = effective_total
            .saturating_sub(self.cfg.secondary_vmm_fixed_bytes)
            .saturating_sub(want_gdn)
            .saturating_sub(self.cfg.kv_min_bytes);
        let desired_expert = match self.cfg.expert_cache_max_bytes {
            Some(cap) => align_down(cap, chunk).min(max_possible_expert),
            None => self.expert_mapped_bytes.min(max_possible_expert),
        };
        let protected_expert = desired_expert.max(self.expert_min_aligned_bytes);
        let slack_max_state =
            effective_total.saturating_sub(protected_expert).saturating_sub(self.cfg.secondary_vmm_fixed_bytes);
        let slack_kv_cap = self.clamp_to_state_budget(hard_cap, want_gdn, slack_max_state);
        let grow_cap = slack_kv_cap.max(self.kv_mapped_bytes.min(hard_cap));
        if hard_cap <= grow_cap {
            return hard_cap;
        }
        // Tier 2: fits in `grow_cap + kv_backing_bytes` -> spill cold KV to DRAM, keep experts intact!
        if required_kv_bytes <= grow_cap.saturating_add(self.cfg.kv_backing_bytes) {
            return grow_cap;
        }
        // Tier 3: emergency fallback when `required_kv_bytes` exceeds `grow_cap + kv_backing_bytes`.
        let min_vram_needed = required_kv_bytes.saturating_sub(self.cfg.kv_backing_bytes);
        let aligned_needed = if min_vram_needed <= self.cfg.kv_min_bytes {
            self.cfg.kv_min_bytes
        } else {
            align_up(min_vram_needed, chunk).unwrap_or(hard_cap).max(self.cfg.kv_min_bytes)
        };
        aligned_needed.max(grow_cap).min(hard_cap)
    }

    /// Combined planned mapped bytes (`want_kv + want_gdn`) for capacity/reclamation checks.
    pub fn planned_state_bytes(&self, required_kv_bytes: u64, required_gdn_bytes: u64) -> u64 {
        match self.plan_kv_gdn_targets(required_kv_bytes, required_gdn_bytes) {
            Ok((k, g)) => {
                let eff_k = self.clamp_hybrid_kv_target_for(k, g, self.max_kv_plus_gdn_bytes(), required_kv_bytes);
                eff_k.saturating_add(g)
            }
            Err(_) => u64::MAX,
        }
    }

    pub fn config(&self) -> &VmmLedgerConfig {
        &self.cfg
    }

    pub fn total_aligned_bytes(&self) -> u64 {
        self.total_aligned_bytes
    }

    /// Chunk-aligned VRAM bytes currently reserved for external workloads (e.g. via `/v1/vram`).
    pub fn reserved_vram_bytes(&self) -> u64 {
        self.reserved_vram_bytes
    }

    /// Active VRAM bytes currently borrowed by transient `vram_vmm` states (e.g. `encode_vision`)
    /// from inside `effective_total_bytes()` until `apply_transient_reclaim` runs.
    pub fn borrowed_transient_bytes(&self) -> u64 {
        self.borrowed_transient_bytes
    }

    /// Effective elastic VRAM ceiling (`total_aligned_bytes - reserved_vram_bytes`) available
    /// across `kv_vram + gdn_rec + secondary_vmm + expert_cache` (+ active transient borrows).
    pub fn effective_total_bytes(&self) -> u64 {
        self.total_aligned_bytes.saturating_sub(self.reserved_vram_bytes)
    }

    /// Effective VRAM budget available to persistent elastic pools (`kv + gdn + secondary + expert`)
    /// after excluding any currently borrowed transient VMM state bytes.
    #[inline]
    fn persistent_effective_total_bytes(&self) -> u64 {
        self.effective_total_bytes().saturating_sub(self.borrowed_transient_bytes)
    }

    /// Chunk-aligned minimum VRAM bytes guaranteed to `expert_cache`.
    pub fn expert_min_aligned_bytes(&self) -> u64 {
        self.expert_min_aligned_bytes
    }

    pub fn kv_mapped_bytes(&self) -> u64 {
        self.kv_mapped_bytes
    }

    pub fn gdn_mapped_bytes(&self) -> u64 {
        self.gdn_mapped_bytes
    }

    /// Live VRAM bytes mapped to `expert_cache`.
    pub fn expert_mapped_bytes(&self) -> u64 {
        self.expert_mapped_bytes
    }

    pub fn kv_used_bytes(&self) -> u64 {
        self.kv_used_bytes
    }

    pub fn gdn_used_bytes(&self) -> u64 {
        self.gdn_used_bytes
    }

    /// Resynchronizes the ledger's physically mapped byte counts directly to live GPU VMM
    /// state (e.g. queried from `MemoryManager` after any partial mid-plan `GrowState` failure).
    ///
    /// Disabled (`None`) states are clamped to `0`.
    pub fn resync_active_bytes(&mut self, kv_active: u64, gdn_active: u64, expert_active: u64) {
        self.kv_mapped_bytes = if self.cfg.kv_state_name.is_some() { kv_active } else { 0 };
        self.gdn_mapped_bytes = if self.cfg.gdn_state_name.is_some() { gdn_active } else { 0 };
        self.expert_mapped_bytes = if self.cfg.expert_cache_state_name.is_some() { expert_active } else { 0 };
    }

    /// Resynchronizes the ledger's external `reserved_vram_bytes` (e.g., rolling back to the
    /// pre-call reservation when a mid-plan `/v1/vram` `ShrinkState` fails).
    pub fn resync_reserved_vram_bytes(&mut self, reserved_bytes: u64) {
        let chunk = self.cfg.chunk_bytes;
        let aligned =
            if reserved_bytes == 0 { 0 } else { align_up(reserved_bytes, chunk).unwrap_or(self.total_aligned_bytes) };
        self.reserved_vram_bytes = aligned.min(self.total_aligned_bytes);
    }

    /// Emits `UpdateStateCapacityScalar` actions matching the ledger's current mapped bytes for
    /// all enabled elastic VMM states (useful immediately after [`Self::resync_active_bytes`] to
    /// guarantee GPU `state_capacity` scalars match live physical mappings).
    pub fn state_capacity_actions(&self) -> Vec<VmmResizeAction> {
        let mut actions = Vec::new();
        if let Some(ref name) = self.cfg.kv_state_name {
            actions.push(VmmResizeAction::UpdateStateCapacityScalar {
                state_name: name.clone(),
                active_bytes: self.kv_mapped_bytes,
            });
        }
        if let Some(ref name) = self.cfg.gdn_state_name {
            actions.push(VmmResizeAction::UpdateStateCapacityScalar {
                state_name: name.clone(),
                active_bytes: self.gdn_mapped_bytes,
            });
        }
        if let Some(ref name) = self.cfg.expert_cache_state_name {
            actions.push(VmmResizeAction::UpdateStateCapacityScalar {
                state_name: name.clone(),
                active_bytes: self.expert_mapped_bytes,
            });
        }
        actions
    }

    /// Maximum combined chunk-aligned bytes available for `kv_vram + gdn_rec` without
    /// violating `reserved_vram_bytes`, `borrowed_transient_bytes`, `secondary_vmm_fixed_bytes`,
    /// or `expert_cache_min_bytes`.
    pub fn max_kv_plus_gdn_bytes(&self) -> u64 {
        self.persistent_effective_total_bytes()
            .saturating_sub(self.expert_min_aligned_bytes)
            .saturating_sub(self.cfg.secondary_vmm_fixed_bytes)
    }

    /// Returns the number of chunk-aligned bytes still available for KV+GDN growth
    /// (by shrinking `expert_cache` down to `expert_cache_min_bytes` if needed).
    pub fn available_for_kv_growth(&self) -> u64 {
        let cur = self.kv_mapped_bytes.saturating_add(self.gdn_mapped_bytes);
        self.max_kv_plus_gdn_bytes().saturating_sub(cur)
    }

    /// Summary snapshot of the current elastic VRAM split.
    pub fn budget(&self) -> ElasticBudget {
        ElasticBudget {
            total_bytes: self.total_aligned_bytes,
            reserved_vram_bytes: self.reserved_vram_bytes,
            effective_total_bytes: self.effective_total_bytes(),
            kv_reserved_bytes: self
                .kv_mapped_bytes
                .saturating_add(self.gdn_mapped_bytes)
                .saturating_add(self.cfg.secondary_vmm_fixed_bytes),
            expert_cache_bytes: self.expert_mapped_bytes,
            spill_policy: self.cfg.spill_policy,
        }
    }

    /// Computes live `expert_cache` residency ratio in `[0.0, 1.0]` given the model's total
    /// routed expert weight size in bytes (`None` or `Some(0)` when unknown / unconfigured).
    ///
    /// Returns `None` when `total_routed_expert_bytes` is `None` or `Some(0)` (or when no
    /// elastic `expert_cache` state exists) so callers never confuse an omitted
    /// `StateSpec::BytePool::max_bytes` with full VRAM residency (`r == 1.0`). Dense models
    /// bypass MoE gating via [`crate::ConcurrencyGate::is_dense`] instead.
    pub fn expert_residency_ratio(&self, total_routed_expert_bytes: Option<u64>) -> Option<f64> {
        let total = total_routed_expert_bytes.filter(|&b| b > 0)?;
        self.cfg.expert_cache_state_name.as_ref()?;
        Some((self.expert_mapped_bytes as f64 / total as f64).clamp(0.0, 1.0))
    }

    /// Recommends a dynamic [`OffloadPolicy`] (`frac_q16`, `promote_min_k`) based on live
    /// `expert_cache` residency `r = expert_mapped_bytes / total_experts_bytes` and the
    /// ledger's calibrated PCIe-vs-CPU overlap ratio (when configured via `MachineConfig`):
    ///
    /// - Unknown residency (`None` / `Some(0)`) or `r < 0.55`: preserves calibrated
    ///   `base_frac_q16` unchanged with `promote_min_k = 0`.
    /// - `0.55 <= r < 0.95`: parameterizes scaling toward `r * 65536` by PCIe-vs-CPU overlap
    ///   share `ov = p_ov / (p_ov + c_ov)` (falling back to `base_frac_q16 / 65536` when
    ///   uncalibrated):
    ///   - Fast-CPU hosts (`ov <= 0.25`, i.e. CPU >= 3x faster than PCIe): preserves calibrated
    ///     `base_frac_q16` unchanged with `promote_min_k = 0`.
    ///   - Balanced / PCIe-fast hosts (`ov > 0.25`): blends `base_frac_q16` toward `r * 65536`
    ///     with weight `clamp((ov - 0.25) / 0.50, 0.0, 1.0)` and `promote_min_k = 1` (`2` for
    ///     `r >= 0.75`).
    /// - `r >= 0.95`: shifts fully to GPU promotion (`frac_q16 = 65536`, `promote_min_k = 2`).
    pub fn recommended_offload_policy(&self, base_frac_q16: u32, total_experts_bytes: Option<u64>) -> OffloadPolicy {
        self.recommended_offload_policy_inner(base_frac_q16, total_experts_bytes, self.cfg.calibrated_overlap_frac_q16)
    }

    /// Same as [`Self::recommended_offload_policy`], accepting explicit calibrated PCIe and CPU
    /// overlap bandwidths (GB/s) that override the ledger config when both are positive and finite.
    pub fn recommended_offload_policy_with_overlap(
        &self,
        base_frac_q16: u32,
        total_experts_bytes: Option<u64>,
        pcie_overlap_gbps: Option<f64>,
        cpu_overlap_gbps: Option<f64>,
    ) -> OffloadPolicy {
        let explicit = pcie_overlap_gbps
            .zip(cpu_overlap_gbps)
            .and_then(|(p, c)| overlap_share_q16(p, c))
            .or(self.cfg.calibrated_overlap_frac_q16);
        self.recommended_offload_policy_inner(base_frac_q16, total_experts_bytes, explicit)
    }

    fn recommended_offload_policy_inner(
        &self,
        base_frac_q16: u32,
        total_experts_bytes: Option<u64>,
        calibrated_overlap_q16: Option<u32>,
    ) -> OffloadPolicy {
        let base = base_frac_q16.min(65_536);
        let Some(r) = self.expert_residency_ratio(total_experts_bytes) else {
            return OffloadPolicy { frac_q16: base, promote_min_k: 0 };
        };
        if r < 0.55 {
            return OffloadPolicy { frac_q16: base, promote_min_k: 0 };
        }
        if r >= 0.95 {
            return OffloadPolicy { frac_q16: 65_536, promote_min_k: 2 };
        }
        let ov_share = match calibrated_overlap_q16 {
            Some(q16) => (q16.min(65_536) as f64) / 65_536.0,
            None => (base as f64) / 65_536.0,
        };
        if ov_share <= 0.25 {
            return OffloadPolicy { frac_q16: base, promote_min_k: 0 };
        }
        let weight = ((ov_share - 0.25) / 0.50).clamp(0.0, 1.0);
        let target_r_q16 = (r * 65_536.0) as u32;
        let frac_q16 = if target_r_q16 > base {
            let delta = ((target_r_q16 - base) as f64 * weight).round() as u32;
            base.saturating_add(delta).min(65_536)
        } else {
            base
        };
        let promote_min_k = if r >= 0.75 { 2 } else { 1 };
        OffloadPolicy { frac_q16, promote_min_k }
    }

    /// Updates external VRAM reservation (`reserve_bytes`, rounded up to `chunk_bytes`) and
    /// emits ordered shrink-before-grow [`VmmResizeAction`]s to keep
    /// `kv_mapped + gdn_mapped + secondary_vmm + expert_mapped <= total_aligned_bytes - reserved_aligned`.
    ///
    /// Fails closed with [`PoolError::OutOfCapacity`] (leaving ledger state unchanged) if
    /// `effective_total < expert_min_aligned_bytes + secondary_vmm_fixed_bytes + kv_mapped + gdn_mapped`.
    pub fn set_reserved_vram_bytes(&mut self, reserve_bytes: u64) -> Result<Vec<VmmResizeAction>, PoolError> {
        self.set_reserved_and_reconcile(reserve_bytes, self.kv_used_bytes, self.gdn_used_bytes)
    }

    /// Atomically updates `reserved_vram_bytes` and reconciles `(required_kv_bytes, required_gdn_bytes)`
    /// in a single shrink-before-grow pass so freed KV/GDN chunks are never wastefully grown into
    /// `expert_cache` only to be shrunk again by the reservation.
    pub(crate) fn set_reserved_and_reconcile(
        &mut self,
        reserve_bytes: u64,
        required_kv_bytes: u64,
        required_gdn_bytes: u64,
    ) -> Result<Vec<VmmResizeAction>, PoolError> {
        let chunk = self.cfg.chunk_bytes;
        let reserved_aligned = if reserve_bytes == 0 {
            0
        } else {
            align_up(reserve_bytes, chunk).ok_or(PoolError::OutOfCapacity {
                requested_bytes: reserve_bytes,
                available_bytes: self.total_aligned_bytes,
            })?
        };
        if reserved_aligned > self.total_aligned_bytes {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: reserved_aligned,
                available_bytes: self.total_aligned_bytes,
            });
        }

        let (raw_want_kv, want_gdn) = self.plan_kv_gdn_targets(required_kv_bytes, required_gdn_bytes)?;

        let new_effective = self.total_aligned_bytes - reserved_aligned;
        let new_persistent_effective = new_effective.saturating_sub(self.borrowed_transient_bytes);
        let new_max_state = new_persistent_effective
            .saturating_sub(self.expert_min_aligned_bytes)
            .saturating_sub(self.cfg.secondary_vmm_fixed_bytes);
        let want_kv = self.clamp_hybrid_kv_target_for(raw_want_kv, want_gdn, new_max_state, required_kv_bytes);
        let want_state_total = want_kv.saturating_add(want_gdn);
        let min_required = self
            .expert_min_aligned_bytes
            .saturating_add(self.cfg.secondary_vmm_fixed_bytes)
            .saturating_add(want_state_total);
        if new_persistent_effective < min_required {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: min_required.saturating_add(self.borrowed_transient_bytes),
                available_bytes: new_effective,
            });
        }

        self.reserved_vram_bytes = reserved_aligned;
        Ok(self.apply_reconcile(new_persistent_effective, want_kv, want_gdn, required_kv_bytes, required_gdn_bytes))
    }

    /// Reconciles physical VMM chunk mappings for `(required_kv_bytes, required_gdn_bytes)`
    /// and emits an ordered, VRAM-oversubscription-free list of [`VmmResizeAction`]s.
    ///
    /// - All `ShrinkState` actions are ALWAYS emitted before any `GrowState` action so
    ///   physical VRAM usage NEVER transiently exceeds `effective_total_bytes`.
    /// - Whenever KV or GDN shrinks (e.g., on `FinishReason::Stop` demotion), every freed
    ///   chunk above `kv_min_bytes` / `gdn_min_bytes` is **immediately** returned to
    ///   `expert_cache` via `GrowState` + `UpdateStateCapacityScalar` (up to
    ///   `effective_total_bytes - borrowed_transient_bytes`).
    pub fn reconcile(
        &mut self,
        required_kv_bytes: u64,
        required_gdn_bytes: u64,
    ) -> Result<Vec<VmmResizeAction>, PoolError> {
        let (raw_want_kv, want_gdn) = self.plan_kv_gdn_targets(required_kv_bytes, required_gdn_bytes)?;

        let max_state = self.max_kv_plus_gdn_bytes();
        let want_kv = self.clamp_hybrid_kv_target_for(raw_want_kv, want_gdn, max_state, required_kv_bytes);
        let want_state_total = want_kv.saturating_add(want_gdn);
        if want_state_total > max_state {
            return Err(PoolError::OutOfCapacity { requested_bytes: want_state_total, available_bytes: max_state });
        }

        let persistent_effective = self.persistent_effective_total_bytes();
        Ok(self.apply_reconcile(persistent_effective, want_kv, want_gdn, required_kv_bytes, required_gdn_bytes))
    }

    fn apply_reconcile(
        &mut self,
        effective_total: u64,
        want_kv: u64,
        want_gdn: u64,
        required_kv_bytes: u64,
        required_gdn_bytes: u64,
    ) -> Vec<VmmResizeAction> {
        let chunk = self.cfg.chunk_bytes;
        let effective_expert_max =
            if self.cfg.expert_cache_state_name.is_some() { self.cfg.expert_cache_max_bytes } else { Some(0) };

        // Avoid redundant `kv_cache` unmap/remap churn below `kv_initial_bytes` when shrinking
        // yields zero additional VRAM to `expert_cache` (already capped at `expert_cache_max_bytes`,
        // or absent on dense models) and satisfies `effective_total` (including `/v1/vram`
        // reservations). Never grows `kv_cache` above `self.kv_mapped_bytes` and always shrinks
        // immediately whenever `expert_cache`, `gdn`, or `/v1/vram` can use the freed chunks.
        let want_kv = if self.cfg.kv_state_name.is_some() && want_kv < self.kv_mapped_bytes {
            let raw_init = self.cfg.kv_initial_bytes.unwrap_or(0);
            let kv_init = match self.cfg.kv_max_bytes {
                Some(max) => raw_init.min(max),
                None => raw_init,
            };
            if kv_init > want_kv {
                let max_expert_demand = match effective_expert_max {
                    Some(cap) => align_down(cap, chunk),
                    None => u64::MAX,
                };
                let idle_surplus = effective_total
                    .saturating_sub(self.cfg.secondary_vmm_fixed_bytes)
                    .saturating_sub(want_gdn)
                    .saturating_sub(max_expert_demand);
                let raw_keep = kv_init.min(idle_surplus).min(self.kv_mapped_bytes);
                if raw_keep == self.kv_mapped_bytes {
                    raw_keep
                } else if raw_keep > self.cfg.kv_min_bytes {
                    let aligned = align_down(raw_keep, chunk).max(self.cfg.kv_min_bytes);
                    aligned.min(self.kv_mapped_bytes).max(want_kv)
                } else {
                    want_kv
                }
            } else {
                want_kv
            }
        } else {
            want_kv
        };

        let want_state_total = want_kv.saturating_add(want_gdn);
        let remaining_for_experts =
            effective_total.saturating_sub(want_state_total).saturating_sub(self.cfg.secondary_vmm_fixed_bytes);
        let want_expert = Self::cap_expert_bytes(remaining_for_experts, chunk, effective_expert_max);

        let mut actions = Vec::new();
        let mut scalar_updates = Vec::new();

        // 1. Emit all shrinks first so physical VRAM usage never transiently oversubscribes.
        if want_kv < self.kv_mapped_bytes {
            if let Some(ref name) = self.cfg.kv_state_name {
                actions.push(VmmResizeAction::ShrinkState {
                    state_name: name.clone(),
                    from_bytes: self.kv_mapped_bytes,
                    target_bytes: want_kv,
                    shrink_tail_first: true,
                });
                scalar_updates.push((name.clone(), want_kv));
            }
        }
        if want_gdn < self.gdn_mapped_bytes {
            if let Some(ref name) = self.cfg.gdn_state_name {
                actions.push(VmmResizeAction::ShrinkState {
                    state_name: name.clone(),
                    from_bytes: self.gdn_mapped_bytes,
                    target_bytes: want_gdn,
                    shrink_tail_first: true,
                });
                scalar_updates.push((name.clone(), want_gdn));
            }
        }
        if want_expert < self.expert_mapped_bytes {
            if let Some(ref name) = self.cfg.expert_cache_state_name {
                actions.push(VmmResizeAction::ShrinkState {
                    state_name: name.clone(),
                    from_bytes: self.expert_mapped_bytes,
                    target_bytes: want_expert,
                    shrink_tail_first: self.cfg.shrink_tail_first,
                });
                scalar_updates.push((name.clone(), want_expert));
            }
        }

        // 2. Emit all grows second to reclaim freed chunks immediately.
        if want_kv > self.kv_mapped_bytes {
            if let Some(ref name) = self.cfg.kv_state_name {
                actions.push(VmmResizeAction::GrowState {
                    state_name: name.clone(),
                    from_bytes: self.kv_mapped_bytes,
                    target_bytes: want_kv,
                });
                scalar_updates.push((name.clone(), want_kv));
            }
        }
        if want_gdn > self.gdn_mapped_bytes {
            if let Some(ref name) = self.cfg.gdn_state_name {
                actions.push(VmmResizeAction::GrowState {
                    state_name: name.clone(),
                    from_bytes: self.gdn_mapped_bytes,
                    target_bytes: want_gdn,
                });
                scalar_updates.push((name.clone(), want_gdn));
            }
        }
        if want_expert > self.expert_mapped_bytes {
            if let Some(ref name) = self.cfg.expert_cache_state_name {
                actions.push(VmmResizeAction::GrowState {
                    state_name: name.clone(),
                    from_bytes: self.expert_mapped_bytes,
                    target_bytes: want_expert,
                });
                scalar_updates.push((name.clone(), want_expert));
            }
        }

        // 3. Refresh `fill: "state_capacity"` scalars for every resized state.
        for (state_name, active_bytes) in scalar_updates {
            actions.push(VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes });
        }

        self.kv_mapped_bytes = want_kv;
        self.gdn_mapped_bytes = want_gdn;
        self.expert_mapped_bytes = want_expert;
        self.kv_used_bytes = if self.cfg.kv_state_name.is_some() { required_kv_bytes } else { 0 };
        self.gdn_used_bytes = if self.cfg.gdn_state_name.is_some() { required_gdn_bytes } else { 0 };

        actions
    }

    /// Plans shrink-before-grow VMM actions to borrow physical VRAM for `requests` (transient
    /// `vram_vmm` states such as `encode_vision` scratch/KV) and the exact reverse reclaim plan.
    ///
    /// When free slack inside `effective_total_bytes()` is insufficient, shrinks `expert_cache`
    /// FIRST (never below `expert_min_aligned_bytes`), then grows each transient state, then
    /// refreshes `state_capacity` scalars. On reclaim, shrinks transient states FIRST in reverse
    /// order, then re-grows `expert_cache` to its exact pre-borrow footprint, then refreshes
    /// `state_capacity` scalars.
    pub fn plan_transient_borrow(
        &mut self,
        requests: &[TransientStateRequest],
    ) -> Result<TransientBorrowPlan, PoolError> {
        self.plan_transient_borrow_with_free_headroom(requests, 0)
    }

    /// Like [`Self::plan_transient_borrow`], adding unaligned live device free VRAM headroom
    /// (`external_free_bytes`) directly into available slack without truncating it to donor
    /// `chunk_bytes`.
    pub fn plan_transient_borrow_with_free_headroom(
        &mut self,
        requests: &[TransientStateRequest],
        external_free_bytes: u64,
    ) -> Result<TransientBorrowPlan, PoolError> {
        let mut total_grow_needed = 0u64;
        let mut current_transient_bytes = 0u64;
        for req in requests {
            let grow = req.target_bytes.saturating_sub(req.current_bytes);
            total_grow_needed = total_grow_needed.saturating_add(grow);
            current_transient_bytes = current_transient_bytes.saturating_add(req.current_bytes);
        }

        let used = self
            .kv_mapped_bytes
            .saturating_add(self.gdn_mapped_bytes)
            .saturating_add(self.cfg.secondary_vmm_fixed_bytes)
            .saturating_add(self.expert_mapped_bytes)
            .saturating_add(self.borrowed_transient_bytes)
            .saturating_add(current_transient_bytes);
        let slack = self.effective_total_bytes().saturating_sub(used).saturating_add(external_free_bytes);
        let deficit = total_grow_needed.saturating_sub(slack);

        let prev_expert = self.expert_mapped_bytes;
        let mut new_expert = prev_expert;
        if deficit > 0 {
            if self.cfg.expert_cache_state_name.is_none() {
                return Err(PoolError::OutOfCapacity { requested_bytes: deficit, available_bytes: 0 });
            }
            let max_donor_shrink = prev_expert.saturating_sub(self.expert_min_aligned_bytes);
            if deficit > max_donor_shrink {
                return Err(PoolError::OutOfCapacity { requested_bytes: deficit, available_bytes: max_donor_shrink });
            }
            let aligned_shrink =
                align_up(deficit, self.cfg.chunk_bytes).map_or(max_donor_shrink, |a| a.min(max_donor_shrink));
            let shrink_by = aligned_shrink.max(deficit);
            new_expert = prev_expert.saturating_sub(shrink_by);
        }

        let borrowed_bytes = total_grow_needed.saturating_sub(external_free_bytes);

        let mut borrow_actions = Vec::new();
        let mut borrow_scalars = Vec::new();
        if new_expert < prev_expert {
            if let Some(ref expert_name) = self.cfg.expert_cache_state_name {
                borrow_actions.push(VmmResizeAction::ShrinkState {
                    state_name: expert_name.clone(),
                    from_bytes: prev_expert,
                    target_bytes: new_expert,
                    shrink_tail_first: self.cfg.shrink_tail_first,
                });
                borrow_scalars.push((expert_name.clone(), new_expert));
            }
        }
        for req in requests {
            if req.target_bytes > req.current_bytes {
                borrow_actions.push(VmmResizeAction::GrowState {
                    state_name: req.state_name.clone(),
                    from_bytes: req.current_bytes,
                    target_bytes: req.target_bytes,
                });
                borrow_scalars.push((req.state_name.clone(), req.target_bytes));
            }
        }
        for (state_name, active_bytes) in borrow_scalars {
            borrow_actions.push(VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes });
        }

        let mut reclaim_actions = Vec::new();
        let mut reclaim_scalars = Vec::new();
        for req in requests.iter().rev() {
            let active_during = req.target_bytes.max(req.current_bytes);
            if req.reclaim_bytes < active_during {
                reclaim_actions.push(VmmResizeAction::ShrinkState {
                    state_name: req.state_name.clone(),
                    from_bytes: active_during,
                    target_bytes: req.reclaim_bytes,
                    shrink_tail_first: true,
                });
                reclaim_scalars.push((req.state_name.clone(), req.reclaim_bytes));
            }
        }
        if new_expert < prev_expert {
            if let Some(ref expert_name) = self.cfg.expert_cache_state_name {
                reclaim_actions.push(VmmResizeAction::GrowState {
                    state_name: expert_name.clone(),
                    from_bytes: new_expert,
                    target_bytes: prev_expert,
                });
                reclaim_scalars.push((expert_name.clone(), prev_expert));
            }
        }
        for (state_name, active_bytes) in reclaim_scalars {
            reclaim_actions.push(VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes });
        }

        self.expert_mapped_bytes = new_expert;
        self.borrowed_transient_bytes = self.borrowed_transient_bytes.saturating_add(borrowed_bytes);
        Ok(TransientBorrowPlan { borrow_actions, reclaim_actions, borrowed_bytes })
    }

    /// Updates ledger accounting after applying [`TransientBorrowPlan::reclaim_actions`].
    pub fn apply_transient_reclaim(&mut self, plan: &TransientBorrowPlan) {
        self.borrowed_transient_bytes = self.borrowed_transient_bytes.saturating_sub(plan.borrowed_bytes);
        if let Some(ref expert_name) = self.cfg.expert_cache_state_name {
            let persistent_total = self.persistent_effective_total_bytes();
            let remaining_for_experts = persistent_total
                .saturating_sub(self.kv_mapped_bytes)
                .saturating_sub(self.gdn_mapped_bytes)
                .saturating_sub(self.cfg.secondary_vmm_fixed_bytes);
            let max_allowed =
                Self::cap_expert_bytes(remaining_for_experts, self.cfg.chunk_bytes, self.cfg.expert_cache_max_bytes);
            for act in &plan.reclaim_actions {
                if let VmmResizeAction::GrowState { state_name, from_bytes, target_bytes } = act {
                    if state_name == expert_name {
                        let grow_delta = target_bytes.saturating_sub(*from_bytes);
                        self.expert_mapped_bytes = self.expert_mapped_bytes.saturating_add(grow_delta).min(max_allowed);
                    }
                }
            }
        }
    }
}
