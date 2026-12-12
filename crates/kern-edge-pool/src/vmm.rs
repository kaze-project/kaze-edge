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
use kern_edge_manifest::{
    align_up, build_eval_maps, Arena, EvalEnv, MachineConfig, Protocol, SpillPolicy, StateSpec, Verified,
};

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
    /// Manifest state name for paged KV cache (`None` when the manifest declares no paged KV state).
    pub kv_state_name: Option<String>,
    /// Manifest state name for recurrent GDN/SSM state (`None` when the manifest declares no per-seq state).
    pub gdn_state_name: Option<String>,
    /// Manifest state name for the MoE expert cache byte pool (`None` when the manifest declares no byte pool).
    pub expert_cache_state_name: Option<String>,
    /// Whether shrinking `expert_cache` unmaps high-address tail chunks first so hot
    /// low-address experts survive intact (default `true`).
    pub shrink_tail_first: bool,
    /// Spill policy reported in [`ElasticBudget`].
    pub spill_policy: SpillPolicy,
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
            gdn_min_bytes: 0,
            gdn_initial_bytes: None,
            gdn_max_bytes: None,
            kv_state_name: None,
            gdn_state_name: None,
            expert_cache_state_name: None,
            shrink_tail_first: true,
            spill_policy: SpillPolicy::SpillCost,
        }
    }
}

impl VmmLedgerConfig {
    /// Builds a validated config from a statically [`Verified`] manifest and its projected
    /// [`Protocol`], plus measured `total_vmm_bytes` and hardware VMM granularity
    /// (`vmm_granularity_bytes`, typically 2 MiB on CUDA GPUs), using manifest default
    /// calibration values.
    pub fn from_protocol(
        verified: &Verified,
        proto: &Protocol,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
    ) -> Self {
        Self::from_protocol_with_machine(verified, proto, None, total_vmm_bytes, vmm_granularity_bytes)
    }

    /// Builds a validated config from a statically [`Verified`] manifest, its projected
    /// [`Protocol`], and optional `machine.toml` calibration overrides, plus measured
    /// `total_vmm_bytes` and hardware VMM granularity (`vmm_granularity_bytes`).
    ///
    /// - Reads state names strictly from `proto.kv_state`, `proto.per_seq_state`, and
    ///   `proto.byte_pool_state` (preserving `None` for absent states so dense models never
    ///   leak phantom state names).
    /// - Reads `expert_cache_max_bytes` strictly from `StateSpec::BytePool::max_bytes`
    ///   evaluated against `verified.manifest()` and `machine` (never sniffing constant names).
    /// - Sets `chunk_bytes = align_up(manifest_chunk.max(gran), gran)` across elastic
    ///   `vram_vmm` arenas so ledger shrink/grow steps match GPU `VramVmmPool::chunk_bytes()`.
    pub fn from_protocol_with_machine(
        verified: &Verified,
        proto: &Protocol,
        machine: Option<&MachineConfig>,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
    ) -> Self {
        let manifest = verified.manifest();
        let gran = vmm_granularity_bytes.max(4096);
        let mut chunk_bytes = gran;
        let mut expert_min = 0u64;
        let mut expert_max: Option<u64> = Some(0);
        let mut shrink_tail_first = true;
        let mut spill_policy = SpillPolicy::SpillCost;
        let kv_state_name = proto.kv_state.clone();
        let gdn_state_name = proto.per_seq_state.clone();
        let expert_cache_state_name = proto.byte_pool_state.clone();

        let mut update_chunk_from_arena = |arena_name: &str| {
            if let Some(Arena::VramVmm { chunk_mib, .. }) = manifest.arenas.get(arena_name) {
                let manifest_chunk = chunk_mib.saturating_mul(1024 * 1024);
                let aligned = align_up(manifest_chunk.max(gran), gran).unwrap_or_else(|| manifest_chunk.max(gran));
                chunk_bytes = chunk_bytes.max(aligned);
            }
        };

        if let Some(name) = proto.kv_state.as_deref() {
            if let Some(StateSpec::PagedTokens { arena, spill_policy: sp, .. }) = manifest.states.get(name) {
                if let Some(p) = sp {
                    spill_policy = *p;
                }
                update_chunk_from_arena(arena);
            }
        }

        if let Some(name) = proto.per_seq_state.as_deref() {
            if let Some(StateSpec::PerSeq { arena, .. }) = manifest.states.get(name) {
                update_chunk_from_arena(arena);
            }
        }

        if let Some(name) = proto.byte_pool_state.as_deref() {
            if let Some(StateSpec::BytePool { arena, min_bytes, max_bytes, shrink_tail_first: stf, .. }) =
                manifest.states.get(name)
            {
                expert_min = *min_bytes;
                shrink_tail_first = *stf;
                update_chunk_from_arena(arena);
                expert_max = max_bytes.as_ref().and_then(|expr| {
                    let (vars, calib) = build_eval_maps(manifest, machine, false)
                        .or_else(|_| build_eval_maps(manifest, None, false))
                        .ok()?;
                    let env = EvalEnv { constants: &manifest.constants, vars: &vars, calib: &calib };
                    expr.eval(&env).ok()
                });
            }
        }

        Self {
            total_vmm_bytes,
            chunk_bytes,
            expert_cache_min_bytes: expert_min,
            expert_cache_max_bytes: expert_max,
            kv_min_bytes: 0,
            kv_initial_bytes: None,
            kv_max_bytes: None,
            gdn_min_bytes: 0,
            gdn_initial_bytes: None,
            gdn_max_bytes: None,
            kv_state_name,
            gdn_state_name,
            expert_cache_state_name,
            shrink_tail_first,
            spill_policy,
        }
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

/// Pure-CPU deterministic ledger for elastic `vram_vmm` budget partitioning.
#[derive(Debug, Clone)]
pub struct ElasticVmmLedger {
    cfg: VmmLedgerConfig,
    total_aligned_bytes: u64,
    reserved_vram_bytes: u64,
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
        let floor_state_bytes = kv_min
            .checked_add(gdn_min)
            .ok_or_else(|| PoolError::InvalidConfig("kv_min_bytes + gdn_min_bytes overflow".into()))?;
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
            .ok_or_else(|| PoolError::InvalidConfig("kv_initial_bytes + gdn_initial_bytes overflow".into()))?;
        if init_state_bytes > cfg.total_vmm_bytes {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: init_state_bytes,
                available_bytes: cfg.total_vmm_bytes,
            });
        }

        let remaining_for_experts = cfg.total_vmm_bytes.saturating_sub(init_state_bytes);
        let initial_expert = Self::cap_expert_bytes(remaining_for_experts, cfg.chunk_bytes, effective_expert_max);

        Ok(Self {
            cfg,
            total_aligned_bytes: total_aligned,
            reserved_vram_bytes: 0,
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

    fn plan_target_bytes(required: u64, min_bytes: u64, max_bytes: Option<u64>, chunk: u64) -> Result<u64, PoolError> {
        let raw = if required <= min_bytes {
            min_bytes
        } else {
            let above = required - min_bytes;
            let aligned_above =
                align_up(above, chunk).ok_or_else(|| PoolError::InvalidConfig("vmm state align overflow".into()))?;
            min_bytes
                .checked_add(aligned_above)
                .ok_or_else(|| PoolError::InvalidConfig("vmm state target overflow".into()))?
        };
        Ok(match max_bytes {
            Some(max) => raw.min(max).max(min_bytes),
            None => raw,
        })
    }

    /// Minimum non-shrinkable VRAM bytes combined across declared `kv_state` and `gdn_state`.
    pub fn min_state_bytes(&self) -> u64 {
        let kv_min = if self.cfg.kv_state_name.is_some() { self.cfg.kv_min_bytes } else { 0 };
        let gdn_min = if self.cfg.gdn_state_name.is_some() { self.cfg.gdn_min_bytes } else { 0 };
        kv_min.saturating_add(gdn_min)
    }

    /// Plans target mapped `(kv_bytes, gdn_bytes)` for `(required_kv_bytes, required_gdn_bytes)`
    /// while respecting non-shrinkable floors, optional upper caps, declared state presence,
    /// and `chunk_bytes`.
    pub fn plan_kv_gdn_targets(
        &self,
        required_kv_bytes: u64,
        required_gdn_bytes: u64,
    ) -> Result<(u64, u64), PoolError> {
        let chunk = self.cfg.chunk_bytes;
        let want_kv = if self.cfg.kv_state_name.is_some() {
            Self::plan_target_bytes(required_kv_bytes, self.cfg.kv_min_bytes, self.cfg.kv_max_bytes, chunk)?
        } else {
            0
        };
        let want_gdn = if self.cfg.gdn_state_name.is_some() {
            Self::plan_target_bytes(required_gdn_bytes, self.cfg.gdn_min_bytes, self.cfg.gdn_max_bytes, chunk)?
        } else {
            0
        };
        Ok((want_kv, want_gdn))
    }

    /// Combined planned mapped bytes (`want_kv + want_gdn`) for capacity/reclamation checks.
    pub fn planned_state_bytes(&self, required_kv_bytes: u64, required_gdn_bytes: u64) -> u64 {
        match self.plan_kv_gdn_targets(required_kv_bytes, required_gdn_bytes) {
            Ok((k, g)) => k.saturating_add(g),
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

    /// Effective elastic VRAM ceiling (`total_aligned_bytes - reserved_vram_bytes`) available
    /// across `kv_vram + gdn_rec + expert_cache`.
    pub fn effective_total_bytes(&self) -> u64 {
        self.total_aligned_bytes.saturating_sub(self.reserved_vram_bytes)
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

    /// Maximum combined chunk-aligned bytes available for `kv_vram + gdn_rec` without
    /// violating `reserved_vram_bytes` or `expert_cache_min_bytes`.
    pub fn max_kv_plus_gdn_bytes(&self) -> u64 {
        self.effective_total_bytes().saturating_sub(self.expert_min_aligned_bytes)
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
            kv_reserved_bytes: self.kv_mapped_bytes.saturating_add(self.gdn_mapped_bytes),
            expert_cache_bytes: self.expert_mapped_bytes,
            spill_policy: self.cfg.spill_policy,
        }
    }

    /// Computes live `expert_cache` residency ratio in `[0.0, 1.0]` given the model's total
    /// routed expert weight size in bytes (feeds concurrency gating).
    pub fn expert_residency_ratio(&self, total_routed_expert_bytes: u64) -> f64 {
        if total_routed_expert_bytes == 0 {
            return 1.0;
        }
        (self.expert_mapped_bytes as f64 / total_routed_expert_bytes as f64).clamp(0.0, 1.0)
    }

    /// Recommends a dynamic [`OffloadPolicy`] (`frac_q16`, `promote_min_k`) based on live
    /// `expert_cache` residency `r = expert_mapped_bytes / total_experts_bytes`:
    /// - `total_experts_bytes == 0` or `r < 0.55`: keeps calibrated `base_frac_q16` with
    ///   `promote_min_k = 0`.
    /// - `0.55 <= r < 0.95`: smoothly raises `frac_q16` toward `r * 65536` and sets
    ///   `promote_min_k = 1` (`2` for `r >= 0.75`) to avoid high-residency hybrid crossover
    ///   and small-`m` CPU starvation.
    /// - `r >= 0.95`: shifts fully to GPU promotion (`frac_q16 = 65536`, `promote_min_k = 2`)
    ///   to avoid wasteful tiny CPU dispatches.
    pub fn recommended_offload_policy(&self, base_frac_q16: u32, total_experts_bytes: u64) -> OffloadPolicy {
        let r = (self.expert_mapped_bytes as f64 / total_experts_bytes.max(1) as f64).clamp(0.0, 1.0);
        if total_experts_bytes == 0 || r < 0.55 {
            return OffloadPolicy { frac_q16: base_frac_q16.min(65_536), promote_min_k: 0 };
        }
        if r >= 0.95 {
            return OffloadPolicy { frac_q16: 65_536, promote_min_k: 2 };
        }
        let frac_q16 = base_frac_q16.max((r * 65_536.0) as u32).min(65_536);
        let promote_min_k = if r >= 0.75 { 2 } else { 1 };
        OffloadPolicy { frac_q16, promote_min_k }
    }

    /// Updates external VRAM reservation (`reserve_bytes`, rounded up to `chunk_bytes`) and
    /// emits ordered shrink-before-grow [`VmmResizeAction`]s to keep
    /// `kv_mapped + gdn_mapped + expert_mapped <= total_aligned_bytes - reserved_aligned`.
    ///
    /// Fails closed with [`PoolError::OutOfCapacity`] (leaving ledger state unchanged) if
    /// `effective_total < expert_min_aligned_bytes + kv_mapped + gdn_mapped`.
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

        let (want_kv, want_gdn) = self.plan_kv_gdn_targets(required_kv_bytes, required_gdn_bytes)?;

        let new_effective = self.total_aligned_bytes - reserved_aligned;
        let want_state_total = want_kv.saturating_add(want_gdn);
        let min_required = self.expert_min_aligned_bytes.saturating_add(want_state_total);
        if new_effective < min_required {
            return Err(PoolError::OutOfCapacity { requested_bytes: min_required, available_bytes: new_effective });
        }

        self.reserved_vram_bytes = reserved_aligned;
        Ok(self.apply_reconcile(new_effective, want_kv, want_gdn, required_kv_bytes, required_gdn_bytes))
    }

    /// Reconciles physical VMM chunk mappings for `(required_kv_bytes, required_gdn_bytes)`
    /// and emits an ordered, VRAM-oversubscription-free list of [`VmmResizeAction`]s.
    ///
    /// - All `ShrinkState` actions are ALWAYS emitted before any `GrowState` action so
    ///   physical VRAM usage NEVER transiently exceeds `effective_total_bytes`.
    /// - Whenever KV or GDN shrinks (e.g., on `FinishReason::Stop` demotion), every freed
    ///   chunk above `kv_min_bytes` / `gdn_min_bytes` is **immediately** returned to
    ///   `expert_cache` via `GrowState` + `UpdateStateCapacityScalar` (up to
    ///   `effective_total_bytes`).
    pub fn reconcile(
        &mut self,
        required_kv_bytes: u64,
        required_gdn_bytes: u64,
    ) -> Result<Vec<VmmResizeAction>, PoolError> {
        let (want_kv, want_gdn) = self.plan_kv_gdn_targets(required_kv_bytes, required_gdn_bytes)?;

        let want_state_total = want_kv.saturating_add(want_gdn);
        let max_state = self.max_kv_plus_gdn_bytes();
        if want_state_total > max_state {
            return Err(PoolError::OutOfCapacity { requested_bytes: want_state_total, available_bytes: max_state });
        }

        let effective_total = self.effective_total_bytes();
        Ok(self.apply_reconcile(effective_total, want_kv, want_gdn, required_kv_bytes, required_gdn_bytes))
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
        let want_state_total = want_kv.saturating_add(want_gdn);
        let remaining_for_experts = effective_total.saturating_sub(want_state_total);
        let effective_expert_max =
            if self.cfg.expert_cache_state_name.is_some() { self.cfg.expert_cache_max_bytes } else { Some(0) };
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
}
