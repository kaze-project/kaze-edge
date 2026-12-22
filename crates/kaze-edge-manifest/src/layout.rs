//! Buffer sizing, arena memory layout computation, and unified `PackPlan`
//! lowering helpers shared by `kaze-edge-mem` and `kaze-edge-exec`.

use crate::expr::{ConstValue, Dim, EvalEnv, EvalError, IntervalEnv};
use crate::machine::MachineConfig;
use crate::protocol::Verified;
use crate::types::{
    Arena, ArenaTier, BufferKind, BufferSpec, DType, Fill, Launch, Manifest, OpSpec, Pack, PackFieldSrc, ParamType,
    ScratchSpec, When,
};
use std::collections::BTreeMap;
use thiserror::Error;

/// Default alignment for standard GPU / host pinned buffers (256B for coalesced GPU loads).
pub const DEFAULT_BUFFER_ALIGN: u64 = 256;

/// Mandatory cache-line alignment for `host_mapped` mailbox buffers (Rule 3).
pub const MAILBOX_CACHE_LINE_BYTES: u64 = 64;

/// Mandatory alignment for `nvme_direct` (`O_DIRECT`) buffers.
pub const NVME_DIRECT_ALIGN_BYTES: u64 = 4096;

/// Rounds `value` up to the next multiple of `align` (which must be a power of two >= 1).
#[inline]
pub fn align_up(value: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Computes the exact byte size of a buffer shape (including packed sub-byte dtypes),
/// failing closed on empty shapes, zero extents, odd sub-byte innermost dimensions,
/// unknown identifiers, or `u64` overflow.
pub fn resolve_shape_bytes(dtype: DType, shape: &[Dim], env: &EvalEnv<'_>) -> Result<u64, EvalError> {
    if shape.is_empty() {
        return Err(EvalError::NonInteger("empty shape".to_string()));
    }
    let mut dims = Vec::with_capacity(shape.len());
    for dim in shape {
        let extent = dim.eval(env)?;
        if extent == 0 {
            return Err(EvalError::NonInteger("zero-sized dimension".to_string()));
        }
        dims.push(extent);
    }
    dtype.checked_bytes_for_shape(&dims).map_err(|msg| {
        if msg.contains("overflows") {
            EvalError::Overflow
        } else {
            EvalError::NonInteger(msg)
        }
    })
}

/// Computes the exact byte size of a [`BufferSpec`] under `env`.
pub fn resolve_buffer_bytes(buf: &BufferSpec, env: &EvalEnv<'_>) -> Result<u64, EvalError> {
    resolve_shape_bytes(buf.dtype, &buf.shape, env)
}

/// Computes the exact byte size of an op-private [`ScratchSpec`] under `env`.
pub fn resolve_scratch_bytes(scratch: &ScratchSpec, env: &EvalEnv<'_>) -> Result<u64, EvalError> {
    resolve_shape_bytes(scratch.dtype, &scratch.shape, env)
}

/// Builds an evaluation environment at maximum var bounds and resolved calibration constants.
///
/// If `machine` is `Some`, uses `machine.resolve_calib(&manifest.calib)`;
/// if `use_calib_max` is `true` (used by static verification), uses `spec.max` for every calib;
/// otherwise uses `spec.default`.
pub fn build_eval_maps(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    use_calib_max: bool,
) -> Result<(BTreeMap<String, u64>, BTreeMap<String, ConstValue>), String> {
    let vars: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
    let calib = if let Some(cfg) = machine {
        cfg.resolve_calib(&manifest.calib).map_err(|e| e.to_string())?
    } else if use_calib_max {
        manifest.calib.iter().map(|(k, v)| (k.clone(), v.max)).collect()
    } else {
        manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect()
    };
    Ok((vars, calib))
}

/// Effective byte alignment required for a buffer given its arena tier and explicit `align`.
pub fn effective_buffer_align(buf: &BufferSpec, arena: &Arena) -> u64 {
    let tier_min = match arena {
        Arena::HostMapped { .. } => MAILBOX_CACHE_LINE_BYTES,
        Arena::NvmeDirect { align_bytes, .. } => (*align_bytes).max(NVME_DIRECT_ALIGN_BYTES),
        Arena::VramStatic { .. } | Arena::VramVmm { .. } | Arena::HostPinned { .. } => DEFAULT_BUFFER_ALIGN,
    };
    buf.align.unwrap_or(tier_min).max(tier_min)
}

/// Resolved placement of a single buffer inside its arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferLayout {
    pub name: String,
    pub arena: String,
    pub tier: ArenaTier,
    pub offset: u64,
    pub bytes: u64,
    pub align: u64,
    pub dtype: DType,
    pub kind: BufferKind,
    pub reset_before_exec: Option<u64>,
    pub fill: Option<Fill>,
    pub overflow_arena: Option<String>,
}

/// Resolved placement of all buffers belonging to one arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaLayout {
    pub name: String,
    pub tier: ArenaTier,
    pub device: Option<u32>,
    pub uma_fold: bool,
    pub total_bytes: u64,
    pub buffers: Vec<BufferLayout>,
}

/// Full deterministic memory layout across all arenas of a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryLayout {
    pub arenas: BTreeMap<String, ArenaLayout>,
    pub buffers: BTreeMap<String, BufferLayout>,
}

/// Errors returned while computing [`MemoryLayout`] or [`PackPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LayoutError {
    #[error("unknown arena `{arena}` referenced by buffer `{buffer}`")]
    UnknownArena { buffer: String, arena: String },
    #[error("failed to resolve size of buffer `{buffer}`: {source}")]
    BufferSize {
        buffer: String,
        #[source]
        source: EvalError,
    },
    #[error("invalid non-power-of-two alignment {align} on buffer `{buffer}`")]
    InvalidAlignment { buffer: String, align: u64 },
    #[error("arena `{arena}` byte offset overflow")]
    ArenaOverflow { arena: String },
    #[error("calibration error: {0}")]
    Calib(String),
    #[error("pack plan error: {0}")]
    Pack(String),
}

/// Computes deterministic, alignment-respecting buffer offsets for every arena
/// under maximum var bounds and resolved calibration constants.
///
/// For `host_mapped` arenas, every buffer is placed on a disjoint 64-byte
/// cache-line boundary (padded on end to 64B) to guarantee zero false sharing.
pub fn compute_layout(verified: &Verified, machine: Option<&MachineConfig>) -> Result<MemoryLayout, LayoutError> {
    let manifest = verified.manifest();
    let (vars_map, calib_map) = build_eval_maps(manifest, machine, false).map_err(LayoutError::Calib)?;
    compute_layout_raw(manifest, &vars_map, &calib_map)
}

/// Computes deterministic memory layout using an explicit resolved calibration map
/// (e.g. from `machine.toml` or CLI overrides).
pub fn compute_layout_with_calib(
    verified: &Verified,
    vars_max: &BTreeMap<String, u64>,
    resolved_calib: &BTreeMap<String, ConstValue>,
) -> Result<MemoryLayout, LayoutError> {
    compute_layout_raw(verified.manifest(), vars_max, resolved_calib)
}

/// Canonical buffer allocation/layout ordering key shared by [`compute_layout`] and
/// `MemoryManager`: `(is_overflowable as u8, bytes, buffer_name)`.
///
/// Non-overflowable buffers come first (smallest-first, then lexicographically by name),
/// followed by overflowable `host_pinned` (`respect_ram_budget: true` + `overflow_arena: Some`)
/// buffers so large overflowable tables spill cleanly under `--ram-budget` without starving
/// mandatory host allocations and `host_mapped` slab offsets match 1:1.
pub fn buffer_allocation_order_key<'a>(
    manifest: &Manifest,
    arena_name: &str,
    overflow_arena: Option<&str>,
    bytes: u64,
    buf_name: &'a str,
) -> (u8, u64, &'a str) {
    let is_overflowable =
        matches!(manifest.arenas.get(arena_name), Some(Arena::HostPinned { respect_ram_budget: true, .. }))
            && overflow_arena.is_some();
    (u8::from(is_overflowable), bytes, buf_name)
}

/// Internal layout computation used during static verification before [`Verified`] is constructed.
pub(crate) fn compute_layout_raw(
    manifest: &Manifest,
    vars_max: &BTreeMap<String, u64>,
    resolved_calib: &BTreeMap<String, ConstValue>,
) -> Result<MemoryLayout, LayoutError> {
    let env = EvalEnv { constants: &manifest.constants, vars: vars_max, calib: resolved_calib };

    let mut arenas: BTreeMap<String, ArenaLayout> = BTreeMap::new();
    for (arena_name, arena) in &manifest.arenas {
        arenas.insert(
            arena_name.clone(),
            ArenaLayout {
                name: arena_name.clone(),
                tier: arena.tier(),
                device: arena.device(),
                uma_fold: arena.uma_fold(),
                total_bytes: 0,
                buffers: Vec::new(),
            },
        );
    }

    // Resolve sizes & alignments first, then sort by `buffer_allocation_order_key` so
    // `host_mapped` bump offsets match `MemoryManager::allocate_with_pin_mode` 1:1.
    let mut pending: Vec<(&String, &BufferSpec, &Arena, u64, u64)> = Vec::with_capacity(manifest.buffers.len());
    for (buf_name, buf_spec) in &manifest.buffers {
        let arena_spec = manifest
            .arenas
            .get(&buf_spec.arena)
            .ok_or_else(|| LayoutError::UnknownArena { buffer: buf_name.clone(), arena: buf_spec.arena.clone() })?;

        let bytes = resolve_buffer_bytes(buf_spec, &env)
            .map_err(|source| LayoutError::BufferSize { buffer: buf_name.clone(), source })?;

        let align = effective_buffer_align(buf_spec, arena_spec);
        if align == 0 || !align.is_power_of_two() {
            return Err(LayoutError::InvalidAlignment { buffer: buf_name.clone(), align });
        }
        pending.push((buf_name, buf_spec, arena_spec, bytes, align));
    }
    pending.sort_by_key(|(buf_name, buf_spec, _, bytes, _)| {
        buffer_allocation_order_key(manifest, &buf_spec.arena, buf_spec.overflow_arena.as_deref(), *bytes, buf_name)
    });

    let mut buffers: BTreeMap<String, BufferLayout> = BTreeMap::new();
    for (buf_name, buf_spec, arena_spec, bytes, align) in pending {
        let arena_layout = arenas.get_mut(&buf_spec.arena).expect("arena inserted above");
        let offset = align_up(arena_layout.total_bytes, align)
            .ok_or_else(|| LayoutError::ArenaOverflow { arena: buf_spec.arena.clone() })?;

        // For host_mapped and nvme_direct, pad tail to cache-line / block granularity so
        // adjacent allocations never share a 64B cache line or 4096B O_DIRECT sector.
        let tail_pad = match arena_spec {
            Arena::HostMapped { .. } => MAILBOX_CACHE_LINE_BYTES,
            Arena::NvmeDirect { align_bytes, .. } => (*align_bytes).max(NVME_DIRECT_ALIGN_BYTES),
            _ => 1,
        };
        let end = offset
            .checked_add(bytes)
            .and_then(|e| align_up(e, tail_pad))
            .ok_or_else(|| LayoutError::ArenaOverflow { arena: buf_spec.arena.clone() })?;
        arena_layout.total_bytes = end;

        let bl = BufferLayout {
            name: buf_name.clone(),
            arena: buf_spec.arena.clone(),
            tier: arena_spec.tier(),
            offset,
            bytes,
            align,
            dtype: buf_spec.dtype,
            kind: buf_spec.kind,
            reset_before_exec: buf_spec.reset_before_exec,
            fill: buf_spec.fill,
            overflow_arena: buf_spec.overflow_arena.clone(),
        };
        arena_layout.buffers.push(bl.clone());
        buffers.insert(buf_name.clone(), bl);
    }

    Ok(MemoryLayout { arenas, buffers })
}

// ---------------------------------------------------------------------------
// Unified PackPlan (shared by GPU `.cubin` and CPU `cpu_cabi`)
// ---------------------------------------------------------------------------

/// One resolved field inside a [`PackPlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct PackFieldPlan {
    pub offset: u32,
    pub width: u32,
    pub src: PackFieldSrc,
}

/// Validated, non-overlapping byte-packing blueprint for a `bytes<n>` argument.
///
/// Works identically for GPU `.cubin` struct-by-value parameters and CPU `cpu_cabi`
/// `args_pack` buffers (`kaze_edge_cpu_abi.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct PackPlan {
    pub size: u32,
    pub fields: Vec<PackFieldPlan>,
}

/// Builds `(vars_min, vars_max)` interval bounds for a launch, narrowing `when.var` to the
/// launch guard's effective `[eff_lo, eff_hi]` range identically across static verification
/// (`verify`), execution (`exec`), and CLI ABI checks (`cli`).
pub fn launch_var_bounds(manifest: &Manifest, when: Option<&When>) -> (BTreeMap<String, u64>, BTreeMap<String, u64>) {
    let mut vars_min: BTreeMap<String, u64> = manifest.vars.keys().map(|k| (k.clone(), 1)).collect();
    let mut vars_max: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max.max(1))).collect();
    if let Some(w) = when {
        if let Some(vspec) = manifest.vars.get(&w.var) {
            let eff_lo = w.min.unwrap_or(1).max(1);
            let eff_hi = w.max.unwrap_or(vspec.max).min(vspec.max);
            if eff_lo <= eff_hi && eff_lo <= vspec.max {
                vars_min.insert(w.var.clone(), eff_lo);
                vars_max.insert(w.var.clone(), eff_hi);
            }
        }
    }
    (vars_min, vars_max)
}

impl PackPlan {
    /// Lowers and validates a manifest [`Pack`] using full manifest type/range context via
    /// interval bounds, ensuring 64-bit `calib`/`constant`/`var`/`expr` fields resolve to width `8`
    /// and rejecting any width outside `{1, 4, 8}` or too narrow for its source.
    pub fn from_pack_with_manifest(
        pack: &Pack,
        op_params: &[ParamType],
        manifest: &Manifest,
    ) -> Result<Self, LayoutError> {
        Self::from_launch_pack(pack, op_params, manifest, None)
    }

    /// Lowers and validates a launch [`Pack`] using manifest type/range context narrowed by the
    /// launch's optional [`When`] guard (`when`), ensuring `verify`, `exec`, and `cli` resolve
    /// identical field widths even when `when` narrows a variable's range.
    pub fn from_launch_pack(
        pack: &Pack,
        op_params: &[ParamType],
        manifest: &Manifest,
        when: Option<&When>,
    ) -> Result<Self, LayoutError> {
        let (vars_min, vars_max) = launch_var_bounds(manifest, when);
        let calib_min: BTreeMap<String, ConstValue> = manifest.calib.iter().map(|(k, v)| (k.clone(), v.min)).collect();
        let calib_max: BTreeMap<String, ConstValue> = manifest.calib.iter().map(|(k, v)| (k.clone(), v.max)).collect();
        let env = IntervalEnv {
            constants: &manifest.constants,
            vars_min: &vars_min,
            vars_max: &vars_max,
            calib_min: &calib_min,
            calib_max: &calib_max,
        };
        Self::from_pack_with_interval(pack, op_params, manifest, &env)
    }

    /// Like [`PackPlan::from_pack_with_manifest`], reusing a pre-built [`IntervalEnv`].
    pub fn from_pack_with_interval(
        pack: &Pack,
        op_params: &[ParamType],
        manifest: &Manifest,
        env: &IntervalEnv<'_>,
    ) -> Result<Self, LayoutError> {
        if pack.size == 0 {
            return Err(LayoutError::Pack("pack size must be > 0".to_string()));
        }

        let mut fields = Vec::with_capacity(pack.fields.len());
        for f in &pack.fields {
            let width = f.resolve_width(manifest, op_params, env).map_err(LayoutError::Pack)?;
            fields.push(PackFieldPlan { offset: f.at, width, src: f.src.clone() });
        }

        finalize_pack_plan(pack.size, fields)
    }
}

fn finalize_pack_plan(pack_size: u32, mut fields: Vec<PackFieldPlan>) -> Result<PackPlan, LayoutError> {
    for f in &fields {
        let end = f.offset.checked_add(f.width).ok_or_else(|| {
            LayoutError::Pack(format!("pack field at offset {} + width {} overflows u32", f.offset, f.width))
        })?;
        if end > pack_size {
            return Err(LayoutError::Pack(format!(
                "pack field [{}, {}) exceeds pack size {}",
                f.offset, end, pack_size
            )));
        }
    }

    // Check for overlapping byte ranges after sorting by offset.
    fields.sort_by_key(|f| f.offset);
    for win in fields.windows(2) {
        let a = &win[0];
        let b = &win[1];
        if a.offset + a.width > b.offset {
            return Err(LayoutError::Pack(format!(
                "overlapping pack fields: [{}, {}) and [{}, {})",
                a.offset,
                a.offset + a.width,
                b.offset,
                b.offset + b.width
            )));
        }
    }

    Ok(PackPlan { size: pack_size, fields })
}

/// ABI descriptor for one kernel parameter (size in bytes plus whether it is a `bytes<N>`
/// aggregate struct rather than a naturally aligned scalar or pointer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiParamDesc {
    pub size_bytes: u64,
    pub is_aggregate: bool,
}

/// Returns expected ABI parameter descriptors for a launch (used by offline `.cubin` ELF64
/// `.nv.info` verification so small `bytes<N>` structs are not forced to 8-byte scalar alignment).
pub fn abi_param_descriptors(launch: &Launch, op: &OpSpec) -> Vec<AbiParamDesc> {
    launch
        .params_of(op)
        .iter()
        .map(|p| AbiParamDesc { size_bytes: p.size_bytes(), is_aggregate: matches!(p, ParamType::Bytes(_)) })
        .collect()
}

/// Returns the expected ABI parameter byte sizes for a launch (for cross-checking
/// against `cuFuncGetParamInfo` on `.cubin` or `args_size` on `cpu_cabi`).
pub fn abi_param_sizes(launch: &Launch, op: &OpSpec) -> Vec<u64> {
    abi_param_descriptors(launch, op).into_iter().map(|d| d.size_bytes).collect()
}
