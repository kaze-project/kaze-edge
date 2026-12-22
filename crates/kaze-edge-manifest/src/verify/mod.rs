//! Complete 8-Rule Fail-Closed Static Verifier for `manifest.json` (`edge-1`).
//!
//! Pure CPU (zero CUDA/OS runtime calls). Reports ALL diagnostics together
//! in [`VerifyReport`] (`rustc`-style) and fails closed on any violation.
//!
//! Rules (see `docs/manifest.md`):
//! 1. Strict closure, unused declarations, upper-bound overflow & CUDA HW limits, `after < idx`, valid `fill`/`domain`/`bind`
//! 2. Arena access isolation (`cubin` !-> `nvme_direct`, `cpu_cabi` !-> `vram_*`/`nvme_direct`, `memop:*` -> `host_mapped`/VRAM + width match, worker `args` == `reads`/`writes`)
//! 3. 64B cache-line anti-false-sharing isolation on `mailbox` signal buffers
//! 4. Lock-free doorbell liveness / deadlock freedom (`triggers_worker` + `bypass_signals`, no dangling waits)
//! 5. Graph replay safety (`reset_before_exec: 0` on watch/signal/memop mailbox buffers)
//! 6. Cross-device vector-clock race check (multi-lane GPU DAG + resident worker `watch -> rw -> signal`)
//! 7. CUDA Graph capture soundness (`graph: true` forbids host-blocking ops, `dynamic` vars in grid/args, enforces `update_on` and stream join)
//! 8. Binary & storage reconciliation (`verify_artifacts`: module SHA-256, ELF magic, ABI hooks, `.kew` 4096B alignment for `nvme_direct`)

use crate::expr::{ConstValue, Dim, EvalEnv, Expr, IntervalEnv};
use crate::kew::{
    kew_fingerprint_matches_with_context, safetensors_sources_digest_with_overlays, KewFingerprintContext, KewIndex,
    KEW_ALIGN_BYTES, KEW_INDEX_FILENAME, MAX_SAFETENSORS_HEADER_BYTES,
};
use crate::layout::{
    build_eval_maps, compute_layout_raw, launch_var_bounds, resolve_buffer_bytes, resolve_scratch_bytes, LayoutError,
    PackPlan, MAILBOX_CACHE_LINE_BYTES,
};
use crate::machine::{self, MachineConfig};
use crate::protocol::{derive_written_buffers, launch_references_param, Verified};
use crate::sha256::{sha256_file, Sha256};
use crate::types::*;
use crate::VerifyReport;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

const MAX_GRID_X: u64 = (1 << 31) - 1;
const MAX_GRID_YZ: u64 = 65_535;
const MAX_BLOCK_XY: u32 = 1024;
const MAX_BLOCK_Z: u32 = 64;
const MAX_BLOCK_THREADS: u64 = 1024;
const MAX_SHARED_MEM_48K: u64 = 49_152; // 48 KiB base CUDA floor (sm_60 / sm_61 / sm_62 / unrecognized SM)
const MAX_SHARED_MEM_64K: u64 = 65_536; // 64 KiB opt-in (sm_75)
const MAX_SHARED_MEM_96K: u64 = 98_304; // 96 KiB opt-in (sm_70 / sm_72)
const MAX_SHARED_MEM_99K: u64 = 101_376; // 99 KiB opt-in (sm_86 / sm_89 / sm_120 / sm_121)
const MAX_SHARED_MEM_163K: u64 = 166_912; // 163 KiB opt-in (sm_80 / sm_87)
const MAX_SHARED_MEM_227K: u64 = 232_448; // 227 KiB opt-in (sm_90 / sm_100 / sm_103 / sm_110)

/// Closed set of built-in `extern:*` runtime operators supported by `edge-1`.
pub const KNOWN_EXTERN_OPS: &[&str] = &[
    "extern:cublaslt_bf16_tn",
    "extern:cublaslt_bf16_tn_acc",
    "extern:cublaslt_bf16_tn_f32",
    "extern:cublaslt_bf16_tn_f32_acc",
    "extern:cublaslt_fp8_tn",
    "extern:cublaslt_fp8_tn_acc",
    "extern:cublaslt_fp8_tn_f32",
    "extern:cublaslt_fp8_tn_f32_acc",
    "extern:dma_gather_batch",
    "extern:dma_gather_2d",
    "extern:nvme_gather_fixed",
    "extern:peer_copy",
];

const WORKER_SCRATCH_MIN_BYTES: u64 = 4096;
const WORKER_SCRATCH_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Returns `true` if `entry` is a known built-in `extern:*` operator in `edge-1`.
pub fn is_known_extern(entry: &str) -> bool {
    KNOWN_EXTERN_OPS.contains(&entry)
}

fn max_shared_mem_for_sm(sm: Option<&str>) -> (u64, Option<&str>) {
    let Some(raw_sm) = sm else {
        // Without a pinned machine.toml, allow up to the highest known SM opt-in cap.
        return (MAX_SHARED_MEM_227K, None);
    };
    let trimmed = raw_sm.trim();
    // Strip trailing ASCII alphabetic feature suffixes (e.g. `sm_90a`, `sm_120a`, `sm_120f`, `sm_121a`).
    let base_sm = trimmed.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    match base_sm {
        "sm_60" | "sm_61" | "sm_62" => (MAX_SHARED_MEM_48K, None),
        "sm_75" => (MAX_SHARED_MEM_64K, None),
        "sm_70" | "sm_72" => (MAX_SHARED_MEM_96K, None),
        "sm_86" | "sm_89" | "sm_120" | "sm_121" => (MAX_SHARED_MEM_99K, None),
        "sm_80" | "sm_87" => (MAX_SHARED_MEM_163K, None),
        "sm_90" | "sm_100" | "sm_103" | "sm_110" => (MAX_SHARED_MEM_227K, None),
        // Fail closed to the conservative 48 KiB CUDA floor for unrecognized explicit SM targets.
        _ => (MAX_SHARED_MEM_48K, Some(trimmed)),
    }
}

fn effective_max_shared_mem(gpu: Option<&machine::GpuInfo>) -> (u64, Option<&str>) {
    if let Some(bytes) = gpu.and_then(|g| g.max_shared_mem_bytes) {
        return (bytes, None);
    }
    max_shared_mem_for_sm(gpu.map(|g| g.sm.as_str()))
}

/// Parsed `memop:*` built-in operator metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemOpInfo {
    pub is_wait: bool,
    pub is_eq: bool,
    pub dtype: DType,
}

/// Parses a `memop:*` built-in entry name (`wait_u32_ge`, `wait_u32_eq`, `wait_u64_ge`,
/// `wait_u64_eq`, `write_u32`, `write_u64`).
pub fn parse_memop(entry: &str) -> Option<MemOpInfo> {
    match entry {
        "memop:wait_u64_ge" => Some(MemOpInfo { is_wait: true, is_eq: false, dtype: DType::U64 }),
        "memop:wait_u64_eq" => Some(MemOpInfo { is_wait: true, is_eq: true, dtype: DType::U64 }),
        "memop:wait_u32_ge" => Some(MemOpInfo { is_wait: true, is_eq: false, dtype: DType::U32 }),
        "memop:wait_u32_eq" => Some(MemOpInfo { is_wait: true, is_eq: true, dtype: DType::U32 }),
        "memop:write_u64" => Some(MemOpInfo { is_wait: false, is_eq: false, dtype: DType::U64 }),
        "memop:write_u32" => Some(MemOpInfo { is_wait: false, is_eq: false, dtype: DType::U32 }),
        _ => None,
    }
}

/// Validates that a manifest artifact path (`module.source` or `.kew` `shard.file`) is a
/// safe relative path with no NUL bytes, backslashes, root/drive prefix, or `..` traversal.
pub fn validate_relative_artifact_path(raw: &str) -> Result<(), String> {
    if raw.trim().is_empty() {
        return Err("artifact path must not be empty".to_string());
    }
    if raw.contains('\0') {
        return Err("artifact path must not contain NUL bytes".to_string());
    }
    if raw.starts_with('/') || raw.starts_with('\\') || raw.contains('\\') {
        return Err(format!("artifact path `{raw}` must be a clean relative POSIX path"));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(format!("artifact path `{raw}` must be relative, not absolute"));
    }
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(format!("artifact path `{raw}` must not contain `..` parent traversal"));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!("artifact path `{raw}` must be relative, not rooted"));
            }
        }
    }
    if !saw_normal {
        return Err(format!("artifact path `{raw}` must refer to a file"));
    }
    Ok(())
}

fn is_upper_snake_case(s: &str) -> bool {
    let mut bytes = s.bytes();
    match bytes.next() {
        Some(b) if b.is_ascii_uppercase() => {}
        _ => return false,
    }
    bytes.all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses a canonical arena tier name (`vram_static`, `vram_vmm`, `host_pinned`,
/// `host_mapped`, `nvme_direct`).
pub fn parse_arena_tier_name(s: &str) -> Option<ArenaTier> {
    match s {
        "vram_static" => Some(ArenaTier::VramStatic),
        "vram_vmm" => Some(ArenaTier::VramVmm),
        "host_pinned" => Some(ArenaTier::HostPinned),
        "host_mapped" => Some(ArenaTier::HostMapped),
        "nvme_direct" => Some(ArenaTier::NvmeDirect),
        _ => None,
    }
}

/// Resolves an `@<arena_or_tier>` annotation against `manifest.arenas` or canonical tier names.
pub fn resolve_arena_tier(manifest: &Manifest, arena_or_tier: &str) -> Option<ArenaTier> {
    manifest.arenas.get(arena_or_tier).map(Arena::tier).or_else(|| parse_arena_tier_name(arena_or_tier))
}

/// Returns `true` if `actual_arena` satisfies an `@<req>` arena-name or tier-name constraint.
pub fn arena_matches_constraint(manifest: &Manifest, actual_arena: &str, req: &str) -> bool {
    if actual_arena == req {
        return true;
    }
    if let (Some(actual), Some(req_tier)) = (manifest.arenas.get(actual_arena), parse_arena_tier_name(req)) {
        return actual.tier() == req_tier;
    }
    false
}

fn buffer_worst_case_tier(manifest: &Manifest, bspec: &BufferSpec) -> Option<ArenaTier> {
    if bspec.overflow_arena.is_some() {
        Some(ArenaTier::NvmeDirect)
    } else {
        manifest.arenas.get(&bspec.arena).map(Arena::tier)
    }
}

fn arena_is_unpinned_host(manifest: &Manifest, arena_name: &str) -> bool {
    matches!(manifest.arenas.get(arena_name), Some(Arena::HostPinned { pin_strategy: PinStrategy::None, .. }))
}

fn worker_forbids_tier(device: WorkerDevice, tier: ArenaTier) -> bool {
    match device {
        WorkerDevice::Cpu => matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect),
        WorkerDevice::Dma => tier == ArenaTier::NvmeDirect,
        WorkerDevice::Nvme => matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm),
    }
}

#[derive(Default)]
struct UsageTracker {
    arenas: BTreeSet<String>,
    constants: BTreeSet<String>,
    calibs: BTreeSet<String>,
    vars: BTreeSet<String>,
    states: BTreeSet<String>,
    buffers: BTreeSet<String>,
    modules: BTreeSet<String>,
    ops: BTreeSet<String>,
    workers: BTreeSet<String>,
}

impl UsageTracker {
    fn mark_expr(&mut self, expr: &Expr, manifest: &Manifest) {
        let mut idents = Vec::new();
        expr.referenced_idents(&mut idents);
        for id in idents {
            if manifest.constants.contains_key(id) {
                self.constants.insert(id.to_string());
            }
            if manifest.vars.contains_key(id) {
                self.vars.insert(id.to_string());
            }
        }
        let mut consts = Vec::new();
        expr.referenced_explicit_constants(&mut consts);
        for c in consts {
            self.constants.insert(c.to_string());
        }
        let mut vars = Vec::new();
        expr.referenced_explicit_vars(&mut vars);
        for v in vars {
            self.vars.insert(v.to_string());
        }
        let mut calibs = Vec::new();
        expr.referenced_calibs(&mut calibs);
        for c in calibs {
            self.calibs.insert(c.to_string());
        }
    }

    fn mark_dim(&mut self, dim: &Dim, manifest: &Manifest) {
        match dim {
            Dim::Const(_) => {}
            Dim::Ident(id) => {
                if manifest.constants.contains_key(id) {
                    self.constants.insert(id.clone());
                }
                if manifest.vars.contains_key(id) {
                    self.vars.insert(id.clone());
                }
            }
            Dim::Calib { calib } => {
                self.calibs.insert(calib.clone());
            }
        }
    }
}

fn collect_expr_vars<'a>(expr: &'a Expr, manifest: &Manifest, out: &mut Vec<&'a str>) {
    let mut idents = Vec::new();
    expr.referenced_idents(&mut idents);
    for id in idents {
        if manifest.vars.contains_key(id) {
            out.push(id);
        }
    }
    expr.referenced_explicit_vars(out);
}

fn check_scalar_arg_compat(
    expected: ScalarType,
    arg: &CallArg,
    manifest: &Manifest,
    interval_env: &IntervalEnv<'_>,
    used: &mut UsageTracker,
    loc: &str,
    report: &mut VerifyReport,
) {
    match arg {
        CallArg::I32 { .. } => {
            if !matches!(expected, ScalarType::I32 | ScalarType::I64) {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `i32` literal"));
            }
        }
        CallArg::U32 { .. } => {
            if !matches!(expected, ScalarType::U32 | ScalarType::U64 | ScalarType::I64) {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `u32` literal"));
            }
        }
        CallArg::I64 { .. } => {
            if expected != ScalarType::I64 {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `i64` literal"));
            }
        }
        CallArg::U64 { .. } => {
            if expected != ScalarType::U64 {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `u64` literal"));
            }
        }
        CallArg::F32 { f32: v } => {
            if expected != ScalarType::F32 {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `f32` literal"));
            } else if !v.is_finite() {
                report.push("E01_ARG_VALUE", loc, "f32 scalar argument must be finite");
            }
        }
        CallArg::U8 { .. } => {
            if expected != ScalarType::U8 {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `u8` literal"));
            }
        }
        CallArg::I8 { .. } => {
            if expected != ScalarType::I8 {
                report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found `i8` literal"));
            }
        }
        CallArg::Var { var } => {
            if let Some(vspec) = manifest.vars.get(var) {
                used.vars.insert(var.clone());
                check_u64_fits_scalar(vspec.max, expected, &format!("var `{var}`"), loc, report);
            } else {
                report.push("E01_UNKNOWN_VAR", loc, format!("unknown var `{var}`"));
            }
        }
        CallArg::Calib { calib } => {
            if let Some(cspec) = manifest.calib.get(calib) {
                used.calibs.insert(calib.clone());
                let compat = matches!(
                    (cspec.dtype, expected),
                    (CalibDType::U32, ScalarType::U32 | ScalarType::U64 | ScalarType::I64)
                        | (CalibDType::I32, ScalarType::I32 | ScalarType::I64)
                        | (CalibDType::U64, ScalarType::U64)
                        | (CalibDType::I64, ScalarType::I64)
                        | (CalibDType::F32, ScalarType::F32)
                ) || (cspec.dtype == CalibDType::U32
                    && expected == ScalarType::I32
                    && cspec.max.as_u64().is_some_and(|v| v <= i32::MAX as u64));
                if !compat {
                    report.push(
                        "E01_ARG_TYPE",
                        loc,
                        format!("calib `{calib}` has dtype `{}` which does not fit param `{expected}`", cspec.dtype),
                    );
                }
            } else {
                report.push("E01_UNKNOWN_CALIB", loc, format!("unknown calib `{calib}`"));
            }
        }
        CallArg::Constant { constant } => {
            if let Some(val) = manifest.constants.get(constant) {
                used.constants.insert(constant.clone());
                match expected {
                    ScalarType::F32 => {
                        if !val.as_f64().is_finite() {
                            report.push("E01_ARG_VALUE", loc, format!("constant `{constant}` is not finite"));
                        }
                    }
                    _ => match val.as_u64() {
                        Some(v) => check_u64_fits_scalar(v, expected, &format!("constant `{constant}`"), loc, report),
                        None => {
                            if let Some(iv) = val.as_i64() {
                                let fits = match expected {
                                    ScalarType::I32 => iv >= i32::MIN as i64 && iv <= i32::MAX as i64,
                                    ScalarType::I64 => true,
                                    ScalarType::I8 => iv >= i8::MIN as i64 && iv <= i8::MAX as i64,
                                    _ => false,
                                };
                                if !fits {
                                    report.push(
                                        "E01_ARG_RANGE",
                                        loc,
                                        format!("constant `{constant}` ({iv}) does not fit `{expected}`"),
                                    );
                                }
                            } else {
                                report.push(
                                    "E01_ARG_TYPE",
                                    loc,
                                    format!("constant `{constant}` is not an integer for `{expected}`"),
                                );
                            }
                        }
                    },
                }
            } else {
                report.push("E01_UNKNOWN_CONSTANT", loc, format!("unknown constant `{constant}`"));
            }
        }
        CallArg::Expr { expr } => {
            used.mark_expr(expr, manifest);
            match expr.eval_interval(interval_env) {
                Ok((_, hi)) => check_u64_fits_scalar(hi, expected, "expression", loc, report),
                Err(e) => report.push("E01_EXPR_EVAL", loc, format!("expression failed interval bounds check: {e}")),
            }
        }
        CallArg::Buf { .. } | CallArg::State { .. } => {
            report.push("E01_ARG_TYPE", loc, format!("expected scalar `{expected}`, found buffer/state argument"));
        }
    }
}

fn check_u64_fits_scalar(val: u64, expected: ScalarType, what: &str, loc: &str, report: &mut VerifyReport) {
    let fits = match expected {
        ScalarType::U8 => val <= u8::MAX as u64,
        ScalarType::I8 => val <= i8::MAX as u64,
        ScalarType::U32 => val <= u32::MAX as u64,
        ScalarType::I32 => val <= i32::MAX as u64,
        ScalarType::U64 => true,
        ScalarType::I64 => val <= i64::MAX as u64,
        ScalarType::F32 => false,
    };
    if !fits {
        report.push("E01_ARG_RANGE", loc, format!("{what} upper bound {val} does not fit `{expected}`"));
    }
}

/// Shared verification context threaded through per-rule passes.
struct VerifyCtx<'a> {
    manifest: &'a Manifest,
    machine: Option<&'a MachineConfig>,
    devices: BTreeMap<u32, &'a machine::GpuInfo>,
    report: VerifyReport,
    used: UsageTracker,
    vars_max: BTreeMap<String, u64>,
    vars_min: BTreeMap<String, u64>,
    calib_max: BTreeMap<String, ConstValue>,
    calib_min: BTreeMap<String, ConstValue>,
    total_tokens_vars: Vec<&'a str>,
    num_seqs_vars: Vec<&'a str>,
    num_media_vars: Vec<&'a str>,
    media_tokens_vars: Vec<&'a str>,
    buffer_max_bytes: BTreeMap<String, u64>,
    state_max_bytes: BTreeMap<String, u64>,
    signal_buf_accesses: BTreeMap<String, Vec<(u64, String)>>,
    replay_reset_required: BTreeMap<String, String>,
}

impl<'a> VerifyCtx<'a> {
    fn new(manifest: &'a Manifest, machine: Option<&'a MachineConfig>) -> Self {
        Self {
            manifest,
            machine,
            devices: BTreeMap::new(),
            report: VerifyReport::new(),
            used: UsageTracker::default(),
            vars_max: BTreeMap::new(),
            vars_min: BTreeMap::new(),
            calib_max: BTreeMap::new(),
            calib_min: BTreeMap::new(),
            total_tokens_vars: Vec::new(),
            num_seqs_vars: Vec::new(),
            num_media_vars: Vec::new(),
            media_tokens_vars: Vec::new(),
            buffer_max_bytes: BTreeMap::new(),
            state_max_bytes: BTreeMap::new(),
            signal_buf_accesses: BTreeMap::new(),
            replay_reset_required: BTreeMap::new(),
        }
    }
}

/// Runs all 7 pure-manifest Fail-Closed static verification rules (`verify_artifacts` covers Rule 8).
pub fn verify_manifest(manifest: &Manifest, machine: Option<&MachineConfig>) -> Result<(), VerifyReport> {
    verify_manifest_with_gpu_ordinals(manifest, machine, &[])
}

pub(crate) fn verify_manifest_with_gpu_ordinals(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    gpu_ordinals: &[u32],
) -> Result<(), VerifyReport> {
    let mut ctx = VerifyCtx::new(manifest, machine);
    let mut logical: BTreeSet<u32> = manifest.arenas.values().filter_map(Arena::device).collect();
    logical.insert(0);
    let single = logical.len() == 1;
    if gpu_ordinals.iter().collect::<BTreeSet<_>>().len() != gpu_ordinals.len() {
        ctx.report.push("E01_GPU_MAPPING", "arenas", "duplicate physical GPU ordinals");
    }
    for device in logical {
        let physical = if gpu_ordinals.is_empty() {
            if single {
                machine.map_or(0, |m| m.gpu.index)
            } else {
                device
            }
        } else if let Some(&ordinal) = gpu_ordinals.get(device as usize) {
            ordinal
        } else {
            ctx.report.push("E01_GPU_MAPPING", "arenas", format!("missing --gpu ordinal for logical device {device}"));
            continue;
        };
        if let Some(config) = machine {
            if let Some(gpu) = config.gpu_by_index(physical) {
                ctx.devices.insert(device, gpu);
            } else {
                ctx.report.push(
                    "E01_GPU_MAPPING",
                    "arenas",
                    format!("machine.toml lacks physical GPU {physical} for logical device {device}"),
                );
            }
        }
    }

    verify_rule1_top_level(&mut ctx);
    verify_rule1_states(&mut ctx);
    verify_rule1_buffers(&mut ctx);
    verify_rule1_modules(&mut ctx);
    verify_rule1_and_2_ops(&mut ctx);
    verify_rule2_3_5_workers(&mut ctx);
    verify_rule1_to_7_programs(&mut ctx);
    verify_rule3_mailbox_isolation(&mut ctx);
    verify_rule5_replay_safety(&mut ctx);
    verify_rule1_unused_decls(&mut ctx);

    if ctx.report.is_empty() {
        Ok(())
    } else {
        Err(ctx.report)
    }
}

mod artifacts;
mod rules_core;
mod rules_liveness;
mod rules_ops;
mod rules_programs;
mod rules_workers;

pub use artifacts::{
    verify_artifacts, verify_artifacts_detailed, verify_artifacts_with_context, verify_artifacts_with_options,
    ArtifactCheckOptions, ModuleAbiHook,
};
use rules_core::{verify_rule1_buffers, verify_rule1_modules, verify_rule1_states, verify_rule1_top_level};
use rules_liveness::verify_program_liveness_and_races;
use rules_ops::verify_rule1_and_2_ops;
use rules_programs::{
    collect_launch_arg_vram_devices, resolve_peer_copy_arg_device, verify_rule1_to_7_programs,
    verify_rule1_unused_decls, verify_rule3_mailbox_isolation, verify_rule5_replay_safety,
};
use rules_workers::verify_rule2_3_5_workers;
