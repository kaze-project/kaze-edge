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

use crate::expr::{ConstValue, Dim, EvalEnv, Expr};
use crate::kew::{
    kew_fingerprint_matches_with_context, KewFingerprintContext, KewIndex, KEW_ALIGN_BYTES, KEW_INDEX_FILENAME,
    MAX_SAFETENSORS_HEADER_BYTES,
};
use crate::layout::{
    build_eval_maps, compute_layout_raw, resolve_buffer_bytes, resolve_scratch_bytes, LayoutError, PackPlan,
    MAILBOX_CACHE_LINE_BYTES,
};
use crate::machine::{self, MachineConfig};
use crate::protocol::{derive_written_buffers, launch_references_param, Verified};
use crate::sha256::{sha256_file, Sha256};
use crate::types::*;
use crate::VerifyReport;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path};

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

fn effective_max_shared_mem(machine: Option<&MachineConfig>) -> (u64, Option<&str>) {
    if let Some(bytes) = machine.and_then(|m| m.gpu.max_shared_mem_bytes) {
        return (bytes, None);
    }
    max_shared_mem_for_sm(machine.map(|m| m.gpu.sm.as_str()))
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
    env_max: &EvalEnv<'_>,
    env_min: &EvalEnv<'_>,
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
            if let Err(e) = expr.eval(env_min) {
                report.push("E01_EXPR_EVAL", loc, format!("expression failed at lower bounds: {e}"));
            }
            match expr.eval(env_max) {
                Ok(v) => check_u64_fits_scalar(v, expected, "expression", loc, report),
                Err(e) => report.push("E01_EXPR_EVAL", loc, format!("expression failed at upper bounds: {e}")),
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
    let mut ctx = VerifyCtx::new(manifest, machine);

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

// ---------------------------------------------------------------------------
// Rule 1a: Top-level structure, moe, constants, calib, arenas, vars
// ---------------------------------------------------------------------------

fn verify_rule1_top_level(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;

    if manifest.schema_version != SCHEMA_VERSION {
        ctx.report.push(
            "E01_SCHEMA_VERSION",
            "schema_version",
            format!("expected `{SCHEMA_VERSION}`, found `{}`", manifest.schema_version),
        );
    }
    if manifest.model.trim().is_empty() {
        ctx.report.push("E01_MODEL_EMPTY", "model", "model name must not be empty");
    }
    if let Some(chat) = &manifest.chat {
        let delimiter_fields: [(&str, Option<&str>); 6] = [
            ("tool_call_end_token", chat.tool_call_end_token.as_deref()),
            ("reasoning_open", chat.reasoning_open.as_deref()),
            ("reasoning_close", chat.reasoning_close.as_deref()),
            ("tool_open", chat.tool_open.as_deref()),
            ("tool_close", chat.tool_close.as_deref()),
            ("media_placeholder_token", chat.media_placeholder_token.as_deref()),
        ];
        for (field, val) in delimiter_fields {
            if let Some(s) = val {
                if s.trim().is_empty() {
                    ctx.report.push(
                        "E01_CHAT_CONFIG",
                        format!("chat.{field}"),
                        format!("chat.{field} must be a non-empty string when specified"),
                    );
                }
            }
        }
    }
    if let Some(moe) = manifest.moe {
        if moe.num_experts_per_layer == 0 || moe.top_k == 0 || moe.top_k > moe.num_experts_per_layer {
            ctx.report.push(
                "E01_MOE_CONFIG",
                "moe",
                format!(
                    "invalid moe config (num_experts_per_layer={}, top_k={}): requires num_experts_per_layer >= 1 and 1 <= top_k <= num_experts_per_layer",
                    moe.num_experts_per_layer, moe.top_k
                ),
            );
        }
    }
    if manifest.arenas.is_empty() {
        ctx.report.push("E01_NO_ARENAS", "arenas", "manifest must declare at least one arena");
    }
    if manifest.programs.is_empty() {
        ctx.report.push("E01_NO_PROGRAMS", "programs", "manifest must declare at least one program");
    }

    // Constants
    for (name, val) in &manifest.constants {
        if !is_upper_snake_case(name) {
            ctx.report.push("E01_CONST_NAME", format!("constants.{name}"), "constant names must be UPPER_SNAKE_CASE");
        }
        if manifest.vars.contains_key(name) {
            ctx.report.push(
                "E01_IDENT_COLLISION",
                format!("constants.{name}"),
                "constant name collides with a var name",
            );
        }
        if manifest.calib.contains_key(name) {
            ctx.report.push(
                "E01_IDENT_COLLISION",
                format!("constants.{name}"),
                "constant name collides with a calib name",
            );
        }
        if !val.as_f64().is_finite() {
            ctx.report.push("E01_CONST_VALUE", format!("constants.{name}"), "constant value must be finite");
        }
    }

    // Calib
    let mut seen_calib_roles: BTreeMap<CalibRole, &str> = BTreeMap::new();
    for (name, spec) in &manifest.calib {
        if !is_upper_snake_case(name) {
            ctx.report.push("E01_CALIB_NAME", format!("calib.{name}"), "calib names must be UPPER_SNAKE_CASE");
        }
        if let Err(err) = machine::validate_calib_dtype(name, spec.min, spec.dtype) {
            ctx.report.push("E01_CALIB_RANGE", format!("calib.{name}"), format!("invalid min: {err}"));
        }
        if let Err(err) = machine::validate_calib_dtype(name, spec.max, spec.dtype) {
            ctx.report.push("E01_CALIB_RANGE", format!("calib.{name}"), format!("invalid max: {err}"));
        }
        let min_le_max = spec.min.cmp_num(spec.max).is_some_and(|o| o != std::cmp::Ordering::Greater);
        if !min_le_max {
            ctx.report.push(
                "E01_CALIB_RANGE",
                format!("calib.{name}"),
                format!("min ({}) exceeds max ({})", spec.min, spec.max),
            );
        } else {
            if let Err(err) = machine::validate_calib_value(name, spec.default, spec) {
                ctx.report.push("E01_CALIB_DEFAULT", format!("calib.{name}"), err.to_string());
            }
        }
        if let Some(role) = spec.role {
            if let Some(prev) = seen_calib_roles.insert(role, name.as_str()) {
                ctx.report.push(
                    "E01_CALIB_ROLE",
                    format!("calib.{name}"),
                    format!("multiple calibs declare role `{role}`: `{prev}` and `{name}`"),
                );
            }
        }
        ctx.calib_max.insert(name.clone(), spec.max);
        ctx.calib_min.insert(name.clone(), spec.min);
    }
    if let Some(cfg) = ctx.machine {
        if let Err(err) = cfg.resolve_calib(&manifest.calib) {
            ctx.report.push("E01_MACHINE_CALIB", "calib", err.to_string());
        }
    }

    // Arenas
    for (name, arena) in &manifest.arenas {
        match arena {
            Arena::VramVmm { chunk_mib, min_mib, .. } => {
                if *chunk_mib == 0 || !chunk_mib.is_power_of_two() || chunk_mib.checked_mul(1024 * 1024).is_none() {
                    ctx.report.push(
                        "E01_ARENA_VMM_CHUNK",
                        format!("arenas.{name}"),
                        format!("vram_vmm chunk_mib ({chunk_mib}) must be a power of two >= 1 without byte overflow"),
                    );
                }
                if min_mib.checked_mul(1024 * 1024).is_none() {
                    ctx.report.push(
                        "E01_ARENA_VMM_MIN",
                        format!("arenas.{name}"),
                        format!("vram_vmm min_mib ({min_mib}) overflows u64 bytes"),
                    );
                }
            }
            Arena::NvmeDirect { align_bytes, .. }
                if *align_bytes < KEW_ALIGN_BYTES
                    || *align_bytes % KEW_ALIGN_BYTES != 0
                    || !align_bytes.is_power_of_two() =>
            {
                ctx.report.push(
                    "E01_ARENA_NVME_ALIGN",
                    format!("arenas.{name}"),
                    format!("nvme_direct align_bytes ({align_bytes}) must be a power of two >= 4096"),
                );
            }
            _ => {}
        }
    }

    // Vars
    let mut max_context_vars = Vec::new();
    for (name, v) in &manifest.vars {
        if v.max == 0 {
            ctx.report.push("E01_VAR_MAX", format!("vars.{name}"), "var max must be >= 1");
        }
        match v.role {
            Some(VarRole::TotalTokens) => ctx.total_tokens_vars.push(name.as_str()),
            Some(VarRole::NumSeqs) => ctx.num_seqs_vars.push(name.as_str()),
            Some(VarRole::MaxContext) => max_context_vars.push(name.as_str()),
            Some(VarRole::NumMedia) => ctx.num_media_vars.push(name.as_str()),
            Some(VarRole::MediaTokens) => ctx.media_tokens_vars.push(name.as_str()),
            None => {}
        }
        match v.graph_mode {
            GraphMode::Bucket => {
                if v.buckets.is_empty() {
                    ctx.report.push(
                        "E01_VAR_BUCKETS",
                        format!("vars.{name}"),
                        "graph_mode `bucket` requires at least one bucket",
                    );
                }
                check_strictly_ascending_buckets(name, v.max, &v.buckets, &mut ctx.report);
            }
            GraphMode::UpdateNode => {
                check_strictly_ascending_buckets(name, v.max, &v.buckets, &mut ctx.report);
            }
            GraphMode::Dynamic => {
                if !v.buckets.is_empty() {
                    ctx.report.push(
                        "E01_VAR_BUCKETS",
                        format!("vars.{name}"),
                        "`buckets` is only valid when graph_mode is `bucket` or `update_node`",
                    );
                }
            }
        }
        ctx.vars_max.insert(name.clone(), v.max.max(1));
        ctx.vars_min.insert(name.clone(), 1);
    }
    if ctx.total_tokens_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `total_tokens`: {:?}", ctx.total_tokens_vars),
        );
    }
    if ctx.num_seqs_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `num_seqs`: {:?}", ctx.num_seqs_vars),
        );
    }
    if max_context_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `max_context`: {max_context_vars:?}"),
        );
    }
    if ctx.num_media_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `num_media`: {:?}", ctx.num_media_vars),
        );
    }
    if ctx.media_tokens_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `media_tokens`: {:?}", ctx.media_tokens_vars),
        );
    }
}

fn check_strictly_ascending_buckets(name: &str, max: u64, buckets: &[u64], report: &mut VerifyReport) {
    let mut prev: Option<u64> = None;
    for &b in buckets {
        if b == 0 || b > max {
            report.push("E01_VAR_BUCKETS", format!("vars.{name}"), format!("bucket {b} is outside [1, {max}]"));
        }
        if let Some(p) = prev {
            if b <= p {
                report.push(
                    "E01_VAR_BUCKETS",
                    format!("vars.{name}"),
                    format!("buckets must be strictly ascending (found {b} after {p})"),
                );
            }
        }
        prev = Some(b);
    }
}

// ---------------------------------------------------------------------------
// Rule 1b: States
// ---------------------------------------------------------------------------

fn verify_rule1_states(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };
    let machine_calib = ctx.machine.and_then(|cfg| cfg.resolve_calib(&manifest.calib).ok());
    let env_machine =
        machine_calib.as_ref().map(|cal| EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: cal });

    let max_seqs_overall = ctx
        .num_seqs_vars
        .first()
        .and_then(|v| manifest.vars.get(*v))
        .map(|v| v.max)
        .into_iter()
        .chain(manifest.programs.values().filter_map(|p| p.step.map(|s| s.max_seqs)))
        .max()
        .unwrap_or(1)
        .max(1);

    let forbid_state_expr_vars = |expr: &Expr, loc: &str, report: &mut VerifyReport| {
        let mut evars = Vec::new();
        collect_expr_vars(expr, manifest, &mut evars);
        if !evars.is_empty() {
            report.push(
                "E01_STATE_DYNAMIC_VAR",
                loc,
                format!("state sizing expression cannot reference dynamic vars {evars:?} (use constants or calib)"),
            );
        }
    };

    for (name, st) in &manifest.states {
        let loc = format!("states.{name}");
        let primary_tier = if let Some(arena) = manifest.arenas.get(st.arena()) {
            ctx.used.arenas.insert(st.arena().to_string());
            let tier = arena.tier();
            if !matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm) {
                ctx.report.push(
                    "E01_STATE_ARENA",
                    &loc,
                    format!(
                        "state `{name}` arena `{}` must have tier `vram_static` or `vram_vmm`, found `{tier}`",
                        st.arena()
                    ),
                );
            }
            Some(tier)
        } else {
            ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown arena `{}`", st.arena()));
            None
        };
        if let Some(ba) = st.backing_arena() {
            if let Some(arena) = manifest.arenas.get(ba) {
                ctx.used.arenas.insert(ba.to_string());
                if arena.tier() != ArenaTier::HostPinned {
                    ctx.report.push(
                        "E01_STATE_BACKING_ARENA",
                        &loc,
                        format!("backing_arena `{ba}` must have tier `host_pinned`, found `{}`", arena.tier()),
                    );
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown backing_arena `{ba}`"));
            }
        }
        if let Some(sa) = st.spill_arena() {
            if let Some(arena) = manifest.arenas.get(sa) {
                ctx.used.arenas.insert(sa.to_string());
                if arena.tier() != ArenaTier::NvmeDirect {
                    ctx.report.push(
                        "E01_STATE_SPILL_ARENA",
                        &loc,
                        format!("spill_arena `{sa}` must have tier `nvme_direct`, found `{}`", arena.tier()),
                    );
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown spill_arena `{sa}`"));
            }
        }
        match st {
            StateSpec::PagedTokens {
                bytes_per_token,
                page_tokens,
                min_pages,
                initial_pages,
                max_pages,
                backing_pages,
                backing_arena,
                ..
            } => {
                let page_bytes = if *bytes_per_token == 0 || *page_tokens == 0 {
                    ctx.report.push(
                        "E01_STATE_SIZE",
                        &loc,
                        "paged_tokens bytes_per_token and page_tokens must be >= 1",
                    );
                    None
                } else {
                    match bytes_per_token.checked_mul(*page_tokens) {
                        Some(pb) => Some(pb),
                        None => {
                            ctx.report.push(
                                "E01_STATE_OVERFLOW",
                                &loc,
                                "paged_tokens bytes_per_token * page_tokens overflows u64",
                            );
                            None
                        }
                    }
                };
                let mut min_pages_lo = None;
                let mut min_pages_hi = None;
                if let Some(expr) = min_pages {
                    let mloc = format!("{loc}.min_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval(&env_min) {
                        Ok(pages) => {
                            min_pages_lo = Some(pages);
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &mloc,
                                        "paged_tokens min_pages lower bound * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("min_pages failed at lower bounds: {e}"))
                        }
                    }
                    match expr.eval(&env_max) {
                        Ok(pages) => {
                            min_pages_hi = Some(pages);
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &mloc,
                                        "paged_tokens min_pages * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("min_pages failed at upper bounds: {e}"))
                        }
                    }
                }
                let mut init_pages_lo = None;
                let mut init_pages_hi = None;
                if let Some(expr) = initial_pages {
                    let iloc = format!("{loc}.initial_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &iloc, &mut ctx.report);
                    match expr.eval(&env_min) {
                        Ok(0) => ctx.report.push(
                            "E01_STATE_SIZE",
                            &iloc,
                            "paged_tokens initial_pages lower bound must be >= 1",
                        ),
                        Ok(pages) => {
                            init_pages_lo = Some(pages);
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &iloc,
                                        "paged_tokens initial_pages lower bound * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &iloc,
                            format!("initial_pages failed at lower bounds: {e}"),
                        ),
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => ctx.report.push(
                            "E01_STATE_SIZE",
                            &iloc,
                            "paged_tokens initial_pages upper bound must be >= 1",
                        ),
                        Ok(pages) => {
                            init_pages_hi = Some(pages);
                            if let Some(pb) = page_bytes {
                                match pb.checked_mul(pages) {
                                    Some(total) => {
                                        if primary_tier == Some(ArenaTier::VramStatic) {
                                            ctx.state_max_bytes.insert(name.clone(), total);
                                        }
                                    }
                                    None => ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &iloc,
                                        "paged_tokens initial_pages * page_bytes overflows u64",
                                    ),
                                }
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &iloc,
                            format!("initial_pages failed at upper bounds: {e}"),
                        ),
                    }
                }
                let mut max_pages_lo = None;
                let mut max_pages_hi = None;
                if let Some(expr) = max_pages {
                    let mloc = format!("{loc}.max_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval(&env_min) {
                        Ok(0) => {
                            ctx.report.push("E01_STATE_SIZE", &mloc, "paged_tokens max_pages lower bound must be >= 1")
                        }
                        Ok(pages) => {
                            max_pages_lo = Some(pages);
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &mloc,
                                        "paged_tokens max_pages lower bound * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("max_pages failed at lower bounds: {e}"))
                        }
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => {
                            ctx.report.push("E01_STATE_SIZE", &mloc, "paged_tokens max_pages upper bound must be >= 1")
                        }
                        Ok(pages) => {
                            max_pages_hi = Some(pages);
                            if let Some(pb) = page_bytes {
                                match pb.checked_mul(pages) {
                                    Some(total) => {
                                        ctx.state_max_bytes.insert(name.clone(), total);
                                    }
                                    None => ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &mloc,
                                        "paged_tokens max_pages * page_bytes overflows u64",
                                    ),
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("max_pages failed at upper bounds: {e}"))
                        }
                    }
                }
                let mut page_bound_checks = vec![
                    ("lower", min_pages_lo, init_pages_lo, max_pages_lo),
                    ("upper", min_pages_hi, init_pages_hi, max_pages_hi),
                ];
                if let Some(em) = &env_machine {
                    page_bound_checks.push((
                        "machine",
                        min_pages.as_ref().and_then(|e| e.eval(em).ok()),
                        initial_pages.as_ref().and_then(|e| e.eval(em).ok()),
                        max_pages.as_ref().and_then(|e| e.eval(em).ok()),
                    ));
                }
                for (tag, min_p, init_p, max_p) in page_bound_checks {
                    if let (Some(lo), Some(init)) = (min_p, init_p) {
                        if lo > init {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("paged_tokens min_pages ({lo}) exceeds initial_pages ({init}) at {tag} bounds"),
                            );
                        }
                    }
                    if let (Some(init), Some(hi)) = (init_p, max_p) {
                        if init > hi {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("paged_tokens initial_pages ({init}) exceeds max_pages ({hi}) at {tag} bounds"),
                            );
                        }
                    }
                    if let (Some(lo), Some(hi)) = (min_p, max_p) {
                        if lo > hi {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("paged_tokens min_pages ({lo}) exceeds max_pages ({hi}) at {tag} bounds"),
                            );
                        }
                    }
                }
                if let Some(expr) = backing_pages {
                    let bloc = format!("{loc}.backing_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &bloc, &mut ctx.report);
                    if backing_arena.is_none() {
                        ctx.report.push(
                            "E01_STATE_BACKING_ARENA",
                            &bloc,
                            "paged_tokens `backing_pages` requires `backing_arena`",
                        );
                    }
                    match expr.eval(&env_min) {
                        Ok(pages) => {
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &bloc,
                                        "paged_tokens backing_pages lower bound * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &bloc,
                            format!("backing_pages failed at lower bounds: {e}"),
                        ),
                    }
                    match expr.eval(&env_max) {
                        Ok(pages) => {
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &bloc,
                                        "paged_tokens backing_pages * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &bloc,
                            format!("backing_pages failed at upper bounds: {e}"),
                        ),
                    }
                }
            }
            StateSpec::PerSeq { bytes_per_seq, initial_seqs, max_seqs, .. } => {
                if *bytes_per_seq == 0 {
                    ctx.report.push("E01_STATE_SIZE", &loc, "per_seq bytes_per_seq must be >= 1");
                }
                let mut init_seqs_lo = None;
                let mut init_seqs_hi = None;
                if let Some(expr) = initial_seqs {
                    let iloc = format!("{loc}.initial_seqs");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &iloc, &mut ctx.report);
                    match expr.eval(&env_min) {
                        Ok(0) => {
                            ctx.report.push("E01_STATE_SIZE", &iloc, "per_seq initial_seqs lower bound must be >= 1")
                        }
                        Ok(s) => {
                            init_seqs_lo = Some(s);
                            if *bytes_per_seq > 0
                                && s.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)).is_none()
                            {
                                ctx.report.push(
                                    "E01_STATE_OVERFLOW",
                                    &iloc,
                                    format!("per_seq bytes_per_seq ({bytes_per_seq}) * (initial_seqs ({s}) + 1) overflows u64"),
                                );
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &iloc, format!("initial_seqs failed at lower bounds: {e}"))
                        }
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => {
                            ctx.report.push("E01_STATE_SIZE", &iloc, "per_seq initial_seqs upper bound must be >= 1")
                        }
                        Ok(s) => {
                            init_seqs_hi = Some(s);
                            if *bytes_per_seq > 0
                                && s.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)).is_none()
                            {
                                ctx.report.push(
                                    "E01_STATE_OVERFLOW",
                                    &iloc,
                                    format!("per_seq bytes_per_seq ({bytes_per_seq}) * (initial_seqs ({s}) + 1) overflows u64"),
                                );
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &iloc, format!("initial_seqs failed at upper bounds: {e}"))
                        }
                    }
                }
                let mut max_seqs_lo = None;
                let mut max_seqs_hi = None;
                if let Some(expr) = max_seqs {
                    let mloc = format!("{loc}.max_seqs");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval(&env_min) {
                        Ok(0) => ctx.report.push("E01_STATE_SIZE", &mloc, "per_seq max_seqs lower bound must be >= 1"),
                        Ok(s) => {
                            max_seqs_lo = Some(s);
                            if *bytes_per_seq > 0
                                && s.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)).is_none()
                            {
                                ctx.report.push(
                                    "E01_STATE_OVERFLOW",
                                    &mloc,
                                    format!(
                                        "per_seq bytes_per_seq ({bytes_per_seq}) * (max_seqs ({s}) + 1) overflows u64"
                                    ),
                                );
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("max_seqs failed at lower bounds: {e}"))
                        }
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => ctx.report.push("E01_STATE_SIZE", &mloc, "per_seq max_seqs upper bound must be >= 1"),
                        Ok(s) => {
                            max_seqs_hi = Some(s);
                            if *bytes_per_seq > 0
                                && s.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)).is_none()
                            {
                                ctx.report.push(
                                    "E01_STATE_OVERFLOW",
                                    &mloc,
                                    format!(
                                        "per_seq bytes_per_seq ({bytes_per_seq}) * (max_seqs ({s}) + 1) overflows u64"
                                    ),
                                );
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("max_seqs failed at upper bounds: {e}"))
                        }
                    }
                }
                let mut seq_bound_checks =
                    vec![("lower", init_seqs_lo, max_seqs_lo), ("upper", init_seqs_hi, max_seqs_hi)];
                if let Some(em) = &env_machine {
                    seq_bound_checks.push((
                        "machine",
                        initial_seqs.as_ref().and_then(|e| e.eval(em).ok()),
                        max_seqs.as_ref().and_then(|e| e.eval(em).ok()),
                    ));
                }
                for (tag, init_s, max_s) in seq_bound_checks {
                    if let (Some(init), Some(hi)) = (init_s, max_s) {
                        if init > hi {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("per_seq initial_seqs ({init}) exceeds max_seqs ({hi}) at {tag} bounds"),
                            );
                        }
                    }
                }
                if *bytes_per_seq > 0 {
                    let eff_max =
                        max_seqs_hi.unwrap_or_else(|| init_seqs_hi.unwrap_or(max_seqs_overall).max(max_seqs_overall));
                    match eff_max.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)) {
                        Some(total) => {
                            ctx.state_max_bytes.insert(name.clone(), total);
                        }
                        None => {
                            if max_seqs_hi.is_none() {
                                ctx.report.push(
                                    "E01_STATE_OVERFLOW",
                                    &loc,
                                    format!(
                                        "per_seq bytes_per_seq ({bytes_per_seq}) * (max_seqs ({eff_max}) + 1) overflows u64"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            StateSpec::BytePool { min_bytes, max_bytes, .. } => {
                if let Some(expr) = max_bytes {
                    let mloc = format!("{loc}.max_bytes");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval(&env_min) {
                        Ok(0) => {
                            ctx.report.push("E01_STATE_SIZE", &mloc, "byte_pool max_bytes lower bound must be >= 1")
                        }
                        Ok(min_v) if min_v < *min_bytes => ctx.report.push(
                            "E01_STATE_SIZE",
                            &mloc,
                            format!("byte_pool max_bytes lower bound ({min_v}) is less than min_bytes ({min_bytes})"),
                        ),
                        Ok(_) => {}
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &mloc,
                            format!("byte_pool max_bytes failed at lower bounds: {e}"),
                        ),
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => {
                            ctx.report.push("E01_STATE_SIZE", &mloc, "byte_pool max_bytes upper bound must be >= 1")
                        }
                        Ok(max_v) if max_v < *min_bytes => ctx.report.push(
                            "E01_STATE_SIZE",
                            &mloc,
                            format!("byte_pool max_bytes upper bound ({max_v}) is less than min_bytes ({min_bytes})"),
                        ),
                        Ok(max_v) => {
                            ctx.state_max_bytes.insert(name.clone(), max_v);
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &mloc,
                            format!("byte_pool max_bytes failed at upper bounds: {e}"),
                        ),
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1c: Buffers
// ---------------------------------------------------------------------------

fn verify_rule1_buffers(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };
    // Minimum allocated buffer extent across all valid machine calibrations (vars at max, calib at min).
    let env_min_alloc = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_min };
    let derive_written = derive_written_buffers(manifest);

    let max_tokens =
        ctx.total_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max).unwrap_or_else(|| {
            manifest
                .programs
                .values()
                .filter_map(|p| p.step)
                .map(|s| match s.tokens_per_seq {
                    TokensPerSeq::Fixed(k) => s.max_seqs.saturating_mul(k),
                    TokensPerSeq::Var(_) => s.max_seqs.max(1),
                })
                .max()
                .unwrap_or(1)
        });
    let max_seqs = ctx
        .num_seqs_vars
        .first()
        .and_then(|v| manifest.vars.get(*v))
        .map(|v| v.max)
        .into_iter()
        .chain(manifest.programs.values().filter_map(|p| p.step.map(|s| s.max_seqs)))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_spec_k = manifest
        .programs
        .values()
        .filter_map(|p| p.step.and_then(|s| s.tokens_per_seq.fixed()))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_out_tokens_req = manifest
        .programs
        .values()
        .filter_map(|p| p.step)
        .map(|s| match s.tokens_per_seq {
            TokensPerSeq::Fixed(k) => s.max_seqs.saturating_mul(k),
            TokensPerSeq::Var(_) => s.max_seqs,
        })
        .max()
        .unwrap_or(max_seqs)
        .max(1);
    let has_prefill = manifest.programs.values().any(|p| p.step.is_some_and(|s| s.tokens_per_seq.is_var()));
    let num_media_max = ctx.num_media_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);
    let media_tokens_max = ctx.media_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);

    for (name, buf) in &manifest.buffers {
        let loc = format!("buffers.{name}");
        let arena_spec = manifest.arenas.get(&buf.arena);
        if arena_spec.is_some() {
            ctx.used.arenas.insert(buf.arena.clone());
        } else {
            ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown arena `{}`", buf.arena));
        }

        if let Some(oa) = &buf.overflow_arena {
            if let Some(oa_spec) = manifest.arenas.get(oa) {
                ctx.used.arenas.insert(oa.clone());
                if oa == &buf.arena {
                    ctx.report.push("E01_OVERFLOW_ARENA", &loc, "overflow_arena must differ from primary arena");
                }
                if oa_spec.tier() != ArenaTier::NvmeDirect {
                    ctx.report.push(
                        "E01_OVERFLOW_ARENA",
                        &loc,
                        format!("overflow_arena `{oa}` must have tier `nvme_direct`, found `{}`", oa_spec.tier()),
                    );
                }
                if let Some(primary) = arena_spec {
                    match primary {
                        Arena::HostPinned { respect_ram_budget: true, .. } => {}
                        Arena::HostPinned { respect_ram_budget: false, .. } => {
                            ctx.report.push(
                                "E01_OVERFLOW_ARENA",
                                &loc,
                                format!(
                                    "buffer `{name}` with `overflow_arena` requires primary `host_pinned` arena `{}` to set `respect_ram_budget: true`",
                                    buf.arena
                                ),
                            );
                        }
                        other => {
                            ctx.report.push(
                                "E01_OVERFLOW_ARENA",
                                &loc,
                                format!(
                                    "buffer with `overflow_arena` must have primary arena tier `host_pinned`, found `{}`",
                                    other.tier()
                                ),
                            );
                        }
                    }
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown overflow_arena `{oa}`"));
            }
        }

        if buf.reset_before_exec.is_some() {
            if let Some(aspec) = arena_spec {
                if aspec.tier() != ArenaTier::HostMapped {
                    ctx.report.push(
                        "E01_RESET_BEFORE_EXEC_ARENA",
                        &loc,
                        format!(
                            "`reset_before_exec` is only supported on `host_mapped` buffers, found `{}` arena `{}`",
                            aspec.tier(),
                            buf.arena
                        ),
                    );
                }
            }
        }

        if buf.preserve_on_reset && buf.kind != BufferKind::Carry {
            ctx.report.push(
                "E01_PRESERVE_ON_RESET",
                &loc,
                format!("`preserve_on_reset: true` is only valid on `carry` buffers, found `{}`", buf.kind),
            );
        }

        for dim in &buf.shape {
            ctx.used.mark_dim(dim, manifest);
        }
        if let Err(err) = resolve_buffer_bytes(buf, &env_min) {
            ctx.report.push("E01_BUFFER_SIZE", &loc, format!("invalid shape or overflow at lower bounds: {err}"));
        }
        match resolve_buffer_bytes(buf, &env_max) {
            Ok(bytes) => {
                ctx.buffer_max_bytes.insert(name.clone(), bytes);
            }
            Err(err) => {
                ctx.report.push("E01_BUFFER_SIZE", &loc, format!("invalid shape or overflow at upper bounds: {err}"));
            }
        }

        if let Some(align) = buf.align {
            if align == 0 || !align.is_power_of_two() {
                ctx.report.push("E01_BUFFER_ALIGN", &loc, format!("align ({align}) must be a power of two >= 1"));
            }
        }
        if let Some(Arena::NvmeDirect { align_bytes, .. }) = arena_spec {
            let min_align = (*align_bytes).max(KEW_ALIGN_BYTES);
            if buf.align.is_some_and(|a| a < min_align) {
                ctx.report.push("E01_NVME_ALIGN", &loc, format!("nvme_direct buffer align must be >= {min_align}"));
            }
        }

        // Fill validation (kind, dtype, arena, rank & capacity at min/max)
        if let Some(fill) = buf.fill {
            let allowed_kinds = fill.allowed_buffer_kinds();
            if !allowed_kinds.contains(&buf.kind) {
                ctx.report.push(
                    "E01_FILL_KIND",
                    &loc,
                    format!("fill `{fill}` requires buffer kind in {:?}, found `{}`", allowed_kinds, buf.kind),
                );
            }
            if !fill.allowed_dtypes().contains(&buf.dtype) {
                ctx.report.push(
                    "E01_FILL_DTYPE",
                    &loc,
                    format!(
                        "fill `{fill}` does not allow dtype `{}` (allowed: {:?})",
                        buf.dtype,
                        fill.allowed_dtypes()
                    ),
                );
            }
            if arena_spec.is_some_and(|a| a.tier() == ArenaTier::NvmeDirect) || buf.overflow_arena.is_some() {
                ctx.report.push(
                    "E01_FILL_ARENA",
                    &loc,
                    format!("fill `{fill}` buffer `{name}` cannot reside in or overflow to `nvme_direct`"),
                );
            }
            if fill == Fill::StateCapacity {
                let cap_state = buf.domain.as_ref().and_then(|d| d.capacity_of.as_deref());
                if cap_state.is_none() {
                    ctx.report.push(
                        "E01_FILL_STATE_CAP",
                        &loc,
                        "fill `state_capacity` requires `domain.capacity_of` referencing a state",
                    );
                }
            }
            verify_fill_shape(
                fill,
                buf,
                manifest,
                &ctx.total_tokens_vars,
                max_tokens.max(1),
                max_seqs,
                max_spec_k,
                max_out_tokens_req,
                has_prefill,
                num_media_max,
                media_tokens_max,
                &env_min_alloc,
                &env_max,
                &loc,
                &mut ctx.report,
            );
        }

        // Domain validation
        if let Some(dom) = &buf.domain {
            verify_buffer_domain(buf, dom, manifest, &env_min, &env_max, &mut ctx.used, &loc, &mut ctx.report);
        }

        // Bind validation
        if !buf.bind.is_empty() && !matches!(buf.kind, BufferKind::Weight | BufferKind::Source) {
            ctx.report.push(
                "E01_BIND_KIND",
                &loc,
                format!("`bind` is only valid on `weight` or `source` buffers, found `{}`", buf.kind),
            );
        }
        if buf.bind.is_empty() {
            if buf.kind == BufferKind::Weight && !derive_written.contains(name.as_str()) {
                ctx.report.push(
                    "E01_UNBOUND_WEIGHT",
                    &loc,
                    format!(
                        "weight buffer `{name}` has empty `bind: []` and is not written by any `derive: true` program"
                    ),
                );
            } else if buf.kind == BufferKind::Source {
                ctx.report.push(
                    "E01_UNBOUND_WEIGHT",
                    &loc,
                    format!("source buffer `{name}` must declare non-empty `bind`"),
                );
            }
        }
        for (bi, entry) in buf.bind.iter().enumerate() {
            verify_bind_entry(entry, &format!("{loc}.bind[{bi}]"), &mut ctx.report);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_fill_shape(
    fill: Fill,
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
    max_tokens: u64,
    max_seqs: u64,
    max_spec_k: u64,
    max_out_tokens_req: u64,
    has_prefill: bool,
    num_media_max: Option<u64>,
    media_tokens_max: Option<u64>,
    env_min_alloc: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) {
    let eval_1d_min_cap = |min_required: u64, role_label: &str, rep: &mut VerifyReport| {
        if buf.shape.len() != 1 {
            rep.push(
                "E01_FILL_SHAPE",
                loc,
                format!("fill `{role_label}` requires a 1D shape (found {}D)", buf.shape.len()),
            );
            return;
        }
        if let Ok(lo) = buf.shape[0].eval(env_min_alloc) {
            if lo < min_required {
                rep.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!(
                        "fill `{role_label}` minimum allocated length ({lo}) is smaller than required capacity ({min_required})"
                    ),
                );
            }
        }
        if let Ok(hi) = buf.shape[0].eval(env_max) {
            if hi < min_required {
                rep.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!(
                        "fill `{role_label}` maximum allocated length ({hi}) is smaller than required capacity ({min_required})"
                    ),
                );
            }
        }
    };

    // Accepts `[1]` (scalar broadcast) OR `[>= min_required]` (per-sequence / batched vector).
    let eval_1d_scalar_or_min_cap = |min_required: u64, role_label: &str, rep: &mut VerifyReport| {
        if buf.shape.len() != 1 {
            rep.push(
                "E01_FILL_SHAPE",
                loc,
                format!("fill `{role_label}` requires a 1D shape (found {}D)", buf.shape.len()),
            );
            return;
        }
        for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
            if let Ok(len) = buf.shape[0].eval(env) {
                if len != 1 && len < min_required {
                    rep.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!("fill `{role_label}` {tag} allocated length ({len}) must be 1 or >= {min_required}"),
                    );
                }
            }
        }
    };

    match fill {
        Fill::InputTokens => {
            let min_req = if has_prefill { max_tokens } else { max_seqs };
            eval_1d_min_cap(min_req, "input_tokens", report);
        }
        Fill::Position => {
            verify_position_fill_shape(
                buf,
                manifest,
                total_tokens_vars,
                max_tokens,
                env_min_alloc,
                env_max,
                loc,
                report,
            );
        }
        Fill::Valid => {
            eval_1d_min_cap(max_tokens, "valid", report);
        }
        Fill::Slot => {
            eval_1d_min_cap(max_seqs, "slot", report);
        }
        Fill::SeqLen => {
            eval_1d_min_cap(max_seqs, "seq_len", report);
        }
        Fill::CuSeqlens => {
            eval_1d_min_cap(max_seqs.saturating_add(1), "cu_seqlens", report);
        }
        Fill::Temperature => {
            eval_1d_scalar_or_min_cap(max_seqs, "temperature", report);
        }
        Fill::TopK => {
            eval_1d_scalar_or_min_cap(max_seqs, "top_k", report);
        }
        Fill::TopP => {
            eval_1d_scalar_or_min_cap(max_seqs, "top_p", report);
        }
        Fill::MinP => {
            eval_1d_scalar_or_min_cap(max_seqs, "min_p", report);
        }
        Fill::Seed => {
            eval_1d_scalar_or_min_cap(max_seqs, "seed", report);
        }
        Fill::StateCapacity => {
            eval_1d_min_cap(1, "state_capacity", report);
        }
        Fill::OffloadPolicy => {
            eval_1d_min_cap(2, "offload_policy", report);
        }
        Fill::AcceptedCount => {
            eval_1d_scalar_or_min_cap(max_seqs, "accepted_count", report);
        }
        Fill::OutputTokens => match buf.shape.as_slice() {
            [d0] => {
                for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                    if let Ok(len) = d0.eval(env) {
                        if len != 1 && len < max_out_tokens_req {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "1D fill `output_tokens` {tag} length ({len}) must be 1 or >= max step tokens ({max_out_tokens_req})"
                                ),
                            );
                        }
                    }
                }
            }
            [d0, d1] => {
                for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                    if let Ok(s) = d0.eval(env) {
                        if s != 1 && s < max_seqs {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "2D fill `output_tokens` axis 0 {tag} ({s}) must be 1 or >= max_seqs ({max_seqs})"
                                ),
                            );
                        }
                    }
                    if let Ok(k) = d1.eval(env) {
                        if k < max_spec_k {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "2D fill `output_tokens` axis 1 {tag} ({k}) is smaller than max tokens_per_seq ({max_spec_k})"
                                ),
                            );
                        }
                    }
                }
            }
            _ => report.push(
                "E01_FILL_SHAPE",
                loc,
                format!("fill `output_tokens` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
            ),
        },
        Fill::Logits => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!(
                        "fill `logits` requires a 1D `[VOCAB]` or 2D `[rows, VOCAB]` shape (found {}D)",
                        buf.shape.len()
                    ),
                );
                return;
            }
            let last_dim = buf.shape.last().expect("checked non-empty");
            if let Dim::Ident(id) = last_dim {
                if manifest.vars.contains_key(id) {
                    report.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!("fill `logits` last dimension (`VOCAB`) cannot be dynamic var `{id}`"),
                    );
                }
            }
            for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                if let Ok(v) = last_dim.eval(env) {
                    if v == 0 {
                        report.push("E01_FILL_SHAPE", loc, format!("fill `logits` {tag} vocab size must be >= 1"));
                    }
                }
                if buf.shape.len() == 2 {
                    if let Ok(rows) = buf.shape[0].eval(env) {
                        if rows == 0 {
                            report.push("E01_FILL_SHAPE", loc, format!("2D fill `logits` {tag} rows must be >= 1"));
                        }
                    }
                }
            }
        }
        Fill::NgramIds => {
            verify_ngram_ids_fill_shape(
                buf,
                manifest,
                total_tokens_vars,
                max_tokens,
                env_min_alloc,
                env_max,
                loc,
                report,
            );
        }
        Fill::CacheSlotOwner => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `cache_slot_owner` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
                );
            }
        }
        Fill::PageTable => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `page_table` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
                );
                return;
            }
            for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                if let Ok(cap) = buf.shape[0].eval(env) {
                    if cap < max_seqs {
                        report.push(
                            "E01_FILL_SHAPE",
                            loc,
                            format!(
                                "fill `page_table` axis 0 {tag} ({cap}) is smaller than required num_seqs capacity ({max_seqs})"
                            ),
                        );
                    }
                }
            }
        }
        Fill::LineTable => {
            eval_1d_min_cap(max_seqs, "line_table", report);
        }
        Fill::TokenToSeq => {
            eval_1d_min_cap(max_tokens, "token_to_seq", report);
        }
        Fill::MediaPixels => {
            if buf.shape.is_empty() || buf.shape.len() > 4 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `media_pixels` requires a 1D..=4D shape (found {}D)", buf.shape.len()),
                );
            }
        }
        Fill::MediaGrid => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `media_grid` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
                );
                return;
            }
            let min_req = num_media_max.unwrap_or(1).max(1);
            for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                if let Ok(cap) = buf.shape[0].eval(env) {
                    if cap < min_req {
                        report.push(
                            "E01_FILL_SHAPE",
                            loc,
                            format!("fill `media_grid` axis 0 {tag} ({cap}) is smaller than num_media max ({min_req})"),
                        );
                    }
                }
            }
        }
        Fill::MediaEmbeds => {
            if buf.shape.is_empty() || buf.shape.len() > 3 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `media_embeds` requires a 1D..=3D shape (found {}D)", buf.shape.len()),
                );
                return;
            }
            if let Some(mt_max) = media_tokens_max {
                for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                    let elems =
                        buf.shape.iter().try_fold(1u64, |acc, d| d.eval(env).ok().and_then(|v| acc.checked_mul(v)));
                    if let Some(total) = elems {
                        if total < mt_max {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "fill `media_embeds` {tag} element count ({total}) is smaller than media_tokens max ({mt_max})"
                                ),
                            );
                        }
                    }
                }
            }
        }
        Fill::MediaMask => {
            eval_1d_min_cap(max_tokens, "media_mask", report);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_position_fill_shape(
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
    max_tokens: u64,
    env_min_alloc: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) {
    if buf.shape.is_empty() || buf.shape.len() > 2 {
        report.push(
            "E01_FILL_SHAPE",
            loc,
            format!(
                "fill `position` requires a 1D `[total_tokens]` or 2D `[W, total_tokens]` shape (found {}D)",
                buf.shape.len()
            ),
        );
        return;
    }
    if buf.shape.len() == 1 {
        if let Dim::Ident(id) = &buf.shape[0] {
            if manifest.vars.contains_key(id) && !total_tokens_vars.contains(&id.as_str()) {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("1D fill `position` var `{id}` must have role `total_tokens`"),
                );
            }
        }
        for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
            if let Ok(n) = buf.shape[0].eval(env) {
                if n < max_tokens {
                    report.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!(
                            "1D fill `position` {tag} length ({n}) is smaller than total_tokens max ({max_tokens})"
                        ),
                    );
                }
            }
        }
    } else {
        // Axis 0 MUST be a static constant W >= 2 (use 1D `[total_tokens]` for single-axis positions).
        let axis0_val = match &buf.shape[0] {
            Dim::Const(w) => Some(*w),
            Dim::Ident(id) => manifest.constants.get(id).and_then(|c| c.as_u64()),
            Dim::Calib { .. } => None,
        };
        if !axis0_val.is_some_and(|w| w >= 2) {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `position` must have shape `[W, total_tokens]` where axis 0 is a static constant `W >= 2`",
            );
        }
        // Axis 1 MUST match the `total_tokens` var or a static constant count >= max_tokens.
        let axis1_ok = match &buf.shape[1] {
            Dim::Const(n) => *n >= max_tokens,
            Dim::Ident(id) => {
                if manifest.vars.contains_key(id) {
                    total_tokens_vars.contains(&id.as_str())
                } else {
                    manifest.constants.get(id).and_then(|c| c.as_u64()).is_some_and(|n| n >= max_tokens)
                }
            }
            Dim::Calib { .. } => false,
        };
        if !axis1_ok {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                format!(
                    "2D fill `position` must have shape `[W, total_tokens]` where axis 1 matches the `total_tokens` var or a static count >= {max_tokens}"
                ),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_ngram_ids_fill_shape(
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
    max_tokens: u64,
    env_min_alloc: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) {
    if buf.shape.is_empty() || buf.shape.len() > 2 {
        report.push(
            "E01_FILL_SHAPE",
            loc,
            format!(
                "fill `ngram_ids` requires a 1D `[N]` (when total_tokens max == 1) or 2D `[total_tokens, N]` shape (found {}D)",
                buf.shape.len()
            ),
        );
        return;
    }

    let dim_is_pos_const = |dim: &Dim| -> Option<u64> {
        match dim {
            Dim::Const(v) if *v >= 1 => Some(*v),
            Dim::Ident(id) => manifest.constants.get(id).and_then(|c| c.as_u64()).filter(|&v| v >= 1),
            _ => None,
        }
    };

    if buf.shape.len() == 1 {
        if max_tokens > 1 {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                format!(
                    "1D fill `ngram_ids` shape `[N]` is only valid when `total_tokens` max == 1 (found max {max_tokens}; use `[total_tokens, N]`)"
                ),
            );
        }
        if dim_is_pos_const(&buf.shape[0]).is_none() {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "1D fill `ngram_ids` shape `[N]` requires axis 0 to be a static constant `N >= 1`",
            );
        }
    } else {
        // 2D shape MUST be `[total_tokens, N]`.
        let axis0_ok = match &buf.shape[0] {
            Dim::Const(n) => *n >= max_tokens.max(1),
            Dim::Ident(id) => {
                if manifest.vars.contains_key(id) {
                    total_tokens_vars.contains(&id.as_str())
                } else {
                    manifest.constants.get(id).and_then(|c| c.as_u64()).is_some_and(|n| n >= max_tokens.max(1))
                }
            }
            Dim::Calib { .. } => false,
        };
        if !axis0_ok {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `ngram_ids` must have shape `[total_tokens, N]` where axis 0 matches the `total_tokens` var or a static count >= total_tokens.max",
            );
        }
        if dim_is_pos_const(&buf.shape[1]).is_none() {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `ngram_ids` must have shape `[total_tokens, N]` where axis 1 is a static constant `N >= 1`",
            );
        }
        for env in [env_min_alloc, env_max] {
            if let Ok(rows) = buf.shape[0].eval(env) {
                if rows < max_tokens {
                    report.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!("2D fill `ngram_ids` rows ({rows}) is smaller than total_tokens max ({max_tokens})"),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_buffer_domain(
    buf: &BufferSpec,
    dom: &Domain,
    manifest: &Manifest,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    used: &mut UsageTracker,
    loc: &str,
    report: &mut VerifyReport,
) {
    if let Some(st_name) = &dom.capacity_of {
        if buf.fill != Some(Fill::StateCapacity) {
            report.push(
                "E01_DOMAIN_CAPACITY_OF",
                loc,
                format!("domain.capacity_of (`{st_name}`) is only valid on buffers with `fill: \"state_capacity\"`"),
            );
        }
        if manifest.states.contains_key(st_name) {
            used.states.insert(st_name.clone());
        } else {
            report.push("E01_DOMAIN_REF", loc, format!("domain.capacity_of references unknown state `{st_name}`"));
        }
    }
    if let Some(target) = &dom.index_into {
        if !buf.dtype.is_integer() || buf.dtype.is_sub_byte() {
            report.push(
                "E01_DOMAIN_DTYPE",
                loc,
                format!("domain.index_into requires a byte-addressable integer buffer dtype, found `{}`", buf.dtype),
            );
        }
        if manifest.buffers.contains_key(target) {
            used.buffers.insert(target.clone());
        } else if manifest.states.contains_key(target) {
            used.states.insert(target.clone());
        } else {
            report.push("E01_DOMAIN_REF", loc, format!("domain.index_into references unknown buffer/state `{target}`"));
        }
    }
    if let Some(0) = dom.stride {
        report.push("E01_DOMAIN_STRIDE", loc, "domain.stride must be >= 1");
    }

    let mark_bound = |b: &Bound, used: &mut UsageTracker| {
        if let Bound::Expr(e) = b {
            used.mark_expr(e, manifest);
        }
    };
    if let Some(b) = &dom.min {
        mark_bound(b, used);
    }
    if let Some(b) = &dom.max {
        mark_bound(b, used);
    }

    let eval_bound = |b: &Bound, env: &EvalEnv<'_>, tag: &str, rep: &mut VerifyReport| -> Option<ConstValue> {
        match b.eval(env) {
            Ok(ConstValue::Float(v)) if !v.is_finite() => {
                rep.push("E01_DOMAIN_BOUND", loc, format!("domain {tag} bound must be finite"));
                None
            }
            Ok(val) => Some(val),
            Err(err) => {
                rep.push("E01_DOMAIN_BOUND", loc, format!("domain {tag} bound expr error: {err}"));
                None
            }
        }
    };

    let lo_min = dom.min.as_ref().and_then(|b| eval_bound(b, env_min, "min (lower)", report));
    let lo_max = dom.min.as_ref().and_then(|b| eval_bound(b, env_max, "min (upper)", report));
    let hi_min = dom.max.as_ref().and_then(|b| eval_bound(b, env_min, "max (lower)", report));
    let hi_max = dom.max.as_ref().and_then(|b| eval_bound(b, env_max, "max (upper)", report));

    if let (Some(l), Some(h)) = (lo_min, hi_min) {
        if l.cmp_num(h) == Some(std::cmp::Ordering::Greater) {
            report.push("E01_DOMAIN_RANGE", loc, format!("domain min ({l}) exceeds max ({h}) at lower bounds"));
        }
    }
    if let (Some(l), Some(h)) = (lo_max, hi_max) {
        if l.cmp_num(h) == Some(std::cmp::Ordering::Greater) {
            report.push("E01_DOMAIN_RANGE", loc, format!("domain min ({l}) exceeds max ({h}) at upper bounds"));
        }
    }
}

fn verify_bind_entry(entry: &BindEntry, loc: &str, report: &mut VerifyReport) {
    match entry {
        BindEntry::Tensor(t) => {
            if t.trim().is_empty() {
                report.push("E01_BIND_EMPTY", loc, "bound tensor name must not be empty");
            }
        }
        BindEntry::Segment(seg) => {
            if seg.tensor.trim().is_empty() {
                report.push("E01_BIND_EMPTY", loc, "bound tensor name must not be empty");
            }
            if let Some([r0, r1]) = seg.rows {
                if r0 >= r1 {
                    report.push("E01_BIND_RANGE", loc, format!("invalid row range [{r0}, {r1})"));
                }
            }
            if let Some([c0, c1]) = seg.cols {
                if c0 >= c1 {
                    report.push("E01_BIND_RANGE", loc, format!("invalid col range [{c0}, {c1})"));
                }
            }
            if let Some(inter) = &seg.interleave {
                if inter.with.trim().is_empty() || inter.rows == 0 {
                    report.push(
                        "E01_BIND_INTERLEAVE",
                        loc,
                        "interleave requires non-empty `with` tensor and rows >= 1",
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1d: Modules
// ---------------------------------------------------------------------------

fn verify_rule1_modules(ctx: &mut VerifyCtx<'_>) {
    for (name, mspec) in &ctx.manifest.modules {
        let loc = format!("modules.{name}");
        if let Err(msg) = validate_relative_artifact_path(&mspec.source) {
            ctx.report.push("E01_MODULE_SOURCE", &loc, msg);
        }
        if !is_valid_sha256_hex(&mspec.sha256) {
            ctx.report.push(
                "E01_MODULE_SHA256",
                &loc,
                format!("module sha256 `{}` must be 64 hex characters", mspec.sha256),
            );
        }
        for (arch, arch_src) in &mspec.arch_sources {
            let aloc = format!("{loc}.arch_sources.{arch}");
            if arch.trim().is_empty() {
                ctx.report.push("E01_MODULE_ARCH", &aloc, "arch_sources key must not be empty");
            }
            if let Err(msg) = validate_relative_artifact_path(&arch_src.source) {
                ctx.report.push("E01_MODULE_SOURCE", &aloc, msg);
            }
            if !is_valid_sha256_hex(&arch_src.sha256) {
                ctx.report.push(
                    "E01_MODULE_SHA256",
                    &aloc,
                    format!("arch module sha256 `{}` must be 64 hex characters", arch_src.sha256),
                );
            }
        }
        if mspec.target == ModuleTarget::TvmFfi {
            ctx.report.push(
                "E01_UNSUPPORTED_TARGET",
                &loc,
                "module target `tvm_ffi` is not supported in this runtime version",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1e + Rule 2a: Ops (params, scratch, launches, HW limits, static arena check)
// ---------------------------------------------------------------------------

fn verify_rule1_and_2_ops(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let (max_shared_mem, unrecognized_sm) = effective_max_shared_mem(ctx.machine);
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };

    for (op_name, op) in &manifest.ops {
        let loc = format!("ops.{op_name}");
        if op.implementation.launches.is_empty() {
            ctx.report.push("E01_OP_NO_LAUNCHES", &loc, "op must have at least one launch");
        }

        for (pi, p) in op.params.iter().enumerate() {
            if let Some(a) = p.arena() {
                if manifest.arenas.contains_key(a) {
                    ctx.used.arenas.insert(a.to_string());
                } else if parse_arena_tier_name(a).is_none() {
                    ctx.report.push(
                        "E01_UNKNOWN_ARENA",
                        format!("{loc}.params[{pi}]"),
                        format!("unknown arena or tier `@{a}`"),
                    );
                }
            }
        }

        let mut used_scratches: BTreeSet<String> = BTreeSet::new();
        for (sname, sspec) in &op.scratch {
            let sloc = format!("{loc}.scratch.{sname}");
            if let Some(a) = &sspec.arena {
                if let Some(aspec) = manifest.arenas.get(a) {
                    ctx.used.arenas.insert(a.clone());
                    if aspec.tier() == ArenaTier::NvmeDirect {
                        ctx.report.push(
                            "E02_ARENA_ISOLATION",
                            &sloc,
                            format!("op scratch `{sname}` cannot reside in `nvme_direct` arena `{a}`"),
                        );
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_ARENA", &sloc, format!("unknown scratch arena `{a}`"));
                }
            }
            for dim in &sspec.shape {
                ctx.used.mark_dim(dim, manifest);
            }
            if let Err(err) = resolve_scratch_bytes(sspec, &env_min) {
                ctx.report.push(
                    "E01_SCRATCH_SIZE",
                    &sloc,
                    format!("invalid scratch shape or overflow at lower bounds: {err}"),
                );
            }
            if let Err(err) = resolve_scratch_bytes(sspec, &env_max) {
                ctx.report.push(
                    "E01_SCRATCH_SIZE",
                    &sloc,
                    format!("invalid scratch shape or overflow at upper bounds: {err}"),
                );
            }
            if let Some(al) = sspec.align {
                if al == 0 || !al.is_power_of_two() {
                    ctx.report.push("E01_SCRATCH_ALIGN", &sloc, "scratch align must be power of two >= 1");
                }
            }
        }

        for (li, launch) in op.implementation.launches.iter().enumerate() {
            let lloc = format!("{loc}.impl.launches[{li}]");
            verify_op_launch(
                manifest,
                ctx.machine,
                op,
                launch,
                max_shared_mem,
                unrecognized_sm,
                &ctx.vars_min,
                &ctx.vars_max,
                &ctx.calib_min,
                &ctx.calib_max,
                &loc,
                &lloc,
                &mut ctx.used,
                &mut used_scratches,
                &mut ctx.report,
            );
        }

        for sname in op.scratch.keys() {
            if !used_scratches.contains(sname) {
                ctx.report.push(
                    "E01_UNUSED_SCRATCH",
                    format!("{loc}.scratch.{sname}"),
                    "declared op scratch is never referenced by any launch",
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_op_launch(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    op: &OpSpec,
    launch: &Launch,
    max_shared_mem: u64,
    unrecognized_sm: Option<&str>,
    vars_min_base: &BTreeMap<String, u64>,
    vars_max_base: &BTreeMap<String, u64>,
    calib_min: &BTreeMap<String, ConstValue>,
    calib_max: &BTreeMap<String, ConstValue>,
    op_loc: &str,
    lloc: &str,
    used: &mut UsageTracker,
    used_scratches: &mut BTreeSet<String>,
    report: &mut VerifyReport,
) {
    let (lparams_opt, when_opt, largs_opt) = match launch {
        Launch::Module(m) => (m.params.as_ref(), m.when.as_ref(), m.args.as_ref()),
        Launch::Builtin(b) => (b.params.as_ref(), b.when.as_ref(), b.args.as_ref()),
    };

    if let Some(lparams) = lparams_opt {
        for (pi, p) in lparams.iter().enumerate() {
            if let Some(a) = p.arena() {
                if manifest.arenas.contains_key(a) {
                    used.arenas.insert(a.to_string());
                } else if parse_arena_tier_name(a).is_none() {
                    report.push(
                        "E01_UNKNOWN_ARENA",
                        format!("{lloc}.params[{pi}]"),
                        format!("unknown arena or tier `@{a}`"),
                    );
                }
            }
        }
    }

    let mut narrowed_min = vars_min_base.clone();
    let mut narrowed_max = vars_max_base.clone();
    if let Some(w) = when_opt {
        if let Some(vspec) = manifest.vars.get(&w.var) {
            used.vars.insert(w.var.clone());
            if let Some(0) = w.max {
                report.push("E01_WHEN_RANGE", lloc, format!("when.max on var `{}` must be >= 1", w.var));
            }
            if let (Some(lo), Some(hi)) = (w.min, w.max) {
                if lo > hi {
                    report.push("E01_WHEN_RANGE", lloc, format!("when.min ({lo}) > when.max ({hi})"));
                }
            }
            if let Some(lo) = w.min {
                if lo > vspec.max {
                    report.push(
                        "E01_WHEN_RANGE",
                        lloc,
                        format!("when.min ({lo}) exceeds var `{}` max ({})", w.var, vspec.max),
                    );
                }
            }
            let eff_lo = w.min.unwrap_or(1).max(1);
            let eff_hi = w.max.unwrap_or(vspec.max).min(vspec.max);
            if eff_lo <= eff_hi && eff_lo <= vspec.max {
                narrowed_min.insert(w.var.clone(), eff_lo);
                narrowed_max.insert(w.var.clone(), eff_hi);
            }
        } else {
            report.push("E01_UNKNOWN_VAR", lloc, format!("when references unknown var `{}`", w.var));
        }
    }

    let env_min = EvalEnv { constants: &manifest.constants, vars: &narrowed_min, calib: calib_min };
    let env_max = EvalEnv { constants: &manifest.constants, vars: &narrowed_max, calib: calib_max };

    let (is_builtin, module_target) = match launch {
        Launch::Module(m) => {
            let tgt = manifest.modules.get(&m.module).map(|ms| ms.target);
            verify_module_launch(
                manifest,
                op,
                m,
                max_shared_mem,
                unrecognized_sm,
                &env_min,
                &env_max,
                op_loc,
                lloc,
                used,
                report,
            );
            (false, tgt)
        }
        Launch::Builtin(b) => {
            verify_builtin_launch(manifest, op, b, &env_min, &env_max, lloc, report);
            (true, None)
        }
    };

    if let Some(largs) = largs_opt {
        verify_launch_args(
            manifest,
            machine,
            op,
            lparams_opt,
            largs,
            is_builtin,
            module_target,
            &env_min,
            &env_max,
            lloc,
            used,
            used_scratches,
            report,
        );
    } else if let Some(lp) = lparams_opt {
        // Symmetric `ml.args: None, ml.params: Some` check:
        // When `args` is omitted, runtime forwards `op.params` 1:1 into the launch ABI, so
        // `op.params` and `ml.params` must match exactly in arity and per-slot ABI width/type.
        if op.params.len() != lp.len() {
            report.push(
                "E01_LAUNCH_ARITY",
                lloc,
                format!(
                    "launch omits `args` (forwarding {} op params) but declares {} launch params",
                    op.params.len(),
                    lp.len()
                ),
            );
        }
        for (pi, (op_p, lp_p)) in op.params.iter().zip(lp.iter()).enumerate() {
            verify_param_to_launch_param(manifest, op_p, lp_p, true, &format!("{lloc}.params[{pi}]"), report);
        }
    }
}

fn scalar_param_widening_compat(src: ScalarType, dst: ScalarType, exact_width: bool) -> bool {
    if exact_width && src.bytes() != dst.bytes() {
        return false;
    }
    if src == dst {
        return true;
    }
    if exact_width {
        return false;
    }
    matches!(
        (src, dst),
        (ScalarType::U8, ScalarType::U32 | ScalarType::I32 | ScalarType::U64 | ScalarType::I64)
            | (ScalarType::I8, ScalarType::I32 | ScalarType::I64)
            | (ScalarType::U32, ScalarType::U64 | ScalarType::I64)
            | (ScalarType::I32, ScalarType::I64)
    )
}

fn verify_param_to_launch_param(
    manifest: &Manifest,
    op_param: &ParamType,
    launch_param: &ParamType,
    exact_width: bool,
    loc: &str,
    report: &mut VerifyReport,
) {
    match (op_param, launch_param) {
        (
            ParamType::Buf { dir: op_dir, dtype: op_dt, arena: op_arena },
            ParamType::Buf { dir: lp_dir, dtype: lp_dt, arena: lp_arena },
        ) => {
            if op_dt != lp_dt {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("op param buffer<{op_dt}> is incompatible with launch param buffer<{lp_dt}>"),
                );
            }
            if matches!(lp_dir, Dir::Out | Dir::InOut) && *op_dir == Dir::In {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("read-only `in` op param cannot bind to writable `{lp_dir}` launch param"),
                );
            }
            if let (Some(oa), Some(la)) = (op_arena.as_deref(), lp_arena.as_deref()) {
                if manifest.arenas.contains_key(oa) && !arena_matches_constraint(manifest, oa, la) {
                    report.push(
                        "E02_ARENA_MISMATCH",
                        loc,
                        format!("op param arena `@{oa}` does not satisfy launch param constraint `@{la}`"),
                    );
                } else if let (Some(ot), Some(lt)) = (parse_arena_tier_name(oa), parse_arena_tier_name(la)) {
                    if ot != lt {
                        report.push(
                            "E02_ARENA_MISMATCH",
                            loc,
                            format!("op param tier `@{oa}` does not match launch param tier `@{la}`"),
                        );
                    }
                }
            }
        }
        (ParamType::State { dir: op_dir, arena: op_arena }, ParamType::State { dir: lp_dir, arena: lp_arena }) => {
            if matches!(lp_dir, Dir::Out | Dir::InOut) && *op_dir == Dir::In {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("read-only `in` state param cannot bind to writable `{lp_dir}` launch param"),
                );
            }
            if let (Some(oa), Some(la)) = (op_arena.as_deref(), lp_arena.as_deref()) {
                if manifest.arenas.contains_key(oa) && !arena_matches_constraint(manifest, oa, la) {
                    report.push(
                        "E02_ARENA_MISMATCH",
                        loc,
                        format!("op state param arena `@{oa}` does not satisfy launch param constraint `@{la}`"),
                    );
                } else if let (Some(ot), Some(lt)) = (parse_arena_tier_name(oa), parse_arena_tier_name(la)) {
                    if ot != lt {
                        report.push(
                            "E02_ARENA_MISMATCH",
                            loc,
                            format!("op state param tier `@{oa}` does not match launch param tier `@{la}`"),
                        );
                    }
                }
            }
        }
        (ParamType::Scalar(op_st), ParamType::Scalar(lp_st)) => {
            if !scalar_param_widening_compat(*op_st, *lp_st, exact_width) {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!(
                        "op scalar param `{op_st}` ({}B) is incompatible with launch param `{lp_st}` ({}B)",
                        op_st.bytes(),
                        lp_st.bytes()
                    ),
                );
            }
        }
        (ParamType::Bytes(a), ParamType::Bytes(b)) => {
            if a != b {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("op param `bytes<{a}>` does not match launch param `bytes<{b}>`"),
                );
            }
        }
        _ => {
            report.push(
                "E01_LAUNCH_ARG_TYPE",
                loc,
                format!("op param `{op_param}` is incompatible with launch param `{launch_param}`"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_module_launch(
    manifest: &Manifest,
    op: &OpSpec,
    m: &ModuleLaunch,
    max_shared_mem: u64,
    unrecognized_sm: Option<&str>,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    op_loc: &str,
    lloc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if m.entry.trim().is_empty() {
        report.push("E01_LAUNCH_ENTRY", lloc, "module launch entry must not be empty");
    }
    let target = manifest.modules.get(&m.module).map(|ms| ms.target);
    if target.is_some() {
        used.modules.insert(m.module.clone());
    } else {
        report.push("E01_UNKNOWN_MODULE", lloc, format!("unknown module `{}`", m.module));
    }

    match target {
        Some(ModuleTarget::Cubin | ModuleTarget::Hsaco | ModuleTarget::Metallib) => {
            match &m.grid {
                None => report.push("E01_LAUNCH_GRID", lloc, "GPU module launch must specify `grid`"),
                Some(grid) => {
                    let limits = [MAX_GRID_X, MAX_GRID_YZ, MAX_GRID_YZ];
                    for (axis, (gexpr, &lim)) in grid.iter().zip(&limits).enumerate() {
                        used.mark_expr(gexpr, manifest);
                        match gexpr.eval(env_min) {
                            Ok(v) if v == 0 || v > lim => report.push(
                                "E01_GRID_LIMIT",
                                lloc,
                                format!("grid[{axis}] lower bound {v} outside [1, {lim}]"),
                            ),
                            Ok(_) => {}
                            Err(e) => {
                                report.push("E01_GRID_EVAL", lloc, format!("grid[{axis}] failed at lower bounds: {e}"))
                            }
                        }
                        match gexpr.eval(env_max) {
                            Ok(v) if v == 0 || v > lim => report.push(
                                "E01_GRID_LIMIT",
                                lloc,
                                format!("grid[{axis}] upper bound {v} outside [1, {lim}]"),
                            ),
                            Ok(_) => {}
                            Err(e) => report.push(
                                "E01_GRID_OVERFLOW",
                                lloc,
                                format!("grid[{axis}] failed at upper bounds: {e}"),
                            ),
                        }
                    }
                }
            }
            match m.block {
                None => report.push("E01_LAUNCH_BLOCK", lloc, "GPU module launch must specify `block`"),
                Some([bx, by, bz]) => {
                    let threads = (bx as u64) * (by as u64) * (bz as u64);
                    if bx == 0
                        || by == 0
                        || bz == 0
                        || bx > MAX_BLOCK_XY
                        || by > MAX_BLOCK_XY
                        || bz > MAX_BLOCK_Z
                        || threads > MAX_BLOCK_THREADS
                    {
                        report.push(
                            "E01_BLOCK_LIMIT",
                            lloc,
                            format!(
                                "block [{bx}, {by}, {bz}] ({threads} threads) exceeds CUDA limits (max 1024 threads, z <= 64)"
                            ),
                        );
                    }
                }
            }
            if let Some(smem) = &m.shared_mem {
                used.mark_expr(smem, manifest);
                if let Err(e) = smem.eval(env_min) {
                    report.push("E01_SMEM_EVAL", lloc, format!("shared_mem failed at lower bounds: {e}"));
                }
                match smem.eval(env_max) {
                    Ok(v) if v > max_shared_mem => {
                        let msg = if let Some(sm) = unrecognized_sm {
                            format!(
                                "shared_mem upper bound {v} exceeds conservative 48 KiB fallback cap ({max_shared_mem}) for unrecognized SM `{sm}`; set `gpu.max_shared_mem_bytes` in `machine.toml` (via `kaze-edge calibrate`)"
                            )
                        } else {
                            format!("shared_mem upper bound {v} exceeds hardware cap {max_shared_mem}")
                        };
                        report.push("E01_SMEM_LIMIT", lloc, msg);
                    }
                    Ok(_) => {}
                    Err(e) => report.push("E01_SMEM_OVERFLOW", lloc, format!("shared_mem failed at upper bounds: {e}")),
                }
            }
            let mut param_vram_devices: BTreeSet<u32> = BTreeSet::new();
            let param_used_by_launch = |pi: usize| -> bool {
                match &m.args {
                    None => true,
                    Some(largs) => largs.iter().any(|la| match la {
                        LaunchArg::Param { param } => *param == pi,
                        LaunchArg::Pack { pack } => {
                            pack.fields.iter().any(|f| matches!(f.src, PackFieldSrc::Param(p) if p == pi))
                        }
                        _ => false,
                    }),
                }
            };
            for (pi, p) in op.params.iter().enumerate() {
                if let Some(a) = p.arena() {
                    if param_used_by_launch(pi) {
                        if let Some(dev) = manifest.arenas.get(a).and_then(Arena::device) {
                            param_vram_devices.insert(dev);
                        }
                    }
                    if resolve_arena_tier(manifest, a) == Some(ArenaTier::NvmeDirect) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!("GPU target module `{}` cannot access nvme_direct arena `@{a}`", m.module),
                        );
                    } else if arena_is_unpinned_host(manifest, a) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!(
                                "GPU target module `{}` cannot access unpinned `pin_strategy: \"none\"` arena `@{a}`",
                                m.module
                            ),
                        );
                    }
                }
            }
            if param_vram_devices.len() > 1 {
                report.push(
                    "E02_DEVICE_MISMATCH",
                    lloc,
                    format!(
                        "GPU module `{}` cannot span multiple VRAM devices {:?} in a single launch (use `extern:peer_copy` for cross-device transfers)",
                        m.module, param_vram_devices
                    ),
                );
            }
        }
        Some(ModuleTarget::CpuCabi) => {
            if m.grid.is_some() || m.block.is_some() || m.shared_mem.is_some() {
                report.push(
                    "E01_CPU_GEOMETRY",
                    lloc,
                    "cpu_cabi module launch must not specify GPU grid/block/shared_mem",
                );
            }
            if let Some(largs) = &m.args {
                if !matches!(largs.as_slice(), [LaunchArg::Pack { .. }]) {
                    report.push(
                        "E01_CPU_LAUNCH_ARGS",
                        lloc,
                        "cpu_cabi module launch `args` must be omitted or a single `[{\"pack\": ...}]` entry",
                    );
                }
            }
            for (pi, p) in op.params.iter().enumerate() {
                if let Some(a) = p.arena() {
                    if matches!(
                        resolve_arena_tier(manifest, a),
                        Some(ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                    ) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!("cpu_cabi module `{}` cannot access device/nvme arena `@{a}`", m.module),
                        );
                    }
                }
            }
        }
        Some(ModuleTarget::TvmFfi) | None => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_extern_ptr_arg(
    op: &OpSpec,
    arg: &LaunchArg,
    expected_dtype: Option<DType>,
    must_be_readable: bool,
    must_be_writable: bool,
    role: &str,
    entry: &str,
    loc: &str,
    report: &mut VerifyReport,
) {
    match arg {
        LaunchArg::Param { param: pidx } => {
            let Some(p) = op.params.get(*pidx) else {
                // OOB reported in verify_launch_args.
                return;
            };
            match p {
                ParamType::Buf { dir, dtype, .. } => {
                    if must_be_readable && *dir == Dir::Out {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} param {pidx} must be `in` or `inout` (not `out`)"),
                        );
                    }
                    if must_be_writable && *dir == Dir::In {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} param {pidx} must be `out` or `inout` (not `in`)"),
                        );
                    }
                    if let Some(exp) = expected_dtype {
                        if *dtype != exp {
                            report.push(
                                "E01_EXTERN_ARG_TYPE",
                                loc,
                                format!("`{entry}` {role} param {pidx} requires buffer<{exp}>, found buffer<{dtype}>"),
                            );
                        }
                    }
                }
                ParamType::State { dir, .. } => {
                    if must_be_readable && *dir == Dir::Out {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} state param {pidx} must be `in` or `inout` (not `out`)"),
                        );
                    }
                    if must_be_writable && *dir == Dir::In {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} state param {pidx} must be `out` or `inout` (not `in`)"),
                        );
                    }
                }
                other => {
                    report.push(
                        "E01_EXTERN_ARG_TYPE",
                        loc,
                        format!("`{entry}` {role} param {pidx} must be a buffer/state pointer, found `{other}`"),
                    );
                }
            }
        }
        LaunchArg::Scratch { scratch } => {
            if let Some(sspec) = op.scratch.get(scratch) {
                if let Some(exp) = expected_dtype {
                    if sspec.dtype != exp {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!(
                                "`{entry}` {role} scratch `{scratch}` has dtype `{}`, expected `{exp}`",
                                sspec.dtype
                            ),
                        );
                    }
                }
            }
        }
        other => {
            report.push(
                "E01_EXTERN_ARG_TYPE",
                loc,
                format!("`{entry}` {role} must be a buffer/state/scratch pointer, found `{other:?}`"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_extern_uint_arg(
    manifest: &Manifest,
    op: &OpSpec,
    arg: &LaunchArg,
    role: &str,
    entry: &str,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) -> Option<u64> {
    match arg {
        LaunchArg::Param { param: pidx } => {
            if let Some(p) = op.params.get(*pidx) {
                match p {
                    ParamType::Scalar(
                        ScalarType::I32
                        | ScalarType::U32
                        | ScalarType::I64
                        | ScalarType::U64
                        | ScalarType::U8
                        | ScalarType::I8,
                    ) => {}
                    other => report.push(
                        "E01_EXTERN_ARG_TYPE",
                        loc,
                        format!("`{entry}` {role} param {pidx} must be an integer scalar, found `{other}`"),
                    ),
                }
            }
            None
        }
        LaunchArg::U64 { u64: v } => Some(*v),
        LaunchArg::U32 { u32: v } => Some(*v as u64),
        LaunchArg::U8 { u8: v } => Some(*v as u64),
        LaunchArg::I64 { i64: v } => {
            if *v < 0 {
                report.push("E01_EXTERN_ARG_TYPE", loc, format!("`{entry}` {role} must be >= 0 (found {v})"));
                None
            } else {
                Some(*v as u64)
            }
        }
        LaunchArg::I32 { i32: v } => {
            if *v < 0 {
                report.push("E01_EXTERN_ARG_TYPE", loc, format!("`{entry}` {role} must be >= 0 (found {v})"));
                None
            } else {
                Some(*v as u64)
            }
        }
        LaunchArg::I8 { i8: v } => {
            if *v < 0 {
                report.push("E01_EXTERN_ARG_TYPE", loc, format!("`{entry}` {role} must be >= 0 (found {v})"));
                None
            } else {
                Some(*v as u64)
            }
        }
        LaunchArg::Var { .. } => None,
        LaunchArg::Constant { constant } => {
            if let Some(val) = manifest.constants.get(constant) {
                match val.as_u64() {
                    Some(v) => Some(v),
                    None => {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} constant `{constant}` must be a non-negative integer"),
                        );
                        None
                    }
                }
            } else {
                None
            }
        }
        LaunchArg::Calib { calib } => {
            if let Some(cspec) = manifest.calib.get(calib) {
                if cspec.dtype == CalibDType::F32 || cspec.min.as_u64().is_none() {
                    report.push(
                        "E01_EXTERN_ARG_TYPE",
                        loc,
                        format!("`{entry}` {role} calib `{calib}` must be a non-negative integer"),
                    );
                }
            }
            None
        }
        LaunchArg::Expr { expr } => {
            let min_v = expr.eval(env_min).ok();
            let max_v = expr.eval(env_max).ok();
            if min_v.is_some() && min_v == max_v {
                min_v
            } else {
                None
            }
        }
        other => {
            report.push(
                "E01_EXTERN_ARG_TYPE",
                loc,
                format!("`{entry}` {role} must be a non-negative integer scalar, found `{other:?}`"),
            );
            None
        }
    }
}

fn verify_builtin_launch(
    manifest: &Manifest,
    op: &OpSpec,
    b: &BuiltinLaunch,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    lloc: &str,
    report: &mut VerifyReport,
) {
    let default_args: Vec<LaunchArg>;
    let largs: &[LaunchArg] = match &b.args {
        Some(a) => a.as_slice(),
        None => {
            default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
            &default_args
        }
    };

    if b.entry.starts_with("memop:") {
        if b.algo.is_some() {
            report.push("E01_EXTERN_ALGO", lloc, "`algo` is only valid on `extern:cublaslt_*` launches");
        }
        let Some(info) = parse_memop(&b.entry) else {
            report.push("E01_UNKNOWN_MEMOP", lloc, format!("unsupported memop `{}`", b.entry));
            return;
        };
        if largs.len() != 2 {
            report.push(
                "E02_MEMOP_ARITY",
                lloc,
                format!("`{}` expects 2 args [target_buf, value], found {}", b.entry, largs.len()),
            );
            return;
        }
        let val_width_ok = match (&largs[1], info.dtype) {
            (LaunchArg::U64 { .. }, DType::U64)
            | (LaunchArg::U32 { .. }, DType::U32)
            | (LaunchArg::Var { .. }, _)
            | (LaunchArg::Calib { .. }, _)
            | (LaunchArg::Constant { .. }, _)
            | (LaunchArg::Expr { .. }, _) => true,
            (LaunchArg::Param { param: vpidx }, expected_dt) => match op.params.get(*vpidx) {
                Some(ParamType::Scalar(ScalarType::U64)) => expected_dt == DType::U64,
                Some(ParamType::Scalar(ScalarType::U32)) => expected_dt == DType::U32,
                Some(_) => false,
                None => true,
            },
            _ => false,
        };
        if !val_width_ok {
            report.push("E02_MEMOP_WIDTH", lloc, format!("`{}` expects `{}` value argument", b.entry, info.dtype));
        }
        match &largs[0] {
            LaunchArg::Param { param: pidx } => {
                if let Some(p) = op.params.get(*pidx) {
                    match p {
                        ParamType::Buf { dir, dtype, arena } => {
                            if !info.is_wait && *dir == Dir::In {
                                report.push(
                                    "E02_MEMOP_DIR",
                                    lloc,
                                    format!(
                                        "`{}` writes target param {pidx}, which must be `out` or `inout` (not `in`)",
                                        b.entry
                                    ),
                                );
                            }
                            if *dtype != info.dtype {
                                report.push(
                                    "E02_MEMOP_WIDTH",
                                    lloc,
                                    format!(
                                        "`{}` requires buffer<{}>, but param {pidx} is buffer<{dtype}>",
                                        b.entry, info.dtype
                                    ),
                                );
                            }
                            if let Some(a) = arena {
                                if matches!(
                                    resolve_arena_tier(manifest, a),
                                    Some(ArenaTier::HostPinned | ArenaTier::NvmeDirect)
                                ) {
                                    report.push(
                                        "E02_MEMOP_ARENA",
                                        lloc,
                                        format!(
                                            "`{}` cannot target arena `@{a}` (requires host_mapped or coherent VRAM)",
                                            b.entry
                                        ),
                                    );
                                }
                            }
                        }
                        _ => report.push(
                            "E02_MEMOP_TARGET",
                            lloc,
                            format!("`{}` target param {pidx} must be a buffer", b.entry),
                        ),
                    }
                }
            }
            other => {
                report.push(
                    "E02_MEMOP_TARGET",
                    lloc,
                    format!(
                        "`{}` target arg[0] must be a buffer param (`{{\"param\": idx}}`), found `{other:?}`",
                        b.entry
                    ),
                );
            }
        }
    } else if let Some(ext) = b.entry.strip_prefix("extern:") {
        if ext.is_empty() {
            report.push("E01_EXTERN_NAME", lloc, "extern op name must not be empty");
            return;
        }
        if !is_known_extern(&b.entry) {
            report.push(
                "E01_UNKNOWN_EXTERN",
                lloc,
                format!("unsupported extern op `{}` (supported: {})", b.entry, KNOWN_EXTERN_OPS.join(", ")),
            );
            return;
        }
        let is_cublaslt = ext.starts_with("cublaslt_");
        if let Some(algo) = b.algo {
            if !is_cublaslt {
                report.push(
                    "E01_EXTERN_ALGO",
                    lloc,
                    format!("`algo` is only valid on `extern:cublaslt_*`, not `{}`", b.entry),
                );
            } else if algo.id < 0 || algo.split_k < 0 {
                report.push(
                    "E01_EXTERN_ALGO",
                    lloc,
                    format!(
                        "`{}` GemmAlgo requires id >= 0 and split_k >= 0 (found id={}, split_k={})",
                        b.entry, algo.id, algo.split_k
                    ),
                );
            }
        }

        match b.entry.as_str() {
            "extern:cublaslt_bf16_tn"
            | "extern:cublaslt_bf16_tn_acc"
            | "extern:cublaslt_bf16_tn_f32"
            | "extern:cublaslt_bf16_tn_f32_acc" => {
                let c_dtype = if b.entry.contains("_f32") { DType::F32 } else { DType::Bf16 };
                if !(6..=8).contains(&largs.len()) {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!(
                            "`{}` expects 6..=8 args [a, w, c, m, n, k, (ldc), (a_stride)], found {}",
                            b.entry,
                            largs.len()
                        ),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        Some(DType::Bf16),
                        true,
                        false,
                        "a",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        Some(DType::Bf16),
                        true,
                        false,
                        "w",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[2],
                        Some(c_dtype),
                        false,
                        true,
                        "c",
                        &b.entry,
                        &format!("{lloc}.args[2]"),
                        report,
                    );
                    let names = ["m", "n", "k", "ldc", "a_stride"];
                    for (idx, role) in names.iter().enumerate() {
                        if let Some(arg) = largs.get(3 + idx) {
                            verify_extern_uint_arg(
                                manifest,
                                op,
                                arg,
                                role,
                                &b.entry,
                                env_min,
                                env_max,
                                &format!("{lloc}.args[{}]", 3 + idx),
                                report,
                            );
                        }
                    }
                }
            }
            "extern:cublaslt_fp8_tn"
            | "extern:cublaslt_fp8_tn_acc"
            | "extern:cublaslt_fp8_tn_f32"
            | "extern:cublaslt_fp8_tn_f32_acc" => {
                let c_dtype = if b.entry.contains("_f32") { DType::F32 } else { DType::Bf16 };
                if !(8..=9).contains(&largs.len()) {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!(
                            "`{}` expects 8 or 9 args [a, w, c, a_scale, w_scale, m, n, k, (ldc)], found {}",
                            b.entry,
                            largs.len()
                        ),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        Some(DType::Fp8E4m3),
                        true,
                        false,
                        "a",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        Some(DType::Fp8E4m3),
                        true,
                        false,
                        "w",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[2],
                        Some(c_dtype),
                        false,
                        true,
                        "c",
                        &b.entry,
                        &format!("{lloc}.args[2]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[3],
                        Some(DType::F32),
                        true,
                        false,
                        "a_scale",
                        &b.entry,
                        &format!("{lloc}.args[3]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[4],
                        Some(DType::F32),
                        true,
                        false,
                        "w_scale",
                        &b.entry,
                        &format!("{lloc}.args[4]"),
                        report,
                    );
                    let names = ["m", "n", "k", "ldc"];
                    for (idx, role) in names.iter().enumerate() {
                        if let Some(arg) = largs.get(5 + idx) {
                            let val = verify_extern_uint_arg(
                                manifest,
                                op,
                                arg,
                                role,
                                &b.entry,
                                env_min,
                                env_max,
                                &format!("{lloc}.args[{}]", 5 + idx),
                                report,
                            );
                            if *role == "k" {
                                if let Some(kv) = val {
                                    if kv > 0 && kv % 16 != 0 {
                                        report.push(
                                            "E01_EXTERN_ARG_TYPE",
                                            format!("{lloc}.args[7]"),
                                            format!("`{}` k ({kv}) must be a multiple of 16", b.entry),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "extern:dma_gather_2d" => {
                if !matches!(largs.len(), 2 | 3 | 6) {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!(
                            "`extern:dma_gather_2d` expects 2, 3, or 6 args [src, dst, (copy_bytes | src_pitch, dst_pitch, width_bytes, height)], found {}",
                            largs.len()
                        ),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        None,
                        true,
                        false,
                        "src",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        None,
                        false,
                        true,
                        "dst",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    if largs.len() == 3 {
                        verify_extern_uint_arg(
                            manifest,
                            op,
                            &largs[2],
                            "copy_bytes",
                            &b.entry,
                            env_min,
                            env_max,
                            &format!("{lloc}.args[2]"),
                            report,
                        );
                    } else if largs.len() == 6 {
                        for (idx, role) in ["src_pitch", "dst_pitch", "width_bytes", "height"].iter().enumerate() {
                            verify_extern_uint_arg(
                                manifest,
                                op,
                                &largs[2 + idx],
                                role,
                                &b.entry,
                                env_min,
                                env_max,
                                &format!("{lloc}.args[{}]", 2 + idx),
                                report,
                            );
                        }
                    }
                }
            }
            "extern:peer_copy" => {
                if largs.len() != 3 {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!("`extern:peer_copy` expects 3 args [src, dst, bytes], found {}", largs.len()),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        None,
                        true,
                        false,
                        "src",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        None,
                        false,
                        true,
                        "dst",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    verify_extern_uint_arg(
                        manifest,
                        op,
                        &largs[2],
                        "bytes",
                        &b.entry,
                        env_min,
                        env_max,
                        &format!("{lloc}.args[2]"),
                        report,
                    );
                }
            }
            // Worker-only externs (`extern:dma_gather_batch`, `extern:nvme_gather_fixed`) are
            // rejected if called directly from a program in `classify_and_verify_call_op_launches`.
            _ => {}
        }
    } else {
        report.push(
            "E01_BUILTIN_ENTRY",
            lloc,
            format!("builtin launch entry `{}` must start with `memop:` or `extern:`", b.entry),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_launch_arg_against_param(
    manifest: &Manifest,
    op: &OpSpec,
    arg: &LaunchArg,
    expected: &ParamType,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    aloc: &str,
    report: &mut VerifyReport,
) {
    match arg {
        LaunchArg::Param { param } => {
            if let Some(op_p) = op.params.get(*param) {
                verify_param_to_launch_param(manifest, op_p, expected, false, aloc, report);
            }
        }
        LaunchArg::Scratch { scratch } => {
            if let Some(sspec) = op.scratch.get(scratch) {
                match expected {
                    ParamType::Buf { dtype, arena, .. } => {
                        if sspec.dtype != *dtype {
                            report.push(
                                "E01_LAUNCH_ARG_TYPE",
                                aloc,
                                format!(
                                    "scratch `{scratch}` has dtype `{}`, launch param expects `{dtype}`",
                                    sspec.dtype
                                ),
                            );
                        }
                        if let (Some(sa), Some(req)) = (sspec.arena.as_deref(), arena.as_deref()) {
                            if !arena_matches_constraint(manifest, sa, req) {
                                report.push(
                                    "E02_ARENA_MISMATCH",
                                    aloc,
                                    format!("scratch `{scratch}` is in arena `{sa}`, launch param requires `@{req}`"),
                                );
                            }
                        }
                    }
                    other => {
                        report.push(
                            "E01_LAUNCH_ARG_TYPE",
                            aloc,
                            format!("scratch `{scratch}` must bind to buffer param, found `{other}`"),
                        );
                    }
                }
            }
        }
        LaunchArg::Var { var } => match expected {
            ParamType::Scalar(st) => {
                if let Some(vspec) = manifest.vars.get(var) {
                    check_u64_fits_scalar(vspec.max, *st, &format!("var `{var}`"), aloc, report);
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("var `{var}` must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::Calib { calib } => match expected {
            ParamType::Scalar(st) => {
                if let Some(cspec) = manifest.calib.get(calib) {
                    let compat = matches!(
                        (cspec.dtype, *st),
                        (CalibDType::U32, ScalarType::U32 | ScalarType::U64 | ScalarType::I64)
                            | (CalibDType::I32, ScalarType::I32 | ScalarType::I64)
                            | (CalibDType::U64, ScalarType::U64)
                            | (CalibDType::I64, ScalarType::I64)
                            | (CalibDType::F32, ScalarType::F32)
                    ) || (cspec.dtype == CalibDType::U32
                        && *st == ScalarType::I32
                        && cspec.max.as_u64().is_some_and(|v| v <= i32::MAX as u64));
                    if !compat {
                        report.push(
                            "E01_LAUNCH_ARG_TYPE",
                            aloc,
                            format!("calib `{calib}` (`{}`) does not fit launch param `{st}`", cspec.dtype),
                        );
                    }
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("calib `{calib}` must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::Constant { constant } => match expected {
            ParamType::Scalar(st) => {
                if let Some(val) = manifest.constants.get(constant) {
                    match st {
                        ScalarType::F32 => {
                            if !val.as_f64().is_finite() {
                                report.push("E01_ARG_VALUE", aloc, format!("constant `{constant}` is not finite"));
                            }
                        }
                        _ => match val.as_u64() {
                            Some(v) => check_u64_fits_scalar(v, *st, &format!("constant `{constant}`"), aloc, report),
                            None => {
                                if let Some(iv) = val.as_i64() {
                                    let fits = match st {
                                        ScalarType::I32 => iv >= i32::MIN as i64 && iv <= i32::MAX as i64,
                                        ScalarType::I64 => true,
                                        ScalarType::I8 => iv >= i8::MIN as i64 && iv <= i8::MAX as i64,
                                        _ => false,
                                    };
                                    if !fits {
                                        report.push(
                                            "E01_ARG_RANGE",
                                            aloc,
                                            format!("constant `{constant}` ({iv}) does not fit `{st}`"),
                                        );
                                    }
                                } else {
                                    report.push(
                                        "E01_LAUNCH_ARG_TYPE",
                                        aloc,
                                        format!("constant `{constant}` is not an integer for `{st}`"),
                                    );
                                }
                            }
                        },
                    }
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("constant `{constant}` must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::Expr { expr } => match expected {
            ParamType::Scalar(st) => {
                if let Ok(v) = expr.eval(env_min) {
                    check_u64_fits_scalar(v, *st, "expression (lower)", aloc, report);
                }
                if let Ok(v) = expr.eval(env_max) {
                    check_u64_fits_scalar(v, *st, "expression", aloc, report);
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("expr arg must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::I32 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::I32 | ScalarType::I64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `i32` literal"));
            }
        }
        LaunchArg::U32 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::U32 | ScalarType::U64 | ScalarType::I64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `u32` literal"));
            }
        }
        LaunchArg::I64 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::I64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `i64` literal"));
            }
        }
        LaunchArg::U64 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::U64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `u64` literal"));
            }
        }
        LaunchArg::F32 { f32: v } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::F32)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `f32` literal"));
            } else if !v.is_finite() {
                report.push("E01_ARG_VALUE", aloc, "f32 launch argument must be finite");
            }
        }
        LaunchArg::U8 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::U8)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `u8` literal"));
            }
        }
        LaunchArg::I8 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::I8)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `i8` literal"));
            }
        }
        LaunchArg::Pack { .. } => {
            // Pack checks are handled directly in `verify_launch_args`.
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_launch_args(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    op: &OpSpec,
    lparams_opt: Option<&Vec<ParamType>>,
    largs: &[LaunchArg],
    is_builtin: bool,
    module_target: Option<ModuleTarget>,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    lloc: &str,
    used: &mut UsageTracker,
    used_scratches: &mut BTreeSet<String>,
    report: &mut VerifyReport,
) {
    // For module launches, resolve `expected_params = ml.params.as_deref().unwrap_or(&op.params)`
    // symmetrically; for builtin launches, arity/types come from the builtin contract
    // unless `b.params` is explicitly declared.
    let expected_params: Option<&[ParamType]> = if is_builtin {
        lparams_opt.map(Vec::as_slice)
    } else {
        Some(lparams_opt.map(Vec::as_slice).unwrap_or(&op.params))
    };

    if let Some(ep) = expected_params {
        if largs.len() != ep.len() {
            report.push(
                "E01_LAUNCH_ARITY",
                lloc,
                format!("launch specifies {} args but expects {} params", largs.len(), ep.len()),
            );
        }
    }

    let check_scratch_target = |sname: &str, aloc: &str, rep: &mut VerifyReport| {
        let Some(sspec) = op.scratch.get(sname) else {
            return;
        };
        match module_target {
            Some(ModuleTarget::CpuCabi) => {
                let is_host = sspec
                    .arena
                    .as_deref()
                    .and_then(|a| manifest.arenas.get(a))
                    .is_some_and(|a| matches!(a.tier(), ArenaTier::HostPinned | ArenaTier::HostMapped));
                if !is_host {
                    rep.push(
                        "E02_ARENA_ISOLATION",
                        aloc,
                        format!(
                            "cpu_cabi scratch `{sname}` must explicitly reside in `host_pinned` or `host_mapped` (found {:?})",
                            sspec.arena
                        ),
                    );
                }
            }
            Some(ModuleTarget::Cubin | ModuleTarget::Hsaco | ModuleTarget::Metallib) => {
                if let Some(sa) = sspec.arena.as_deref() {
                    if arena_is_unpinned_host(manifest, sa) {
                        rep.push(
                            "E02_ARENA_ISOLATION",
                            aloc,
                            format!(
                                "GPU launch cannot access unpinned `pin_strategy: \"none\"` scratch `{sname}` in arena `{sa}`"
                            ),
                        );
                    }
                }
            }
            _ => {}
        }
    };

    for (ai, arg) in largs.iter().enumerate() {
        let aloc = format!("{lloc}.args[{ai}]");
        match arg {
            LaunchArg::Param { param } => {
                if *param >= op.params.len() {
                    report.push(
                        "E01_PARAM_OOB",
                        &aloc,
                        format!("param index {param} out of range (op has {} params)", op.params.len()),
                    );
                }
            }
            LaunchArg::Scratch { scratch } => {
                if op.scratch.contains_key(scratch) {
                    used_scratches.insert(scratch.clone());
                    check_scratch_target(scratch, &aloc, report);
                } else {
                    report.push("E01_UNKNOWN_SCRATCH", &aloc, format!("unknown op scratch `{scratch}`"));
                }
            }
            LaunchArg::Var { var } => {
                if manifest.vars.contains_key(var) {
                    used.vars.insert(var.clone());
                } else {
                    report.push("E01_UNKNOWN_VAR", &aloc, format!("unknown var `{var}`"));
                }
            }
            LaunchArg::Calib { calib } => {
                if manifest.calib.contains_key(calib) {
                    used.calibs.insert(calib.clone());
                } else {
                    report.push("E01_UNKNOWN_CALIB", &aloc, format!("unknown calib `{calib}`"));
                }
            }
            LaunchArg::Constant { constant } => {
                if manifest.constants.contains_key(constant) {
                    used.constants.insert(constant.clone());
                } else {
                    report.push("E01_UNKNOWN_CONSTANT", &aloc, format!("unknown constant `{constant}`"));
                }
            }
            LaunchArg::Expr { expr } => {
                used.mark_expr(expr, manifest);
                if let Err(e) = expr.eval(env_min) {
                    report.push("E01_EXPR_EVAL", &aloc, format!("expr lower-bound error: {e}"));
                }
                if let Err(e) = expr.eval(env_max) {
                    report.push("E01_EXPR_EVAL", &aloc, format!("expr upper-bound error: {e}"));
                }
            }
            LaunchArg::Pack { pack } => {
                if is_builtin {
                    report.push("E01_PACK_TYPE", &aloc, "builtin launches do not support `pack` arguments");
                } else {
                    match lparams_opt.and_then(|v| v.get(ai)) {
                        Some(ParamType::Bytes(n)) if *n == pack.size => {}
                        Some(ParamType::Bytes(n)) => report.push(
                            "E01_PACK_SIZE",
                            &aloc,
                            format!("pack size {} does not match launch param bytes<{n}>", pack.size),
                        ),
                        Some(other) => report.push(
                            "E01_PACK_TYPE",
                            &aloc,
                            format!("pack arg requires bytes<n> launch param, found `{other}`"),
                        ),
                        None if lparams_opt.is_none() => report.push(
                            "E01_PACK_PARAMS_REQUIRED",
                            &aloc,
                            format!(
                                "launch using `pack` must explicitly declare `params` with `bytes<{}>` at index {ai}",
                                pack.size
                            ),
                        ),
                        None => {}
                    }
                }
                if let Err(err) = PackPlan::from_pack_with_env(pack, &op.params, manifest, env_max) {
                    report.push("E01_PACK_INVALID", &aloc, err.to_string());
                }
                for field in &pack.fields {
                    match &field.src {
                        PackFieldSrc::Scratch(s) => {
                            if op.scratch.contains_key(s) {
                                used_scratches.insert(s.clone());
                                check_scratch_target(s, &aloc, report);
                            } else {
                                report.push(
                                    "E01_UNKNOWN_SCRATCH",
                                    &aloc,
                                    format!("pack references unknown op scratch `{s}`"),
                                );
                            }
                        }
                        PackFieldSrc::Var(v) => {
                            if manifest.vars.contains_key(v) {
                                used.vars.insert(v.clone());
                            } else {
                                report.push("E01_UNKNOWN_VAR", &aloc, format!("pack references unknown var `{v}`"));
                            }
                        }
                        PackFieldSrc::Calib(c) => {
                            if manifest.calib.contains_key(c) {
                                used.calibs.insert(c.clone());
                            } else {
                                report.push("E01_UNKNOWN_CALIB", &aloc, format!("pack references unknown calib `{c}`"));
                            }
                        }
                        PackFieldSrc::Constant(c) => {
                            if manifest.constants.contains_key(c) {
                                used.constants.insert(c.clone());
                            } else {
                                report.push(
                                    "E01_UNKNOWN_CONSTANT",
                                    &aloc,
                                    format!("pack references unknown constant `{c}`"),
                                );
                            }
                        }
                        PackFieldSrc::Expr(e) => {
                            used.mark_expr(e, manifest);
                            if let Err(err) = e.eval(env_min) {
                                report.push("E01_EXPR_EVAL", &aloc, format!("pack expr lower-bound error: {err}"));
                            }
                            if let Err(err) = e.eval(env_max) {
                                report.push("E01_EXPR_EVAL", &aloc, format!("pack expr upper-bound error: {err}"));
                            }
                        }
                        PackFieldSrc::TensorMap(tm) => {
                            report.push(
                                "E01_UNSUPPORTED_PACK_SRC",
                                &aloc,
                                "pack field source `tensormap` (TMA descriptor) is not supported in this runtime version",
                            );
                            if tm.param >= op.params.len() {
                                report.push(
                                    "E01_PARAM_OOB",
                                    &aloc,
                                    format!("tensormap param {} out of range", tm.param),
                                );
                            }
                            if machine.is_some_and(|m| !m.gpu.supports_tma) {
                                report.push(
                                    "E01_TMA_UNSUPPORTED",
                                    &aloc,
                                    "tensormap requires TMA, which target machine does not support",
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if let Some(exp_param) = expected_params.and_then(|ep| ep.get(ai)) {
            verify_launch_arg_against_param(manifest, op, arg, exp_param, env_min, env_max, &aloc, report);
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 2b + Rule 3a + Rule 5a: Workers validation
// ---------------------------------------------------------------------------

fn verify_rule2_3_5_workers(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };

    for (wname, w) in &manifest.workers {
        let loc = format!("workers.{wname}");

        if w.cancelable && w.device != WorkerDevice::Nvme {
            ctx.report.push(
                "E01_UNSUPPORTED_CANCELABLE",
                &loc,
                format!("`cancelable: true` is only supported on `nvme` workers, found `{}`", w.device),
            );
        }

        // Enforce WatchMode <-> clear_on_ack invariant to prevent infinite dispatch storms.
        match w.watch.mode {
            WatchMode::NonzeroU32 | WatchMode::NonzeroU64 if !w.watch.clear_on_ack => {
                ctx.report.push(
                    "E04_WATCH_CLEAR_REQUIRED",
                    format!("{loc}.watch"),
                    format!(
                        "worker `{wname}` watch mode `{:?}` requires `clear_on_ack: true` to prevent infinite re-dispatch storms",
                        w.watch.mode
                    ),
                );
            }
            WatchMode::MonotonicU32 | WatchMode::MonotonicU64 if w.watch.clear_on_ack => {
                ctx.report.push(
                    "E04_WATCH_CLEAR_FORBIDDEN",
                    format!("{loc}.watch"),
                    format!("worker `{wname}` watch mode `{:?}` forbids `clear_on_ack: true`", w.watch.mode),
                );
            }
            _ => {}
        }

        if let Some(th) = &w.threads {
            ctx.used.mark_expr(th, manifest);
            let mut tvars = Vec::new();
            collect_expr_vars(th, manifest, &mut tvars);
            if !tvars.is_empty() {
                ctx.report.push(
                    "E01_WORKER_VAR",
                    &loc,
                    format!("worker threads expression cannot reference dynamic vars {tvars:?}"),
                );
            }
            match th.eval(&env_max) {
                Ok(0) => ctx.report.push("E01_WORKER_THREADS", &loc, "worker threads upper bound must be >= 1"),
                Ok(_) => {}
                Err(e) => ctx.report.push("E01_WORKER_THREADS", &loc, format!("worker threads expr error: {e}")),
            }
            match th.eval(&env_min) {
                Ok(0) => ctx.report.push("E01_WORKER_THREADS", &loc, "worker threads lower bound must be >= 1"),
                Ok(_) => {}
                Err(e) => ctx.report.push("E01_WORKER_THREADS", &loc, format!("worker threads lower-bound error: {e}")),
            }
        }
        if let Some(sb) = &w.scratch_bytes {
            let sloc = format!("{loc}.scratch_bytes");
            ctx.used.mark_expr(sb, manifest);
            let mut svars = Vec::new();
            collect_expr_vars(sb, manifest, &mut svars);
            if !svars.is_empty() {
                ctx.report.push(
                    "E01_WORKER_VAR",
                    &sloc,
                    format!("worker scratch_bytes expression cannot reference dynamic vars {svars:?}"),
                );
            }
            for (tag, env) in [("lower", &env_min), ("upper", &env_max)] {
                match sb.eval(env) {
                    Ok(v) if !(WORKER_SCRATCH_MIN_BYTES..=WORKER_SCRATCH_MAX_BYTES).contains(&v) => {
                        ctx.report.push(
                            "E01_WORKER_SCRATCH_BYTES",
                            &sloc,
                            format!(
                                "worker scratch_bytes {tag} bound ({v}) must be in [{WORKER_SCRATCH_MIN_BYTES}, {WORKER_SCRATCH_MAX_BYTES}]"
                            ),
                        );
                    }
                    Ok(_) => {}
                    Err(e) => ctx.report.push(
                        "E01_WORKER_SCRATCH_BYTES",
                        &sloc,
                        format!("worker scratch_bytes {tag}-bound error: {e}"),
                    ),
                }
            }
        }

        // Validate watch & signal mailbox buffers
        verify_worker_mailbox_buf(
            manifest,
            &w.watch.buf,
            w.watch.mode.expected_dtype(),
            "watch",
            &format!("{loc}.watch ({:?})", w.watch.mode),
            &loc,
            &mut ctx.used,
            &mut ctx.signal_buf_accesses,
            &mut ctx.replay_reset_required,
            &mut ctx.report,
        );
        verify_worker_mailbox_buf(
            manifest,
            &w.signal.buf,
            w.signal.mode.expected_dtype(),
            "signal",
            &format!("{loc}.signal ({:?})", w.signal.mode),
            &loc,
            &mut ctx.used,
            &mut ctx.signal_buf_accesses,
            &mut ctx.replay_reset_required,
            &mut ctx.report,
        );

        // Rule 3: watch.buf and signal.buf must be distinct buffers
        if w.watch.buf == w.signal.buf {
            ctx.report.push(
                "E03_FALSE_SHARING",
                &loc,
                format!(
                    "worker watch and signal share the same buffer `{}` (must be separate 64B-aligned buffers)",
                    w.watch.buf
                ),
            );
        }

        // Validate worker.reads & worker.writes existence and arena isolation
        let used_in_derive = manifest.programs.values().any(|p| {
            p.derive
                && (p.active_workers.iter().any(|wn| wn == wname)
                    || p.calls.iter().any(|c| c.triggers_worker.as_deref() == Some(wname.as_str())))
        });
        let used_outside_derive = manifest.programs.values().any(|p| {
            !p.derive
                && (p.active_workers.iter().any(|wn| wn == wname)
                    || p.calls.iter().any(|c| c.triggers_worker.as_deref() == Some(wname.as_str())))
        });
        let derive_only_worker = used_in_derive && !used_outside_derive;

        let mut decl_reads: BTreeSet<String> = BTreeSet::new();
        let mut decl_writes: BTreeSet<String> = BTreeSet::new();
        for r in &w.reads {
            decl_reads.insert(r.clone());
            check_worker_mem_tier(
                manifest,
                w.device,
                r,
                false,
                derive_only_worker,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        }
        for wr in &w.writes {
            decl_writes.insert(wr.clone());
            check_worker_mem_tier(
                manifest,
                w.device,
                wr,
                true,
                derive_only_worker,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        }

        // Validate worker.op and worker.args exact match with reads/writes
        if let Some(ext) = w.op.strip_prefix("extern:") {
            verify_worker_extern_op(
                manifest,
                w,
                ext,
                derive_only_worker,
                &ctx.buffer_max_bytes,
                &ctx.state_max_bytes,
                &decl_reads,
                &decl_writes,
                &env_min,
                &env_max,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        } else if let Some(op) = manifest.ops.get(&w.op) {
            ctx.used.ops.insert(w.op.clone());
            verify_worker_manifest_op(
                manifest,
                w,
                op,
                &ctx.buffer_max_bytes,
                &ctx.state_max_bytes,
                &decl_reads,
                &decl_writes,
                &env_min,
                &env_max,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        } else {
            ctx.report.push("E01_UNKNOWN_OP", &loc, format!("worker references unknown op `{}`", w.op));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_mailbox_buf(
    manifest: &Manifest,
    buf_name: &str,
    expected_dt: DType,
    role_kind: &str,
    reason: &str,
    loc: &str,
    used: &mut UsageTracker,
    signal_buf_accesses: &mut BTreeMap<String, Vec<(u64, String)>>,
    replay_reset_required: &mut BTreeMap<String, String>,
    report: &mut VerifyReport,
) {
    let Some(buf) = manifest.buffers.get(buf_name) else {
        report.push("E01_UNKNOWN_BUFFER", loc, format!("{role_kind} references unknown buffer `{buf_name}`"));
        return;
    };
    used.buffers.insert(buf_name.to_string());
    signal_buf_accesses.entry(buf_name.to_string()).or_default().push((0, format!("{loc}.{role_kind}")));
    replay_reset_required.entry(buf_name.to_string()).or_insert_with(|| reason.to_string());

    let (dtype_code, arena_code) = if role_kind == "watch" {
        ("E02_WORKER_WATCH_DTYPE", "E02_WORKER_WATCH_ARENA")
    } else {
        ("E02_WORKER_SIGNAL_DTYPE", "E02_WORKER_SIGNAL_ARENA")
    };
    if buf.dtype != expected_dt {
        report.push(
            dtype_code,
            loc,
            format!("{role_kind} buffer `{buf_name}` has dtype `{}`, expected `{expected_dt}`", buf.dtype),
        );
    }
    match manifest.arenas.get(&buf.arena) {
        Some(Arena::HostMapped { coherent: true, .. }) => {}
        Some(Arena::HostMapped { coherent: false, .. }) => report.push(
            arena_code,
            loc,
            format!("{role_kind} buffer `{buf_name}` arena `{}` must have `coherent: true`", buf.arena),
        ),
        Some(other) => report.push(
            arena_code,
            loc,
            format!("{role_kind} buffer `{buf_name}` must be in a `host_mapped` arena, found `{}`", other.tier()),
        ),
        None => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn check_worker_mem_tier(
    manifest: &Manifest,
    device: WorkerDevice,
    mem_name: &str,
    is_write: bool,
    derive_only_worker: bool,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if let Some(b) = manifest.buffers.get(mem_name) {
        used.buffers.insert(mem_name.to_string());
        if is_write {
            let allowed_write = match b.kind {
                BufferKind::Workspace | BufferKind::Carry | BufferKind::Output => true,
                BufferKind::Weight => derive_only_worker,
                BufferKind::Input | BufferKind::Source => false,
            };
            if !allowed_write {
                report.push(
                    "E01_IMMUTABLE_WRITE",
                    loc,
                    format!("worker writes immutable `{}` buffer `{mem_name}`", b.kind),
                );
            }
            if derive_only_worker && b.overflow_arena.is_some() {
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("derive worker cannot write buffer `{mem_name}` with `overflow_arena`"),
                );
            }
        }
        if b.kind == BufferKind::Source && !derive_only_worker {
            report.push(
                "E01_SOURCE_OUTSIDE_DERIVE",
                loc,
                format!("`source` buffer `{mem_name}` may only be read by a `derive: true` worker"),
            );
        }
        if let Some(worst_tier) = buffer_worst_case_tier(manifest, b) {
            if worker_forbids_tier(device, worst_tier) {
                let extra = if b.overflow_arena.is_some() { " (via overflow_arena)" } else { "" };
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("{device} worker cannot access `{mem_name}` in `{worst_tier}` arena `{}`{extra}", b.arena),
                );
            }
        }
        if device == WorkerDevice::Dma && arena_is_unpinned_host(manifest, &b.arena) {
            report.push(
                "E02_ARENA_ISOLATION",
                loc,
                format!(
                    "dma worker cannot access unpinned `pin_strategy: \"none\"` buffer `{mem_name}` in arena `{}`",
                    b.arena
                ),
            );
        }
    } else if let Some(s) = manifest.states.get(mem_name) {
        used.states.insert(mem_name.to_string());
        if let Some(arena) = manifest.arenas.get(s.arena()) {
            let tier = arena.tier();
            if worker_forbids_tier(device, tier) {
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("{device} worker cannot access state `{mem_name}` in `{tier}` arena `{}`", s.arena()),
                );
            }
        }
    } else {
        report.push("E01_UNKNOWN_MEM", loc, format!("worker references unknown buffer/state `{mem_name}`"));
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_extern_op(
    manifest: &Manifest,
    w: &WorkerSpec,
    ext: &str,
    derive_only_worker: bool,
    buffer_max_bytes: &BTreeMap<String, u64>,
    state_max_bytes: &BTreeMap<String, u64>,
    decl_reads: &BTreeSet<String>,
    decl_writes: &BTreeSet<String>,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if ext.is_empty() {
        report.push("E01_EXTERN_NAME", loc, "worker extern op name must not be empty");
    } else if !is_known_extern(&w.op) {
        report.push(
            "E01_UNKNOWN_EXTERN",
            loc,
            format!("unsupported worker extern op `{}` (supported: {})", w.op, KNOWN_EXTERN_OPS.join(", ")),
        );
    }
    let is_dma = ext == "dma_gather_batch" || ext == "dma_gather_2d";
    let is_nvme = ext == "nvme_gather_fixed";
    let is_peer_copy = ext == "peer_copy";

    if ext.starts_with("nvme_") && w.device != WorkerDevice::Nvme {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("extern op `{}` requires `device: \"nvme\"`, found `{}`", w.op, w.device),
        );
    } else if (ext.starts_with("dma_") || is_peer_copy) && w.device != WorkerDevice::Dma {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("extern op `{}` requires `device: \"dma\"`, found `{}`", w.op, w.device),
        );
    } else if ext.starts_with("cublaslt_") {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("GPU extern op `{}` cannot run on `{}` worker", w.op, w.device),
        );
    }
    if (is_dma || is_nvme) && !(3..=4).contains(&w.args.len()) {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("extern op `{}` expects 3 or 4 args, found {}", w.op, w.args.len()),
        );
    } else if is_peer_copy && w.args.len() != 3 {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("extern op `extern:peer_copy` expects 3 args [src, dst, bytes], found {}", w.args.len()),
        );
    }

    let mut expected_reads: BTreeSet<String> = BTreeSet::new();
    let mut expected_writes: BTreeSet<String> = BTreeSet::new();
    let mut dma_vram_devices: BTreeSet<u32> = BTreeSet::new();
    let mut peer_src_dev: Option<Option<u32>> = None;
    let mut peer_dst_dev: Option<Option<u32>> = None;

    for (ai, warg) in w.args.iter().enumerate() {
        let aloc = format!("{loc}.args[{ai}]");
        let is_dma_src = is_dma && ai == 0;
        let is_dma_dst = is_dma && ai == 1;
        let is_dma_plan = is_dma && ai == 2;
        let is_peer_src = is_peer_copy && ai == 0;
        let is_peer_dst = is_peer_copy && ai == 1;
        let is_peer_bytes = is_peer_copy && ai == 2;
        let is_nvme_src = is_nvme && ai == 0;
        let is_nvme_req = is_nvme && ai == 1;
        let is_nvme_dst = is_nvme && ai == 2;
        let is_write_slot = is_dma_dst || is_nvme_dst || is_peer_dst;

        // Validate exact per-slot arg kind for `dma_*`, `peer_copy`, and `nvme_gather_fixed`.
        if is_dma_src || is_dma_dst || is_peer_src || is_peer_dst {
            if !matches!(warg, WorkerArg::Call(CallArg::Buf { .. } | CallArg::State { .. })) {
                report.push("E01_WORKER_ARG", &aloc, format!("`{}` arg[{ai}] must be a buffer or state", w.op));
            }
        } else if is_dma_plan || is_nvme_src || is_nvme_req || is_nvme_dst {
            if !matches!(warg, WorkerArg::Call(CallArg::Buf { .. })) {
                report.push(
                    "E01_WORKER_ARG",
                    &aloc,
                    format!("`{}` arg[{ai}] must be a buffer (not state/scalar/watch_value)", w.op),
                );
            }
        } else if ((is_dma || is_nvme) && ai == 3) || is_peer_bytes {
            match warg {
                WorkerArg::WatchValue { watch_value: true } => {}
                WorkerArg::Call(
                    CallArg::U64 { .. }
                    | CallArg::U32 { .. }
                    | CallArg::U8 { .. }
                    | CallArg::I64 { .. }
                    | CallArg::I32 { .. }
                    | CallArg::I8 { .. }
                    | CallArg::Constant { .. }
                    | CallArg::Calib { .. }
                    | CallArg::Expr { .. },
                ) => {}
                WorkerArg::WatchValue { watch_value: false } => {}
                other => {
                    report.push(
                        "E01_WORKER_ARG",
                        &aloc,
                        format!(
                            "`{}` arg[{ai}] must be `watch_value: true` or static integer scalar, found `{other:?}`",
                            w.op
                        ),
                    );
                }
            }
        }

        match warg {
            WorkerArg::WatchValue { watch_value: true } => {}
            WorkerArg::WatchValue { watch_value: false } => {
                report.push("E01_WORKER_ARG", &aloc, "watch_value must be `true`");
            }
            WorkerArg::Call(CallArg::Buf { buf, offset }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    used.buffers.insert(buf.clone());
                    if is_write_slot {
                        let allowed_write = match bspec.kind {
                            BufferKind::Workspace | BufferKind::Carry | BufferKind::Output => true,
                            BufferKind::Weight => derive_only_worker,
                            BufferKind::Input | BufferKind::Source => false,
                        };
                        if !allowed_write {
                            report.push(
                                "E01_IMMUTABLE_WRITE",
                                &aloc,
                                format!("worker extern op `{}` writes immutable `{}` buffer `{buf}`", w.op, bspec.kind),
                            );
                        }
                    }
                    if is_nvme_src && *offset != 0 {
                        report.push(
                            "E01_OFFSET_OOB",
                            &aloc,
                            format!("`extern:nvme_gather_fixed` src buffer `{buf}` requires offset 0 (found {offset})"),
                        );
                    }
                    if let Some(&max_b) = buffer_max_bytes.get(buf) {
                        if *offset >= max_b {
                            report.push(
                                "E01_OFFSET_OOB",
                                &aloc,
                                format!("offset {offset} >= buffer `{buf}` max bytes {max_b}"),
                            );
                        }
                    }
                    if (is_dma_plan || is_nvme_req) && (*offset % 8 != 0) {
                        report.push(
                            "E01_OFFSET_ALIGN",
                            &aloc,
                            format!(
                                "{} buffer `{buf}` offset {offset} must be 8-byte aligned",
                                if is_dma_plan { "dma plan" } else { "nvme req" }
                            ),
                        );
                    }
                    if let Some(worst_tier) = buffer_worst_case_tier(manifest, bspec) {
                        if worker_forbids_tier(w.device, worst_tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{} worker cannot pass `{buf}` in `{worst_tier}` arena `{}`",
                                    w.device, bspec.arena
                                ),
                            );
                        }
                        if (is_dma_plan || is_nvme_req || is_nvme_dst)
                            && !matches!(worst_tier, ArenaTier::HostMapped | ArenaTier::HostPinned)
                        {
                            let role_label = if is_dma_plan {
                                "dma worker plan"
                            } else if is_nvme_req {
                                "nvme worker req"
                            } else {
                                "nvme worker dst"
                            };
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{role_label} buffer `{buf}` must stay in `host_mapped` or `host_pinned` (no overflow_arena), found `{worst_tier}`"
                                ),
                            );
                        }
                    }
                    if w.device == WorkerDevice::Dma && arena_is_unpinned_host(manifest, &bspec.arena) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            &aloc,
                            format!(
                                "dma worker cannot pass unpinned `pin_strategy: \"none\"` buffer `{buf}` in arena `{}`",
                                bspec.arena
                            ),
                        );
                    }
                    let buf_dev = manifest.arenas.get(&bspec.arena).and_then(Arena::device);
                    if is_dma {
                        if let Some(d) = buf_dev {
                            dma_vram_devices.insert(d);
                        }
                    } else if is_peer_src {
                        peer_src_dev = Some(buf_dev);
                        if buf_dev.is_none() || bspec.overflow_arena.is_some() {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "`extern:peer_copy` src `{buf}` must reside in a `vram_static` or `vram_vmm` arena"
                                ),
                            );
                        }
                    } else if is_peer_dst {
                        peer_dst_dev = Some(buf_dev);
                        if buf_dev.is_none() || bspec.overflow_arena.is_some() {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "`extern:peer_copy` dst `{buf}` must reside in a `vram_static` or `vram_vmm` arena"
                                ),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
                if is_write_slot {
                    expected_writes.insert(buf.clone());
                } else if is_dma_src || is_dma_plan || is_nvme_src || is_nvme_req || is_peer_src {
                    expected_reads.insert(buf.clone());
                }
            }
            WorkerArg::Call(CallArg::State { state, offset }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    used.states.insert(state.clone());
                    if *offset > 0 {
                        if let Some(&max_b) = state_max_bytes.get(state) {
                            if *offset >= max_b {
                                report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= state `{state}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    if let Some(aspec) = manifest.arenas.get(sspec.arena()) {
                        let tier = aspec.tier();
                        if worker_forbids_tier(w.device, tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{} worker cannot pass state `{state}` in `{tier}` arena `{}`",
                                    w.device,
                                    sspec.arena()
                                ),
                            );
                        }
                        let st_dev = aspec.device();
                        if is_dma {
                            if let Some(d) = st_dev {
                                dma_vram_devices.insert(d);
                            }
                        } else if is_peer_src {
                            peer_src_dev = Some(st_dev);
                            if st_dev.is_none() {
                                report.push(
                                    "E02_ARENA_ISOLATION",
                                    &aloc,
                                    format!("`extern:peer_copy` src state `{state}` must reside in `vram_static` or `vram_vmm`"),
                                );
                            }
                        } else if is_peer_dst {
                            peer_dst_dev = Some(st_dev);
                            if st_dev.is_none() {
                                report.push(
                                    "E02_ARENA_ISOLATION",
                                    &aloc,
                                    format!("`extern:peer_copy` dst state `{state}` must reside in `vram_static` or `vram_vmm`"),
                                );
                            }
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
                if is_write_slot {
                    expected_writes.insert(state.clone());
                } else if is_dma_src || is_peer_src {
                    expected_reads.insert(state.clone());
                }
            }
            WorkerArg::Call(CallArg::Var { var }) => {
                if manifest.vars.contains_key(var) {
                    used.vars.insert(var.clone());
                } else {
                    report.push("E01_UNKNOWN_VAR", &aloc, format!("unknown var `{var}`"));
                }
                report.push(
                    "E01_WORKER_VAR",
                    &aloc,
                    format!("worker extern args cannot reference dynamic var `{var}`"),
                );
            }
            WorkerArg::Call(CallArg::Calib { calib }) => {
                if let Some(cspec) = manifest.calib.get(calib) {
                    used.calibs.insert(calib.clone());
                    if cspec.dtype == CalibDType::F32 || cspec.min.as_u64().is_none() {
                        report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("worker extern scalar calib `{calib}` must be a non-negative integer"),
                        );
                    } else if is_nvme && ai == 3 && cspec.min.as_u64() == Some(0) {
                        report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("`extern:nvme_gather_fixed` row_bytes calib `{calib}` lower bound must be >= 1"),
                        );
                    }
                } else {
                    report.push("E01_UNKNOWN_CALIB", &aloc, format!("unknown calib `{calib}`"));
                }
            }
            WorkerArg::Call(CallArg::Constant { constant }) => {
                if let Some(val) = manifest.constants.get(constant) {
                    used.constants.insert(constant.clone());
                    match val.as_u64() {
                        Some(0) if is_nvme && ai == 3 => report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("`extern:nvme_gather_fixed` row_bytes constant `{constant}` must be >= 1"),
                        ),
                        Some(_) => {}
                        None => report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("worker extern scalar constant `{constant}` must be a non-negative integer"),
                        ),
                    }
                } else {
                    report.push("E01_UNKNOWN_CONSTANT", &aloc, format!("unknown constant `{constant}`"));
                }
            }
            WorkerArg::Call(CallArg::Expr { expr }) => {
                used.mark_expr(expr, manifest);
                let mut evars = Vec::new();
                collect_expr_vars(expr, manifest, &mut evars);
                if !evars.is_empty() {
                    report.push(
                        "E01_WORKER_VAR",
                        &aloc,
                        format!("worker extern expr cannot reference dynamic vars {evars:?}"),
                    );
                }
                match expr.eval(env_min) {
                    Ok(0) if is_nvme && ai == 3 => report.push(
                        "E01_WORKER_ARG",
                        &aloc,
                        "`extern:nvme_gather_fixed` row_bytes expr lower bound must be >= 1",
                    ),
                    Ok(_) => {}
                    Err(e) => report.push("E01_EXPR_EVAL", &aloc, format!("worker extern expr lower-bound error: {e}")),
                }
                match expr.eval(env_max) {
                    Ok(0) if is_nvme && ai == 3 => report.push(
                        "E01_WORKER_ARG",
                        &aloc,
                        "`extern:nvme_gather_fixed` row_bytes expr upper bound must be >= 1",
                    ),
                    Ok(_) => {}
                    Err(e) => report.push("E01_EXPR_EVAL", &aloc, format!("worker extern expr upper-bound error: {e}")),
                }
            }
            WorkerArg::Call(CallArg::I64 { i64: v }) => {
                if *v < 0 || (is_nvme && ai == 3 && *v == 0) {
                    report.push("E01_WORKER_ARG", &aloc, format!("invalid worker extern integer literal {v}"));
                }
            }
            WorkerArg::Call(CallArg::I32 { i32: v }) => {
                if *v < 0 || (is_nvme && ai == 3 && *v == 0) {
                    report.push("E01_WORKER_ARG", &aloc, format!("invalid worker extern integer literal {v}"));
                }
            }
            WorkerArg::Call(CallArg::I8 { i8: v }) => {
                if *v < 0 || (is_nvme && ai == 3 && *v == 0) {
                    report.push("E01_WORKER_ARG", &aloc, format!("invalid worker extern integer literal {v}"));
                }
            }
            WorkerArg::Call(CallArg::U64 { u64: 0 })
            | WorkerArg::Call(CallArg::U32 { u32: 0 })
            | WorkerArg::Call(CallArg::U8 { u8: 0 })
                if is_nvme && ai == 3 =>
            {
                report.push("E01_WORKER_ARG", &aloc, "`extern:nvme_gather_fixed` row_bytes must be >= 1");
            }
            WorkerArg::Call(_) => {}
        }
    }

    // Same-device VRAM isolation for DMA workers; cross-device enforcement for `extern:peer_copy`.
    if is_dma && dma_vram_devices.len() > 1 {
        report.push(
            "E02_DEVICE_MISMATCH",
            loc,
            format!(
                "worker extern `{}` cannot span multiple VRAM devices {:?} (use `extern:peer_copy` for cross-device copies)",
                w.op, dma_vram_devices
            ),
        );
    }
    if is_peer_copy {
        if let (Some(Some(sd)), Some(Some(dd))) = (peer_src_dev, peer_dst_dev) {
            if sd == dd {
                report.push(
                    "E02_DEVICE_MISMATCH",
                    loc,
                    format!("`extern:peer_copy` requires distinct GPU devices for src and dst (both are device {sd})"),
                );
            }
        }
    }

    // Exact directed `reads` and `writes` reconciliation.
    if is_dma || is_nvme || is_peer_copy {
        for extra in expected_reads.difference(decl_reads) {
            report.push(
                "E02_WORKER_RW_ESCAPE",
                loc,
                format!("worker.args reads `{extra}`, which is missing from worker.reads"),
            );
        }
        for missing in decl_reads.difference(&expected_reads) {
            report.push(
                "E02_WORKER_RW_MISMATCH",
                loc,
                format!("worker.reads declares `{missing}`, which is not read by worker.args"),
            );
        }
        for extra in expected_writes.difference(decl_writes) {
            report.push(
                "E02_WORKER_RW_ESCAPE",
                loc,
                format!("worker.args writes `{extra}`, which is missing from worker.writes"),
            );
        }
        for missing in decl_writes.difference(&expected_writes) {
            report.push(
                "E02_WORKER_RW_MISMATCH",
                loc,
                format!("worker.writes declares `{missing}`, which is not written by worker.args"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_manifest_op(
    manifest: &Manifest,
    w: &WorkerSpec,
    op: &OpSpec,
    buffer_max_bytes: &BTreeMap<String, u64>,
    state_max_bytes: &BTreeMap<String, u64>,
    decl_reads: &BTreeSet<String>,
    decl_writes: &BTreeSet<String>,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if w.device != WorkerDevice::Cpu {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("{} worker cannot reference manifest op `{}` (requires a matching `extern:*` op)", w.device, w.op),
        );
    }
    if w.device == WorkerDevice::Cpu {
        if op.implementation.launches.len() != 1 {
            report.push(
                "E01_WORKER_MULTI_LAUNCH",
                loc,
                format!(
                    "cpu worker op `{}` must have exactly 1 launch (found {})",
                    w.op,
                    op.implementation.launches.len()
                ),
            );
        }
        if !op.scratch.is_empty() {
            report.push(
                "E01_WORKER_SCRATCH",
                loc,
                format!(
                    "cpu worker op `{}` cannot declare op scratch ({:?})",
                    w.op,
                    op.scratch.keys().collect::<Vec<_>>()
                ),
            );
        }
    }
    for (li, launch) in op.implementation.launches.iter().enumerate() {
        let lloc = format!("{loc} (op `{}` launch[{li}])", w.op);
        if w.device == WorkerDevice::Cpu && launch.when().is_some() {
            report.push(
                "E01_WORKER_WHEN",
                &lloc,
                format!("cpu worker op `{}` launch cannot have a `when` guard", w.op),
            );
        }
        match launch {
            Launch::Module(m) => {
                if let Some(mspec) = manifest.modules.get(&m.module) {
                    if w.device == WorkerDevice::Cpu && mspec.target != ModuleTarget::CpuCabi {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            &lloc,
                            format!(
                                "cpu worker cannot run `{}` module `{}` (requires cpu_cabi)",
                                mspec.target, m.module
                            ),
                        );
                    }
                }
                if w.device == WorkerDevice::Cpu {
                    if let Some(largs) = &m.args {
                        for larg in largs {
                            if let LaunchArg::Pack { pack } = larg {
                                for field in &pack.fields {
                                    match &field.src {
                                        PackFieldSrc::Scratch(s) => report.push(
                                            "E01_WORKER_PACK_SRC",
                                            &lloc,
                                            format!("cpu worker pack cannot reference op scratch `{s}`"),
                                        ),
                                        PackFieldSrc::Var(v) => report.push(
                                            "E01_WORKER_PACK_SRC",
                                            &lloc,
                                            format!("cpu worker pack cannot reference dynamic var `{v}`"),
                                        ),
                                        PackFieldSrc::Expr(e) => {
                                            let mut evars = Vec::new();
                                            collect_expr_vars(e, manifest, &mut evars);
                                            if !evars.is_empty() {
                                                report.push(
                                                    "E01_WORKER_PACK_SRC",
                                                    &lloc,
                                                    format!(
                                                        "cpu worker pack expr cannot reference dynamic vars {evars:?}"
                                                    ),
                                                );
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Launch::Builtin(b) => {
                if w.device == WorkerDevice::Cpu {
                    report.push(
                        "E02_ARENA_ISOLATION",
                        &lloc,
                        format!("cpu worker cannot run builtin launch `{}` (requires cpu_cabi module)", b.entry),
                    );
                }
            }
        }
    }
    if w.args.len() != op.params.len() {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("worker.args has {} items, but op `{}` expects {} params", w.args.len(), w.op, op.params.len()),
        );
    }
    let mut arg_reads = BTreeSet::new();
    let mut arg_writes = BTreeSet::new();
    for (ai, (warg, param)) in w.args.iter().zip(&op.params).enumerate() {
        let aloc = format!("{loc}.args[{ai}]");
        match (warg, param) {
            (WorkerArg::WatchValue { watch_value }, ParamType::Scalar(st)) => {
                if !watch_value {
                    report.push("E01_WORKER_ARG", &aloc, "watch_value must be `true`");
                }
                if !matches!(st, ScalarType::U64 | ScalarType::I64 | ScalarType::U32 | ScalarType::I32) {
                    report.push(
                        "E01_ARG_TYPE",
                        &aloc,
                        format!("watch_value requires integer scalar param, found `{st}`"),
                    );
                }
            }
            (WorkerArg::WatchValue { .. }, other) => {
                report.push("E01_ARG_TYPE", &aloc, format!("watch_value cannot bind to param `{other}`"));
            }
            (WorkerArg::Call(CallArg::Buf { buf, offset }), ParamType::Buf { dir, dtype, arena }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    used.buffers.insert(buf.clone());
                    if bspec.dtype != *dtype {
                        report.push(
                            "E01_ARG_DTYPE",
                            &aloc,
                            format!("buffer `{buf}` has dtype `{}`, op expects `{dtype}`", bspec.dtype),
                        );
                    }
                    if let Some(req) = arena {
                        if !arena_matches_constraint(manifest, &bspec.arena, req) {
                            report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!("buffer `{buf}` is in arena `{}`, op param requires `@{req}`", bspec.arena),
                            );
                        }
                    }
                    if *offset > 0 {
                        if let Some(&max_b) = buffer_max_bytes.get(buf) {
                            if *offset >= max_b {
                                report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= buffer `{buf}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    if let Some(worst_tier) = buffer_worst_case_tier(manifest, bspec) {
                        if worker_forbids_tier(w.device, worst_tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{} worker cannot pass `{buf}` in `{worst_tier}` arena `{}`",
                                    w.device, bspec.arena
                                ),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
                if matches!(dir, Dir::In | Dir::InOut) {
                    arg_reads.insert(buf.clone());
                }
                if matches!(dir, Dir::Out | Dir::InOut) {
                    arg_writes.insert(buf.clone());
                }
            }
            (WorkerArg::Call(CallArg::State { state, offset }), ParamType::State { dir, arena }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    used.states.insert(state.clone());
                    if *offset > 0 {
                        if let Some(&max_b) = state_max_bytes.get(state) {
                            if *offset >= max_b {
                                report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= state `{state}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    if let Some(req) = arena {
                        if !arena_matches_constraint(manifest, sspec.arena(), req) {
                            report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!("state `{state}` is in arena `{}`, op param requires `@{req}`", sspec.arena()),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
                if matches!(dir, Dir::In | Dir::InOut) {
                    arg_reads.insert(state.clone());
                }
                if matches!(dir, Dir::Out | Dir::InOut) {
                    arg_writes.insert(state.clone());
                }
            }
            (WorkerArg::Call(carg), ParamType::Scalar(st)) => {
                match carg {
                    CallArg::Var { var } => {
                        report.push(
                            "E01_WORKER_VAR",
                            &aloc,
                            format!("cpu worker args cannot reference dynamic var `{var}`"),
                        );
                    }
                    CallArg::Expr { expr } => {
                        let mut evars = Vec::new();
                        collect_expr_vars(expr, manifest, &mut evars);
                        if !evars.is_empty() {
                            report.push(
                                "E01_WORKER_VAR",
                                &aloc,
                                format!("cpu worker expr arg cannot reference dynamic vars {evars:?}"),
                            );
                        }
                    }
                    _ => {}
                }
                check_scalar_arg_compat(*st, carg, manifest, env_max, env_min, used, &aloc, report);
            }
            (WorkerArg::Call(carg), other) => {
                report.push(
                    "E01_ARG_TYPE",
                    &aloc,
                    format!("worker arg `{carg:?}` is incompatible with op param `{other}`"),
                );
            }
        }
    }
    for extra in arg_reads.difference(decl_reads) {
        report.push(
            "E02_WORKER_RW_ESCAPE",
            loc,
            format!("worker.args reads `{extra}`, which is missing from worker.reads"),
        );
    }
    for missing in decl_reads.difference(&arg_reads) {
        report.push(
            "E02_WORKER_RW_MISMATCH",
            loc,
            format!("worker.reads declares `{missing}`, which is not read by worker.args"),
        );
    }
    for extra in arg_writes.difference(decl_writes) {
        report.push(
            "E02_WORKER_RW_ESCAPE",
            loc,
            format!("worker.args writes `{extra}`, which is missing from worker.writes"),
        );
    }
    for missing in decl_writes.difference(&arg_writes) {
        report.push(
            "E02_WORKER_RW_MISMATCH",
            loc,
            format!("worker.writes declares `{missing}`, which is not written by worker.args"),
        );
    }
}

// ---------------------------------------------------------------------------
// Rules 1f, 2c, 3b, 4, 5b, 6, 7: Programs & Calls
// ---------------------------------------------------------------------------

fn verify_rule1_to_7_programs(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let total_tokens_var_max = ctx.total_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);
    let num_seqs_var_max = ctx.num_seqs_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);
    let mut seen_program_roles: BTreeMap<ProgramRole, &str> = BTreeMap::new();

    for (pname, prog) in &manifest.programs {
        let ploc = format!("programs.{pname}");
        let role_count =
            (prog.derive as u8) + (prog.init as u8) + (prog.step.is_some() as u8) + (prog.role.is_some() as u8);
        if role_count > 1 {
            ctx.report.push(
                "E01_PROGRAM_ROLE",
                &ploc,
                "program roles `derive`, `init`, `step`, and auxiliary `role` are mutually exclusive",
            );
        }
        if let Some(role) = prog.role {
            if let Some(prev) = seen_program_roles.insert(role, pname.as_str()) {
                ctx.report.push(
                    "E01_PROGRAM_ROLE",
                    &ploc,
                    format!("multiple programs declare role `{role}`: `{prev}` and `{pname}`"),
                );
            }
        }
        if let Some(step) = prog.step {
            if step.max_seqs == 0 {
                ctx.report.push("E01_STEP_SHAPE", &ploc, "step.max_seqs must be >= 1");
            }
            if let TokensPerSeq::Fixed(k) = step.tokens_per_seq {
                if k == 0 {
                    ctx.report.push("E01_STEP_SHAPE", &ploc, "step.tokens_per_seq must be >= 1 or \"var\"");
                } else if let Some(ttmax) = total_tokens_var_max {
                    if step.max_seqs.saturating_mul(k) > ttmax {
                        ctx.report.push(
                            "E01_STEP_SHAPE",
                            &ploc,
                            format!(
                                "step.max_seqs * tokens_per_seq ({} * {k}) exceeds total_tokens var max ({ttmax})",
                                step.max_seqs
                            ),
                        );
                    }
                }
            }
            if let Some(smax) = num_seqs_var_max {
                if step.max_seqs > smax {
                    ctx.report.push(
                        "E01_STEP_SHAPE",
                        &ploc,
                        format!("step.max_seqs ({}) exceeds num_seqs var max ({smax})", step.max_seqs),
                    );
                }
            }
        }
        if prog.calls.is_empty() {
            ctx.report.push("E01_PROGRAM_EMPTY", &ploc, "program must have at least one call");
            continue;
        }

        let mut active_worker_set: BTreeSet<String> = BTreeSet::new();
        for wname in &prog.active_workers {
            if !active_worker_set.insert(wname.clone()) {
                ctx.report.push("E01_DUPLICATE_ACTIVE_WORKER", &ploc, format!("duplicate active_worker `{wname}`"));
            }
            if manifest.workers.contains_key(wname) {
                ctx.used.workers.insert(wname.clone());
            } else {
                ctx.report.push(
                    "E01_UNKNOWN_WORKER",
                    &ploc,
                    format!("active_workers references unknown worker `{wname}`"),
                );
            }
        }

        // Validate `transient_vmm_states` (must exist, reside in `vram_vmm`, and allow shrinking to 0).
        if !prog.transient_vmm_states.is_empty() {
            let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };
            let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
            let mut seen_transient: BTreeSet<&str> = BTreeSet::new();
            for st_name in &prog.transient_vmm_states {
                let tloc = format!("{ploc}.transient_vmm_states");
                if !seen_transient.insert(st_name.as_str()) {
                    ctx.report.push(
                        "E01_TRANSIENT_VMM_STATE",
                        &tloc,
                        format!("duplicate transient_vmm_states entry `{st_name}`"),
                    );
                    continue;
                }
                let Some(st_spec) = manifest.states.get(st_name) else {
                    ctx.report.push(
                        "E01_UNKNOWN_STATE",
                        &tloc,
                        format!("transient_vmm_states references unknown state `{st_name}`"),
                    );
                    continue;
                };
                ctx.used.states.insert(st_name.clone());
                let is_vmm = matches!(manifest.arenas.get(st_spec.arena()), Some(Arena::VramVmm { .. }));
                if !is_vmm {
                    ctx.report.push(
                        "E01_TRANSIENT_VMM_STATE",
                        &tloc,
                        format!(
                            "transient VMM state `{st_name}` must reside in a `vram_vmm` arena (found arena `{}`)",
                            st_spec.arena()
                        ),
                    );
                    continue;
                }
                let has_state_cap = manifest.buffers.values().any(|b| {
                    b.fill == Some(Fill::StateCapacity)
                        && b.domain.as_ref().and_then(|d| d.capacity_of.as_deref()) == Some(st_name.as_str())
                });
                let can_shrink_to_zero = match st_spec {
                    StateSpec::BytePool { min_bytes, max_bytes, .. } => {
                        if max_bytes.is_none() {
                            ctx.report.push(
                                "E01_TRANSIENT_VMM_STATE",
                                &tloc,
                                format!(
                                    "transient VMM byte_pool state `{st_name}` must declare `max_bytes` so its borrow footprint is bounded"
                                ),
                            );
                        }
                        *min_bytes == 0
                    }
                    StateSpec::PagedTokens { min_pages, initial_pages, .. } => match min_pages {
                        Some(mp) => mp.eval(&env_min) == Ok(0) && mp.eval(&env_max) == Ok(0),
                        None => initial_pages.is_none() || has_state_cap,
                    },
                    StateSpec::PerSeq { .. } => has_state_cap,
                };
                if !can_shrink_to_zero {
                    ctx.report.push(
                        "E01_TRANSIENT_VMM_STATE",
                        &tloc,
                        format!(
                            "transient VMM state `{st_name}` must allow shrinking to 0 bytes (set `min_bytes: 0`, `min_pages: 0`, omit `initial_pages`, or attach a `state_capacity` fill)"
                        ),
                    );
                }
            }
        }

        let mut call_waits: Vec<Vec<CallWait>> = vec![Vec::new(); prog.calls.len()];
        for (ci, call) in prog.calls.iter().enumerate() {
            verify_program_call(ctx, pname, prog, ci, call, &active_worker_set, &mut call_waits[ci]);
        }

        verify_program_liveness_and_races(manifest, pname, prog, &active_worker_set, &call_waits, &mut ctx.report);
    }
}

#[derive(Debug, Clone)]
struct CallWait {
    sig_buf: String,
    offset: u64,
    when: Option<When>,
}

struct CallLaunchKinds {
    has_gpu_launch: bool,
    has_cpu_launch: bool,
    has_dma_extern: bool,
    has_peer_copy: bool,
}

fn verify_program_call<'a>(
    ctx: &mut VerifyCtx<'a>,
    pname: &str,
    prog: &ProgramSpec,
    ci: usize,
    call: &'a Call,
    active_worker_set: &BTreeSet<String>,
    call_waits_out: &mut Vec<CallWait>,
) {
    let manifest = ctx.manifest;
    let ploc = format!("programs.{pname}");
    let cloc = match &call.label {
        Some(lbl) => format!("{ploc}.calls[{ci}]({lbl})"),
        None => format!("{ploc}.calls[{ci}]"),
    };

    let update_on_set = verify_call_metadata(ctx, pname, prog, ci, call, active_worker_set, &cloc);

    let Some(op) = manifest.ops.get(&call.op) else {
        ctx.report.push("E01_UNKNOWN_OP", &cloc, format!("unknown op `{}`", call.op));
        return;
    };
    ctx.used.ops.insert(call.op.clone());

    if call.args.len() != op.params.len() {
        ctx.report.push(
            "E01_CALL_ARITY",
            &cloc,
            format!("call passes {} args, but op `{}` expects {} params", call.args.len(), call.op, op.params.len()),
        );
    }

    let kinds = classify_and_verify_call_op_launches(manifest, pname, prog, call, op, &cloc, &mut ctx.report);
    verify_call_args(ctx, pname, prog, call, op, &kinds, &cloc);
    verify_call_memop_launches(ctx, prog, call, op, &cloc, call_waits_out);

    // Rule 7b: CUDA Graph var discipline on grid, shared_mem, when, builtins, and args
    if prog.graph {
        verify_rule7_graph_var_discipline(manifest, op, call, &update_on_set, &cloc, &mut ctx.report);
    }
}

fn verify_call_metadata<'a>(
    ctx: &mut VerifyCtx<'_>,
    pname: &str,
    prog: &ProgramSpec,
    ci: usize,
    call: &'a Call,
    active_worker_set: &BTreeSet<String>,
    cloc: &str,
) -> BTreeSet<&'a str> {
    let manifest = ctx.manifest;

    if call.preserve_on_reset && !prog.init {
        ctx.report.push(
            "E01_PRESERVE_ON_RESET",
            cloc,
            format!("`preserve_on_reset: true` on a call is only valid inside an `init: true` program (`{pname}` is not `init: true`)"),
        );
    }

    // Rule 1: `after` indices strictly < ci, no duplicates
    let mut seen_after = BTreeSet::new();
    for &dep in &call.after {
        if dep >= ci {
            ctx.report.push(
                "E01_AFTER_ORDER",
                cloc,
                format!("`after` index {dep} must be strictly less than call index {ci}"),
            );
        }
        if !seen_after.insert(dep) {
            ctx.report.push("E01_AFTER_DUP", cloc, format!("duplicate `after` index {dep}"));
        }
    }

    // Validate triggers_worker
    if let Some(wname) = &call.triggers_worker {
        if manifest.workers.contains_key(wname) {
            ctx.used.workers.insert(wname.clone());
            if !active_worker_set.contains(wname) {
                ctx.report.push(
                    "E04_TRIGGER_INACTIVE_WORKER",
                    cloc,
                    format!("triggers_worker `{wname}` is not listed in program.active_workers"),
                );
            }
        } else {
            ctx.report.push("E01_UNKNOWN_WORKER", cloc, format!("triggers_worker references unknown worker `{wname}`"));
        }
    }

    // Validate bypass_signals
    for sig in &call.bypass_signals {
        if manifest.buffers.contains_key(sig) {
            ctx.used.buffers.insert(sig.clone());
        } else {
            ctx.report.push("E01_UNKNOWN_BUFFER", cloc, format!("bypass_signals references unknown buffer `{sig}`"));
        }
    }

    // Validate update_on
    let mut update_on_set: BTreeSet<&'a str> = BTreeSet::new();
    for vname in &call.update_on {
        if let Some(vspec) = manifest.vars.get(vname) {
            ctx.used.vars.insert(vname.clone());
            update_on_set.insert(vname.as_str());
            if vspec.graph_mode != GraphMode::UpdateNode {
                ctx.report.push(
                    "E07_UPDATE_ON_MODE",
                    cloc,
                    format!("update_on var `{vname}` has graph_mode `{:?}`, expected `update_node`", vspec.graph_mode),
                );
            }
        } else {
            ctx.report.push("E01_UNKNOWN_VAR", cloc, format!("update_on references unknown var `{vname}`"));
        }
    }

    update_on_set
}

fn classify_and_verify_call_op_launches(
    manifest: &Manifest,
    pname: &str,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    cloc: &str,
    report: &mut VerifyReport,
) -> CallLaunchKinds {
    let mut has_gpu_launch = false;
    let mut has_cpu_launch = false;
    let mut has_dma_extern = false;
    let mut has_peer_copy = false;
    let mut has_host_blocking_extern = false;

    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                if let Some(mspec) = manifest.modules.get(&m.module) {
                    match mspec.target {
                        ModuleTarget::Cubin | ModuleTarget::Hsaco | ModuleTarget::Metallib => has_gpu_launch = true,
                        ModuleTarget::CpuCabi => has_cpu_launch = true,
                        ModuleTarget::TvmFfi => {}
                    }
                }
            }
            Launch::Builtin(b) => {
                if b.entry.starts_with("extern:cublaslt_") {
                    has_gpu_launch = true;
                } else if b.entry == "extern:dma_gather_2d" {
                    has_dma_extern = true;
                } else if b.entry == "extern:peer_copy" {
                    has_peer_copy = true;
                } else if b.entry == "extern:dma_gather_batch" || b.entry == "extern:nvme_gather_fixed" {
                    report.push(
                        "E02_ARENA_ISOLATION",
                        cloc,
                        format!(
                            "worker-only extern `{}` in op `{}` cannot be called directly from program `{pname}` (dispatch via a resident worker)",
                            b.entry, call.op
                        ),
                    );
                    if b.entry.starts_with("extern:nvme_") {
                        has_host_blocking_extern = true;
                    } else {
                        has_dma_extern = true;
                    }
                } else if b.entry.starts_with("extern:nvme_")
                    || b.entry.starts_with("extern:host_")
                    || b.entry.starts_with("extern:sync")
                {
                    has_host_blocking_extern = true;
                }
            }
        }
    }

    if prog.graph && (has_cpu_launch || has_host_blocking_extern) {
        report.push(
            "E07_GRAPH_HOST_BLOCKING",
            cloc,
            format!(
                "program `{pname}` has `graph: true`, which forbids host-blocking op `{}` (move CPU/NVMe work to an out-of-graph worker)",
                call.op
            ),
        );
    }

    CallLaunchKinds { has_gpu_launch, has_cpu_launch, has_dma_extern, has_peer_copy }
}

fn verify_call_args(
    ctx: &mut VerifyCtx<'_>,
    pname: &str,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    kinds: &CallLaunchKinds,
    cloc: &str,
) {
    let manifest = ctx.manifest;
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };

    // Call args against op params + Rule 2 call-site arena isolation
    for (ai, (arg, param)) in call.args.iter().zip(&op.params).enumerate() {
        let aloc = format!("{cloc}.args[{ai}]");
        match (arg, param) {
            (CallArg::Buf { buf, offset }, ParamType::Buf { dir, dtype, arena }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    ctx.used.buffers.insert(buf.clone());
                    if bspec.dtype != *dtype {
                        ctx.report.push(
                            "E01_ARG_DTYPE",
                            &aloc,
                            format!("buffer `{buf}` has dtype `{}`, op `{}` expects `{dtype}`", bspec.dtype, call.op),
                        );
                    }
                    if let Some(req) = arena {
                        if !arena_matches_constraint(manifest, &bspec.arena, req) {
                            ctx.report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!(
                                    "buffer `{buf}` is in arena `{}`, op `{}` requires `@{req}`",
                                    bspec.arena, call.op
                                ),
                            );
                        }
                    }
                    if *offset > 0 {
                        if let Some(&max_b) = ctx.buffer_max_bytes.get(buf) {
                            if *offset >= max_b {
                                ctx.report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= buffer `{buf}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    let is_write = matches!(dir, Dir::Out | Dir::InOut);
                    if is_write {
                        let allowed_write = match bspec.kind {
                            BufferKind::Workspace | BufferKind::Carry | BufferKind::Output => true,
                            BufferKind::Weight => prog.derive,
                            BufferKind::Input | BufferKind::Source => false,
                        };
                        if !allowed_write {
                            ctx.report.push(
                                "E01_IMMUTABLE_WRITE",
                                &aloc,
                                format!("cannot write `{}` buffer `{buf}` in program `{pname}`", bspec.kind),
                            );
                        }
                        if prog.derive && bspec.overflow_arena.is_some() {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "derive program `{pname}` cannot write buffer `{buf}` with `overflow_arena` `{}` (derived buffers must reside in RAM/VRAM, not NVMe overflow)",
                                    bspec.overflow_arena.as_deref().unwrap_or("")
                                ),
                            );
                        }
                    }
                    if bspec.kind == BufferKind::Source && !prog.derive {
                        ctx.report.push(
                            "E01_SOURCE_OUTSIDE_DERIVE",
                            &aloc,
                            format!("`source` buffer `{buf}` may only be read in a `derive: true` program"),
                        );
                    }
                    if let Some(worst_tier) = buffer_worst_case_tier(manifest, bspec) {
                        let extra = if bspec.overflow_arena.is_some() { " (via overflow_arena)" } else { "" };
                        if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                            && worst_tier == ArenaTier::NvmeDirect
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("GPU/DMA op `{}` cannot access nvme_direct buffer `{buf}`{extra}", call.op),
                            );
                        }
                        if kinds.has_cpu_launch
                            && matches!(worst_tier, ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("cpu_cabi op `{}` cannot access `{worst_tier}` buffer `{buf}`{extra}", call.op),
                            );
                        }
                    }
                    if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                        && arena_is_unpinned_host(manifest, &bspec.arena)
                    {
                        ctx.report.push(
                            "E02_ARENA_ISOLATION",
                            &aloc,
                            format!(
                                "GPU/DMA op `{}` cannot access unpinned `pin_strategy: \"none\"` buffer `{buf}` in arena `{}`",
                                call.op, bspec.arena
                            ),
                        );
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
            }
            (CallArg::State { state, offset }, ParamType::State { arena, .. }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    ctx.used.states.insert(state.clone());
                    if *offset > 0 {
                        if let Some(&max_b) = ctx.state_max_bytes.get(state) {
                            if *offset >= max_b {
                                ctx.report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= state `{state}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    let mut effective_arena = sspec.arena();
                    if let Some(req) = arena {
                        if arena_matches_constraint(manifest, sspec.arena(), req) {
                            effective_arena = sspec.arena();
                        } else if let Some(ba) =
                            sspec.backing_arena().filter(|ba| arena_matches_constraint(manifest, ba, req))
                        {
                            effective_arena = ba;
                        } else {
                            ctx.report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!(
                                    "state `{state}` is in arena `{}`, op `{}` requires `@{req}`",
                                    sspec.arena(),
                                    call.op
                                ),
                            );
                        }
                    }
                    if let Some(aspec) = manifest.arenas.get(effective_arena) {
                        let tier = aspec.tier();
                        if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                            && tier == ArenaTier::NvmeDirect
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("GPU/DMA op `{}` cannot access nvme_direct state `{state}`", call.op),
                            );
                        }
                        if kinds.has_cpu_launch
                            && matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("cpu_cabi op `{}` cannot access `{tier}` state `{state}`", call.op),
                            );
                        }
                    }
                    if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                        && arena_is_unpinned_host(manifest, effective_arena)
                    {
                        ctx.report.push(
                            "E02_ARENA_ISOLATION",
                            &aloc,
                            format!(
                                "GPU/DMA op `{}` cannot access unpinned `pin_strategy: \"none\"` state `{state}` in arena `{effective_arena}`",
                                call.op
                            ),
                        );
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
            }
            (carg, ParamType::Scalar(st)) => {
                check_scalar_arg_compat(*st, carg, manifest, &env_max, &env_min, &mut ctx.used, &aloc, &mut ctx.report);
            }
            (carg, other) => {
                ctx.report.push(
                    "E01_ARG_TYPE",
                    &aloc,
                    format!("call arg `{carg:?}` is incompatible with op param `{other}`"),
                );
            }
        }
    }

    // `extern:dma_gather_2d` inside `graph: true` programs cannot perform H2H memcpy nodes.
    if prog.graph && kinds.has_dma_extern {
        for launch in &op.implementation.launches {
            let Launch::Builtin(b) = launch else { continue };
            if b.entry != "extern:dma_gather_2d" {
                continue;
            }
            let default_args: Vec<LaunchArg>;
            let largs: &[LaunchArg] = match &b.args {
                Some(a) => a.as_slice(),
                None => {
                    default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
                    &default_args
                }
            };
            if largs.len() >= 2 {
                let src_tier = resolve_call_launch_arg_tier(manifest, op, call, &largs[0]);
                let dst_tier = resolve_call_launch_arg_tier(manifest, op, call, &largs[1]);
                if matches!(src_tier, Some(ArenaTier::HostPinned | ArenaTier::HostMapped))
                    && matches!(dst_tier, Some(ArenaTier::HostPinned | ArenaTier::HostMapped))
                {
                    ctx.report.push(
                        "E07_GRAPH_H2H_DMA",
                        cloc,
                        format!(
                            "`extern:dma_gather_2d` in `graph: true` program `{pname}` cannot perform host-to-host copy (`{}` -> `{}`)",
                            src_tier.expect("matched"),
                            dst_tier.expect("matched"),
                        ),
                    );
                }
            }
        }
    }
    // Rule 2: Same-device VRAM isolation for GPU / cuBLASLt / DMA launches, and explicit
    // cross-device `vram_* -> vram_*` enforcement for `extern:peer_copy`.
    verify_call_device_isolation(manifest, op, call, cloc, &mut ctx.report);
}

fn resolve_call_arg_vram_device(manifest: &Manifest, op: &OpSpec, call: &Call, param_idx: usize) -> Option<u32> {
    match call.args.get(param_idx)? {
        CallArg::Buf { buf, .. } => {
            let bspec = manifest.buffers.get(buf)?;
            if bspec.overflow_arena.is_some() {
                return None;
            }
            manifest.arenas.get(&bspec.arena).and_then(Arena::device)
        }
        CallArg::State { state, .. } => {
            let sspec = manifest.states.get(state)?;
            let effective = match op.params.get(param_idx) {
                Some(ParamType::State { arena: Some(req), .. })
                    if !arena_matches_constraint(manifest, sspec.arena(), req) =>
                {
                    sspec
                        .backing_arena()
                        .filter(|ba| arena_matches_constraint(manifest, ba, req))
                        .unwrap_or_else(|| sspec.arena())
                }
                _ => sspec.arena(),
            };
            manifest.arenas.get(effective).and_then(Arena::device)
        }
        _ => None,
    }
}

fn collect_launch_arg_vram_devices(
    manifest: &Manifest,
    op: &OpSpec,
    call: &Call,
    larg: &LaunchArg,
    out: &mut BTreeSet<u32>,
) {
    match larg {
        LaunchArg::Param { param } => {
            if let Some(dev) = resolve_call_arg_vram_device(manifest, op, call, *param) {
                out.insert(dev);
            }
        }
        LaunchArg::Scratch { scratch } => {
            if let Some(sspec) = op.scratch.get(scratch) {
                if let Some(dev) = sspec.arena.as_deref().and_then(|a| manifest.arenas.get(a)).and_then(Arena::device) {
                    out.insert(dev);
                }
            }
        }
        LaunchArg::Pack { pack } => {
            for field in &pack.fields {
                match &field.src {
                    PackFieldSrc::Param(pidx) => {
                        if let Some(dev) = resolve_call_arg_vram_device(manifest, op, call, *pidx) {
                            out.insert(dev);
                        }
                    }
                    PackFieldSrc::Scratch(sname) => {
                        if let Some(sspec) = op.scratch.get(sname) {
                            if let Some(dev) =
                                sspec.arena.as_deref().and_then(|a| manifest.arenas.get(a)).and_then(Arena::device)
                            {
                                out.insert(dev);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn resolve_peer_copy_arg_device(
    manifest: &Manifest,
    op: &OpSpec,
    call: &Call,
    larg: &LaunchArg,
) -> Option<Option<u32>> {
    match larg {
        LaunchArg::Param { param } => match call.args.get(*param) {
            Some(CallArg::Buf { buf, .. }) => {
                let bspec = manifest.buffers.get(buf)?;
                if bspec.overflow_arena.is_some() {
                    return Some(None);
                }
                Some(manifest.arenas.get(&bspec.arena).and_then(Arena::device))
            }
            Some(CallArg::State { state, .. }) => {
                let _ = manifest.states.get(state)?;
                Some(resolve_call_arg_vram_device(manifest, op, call, *param))
            }
            _ => None,
        },
        LaunchArg::Scratch { scratch } => {
            let sspec = op.scratch.get(scratch)?;
            match sspec.arena.as_deref() {
                Some(a) => Some(manifest.arenas.get(a).and_then(Arena::device)),
                None => Some(Some(0)),
            }
        }
        _ => None,
    }
}

fn verify_call_device_isolation(manifest: &Manifest, op: &OpSpec, call: &Call, cloc: &str, report: &mut VerifyReport) {
    let default_args: Vec<LaunchArg> = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                let is_gpu = manifest.modules.get(&m.module).is_some_and(|ms| {
                    matches!(ms.target, ModuleTarget::Cubin | ModuleTarget::Hsaco | ModuleTarget::Metallib)
                });
                if !is_gpu {
                    continue;
                }
                let largs = m.args.as_deref().unwrap_or(&default_args);
                let mut devices = BTreeSet::new();
                for la in largs {
                    collect_launch_arg_vram_devices(manifest, op, call, la, &mut devices);
                }
                if devices.len() > 1 {
                    report.push(
                        "E02_DEVICE_MISMATCH",
                        cloc,
                        format!(
                            "GPU op `{}` accesses VRAM arenas/states across multiple devices {:?} in one launch (use `extern:peer_copy` between devices)",
                            call.op, devices
                        ),
                    );
                }
            }
            Launch::Builtin(b) => {
                let largs = b.args.as_deref().unwrap_or(&default_args);
                if b.entry == "extern:peer_copy" {
                    if largs.len() >= 2 {
                        let src_dev = resolve_peer_copy_arg_device(manifest, op, call, &largs[0]);
                        let dst_dev = resolve_peer_copy_arg_device(manifest, op, call, &largs[1]);
                        if matches!(src_dev, Some(None)) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                cloc,
                                format!(
                                    "`extern:peer_copy` in op `{}` requires `src` (arg 0) to reside in a `vram_static` or `vram_vmm` arena",
                                    call.op
                                ),
                            );
                        }
                        if matches!(dst_dev, Some(None)) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                cloc,
                                format!(
                                    "`extern:peer_copy` in op `{}` requires `dst` (arg 1) to reside in a `vram_static` or `vram_vmm` arena",
                                    call.op
                                ),
                            );
                        }
                        if let (Some(Some(sd)), Some(Some(dd))) = (src_dev, dst_dev) {
                            if sd == dd {
                                report.push(
                                    "E02_DEVICE_MISMATCH",
                                    cloc,
                                    format!(
                                        "`extern:peer_copy` in op `{}` requires distinct GPU devices for src and dst (both are device {sd})",
                                        call.op
                                    ),
                                );
                            }
                        }
                    }
                } else if b.entry.starts_with("extern:cublaslt_") || b.entry == "extern:dma_gather_2d" {
                    let mut devices = BTreeSet::new();
                    for la in largs {
                        collect_launch_arg_vram_devices(manifest, op, call, la, &mut devices);
                    }
                    if devices.len() > 1 {
                        report.push(
                            "E02_DEVICE_MISMATCH",
                            cloc,
                            format!(
                                "`{}` in op `{}` cannot access VRAM arenas/states across multiple devices {:?} (use `extern:peer_copy`)",
                                b.entry, call.op, devices
                            ),
                        );
                    }
                }
            }
        }
    }
}

fn resolve_call_launch_arg_tier(manifest: &Manifest, op: &OpSpec, call: &Call, larg: &LaunchArg) -> Option<ArenaTier> {
    match larg {
        LaunchArg::Param { param } => match call.args.get(*param) {
            Some(CallArg::Buf { buf, .. }) => {
                manifest.buffers.get(buf).and_then(|b| buffer_worst_case_tier(manifest, b))
            }
            Some(CallArg::State { state, .. }) => {
                let sspec = manifest.states.get(state)?;
                let effective = match op.params.get(*param) {
                    Some(ParamType::State { arena: Some(req), .. })
                        if !arena_matches_constraint(manifest, sspec.arena(), req) =>
                    {
                        sspec
                            .backing_arena()
                            .filter(|ba| arena_matches_constraint(manifest, ba, req))
                            .unwrap_or_else(|| sspec.arena())
                    }
                    _ => sspec.arena(),
                };
                manifest.arenas.get(effective).map(|a| a.tier())
            }
            _ => None,
        },
        LaunchArg::Scratch { scratch } => {
            let sspec = op.scratch.get(scratch)?;
            match sspec.arena.as_deref() {
                Some(a) => manifest.arenas.get(a).map(|ar| ar.tier()),
                None => Some(ArenaTier::VramStatic),
            }
        }
        _ => None,
    }
}

fn verify_call_memop_launches(
    ctx: &mut VerifyCtx<'_>,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    cloc: &str,
    call_waits_out: &mut Vec<CallWait>,
) {
    let manifest = ctx.manifest;
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        let Some(minfo) = parse_memop(&b.entry) else { continue };
        let default_args: Vec<LaunchArg>;
        let largs: &[LaunchArg] = match &b.args {
            Some(a) => a.as_slice(),
            None => {
                default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
                &default_args
            }
        };
        let Some(LaunchArg::Param { param: pidx }) = largs.first() else {
            // Non-Param target already reported as E02_MEMOP_TARGET / E02_MEMOP_ARITY in verify_builtin_launch.
            continue;
        };
        let Some(CallArg::Buf { buf, offset }) = call.args.get(*pidx) else { continue };
        let Some(bspec) = manifest.buffers.get(buf) else { continue };

        if bspec.dtype != minfo.dtype {
            ctx.report.push(
                "E02_MEMOP_WIDTH",
                cloc,
                format!("`{}` requires buffer<{}>, but `{buf}` is `{}`", b.entry, minfo.dtype, bspec.dtype),
            );
        }
        match manifest.arenas.get(&bspec.arena) {
            Some(Arena::HostMapped { coherent: true, .. }) => {
                ctx.signal_buf_accesses
                    .entry(buf.clone())
                    .or_default()
                    .push((*offset, format!("{cloc} ({})", b.entry)));
                if prog.graph {
                    ctx.replay_reset_required.entry(buf.clone()).or_insert_with(|| format!("{cloc} ({})", b.entry));
                }
            }
            Some(Arena::HostMapped { coherent: false, .. }) => {
                ctx.report.push(
                    "E02_MEMOP_ARENA",
                    cloc,
                    format!("`{}` requires coherent host_mapped arena on `{buf}`", b.entry),
                );
            }
            Some(Arena::VramStatic { .. } | Arena::VramVmm { .. }) => {
                if prog.graph {
                    ctx.report.push(
                        "E05_REPLAY_UNSAFE",
                        cloc,
                        format!(
                            "`{}` in `graph: true` program cannot target VRAM buffer `{buf}` (memop targets under `graph: true` must be coherent `host_mapped` with `reset_before_exec: 0`)",
                            b.entry
                        ),
                    );
                }
            }
            Some(other) => {
                ctx.report.push(
                    "E02_MEMOP_ARENA",
                    cloc,
                    format!(
                        "`{}` cannot target `{}` buffer `{buf}` (must be host_mapped or coherent VRAM)",
                        b.entry,
                        other.tier()
                    ),
                );
            }
            None => {}
        }
        if minfo.is_wait {
            call_waits_out.push(CallWait { sig_buf: buf.clone(), offset: *offset, when: b.when.clone() });
        }
    }
}

fn collect_call_arg_vars<'a>(carg: &'a CallArg, manifest: &Manifest, out: &mut Vec<&'a str>) {
    match carg {
        CallArg::Var { var } => out.push(var.as_str()),
        CallArg::Expr { expr } => collect_expr_vars(expr, manifest, out),
        _ => {}
    }
}

fn collect_launch_arg_vars<'a>(la: &'a LaunchArg, call: &'a Call, manifest: &Manifest, out: &mut Vec<&'a str>) {
    match la {
        LaunchArg::Param { param } => {
            if let Some(carg) = call.args.get(*param) {
                collect_call_arg_vars(carg, manifest, out);
            }
        }
        LaunchArg::Var { var } => out.push(var.as_str()),
        LaunchArg::Expr { expr } => collect_expr_vars(expr, manifest, out),
        LaunchArg::Pack { pack } => {
            for f in &pack.fields {
                match &f.src {
                    PackFieldSrc::Param(pidx) => {
                        if let Some(carg) = call.args.get(*pidx) {
                            collect_call_arg_vars(carg, manifest, out);
                        }
                    }
                    PackFieldSrc::Var(v) => out.push(v.as_str()),
                    PackFieldSrc::Expr(e) => collect_expr_vars(e, manifest, out),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn verify_rule7_graph_var_discipline(
    manifest: &Manifest,
    op: &OpSpec,
    call: &Call,
    update_on_set: &BTreeSet<&str>,
    cloc: &str,
    report: &mut VerifyReport,
) {
    let has_cubin_module = op.implementation.launches.iter().any(|l| {
        matches!(l, Launch::Module(m) if manifest.modules.get(&m.module).is_some_and(|ms| ms.target == ModuleTarget::Cubin))
    });
    if !call.update_on.is_empty() && !has_cubin_module {
        report.push(
            "E07_GRAPH_UPDATE_ON_BUILTIN",
            cloc,
            format!(
                "call `update_on` ({:?}) requires an op with a `.cubin` module launch (op `{}` has none)",
                call.update_on, call.op
            ),
        );
    }

    let mut when_vars: Vec<&str> = Vec::new();
    let mut builtin_vars: Vec<(&str, &str)> = Vec::new();
    let mut grid_vars: Vec<&str> = Vec::new();
    let mut module_arg_vars: Vec<&str> = Vec::new();
    let mut all_call_arg_vars: Vec<&str> = Vec::new();

    for carg in &call.args {
        collect_call_arg_vars(carg, manifest, &mut all_call_arg_vars);
    }

    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                if let Some(w) = &m.when {
                    when_vars.push(w.var.as_str());
                }
                if let Some(grid) = &m.grid {
                    for gexpr in grid {
                        collect_expr_vars(gexpr, manifest, &mut grid_vars);
                    }
                }
                if let Some(smem) = &m.shared_mem {
                    collect_expr_vars(smem, manifest, &mut module_arg_vars);
                }
                if let Some(largs) = &m.args {
                    for la in largs {
                        collect_launch_arg_vars(la, call, manifest, &mut module_arg_vars);
                    }
                } else {
                    module_arg_vars.extend(all_call_arg_vars.iter().copied());
                }
            }
            Launch::Builtin(b) => {
                if let Some(w) = &b.when {
                    when_vars.push(w.var.as_str());
                }
                let mut bvars = Vec::new();
                if let Some(largs) = &b.args {
                    for la in largs {
                        collect_launch_arg_vars(la, call, manifest, &mut bvars);
                    }
                } else {
                    bvars.extend(all_call_arg_vars.iter().copied());
                }
                for v in bvars {
                    builtin_vars.push((v, b.entry.as_str()));
                }
            }
        }
    }

    // `when.var` under `graph: true` MUST be `GraphMode::Bucket` (never `UpdateNode` or `Dynamic`).
    let mut reported_when = BTreeSet::new();
    for v in when_vars {
        if !reported_when.insert(v) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            if vspec.graph_mode != GraphMode::Bucket {
                report.push(
                    "E07_GRAPH_WHEN_NOT_BUCKET",
                    cloc,
                    format!(
                        "launch `when` guard var `{v}` has graph_mode `{:?}`, which is forbidden under `graph: true` (must be `bucket`)",
                        vspec.graph_mode
                    ),
                );
            }
        }
    }

    // `Launch::Builtin` cannot use `UpdateNode` (must be `Bucket`); `Dynamic` is also forbidden.
    let mut reported_builtin = BTreeSet::new();
    for (v, entry) in builtin_vars {
        if !reported_builtin.insert((v, entry)) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            match vspec.graph_mode {
                GraphMode::Bucket => {}
                GraphMode::UpdateNode => {
                    report.push(
                        "E07_GRAPH_UPDATE_ON_BUILTIN",
                        cloc,
                        format!(
                            "update_node var `{v}` is forbidden in builtin launch `{entry}` under `graph: true` (use `graph_mode: \"bucket\"`)"
                        ),
                    );
                }
                GraphMode::Dynamic => {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_ARGS",
                        cloc,
                        format!(
                            "dynamic var `{v}` is forbidden in builtin launch `{entry}` under `graph: true` (use `graph_mode: \"bucket\"`)"
                        ),
                    );
                }
            }
        }
    }

    let mut reported_grid = BTreeSet::new();
    for v in grid_vars {
        if !reported_grid.insert(v) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            match vspec.graph_mode {
                GraphMode::Bucket => {}
                GraphMode::UpdateNode => {
                    if !update_on_set.contains(v) {
                        report.push(
                            "E07_GRAPH_MISSING_UPDATE_ON",
                            cloc,
                            format!("update_node var `{v}` used in grid requires `update_on: [\"{v}\"]`"),
                        );
                    }
                }
                GraphMode::Dynamic => {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_GRID",
                        cloc,
                        format!("dynamic var `{v}` is forbidden in `grid` under `graph: true`"),
                    );
                }
            }
        }
    }

    let mut reported_arg = BTreeSet::new();
    for v in module_arg_vars {
        if !reported_arg.insert(v) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            match vspec.graph_mode {
                GraphMode::Bucket => {}
                GraphMode::UpdateNode => {
                    if !update_on_set.contains(v) {
                        report.push(
                            "E07_GRAPH_MISSING_UPDATE_ON",
                            cloc,
                            format!("update_node var `{v}` used in args/launch requires `update_on: [\"{v}\"]`"),
                        );
                    }
                }
                GraphMode::Dynamic => {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_ARGS",
                        cloc,
                        format!("dynamic var `{v}` is forbidden directly in kernel args under `graph: true` (pass via device buffer or declare `bucket`/`update_node`)"),
                    );
                }
            }
        }
    }

    // Catch any remaining Dynamic var passed in call.args even if not forwarded by launch.args.
    for v in all_call_arg_vars {
        if reported_arg.contains(v) || reported_builtin.iter().any(|(bv, _)| *bv == v) {
            continue;
        }
        if reported_arg.insert(v) {
            if let Some(vspec) = manifest.vars.get(v) {
                if vspec.graph_mode == GraphMode::Dynamic {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_ARGS",
                        cloc,
                        format!("dynamic var `{v}` is forbidden directly in call args under `graph: true` (pass via device buffer or declare `bucket`/`update_node`)"),
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 3: 64B Cache-Line Anti-False-Sharing Isolation on Mailbox Buffers
// ---------------------------------------------------------------------------

fn verify_rule3_mailbox_isolation(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    for (buf_name, accesses) in &ctx.signal_buf_accesses {
        if let Some(bspec) = manifest.buffers.get(buf_name) {
            if bspec.align.is_none_or(|a| a < MAILBOX_CACHE_LINE_BYTES) {
                let roles: Vec<&str> = accesses.iter().map(|(_, r)| r.as_str()).collect();
                ctx.report.push(
                    "E03_FALSE_SHARING",
                    format!("buffers.{buf_name}"),
                    format!(
                        "mailbox signal buffer touched by {} must explicitly declare `align >= 64` (found {:?})",
                        roles.join(", "),
                        bspec.align
                    ),
                );
            }
        }
        let mut distinct_offsets: BTreeSet<u64> = BTreeSet::new();
        for (off, role) in accesses {
            if off % MAILBOX_CACHE_LINE_BYTES != 0 {
                ctx.report.push(
                    "E03_FALSE_SHARING",
                    format!("buffers.{buf_name}"),
                    format!("signal offset {off} in {role} is not 64-byte aligned"),
                );
            }
            distinct_offsets.insert(*off);
        }
        let offs: Vec<u64> = distinct_offsets.into_iter().collect();
        for win in offs.windows(2) {
            if win[0] / MAILBOX_CACHE_LINE_BYTES == win[1] / MAILBOX_CACHE_LINE_BYTES {
                ctx.report.push(
                    "E03_FALSE_SHARING",
                    format!("buffers.{buf_name}"),
                    format!(
                        "signal offsets {} and {} share 64B cache line {}",
                        win[0],
                        win[1],
                        win[0] / MAILBOX_CACHE_LINE_BYTES
                    ),
                );
            }
        }
    }

    match compute_layout_raw(manifest, &ctx.vars_max, &ctx.calib_max) {
        Ok(layout) => {
            for arena_layout in layout.arenas.values() {
                if arena_layout.tier != ArenaTier::HostMapped {
                    continue;
                }
                for i in 0..arena_layout.buffers.len() {
                    let a = &arena_layout.buffers[i];
                    let a_is_sig = ctx.signal_buf_accesses.contains_key(&a.name);
                    let a_cl_start = a.offset / MAILBOX_CACHE_LINE_BYTES;
                    let a_cl_end = (a.offset + a.bytes.max(1) - 1) / MAILBOX_CACHE_LINE_BYTES;
                    for b in &arena_layout.buffers[i + 1..] {
                        let b_is_sig = ctx.signal_buf_accesses.contains_key(&b.name);
                        if !a_is_sig && !b_is_sig {
                            continue;
                        }
                        let b_cl_start = b.offset / MAILBOX_CACHE_LINE_BYTES;
                        let b_cl_end = (b.offset + b.bytes.max(1) - 1) / MAILBOX_CACHE_LINE_BYTES;
                        if a_cl_start <= b_cl_end && b_cl_start <= a_cl_end {
                            ctx.report.push(
                                "E03_FALSE_SHARING",
                                format!("arenas.{}", arena_layout.name),
                                format!(
                                    "mailbox buffers `{}` ([{}, {})) and `{}` ([{}, {})) overlap on a 64B cache line",
                                    a.name,
                                    a.offset,
                                    a.offset + a.bytes,
                                    b.name,
                                    b.offset,
                                    b.offset + b.bytes
                                ),
                            );
                        }
                    }
                }
            }
        }
        Err(LayoutError::ArenaOverflow { arena }) => {
            ctx.report.push(
                "E01_ARENA_OVERFLOW",
                format!("arenas.{arena}"),
                format!("total aligned buffer bytes in arena `{arena}` overflow u64"),
            );
        }
        Err(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Rule 5: Graph Replay Safety (`reset_before_exec: 0`)
// ---------------------------------------------------------------------------

fn verify_rule5_replay_safety(ctx: &mut VerifyCtx<'_>) {
    for (buf_name, reason) in &ctx.replay_reset_required {
        if let Some(bspec) = ctx.manifest.buffers.get(buf_name) {
            if bspec.reset_before_exec != Some(0) {
                ctx.report.push(
                    "E05_REPLAY_UNSAFE",
                    format!("buffers.{buf_name}"),
                    format!(
                        "mailbox signal buffer used by {reason} must explicitly declare `\"reset_before_exec\": 0` to prevent dirty counters across CUDA Graph replays (found {:?})",
                        bspec.reset_before_exec
                    ),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1g: Strict Unused Declarations Check (Fail-Closed)
// ---------------------------------------------------------------------------

fn verify_rule1_unused_decls(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    for name in manifest.arenas.keys() {
        if !ctx.used.arenas.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("arenas.{name}"),
                format!("arena `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.constants.keys() {
        if !ctx.used.constants.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("constants.{name}"),
                format!("constant `{name}` is declared but never used"),
            );
        }
    }
    let has_offload_policy_fill = manifest.buffers.values().any(|b| b.fill == Some(Fill::OffloadPolicy));
    let has_cpu_worker = manifest.workers.values().any(|w| w.device == WorkerDevice::Cpu);
    for (name, cspec) in &manifest.calib {
        let consumed_by_runtime_role = matches!(
            cspec.role,
            Some(CalibRole::OffloadFracQ16) if has_offload_policy_fill
        ) || matches!(
            cspec.role,
            Some(CalibRole::CpuWorkers) if has_cpu_worker
        );
        if !consumed_by_runtime_role && !ctx.used.calibs.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("calib.{name}"),
                format!("calib `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.vars.keys() {
        if !ctx.used.vars.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("vars.{name}"),
                format!("var `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.states.keys() {
        if !ctx.used.states.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("states.{name}"),
                format!("state `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.buffers.keys() {
        if !ctx.used.buffers.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("buffers.{name}"),
                format!("buffer `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.modules.keys() {
        if !ctx.used.modules.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("modules.{name}"),
                format!("module `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.ops.keys() {
        if !ctx.used.ops.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("ops.{name}"),
                format!("op `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.workers.keys() {
        if !ctx.used.workers.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("workers.{name}"),
                format!("worker `{name}` is declared but never used"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Rules 4, 6 & 7c: Program Deadlock Freedom, Vector-Clock Races, Stream Join
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Resource<'a> {
    Buffer(&'a str),
    State(&'a str),
    Scratch(&'a str),
}

impl std::fmt::Display for Resource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Resource::Buffer(b) => write!(f, "buffer `{b}`"),
            Resource::State(s) => write!(f, "state `{s}`"),
            Resource::Scratch(o) => write!(f, "scratch of op `{o}`"),
        }
    }
}

#[derive(Debug, Clone)]
enum EventKind {
    GpuCall(usize),
    WorkerExec { trigger_call: usize, worker_name: String },
}

struct EventNode<'a> {
    kind: EventKind,
    timeline: usize,
    vc: Vec<u32>,
    touches: Vec<(Resource<'a>, bool)>,
}

fn gpu_call_touches<'a>(manifest: &'a Manifest, call: &'a Call) -> Vec<(Resource<'a>, bool)> {
    let Some(op) = manifest.ops.get(&call.op) else {
        return Vec::new();
    };
    let mut map: BTreeMap<Resource<'a>, bool> = BTreeMap::new();
    for (arg, param) in call.args.iter().zip(&op.params) {
        let writes = param.dir().is_some_and(|d| d != Dir::In);
        match arg {
            CallArg::Buf { buf, .. } => {
                *map.entry(Resource::Buffer(buf.as_str())).or_insert(false) |= writes;
            }
            CallArg::State { state, .. } => {
                *map.entry(Resource::State(state.as_str())).or_insert(false) |= writes;
            }
            _ => {}
        }
    }
    if !op.scratch.is_empty() {
        *map.entry(Resource::Scratch(call.op.as_str())).or_insert(false) |= true;
    }
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        if b.entry != "extern:peer_copy" {
            continue;
        }
        let default_args: Vec<LaunchArg>;
        let largs: &[LaunchArg] = match &b.args {
            Some(a) => a.as_slice(),
            None => {
                default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
                &default_args
            }
        };
        for (slot, writes) in [(0usize, false), (1usize, true)] {
            if let Some(LaunchArg::Param { param: pidx }) = largs.get(slot) {
                match call.args.get(*pidx) {
                    Some(CallArg::Buf { buf, .. }) => {
                        *map.entry(Resource::Buffer(buf.as_str())).or_insert(false) |= writes;
                    }
                    Some(CallArg::State { state, .. }) => {
                        *map.entry(Resource::State(state.as_str())).or_insert(false) |= writes;
                    }
                    _ => {}
                }
            }
        }
    }
    map.into_iter().collect()
}

fn worker_exec_touches<'a>(worker: &'a WorkerSpec, manifest: &'a Manifest) -> Vec<(Resource<'a>, bool)> {
    let mut map: BTreeMap<Resource<'a>, bool> = BTreeMap::new();
    *map.entry(Resource::Buffer(worker.watch.buf.as_str())).or_insert(false) |= worker.watch.clear_on_ack;
    *map.entry(Resource::Buffer(worker.signal.buf.as_str())).or_insert(false) |= true;
    for r in &worker.reads {
        let res =
            if manifest.states.contains_key(r) { Resource::State(r.as_str()) } else { Resource::Buffer(r.as_str()) };
        *map.entry(res).or_insert(false) |= false;
    }
    for w in &worker.writes {
        let res =
            if manifest.states.contains_key(w) { Resource::State(w.as_str()) } else { Resource::Buffer(w.as_str()) };
        *map.entry(res).or_insert(false) |= true;
    }
    // Also derive directed accesses directly from worker.op + worker.args so forged
    // worker.reads/writes declarations can never hide Rule 6 cross-device races.
    let mark_arg = |map: &mut BTreeMap<Resource<'a>, bool>, arg: &'a WorkerArg, writes: bool| match arg {
        WorkerArg::Call(CallArg::Buf { buf, .. }) => {
            *map.entry(Resource::Buffer(buf.as_str())).or_insert(false) |= writes;
        }
        WorkerArg::Call(CallArg::State { state, .. }) => {
            *map.entry(Resource::State(state.as_str())).or_insert(false) |= writes;
        }
        _ => {}
    };
    match worker.op.as_str() {
        "extern:dma_gather_batch" | "extern:dma_gather_2d" => {
            if let Some(a0) = worker.args.first() {
                mark_arg(&mut map, a0, false);
            }
            if let Some(a1) = worker.args.get(1) {
                mark_arg(&mut map, a1, true);
            }
            if let Some(a2) = worker.args.get(2) {
                mark_arg(&mut map, a2, false);
            }
        }
        "extern:peer_copy" => {
            if let Some(a0) = worker.args.first() {
                mark_arg(&mut map, a0, false);
            }
            if let Some(a1) = worker.args.get(1) {
                mark_arg(&mut map, a1, true);
            }
        }
        "extern:nvme_gather_fixed" => {
            if let Some(a0) = worker.args.first() {
                mark_arg(&mut map, a0, false);
            }
            if let Some(a1) = worker.args.get(1) {
                mark_arg(&mut map, a1, false);
            }
            if let Some(a2) = worker.args.get(2) {
                mark_arg(&mut map, a2, true);
            }
        }
        op_name => {
            if let Some(op) = manifest.ops.get(op_name) {
                for (warg, param) in worker.args.iter().zip(&op.params) {
                    let writes = param.dir().is_some_and(|d| d != Dir::In);
                    mark_arg(&mut map, warg, writes);
                }
            }
        }
    }
    map.into_iter().collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WatchWriteGuard {
    None,
    Unconditional,
    Conditional(When),
    MultipleConditional,
}

struct TriggerAnalysis {
    watch_guard: WatchWriteGuard,
    is_unconditional_memop_trigger: bool,
    writable_buf_guards: BTreeMap<String, WatchWriteGuard>,
}

fn merge_write_guard(cur: WatchWriteGuard, when: Option<&When>) -> WatchWriteGuard {
    match (cur, when) {
        (_, None) | (WatchWriteGuard::Unconditional, _) => WatchWriteGuard::Unconditional,
        (WatchWriteGuard::None, Some(w)) => WatchWriteGuard::Conditional(w.clone()),
        (WatchWriteGuard::Conditional(existing), Some(w)) if existing == *w => WatchWriteGuard::Conditional(existing),
        (WatchWriteGuard::Conditional(_), Some(_)) | (WatchWriteGuard::MultipleConditional, _) => {
            WatchWriteGuard::MultipleConditional
        }
    }
}

fn analyze_trigger_call(op: &OpSpec, call: &Call, watch_buf: &str) -> TriggerAnalysis {
    let mut watch_guard = WatchWriteGuard::None;
    let mut has_module_launch = false;
    let mut has_memop_watch_write = false;
    let mut writable_buf_guards: BTreeMap<String, WatchWriteGuard> = BTreeMap::new();

    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                has_module_launch = true;
                for (pidx, (arg, param)) in call.args.iter().zip(&op.params).enumerate() {
                    if !matches!(param, ParamType::Buf { dir: Dir::Out | Dir::InOut, .. }) {
                        continue;
                    }
                    let CallArg::Buf { buf, offset: 0 } = arg else { continue };
                    if !launch_references_param(launch, pidx) {
                        continue;
                    }
                    let entry = writable_buf_guards.entry(buf.clone()).or_insert(WatchWriteGuard::None);
                    let next = merge_write_guard(entry.clone(), m.when.as_ref());
                    *entry = next;
                    if buf == watch_buf {
                        watch_guard = merge_write_guard(watch_guard, m.when.as_ref());
                    }
                }
            }
            Launch::Builtin(b) => {
                if let Some(minfo) = parse_memop(&b.entry) {
                    if minfo.is_wait {
                        continue;
                    }
                    let target_pidx = match &b.args {
                        Some(a) => match a.first() {
                            Some(LaunchArg::Param { param }) => Some(*param),
                            _ => None,
                        },
                        None => Some(0),
                    };
                    if let Some(pidx) = target_pidx {
                        if matches!(op.params.get(pidx), Some(ParamType::Buf { dir: Dir::Out | Dir::InOut, .. })) {
                            if let Some(CallArg::Buf { buf, offset: 0 }) = call.args.get(pidx) {
                                let entry = writable_buf_guards.entry(buf.clone()).or_insert(WatchWriteGuard::None);
                                let next = merge_write_guard(entry.clone(), b.when.as_ref());
                                *entry = next;
                                if buf == watch_buf {
                                    has_memop_watch_write = true;
                                    watch_guard = merge_write_guard(watch_guard, b.when.as_ref());
                                }
                            }
                        }
                    }
                } else {
                    for (pidx, (arg, param)) in call.args.iter().zip(&op.params).enumerate() {
                        if !matches!(param, ParamType::Buf { dir: Dir::Out | Dir::InOut, .. }) {
                            continue;
                        }
                        let CallArg::Buf { buf, offset: 0 } = arg else { continue };
                        if !launch_references_param(launch, pidx) {
                            continue;
                        }
                        let entry = writable_buf_guards.entry(buf.clone()).or_insert(WatchWriteGuard::None);
                        let next = merge_write_guard(entry.clone(), b.when.as_ref());
                        *entry = next;
                        if buf == watch_buf {
                            watch_guard = merge_write_guard(watch_guard, b.when.as_ref());
                        }
                    }
                }
            }
        }
    }

    let is_unconditional_memop_trigger = !has_module_launch && has_memop_watch_write;
    TriggerAnalysis { watch_guard, is_unconditional_memop_trigger, writable_buf_guards }
}

fn bypass_guard_covers(buf_guard: &WatchWriteGuard, trigger_guard: &WatchWriteGuard) -> bool {
    match (buf_guard, trigger_guard) {
        (WatchWriteGuard::Unconditional, _) => true,
        (WatchWriteGuard::Conditional(bw), WatchWriteGuard::Conditional(tw)) => bw == tw,
        _ => false,
    }
}

fn verify_program_liveness_and_races(
    manifest: &Manifest,
    pname: &str,
    prog: &ProgramSpec,
    active_workers: &BTreeSet<String>,
    call_waits: &[Vec<CallWait>],
    report: &mut VerifyReport,
) {
    let n = prog.calls.len();
    let ploc = format!("programs.{pname}");
    let call_desc = |i: usize| -> String {
        let c = &prog.calls[i];
        match &c.label {
            Some(l) => format!("{ploc}.calls[{i}]({l}, lane {})", c.lane),
            None => format!("{ploc}.calls[{i}](lane {})", c.lane),
        }
    };

    let mut lane_set: BTreeSet<u8> = BTreeSet::new();
    lane_set.insert(0);
    for c in &prog.calls {
        lane_set.insert(c.lane);
    }
    let lane_to_tl: BTreeMap<u8, usize> = lane_set.iter().enumerate().map(|(idx, &lane)| (lane, idx)).collect();
    let num_lanes = lane_to_tl.len();

    // Step 1: GPU-only vector clocks for exact DAG ancestor queries (`u ->+ v`)
    let mut gpu_vc: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut last_on_lane: Vec<Option<usize>> = vec![None; num_lanes];
    for (i, c) in prog.calls.iter().enumerate() {
        let tl = lane_to_tl[&c.lane];
        let mut vc = vec![0u32; num_lanes];
        if let Some(prev) = last_on_lane[tl] {
            for k in 0..num_lanes {
                vc[k] = vc[k].max(gpu_vc[prev][k]);
            }
        }
        for &dep in &c.after {
            if dep < i {
                for k in 0..num_lanes {
                    vc[k] = vc[k].max(gpu_vc[dep][k]);
                }
            }
        }
        vc[tl] += 1;
        gpu_vc.push(vc);
        last_on_lane[tl] = Some(i);
    }

    let gpu_happens_before = |u: usize, v: usize| -> bool {
        if u >= v {
            return false;
        }
        let u_tl = lane_to_tl[&prog.calls[u].lane];
        gpu_vc[u][u_tl] <= gpu_vc[v][u_tl]
    };

    // Rule 7c: Multi-lane `graph: true` programs must join all side lanes back to lane 0 before end
    if prog.graph && num_lanes > 1 {
        let last_idx = n - 1;
        if prog.calls[last_idx].lane != 0 {
            report.push(
                "E07_GRAPH_UNJOINED_LANE",
                call_desc(last_idx),
                "multi-lane `graph: true` program must end on lane 0 after joining all side lanes",
            );
        } else {
            for (&lane, &tl) in &lane_to_tl {
                if lane == 0 {
                    continue;
                }
                if let Some(side_last) = last_on_lane[tl] {
                    if !gpu_happens_before(side_last, last_idx) {
                        report.push(
                            "E07_GRAPH_UNJOINED_LANE",
                            call_desc(side_last),
                            format!(
                                "side lane {lane} is never joined back into lane 0 before program end {}",
                                call_desc(last_idx)
                            ),
                        );
                    }
                }
            }
        }
    }

    // Step 2 (Rule 4): Validate trigger watch-buffer writes, match every `memop:wait(S)` to a
    // fresh strictly preceding trigger call with matching `when` guards, and enforce bypass args
    // on `.cubin` trigger ops.
    let mut trigger_analyses: BTreeMap<usize, TriggerAnalysis> = BTreeMap::new();
    for (ti, call) in prog.calls.iter().enumerate() {
        let Some(wname) = call.triggers_worker.as_deref() else { continue };
        let Some(wspec) = manifest.workers.get(wname) else { continue };
        let Some(op) = manifest.ops.get(&call.op) else { continue };
        let analysis = analyze_trigger_call(op, call, &wspec.watch.buf);
        match &analysis.watch_guard {
            WatchWriteGuard::None => {
                report.push(
                    "E04_TRIGGER_NO_WATCH_WRITE",
                    call_desc(ti),
                    format!(
                        "call triggers worker `{wname}`, but op `{}` never writes watch buffer `{}` at offset 0",
                        call.op, wspec.watch.buf
                    ),
                );
            }
            WatchWriteGuard::MultipleConditional => {
                report.push(
                    "E04_WHEN_MISMATCH",
                    call_desc(ti),
                    format!(
                        "call triggers worker `{wname}` via multiple conditional launches with distinct `when` guards on watch buffer `{}`",
                        wspec.watch.buf
                    ),
                );
            }
            WatchWriteGuard::Unconditional | WatchWriteGuard::Conditional(_) => {}
        }
        // On `.cubin`/module trigger ops, every declared `bypass_signals` buffer must be
        // passed as a writable (`out`/`inout`) buffer arg at offset 0 bound to a launch.
        if !analysis.is_unconditional_memop_trigger {
            for sig in &call.bypass_signals {
                let writable_ok = analysis
                    .writable_buf_guards
                    .get(sig)
                    .is_some_and(|bg| bypass_guard_covers(bg, &analysis.watch_guard));
                if !writable_ok {
                    report.push(
                        "E04_DEADLOCK_NO_BYPASS",
                        call_desc(ti),
                        format!(
                            "trigger op `{}` declares bypass signal `{sig}`, but does not pass `{sig}` as a writable (`out`/`inout`) buffer arg at offset 0 bound to a launch",
                            call.op
                        ),
                    );
                }
            }
        }
        trigger_analyses.insert(ti, analysis);
    }

    let mut matched_wait_triggers: Vec<Vec<(usize, String)>> = vec![Vec::new(); n];
    let mut consumed_triggers: BTreeSet<(usize, String)> = BTreeSet::new();

    for (wi, waits) in call_waits.iter().enumerate() {
        for wait in waits {
            let sig_buf = &wait.sig_buf;
            let mut candidate: Option<(usize, String)> = None;
            for ti in (0..wi).rev() {
                if !gpu_happens_before(ti, wi) {
                    continue;
                }
                let Some(wname) = prog.calls[ti].triggers_worker.as_deref() else {
                    continue;
                };
                if !active_workers.contains(wname) {
                    continue;
                }
                let Some(wspec) = manifest.workers.get(wname) else {
                    continue;
                };
                if wspec.signal.buf == *sig_buf && !consumed_triggers.contains(&(ti, sig_buf.clone())) {
                    candidate = Some((ti, wname.to_string()));
                    break;
                }
            }

            match candidate {
                None => {
                    report.push(
                        "E04_DEADLOCK_DANGLING_WAIT",
                        call_desc(wi),
                        format!(
                            "memop:wait on `{sig_buf}` has no preceding unmatched `triggers_worker` call whose active worker signals `{sig_buf}`"
                        ),
                    );
                }
                Some((ti, wname)) => {
                    if wait.offset != 0 {
                        report.push(
                            "E04_WAIT_OFFSET_MISMATCH",
                            call_desc(wi),
                            format!(
                                "memop:wait on `{sig_buf}` uses non-zero byte offset {}, which cannot match worker `{wname}` signal (workers always signal offset 0)",
                                wait.offset
                            ),
                        );
                    }
                    consumed_triggers.insert((ti, sig_buf.clone()));

                    let is_memop_trigger = trigger_analyses.get(&ti).is_some_and(|a| a.is_unconditional_memop_trigger);
                    if !is_memop_trigger && !prog.calls[ti].bypass_signals.iter().any(|s| s == sig_buf) {
                        report.push(
                            "E04_DEADLOCK_NO_BYPASS",
                            call_desc(ti),
                            format!(
                                "call triggers worker `{wname}` for wait {} on `{sig_buf}`, but `bypass_signals` does not include `{sig_buf}` (empty-work deadlock hazard)",
                                call_desc(wi)
                            ),
                        );
                    }

                    // Enforce matching `when` guards between trigger and wait; never inject
                    // a happens-before edge for mismatched or unguarded conditional waits.
                    let when_ok = match (trigger_analyses.get(&ti).map(|a| &a.watch_guard), &wait.when) {
                        (Some(WatchWriteGuard::Unconditional), None) => true,
                        (Some(WatchWriteGuard::Conditional(tw)), Some(ww)) if tw == ww => true,
                        (Some(WatchWriteGuard::Unconditional), Some(ww)) => {
                            report.push(
                                "E04_WHEN_MISMATCH",
                                call_desc(wi),
                                format!(
                                    "conditional memop:wait (`when: {}`) cannot synchronize unconditional trigger {} on `{sig_buf}`",
                                    ww.var,
                                    call_desc(ti)
                                ),
                            );
                            false
                        }
                        (Some(WatchWriteGuard::Conditional(tw)), None) => {
                            report.push(
                                "E04_WHEN_MISMATCH",
                                call_desc(wi),
                                format!(
                                    "unconditional memop:wait on `{sig_buf}` cannot pair with conditional trigger {} (`when: {}`) (deadlock when guard is false)",
                                    call_desc(ti),
                                    tw.var
                                ),
                            );
                            false
                        }
                        (Some(WatchWriteGuard::Conditional(tw)), Some(ww)) => {
                            report.push(
                                "E04_WHEN_MISMATCH",
                                call_desc(wi),
                                format!(
                                    "memop:wait `when` guard ({}: {:?}..={:?}) does not match trigger {} `when` guard ({}: {:?}..={:?})",
                                    ww.var,
                                    ww.min,
                                    ww.max,
                                    call_desc(ti),
                                    tw.var,
                                    tw.min,
                                    tw.max
                                ),
                            );
                            false
                        }
                        _ => false,
                    };
                    if when_ok {
                        matched_wait_triggers[wi].push((ti, wname));
                    }
                }
            }
        }
    }

    // Every trigger of a non-cancelable worker must be waited on before program exit.
    for (ti, call) in prog.calls.iter().enumerate() {
        let Some(wname) = call.triggers_worker.as_deref() else { continue };
        if !active_workers.contains(wname) {
            continue;
        }
        let Some(wspec) = manifest.workers.get(wname) else { continue };
        if !wspec.cancelable && !consumed_triggers.contains(&(ti, wspec.signal.buf.clone())) {
            report.push(
                "E04_UNWAITED_TRIGGER",
                call_desc(ti),
                format!(
                    "call triggers non-cancelable worker `{wname}`, but no subsequent `memop:wait` waits on signal `{}` before program exit",
                    wspec.signal.buf
                ),
            );
        }
    }

    // Step 3 (Rule 6): Unified Vector-Clock Race Check across GPU lanes + resident workers
    let worker_to_tl: BTreeMap<&str, usize> =
        active_workers.iter().enumerate().map(|(idx, name)| (name.as_str(), num_lanes + idx)).collect();
    let total_timelines = num_lanes + worker_to_tl.len();

    let mut events: Vec<EventNode<'_>> = Vec::with_capacity(n + active_workers.len());
    let mut call_event_idx: Vec<usize> = vec![0; n];
    let mut trigger_work_event: BTreeMap<(usize, String), usize> = BTreeMap::new();
    let mut last_event_on_tl: Vec<Option<usize>> = vec![None; total_timelines];

    for (i, c) in prog.calls.iter().enumerate() {
        let tl = lane_to_tl[&c.lane];
        let mut vc = vec![0u32; total_timelines];

        if let Some(prev_ev) = last_event_on_tl[tl] {
            for k in 0..total_timelines {
                vc[k] = vc[k].max(events[prev_ev].vc[k]);
            }
        }
        for &dep in &c.after {
            if dep < i {
                let dep_ev = call_event_idx[dep];
                for k in 0..total_timelines {
                    vc[k] = vc[k].max(events[dep_ev].vc[k]);
                }
            }
        }
        for (ti, wname) in &matched_wait_triggers[i] {
            if let Some(&wev) = trigger_work_event.get(&(*ti, wname.clone())) {
                for k in 0..total_timelines {
                    vc[k] = vc[k].max(events[wev].vc[k]);
                }
            }
        }

        vc[tl] += 1;
        let ev_id = events.len();
        events.push(EventNode {
            kind: EventKind::GpuCall(i),
            timeline: tl,
            vc,
            touches: gpu_call_touches(manifest, c),
        });
        call_event_idx[i] = ev_id;
        last_event_on_tl[tl] = Some(ev_id);

        if let Some(wname) = &c.triggers_worker {
            if let (Some(&wtl), Some(wspec)) = (worker_to_tl.get(wname.as_str()), manifest.workers.get(wname)) {
                let mut wvc = events[ev_id].vc.clone();
                if let Some(prev_wev) = last_event_on_tl[wtl] {
                    for k in 0..total_timelines {
                        wvc[k] = wvc[k].max(events[prev_wev].vc[k]);
                    }
                }
                wvc[wtl] += 1;
                let wev_id = events.len();
                events.push(EventNode {
                    kind: EventKind::WorkerExec { trigger_call: i, worker_name: wname.clone() },
                    timeline: wtl,
                    vc: wvc,
                    touches: worker_exec_touches(wspec, manifest),
                });
                trigger_work_event.insert((i, wname.clone()), wev_id);
                last_event_on_tl[wtl] = Some(wev_id);
            }
        }
    }

    let mut by_resource: BTreeMap<Resource<'_>, Vec<Vec<(usize, bool)>>> = BTreeMap::new();
    let event_desc = |ev: &EventNode<'_>| -> String {
        match &ev.kind {
            EventKind::GpuCall(ci) => call_desc(*ci),
            EventKind::WorkerExec { trigger_call, worker_name } => {
                format!("worker `{worker_name}` triggered by {}", call_desc(*trigger_call))
            }
        }
    };

    for (ev_id, ev) in events.iter().enumerate() {
        for &(res, writes) in &ev.touches {
            let tl_lists = by_resource.entry(res).or_insert_with(|| vec![Vec::new(); total_timelines]);
            for (other_tl, accesses) in tl_lists.iter().enumerate() {
                if other_tl == ev.timeline {
                    continue;
                }
                for &(other_ev_id, other_writes) in accesses.iter().rev() {
                    let other_ev = &events[other_ev_id];
                    let other_before_cur = other_ev.vc[other_ev.timeline] <= ev.vc[other_ev.timeline];
                    if other_before_cur {
                        break;
                    }
                    let cur_before_other = ev.vc[ev.timeline] <= other_ev.vc[ev.timeline];
                    if !cur_before_other && (writes || other_writes) {
                        let is_cross_device = matches!(ev.kind, EventKind::WorkerExec { .. })
                            || matches!(other_ev.kind, EventKind::WorkerExec { .. });
                        let code = if is_cross_device { "E06_CROSS_DEVICE_RACE" } else { "E06_LANE_RACE" };
                        let (a_mode, b_mode) =
                            (if other_writes { "writes" } else { "reads" }, if writes { "writes" } else { "reads" });
                        report.push(
                            code,
                            event_desc(ev),
                            format!(
                                "data race on {res}: {} {a_mode} it concurrently with {} which {b_mode} it without synchronizing happens-before edge",
                                event_desc(other_ev),
                                event_desc(ev)
                            ),
                        );
                    }
                }
            }
            tl_lists[ev.timeline].push((ev_id, writes));
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 8: Binary & Storage Reconciliation (`verify_artifacts`)
// ---------------------------------------------------------------------------

/// Hook callback type for external ABI/SASS inspection (e.g. `cuFuncGetParamInfo` or `cuobjdump`).
pub type ModuleAbiHook<'a> = dyn Fn(&str, &ModuleSpec, &Path) -> Result<(), String> + 'a;

/// Configuration for [`verify_artifacts_with_options`].
#[derive(Default)]
pub struct ArtifactCheckOptions<'a> {
    pub kernels_dir: Option<&'a Path>,
    pub weights_dir: Option<&'a Path>,
    pub draft_weights_dir: Option<&'a Path>,
    pub kew_cache_dir: Option<&'a Path>,
    pub machine: Option<&'a MachineConfig>,
    /// Optional SHA-256 hex digest of the manifest JSON to cross-check against `.kew` `manifest_sha256`.
    pub manifest_sha256: Option<&'a str>,
    pub module_abi_hook: Option<&'a ModuleAbiHook<'a>>,
    /// When `true`, strictly enforce offline ELF64 `.cubin` `.nv.info.<entry>` ABI verification
    /// across both `source` and every `arch_sources` entry.
    pub check_abi: bool,
}

/// Rule 8: Verifies compiled module artifacts (existence, SHA-256, ELF magic) and
/// storage bindings (`.kew` 4096B offset/length alignment for `nvme_direct`, tensor
/// existence in `.kew` / `.safetensors` headers). Pure CPU — zero GPU calls.
pub fn verify_artifacts(
    verified: &Verified,
    kernels_dir: Option<&Path>,
    weights_dir: Option<&Path>,
) -> Result<(), VerifyReport> {
    verify_artifacts_with_options(verified, &ArtifactCheckOptions { kernels_dir, weights_dir, ..Default::default() })
}

/// Extended Rule 8 artifact verifier supporting `machine.toml`, selective `.kew` caches,
/// `draft::` weight overlays, manifest SHA-256 checks, and optional ABI/SASS hooks.
pub fn verify_artifacts_with_options(verified: &Verified, opts: &ArtifactCheckOptions<'_>) -> Result<(), VerifyReport> {
    verify_artifacts_with_context(verified, opts, &KewFingerprintContext::default())
}

/// Extended Rule 8 artifact verifier accepting an explicit [`KewFingerprintContext`] (resolved
/// calibration map and/or precomputed `.safetensors` source digest) for strict `.kew` staleness
/// checks.
pub fn verify_artifacts_with_context(
    verified: &Verified,
    opts: &ArtifactCheckOptions<'_>,
    kew_ctx: &KewFingerprintContext<'_>,
) -> Result<(), VerifyReport> {
    let report = verify_artifacts_detailed(verified, opts, kew_ctx);
    if report.is_empty() {
        Ok(())
    } else {
        Err(report)
    }
}

/// Detailed Rule 8 artifact verifier returning the complete [`VerifyReport`] (including
/// non-fatal `warnings` and structured `abi_mismatches`) on both pass and fail.
pub fn verify_artifacts_detailed(
    verified: &Verified,
    opts: &ArtifactCheckOptions<'_>,
    kew_ctx: &KewFingerprintContext<'_>,
) -> VerifyReport {
    let manifest = verified.manifest();
    let mut report = VerifyReport::new();

    // 1. Modules: existence, relative path safety, SHA-256, ELF magic, offline cubin `.nv.info` ABI, optional ABI hook
    if let Some(kdir) = opts.kernels_dir {
        verify_modules_dir(manifest, kdir, opts.module_abi_hook, opts.check_abi, &mut report);
    }

    // 2. Optional selective or full `.kew` cache directory
    let mut kew_covered: BTreeSet<String> = BTreeSet::new();
    let mut kew_derive_completed = false;
    if let Some(kew_dir) = opts.kew_cache_dir {
        let idx_path = kew_dir.join(KEW_INDEX_FILENAME);
        if idx_path.is_file() {
            let summary = verify_kew_dir(
                manifest,
                kew_dir,
                opts.machine,
                opts.manifest_sha256,
                kew_ctx,
                None,
                true,
                opts.draft_weights_dir.is_some(),
                &mut report,
            );
            kew_covered.extend(summary.covered_buffers);
            kew_derive_completed |= summary.derive_completed;
        } else {
            report.push(
                "E08_KEW_INDEX",
                "kew_cache",
                format!("`.kew` cache directory `{}` does not contain `{KEW_INDEX_FILENAME}`", kew_dir.display()),
            );
        }
    }

    // 3. Base weights directory & optional `draft::` overlay directory
    let weights_is_kew = opts.weights_dir.is_some_and(|w| w.join(KEW_INDEX_FILENAME).is_file());
    if weights_is_kew {
        let wdir = opts.weights_dir.expect("checked is_some_and");
        // Sole `--weights` `.kew` directory has no base `.safetensors` fallback, so partial `.kew`
        // caches missing non-`nvme_direct` weight buffers must fail closed.
        let summary = verify_kew_dir(
            manifest,
            wdir,
            opts.machine,
            opts.manifest_sha256,
            kew_ctx,
            Some(&kew_covered),
            false,
            opts.draft_weights_dir.is_some(),
            &mut report,
        );
        kew_covered.extend(summary.covered_buffers);
        kew_derive_completed |= summary.derive_completed;

        // If `draft_weights_dir` was also supplied alongside a `.kew` base dir, verify any uncovered `draft::` bindings.
        if let Some(ddir) = opts.draft_weights_dir {
            verify_safetensors_dirs(
                manifest,
                opts.machine,
                kew_ctx.resolved_calib,
                None,
                Some(ddir),
                &kew_covered,
                kew_derive_completed,
                &mut report,
            );
        }
    } else if opts.weights_dir.is_some() || opts.draft_weights_dir.is_some() {
        verify_safetensors_dirs(
            manifest,
            opts.machine,
            kew_ctx.resolved_calib,
            opts.weights_dir,
            opts.draft_weights_dir,
            &kew_covered,
            kew_derive_completed,
            &mut report,
        );
    }

    report
}

fn verify_single_module_file(
    kdir: &Path,
    target: ModuleTarget,
    source: &str,
    expected_sha256: &str,
    loc: &str,
    report: &mut VerifyReport,
) -> Option<std::path::PathBuf> {
    if let Err(msg) = validate_relative_artifact_path(source) {
        report.push("E08_MODULE_PATH", loc, format!("invalid module source path `{source}`: {msg}"));
        return None;
    }
    let path = kdir.join(source);
    if !path.is_file() {
        report.push("E08_MODULE_MISSING", loc, format!("compiled module file not found: `{}`", path.display()));
        return None;
    }

    match sha256_file(&path) {
        Ok(actual) => {
            if !actual.eq_ignore_ascii_case(expected_sha256) {
                report.push(
                    "E08_MODULE_SHA256_MISMATCH",
                    loc,
                    format!(
                        "SHA-256 mismatch for `{}`: manifest expects `{expected_sha256}`, file has `{actual}`",
                        path.display(),
                    ),
                );
            }
        }
        Err(e) => {
            report.push("E08_MODULE_IO", loc, format!("failed to hash `{}`: {e}", path.display()));
            return None;
        }
    }

    if matches!(target, ModuleTarget::Cubin | ModuleTarget::Hsaco | ModuleTarget::CpuCabi) {
        let mut magic = [0u8; 4];
        match File::open(&path).and_then(|mut f| f.read_exact(&mut magic)) {
            Ok(()) if &magic == b"\x7fELF" => {}
            Ok(()) => {
                report.push(
                    "E08_MODULE_BAD_MAGIC",
                    loc,
                    format!("`{}` ({target}) does not start with ELF magic \\x7fELF", path.display()),
                );
            }
            Err(e) => {
                report.push("E08_MODULE_IO", loc, format!("failed to read header of `{}`: {e}", path.display()));
            }
        }
    }

    Some(path)
}

fn verify_modules_dir(
    manifest: &Manifest,
    kdir: &Path,
    module_abi_hook: Option<&ModuleAbiHook<'_>>,
    check_abi: bool,
    report: &mut VerifyReport,
) {
    let run_checks = |mname: &str, mspec: &ModuleSpec, path: &Path, loc: &str, report: &mut VerifyReport| {
        if mspec.target == ModuleTarget::Cubin {
            crate::cubin_abi::verify_cubin_module_abi(manifest, mname, path, loc, check_abi, report);
        }
        if let Some(hook) = module_abi_hook {
            if let Err(msg) = hook(mname, mspec, path) {
                report.push("E08_MODULE_ABI", loc, msg);
            }
        }
    };

    for (mname, mspec) in &manifest.modules {
        let loc = format!("modules.{mname}");
        if let Some(path) = verify_single_module_file(kdir, mspec.target, &mspec.source, &mspec.sha256, &loc, report) {
            run_checks(mname, mspec, &path, &loc, report);
        }
        for (arch, arch_src) in &mspec.arch_sources {
            let aloc = format!("{loc}.arch_sources.{arch}");
            if let Some(path) =
                verify_single_module_file(kdir, mspec.target, &arch_src.source, &arch_src.sha256, &aloc, report)
            {
                run_checks(mname, mspec, &path, &aloc, report);
            }
        }
    }
}

fn sha256_file_range(path: &Path, offset: u64, len: u64) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut limited = f.take(len);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut total = 0u64;
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    if total != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("short read hashing `{}`: read {total} of {len} bytes at offset {offset}", path.display()),
        ));
    }
    Ok(hasher.finalize_hex())
}

#[derive(Default)]
struct KewVerifySummary {
    covered_buffers: BTreeSet<String>,
    derive_completed: bool,
}

#[allow(clippy::too_many_arguments)]
fn verify_kew_dir(
    manifest: &Manifest,
    wdir: &Path,
    machine: Option<&MachineConfig>,
    manifest_sha256: Option<&str>,
    kew_ctx: &KewFingerprintContext<'_>,
    already_covered: Option<&BTreeSet<String>>,
    allow_partial: bool,
    has_draft_fallback: bool,
    report: &mut VerifyReport,
) -> KewVerifySummary {
    let mut summary = KewVerifySummary::default();
    let env_maps = build_eval_maps(manifest, machine, false).ok();
    let kew_index_path = wdir.join(KEW_INDEX_FILENAME);

    let kew = match KewIndex::from_file(&kew_index_path) {
        Ok(idx) => idx,
        Err(e) => {
            report.push("E08_KEW_INDEX", "weights", e);
            return summary;
        }
    };
    summary.derive_completed = kew.derive_completed;

    if kew.model != manifest.model {
        report.push(
            "E08_KEW_MODEL_MISMATCH",
            "weights",
            format!(".kew model `{}` does not match manifest model `{}`", kew.model, manifest.model),
        );
    }

    // Always verify `.kew` fingerprint unconditionally (no skip when manifest_sha256 is None).
    let effective_ctx = KewFingerprintContext {
        resolved_calib: kew_ctx.resolved_calib.or_else(|| env_maps.as_ref().map(|(_, calib)| calib)),
        source_digest: kew_ctx.source_digest,
    };
    if let Err(msg) = kew_fingerprint_matches_with_context(&kew, manifest, manifest_sha256, &effective_ctx) {
        report.push("E08_KEW_MANIFEST_MISMATCH", "weights", msg);
    }

    if kew.align_bytes < KEW_ALIGN_BYTES || kew.align_bytes % KEW_ALIGN_BYTES != 0 {
        report.push(
            "E08_NVME_ALIGNMENT",
            "weights",
            format!(".kew index align_bytes ({}) must be a multiple of 4096", kew.align_bytes),
        );
    }

    let mut valid_shards = vec![false; kew.shards.len()];
    for (si, shard) in kew.shards.iter().enumerate() {
        if let Err(msg) = validate_relative_artifact_path(&shard.file) {
            report.push(
                "E08_KEW_SHARD_PATH",
                format!("weights.shards[{si}]"),
                format!("invalid shard path `{}`: {msg}", shard.file),
            );
            continue;
        }
        let spath = wdir.join(&shard.file);
        match std::fs::metadata(&spath) {
            Ok(meta) => {
                if meta.len() < shard.total_bytes {
                    report.push(
                        "E08_KEW_SHARD_SIZE",
                        format!("weights.shards[{si}]"),
                        format!(
                            "shard `{}` is {} bytes, smaller than indexed {} bytes",
                            spath.display(),
                            meta.len(),
                            shard.total_bytes
                        ),
                    );
                } else {
                    valid_shards[si] = true;
                }
            }
            Err(e) => {
                report.push(
                    "E08_KEW_SHARD_MISSING",
                    format!("weights.shards[{si}]"),
                    format!("missing shard `{}`: {e}", spath.display()),
                );
            }
        }
    }

    let derive_written = derive_written_buffers(manifest);
    for (bname, bspec) in &manifest.buffers {
        if !matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
            continue;
        }
        let expected_in_full_kew =
            if kew.derive_completed { bspec.kind == BufferKind::Weight } else { !bspec.bind.is_empty() };
        let arena = manifest.arenas.get(&bspec.arena);
        let is_nvme = arena.is_some_and(|a| a.tier() == ArenaTier::NvmeDirect);
        let req_align = match arena {
            Some(Arena::NvmeDirect { align_bytes, .. }) => (*align_bytes).max(KEW_ALIGN_BYTES),
            _ => KEW_ALIGN_BYTES,
        };

        let Some(entry) = kew.buffers.get(bname) else {
            let is_draft_only = !bspec.bind.is_empty()
                && bspec.bind.iter().all(|e| match e {
                    BindEntry::Tensor(t) => t.starts_with("draft::"),
                    BindEntry::Segment(s) => {
                        s.tensor.starts_with("draft::")
                            && s.interleave.as_ref().is_none_or(|i| i.with.starts_with("draft::"))
                    }
                });
            // A post-derive `.kew` cache MUST include every `derive`-written buffer, even
            // when `partial: true`, because runtime skips re-running `derive` programs.
            let must_include_derived = kew.derive_completed && derive_written.contains(bname);
            let covered_elsewhere = already_covered.is_some_and(|s| s.contains(bname))
                || (has_draft_fallback && is_draft_only && !must_include_derived);
            let partial_skip = kew.partial && allow_partial && !is_nvme && !must_include_derived;
            let required = (expected_in_full_kew || must_include_derived) && !partial_skip && !covered_elsewhere;
            if required {
                let msg = if must_include_derived {
                    format!(
                        "derive-written buffer `{bname}` is missing from post-derive `.kew` index (partial post-derive caches cannot omit derived buffers)"
                    )
                } else {
                    format!("weight buffer `{bname}` is missing from `.kew` index")
                };
                report.push("E08_KEW_BUFFER_MISSING", format!("buffers.{bname}"), msg);
            }
            continue;
        };

        summary.covered_buffers.insert(bname.clone());

        if entry.dtype != bspec.dtype {
            report.push(
                "E08_KEW_DTYPE_MISMATCH",
                format!("buffers.{bname}"),
                format!(".kew dtype `{}` does not match manifest buffer dtype `{}`", entry.dtype, bspec.dtype),
            );
        }

        if entry.offset % req_align != 0 {
            report.push(
                "E08_NVME_ALIGNMENT",
                format!("buffers.{bname}"),
                format!(
                    ".kew offset {} is not aligned to {req_align} bytes{}",
                    entry.offset,
                    if is_nvme { " (required for nvme_direct)" } else { "" }
                ),
            );
        }
        if entry.disk_bytes % req_align != 0 || entry.disk_bytes < entry.logical_bytes {
            report.push(
                "E08_NVME_ALIGNMENT",
                format!("buffers.{bname}"),
                format!(
                    ".kew disk_bytes {} must be >= logical_bytes {} and a multiple of {req_align}",
                    entry.disk_bytes, entry.logical_bytes
                ),
            );
        }
        let mut span_in_bounds = false;
        if let Some(shard) = kew.shards.get(entry.shard) {
            if entry.offset.checked_add(entry.disk_bytes).is_none_or(|end| end > shard.total_bytes) {
                report.push(
                    "E08_KEW_BOUNDS",
                    format!("buffers.{bname}"),
                    format!(
                        ".kew span [{}, +{}) exceeds shard {} length {}",
                        entry.offset, entry.disk_bytes, entry.shard, shard.total_bytes
                    ),
                );
            } else {
                span_in_bounds = true;
            }
        } else {
            report.push(
                "E08_KEW_BOUNDS",
                format!("buffers.{bname}"),
                format!(".kew shard index {} out of range", entry.shard),
            );
        }

        if let Some((vars_max, default_calib)) = &env_maps {
            let calib_ref = effective_ctx.resolved_calib.unwrap_or(default_calib);
            let env = EvalEnv { constants: &manifest.constants, vars: vars_max, calib: calib_ref };
            if let Ok(expected_bytes) = resolve_buffer_bytes(bspec, &env) {
                if entry.logical_bytes != expected_bytes {
                    report.push(
                        "E08_KEW_SIZE_MISMATCH",
                        format!("buffers.{bname}"),
                        format!(
                            ".kew logical_bytes ({}) does not match manifest buffer size ({expected_bytes})",
                            entry.logical_bytes
                        ),
                    );
                }
            }
        }

        // Verify optional per-buffer SHA-256 digest against the shard slice when present.
        if let Some(expected_sha) = entry.sha256.as_deref() {
            if span_in_bounds && valid_shards.get(entry.shard).copied().unwrap_or(false) {
                let spath = wdir.join(&kew.shards[entry.shard].file);
                match sha256_file_range(&spath, entry.offset, entry.logical_bytes) {
                    Ok(actual) => {
                        if !actual.eq_ignore_ascii_case(expected_sha) {
                            report.push(
                                "E08_KEW_SHA256_MISMATCH",
                                format!("buffers.{bname}"),
                                format!(
                                    ".kew buffer `{bname}` SHA-256 mismatch: index expects `{expected_sha}`, shard data has `{actual}`"
                                ),
                            );
                        }
                    }
                    Err(e) => {
                        report.push(
                            "E08_KEW_IO",
                            format!("buffers.{bname}"),
                            format!("failed to hash `.kew` buffer `{bname}` in `{}`: {e}", spath.display()),
                        );
                    }
                }
            }
        }
    }

    summary
}

#[derive(Debug, Clone)]
struct SafetensorsTensorHeader {
    abs_offset: u64,
    byte_len: u64,
    dtype_raw: String,
    dtype: Option<DType>,
    shape: Vec<u64>,
}

fn safetensors_shape_as_matrix(shape: &[u64]) -> Option<(u64, u64)> {
    match shape {
        [] => Some((1, 1)),
        [n] => Some((*n, 1)),
        [r, rest @ ..] => {
            let cols = rest.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
            Some((*r, cols))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_safetensors_dirs(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    resolved_calib: Option<&BTreeMap<String, ConstValue>>,
    weights_dir: Option<&Path>,
    draft_weights_dir: Option<&Path>,
    kew_covered: &BTreeSet<String>,
    kew_derive_completed: bool,
    report: &mut VerifyReport,
) {
    let mut headers: BTreeMap<String, SafetensorsTensorHeader> = BTreeMap::new();
    let mut base_empty = false;
    let mut draft_empty = false;

    if let Some(wdir) = weights_dir {
        match scan_safetensors_headers(wdir) {
            Ok(h) => {
                base_empty = h.is_empty();
                headers.extend(h);
            }
            Err(e) => {
                report.push(
                    "E08_WEIGHTS_IO",
                    "weights",
                    format!("failed to scan weights dir `{}`: {e}", wdir.display()),
                );
                return;
            }
        }
    }

    if let Some(ddir) = draft_weights_dir {
        match scan_safetensors_headers(ddir) {
            Ok(dh) => {
                draft_empty = dh.is_empty();
                for (name, hdr) in dh {
                    headers.insert(format!("draft::{name}"), hdr);
                }
            }
            Err(e) => {
                report.push(
                    "E08_WEIGHTS_IO",
                    "draft_weights",
                    format!("failed to scan draft weights dir `{}`: {e}", ddir.display()),
                );
                return;
            }
        }
    }

    let mut need_base_st = false;
    let mut need_draft_st = false;
    for (bname, bspec) in &manifest.buffers {
        if bspec.bind.is_empty()
            || kew_covered.contains(bname)
            || (kew_derive_completed && bspec.kind == BufferKind::Source)
        {
            continue;
        }
        for entry in &bspec.bind {
            match entry {
                BindEntry::Tensor(t) => {
                    if t.starts_with("draft::") {
                        need_draft_st = true;
                    } else {
                        need_base_st = true;
                    }
                }
                BindEntry::Segment(s) => {
                    if s.tensor.starts_with("draft::") {
                        need_draft_st = true;
                    } else {
                        need_base_st = true;
                    }
                    if let Some(inter) = &s.interleave {
                        if inter.with.starts_with("draft::") {
                            need_draft_st = true;
                        } else {
                            need_base_st = true;
                        }
                    }
                }
            }
        }
    }

    if let Some(wdir) = weights_dir {
        if base_empty && need_base_st {
            report.push(
                "E08_WEIGHTS_EMPTY",
                "weights",
                format!("no `.kew` index.json or `.safetensors` files found in `{}`", wdir.display()),
            );
            if draft_weights_dir.is_none() {
                return;
            }
        }
    }
    if let Some(ddir) = draft_weights_dir {
        if draft_empty && need_draft_st {
            report.push(
                "E08_WEIGHTS_EMPTY",
                "draft_weights",
                format!("no `.safetensors` files found in `{}`", ddir.display()),
            );
            if weights_dir.is_none() {
                return;
            }
        }
    }

    let env_maps = build_eval_maps(manifest, machine, false).ok();

    for (bname, bspec) in &manifest.buffers {
        if bspec.bind.is_empty() {
            continue;
        }
        // Skip buffers already satisfied by `.kew` cache (or transient sources skipped by post-derive `.kew`).
        if kew_covered.contains(bname) || (kew_derive_completed && bspec.kind == BufferKind::Source) {
            continue;
        }
        let is_nvme = manifest.arenas.get(&bspec.arena).is_some_and(|a| a.tier() == ArenaTier::NvmeDirect);
        let req_align = match manifest.arenas.get(&bspec.arena) {
            Some(Arena::NvmeDirect { align_bytes, .. }) => (*align_bytes).max(KEW_ALIGN_BYTES),
            _ => KEW_ALIGN_BYTES,
        };

        let mut total_bound_bytes = 0u64;
        let mut all_entries_checked = true;

        let check_dtype =
            |hdr: &SafetensorsTensorHeader, tname: &str, eloc: &str, report: &mut VerifyReport| match hdr.dtype {
                None => report.push(
                    "E08_TENSOR_DTYPE",
                    eloc,
                    format!("bound tensor `{tname}` has unsupported safetensors dtype `{}`", hdr.dtype_raw),
                ),
                Some(dt) if dt != bspec.dtype => report.push(
                    "E08_TENSOR_DTYPE",
                    eloc,
                    format!("bound tensor `{tname}` has dtype `{dt}`, but buffer `{bname}` expects `{}`", bspec.dtype),
                ),
                Some(_) => {}
            };

        let check_nvme_align = |hdr: &SafetensorsTensorHeader, tname: &str, eloc: &str, report: &mut VerifyReport| {
            if is_nvme && (hdr.abs_offset % req_align != 0 || hdr.byte_len % req_align != 0) {
                report.push(
                    "E08_NVME_ALIGNMENT",
                    eloc,
                    format!(
                        "nvme_direct binding `{tname}` has safetensors file offset {} / len {}, which is not {req_align}B aligned (pack with `kaze-edge pack --only-tier nvme_direct`)",
                        hdr.abs_offset, hdr.byte_len
                    ),
                );
            }
        };

        for (bi, entry) in bspec.bind.iter().enumerate() {
            let eloc = format!("buffers.{bname}.bind[{bi}]");
            match entry {
                BindEntry::Tensor(tname) => {
                    let is_draft = tname.starts_with("draft::");
                    if weights_dir.is_none() && !is_draft {
                        all_entries_checked = false;
                        continue;
                    }
                    let src_dir = if is_draft {
                        draft_weights_dir.or(weights_dir).expect("at least one dir present")
                    } else {
                        weights_dir.expect("checked weights_dir is_some")
                    };
                    let Some(hdr) = headers.get(tname) else {
                        report.push(
                            "E08_TENSOR_MISSING",
                            &eloc,
                            format!("bound tensor `{tname}` not found in `{}`", src_dir.display()),
                        );
                        all_entries_checked = false;
                        continue;
                    };
                    check_dtype(hdr, tname, &eloc, report);
                    check_nvme_align(hdr, tname, &eloc, report);
                    match total_bound_bytes.checked_add(hdr.byte_len) {
                        Some(v) => total_bound_bytes = v,
                        None => {
                            report.push("E08_TENSOR_SIZE", &eloc, format!("bound bytes overflow u64 for `{bname}`"));
                            all_entries_checked = false;
                        }
                    }
                }
                BindEntry::Segment(seg) => {
                    let is_draft = seg.tensor.starts_with("draft::");
                    if weights_dir.is_none() && !is_draft {
                        all_entries_checked = false;
                        continue;
                    }
                    let src_dir = if is_draft {
                        draft_weights_dir.or(weights_dir).expect("at least one dir present")
                    } else {
                        weights_dir.expect("checked weights_dir is_some")
                    };
                    let Some(hdr) = headers.get(&seg.tensor) else {
                        report.push(
                            "E08_TENSOR_MISSING",
                            &eloc,
                            format!("bound tensor `{}` not found in `{}`", seg.tensor, src_dir.display()),
                        );
                        all_entries_checked = false;
                        continue;
                    };
                    check_dtype(hdr, &seg.tensor, &eloc, report);
                    check_nvme_align(hdr, &seg.tensor, &eloc, report);

                    let Some((total_rows, total_cols)) = safetensors_shape_as_matrix(&hdr.shape) else {
                        report.push(
                            "E08_TENSOR_SLICE",
                            &eloc,
                            format!("bound tensor `{}` shape {:?} overflows u64", seg.tensor, hdr.shape),
                        );
                        all_entries_checked = false;
                        continue;
                    };
                    let [r0, r1] = seg.rows.unwrap_or([0, total_rows]);
                    let [c0, c1] = seg.cols.unwrap_or([0, total_cols]);
                    if r0 >= r1 || r1 > total_rows || c0 >= c1 || c1 > total_cols {
                        report.push(
                            "E08_TENSOR_SLICE",
                            &eloc,
                            format!(
                                "segment `{}` slice rows=[{r0},{r1}) cols=[{c0},{c1}) out of bounds for [{total_rows}, {total_cols}]",
                                seg.tensor
                            ),
                        );
                        all_entries_checked = false;
                        continue;
                    }
                    let sel_rows = r1 - r0;
                    let sel_cols = c1 - c0;
                    let seg_dt = hdr.dtype.unwrap_or(bspec.dtype);
                    let div = seg_dt.packing_divisor();
                    if div > 1 && (c0 % div != 0 || c1 % div != 0) {
                        report.push(
                            "E08_TENSOR_SLICE",
                            &eloc,
                            format!(
                                "sub-byte segment `{}` ({seg_dt}) column slice [{c0}, {c1}) must be aligned to {div} elements",
                                seg.tensor
                            ),
                        );
                        all_entries_checked = false;
                        continue;
                    }
                    let mut seg_bytes = match seg_dt.checked_bytes_for_shape(&[sel_rows, sel_cols]) {
                        Ok(v) => v,
                        Err(msg) => {
                            report.push(
                                "E08_TENSOR_SIZE",
                                &eloc,
                                format!("segment `{}` byte size error: {msg}", seg.tensor),
                            );
                            all_entries_checked = false;
                            continue;
                        }
                    };

                    if let Some(inter) = &seg.interleave {
                        let is_draft2 = inter.with.starts_with("draft::");
                        if weights_dir.is_none() && !is_draft2 {
                            all_entries_checked = false;
                            continue;
                        }
                        let src_dir2 = if is_draft2 {
                            draft_weights_dir.or(weights_dir).expect("at least one dir present")
                        } else {
                            weights_dir.expect("checked weights_dir is_some")
                        };
                        let Some(hdr2) = headers.get(&inter.with) else {
                            report.push(
                                "E08_TENSOR_MISSING",
                                &eloc,
                                format!("interleave tensor `{}` not found in `{}`", inter.with, src_dir2.display()),
                            );
                            all_entries_checked = false;
                            continue;
                        };
                        check_dtype(hdr2, &inter.with, &eloc, report);
                        check_nvme_align(hdr2, &inter.with, &eloc, report);
                        if hdr2.shape != hdr.shape || hdr2.dtype != hdr.dtype {
                            report.push(
                                "E08_TENSOR_INTERLEAVE",
                                &eloc,
                                format!(
                                    "interleave tensor `{}` (shape {:?}, dtype `{}`) does not match `{}` (shape {:?}, dtype `{}`)",
                                    inter.with, hdr2.shape, hdr2.dtype_raw, seg.tensor, hdr.shape, hdr.dtype_raw
                                ),
                            );
                            all_entries_checked = false;
                        }
                        if inter.rows == 0 || sel_rows % inter.rows != 0 {
                            report.push(
                                "E08_TENSOR_INTERLEAVE",
                                &eloc,
                                format!(
                                    "interleave rows ({}) must divide selected rows ({sel_rows}) for `{}`",
                                    inter.rows, seg.tensor
                                ),
                            );
                            all_entries_checked = false;
                        }
                        match seg_bytes.checked_mul(2) {
                            Some(v) => seg_bytes = v,
                            None => {
                                report.push(
                                    "E08_TENSOR_SIZE",
                                    &eloc,
                                    format!("interleaved segment `{}` byte size overflows u64", seg.tensor),
                                );
                                all_entries_checked = false;
                                continue;
                            }
                        }
                    }

                    match total_bound_bytes.checked_add(seg_bytes) {
                        Some(v) => total_bound_bytes = v,
                        None => {
                            report.push("E08_TENSOR_SIZE", &eloc, format!("bound bytes overflow u64 for `{bname}`"));
                            all_entries_checked = false;
                        }
                    }
                }
            }
        }

        if all_entries_checked {
            if let Some((vars_max, default_calib)) = &env_maps {
                let calib_ref = resolved_calib.unwrap_or(default_calib);
                let env = EvalEnv { constants: &manifest.constants, vars: vars_max, calib: calib_ref };
                if let Ok(expected_bytes) = resolve_buffer_bytes(bspec, &env) {
                    if total_bound_bytes != expected_bytes {
                        report.push(
                            "E08_TENSOR_SIZE",
                            format!("buffers.{bname}"),
                            format!(
                                "bound safetensors total ({total_bound_bytes} B) does not match declared buffer `{bname}` size ({expected_bytes} B)"
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// Scans `.safetensors` headers (zero bulk data read!) returning validated tensor metadata.
fn scan_safetensors_headers(path: &Path) -> Result<BTreeMap<String, SafetensorsTensorHeader>, String> {
    let mut files = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else if path.is_dir() {
        for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|ext| ext == "safetensors") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        return Err(format!("path `{}` does not exist", path.display()));
    }

    let mut out = BTreeMap::new();
    for fpath in files {
        let mut f = File::open(&fpath).map_err(|e| format!("{}: {e}", fpath.display()))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len();
        let mut hdr_len_bytes = [0u8; 8];
        f.read_exact(&mut hdr_len_bytes).map_err(|e| format!("{}: header length: {e}", fpath.display()))?;
        let hdr_len = u64::from_le_bytes(hdr_len_bytes);
        if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES || hdr_len > file_len.saturating_sub(8) {
            return Err(format!(
                "{}: invalid safetensors header length {hdr_len} (file_len={file_len}, max={MAX_SAFETENSORS_HEADER_BYTES})",
                fpath.display()
            ));
        }
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr_buf).map_err(|e| format!("{}: header body: {e}", fpath.display()))?;
        let data_start =
            8u64.checked_add(hdr_len).ok_or_else(|| format!("{}: header offset overflow", fpath.display()))?;
        let parsed: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&hdr_buf).map_err(|e| format!("{}: header JSON: {e}", fpath.display()))?;
        for (name, val) in parsed {
            if name == "__metadata__" {
                continue;
            }
            let Some(arr) = val.get("data_offsets").and_then(|v| v.as_array()) else {
                return Err(format!("{}: tensor `{name}` missing `data_offsets`", fpath.display()));
            };
            if arr.len() != 2 {
                return Err(format!("{}: tensor `{name}` `data_offsets` must have 2 elements", fpath.display()));
            }
            let (Some(a), Some(b)) = (arr[0].as_u64(), arr[1].as_u64()) else {
                return Err(format!("{}: tensor `{name}` `data_offsets` must be u64 integers", fpath.display()));
            };
            if a > b {
                return Err(format!("{}: tensor `{name}` has inverted data_offsets [{a}, {b}]", fpath.display()));
            }
            let abs_offset = data_start
                .checked_add(a)
                .ok_or_else(|| format!("{}: tensor `{name}` start offset overflow", fpath.display()))?;
            let abs_end = data_start
                .checked_add(b)
                .ok_or_else(|| format!("{}: tensor `{name}` end offset overflow", fpath.display()))?;
            if abs_end > file_len {
                return Err(format!(
                    "{}: tensor `{name}` end offset {abs_end} exceeds file length {file_len}",
                    fpath.display()
                ));
            }
            let byte_len = b - a;

            let Some(dtype_raw) = val.get("dtype").and_then(|v| v.as_str()) else {
                return Err(format!("{}: tensor `{name}` missing string `dtype`", fpath.display()));
            };
            let dtype = DType::from_safetensors_str(dtype_raw);

            let Some(shape_arr) = val.get("shape").and_then(|v| v.as_array()) else {
                return Err(format!("{}: tensor `{name}` missing array `shape`", fpath.display()));
            };
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim_val in shape_arr {
                let Some(d) = dim_val.as_u64() else {
                    return Err(format!("{}: tensor `{name}` shape contains non-u64 dim", fpath.display()));
                };
                shape.push(d);
            }

            if let Some(dt) = dtype {
                let expected = dt
                    .checked_bytes_for_shape(&shape)
                    .map_err(|msg| format!("{}: tensor `{name}`: {msg}", fpath.display()))?;
                if expected != byte_len {
                    return Err(format!(
                        "{}: tensor `{name}` byte_len {byte_len} does not match shape {:?} x `{dt}` ({expected})",
                        fpath.display(),
                        shape
                    ));
                }
            }

            if out.contains_key(&name) {
                return Err(format!("{}: duplicate tensor `{name}` across safetensors files", fpath.display()));
            }
            out.insert(
                name,
                SafetensorsTensorHeader { abs_offset, byte_len, dtype_raw: dtype_raw.to_string(), dtype, shape },
            );
        }
    }
    Ok(out)
}
