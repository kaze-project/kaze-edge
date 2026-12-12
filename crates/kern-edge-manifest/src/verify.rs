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
use crate::kew::{KewIndex, KEW_ALIGN_BYTES, KEW_INDEX_FILENAME};
use crate::layout::{
    build_eval_maps, compute_layout_raw, resolve_buffer_bytes, resolve_scratch_bytes, PackPlan,
    MAILBOX_CACHE_LINE_BYTES,
};
use crate::machine::{self, MachineConfig};
use crate::protocol::Verified;
use crate::sha256::sha256_file;
use crate::types::*;
use crate::VerifyReport;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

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
];

/// Returns `true` if `entry` is a known built-in `extern:*` operator in `edge-1`.
pub fn is_known_extern(entry: &str) -> bool {
    KNOWN_EXTERN_OPS.contains(&entry)
}

fn max_shared_mem_for_sm(sm: Option<&str>) -> u64 {
    let Some(raw_sm) = sm else {
        // Without a pinned machine.toml, allow up to the highest known SM opt-in cap.
        return MAX_SHARED_MEM_227K;
    };
    // Strip trailing ASCII alphabetic feature suffixes (e.g. `sm_90a`, `sm_120a`, `sm_120f`, `sm_121a`).
    let base_sm = raw_sm.trim().trim_end_matches(|c: char| c.is_ascii_alphabetic());
    match base_sm {
        "sm_60" | "sm_61" | "sm_62" => MAX_SHARED_MEM_48K,
        "sm_75" => MAX_SHARED_MEM_64K,
        "sm_70" | "sm_72" => MAX_SHARED_MEM_96K,
        "sm_86" | "sm_89" | "sm_120" | "sm_121" => MAX_SHARED_MEM_99K,
        "sm_80" | "sm_87" => MAX_SHARED_MEM_163K,
        "sm_90" | "sm_100" | "sm_103" | "sm_110" => MAX_SHARED_MEM_227K,
        // Fail closed to the conservative 48 KiB CUDA floor for unrecognized explicit SM targets.
        _ => MAX_SHARED_MEM_48K,
    }
}

fn effective_max_shared_mem(machine: Option<&MachineConfig>) -> u64 {
    machine
        .and_then(|m| m.gpu.max_shared_mem_bytes)
        .unwrap_or_else(|| max_shared_mem_for_sm(machine.map(|m| m.gpu.sm.as_str())))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemOpInfo {
    is_wait: bool,
    dtype: DType,
}

fn parse_memop(entry: &str) -> Option<MemOpInfo> {
    match entry {
        "memop:wait_u64_ge" | "memop:wait_u64_eq" => Some(MemOpInfo { is_wait: true, dtype: DType::U64 }),
        "memop:wait_u32_ge" | "memop:wait_u32_eq" => Some(MemOpInfo { is_wait: true, dtype: DType::U32 }),
        "memop:write_u64" => Some(MemOpInfo { is_wait: false, dtype: DType::U64 }),
        "memop:write_u32" => Some(MemOpInfo { is_wait: false, dtype: DType::U32 }),
        _ => None,
    }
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

fn parse_arena_tier_name(s: &str) -> Option<ArenaTier> {
    match s {
        "vram_static" => Some(ArenaTier::VramStatic),
        "vram_vmm" => Some(ArenaTier::VramVmm),
        "host_pinned" => Some(ArenaTier::HostPinned),
        "host_mapped" => Some(ArenaTier::HostMapped),
        "nvme_direct" => Some(ArenaTier::NvmeDirect),
        _ => None,
    }
}

fn resolve_arena_tier(manifest: &Manifest, arena_or_tier: &str) -> Option<ArenaTier> {
    manifest.arenas.get(arena_or_tier).map(Arena::tier).or_else(|| parse_arena_tier_name(arena_or_tier))
}

fn arena_matches_constraint(manifest: &Manifest, actual_arena: &str, req: &str) -> bool {
    if actual_arena == req {
        return true;
    }
    if let (Some(actual), Some(req_tier)) = (manifest.arenas.get(actual_arena), parse_arena_tier_name(req)) {
        return actual.tier() == req_tier;
    }
    false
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
    buffer_max_bytes: BTreeMap<String, u64>,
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
            buffer_max_bytes: BTreeMap::new(),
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
            Arena::VramVmm { chunk_mib, .. } => {
                if *chunk_mib == 0 || !chunk_mib.is_power_of_two() {
                    ctx.report.push(
                        "E01_ARENA_VMM_CHUNK",
                        format!("arenas.{name}"),
                        format!("vram_vmm chunk_mib ({chunk_mib}) must be a power of two >= 1"),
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

    for (name, st) in &manifest.states {
        let loc = format!("states.{name}");
        if manifest.arenas.contains_key(st.arena()) {
            ctx.used.arenas.insert(st.arena().to_string());
        } else {
            ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown arena `{}`", st.arena()));
        }
        if let Some(ba) = st.backing_arena() {
            if let Some(arena) = manifest.arenas.get(ba) {
                ctx.used.arenas.insert(ba.to_string());
                if arena.tier() == ArenaTier::NvmeDirect {
                    ctx.report.push(
                        "E01_STATE_BACKING_ARENA",
                        &loc,
                        format!("backing_arena `{ba}` should be host memory, not nvme_direct"),
                    );
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown backing_arena `{ba}`"));
            }
        }
        if let Some(sa) = st.spill_arena() {
            if manifest.arenas.contains_key(sa) {
                ctx.used.arenas.insert(sa.to_string());
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown spill_arena `{sa}`"));
            }
        }
        match st {
            StateSpec::PagedTokens {
                bytes_per_token,
                page_tokens,
                initial_pages,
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
                if let Some(expr) = initial_pages {
                    ctx.used.mark_expr(expr, manifest);
                    if let Err(e) = expr.eval(&env_min) {
                        ctx.report.push(
                            "E01_EXPR_EVAL",
                            format!("{loc}.initial_pages"),
                            format!("initial_pages failed at lower bounds: {e}"),
                        );
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => ctx.report.push(
                            "E01_STATE_SIZE",
                            format!("{loc}.initial_pages"),
                            "paged_tokens initial_pages upper bound must be >= 1",
                        ),
                        Ok(pages) => {
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        format!("{loc}.initial_pages"),
                                        "paged_tokens initial_pages * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            format!("{loc}.initial_pages"),
                            format!("initial_pages failed at upper bounds: {e}"),
                        ),
                    }
                }
                if let Some(expr) = backing_pages {
                    ctx.used.mark_expr(expr, manifest);
                    if backing_arena.is_none() {
                        ctx.report.push(
                            "E01_STATE_BACKING_ARENA",
                            format!("{loc}.backing_pages"),
                            "paged_tokens `backing_pages` requires `backing_arena`",
                        );
                    }
                    if let Err(e) = expr.eval(&env_min) {
                        ctx.report.push(
                            "E01_EXPR_EVAL",
                            format!("{loc}.backing_pages"),
                            format!("backing_pages failed at lower bounds: {e}"),
                        );
                    }
                    match expr.eval(&env_max) {
                        Ok(pages) => {
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(pages).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        format!("{loc}.backing_pages"),
                                        "paged_tokens backing_pages * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            format!("{loc}.backing_pages"),
                            format!("backing_pages failed at upper bounds: {e}"),
                        ),
                    }
                }
            }
            StateSpec::PerSeq { bytes_per_seq, .. } => {
                if *bytes_per_seq == 0 {
                    ctx.report.push("E01_STATE_SIZE", &loc, "per_seq bytes_per_seq must be >= 1");
                }
            }
            StateSpec::BytePool { min_bytes, max_bytes, .. } => {
                if let Some(expr) = max_bytes {
                    ctx.used.mark_expr(expr, manifest);
                    if let Err(e) = expr.eval(&env_min) {
                        ctx.report.push(
                            "E01_EXPR_EVAL",
                            format!("{loc}.max_bytes"),
                            format!("byte_pool max_bytes failed at lower bounds: {e}"),
                        );
                    }
                    match expr.eval(&env_max) {
                        Ok(0) => ctx.report.push(
                            "E01_STATE_SIZE",
                            format!("{loc}.max_bytes"),
                            "byte_pool max_bytes upper bound must be >= 1",
                        ),
                        Ok(max_v) if max_v < *min_bytes => ctx.report.push(
                            "E01_STATE_SIZE",
                            format!("{loc}.max_bytes"),
                            format!("byte_pool max_bytes upper bound ({max_v}) is less than min_bytes ({min_bytes})"),
                        ),
                        Ok(_) => {}
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            format!("{loc}.max_bytes"),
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
                    if primary.tier() != ArenaTier::HostPinned {
                        ctx.report.push(
                            "E01_OVERFLOW_ARENA",
                            &loc,
                            format!(
                                "buffer with `overflow_arena` must have primary arena tier `host_pinned`, found `{}`",
                                primary.tier()
                            ),
                        );
                    }
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown overflow_arena `{oa}`"));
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

        // Fill validation
        if let Some(fill) = buf.fill {
            let expected_kind = fill.expected_buffer_kind();
            if buf.kind != expected_kind {
                ctx.report.push(
                    "E01_FILL_KIND",
                    &loc,
                    format!("fill `{fill}` requires buffer kind `{expected_kind}`, found `{}`", buf.kind),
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
            if fill == Fill::Position {
                verify_position_fill_shape(buf, manifest, &ctx.total_tokens_vars, &loc, &mut ctx.report);
            }
            if fill == Fill::NgramIds {
                verify_ngram_ids_fill_shape(buf, manifest, &ctx.total_tokens_vars, &loc, &mut ctx.report);
            }
        }

        // Domain validation
        if let Some(dom) = &buf.domain {
            verify_buffer_domain(dom, manifest, &env_min, &env_max, &mut ctx.used, &loc, &mut ctx.report);
        }

        // Bind validation
        if !buf.bind.is_empty() && !matches!(buf.kind, BufferKind::Weight | BufferKind::Source) {
            ctx.report.push(
                "E01_BIND_KIND",
                &loc,
                format!("`bind` is only valid on `weight` or `source` buffers, found `{}`", buf.kind),
            );
        }
        for (bi, entry) in buf.bind.iter().enumerate() {
            verify_bind_entry(entry, &format!("{loc}.bind[{bi}]"), &mut ctx.report);
        }
    }
}

fn verify_position_fill_shape(
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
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
    if buf.shape.len() == 2 {
        // Axis 0 MUST be a static constant W >= 1 (never a dynamic var or calib).
        let axis0_is_const = match &buf.shape[0] {
            Dim::Const(w) => *w >= 1,
            Dim::Ident(id) => manifest.constants.get(id).and_then(|c| c.as_u64()).is_some_and(|w| w >= 1),
            Dim::Calib { .. } => false,
        };
        if !axis0_is_const {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `position` must have shape `[W, total_tokens]` where axis 0 is a constant `W >= 1`",
            );
        }
        // Axis 1 MUST match the `total_tokens` var or a static constant count >= 1.
        let axis1_ok = match &buf.shape[1] {
            Dim::Const(n) => *n >= 1,
            Dim::Ident(id) => {
                if manifest.vars.contains_key(id) {
                    total_tokens_vars.contains(&id.as_str())
                } else {
                    manifest.constants.get(id).and_then(|c| c.as_u64()).is_some_and(|n| n >= 1)
                }
            }
            Dim::Calib { .. } => false,
        };
        if !axis1_ok {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `position` must have shape `[W, total_tokens]` where axis 1 matches the `total_tokens` var or a static count",
            );
        }
    }
}

fn verify_ngram_ids_fill_shape(
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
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

    let max_tokens =
        total_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max).unwrap_or_else(|| {
            manifest
                .programs
                .values()
                .filter_map(|p| p.step)
                .map(|s| match s.tokens_per_seq {
                    TokensPerSeq::Fixed(k) => s.max_seqs.saturating_mul(k),
                    TokensPerSeq::Var(_) => 2,
                })
                .max()
                .unwrap_or(1)
        });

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
    }
}

fn verify_buffer_domain(
    dom: &Domain,
    manifest: &Manifest,
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    used: &mut UsageTracker,
    loc: &str,
    report: &mut VerifyReport,
) {
    if let Some(st_name) = &dom.capacity_of {
        if manifest.states.contains_key(st_name) {
            used.states.insert(st_name.clone());
        } else {
            report.push("E01_DOMAIN_REF", loc, format!("domain.capacity_of references unknown state `{st_name}`"));
        }
    }
    if let Some(target) = &dom.index_into {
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
    let eval_bound = |b: &Bound, env: &EvalEnv<'_>, used: &mut UsageTracker, rep: &mut VerifyReport| -> Option<f64> {
        match b {
            Bound::Int(v) => Some(*v as f64),
            Bound::Float(v) => {
                if !v.is_finite() {
                    rep.push("E01_DOMAIN_BOUND", loc, "domain bound must be finite");
                    None
                } else {
                    Some(*v)
                }
            }
            Bound::Expr(e) => {
                used.mark_expr(e, manifest);
                match e.eval(env) {
                    Ok(v) => Some(v as f64),
                    Err(err) => {
                        rep.push("E01_DOMAIN_BOUND", loc, format!("domain bound expr error: {err}"));
                        None
                    }
                }
            }
        }
    };
    let lo = dom.min.as_ref().and_then(|b| eval_bound(b, env_min, used, report));
    let hi = dom.max.as_ref().and_then(|b| eval_bound(b, env_max, used, report));
    if let (Some(l), Some(h)) = (lo, hi) {
        if l > h {
            report.push("E01_DOMAIN_RANGE", loc, format!("domain min ({l}) exceeds max ({h})"));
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
        if mspec.source.trim().is_empty() {
            ctx.report.push("E01_MODULE_SOURCE", &loc, "module source must not be empty");
        }
        if !is_valid_sha256_hex(&mspec.sha256) {
            ctx.report.push(
                "E01_MODULE_SHA256",
                &loc,
                format!("module sha256 `{}` must be 64 hex characters", mspec.sha256),
            );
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
    let max_shared_mem = effective_max_shared_mem(ctx.machine);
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
                if manifest.arenas.contains_key(a) {
                    ctx.used.arenas.insert(a.clone());
                } else {
                    ctx.report.push("E01_UNKNOWN_ARENA", &sloc, format!("unknown scratch arena `{a}`"));
                }
            }
            for dim in &sspec.shape {
                ctx.used.mark_dim(dim, manifest);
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
                &env_min,
                &env_max,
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
    env_min: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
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

    if let Some(w) = when_opt {
        if let Some(vspec) = manifest.vars.get(&w.var) {
            used.vars.insert(w.var.clone());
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
        } else {
            report.push("E01_UNKNOWN_VAR", lloc, format!("when references unknown var `{}`", w.var));
        }
    }

    let is_builtin = match launch {
        Launch::Module(m) => {
            verify_module_launch(manifest, op, m, max_shared_mem, env_min, env_max, op_loc, lloc, used, report);
            false
        }
        Launch::Builtin(b) => {
            verify_builtin_launch(manifest, op, b, lloc, report);
            true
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
            env_max,
            lloc,
            used,
            used_scratches,
            report,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_module_launch(
    manifest: &Manifest,
    op: &OpSpec,
    m: &ModuleLaunch,
    max_shared_mem: u64,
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
                        if let Err(e) = gexpr.eval(env_min) {
                            report.push("E01_GRID_EVAL", lloc, format!("grid[{axis}] failed at lower bounds: {e}"));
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
                    Ok(v) if v > max_shared_mem => report.push(
                        "E01_SMEM_LIMIT",
                        lloc,
                        format!("shared_mem upper bound {v} exceeds hardware cap {max_shared_mem}"),
                    ),
                    Ok(_) => {}
                    Err(e) => report.push("E01_SMEM_OVERFLOW", lloc, format!("shared_mem failed at upper bounds: {e}")),
                }
            }
            for (pi, p) in op.params.iter().enumerate() {
                if let Some(a) = p.arena() {
                    if resolve_arena_tier(manifest, a) == Some(ArenaTier::NvmeDirect) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!("GPU target module `{}` cannot access nvme_direct arena `@{a}`", m.module),
                        );
                    }
                }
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

fn verify_builtin_launch(manifest: &Manifest, op: &OpSpec, b: &BuiltinLaunch, lloc: &str, report: &mut VerifyReport) {
    if b.entry.starts_with("memop:") {
        let Some(info) = parse_memop(&b.entry) else {
            report.push("E01_UNKNOWN_MEMOP", lloc, format!("unsupported memop `{}`", b.entry));
            return;
        };
        // Synthesize default `[Param(0), Param(1), ...]` matching `op.params` when `args` is omitted
        // so omitted `memop:*` args never bypass arity, direction, width, or arena validation.
        let default_args: Vec<LaunchArg>;
        let largs: &[LaunchArg] = match &b.args {
            Some(a) => a.as_slice(),
            None => {
                default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
                &default_args
            }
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
        } else if !is_known_extern(&b.entry) {
            report.push(
                "E01_UNKNOWN_EXTERN",
                lloc,
                format!("unsupported extern op `{}` (supported: {})", b.entry, KNOWN_EXTERN_OPS.join(", ")),
            );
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
fn verify_launch_args(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    op: &OpSpec,
    lparams_opt: Option<&Vec<ParamType>>,
    largs: &[LaunchArg],
    is_builtin: bool,
    env_max: &EvalEnv<'_>,
    lloc: &str,
    used: &mut UsageTracker,
    used_scratches: &mut BTreeSet<String>,
    report: &mut VerifyReport,
) {
    if let Some(lp) = lparams_opt {
        if largs.len() != lp.len() {
            report.push(
                "E01_LAUNCH_ARITY",
                lloc,
                format!("launch specifies {} args but {} launch params", largs.len(), lp.len()),
            );
        }
    }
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

        if let Some(th) = &w.threads {
            ctx.used.mark_expr(th, manifest);
            match th.eval(&env_max) {
                Ok(0) => ctx.report.push("E01_WORKER_THREADS", &loc, "worker threads upper bound must be >= 1"),
                Ok(_) => {}
                Err(e) => ctx.report.push("E01_WORKER_THREADS", &loc, format!("worker threads expr error: {e}")),
            }
            if let Err(e) = th.eval(&env_min) {
                ctx.report.push("E01_WORKER_THREADS", &loc, format!("worker threads lower-bound error: {e}"));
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
        let mut decl_reads: BTreeSet<String> = BTreeSet::new();
        let mut decl_writes: BTreeSet<String> = BTreeSet::new();
        for r in &w.reads {
            decl_reads.insert(r.clone());
            check_worker_mem_tier(manifest, w.device, r, false, &loc, &mut ctx.used, &mut ctx.report);
        }
        for wr in &w.writes {
            decl_writes.insert(wr.clone());
            check_worker_mem_tier(manifest, w.device, wr, true, &loc, &mut ctx.used, &mut ctx.report);
        }

        // Validate worker.op and worker.args exact match with reads/writes
        if let Some(ext) = w.op.strip_prefix("extern:") {
            verify_worker_extern_op(
                manifest,
                w,
                ext,
                &ctx.buffer_max_bytes,
                &decl_reads,
                &decl_writes,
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

fn check_worker_mem_tier(
    manifest: &Manifest,
    device: WorkerDevice,
    mem_name: &str,
    is_write: bool,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    let arena_name = if let Some(b) = manifest.buffers.get(mem_name) {
        used.buffers.insert(mem_name.to_string());
        if is_write && matches!(b.kind, BufferKind::Weight | BufferKind::Source | BufferKind::Input) {
            report.push(
                "E01_IMMUTABLE_WRITE",
                loc,
                format!("worker writes immutable `{}` buffer `{mem_name}`", b.kind),
            );
        }
        Some(b.arena.as_str())
    } else if let Some(s) = manifest.states.get(mem_name) {
        used.states.insert(mem_name.to_string());
        Some(s.arena())
    } else {
        report.push("E01_UNKNOWN_MEM", loc, format!("worker references unknown buffer/state `{mem_name}`"));
        None
    };
    if let Some(aname) = arena_name {
        if let Some(arena) = manifest.arenas.get(aname) {
            let tier = arena.tier();
            if worker_forbids_tier(device, tier) {
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("{device} worker cannot access `{mem_name}` in `{tier}` arena `{aname}`"),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_extern_op(
    manifest: &Manifest,
    w: &WorkerSpec,
    ext: &str,
    buffer_max_bytes: &BTreeMap<String, u64>,
    decl_reads: &BTreeSet<String>,
    decl_writes: &BTreeSet<String>,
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
    if ext.starts_with("nvme_") && w.device != WorkerDevice::Nvme {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("extern op `{}` requires `device: \"nvme\"`, found `{}`", w.op, w.device),
        );
    } else if ext.starts_with("dma_") && w.device != WorkerDevice::Dma {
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
    if (ext.starts_with("dma_") || ext.starts_with("nvme_")) && w.args.len() < 3 {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("extern op `{}` requires at least 3 args, found {}", w.op, w.args.len()),
        );
    }

    let mut arg_mem = BTreeSet::new();
    for (ai, warg) in w.args.iter().enumerate() {
        let aloc = format!("{loc}.args[{ai}]");
        let is_dma_plan = ext.starts_with("dma_") && ai == 2;
        let is_nvme_req = ext.starts_with("nvme_") && ai == 1;
        let is_nvme_dst = ext.starts_with("nvme_") && ai == 2;
        match warg {
            WorkerArg::WatchValue { watch_value: true } => {}
            WorkerArg::WatchValue { watch_value: false } => {
                report.push("E01_WORKER_ARG", &aloc, "watch_value must be `true`");
            }
            WorkerArg::Call(CallArg::Buf { buf, offset }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    used.buffers.insert(buf.clone());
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
                    if let Some(aspec) = manifest.arenas.get(&bspec.arena) {
                        let tier = aspec.tier();
                        if worker_forbids_tier(w.device, tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("{} worker cannot pass `{buf}` in `{tier}` arena `{}`", w.device, bspec.arena),
                            );
                        }
                        if (is_dma_plan || is_nvme_req || is_nvme_dst)
                            && !matches!(tier, ArenaTier::HostMapped | ArenaTier::HostPinned)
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
                                    "{role_label} buffer `{buf}` must reside in `host_mapped` or `host_pinned`, found `{tier}`"
                                ),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
                arg_mem.insert(buf.clone());
            }
            WorkerArg::Call(CallArg::State { state, .. }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    used.states.insert(state.clone());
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
                    }
                } else {
                    report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
                if is_dma_plan {
                    report.push(
                        "E01_WORKER_ARG",
                        &aloc,
                        format!("dma worker plan arg[2] must be a host buffer, not state `{state}`"),
                    );
                }
                arg_mem.insert(state.clone());
            }
            WorkerArg::Call(CallArg::Var { var }) => {
                if manifest.vars.contains_key(var) {
                    used.vars.insert(var.clone());
                } else {
                    report.push("E01_UNKNOWN_VAR", &aloc, format!("unknown var `{var}`"));
                }
            }
            WorkerArg::Call(CallArg::Calib { calib }) => {
                if manifest.calib.contains_key(calib) {
                    used.calibs.insert(calib.clone());
                } else {
                    report.push("E01_UNKNOWN_CALIB", &aloc, format!("unknown calib `{calib}`"));
                }
            }
            WorkerArg::Call(CallArg::Constant { constant }) => {
                if manifest.constants.contains_key(constant) {
                    used.constants.insert(constant.clone());
                } else {
                    report.push("E01_UNKNOWN_CONSTANT", &aloc, format!("unknown constant `{constant}`"));
                }
            }
            WorkerArg::Call(CallArg::Expr { expr }) => {
                used.mark_expr(expr, manifest);
            }
            WorkerArg::Call(_) => {}
        }
    }
    let decl_all: BTreeSet<String> = decl_reads.union(decl_writes).cloned().collect();
    for extra in arg_mem.difference(&decl_all) {
        report.push(
            "E02_WORKER_RW_ESCAPE",
            loc,
            format!("worker.args references `{extra}`, which is not declared in worker.reads or worker.writes"),
        );
    }
    for missing in decl_all.difference(&arg_mem) {
        report.push(
            "E02_WORKER_RW_MISMATCH",
            loc,
            format!("worker declares `{missing}` in reads/writes, but never passes it in worker.args"),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_manifest_op(
    manifest: &Manifest,
    w: &WorkerSpec,
    op: &OpSpec,
    buffer_max_bytes: &BTreeMap<String, u64>,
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
    for (li, launch) in op.implementation.launches.iter().enumerate() {
        let lloc = format!("{loc} (op `{}` launch[{li}])", w.op);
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
                    if let Some(aspec) = manifest.arenas.get(&bspec.arena) {
                        let tier = aspec.tier();
                        if worker_forbids_tier(w.device, tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("{} worker cannot pass `{buf}` in `{tier}` arena `{}`", w.device, bspec.arena),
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
            (WorkerArg::Call(CallArg::State { state, .. }), ParamType::State { dir, arena }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    used.states.insert(state.clone());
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

        let mut call_waits: Vec<Vec<(String, u64)>> = vec![Vec::new(); prog.calls.len()];
        for (ci, call) in prog.calls.iter().enumerate() {
            verify_program_call(ctx, pname, prog, ci, call, &active_worker_set, &mut call_waits[ci]);
        }

        verify_program_liveness_and_races(manifest, pname, prog, &active_worker_set, &call_waits, &mut ctx.report);
    }
}

struct CallLaunchKinds {
    has_gpu_launch: bool,
    has_cpu_launch: bool,
    has_dma_extern: bool,
}

fn verify_program_call<'a>(
    ctx: &mut VerifyCtx<'a>,
    pname: &str,
    prog: &ProgramSpec,
    ci: usize,
    call: &'a Call,
    active_worker_set: &BTreeSet<String>,
    call_waits_out: &mut Vec<(String, u64)>,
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

    CallLaunchKinds { has_gpu_launch, has_cpu_launch, has_dma_extern }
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
                    }
                    if bspec.kind == BufferKind::Source && !prog.derive {
                        ctx.report.push(
                            "E01_SOURCE_OUTSIDE_DERIVE",
                            &aloc,
                            format!("`source` buffer `{buf}` may only be read in a `derive: true` program"),
                        );
                    }
                    if let Some(aspec) = manifest.arenas.get(&bspec.arena) {
                        let tier = aspec.tier();
                        if (kinds.has_gpu_launch || kinds.has_dma_extern) && tier == ArenaTier::NvmeDirect {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("GPU/DMA op `{}` cannot access nvme_direct buffer `{buf}`", call.op),
                            );
                        }
                        if kinds.has_cpu_launch
                            && matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("cpu_cabi op `{}` cannot access `{tier}` buffer `{buf}`", call.op),
                            );
                        }
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
            }
            (CallArg::State { state, .. }, ParamType::State { arena, .. }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    ctx.used.states.insert(state.clone());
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
                        if (kinds.has_gpu_launch || kinds.has_dma_extern) && tier == ArenaTier::NvmeDirect {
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
}

fn verify_call_memop_launches(
    ctx: &mut VerifyCtx<'_>,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    cloc: &str,
    call_waits_out: &mut Vec<(String, u64)>,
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
            Some(Arena::VramStatic {} | Arena::VramVmm { .. }) => {}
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
            call_waits_out.push((buf.clone(), *offset));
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

    if let Ok(layout) = compute_layout_raw(manifest, &ctx.vars_max, &ctx.calib_max) {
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
    map.into_iter().collect()
}

fn verify_program_liveness_and_races(
    manifest: &Manifest,
    pname: &str,
    prog: &ProgramSpec,
    active_workers: &BTreeSet<String>,
    call_waits: &[Vec<(String, u64)>],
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

    // Step 2 (Rule 4): Match every `memop:wait(S)` to a fresh strictly preceding trigger call
    let mut matched_wait_triggers: Vec<Vec<(usize, String)>> = vec![Vec::new(); n];
    let mut consumed_triggers: BTreeSet<(usize, String)> = BTreeSet::new();

    for (wi, waits) in call_waits.iter().enumerate() {
        for (sig_buf, offset) in waits {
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
                    if *offset != 0 {
                        report.push(
                            "E04_WAIT_OFFSET_MISMATCH",
                            call_desc(wi),
                            format!(
                                "memop:wait on `{sig_buf}` uses non-zero byte offset {offset}, which cannot match worker `{wname}` signal (workers always signal offset 0)"
                            ),
                        );
                    }
                    consumed_triggers.insert((ti, sig_buf.clone()));
                    if !prog.calls[ti].bypass_signals.iter().any(|s| s == sig_buf) {
                        report.push(
                            "E04_DEADLOCK_NO_BYPASS",
                            call_desc(ti),
                            format!(
                                "call triggers worker `{wname}` for wait {} on `{sig_buf}`, but `bypass_signals` does not include `{sig_buf}` (empty-work deadlock hazard)",
                                call_desc(wi)
                            ),
                        );
                    }
                    matched_wait_triggers[wi].push((ti, wname));
                }
            }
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
    let manifest = verified.manifest();
    let mut report = VerifyReport::new();

    // 1. Modules: existence, SHA-256, ELF magic, optional ABI hook
    if let Some(kdir) = opts.kernels_dir {
        verify_modules_dir(manifest, kdir, opts.module_abi_hook, &mut report);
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
            Some(&kew_covered),
            false,
            opts.draft_weights_dir.is_some(),
            &mut report,
        );
        kew_covered.extend(summary.covered_buffers);
        kew_derive_completed |= summary.derive_completed;

        // If `draft_weights_dir` was also supplied alongside a `.kew` base dir, verify any uncovered `draft::` bindings.
        if let Some(ddir) = opts.draft_weights_dir {
            verify_safetensors_dirs(manifest, None, Some(ddir), &kew_covered, kew_derive_completed, &mut report);
        }
    } else if opts.weights_dir.is_some() || opts.draft_weights_dir.is_some() {
        verify_safetensors_dirs(
            manifest,
            opts.weights_dir,
            opts.draft_weights_dir,
            &kew_covered,
            kew_derive_completed,
            &mut report,
        );
    }

    if report.is_empty() {
        Ok(())
    } else {
        Err(report)
    }
}

fn verify_modules_dir(
    manifest: &Manifest,
    kdir: &Path,
    module_abi_hook: Option<&ModuleAbiHook<'_>>,
    report: &mut VerifyReport,
) {
    for (mname, mspec) in &manifest.modules {
        let loc = format!("modules.{mname}");
        let path = kdir.join(&mspec.source);
        if !path.is_file() {
            report.push("E08_MODULE_MISSING", &loc, format!("compiled module file not found: `{}`", path.display()));
            continue;
        }

        match sha256_file(&path) {
            Ok(actual) => {
                if !actual.eq_ignore_ascii_case(&mspec.sha256) {
                    report.push(
                        "E08_MODULE_SHA256_MISMATCH",
                        &loc,
                        format!(
                            "SHA-256 mismatch for `{}`: manifest expects `{}`, file has `{actual}`",
                            path.display(),
                            mspec.sha256
                        ),
                    );
                }
            }
            Err(e) => {
                report.push("E08_MODULE_IO", &loc, format!("failed to hash `{}`: {e}", path.display()));
                continue;
            }
        }

        if matches!(mspec.target, ModuleTarget::Cubin | ModuleTarget::Hsaco | ModuleTarget::CpuCabi) {
            let mut magic = [0u8; 4];
            match File::open(&path).and_then(|mut f| f.read_exact(&mut magic)) {
                Ok(()) if &magic == b"\x7fELF" => {}
                Ok(()) => {
                    report.push(
                        "E08_MODULE_BAD_MAGIC",
                        &loc,
                        format!("`{}` ({}) does not start with ELF magic \\x7fELF", path.display(), mspec.target),
                    );
                }
                Err(e) => {
                    report.push("E08_MODULE_IO", &loc, format!("failed to read header of `{}`: {e}", path.display()));
                }
            }
        }

        if let Some(hook) = module_abi_hook {
            if let Err(msg) = hook(mname, mspec, &path) {
                report.push("E08_MODULE_ABI", &loc, msg);
            }
        }
    }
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

    if manifest_sha256.is_some() || kew.manifest_sha256.is_some() {
        if let Err(msg) = crate::kew::kew_fingerprint_matches(&kew, manifest, manifest_sha256) {
            report.push("E08_KEW_MANIFEST_MISMATCH", "weights", msg);
        }
    }

    if kew.align_bytes < KEW_ALIGN_BYTES || kew.align_bytes % KEW_ALIGN_BYTES != 0 {
        report.push(
            "E08_NVME_ALIGNMENT",
            "weights",
            format!(".kew index align_bytes ({}) must be a multiple of 4096", kew.align_bytes),
        );
    }

    for (si, shard) in kew.shards.iter().enumerate() {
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
                    BindEntry::Segment(s) => s.tensor.starts_with("draft::"),
                });
            let covered_elsewhere =
                already_covered.is_some_and(|s| s.contains(bname)) || (has_draft_fallback && is_draft_only);
            let partial_skip = kew.partial && allow_partial && !is_nvme;
            let required = expected_in_full_kew && !partial_skip && !covered_elsewhere;
            if required {
                report.push(
                    "E08_KEW_BUFFER_MISSING",
                    format!("buffers.{bname}"),
                    format!("weight buffer `{bname}` is missing from `.kew` index"),
                );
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
            }
        } else {
            report.push(
                "E08_KEW_BOUNDS",
                format!("buffers.{bname}"),
                format!(".kew shard index {} out of range", entry.shard),
            );
        }

        if let Some((vars_max, calib_map)) = &env_maps {
            let env = EvalEnv { constants: &manifest.constants, vars: vars_max, calib: calib_map };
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
    }

    summary
}

fn verify_safetensors_dirs(
    manifest: &Manifest,
    weights_dir: Option<&Path>,
    draft_weights_dir: Option<&Path>,
    kew_covered: &BTreeSet<String>,
    kew_derive_completed: bool,
    report: &mut VerifyReport,
) {
    let mut headers: BTreeMap<String, (u64, u64)> = BTreeMap::new();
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
                for (name, span) in dh {
                    headers.insert(format!("draft::{name}"), span);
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
            let tname = match entry {
                BindEntry::Tensor(t) => t.as_str(),
                BindEntry::Segment(s) => s.tensor.as_str(),
            };
            if tname.starts_with("draft::") {
                need_draft_st = true;
            } else {
                need_base_st = true;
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

        for (bi, entry) in bspec.bind.iter().enumerate() {
            let mut tensor_names: Vec<&str> = Vec::with_capacity(2);
            match entry {
                BindEntry::Tensor(t) => tensor_names.push(t.as_str()),
                BindEntry::Segment(s) => {
                    tensor_names.push(s.tensor.as_str());
                    if let Some(inter) = &s.interleave {
                        tensor_names.push(inter.with.as_str());
                    }
                }
            }
            for tname in tensor_names {
                let is_draft = tname.starts_with("draft::");
                if weights_dir.is_none() && !is_draft {
                    continue;
                }
                let src_dir = if is_draft {
                    draft_weights_dir.or(weights_dir).expect("at least one dir present")
                } else {
                    weights_dir.expect("checked weights_dir is_some")
                };
                let Some(&(abs_off, byte_len)) = headers.get(tname) else {
                    report.push(
                        "E08_TENSOR_MISSING",
                        format!("buffers.{bname}.bind[{bi}]"),
                        format!("bound tensor `{tname}` not found in `{}`", src_dir.display()),
                    );
                    continue;
                };
                if is_nvme && (abs_off % req_align != 0 || byte_len % req_align != 0) {
                    report.push(
                        "E08_NVME_ALIGNMENT",
                        format!("buffers.{bname}.bind[{bi}]"),
                        format!(
                            "nvme_direct binding `{tname}` has safetensors file offset {abs_off} / len {byte_len}, which is not {req_align}B aligned (pack with `kern-edge pack --only-tier nvme_direct`)"
                        ),
                    );
                }
            }
        }
    }
}

/// Scans `.safetensors` headers (zero bulk data read!) returning `tensor_name -> (abs_file_offset, byte_len)`.
fn scan_safetensors_headers(path: &Path) -> Result<BTreeMap<String, (u64, u64)>, String> {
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
        if hdr_len > file_len.saturating_sub(8) {
            return Err(format!("{}: invalid safetensors header length {hdr_len}", fpath.display()));
        }
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr_buf).map_err(|e| format!("{}: header body: {e}", fpath.display()))?;
        let data_start = 8 + hdr_len;
        let parsed: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&hdr_buf).map_err(|e| format!("{}: header JSON: {e}", fpath.display()))?;
        for (name, val) in parsed {
            if name == "__metadata__" {
                continue;
            }
            if let Some(arr) = val.get("data_offsets").and_then(|v| v.as_array()) {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_u64(), arr[1].as_u64()) {
                        out.insert(name, (data_start + a, b.saturating_sub(a)));
                    }
                }
            }
        }
    }
    Ok(out)
}
