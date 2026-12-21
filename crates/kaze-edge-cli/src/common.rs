//! Shared `Protocol`-driven engine loading, pre-projected async staging (`StepFillPlan`),
//! zero-copy last-row logits reading, unified `SpecDecodeStep`, tokenizer/chat discovery,
//! RAII `SpillCost` checks, and telemetry utilities for `kaze-edge-cli`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::ValueEnum;
use kaze_edge_exec::{Engine, EngineOptions, ExecMemory, StepTelemetry};
use kaze_edge_manifest::{
    normalize_vars, program_reads_buffer_unconditional, safetensors_sources_digest, sha256_file, verify, BufferKind,
    CalibRole, ConstValue, DType, Dim, EvalEnv, Fill, GraphMode, IoEngine, KewFingerprintContext, LogitsLayout,
    MachineConfig, Manifest, ProgramRole, Protocol, StateInfo, StateKind, StateSpec, TokensPerSeq, VarRole, Verified,
    KEW_ALIGN_BYTES,
};
use kaze_edge_mem::{
    parse_byte_size, peek_kew_derive_completed, plan_staged_derive_deferred_weights, read_proc_mem_status,
    restore_aligned_buf, spill_aligned_buf, AlignedBuf, AllocateOptions, LoadOptions, MemConfig, MemoryManager,
    NvmeDirectEngine, PinMode, RamBudgetLedger, WeightLoadFilter, WeightLoadStats,
};
use kaze_edge_pool::{
    ElasticVmmLedger, OffloadPolicy, SpillCostParams, VmmLedgerConfig, VmmResizeAction, DEFAULT_SPILL_COST_MIN_RATIO,
    DEFAULT_VMM_GRANULARITY_BYTES,
};
use kaze_edge_serve::{ChatRenderOptions, ChatRenderer, EdgeTokenizer};
use kaze_edge_test::{write_tensor_dump, DumpIndex, TensorDumpEntry};

use crate::sampler::SamplingParams;

/// CLI pinning mode selector for `host_pinned` arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliPinMode {
    PinAfterFill,
    NaiveHostAlloc,
}

impl CliPinMode {
    pub fn as_str(self) -> &'static str {
        match self {
            CliPinMode::PinAfterFill => "pin-after-fill",
            CliPinMode::NaiveHostAlloc => "naive-host-alloc",
        }
    }

    pub fn to_mem_pin_mode(self) -> PinMode {
        match self {
            CliPinMode::PinAfterFill => PinMode::PinAfterFill,
            CliPinMode::NaiveHostAlloc => PinMode::NaiveHostAlloc,
        }
    }
}

/// Telemetry recorded during memory allocation, weight loading, and engine initialization.
#[derive(Debug, Clone)]
pub struct LoadTelemetry {
    pub format: String,
    pub pin_mode: String,
    pub buffers_loaded: usize,
    pub kew_buffers_loaded: usize,
    pub derive_already_completed: bool,
    pub overflowed_buffers: Vec<String>,
    pub read_ms: f64,
    pub pin_ms: f64,
    pub h2d_ms: f64,
    pub alloc_ms: f64,
    pub init_ms: f64,
    pub total_ms: f64,
    pub vram_static_mib: f64,
    pub vram_vmm_mib: f64,
    pub host_pinned_mib: f64,
    pub host_unpinned_anon_mib: f64,
    pub host_file_mmap_mib: f64,
    pub host_mapped_mib: f64,
    pub rss_mib: f64,
    pub hwm_mib: f64,
    ram_budget: Option<Arc<RamBudgetLedger>>,
}

impl LoadTelemetry {
    #[cfg(test)]
    pub fn default_for_test() -> Self {
        Self {
            format: "safetensors".into(),
            pin_mode: "pin-after-fill".into(),
            buffers_loaded: 0,
            kew_buffers_loaded: 0,
            derive_already_completed: false,
            overflowed_buffers: Vec::new(),
            read_ms: 0.0,
            pin_ms: 0.0,
            h2d_ms: 0.0,
            alloc_ms: 0.0,
            init_ms: 0.0,
            total_ms: 0.0,
            vram_static_mib: 0.0,
            vram_vmm_mib: 0.0,
            host_pinned_mib: 0.0,
            host_unpinned_anon_mib: 0.0,
            host_file_mmap_mib: 0.0,
            host_mapped_mib: 0.0,
            rss_mib: 0.0,
            hwm_mib: 0.0,
            ram_budget: None,
        }
    }

    /// Returns the live shared [`RamBudgetLedger`] backing `MemoryManager`, whose
    /// `remaining_bytes()` reflects exact post-`derive` budget after `Source` release.
    pub fn ram_budget(&self) -> Option<&Arc<RamBudgetLedger>> {
        self.ram_budget.as_ref()
    }

    /// Refreshes all tier MiB and RSS/HWM fields from live `engine.memory().tier_bytes_breakdown()`
    /// (call after `engine.run_derive_programs(...)` releases `BufferKind::Source` and reclaims
    /// `BytePool` VRAM).
    pub fn refresh_post_derive(&mut self, engine: &Engine) {
        let bd = engine.memory().tier_bytes_breakdown();
        let (rss_mib_now, hwm_mib_now) = read_proc_rss_hwm_mib();
        self.vram_static_mib = round1_mib(bd.vram_static);
        self.vram_vmm_mib = round1_mib(bd.vram_vmm);
        self.host_pinned_mib = round1_mib(bd.host_pinned);
        self.host_unpinned_anon_mib = round1_mib(bd.host_unpinned_anon);
        self.host_file_mmap_mib = round1_mib(bd.host_file_mmap);
        self.host_mapped_mib = round1_mib(bd.host_mapped);
        self.rss_mib = (rss_mib_now * 10.0).round() / 10.0;
        self.hwm_mib = self.hwm_mib.max((hwm_mib_now * 10.0).round() / 10.0);
    }
}

fn round1_mib(bytes: u64) -> f64 {
    ((bytes as f64) / (1024.0 * 1024.0) * 10.0).round() / 10.0
}

/// Parameters controlling [`build_engine`].
pub struct EngineLoadOpts<'a> {
    pub manifest_path: &'a Path,
    pub machine_path: Option<&'a Path>,
    pub gpu: u32,
    pub kernels_dir: &'a Path,
    pub ram_budget: Option<&'a str>,
    pub nvme_dir: &'a Path,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
    pub weights_dir: Option<&'a Path>,
    pub draft_weights_dir: Option<&'a Path>,
    pub kew_cache_dir: Option<&'a Path>,
    pub numa_node_override: Option<i32>,
    pub cpu_threads_override: Option<usize>,
    pub pin_mode: CliPinMode,
    pub pre_evict_cache: bool,
}

/// Returns the number of logical `dtype` elements fitting inside `bytes` storage bytes
/// (handles both byte-addressed dtypes and packed sub-byte 4-bit dtypes `Fp4E2m1`/`I4`/`U4`).
#[inline]
pub fn dtype_elems_for_bytes(dtype: DType, bytes: u64) -> usize {
    let elems = match dtype.byte_width_if_whole() {
        Some(bw) => bytes / bw.max(1),
        None => bytes.saturating_mul(dtype.packing_divisor()),
    };
    usize::try_from(elems).unwrap_or(usize::MAX)
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Formats `value` as compact single-line JSON when `compact` (`--json`) is set,
/// or pretty-printed JSON by default.
pub fn format_json_output<T: serde::Serialize>(value: &T, compact: bool) -> Result<String, String> {
    if compact {
        serde_json::to_string(value).map_err(|e| e.to_string())
    } else {
        serde_json::to_string_pretty(value).map_err(|e| e.to_string())
    }
}

pub fn parse_i64_csv(raw: &str) -> Result<Vec<i64>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            let v: i64 = t.parse().map_err(|e| format!("invalid integer `{t}` in CSV: {e}"))?;
            out.push(v);
        }
    }
    Ok(out)
}

/// Parses repeatable/CSV `<call_label>:<buffer_name>` hook specifications fail-closed
/// and verifies that every target buffer exists in `manifest`.
pub fn parse_after_hooks(
    raw_items: &[String],
    manifest: &Manifest,
    flag_name: &str,
) -> Result<Vec<(String, String)>, String> {
    let mut hooks = Vec::new();
    for raw in raw_items {
        if raw.trim().is_empty() {
            return Err(format!("empty `{flag_name}` value; expected `<call_label>:<buffer_name>`"));
        }
        for part in raw.split(',') {
            let item = part.trim();
            if item.is_empty() {
                return Err(format!(
                    "malformed `{flag_name}` entry in `{raw}`: empty item; expected `<call_label>:<buffer_name>`"
                ));
            }
            let Some((lbl, buf)) = item.split_once(':') else {
                return Err(format!("malformed `{flag_name}` entry `{item}`: expected `<call_label>:<buffer_name>`"));
            };
            let lbl = lbl.trim();
            let buf = buf.trim();
            if lbl.is_empty() || buf.is_empty() || buf.contains(':') {
                return Err(format!("malformed `{flag_name}` entry `{item}`: expected `<call_label>:<buffer_name>`"));
            }
            if !manifest.buffers.contains_key(buf) {
                return Err(format!("unknown buffer `{buf}` in `{flag_name}` entry `{item}`"));
            }
            hooks.push((lbl.to_string(), buf.to_string()));
        }
    }
    Ok(hooks)
}

pub fn read_proc_rss_hwm_mib() -> (f64, f64) {
    let st = read_proc_mem_status();
    let mib = 1024.0 * 1024.0;
    (st.rss_bytes as f64 / mib, st.peak_rss_bytes as f64 / mib)
}

/// Probes host available (or total) RAM in bytes via `kaze_edge_mem::os::probe_host_ram()`.
pub fn probe_host_available_ram_bytes() -> Option<u64> {
    kaze_edge_mem::os::probe_host_ram().map(|info| info.available_bytes)
}

/// Resolves a semantic calibration constant name strictly from [`Protocol`] or `CalibSpec.role`.
pub fn calib_name_for_role<'a>(
    manifest: &'a Manifest,
    protocol: Option<&'a Protocol>,
    role: CalibRole,
) -> Option<&'a str> {
    if let Some(name) = protocol.and_then(|p| p.calib_name(role)) {
        return Some(name);
    }
    manifest.calib.iter().find(|(_, spec)| spec.role == Some(role)).map(|(name, _)| name.as_str())
}

pub fn apply_calib_override(manifest: &Manifest, resolved: &mut BTreeMap<String, ConstValue>, key: &str, val: u64) {
    if let Some(spec) = manifest.calib.get(key) {
        let lo = spec.min.as_u64().unwrap_or(1);
        let hi = spec.max.as_u64().unwrap_or(u64::MAX);
        resolved.insert(key.to_string(), ConstValue::Uint(val.clamp(lo, hi)));
    } else {
        resolved.insert(key.to_string(), ConstValue::Uint(val));
    }
}

/// Applies all CLI calibration overrides (`--cpu-threads`, `--kv-resident`, `--kv-backing-pages`)
/// clamped identically to `Engine::init_with_options` BEFORE `Protocol::check_with_calib` and
/// `MemoryManager::allocate_with_options` so `MemoryManager` and `Engine` agree 100%.
pub fn resolve_calib_with_cli_overrides(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    cpu_threads_override: Option<usize>,
    kv_resident: Option<u64>,
    kv_backing_pages: Option<u64>,
) -> Result<(BTreeMap<String, ConstValue>, Option<usize>), String> {
    let mut resolved: BTreeMap<String, ConstValue> = if let Some(cfg) = machine {
        cfg.resolve_calib(&manifest.calib).map_err(|e| e.to_string())?
    } else {
        manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect()
    };

    let clamped_cpu_threads = cpu_threads_override.map(|threads| {
        let raw = (threads.max(1) as u64).min(128);
        if let Some(cname) = calib_name_for_role(manifest, None, CalibRole::CpuWorkers) {
            let spec = &manifest.calib[cname];
            let lo = spec.min.as_u64().unwrap_or(1);
            let hi = spec.max.as_u64().unwrap_or(128);
            let clamped = raw.clamp(lo, hi);
            resolved.insert(cname.to_string(), ConstValue::Uint(clamped));
            clamped as usize
        } else {
            raw as usize
        }
    });

    if let Some(kv_res) = kv_resident {
        if let Some(cname) = calib_name_for_role(manifest, None, CalibRole::KvResidentPages) {
            apply_calib_override(manifest, &mut resolved, cname, kv_res);
        }
    }
    if let Some(kv_back) = kv_backing_pages {
        if let Some(cname) = calib_name_for_role(manifest, None, CalibRole::KvBackingPages) {
            apply_calib_override(manifest, &mut resolved, cname, kv_back);
        }
    }

    Ok((resolved, clamped_cpu_threads))
}

/// Parses and verifies `manifest_path` + optional `machine_path`, producing `(Verified, Option<MachineConfig>)`.
pub fn load_verified_manifest(
    manifest_path: &Path,
    machine_path: Option<&Path>,
) -> Result<(Verified, Option<MachineConfig>), String> {
    let manifest = Manifest::from_file(manifest_path).map_err(|e| e.to_string())?;
    let machine = match machine_path {
        Some(path) => Some(MachineConfig::from_file(path).map_err(|e| e.to_string())?),
        None => None,
    };
    let verified = verify(&manifest, machine.as_ref()).map_err(|r| r.to_string())?;
    Ok((verified, machine))
}

/// Allocates five-tier arenas, loads weights (`.safetensors` + optional draft overlay +
/// optional selective/post-`derive` `--kew-cache`), pins host memory, and initializes [`Engine`].
pub fn build_engine(opts: &EngineLoadOpts<'_>) -> Result<(Engine, LoadTelemetry), String> {
    let manifest_sha256 = sha256_file(opts.manifest_path)
        .map_err(|e| format!("hash manifest `{}`: {e}", opts.manifest_path.display()))?;
    let (verified, machine) = load_verified_manifest(opts.manifest_path, opts.machine_path)?;
    build_engine_from_verified(verified, machine, Some(manifest_sha256), opts)
}

/// Initializes [`Engine`] from an already-verified manifest:
/// - Applies clamped CLI calibration overrides (`--cpu-threads`, `--kv-resident`,
///   `--kv-backing-pages`) BEFORE `Protocol::check_with_calib` and allocation,
/// - Builds [`KewFingerprintContext`] (`resolved_calib` + `safetensors_sources_digest`)
///   and peeks post-`derive` `.kew` BEFORE allocation to skip dead `BufferKind::Source`,
/// - Reports exact [`kaze_edge_mem::TierBytesBreakdown`] without re-summing `FileMmapReadOnly`
///   into `host_pinned_mib`, including `alloc_ms + init_ms` in `total_ms`.
pub fn build_engine_from_verified(
    verified: Verified,
    machine: Option<MachineConfig>,
    manifest_sha256: Option<String>,
    opts: &EngineLoadOpts<'_>,
) -> Result<(Engine, LoadTelemetry), String> {
    let t_total = Instant::now();
    let manifest = verified.manifest().clone();
    let declares_step_programs = manifest.programs.values().any(|p| p.step.is_some());

    // Resolve and clamp ALL calib overrides BEFORE `Protocol::check_with_calib` and
    // `MemoryManager::allocate_with_options` so MemoryManager and Engine agree 100%.
    let (resolved_calib, clamped_cpu_threads) = resolve_calib_with_cli_overrides(
        &manifest,
        machine.as_ref(),
        opts.cpu_threads_override,
        opts.kv_resident,
        opts.kv_backing_pages,
    )?;

    if let Err(e) = Protocol::check_with_calib(&verified, &resolved_calib) {
        if declares_step_programs {
            return Err(format!("serving Protocol check failed:\n{e}"));
        }
    }

    let ram_budget_bytes = match opts.ram_budget {
        Some(s) => parse_byte_size(s).map_err(|e| e.to_string())?,
        None => machine.as_ref().map(|m| m.host.ram_budget_mib * 1024 * 1024).unwrap_or(0),
    };
    let gpu_numa_node = opts.numa_node_override.or_else(|| machine.as_ref().map(|m| m.gpu.numa_node)).unwrap_or(-1);
    let mem_cfg = MemConfig { ram_budget_bytes, gpu_numa_node };

    // Build full `KewFingerprintContext` and peek post-`derive` `.kew` BEFORE allocation
    // so `BufferKind::Source` allocations are skipped upfront when loading a post-`derive` cache.
    let source_digest = safetensors_sources_digest(opts.weights_dir, opts.draft_weights_dir)?;
    let kew_ctx =
        KewFingerprintContext { resolved_calib: Some(&resolved_calib), source_digest: source_digest.as_deref() };
    let skip_source_buffers = if opts.weights_dir.is_some() || opts.kew_cache_dir.is_some() {
        peek_kew_derive_completed(&verified, opts.weights_dir, opts.kew_cache_dir, manifest_sha256.as_deref(), &kew_ctx)
            .map_err(|e| format!("peek .kew cache failed: {e}"))?
    } else {
        false
    };

    let cap_bytes = opts.expert_cache_mib.map(|mib| mib * 1024 * 1024);
    let mem_pin_mode = opts.pin_mode.to_mem_pin_mode();
    let alloc_opts = AllocateOptions { pin_mode: mem_pin_mode, skip_source_buffers, uma_unified_budget_bytes: None };

    let t_alloc = Instant::now();
    let mut mgr = MemoryManager::allocate_with_options(
        opts.gpu as i32,
        &verified,
        mem_cfg,
        &resolved_calib,
        cap_bytes,
        alloc_opts,
    )
    .map_err(|e| e.to_string())?;
    mgr.set_nvme_spill_dir(opts.nvme_dir.to_path_buf());
    let alloc_ms = t_alloc.elapsed().as_secs_f64() * 1e3;

    let load_opts = LoadOptions {
        pin_mode: mem_pin_mode,
        pre_evict_page_cache: opts.pre_evict_cache,
        num_threads: None,
        manifest_sha256,
    };
    let overlays: Vec<(&str, &Path)> = opts.draft_weights_dir.map(|d| vec![("draft::", d)]).unwrap_or_default();

    // Two-phase `Source -> derive -> release -> deferred host weights` staging: when loading
    // pre-derive weights under `PinAfterFill` with host `Source` buffers AND independent
    // `PinAfterFill` host weights, run `derive` and free `Source` BEFORE loading deferred host
    // weights so transient `Source` buffers never stack on top of resident host weights in VmHWM.
    let mut deferred_host_weights = if !skip_source_buffers
        && mem_pin_mode == PinMode::PinAfterFill
        && (opts.weights_dir.is_some() || opts.kew_cache_dir.is_some())
    {
        plan_staged_derive_deferred_weights(&manifest)
    } else {
        std::collections::BTreeSet::new()
    };
    // Prune any buffer that already overflowed to `nvme_direct` at allocation time so we do not
    // enter two-phase loading if no deferred host-RAM weight remains.
    deferred_host_weights
        .retain(|b| mgr.buffer(b).is_some_and(|a| a.tier == kaze_edge_manifest::ArenaTier::HostPinned));

    let ram_budget = Arc::clone(mgr.ram_budget());
    let eng_opts = EngineOptions {
        numa_node_override: opts.numa_node_override,
        cpu_threads_override: clamped_cpu_threads,
        kv_resident_pages_override: opts.kv_resident,
        kv_backing_pages_override: opts.kv_backing_pages,
        allow_non_protocol: false,
        cpu_scratch_bytes: None,
    };

    let (engine, wstats, overflowed_buffers, init_ms) = if !deferred_host_weights.is_empty() {
        let p1_filter = WeightLoadFilter::Exclude(&deferred_host_weights);
        let ws1 = match (opts.weights_dir, opts.kew_cache_dir) {
            (Some(wdir), kdir) => mgr
                .load_weights_hybrid_filtered(
                    &verified,
                    wdir,
                    &overlays,
                    kdir,
                    load_opts.clone(),
                    Some(&kew_ctx),
                    p1_filter,
                )
                .map_err(|e| format!("weight load (phase 1) failed: {e}"))?,
            (None, Some(kdir)) => mgr
                .load_weights_hybrid_filtered(
                    &verified,
                    kdir,
                    &overlays,
                    None,
                    load_opts.clone(),
                    Some(&kew_ctx),
                    p1_filter,
                )
                .map_err(|e| format!("kew cache weight load (phase 1) failed: {e}"))?,
            (None, None) => unreachable!("checked above"),
        };
        if ws1.derive_already_completed {
            // Post-derive `.kew` discovered at load time: finish remaining weights directly.
            let p2_opts = LoadOptions { pre_evict_page_cache: false, ..load_opts };
            let p2_filter = WeightLoadFilter::Only(&deferred_host_weights);
            let ws2 = match (opts.weights_dir, opts.kew_cache_dir) {
                (Some(wdir), kdir) => mgr
                    .load_weights_hybrid_filtered(&verified, wdir, &overlays, kdir, p2_opts, Some(&kew_ctx), p2_filter)
                    .map_err(|e| format!("weight load (phase 2) failed: {e}"))?,
                (None, Some(kdir)) => mgr
                    .load_weights_hybrid_filtered(&verified, kdir, &overlays, None, p2_opts, Some(&kew_ctx), p2_filter)
                    .map_err(|e| format!("kew cache weight load (phase 2) failed: {e}"))?,
                (None, None) => unreachable!("checked above"),
            };
            mgr.pin_all_host_pinned().map_err(|e| e.to_string())?;
            let overflowed: Vec<String> = mgr.buffers().keys().filter(|b| mgr.is_overflowed(b)).cloned().collect();
            let t_init = Instant::now();
            let engine =
                Engine::init_with_options(verified, machine, opts.gpu, opts.kernels_dir, Box::new(mgr), eng_opts)
                    .map_err(|e| e.to_string())?;
            let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
            let merged = merge_weight_load_stats(ws1, ws2);
            (engine, Some(merged), overflowed, init_ms)
        } else {
            mgr.pin_host_pinned_excluding(&deferred_host_weights).map_err(|e| e.to_string())?;
            let verified_for_p2 = verified.clone();
            let p2_opts = LoadOptions { pre_evict_page_cache: false, ..load_opts };
            let p2_weights_dir = opts.weights_dir;
            let p2_kew_dir = opts.kew_cache_dir;
            let t_init = Instant::now();
            let (engine, (ws2, overflowed, p2_wall_ms)) = Engine::init_with_post_derive_loader(
                verified,
                machine,
                opts.gpu,
                opts.kernels_dir,
                mgr,
                eng_opts,
                |mgr_mut| {
                    let t_p2 = Instant::now();
                    let p2_filter = WeightLoadFilter::Only(&deferred_host_weights);
                    let ws2 = match (p2_weights_dir, p2_kew_dir) {
                        (Some(wdir), kdir) => mgr_mut
                            .load_weights_hybrid_filtered(
                                &verified_for_p2,
                                wdir,
                                &overlays,
                                kdir,
                                p2_opts,
                                Some(&kew_ctx),
                                p2_filter,
                            )
                            .map_err(|e| {
                                kaze_edge_exec::ExecError::InvalidArg(format!("weight load (phase 2) failed: {e}"))
                            })?,
                        (None, Some(kdir)) => mgr_mut
                            .load_weights_hybrid_filtered(
                                &verified_for_p2,
                                kdir,
                                &overlays,
                                None,
                                p2_opts,
                                Some(&kew_ctx),
                                p2_filter,
                            )
                            .map_err(|e| {
                                kaze_edge_exec::ExecError::InvalidArg(format!(
                                    "kew cache weight load (phase 2) failed: {e}"
                                ))
                            })?,
                        (None, None) => unreachable!("checked above"),
                    };
                    mgr_mut.pin_all_host_pinned().map_err(|e| kaze_edge_exec::ExecError::InvalidArg(e.to_string()))?;
                    let overflowed: Vec<String> =
                        mgr_mut.buffers().keys().filter(|b| mgr_mut.is_overflowed(b)).cloned().collect();
                    let p2_wall_ms = t_p2.elapsed().as_secs_f64() * 1e3;
                    Ok((ws2, overflowed, p2_wall_ms))
                },
            )
            .map_err(|e| e.to_string())?;
            let init_ms = (t_init.elapsed().as_secs_f64() * 1e3 - p2_wall_ms).max(0.0);
            let merged = merge_weight_load_stats(ws1, ws2);
            (engine, Some(merged), overflowed, init_ms)
        }
    } else {
        let wstats: Option<WeightLoadStats> = match (opts.weights_dir, opts.kew_cache_dir) {
            (Some(wdir), kdir) => {
                let stats = mgr
                    .load_weights_hybrid_with_context(&verified, wdir, &overlays, kdir, load_opts, Some(&kew_ctx))
                    .map_err(|e| format!("weight load failed: {e}"))?;
                Some(stats)
            }
            (None, Some(kdir)) => {
                let stats = mgr
                    .load_weights_hybrid_with_context(&verified, kdir, &overlays, None, load_opts, Some(&kew_ctx))
                    .map_err(|e| format!("kew cache weight load failed: {e}"))?;
                Some(stats)
            }
            (None, None) => None,
        };
        mgr.pin_all_host_pinned().map_err(|e| e.to_string())?;

        let overflowed_buffers: Vec<String> = mgr.buffers().keys().filter(|b| mgr.is_overflowed(b)).cloned().collect();
        let t_init = Instant::now();
        let engine = Engine::init_with_options(verified, machine, opts.gpu, opts.kernels_dir, Box::new(mgr), eng_opts)
            .map_err(|e| e.to_string())?;
        let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
        (engine, wstats, overflowed_buffers, init_ms)
    };

    // Read authoritative per-tier physical memory breakdown directly from `tier_bytes_breakdown()`
    // (never re-summing `FileMmapReadOnly` into `host_pinned_mib`), and include `alloc_ms + init_ms`
    // in `total_ms`.
    let bd = engine.memory().tier_bytes_breakdown();
    let (rss_mib_now, hwm_mib_now) = read_proc_rss_hwm_mib();
    let wall_total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    let telemetry = if let Some(ref ws) = wstats {
        LoadTelemetry {
            format: ws.format.to_string(),
            pin_mode: opts.pin_mode.as_str().to_string(),
            buffers_loaded: ws.buffers_loaded,
            kew_buffers_loaded: ws.kew_buffers_loaded,
            derive_already_completed: ws.derive_already_completed,
            overflowed_buffers,
            read_ms: ws.read_ms as f64,
            pin_ms: ws.pin_ms as f64,
            h2d_ms: ws.h2d_ms as f64,
            alloc_ms: (alloc_ms * 10.0).round() / 10.0,
            init_ms: (init_ms * 10.0).round() / 10.0,
            total_ms: (wall_total_ms * 10.0).round() / 10.0,
            vram_static_mib: round1_mib(bd.vram_static),
            vram_vmm_mib: round1_mib(bd.vram_vmm),
            host_pinned_mib: round1_mib(bd.host_pinned),
            host_unpinned_anon_mib: round1_mib(bd.host_unpinned_anon),
            host_file_mmap_mib: round1_mib(bd.host_file_mmap),
            host_mapped_mib: round1_mib(bd.host_mapped),
            rss_mib: (rss_mib_now * 10.0).round() / 10.0,
            hwm_mib: round1_mib(ws.peak_rss_bytes).max((hwm_mib_now * 10.0).round() / 10.0),
            ram_budget: Some(ram_budget),
        }
    } else {
        LoadTelemetry {
            format: "none".to_string(),
            pin_mode: opts.pin_mode.as_str().to_string(),
            buffers_loaded: 0,
            kew_buffers_loaded: 0,
            derive_already_completed: false,
            overflowed_buffers,
            read_ms: 0.0,
            pin_ms: 0.0,
            h2d_ms: 0.0,
            alloc_ms: (alloc_ms * 10.0).round() / 10.0,
            init_ms: (init_ms * 10.0).round() / 10.0,
            total_ms: (wall_total_ms * 10.0).round() / 10.0,
            vram_static_mib: round1_mib(bd.vram_static),
            vram_vmm_mib: round1_mib(bd.vram_vmm),
            host_pinned_mib: round1_mib(bd.host_pinned),
            host_unpinned_anon_mib: round1_mib(bd.host_unpinned_anon),
            host_file_mmap_mib: round1_mib(bd.host_file_mmap),
            host_mapped_mib: round1_mib(bd.host_mapped),
            rss_mib: (rss_mib_now * 10.0).round() / 10.0,
            hwm_mib: (hwm_mib_now * 10.0).round() / 10.0,
            ram_budget: Some(ram_budget),
        }
    };

    Ok((engine, telemetry))
}

fn merge_weight_load_stats(p1: WeightLoadStats, p2: WeightLoadStats) -> WeightLoadStats {
    WeightLoadStats {
        format: if p1.format == p2.format { p1.format } else { "hybrid" },
        pin_mode: p1.pin_mode,
        buffers_loaded: p1.buffers_loaded + p2.buffers_loaded,
        read_ms: p1.read_ms.saturating_add(p2.read_ms),
        pin_ms: p1.pin_ms.saturating_add(p2.pin_ms),
        h2d_ms: p1.h2d_ms.saturating_add(p2.h2d_ms),
        total_ms: p1.total_ms.saturating_add(p2.total_ms),
        vram_static_bytes: p2.vram_static_bytes,
        vram_vmm_bytes: p2.vram_vmm_bytes,
        host_pinned_bytes: p2.host_pinned_bytes,
        host_mapped_bytes: p2.host_mapped_bytes,
        vram_bytes_loaded: p1.vram_bytes_loaded.saturating_add(p2.vram_bytes_loaded),
        host_pinned_bytes_loaded: p1.host_pinned_bytes_loaded.saturating_add(p2.host_pinned_bytes_loaded),
        nvme_overflow_buffers: p1.nvme_overflow_buffers + p2.nvme_overflow_buffers,
        kew_buffers_loaded: p1.kew_buffers_loaded + p2.kew_buffers_loaded,
        derive_already_completed: p1.derive_already_completed || p2.derive_already_completed,
        rss_bytes: p2.rss_bytes,
        peak_rss_bytes: p1.peak_rss_bytes.max(p2.peak_rss_bytes),
    }
}

/// Discovers HuggingFace [`EdgeTokenizer`] and optional Jinja2 [`ChatRenderer`] from `--tokenizer` / `--weights`.
pub fn load_tokenizer_and_chat(
    explicit_tokenizer: Option<&Path>,
    weights_dir: Option<&Path>,
) -> Result<(Option<Arc<EdgeTokenizer>>, Option<Arc<ChatRenderer>>), String> {
    let tok = if let Some(p) = explicit_tokenizer {
        let loaded = if p.is_dir() {
            EdgeTokenizer::discover(p).map_err(|e| e.to_string())?
        } else {
            let metadata_dir = p.parent().filter(|d| !d.as_os_str().is_empty());
            EdgeTokenizer::from_file_with_metadata_dir(p, metadata_dir).map_err(|e| e.to_string())?
        };
        Some(Arc::new(loaded))
    } else if let Some(wdir) = weights_dir {
        match EdgeTokenizer::discover(wdir) {
            Ok(t) => Some(Arc::new(t)),
            Err(_) => None,
        }
    } else {
        None
    };

    let mut chat_dirs: Vec<&Path> = Vec::new();
    if let Some(p) = explicit_tokenizer {
        let dir = if p.is_dir() { Some(p) } else { p.parent().filter(|d| !d.as_os_str().is_empty()) };
        if let Some(d) = dir {
            chat_dirs.push(d);
        }
    }
    if let Some(wdir) = weights_dir {
        if !chat_dirs.contains(&wdir) {
            chat_dirs.push(wdir);
        }
    }

    let mut renderer = None;
    for dir in chat_dirs {
        if let Some(r) = ChatRenderer::discover(dir).map_err(|e| e.to_string())? {
            renderer = Some(Arc::new(r));
            break;
        }
    }
    Ok((tok, renderer))
}

/// Encodes `--tokens` CSV or `--prompt` text (optionally rendered via `ChatRenderer` when `--chat`).
/// When `chat == true`, passes `add_special_tokens = false` so rendered chat templates do not double-emit BOS.
pub fn encode_prompt_tokens(
    tokenizer: Option<&EdgeTokenizer>,
    chat_renderer: Option<&ChatRenderer>,
    tokens_csv: Option<&str>,
    prompt: Option<&str>,
    chat: bool,
    system: Option<&str>,
    no_think: bool,
) -> Result<Vec<i64>, String> {
    if let Some(csv) = tokens_csv {
        let toks = parse_i64_csv(csv)?;
        if toks.is_empty() {
            return Err("`--tokens` produced an empty token sequence".to_string());
        }
        return Ok(toks);
    }
    if let Some(text) = prompt {
        let tok = tokenizer.ok_or_else(|| {
            "`--prompt` requires a HuggingFace `tokenizer.json` (pass `--tokenizer <PATH>` or `--weights <DIR>`)"
                .to_string()
        })?;
        let final_text = if chat {
            let mut messages = Vec::new();
            if let Some(sys) = system {
                if !sys.is_empty() {
                    messages.push(serde_json::json!({ "role": "system", "content": sys }));
                }
            }
            messages.push(serde_json::json!({ "role": "user", "content": text }));
            let opts = ChatRenderOptions {
                add_generation_prompt: true,
                enable_thinking: if no_think { Some(false) } else { None },
                tools: Vec::new(),
            };
            if let Some(renderer) = chat_renderer {
                renderer.render_messages(&messages, &opts).map_err(|e| format!("chat template render failed: {e}"))?
            } else {
                ChatRenderer::fallback_chatml()
                    .render_messages(&messages, &opts)
                    .map_err(|e| format!("fallback chat render failed: {e}"))?
            }
        } else {
            text.to_string()
        };
        let add_special_tokens = !chat;
        let ids = tok.encode(&final_text, add_special_tokens).map_err(|e| format!("tokenize prompt failed: {e}"))?;
        if ids.is_empty() {
            return Err("prompt tokenized to 0 tokens".to_string());
        }
        return Ok(ids.into_iter().map(i64::from).collect());
    }
    Ok(vec![1i64])
}

fn resolve_media_var_value(buckets: &[u64], graph_mode: GraphMode, max: u64, raw: u64, for_graph: bool) -> u64 {
    let should_snap =
        !buckets.is_empty() && (graph_mode == GraphMode::UpdateNode || (for_graph && graph_mode == GraphMode::Bucket));
    if should_snap {
        let clamped = raw.clamp(1, max.max(1));
        buckets.iter().copied().filter(|&b| b >= clamped).min().map_or(max.max(1), |b| b.min(max.max(1)))
    } else {
        raw.min(max)
    }
}

/// Populates runtime `vars` tailored to `prog_name` via canonical [`Protocol::build_vars_for_program`]
/// (falling back to [`kaze_edge_manifest::normalize_vars`] for non-protocol manifests), including
/// default values (`0` or snapped bucket) for any declared `VarRole::{NumMedia, MediaTokens}`.
pub fn build_step_vars_for_program(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
) -> BTreeMap<String, u64> {
    build_step_vars_for_program_with_media(
        manifest,
        protocol,
        prog_name,
        total_tokens,
        num_seqs,
        max_context,
        None,
        None,
    )
}

/// Populates runtime `vars` tailored to `prog_name`, including explicit `VarRole::NumMedia` and
/// `VarRole::MediaTokens` values for multimodal prefill and vision encoding programs.
#[allow(clippy::too_many_arguments)]
pub fn build_step_vars_for_program_with_media(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
    num_media: Option<u64>,
    media_tokens: Option<u64>,
) -> BTreeMap<String, u64> {
    let for_graph = prog_name.and_then(|p| manifest.programs.get(p)).is_none_or(|p| p.graph);
    if let Some(proto) = protocol {
        let mut vars = if let Some(pname) = prog_name {
            proto.build_vars_for_program(pname, total_tokens, num_seqs, max_context)
        } else {
            proto.build_vars_with_mode(total_tokens, num_seqs, max_context, true)
        };
        if let Some(ref nm) = proto.num_media {
            let val = resolve_media_var_value(&nm.buckets, nm.graph_mode, nm.max, num_media.unwrap_or(0), for_graph);
            vars.insert(nm.name.clone(), val);
        }
        if let Some(ref mt) = proto.media_tokens {
            let val = resolve_media_var_value(&mt.buckets, mt.graph_mode, mt.max, media_tokens.unwrap_or(0), for_graph);
            vars.insert(mt.name.clone(), val);
        }
        return vars;
    }
    let mut raw = BTreeMap::new();
    let mut media_overrides: Vec<(String, u64)> = Vec::new();
    for (vname, vspec) in &manifest.vars {
        match vspec.role {
            Some(VarRole::TotalTokens) => {
                raw.insert(vname.clone(), total_tokens);
            }
            Some(VarRole::NumSeqs) => {
                raw.insert(vname.clone(), num_seqs);
            }
            Some(VarRole::MaxContext) => {
                raw.insert(vname.clone(), max_context);
            }
            Some(VarRole::NumMedia) => {
                let val = resolve_media_var_value(
                    &vspec.buckets,
                    vspec.graph_mode,
                    vspec.max,
                    num_media.unwrap_or(0),
                    for_graph,
                );
                media_overrides.push((vname.clone(), val));
            }
            Some(VarRole::MediaTokens) => {
                let val = resolve_media_var_value(
                    &vspec.buckets,
                    vspec.graph_mode,
                    vspec.max,
                    media_tokens.unwrap_or(0),
                    for_graph,
                );
                media_overrides.push((vname.clone(), val));
            }
            None => {}
        }
    }
    let mut vars = normalize_vars(manifest, &raw, for_graph);
    for (k, v) in media_overrides {
        vars.insert(k, v);
    }
    vars
}

/// Populates runtime `vars` tailored to a multimodal `encode_vision` program (`NumMedia`,
/// `MediaTokens`, plus step variables if referenced).
pub fn build_vision_vars(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    num_media: u64,
    media_tokens: u64,
) -> BTreeMap<String, u64> {
    let eff_tokens = media_tokens.max(1);
    build_step_vars_for_program_with_media(
        manifest,
        protocol,
        prog_name,
        eff_tokens,
        1,
        eff_tokens,
        Some(num_media),
        Some(media_tokens),
    )
}

/// Populates graph-safe runtime `vars` via canonical [`kaze_edge_manifest::normalize_vars`].
/// Prefer [`build_step_vars_for_program`] when the target program name is known so eager (`graph: false`)
/// programs preserve exact `GraphMode::Bucket` values.
#[cfg(test)]
pub fn build_step_vars(
    manifest: &Manifest,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
) -> BTreeMap<String, u64> {
    build_step_vars_for_program(manifest, None, None, total_tokens, num_seqs, max_context)
}

/// Returns the maximum `total_tokens` per forward step from [`Protocol`] or `VarRole::TotalTokens`.
pub fn max_total_tokens(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<usize> {
    if let Some(tb) = protocol.and_then(|p| p.total_tokens.as_ref()) {
        return Some((tb.max as usize).max(1));
    }
    manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map(|v| (v.max as usize).max(1))
}

/// Returns the maximum sequence context length (`VarRole::MaxContext`) from [`Protocol`] or manifest.
pub fn max_context_limit(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<usize> {
    if let Some(mc) = protocol.and_then(|p| p.max_context.as_ref()) {
        return usize::try_from(mc.max).ok().filter(|&n| n > 0);
    }
    manifest
        .vars
        .values()
        .find(|v| v.role == Some(VarRole::MaxContext))
        .and_then(|v| usize::try_from(v.max).ok())
        .filter(|&n| n > 0)
}

/// Resolves the prefill program from [`Protocol`] (falling back to manifest `step` metadata).
pub fn find_prefill_program(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    if let Some(p) = protocol.and_then(|pr| pr.prefill.as_ref()) {
        return Some(p.name.clone());
    }
    manifest
        .programs
        .iter()
        .find(|(_, p)| p.step.is_some_and(|s| s.tokens_per_seq.is_var()) && !p.graph)
        .or_else(|| manifest.programs.iter().find(|(_, p)| p.step.is_some() && !p.graph))
        .map(|(k, _)| k.clone())
}

/// Resolves the 1-token-per-seq decode program from [`Protocol`].
pub fn find_decode_program(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    if let Some(p) = protocol.and_then(|pr| pr.decode.as_ref()) {
        return Some(p.name.clone());
    }
    manifest
        .programs
        .iter()
        .find(|(_, p)| p.graph && p.step.is_some_and(|s| matches!(s.tokens_per_seq, TokensPerSeq::Fixed(1))))
        .or_else(|| manifest.programs.iter().find(|(_, p)| p.step.is_some() && p.graph))
        .or_else(|| manifest.programs.iter().find(|(_, p)| p.step.is_some()))
        .map(|(k, _)| k.clone())
}

/// Resolves all speculative (`tokens_per_seq > 1`) decode programs sorted ascending by block width `K`.
pub fn find_spec_decode_programs(manifest: &Manifest, protocol: Option<&Protocol>) -> Vec<(usize, String)> {
    if let Some(pr) = protocol {
        if !pr.spec_decode.is_empty() {
            return pr
                .spec_decode
                .iter()
                .filter_map(|p| p.tokens_per_seq.fixed().filter(|&k| k > 1).map(|k| (k as usize, p.name.clone())))
                .collect();
        }
    }
    let mut out: Vec<(usize, String)> = manifest
        .programs
        .iter()
        .filter_map(|(k, p)| match p.step.map(|s| s.tokens_per_seq) {
            Some(TokensPerSeq::Fixed(w)) if w > 1 => Some((w as usize, k.clone())),
            _ => None,
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

/// Resolves the widest speculative (`tokens_per_seq > 1`) decode program from [`Protocol`].
pub fn find_spec_decode_program(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    find_spec_decode_programs(manifest, protocol).into_iter().last().map(|(_, name)| name)
}

/// Returns `true` when `prog_name` accepts variable-length token counts (`tokens_per_seq.is_var()`).
pub fn is_variable_token_program(manifest: &Manifest, protocol: Option<&Protocol>, prog_name: &str) -> bool {
    if let Some(pf) = protocol.and_then(|p| p.prefill.as_ref()) {
        if pf.name == prog_name {
            return pf.tokens_per_seq.is_var();
        }
    }
    manifest.programs.get(prog_name).and_then(|p| p.step).is_some_and(|s| s.tokens_per_seq.is_var())
}

/// Returns the fixed `tokens_per_seq` width of a program (default 1).
pub fn program_tokens_per_seq(manifest: &Manifest, prog_name: &str) -> usize {
    manifest
        .programs
        .get(prog_name)
        .and_then(|p| p.step)
        .map(|s| match s.tokens_per_seq {
            TokensPerSeq::Fixed(k) => (k as usize).max(1),
            TokensPerSeq::Var(_) => 1,
        })
        .unwrap_or(1)
}

/// Resolves the first-class logits output buffer strictly from [`Protocol`] / `Fill::Logits`.
pub fn find_logits_buffer(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    if let Some(l) = protocol.and_then(|pr| pr.fills.get(&Fill::Logits)) {
        return Some(l.name.clone());
    }
    find_fill_buffer(manifest, Fill::Logits)
}

/// Finds the first buffer carrying a specific [`Fill`] role.
pub fn find_fill_buffer(manifest: &Manifest, fill: Fill) -> Option<String> {
    manifest.buffers.iter().find(|(_, b)| b.fill == Some(fill)).map(|(k, _)| k.clone())
}

/// Returns `true` when `prog_name` unconditionally writes buffer `buf_name` (delegating to
/// `kaze_edge_manifest::program_writes_buffer_unconditional`).
pub fn program_writes_buffer(manifest: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    kaze_edge_manifest::program_writes_buffer_unconditional(manifest, prog_name, buf_name)
}

/// Returns `true` when `prog_name` unconditionally reads the buffer bound to `fill`.
fn program_reads_fill_unconditional(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: &str,
    fill: Fill,
) -> bool {
    let Some(bname) = protocol
        .and_then(|p| p.fills.get(&fill).map(|fb| fb.name.as_str()))
        .or_else(|| manifest.buffers.iter().find(|(_, b)| b.fill == Some(fill)).map(|(k, _)| k.as_str()))
    else {
        return false;
    };
    program_reads_buffer_unconditional(manifest, prog_name, bname)
}

/// Checks whether `prog_name` can execute `sampling` directly on device without silently dropping
/// active sampling parameters (`temperature`, `seed`, `top_k`, `top_p`, `min_p`, penalties,
/// `min_tokens`, `logprobs`).
///
/// - Returns `Ok(true)` if device sampling faithfully satisfies all requested parameters.
/// - Returns `Ok(false)` if CPU logits sampling is required AND `has_logits_fallback` is `true`.
/// - Returns `Err(reason)` fail-closed if device sampling cannot satisfy `sampling` and
///   `has_logits_fallback` is `false` (eliminating silent fail-open greedy downgrades!).
pub fn program_supports_device_sampling(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: &str,
    sampling: SamplingParams,
    has_logits_fallback: bool,
) -> Result<bool, String> {
    let mut missing: Vec<&'static str> = Vec::new();
    if sampling.requires_cpu_logits() {
        if sampling.has_penalties() {
            missing.push("penalties (presence/frequency/repetition)");
        }
        if sampling.min_tokens > 0 {
            missing.push("min_tokens");
        }
        if sampling.logprobs {
            missing.push("logprobs");
        }
    }

    if missing.is_empty() && sampling.is_greedy() {
        return Ok(true);
    }

    if !sampling.is_greedy() {
        if !program_reads_fill_unconditional(manifest, protocol, prog_name, Fill::Temperature) {
            missing.push("Fill::Temperature");
        }
        if !program_reads_fill_unconditional(manifest, protocol, prog_name, Fill::Seed) {
            missing.push("Fill::Seed");
        }
        if sampling.top_k > 1 && !program_reads_fill_unconditional(manifest, protocol, prog_name, Fill::TopK) {
            missing.push("Fill::TopK");
        }
        if sampling.top_p.is_finite()
            && sampling.top_p > 0.0
            && sampling.top_p < 1.0
            && !program_reads_fill_unconditional(manifest, protocol, prog_name, Fill::TopP)
        {
            missing.push("Fill::TopP");
        }
        if sampling.min_p.is_finite()
            && sampling.min_p > 0.0
            && !program_reads_fill_unconditional(manifest, protocol, prog_name, Fill::MinP)
        {
            missing.push("Fill::MinP");
        }
    }

    if missing.is_empty() {
        Ok(true)
    } else if has_logits_fallback {
        Ok(false)
    } else {
        Err(format!(
            "program `{prog_name}` cannot satisfy requested sampling parameters on device (missing {}) and has no `Fill::Logits` CPU fallback",
            missing.join(", ")
        ))
    }
}

/// Resolves the `Fill::OutputTokens` buffer if `prog_name` unconditionally writes it and
/// supports every active parameter in `sampling` on device; returns `Ok(None)` when CPU
/// `Fill::Logits` sampling should run instead, or fails closed with `Err(...)` when neither
/// device nor CPU logits can satisfy `sampling`.
pub fn find_device_output_tokens_buffer(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: &str,
    sampling: SamplingParams,
    has_logits_fallback: bool,
) -> Result<Option<String>, String> {
    let Some(out_buf) = protocol
        .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
        .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))
    else {
        return Ok(None);
    };
    if !program_writes_buffer(manifest, prog_name, &out_buf) {
        return Ok(None);
    }
    if program_supports_device_sampling(manifest, protocol, prog_name, sampling, has_logits_fallback)? {
        Ok(Some(out_buf))
    } else {
        Ok(None)
    }
}

/// Resolves the `Fill::OutputTokens` buffer for a multi-sequence (`samplings.len() >= 1`) batch
/// when `prog_name` unconditionally writes it, its row capacity fits `samplings.len()`, and device
/// sampling faithfully satisfies every sequence's parameters (honoring `Protocol::per_seq_sampling`
/// when sequences have distinct non-greedy parameters).
pub fn find_device_output_tokens_buffer_for_batch(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    mem: &dyn ExecMemory,
    prog_name: &str,
    samplings: &[SamplingParams],
    has_batch_logits_fallback: bool,
) -> Result<Option<String>, String> {
    if samplings.is_empty() {
        return Ok(None);
    }
    if samplings.len() == 1 {
        return find_device_output_tokens_buffer(
            manifest,
            protocol,
            prog_name,
            samplings[0],
            has_batch_logits_fallback,
        );
    }
    let Some(out_buf) = protocol
        .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
        .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))
    else {
        return Ok(None);
    };
    if !program_writes_buffer(manifest, prog_name, &out_buf) {
        return Ok(None);
    }
    let bspec = manifest.buffers.get(&out_buf);
    let stride = output_tokens_row_stride(manifest, protocol, &out_buf);
    let cap_elems =
        mem.buffer(&out_buf).zip(bspec).map(|(a, spec)| dtype_elems_for_bytes(spec.dtype, a.bytes)).unwrap_or(0);
    let required_elems = (samplings.len() - 1).saturating_mul(stride).saturating_add(1);
    if cap_elems < required_elems {
        return if has_batch_logits_fallback {
            Ok(None)
        } else {
            Err(format!(
                "program `{prog_name}` output_tokens buffer `{out_buf}` capacity ({cap_elems}) cannot hold {} batch sequences and has no batch logits fallback",
                samplings.len()
            ))
        };
    }

    let per_seq_sampling = protocol.is_some_and(|p| p.per_seq_sampling);
    let all_greedy = samplings.iter().all(|s| s.is_greedy());
    let first = samplings[0].sanitized();
    let all_identical = samplings.iter().all(|s| {
        let sc = s.sanitized();
        sc.is_greedy() == first.is_greedy()
            && sc.temperature.to_bits() == first.temperature.to_bits()
            && sc.top_k == first.top_k
            && sc.top_p.to_bits() == first.top_p.to_bits()
            && sc.min_p.to_bits() == first.min_p.to_bits()
            && sc.seed == first.seed
    });
    if !per_seq_sampling && !all_greedy && !all_identical {
        return if has_batch_logits_fallback {
            Ok(None)
        } else {
            Err(format!(
                "program `{prog_name}` lacks per-sequence device sampling fills (`per_seq_sampling == false`) for distinct stochastic batch parameters and has no batch logits fallback"
            ))
        };
    }

    for &sp in samplings {
        if !program_supports_device_sampling(manifest, protocol, prog_name, sp, has_batch_logits_fallback)? {
            return Ok(None);
        }
    }
    Ok(Some(out_buf))
}

fn output_tokens_row_stride(manifest: &Manifest, protocol: Option<&Protocol>, output_tokens_buf: &str) -> usize {
    let Some(bspec) = manifest.buffers.get(output_tokens_buf) else {
        return 1;
    };
    if bspec.shape.len() == 2 {
        protocol
            .and_then(|p| p.fills.get(&Fill::OutputTokens))
            .filter(|fb| fb.name == output_tokens_buf && fb.width > 0)
            .map(|fb| fb.width as usize)
            .unwrap_or_else(|| {
                let empty_vars = BTreeMap::new();
                let calib_defaults: BTreeMap<String, ConstValue> =
                    manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect();
                let env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: &calib_defaults };
                bspec.shape[1].eval(&env).unwrap_or(1).max(1) as usize
            })
    } else {
        1
    }
}

/// Reads `num_seqs` emitted token IDs from a `Fill::OutputTokens` buffer (supporting both 1D
/// `[num_seqs]` and 2D `[num_seqs, tokens_per_seq]` layouts for `B >= 1`).
pub fn read_device_output_tokens_batch(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    mem: &dyn ExecMemory,
    output_tokens_buf: &str,
    num_seqs: usize,
) -> Result<Vec<i64>, String> {
    if num_seqs == 0 {
        return Ok(Vec::new());
    }
    let stride = output_tokens_row_stride(manifest, protocol, output_tokens_buf);
    let all = read_int_buffer(manifest, mem, output_tokens_buf)?;
    let required = (num_seqs - 1).saturating_mul(stride).saturating_add(1);
    if all.len() < required {
        return Err(format!(
            "output_tokens buffer `{output_tokens_buf}` has {} elements < required {required} for num_seqs={num_seqs} stride={stride}",
            all.len()
        ));
    }
    let mut out = Vec::with_capacity(num_seqs);
    for s in 0..num_seqs {
        out.push(all[s * stride]);
    }
    Ok(out)
}

/// Resolves an auxiliary draft program strictly from [`Protocol::draft_program`] or `ProgramRole::Draft`.
pub fn find_auxiliary_draft_program(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    if let Some(name) = protocol.and_then(|pr| pr.draft_program.as_ref()) {
        return Some(name.clone());
    }
    manifest.programs.iter().find(|(_, p)| p.role == Some(ProgramRole::Draft)).map(|(name, _)| name.clone())
}

/// Resolves the cache slot-owner tracking buffer strictly from `Fill::CacheSlotOwner`.
pub fn find_slot_owner_buffer(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    if let Some(fb) = protocol.and_then(|pr| pr.fills.get(&Fill::CacheSlotOwner)) {
        return Some(fb.name.clone());
    }
    find_fill_buffer(manifest, Fill::CacheSlotOwner)
}

/// Reads `page_tokens` for the primary KV `StateSpec::PagedTokens` state from [`Protocol`].
pub fn kv_page_tokens(manifest: &Manifest, protocol: Option<&Protocol>) -> u64 {
    if let Some(pt) = protocol.and_then(|p| p.kv_state_info()).and_then(|s| s.page_tokens) {
        return pt.max(1);
    }
    manifest
        .states
        .values()
        .find_map(|s| match s {
            StateSpec::PagedTokens { page_tokens, .. } => Some((*page_tokens).max(1)),
            _ => None,
        })
        .unwrap_or(1)
}

/// Evaluates the vocabulary size from `Fill::Logits` shape in [`Protocol`] / manifest.
pub fn manifest_vocab_size(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
) -> Option<usize> {
    if let Some(fb) = protocol.and_then(|p| p.fills.get(&Fill::Logits)) {
        if fb.width > 0 {
            return usize::try_from(fb.width).ok();
        }
    }
    let lbuf = find_logits_buffer(manifest, protocol)?;
    let spec = manifest.buffers.get(&lbuf)?;
    let empty_vars = BTreeMap::new();
    let env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: resolved_calib };
    let last_dim = spec.shape.last()?.eval(&env).ok()?;
    usize::try_from(last_dim).ok().filter(|&v| v > 0)
}

pub fn read_int_buffer(manifest: &Manifest, mem: &dyn ExecMemory, buf_name: &str) -> Result<Vec<i64>, String> {
    let bspec = manifest.buffers.get(buf_name).ok_or_else(|| format!("unknown buffer `{buf_name}`"))?;
    let addr = mem.buffer(buf_name).ok_or_else(|| format!("missing buffer `{buf_name}`"))?;
    let mut raw = vec![0u8; addr.bytes as usize];
    mem.copy_d2h(buf_name, &mut raw).map_err(|e| e.to_string())?;
    match bspec.dtype {
        DType::I8 => Ok(raw.iter().map(|&b| i64::from(b as i8)).collect()),
        DType::U8 => Ok(raw.iter().map(|&b| i64::from(b)).collect()),
        DType::I32 => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
        DType::U32 => Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
        DType::I64 => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
        DType::U64 => Ok(raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
        other => Err(format!("cannot decode integer buffer `{buf_name}` of dtype `{other}`")),
    }
}

/// Runs `prog_name` on `engine`, attaching a single shared `--after` / `--dump-after-call`
/// tensor dump hook whenever `after_hooks` and `out_dir` are both present.
#[allow(clippy::too_many_arguments)]
pub fn run_program_with_after_hooks(
    engine: &mut Engine,
    manifest: &Manifest,
    prog_name: &str,
    vars: &BTreeMap<String, u64>,
    after_hooks: &[(String, String)],
    out_dir: Option<&Path>,
    prefix: &str,
    step: Option<usize>,
    dump_index: Option<&mut DumpIndex>,
    err_context: &str,
) -> Result<(), String> {
    let Some(dir) = out_dir.filter(|_| !after_hooks.is_empty()) else {
        return engine.run_program(prog_name, vars).map_err(|e| format!("{err_context}: {e}"));
    };
    let resolved_calib = engine.resolved_calib.clone();
    let mut entries = Vec::new();
    let mut hook = make_after_dump_hook(manifest, &resolved_calib, after_hooks, dir, prefix, vars, step, &mut entries);
    engine.run_program_with_hook(prog_name, vars, Some(&mut hook)).map_err(|e| format!("{err_context}: {e}"))?;
    drop(hook);
    if let Some(idx) = dump_index {
        idx.tensors.extend(entries);
    }
    Ok(())
}

/// Constructs a single reusable post-call tensor dump hook closure matching `after_hooks`.
#[allow(clippy::too_many_arguments)]
pub fn make_after_dump_hook<'a>(
    manifest: &'a Manifest,
    resolved_calib: &'a BTreeMap<String, ConstValue>,
    after_hooks: &'a [(String, String)],
    out_dir: &'a Path,
    prefix: &'a str,
    vars: &'a BTreeMap<String, u64>,
    step: Option<usize>,
    entries: &'a mut Vec<TensorDumpEntry>,
) -> impl FnMut(usize, &str, &mut dyn ExecMemory) -> Result<(), kaze_edge_exec::ExecError> + 'a {
    move |cidx: usize, label: &str, mem: &mut dyn ExecMemory| {
        for (target_lbl, bname) in after_hooks {
            if target_lbl == label {
                if let Some(entry) = dump_named_buffer_raw(
                    manifest,
                    resolved_calib,
                    mem,
                    out_dir,
                    bname,
                    &format!("{prefix}_c{cidx}_{label}_{bname}"),
                    vars,
                    step,
                    false,
                )
                .map_err(kaze_edge_exec::ExecError::Io)?
                {
                    entries.push(entry);
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Zero-Alloc Pre-Projected Step Fill Plan & Borrowed History Tail
// ---------------------------------------------------------------------------

/// Borrowed zero-copy view of a token history suffix `[base_pos .. base_pos + prefix.len() + extra.len())`,
/// eliminating per-step `Vec<i64>::clone()+push` allocations for `Fill::NgramIds`.
#[derive(Debug, Clone, Copy)]
pub struct HistoryTail<'a> {
    pub base_pos: usize,
    pub prefix: &'a [i64],
    pub extra: &'a [i64],
}

impl<'a> HistoryTail<'a> {
    /// Views an entire history slice starting at position 0.
    pub fn from_full(history: &'a [i64]) -> Self {
        Self { base_pos: 0, prefix: history, extra: &[] }
    }

    /// Views the last `keep_prefix` elements of `prefix` followed logically by `extra`
    /// (e.g. `&[emit_tok]` during decode or the current prefill chunk slice) without cloning.
    pub fn tail_with_extra(prefix: &'a [i64], extra: &'a [i64], keep_prefix: usize) -> Self {
        let start = prefix.len().saturating_sub(keep_prefix);
        Self { base_pos: start, prefix: &prefix[start..], extra }
    }

    /// Returns the token at absolute position `abs_pos` (`0` if out of range / negative).
    #[inline]
    pub fn token_at(&self, abs_pos: isize) -> i64 {
        if abs_pos < 0 {
            return 0;
        }
        let p = abs_pos as usize;
        if p < self.base_pos {
            return 0;
        }
        let rel = p - self.base_pos;
        if rel < self.prefix.len() {
            self.prefix[rel]
        } else {
            let erel = rel - self.prefix.len();
            self.extra.get(erel).copied().unwrap_or(0)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionLayout {
    /// 1D `[total_tokens]`.
    Flat,
    /// 2D `[W, total_tokens]` (axis-major: `[t_0..t_{N-1}, h_0..h_{N-1}, w_0..w_{N-1}]`).
    AxisMajor { axes: usize },
    /// 2D `[total_tokens, W]` (token-major: `[t_0, h_0, w_0, t_1, h_1, w_1, ...]`).
    TokenMajor { axes: usize },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum TargetFillCache {
    #[default]
    Empty,
    ValidOnes(usize),
    MediaMaskZeros(usize),
    I32Vec(Vec<i32>),
    U32Vec(Vec<u32>),
    UsizeVec(Vec<usize>),
    U64Vec(Vec<u64>),
    PageTable {
        stride: usize,
        rows: Vec<Vec<u32>>,
        row0_high_water: usize,
        max_page_id: Option<u32>,
    },
}

#[derive(Debug, Clone)]
struct FillTarget {
    name: String,
    fill: Fill,
    dtype: DType,
    cap_bytes: u64,
    cap_elems: usize,
    width: usize,
    pos_layout: PositionLayout,
    reset_before_exec: bool,
    cache: TargetFillCache,
}

/// Borrowed per-sequence and per-token inputs for ragged multi-slot (`B >= 1`), 3D mRoPE,
/// and multimodal `StepFillPlan` staging.
#[derive(Debug, Clone, Copy)]
pub struct RaggedBatchFills<'a> {
    /// Flat query token IDs across all sequences (`total_tokens`).
    pub tokens: &'a [i64],
    /// Flat 1D position indices (`total_tokens`). Used when `positions_3d` is `None`.
    pub positions: &'a [i32],
    /// Optional 3D mRoPE `[t, h, w]` coordinates (`total_tokens`), staged independently per axis
    /// for 2D `[3, T]` or `[T, 3]` `Fill::Position` buffers.
    pub positions_3d: Option<&'a [[i32; 3]]>,
    /// Per-sequence 1-based physical slot IDs (`num_seqs`, e.g. `[1, 2, 3, 4]`).
    pub slots: &'a [i32],
    /// Per-sequence total context lengths including the current step (`num_seqs`).
    pub seq_lens: &'a [i32],
    /// Cumulative token offsets per sequence (`num_seqs + 1`, e.g. `[0, 1, 2, 3, 4]`).
    pub cu_seqlens: &'a [i32],
    /// Optional per-row validity mask (`total_tokens`; empty defaults to all `1`s).
    pub valid_mask: &'a [u8],
    /// Per-sequence physical KV page tables (`num_seqs` slices of physical page IDs).
    pub page_tables: &'a [&'a [u32]],
    /// Optional per-sequence recurrent state line indices (`num_seqs`; empty falls back to `slots`).
    pub line_tables: &'a [i32],
    /// Optional per-token sequence index map (`total_tokens`; empty inferred from `cu_seqlens`).
    pub token_to_seq: &'a [i32],
    /// Per-sequence borrowed token history tails (`num_seqs`) for `Fill::NgramIds`.
    pub histories: &'a [HistoryTail<'a>],
    /// Per-sequence sampling parameters (`num_seqs`, or 1 broadcast to all sequences).
    pub samplings: &'a [SamplingParams],
    /// Optional raw multimodal pixel payload bytes for `Fill::MediaPixels`.
    pub media_pixels: Option<&'a [u8]>,
    /// Optional flattened multimodal grid descriptors (e.g. `[t, h, w]` per item) for `Fill::MediaGrid`.
    pub media_grid: Option<&'a [i32]>,
    /// Optional per-token multimodal placeholder mask (`total_tokens`, `0` = text, non-zero = media) for `Fill::MediaMask`.
    pub media_mask: Option<&'a [u8]>,
}

fn infer_position_layout(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    shape: &[Dim],
    shape_env: &EvalEnv<'_>,
) -> PositionLayout {
    if shape.len() != 2 {
        return PositionLayout::Flat;
    }
    let is_total_tokens_dim = |d: &Dim| -> bool {
        if let Dim::Ident(id) = d {
            if protocol.and_then(|p| p.total_tokens.as_ref()).is_some_and(|tt| tt.name == *id) {
                return true;
            }
            if manifest.vars.get(id).is_some_and(|v| v.role == Some(VarRole::TotalTokens)) {
                return true;
            }
        }
        false
    };
    if is_total_tokens_dim(&shape[0]) && !is_total_tokens_dim(&shape[1]) {
        let axes = shape[1].eval(shape_env).unwrap_or(1).max(1) as usize;
        PositionLayout::TokenMajor { axes }
    } else {
        let axes = shape[0].eval(shape_env).unwrap_or(1).max(1) as usize;
        PositionLayout::AxisMajor { axes }
    }
}

/// Pre-projected reusable staging plan over `Protocol::fills` (zero per-step `manifest.buffers`
/// `BTreeMap` rebuild, dirty-tracked scalar fills, ragged multi-slot `B > 1` + 3D mRoPE +
/// multimodal `Media*` staging, and zero-alloc `Engine::stage_fill_async` on `lanes[0].stream`).
#[derive(Debug, Clone)]
pub struct StepFillPlan {
    targets: Vec<FillTarget>,
    ngram_width: usize,
    last_max_page_id: Option<u32>,
    scratch: Vec<u8>,
}

impl StepFillPlan {
    /// Pre-projects all runtime input `Fill` buffers once from `Protocol::fills` (or `manifest.buffers`
    /// for non-protocol manifests) and resolves buffer capacities via `buf_bytes`.
    pub fn from_sizes<G>(manifest: &Manifest, protocol: Option<&Protocol>, buf_bytes: G) -> Self
    where
        G: Fn(&str) -> Option<u64>,
    {
        let empty_vars = BTreeMap::new();
        let calib_defaults: BTreeMap<String, ConstValue> =
            manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect();
        let shape_env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: &calib_defaults };
        let mut targets = Vec::new();
        let mut ngram_width = protocol.and_then(|p| p.ngram_width).unwrap_or(1).max(1);
        let mut seen_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

        let is_staged_input = |fill: Fill| -> bool {
            matches!(
                fill,
                Fill::InputTokens
                    | Fill::Position
                    | Fill::Valid
                    | Fill::Slot
                    | Fill::SeqLen
                    | Fill::CuSeqlens
                    | Fill::NgramIds
                    | Fill::Temperature
                    | Fill::TopK
                    | Fill::TopP
                    | Fill::MinP
                    | Fill::Seed
                    | Fill::PageTable
                    | Fill::LineTable
                    | Fill::TokenToSeq
                    | Fill::MediaPixels
                    | Fill::MediaGrid
                    | Fill::MediaMask
            )
        };

        if let Some(proto) = protocol {
            for (&fill, fb) in &proto.fills {
                if !is_staged_input(fill) {
                    continue;
                }
                let cap_bytes = buf_bytes(&fb.name).unwrap_or(0);
                let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(fb.dtype, cap_bytes).max(1) } else { 1 };
                let pos_layout = if fill == Fill::Position {
                    infer_position_layout(manifest, Some(proto), &fb.shape, &shape_env)
                } else {
                    PositionLayout::Flat
                };
                let width = match fill {
                    Fill::Position => match pos_layout {
                        PositionLayout::Flat => 1,
                        PositionLayout::AxisMajor { axes } | PositionLayout::TokenMajor { axes } => axes,
                    },
                    Fill::NgramIds => {
                        let w = proto.ngram_width.unwrap_or(fb.width as usize).max(1);
                        ngram_width = ngram_width.max(w);
                        w
                    }
                    Fill::PageTable | Fill::MediaGrid => (fb.width as usize).max(1),
                    _ => 1,
                };
                seen_names.insert(fb.name.clone());
                let reset_before_exec = manifest.buffers.get(&fb.name).is_some_and(|b| b.reset_before_exec.is_some());
                targets.push(FillTarget {
                    name: fb.name.clone(),
                    fill,
                    dtype: fb.dtype,
                    cap_bytes,
                    cap_elems,
                    width,
                    pos_layout,
                    reset_before_exec,
                    cache: TargetFillCache::Empty,
                });
            }
            // Also target `domain.index_into` page/line tables that omit an explicit `fill` role.
            for tbl in &proto.page_tables {
                if seen_names.insert(tbl.name.clone()) {
                    let cap_bytes = buf_bytes(&tbl.name).unwrap_or(0);
                    let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(tbl.dtype, cap_bytes).max(1) } else { 1 };
                    let width = if tbl.shape.len() >= 2 {
                        tbl.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize
                    } else {
                        1
                    };
                    let reset_before_exec =
                        manifest.buffers.get(&tbl.name).is_some_and(|b| b.reset_before_exec.is_some());
                    targets.push(FillTarget {
                        name: tbl.name.clone(),
                        fill: Fill::PageTable,
                        dtype: tbl.dtype,
                        cap_bytes,
                        cap_elems,
                        width,
                        pos_layout: PositionLayout::Flat,
                        reset_before_exec,
                        cache: TargetFillCache::Empty,
                    });
                }
            }
            for tbl in &proto.line_tables {
                if seen_names.insert(tbl.name.clone()) {
                    let cap_bytes = buf_bytes(&tbl.name).unwrap_or(0);
                    let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(tbl.dtype, cap_bytes).max(1) } else { 1 };
                    let reset_before_exec =
                        manifest.buffers.get(&tbl.name).is_some_and(|b| b.reset_before_exec.is_some());
                    targets.push(FillTarget {
                        name: tbl.name.clone(),
                        fill: Fill::LineTable,
                        dtype: tbl.dtype,
                        cap_bytes,
                        cap_elems,
                        width: 1,
                        pos_layout: PositionLayout::Flat,
                        reset_before_exec,
                        cache: TargetFillCache::Empty,
                    });
                }
            }
        } else {
            for (bname, bspec) in &manifest.buffers {
                let Some(fill) = bspec.fill else {
                    continue;
                };
                if !is_staged_input(fill) {
                    continue;
                }
                let cap_bytes = buf_bytes(bname).unwrap_or(0);
                let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(bspec.dtype, cap_bytes).max(1) } else { 1 };
                let pos_layout = if fill == Fill::Position {
                    infer_position_layout(manifest, None, &bspec.shape, &shape_env)
                } else {
                    PositionLayout::Flat
                };
                let width = match fill {
                    Fill::Position => match pos_layout {
                        PositionLayout::Flat => 1,
                        PositionLayout::AxisMajor { axes } | PositionLayout::TokenMajor { axes } => axes,
                    },
                    Fill::NgramIds => {
                        let w = bspec.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize;
                        ngram_width = ngram_width.max(w);
                        w
                    }
                    Fill::PageTable | Fill::MediaGrid if bspec.shape.len() >= 2 => {
                        bspec.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize
                    }
                    _ => 1,
                };
                targets.push(FillTarget {
                    name: bname.clone(),
                    fill,
                    dtype: bspec.dtype,
                    cap_bytes,
                    cap_elems,
                    width,
                    pos_layout,
                    reset_before_exec: bspec.reset_before_exec.is_some(),
                    cache: TargetFillCache::Empty,
                });
            }
        }

        Self { targets, ngram_width, last_max_page_id: None, scratch: Vec::with_capacity(256) }
    }

    /// Pre-projects all runtime input `Fill` buffers once from a live [`ExecMemory`].
    pub fn new(manifest: &Manifest, protocol: Option<&Protocol>, mem: &dyn ExecMemory) -> Self {
        Self::from_sizes(manifest, protocol, |bname| mem.buffer(bname).map(|a| a.bytes))
    }

    /// Returns the required `NgramIds` history window width (`>= 1`).
    #[inline]
    pub fn ngram_width(&self) -> usize {
        self.ngram_width
    }

    /// Returns `true` if this fill plan contains a target buffer for `fill`.
    #[inline]
    pub fn has_fill(&self, fill: Fill) -> bool {
        self.targets.iter().any(|t| t.fill == fill)
    }

    /// Returns the number of positional axes declared by `Fill::Position` (`1` for 1D RoPE,
    /// `3` for 3D mRoPE `[3, T]` or `[T, 3]`).
    #[inline]
    pub fn position_axes(&self) -> usize {
        self.targets.iter().find(|t| t.fill == Fill::Position).map_or(1, |t| t.width.max(1))
    }

    /// Returns the projected byte capacity for the target buffer matching `fill`, if any.
    #[inline]
    pub fn fill_capacity_bytes(&self, fill: Fill) -> Option<u64> {
        self.targets.iter().find(|t| t.fill == fill).map(|t| t.cap_bytes)
    }

    /// Returns the projected element width / inner stride for the target buffer matching `fill`.
    #[inline]
    pub fn fill_width(&self, fill: Fill) -> Option<usize> {
        self.targets.iter().find(|t| t.fill == fill).map(|t| t.width)
    }

    /// Clears dirty-tracked cached fills (MUST be called after `Engine::reset_sequence_state`,
    /// which zeroes `Input` buffers on device/host).
    #[inline]
    pub fn invalidate_cache(&mut self) {
        self.last_max_page_id = None;
        for t in &mut self.targets {
            t.cache = TargetFillCache::Empty;
        }
    }

    /// Stages all dynamic and dirty scalar fills asynchronously onto `engine`'s `lanes[0].stream`
    /// via [`Engine::stage_fill_async`] (zero legacy-stream sync barriers and zero steady-state
    /// heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_async(
        &mut self,
        engine: &mut Engine,
        tokens: &[i64],
        positions: &[i32],
        seq_len: i32,
        seqs: usize,
        rows_per_seq: usize,
        history: HistoryTail<'_>,
        sampling: SamplingParams,
    ) -> Result<(), String> {
        let max_pos_ctx = positions.iter().copied().max().map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
        let max_ctx_tokens = (seq_len.max(0) as u64).max(max_pos_ctx).saturating_mul(seqs.max(1) as u64);
        ensure_paged_backings_pinned_if_overflow(engine, Some(max_ctx_tokens), None)?;
        self.stage_with_writer(
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            tokens,
            positions,
            seq_len,
            seqs,
            rows_per_seq,
            history,
            sampling,
        )
    }

    /// Stages a ragged multi-slot (`B >= 1`), 3D mRoPE, and/or multimodal batch asynchronously
    /// onto `engine`'s `lanes[0].stream` via [`Engine::stage_fill_async`].
    pub fn stage_ragged_batch_async(
        &mut self,
        engine: &mut Engine,
        fills: &RaggedBatchFills<'_>,
    ) -> Result<(), String> {
        self.stage_ragged_batch_with_writer(
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            fills,
        )?;
        let (ctx_opt, pid_opt) = if let Some(max_pid) = self.last_max_page_id.filter(|_| !fills.page_tables.is_empty())
        {
            (None, Some(max_pid))
        } else {
            let max_sl = fills.seq_lens.iter().copied().max().unwrap_or(0).max(0) as u64;
            let max_pos_1d =
                fills.positions.iter().copied().max().map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
            let max_pos_3d = fills
                .positions_3d
                .and_then(|p3| p3.iter().map(|p| p[0]).max())
                .map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
            let seqs = fills.seq_lens.len().max(fills.slots.len()).max(1) as u64;
            (Some(max_sl.max(max_pos_1d).max(max_pos_3d).saturating_mul(seqs)), None)
        };
        ensure_paged_backings_pinned_if_overflow(engine, ctx_opt, pid_opt)
    }

    /// Stages ONLY multimodal vision encoder inputs (`Fill::MediaPixels`, `Fill::MediaGrid`)
    /// asynchronously onto `engine`'s `lanes[0].stream`.
    pub fn stage_vision_async(
        &mut self,
        engine: &mut Engine,
        media_pixels: Option<&[u8]>,
        media_grid: Option<&[i32]>,
    ) -> Result<(), String> {
        self.stage_vision_with_writer(
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            media_pixels,
            media_grid,
        )
    }

    /// Generic vision encoder input staging driver over an arbitrary writer.
    pub fn stage_vision_with_writer<F>(
        &mut self,
        mut write_buf: F,
        media_pixels: Option<&[u8]>,
        media_grid: Option<&[i32]>,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        for t in &self.targets {
            match t.fill {
                Fill::MediaPixels => {
                    if let Some(raw) = media_pixels {
                        if t.cap_bytes > 0 && (raw.len() as u64) > t.cap_bytes {
                            return Err(format!(
                                "media_pixels payload ({} B) exceeds buffer `{}` capacity ({} B)",
                                raw.len(),
                                t.name,
                                t.cap_bytes
                            ));
                        }
                        if !raw.is_empty() {
                            write_buf(&t.name, raw)?;
                        }
                    }
                }
                Fill::MediaGrid => {
                    if let Some(grid) = media_grid {
                        if grid.len() > t.cap_elems {
                            return Err(format!(
                                "media_grid length ({}) exceeds buffer `{}` capacity ({} elems)",
                                grid.len(),
                                t.name,
                                t.cap_elems
                            ));
                        }
                        if !grid.is_empty() {
                            self.scratch.clear();
                            reserve_dtype_bytes(t.dtype, grid.len(), &mut self.scratch);
                            for &g in grid {
                                push_int_le(t.dtype, i64::from(g), &mut self.scratch)?;
                            }
                            write_buf(&t.name, &self.scratch)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Generic ragged multi-slot / 3D mRoPE / multimodal staging driver over an arbitrary writer.
    pub fn stage_ragged_batch_with_writer<F>(
        &mut self,
        mut write_buf: F,
        fills: &RaggedBatchFills<'_>,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        let n = fills.tokens.len();
        let seqs = fills
            .seq_lens
            .len()
            .max(fills.slots.len())
            .max(fills.page_tables.len())
            .max(fills.line_tables.len())
            .max(fills.cu_seqlens.len().saturating_sub(1))
            .max(1);

        let seq_of_row = |row_idx: usize| -> usize {
            if let Some(&s) = fills.token_to_seq.get(row_idx) {
                return (s.max(0) as usize).min(seqs - 1);
            }
            if fills.cu_seqlens.len() > seqs {
                let r = row_idx as i32;
                for s in 0..seqs {
                    if r >= fills.cu_seqlens[s] && r < fills.cu_seqlens[s + 1] {
                        return s;
                    }
                }
                return seqs - 1;
            }
            let rps = (n / seqs).max(1);
            (row_idx / rps).min(seqs - 1)
        };

        let StepFillPlan { targets, last_max_page_id, scratch, .. } = self;
        for t in targets.iter_mut() {
            match t.fill {
                Fill::InputTokens => {
                    if !fills.tokens.is_empty() {
                        encode_ints_into(t.dtype, fills.tokens, scratch)?;
                        write_buf(&t.name, scratch)?;
                    }
                }
                Fill::Position => {
                    if let Some(pos3d) = fills.positions_3d {
                        if !pos3d.is_empty() {
                            scratch.clear();
                            match t.pos_layout {
                                PositionLayout::Flat => {
                                    reserve_dtype_bytes(t.dtype, pos3d.len(), scratch);
                                    for p in pos3d {
                                        push_int_le(t.dtype, i64::from(p[0]), scratch)?;
                                    }
                                }
                                PositionLayout::AxisMajor { axes } => {
                                    reserve_dtype_bytes(t.dtype, pos3d.len().saturating_mul(axes), scratch);
                                    for axis in 0..axes {
                                        for p in pos3d {
                                            let v = if axis < 3 { p[axis] } else { p[0] };
                                            push_int_le(t.dtype, i64::from(v), scratch)?;
                                        }
                                    }
                                }
                                PositionLayout::TokenMajor { axes } => {
                                    reserve_dtype_bytes(t.dtype, pos3d.len().saturating_mul(axes), scratch);
                                    for p in pos3d {
                                        for axis in 0..axes {
                                            let v = if axis < 3 { p[axis] } else { p[0] };
                                            push_int_le(t.dtype, i64::from(v), scratch)?;
                                        }
                                    }
                                }
                            }
                            write_buf(&t.name, scratch)?;
                        }
                    } else if !fills.positions.is_empty() {
                        scratch.clear();
                        match t.pos_layout {
                            PositionLayout::Flat => {
                                reserve_dtype_bytes(t.dtype, fills.positions.len(), scratch);
                                for &p in fills.positions {
                                    push_int_le(t.dtype, i64::from(p), scratch)?;
                                }
                            }
                            PositionLayout::AxisMajor { axes } => {
                                reserve_dtype_bytes(t.dtype, fills.positions.len().saturating_mul(axes), scratch);
                                for _ in 0..axes {
                                    for &p in fills.positions {
                                        push_int_le(t.dtype, i64::from(p), scratch)?;
                                    }
                                }
                            }
                            PositionLayout::TokenMajor { axes } => {
                                reserve_dtype_bytes(t.dtype, fills.positions.len().saturating_mul(axes), scratch);
                                for &p in fills.positions {
                                    for _ in 0..axes {
                                        push_int_le(t.dtype, i64::from(p), scratch)?;
                                    }
                                }
                            }
                        }
                        write_buf(&t.name, scratch)?;
                    }
                }
                Fill::Valid => {
                    if !fills.valid_mask.is_empty() {
                        let cnt = fills.valid_mask.len().min(t.cap_elems);
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for &v in &fills.valid_mask[..cnt] {
                            push_int_le(t.dtype, i64::from(v), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        t.cache = TargetFillCache::Empty;
                    } else if n > 0 {
                        let cnt = n.min(t.cap_elems);
                        if t.reset_before_exec || t.cache != TargetFillCache::ValidOnes(cnt) {
                            encode_int_repeat_into(t.dtype, 1, cnt, scratch)?;
                            write_buf(&t.name, scratch)?;
                            if !t.reset_before_exec {
                                t.cache = TargetFillCache::ValidOnes(cnt);
                            }
                        }
                    }
                }
                Fill::Slot => {
                    let cnt = seqs.min(t.cap_elems);
                    let slot_at = |s: usize| fills.slots.get(s).copied().unwrap_or((s + 1) as i32);
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == slot_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, i64::from(slot_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::I32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(slot_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::I32Vec((0..cnt).map(slot_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::SeqLen => {
                    let cnt = seqs.min(t.cap_elems);
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, scratch);
                    let fallback = fills.seq_lens.last().copied().unwrap_or(1);
                    for s in 0..cnt {
                        let sl = fills.seq_lens.get(s).copied().unwrap_or(fallback);
                        push_int_le(t.dtype, i64::from(sl), scratch)?;
                    }
                    write_buf(&t.name, scratch)?;
                }
                Fill::CuSeqlens => {
                    let cnt = (seqs + 1).min(t.cap_elems);
                    let rps = (n / seqs).max(1);
                    let fallback = fills.cu_seqlens.last().copied().unwrap_or(n as i32);
                    let cu_at = |s: usize| -> i32 {
                        if !fills.cu_seqlens.is_empty() {
                            fills.cu_seqlens.get(s).copied().unwrap_or(fallback)
                        } else {
                            (s * rps) as i32
                        }
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == cu_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, i64::from(cu_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::I32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(cu_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::I32Vec((0..cnt).map(cu_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::PageTable => {
                    if !fills.page_tables.is_empty() {
                        let stride = t.width.max(1);
                        let max_rows = (t.cap_elems / stride).max(1);
                        let row_cnt = seqs.min(max_rows);
                        for s in 0..row_cnt {
                            let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                            if stride > 1 && pt.len() > stride {
                                return Err(format!(
                                    "page_table for sequence {s} has {} pages exceeding buffer `{}` stride {stride}",
                                    pt.len(),
                                    t.name
                                ));
                            }
                        }
                        let cached_max = if !t.reset_before_exec {
                            match &t.cache {
                                TargetFillCache::PageTable { stride: cs, rows, max_page_id, .. }
                                    if *cs == stride
                                        && rows.len() == row_cnt
                                        && (0..row_cnt).all(|s| {
                                            let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                            if stride == 1 {
                                                let v = pt.first().copied().unwrap_or(0);
                                                rows[s].as_slice() == [v]
                                            } else {
                                                rows[s].as_slice() == pt
                                            }
                                        }) =>
                                {
                                    Some(*max_page_id)
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(m) = cached_max {
                            *last_max_page_id = m;
                        } else {
                            let prev_row0_hw = match &t.cache {
                                TargetFillCache::PageTable { row0_high_water, .. } => *row0_high_water,
                                _ => 0,
                            };
                            let mut observed_max: Option<u32> = None;
                            scratch.clear();
                            if row_cnt == 1 && stride > 1 && !t.reset_before_exec {
                                // Single-sequence fast path: write only `0..max(pt.len(), prev_row0_hw)`
                                // instead of encoding and H2D-copying the full `MAX_PAGES` stride every step,
                                // while zeroing any shrunk tail `[pt.len()..prev_row0_hw)` cleanly.
                                let pt = fills.page_tables.first().copied().unwrap_or(&[]);
                                let write_elems = pt.len().max(prev_row0_hw).min(stride);
                                if write_elems > 0 {
                                    reserve_dtype_bytes(t.dtype, write_elems, scratch);
                                    for &pid in pt {
                                        observed_max = Some(observed_max.map_or(pid, |m| m.max(pid)));
                                        push_int_le(t.dtype, i64::from(pid), scratch)?;
                                    }
                                    for _ in pt.len()..write_elems {
                                        push_int_le(t.dtype, 0, scratch)?;
                                    }
                                    write_buf(&t.name, scratch)?;
                                }
                            } else {
                                reserve_dtype_bytes(t.dtype, row_cnt.saturating_mul(stride), scratch);
                                for s in 0..row_cnt {
                                    let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                    if stride == 1 {
                                        let pid = pt.first().copied().unwrap_or(0);
                                        if !pt.is_empty() {
                                            observed_max = Some(observed_max.map_or(pid, |m| m.max(pid)));
                                        }
                                        push_int_le(t.dtype, i64::from(pid), scratch)?;
                                    } else {
                                        for p_idx in 0..stride {
                                            let pid = pt.get(p_idx).copied().unwrap_or(0);
                                            if p_idx < pt.len() {
                                                observed_max = Some(observed_max.map_or(pid, |m| m.max(pid)));
                                            }
                                            push_int_le(t.dtype, i64::from(pid), scratch)?;
                                        }
                                    }
                                }
                                write_buf(&t.name, scratch)?;
                            }
                            *last_max_page_id = observed_max;
                            if !t.reset_before_exec {
                                let new_row0_hw = if stride == 1 {
                                    1
                                } else {
                                    fills.page_tables.first().map_or(0, |pt| pt.len()).min(stride)
                                };
                                match &mut t.cache {
                                    TargetFillCache::PageTable { stride: cs, rows, row0_high_water, max_page_id } => {
                                        *cs = stride;
                                        *row0_high_water = new_row0_hw;
                                        *max_page_id = observed_max;
                                        rows.resize_with(row_cnt, Vec::new);
                                        for (s, dst_row) in rows.iter_mut().enumerate() {
                                            dst_row.clear();
                                            let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                            if stride == 1 {
                                                dst_row.push(pt.first().copied().unwrap_or(0));
                                            } else {
                                                dst_row.extend_from_slice(pt);
                                            }
                                        }
                                    }
                                    _ => {
                                        let rows = (0..row_cnt)
                                            .map(|s| {
                                                let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                                if stride == 1 {
                                                    vec![pt.first().copied().unwrap_or(0)]
                                                } else {
                                                    pt.to_vec()
                                                }
                                            })
                                            .collect();
                                        t.cache = TargetFillCache::PageTable {
                                            stride,
                                            rows,
                                            row0_high_water: new_row0_hw,
                                            max_page_id: observed_max,
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                Fill::LineTable => {
                    let src = if !fills.line_tables.is_empty() { fills.line_tables } else { fills.slots };
                    let cnt = seqs.min(t.cap_elems);
                    let line_at = |s: usize| src.get(s).copied().unwrap_or((s + 1) as i32);
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == line_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, i64::from(line_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::I32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(line_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::I32Vec((0..cnt).map(line_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::TokenToSeq => {
                    if n > 0 {
                        let cnt = n.min(t.cap_elems);
                        let tts_at = |i: usize| seq_of_row(i) as i32;
                        let cache_hit = !t.reset_before_exec
                            && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|i| v[i] == tts_at(i)));
                        if !cache_hit {
                            scratch.clear();
                            reserve_dtype_bytes(t.dtype, cnt, scratch);
                            for i in 0..cnt {
                                push_int_le(t.dtype, i64::from(tts_at(i)), scratch)?;
                            }
                            write_buf(&t.name, scratch)?;
                            if !t.reset_before_exec {
                                match &mut t.cache {
                                    TargetFillCache::I32Vec(v) => {
                                        v.clear();
                                        v.extend((0..cnt).map(tts_at));
                                    }
                                    _ => {
                                        t.cache = TargetFillCache::I32Vec((0..cnt).map(tts_at).collect());
                                    }
                                }
                            }
                        }
                    }
                }
                Fill::NgramIds => {
                    if n > 0 {
                        let w = t.width;
                        let w_isize = w as isize;
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, n.saturating_mul(w), scratch);
                        for i in 0..n {
                            let p = fills
                                .positions
                                .get(i)
                                .copied()
                                .or_else(|| fills.positions_3d.and_then(|p3| p3.get(i).map(|v| v[0])))
                                .unwrap_or(0);
                            let pi = p as isize;
                            let s_idx = seq_of_row(i);
                            let hist = fills.histories.get(s_idx).or_else(|| fills.histories.first());
                            for k in 0..w_isize {
                                let idx = pi + k - (w_isize - 1);
                                let tok = hist.map_or(0, |h| h.token_at(idx));
                                push_int_le(t.dtype, tok, scratch)?;
                            }
                        }
                        write_buf(&t.name, scratch)?;
                    }
                }
                Fill::Temperature => {
                    let cnt = seqs.min(t.cap_elems);
                    let temp_bits_at = |s: usize| -> u32 {
                        let sp = fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized();
                        let eff_temp = if sp.is_greedy() { 0.0_f32 } else { sp.temperature };
                        eff_temp.to_bits()
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == temp_bits_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(DType::F32, cnt, scratch);
                        for s in 0..cnt {
                            scratch.extend_from_slice(&temp_bits_at(s).to_le_bytes());
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(temp_bits_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U32Vec((0..cnt).map(temp_bits_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::TopK => {
                    let cnt = seqs.min(t.cap_elems);
                    let topk_at = |s: usize| -> usize {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .top_k
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::UsizeVec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == topk_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, topk_at(s) as i64, scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::UsizeVec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(topk_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::UsizeVec((0..cnt).map(topk_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::TopP => {
                    let cnt = seqs.min(t.cap_elems);
                    let topp_bits_at = |s: usize| -> u32 {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .top_p
                            .to_bits()
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == topp_bits_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(DType::F32, cnt, scratch);
                        for s in 0..cnt {
                            scratch.extend_from_slice(&topp_bits_at(s).to_le_bytes());
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(topp_bits_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U32Vec((0..cnt).map(topp_bits_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::MinP => {
                    let cnt = seqs.min(t.cap_elems);
                    let minp_bits_at = |s: usize| -> u32 {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .min_p
                            .to_bits()
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == minp_bits_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(DType::F32, cnt, scratch);
                        for s in 0..cnt {
                            scratch.extend_from_slice(&minp_bits_at(s).to_le_bytes());
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(minp_bits_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U32Vec((0..cnt).map(minp_bits_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::Seed => {
                    let cnt = seqs.min(t.cap_elems);
                    let seed_at = |s: usize| -> u64 {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .seed
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U64Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == seed_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, seed_at(s) as i64, scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U64Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(seed_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U64Vec((0..cnt).map(seed_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::MediaPixels => {
                    if let Some(raw) = fills.media_pixels {
                        if t.cap_bytes > 0 && (raw.len() as u64) > t.cap_bytes {
                            return Err(format!(
                                "media_pixels payload ({} B) exceeds buffer `{}` capacity ({} B)",
                                raw.len(),
                                t.name,
                                t.cap_bytes
                            ));
                        }
                        if !raw.is_empty() {
                            write_buf(&t.name, raw)?;
                        }
                    }
                }
                Fill::MediaGrid => {
                    if let Some(grid) = fills.media_grid {
                        if grid.len() > t.cap_elems {
                            return Err(format!(
                                "media_grid length ({}) exceeds buffer `{}` capacity ({} elems)",
                                grid.len(),
                                t.name,
                                t.cap_elems
                            ));
                        }
                        if !grid.is_empty() {
                            scratch.clear();
                            reserve_dtype_bytes(t.dtype, grid.len(), scratch);
                            for &g in grid {
                                push_int_le(t.dtype, i64::from(g), scratch)?;
                            }
                            write_buf(&t.name, scratch)?;
                        }
                    }
                }
                Fill::MediaMask => {
                    if let Some(mask) = fills.media_mask {
                        let cnt = mask.len().min(t.cap_elems);
                        if cnt > 0 {
                            scratch.clear();
                            reserve_dtype_bytes(t.dtype, cnt, scratch);
                            for &m in &mask[..cnt] {
                                push_int_le(t.dtype, i64::from(m), scratch)?;
                            }
                            write_buf(&t.name, scratch)?;
                            t.cache = TargetFillCache::Empty;
                        }
                    } else if n > 0 {
                        let cnt = n.min(t.cap_elems);
                        if t.reset_before_exec || t.cache != TargetFillCache::MediaMaskZeros(cnt) {
                            encode_int_repeat_into(t.dtype, 0, cnt, scratch)?;
                            write_buf(&t.name, scratch)?;
                            if !t.reset_before_exec {
                                t.cache = TargetFillCache::MediaMaskZeros(cnt);
                            }
                        }
                    }
                }
                Fill::StateCapacity
                | Fill::OffloadPolicy
                | Fill::OutputTokens
                | Fill::AcceptedCount
                | Fill::Logits
                | Fill::CacheSlotOwner
                | Fill::MediaEmbeds => {}
            }
        }
        Ok(())
    }

    /// Generic staging driver over an arbitrary writer (used both by [`Self::stage_async`] and
    /// deterministic pure-CPU unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_with_writer<F>(
        &mut self,
        mut write_buf: F,
        tokens: &[i64],
        positions: &[i32],
        seq_len: i32,
        seqs: usize,
        rows_per_seq: usize,
        history: HistoryTail<'_>,
        sampling: SamplingParams,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        let n = tokens.len();
        let seqs = seqs.max(1);
        let sampling = sampling.sanitized();

        let StepFillPlan { targets, scratch, .. } = self;
        for t in targets.iter_mut() {
            match t.fill {
                Fill::InputTokens => {
                    encode_ints_into(t.dtype, tokens, scratch)?;
                    write_buf(&t.name, scratch)?;
                }
                Fill::Position => {
                    scratch.clear();
                    match t.pos_layout {
                        PositionLayout::Flat => {
                            reserve_dtype_bytes(t.dtype, positions.len(), scratch);
                            for &p in positions {
                                push_int_le(t.dtype, i64::from(p), scratch)?;
                            }
                        }
                        PositionLayout::AxisMajor { axes } => {
                            reserve_dtype_bytes(t.dtype, positions.len().saturating_mul(axes), scratch);
                            for _ in 0..axes {
                                for &p in positions {
                                    push_int_le(t.dtype, i64::from(p), scratch)?;
                                }
                            }
                        }
                        PositionLayout::TokenMajor { axes } => {
                            reserve_dtype_bytes(t.dtype, positions.len().saturating_mul(axes), scratch);
                            for &p in positions {
                                for _ in 0..axes {
                                    push_int_le(t.dtype, i64::from(p), scratch)?;
                                }
                            }
                        }
                    }
                    write_buf(&t.name, scratch)?;
                }
                Fill::Valid => {
                    if !t.reset_before_exec && t.cache == TargetFillCache::ValidOnes(n) {
                        continue;
                    }
                    encode_int_repeat_into(t.dtype, 1, n, scratch)?;
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        t.cache = TargetFillCache::ValidOnes(n);
                    }
                }
                Fill::Slot => {
                    let cnt = seqs.min(t.cap_elems);
                    let slot_at = |s: usize| (s + 1) as i32;
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == slot_at(s)));
                    if cache_hit {
                        continue;
                    }
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, scratch);
                    for s in 0..cnt {
                        push_int_le(t.dtype, i64::from(slot_at(s)), scratch)?;
                    }
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::I32Vec(v) => {
                                v.clear();
                                v.extend((0..cnt).map(slot_at));
                            }
                            _ => {
                                t.cache = TargetFillCache::I32Vec((0..cnt).map(slot_at).collect());
                            }
                        }
                    }
                }
                Fill::LineTable => {
                    let cnt = seqs.min(t.cap_elems);
                    let line_at = |s: usize| (s + 1) as i32;
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == line_at(s)));
                    if cache_hit {
                        continue;
                    }
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, scratch);
                    for s in 0..cnt {
                        push_int_le(t.dtype, i64::from(line_at(s)), scratch)?;
                    }
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::I32Vec(v) => {
                                v.clear();
                                v.extend((0..cnt).map(line_at));
                            }
                            _ => {
                                t.cache = TargetFillCache::I32Vec((0..cnt).map(line_at).collect());
                            }
                        }
                    }
                }
                Fill::TokenToSeq => {
                    let cnt = n.min(t.cap_elems);
                    let rps = rows_per_seq.max(1);
                    let tts_at = |i: usize| (i / rps).min(seqs - 1) as i32;
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|i| v[i] == tts_at(i)));
                    if cache_hit {
                        continue;
                    }
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, scratch);
                    for i in 0..cnt {
                        push_int_le(t.dtype, i64::from(tts_at(i)), scratch)?;
                    }
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::I32Vec(v) => {
                                v.clear();
                                v.extend((0..cnt).map(tts_at));
                            }
                            _ => {
                                t.cache = TargetFillCache::I32Vec((0..cnt).map(tts_at).collect());
                            }
                        }
                    }
                }
                Fill::SeqLen => {
                    let cnt = seqs.min(t.cap_elems);
                    encode_int_repeat_into(t.dtype, i64::from(seq_len), cnt, scratch)?;
                    write_buf(&t.name, scratch)?;
                }
                Fill::CuSeqlens => {
                    let cnt = (seqs + 1).min(t.cap_elems);
                    let cu_at = |s: usize| (s * rows_per_seq) as i32;
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == cu_at(s)));
                    if cache_hit {
                        continue;
                    }
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, scratch);
                    for s in 0..cnt {
                        push_int_le(t.dtype, i64::from(cu_at(s)), scratch)?;
                    }
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::I32Vec(v) => {
                                v.clear();
                                v.extend((0..cnt).map(cu_at));
                            }
                            _ => {
                                t.cache = TargetFillCache::I32Vec((0..cnt).map(cu_at).collect());
                            }
                        }
                    }
                }
                Fill::NgramIds => {
                    let w = t.width;
                    let w_isize = w as isize;
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, n.saturating_mul(w), scratch);
                    for &p in positions {
                        let pi = p as isize;
                        for k in 0..w_isize {
                            let idx = pi + k - (w_isize - 1);
                            push_int_le(t.dtype, history.token_at(idx), scratch)?;
                        }
                    }
                    write_buf(&t.name, scratch)?;
                }
                Fill::Temperature => {
                    // Effective greedy (`temperature <= 0`, `top_k == 1`, or `top_p == 0.0`) always
                    // writes `0.0` so device samplers stay strictly greedy.
                    let eff_temp = if sampling.is_greedy() { 0.0_f32 } else { sampling.temperature };
                    let bits = eff_temp.to_bits();
                    let cnt = seqs.min(t.cap_elems);
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && v.iter().all(|&x| x == bits));
                    if cache_hit {
                        continue;
                    }
                    encode_f32_repeat_into(eff_temp, cnt, scratch);
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::U32Vec(v) => {
                                v.clear();
                                v.resize(cnt, bits);
                            }
                            _ => {
                                t.cache = TargetFillCache::U32Vec(vec![bits; cnt]);
                            }
                        }
                    }
                }
                Fill::TopK => {
                    let cnt = seqs.min(t.cap_elems);
                    let val = sampling.top_k;
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::UsizeVec(v) if v.len() == cnt && v.iter().all(|&x| x == val));
                    if cache_hit {
                        continue;
                    }
                    encode_int_repeat_into(t.dtype, val as i64, cnt, scratch)?;
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::UsizeVec(v) => {
                                v.clear();
                                v.resize(cnt, val);
                            }
                            _ => {
                                t.cache = TargetFillCache::UsizeVec(vec![val; cnt]);
                            }
                        }
                    }
                }
                Fill::TopP => {
                    let cnt = seqs.min(t.cap_elems);
                    let bits = sampling.top_p.to_bits();
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && v.iter().all(|&x| x == bits));
                    if cache_hit {
                        continue;
                    }
                    encode_f32_repeat_into(sampling.top_p, cnt, scratch);
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::U32Vec(v) => {
                                v.clear();
                                v.resize(cnt, bits);
                            }
                            _ => {
                                t.cache = TargetFillCache::U32Vec(vec![bits; cnt]);
                            }
                        }
                    }
                }
                Fill::MinP => {
                    let cnt = seqs.min(t.cap_elems);
                    let bits = sampling.min_p.to_bits();
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && v.iter().all(|&x| x == bits));
                    if cache_hit {
                        continue;
                    }
                    encode_f32_repeat_into(sampling.min_p, cnt, scratch);
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::U32Vec(v) => {
                                v.clear();
                                v.resize(cnt, bits);
                            }
                            _ => {
                                t.cache = TargetFillCache::U32Vec(vec![bits; cnt]);
                            }
                        }
                    }
                }
                Fill::Seed => {
                    let cnt = seqs.min(t.cap_elems);
                    let val = sampling.seed;
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U64Vec(v) if v.len() == cnt && v.iter().all(|&x| x == val));
                    if cache_hit {
                        continue;
                    }
                    encode_int_repeat_into(t.dtype, val as i64, cnt, scratch)?;
                    write_buf(&t.name, scratch)?;
                    if !t.reset_before_exec {
                        match &mut t.cache {
                            TargetFillCache::U64Vec(v) => {
                                v.clear();
                                v.resize(cnt, val);
                            }
                            _ => {
                                t.cache = TargetFillCache::U64Vec(vec![val; cnt]);
                            }
                        }
                    }
                }
                Fill::MediaMask => {
                    let cnt = n.min(t.cap_elems);
                    if cnt > 0 && (t.reset_before_exec || t.cache != TargetFillCache::MediaMaskZeros(cnt)) {
                        encode_int_repeat_into(t.dtype, 0, cnt, scratch)?;
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            t.cache = TargetFillCache::MediaMaskZeros(cnt);
                        }
                    }
                }
                Fill::PageTable
                | Fill::MediaPixels
                | Fill::MediaGrid
                | Fill::MediaEmbeds
                | Fill::StateCapacity
                | Fill::OffloadPolicy
                | Fill::OutputTokens
                | Fill::AcceptedCount
                | Fill::Logits
                | Fill::CacheSlotOwner => {}
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn populate_step_fills(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    mem: &mut dyn ExecMemory,
    tokens: &[i64],
    positions: &[i32],
    seq_len: i32,
    history: &[i64],
    sampling: SamplingParams,
) -> Result<(), String> {
    populate_step_fills_batched(manifest, protocol, mem, tokens, positions, seq_len, 1, tokens.len(), history, sampling)
}

#[allow(clippy::too_many_arguments)]
pub fn populate_step_fills_batched(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    mem: &mut dyn ExecMemory,
    tokens: &[i64],
    positions: &[i32],
    seq_len: i32,
    seqs: usize,
    rows_per_seq: usize,
    history: &[i64],
    sampling: SamplingParams,
) -> Result<(), String> {
    let mut plan = StepFillPlan::new(manifest, protocol, mem);
    plan.stage_with_writer(
        |bname, raw| mem.copy_h2d(bname, raw).map_err(|e| e.to_string()),
        tokens,
        positions,
        seq_len,
        seqs,
        rows_per_seq,
        HistoryTail::from_full(history),
        sampling,
    )
}

#[inline]
fn reserve_dtype_bytes(dtype: DType, elems: usize, out: &mut Vec<u8>) {
    let need = dtype
        .checked_bytes_for_elems(elems as u64)
        .unwrap_or_else(|| (elems as u64).saturating_mul(dtype.bits()).div_ceil(8));
    let need_usize = usize::try_from(need).unwrap_or(usize::MAX);
    if out.capacity() < need_usize {
        out.reserve(need_usize - out.capacity());
    }
}

#[inline]
fn push_int_le(dtype: DType, v: i64, out: &mut Vec<u8>) -> Result<(), String> {
    match dtype {
        DType::I8 => out.push((v as i8) as u8),
        DType::U8 => out.push(v as u8),
        DType::I64 => out.extend_from_slice(&v.to_le_bytes()),
        DType::U64 => out.extend_from_slice(&(v as u64).to_le_bytes()),
        DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
        DType::U32 => out.extend_from_slice(&(v as u32).to_le_bytes()),
        other => return Err(format!("cannot encode integer fill into dtype `{other}`")),
    }
    Ok(())
}

fn encode_ints_into(dtype: DType, vals: &[i64], out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    reserve_dtype_bytes(dtype, vals.len(), out);
    for &v in vals {
        push_int_le(dtype, v, out)?;
    }
    Ok(())
}

fn encode_int_repeat_into(dtype: DType, val: i64, count: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    reserve_dtype_bytes(dtype, count, out);
    for _ in 0..count {
        push_int_le(dtype, val, out)?;
    }
    Ok(())
}

fn encode_f32_repeat_into(val: f32, count: usize, out: &mut Vec<u8>) {
    out.clear();
    let need = count.saturating_mul(4);
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    let bytes = val.to_le_bytes();
    for _ in 0..count {
        out.extend_from_slice(&bytes);
    }
}

// ---------------------------------------------------------------------------
// Unified Speculative Decode Contract
// ---------------------------------------------------------------------------

/// Result of executing one lossless speculative verification round (`draft_prog? + spec_prog`).
#[derive(Debug, Clone)]
pub struct SpecRoundResult {
    pub accepted_tokens: Vec<i64>,
    pub accepted_count: usize,
    pub round_us: f64,
    pub telemetry: StepTelemetry,
}

/// Single shared speculative-decode step contract across `serve`, `run`, and `bench`:
/// - Enforces unified `Fill::SeqLen = (base_pos + 1) as i32`,
/// - Executes optional `draft_prog` followed by `spec_prog`,
/// - Enforces `max_context` bounds (`base_pos + block_k <= max_ctx`),
/// - Uses zero-copy rolling [`HistoryTail`] for `Fill::NgramIds`,
/// - Stages asynchronously via [`StepFillPlan::stage_async`],
/// - Reads `Fill::AcceptedCount` (clamped `1..=block_k`) and `Fill::OutputTokens`.
#[derive(Debug, Clone)]
pub struct SpecDecodeStep {
    pub spec_prog: String,
    pub block_k: usize,
    pub draft_prog: Option<String>,
    pub output_tokens_buf: String,
    pub accepted_count_buf: String,
    pub max_context: Option<usize>,
}

/// Optional ragged physical binding for single-sequence speculative decoding in `kaze-edge serve`
/// (`Fill::Slot`, `Fill::LineTable`, `Fill::PageTable`, and optional 3D mRoPE position delta).
#[derive(Debug, Clone, Copy)]
pub struct SpecRoundRagged<'a> {
    pub slot_id: u32,
    pub page_table: &'a [u32],
    pub mrope_pos_delta: i32,
}

/// One sequence entry in a true `B > 1` batched ragged speculative decode round.
#[derive(Debug, Clone, Copy)]
pub struct SpecBatchRoundEntry<'a> {
    pub base_pos: usize,
    pub seed_token: i64,
    pub history_before: &'a [i64],
    pub sampling: SamplingParams,
    pub slot_id: u32,
    pub page_table: &'a [u32],
    pub mrope_pos_delta: i32,
}

/// Output of one true `B >= 1` batched speculative decode launch.
#[derive(Debug, Clone)]
pub struct SpecBatchRoundResult {
    /// Per-sequence accepted tokens (`1..=block_k` per sequence, matching `entries` order).
    pub per_seq_accepted: Vec<Vec<i64>>,
}

impl SpecDecodeStep {
    /// Discovers ALL compatible `spec_decode` programs (sorted ascending by `block_k > 1`)
    /// that unconditionally write both `Fill::OutputTokens` and `Fill::AcceptedCount`.
    pub fn discover_all(manifest: &Manifest, protocol: Option<&Protocol>) -> Vec<Self> {
        let Some(output_tokens_buf) = protocol
            .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))
        else {
            return Vec::new();
        };
        let Some(accepted_count_buf) = protocol
            .and_then(|p| p.fills.get(&Fill::AcceptedCount).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::AcceptedCount))
        else {
            return Vec::new();
        };
        let draft_prog = find_auxiliary_draft_program(manifest, protocol);
        let max_context = max_context_limit(manifest, protocol);

        find_spec_decode_programs(manifest, protocol)
            .into_iter()
            .filter(|(k, pname)| {
                *k > 1
                    && program_writes_buffer(manifest, pname, &output_tokens_buf)
                    && program_writes_buffer(manifest, pname, &accepted_count_buf)
            })
            .map(|(block_k, spec_prog)| Self {
                spec_prog,
                block_k,
                draft_prog: draft_prog.clone(),
                output_tokens_buf: output_tokens_buf.clone(),
                accepted_count_buf: accepted_count_buf.clone(),
                max_context,
            })
            .collect()
    }

    /// Constructs a [`SpecDecodeStep`] for a specific program name, verifying `block_k > 1`
    /// and unconditional `OutputTokens`/`AcceptedCount` writes.
    pub fn for_program(manifest: &Manifest, protocol: Option<&Protocol>, spec_prog: &str) -> Result<Self, String> {
        let block_k = program_tokens_per_seq(manifest, spec_prog);
        if block_k <= 1 {
            return Err(format!("speculative program `{spec_prog}` has tokens_per_seq={block_k} (expected > 1)"));
        }
        let output_tokens_buf = protocol
            .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))
            .ok_or_else(|| format!("speculative program `{spec_prog}` requires a `Fill::OutputTokens` buffer"))?;
        let accepted_count_buf = protocol
            .and_then(|p| p.fills.get(&Fill::AcceptedCount).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::AcceptedCount))
            .ok_or_else(|| format!("speculative program `{spec_prog}` requires a `Fill::AcceptedCount` buffer"))?;
        if !program_writes_buffer(manifest, spec_prog, &output_tokens_buf) {
            return Err(format!(
                "speculative program `{spec_prog}` does not unconditionally write `Fill::OutputTokens` `{output_tokens_buf}`"
            ));
        }
        if !program_writes_buffer(manifest, spec_prog, &accepted_count_buf) {
            return Err(format!(
                "speculative program `{spec_prog}` does not unconditionally write `Fill::AcceptedCount` `{accepted_count_buf}`"
            ));
        }
        Ok(Self {
            spec_prog: spec_prog.to_string(),
            block_k,
            draft_prog: find_auxiliary_draft_program(manifest, protocol),
            output_tokens_buf,
            accepted_count_buf,
            max_context: max_context_limit(manifest, protocol),
        })
    }

    /// Returns `true` when staging `block_k` positions `[base_pos .. base_pos + block_k)` stays
    /// strictly within `max_context`.
    #[inline]
    pub fn fits_context(&self, base_pos: usize) -> bool {
        self.max_context.is_none_or(|mc| base_pos.saturating_add(self.block_k) <= mc)
    }

    /// Returns `true` when this speculative round can safely execute on a non-default physical
    /// slot (`slot_id != 1`): either the manifest has no `PerSeq` recurrent states, or both
    /// `spec_prog` and any auxiliary `draft_prog` unconditionally read `Fill::Slot` or
    /// `Fill::LineTable`.
    pub fn supports_multislot(&self, manifest: &Manifest, protocol: Option<&Protocol>) -> bool {
        let has_per_seq = protocol
            .map(|p| !p.per_seq_states.is_empty())
            .unwrap_or_else(|| manifest.states.values().any(|s| matches!(s, StateSpec::PerSeq { .. })));
        if !has_per_seq {
            return true;
        }
        let reads_slot_or_line = |pname: &str| {
            program_reads_fill_unconditional(manifest, protocol, pname, Fill::Slot)
                || program_reads_fill_unconditional(manifest, protocol, pname, Fill::LineTable)
                || protocol.is_some_and(|p| {
                    p.line_tables.iter().any(|t| program_reads_buffer_unconditional(manifest, pname, &t.name))
                })
        };
        reads_slot_or_line(&self.spec_prog) && self.draft_prog.as_deref().is_none_or(reads_slot_or_line)
    }

    /// Stages all dynamic input fills for a speculative verification round using `write_buf`,
    /// routing through ragged staging whenever `ragged` is `Some` so `Fill::PageTable`,
    /// `Fill::Slot`, `Fill::LineTable`, and 3D mRoPE positions are updated before every launch.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_round_with_writer<F>(
        &self,
        fill_plan: &mut StepFillPlan,
        write_buf: F,
        base_pos: usize,
        seqs: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
        ragged: Option<SpecRoundRagged<'_>>,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        let seqs = seqs.max(1);
        let total_rows = self.block_k.saturating_mul(seqs);
        let mut round_in_tokens = vec![0i64; total_rows];
        let mut positions = Vec::with_capacity(total_rows);
        for s in 0..seqs {
            round_in_tokens[s * self.block_k] = seed_token;
            for i in 0..self.block_k {
                positions.push((base_pos + i) as i32);
            }
        }
        let seq_len = (base_pos + 1) as i32;
        let seed_slice = [seed_token];
        let hist_tail = HistoryTail::tail_with_extra(history_before, &seed_slice, fill_plan.ngram_width());

        if let Some(r) = ragged {
            let slot = r.slot_id.max(1) as i32;
            // Keep logical token indices in `positions` so `Fill::NgramIds` indexes `HistoryTail`
            // accurately, while `positions_3d` carries the mRoPE-shifted coordinates for `Fill::Position`.
            let pos3d: Option<Vec<[i32; 3]>> = (r.mrope_pos_delta != 0).then(|| {
                positions
                    .iter()
                    .map(|&p| {
                        let eff = p.saturating_add(r.mrope_pos_delta);
                        [eff, eff, eff]
                    })
                    .collect()
            });
            let slots = [slot];
            let seq_lens = [seq_len];
            let cu_seqlens = [0i32, self.block_k as i32];
            let pt_slices: [&[u32]; 1] = [r.page_table];
            let histories = [hist_tail];
            let samplings = [sampling];
            let ragged_fills = RaggedBatchFills {
                tokens: &round_in_tokens,
                positions: &positions,
                positions_3d: pos3d.as_deref(),
                slots: &slots,
                seq_lens: &seq_lens,
                cu_seqlens: &cu_seqlens,
                valid_mask: &[],
                page_tables: &pt_slices,
                line_tables: &slots,
                token_to_seq: &[],
                histories: &histories,
                samplings: &samplings,
                media_pixels: None,
                media_grid: None,
                media_mask: None,
            };
            fill_plan.stage_ragged_batch_with_writer(write_buf, &ragged_fills)
        } else {
            fill_plan.stage_with_writer(
                write_buf,
                &round_in_tokens,
                &positions,
                seq_len,
                seqs,
                self.block_k,
                hist_tail,
                sampling,
            )
        }
    }

    /// Executes one single-sequence speculative verification round (`seqs = 1`) using `fill_plan`,
    /// returning accepted tokens (`1..=block_k`), combined `draft + spec` wall microseconds, and
    /// `StepTelemetry`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_round(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
    ) -> Result<SpecRoundResult, String> {
        self.execute_round_inner(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            1,
            seed_token,
            history_before,
            sampling,
            None,
        )
    }

    /// Executes one single-sequence speculative verification round with explicit ragged physical
    /// bindings (`slot_id`, `page_table`, `mrope_pos_delta`) so paged KV and multi-slot `serve`
    /// sessions update `Fill::PageTable` / `Fill::Slot` / `Fill::LineTable` before every round.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_round_ragged(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
        ragged: SpecRoundRagged<'_>,
    ) -> Result<SpecRoundResult, String> {
        self.execute_round_inner(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            1,
            seed_token,
            history_before,
            sampling,
            Some(ragged),
        )
    }

    /// Executes one batched (`seqs >= 1`) speculative verification round using `fill_plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_round_batched(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seqs: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
    ) -> Result<SpecRoundResult, String> {
        self.execute_round_inner(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            seqs,
            seed_token,
            history_before,
            sampling,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_round_inner(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seqs: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
        ragged: Option<SpecRoundRagged<'_>>,
    ) -> Result<SpecRoundResult, String> {
        let seqs = if ragged.is_some() { 1 } else { seqs.max(1) };
        if !self.fits_context(base_pos) {
            return Err(format!(
                "spec_decode `{}` at pos={base_pos} with block_k={} exceeds max_context={}",
                self.spec_prog,
                self.block_k,
                self.max_context.unwrap_or(0)
            ));
        }

        let total_rows = self.block_k.saturating_mul(seqs);
        let max_ctx_needed = (base_pos + self.block_k) as u64;
        let vars = build_step_vars_for_program(
            manifest,
            protocol,
            Some(&self.spec_prog),
            total_rows as u64,
            seqs as u64,
            max_ctx_needed,
        );

        self.stage_round_with_writer(
            fill_plan,
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            base_pos,
            seqs,
            seed_token,
            history_before,
            sampling,
            ragged,
        )?;
        let (spec_ctx_opt, spec_pid_opt) = if ragged.is_some() {
            match fill_plan.last_max_page_id {
                Some(max_pid) => (None, Some(max_pid)),
                None => (Some(max_ctx_needed.saturating_mul(seqs as u64)), None),
            }
        } else {
            (Some(max_ctx_needed.saturating_mul(seqs as u64)), None)
        };
        ensure_paged_backings_pinned_if_overflow(engine, spec_ctx_opt, spec_pid_opt)?;

        let t0 = Instant::now();
        if let Some(ref dprog) = self.draft_prog {
            let draft_vars = build_step_vars_for_program(
                manifest,
                protocol,
                Some(dprog),
                total_rows as u64,
                seqs as u64,
                max_ctx_needed,
            );
            engine.run_program(dprog, &draft_vars).map_err(|e| format!("draft `{dprog}` failed: {e}"))?;
        }
        engine
            .run_program(&self.spec_prog, &vars)
            .map_err(|e| format!("spec_decode `{}` failed: {e}", self.spec_prog))?;
        let round_us = t0.elapsed().as_secs_f64() * 1e6;
        let telemetry = engine.last_telemetry().clone();

        let raw_cnt =
            read_int_buffer(manifest, engine.memory(), &self.accepted_count_buf)?.first().copied().unwrap_or(1);
        let n_acc = raw_cnt.clamp(1, self.block_k as i64) as usize;
        let all_toks = read_int_buffer(manifest, engine.memory(), &self.output_tokens_buf)?;
        let accepted_tokens: Vec<i64> = all_toks.into_iter().take(n_acc).collect();
        if accepted_tokens.is_empty() {
            return Err(format!("spec_decode `{}` emitted 0 tokens in `{}`", self.spec_prog, self.output_tokens_buf));
        }
        let accepted_count = accepted_tokens.len();

        Ok(SpecRoundResult { accepted_tokens, accepted_count, round_us, telemetry })
    }

    /// Returns `true` when this `spec_decode` program and its `AcceptedCount`/`OutputTokens`
    /// output buffers support executing a ragged batch of `batch_b > 1` sequences in a single
    /// GPU launch.
    pub fn supports_ragged_batch(
        &self,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        mem: &dyn ExecMemory,
        batch_b: usize,
    ) -> bool {
        if batch_b <= 1 {
            return true;
        }
        let max_seqs = protocol
            .and_then(|p| p.num_seqs.as_ref().map(|v| v.max as usize))
            .or_else(|| manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max as usize))
            .unwrap_or(1);
        if batch_b > max_seqs {
            return false;
        }
        let total_rows = self.block_k.saturating_mul(batch_b);
        if let Some(max_tok) = max_total_tokens(manifest, protocol) {
            if total_rows > max_tok {
                return false;
            }
        }
        if !self.supports_multislot(manifest, protocol) {
            return false;
        }
        let buf_elems = |name: &str| -> usize {
            let Some(spec) = manifest.buffers.get(name) else { return 0 };
            let Some(addr) = mem.buffer(name) else { return 0 };
            dtype_elems_for_bytes(spec.dtype, addr.bytes)
        };
        buf_elems(&self.accepted_count_buf) >= batch_b && buf_elems(&self.output_tokens_buf) >= total_rows
    }

    /// Executes one true `B >= 1` ragged batched speculative verification round (`spec_decode`)
    /// across `entries` in a single GPU launch, returning per-sequence accepted token lists.
    pub fn execute_round_ragged_batch(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        entries: &[SpecBatchRoundEntry<'_>],
    ) -> Result<SpecBatchRoundResult, String> {
        let batch_b = entries.len();
        if batch_b == 0 {
            return Ok(SpecBatchRoundResult { per_seq_accepted: Vec::new() });
        }
        for e in entries {
            if !self.fits_context(e.base_pos) {
                return Err(format!(
                    "spec_decode `{}` at pos={} with block_k={} exceeds max_context={}",
                    self.spec_prog,
                    e.base_pos,
                    self.block_k,
                    self.max_context.unwrap_or(0)
                ));
            }
        }

        let total_rows = self.block_k.saturating_mul(batch_b);
        let max_ctx_needed = entries.iter().map(|e| (e.base_pos + self.block_k) as u64).max().unwrap_or(1);
        let vars = build_step_vars_for_program(
            manifest,
            protocol,
            Some(&self.spec_prog),
            total_rows as u64,
            batch_b as u64,
            max_ctx_needed,
        );

        let mut tokens = vec![0i64; total_rows];
        let mut positions = Vec::with_capacity(total_rows);
        let any_mrope = entries.iter().any(|e| e.mrope_pos_delta != 0);
        let mut positions_3d = any_mrope.then(|| Vec::with_capacity(total_rows));
        let mut slots = Vec::with_capacity(batch_b);
        let mut seq_lens = Vec::with_capacity(batch_b);
        let mut cu_seqlens = Vec::with_capacity(batch_b + 1);
        let mut token_to_seq = Vec::with_capacity(total_rows);
        let mut page_tables: Vec<&[u32]> = Vec::with_capacity(batch_b);
        let mut samplings = Vec::with_capacity(batch_b);
        let mut histories = Vec::with_capacity(batch_b);
        let ngram_w = fill_plan.ngram_width();

        cu_seqlens.push(0i32);
        for (s, entry) in entries.iter().enumerate() {
            let row_base = s * self.block_k;
            tokens[row_base] = entry.seed_token;
            for k in 0..self.block_k {
                let p = (entry.base_pos + k) as i32;
                positions.push(p);
                if let Some(ref mut p3) = positions_3d {
                    let eff = p.saturating_add(entry.mrope_pos_delta);
                    p3.push([eff, eff, eff]);
                }
                token_to_seq.push(s as i32);
            }
            slots.push(entry.slot_id.max(1) as i32);
            seq_lens.push((entry.base_pos + 1) as i32);
            cu_seqlens.push(((s + 1) * self.block_k) as i32);
            page_tables.push(entry.page_table);
            samplings.push(entry.sampling);
        }
        for (s, entry) in entries.iter().enumerate() {
            let row_base = s * self.block_k;
            histories.push(HistoryTail::tail_with_extra(
                entry.history_before,
                &tokens[row_base..row_base + 1],
                ngram_w,
            ));
        }

        let ragged = RaggedBatchFills {
            tokens: &tokens,
            positions: &positions,
            positions_3d: positions_3d.as_deref(),
            slots: &slots,
            seq_lens: &seq_lens,
            cu_seqlens: &cu_seqlens,
            valid_mask: &[],
            page_tables: &page_tables,
            line_tables: &slots,
            token_to_seq: &token_to_seq,
            histories: &histories,
            samplings: &samplings,
            media_pixels: None,
            media_grid: None,
            media_mask: None,
        };
        fill_plan.stage_ragged_batch_async(engine, &ragged)?;

        let (spec_ctx_opt, spec_pid_opt) = match fill_plan.last_max_page_id {
            Some(max_pid) => (None, Some(max_pid)),
            None => (Some(max_ctx_needed.saturating_mul(batch_b as u64)), None),
        };
        ensure_paged_backings_pinned_if_overflow(engine, spec_ctx_opt, spec_pid_opt)?;

        if let Some(ref dprog) = self.draft_prog {
            let draft_vars = build_step_vars_for_program(
                manifest,
                protocol,
                Some(dprog),
                total_rows as u64,
                batch_b as u64,
                max_ctx_needed,
            );
            engine.run_program(dprog, &draft_vars).map_err(|e| format!("draft `{dprog}` failed: {e}"))?;
        }
        engine
            .run_program(&self.spec_prog, &vars)
            .map_err(|e| format!("spec_decode `{}` failed: {e}", self.spec_prog))?;

        let raw_cnts = read_int_buffer(manifest, engine.memory(), &self.accepted_count_buf)?;
        let all_toks = read_int_buffer(manifest, engine.memory(), &self.output_tokens_buf)?;
        let mut per_seq_accepted = Vec::with_capacity(batch_b);
        for (s, entry) in entries.iter().enumerate() {
            let raw_cnt = raw_cnts.get(s).copied().unwrap_or(1);
            let n_acc = raw_cnt.clamp(1, self.block_k as i64) as usize;
            let row_base = s * self.block_k;
            let end = row_base.saturating_add(n_acc).min(all_toks.len());
            let accepted: Vec<i64> =
                if row_base < end { all_toks[row_base..end].to_vec() } else { vec![entry.seed_token] };
            per_seq_accepted.push(accepted);
        }

        Ok(SpecBatchRoundResult { per_seq_accepted })
    }
}

// ---------------------------------------------------------------------------
// Offset-Based Last-Row Logits Readback
// ---------------------------------------------------------------------------

fn resolve_logits_row_bytes(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    logits_buf: &str,
    total_bytes: usize,
    live_rows: usize,
) -> Result<(usize, usize, usize), String> {
    let spec = manifest.buffers.get(logits_buf).ok_or_else(|| format!("unknown logits buffer `{logits_buf}`"))?;
    let live_rows = live_rows.max(1);
    let (rows, vocab) = if let Some(fb) =
        protocol.and_then(|p| p.fills.get(&Fill::Logits)).filter(|fb| fb.name == logits_buf && fb.width > 0)
    {
        let vocab = fb.width as usize;
        let rows = if spec.shape.len() >= 2 {
            let vars = protocol
                .map(|p| p.build_vars_with_mode(live_rows as u64, 1, live_rows as u64, false))
                .unwrap_or_default();
            let env = EvalEnv { constants: &manifest.constants, vars: &vars, calib: resolved_calib };
            spec.shape[0].eval(&env).ok().and_then(|v| usize::try_from(v).ok()).unwrap_or(live_rows).max(1)
        } else {
            1
        };
        (rows, vocab)
    } else {
        let mut raw_vars = BTreeMap::new();
        for (vname, vspec) in &manifest.vars {
            match vspec.role {
                Some(VarRole::TotalTokens | VarRole::MaxContext) => {
                    raw_vars.insert(vname.clone(), live_rows as u64);
                }
                Some(VarRole::NumSeqs) => {
                    raw_vars.insert(vname.clone(), 1);
                }
                Some(VarRole::NumMedia | VarRole::MediaTokens) | None => {}
            }
        }
        let vars = normalize_vars(manifest, &raw_vars, false);
        let env = EvalEnv { constants: &manifest.constants, vars: &vars, calib: resolved_calib };
        let dims: Vec<usize> = spec.shape.iter().map(|d| d.eval(&env).unwrap_or(1) as usize).collect();
        let fallback_vocab = dtype_elems_for_bytes(spec.dtype, total_bytes as u64).max(1);
        let vocab = dims.last().copied().unwrap_or(fallback_vocab).max(1);
        let rows = if dims.len() >= 2 { dims[0].max(1) } else { 1 };
        (rows, vocab)
    };

    let row_bytes_u64 = spec.dtype.checked_bytes_for_elems(vocab as u64).filter(|&b| b > 0).ok_or_else(|| {
        format!("logits buffer `{logits_buf}` row byte size invalid for dtype `{}` and vocab {vocab}", spec.dtype)
    })?;
    let row_bytes = usize::try_from(row_bytes_u64)
        .map_err(|_| format!("logits buffer `{logits_buf}` row byte size {row_bytes_u64} exceeds usize"))?;
    let max_rows = (total_bytes / row_bytes).max(1);
    Ok((rows, row_bytes, max_rows))
}

/// Generic offset-based last-row logits reader over an arbitrary safe offset reader closure
/// (called by [`read_logits_last_row_from_mem_into`] and unit tests).
#[allow(clippy::too_many_arguments)]
pub fn read_logits_last_row_with_reader<F>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    logits_buf: &str,
    total_bytes: usize,
    live_rows: usize,
    out: &mut Vec<u8>,
    read_offset: F,
) -> Result<(), String>
where
    F: FnOnce(usize, &mut [u8]) -> Result<(), String>,
{
    let (rows, row_bytes, max_rows) =
        resolve_logits_row_bytes(manifest, protocol, resolved_calib, logits_buf, total_bytes, live_rows)?;
    let eff_rows = rows.clamp(1, max_rows);
    let byte_offset = (eff_rows - 1)
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("logits buffer `{logits_buf}` row offset overflow"))?;
    let copy_len = row_bytes.min(total_bytes.saturating_sub(byte_offset));

    out.resize(copy_len, 0);
    read_offset(byte_offset, out)
}

/// Generic multi-row logits reader over an arbitrary safe offset reader closure supporting
/// `SingleRow`, `PerSeqLastToken`, and `PerToken` [`LogitsLayout`] modes for `B >= 1` batches.
#[allow(clippy::too_many_arguments)]
pub fn read_logits_rows_with_reader<F>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    logits_buf: &str,
    total_bytes: usize,
    layout: LogitsLayout,
    row_indices: &[usize],
    out_rows: &mut [Vec<u8>],
    mut read_offset: F,
) -> Result<(), String>
where
    F: FnMut(usize, &mut [u8]) -> Result<(), String>,
{
    if out_rows.len() != row_indices.len() {
        return Err(format!(
            "read_logits_rows_into length mismatch: {} row_indices vs {} out_rows",
            row_indices.len(),
            out_rows.len()
        ));
    }
    if row_indices.is_empty() {
        return Ok(());
    }
    if layout == LogitsLayout::SingleRow && (row_indices.len() > 1 || row_indices[0] > 0) {
        return Err(format!(
            "logits buffer `{logits_buf}` has `SingleRow` layout and cannot read batch rows {row_indices:?}"
        ));
    }

    let max_idx = row_indices.iter().copied().max().unwrap_or(0);
    let (_, row_bytes, max_rows) =
        resolve_logits_row_bytes(manifest, protocol, resolved_calib, logits_buf, total_bytes, max_idx + 1)?;

    for (dst, &raw_row) in out_rows.iter_mut().zip(row_indices.iter()) {
        let row = match layout {
            LogitsLayout::SingleRow => 0,
            LogitsLayout::PerSeqLastToken | LogitsLayout::PerToken => raw_row,
        };
        if row >= max_rows {
            return Err(format!(
                "logits buffer `{logits_buf}` row index {row} out of bounds (max_rows={max_rows}, total_bytes={total_bytes}, row_bytes={row_bytes})"
            ));
        }
        let byte_offset = row
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("logits buffer `{logits_buf}` row {row} offset overflow"))?;
        if byte_offset.saturating_add(row_bytes) > total_bytes {
            return Err(format!(
                "logits buffer `{logits_buf}` row {row} [{byte_offset}..{}) exceeds total_bytes ({total_bytes})",
                byte_offset.saturating_add(row_bytes)
            ));
        }
        dst.resize(row_bytes, 0);
        read_offset(byte_offset, dst)?;
    }
    Ok(())
}

/// Reads the requested logits rows (`row_indices`) from `mem` into reusable `out_rows` slices
/// via [`ExecMemory::copy_d2h_offset`] according to `layout`.
#[allow(clippy::too_many_arguments)]
pub fn read_logits_rows_from_mem_into(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    mem: &dyn ExecMemory,
    logits_buf: &str,
    layout: LogitsLayout,
    row_indices: &[usize],
    out_rows: &mut [Vec<u8>],
) -> Result<(), String> {
    let addr = mem.buffer(logits_buf).ok_or_else(|| format!("missing logits buffer `{logits_buf}`"))?;
    read_logits_rows_with_reader(
        manifest,
        protocol,
        resolved_calib,
        logits_buf,
        addr.bytes as usize,
        layout,
        row_indices,
        out_rows,
        |byte_offset, dst| mem.copy_d2h_offset(logits_buf, byte_offset, dst).map_err(|e| e.to_string()),
    )
}

/// Reads the requested logits rows (`row_indices`) from `engine` into reusable `out_rows` slices
/// for multi-sequence (`B >= 1`) batched decode / ragged prefill.
pub fn read_logits_rows_into(
    manifest: &Manifest,
    engine: &Engine,
    logits_buf: &str,
    layout: LogitsLayout,
    row_indices: &[usize],
    out_rows: &mut [Vec<u8>],
) -> Result<(), String> {
    read_logits_rows_from_mem_into(
        manifest,
        engine.protocol(),
        &engine.resolved_calib,
        engine.memory(),
        logits_buf,
        layout,
        row_indices,
        out_rows,
    )
}

/// Reads ONLY the live last row (`row_bytes`) of a logits buffer (`[tokens, vocab]` or `[vocab]`)
/// directly at `(eff_rows - 1) * row_bytes` via [`ExecMemory::copy_d2h_offset`] into reusable `out`
/// (eliminating multi-GiB full-prefill D2H copies and per-step allocations).
pub fn read_logits_last_row_from_mem_into(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    mem: &dyn ExecMemory,
    logits_buf: &str,
    live_rows: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let addr = mem.buffer(logits_buf).ok_or_else(|| format!("missing logits buffer `{logits_buf}`"))?;
    read_logits_last_row_with_reader(
        manifest,
        protocol,
        resolved_calib,
        logits_buf,
        addr.bytes as usize,
        live_rows,
        out,
        |byte_offset, dst| mem.copy_d2h_offset(logits_buf, byte_offset, dst).map_err(|e| e.to_string()),
    )
}

/// Reads ONLY the live last row (`row_bytes`) of `logits_buf` into reusable `out`.
pub fn read_logits_last_row_into(
    manifest: &Manifest,
    engine: &Engine,
    logits_buf: &str,
    live_rows: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    read_logits_last_row_from_mem_into(
        manifest,
        engine.protocol(),
        &engine.resolved_calib,
        engine.memory(),
        logits_buf,
        live_rows,
        out,
    )
}

/// Reads ONLY the live last row of a logits buffer (`[tokens, vocab]` or `[vocab]`), allocating
/// a single `row_bytes` vector (prefer [`read_logits_last_row_into`] in hot decode loops).
pub fn read_logits_last_row(
    manifest: &Manifest,
    engine: &Engine,
    logits_buf: &str,
    live_rows: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    read_logits_last_row_into(manifest, engine, logits_buf, live_rows, &mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn dump_named_buffer_raw(
    manifest: &Manifest,
    resolved_calib: &BTreeMap<String, ConstValue>,
    mem: &dyn ExecMemory,
    dir: &Path,
    buf_name: &str,
    dump_name: &str,
    vars: &BTreeMap<String, u64>,
    step: Option<usize>,
    is_logits: bool,
) -> Result<Option<TensorDumpEntry>, String> {
    let Some(spec) = manifest.buffers.get(buf_name) else {
        return Ok(None);
    };
    let Some(addr) = mem.buffer(buf_name) else {
        return Ok(None);
    };
    let env = EvalEnv { constants: &manifest.constants, vars, calib: resolved_calib };
    let shape: Vec<u64> = spec.shape.iter().map(|d| d.eval(&env).unwrap_or(1)).collect();
    let shape_bytes = spec
        .dtype
        .checked_bytes_for_shape(&shape)
        .map_err(|e| format!("dump buffer `{buf_name}` invalid shape for `{}`: {e}", spec.dtype))?;
    let live_bytes = shape_bytes.min(addr.bytes) as usize;
    let mut raw = vec![0u8; live_bytes];
    mem.copy_d2h(buf_name, &mut raw).map_err(|e| e.to_string())?;
    let entry =
        write_tensor_dump(dir, dump_name, spec.dtype, shape, &raw, step, is_logits).map_err(|e| e.to_string())?;
    Ok(Some(entry))
}

pub fn dump_outputs_for_step(
    manifest: &Manifest,
    engine: &Engine,
    dir: &Path,
    step: Option<usize>,
    live_rows: usize,
    extra_bufs: &[String],
    dump_index: &mut DumpIndex,
) -> Result<(), String> {
    let vars = build_step_vars_for_program(manifest, engine.protocol(), None, live_rows as u64, 1, live_rows as u64);
    let prefix = match step {
        Some(s) => format!("step_{s}_"),
        None => "prefill_".to_string(),
    };
    let logits_buf = find_logits_buffer(manifest, engine.protocol());
    for (bname, bspec) in &manifest.buffers {
        if bspec.kind == BufferKind::Output && Some(bname.as_str()) != logits_buf.as_deref() {
            if let Some(entry) = dump_named_buffer_raw(
                manifest,
                &engine.resolved_calib,
                engine.memory(),
                dir,
                bname,
                &format!("{prefix}{bname}"),
                &vars,
                step,
                false,
            )? {
                dump_index.tensors.push(entry);
            }
        }
    }
    for bname in extra_bufs {
        if let Some(entry) = dump_named_buffer_raw(
            manifest,
            &engine.resolved_calib,
            engine.memory(),
            dir,
            bname,
            &format!("{prefix}{bname}"),
            &vars,
            step,
            false,
        )? {
            dump_index.tensors.push(entry);
        }
    }
    Ok(())
}

/// Checks if a generated token ID is an EOS token according to the loaded HuggingFace tokenizer.
pub fn is_eos_token(tok: Option<&EdgeTokenizer>, id: i64) -> bool {
    if id < 0 {
        return false;
    }
    tok.is_some_and(|t| t.is_eos(id as u32))
}

// ---------------------------------------------------------------------------
// RAII Temp-File Cleanup & Full-Buffer Chunked Checksum
// ---------------------------------------------------------------------------

/// RAII guard that unlinks a temporary file on drop (covering early `?` errors and panic unwinds).
pub struct TempFileCleanupGuard(PathBuf);

impl TempFileCleanupGuard {
    pub fn new(path: PathBuf) -> Self {
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

const CHECKSUM_CHUNK_BYTES: usize = 64 * 1024;

#[inline]
fn mix_u64(acc: u64, word: u64) -> u64 {
    let mut z = acc ^ word.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^ (z >> 27)
}

fn update_chunk_checksum(mut h: u64, chunk: &[u8]) -> u64 {
    let mut iter = chunk.chunks_exact(8);
    for w in &mut iter {
        let v = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        h = mix_u64(h, v);
    }
    let rem = iter.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        h = mix_u64(h, u64::from_le_bytes(tail) ^ ((rem.len() as u64) << 56));
    }
    h
}

/// Computes a full-buffer chunked checksum across every 64 KiB chunk of `data` (catching any
/// single-bit flip anywhere in the buffer).
pub fn compute_buffer_chunked_checksum(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ (data.len() as u64);
    for (chunk_idx, chunk) in data.chunks(CHECKSUM_CHUNK_BYTES).enumerate() {
        let ch = update_chunk_checksum(0x1000_0000_01B3_u64 ^ (chunk_idx as u64), chunk);
        h = mix_u64(h, ch);
    }
    h
}

/// Incremental O(1)-memory streaming 64 KiB chunked checksum (zero heap allocation).
#[derive(Debug, Clone)]
pub struct StreamChunkedChecksum {
    overall: u64,
    chunk_idx: u64,
    chunk_pos: usize,
    chunk_hash: u64,
    word_buf: [u8; 8],
    word_len: usize,
    total_bytes: u64,
}

impl Default for StreamChunkedChecksum {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamChunkedChecksum {
    pub fn new() -> Self {
        Self {
            overall: 0xCBF2_9CE4_8422_2325_u64,
            chunk_idx: 0,
            chunk_pos: 0,
            chunk_hash: 0x1000_0000_01B3_u64,
            word_buf: [0u8; 8],
            word_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);
        while !data.is_empty() {
            let chunk_rem = CHECKSUM_CHUNK_BYTES - self.chunk_pos;
            let take = data.len().min(chunk_rem);
            let mut slice = &data[..take];
            data = &data[take..];
            self.chunk_pos += take;

            if self.word_len > 0 {
                let need = 8 - self.word_len;
                let copy = slice.len().min(need);
                self.word_buf[self.word_len..self.word_len + copy].copy_from_slice(&slice[..copy]);
                self.word_len += copy;
                slice = &slice[copy..];
                if self.word_len == 8 {
                    self.chunk_hash = mix_u64(self.chunk_hash, u64::from_le_bytes(self.word_buf));
                    self.word_len = 0;
                }
            }
            let mut iter = slice.chunks_exact(8);
            for w in &mut iter {
                let v = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
                self.chunk_hash = mix_u64(self.chunk_hash, v);
            }
            let rem = iter.remainder();
            if !rem.is_empty() {
                self.word_buf[..rem.len()].copy_from_slice(rem);
                self.word_len = rem.len();
            }

            if self.chunk_pos == CHECKSUM_CHUNK_BYTES {
                self.finish_chunk();
            }
        }
    }

    fn finish_chunk(&mut self) {
        if self.word_len > 0 {
            let mut tail = [0u8; 8];
            tail[..self.word_len].copy_from_slice(&self.word_buf[..self.word_len]);
            self.chunk_hash = mix_u64(self.chunk_hash, u64::from_le_bytes(tail) ^ ((self.word_len as u64) << 56));
            self.word_len = 0;
        }
        self.overall = mix_u64(self.overall, self.chunk_hash);
        self.chunk_idx = self.chunk_idx.saturating_add(1);
        self.chunk_pos = 0;
        self.chunk_hash = 0x1000_0000_01B3_u64 ^ self.chunk_idx;
    }

    pub fn finish(mut self) -> u64 {
        if self.chunk_pos > 0 {
            self.finish_chunk();
        }
        mix_u64(self.overall, self.total_bytes)
    }
}

fn compute_file_chunked_checksum(path: &Path, expected_len: u64) -> Result<u64, String> {
    let mut f = File::open(path).map_err(|e| format!("open `{}` for checksum: {e}", path.display()))?;
    let mut buf = vec![0u8; CHECKSUM_CHUNK_BYTES];
    let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ expected_len;
    let mut chunk_idx = 0u64;
    let mut total_read = 0u64;
    loop {
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = f.read(&mut buf[filled..]).map_err(|e| format!("read `{}` for checksum: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        let ch = update_chunk_checksum(0x1000_0000_01B3_u64 ^ chunk_idx, &buf[..filled]);
        h = mix_u64(h, ch);
        total_read = total_read.saturating_add(filled as u64);
        chunk_idx += 1;
    }
    if total_read < expected_len {
        return Err(format!(
            "spilled file `{}` truncated: read {total_read} B < expected {expected_len} B",
            path.display()
        ));
    }
    Ok(h)
}

/// Exercises zero-double-buffer `SpillCost` `O_DIRECT` spill/restore on a live engine's `PagedTokens`
/// backing with RAII temp-file cleanup and full-buffer chunked checksum verification.
pub fn run_engine_spill_cost_check(
    manifest: &Manifest,
    engine: &mut Engine,
    nvme_dir: &Path,
) -> Result<serde_json::Value, String> {
    let spill_state = engine
        .protocol()
        .and_then(|p| p.kv_state.as_ref())
        .filter(|name| {
            manifest
                .states
                .get(*name)
                .is_some_and(|s| matches!(s, StateSpec::PagedTokens { backing_arena: Some(_), .. }))
        })
        .cloned()
        .or_else(|| {
            manifest.states.iter().find_map(|(name, spec)| match spec {
                StateSpec::PagedTokens { backing_arena: Some(_), .. } => Some(name.clone()),
                _ => None,
            })
        });
    let Some(state_name) = spill_state else {
        return run_standalone_spill_cost_check(nvme_dir, 64);
    };

    std::fs::create_dir_all(nvme_dir).map_err(|e| format!("create nvme_dir `{}`: {e}", nvme_dir.display()))?;
    let spill_guard =
        TempFileCleanupGuard::new(nvme_dir.join(format!("spill_cost_{}_{}.bin", state_name, std::process::id())));
    let verify_guard = TempFileCleanupGuard::new(nvme_dir.join(format!(
        "spill_cost_{}_{}_verify.bin",
        state_name,
        std::process::id()
    )));

    // Materialize/pin any lazy `PinAfterFill` `PagedTokens` host backing BEFORE sampling
    // `hwm_before` so `hwm_delta_mib` measures only spill/restore double-buffering overhead
    // rather than the one-time first-touch page fault of the backing pool itself.
    let _ = engine
        .ensure_state_backing_pinned(&state_name)
        .map_err(|e| format!("ensure_state_backing_pinned(`{state_name}`) failed: {e}"))?;

    let (_rss_before, hwm_before) = read_proc_rss_hwm_mib();
    let t_w = Instant::now();
    let written = engine
        .memory()
        .spill_state_backing_odirect(&state_name, spill_guard.path())
        .map_err(|e| format!("spill_state_backing_odirect failed: {e}"))?;
    let write_s = t_w.elapsed().as_secs_f64();

    let expected_checksum = compute_file_chunked_checksum(spill_guard.path(), written)?;

    let t_r = Instant::now();
    let restored = engine
        .memory_mut()
        .restore_state_backing_odirect(&state_name, spill_guard.path())
        .map_err(|e| format!("restore_state_backing_odirect failed: {e}"))?;
    let read_s = t_r.elapsed().as_secs_f64();
    let (_rss_after, hwm_after) = read_proc_rss_hwm_mib();

    // Verify full-buffer round-trip integrity across every chunk without raw pointer `unsafe`.
    let verified_written = engine
        .memory()
        .spill_state_backing_odirect(&state_name, verify_guard.path())
        .map_err(|e| format!("verification spill_state_backing_odirect failed: {e}"))?;
    let actual_checksum = compute_file_chunked_checksum(verify_guard.path(), verified_written)?;
    drop(verify_guard);
    drop(spill_guard);

    let exact_match = written == restored && written == verified_written && expected_checksum == actual_checksum;
    if !exact_match {
        return Err(format!(
            "SpillCost O_DIRECT engine restore checksum mismatch (written={written}, restored={restored}, expected={expected_checksum:#018x}, actual={actual_checksum:#018x})"
        ));
    }

    let write_gbps = if write_s > 0.0 { (written as f64) / (write_s * 1e9) } else { 0.0 };
    let read_gbps = if read_s > 0.0 { (restored as f64) / (read_s * 1e9) } else { 0.0 };
    let admit_fast = SpillCostParams::spill_cost_admit(
        5.0,
        written,
        write_gbps.max(1.0),
        read_gbps.max(1.0),
        DEFAULT_SPILL_COST_MIN_RATIO,
    );
    let admit_slow = SpillCostParams::spill_cost_admit(
        10_000.0,
        written,
        write_gbps.max(1.0),
        read_gbps.max(1.0),
        DEFAULT_SPILL_COST_MIN_RATIO,
    );

    Ok(serde_json::json!({
        "state": state_name,
        "bytes": written,
        "restored_bytes": restored,
        "exact_match": exact_match,
        "write_ms": round2(write_s * 1e3),
        "read_ms": round2(read_s * 1e3),
        "write_gbps": round2(write_gbps),
        "read_gbps": round2(read_gbps),
        "hwm_before_mib": round2(hwm_before),
        "hwm_after_mib": round2(hwm_after),
        "hwm_delta_mib": round2((hwm_after - hwm_before).max(0.0)),
        "zero_double_buffer": (hwm_after - hwm_before) < 64.0,
        "spill_cost_reject_5ms": !admit_fast,
        "spill_cost_admit_10s": admit_slow,
    }))
}

/// Standalone zero-double-buffer `SpillCost` `O_DIRECT` spill/restore self-test with RAII
/// temp-file cleanup and full-buffer chunked checksum verification across every chunk.
pub fn run_standalone_spill_cost_check(nvme_dir: &Path, spill_mib: u64) -> Result<serde_json::Value, String> {
    std::fs::create_dir_all(nvme_dir).map_err(|e| format!("create nvme_dir `{}`: {e}", nvme_dir.display()))?;
    let bytes = (spill_mib.max(1) * 1024 * 1024) as usize;
    let mut buf = AlignedBuf::new(bytes, 4096).map_err(|e| e.to_string())?;
    let slice = buf.as_mut_slice();
    for (i, b) in slice.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8;
    }
    let expected_checksum = compute_buffer_chunked_checksum(slice);

    let spill_guard =
        TempFileCleanupGuard::new(nvme_dir.join(format!("spill_cost_standalone_{}.bin", std::process::id())));
    let (_rss_before, hwm_before) = read_proc_rss_hwm_mib();
    let nvme = NvmeDirectEngine::new(IoEngine::Auto, 32, KEW_ALIGN_BYTES)
        .map_err(|e| format!("init NvmeDirectEngine failed: {e}"))?;

    let t_w = Instant::now();
    let written =
        spill_aligned_buf(&nvme, spill_guard.path(), &buf).map_err(|e| format!("spill_aligned_buf failed: {e}"))?;
    let write_s = t_w.elapsed().as_secs_f64();

    buf.as_mut_slice().fill(0);

    let t_r = Instant::now();
    let restored = restore_aligned_buf(&nvme, spill_guard.path(), &mut buf)
        .map_err(|e| format!("restore_aligned_buf failed: {e}"))?;
    let read_s = t_r.elapsed().as_secs_f64();
    drop(spill_guard);
    let (_rss_after, hwm_after) = read_proc_rss_hwm_mib();

    let actual_checksum = compute_buffer_chunked_checksum(buf.as_slice());
    let pattern_ok =
        buf.as_slice().iter().enumerate().all(|(i, &b)| b == ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8);
    let exact_match = actual_checksum == expected_checksum && pattern_ok;
    if !exact_match {
        return Err(format!(
            "SpillCost O_DIRECT restore content mismatch (expected checksum {expected_checksum:#018x}, got {actual_checksum:#018x})"
        ));
    }

    let write_gbps = if write_s > 0.0 { (written as f64) / (write_s * 1e9) } else { 0.0 };
    let read_gbps = if read_s > 0.0 { (restored as f64) / (read_s * 1e9) } else { 0.0 };
    let hwm_delta = (hwm_after - hwm_before).max(0.0);

    Ok(serde_json::json!({
        "status": "ok",
        "bytes": written,
        "restored_bytes": restored,
        "exact_match": exact_match,
        "write_ms": round2(write_s * 1e3),
        "read_ms": round2(read_s * 1e3),
        "write_gbps": round2(write_gbps),
        "read_gbps": round2(read_gbps),
        "hwm_before_mib": round2(hwm_before),
        "hwm_after_mib": round2(hwm_after),
        "hwm_delta_mib": round2(hwm_delta),
        "zero_double_buffer": hwm_delta < 32.0,
        "spill_cost_admit_formula_ok":
            !SpillCostParams::spill_cost_admit(1.0, written, write_gbps.max(1.0), read_gbps.max(1.0), DEFAULT_SPILL_COST_MIN_RATIO)
            && SpillCostParams::spill_cost_admit(10_000.0, written, write_gbps.max(1.0), read_gbps.max(1.0), DEFAULT_SPILL_COST_MIN_RATIO),
    }))
}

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

/// Lazily pins any `PagedTokens` state's `PinStrategy::PinAfterFill` host `backing_arena` once
/// `max_ctx_tokens` or `max_explicit_page_id` overflows its live VRAM pages (`active_pages`).
///
/// Delegates to [`Engine::ensure_paged_backings_pinned_if_overflow`] (zero `RwLock`, zero
/// `BTreeMap` lookup, and zero heap allocation on the hot path).
pub fn ensure_paged_backings_pinned_if_overflow(
    engine: &mut Engine,
    max_ctx_tokens: Option<u64>,
    max_explicit_page_id: Option<u32>,
) -> Result<(), String> {
    engine
        .ensure_paged_backings_pinned_if_overflow(max_ctx_tokens, max_explicit_page_id)
        .map_err(|e| format!("lazy pin of paged state host backing failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn build_protocol_test_manifest() -> Manifest {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "unit-test-model",
            "constants": {
                "VOCAB": 512,
                "NGRAM_W": 4,
                "POS_AXES": 3
            },
            "calib": {
                "CUSTOM_KV_RES": {
                    "role": "kv_resident_pages",
                    "dtype": "u64",
                    "default": 64,
                    "min": 8,
                    "max": 1024
                },
                "CPU_W": {
                    "role": "cpu_workers",
                    "dtype": "u32",
                    "default": 4,
                    "min": 1,
                    "max": 16
                }
            },
            "vars": {
                "t": { "role": "total_tokens", "max": 64, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 4, "graph_mode": "bucket", "buckets": [1, 2, 4] },
                "ctx": { "role": "max_context", "max": 2048, "graph_mode": "bucket", "buckets": [128, 512, 2048] }
            },
            "arenas": {
                "vram": { "tier": "vram_static" }
            },
            "states": {
                "custom_kv": {
                    "kind": "paged_tokens",
                    "arena": "vram",
                    "bytes_per_token": 64,
                    "page_tokens": 16,
                    "initial_pages": { "calib": "CUSTOM_KV_RES" }
                }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["POS_AXES", "t"] },
                "in_ngram": { "arena": "vram", "kind": "input", "fill": "ngram_ids", "dtype": "i32", "shape": ["t", "NGRAM_W"] },
                "in_temp": { "arena": "vram", "kind": "input", "fill": "temperature", "dtype": "f32", "shape": ["b"] },
                "in_top_k": { "arena": "vram", "kind": "input", "fill": "top_k", "dtype": "i32", "shape": ["b"] },
                "in_top_p": { "arena": "vram", "kind": "input", "fill": "top_p", "dtype": "f32", "shape": ["b"] },
                "in_min_p": { "arena": "vram", "kind": "input", "fill": "min_p", "dtype": "f32", "shape": ["b"] },
                "in_seed": { "arena": "vram", "kind": "input", "fill": "seed", "dtype": "i64", "shape": ["b"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "custom_owner": { "arena": "vram", "kind": "carry", "fill": "cache_slot_owner", "preserve_on_reset": true, "dtype": "i32", "shape": [8] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["t", "VOCAB"] }
            },
            "modules": {
                "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha }
            },
            "ops": {
                "op_step": {
                    "params": [
                        "in buffer<i32>",
                        "in buffer<i32>",
                        "in buffer<i32>",
                        "in buffer<f32>",
                        "in buffer<i32>",
                        "in buffer<f32>",
                        "in buffer<f32>",
                        "in buffer<i64>",
                        "in buffer<i32>",
                        "in buffer<i32>",
                        "out buffer<f32>",
                        "inout state",
                        "u32"
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "m0",
                                "entry": "k_step",
                                "grid": [{ "calib": "CPU_W" }, 1, 1],
                                "block": [32, 1, 1]
                            }
                        ]
                    }
                }
            },
            "programs": {
                "run_var": {
                    "graph": false,
                    "step": { "max_seqs": 4, "tokens_per_seq": "var" },
                    "calls": [
                        {
                            "label": "c0",
                            "op": "op_step",
                            "args": [
                                { "buf": "in_toks" },
                                { "buf": "in_pos" },
                                { "buf": "in_ngram" },
                                { "buf": "in_temp" },
                                { "buf": "in_top_k" },
                                { "buf": "in_top_p" },
                                { "buf": "in_min_p" },
                                { "buf": "in_seed" },
                                { "buf": "in_seqlens" },
                                { "buf": "custom_owner" },
                                { "buf": "out_logits" },
                                { "state": "custom_kv" },
                                { "var": "ctx" }
                            ]
                        }
                    ]
                },
                "aux_predictor": {
                    "graph": false,
                    "role": "draft",
                    "calls": [
                        {
                            "label": "d0",
                            "op": "op_step",
                            "args": [
                                { "buf": "in_toks" },
                                { "buf": "in_pos" },
                                { "buf": "in_ngram" },
                                { "buf": "in_temp" },
                                { "buf": "in_top_k" },
                                { "buf": "in_top_p" },
                                { "buf": "in_min_p" },
                                { "buf": "in_seed" },
                                { "buf": "in_seqlens" },
                                { "buf": "custom_owner" },
                                { "buf": "out_logits" },
                                { "state": "custom_kv" },
                                { "var": "ctx" }
                            ]
                        }
                    ]
                }
            }
        });
        Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse test manifest")
    }

    #[test]
    fn protocol_helpers_use_typed_roles_without_string_sniffing() {
        let m = build_protocol_test_manifest();
        let verified = verify(&m, None).expect("verify test manifest");
        let proto = Protocol::check(&verified).expect("protocol check");

        assert_eq!(calib_name_for_role(&m, Some(&proto), CalibRole::KvResidentPages), Some("CUSTOM_KV_RES"));
        assert_eq!(find_auxiliary_draft_program(&m, Some(&proto)).as_deref(), Some("aux_predictor"));
        assert_eq!(find_slot_owner_buffer(&m, Some(&proto)).as_deref(), Some("custom_owner"));
        assert_eq!(kv_page_tokens(&m, Some(&proto)), 16);
        assert_eq!(manifest_vocab_size(&m, Some(&proto), &BTreeMap::new()), Some(512));
        assert!(is_variable_token_program(&m, Some(&proto), "run_var"));
        assert!(!is_variable_token_program(&m, Some(&proto), "aux_predictor"));

        // Graph-safe default snaps Bucket vars; eager program preserves exact value.
        let vars_graph = build_step_vars(&m, 8, 2, 200);
        assert_eq!(vars_graph["t"], 8);
        assert_eq!(vars_graph["b"], 2);
        assert_eq!(vars_graph["ctx"], 512, "MaxContext must snap up to next bucket in graph mode");

        let vars_eager = build_step_vars_for_program(&m, Some(&proto), Some("run_var"), 8, 2, 200);
        assert_eq!(vars_eager["ctx"], 200, "eager graph:false program must keep exact MaxContext");

        // Clamped `cpu_threads_override` propagates into resolved_calib BEFORE allocation.
        let (calib_clamped, clamped_threads) =
            resolve_calib_with_cli_overrides(&m, None, Some(64), Some(128), None).expect("calib override");
        assert_eq!(clamped_threads, Some(16), "must clamp cpu_threads to calib.max=16");
        assert_eq!(calib_clamped["CPU_W"], ConstValue::Uint(16));
        assert_eq!(calib_clamped["CUSTOM_KV_RES"], ConstValue::Uint(128));
    }

    #[test]
    fn step_fill_plan_handles_2d_position_ngram_tail_and_dirty_tracking() {
        let m = build_protocol_test_manifest();
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check(&verified).expect("proto");
        let mut bufs: BTreeMap<String, Vec<u8>> = [
            ("in_toks", 64),
            ("in_pos", 128),
            ("in_ngram", 128),
            ("in_temp", 16),
            ("in_top_k", 16),
            ("in_top_p", 16),
            ("in_min_p", 16),
            ("in_seed", 16),
            ("in_seqlens", 32),
            ("custom_owner", 32),
            ("out_logits", 4096),
        ]
        .into_iter()
        .map(|(k, sz)| (k.to_string(), vec![0u8; sz]))
        .collect();
        bufs.get_mut("custom_owner").unwrap()[0] = 0xAB;

        let sizes: BTreeMap<String, u64> = bufs.iter().map(|(k, v)| (k.clone(), v.len() as u64)).collect();
        let mut plan = StepFillPlan::from_sizes(&m, Some(&proto), |name| sizes.get(name).copied());
        assert_eq!(plan.ngram_width(), 4);

        let history = vec![10, 20, 30, 40, 50];
        let sampling =
            SamplingParams { temperature: 0.7, top_k: 10, top_p: 0.9, min_p: 0.125, seed: 7, ..Default::default() };

        let mut writes_step1 = Vec::new();
        plan.stage_with_writer(
            |name, raw| {
                writes_step1.push(name.to_string());
                let slot = bufs.get_mut(name).ok_or_else(|| format!("missing `{name}`"))?;
                slot[..raw.len()].copy_from_slice(raw);
                Ok(())
            },
            &[40, 50],
            &[3, 4],
            5,
            1,
            2,
            HistoryTail::tail_with_extra(&history[..4], &[50], plan.ngram_width()),
            sampling,
        )
        .expect("stage 1");

        // 2D Position [3, 2]: [3, 4, 3, 4, 3, 4]
        let pos_vals: Vec<i32> =
            bufs["in_pos"][..24].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(pos_vals, vec![3, 4, 3, 4, 3, 4]);

        // NgramIds width 4 for positions 3 and 4 via zero-copy `HistoryTail`:
        let ngram_vals: Vec<i32> =
            bufs["in_ngram"][..32].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(ngram_vals, vec![10, 20, 30, 40, 20, 30, 40, 50]);

        let min_p = f32::from_le_bytes(bufs["in_min_p"][..4].try_into().unwrap());
        assert!((min_p - 0.125).abs() < 1e-6);
        assert_eq!(bufs["custom_owner"][0], 0xAB, "CacheSlotOwner carry buffer must not be overwritten");

        // Step 2 with unchanged scalar fills MUST skip `in_temp`, `in_top_k`, `in_top_p`, `in_min_p`, `in_seed`!
        let mut writes_step2 = Vec::new();
        plan.stage_with_writer(
            |name, raw| {
                writes_step2.push(name.to_string());
                bufs.get_mut(name).unwrap()[..raw.len()].copy_from_slice(raw);
                Ok(())
            },
            &[50],
            &[4],
            5,
            1,
            1,
            HistoryTail::tail_with_extra(&history[..4], &[50], plan.ngram_width()),
            sampling,
        )
        .expect("stage 2");
        assert!(!writes_step2.iter().any(|n| n == "in_temp"), "unchanged temperature must be skipped");
        assert!(!writes_step2.iter().any(|n| n == "in_seed"), "unchanged seed must be skipped");
        assert!(writes_step2.iter().any(|n| n == "in_toks"), "dynamic tokens must always be staged");

        // After `invalidate_cache()` (e.g. post-reset), scalar fills are re-staged cleanly.
        plan.invalidate_cache();
        let mut writes_step3 = Vec::new();
        plan.stage_with_writer(
            |name, _| {
                writes_step3.push(name.to_string());
                Ok(())
            },
            &[50],
            &[4],
            5,
            1,
            1,
            HistoryTail::from_full(&history),
            sampling,
        )
        .expect("stage 3");
        assert!(writes_step3.iter().any(|n| n == "in_temp"));
        assert!(writes_step3.iter().any(|n| n == "in_seed"));
    }

    #[test]
    fn program_supports_device_sampling_checks_seed_penalties_and_fails_closed() {
        let m = build_protocol_test_manifest();
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check(&verified).expect("proto");

        // All 5 sampling fills read unconditionally -> stochastic sampling supported on device.
        let stoch =
            SamplingParams { temperature: 0.8, top_k: 20, top_p: 0.9, min_p: 0.05, seed: 7, ..Default::default() };
        assert_eq!(program_supports_device_sampling(&m, Some(&proto), "run_var", stoch, false), Ok(true));

        // Penalties / min_tokens / logprobs require CPU logits fallback (`Ok(false)` when fallback exists,
        // `Err` fail-closed when `!has_logits_fallback`!).
        let penalized = SamplingParams { temperature: 0.8, presence_penalty: 0.5, ..Default::default() };
        assert_eq!(program_supports_device_sampling(&m, Some(&proto), "run_var", penalized, true), Ok(false));
        assert!(program_supports_device_sampling(&m, Some(&proto), "run_var", penalized, false).is_err());

        let with_lp = SamplingParams { temperature: 0.0, logprobs: true, top_logprobs: 5, ..Default::default() };
        assert_eq!(program_supports_device_sampling(&m, Some(&proto), "run_var", with_lp, true), Ok(false));
        assert!(program_supports_device_sampling(&m, Some(&proto), "run_var", with_lp, false).is_err());

        let with_min_tok = SamplingParams { temperature: 0.0, min_tokens: 4, ..Default::default() };
        assert_eq!(program_supports_device_sampling(&m, Some(&proto), "run_var", with_min_tok, true), Ok(false));
        assert!(program_supports_device_sampling(&m, Some(&proto), "run_var", with_min_tok, false).is_err());
    }

    #[test]
    fn read_logits_last_row_copies_only_last_row_via_copy_d2h_offset() {
        // Verify `live_rows = 64` (max `t` in test manifest) issues ONE offset read
        // of `row_bytes = 512 * 4 = 2048` at `63 * 2048`, never touching rows `0..63`.
        let m = build_protocol_test_manifest();
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check(&verified).expect("proto");
        let row_bytes = 512 * 4;
        let live_rows = 64;
        let expected_offset = (live_rows - 1) * row_bytes;
        let payload = vec![0x5Au8; row_bytes];
        let mut recorded_calls = Vec::new();

        let mut out = Vec::new();
        read_logits_last_row_with_reader(
            &m,
            Some(&proto),
            &BTreeMap::new(),
            "out_logits",
            live_rows * row_bytes,
            live_rows,
            &mut out,
            |byte_offset, dst| {
                recorded_calls.push((byte_offset, dst.len()));
                dst.copy_from_slice(&payload);
                Ok(())
            },
        )
        .expect("offset read");
        assert_eq!(out, payload);
        assert_eq!(recorded_calls, vec![(expected_offset, row_bytes)]);

        // Reusing `out` on a second read performs zero capacity reallocation.
        let cap_before = out.capacity();
        read_logits_last_row_with_reader(
            &m,
            Some(&proto),
            &BTreeMap::new(),
            "out_logits",
            live_rows * row_bytes,
            1,
            &mut out,
            |byte_offset, dst| {
                assert_eq!(byte_offset, 0);
                assert_eq!(dst.len(), row_bytes);
                dst.fill(0x33);
                Ok(())
            },
        )
        .expect("reuse read");
        assert_eq!(out.capacity(), cap_before);
        assert!(out.iter().all(|&b| b == 0x33));
    }

    #[test]
    fn temp_file_guard_and_chunked_checksum_detect_errors_and_interior_bit_flips() {
        // RAII guard unlinks on early error / drop.
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("kaze-edge-spill-guard-{}-{id}.bin", std::process::id()));
        {
            let guard = TempFileCleanupGuard::new(path.clone());
            std::fs::write(guard.path(), b"temp data").expect("write temp");
            assert!(path.exists());
        }
        assert!(!path.exists(), "TempFileCleanupGuard must unlink file on drop");

        // Full-buffer chunked checksum catches a 1-bit flip in the interior of a multi-chunk buffer.
        let mut buf = vec![0xA5u8; CHECKSUM_CHUNK_BYTES * 4 + 123];
        let h0 = compute_buffer_chunked_checksum(&buf);
        let mid = buf.len() / 2;
        buf[mid] ^= 0x01;
        let h1 = compute_buffer_chunked_checksum(&buf);
        assert_ne!(h0, h1, "interior 1-bit flip must change full-buffer chunked checksum");
    }

    #[test]
    fn parse_after_hooks_validates_syntax_and_buffer_existence() {
        let m = build_protocol_test_manifest();
        let ok = parse_after_hooks(&["c0:out_logits,c1:in_toks".to_string()], &m, "--after").expect("valid hooks");
        assert_eq!(ok, vec![("c0".into(), "out_logits".into()), ("c1".into(), "in_toks".into())]);

        assert!(parse_after_hooks(&["missing_colon".to_string()], &m, "--after").is_err());
        assert!(parse_after_hooks(&[":out_logits".to_string()], &m, "--after").is_err());
        assert!(parse_after_hooks(&["c0:".to_string()], &m, "--after").is_err());
        assert!(parse_after_hooks(&["c0:nonexistent_buf".to_string()], &m, "--after").is_err());
    }

    #[test]
    fn explicit_tokenizer_file_loads_sibling_eos_metadata_and_chat_omits_extra_bos() {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kaze-edge-cli-tok-test-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
                "special_tokens": {
                    "<bos>": {"id": "<bos>", "ids": [0], "tokens": ["<bos>"]}
                }
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<bos>": 0,
                    "<eos>": 1,
                    "hello": 2,
                    "<|im_start|>user": 3,
                    "hello<|im_end|>": 4,
                    "<|im_start|>assistant": 5
                },
                "unk_token": "<eos>"
            }
        });
        let tok_file = dir.join("tokenizer.json");
        std::fs::write(&tok_file, serde_json::to_string(&tok_json).unwrap()).expect("write tokenizer.json");
        std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 1, "bos_token_id": 0}"#)
            .expect("write generation_config.json");

        let (tok_opt, renderer_opt) = load_tokenizer_and_chat(Some(&tok_file), None).expect("load tokenizer file");
        let tok = tok_opt.expect("tokenizer loaded");
        assert!(tok.is_eos(1), "explicit --tokenizer <file> must load sibling generation_config.json EOS IDs");
        assert_eq!(tok.bos_token_id(), Some(0));

        let raw_ids =
            encode_prompt_tokens(Some(&tok), renderer_opt.as_deref(), None, Some("hello"), false, None, false)
                .expect("encode raw");
        assert_eq!(raw_ids, vec![0, 2]);

        let chat_ids =
            encode_prompt_tokens(Some(&tok), renderer_opt.as_deref(), None, Some("hello"), true, None, false)
                .expect("encode chat");
        assert_ne!(chat_ids.first().copied(), Some(0), "chat rendering must not double-emit BOS");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ragged_batch_staging_3d_mrope_vlm_fills_and_multi_row_logits_work() {
        // Sub-byte element capacity arithmetic (`Fp4E2m1`, `I4`, `U4`).
        assert_eq!(dtype_elems_for_bytes(DType::Fp4E2m1, 8), 16);
        assert_eq!(dtype_elems_for_bytes(DType::I4, 5), 10);
        assert_eq!(dtype_elems_for_bytes(DType::U4, 1), 2);
        assert_eq!(dtype_elems_for_bytes(DType::Bf16, 10), 5);

        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "ragged-vlm-test",
            "constants": { "VOCAB": 64, "NGRAM_W": 2, "POS_AXES": 3, "MAX_PAGES": 4 },
            "vars": {
                "t": { "role": "total_tokens", "max": 32, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 4, "graph_mode": "bucket", "buckets": [1, 2, 4] },
                "ctx": { "role": "max_context", "max": 256, "graph_mode": "bucket", "buckets": [64, 256] },
                "nm": { "role": "num_media", "max": 4, "graph_mode": "dynamic" },
                "mt": { "role": "media_tokens", "max": 16, "graph_mode": "dynamic" }
            },
            "arenas": { "vram": { "tier": "vram_static" } },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["POS_AXES", "t"] },
                "in_valid": { "arena": "vram", "kind": "input", "fill": "valid", "dtype": "i32", "shape": ["t"] },
                "in_slot": { "arena": "vram", "kind": "input", "fill": "slot", "dtype": "i32", "shape": ["b"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "in_cu": { "arena": "vram", "kind": "input", "fill": "cu_seqlens", "dtype": "i32", "shape": [5] },
                "in_pt": { "arena": "vram", "kind": "input", "fill": "page_table", "dtype": "u32", "shape": ["b", "MAX_PAGES"] },
                "in_lt": { "arena": "vram", "kind": "input", "fill": "line_table", "dtype": "i32", "shape": ["b"] },
                "in_t2s": { "arena": "vram", "kind": "input", "fill": "token_to_seq", "dtype": "i32", "shape": ["t"] },
                "in_ngram": { "arena": "vram", "kind": "input", "fill": "ngram_ids", "dtype": "i32", "shape": ["t", "NGRAM_W"] },
                "in_temp": { "arena": "vram", "kind": "input", "fill": "temperature", "dtype": "f32", "shape": ["b"] },
                "in_topk": { "arena": "vram", "kind": "input", "fill": "top_k", "dtype": "i32", "shape": ["b"] },
                "in_topp": { "arena": "vram", "kind": "input", "fill": "top_p", "dtype": "f32", "shape": ["b"] },
                "in_minp": { "arena": "vram", "kind": "input", "fill": "min_p", "dtype": "f32", "shape": ["b"] },
                "in_seed": { "arena": "vram", "kind": "input", "fill": "seed", "dtype": "i64", "shape": ["b"] },
                "in_pix": { "arena": "vram", "kind": "input", "fill": "media_pixels", "dtype": "u8", "shape": [64] },
                "in_grid": { "arena": "vram", "kind": "input", "fill": "media_grid", "dtype": "i32", "shape": ["nm", 3] },
                "in_mmask": { "arena": "vram", "kind": "input", "fill": "media_mask", "dtype": "u8", "shape": ["t"] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["b", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_step": {
                    "params": [
                        "in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "in buffer<i32>",
                        "in buffer<i32>", "in buffer<i32>", "in buffer<u32>", "in buffer<i32>",
                        "in buffer<i32>", "in buffer<i32>", "in buffer<f32>", "in buffer<i32>",
                        "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<u8>",
                        "out buffer<f32>", "u32"
                    ],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                },
                "op_vision": {
                    "params": ["in buffer<u8>", "in buffer<i32>", "out buffer<f32>", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "kv", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [{
                        "label": "c0",
                        "op": "op_step",
                        "args": [
                            { "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_valid" }, { "buf": "in_slot" },
                            { "buf": "in_seqlens" }, { "buf": "in_cu" }, { "buf": "in_pt" }, { "buf": "in_lt" },
                            { "buf": "in_t2s" }, { "buf": "in_ngram" }, { "buf": "in_temp" }, { "buf": "in_topk" },
                            { "buf": "in_topp" }, { "buf": "in_minp" }, { "buf": "in_seed" }, { "buf": "in_mmask" },
                            { "buf": "out_logits" }, { "var": "ctx" }
                        ]
                    }]
                },
                "vision": {
                    "graph": false,
                    "role": "encode_vision",
                    "calls": [{ "label": "v0", "op": "op_vision", "args": [{ "buf": "in_pix" }, { "buf": "in_grid" }, { "buf": "out_logits" }, { "var": "mt" }] }]
                }
            }
        });
        let m = Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse manifest");
        let verified = verify(&m, None).expect("verify manifest");
        let proto = Protocol::check(&verified).expect("proto");
        assert_eq!(proto.logits_layout, Some(LogitsLayout::PerSeqLastToken));
        assert!(proto.per_seq_sampling);

        let vvars = build_vision_vars(&m, Some(&proto), Some("vision"), 2, 12);
        assert_eq!(vvars["nm"], 2);
        assert_eq!(vvars["mt"], 12);

        let mut bufs: BTreeMap<String, Vec<u8>> = [
            ("in_toks", 128),
            ("in_pos", 384),
            ("in_valid", 128),
            ("in_slot", 16),
            ("in_seqlens", 16),
            ("in_cu", 20),
            ("in_pt", 64),
            ("in_lt", 16),
            ("in_t2s", 128),
            ("in_ngram", 256),
            ("in_temp", 16),
            ("in_topk", 16),
            ("in_topp", 16),
            ("in_minp", 16),
            ("in_seed", 32),
            ("in_pix", 64),
            ("in_grid", 48),
            ("in_mmask", 32),
            ("out_logits", 4 * 64 * 4),
        ]
        .into_iter()
        .map(|(k, sz)| (k.to_string(), vec![0u8; sz]))
        .collect();
        let sizes: BTreeMap<String, u64> = bufs.iter().map(|(k, v)| (k.clone(), v.len() as u64)).collect();
        let mut plan = StepFillPlan::from_sizes(&m, Some(&proto), |name| sizes.get(name).copied());
        assert_eq!(plan.position_axes(), 3);

        let h0 = [10i64, 11, 12];
        let h1 = [20i64, 21];
        let h2 = [30i64, 31, 32, 33];
        let histories = [HistoryTail::from_full(&h0), HistoryTail::from_full(&h1), HistoryTail::from_full(&h2)];
        let samplings = [
            SamplingParams { temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, seed: 100, ..Default::default() },
            SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.9, min_p: 0.05, seed: 200, ..Default::default() },
            SamplingParams { temperature: 1.2, top_k: 50, top_p: 0.95, min_p: 0.1, seed: 300, ..Default::default() },
        ];
        let pt0 = [0u32, 1];
        let pt1 = [0u32, 5, 6];
        let pt2 = [7u32];
        let pts: [&[u32]; 3] = [&pt0, &pt1, &pt2];
        let pos3d = [[2i32, 10, 20], [1, 11, 21], [3, 12, 22]];
        let pix = [0xAAu8, 0xBB, 0xCC, 0xDD];
        let grid = [1i32, 2, 2, 1, 1, 3];
        let mmask = [0u8, 1, 0];

        let ragged = RaggedBatchFills {
            tokens: &[12, 21, 33],
            positions: &[2, 1, 3],
            positions_3d: Some(&pos3d),
            slots: &[1, 3, 2],
            seq_lens: &[3, 2, 4],
            cu_seqlens: &[0, 1, 2, 3],
            valid_mask: &[1, 1, 0],
            page_tables: &pts,
            line_tables: &[1, 3, 2],
            token_to_seq: &[0, 1, 2],
            histories: &histories,
            samplings: &samplings,
            media_pixels: Some(&pix),
            media_grid: Some(&grid),
            media_mask: Some(&mmask),
        };
        plan.stage_ragged_batch_with_writer(
            |name, data| {
                bufs.get_mut(name).unwrap()[..data.len()].copy_from_slice(data);
                Ok(())
            },
            &ragged,
        )
        .expect("stage ragged");

        // 2D axis-major `[3, 3]` 3D mRoPE: [T0, T1, T2, H0, H1, H2, W0, W1, W2]
        let pos_vals: Vec<i32> =
            bufs["in_pos"][..36].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(pos_vals, vec![2, 1, 3, 10, 11, 12, 20, 21, 22]);

        let slot_vals: Vec<i32> =
            bufs["in_slot"][..12].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(slot_vals, vec![1, 3, 2]);
        let pt_vals: Vec<u32> =
            bufs["in_pt"][..48].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(pt_vals, vec![0, 1, 0, 0, 0, 5, 6, 0, 7, 0, 0, 0]);
        let ngram_vals: Vec<i32> =
            bufs["in_ngram"][..24].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(ngram_vals, vec![11, 12, 20, 21, 32, 33]);
        let temp_vals: Vec<f32> =
            bufs["in_temp"][..12].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(temp_vals, vec![0.0, 0.7, 1.2]);
        assert_eq!(&bufs["in_pix"][..4], &pix);
        let grid_vals: Vec<i32> =
            bufs["in_grid"][..24].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(grid_vals, vec![1, 2, 2, 1, 1, 3]);
        assert_eq!(&bufs["in_mmask"][..3], &[0, 1, 0]);

        // Also verify `[T, 3]` token-major 2D Position layout stages `[T0, H0, W0, T1, H1, W1, ...]`.
        let mut m_tm = m.clone();
        m_tm.buffers.get_mut("in_pos").unwrap().shape = vec![Dim::Ident("t".into()), Dim::Const(3)];
        let mut plan_tm = StepFillPlan::from_sizes(&m_tm, None, |name| sizes.get(name).copied());
        let mut tm_pos_bytes = Vec::new();
        plan_tm
            .stage_ragged_batch_with_writer(
                |name, data| {
                    if name == "in_pos" {
                        tm_pos_bytes = data.to_vec();
                    }
                    Ok(())
                },
                &ragged,
            )
            .expect("stage token-major");
        let tm_vals: Vec<i32> =
            tm_pos_bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(tm_vals, vec![2, 10, 20, 1, 11, 21, 3, 12, 22]);

        // Multi-row logits readback across `PerSeqLastToken` and fail-closed `SingleRow`.
        let row_bytes = 64 * 4;
        let mut out_rows = vec![Vec::new(); 3];
        let mut read_offsets = Vec::new();
        read_logits_rows_with_reader(
            &m,
            Some(&proto),
            &BTreeMap::new(),
            "out_logits",
            4 * row_bytes,
            LogitsLayout::PerSeqLastToken,
            &[0, 2, 3],
            &mut out_rows,
            |off, dst| {
                read_offsets.push((off, dst.len()));
                dst.fill((off / row_bytes) as u8 + 1);
                Ok(())
            },
        )
        .expect("multi-row logits");
        assert_eq!(read_offsets, vec![(0, row_bytes), (2 * row_bytes, row_bytes), (3 * row_bytes, row_bytes)]);
        assert!(out_rows[0].iter().all(|&b| b == 1));
        assert!(out_rows[1].iter().all(|&b| b == 3));
        assert!(out_rows[2].iter().all(|&b| b == 4));

        // `SingleRow` rejects `row_indices.len() > 1` fail-closed.
        assert!(read_logits_rows_with_reader(
            &m,
            Some(&proto),
            &BTreeMap::new(),
            "out_logits",
            row_bytes,
            LogitsLayout::SingleRow,
            &[0, 1],
            &mut out_rows[..2],
            |_, _| Ok(()),
        )
        .is_err());
    }

    #[test]
    fn elastic_cli_vmm_controller_slides_short_long_short_and_caps_dram_backed() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let chunk = 2 * MIB;

        // 1. Model whose `expert_cache` fits 100% at startup (15.5 GiB experts + 420 MiB initial KV
        //    inside 16 GiB VMM pool, DRAM-backed KV up to 4 GiB, `expert_cache_min = 12 GiB`).
        let cfg = VmmLedgerConfig {
            total_vmm_bytes: 16 * GIB,
            chunk_bytes: chunk,
            expert_cache_min_bytes: 12 * GIB,
            expert_cache_max_bytes: Some(15 * GIB + 512 * MIB),
            kv_min_bytes: 64 * MIB,
            kv_initial_bytes: Some(420 * MIB),
            kv_max_bytes: Some(4 * GIB),
            kv_has_dram_backing: true,
            gdn_min_bytes: 0,
            gdn_initial_bytes: None,
            gdn_max_bytes: None,
            gdn_has_dram_backing: false,
            kv_state_name: Some("kv_cache".into()),
            gdn_state_name: None,
            expert_cache_state_name: Some("expert_cache".into()),
            shrink_tail_first: true,
            ..VmmLedgerConfig::default()
        };
        let mut ctrl = ElasticCliVmmController::from_config(cfg, 16, 256 * 1024, 0, Some(15 * GIB + 512 * MIB), 32_768)
            .expect("controller init");
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 420 * MIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 15 * GIB + 512 * MIB);

        // Short 4K scenario (256 pages = 64 MiB <= 420 MiB): 0 redundant resize ops since experts are at 100%!
        let (short_acts, short_pol) = ctrl.plan_for_tokens(4096, 1).expect("4K plan");
        assert!(short_acts.is_empty(), "4K must not churn VMM when experts are already at 100%: {short_acts:?}");
        assert!(short_pol.is_none());

        // Long 128K scenario (8192 pages * 256 KiB = 2 GiB KV): MUST shrink expert_cache BEFORE growing kv_cache!
        let (long_acts, long_pol) = ctrl.plan_for_tokens(131_072, 1).expect("128K plan");
        assert!(!long_acts.is_empty());
        assert!(
            matches!(
                &long_acts[0],
                VmmResizeAction::ShrinkState { state_name, shrink_tail_first: true, .. } if state_name == "expert_cache"
            ),
            "ShrinkState(expert_cache) MUST precede GrowState(kv_cache): {long_acts:?}"
        );
        assert!(
            long_acts
                .iter()
                .any(|a| matches!(a, VmmResizeAction::GrowState { state_name, target_bytes, .. } if state_name == "kv_cache" && *target_bytes == 2 * GIB)),
            "kv_cache must grow to 2 GiB for 128K context: {long_acts:?}"
        );
        assert!(long_pol.is_some(), "expert_cache residency drop must emit updated OffloadPolicy");
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 2 * GIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 14 * GIB);

        // Ultra-long 512K scenario (8 GiB raw KV > 4 GiB max / 4 GiB headroom) with `kv_has_dram_backing = true`:
        // gracefully clamps to max available VRAM (4 GiB) while preserving `expert_cache >= 12 GiB`!
        let (_ultra_acts, _) = ctrl.plan_for_tokens(524_288, 1).expect("512K DRAM-backed clamp must not error");
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 4 * GIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 12 * GIB);

        // Returning to 4K scenario shrinks kv_cache back to 420 MiB and restores 100% expert_cache!
        let (back_acts, back_pol) = ctrl.plan_for_tokens(4096, 1).expect("return 4K plan");
        assert!(
            matches!(&back_acts[0], VmmResizeAction::ShrinkState { state_name, .. } if state_name == "kv_cache"),
            "ShrinkState(kv_cache) MUST precede GrowState(expert_cache): {back_acts:?}"
        );
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 420 * MIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 15 * GIB + 512 * MIB);
        assert!(back_pol.is_some());

        // 2. Large MoE whose experts exceed VRAM (`expert_cache_max = 32 GiB > 16 GiB`):
        //    4K scenario shrinks KV from initial 420 MiB down to `kv_min` (64 MiB) to maximize expert VRAM!
        let big_moe_cfg = VmmLedgerConfig {
            total_vmm_bytes: 16 * GIB,
            chunk_bytes: chunk,
            expert_cache_min_bytes: 8 * GIB,
            expert_cache_max_bytes: Some(32 * GIB),
            kv_min_bytes: 64 * MIB,
            kv_initial_bytes: Some(420 * MIB),
            kv_max_bytes: Some(4 * GIB),
            kv_has_dram_backing: true,
            kv_state_name: Some("kv_cache".into()),
            expert_cache_state_name: Some("expert_cache".into()),
            ..VmmLedgerConfig::default()
        };
        let mut big_ctrl =
            ElasticCliVmmController::from_config(big_moe_cfg, 16, 256 * 1024, 0, Some(32 * GIB), 32_768).unwrap();
        let (moe_acts, _) = big_ctrl.plan_for_tokens(4096, 1).expect("big MoE 4K");
        assert!(!moe_acts.is_empty());
        assert_eq!(big_ctrl.ledger().kv_mapped_bytes(), 64 * MIB);
        assert_eq!(big_ctrl.ledger().expert_mapped_bytes(), 16 * GIB - 64 * MIB);
    }

    #[test]
    fn elastic_cli_vmm_controller_preserve_expert_cache_waterfall() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let chunk = 2 * MIB;

        // 16 GiB VMM pool, 15 GiB experts (100% fits with 1 GiB slack for KV), 4 GiB DRAM KV backing.
        let cfg = VmmLedgerConfig {
            total_vmm_bytes: 16 * GIB,
            chunk_bytes: chunk,
            expert_cache_min_bytes: 8 * GIB,
            expert_cache_max_bytes: Some(15 * GIB),
            kv_min_bytes: 64 * MIB,
            kv_initial_bytes: Some(256 * MIB),
            kv_max_bytes: Some(6 * GIB),
            kv_has_dram_backing: true,
            kv_backing_bytes: 4 * GIB,
            preserve_expert_cache_before_kv_grow: true,
            kv_state_name: Some("kv_cache".into()),
            gdn_state_name: None,
            expert_cache_state_name: Some("expert_cache".into()),
            shrink_tail_first: true,
            ..VmmLedgerConfig::default()
        };
        let mut ctrl =
            ElasticCliVmmController::from_config(cfg, 16, 256 * 1024, 0, Some(15 * GIB), 32_768).expect("init");
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 256 * MIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 15 * GIB);

        // Tier 1 + Tier 2: 256K context needs 4 GiB KV <= 1 GiB slack + 4 GiB DRAM backing.
        // Must grow KV only into the 1 GiB slack and keep 100% (15 GiB) of expert_cache intact!
        let (acts_256k, pol_256k) = ctrl.plan_for_tokens(262_144, 1).expect("256K Tier 1+2");
        assert!(!acts_256k.is_empty());
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), GIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 15 * GIB);
        assert!(pol_256k.is_none() || ctrl.ledger().expert_residency_ratio(Some(15 * GIB)) == Some(1.0));

        // Tier 3 emergency borrow: 384K context needs 6 GiB KV > 1 GiB slack + 4 GiB DRAM backing.
        // Must borrow ONLY 1 GiB from expert_cache (kv=2 GiB + 4 GiB backing = 6 GiB, experts=14 GiB).
        let (acts_384k, _) = ctrl.plan_for_tokens(393_216, 1).expect("384K Tier 3");
        assert!(!acts_384k.is_empty());
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 2 * GIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 14 * GIB);

        // Returning to short 4K context shrinks KV back to 256 MiB and restores 100% expert_cache!
        let (acts_4k, _) = ctrl.plan_for_tokens(4096, 1).expect("return 4K");
        assert!(!acts_4k.is_empty());
        assert_eq!(ctrl.ledger().kv_mapped_bytes(), 256 * MIB);
        assert_eq!(ctrl.ledger().expert_mapped_bytes(), 15 * GIB);
    }

    #[test]
    fn spec_decode_ragged_staging_updates_page_table_slot_and_multislot_gate() {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "spec-ragged-stage-test",
            "constants": { "MAX_PAGES": 8 },
            "vars": {
                "t": { "role": "total_tokens", "max": 64, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 4, "graph_mode": "bucket", "buckets": [1, 4] },
                "ctx": { "role": "max_context", "max": 128, "graph_mode": "bucket", "buckets": [128] }
            },
            "arenas": { "vram": { "tier": "vram_static" } },
            "states": {
                "kv": { "kind": "paged_tokens", "arena": "vram", "bytes_per_token": 64, "page_tokens": 16, "initial_pages": 8 },
                "rec": { "kind": "per_seq", "arena": "vram", "bytes_per_seq": 64, "initial_seqs": 4, "max_seqs": 4 }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
                "in_slot": { "arena": "vram", "kind": "input", "fill": "slot", "dtype": "i32", "shape": ["b"] },
                "in_seqlen": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "in_cu": { "arena": "vram", "kind": "input", "fill": "cu_seqlens", "dtype": "i32", "shape": [5] },
                "in_pt": { "arena": "vram", "kind": "input", "fill": "page_table", "dtype": "u32", "shape": ["b", "MAX_PAGES"] },
                "in_lt": { "arena": "vram", "kind": "input", "fill": "line_table", "dtype": "i32", "shape": ["b"] },
                "in_ngram": { "arena": "vram", "kind": "input", "fill": "ngram_ids", "dtype": "i32", "shape": ["t", 2] },
                "out_toks": { "arena": "vram", "kind": "output", "fill": "output_tokens", "dtype": "i32", "shape": [16] },
                "out_acc": { "arena": "vram", "kind": "output", "fill": "accepted_count", "dtype": "i32", "shape": [1] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_spec_multi": {
                    "params": [
                        "in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "in buffer<i32>",
                        "in buffer<i32>", "in buffer<u32>", "in buffer<i32>", "in buffer<i32>",
                        "out buffer<i32>", "out buffer<i32>", "inout state", "inout state", "u32"
                    ],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
                },
                "op_spec_single": {
                    "params": [
                        "in buffer<i32>", "in buffer<i32>", "in buffer<i32>",
                        "in buffer<u32>", "out buffer<i32>", "out buffer<i32>",
                        "inout state", "inout state", "u32"
                    ],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [{ "label": "c0", "op": "op_spec_multi", "args": [
                        { "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_slot" }, { "buf": "in_seqlen" },
                        { "buf": "in_cu" }, { "buf": "in_pt" }, { "buf": "in_lt" }, { "buf": "in_ngram" },
                        { "buf": "out_toks" }, { "buf": "out_acc" }, { "state": "kv" }, { "state": "rec" }, { "var": "ctx" }
                    ] }]
                },
                "spec_multi": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 4 },
                    "calls": [{ "label": "c0", "op": "op_spec_multi", "args": [
                        { "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_slot" }, { "buf": "in_seqlen" },
                        { "buf": "in_cu" }, { "buf": "in_pt" }, { "buf": "in_lt" }, { "buf": "in_ngram" },
                        { "buf": "out_toks" }, { "buf": "out_acc" }, { "state": "kv" }, { "state": "rec" }, { "var": "ctx" }
                    ] }]
                },
                "spec_single": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 8 },
                    "calls": [{ "label": "c0", "op": "op_spec_single", "args": [
                        { "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlen" },
                        { "buf": "in_pt" }, { "buf": "out_toks" }, { "buf": "out_acc" },
                        { "state": "kv" }, { "state": "rec" }, { "var": "ctx" }
                    ] }]
                }
            }
        });
        let m = Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse manifest");
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check(&verified).expect("proto");
        let mut plan = StepFillPlan::from_sizes(&m, Some(&proto), |name| match name {
            "in_toks" | "in_pos" => Some(64 * 4),
            "in_slot" | "in_seqlen" | "in_lt" => Some(4 * 4),
            "in_cu" => Some(5 * 4),
            "in_pt" => Some(4 * 8 * 4),
            "in_ngram" => Some(64 * 2 * 4),
            _ => Some(64 * 4),
        });

        let step_multi = SpecDecodeStep::for_program(&m, Some(&proto), "spec_multi").expect("spec_multi");
        let step_single = SpecDecodeStep::for_program(&m, Some(&proto), "spec_single").expect("spec_single");
        assert!(step_multi.supports_multislot(&m, Some(&proto)), "spec_multi reads slot/line_table");
        assert!(!step_single.supports_multislot(&m, Some(&proto)), "spec_single omits slot/line_table");

        // Ragged staging MUST write live `page_table` (not trailing zeros!), `slot`, `line_table`,
        // mRoPE-shifted `positions`, AND logical-indexed `ngram_ids` (unaffected by `mrope_pos_delta`)!
        let mut written: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let pt = [5u32, 2, 7, 9];
        let mut hist = vec![100i64; 32];
        hist[30] = 10;
        hist[31] = 11;
        step_multi
            .stage_round_with_writer(
                &mut plan,
                |name, raw_bytes| {
                    written.insert(name.to_string(), raw_bytes.to_vec());
                    Ok(())
                },
                32,
                1,
                42,
                &hist,
                SamplingParams::default(),
                Some(SpecRoundRagged { slot_id: 3, page_table: &pt, mrope_pos_delta: 2 }),
            )
            .expect("stage ragged spec round");

        let decode_u32 = |buf: &[u8]| -> Vec<u32> {
            buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let decode_i32 = |buf: &[u8]| -> Vec<i32> {
            buf.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };

        // Compact single-row PageTable writes ONLY the 4 live entries `[5, 2, 7, 9]` (not full
        // `MAX_PAGES` zero padding) on first write, skips completely on unchanged next rounds,
        // and zeroes any shrunk tail cleanly when a shorter session follows!
        assert_eq!(decode_u32(&written["in_pt"]), vec![5, 2, 7, 9]);
        assert_eq!(plan.last_max_page_id, Some(9));
        assert_eq!(decode_i32(&written["in_slot"]), vec![3]);
        assert_eq!(decode_i32(&written["in_lt"]), vec![3]);
        assert_eq!(decode_i32(&written["in_toks"]), vec![42, 0, 0, 0]);
        assert_eq!(decode_i32(&written["in_pos"]), vec![34, 35, 36, 37]);
        assert_eq!(decode_i32(&written["in_seqlen"]), vec![33]);
        assert_eq!(decode_i32(&written["in_cu"]), vec![0, 4]);
        // Row 0 (`logical pos = 32`, width = 2) reads `(hist[31], seed_token) = (11, 42)` despite `mrope_pos_delta = 2`!
        assert_eq!(&decode_i32(&written["in_ngram"])[..2], &[11, 42]);

        // Round 2 with unchanged `page_table`, `slot_id`, `cu_seqlens`: MUST NOT rewrite
        // `in_pt`, `in_slot`, `in_lt`, or `in_cu`!
        written.clear();
        step_multi
            .stage_round_with_writer(
                &mut plan,
                |name, raw_bytes| {
                    written.insert(name.to_string(), raw_bytes.to_vec());
                    Ok(())
                },
                33,
                1,
                43,
                &hist,
                SamplingParams::default(),
                Some(SpecRoundRagged { slot_id: 3, page_table: &pt, mrope_pos_delta: 2 }),
            )
            .expect("stage cached ragged spec round");
        assert!(!written.contains_key("in_pt"), "unchanged page_table must be skipped");
        assert_eq!(plan.last_max_page_id, Some(9), "cached hit must preserve max_page_id");
        assert!(!written.contains_key("in_slot"), "unchanged slot must be skipped");
        assert!(!written.contains_key("in_lt"), "unchanged line_table must be skipped");
        assert!(!written.contains_key("in_cu"), "unchanged cu_seqlens must be skipped");
        assert!(written.contains_key("in_toks"), "dynamic tokens must always be staged");
        assert!(written.contains_key("in_pos"), "dynamic positions must always be staged");
        assert!(written.contains_key("in_seqlen"), "dynamic seq_len must always be staged");

        // Round 3 with SHRUNK page_table `[5, 2]` (len 2 < prev_hw 4): MUST zero stale tail [2..4)!
        written.clear();
        let pt_short = [5u32, 2];
        step_multi
            .stage_round_with_writer(
                &mut plan,
                |name, raw_bytes| {
                    written.insert(name.to_string(), raw_bytes.to_vec());
                    Ok(())
                },
                18,
                1,
                44,
                &hist,
                SamplingParams::default(),
                Some(SpecRoundRagged { slot_id: 3, page_table: &pt_short, mrope_pos_delta: 0 }),
            )
            .expect("stage shrunk page_table round");
        assert_eq!(decode_u32(&written["in_pt"]), vec![5, 2, 0, 0]);
        assert_eq!(plan.last_max_page_id, Some(5));

        // Round 4 with GROWN page_table `[5, 2, 8]` (len 3 > prev_hw 2): writes ONLY 3 entries!
        written.clear();
        let pt_grow = [5u32, 2, 8];
        step_multi
            .stage_round_with_writer(
                &mut plan,
                |name, raw_bytes| {
                    written.insert(name.to_string(), raw_bytes.to_vec());
                    Ok(())
                },
                34,
                1,
                45,
                &hist,
                SamplingParams::default(),
                Some(SpecRoundRagged { slot_id: 3, page_table: &pt_grow, mrope_pos_delta: 0 }),
            )
            .expect("stage grown page_table round");
        assert_eq!(decode_u32(&written["in_pt"]), vec![5, 2, 8]);
        assert_eq!(plan.last_max_page_id, Some(8));
        plan.invalidate_cache();
        assert_eq!(plan.last_max_page_id, None);
    }
}
