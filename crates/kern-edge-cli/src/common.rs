//! Shared `Protocol`-driven engine loading, pre-projected async staging (`StepFillPlan`),
//! zero-copy last-row logits reading, unified `SpecDecodeStep`, tokenizer/chat discovery,
//! RAII `SpillCost` checks, and telemetry utilities for `kern-edge-cli`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::ValueEnum;
use kern_edge_exec::{Engine, EngineOptions, ExecMemory, StepTelemetry};
use kern_edge_manifest::{
    normalize_vars, program_reads_buffer_unconditional, safetensors_sources_digest, sha256_file, verify, BufferKind,
    CalibRole, ConstValue, DType, EvalEnv, Fill, IoEngine, KewFingerprintContext, MachineConfig, Manifest, ProgramRole,
    Protocol, StateSpec, TokensPerSeq, VarRole, Verified, KEW_ALIGN_BYTES,
};
use kern_edge_mem::{
    parse_byte_size, peek_kew_derive_completed, read_proc_mem_status, restore_aligned_buf, spill_aligned_buf,
    AlignedBuf, AllocateOptions, LoadOptions, MemConfig, MemoryManager, NvmeDirectEngine, PinMode, RamBudgetLedger,
    WeightLoadStats,
};
use kern_edge_pool::{SpillCostParams, DEFAULT_SPILL_COST_MIN_RATIO};
use kern_edge_serve::{ChatRenderOptions, ChatRenderer, EdgeTokenizer};
use kern_edge_test::{write_tensor_dump, DumpIndex, TensorDumpEntry};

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

/// Probes host available (or total) RAM in bytes via `kern_edge_mem::os::probe_host_ram()`.
pub fn probe_host_available_ram_bytes() -> Option<u64> {
    kern_edge_mem::os::probe_host_ram().map(|info| info.available_bytes)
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
/// - Reports exact [`kern_edge_mem::TierBytesBreakdown`] without re-summing `FileMmapReadOnly`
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
    let alloc_opts = AllocateOptions { pin_mode: mem_pin_mode, skip_source_buffers };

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
    let ram_budget = Arc::clone(mgr.ram_budget());

    let t_init = Instant::now();
    let eng_opts = EngineOptions {
        numa_node_override: opts.numa_node_override,
        cpu_threads_override: clamped_cpu_threads,
        kv_resident_pages_override: opts.kv_resident,
        kv_backing_pages_override: opts.kv_backing_pages,
        allow_non_protocol: false,
        cpu_scratch_bytes: None,
    };
    let engine = Engine::init_with_options(verified, machine, opts.gpu, opts.kernels_dir, Box::new(mgr), eng_opts)
        .map_err(|e| e.to_string())?;
    let init_ms = t_init.elapsed().as_secs_f64() * 1e3;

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
            rss_mib: round1_mib(ws.rss_bytes).max((rss_mib_now * 10.0).round() / 10.0),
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

/// Populates runtime `vars` tailored to `prog_name` via canonical [`Protocol::build_vars_for_program`]
/// (falling back to [`kern_edge_manifest::normalize_vars`] for non-protocol manifests).
pub fn build_step_vars_for_program(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
) -> BTreeMap<String, u64> {
    if let Some(proto) = protocol {
        if let Some(pname) = prog_name {
            return proto.build_vars_for_program(pname, total_tokens, num_seqs, max_context);
        }
        return proto.build_vars_with_mode(total_tokens, num_seqs, max_context, true);
    }
    let for_graph = prog_name.and_then(|p| manifest.programs.get(p)).is_none_or(|p| p.graph);
    let mut raw = BTreeMap::new();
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
            None => {}
        }
    }
    normalize_vars(manifest, &raw, for_graph)
}

/// Populates graph-safe runtime `vars` via canonical [`kern_edge_manifest::normalize_vars`].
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
/// `kern_edge_manifest::program_writes_buffer_unconditional`).
pub fn program_writes_buffer(manifest: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    kern_edge_manifest::program_writes_buffer_unconditional(manifest, prog_name, buf_name)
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
) -> impl FnMut(usize, &str, &mut dyn ExecMemory) -> Result<(), kern_edge_exec::ExecError> + 'a {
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
                .map_err(kern_edge_exec::ExecError::Io)?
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

#[derive(Debug, Clone)]
struct FillTarget {
    name: String,
    fill: Fill,
    dtype: DType,
    cap_elems: usize,
    width: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CachedScalarFills {
    valid_n: Option<usize>,
    slot_seqs: Option<usize>,
    cu_seqlens_key: Option<(usize, usize)>,
    eff_temp_key: Option<(u32, usize)>,
    top_k_key: Option<(usize, usize)>,
    top_p_key: Option<(u32, usize)>,
    min_p_key: Option<(u32, usize)>,
    seed_key: Option<(u64, usize)>,
}

/// Pre-projected reusable staging plan over `Protocol::fills` (zero per-step `manifest.buffers`
/// `BTreeMap` rebuild, dirty-tracked scalar fills, and zero-alloc `Engine::stage_fill_async`
/// staging on `lanes[0].stream`).
#[derive(Debug, Clone)]
pub struct StepFillPlan {
    targets: Vec<FillTarget>,
    ngram_width: usize,
    cached: CachedScalarFills,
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
        let empty_calib = BTreeMap::new();
        let shape_env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: &empty_calib };
        let mut targets = Vec::new();
        let mut ngram_width = protocol.and_then(|p| p.ngram_width).unwrap_or(1).max(1);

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
            )
        };

        if let Some(proto) = protocol {
            for (&fill, fb) in &proto.fills {
                if !is_staged_input(fill) {
                    continue;
                }
                let cap_elems =
                    buf_bytes(&fb.name).map(|bytes| (bytes / fb.dtype.bytes().max(1)) as usize).unwrap_or(1).max(1);
                let width = match fill {
                    Fill::Position => {
                        if fb.shape.len() == 2 {
                            (fb.width as usize).max(1)
                        } else {
                            1
                        }
                    }
                    Fill::NgramIds => {
                        let w = proto.ngram_width.unwrap_or(fb.width as usize).max(1);
                        ngram_width = ngram_width.max(w);
                        w
                    }
                    _ => 1,
                };
                targets.push(FillTarget { name: fb.name.clone(), fill, dtype: fb.dtype, cap_elems, width });
            }
        } else {
            for (bname, bspec) in &manifest.buffers {
                let Some(fill) = bspec.fill else {
                    continue;
                };
                if !is_staged_input(fill) {
                    continue;
                }
                let cap_elems =
                    buf_bytes(bname).map(|bytes| (bytes / bspec.dtype.bytes().max(1)) as usize).unwrap_or(1).max(1);
                let width = match fill {
                    Fill::Position => {
                        if bspec.shape.len() == 2 {
                            bspec.shape[0].eval(&shape_env).unwrap_or(1).max(1) as usize
                        } else {
                            1
                        }
                    }
                    Fill::NgramIds => {
                        let w = bspec.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize;
                        ngram_width = ngram_width.max(w);
                        w
                    }
                    _ => 1,
                };
                targets.push(FillTarget { name: bname.clone(), fill, dtype: bspec.dtype, cap_elems, width });
            }
        }

        Self { targets, ngram_width, cached: CachedScalarFills::default(), scratch: Vec::with_capacity(256) }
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

    /// Clears dirty-tracked cached scalar fills (MUST be called after `Engine::reset_sequence_state`,
    /// which zeroes `Input` buffers on device/host).
    #[inline]
    pub fn invalidate_cache(&mut self) {
        self.cached = CachedScalarFills::default();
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

        for t in &self.targets {
            match t.fill {
                Fill::InputTokens => {
                    encode_ints_into(t.dtype, tokens, &mut self.scratch)?;
                    write_buf(&t.name, &self.scratch)?;
                }
                Fill::Position => {
                    self.scratch.clear();
                    let total = positions.len().saturating_mul(t.width);
                    reserve_dtype_bytes(t.dtype, total, &mut self.scratch);
                    for _ in 0..t.width {
                        for &p in positions {
                            push_int_le(t.dtype, i64::from(p), &mut self.scratch)?;
                        }
                    }
                    write_buf(&t.name, &self.scratch)?;
                }
                Fill::Valid => {
                    if self.cached.valid_n == Some(n) {
                        continue;
                    }
                    encode_int_repeat_into(t.dtype, 1, n, &mut self.scratch)?;
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.valid_n = Some(n);
                }
                Fill::Slot => {
                    let cnt = seqs.min(t.cap_elems);
                    if self.cached.slot_seqs == Some(cnt) {
                        continue;
                    }
                    self.scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, &mut self.scratch);
                    for s in 1..=(cnt as i64) {
                        push_int_le(t.dtype, s, &mut self.scratch)?;
                    }
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.slot_seqs = Some(cnt);
                }
                Fill::SeqLen => {
                    let cnt = seqs.min(t.cap_elems);
                    encode_int_repeat_into(t.dtype, i64::from(seq_len), cnt, &mut self.scratch)?;
                    write_buf(&t.name, &self.scratch)?;
                }
                Fill::CuSeqlens => {
                    let key = (seqs, rows_per_seq);
                    if self.cached.cu_seqlens_key == Some(key) {
                        continue;
                    }
                    let cnt = (seqs + 1).min(t.cap_elems);
                    self.scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, &mut self.scratch);
                    for s in 0..cnt {
                        push_int_le(t.dtype, (s * rows_per_seq) as i64, &mut self.scratch)?;
                    }
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.cu_seqlens_key = Some(key);
                }
                Fill::NgramIds => {
                    let w = t.width;
                    let w_isize = w as isize;
                    self.scratch.clear();
                    reserve_dtype_bytes(t.dtype, n.saturating_mul(w), &mut self.scratch);
                    for &p in positions {
                        let pi = p as isize;
                        for k in 0..w_isize {
                            let idx = pi + k - (w_isize - 1);
                            push_int_le(t.dtype, history.token_at(idx), &mut self.scratch)?;
                        }
                    }
                    write_buf(&t.name, &self.scratch)?;
                }
                Fill::Temperature => {
                    // Effective greedy (`temperature <= 0`, `top_k == 1`, or `top_p == 0.0`) always
                    // writes `0.0` so device samplers stay strictly greedy.
                    let eff_temp = if sampling.is_greedy() { 0.0_f32 } else { sampling.temperature };
                    let cnt = seqs.min(t.cap_elems);
                    let key = (eff_temp.to_bits(), cnt);
                    if self.cached.eff_temp_key == Some(key) {
                        continue;
                    }
                    encode_f32_repeat_into(eff_temp, cnt, &mut self.scratch);
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.eff_temp_key = Some(key);
                }
                Fill::TopK => {
                    let cnt = seqs.min(t.cap_elems);
                    let key = (sampling.top_k, cnt);
                    if self.cached.top_k_key == Some(key) {
                        continue;
                    }
                    encode_int_repeat_into(t.dtype, sampling.top_k as i64, cnt, &mut self.scratch)?;
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.top_k_key = Some(key);
                }
                Fill::TopP => {
                    let cnt = seqs.min(t.cap_elems);
                    let key = (sampling.top_p.to_bits(), cnt);
                    if self.cached.top_p_key == Some(key) {
                        continue;
                    }
                    encode_f32_repeat_into(sampling.top_p, cnt, &mut self.scratch);
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.top_p_key = Some(key);
                }
                Fill::MinP => {
                    let cnt = seqs.min(t.cap_elems);
                    let key = (sampling.min_p.to_bits(), cnt);
                    if self.cached.min_p_key == Some(key) {
                        continue;
                    }
                    encode_f32_repeat_into(sampling.min_p, cnt, &mut self.scratch);
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.min_p_key = Some(key);
                }
                Fill::Seed => {
                    let cnt = seqs.min(t.cap_elems);
                    let key = (sampling.seed, cnt);
                    if self.cached.seed_key == Some(key) {
                        continue;
                    }
                    encode_int_repeat_into(t.dtype, sampling.seed as i64, cnt, &mut self.scratch)?;
                    write_buf(&t.name, &self.scratch)?;
                    self.cached.seed_key = Some(key);
                }
                Fill::StateCapacity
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
    let need = elems.saturating_mul(dtype.bytes() as usize);
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
}

#[inline]
fn push_int_le(dtype: DType, v: i64, out: &mut Vec<u8>) -> Result<(), String> {
    match dtype {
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
        self.execute_round_batched(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            1,
            seed_token,
            history_before,
            sampling,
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
        let seqs = seqs.max(1);
        if !self.fits_context(base_pos) {
            return Err(format!(
                "spec_decode `{}` at pos={base_pos} with block_k={} exceeds max_context={}",
                self.spec_prog,
                self.block_k,
                self.max_context.unwrap_or(0)
            ));
        }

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
        let max_ctx_needed = (base_pos + self.block_k) as u64;
        let vars = build_step_vars_for_program(
            manifest,
            protocol,
            Some(&self.spec_prog),
            total_rows as u64,
            seqs as u64,
            max_ctx_needed,
        );

        let seed_slice = [seed_token];
        let hist_tail = HistoryTail::tail_with_extra(history_before, &seed_slice, fill_plan.ngram_width());
        fill_plan.stage_async(
            engine,
            &round_in_tokens,
            &positions,
            seq_len,
            seqs,
            self.block_k,
            hist_tail,
            sampling,
        )?;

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
}

// ---------------------------------------------------------------------------
// Offset-Based Last-Row Logits Readback
// ---------------------------------------------------------------------------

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
    let spec = manifest.buffers.get(logits_buf).ok_or_else(|| format!("unknown logits buffer `{logits_buf}`"))?;
    let elem_bytes = spec.dtype.bytes() as usize;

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
                None => {}
            }
        }
        let vars = normalize_vars(manifest, &raw_vars, false);
        let env = EvalEnv { constants: &manifest.constants, vars: &vars, calib: resolved_calib };
        let dims: Vec<usize> = spec.shape.iter().map(|d| d.eval(&env).unwrap_or(1) as usize).collect();
        let vocab = dims.last().copied().unwrap_or(total_bytes / elem_bytes.max(1)).max(1);
        let rows = if dims.len() >= 2 { dims[0].max(1) } else { 1 };
        (rows, vocab)
    };

    let row_bytes = vocab
        .checked_mul(elem_bytes)
        .filter(|&b| b > 0)
        .ok_or_else(|| format!("logits buffer `{logits_buf}` row byte size overflow"))?;
    let max_rows = (total_bytes / row_bytes).max(1);
    let eff_rows = rows.clamp(1, max_rows);
    let byte_offset = (eff_rows - 1)
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("logits buffer `{logits_buf}` row offset overflow"))?;
    let copy_len = row_bytes.min(total_bytes.saturating_sub(byte_offset));

    out.resize(copy_len, 0);
    read_offset(byte_offset, out)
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
    let elems: u64 = shape.iter().copied().product::<u64>().max(1);
    let live_bytes = (elems * spec.dtype.bytes()).min(addr.bytes) as usize;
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
        let path = std::env::temp_dir().join(format!("kern-edge-spill-guard-{}-{id}.bin", std::process::id()));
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
        let dir = std::env::temp_dir().join(format!("kern-edge-cli-tok-test-{}-{id}", std::process::id()));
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
}
