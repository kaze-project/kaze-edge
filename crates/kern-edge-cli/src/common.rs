//! Shared `Protocol`-driven engine loading, staging (`Fill`), logits reading,
//! tokenizer/chat discovery, and telemetry utilities for `kern-edge-cli`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use clap::ValueEnum;
use kern_edge_exec::{Engine, EngineOptions, ExecMemory};
use kern_edge_manifest::{
    sha256_file, verify, ArenaTier, BufferKind, CalibRole, ConstValue, DType, EvalEnv, Fill, IoEngine, MachineConfig,
    Manifest, ProgramRole, Protocol, StateSpec, TokensPerSeq, VarRole, Verified, KEW_ALIGN_BYTES,
};
use kern_edge_mem::{
    parse_byte_size, read_proc_mem_status, restore_aligned_buf, spill_aligned_buf, AlignedBuf, LoadOptions, MemConfig,
    MemoryManager, NvmeDirectEngine, PinMode, WeightLoadStats,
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

/// Telemetry recorded during memory allocation and weight loading.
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
    pub total_ms: f64,
    pub vram_static_mib: f64,
    pub vram_vmm_mib: f64,
    pub host_pinned_mib: f64,
    pub host_mapped_mib: f64,
    pub rss_mib: f64,
    pub hwm_mib: f64,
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

/// Initializes [`Engine`] from an already-verified manifest.
pub fn build_engine_from_verified(
    verified: Verified,
    machine: Option<MachineConfig>,
    manifest_sha256: Option<String>,
    opts: &EngineLoadOpts<'_>,
) -> Result<(Engine, LoadTelemetry), String> {
    let t_total = Instant::now();
    let manifest = verified.manifest().clone();
    let declares_step_programs = manifest.programs.values().any(|p| p.step.is_some());
    let protocol = match Protocol::check_with_machine(&verified, machine.as_ref()) {
        Ok(p) => Some(p),
        Err(e) => {
            if declares_step_programs {
                return Err(format!("serving Protocol check failed:\n{e}"));
            }
            None
        }
    };

    let ram_budget_bytes = match opts.ram_budget {
        Some(s) => parse_byte_size(s).map_err(|e| e.to_string())?,
        None => machine.as_ref().map(|m| m.host.ram_budget_mib * 1024 * 1024).unwrap_or(0),
    };
    let gpu_numa_node = opts.numa_node_override.or_else(|| machine.as_ref().map(|m| m.gpu.numa_node)).unwrap_or(-1);
    let mem_cfg = MemConfig { ram_budget_bytes, gpu_numa_node };

    let mut resolved_calib: BTreeMap<String, ConstValue> = if let Some(ref cfg) = machine {
        cfg.resolve_calib(&manifest.calib).map_err(|e| e.to_string())?
    } else {
        manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect()
    };
    if let Some(kv_res) = opts.kv_resident {
        if let Some(cname) = calib_name_for_role(&manifest, protocol.as_ref(), CalibRole::KvResidentPages) {
            apply_calib_override(&manifest, &mut resolved_calib, cname, kv_res);
        }
    }
    if let Some(kv_back) = opts.kv_backing_pages {
        if let Some(cname) = calib_name_for_role(&manifest, protocol.as_ref(), CalibRole::KvBackingPages) {
            apply_calib_override(&manifest, &mut resolved_calib, cname, kv_back);
        }
    }

    let cap_bytes = opts.expert_cache_mib.map(|mib| mib * 1024 * 1024);
    let mem_pin_mode = opts.pin_mode.to_mem_pin_mode();

    let t_alloc = Instant::now();
    let mut mgr = MemoryManager::allocate_with_pin_mode(
        opts.gpu as i32,
        &verified,
        mem_cfg,
        &resolved_calib,
        cap_bytes,
        mem_pin_mode,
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
                .load_weights_hybrid(&verified, wdir, &overlays, kdir, load_opts)
                .map_err(|e| format!("weight load failed: {e}"))?;
            Some(stats)
        }
        (None, Some(kdir)) => {
            let stats = mgr
                .load_weights_hybrid(&verified, kdir, &overlays, None, load_opts)
                .map_err(|e| format!("kew cache weight load failed: {e}"))?;
            Some(stats)
        }
        (None, None) => None,
    };
    mgr.pin_all_host_pinned().map_err(|e| e.to_string())?;

    let overflowed_buffers: Vec<String> = mgr.buffers().keys().filter(|b| mgr.is_overflowed(b)).cloned().collect();

    let (mut vram_static_b, mut host_pinned_b, mut host_mapped_b) = (0u64, 0u64, 0u64);
    for addr in mgr.buffers().values() {
        match addr.tier {
            ArenaTier::VramStatic => vram_static_b += addr.bytes,
            ArenaTier::HostPinned => host_pinned_b += addr.bytes,
            ArenaTier::HostMapped => host_mapped_b += addr.bytes,
            _ => {}
        }
    }
    let vram_vmm_b: u64 = mgr.states().values().map(|s| s.active_bytes).sum();

    let eng_opts = EngineOptions {
        numa_node_override: opts.numa_node_override,
        cpu_threads_override: opts.cpu_threads_override,
        kv_resident_pages_override: opts.kv_resident,
        kv_backing_pages_override: opts.kv_backing_pages,
        allow_non_protocol: false,
    };
    let engine = Engine::init_with_options(verified, machine, opts.gpu, opts.kernels_dir, Box::new(mgr), eng_opts)
        .map_err(|e| e.to_string())?;

    let (rss_mib_now, hwm_mib_now) = read_proc_rss_hwm_mib();
    let wall_total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let mib = |b: u64| ((b as f64) / (1024.0 * 1024.0) * 10.0).round() / 10.0;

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
            total_ms: ws.total_ms as f64,
            vram_static_mib: mib(ws.vram_static_bytes.max(vram_static_b)),
            vram_vmm_mib: mib(ws.vram_vmm_bytes.max(vram_vmm_b)),
            host_pinned_mib: mib(ws.host_pinned_bytes.max(host_pinned_b)),
            host_mapped_mib: mib(ws.host_mapped_bytes.max(host_mapped_b)),
            rss_mib: mib(ws.rss_bytes).max((rss_mib_now * 10.0).round() / 10.0),
            hwm_mib: mib(ws.peak_rss_bytes).max((hwm_mib_now * 10.0).round() / 10.0),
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
            total_ms: (wall_total_ms * 10.0).round() / 10.0,
            vram_static_mib: mib(vram_static_b),
            vram_vmm_mib: mib(vram_vmm_b),
            host_pinned_mib: mib(host_pinned_b),
            host_mapped_mib: mib(host_mapped_b),
            rss_mib: (rss_mib_now * 10.0).round() / 10.0,
            hwm_mib: (hwm_mib_now * 10.0).round() / 10.0,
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

/// Populates runtime `vars` strictly from `VarRole` (`TotalTokens`, `NumSeqs`, `MaxContext`).
pub fn build_step_vars(
    manifest: &Manifest,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
) -> BTreeMap<String, u64> {
    let mut vars = BTreeMap::new();
    for (vname, vspec) in &manifest.vars {
        let val = match vspec.role {
            Some(VarRole::TotalTokens) => total_tokens.clamp(1, vspec.max.max(1)),
            Some(VarRole::NumSeqs) => num_seqs.clamp(1, vspec.max.max(1)),
            Some(VarRole::MaxContext) => {
                if vspec.buckets.is_empty() {
                    max_context.min(vspec.max)
                } else {
                    vspec.snap_bucket(max_context.max(1))
                }
            }
            None => 0u64,
        };
        vars.insert(vname.clone(), val);
    }
    vars
}

/// Returns the maximum `total_tokens` per forward step from [`Protocol`] or `VarRole::TotalTokens`.
pub fn max_total_tokens(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<usize> {
    if let Some(tb) = protocol.and_then(|p| p.total_tokens.as_ref()) {
        return Some((tb.max as usize).max(1));
    }
    manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map(|v| (v.max as usize).max(1))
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

/// Resolves the widest speculative (`tokens_per_seq > 1`) decode program from [`Protocol`].
pub fn find_spec_decode_program(manifest: &Manifest, protocol: Option<&Protocol>) -> Option<String> {
    if let Some(p) = protocol.and_then(|pr| pr.spec_decode.last()) {
        return Some(p.name.clone());
    }
    manifest
        .programs
        .iter()
        .filter_map(|(k, p)| match p.step.map(|s| s.tokens_per_seq) {
            Some(TokensPerSeq::Fixed(w)) if w > 1 => Some((w, k)),
            _ => None,
        })
        .max_by_key(|(w, _)| *w)
        .map(|(_, k)| k.clone())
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

/// Returns `true` when `prog_name` reads the buffer bound to `fill`.
fn program_reads_fill(manifest: &Manifest, protocol: Option<&Protocol>, prog_name: &str, fill: Fill) -> bool {
    let Some(bname) = protocol
        .and_then(|p| p.fills.get(&fill).map(|fb| fb.name.as_str()))
        .or_else(|| manifest.buffers.iter().find(|(_, b)| b.fill == Some(fill)).map(|(k, _)| k.as_str()))
    else {
        return false;
    };
    kern_edge_manifest::program_reads_buffer(manifest, prog_name, bname)
}

/// Returns `true` when `prog_name` supports executing `sampling` directly on device without
/// silently dropping active sampling parameters (`temperature`, `top_k`, `top_p`, `min_p`).
pub fn program_supports_device_sampling(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: &str,
    sampling: SamplingParams,
) -> bool {
    let is_greedy = !sampling.temperature.is_finite() || sampling.temperature <= 0.0 || sampling.top_k == 1;
    if is_greedy {
        return true;
    }
    if !program_reads_fill(manifest, protocol, prog_name, Fill::Temperature) {
        return false;
    }
    if sampling.top_k > 1 && !program_reads_fill(manifest, protocol, prog_name, Fill::TopK) {
        return false;
    }
    if sampling.top_p.is_finite()
        && sampling.top_p > 0.0
        && sampling.top_p < 1.0
        && !program_reads_fill(manifest, protocol, prog_name, Fill::TopP)
    {
        return false;
    }
    if sampling.min_p.is_finite()
        && sampling.min_p > 0.0
        && !program_reads_fill(manifest, protocol, prog_name, Fill::MinP)
    {
        return false;
    }
    true
}

/// Resolves the `Fill::OutputTokens` buffer if `prog_name` unconditionally writes it and
/// supports every active parameter in `sampling` on device (or when no `Fill::Logits` fallback exists).
pub fn find_device_output_tokens_buffer(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: &str,
    sampling: SamplingParams,
    has_logits_fallback: bool,
) -> Option<String> {
    let out_buf = protocol
        .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
        .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))?;
    if !program_writes_buffer(manifest, prog_name, &out_buf) {
        return None;
    }
    if program_supports_device_sampling(manifest, protocol, prog_name, sampling) || !has_logits_fallback {
        Some(out_buf)
    } else {
        None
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
    if let Some(kv_name) = protocol.and_then(|p| p.kv_state.as_deref()) {
        if let Some(StateSpec::PagedTokens { page_tokens, .. }) = manifest.states.get(kv_name) {
            return (*page_tokens).max(1);
        }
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
    let sizes: BTreeMap<String, u64> =
        manifest.buffers.keys().filter_map(|k| mem.buffer(k).map(|a| (k.clone(), a.bytes))).collect();
    populate_step_fills_with(
        manifest,
        protocol,
        |bname| sizes.get(bname).copied(),
        |bname, raw| mem.copy_h2d(bname, raw).map_err(|e| e.to_string()),
        tokens,
        positions,
        seq_len,
        seqs,
        rows_per_seq,
        history,
        sampling,
    )
}

#[allow(clippy::too_many_arguments)]
fn populate_step_fills_with<G, F>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    buf_bytes: G,
    mut write_buf: F,
    tokens: &[i64],
    positions: &[i32],
    seq_len: i32,
    seqs: usize,
    rows_per_seq: usize,
    history: &[i64],
    sampling: SamplingParams,
) -> Result<(), String>
where
    G: Fn(&str) -> Option<u64>,
    F: FnMut(&str, &[u8]) -> Result<(), String>,
{
    let n = tokens.len();
    let seqs = seqs.max(1);
    let empty_vars = BTreeMap::new();
    let empty_calib = BTreeMap::new();
    let shape_env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: &empty_calib };

    for (bname, bspec) in &manifest.buffers {
        let Some(fill) = bspec.fill else {
            continue;
        };
        let cap_elems = buf_bytes(bname).map(|bytes| (bytes / bspec.dtype.bytes().max(1)) as usize).unwrap_or(1).max(1);
        match fill {
            Fill::InputTokens => {
                let raw = encode_ints(bspec.dtype, tokens)?;
                write_buf(bname, &raw)?;
            }
            Fill::Position => {
                // Verified layout: 1D `[total_tokens]` or 2D `[W, total_tokens]` (row-major axes).
                let width = if bspec.shape.len() == 2 {
                    protocol
                        .and_then(|p| p.fills.get(&Fill::Position))
                        .map(|fb| fb.width.max(1) as usize)
                        .unwrap_or_else(|| bspec.shape[0].eval(&shape_env).unwrap_or(1).max(1) as usize)
                } else {
                    1
                };
                let mut vals = Vec::with_capacity(positions.len().saturating_mul(width));
                for _ in 0..width {
                    for &p in positions {
                        vals.push(p as i64);
                    }
                }
                let raw = encode_ints(bspec.dtype, &vals)?;
                write_buf(bname, &raw)?;
            }
            Fill::Valid => {
                let vals = vec![1i64; n];
                let raw = encode_ints(bspec.dtype, &vals)?;
                write_buf(bname, &raw)?;
            }
            Fill::Slot => {
                let cnt = seqs.min(cap_elems);
                let vals: Vec<i64> = (1..=cnt as i64).collect();
                let raw = encode_ints(bspec.dtype, &vals)?;
                write_buf(bname, &raw)?;
            }
            Fill::SeqLen => {
                let cnt = seqs.min(cap_elems);
                let vals = vec![seq_len as i64; cnt];
                let raw = encode_ints(bspec.dtype, &vals)?;
                write_buf(bname, &raw)?;
            }
            Fill::CuSeqlens => {
                let mut vals = Vec::with_capacity(seqs + 1);
                for s in 0..=seqs {
                    vals.push((s * rows_per_seq) as i64);
                }
                if vals.len() > cap_elems {
                    vals.truncate(cap_elems);
                }
                let raw = encode_ints(bspec.dtype, &vals)?;
                write_buf(bname, &raw)?;
            }
            Fill::NgramIds => {
                // Window width derived from `Protocol::ngram_width` (or buffer shape last dim).
                let width = protocol
                    .and_then(|p| p.ngram_width)
                    .or_else(|| bspec.shape.last().and_then(|d| d.eval(&shape_env).ok()).map(|w| w as usize))
                    .unwrap_or(1)
                    .max(1);
                let mut vals = Vec::with_capacity(n.saturating_mul(width));
                let w_isize = width as isize;
                for &p in positions {
                    let pi = p as isize;
                    for k in 0..w_isize {
                        let idx = pi + k - (w_isize - 1);
                        let t = if idx >= 0 && (idx as usize) < history.len() { history[idx as usize] } else { 0 };
                        vals.push(t);
                    }
                }
                let raw = encode_ints(bspec.dtype, &vals)?;
                write_buf(bname, &raw)?;
            }
            Fill::Temperature => {
                // Effective greedy (`top_k == 1` or non-finite/non-positive temperature) always
                // writes `0.0` so device samplers without `Fill::TopK` stay greedy.
                let eff_temp =
                    if !sampling.temperature.is_finite() || sampling.temperature <= 0.0 || sampling.top_k == 1 {
                        0.0_f32
                    } else {
                        sampling.temperature
                    };
                let raw = eff_temp.to_le_bytes();
                write_buf(bname, &raw)?;
            }
            Fill::TopK => {
                let raw = encode_ints(bspec.dtype, &[sampling.top_k as i64])?;
                write_buf(bname, &raw)?;
            }
            Fill::TopP => {
                let raw = sampling.top_p.to_le_bytes();
                write_buf(bname, &raw)?;
            }
            Fill::MinP => {
                let raw = sampling.min_p.to_le_bytes();
                write_buf(bname, &raw)?;
            }
            Fill::Seed => {
                let raw = encode_ints(bspec.dtype, &[sampling.seed as i64])?;
                write_buf(bname, &raw)?;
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

pub fn encode_ints(dtype: DType, vals: &[i64]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(vals.len() * (dtype.bytes() as usize));
    match dtype {
        DType::I64 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::U64 => {
            for &v in vals {
                out.extend_from_slice(&(v as u64).to_le_bytes());
            }
        }
        DType::I32 => {
            for &v in vals {
                out.extend_from_slice(&(v as i32).to_le_bytes());
            }
        }
        DType::U32 => {
            for &v in vals {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
        }
        other => return Err(format!("cannot encode integer fill into dtype `{other}`")),
    }
    Ok(out)
}

/// Reads ONLY the live last row of a logits buffer (`[tokens, vocab]` or `[vocab]`).
pub fn read_logits_last_row(
    manifest: &Manifest,
    engine: &Engine,
    logits_buf: &str,
    live_rows: usize,
) -> Result<Vec<u8>, String> {
    let spec = &manifest.buffers[logits_buf];
    let elem_bytes = spec.dtype.bytes() as usize;
    let addr = engine.memory().buffer(logits_buf).ok_or_else(|| format!("missing logits buffer `{logits_buf}`"))?;
    let total_bytes = addr.bytes as usize;

    let vars = build_step_vars(manifest, live_rows as u64, 1, live_rows as u64);
    let env = EvalEnv { constants: &manifest.constants, vars: &vars, calib: &engine.resolved_calib };
    let dims: Vec<usize> = spec.shape.iter().map(|d| d.eval(&env).unwrap_or(1) as usize).collect();
    let vocab = dims.last().copied().unwrap_or(total_bytes / elem_bytes);
    let row_bytes = vocab * elem_bytes;
    let rows = if dims.len() >= 2 { dims[0] } else { 1 };
    let live_bytes = (rows * row_bytes).min(total_bytes);

    let mut full = vec![0u8; live_bytes];
    engine.memory().copy_d2h(logits_buf, &mut full).map_err(|e| e.to_string())?;
    let start = live_bytes.saturating_sub(row_bytes);
    Ok(full[start..live_bytes].to_vec())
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
    let vars = build_step_vars(manifest, live_rows as u64, 1, live_rows as u64);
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

/// Exercises zero-double-buffer `SpillCost` `O_DIRECT` spill/restore on a live engine's `PagedTokens` backing.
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
    let spill_path = nvme_dir.join(format!("spill_cost_{}_{}.bin", state_name, std::process::id()));

    let (_rss_before, hwm_before) = read_proc_rss_hwm_mib();
    let t_w = Instant::now();
    let written = engine
        .memory()
        .spill_state_backing_odirect(&state_name, &spill_path)
        .map_err(|e| format!("spill_state_backing_odirect failed: {e}"))?;
    let write_s = t_w.elapsed().as_secs_f64();

    let t_r = Instant::now();
    let restored = engine
        .memory_mut()
        .restore_state_backing_odirect(&state_name, &spill_path)
        .map_err(|e| format!("restore_state_backing_odirect failed: {e}"))?;
    let read_s = t_r.elapsed().as_secs_f64();
    let _ = std::fs::remove_file(&spill_path);
    let (_rss_after, hwm_after) = read_proc_rss_hwm_mib();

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

/// Standalone zero-double-buffer `SpillCost` `O_DIRECT` spill/restore self-test.
pub fn run_standalone_spill_cost_check(nvme_dir: &Path, spill_mib: u64) -> Result<serde_json::Value, String> {
    std::fs::create_dir_all(nvme_dir).map_err(|e| format!("create nvme_dir `{}`: {e}", nvme_dir.display()))?;
    let bytes = (spill_mib.max(1) * 1024 * 1024) as usize;
    let mut buf = AlignedBuf::new(bytes, 4096).map_err(|e| e.to_string())?;
    let slice = buf.as_mut_slice();
    for (i, b) in slice.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8;
    }
    let expected_first = slice[..64].to_vec();
    let expected_last = slice[bytes - 64..].to_vec();

    let spill_path = nvme_dir.join(format!("spill_cost_standalone_{}.bin", std::process::id()));
    let (_rss_before, hwm_before) = read_proc_rss_hwm_mib();
    let nvme = NvmeDirectEngine::new(IoEngine::Auto, 32, KEW_ALIGN_BYTES)
        .map_err(|e| format!("init NvmeDirectEngine failed: {e}"))?;

    let t_w = Instant::now();
    let written = spill_aligned_buf(&nvme, &spill_path, &buf).map_err(|e| format!("spill_aligned_buf failed: {e}"))?;
    let write_s = t_w.elapsed().as_secs_f64();

    buf.as_mut_slice().fill(0);

    let t_r = Instant::now();
    let restored =
        restore_aligned_buf(&nvme, &spill_path, &mut buf).map_err(|e| format!("restore_aligned_buf failed: {e}"))?;
    let read_s = t_r.elapsed().as_secs_f64();
    let _ = std::fs::remove_file(&spill_path);
    let (_rss_after, hwm_after) = read_proc_rss_hwm_mib();

    let exact_match = buf.as_slice()[..64] == expected_first[..] && buf.as_slice()[bytes - 64..] == expected_last[..];
    if !exact_match {
        return Err("SpillCost O_DIRECT restore content mismatch".to_string());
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
                "in_temp": { "arena": "vram", "kind": "input", "fill": "temperature", "dtype": "f32", "shape": [1] },
                "in_top_k": { "arena": "vram", "kind": "input", "fill": "top_k", "dtype": "i32", "shape": [1] },
                "in_top_p": { "arena": "vram", "kind": "input", "fill": "top_p", "dtype": "f32", "shape": [1] },
                "in_min_p": { "arena": "vram", "kind": "input", "fill": "min_p", "dtype": "f32", "shape": [1] },
                "in_seed": { "arena": "vram", "kind": "input", "fill": "seed", "dtype": "i64", "shape": [1] },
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
                                "grid": [1, 1, 1],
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

        let vars = build_step_vars(&m, 8, 2, 200);
        assert_eq!(vars["t"], 8);
        assert_eq!(vars["b"], 2);
        assert_eq!(vars["ctx"], 512, "MaxContext must snap up to next bucket");
    }

    #[test]
    fn populate_step_fills_handles_2d_position_custom_ngram_width_and_min_p() {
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
        // Pre-fill carry buffer so we verify populate_step_fills does NOT clobber CacheSlotOwner.
        bufs.get_mut("custom_owner").unwrap()[0] = 0xAB;

        let sizes: BTreeMap<String, u64> = bufs.iter().map(|(k, v)| (k.clone(), v.len() as u64)).collect();
        let history = vec![10, 20, 30, 40, 50];
        let sampling = SamplingParams { temperature: 0.7, top_k: 10, top_p: 0.9, min_p: 0.125, seed: 7 };
        populate_step_fills_with(
            &m,
            Some(&proto),
            |name| sizes.get(name).copied(),
            |name, raw| {
                let slot = bufs.get_mut(name).ok_or_else(|| format!("missing `{name}`"))?;
                slot[..raw.len()].copy_from_slice(raw);
                Ok(())
            },
            &[40, 50],
            &[3, 4],
            5,
            1,
            2,
            &history,
            sampling,
        )
        .expect("populate");

        // 2D Position [3, 2]: [3, 4, 3, 4, 3, 4]
        let pos_vals: Vec<i32> =
            bufs["in_pos"][..24].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(pos_vals, vec![3, 4, 3, 4, 3, 4]);

        // NgramIds width 4 for positions 3 and 4:
        // pos 3 -> [history[0], history[1], history[2], history[3]] = [10, 20, 30, 40]
        // pos 4 -> [history[1], history[2], history[3], history[4]] = [20, 30, 40, 50]
        let ngram_vals: Vec<i32> =
            bufs["in_ngram"][..32].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(ngram_vals, vec![10, 20, 30, 40, 20, 30, 40, 50]);

        let min_p = f32::from_le_bytes(bufs["in_min_p"][..4].try_into().unwrap());
        assert!((min_p - 0.125).abs() < 1e-6);
        assert_eq!(bufs["custom_owner"][0], 0xAB, "CacheSlotOwner carry buffer must not be overwritten");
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

        // Minimal WordLevel tokenizer.json with a TemplateProcessing post-processor that adds `<bos>`
        // ONLY when `add_special_tokens == true`.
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

        // Raw prompt (chat = false) gets add_special_tokens = true -> leading BOS (0).
        let raw_ids =
            encode_prompt_tokens(Some(&tok), renderer_opt.as_deref(), None, Some("hello"), false, None, false)
                .expect("encode raw");
        assert_eq!(raw_ids, vec![0, 2]);

        // Chat prompt (chat = true) passes add_special_tokens = false -> NO extra leading BOS (0).
        let chat_ids =
            encode_prompt_tokens(Some(&tok), renderer_opt.as_deref(), None, Some("hello"), true, None, false)
                .expect("encode chat");
        assert_ne!(chat_ids.first().copied(), Some(0), "chat rendering must not double-emit BOS");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
