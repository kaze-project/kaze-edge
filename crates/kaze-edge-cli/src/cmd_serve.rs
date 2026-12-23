//! `kaze-edge serve`: launches the lightweight `axum` + `tokio` OpenAI/Anthropic HTTP/SSE server.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use kaze_edge_manifest::{sha256_file, Protocol, ReasoningParser, ToolParser};
use kaze_edge_mem::{parse_byte_size, RamBudgetLedger};
use kaze_edge_pool::DEFAULT_STOP_IDLE_GRACE_MS;
use kaze_edge_serve::{describe_server, run_server, ServeConfig, StepTraceSample, StepTraceSink};
use kaze_edge_trace::{OnlineTraceSession, StepTraceRow, TraceWriterConfig};

/// Default upper bound (`16 GiB`) on cold-session Host DRAM caching when neither `--ram-budget`
/// nor `--dram-cache-budget` is explicitly provided. Managed exclusively by
/// `kaze-edge-pool::SessionPoolManager` (single source of truth; no 50/50 budget split).
const DEFAULT_UNRESTRICTED_DRAM_CACHE_BYTES: u64 = 16 * 1024 * 1024 * 1024;

use crate::config::CliPinMode;
#[cfg(test)]
use kaze_edge_pool::DEFAULT_VMM_GRANULARITY_BYTES;
#[cfg(test)]
use kaze_edge_runtime::resolve_vmm_granularity;
use kaze_edge_runtime::{
    apply_live_vmm_bounds_to_config, build_engine, load_tokenizer_and_chat, probe_host_available_ram_bytes,
    probe_live_vmm_states, EngineLoadOpts, EngineServeBackend, LiveVmmStateBounds, ServeBackendConfig,
};

pub struct ServeOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
    pub numa_node: Option<i32>,
    pub cpu_threads: Option<usize>,
    pub pin_mode: CliPinMode,
    pub pre_evict_cache: bool,
    pub tokenizer: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub max_concurrent_offload: Option<usize>,
    pub dram_cache_budget: Option<String>,
    pub stop_idle_grace_ms: Option<u64>,
    pub preserve_expert_cache: bool,
    pub tool_parser: Option<ToolParser>,
    pub reasoning_parser: Option<ReasoningParser>,
    pub seed: Option<u64>,
    pub trace: bool,
    pub trace_dir: Option<PathBuf>,
    pub trace_port: Option<u16>,
    pub trace_spans: bool,
    pub trace_gpu_kernels: bool,
}

/// Lock-free bridge from `kaze-edge-serve`'s [`StepTraceSink`] into `kaze-edge-trace`'s
/// [`OnlineTraceSession`] (zero heap allocation on `record_step`).
struct OnlineTraceSinkAdapter {
    session: Arc<OnlineTraceSession>,
}

impl StepTraceSink for OnlineTraceSinkAdapter {
    fn record_step(&self, sample: &StepTraceSample) {
        let dur_ns = sample.end_mono_ns.saturating_sub(sample.start_mono_ns).max(0);
        let end_rel = self.session.mono_now_ns();
        let start_rel = end_rel.saturating_sub(dur_ns);
        let row = StepTraceRow {
            seq: 0,
            program: sample.program,
            program_len: sample.program_len,
            shape: sample.shape,
            shape_len: sample.shape_len,
            vars: sample.vars,
            vars_len: sample.vars_len,
            graph: sample.graph,
            kv: sample.kv,
            start_ns: start_rel,
            end_ns: end_rel,
            accept_len: sample.accept_len,
            accepted_total: sample.accepted_total,
            accept_lengths: sample.accept_lengths,
            vmm_kv_mib: sample.vmm_kv_mib,
            vmm_expert_mib: sample.vmm_expert_mib,
            expert_cache_hit_permille: sample.expert_cache_hit_permille,
            pcie_h2d_bytes: sample.pcie_h2d_bytes,
            nvme_read_bytes: sample.nvme_read_bytes,
            cpu_worker_ms: sample.cpu_worker_ms,
            cpu_dispatches: sample.cpu_dispatches,
            dma_ms: sample.dma_ms,
            nvme_io_ms: sample.nvme_io_ms,
            nvme_sectors: sample.nvme_sectors,
        };
        let _ = self.session.push_step(row, true);
    }

    fn rotate_now(&self) -> Result<String, String> {
        self.session.rotate_now()
    }
}

pub fn run(opts: ServeOpts) -> Result<(), String> {
    // Ensure configured NVMe spill directory exists upfront so O_DIRECT never hits ENOENT.
    if !opts.nvme_dir.as_os_str().is_empty() {
        std::fs::create_dir_all(&opts.nvme_dir)
            .map_err(|e| format!("create nvme_dir `{}`: {e}", opts.nvme_dir.display()))?;
    }

    let (mut tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;
    if let (Some(tok_arc), Some(wdir)) = (tokenizer.as_mut(), opts.weights.as_deref()) {
        if let Some(tok) = Arc::get_mut(tok_arc) {
            tok.apply_dir_metadata(wdir);
        }
    }

    let (mut engine, mut load_tel) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: opts.expert_cache_mib,
        kv_resident: opts.kv_resident,
        kv_backing_pages: opts.kv_backing_pages,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: opts.numa_node,
        cpu_threads_override: opts.cpu_threads,
        pin_mode: opts.pin_mode.to_mem_pin_mode(),
        pre_evict_cache: opts.pre_evict_cache,
    })?;

    // Run `derive` (releasing `BufferKind::Source` & reclaiming `BytePool` VRAM)
    // and `init` BEFORE reading live VMM bounds and post-`derive` remaining `--ram-budget`!
    engine
        .run_derive_programs(load_tel.derive_already_completed)
        .map_err(|e| format!("serve derive init failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("serve init program failed: {e}"))?;
    load_tel.refresh_post_derive(&engine);

    let protocol = engine.protocol().cloned().ok_or_else(|| {
        Protocol::check_with_calib(engine.verified(), &engine.resolved_calib)
            .err()
            .map(|e| format!("manifest does not satisfy serving Protocol:\n{e}"))
            .unwrap_or_else(|| "manifest does not satisfy serving Protocol".to_string())
    })?;

    // Filter strictly to live `vram_vmm` states (`is_state_vmm`), excluding `vram_static`.
    let (live_states, live_chunk_bytes, vmm_gran, min_vmm_chunk, total_vmm_bytes) =
        probe_live_vmm_states(&engine, &protocol);

    let explicit_dram_cache_bytes = opts
        .dram_cache_budget
        .as_deref()
        .map(|raw| {
            parse_byte_size(raw).map_err(|e| format!("invalid --dram-cache-budget `{raw}`: {e}")).and_then(|b| {
                if b == 0 {
                    Err("invalid --dram-cache-budget `0`: specify a positive byte size (e.g. `4G`, `16G`)".to_string())
                } else {
                    Ok(b)
                }
            })
        })
        .transpose()?;

    // Derive a single unified serving DRAM cache budget from `RamBudgetLedger::remaining_bytes()`
    // AFTER `run_derive_programs` releases `Source` (or bounded by `DEFAULT_UNRESTRICTED_DRAM_CACHE_BYTES`
    // / explicit `--dram-cache-budget`). `SessionPoolManager` receives 100% of this budget when
    // `supports_device_state_demote == true` (single source of truth; zero 50/50 budget waste).
    let projected_caps = EngineServeBackend::capabilities_for_protocol(&protocol);
    let ram_budget_ledger = load_tel.ram_budget().cloned();
    let unified_dram_budget_bytes = derive_serve_dram_budget(
        ram_budget_ledger.as_deref(),
        probe_host_available_ram_bytes(),
        explicit_dram_cache_bytes,
    );
    let pool_dram_budget_bytes =
        if projected_caps.supports_device_state_demote { unified_dram_budget_bytes } else { 0 };

    let mut serve_cfg = ServeConfig::from_protocol_with_machine(
        &protocol,
        engine.machine.as_ref(),
        opts.host.clone(),
        opts.port,
        total_vmm_bytes,
        vmm_gran,
        pool_dram_budget_bytes,
    );
    // Explicitly wire calibrated PCIe/CPU overlap bandwidths into `VmmLedgerConfig`.
    if let Some(ref mcfg) = engine.machine {
        serve_cfg.vmm_config = serve_cfg
            .vmm_config
            .with_overlap_bandwidths(mcfg.bandwidth.pcie_h2d_overlap_gbps, mcfg.bandwidth.cpu_moe_overlap_gbps);
    }
    apply_live_vmm_bounds(&mut serve_cfg, &protocol, &live_states, live_chunk_bytes, min_vmm_chunk);
    serve_cfg.vmm_config.preserve_expert_cache_before_kv_grow = opts.preserve_expert_cache;
    if let Some(max_conc) = opts.max_concurrent_offload {
        let cap = max_conc.max(1);
        serve_cfg.max_concurrent_offload = cap;
        serve_cfg.gate_config.hard_max_batch = cap;
    }
    serve_cfg.lifecycle_config.spill_dir = opts.nvme_dir.to_string_lossy().into_owned();
    serve_cfg.lifecycle_config.stop_idle_grace_ms = opts.stop_idle_grace_ms.unwrap_or(DEFAULT_STOP_IDLE_GRACE_MS);

    let model_name = engine.manifest().model.clone();
    let trace_enabled = opts.trace || opts.trace_dir.is_some() || opts.trace_spans || opts.trace_gpu_kernels;
    let trace_session = if trace_enabled {
        let tdir = opts.trace_dir.clone().unwrap_or_else(|| PathBuf::from(".kaze-edge/traces"));
        let manifest_sha256 = sha256_file(&opts.manifest)
            .map_err(|e| format!("hash manifest `{}` for trace: {e}", opts.manifest.display()))?;
        let mut tcfg = TraceWriterConfig::new(tdir, model_name.clone(), manifest_sha256);
        tcfg.record_spans = opts.trace_spans;
        tcfg.gpu_kernels = opts.trace_gpu_kernels;
        let sess = Arc::new(OnlineTraceSession::start(tcfg)?);
        let sink: Arc<dyn StepTraceSink> = Arc::new(OnlineTraceSinkAdapter { session: Arc::clone(&sess) });
        serve_cfg.trace_sink = Some(sink);
        serve_cfg.trace_port = opts.trace_port;
        Some(sess)
    } else {
        None
    };

    let mut backend = EngineServeBackend::new(
        engine,
        protocol,
        ServeBackendConfig {
            derive_already_completed: load_tel.derive_already_completed,
            already_initialized: true,
            dram_budget_bytes: unified_dram_budget_bytes,
            ram_budget: ram_budget_ledger,
            tool_parser_override: opts.tool_parser,
            reasoning_parser_override: opts.reasoning_parser,
            tokenizer,
            chat_renderer,
            trace_enabled,
            trace_spans: opts.trace_spans,
        },
    )?;
    if let Some(seed) = opts.seed {
        backend = backend.with_base_seed(seed);
    }
    let backend_caps = backend.capabilities();
    serve_cfg.lifecycle_config.supports_device_state_demote = backend_caps.supports_device_state_demote;
    let backend = Arc::new(backend);

    eprintln!(
        "{} vram_vmm={} MiB dram_budget={} MiB slots={} batched={} demote={} vision={} load_ms={:.1} kew_bufs={}",
        describe_server(&model_name, &serve_cfg),
        backend.total_vmm_active_bytes() / (1024 * 1024),
        unified_dram_budget_bytes / (1024 * 1024),
        backend_caps.max_resident_slots,
        backend_caps.supports_batched_decode,
        backend_caps.supports_device_state_demote,
        backend_caps.supports_vision,
        load_tel.total_ms,
        load_tel.kew_buffers_loaded,
    );

    // `run_server` extracts pure-CPU `PromptFrontend` (preserving `supports_vision`) and moves
    // `backend` exclusively into `SchedulerActor` so `Engine` / VMM / workers run `Drop` cleanly.
    let res = run_server(serve_cfg, backend).map_err(|e| format!("serve error: {e}"));
    if let Some(sess) = trace_session {
        sess.shutdown();
    }
    res
}

/// Computes the single unified cold-session host DRAM cache budget from the live post-`derive`
/// [`RamBudgetLedger`], optional explicit `--dram-cache-budget`, and probed available host RAM
/// (capped to [`DEFAULT_UNRESTRICTED_DRAM_CACHE_BYTES`] when unrestricted).
///
/// `kaze-edge-pool::SessionPoolManager` is the single source of truth for cold DRAM cache
/// accounting and receives 100% of this budget (no 50/50 split against `SnapshotCatalog`).
fn derive_serve_dram_budget(
    ram_budget: Option<&RamBudgetLedger>,
    probed_available_ram: Option<u64>,
    explicit_dram_cache_bytes: Option<u64>,
) -> u64 {
    let base_available = match ram_budget {
        Some(ledger) if !ledger.is_unrestricted() => ledger.remaining_bytes(),
        _ => probed_available_ram.map(|avail| (avail / 2).min(DEFAULT_UNRESTRICTED_DRAM_CACHE_BYTES)).unwrap_or(0),
    };
    match explicit_dram_cache_bytes {
        Some(explicit) => match ram_budget {
            Some(ledger) if !ledger.is_unrestricted() => explicit.min(ledger.remaining_bytes()),
            _ => explicit,
        },
        None => base_available,
    }
}

/// Synchronizes [`ServeConfig::vmm_config`] against live physical GPU Pass A/B `vram_vmm` state
/// regions via the shared [`apply_live_vmm_bounds_to_config`] helper.
fn apply_live_vmm_bounds(
    serve_cfg: &mut ServeConfig,
    protocol: &Protocol,
    live_states: &BTreeMap<String, LiveVmmStateBounds>,
    live_chunk_bytes: Option<u64>,
    min_vmm_chunk: u64,
) {
    apply_live_vmm_bounds_to_config(&mut serve_cfg.vmm_config, protocol, live_states, live_chunk_bytes, min_vmm_chunk);
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{verify, Manifest};
    use kaze_edge_pool::{ElasticVmmLedger, PoolError, VmmResizeAction};

    const MIB: u64 = 1024 * 1024;

    fn build_vmm_serve_manifest(elastic_kv_and_gdn: bool, kv_in_vram_static: bool) -> Manifest {
        let sha = "0".repeat(64);
        let mut buffers = serde_json::json!({
            "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
            "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
            "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
            "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["t", "VOCAB"] },
            "ep_cap": { "arena": "vram", "kind": "input", "fill": "state_capacity", "domain": { "capacity_of": "expert_cache" }, "dtype": "u64", "shape": [1] }
        });
        let mut params = vec![
            "in buffer<i32>",
            "in buffer<i32>",
            "in buffer<i32>",
            "in buffer<u64>",
            "out buffer<f32>",
            "inout state",
            "inout state",
            "inout state",
            "u32",
        ];
        let mut args = vec![
            serde_json::json!({ "buf": "in_toks" }),
            serde_json::json!({ "buf": "in_pos" }),
            serde_json::json!({ "buf": "in_seqlens" }),
            serde_json::json!({ "buf": "ep_cap" }),
            serde_json::json!({ "buf": "out_logits" }),
            serde_json::json!({ "state": "kv_cache" }),
            serde_json::json!({ "state": "gdn_rec" }),
            serde_json::json!({ "state": "expert_cache" }),
            serde_json::json!({ "var": "ctx" }),
        ];
        if elastic_kv_and_gdn {
            buffers["kv_cap"] = serde_json::json!({
                "arena": "vram", "kind": "input", "fill": "state_capacity",
                "domain": { "capacity_of": "kv_cache" }, "dtype": "u64", "shape": [1]
            });
            buffers["gdn_cap"] = serde_json::json!({
                "arena": "vram", "kind": "input", "fill": "state_capacity",
                "domain": { "capacity_of": "gdn_rec" }, "dtype": "u64", "shape": [1]
            });
            params.push("in buffer<u64>");
            params.push("in buffer<u64>");
            args.push(serde_json::json!({ "buf": "kv_cap" }));
            args.push(serde_json::json!({ "buf": "gdn_cap" }));
        }
        let kv_arena = if kv_in_vram_static { "vram" } else { "elastic" };
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "serve-vmm-test",
            "constants": { "VOCAB": 128 },
            "vars": {
                "t": { "role": "total_tokens", "max": 64, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 2, "graph_mode": "bucket", "buckets": [1, 2] },
                "ctx": { "role": "max_context", "max": 4096, "graph_mode": "bucket", "buckets": [512, 4096] }
            },
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 }
            },
            "states": {
                "kv_cache": { "kind": "paged_tokens", "arena": kv_arena, "bytes_per_token": 1024, "page_tokens": 16, "initial_pages": 16 },
                "gdn_rec": { "kind": "per_seq", "arena": "elastic", "bytes_per_seq": 67108864 },
                "expert_cache": { "kind": "byte_pool", "arena": "elastic", "min_bytes": 67108864, "max_bytes": 2147483648u64, "shrink_tail_first": true }
            },
            "buffers": buffers,
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_step": {
                    "params": params,
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 2, "tokens_per_seq": 1 },
                    "calls": [{
                        "label": "c0", "op": "op_step",
                        "args": args
                    }]
                }
            }
        });
        Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse manifest")
    }

    #[test]
    fn resolve_vmm_granularity_preserves_sub_2mib_hardware_granularity() {
        assert_eq!(resolve_vmm_granularity(0), DEFAULT_VMM_GRANULARITY_BYTES);
        assert_eq!(resolve_vmm_granularity(64 * 1024), 64 * 1024);
        assert_eq!(resolve_vmm_granularity(2 * MIB), 2 * MIB);
        assert_eq!(resolve_vmm_granularity(64 * MIB), 64 * MIB);
    }

    use kaze_edge_serve::{PromptFrontend, SimBackend};

    fn live_bounds(active_bytes: u64, reserved_bytes: u64, min_bytes: Option<u64>) -> LiveVmmStateBounds {
        LiveVmmStateBounds { active_bytes, reserved_bytes, min_bytes, backing_bytes: 0 }
    }

    #[test]
    fn apply_live_vmm_bounds_syncs_elastic_caps_bidirectional_growth_and_fail_closed_ceiling() {
        let m = build_vmm_serve_manifest(true, false);
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check_with_machine(&verified, None).expect("proto");

        // Live GPU Pass A/B allocations: kv=256 MiB (reserved 512 MiB), gdn=128 MiB (reserved 256 MiB), expert=1024 MiB (reserved 2048 MiB).
        let live_states = BTreeMap::from([
            ("kv_cache".to_string(), live_bounds(256 * MIB, 512 * MIB, Some(0))),
            ("gdn_rec".to_string(), live_bounds(128 * MIB, 256 * MIB, Some(0))),
            ("expert_cache".to_string(), live_bounds(1024 * MIB, 2048 * MIB, Some(64 * MIB))),
        ]);
        let total_vmm = (256 + 128 + 1024) * MIB;
        let mut cfg = ServeConfig::from_protocol_with_machine(
            &proto,
            None,
            "127.0.0.1".into(),
            8000,
            total_vmm,
            2 * MIB,
            1024 * MIB,
        );
        cfg.lifecycle_config.supports_device_state_demote = false;
        apply_live_vmm_bounds(&mut cfg, &proto, &live_states, Some(64 * MIB), 64 * MIB);

        assert_eq!(cfg.vmm_config.kv_min_bytes, 0);
        assert_eq!(cfg.vmm_config.kv_initial_bytes, Some(256 * MIB));
        assert_eq!(cfg.vmm_config.kv_max_bytes, Some(512 * MIB));
        assert_eq!(cfg.vmm_config.gdn_min_bytes, 0);
        assert_eq!(cfg.vmm_config.gdn_initial_bytes, Some(128 * MIB));
        assert_eq!(cfg.vmm_config.gdn_max_bytes, Some(256 * MIB));
        assert_eq!(cfg.vmm_config.expert_cache_min_bytes, 64 * MIB);
        assert_eq!(cfg.vmm_config.expert_cache_max_bytes, Some(2048 * MIB));

        let mut ledger = ElasticVmmLedger::new(cfg.vmm_config).expect("init ledger");
        assert_eq!(ledger.kv_mapped_bytes(), 256 * MIB);
        assert_eq!(ledger.gdn_mapped_bytes(), 128 * MIB);
        assert_eq!(ledger.expert_mapped_bytes(), 1024 * MIB);

        // Idle `/v1/vram` reservation of 128 MiB shrinks kv/gdn BEFORE expert adjust without oversubscribing.
        let actions = ledger.set_reserved_vram_bytes(128 * MIB).expect("reserve vram");
        let mut live_kv = 256 * MIB;
        let mut live_gdn = 128 * MIB;
        let mut live_ep = 1024 * MIB;
        for act in &actions {
            match act {
                VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
                | VmmResizeAction::GrowState { state_name, target_bytes, .. } => match state_name.as_str() {
                    "kv_cache" => live_kv = *target_bytes,
                    "gdn_rec" => live_gdn = *target_bytes,
                    "expert_cache" => live_ep = *target_bytes,
                    other => panic!("unexpected state {other}"),
                },
                VmmResizeAction::UpdateStateCapacityScalar { .. } => {}
            }
            assert!(live_kv + live_gdn + live_ep <= total_vmm);
        }
        assert!(live_kv + live_gdn + live_ep <= total_vmm - 128 * MIB);

        // Release reservation, then grow KV from 0 -> 512 MiB (bidirectional elasticity).
        let _ = ledger.set_reserved_vram_bytes(0).expect("release vram");
        let grow_actions = ledger.reconcile(512 * MIB, 0).expect("grow to 512 MiB");
        assert_eq!(ledger.kv_mapped_bytes(), 512 * MIB);
        assert!(grow_actions
            .iter()
            .any(|a| matches!(a, VmmResizeAction::GrowState { state_name, target_bytes, .. } if state_name == "kv_cache" && *target_bytes == 512 * MIB)));

        // Requesting KV above `kv_max_bytes` (640 MiB > 512 MiB) on VRAM-only KV MUST fail closed!
        let err = ledger.reconcile(640 * MIB, 0).expect_err("VRAM-only KV past reserved_bytes must fail closed");
        assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    }

    #[test]
    fn apply_live_vmm_bounds_tracks_downward_chunk_bytes_and_excludes_vram_static() {
        let m = build_vmm_serve_manifest(true, true);
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check_with_machine(&verified, None).expect("proto");

        let live_states = BTreeMap::from([
            ("gdn_rec".to_string(), live_bounds(128 * MIB, 256 * MIB, Some(0))),
            ("expert_cache".to_string(), live_bounds(1024 * MIB, 2048 * MIB, Some(64 * MIB))),
        ]);
        let total_vmm = (128 + 1024) * MIB;
        let mut cfg =
            ServeConfig::from_protocol_with_machine(&proto, None, "127.0.0.1".into(), 8000, total_vmm, 2 * MIB, 0);
        assert_eq!(cfg.vmm_config.chunk_bytes, 64 * MIB, "manifest chunk_mib starts at 64 MiB");
        assert!(cfg.vmm_config.kv_state_name.is_none(), "vram_static kv_cache must be excluded from VmmLedgerConfig");

        apply_live_vmm_bounds(&mut cfg, &proto, &live_states, Some(2 * MIB), 2 * MIB);
        assert_eq!(cfg.vmm_config.chunk_bytes, 2 * MIB, "live_chunk_bytes must adjust chunk_bytes downward to 2 MiB");
        assert!(cfg.vmm_config.kv_state_name.is_none());
        assert_eq!(cfg.vmm_config.gdn_initial_bytes, Some(128 * MIB));
    }

    #[test]
    fn apply_live_vmm_bounds_derives_declarative_min_max_without_state_capacity_heuristics() {
        // 1. Fixed-layout states without `state_capacity` or `min_pages`: pin min_bytes to active_bytes,
        //    and intersect `max_reserved_bytes_resolved` (3 * 64 MiB = 192 MiB for gdn_rec) with live reserved_bytes.
        let m = build_vmm_serve_manifest(false, false);
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check_with_machine(&verified, None).expect("proto");

        let live_states = BTreeMap::from([
            ("kv_cache".to_string(), live_bounds(256 * MIB, 512 * MIB, Some(256 * MIB))),
            ("gdn_rec".to_string(), live_bounds(128 * MIB, 256 * MIB, Some(128 * MIB))),
            ("expert_cache".to_string(), live_bounds(1024 * MIB, 2048 * MIB, Some(64 * MIB))),
        ]);
        let total_vmm = (256 + 128 + 1024) * MIB;
        let mut cfg =
            ServeConfig::from_protocol_with_machine(&proto, None, "127.0.0.1".into(), 8000, total_vmm, 2 * MIB, 0);
        apply_live_vmm_bounds(&mut cfg, &proto, &live_states, Some(64 * MIB), 64 * MIB);

        assert_eq!(cfg.vmm_config.kv_min_bytes, 256 * MIB);
        assert_eq!(cfg.vmm_config.kv_initial_bytes, Some(256 * MIB));
        assert_eq!(cfg.vmm_config.kv_max_bytes, Some(512 * MIB));
        assert_eq!(cfg.vmm_config.gdn_min_bytes, 128 * MIB);
        assert_eq!(cfg.vmm_config.gdn_initial_bytes, Some(128 * MIB));
        assert_eq!(cfg.vmm_config.gdn_max_bytes, Some(192 * MIB));

        // 2. Explicit declarative `min_pages` / `max_pages` & `max_seqs` WITHOUT `state_capacity`:
        //    bounds come directly from `StateInfo::{min_bytes_resolved, max_reserved_bytes_resolved}`
        //    intersected with live GPU VMM `reserved_bytes` and `state_min_bytes()`.
        let sha = "0".repeat(64);
        let raw_decl = serde_json::json!({
            "schema_version": "edge-1",
            "model": "declarative-vmm-bounds-test",
            "constants": { "VOCAB": 64 },
            "vars": {
                "t": { "role": "total_tokens", "max": 32, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 4, "graph_mode": "bucket", "buckets": [1, 4] },
                "ctx": { "role": "max_context", "max": 256, "graph_mode": "bucket", "buckets": [256] }
            },
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 0 }
            },
            "states": {
                "kv": {
                    "kind": "paged_tokens",
                    "arena": "elastic",
                    "bytes_per_token": 4194304u64,
                    "page_tokens": 16,
                    "min_pages": 1,
                    "initial_pages": 2,
                    "max_pages": 6
                },
                "rec": {
                    "kind": "per_seq",
                    "arena": "elastic",
                    "bytes_per_seq": 67108864u64,
                    "initial_seqs": 1,
                    "max_seqs": 4
                }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["b", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_step": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "inout state", "inout state", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [{ "label": "c0", "op": "op_step", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_logits" }, { "state": "kv" }, { "state": "rec" }, { "var": "ctx" }] }]
                }
            }
        });
        let m_decl = Manifest::from_json_str(&serde_json::to_string(&raw_decl).unwrap()).expect("parse decl");
        let v_decl = verify(&m_decl, None).expect("verify decl");
        let p_decl = Protocol::check(&v_decl).expect("proto decl");
        // kv: page_bytes = 64 MiB -> min=64 MiB, initial=128 MiB, max=384 MiB. Live reserved=512 MiB -> intersected max=384 MiB!
        // rec: bytes_per_seq = 64 MiB -> max_seqs=4 => max_reserved = 5*64 = 320 MiB. Live reserved=256 MiB -> intersected max=256 MiB!
        let live_decl = BTreeMap::from([
            ("kv".to_string(), live_bounds(128 * MIB, 512 * MIB, Some(64 * MIB))),
            ("rec".to_string(), live_bounds(128 * MIB, 256 * MIB, Some(128 * MIB))),
        ]);
        let mut cfg_decl =
            ServeConfig::from_protocol_with_machine(&p_decl, None, "127.0.0.1".into(), 8000, 256 * MIB, 2 * MIB, 0);
        apply_live_vmm_bounds(&mut cfg_decl, &p_decl, &live_decl, Some(64 * MIB), 64 * MIB);
        assert_eq!(cfg_decl.vmm_config.kv_min_bytes, 64 * MIB);
        assert_eq!(cfg_decl.vmm_config.kv_initial_bytes, Some(128 * MIB));
        assert_eq!(cfg_decl.vmm_config.kv_max_bytes, Some(384 * MIB));
        assert_eq!(cfg_decl.vmm_config.gdn_min_bytes, 128 * MIB);
        assert_eq!(cfg_decl.vmm_config.gdn_max_bytes, Some(256 * MIB));
    }

    #[test]
    fn derive_serve_dram_budget_grants_unified_pool_budget_without_50_50_split() {
        let ledger = RamBudgetLedger::new(1024 * MIB);
        let _guard = ledger.try_reserve(256 * MIB).expect("reserve weights");
        // Single unified budget: 100% of remaining 768 MiB goes to SessionPoolManager (no 50/50 split!).
        assert_eq!(derive_serve_dram_budget(Some(&ledger), Some(64 * 1024 * MIB), None), 768 * MIB);

        // Explicit `--dram-cache-budget` under `--ram-budget` clamps to remaining RAM budget.
        assert_eq!(derive_serve_dram_budget(Some(&ledger), Some(64 * 1024 * MIB), Some(2048 * MIB)), 768 * MIB);
        assert_eq!(derive_serve_dram_budget(Some(&ledger), Some(64 * 1024 * MIB), Some(256 * MIB)), 256 * MIB);

        // When unrestricted (`limit_bytes == 0`), fall back to min(avail/2, DEFAULT_UNRESTRICTED_DRAM_CACHE_BYTES).
        let unres = RamBudgetLedger::new(0);
        assert_eq!(derive_serve_dram_budget(Some(&unres), Some(16 * 1024 * MIB), None), 8 * 1024 * MIB);

        // On a 1 TB RAM server, unrestricted cold cache caps at full 16 GiB (single source of truth).
        assert_eq!(derive_serve_dram_budget(Some(&unres), Some(1024 * 1024 * MIB), None), 16 * 1024 * MIB);

        // Explicit `--dram-cache-budget 32G` overrides the 16 GiB default cap when unrestricted.
        assert_eq!(
            derive_serve_dram_budget(Some(&unres), Some(1024 * 1024 * MIB), Some(32 * 1024 * MIB)),
            32 * 1024 * MIB
        );
    }

    #[test]
    fn prompt_frontend_from_backend_propagates_supports_vision_cleanly() {
        let text_only = SimBackend::new("text-model");
        let fe_text = PromptFrontend::from_backend(&text_only);
        assert!(!fe_text.supports_vision);

        let vlm = SimBackend::new("vlm-model").with_vision_support(true);
        let fe_vlm = PromptFrontend::from_backend(&vlm);
        assert!(fe_vlm.supports_vision);
    }
}
