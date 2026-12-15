//! `kern-edge serve`: launches the lightweight `axum` + `tokio` OpenAI/Anthropic HTTP/SSE server.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use kern_edge_manifest::{Protocol, ReasoningParser, StateInfo, StateKind, ToolParser};
use kern_edge_mem::RamBudgetLedger;
use kern_edge_pool::DEFAULT_VMM_GRANULARITY_BYTES;
use kern_edge_serve::{describe_server, run_server, ServeBackend, ServeConfig};

use crate::common::{
    build_engine, load_tokenizer_and_chat, probe_host_available_ram_bytes, CliPinMode, EngineLoadOpts,
};
use crate::serve_backend::CliServeBackend;

pub struct ServeOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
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
    pub tool_parser: Option<ToolParser>,
    pub reasoning_parser: Option<ReasoningParser>,
    pub seed: Option<u64>,
}

pub fn run(opts: ServeOpts) -> Result<(), String> {
    // Ensure configured NVMe spill directory exists upfront so O_DIRECT never hits ENOENT.
    if !opts.nvme_dir.as_os_str().is_empty() {
        std::fs::create_dir_all(&opts.nvme_dir)
            .map_err(|e| format!("create nvme_dir `{}`: {e}", opts.nvme_dir.display()))?;
    }

    let (tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;

    let (mut engine, mut load_tel) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: opts.expert_cache_mib,
        kv_resident: opts.kv_resident,
        kv_backing_pages: opts.kv_backing_pages,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: opts.numa_node,
        cpu_threads_override: opts.cpu_threads,
        pin_mode: opts.pin_mode,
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

    // Derive serving DRAM budget strictly from `RamBudgetLedger::remaining_bytes()` AFTER
    // `run_derive_programs` releases `Source` (never subtracting `FileMmapReadOnly` or
    // double-granting budget independently to both `SessionPoolManager` and `SessionStore`).
    let projected_caps = CliServeBackend::capabilities_for_protocol(&protocol);
    let ram_budget_ledger = load_tel.ram_budget().cloned();
    let (pool_dram_budget_bytes, session_dram_budget_bytes) = derive_serve_dram_budgets(
        ram_budget_ledger.as_deref(),
        probe_host_available_ram_bytes(),
        projected_caps.supports_device_state_demote,
    );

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
    if let Some(max_conc) = opts.max_concurrent_offload {
        let cap = max_conc.max(1);
        serve_cfg.max_concurrent_offload = cap;
        serve_cfg.gate_config.hard_max_batch = cap;
    }
    serve_cfg.lifecycle_config.spill_dir = opts.nvme_dir.to_string_lossy().into_owned();

    let model_name = engine.manifest().model.clone();
    let mut backend = CliServeBackend::new(
        engine,
        protocol,
        load_tel.derive_already_completed,
        true,
        session_dram_budget_bytes,
        ram_budget_ledger,
        opts.tool_parser,
        opts.reasoning_parser,
        tokenizer,
        chat_renderer,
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
        session_dram_budget_bytes / (1024 * 1024),
        backend_caps.max_resident_slots,
        backend_caps.supports_batched_decode,
        backend_caps.supports_device_state_demote,
        backend_caps.supports_vision,
        load_tel.total_ms,
        load_tel.kew_buffers_loaded,
    );

    // `run_server` extracts pure-CPU `PromptFrontend` (preserving `supports_vision`) and moves
    // `backend` exclusively into `SchedulerActor` so `Engine` / VMM / workers run `Drop` cleanly.
    run_server(serve_cfg, backend).map_err(|e| format!("serve error: {e}"))
}

/// Computes `(pool_dram_budget_bytes, session_dram_budget_bytes)` from the live post-`derive`
/// [`RamBudgetLedger`] (or half of probed host available RAM when unrestricted), guaranteeing
/// zero double-granting across `SessionPoolManager` and `SessionStore`.
fn derive_serve_dram_budgets(
    ram_budget: Option<&RamBudgetLedger>,
    probed_available_ram: Option<u64>,
    supports_device_state_demote: bool,
) -> (u64, u64) {
    let total_available = match ram_budget {
        Some(ledger) if !ledger.is_unrestricted() => ledger.remaining_bytes(),
        _ => probed_available_ram.map(|avail| avail / 2).unwrap_or(0),
    };
    if supports_device_state_demote {
        // Split budget cleanly between pool cold-session accounting and backend checkpoints.
        let pool_share = total_available / 2;
        let session_share = total_available.saturating_sub(pool_share);
        (pool_share, session_share)
    } else {
        // Pool never demotes sessions to `DramCold` when `supports_device_state_demote == false`,
        // so 100% of remaining RAM budget is governed by `SessionStore` + `RamBudgetLedger`.
        (0, total_available)
    }
}

/// Resolves hardware VMM granularity, falling back to [`DEFAULT_VMM_GRANULARITY_BYTES`] ONLY when
/// the driver returned `0` (preserving sub-2 MiB granularities on embedded/`aarch64`/UMA GPUs).
fn resolve_vmm_granularity(probed: u64) -> u64 {
    match probed {
        0 => DEFAULT_VMM_GRANULARITY_BYTES,
        g => g,
    }
}

/// Live physical GPU VMM allocation snapshot for one elastic state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LiveVmmStateBounds {
    active_bytes: u64,
    reserved_bytes: u64,
    min_bytes: Option<u64>,
}

/// Derives `(min_bytes, initial_bytes, max_bytes)` directly from `Protocol::StateInfo`
/// (`min_bytes_resolved`, `initial_bytes_resolved`, `max_reserved_bytes_resolved`) intersected
/// with live GPU VMM `reserved_bytes` and `state_min_bytes()` (zero `state_capacities` heuristics).
fn resolve_live_state_bounds(info: Option<&StateInfo>, live: LiveVmmStateBounds, chunk_bytes: u64) -> (u64, u64, u64) {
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

/// Synchronizes [`ServeConfig::vmm_config`] against live physical GPU Pass A/B `vram_vmm` state
/// regions (`LiveVmmStateBounds`, filtered strictly to `is_state_vmm`):
/// - Sets `chunk_bytes = live_chunk_bytes` in BOTH directions (not only upward), matching actual
///   GPU `VramVmmPool::chunk_bytes()`.
/// - Derives `kv_min_bytes`/`kv_initial_bytes`/`kv_max_bytes`,
///   `gdn_min_bytes`/`gdn_initial_bytes`/`gdn_max_bytes`, and `expert_cache` bounds directly from
///   `Protocol::StateInfo::{min_bytes_resolved, initial_bytes_resolved, max_reserved_bytes_resolved}`
///   intersected with live GPU VMM `reserved_bytes` and `state_min_bytes()` (zero heuristics).
/// - Updates `secondary_vmm_fixed_bytes` from live `active_bytes` of any secondary VMM states.
fn apply_live_vmm_bounds(
    serve_cfg: &mut ServeConfig,
    protocol: &Protocol,
    live_states: &BTreeMap<String, LiveVmmStateBounds>,
    live_chunk_bytes: Option<u64>,
    min_vmm_chunk: u64,
) {
    // Always align `chunk_bytes` to the actual live GPU VMM chunk step (up OR down).
    if let Some(chunk) = live_chunk_bytes {
        if chunk.is_power_of_two() && chunk > 0 {
            serve_cfg.vmm_config.chunk_bytes = chunk;
            if serve_cfg.vmm_config.total_vmm_bytes < chunk {
                serve_cfg.vmm_config.total_vmm_bytes = chunk;
            }
        }
    }
    let chunk = serve_cfg.vmm_config.chunk_bytes;

    // Only apply bounds to states that are genuinely elastic `vram_vmm` (filtered both by
    // `VmmLedgerConfig::from_protocol_with_machine` and live `is_state_vmm` `live_states`).
    if let Some(kv_name) = serve_cfg.vmm_config.kv_state_name.clone() {
        if let Some(&live) = live_states.get(&kv_name) {
            let (min_b, init_b, max_b) = resolve_live_state_bounds(protocol.state_info(&kv_name), live, chunk);
            serve_cfg.vmm_config.kv_min_bytes = min_b;
            serve_cfg.vmm_config.kv_initial_bytes = Some(init_b);
            serve_cfg.vmm_config.kv_max_bytes = Some(max_b);
        } else {
            serve_cfg.vmm_config.kv_state_name = None;
            serve_cfg.vmm_config.kv_initial_bytes = None;
            serve_cfg.vmm_config.kv_max_bytes = None;
            serve_cfg.vmm_config.kv_min_bytes = 0;
        }
    }

    if let Some(gdn_name) = serve_cfg.vmm_config.gdn_state_name.clone() {
        if let Some(&live) = live_states.get(&gdn_name) {
            let (min_b, init_b, max_b) = resolve_live_state_bounds(protocol.state_info(&gdn_name), live, chunk);
            serve_cfg.vmm_config.gdn_min_bytes = min_b;
            serve_cfg.vmm_config.gdn_initial_bytes = Some(init_b);
            serve_cfg.vmm_config.gdn_max_bytes = Some(max_b);
        } else {
            serve_cfg.vmm_config.gdn_state_name = None;
            serve_cfg.vmm_config.gdn_initial_bytes = None;
            serve_cfg.vmm_config.gdn_max_bytes = None;
            serve_cfg.vmm_config.gdn_min_bytes = 0;
        }
    }

    // Sync any secondary `vram_vmm` states from actual live `active_bytes`.
    if !serve_cfg.vmm_config.secondary_vmm_state_names.is_empty() {
        let mut live_sec = 0u64;
        for sname in &serve_cfg.vmm_config.secondary_vmm_state_names {
            if let Some(live) = live_states.get(sname) {
                live_sec = live_sec.saturating_add(live.active_bytes);
            }
        }
        serve_cfg.vmm_config.secondary_vmm_fixed_bytes = live_sec;
    }

    if serve_cfg.vmm_config.kv_min_bytes == 0
        && serve_cfg.vmm_config.gdn_min_bytes == 0
        && serve_cfg.vmm_config.total_vmm_bytes < serve_cfg.vmm_config.chunk_bytes
        && min_vmm_chunk.is_power_of_two()
        && min_vmm_chunk <= serve_cfg.vmm_config.total_vmm_bytes
    {
        serve_cfg.vmm_config.chunk_bytes = min_vmm_chunk;
    }

    if let Some(ep_name) = serve_cfg.vmm_config.expert_cache_state_name.clone() {
        if let Some(&live) = live_states.get(&ep_name) {
            let (ep_min, _, ep_max) =
                resolve_live_state_bounds(protocol.state_info(&ep_name), live, serve_cfg.vmm_config.chunk_bytes);
            serve_cfg.vmm_config.expert_cache_max_bytes = Some(match serve_cfg.vmm_config.expert_cache_max_bytes {
                Some(existing) => existing.min(ep_max).max(live.active_bytes),
                None => ep_max,
            });
            serve_cfg.vmm_config.expert_cache_min_bytes = ep_min;
        } else {
            serve_cfg.vmm_config.expert_cache_state_name = None;
            serve_cfg.vmm_config.expert_cache_min_bytes = 0;
            serve_cfg.vmm_config.expert_cache_max_bytes = Some(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::{verify, Manifest};
    use kern_edge_pool::{ElasticVmmLedger, PoolError, VmmResizeAction};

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

    use kern_edge_serve::{PromptFrontend, SimBackend};

    fn live_bounds(active_bytes: u64, reserved_bytes: u64, min_bytes: Option<u64>) -> LiveVmmStateBounds {
        LiveVmmStateBounds { active_bytes, reserved_bytes, min_bytes }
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
    fn derive_serve_dram_budgets_reads_remaining_ledger_without_double_granting() {
        let ledger = RamBudgetLedger::new(1024 * MIB);
        let _guard = ledger.try_reserve(256 * MIB).expect("reserve weights");
        let (pool_b, sess_b) = derive_serve_dram_budgets(Some(&ledger), Some(64 * 1024 * MIB), false);
        assert_eq!(pool_b, 0);
        assert_eq!(sess_b, 768 * MIB);
        assert_eq!(pool_b + sess_b, 768 * MIB, "must never double-grant remaining RAM budget");

        // With `supports_device_state_demote == true`, budget splits cleanly without double-granting.
        let (pool_d, sess_d) = derive_serve_dram_budgets(Some(&ledger), Some(64 * 1024 * MIB), true);
        assert_eq!(pool_d, 384 * MIB);
        assert_eq!(sess_d, 384 * MIB);
        assert_eq!(pool_d + sess_d, 768 * MIB);

        // When unrestricted (`limit_bytes == 0`), fall back to half of probed available RAM.
        let unres = RamBudgetLedger::new(0);
        let (pool_u, sess_u) = derive_serve_dram_budgets(Some(&unres), Some(16 * 1024 * MIB), false);
        assert_eq!(pool_u, 0);
        assert_eq!(sess_u, 8 * 1024 * MIB);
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
