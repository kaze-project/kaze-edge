//! `kern-edge serve`: launches the lightweight `axum` + `tokio` OpenAI/Anthropic HTTP/SSE server.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use kern_edge_manifest::{Protocol, ReasoningParser, ToolParser};
use kern_edge_mem::parse_byte_size;
use kern_edge_pool::DEFAULT_VMM_GRANULARITY_BYTES;
use kern_edge_serve::{describe_server, run_server, ServeConfig};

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
}

pub fn run(opts: ServeOpts) -> Result<(), String> {
    let (tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;

    let (engine, load_tel) = build_engine(&EngineLoadOpts {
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

    let protocol = engine.protocol().cloned().ok_or_else(|| {
        Protocol::check_with_machine(engine.verified(), engine.machine.as_ref())
            .err()
            .map(|e| format!("manifest does not satisfy serving Protocol:\n{e}"))
            .unwrap_or_else(|| "manifest does not satisfy serving Protocol".to_string())
    })?;

    let vmm_gran = resolve_vmm_granularity(engine.memory().vmm_granularity_bytes());
    let live_chunk_bytes =
        [protocol.kv_state.as_deref(), protocol.per_seq_state.as_deref(), protocol.byte_pool_state.as_deref()]
            .into_iter()
            .flatten()
            .filter_map(|sname| engine.memory().state_vmm_chunk_bytes(sname))
            .max();
    let min_vmm_chunk = live_chunk_bytes.unwrap_or(vmm_gran);
    let live_states: BTreeMap<String, (u64, u64)> =
        [protocol.kv_state.as_deref(), protocol.per_seq_state.as_deref(), protocol.byte_pool_state.as_deref()]
            .into_iter()
            .flatten()
            .filter_map(|sname| {
                engine.memory().state(sname).map(|st| (sname.to_string(), (st.active_bytes, st.reserved_bytes)))
            })
            .collect();
    let managed_vmm_active: u64 = live_states.values().map(|&(active, _)| active).sum();
    let live_vmm_active =
        if managed_vmm_active > 0 { managed_vmm_active } else { engine.memory().vram_vmm_active_bytes() };
    let total_vmm_bytes = if live_vmm_active > 0 { live_vmm_active.max(min_vmm_chunk) } else { min_vmm_chunk };

    // Derive KV/session DRAM budget from `--ram-budget`, `machine.toml`, or live host OS RAM probe
    // (never hardcode a fixed GiB constant).
    let used_host_ram_bytes = ((load_tel.host_pinned_mib + load_tel.host_mapped_mib) * 1024.0 * 1024.0) as u64;
    let configured_ram_budget = if let Some(ref s) = opts.ram_budget {
        Some(parse_byte_size(s).map_err(|e| e.to_string())?)
    } else if let Some(ref mcfg) = engine.machine {
        (mcfg.host.ram_budget_mib > 0).then_some(mcfg.host.ram_budget_mib.saturating_mul(1024 * 1024))
    } else {
        None
    };
    let dram_budget_bytes = match configured_ram_budget {
        Some(total_ram) if total_ram > 0 => total_ram.saturating_sub(used_host_ram_bytes).max(1),
        _ => probe_host_available_ram_bytes().map(|avail| avail / 2).unwrap_or(0),
    };

    let mut serve_cfg = ServeConfig::from_protocol_with_machine(
        engine.verified(),
        &protocol,
        engine.machine.as_ref(),
        opts.host.clone(),
        opts.port,
        total_vmm_bytes,
        vmm_gran,
        dram_budget_bytes,
    );
    apply_live_vmm_bounds(&mut serve_cfg, &protocol, &live_states, live_chunk_bytes, min_vmm_chunk);
    if let Some(max_conc) = opts.max_concurrent_offload {
        let cap = max_conc.max(1);
        serve_cfg.max_concurrent_offload = cap;
        serve_cfg.gate_config.hard_max_batch = cap;
    }
    serve_cfg.lifecycle_config.spill_dir = opts.nvme_dir.to_string_lossy().into_owned();

    let model_name = engine.manifest().model.clone();
    let backend = Arc::new(CliServeBackend::new(
        engine,
        protocol,
        load_tel.derive_already_completed,
        dram_budget_bytes,
        opts.tool_parser,
        opts.reasoning_parser,
        tokenizer,
        chat_renderer,
    )?);

    eprintln!(
        "{} vram_vmm={} MiB dram_budget={} MiB load_ms={:.1} kew_bufs={}",
        describe_server(&model_name, &serve_cfg),
        backend.total_vmm_active_bytes() / (1024 * 1024),
        dram_budget_bytes / (1024 * 1024),
        load_tel.total_ms,
        load_tel.kew_buffers_loaded,
    );

    run_server(serve_cfg, backend).map_err(|e| format!("serve error: {e}"))
}

/// Resolves hardware VMM granularity, falling back to [`DEFAULT_VMM_GRANULARITY_BYTES`] ONLY when
/// the driver returned `0` (preserving sub-2 MiB granularities on embedded/`aarch64`/UMA GPUs).
fn resolve_vmm_granularity(probed: u64) -> u64 {
    match probed {
        0 => DEFAULT_VMM_GRANULARITY_BYTES,
        g => g,
    }
}

/// Synchronizes [`ServeConfig::vmm_config`] against live physical GPU Pass A/B state regions
/// (`(active_bytes, reserved_bytes)`):
/// - Always sets `kv_initial_bytes` / `gdn_initial_bytes` to live `active_bytes` so
///   `ElasticVmmLedger` initializes in exact parity with physical GPU VRAM (preserving
///   shrink-before-grow and strictly shrinking VRAM on idle `/v1/vram` reservations).
/// - Always sets `kv_max_bytes` / `gdn_max_bytes` (and caps `expert_cache_max_bytes`) to
///   `reserved_bytes.max(active_bytes)` regardless of whether `fill: "state_capacity"` is present.
/// - Pins `kv_min_bytes` / `gdn_min_bytes` to `active_bytes` for fixed-layout states lacking
///   `fill: "state_capacity"`, and `0` for elastic `state_capacity` states.
fn apply_live_vmm_bounds(
    serve_cfg: &mut ServeConfig,
    protocol: &Protocol,
    live_states: &BTreeMap<String, (u64, u64)>,
    live_chunk_bytes: Option<u64>,
    min_vmm_chunk: u64,
) {
    if let Some(chunk) = live_chunk_bytes {
        if chunk.is_power_of_two() && chunk > serve_cfg.vmm_config.chunk_bytes {
            serve_cfg.vmm_config.chunk_bytes = chunk;
            if serve_cfg.vmm_config.total_vmm_bytes < chunk {
                serve_cfg.vmm_config.total_vmm_bytes = chunk;
            }
        }
    }
    if let Some(kv_name) = protocol.kv_state.as_deref() {
        if let Some(&(active_bytes, reserved_bytes)) = live_states.get(kv_name) {
            serve_cfg.vmm_config.kv_initial_bytes = Some(active_bytes);
            serve_cfg.vmm_config.kv_max_bytes = Some(reserved_bytes.max(active_bytes));
            serve_cfg.vmm_config.kv_min_bytes =
                if protocol.state_capacities.contains_key(kv_name) { 0 } else { active_bytes };
        }
    }
    if let Some(gdn_name) = protocol.per_seq_state.as_deref() {
        if let Some(&(active_bytes, reserved_bytes)) = live_states.get(gdn_name) {
            serve_cfg.vmm_config.gdn_initial_bytes = Some(active_bytes);
            serve_cfg.vmm_config.gdn_max_bytes = Some(reserved_bytes.max(active_bytes));
            serve_cfg.vmm_config.gdn_min_bytes =
                if protocol.state_capacities.contains_key(gdn_name) { 0 } else { active_bytes };
        }
    }
    if serve_cfg.vmm_config.kv_min_bytes == 0
        && serve_cfg.vmm_config.gdn_min_bytes == 0
        && serve_cfg.vmm_config.total_vmm_bytes < serve_cfg.vmm_config.chunk_bytes
        && min_vmm_chunk.is_power_of_two()
        && min_vmm_chunk <= serve_cfg.vmm_config.total_vmm_bytes
    {
        serve_cfg.vmm_config.chunk_bytes = min_vmm_chunk;
    }
    if let Some(ep_name) = protocol.byte_pool_state.as_deref() {
        if let Some(&(active_bytes, reserved_bytes)) = live_states.get(ep_name) {
            let ep_cap = reserved_bytes.max(active_bytes);
            serve_cfg.vmm_config.expert_cache_max_bytes = Some(match serve_cfg.vmm_config.expert_cache_max_bytes {
                Some(existing) => existing.min(ep_cap),
                None => ep_cap,
            });
            let chunk = serve_cfg.vmm_config.chunk_bytes;
            let aligned_ep_active = if chunk.is_power_of_two() { active_bytes & !(chunk - 1) } else { active_bytes };
            if !protocol.state_capacities.contains_key(ep_name)
                || serve_cfg.vmm_config.expert_cache_min_bytes > aligned_ep_active
            {
                serve_cfg.vmm_config.expert_cache_min_bytes = aligned_ep_active;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::{verify, Manifest};
    use kern_edge_pool::{ElasticVmmLedger, VmmResizeAction};

    const MIB: u64 = 1024 * 1024;

    fn build_vmm_serve_manifest(elastic_kv_and_gdn: bool) -> Manifest {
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
                "kv_cache": { "kind": "paged_tokens", "arena": "elastic", "bytes_per_token": 1024, "page_tokens": 16, "initial_pages": 16 },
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

    #[test]
    fn apply_live_vmm_bounds_syncs_elastic_startup_caps_and_prevents_idle_vram_inversion() {
        let m = build_vmm_serve_manifest(true);
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check_with_machine(&verified, None).expect("proto");

        // Live GPU Pass A/B allocations: kv=256 MiB (reserved 512 MiB), gdn=128 MiB (reserved 256 MiB), expert=1024 MiB (reserved 2048 MiB).
        let live_states = BTreeMap::from([
            ("kv_cache".to_string(), (256 * MIB, 512 * MIB)),
            ("gdn_rec".to_string(), (128 * MIB, 256 * MIB)),
            ("expert_cache".to_string(), (1024 * MIB, 2048 * MIB)),
        ]);
        let total_vmm = (256 + 128 + 1024) * MIB;
        let mut cfg = ServeConfig::from_protocol_with_machine(
            &verified,
            &proto,
            None,
            "127.0.0.1".into(),
            8000,
            total_vmm,
            2 * MIB,
            1024 * MIB,
        );
        apply_live_vmm_bounds(&mut cfg, &proto, &live_states, Some(64 * MIB), 64 * MIB);

        // Elastic states keep min_bytes = 0 while ALWAYS recording live initial_bytes and reserved max_bytes.
        assert_eq!(cfg.vmm_config.kv_min_bytes, 0);
        assert_eq!(cfg.vmm_config.kv_initial_bytes, Some(256 * MIB));
        assert_eq!(cfg.vmm_config.kv_max_bytes, Some(512 * MIB));
        assert_eq!(cfg.vmm_config.gdn_min_bytes, 0);
        assert_eq!(cfg.vmm_config.gdn_initial_bytes, Some(128 * MIB));
        assert_eq!(cfg.vmm_config.gdn_max_bytes, Some(256 * MIB));
        assert_eq!(cfg.vmm_config.expert_cache_max_bytes, Some(2048 * MIB));

        let mut ledger = ElasticVmmLedger::new(cfg.vmm_config).expect("init ledger");
        assert_eq!(ledger.kv_mapped_bytes(), 256 * MIB);
        assert_eq!(ledger.gdn_mapped_bytes(), 128 * MIB);
        assert_eq!(ledger.expert_mapped_bytes(), 1024 * MIB);

        // Idle `/v1/vram` reservation of 128 MiB (< kv_init + gdn_init) MUST shrink kv/gdn BEFORE any expert adjust
        // and NEVER grow physical VRAM past `total_vmm`.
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
            assert!(
                live_kv + live_gdn + live_ep <= total_vmm,
                "intermediate VRAM oversubscribed: kv={live_kv}, gdn={live_gdn}, ep={live_ep}"
            );
        }
        assert!(live_kv + live_gdn + live_ep <= total_vmm - 128 * MIB);

        // Requesting KV above `kv_max_bytes` (512 MiB) caps `kv_mapped_bytes` at `reserved_bytes`
        // (never emitting a GrowState past `kv_cache`'s virtual reservation ceiling).
        let grow_actions = ledger.reconcile(640 * MIB, 0).expect("capped reconcile");
        assert_eq!(ledger.kv_mapped_bytes(), 512 * MIB);
        for act in &grow_actions {
            if let VmmResizeAction::GrowState { state_name, target_bytes, .. } = act {
                if state_name == "kv_cache" {
                    assert!(*target_bytes <= 512 * MIB, "kv grow {target_bytes} exceeded reserved_bytes");
                }
            }
        }
    }

    #[test]
    fn apply_live_vmm_bounds_pins_min_bytes_for_fixed_layout_states_without_state_capacity() {
        let m = build_vmm_serve_manifest(false);
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check_with_machine(&verified, None).expect("proto");

        let live_states = BTreeMap::from([
            ("kv_cache".to_string(), (256 * MIB, 512 * MIB)),
            ("gdn_rec".to_string(), (128 * MIB, 256 * MIB)),
            ("expert_cache".to_string(), (1024 * MIB, 2048 * MIB)),
        ]);
        let total_vmm = (256 + 128 + 1024) * MIB;
        let mut cfg = ServeConfig::from_protocol_with_machine(
            &verified,
            &proto,
            None,
            "127.0.0.1".into(),
            8000,
            total_vmm,
            2 * MIB,
            1024 * MIB,
        );
        apply_live_vmm_bounds(&mut cfg, &proto, &live_states, Some(64 * MIB), 64 * MIB);

        assert_eq!(cfg.vmm_config.kv_min_bytes, 256 * MIB);
        assert_eq!(cfg.vmm_config.kv_initial_bytes, Some(256 * MIB));
        assert_eq!(cfg.vmm_config.kv_max_bytes, Some(512 * MIB));
        assert_eq!(cfg.vmm_config.gdn_min_bytes, 128 * MIB);
        assert_eq!(cfg.vmm_config.gdn_initial_bytes, Some(128 * MIB));
        assert_eq!(cfg.vmm_config.gdn_max_bytes, Some(256 * MIB));
    }
}
