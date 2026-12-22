#![forbid(unsafe_code)]

use kaze_edge_manifest::{Protocol, SpillPolicy, Verified};
use kaze_edge_pool::*;
use std::collections::BTreeMap;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const ANCHOR_THINK_END: u32 = 1001;
const ANCHOR_TOOL_CALL_END: u32 = 1002;
const ANCHOR_TOOL_OUTPUT_END: u32 = 1003;
const MEDIA_PLACEHOLDER_TOKEN: u32 = 1004;

fn default_anchor_map() -> BTreeMap<u32, String> {
    let mut m = BTreeMap::new();
    m.insert(ANCHOR_THINK_END, "</think>".to_string());
    m.insert(ANCHOR_TOOL_CALL_END, "</tool_call>".to_string());
    m.insert(ANCHOR_TOOL_OUTPUT_END, "</tool_output>".to_string());
    m
}

fn test_vmm_cfg(total_vmm_bytes: u64, chunk_bytes: u64, expert_cache_min_bytes: u64) -> VmmLedgerConfig {
    VmmLedgerConfig {
        total_vmm_bytes,
        chunk_bytes,
        expert_cache_min_bytes,
        kv_state_name: Some("kv_cache".to_string()),
        gdn_state_name: Some("gdn_rec".to_string()),
        expert_cache_state_name: Some("expert_cache".to_string()),
        ..VmmLedgerConfig::default()
    }
}

fn test_lifecycle_cfg() -> LifecycleConfig {
    LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 128 * MIB,
        ..LifecycleConfig::default()
    }
}

fn test_moe_gate_cfg() -> ConcurrencyGateConfig {
    ConcurrencyGateConfig {
        num_experts_per_layer: 256,
        top_k: 8,
        hard_max_batch: 8,
        ..ConcurrencyGateConfig::default()
    }
}

fn verify_vmm_actions_never_oversubscribe(
    initial_kv: u64,
    initial_gdn: u64,
    initial_expert: u64,
    total_vmm: u64,
    actions: &[VmmResizeAction],
) {
    let mut kv = initial_kv;
    let mut gdn = initial_gdn;
    let mut exp = initial_expert;
    for a in actions {
        match a {
            VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
            | VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                match state_name.as_str() {
                    "kv_cache" => kv = *target_bytes,
                    "gdn_rec" => gdn = *target_bytes,
                    "expert_cache" => exp = *target_bytes,
                    _ => {}
                }
                assert!(
                    kv + gdn + exp <= total_vmm,
                    "transient VRAM oversubscription: kv={kv} gdn={gdn} exp={exp} > total={total_vmm}"
                );
            }
            VmmResizeAction::UpdateStateCapacityScalar { .. } => {}
        }
    }
}

#[test]
fn vmm_elastic_sliding_shrinks_before_grows_and_reclaims_immediately() {
    let cfg = VmmLedgerConfig { expert_cache_max_bytes: Some(30 * GIB), ..test_vmm_cfg(18 * GIB, 64 * MIB, 4 * GIB) };
    let mut ledger = ElasticVmmLedger::new(cfg).unwrap();
    assert_eq!(ledger.expert_mapped_bytes(), 18 * GIB);
    assert_eq!(ledger.kv_mapped_bytes(), 0);
    assert_eq!(ledger.gdn_mapped_bytes(), 0);
    assert_eq!(ledger.budget().expert_cache_bytes, 18 * GIB);

    // Grow KV (1.5 GiB) + GDN (128 MiB): MUST shrink expert_cache tail FIRST!
    let (k0, g0, e0) = (ledger.kv_mapped_bytes(), ledger.gdn_mapped_bytes(), ledger.expert_mapped_bytes());
    let actions = ledger.reconcile(1536 * MIB, 128 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(k0, g0, e0, 18 * GIB, &actions);
    assert!(matches!(
        &actions[0],
        VmmResizeAction::ShrinkState {
            state_name,
            shrink_tail_first: true,
            ..
        } if state_name == "expert_cache"
    ));
    assert!(actions.iter().any(|a| matches!(
        a,
        VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes }
            if state_name == "expert_cache" && *active_bytes == 18 * GIB - 1664 * MIB
    )));
    assert_eq!(ledger.kv_mapped_bytes(), 1536 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 128 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 18 * GIB - 1664 * MIB);

    // Demote back to 0: KV/GDN shrink FIRST, then expert_cache immediately reclaims all 18 GiB!
    let (k1, g1, e1) = (ledger.kv_mapped_bytes(), ledger.gdn_mapped_bytes(), ledger.expert_mapped_bytes());
    let reclaim = ledger.reconcile(0, 0).unwrap();
    verify_vmm_actions_never_oversubscribe(k1, g1, e1, 18 * GIB, &reclaim);
    assert!(reclaim.iter().any(|a| matches!(
        a,
        VmmResizeAction::GrowState { state_name, target_bytes, .. }
            if state_name == "expert_cache" && *target_bytes == 18 * GIB
    )));
    assert_eq!(ledger.expert_mapped_bytes(), 18 * GIB);

    // Attempting to exceed `total - expert_min` (14 GiB) MUST fail closed with OutOfCapacity!
    let err = ledger.reconcile(14 * GIB, 64 * MIB).unwrap_err();
    assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    assert_eq!(ledger.expert_mapped_bytes(), 18 * GIB);
}

#[test]
fn vmm_config_from_protocol_respects_states_max_bytes_and_aligned_chunk() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-vmm-test",
      "constants": { "SLOT_BYTES": 2097152, "NUM_SLOTS": 12288 },
      "arenas": {
        "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
        "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" },
        "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
      },
      "states": {
        "kv_cache":     { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16, "backing_arena": "ram_pool", "spill_arena": "ssd_ro", "spill_policy": "spill_cost" },
        "gdn_rec":      { "arena": "elastic", "kind": "per_seq", "bytes_per_seq": 16777216 },
        "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 2147483648, "max_bytes": { "mul": ["NUM_SLOTS", "SLOT_BYTES"] }, "shrink_tail_first": true }
      },
      "buffers": {},
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "op0": {
          "params": ["inout state@elastic", "inout state@elastic", "inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_cache" }, { "state": "gdn_rec" }, { "state": "expert_cache" }] }] }
      }
    }"#;
    let verified = Verified::from_json_str(json, None).unwrap();
    let proto = Protocol::check(&verified).unwrap();
    let cfg = VmmLedgerConfig::from_protocol(&proto, 17 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    // chunk_mib = 64 MiB > gran = 2 MiB -> chunk_bytes MUST align to 64 MiB!
    assert_eq!(cfg.chunk_bytes, 64 * MIB);
    assert_eq!(cfg.expert_cache_min_bytes, 2 * GIB);
    assert_eq!(cfg.expert_cache_max_bytes, Some(12_288 * 2 * MIB));
    // Without `state_capacity`, `Protocol` resolves fixed floors from `StateInfo`:
    // kv_cache = 1024 fallback pages * 64 KiB = 64 MiB; gdn_rec = (1 + 1) * 16 MiB = 32 MiB.
    assert_eq!(cfg.kv_min_bytes, 64 * MIB);
    assert_eq!(cfg.kv_initial_bytes, Some(64 * MIB));
    assert_eq!(cfg.gdn_min_bytes, 32 * MIB);
    assert_eq!(cfg.gdn_initial_bytes, Some(32 * MIB));
    assert_eq!(cfg.gdn_max_bytes, Some(32 * MIB));
    assert_eq!(cfg.spill_policy, SpillPolicy::SpillCost);
    assert!(cfg.kv_has_dram_backing);
    assert!(!cfg.gdn_has_dram_backing);
    let ledger = ElasticVmmLedger::new(cfg).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 64 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 32 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 17 * GIB - 128 * MIB);
    assert!(
        ledger.kv_mapped_bytes() + ledger.gdn_mapped_bytes() + ledger.expert_mapped_bytes()
            <= ledger.total_aligned_bytes()
    );
    let expected_ratio = ((17 * GIB - 128 * MIB) as f64) / ((12_288 * 2 * MIB) as f64);
    assert!((ledger.expert_residency_ratio(Some(12_288 * 2 * MIB)).unwrap() - expected_ratio).abs() < 1e-4);
    assert_eq!(ledger.expert_residency_ratio(None), None);
    assert_eq!(ledger.expert_residency_ratio(Some(0)), None);

    // Zero constant-name sniffing: without BytePool::max_bytes, constants named EXPERT_BYTES/TOTAL_EXPERTS are ignored.
    let no_max_json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-no-max-test",
      "constants": { "EXPERT_BYTES": 2097152, "TOTAL_EXPERTS": 8192 },
      "arenas": {
        "elastic": { "tier": "vram_vmm", "chunk_mib": 1, "min_mib": 1 }
      },
      "states": {
        "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 4194304, "shrink_tail_first": true }
      },
      "buffers": {},
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "op0": {
          "params": ["inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": ["EXPERT_BYTES", "TOTAL_EXPERTS", 1], "block": [32, 1, 1] }] }
        }
      },
      "programs": {
        "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "expert_cache" }] }] }
      }
    }"#;
    let v_nomax = Verified::from_json_str(no_max_json, None).unwrap();
    let p_nomax = Protocol::check(&v_nomax).unwrap();
    let cfg_nomax = VmmLedgerConfig::from_protocol(&p_nomax, GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    assert_eq!(cfg_nomax.kv_state_name, None);
    assert_eq!(cfg_nomax.gdn_state_name, None);
    assert_eq!(cfg_nomax.expert_cache_state_name.as_deref(), Some("expert_cache"));
    assert_eq!(cfg_nomax.expert_cache_max_bytes, None);
    // chunk_mib = 1 MiB < gran = 2 MiB -> chunk_bytes aligns up to gran (2 MiB).
    assert_eq!(cfg_nomax.chunk_bytes, DEFAULT_VMM_GRANULARITY_BYTES);
}

#[test]
fn radix_prefix_sharing_splits_preserve_kv_bytes_and_gdn_anchors() {
    let mut tree = RadixPrefixTree::new(16, 65_536, default_anchor_map());

    // Main Agent inserts 64 tokens (4 pages = 256 KiB) with `</tool_output>` at pos 32 and `</think>` at pos 48.
    let mut main_toks: Vec<u32> = (1..=64).collect();
    main_toks[31] = ANCHOR_TOOL_OUTPUT_END; // pos 32: </tool_output>
    main_toks[47] = ANCHOR_THINK_END; // pos 48: </think>

    let m1 = tree.insert_or_match(&main_toks, 100, StorageTier::Vram);
    assert_eq!(m1.matched_tokens, 0);
    assert_eq!(m1.newly_allocated_kv_bytes, 4 * 65_536);
    assert_eq!(m1.detected_new_anchors.len(), 2);
    assert_eq!(m1.detected_new_anchors[0], (32, ANCHOR_TOOL_OUTPUT_END, "</tool_output>".to_string()));
    assert_eq!(m1.detected_new_anchors[1], (48, ANCHOR_THINK_END, "</think>".to_string()));

    // Attach GDN checkpoints at BOTH anchor boundaries.
    assert!(tree.record_anchor_on_branch(
        m1.leaf_node,
        AnchorCheckpoint {
            checkpoint_id: 1,
            token_id: ANCHOR_TOOL_OUTPUT_END,
            label: "</tool_output>".to_string(),
            token_position: 32,
            gdn_bytes: 16 * MIB,
            tier: StorageTier::Vram,
        }
    ));
    assert!(tree.record_anchor_on_branch(
        m1.leaf_node,
        AnchorCheckpoint {
            checkpoint_id: 2,
            token_id: ANCHOR_THINK_END,
            label: "</think>".to_string(),
            token_position: 48,
            gdn_bytes: 16 * MIB,
            tier: StorageTier::Vram,
        }
    ));

    // Subagent shares the first 36 tokens (past `</tool_output>` at 32, BEFORE `</think>` at 48!)
    // and diverges for 28 new tokens (total 64 tokens = 4 pages).
    let mut sub_toks = main_toks[..36].to_vec();
    sub_toks.extend(2000..2028);

    let m2 = tree.insert_or_match(&sub_toks, 200, StorageTier::Vram);
    assert_eq!(m2.matched_tokens, 36);
    assert_eq!(
        m2.latest_shared_anchor.as_ref().map(|a| (a.checkpoint_id, a.label.as_str())),
        Some((1, "</tool_output>")),
        "split MUST preserve </tool_output> anchor on shared parent and move </think> to main tail!"
    );
    assert_eq!(tree.shared_prefix_tokens(m1.leaf_node, m2.leaf_node), 36);

    // Exact telescoping KV byte check:
    // Shared parent (36 tok = 3 pages) + main tail (36..64 = 1 page) + sub tail (36..64 = 1 page) = 5 pages total!
    let (total_kv, total_anchor_gdn) = tree.total_bytes_in_tier(StorageTier::Vram);
    assert_eq!(total_kv, 5 * 65_536);
    assert_eq!(total_anchor_gdn, 32 * MIB);
}

#[test]
fn radix_union_find_eviction_skips_zero_byte_pinned_subtrees_and_reclaims_exact_bytes() {
    let mut tree = RadixPrefixTree::new(16, 1024, default_anchor_map());

    // Shared prefix P: 32 tokens (2 pages = 2048 B)
    let prefix: Vec<u32> = (1..=32).collect();

    // Branch A (PINNED active session): prefix + [100..116] (1 page = 1024 B)
    let mut toks_a = prefix.clone();
    toks_a.extend(100..116);
    let ma = tree.insert_or_match(&toks_a, 1000, StorageTier::Vram);
    tree.pin_node(ma.leaf_node);

    // Branch B (unpinned 2-level VRAM subtree): prefix + [200..216] -> + [216..232] (2 pages = 2048 B)
    let mut toks_b1 = prefix.clone();
    toks_b1.extend(200..216);
    let mb1 = tree.insert_or_match(&toks_b1, 500, StorageTier::Vram);
    let mut toks_b2 = toks_b1.clone();
    toks_b2.extend(216..232);
    let mb2 = tree.insert_or_match(&toks_b2, 600, StorageTier::Vram);

    // Branch C (unpinned already in DRAM -> 0 reclaimable bytes in VRAM!)
    let mut toks_c = prefix.clone();
    toks_c.extend(300..332);
    let _mc = tree.insert_or_match(&toks_c, 100, StorageTier::Dram);

    // Branch D (unpinned OLDEST VRAM subtree): prefix + [400..448] (3 pages = 3072 B, access t=200)
    let mut toks_d = prefix.clone();
    toks_d.extend(400..448);
    let md = tree.insert_or_match(&toks_d, 200, StorageTier::Vram);

    let (comps, stats) = tree.find_evictable_components(StorageTier::Vram);
    // Root + P + A = 3 protected nodes; Branch C is skipped as 0-byte in VRAM!
    assert_eq!(stats.protected_nodes, 3);
    assert_eq!(stats.zero_byte_unprotected_components_skipped, 1);
    assert_eq!(stats.evictable_components_found, 2);
    assert_eq!(stats.total_reclaimable_bytes, 3072 + 2048);

    // Coldest VRAM component MUST be D (t=200, 3072 B), followed by connected component B (t=600, 2048 B).
    assert_eq!(comps[0].node_ids, vec![md.leaf_node]);
    assert_eq!(comps[0].reclaimable_bytes, 3072);

    // Union-Find merged mb1 and mb2 into ONE connected component ordered bottom-up (mb2 before mb1)!
    assert_eq!(comps[1].node_ids, vec![mb2.leaf_node, mb1.leaf_node]);
    assert_eq!(comps[1].reclaimable_bytes, 2048);

    // Evict D then B; verify P and A remain intact!
    assert_eq!(tree.evict_component(&comps[0]), 3072);
    assert_eq!(tree.evict_component(&comps[1]), 2048);
    assert!(tree.contains_node(ma.leaf_node));
    assert!(!tree.contains_node(md.leaf_node));
    assert!(!tree.contains_node(mb1.leaf_node));
    assert!(!tree.contains_node(mb2.leaf_node));
    assert_eq!(tree.total_bytes_in_tier(StorageTier::Vram), (3072, 0)); // P (2048) + A (1024)
}

#[test]
fn lifecycle_tool_calls_ttl_stop_immediate_demote_tab_blur_and_kv_warm() {
    let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        tool_calls_ttl_ms: 20_000,
        dram_budget_bytes: 0,
        anchor_token_ids: default_anchor_map(),
        ..test_lifecycle_cfg()
    };
    let mut mgr = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // 1. Activate main session (16K tokens = 64 MiB KV + (1+1)*128 MiB = 256 MiB GDN in VRAM)
    let toks: Vec<u32> = (1..=16_384).collect();
    let act = mgr.activate_session("main", &toks, 1_000).unwrap();
    assert_eq!(mgr.session("main").unwrap().state, SessionState::Active);
    assert_eq!(mgr.vmm().kv_mapped_bytes(), 64 * MIB);
    assert_eq!(mgr.vmm().gdn_mapped_bytes(), 256 * MIB);
    assert_eq!(mgr.vmm().expert_mapped_bytes(), 16 * GIB - 320 * MIB);
    assert!(!act.actions.is_empty());

    // 2. Finish with ToolCalls -> stays pinned in VRAM for 20s + schedules async DRAM write-through!
    let tc_actions = mgr.on_finish("main", FinishReason::ToolCalls, 2_000).unwrap();
    assert_eq!(
        mgr.session("main").unwrap().state,
        SessionState::ToolCallsPinned { ttl_until_ms: 22_000, write_through_done: false }
    );
    assert!(tc_actions.iter().any(|a| matches!(
        a,
        PoolAction::ScheduleDramWriteThrough { session_id, kv_bytes, gdn_bytes }
            if session_id == "main" && *kv_bytes == 64 * MIB && *gdn_bytes == 128 * MIB
    )));
    // VRAM MUST NOT be demoted yet!
    assert_eq!(mgr.vmm().expert_mapped_bytes(), 16 * GIB - 320 * MIB);

    // Background write-through finishes.
    mgr.on_write_through_complete("main").unwrap();
    assert_eq!(
        mgr.session("main").unwrap().state,
        SessionState::ToolCallsPinned { ttl_until_ms: 22_000, write_through_done: true }
    );

    // Tick at t=15_000 (before TTL): still pinned!
    assert!(mgr.on_tick(15_000).unwrap().is_empty());

    // Tick at t=22_000 (TTL expired): demotes to DramCold (already_written_through=true) & grows expert_cache!
    let exp_actions = mgr.on_tick(22_000).unwrap();
    assert!(matches!(mgr.session("main").unwrap().state, SessionState::DramCold { demoted_at_ms: 22_000 }));
    assert!(exp_actions.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, already_written_through: true, .. }
            if session_id == "main"
    )));
    assert!(exp_actions.iter().any(|a| matches!(
        a,
        PoolAction::VmmResize(VmmResizeAction::GrowState { state_name, target_bytes, .. })
            if state_name == "expert_cache" && *target_bytes == 16 * GIB
    )));
    assert_eq!(mgr.vmm().expert_mapped_bytes(), 16 * GIB);

    // 3. POST /v1/kv/warm proactively warms DramCold -> Warming + PromoteFromDram!
    let warm_actions = mgr.on_kv_warm("main", 25_000).unwrap();
    assert!(matches!(mgr.session("main").unwrap().state, SessionState::Warming { from_nvme: false, .. }));
    assert!(warm_actions.iter().any(|a| matches!(
        a,
        PoolAction::PromoteFromDram { session_id, .. } if session_id == "main"
    )));
    assert_eq!(mgr.vmm().expert_mapped_bytes(), 16 * GIB - 320 * MIB);

    // 4. Resume Active, then FinishReason::Stop -> IMMEDIATE DemoteToDram + GrowExpertCache!
    mgr.activate_session("main", &toks, 26_000).unwrap();
    let stop_actions = mgr.on_finish("main", FinishReason::Stop, 27_000).unwrap();
    assert!(matches!(mgr.session("main").unwrap().state, SessionState::DramCold { demoted_at_ms: 27_000 }));
    assert!(stop_actions.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, already_written_through: false, .. }
            if session_id == "main"
    )));
    assert!(stop_actions.iter().any(|a| matches!(
        a,
        PoolAction::VmmResize(VmmResizeAction::GrowState { state_name, target_bytes, .. })
            if state_name == "expert_cache" && *target_bytes == 16 * GIB
    )));
    assert_eq!(mgr.vmm().expert_mapped_bytes(), 16 * GIB);

    // 5. Re-activate then tab_blur -> IMMEDIATE DemoteToDram + GrowExpertCache!
    mgr.activate_session("main", &toks, 28_000).unwrap();
    let blur_actions = mgr.on_tab_blur("main", 29_000).unwrap();
    assert!(matches!(mgr.session("main").unwrap().state, SessionState::DramCold { demoted_at_ms: 29_000 }));
    assert!(blur_actions.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, .. } if session_id == "main"
    )));
    assert_eq!(mgr.vmm().expert_mapped_bytes(), 16 * GIB);
}

#[test]
fn lifecycle_spill_cost_gate_and_ram_budget_nvme_spill_vs_drop() {
    // Explicit SpillCost threshold check: 100 MB @ 5 GB/s write (20ms) + 5 GB/s read (20ms) -> 1.25 * 40 = 50ms
    assert!(!SpillCostParams::spill_cost_admit(49.0, 100_000_000, 5.0, 5.0, 1.25));
    assert!(SpillCostParams::spill_cost_admit(51.0, 100_000_000, 5.0, 5.0, 1.25));

    let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
    // Tight DRAM budget = 200 MiB (forces cold sessions through SpillCost gate!)
    let lc_cfg = LifecycleConfig {
        dram_budget_bytes: 200 * MIB,
        spill_cost: SpillCostParams {
            min_ratio: 1.25,
            nvme_write_gbps: 5.0,
            nvme_read_gbps: 5.0,
            prefill_tokens_per_sec: 1200.0,
            quadratic_ms_per_ktoken_sq: 0.02,
        },
        ..test_lifecycle_cfg()
    };
    let mut mgr = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Session 1: tiny 32-token session (~27 ms recompute vs ~67 ms 1.25*IO for 128 MiB GDN) -> SpillCost REJECTS!
    let tiny_toks: Vec<u32> = (1..=32).collect();
    mgr.activate_session("tiny", &tiny_toks, 100).unwrap();
    mgr.on_finish("tiny", FinishReason::Stop, 200).unwrap();

    // Session 2: long 32K codebase session (~27,300 ms recompute >> ~128 ms 1.25*IO for 256 MiB) -> SpillCost ADMITS!
    let mut long_toks: Vec<u32> = (1..=32).collect(); // shares first 32 tokens with `tiny`!
    long_toks.extend(1000..33_736);
    mgr.activate_session("long_codebase", &long_toks, 300).unwrap();
    let stop2 = mgr.on_finish("long_codebase", FinishReason::Stop, 400).unwrap();

    // Pushing over 200 MiB DRAM budget:
    // 1. Oldest cold session `"tiny"` fails SpillCost -> dropped cleanly (NO NVMe write!).
    assert!(stop2.iter().any(|a| matches!(
        a,
        PoolAction::DropColdSession { session_id, reason: DropReason::SpillCostRejected, .. }
            if session_id == "tiny"
    )));
    assert!(mgr.session("tiny").is_none());

    // 2. `"long_codebase"` alone is ~256 MiB > 200 MiB DRAM budget and PASSES SpillCost -> spilled to NVMe!
    assert!(stop2.iter().any(|a| matches!(
        a,
        PoolAction::SpillToNvme { session_id, recompute_ms, io_ms, .. }
            if session_id == "long_codebase" && *recompute_ms > 1.25 * *io_ms
    )));
    assert!(matches!(mgr.session("long_codebase").unwrap().state, SessionState::NvmeSpilled { .. }));
    assert!(mgr.live_dram_usage() <= 200 * MIB);

    // 3. POST /v1/kv/warm on NVMe-spilled session emits PromoteFromNvme + PromoteFromDram!
    let warm = mgr.on_kv_warm("long_codebase", 1000).unwrap();
    assert!(warm.iter().any(|a| matches!(
        a,
        PoolAction::PromoteFromNvme { session_id, .. } if session_id == "long_codebase"
    )));
    assert!(warm.iter().any(|a| matches!(
        a,
        PoolAction::PromoteFromDram { session_id, .. } if session_id == "long_codebase"
    )));
    assert!(matches!(mgr.session("long_codebase").unwrap().state, SessionState::Warming { from_nvme: true, .. }));
}

#[test]
fn scheduler_anti_expert_union_avalanche_gate_and_speculative_priority() {
    let gate = ConcurrencyGate::new(test_moe_gate_cfg());

    // Expert-union miss rate check at ~48% residency:
    // B=1 ~28% miss -> B=8 unrelated ~91% miss.
    let u1 = gate.expected_unique_experts(1, 0.0);
    let u8 = gate.expected_unique_experts(8, 0.0);
    let m1 = gate.expected_miss_rate(u1, 0.48);
    let m8 = gate.expected_miss_rate(u8, 0.48);
    assert!((m1 - 0.28).abs() < 0.03, "expected ~28% miss at B=1, got {m1:.3}");
    assert!((m8 - 0.91).abs() < 0.03, "expected ~91% miss at B=8, got {m8:.3}");

    // Under 48% residency: unrelated requests clamp to B_max_offload=1,
    // shared-prefix subagents safely co-batch to B=2, near-full VRAM (96%) allows B=8!
    assert_eq!(gate.compute_b_max_offload(Some(0.48), 0.0), 1);
    assert_eq!(gate.compute_b_max_offload(Some(0.48), 0.45), 2);
    assert_eq!(gate.compute_b_max_offload(Some(0.96), 0.0), 8);

    // 1. Subagent co-batching preference: picks `sub_shared` (shared 8K codebase) over `unrelated`!
    let cands = vec![
        DecodeCandidate {
            session_id: "main".into(),
            speculative_draft_tokens: 1,
            priority: 10,
            waiting_ms: 5,
            token_count: 16_000,
        },
        DecodeCandidate {
            session_id: "unrelated".into(),
            speculative_draft_tokens: 1,
            priority: 9,
            waiting_ms: 50,
            token_count: 8_000,
        },
        DecodeCandidate {
            session_id: "sub_shared".into(),
            speculative_draft_tokens: 1,
            priority: 5,
            waiting_ms: 2,
            token_count: 12_000,
        },
    ];
    let dec = gate.select_decode_batch(&cands, Some(0.48), |a, b| {
        if (a == "main" && b == "sub_shared") || (a == "sub_shared" && b == "main") {
            8192
        } else {
            0
        }
    });
    assert!(!dec.prefer_speculative_round);
    assert_eq!(dec.selected_sessions, vec!["main", "sub_shared"]);
    assert_eq!(dec.deferred_sessions, vec!["unrelated"]);

    // 2. Single-session lossless speculative step (T=8) beats multi-request offload.
    let mut spec_cands = cands.clone();
    spec_cands[0].speculative_draft_tokens = 8;
    let sdec = gate.select_decode_batch(&spec_cands, Some(0.48), |_, _| 8192);
    assert!(sdec.prefer_speculative_round);
    assert_eq!(sdec.selected_sessions, vec!["main"]);
    assert_eq!(sdec.deferred_sessions.len(), 2);
}

#[test]
fn scheduler_2k_4k_chunked_prefill_interleaving_zero_freeze() {
    let slicer = PrefillTimeSlicer::new(PrefillSlicerConfig::default());
    let active_decode = vec!["main".to_string()];

    // 16K subagent prefill while `main` is actively decoding:
    let job = PrefillJob::new("subagent_prefill", 16_384, 1);
    let plan = slicer.plan_interleaved_schedule(&job, &active_decode);

    let mut covered = 0usize;
    let mut max_consecutive_prefills = 0usize;
    let mut cur_consecutive_prefills = 0usize;
    let mut decode_steps = 0usize;

    for step in &plan {
        match step {
            ScheduledStep::Prefill(chunk) => {
                assert_eq!(chunk.token_offset, covered);
                assert!(chunk.chunk_tokens <= 4096, "chunk {} exceeds 4K bound", chunk.chunk_tokens);
                if !chunk.is_final_chunk {
                    assert!(chunk.chunk_tokens >= 2048, "non-final chunk {} smaller than 2K", chunk.chunk_tokens);
                }
                covered += chunk.chunk_tokens;
                cur_consecutive_prefills += 1;
                max_consecutive_prefills = max_consecutive_prefills.max(cur_consecutive_prefills);
            }
            ScheduledStep::Decode { active_sessions } => {
                assert_eq!(active_sessions, &active_decode);
                cur_consecutive_prefills = 0;
                decode_steps += 1;
            }
        }
    }
    assert_eq!(covered, 16_384);
    assert_eq!(
        max_consecutive_prefills, 1,
        "MUST interleave active decode between EVERY prefill chunk (zero freeze stall!)"
    );
    assert!(decode_steps >= 12);

    // Without active decode, prefill runs at full 4K chunks continuously!
    let idle_plan = slicer.plan_interleaved_schedule(&job, &[]);
    assert_eq!(idle_plan.len(), 4);
    for step in &idle_plan {
        assert!(matches!(step, ScheduledStep::Prefill(PrefillChunkPlan { chunk_tokens: 4096, .. })));
    }
}

#[test]
fn end_to_end_multi_session_agent_plus_subagents_simulation() {
    let vmm_cfg =
        VmmLedgerConfig { expert_cache_max_bytes: Some(30 * GIB), ..test_vmm_cfg(18 * GIB, 64 * MIB, 4 * GIB) };
    let lc_cfg = LifecycleConfig {
        tool_calls_ttl_ms: 20_000,
        dram_budget_bytes: 300 * MIB,
        anchor_token_ids: default_anchor_map(),
        ..test_lifecycle_cfg()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    let gate = ConcurrencyGate::new(test_moe_gate_cfg());
    let mut slicer = PrefillTimeSlicer::new(PrefillSlicerConfig::default());

    // Shared 4K codebase prefix ending with `</tool_output>` anchor.
    let mut codebase_prefix: Vec<u32> = (5_000..9_096).collect();
    codebase_prefix[4095] = ANCHOR_TOOL_OUTPUT_END;

    // 1. Main Agent starts on 4K codebase + 4K conversation (8K total).
    let mut main_toks = codebase_prefix.clone();
    main_toks.extend(10_000..14_096);
    let r_main = pool.activate_session("main", &main_toks, 1_000).unwrap();
    assert_eq!(r_main.prefix_match.detected_new_anchors[0].1, ANCHOR_TOOL_OUTPUT_END);
    pool.record_anchor(
        "main",
        AnchorCheckpoint {
            checkpoint_id: 7,
            token_id: ANCHOR_TOOL_OUTPUT_END,
            label: "</tool_output>".to_string(),
            token_position: 4096,
            gdn_bytes: 64 * MIB,
            tier: StorageTier::Vram,
        },
    )
    .unwrap();

    // 2. Subagent 1 forks off the same 4K codebase prefix (reuses 4K KV + `</tool_output>` GDN anchor!).
    let mut sub1_toks = codebase_prefix.clone();
    sub1_toks.extend(20_000..22_048);
    let r_sub1 = pool.activate_session("sub1", &sub1_toks, 1_500).unwrap();
    assert_eq!(r_sub1.prefix_match.matched_tokens, 4096);
    assert_eq!(r_sub1.prefix_match.latest_shared_anchor.as_ref().map(|a| a.checkpoint_id), Some(7));
    assert_eq!(pool.shared_prefix_tokens("main", "sub1"), 4096);

    // 3. Unrelated Tab 2 opens with 32K prompt, finishes with Stop -> immediately demotes to DRAM!
    let tab2_toks: Vec<u32> = (90_000..122_768).collect();
    pool.activate_session("tab2", &tab2_toks, 2_000).unwrap();
    let tab2_stop = pool.on_finish("tab2", FinishReason::Stop, 2_500).unwrap();
    assert!(tab2_stop.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert!(tab2_stop.iter().any(|a| matches!(
        a,
        PoolAction::VmmResize(VmmResizeAction::GrowState { state_name, .. })
            if state_name == "expert_cache"
    )));

    // 4. Concurrency gate checks active residency (~57% of 30 GiB) and co-batches `[main, sub1]`!
    let residency = pool.vmm().expert_residency_ratio(Some(30 * GIB));
    let decision = gate.select_decode_batch(
        &[
            DecodeCandidate {
                session_id: "main".into(),
                speculative_draft_tokens: 1,
                priority: 10,
                waiting_ms: 0,
                token_count: main_toks.len(),
            },
            DecodeCandidate {
                session_id: "sub1".into(),
                speculative_draft_tokens: 1,
                priority: 8,
                waiting_ms: 0,
                token_count: sub1_toks.len(),
            },
        ],
        residency,
        |a, b| pool.shared_prefix_tokens(a, b),
    );
    assert_eq!(decision.selected_sessions, vec!["main", "sub1"]);

    // 5. Subagent 2 arrives with 8K prompt: time-slicer interleaves 2K prefill chunks with `[main, sub1]` decode!
    slicer.enqueue_prefill(PrefillJob::new("sub2", 8192, 5));
    let s0 = slicer.next_step(&decision.selected_sessions).unwrap();
    let s1 = slicer.next_step(&decision.selected_sessions).unwrap();
    assert!(
        matches!(s0, ScheduledStep::Prefill(PrefillChunkPlan { chunk_tokens, .. }) if (2048..=4096).contains(&chunk_tokens))
    );
    assert!(matches!(s1, ScheduledStep::Decode { .. }));

    // 6. Subagent 1 finishes (`Stop`), Main finishes (`Stop`) -> ALL VRAM returns to expert_cache (18 GiB),
    //    and DRAM pressure (> 300 MiB) spills coldest long session (`tab2`) to NVMe via SpillCost!
    pool.on_finish("sub1", FinishReason::Stop, 3_000).unwrap();
    let final_stop = pool.on_finish("main", FinishReason::Stop, 3_500).unwrap();
    assert_eq!(pool.vmm().expert_mapped_bytes(), 18 * GIB);
    assert!(
        final_stop.iter().any(|a| matches!(
            a,
            PoolAction::SpillToNvme { session_id, .. } if session_id == "tab2"
        )) || matches!(pool.session("tab2").unwrap().state, SessionState::NvmeSpilled { .. })
    );
    assert!(pool.live_dram_usage() <= 300 * MIB);

    // 7. User focuses `tab2`: `POST /v1/kv/warm` schedules zero-double-buffer NVMe -> DRAM -> VRAM restore!
    let warm_tab2 = pool.on_kv_warm("tab2", 10_000).unwrap();
    assert!(warm_tab2.iter().any(|a| matches!(
        a,
        PoolAction::PromoteFromNvme { session_id, .. } if session_id == "tab2"
    )));
}

#[test]
fn lifecycle_vram_pressure_preempts_tool_calls_and_rolls_back_atomically_on_oom() {
    // Total elastic VMM = 4.5 GiB, expert_min = 4.0 GiB -> max KV+GDN = 512 MiB!
    let vmm_cfg = test_vmm_cfg(4 * GIB + 512 * MIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig { tool_calls_ttl_ms: 20_000, gdn_bytes_per_seq: 128 * MIB, ..test_lifecycle_cfg() };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Session A: 16K tokens (64 MiB KV + (1+1)*128 MiB = 256 MiB GDN = 320 MiB), then ToolCallsPinned!
    let toks_a: Vec<u32> = (1..=16_384).collect();
    pool.activate_session("A", &toks_a, 100).unwrap();
    pool.on_finish("A", FinishReason::ToolCalls, 200).unwrap();

    // Session B: 32K tokens (128 MiB KV); together A+B would need 192 MiB KV + (2+1)*128 = 384 MiB GDN = 576 MiB > 512 MiB!
    // MUST preempt ToolCallsPinned Session A to DramCold so Active Session B (128 + 256 = 384 MiB <= 512 MiB) succeeds!
    let toks_b: Vec<u32> = (50_000..82_768).collect();
    let act_b = pool.activate_session("B", &toks_b, 300).unwrap();
    assert!(act_b.actions.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, .. } if session_id == "A"
    )));
    assert!(matches!(pool.session("A").unwrap().state, SessionState::DramCold { .. }));
    assert_eq!(pool.session("B").unwrap().state, SessionState::Active);

    // Session C tries to activate concurrently (needs 64 MiB KV + 128 MiB GDN -> total 192 + 384 = 576 MiB > 512 MiB, and B is Active!):
    // MUST fail closed with OutOfCapacity AND roll back atomically (C not inserted, B intact)!
    let toks_c: Vec<u32> = (90_000..106_384).collect();
    let err = pool.activate_session("C", &toks_c, 400).unwrap_err();
    assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    assert!(pool.session("C").is_none(), "failed activation MUST roll back atomically");
    assert_eq!(pool.session("B").unwrap().state, SessionState::Active);
}

#[test]
fn lifecycle_multiturn_growth_and_shared_prefix_partial_demotion() {
    let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = test_lifecycle_cfg();
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Turn 1: Main starts at 16K tokens (64 MiB KV + (1+1)*128 MiB GDN).
    let mut main_toks: Vec<u32> = (1..=16_384).collect();
    pool.activate_session("main", &main_toks, 100).unwrap();
    assert_eq!(pool.live_vram_usage(), (64 * MIB, 256 * MIB));

    // Turn 2: Main extends to 32K tokens (128 MiB KV), reusing first 16K!
    main_toks.extend(16_385..=32_768);
    let t2 = pool.activate_session("main", &main_toks, 200).unwrap();
    assert_eq!(t2.prefix_match.matched_tokens, 16_384);
    assert_eq!(pool.live_vram_usage(), (128 * MIB, 256 * MIB));

    // Subagent forks off first 16K shared prefix + 16K own tail (total VRAM KV = 192 MiB, GDN = (2+1)*128 = 384 MiB).
    let mut sub_toks: Vec<u32> = (1..=16_384).collect();
    sub_toks.extend(100_000..116_384);
    pool.activate_session("sub", &sub_toks, 300).unwrap();
    assert_eq!(pool.live_vram_usage(), (192 * MIB, 384 * MIB));

    // Subagent finishes with Stop while Main is STILL Active:
    // ONLY Subagent's exclusive 64 MiB KV tail + 128 MiB GDN demotes; shared 16K prefix stays in VRAM!
    pool.on_finish("sub", FinishReason::Stop, 400).unwrap();
    assert_eq!(pool.live_vram_usage(), (128 * MIB, 256 * MIB));
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB - 384 * MIB);

    // Main finishes with Stop: NOW the shared 16K prefix + Main's tail demote and ALL 16 GiB returns to expert_cache!
    pool.on_finish("main", FinishReason::Stop, 500).unwrap();
    assert_eq!(pool.live_vram_usage(), (0, 0));
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB);
}

#[test]
fn lifecycle_from_protocol_and_decode_headroom_prevents_chunk_kv_undermap() {
    // Synthetic 2 MiB VMM chunk-boundary decode-headroom check:
    // bytes_per_token = 4096 B, page_tokens = 16 (64 KiB/page), per-seq recurrent = 16 MiB,
    // chunk = 2 MiB (512 tokens/chunk); prompt = 300 toks + headroom = 300 -> 600 toks =
    // 38 pages = 2,490,368 B > 2 MiB -> MUST map 4 MiB!
    let json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-vmm-regression",
      "constants": { "SLOT_BYTES": 2097152, "NUM_SLOTS": 8192 },
      "arenas": {
        "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 }
      },
      "states": {
        "kv_vram":      { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16, "min_pages": 0 },
        "gdn_rec":      { "arena": "elastic", "kind": "per_seq",      "bytes_per_seq": 16777216, "initial_seqs": 1, "max_seqs": 1 },
        "expert_cache": { "arena": "elastic", "kind": "byte_pool",    "min_bytes": 1073741824, "max_bytes": { "mul": ["NUM_SLOTS", "SLOT_BYTES"] }, "shrink_tail_first": true }
      },
      "buffers": {},
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "op0": {
          "params": ["inout state@elastic", "inout state@elastic", "inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_vram" }, { "state": "gdn_rec" }, { "state": "expert_cache" }] }] }
      }
    }"#;
    let verified = Verified::from_json_str(json, None).unwrap();
    let proto = Protocol::check(&verified).unwrap();
    let vmm_cfg = VmmLedgerConfig::from_protocol(&proto, 16 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    let lc_cfg = LifecycleConfig::from_protocol(&proto);

    assert_eq!(vmm_cfg.kv_state_name.as_deref(), Some("kv_vram"));
    assert_eq!(vmm_cfg.gdn_state_name.as_deref(), Some("gdn_rec"));
    assert_eq!(vmm_cfg.expert_cache_state_name.as_deref(), Some("expert_cache"));
    assert_eq!(vmm_cfg.chunk_bytes, 2 * MIB);
    assert_eq!(lc_cfg.bytes_per_kv_token, 4096);
    assert_eq!(lc_cfg.page_tokens, 16);
    // Single-slot stride is `bytes_per_seq` (16 MiB); VRAM adds null slot 0 once -> `(1+1)*16 = 32 MiB`.
    assert_eq!(lc_cfg.gdn_bytes_per_seq, 16_777_216);

    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    let prompt300: Vec<u32> = (1..=300).collect();
    pool.activate_session_with_headroom("sess_a", &prompt300, 300, 100).unwrap();

    // 300 + 300 = 600 tokens -> ceil(600/16) = 38 pages = 2,490,368 B -> MUST map 4 MiB!
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 32 * MIB);

    // Mid-decode growth beyond 1024 tokens -> crosses 4 MiB boundary (1100 tokens -> maps 6 MiB)!
    let grow = pool.ensure_session_kv_capacity("sess_a", 1100, 200).unwrap();
    assert!(!grow.is_empty());
    assert_eq!(pool.vmm().kv_mapped_bytes(), 6 * MIB);

    // Commit generated tokens and finish with ToolCalls -> full 600-tok KV stays mapped (4 MiB),
    // and unused 2 MiB headroom returns to expert_cache immediately!
    let full600: Vec<u32> = (1..=600).collect();
    pool.commit_session_tokens("sess_a", &full600, 250).unwrap();
    pool.on_finish("sess_a", FinishReason::ToolCalls, 260).unwrap();
    assert!(pool.live_vram_usage().0 >= 600 * 4096);
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);
}

#[test]
fn radix_prefix_key_multimodal_non_collision_and_same_hash_hit() {
    // Key bit-domain invariants: MSB=0 text vs MSB=1 media.
    for tid in [0u32, 1, MEDIA_PLACEHOLDER_TOKEN, u32::MAX] {
        let k = PrefixKey::text(tid);
        assert!(!k.is_media());
        assert_eq!(k.as_text_token(), Some(tid));
        assert_eq!(k.0 >> 63, 0);
    }
    let img_a_hash: u64 = 0xA1B2_C3D4_E5F6_0123;
    let img_b_hash: u64 = 0x9988_7766_5544_3322;
    for patch_idx in 0u32..32 {
        let ka = PrefixKey::media_patch(img_a_hash, patch_idx);
        let kb = PrefixKey::media_patch(img_b_hash, patch_idx);
        assert!(ka.is_media());
        assert!(kb.is_media());
        assert_eq!(ka.as_text_token(), None);
        assert_eq!(kb.as_text_token(), None);
        assert_ne!(ka, kb, "distinct mm_hash must produce distinct media keys");
        assert_eq!(ka, PrefixKey::media_patch(img_a_hash, patch_idx), "media_patch must be deterministic");
        assert_ne!(ka, PrefixKey::text(MEDIA_PLACEHOLDER_TOKEN));
    }

    let mut tree = RadixPrefixTree::new(16, 65_536, default_anchor_map());

    // Shared 16-token text prefix followed by 16 image patches (which in raw tokenization
    // would share identical placeholder token IDs) and 16 trailing text tokens.
    let text_prefix: Vec<PrefixKey> = (1u32..=16).map(PrefixKey::text).collect();
    let text_suffix: Vec<PrefixKey> = (200u32..216).map(PrefixKey::text).collect();

    let mut seq_a = text_prefix.clone();
    seq_a.extend((0u32..16).map(|i| PrefixKey::media_patch(img_a_hash, i)));
    seq_a.extend_from_slice(&text_suffix);

    let mut seq_b = text_prefix.clone();
    seq_b.extend((0u32..16).map(|i| PrefixKey::media_patch(img_b_hash, i)));
    seq_b.extend_from_slice(&text_suffix);

    let mut seq_a_followup = text_prefix.clone();
    seq_a_followup.extend((0u32..16).map(|i| PrefixKey::media_patch(img_a_hash, i)));
    seq_a_followup.extend((300u32..316).map(PrefixKey::text));

    // 1. Insert sequence A (image A).
    let ma = tree.insert_keys(&seq_a, 100, StorageTier::Vram);
    assert_eq!(ma.matched_tokens, 0);
    assert_eq!(ma.newly_allocated_kv_bytes, 3 * 65_536);

    // 2. Different image B with identical surrounding text MUST match ONLY the 16-token
    //    text prefix and NEVER false-hit image A's KV pages!
    let lookup_b = tree.longest_prefix_keys(&seq_b);
    assert_eq!(lookup_b.matched_tokens, 16);
    assert_eq!(lookup_b.matched_pages, 1);

    let mb = tree.insert_keys(&seq_b, 200, StorageTier::Vram);
    assert_eq!(mb.matched_tokens, 16);
    assert_eq!(mb.reused_kv_bytes, 65_536);
    assert_eq!(mb.newly_allocated_kv_bytes, 2 * 65_536);
    assert_eq!(tree.shared_prefix_tokens(ma.leaf_node, mb.leaf_node), 16);

    // 3. Follow-up turn referencing the SAME image A MUST hit both the 16-token text prefix
    //    AND all 16 image A patch pages (32 tokens = 2 full pages reused)!
    let lookup_a2 = tree.longest_prefix_keys(&seq_a_followup);
    assert_eq!(lookup_a2.matched_tokens, 32);
    assert_eq!(lookup_a2.matched_pages, 2);

    let ma2 = tree.insert_keys(&seq_a_followup, 300, StorageTier::Vram);
    assert_eq!(ma2.matched_tokens, 32);
    assert_eq!(ma2.reused_kv_bytes, 2 * 65_536);
    assert_eq!(ma2.newly_allocated_kv_bytes, 65_536);
    assert_eq!(tree.shared_prefix_tokens(ma.leaf_node, ma2.leaf_node), 32);

    // 4. Plain text tokens using raw placeholder IDs match ONLY the text prefix (MSB 0 != MSB 1).
    let mut raw_placeholder_toks: Vec<u32> = (1..=16).collect();
    raw_placeholder_toks.extend(std::iter::repeat_n(MEDIA_PLACEHOLDER_TOKEN, 16));
    let lookup_raw = tree.longest_prefix(&raw_placeholder_toks);
    assert_eq!(lookup_raw.matched_tokens, 16);
}

#[test]
fn vmm_recommended_offload_policy_across_residency_regimes() {
    let make_ledger = |expert_bytes: u64, pcie_gbps: f64, cpu_gbps: f64| -> ElasticVmmLedger {
        ElasticVmmLedger::new(
            test_vmm_cfg(expert_bytes, 64 * MIB, 64 * MIB).with_overlap_bandwidths(pcie_gbps, cpu_gbps),
        )
        .unwrap()
    };

    let total_experts = 100 * 64 * MIB; // 6.4 GiB synthetic routed-expert footprint
    let base_frac: u32 = 32_768; // 50% balanced calibrated baseline

    // 0. Unknown (`None` / `Some(0)`) total_experts_bytes -> preserves base_frac unchanged, promote_min_k = 0.
    let l0 = make_ledger(98 * 64 * MIB, 45.0, 15.0);
    assert_eq!(l0.recommended_offload_policy(base_frac, None), OffloadPolicy { frac_q16: base_frac, promote_min_k: 0 });
    assert_eq!(
        l0.recommended_offload_policy(base_frac, Some(0)),
        OffloadPolicy { frac_q16: base_frac, promote_min_k: 0 }
    );

    // 1. Low residency (r = 0.25 < 0.55) -> calibrated baseline, promote_min_k = 0.
    let l_low = make_ledger(25 * 64 * MIB, 45.0, 15.0);
    assert_eq!(l_low.expert_mapped_bytes(), 25 * 64 * MIB);
    assert_eq!(
        l_low.recommended_offload_policy(base_frac, Some(total_experts)),
        OffloadPolicy { frac_q16: base_frac, promote_min_k: 0 }
    );

    // 2. Crossover residency (r = 0.65 in [0.55, 0.75)) on PCIe-fast host (ov = 0.75, weight = 1.0)
    //    -> raised frac_q16, promote_min_k = 1.
    let l_mid = make_ledger(65 * 64 * MIB, 45.0, 15.0);
    assert_eq!(
        l_mid.recommended_offload_policy(base_frac, Some(total_experts)),
        OffloadPolicy { frac_q16: (0.65 * 65_536.0) as u32, promote_min_k: 1 }
    );
    // Never drops below a higher calibrated base_frac_q16 in [0.55, 0.95).
    assert_eq!(
        l_mid.recommended_offload_policy(55_000, Some(total_experts)),
        OffloadPolicy { frac_q16: 55_000, promote_min_k: 1 }
    );

    // 3. High residency (r = 0.80 in [0.75, 0.95)) on PCIe-fast host -> raised frac_q16, promote_min_k = 2.
    let l_high = make_ledger(80 * 64 * MIB, 45.0, 15.0);
    assert_eq!(
        l_high.recommended_offload_policy(base_frac, Some(total_experts)),
        OffloadPolicy { frac_q16: (0.80 * 65_536.0) as u32, promote_min_k: 2 }
    );

    // 4. Full residency (r = 0.98 >= 0.95) -> frac_q16 = 65536 (1.0 in Q0.16), promote_min_k = 2.
    let mut l_full = make_ledger(98 * 64 * MIB, 45.0, 15.0);
    assert_eq!(
        l_full.recommended_offload_policy(base_frac, Some(total_experts)),
        OffloadPolicy { frac_q16: 65_536, promote_min_k: 2 }
    );

    // 5. Dynamic slide: growing KV shrinks expert_cache from r=0.98 -> r=0.48 -> policy drops back!
    l_full.reconcile(50 * 64 * MIB, 0).unwrap();
    assert_eq!(
        l_full.recommended_offload_policy(base_frac, Some(total_experts)),
        OffloadPolicy { frac_q16: base_frac, promote_min_k: 0 }
    );
    // Clamping safety when base_frac_q16 > 65536.
    assert_eq!(
        l_full.recommended_offload_policy(99_999, Some(total_experts)),
        OffloadPolicy { frac_q16: 65_536, promote_min_k: 0 }
    );
}

#[test]
fn scheduler_two_speed_prefill_priority_interleaving_and_full_residency_unlock() {
    // 1. Two-speed prefill classification (default threshold = 128).
    let cfg = PrefillSlicerConfig::default();
    assert_eq!(cfg.prefill_hybrid_max_tokens, 128);
    let slicer = PrefillTimeSlicer::new(cfg);
    assert_eq!(slicer.classify_prefill_mode(0), PrefillMode::SparseHybrid);
    assert_eq!(slicer.classify_prefill_mode(64), PrefillMode::SparseHybrid);
    assert_eq!(slicer.classify_prefill_mode(128), PrefillMode::SparseHybrid);
    assert_eq!(slicer.classify_prefill_mode(129), PrefillMode::ChunkedStreaming);
    assert_eq!(slicer.classify_prefill_mode(4096), PrefillMode::ChunkedStreaming);

    // Short uncached tail produces a SparseHybrid chunk; long prompt produces ChunkedStreaming.
    let mut mode_slicer = PrefillTimeSlicer::new(cfg);
    mode_slicer.enqueue_prefill(PrefillJob::new("short_tail", 96, 1));
    let short_step = mode_slicer.next_step(&[]).unwrap();
    assert!(matches!(
        short_step,
        ScheduledStep::Prefill(PrefillChunkPlan {
            chunk_tokens: 96,
            mode: PrefillMode::SparseHybrid,
            request_priority: RequestPriority::Foreground,
            is_final_chunk: true,
            ..
        })
    ));
    mode_slicer.enqueue_prefill(PrefillJob::new("long_prompt", 4096, 1));
    let long_step = mode_slicer.next_step(&[]).unwrap();
    assert!(matches!(
        long_step,
        ScheduledStep::Prefill(PrefillChunkPlan {
            chunk_tokens: 4096,
            mode: PrefillMode::ChunkedStreaming,
            request_priority: RequestPriority::Foreground,
            is_final_chunk: true,
            ..
        })
    ));

    // 2. Foreground vs Background priority interleaving (NEVER mixed batch).
    let active_decode = vec!["interactive_decode".to_string()];
    let mut prio_slicer = PrefillTimeSlicer::new(cfg);
    prio_slicer.enqueue_prefill(PrefillJob::background("bg_index", 4096, 99));

    // While decode is active and background budget is false, Background MUST yield!
    assert!(!prio_slicer.allow_prefill_chunk(RequestPriority::Background, true, false));
    assert!(prio_slicer.allow_prefill_chunk(RequestPriority::Foreground, true, false));
    for _ in 0..4 {
        assert!(matches!(prio_slicer.decide_with_priority(&active_decode, false), Some(ScheduledStep::Decode { .. })));
    }
    assert_eq!(prio_slicer.pending_jobs()[0].completed_tokens, 0);

    // Enqueue a Foreground prefill (even with lower numeric priority=1): it outranks Background
    // and receives bounded time-sliced chunks interleaved with active decode.
    prio_slicer.enqueue_prefill(PrefillJob::new("fg_user", 4096, 1));
    let s0 = prio_slicer.decide_with_priority(&active_decode, true).unwrap();
    assert!(matches!(
        s0,
        ScheduledStep::Prefill(PrefillChunkPlan {
            ref session_id,
            chunk_tokens: 2048,
            request_priority: RequestPriority::Foreground,
            ..
        }) if session_id == "fg_user"
    ));
    // Mandatory decode slice before next prefill chunk (never consecutive prefills!).
    assert!(!prio_slicer.allow_prefill_chunk(RequestPriority::Foreground, true, true));
    assert!(matches!(prio_slicer.decide_with_priority(&active_decode, true), Some(ScheduledStep::Decode { .. })));
    assert!(matches!(prio_slicer.decide_with_priority(&active_decode, true), Some(ScheduledStep::Decode { .. })));
    // Second Foreground chunk completes `fg_user`.
    let s3 = prio_slicer.decide_with_priority(&active_decode, true).unwrap();
    assert!(matches!(
        s3,
        ScheduledStep::Prefill(PrefillChunkPlan {
            ref session_id,
            is_final_chunk: true,
            request_priority: RequestPriority::Foreground,
            ..
        }) if session_id == "fg_user"
    ));
    // Drain mandatory 2 decode steps, then grant background budget -> Background gets 1 bounded chunk!
    assert!(matches!(prio_slicer.decide_with_priority(&active_decode, true), Some(ScheduledStep::Decode { .. })));
    assert!(matches!(prio_slicer.decide_with_priority(&active_decode, true), Some(ScheduledStep::Decode { .. })));
    assert!(prio_slicer.allow_prefill_chunk(RequestPriority::Background, true, true));
    let bg_chunk = prio_slicer.decide_with_priority(&active_decode, true).unwrap();
    assert!(matches!(
        bg_chunk,
        ScheduledStep::Prefill(PrefillChunkPlan {
            ref session_id,
            chunk_tokens: 2048,
            request_priority: RequestPriority::Background,
            is_final_chunk: false,
            ..
        }) if session_id == "bg_index"
    ));
    // When decode goes idle, remaining Background prefill completes immediately at full chunk size!
    assert!(prio_slicer.allow_prefill_chunk(RequestPriority::Background, false, false));
    let bg_idle = prio_slicer.decide_with_priority(&[], false).unwrap();
    assert!(matches!(
        bg_idle,
        ScheduledStep::Prefill(PrefillChunkPlan {
            ref session_id,
            chunk_tokens: 2048,
            request_priority: RequestPriority::Background,
            is_final_chunk: true,
            ..
        }) if session_id == "bg_index"
    ));
    assert!(prio_slicer.pending_jobs().is_empty());

    // 3. ConcurrencyGate full release at residency >= 0.95 (including max_resident_seqs).
    let gate = ConcurrencyGate::new(ConcurrencyGateConfig {
        hard_max_batch: 2,
        max_resident_seqs: Some(12),
        prefer_speculative_below_residency: 0.99, // even if high, >= 0.95 unlocks full capacity!
        ..test_moe_gate_cfg()
    });
    assert!(!gate.is_full_residency_unlocked(None));
    assert!(!gate.is_full_residency_unlocked(Some(0.94)));
    assert!(gate.is_full_residency_unlocked(Some(0.95)));
    assert_eq!(gate.compute_b_max_offload(None, 0.0), 1);
    assert_eq!(gate.compute_b_max_offload(Some(0.48), 0.0), 1);
    assert_eq!(gate.compute_b_max_offload(Some(0.94), 0.0), 2);
    assert_eq!(gate.compute_b_max_offload(Some(0.95), 0.0), 12);
    assert_eq!(gate.compute_b_max_offload(Some(0.99), 0.0), 12);

    let unrelated: Vec<DecodeCandidate> = (0..14)
        .map(|i| DecodeCandidate {
            session_id: format!("s{i:02}"),
            speculative_draft_tokens: if i == 0 { 8 } else { 1 },
            priority: 100 - i as u32,
            waiting_ms: i as u64,
            token_count: 4096,
        })
        .collect();
    let unlocked = gate.select_decode_batch(&unrelated, Some(0.95), |_, _| 0);
    assert!(!unlocked.prefer_speculative_round);
    assert_eq!(unlocked.b_max_offload, 12);
    assert_eq!(unlocked.selected_sessions.len(), 12);
    assert_eq!(unlocked.deferred_sessions.len(), 2);
}

#[test]
fn vmm_and_pool_set_reserved_vram_bytes_zero_oversubscription() {
    // 1. Direct ElasticVmmLedger reservation checks (total = 10 GiB, chunk = 64 MiB, expert_min = 4 GiB).
    let cfg = test_vmm_cfg(10 * GIB, 64 * MIB, 4 * GIB);
    let mut ledger = ElasticVmmLedger::new(cfg.clone()).unwrap();
    assert_eq!(ledger.reserved_vram_bytes(), 0);
    assert_eq!(ledger.effective_total_bytes(), 10 * GIB);
    assert_eq!(ledger.max_kv_plus_gdn_bytes(), 6 * GIB);

    // Reserve 100 MiB -> aligns UP to 128 MiB; shrinks expert_cache immediately without oversubscription!
    let (k0, g0, e0) = (ledger.kv_mapped_bytes(), ledger.gdn_mapped_bytes(), ledger.expert_mapped_bytes());
    let r_acts = ledger.set_reserved_vram_bytes(100 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(k0, g0, e0, 10 * GIB, &r_acts);
    assert_eq!(ledger.reserved_vram_bytes(), 128 * MIB);
    assert_eq!(ledger.effective_total_bytes(), 10 * GIB - 128 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 10 * GIB - 128 * MIB);
    assert_eq!(ledger.max_kv_plus_gdn_bytes(), 6 * GIB - 128 * MIB);
    let budget = ledger.budget();
    assert_eq!(budget.total_bytes, 10 * GIB);
    assert_eq!(budget.reserved_vram_bytes, 128 * MIB);
    assert_eq!(budget.effective_total_bytes, 10 * GIB - 128 * MIB);
    assert_eq!(budget.expert_cache_bytes, 10 * GIB - 128 * MIB);

    // Reserve 4 GiB -> effective_total = 6 GiB, max_kv_plus_gdn = 2 GiB.
    let r2 = ledger.set_reserved_vram_bytes(4 * GIB).unwrap();
    assert!(r2.iter().any(|a| matches!(
        a,
        VmmResizeAction::ShrinkState { state_name, target_bytes, shrink_tail_first: true, .. }
            if state_name == "expert_cache" && *target_bytes == 6 * GIB
    )));
    assert_eq!(ledger.effective_total_bytes(), 6 * GIB);
    assert_eq!(ledger.max_kv_plus_gdn_bytes(), 2 * GIB);

    // Growing KV+GDN beyond `effective_total - expert_min` (2 GiB) MUST fail closed (never invades reserved VRAM!).
    let err = ledger.reconcile(2 * GIB, 64 * MIB).unwrap_err();
    assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    assert_eq!(ledger.kv_mapped_bytes(), 0);
    assert_eq!(ledger.expert_mapped_bytes(), 6 * GIB);

    // Growing KV = 1 GiB fits within effective_total (6 GiB): expert_cache shrinks to 5 GiB, total mapped <= 6 GiB!
    let (k1, g1, e1) = (ledger.kv_mapped_bytes(), ledger.gdn_mapped_bytes(), ledger.expert_mapped_bytes());
    let grow_kv = ledger.reconcile(GIB, 0).unwrap();
    verify_vmm_actions_never_oversubscribe(k1, g1, e1, 6 * GIB, &grow_kv);
    assert_eq!(ledger.kv_mapped_bytes(), GIB);
    assert_eq!(ledger.expert_mapped_bytes(), 5 * GIB);

    // Attempting to reserve 6 GiB while 1 GiB KV + 4 GiB expert_min = 5 GiB are active MUST fail closed!
    let err_res = ledger.set_reserved_vram_bytes(6 * GIB).unwrap_err();
    assert!(matches!(err_res, PoolError::OutOfCapacity { .. }));
    assert_eq!(ledger.reserved_vram_bytes(), 4 * GIB);

    // Releasing reservation back to 0 immediately grows expert_cache back to 9 GiB (10 GiB - 1 GiB KV)!
    let release = ledger.set_reserved_vram_bytes(0).unwrap();
    assert!(release.iter().any(|a| matches!(
        a,
        VmmResizeAction::GrowState { state_name, target_bytes, .. }
            if state_name == "expert_cache" && *target_bytes == 9 * GIB
    )));
    assert_eq!(ledger.reserved_vram_bytes(), 0);
    assert_eq!(ledger.expert_mapped_bytes(), 9 * GIB);

    // 2. SessionPoolManager::set_reserved_vram_bytes evicts/demotes idle sessions to make headroom,
    //    never oversubscribes, and rolls back atomically when active sessions cannot fit.
    let lc_cfg = LifecycleConfig { tool_calls_ttl_ms: 20_000, gdn_bytes_per_seq: 256 * MIB, ..test_lifecycle_cfg() };
    // total = 6 GiB, expert_min = 4 GiB -> max KV+GDN = 2 GiB.
    let pool_vmm = VmmLedgerConfig { total_vmm_bytes: 6 * GIB, ..cfg };
    let mut pool = SessionPoolManager::new(pool_vmm, lc_cfg).unwrap();

    // Session A: 512 MiB KV (131_072 toks) + GDN -> ToolCallsPinned.
    let toks_a: Vec<u32> = (1..=131_072).collect();
    pool.activate_session("A", &toks_a, 100).unwrap();
    pool.on_finish("A", FinishReason::ToolCalls, 200).unwrap();

    // Session B: 512 MiB KV + GDN -> Active.
    // Together: KV = 1 GiB, GDN = (2 + 1) * 256 MiB = 768 MiB -> total state = 1792 MiB <= 2 GiB!
    let toks_b: Vec<u32> = (200_000..331_072).collect();
    pool.activate_session("B", &toks_b, 300).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), GIB);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 768 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 4 * GIB + 256 * MIB);

    // Reserve 1 GiB via pool -> effective_total = 5 GiB, max KV+GDN = 1 GiB.
    // MUST demote ToolCallsPinned session A to DramCold BEFORE shrinking KV+GDN in a single pass,
    // keeping Active session B (512 MiB KV + (1+1)*256 MiB GDN = 1 GiB) intact!
    let (pk0, pg0, pe0) =
        (pool.vmm().kv_mapped_bytes(), pool.vmm().gdn_mapped_bytes(), pool.vmm().expert_mapped_bytes());
    let acts = pool.set_reserved_vram_bytes(GIB, 400).unwrap();
    let demote_pos = acts
        .iter()
        .position(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "A"))
        .expect("ToolCallsPinned session A must be demoted to make VRAM headroom");
    let first_vmm_pos = acts.iter().position(|a| matches!(a, PoolAction::VmmResize(_))).expect("must emit VmmResize");
    assert!(demote_pos < first_vmm_pos, "D2H DemoteToDram must precede VmmResize unmap");
    let vmm_only: Vec<VmmResizeAction> = acts
        .iter()
        .filter_map(|a| match a {
            PoolAction::VmmResize(v) => Some(v.clone()),
            _ => None,
        })
        .collect();
    // Zero wasted GrowState on expert_cache and zero transient oversubscription!
    assert!(!vmm_only.iter().any(|v| matches!(v, VmmResizeAction::GrowState { .. })));
    verify_vmm_actions_never_oversubscribe(pk0, pg0, pe0, 6 * GIB, &vmm_only);
    assert_eq!(pool.vmm().reserved_vram_bytes(), GIB);
    assert_eq!(pool.vmm().effective_total_bytes(), 5 * GIB);
    assert_eq!(
        pool.vmm().kv_mapped_bytes() + pool.vmm().gdn_mapped_bytes() + pool.vmm().expert_mapped_bytes(),
        5 * GIB
    );
    assert!(matches!(pool.session("A").unwrap().state, SessionState::DramCold { .. }));
    assert_eq!(pool.session("B").unwrap().state, SessionState::Active);

    // Attempting to reserve 1.5 GiB while Active session B (1 GiB) + expert_min (4 GiB) = 5 GiB
    // MUST fail closed and keep pool state completely intact!
    let err_active = pool.set_reserved_vram_bytes(1536 * MIB, 500).unwrap_err();
    assert!(matches!(err_active, PoolError::OutOfCapacity { .. }));
    assert_eq!(pool.vmm().reserved_vram_bytes(), GIB);
    assert_eq!(pool.session("B").unwrap().state, SessionState::Active);
}

#[test]
fn concurrency_gate_from_protocol_moe_vs_dense() {
    let moe_json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-moe-gate",
      "moe": { "num_experts_per_layer": 128, "top_k": 4 },
      "vars": {
        "total_tokens": { "max": 64, "role": "total_tokens" },
        "num_seqs":     { "max": 8,  "role": "num_seqs" }
      },
      "arenas": {
        "vram": { "tier": "vram_static" }
      },
      "buffers": {
        "tok_in":  { "arena": "vram", "kind": "input",  "dtype": "u32", "shape": ["total_tokens"], "fill": "input_tokens" },
        "tok_out": { "arena": "vram", "kind": "output", "dtype": "u32", "shape": ["num_seqs"],     "fill": "output_tokens" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "step_op": {
          "params": ["in buffer<u32>@vram", "out buffer<u32>@vram"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 8, "tokens_per_seq": 1 },
          "calls": [{ "op": "step_op", "args": [{ "buf": "tok_in" }, { "buf": "tok_out" }] }]
        }
      }
    }"#;
    let v_moe = Verified::from_json_str(moe_json, None).unwrap();
    let p_moe = Protocol::check(&v_moe).unwrap();
    let cfg_moe = ConcurrencyGateConfig::from_protocol(&p_moe);
    assert_eq!(cfg_moe.num_experts_per_layer, 128);
    assert_eq!(cfg_moe.top_k, 4);
    assert_eq!(cfg_moe.hard_max_batch, 8);
    let gate_moe = ConcurrencyGate::new(cfg_moe);
    assert!(!gate_moe.is_dense());
    assert_eq!(gate_moe.compute_b_max_offload(Some(0.48), 0.0), 1);

    // Dense manifest (no `moe` block, no `byte_pool` state, no `per_seq` state).
    let dense_json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-dense-gate",
      "vars": {
        "total_tokens": { "max": 64, "role": "total_tokens" },
        "num_seqs":     { "max": 8,  "role": "num_seqs" }
      },
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "elastic": { "tier": "vram_vmm", "chunk_mib": 16, "min_mib": 16 }
      },
      "states": {
        "kv": { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16 }
      },
      "buffers": {
        "tok_in":  { "arena": "vram", "kind": "input",  "dtype": "u32", "shape": ["total_tokens"], "fill": "input_tokens" },
        "tok_out": { "arena": "vram", "kind": "output", "dtype": "u32", "shape": ["num_seqs"],     "fill": "output_tokens" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "step_op": {
          "params": ["in buffer<u32>@vram", "out buffer<u32>@vram", "inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 8, "tokens_per_seq": 1 },
          "calls": [{ "op": "step_op", "args": [{ "buf": "tok_in" }, { "buf": "tok_out" }, { "state": "kv" }] }]
        }
      }
    }"#;
    let v_dense = Verified::from_json_str(dense_json, None).unwrap();
    let p_dense = Protocol::check(&v_dense).unwrap();
    let cfg_dense = ConcurrencyGateConfig::from_protocol(&p_dense);
    assert_eq!(cfg_dense.num_experts_per_layer, 0);
    assert_eq!(cfg_dense.top_k, 0);
    assert_eq!(cfg_dense.hard_max_batch, 8);
    let gate_dense = ConcurrencyGate::new(cfg_dense);
    assert!(gate_dense.is_dense());
    assert_eq!(gate_dense.compute_b_max_offload(Some(0.48), 0.0), 8);
    assert_eq!(gate_dense.compute_b_max_offload(None, 0.0), 8);

    let cands: Vec<DecodeCandidate> = (0..10)
        .map(|i| DecodeCandidate {
            session_id: format!("d{i}"),
            speculative_draft_tokens: if i == 0 { 8 } else { 1 },
            priority: 10 - i as u32,
            waiting_ms: 0,
            token_count: 1024,
        })
        .collect();
    let dec = gate_dense.select_decode_batch(&cands, Some(0.48), |_, _| 0);
    assert!(!dec.prefer_speculative_round, "dense model must not clamp batch on MoE speculative heuristic");
    assert_eq!(dec.b_max_offload, 8);
    assert_eq!(dec.selected_sessions.len(), 8);
    assert_eq!(dec.deferred_sessions.len(), 2);

    // Dense VmmLedgerConfig & LifecycleConfig derive zero phantom expert_cache and zero phantom per_seq state!
    let dense_vmm = VmmLedgerConfig::from_protocol(&p_dense, 4 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    assert_eq!(dense_vmm.chunk_bytes, 16 * MIB);
    assert_eq!(dense_vmm.kv_state_name.as_deref(), Some("kv"));
    assert_eq!(dense_vmm.gdn_state_name, None);
    assert_eq!(dense_vmm.expert_cache_state_name, None);
    assert_eq!(dense_vmm.expert_cache_min_bytes, 0);
    assert_eq!(dense_vmm.expert_cache_max_bytes, Some(0));
    let dense_lc = LifecycleConfig::from_protocol(&p_dense);
    assert_eq!(dense_lc.gdn_bytes_per_seq, 0);
    assert_eq!(dense_lc.bytes_per_kv_token, 4096);
}

#[test]
fn prefill_cancel_leaves_zero_uncomputed_tokens_in_radix_and_preserves_committed_turns() {
    let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = test_lifecycle_cfg();
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // 1. Brand-new session cancelled BEFORE chunk 1 completes -> 0 tokens in Radix, session removed, VRAM reclaimed.
    let prompt_16k: Vec<u32> = (10_000..26_384).collect();
    let act = pool.activate_session_for_prefill("new_sess", &prompt_16k, 128, 100).unwrap();
    assert_eq!(act.prefix_match.matched_tokens, 0);
    assert_eq!(act.pending_prefill_tokens, 16_384);
    assert_eq!(pool.radix().node_count(), 1, "uncomputed prompt MUST NOT be inserted into RadixPrefixTree");
    assert_eq!(pool.radix().longest_prefix(&prompt_16k).matched_tokens, 0);
    // VRAM MUST still be reserved for pending_prefill + decode_headroom + (1+1)*GDN!
    assert_eq!(pool.vmm().kv_mapped_bytes(), 128 * MIB); // 16_384 + 128 tokens = 64.5 MiB -> 128 MiB aligned
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 256 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB - 384 * MIB);

    let abort_acts = pool.abort_prefill_session("new_sess", 150).unwrap();
    assert!(!abort_acts.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert!(pool.session("new_sess").is_none());
    assert_eq!(pool.radix().node_count(), 1);
    assert_eq!(pool.radix().longest_prefix(&prompt_16k).matched_tokens, 0);
    assert_eq!(pool.live_dram_usage(), 0);
    assert_eq!(pool.vmm().kv_mapped_bytes(), 0);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 0);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB);

    // Also verify on_finish(..., FinishReason::Cancelled) on an uncommitted session cleans up identically.
    pool.activate_session_for_prefill("cancel_via_finish", &prompt_16k, 64, 160).unwrap();
    let fin_acts = pool.on_finish("cancel_via_finish", FinishReason::Cancelled, 170).unwrap();
    assert!(!fin_acts.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert!(pool.session("cancel_via_finish").is_none());
    assert_eq!(pool.radix().node_count(), 1);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB);

    // 2. Partial prefill: chunk 1 (8K tokens) commits, then cancelled before chunk 2 (8K..16K).
    pool.activate_session_for_prefill("partial", &prompt_16k, 128, 200).unwrap();
    let vram_before_commit = pool.live_vram_usage();
    pool.commit_session_tokens("partial", &prompt_16k[..8_192], 250).unwrap();
    assert_eq!(pool.live_vram_usage(), vram_before_commit, "incremental prefill commit must preserve VRAM headroom");
    let info = pool.session("partial").unwrap();
    assert_eq!(info.token_count, 8_192);
    assert_eq!(info.pending_prefill_tokens, 8_192);
    assert!(info.vram_pinned);

    let partial_abort = pool.abort_prefill_session("partial", 300).unwrap();
    assert!(partial_abort.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, .. } if session_id == "partial"
    )));
    assert!(matches!(pool.session("partial").unwrap().state, SessionState::DramCold { .. }));
    assert_eq!(pool.session("partial").unwrap().token_count, 8_192);
    assert_eq!(pool.session("partial").unwrap().pending_prefill_tokens, 0);
    // RadixPrefixTree contains ONLY the 8K computed prefix, ZERO of the uncomputed 8K..16K suffix!
    assert_eq!(pool.radix().longest_prefix(&prompt_16k).matched_tokens, 8_192);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB);

    // 3. Multi-turn session: Turn 2 resumes from committed Turn 1 (8K) with 8K new tokens,
    //    then aborts BEFORE any Turn-2 chunk completes -> preserves Turn 1 (8K) and drops uncomputed Turn-2 suffix!
    let t2 = pool.activate_session_for_prefill("partial", &prompt_16k, 128, 400).unwrap();
    assert_eq!(t2.prefix_match.matched_tokens, 8_192);
    assert_eq!(t2.pending_prefill_tokens, 8_192);
    assert!(t2.actions.iter().any(|a| matches!(
        a,
        PoolAction::PromoteFromDram { session_id, .. } if session_id == "partial"
    )));
    // VmmResize must precede PromoteFromDram so physical pages are mapped before H2D copy!
    let last_vmm = t2.actions.iter().rposition(|a| matches!(a, PoolAction::VmmResize(_))).unwrap();
    let first_promote = t2.actions.iter().position(|a| matches!(a, PoolAction::PromoteFromDram { .. })).unwrap();
    assert!(last_vmm < first_promote, "VmmResize GrowState must precede PromoteFromDram");
    assert_eq!(pool.radix().longest_prefix(&prompt_16k).matched_tokens, 8_192);

    let t2_abort = pool.abort_prefill_session("partial", 450).unwrap();
    assert!(t2_abort.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, .. } if session_id == "partial"
    )));
    assert!(matches!(pool.session("partial").unwrap().state, SessionState::DramCold { .. }));
    assert_eq!(pool.session("partial").unwrap().token_count, 8_192);
    assert_eq!(pool.radix().longest_prefix(&prompt_16k).matched_tokens, 8_192);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB);

    // 4. Brand-new session matching 4K prefix of cold session `"partial"`, aborted before chunk 1 ->
    //    no phantom session, `"partial"`'s 8K prefix intact in DRAM, 100% VRAM reclaimed!
    let mut sibling_prompt = prompt_16k[..4_096].to_vec();
    sibling_prompt.extend(50_000..54_096);
    let sib_act = pool.activate_session_for_prefill("sibling", &sibling_prompt, 64, 500).unwrap();
    assert_eq!(sib_act.prefix_match.matched_tokens, 4_096);
    assert_eq!(sib_act.pending_prefill_tokens, 4_096);
    assert_eq!(pool.radix().longest_prefix(&sibling_prompt).matched_tokens, 4_096);

    pool.abort_prefill_session("sibling", 550).unwrap();
    assert!(pool.session("sibling").is_none());
    assert_eq!(pool.radix().longest_prefix(&sibling_prompt).matched_tokens, 4_096);
    assert_eq!(pool.radix().longest_prefix(&prompt_16k).matched_tokens, 8_192);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16 * GIB);
}

#[test]
fn vmm_non_shrinkable_kv_and_gdn_floors_respect_budget_and_vram_reservations() {
    // Non-64MiB-aligned fixed floors (e.g. 360 MiB KV + 186 MiB GDN + 16_012 MiB expert_cache = 16_558 MiB).
    let fixed_cfg = VmmLedgerConfig {
        expert_cache_max_bytes: Some(24 * GIB),
        kv_min_bytes: 360 * MIB,
        kv_max_bytes: Some(360 * MIB),
        gdn_min_bytes: 186 * MIB,
        gdn_max_bytes: Some(186 * MIB),
        ..test_vmm_cfg((360 + 186 + 16_012) * MIB, 64 * MIB, 512 * MIB)
    };
    let mut ledger = ElasticVmmLedger::new(fixed_cfg.clone()).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 16_000 * MIB);
    assert_eq!(ledger.total_aligned_bytes(), (360 + 186 + 16_000) * MIB);
    assert!(
        ledger.kv_mapped_bytes() + ledger.gdn_mapped_bytes() + ledger.expert_mapped_bytes()
            <= fixed_cfg.total_vmm_bytes
    );

    // Request below floors -> ZERO VMM resizes, never shrinks kv/gdn below floors!
    assert!(ledger.reconcile(4 * MIB, 128 * MIB).unwrap().is_empty());
    assert_eq!(ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 16_000 * MIB);

    // Demotion to (0, 0) -> ZERO VMM resizes, floors stay mapped intact!
    assert!(ledger.reconcile(0, 0).unwrap().is_empty());
    assert_eq!(ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 186 * MIB);

    // VRAM-only fixed max fails closed with OutOfCapacity when demand exceeds max!
    assert!(matches!(ledger.reconcile(600 * MIB, 100 * MIB), Err(PoolError::OutOfCapacity { .. })));
    assert!(matches!(ledger.reconcile(100 * MIB, 300 * MIB), Err(PoolError::OutOfCapacity { .. })));
    assert_eq!(ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 16_000 * MIB);

    // Explicit hybrid DRAM-backed state (`*_has_dram_backing = true`) clamps VRAM window at max without shrinking experts.
    let hybrid_cfg = VmmLedgerConfig { kv_has_dram_backing: true, gdn_has_dram_backing: true, ..fixed_cfg.clone() };
    let mut hybrid_ledger = ElasticVmmLedger::new(hybrid_cfg).unwrap();
    assert!(hybrid_ledger.reconcile(600 * MIB, 300 * MIB).unwrap().is_empty());
    assert_eq!(hybrid_ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(hybrid_ledger.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(hybrid_ledger.expert_mapped_bytes(), 16_000 * MIB);

    // External /v1/vram reservation shrinks ONLY expert_cache in 64 MiB chunks; kv/gdn stay at floors!
    let (k0, g0, e0) = (ledger.kv_mapped_bytes(), ledger.gdn_mapped_bytes(), ledger.expert_mapped_bytes());
    let res_acts = ledger.set_reserved_vram_bytes(512 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(k0, g0, e0, ledger.total_aligned_bytes(), &res_acts);
    assert!(res_acts.iter().all(|a| match a {
        VmmResizeAction::ShrinkState { state_name, .. }
        | VmmResizeAction::GrowState { state_name, .. }
        | VmmResizeAction::UpdateStateCapacityScalar { state_name, .. } => state_name == "expert_cache",
    }));
    assert_eq!(ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 15_488 * MIB);
    assert_eq!(
        ledger.kv_mapped_bytes()
            + ledger.gdn_mapped_bytes()
            + ledger.expert_mapped_bytes()
            + ledger.reserved_vram_bytes(),
        ledger.total_aligned_bytes()
    );

    // Attempting to reserve into kv_min + gdn_min + expert_min MUST fail closed!
    let oom = ledger.set_reserved_vram_bytes(15_552 * MIB).unwrap_err();
    assert!(matches!(oom, PoolError::OutOfCapacity { .. }));
    assert_eq!(ledger.reserved_vram_bytes(), 512 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 15_488 * MIB);

    // Release reservation -> expert_cache grows back cleanly to 16_000 MiB.
    let rel_acts = ledger.set_reserved_vram_bytes(0).unwrap();
    assert!(rel_acts.iter().any(|a| matches!(
        a,
        VmmResizeAction::GrowState { state_name, target_bytes, .. }
            if state_name == "expert_cache" && *target_bytes == 16_000 * MIB
    )));
    assert_eq!(ledger.expert_mapped_bytes(), 16_000 * MIB);

    // Partial-floor resizable state (`max = None`): grows above 360 MiB aligned globally to
    // 64 MiB chunks (400 MiB -> 448 MiB) and shrinks back ONLY to the 360 MiB floor (never to 0).
    let growable_cfg = VmmLedgerConfig { kv_max_bytes: None, gdn_max_bytes: None, ..fixed_cfg.clone() };
    let mut growable = ElasticVmmLedger::new(growable_cfg).unwrap();
    let (gk0, gg0, ge0) = (growable.kv_mapped_bytes(), growable.gdn_mapped_bytes(), growable.expert_mapped_bytes());
    let grow_acts = growable.reconcile(400 * MIB, 100 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(gk0, gg0, ge0, growable.effective_total_bytes(), &grow_acts);
    assert_eq!(growable.kv_mapped_bytes(), 448 * MIB);
    assert_eq!(growable.kv_mapped_bytes() % (64 * MIB), 0);
    assert_eq!(growable.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(growable.expert_mapped_bytes(), 15_872 * MIB);

    let (gk1, gg1, ge1) = (growable.kv_mapped_bytes(), growable.gdn_mapped_bytes(), growable.expert_mapped_bytes());
    let shrink_acts = growable.reconcile(0, 0).unwrap();
    verify_vmm_actions_never_oversubscribe(gk1, gg1, ge1, growable.effective_total_bytes(), &shrink_acts);
    assert_eq!(growable.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(growable.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(growable.expert_mapped_bytes(), 16_000 * MIB);

    // SessionPoolManager integration with fixed floors: activate -> stop -> /v1/vram reserve/release.
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 23_040,
        page_tokens: 4,
        gdn_bytes_per_seq: 64 * MIB,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(fixed_cfg, lc_cfg).unwrap();
    let prompt: Vec<u32> = (1..=64).collect();
    let act = pool.activate_session_for_prefill("s1", &prompt, 32, 100).unwrap();
    assert!(
        !act.actions.iter().any(|a| matches!(a, PoolAction::VmmResize(_))),
        "fixed-floor activation within floor must emit zero VMM resizes: {:?}",
        act.actions
    );
    pool.commit_session_tokens("s1", &prompt, 150).unwrap();
    let stop = pool.on_finish("s1", FinishReason::Stop, 200).unwrap();
    assert!(
        !stop.iter().any(|a| matches!(a, PoolAction::VmmResize(_))),
        "fixed-floor demotion must never unmap kv/gdn floors: {:?}",
        stop
    );
    assert_eq!(pool.vmm().kv_mapped_bytes(), 360 * MIB);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 186 * MIB);
    pool.set_reserved_vram_bytes(512 * MIB, 300).unwrap();
    assert_eq!(pool.vmm().expert_mapped_bytes(), 15_488 * MIB);
    assert!(matches!(pool.set_reserved_vram_bytes(15_552 * MIB, 350), Err(PoolError::OutOfCapacity { .. })));
    pool.set_reserved_vram_bytes(0, 400).unwrap();
    assert_eq!(pool.vmm().expert_mapped_bytes(), 16_000 * MIB);
}

#[test]
fn vmm_elastic_startup_sync_shrinks_before_grow_and_idle_reserve_shrinks_net_vram() {
    // Elastic state_capacity startup: GPU Pass A initially mapped kv_init=512 MiB, gdn_init=256 MiB,
    // and Pass B mapped expert_init = 18 GiB - 768 MiB = 17_664 MiB (kv_min=0, gdn_min=0).
    let cfg = VmmLedgerConfig {
        expert_cache_max_bytes: Some(30 * GIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(512 * MIB),
        kv_max_bytes: Some(4 * GIB),
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(256 * MIB),
        gdn_max_bytes: Some(GIB),
        ..test_vmm_cfg(18 * GIB, 64 * MIB, 4 * GIB)
    };

    // (a) Small first request (K = 64 MiB < kv_init, G = 128 MiB < gdn_init):
    //     ShrinkState(kv) & ShrinkState(gdn) MUST precede GrowState(expert), and peak VRAM <= 18 GiB.
    let mut ledger = ElasticVmmLedger::new(cfg.clone()).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 512 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 256 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 18 * GIB - 768 * MIB);

    let (k0, g0, e0) = (ledger.kv_mapped_bytes(), ledger.gdn_mapped_bytes(), ledger.expert_mapped_bytes());
    let acts = ledger.reconcile(64 * MIB, 128 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(k0, g0, e0, 18 * GIB, &acts);
    let kv_shrink_idx = acts
        .iter()
        .position(|a| {
            matches!(
                a,
                VmmResizeAction::ShrinkState { state_name, from_bytes, target_bytes, .. }
                    if state_name == "kv_cache" && *from_bytes == 512 * MIB && *target_bytes == 64 * MIB
            )
        })
        .expect("must shrink kv_cache from initial Pass A mapping");
    let gdn_shrink_idx = acts
        .iter()
        .position(|a| {
            matches!(
                a,
                VmmResizeAction::ShrinkState { state_name, from_bytes, target_bytes, .. }
                    if state_name == "gdn_rec" && *from_bytes == 256 * MIB && *target_bytes == 128 * MIB
            )
        })
        .expect("must shrink gdn_rec from initial Pass A mapping");
    let exp_grow_idx = acts
        .iter()
        .position(|a| {
            matches!(
                a,
                VmmResizeAction::GrowState { state_name, from_bytes, target_bytes }
                    if state_name == "expert_cache"
                        && *from_bytes == 18 * GIB - 768 * MIB
                        && *target_bytes == 18 * GIB - 192 * MIB
            )
        })
        .expect("must grow expert_cache into freed chunks");
    assert!(kv_shrink_idx < exp_grow_idx, "ShrinkState(kv) must precede GrowState(expert)");
    assert!(gdn_shrink_idx < exp_grow_idx, "ShrinkState(gdn) must precede GrowState(expert)");
    assert_eq!(ledger.kv_mapped_bytes(), 64 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 128 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 18 * GIB - 192 * MIB);

    // (b1) Idle server receiving small POST /v1/vram reserve (R = 256 MiB < kv_init + gdn_init):
    //      Shrinks kv/gdn first, never transiently exceeds 18 GiB, and net physical VRAM strictly shrinks!
    let mut idle_small = ElasticVmmLedger::new(cfg.clone()).unwrap();
    let start_total = idle_small.kv_mapped_bytes() + idle_small.gdn_mapped_bytes() + idle_small.expert_mapped_bytes();
    let (sk0, sg0, se0) =
        (idle_small.kv_mapped_bytes(), idle_small.gdn_mapped_bytes(), idle_small.expert_mapped_bytes());
    let res_small = idle_small.set_reserved_vram_bytes(256 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(sk0, sg0, se0, 18 * GIB, &res_small);
    let first_grow = res_small.iter().position(|a| matches!(a, VmmResizeAction::GrowState { .. }));
    let last_shrink = res_small.iter().rposition(|a| matches!(a, VmmResizeAction::ShrinkState { .. })).unwrap();
    if let Some(fg) = first_grow {
        assert!(last_shrink < fg, "all ShrinkState must precede any GrowState on idle /v1/vram reserve");
    }
    let end_total_small =
        idle_small.kv_mapped_bytes() + idle_small.gdn_mapped_bytes() + idle_small.expert_mapped_bytes();
    assert_eq!(end_total_small, 18 * GIB - 256 * MIB);
    assert!(end_total_small < start_total, "net physical VRAM must strictly shrink on /v1/vram reserve");

    // (b2) Idle server receiving large POST /v1/vram reserve (R = 2 GiB > kv_init + gdn_init):
    //      Zero GrowState emitted; physical VRAM strictly shrinks monotonically.
    let mut idle_large = ElasticVmmLedger::new(cfg.clone()).unwrap();
    let (lk0, lg0, le0) =
        (idle_large.kv_mapped_bytes(), idle_large.gdn_mapped_bytes(), idle_large.expert_mapped_bytes());
    let res_large = idle_large.set_reserved_vram_bytes(2 * GIB).unwrap();
    verify_vmm_actions_never_oversubscribe(lk0, lg0, le0, 18 * GIB, &res_large);
    assert!(!res_large.iter().any(|a| matches!(a, VmmResizeAction::GrowState { .. })));
    let end_total_large =
        idle_large.kv_mapped_bytes() + idle_large.gdn_mapped_bytes() + idle_large.expert_mapped_bytes();
    assert_eq!(end_total_large, 16 * GIB);
    assert!(end_total_large < start_total);

    // (b3) End-to-end SessionPoolManager idle elastic startup + /v1/vram reserve (256 MiB):
    let mut pool = SessionPoolManager::new(cfg, test_lifecycle_cfg()).unwrap();
    let (pk0, pg0, pe0) =
        (pool.vmm().kv_mapped_bytes(), pool.vmm().gdn_mapped_bytes(), pool.vmm().expert_mapped_bytes());
    assert_eq!((pk0, pg0, pe0), (512 * MIB, 256 * MIB, 18 * GIB - 768 * MIB));
    let pool_res = pool.set_reserved_vram_bytes(256 * MIB, 100).unwrap();
    let vmm_only: Vec<VmmResizeAction> = pool_res
        .iter()
        .filter_map(|a| match a {
            PoolAction::VmmResize(v) => Some(v.clone()),
            _ => None,
        })
        .collect();
    verify_vmm_actions_never_oversubscribe(pk0, pg0, pe0, 18 * GIB, &vmm_only);
    assert_eq!(
        pool.vmm().kv_mapped_bytes() + pool.vmm().gdn_mapped_bytes() + pool.vmm().expert_mapped_bytes(),
        18 * GIB - 256 * MIB
    );

    // (c) Non-chunk-aligned Pass A startup (kv_init = 360 MiB, gdn_init = 186 MiB, total = 16_546 MiB):
    //     total_aligned = align_down(16_546 MiB, 64 MiB) = 16_512 MiB;
    //     initial_expert derived strictly from `total_aligned - 546 MiB = 15_966 MiB` -> 15_936 MiB!
    let unaligned_cfg = VmmLedgerConfig {
        kv_min_bytes: 0,
        kv_initial_bytes: Some(360 * MIB),
        kv_max_bytes: Some(1024 * MIB),
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(186 * MIB),
        gdn_max_bytes: Some(512 * MIB),
        ..test_vmm_cfg((360 + 186 + 16_000) * MIB, 64 * MIB, 512 * MIB)
    };
    let mut u_ledger = ElasticVmmLedger::new(unaligned_cfg).unwrap();
    assert_eq!(u_ledger.kv_mapped_bytes(), 360 * MIB);
    assert_eq!(u_ledger.gdn_mapped_bytes(), 186 * MIB);
    assert_eq!(u_ledger.expert_mapped_bytes(), 15_936 * MIB);
    assert!(
        u_ledger.kv_mapped_bytes() + u_ledger.gdn_mapped_bytes() + u_ledger.expert_mapped_bytes()
            <= u_ledger.total_aligned_bytes(),
        "startup invariant kv + gdn + expert <= total_aligned must always hold"
    );
    let u_total = u_ledger.total_aligned_bytes();
    let (uk0, ug0, ue0) = (u_ledger.kv_mapped_bytes(), u_ledger.gdn_mapped_bytes(), u_ledger.expert_mapped_bytes());
    let u_acts = u_ledger.reconcile(400 * MIB, 186 * MIB).unwrap();
    verify_vmm_actions_never_oversubscribe(uk0, ug0, ue0, u_total, &u_acts);
    // Must shrink expert_cache BEFORE growing kv (360 -> 448) and gdn (186 -> 192).
    let exp_shrink = u_acts
        .iter()
        .position(|a| matches!(a, VmmResizeAction::ShrinkState { state_name, .. } if state_name == "expert_cache"))
        .expect("must shrink expert_cache first");
    let first_u_grow = u_acts.iter().position(|a| matches!(a, VmmResizeAction::GrowState { .. })).unwrap();
    assert!(exp_shrink < first_u_grow);
    assert!(
        u_ledger.kv_mapped_bytes() + u_ledger.gdn_mapped_bytes() + u_ledger.expert_mapped_bytes()
            <= u_ledger.effective_total_bytes()
    );
}

#[test]
fn vmm_cap_expert_bytes_uses_align_down_for_non_chunk_multiple_max() {
    // chunk = 64 MiB, max_bytes = 180 MiB (not a multiple of 64 MiB) -> MUST floor to 128 MiB <= 180 MiB!
    let cfg = VmmLedgerConfig { expert_cache_max_bytes: Some(180 * MIB), ..test_vmm_cfg(2 * GIB, 64 * MIB, 64 * MIB) };
    let mut ledger = ElasticVmmLedger::new(cfg).unwrap();
    assert_eq!(ledger.expert_mapped_bytes(), 128 * MIB);
    assert!(ledger.expert_mapped_bytes() <= 180 * MIB);

    // After growing & shrinking KV, expert_cache MUST still remain <= 180 MiB (128 MiB).
    ledger.reconcile(512 * MIB, 0).unwrap();
    assert_eq!(ledger.expert_mapped_bytes(), 128 * MIB);
    ledger.reconcile(0, 0).unwrap();
    assert_eq!(ledger.expert_mapped_bytes(), 128 * MIB);

    // max_bytes smaller than one chunk (e.g. 50 MiB < 64 MiB, min_bytes = 32 MiB <= 50 MiB):
    // align_down(50 MiB, 64 MiB) == 0 -> expert_mapped_bytes == 0 <= 50 MiB!
    let tiny_cap = VmmLedgerConfig { expert_cache_max_bytes: Some(50 * MIB), ..test_vmm_cfg(GIB, 64 * MIB, 32 * MIB) };
    let tiny_ledger = ElasticVmmLedger::new(tiny_cap).unwrap();
    assert_eq!(tiny_ledger.expert_mapped_bytes(), 0);
    assert_eq!(tiny_ledger.expert_min_aligned_bytes(), 0);

    // expert_cache_min_bytes > expert_cache_max_bytes MUST fail closed with InvalidConfig.
    let bad_cap = VmmLedgerConfig { expert_cache_max_bytes: Some(32 * MIB), ..test_vmm_cfg(GIB, 64 * MIB, 64 * MIB) };
    assert!(matches!(ElasticVmmLedger::new(bad_cap), Err(PoolError::InvalidConfig(_))));
}

#[test]
fn vmm_dense_model_absent_states_emit_zero_actions_and_defaults_are_neutral() {
    // Neutral library Defaults carry zero model-specific footprints or phantom state names.
    let def_vmm = VmmLedgerConfig::default();
    assert_eq!(def_vmm.kv_state_name, None);
    assert_eq!(def_vmm.gdn_state_name, None);
    assert_eq!(def_vmm.expert_cache_state_name, None);
    assert_eq!(def_vmm.kv_initial_bytes, None);
    assert_eq!(def_vmm.gdn_initial_bytes, None);
    assert!(ElasticVmmLedger::new(def_vmm).is_ok());

    let def_lc = LifecycleConfig::default();
    assert_eq!(def_lc.bytes_per_kv_token, 0);
    assert_eq!(def_lc.page_tokens, 1);
    assert_eq!(def_lc.gdn_bytes_per_seq, 0);

    let def_gate = ConcurrencyGateConfig::default();
    assert_eq!(def_gate.num_experts_per_layer, 0);
    assert_eq!(def_gate.top_k, 0);
    assert_eq!(def_gate.hard_max_batch, 1);
    assert!(ConcurrencyGate::new(def_gate).is_dense());

    // Dense model: only kv_state_name is Some("kv"); gdn and expert_cache are None.
    let dense_cfg = VmmLedgerConfig {
        total_vmm_bytes: 4 * GIB,
        chunk_bytes: 64 * MIB,
        kv_state_name: Some("kv".to_string()),
        gdn_state_name: None,
        expert_cache_state_name: None,
        ..VmmLedgerConfig::default()
    };
    let mut ledger = ElasticVmmLedger::new(dense_cfg).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 0);
    assert_eq!(ledger.gdn_mapped_bytes(), 0);
    assert_eq!(ledger.expert_mapped_bytes(), 0);

    // Even if caller passes non-zero GDN demand, absent states emit ZERO resize actions!
    let grow = ledger.reconcile(128 * MIB, 64 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 128 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 0);
    assert_eq!(ledger.expert_mapped_bytes(), 0);
    assert!(!grow.is_empty());
    assert!(grow.iter().all(|a| match a {
        VmmResizeAction::ShrinkState { state_name, .. }
        | VmmResizeAction::GrowState { state_name, .. }
        | VmmResizeAction::UpdateStateCapacityScalar { state_name, .. } => state_name == "kv",
    }));

    // Idle reserve emits zero actions for absent expert_cache/gdn.
    let shrink = ledger.reconcile(0, 0).unwrap();
    assert!(shrink.iter().all(|a| match a {
        VmmResizeAction::ShrinkState { state_name, .. }
        | VmmResizeAction::GrowState { state_name, .. }
        | VmmResizeAction::UpdateStateCapacityScalar { state_name, .. } => state_name == "kv",
    }));
    let res = ledger.set_reserved_vram_bytes(256 * MIB).unwrap();
    assert!(res.is_empty(), "absent expert_cache must emit zero actions on idle reserve: {res:?}");
}

#[test]
fn from_protocol_with_machine_honors_calib_overrides_and_nvme_bandwidth() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-calib-max-bytes",
      "constants": { "SLOT_BYTES": 1048576 },
      "calib": {
        "EXPERT_SLOTS": { "dtype": "u64", "default": 128, "min": 64, "max": 1024 }
      },
      "arenas": {
        "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 }
      },
      "states": {
        "kv_cache": { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16 },
        "expert_cache": {
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 67108864,
          "max_bytes": { "mul": [{ "calib": "EXPERT_SLOTS" }, "SLOT_BYTES"] },
          "shrink_tail_first": true
        }
      },
      "buffers": {},
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "op0": {
          "params": ["inout state@elastic", "inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_cache" }, { "state": "expert_cache" }] }] }
      }
    }"#;
    let machine_toml = r#"
schema_version = 1

[gpu]
index = 0
name = "Synthetic GPU"
sm = "sm_89"
vram_mib = 24576
pcie_gen = 4
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = false
supports_pdl = false

[host]
total_ram_mib = 65536
pinned_limit_mib = 32768
numa_nodes = 1
gpu_local_cores = [0, 1]
isa = "avx2"

[bandwidth]
vram_gbps = 900.0
dram_gpu_local_gbps = 60.0
dram_all_numa_gbps = 60.0
pcie_h2d_solo_gbps = 25.0
pcie_h2d_overlap_gbps = 20.0
cpu_moe_overlap_gbps = 40.0
nvme_odirect_read_gbps = 7.4
nvme_odirect_write_gbps = 6.1

[calib]
EXPERT_SLOTS = 512
"#;
    let machine = kaze_edge_manifest::MachineConfig::from_toml_str(machine_toml).unwrap();
    let verified_default = Verified::from_json_str(json, None).unwrap();
    let proto_default = Protocol::check(&verified_default).unwrap();
    let verified = Verified::from_json_str(json, Some(&machine)).unwrap();
    let proto = Protocol::check_with_machine(&verified, Some(&machine)).unwrap();

    let default_vmm = VmmLedgerConfig::from_protocol(&proto_default, 4 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    assert_eq!(default_vmm.expert_cache_max_bytes, Some(128 * MIB));

    let machine_vmm =
        VmmLedgerConfig::from_protocol_with_machine(&proto, Some(&machine), 4 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    assert_eq!(machine_vmm.expert_cache_max_bytes, Some(512 * MIB));
    assert_eq!(machine_vmm.kv_state_name.as_deref(), Some("kv_cache"));
    assert_eq!(machine_vmm.gdn_state_name, None);
    assert_eq!(machine_vmm.expert_cache_state_name.as_deref(), Some("expert_cache"));
    // 20 / (20 + 40) = 1/3 -> calibrated_overlap_frac_q16 = round(65536 / 3) = 21845.
    assert_eq!(machine_vmm.calibrated_overlap_frac_q16, Some(21_845));

    let machine_lc = LifecycleConfig::from_protocol_with_machine(&proto, Some(&machine));
    assert!((machine_lc.spill_cost.nvme_read_gbps - 7.4).abs() < 1e-9);
    assert!((machine_lc.spill_cost.nvme_write_gbps - 6.1).abs() < 1e-9);
}

#[test]
fn lifecycle_non_vram_anchor_gdn_promotion_rolls_back_atomically_on_oom() {
    // Total = 1024 MiB, expert_min = 512 MiB -> max KV+GDN = 512 MiB.
    // Without counting non-VRAM anchor GDN bytes in `worst_gdn`:
    // - Active session `active_s` uses 64 MiB KV + (1+1)*64 MiB = 128 MiB GDN = 192 MiB.
    // - Cold DRAM session `cold_s` has 64 MiB KV + a 256 MiB DRAM AnchorCheckpoint.
    // - Activating `new_s` matching `cold_s`'s prefix needs:
    //   - ACTUAL VRAM after promoting `cold_s`'s 256 MiB DRAM anchor:
    //     KV = 128 MiB, GDN = (2+1)*64 + 256 = 448 MiB -> total = 576 MiB > 512 MiB -> OutOfCapacity!
    let setup_pool = || -> (SessionPoolManager, Vec<u32>) {
        let vmm_cfg = test_vmm_cfg(1024 * MIB, 64 * MIB, 512 * MIB);
        let lc_cfg = LifecycleConfig {
            bytes_per_kv_token: 4096,
            page_tokens: 16,
            gdn_bytes_per_seq: 64 * MIB,
            anchor_token_ids: default_anchor_map(),
            ..LifecycleConfig::default()
        };
        let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

        let mut cold_toks: Vec<u32> = (1..=16_384).collect(); // 64 MiB KV
        cold_toks[8191] = ANCHOR_TOOL_OUTPUT_END;
        pool.activate_session("cold_s", &cold_toks, 100).unwrap();
        assert!(pool
            .record_anchor(
                "cold_s",
                AnchorCheckpoint {
                    checkpoint_id: 42,
                    token_id: ANCHOR_TOOL_OUTPUT_END,
                    label: "</tool_output>".to_string(),
                    token_position: 8192,
                    gdn_bytes: 256 * MIB,
                    tier: StorageTier::Vram,
                },
            )
            .unwrap());
        // Demote cold_s -> moves 64 MiB KV + 256 MiB anchor checkpoint to StorageTier::Dram.
        pool.on_finish("cold_s", FinishReason::Stop, 200).unwrap();
        assert_eq!(pool.radix().total_bytes_in_tier(StorageTier::Dram), (64 * MIB, 256 * MIB));

        // Activate unrelated active session `active_s` (64 MiB KV + (1+1)*64 MiB = 128 MiB GDN = 192 MiB).
        let active_toks: Vec<u32> = (100_000..116_384).collect();
        pool.activate_session("active_s", &active_toks, 300).unwrap();
        assert_eq!(pool.live_vram_usage(), (64 * MIB, 128 * MIB));

        (pool, cold_toks)
    };

    // 1. Test `activate_session_keys_for_prefill` rollback.
    {
        let (mut pool, cold_toks) = setup_pool();
        let nodes_before = pool.radix().node_count();
        let dram_before = pool.radix().total_bytes_in_tier(StorageTier::Dram);
        let vram_before = pool.live_vram_usage();

        let mut probe = cold_toks[..10_000].to_vec();
        probe.extend(200_000..201_000);
        let err = pool.activate_session_for_prefill("new_prefill", &probe, 0, 400).unwrap_err();
        assert!(matches!(err, PoolError::OutOfCapacity { .. }));
        assert!(pool.session("new_prefill").is_none(), "failed prefill activation must roll back session insert");
        assert_eq!(pool.radix().node_count(), nodes_before, "radix tree must roll back edge splits");
        assert_eq!(
            pool.radix().total_bytes_in_tier(StorageTier::Dram),
            dram_before,
            "DRAM anchor and KV pages must remain in DRAM after rollback"
        );
        assert_eq!(pool.live_vram_usage(), vram_before);
        assert!(matches!(pool.session("cold_s").unwrap().state, SessionState::DramCold { .. }));
        assert_eq!(pool.session("active_s").unwrap().state, SessionState::Active);
    }

    // 2. Test `activate_session_keys_with_headroom` rollback.
    {
        let (mut pool, cold_toks) = setup_pool();
        let nodes_before = pool.radix().node_count();
        let dram_before = pool.radix().total_bytes_in_tier(StorageTier::Dram);
        let vram_before = pool.live_vram_usage();

        let mut probe = cold_toks[..10_000].to_vec();
        probe.extend(300_000..301_000);
        let err = pool.activate_session_with_headroom("new_direct", &probe, 0, 400).unwrap_err();
        assert!(matches!(err, PoolError::OutOfCapacity { .. }));
        assert!(pool.session("new_direct").is_none(), "failed direct activation must roll back session insert");
        assert_eq!(pool.radix().node_count(), nodes_before, "radix tree must roll back edge splits");
        assert_eq!(
            pool.radix().total_bytes_in_tier(StorageTier::Dram),
            dram_before,
            "DRAM anchor and KV pages must remain in DRAM after rollback"
        );
        assert_eq!(pool.live_vram_usage(), vram_before);
        assert!(matches!(pool.session("cold_s").unwrap().state, SessionState::DramCold { .. }));
        assert_eq!(pool.session("active_s").unwrap().state, SessionState::Active);
    }
}

#[test]
fn lazy_warm_backend_preserves_turn2_kv_and_rejects_kv_warm() {
    // Elastic-KV model (`kv_min = 0, gdn_min = 0`) on a single-slot lazy-warm backend
    // (`supports_device_state_demote = false`): Turn-1 Stop/Length/Blur MUST NOT wipe KV/GDN
    // to 0 or bill phantom DRAM, Turn-2 reuses 100% of Turn-1 prefix, /v1/kv/warm fails cleanly,
    // and new sessions or /v1/vram evict VramIdle cleanly!
    let vmm_cfg = test_vmm_cfg(4 * GIB + 512 * MIB, 64 * MIB, 4 * GIB); // max KV+GDN = 512 MiB
    let lc_cfg = LifecycleConfig {
        supports_device_state_demote: false,
        tool_calls_ttl_ms: 20_000,
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 64 * MIB,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    assert!(!pool.supports_device_state_demote());

    // Turn 1: 16K prompt (64 MiB KV) + 128 MiB GDN ((1+1)*64 MiB) = 192 MiB mapped.
    let turn1: Vec<u32> = (1..=16_384).collect();
    pool.activate_session_for_prefill("chat", &turn1, 0, 100).unwrap();
    pool.commit_session_tokens("chat", &turn1, 200).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 64 * MIB);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 128 * MIB);

    // Finish with Stop -> stays lazily warm in VramIdle (NO DemoteToDram, NO ShrinkState -> 0, 0 DRAM!).
    let stop_acts = pool.on_finish("chat", FinishReason::Stop, 300).unwrap();
    assert!(!stop_acts.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert!(
        !stop_acts
            .iter()
            .any(|a| matches!(a, PoolAction::VmmResize(VmmResizeAction::ShrinkState { target_bytes: 0, .. }))),
        "lazy-warm backend must never emit destructive ShrinkState -> 0 on Stop: {stop_acts:?}"
    );
    assert_eq!(pool.session("chat").unwrap().state, SessionState::VramIdle { idle_since_ms: 300 });
    assert!(!pool.session("chat").unwrap().vram_pinned);
    assert_eq!(pool.live_dram_usage(), 0);
    assert_eq!(pool.vmm().kv_mapped_bytes(), 64 * MIB);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 128 * MIB);

    // /v1/kv/warm fails cleanly with UnsupportedOperation without shrinking expert_cache or pinning Warming!
    let exp_before_warm = pool.vmm().expert_mapped_bytes();
    let warm_err = pool.on_kv_warm("chat", 350).unwrap_err();
    assert!(matches!(warm_err, PoolError::UnsupportedOperation(_)));
    assert_eq!(pool.vmm().expert_mapped_bytes(), exp_before_warm);
    assert_eq!(pool.session("chat").unwrap().state, SessionState::VramIdle { idle_since_ms: 300 });

    // Turn 2 on SAME session -> 100% prefix reuse in VRAM with zero PromoteFromDram!
    let mut turn2 = turn1.clone();
    turn2.extend(20_000..21_000);
    let t2 = pool.activate_session_for_prefill("chat", &turn2, 0, 400).unwrap();
    assert_eq!(t2.prefix_match.matched_tokens, 16_384);
    assert!(!t2.actions.iter().any(|a| matches!(a, PoolAction::PromoteFromDram { .. })));
    pool.commit_session_tokens("chat", &turn2, 450).unwrap();

    // ToolCalls on lazy-warm backend: pins without ScheduleDramWriteThrough or phantom DRAM;
    // expiring TTL transitions to VramIdle (still warm, no ShrinkState -> 0!).
    let tc = pool.on_finish("chat", FinishReason::ToolCalls, 500).unwrap();
    assert!(!tc.iter().any(|a| matches!(a, PoolAction::ScheduleDramWriteThrough { .. })));
    assert_eq!(pool.live_dram_usage(), 0);
    let tick = pool.on_tick(25_000).unwrap();
    assert!(!tick.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert_eq!(pool.session("chat").unwrap().state, SessionState::VramIdle { idle_since_ms: 25_000 });
    assert_eq!(pool.vmm().kv_mapped_bytes(), 128 * MIB); // 17_384 toks -> 68 MiB -> 128 MiB aligned

    // Tab blur on Active session -> parks in VramIdle without DemoteToDram or ShrinkState -> 0!
    pool.activate_session_for_prefill("chat", &turn2, 0, 26_000).unwrap();
    let blur = pool.on_tab_blur("chat", 26_100).unwrap();
    assert!(!blur.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert_eq!(pool.session("chat").unwrap().state, SessionState::VramIdle { idle_since_ms: 26_100 });
    assert_eq!(pool.live_dram_usage(), 0);

    // New unrelated Session B needing 320 MiB KV + 128 MiB GDN = 448 MiB (<= 512 MiB max_state,
    // but A+B would exceed 512 MiB): cleanly evicts VramIdle `"chat"` (NO DemoteToDram)!
    let sess_b: Vec<u32> = (100_000..181_920).collect(); // 81_920 toks = 320 MiB KV
    let act_b = pool.activate_session("sess_b", &sess_b, 27_000).unwrap();
    assert!(act_b.actions.iter().any(|a| matches!(
        a,
        PoolAction::DropColdSession { session_id, reason: DropReason::VramEvicted, .. }
            if session_id == "chat"
    )));
    assert!(!act_b.actions.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })));
    assert!(pool.session("chat").is_none());
    assert_eq!(pool.session("sess_b").unwrap().state, SessionState::Active);

    // Finish sess_b -> VramIdle, then /v1/vram reserves 512 MiB -> evicts VramIdle sess_b & shrinks VRAM cleanly!
    pool.on_finish("sess_b", FinishReason::Stop, 28_000).unwrap();
    let res = pool.set_reserved_vram_bytes(512 * MIB, 28_500).unwrap();
    assert!(res.iter().any(|a| matches!(
        a,
        PoolAction::DropColdSession { session_id, reason: DropReason::VramEvicted, .. }
            if session_id == "sess_b"
    )));
    assert_eq!(pool.vmm().kv_mapped_bytes(), 0);
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 0);
    assert_eq!(pool.vmm().reserved_vram_bytes(), 512 * MIB);
}

#[test]
fn spill_policy_and_spill_arena_enforcement() {
    let build_proto = |with_spill_arena: bool, spill_policy_json: &str| -> Protocol {
        let ssd_arena_json = if with_spill_arena {
            r#", "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }"#
        } else {
            ""
        };
        let spill_arena_json = if with_spill_arena { r#", "spill_arena": "ssd_ro""# } else { "" };
        let json = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "synthetic-spill-policy",
              "arenas": {{
                "elastic":  {{ "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 }},
                "ram_pool": {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }}{ssd_arena_json}
              }},
              "states": {{
                "kv_cache": {{
                  "arena": "elastic",
                  "kind": "paged_tokens",
                  "bytes_per_token": 4096,
                  "page_tokens": 16,
                  "backing_arena": "ram_pool"{spill_arena_json}{spill_policy_json}
                }},
                "gdn_rec": {{ "arena": "elastic", "kind": "per_seq", "bytes_per_seq": 134217728 }},
                "expert_cache": {{ "arena": "elastic", "kind": "byte_pool", "min_bytes": 1073741824, "shrink_tail_first": true }}
              }},
              "buffers": {{}},
              "modules": {{
                "m": {{ "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }}
              }},
              "ops": {{
                "op0": {{
                  "params": ["inout state@elastic", "inout state@elastic", "inout state@elastic"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "p": {{ "init": true, "calls": [{{ "op": "op0", "args": [{{ "state": "kv_cache" }}, {{ "state": "gdn_rec" }}, {{ "state": "expert_cache" }}] }}] }}
              }}
            }}"#
        );
        let verified = Verified::from_json_str(&json, None).unwrap();
        Protocol::check(&verified).unwrap()
    };

    // 1. SpillPolicy::Never WITH spill_arena -> NEVER emits SpillToNvme even for a huge 32K session!
    let proto_never = build_proto(true, r#", "spill_policy": "never""#);
    let mut lc_never = LifecycleConfig::from_protocol(&proto_never);
    assert_eq!(lc_never.spill_policy, SpillPolicy::Never);
    assert!(lc_never.has_spill_arena);
    lc_never.dram_budget_bytes = 64 * MIB;
    let vmm_never = VmmLedgerConfig::from_protocol(&proto_never, 16 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    let mut pool_never = SessionPoolManager::new(vmm_never, lc_never).unwrap();
    let long_toks: Vec<u32> = (1..=32_768).collect(); // 128 MiB KV + 128 MiB GDN = 256 MiB > 64 MiB DRAM
    pool_never.activate_session("long", &long_toks, 100).unwrap();
    let acts_never = pool_never.on_finish("long", FinishReason::Stop, 200).unwrap();
    assert!(!acts_never.iter().any(|a| matches!(a, PoolAction::SpillToNvme { .. })));
    assert!(acts_never.iter().any(|a| matches!(
        a,
        PoolAction::DropColdSession { session_id, reason: DropReason::SpillPolicyDisabled, .. }
            if session_id == "long"
    )));
    assert!(pool_never.session("long").is_none());

    // 2. Omitted spill_arena (`has_spill_arena == false`) even with SpillPolicy::Always -> NEVER spills!
    let proto_no_arena = build_proto(false, r#", "spill_policy": "always""#);
    let mut lc_no_arena = LifecycleConfig::from_protocol(&proto_no_arena);
    assert_eq!(lc_no_arena.spill_policy, SpillPolicy::Always);
    assert!(!lc_no_arena.has_spill_arena);
    lc_no_arena.dram_budget_bytes = 64 * MIB;
    let vmm_no_arena = VmmLedgerConfig::from_protocol(&proto_no_arena, 16 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    let mut pool_no_arena = SessionPoolManager::new(vmm_no_arena, lc_no_arena).unwrap();
    pool_no_arena.activate_session("long", &long_toks, 100).unwrap();
    let acts_no_arena = pool_no_arena.on_finish("long", FinishReason::Stop, 200).unwrap();
    assert!(!acts_no_arena.iter().any(|a| matches!(a, PoolAction::SpillToNvme { .. })));
    assert!(acts_no_arena.iter().any(|a| matches!(
        a,
        PoolAction::DropColdSession { session_id, reason: DropReason::SpillPolicyDisabled, .. }
            if session_id == "long"
    )));

    // 3. SpillPolicy::Always WITH spill_arena -> spills even a tiny 32-token session (skipping SpillCost rejection)!
    let proto_always = build_proto(true, r#", "spill_policy": "always""#);
    let mut lc_always = LifecycleConfig::from_protocol(&proto_always);
    assert_eq!(lc_always.spill_policy, SpillPolicy::Always);
    assert!(lc_always.has_spill_arena);
    lc_always.dram_budget_bytes = 64 * MIB;
    let vmm_always = VmmLedgerConfig::from_protocol(&proto_always, 16 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    let mut pool_always = SessionPoolManager::new(vmm_always, lc_always).unwrap();
    let tiny_toks: Vec<u32> = (1..=32).collect(); // 128 MiB GDN > 64 MiB DRAM; SpillCost would reject!
    pool_always.activate_session("tiny", &tiny_toks, 100).unwrap();
    let acts_always = pool_always.on_finish("tiny", FinishReason::Stop, 200).unwrap();
    assert!(acts_always.iter().any(|a| matches!(
        a,
        PoolAction::SpillToNvme { session_id, .. } if session_id == "tiny"
    )));
    assert!(matches!(pool_always.session("tiny").unwrap().state, SessionState::NvmeSpilled { .. }));
}

#[test]
fn vmm_startup_invariant_counterexample_vram_static_filter_fail_closed_and_resync() {
    // 1. Exact startup counterexample: chunk = 64M, kv_min = 0, kv_init = 10M, gdn_min = 18M,
    //    total_vmm = 1082M -> floor = 18M, total_aligned = 18M + 1024M = 1042M.
    //    Old code computed remaining from total_vmm (1054M -> 1024M) causing 10 + 18 + 1024 = 1052M > 1042M!
    let ce_cfg = VmmLedgerConfig {
        total_vmm_bytes: (10 + 18 + 1054) * MIB,
        chunk_bytes: 64 * MIB,
        kv_min_bytes: 0,
        kv_initial_bytes: Some(10 * MIB),
        gdn_min_bytes: 18 * MIB,
        gdn_initial_bytes: None,
        expert_cache_min_bytes: 64 * MIB,
        kv_state_name: Some("kv_cache".into()),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let ce = ElasticVmmLedger::new(ce_cfg).unwrap();
    assert_eq!(ce.total_aligned_bytes(), 1042 * MIB);
    assert_eq!(ce.kv_mapped_bytes(), 10 * MIB);
    assert_eq!(ce.gdn_mapped_bytes(), 18 * MIB);
    assert_eq!(ce.expert_mapped_bytes(), 960 * MIB);
    assert!(
        ce.kv_mapped_bytes() + ce.gdn_mapped_bytes() + ce.expert_mapped_bytes() <= ce.total_aligned_bytes(),
        "startup invariant kv + gdn + expert <= total_aligned violated!"
    );

    // init_state_bytes > total_aligned fails closed with OutOfCapacity.
    let bad_init = VmmLedgerConfig {
        total_vmm_bytes: 70 * MIB,
        chunk_bytes: 64 * MIB,
        kv_min_bytes: 0,
        kv_initial_bytes: Some(70 * MIB),
        kv_state_name: Some("kv_cache".into()),
        ..VmmLedgerConfig::default()
    };
    assert!(matches!(ElasticVmmLedger::new(bad_init), Err(PoolError::OutOfCapacity { .. })));

    // 2. VRAM-only `kv_max_bytes` fails closed with OutOfCapacity (and triggers idle reclamation in SessionPoolManager).
    let cap_vmm = VmmLedgerConfig {
        kv_max_bytes: Some(128 * MIB),
        kv_has_dram_backing: false,
        gdn_max_bytes: Some(256 * MIB),
        gdn_has_dram_backing: false,
        ..test_vmm_cfg(8 * GIB, 64 * MIB, GIB)
    };
    let mut cap_pool = SessionPoolManager::new(
        cap_vmm,
        LifecycleConfig { bytes_per_kv_token: 4096, page_tokens: 16, gdn_bytes_per_seq: 0, ..Default::default() },
    )
    .unwrap();
    let s1_toks: Vec<u32> = (1..=24_576).collect(); // 96 MiB <= 128 MiB
    cap_pool.activate_session("s1", &s1_toks, 100).unwrap();
    cap_pool.on_finish("s1", FinishReason::ToolCalls, 150).unwrap();
    // s2 (96 MiB): combined 192 MiB > kv_max (128 MiB) -> MUST preempt ToolCallsPinned s1 and succeed!
    let s2_toks: Vec<u32> = (50_000..74_576).collect();
    let act_s2 = cap_pool.activate_session("s2", &s2_toks, 200).unwrap();
    assert!(act_s2
        .actions
        .iter()
        .any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "s1")));
    // s3 alone needs 160 MiB > kv_max (128 MiB) -> MUST fail closed with OutOfCapacity!
    let s3_toks: Vec<u32> = (100_000..140_960).collect(); // 160 MiB
    assert!(matches!(cap_pool.activate_session("s3", &s3_toks, 300), Err(PoolError::OutOfCapacity { .. })));
    assert!(cap_pool.session("s3").is_none());

    // 3. Strictly filter `VmmLedgerConfig::from_protocol` to `ArenaTier::VramVmm` states & account secondary VMM states.
    let static_and_secondary_json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-static-and-secondary",
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 }
      },
      "states": {
        "static_gdn":   { "arena": "vram",    "kind": "per_seq",      "bytes_per_seq": 33554432 },
        "kv_main":      { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16, "initial_pages": 1024 },
        "kv_aux":       { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 2048, "page_tokens": 16, "initial_pages": 1024 },
        "expert_cache": { "arena": "elastic", "kind": "byte_pool",    "min_bytes": 67108864, "shrink_tail_first": true }
      },
      "buffers": {},
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "op0": {
          "params": ["inout state@vram", "inout state@elastic", "inout state@elastic", "inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "static_gdn" }, { "state": "kv_main" }, { "state": "kv_aux" }, { "state": "expert_cache" }] }] }
      }
    }"#;
    let v_mix = Verified::from_json_str(static_and_secondary_json, None).unwrap();
    let p_mix = Protocol::check(&v_mix).unwrap();
    let mix_vmm_cfg = VmmLedgerConfig::from_protocol(&p_mix, 1024 * MIB, DEFAULT_VMM_GRANULARITY_BYTES);
    assert_eq!(mix_vmm_cfg.kv_state_name.as_deref(), Some("kv_main"));
    assert_eq!(mix_vmm_cfg.gdn_state_name, None, "vram_static state must NEVER be tracked as elastic VMM");
    assert_eq!(mix_vmm_cfg.expert_cache_state_name.as_deref(), Some("expert_cache"));
    assert_eq!(mix_vmm_cfg.secondary_vmm_state_names, vec!["kv_aux".to_string()]);
    assert_eq!(mix_vmm_cfg.secondary_vmm_fixed_bytes, 32 * MIB);
    assert_eq!(mix_vmm_cfg.kv_min_bytes, 64 * MIB);
    assert_eq!(mix_vmm_cfg.kv_initial_bytes, Some(64 * MIB));
    let mut mix_ledger = ElasticVmmLedger::new(mix_vmm_cfg).unwrap();
    assert_eq!(mix_ledger.total_aligned_bytes(), 992 * MIB);
    assert_eq!(mix_ledger.kv_mapped_bytes(), 64 * MIB);
    assert_eq!(mix_ledger.expert_mapped_bytes(), 896 * MIB);
    let mix_acts = mix_ledger.reconcile(128 * MIB, 64 * MIB).unwrap();
    assert!(
        !mix_acts.iter().any(|a| match a {
            VmmResizeAction::ShrinkState { state_name, .. }
            | VmmResizeAction::GrowState { state_name, .. }
            | VmmResizeAction::UpdateStateCapacityScalar { state_name, .. } => state_name == "static_gdn",
        }),
        "must never emit resize actions for vram_static states"
    );
    assert!(
        mix_ledger.kv_mapped_bytes()
            + mix_ledger.gdn_mapped_bytes()
            + mix_ledger.secondary_vmm_fixed_bytes()
            + mix_ledger.expert_mapped_bytes()
            <= mix_ledger.effective_total_bytes()
    );

    // 4. Simulated mid-plan `GrowState` failure + `resync_vmm_active_bytes` parity.
    let mut rpool = SessionPoolManager::new(
        test_vmm_cfg(10 * GIB, 64 * MIB, 4 * GIB),
        LifecycleConfig { bytes_per_kv_token: 4096, page_tokens: 16, gdn_bytes_per_seq: 0, ..Default::default() },
    )
    .unwrap();
    let rollback = rpool.clone();
    let big_toks: Vec<u32> = (1..=524_288).collect(); // 2 GiB KV
    let plan = rpool.activate_session("s_big", &big_toks, 100).unwrap();
    assert!(plan.actions.iter().any(|a| matches!(
        a,
        PoolAction::VmmResize(VmmResizeAction::ShrinkState { state_name, target_bytes, .. })
            if state_name == "expert_cache" && *target_bytes == 8 * GIB
    )));
    // Simulate GPU ShrinkState(expert 10G -> 8G) succeeded, then GrowState(kv 0 -> 2G) failed!
    rpool = rollback;
    rpool.resync_vmm_active_bytes(0, 0, 8 * GIB);
    assert_eq!(rpool.vmm().kv_mapped_bytes(), 0);
    assert_eq!(rpool.vmm().expert_mapped_bytes(), 8 * GIB);
    let cap_sync = rpool.vmm().state_capacity_actions();
    assert!(cap_sync.iter().any(|a| matches!(
        a,
        VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes }
            if state_name == "expert_cache" && *active_bytes == 8 * GIB
    )));
    // Next reconcile knows expert_cache is at 8 GiB and grows it back cleanly to 10 GiB!
    let mut recover_ledger = rpool.vmm().clone();
    let regrow = recover_ledger.reconcile(0, 0).unwrap();
    assert!(regrow.iter().any(|a| matches!(
        a,
        VmmResizeAction::GrowState { state_name, from_bytes, target_bytes }
            if state_name == "expert_cache" && *from_bytes == 8 * GIB && *target_bytes == 10 * GIB
    )));
}

#[test]
fn warming_ttl_expiration_target_ready_by_and_active_preemption() {
    // Max KV+GDN = 512 MiB (total = 4.5 GiB, expert_min = 4 GiB).
    let vmm_cfg = test_vmm_cfg(4 * GIB + 512 * MIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        warming_ttl_ms: 15_000,
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 64 * MIB,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // 1. Abandoned /v1/kv/warm expires cleanly in on_tick after warming_ttl_ms (15s).
    let toks_a: Vec<u32> = (1..=32_768).collect(); // 128 MiB KV + 128 MiB GDN = 256 MiB
    pool.activate_session("tab_a", &toks_a, 1_000).unwrap();
    pool.on_finish("tab_a", FinishReason::Stop, 2_000).unwrap();
    pool.on_kv_warm("tab_a", 5_000).unwrap();
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::Warming { .. }));
    assert_eq!(pool.vmm().expert_mapped_bytes(), 4 * GIB + 256 * MIB);

    // Before TTL (t = 19_999): still Warming!
    assert!(pool.on_tick(19_999).unwrap().is_empty());
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::Warming { .. }));

    // At TTL (t = 20_000 = 5_000 + 15_000): demotes to DramCold and returns VRAM to expert_cache!
    let exp = pool.on_tick(20_000).unwrap();
    assert!(exp.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "tab_a")));
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::DramCold { demoted_at_ms: 20_000 }));
    assert_eq!(pool.vmm().expert_mapped_bytes(), 4 * GIB + 512 * MIB);

    // 2. Honors explicit target_ready_by_ms > last_active_ms + warming_ttl_ms.
    pool.on_kv_warm_with_deadline("tab_a", 21_000, Some(50_000)).unwrap();
    assert!(pool.on_tick(40_000).unwrap().is_empty(), "must honor target_ready_by_ms = 50_000");
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::Warming { .. }));
    let exp2 = pool.on_tick(50_000).unwrap();
    assert!(exp2.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "tab_a")));

    // 3. Active generation request under tight VRAM immediately preempts idle `Warming` pin (NO 409!).
    pool.on_kv_warm("tab_a", 60_000).unwrap();
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::Warming { .. }));
    let toks_active: Vec<u32> = (100_000..165_536).collect(); // 256 MiB KV + 128 MiB GDN = 384 MiB (256+384 > 512!)
    let act = pool.activate_session("active_req", &toks_active, 60_100).unwrap();
    assert!(act.actions.iter().any(|a| matches!(
        a,
        PoolAction::DemoteToDram { session_id, .. } if session_id == "tab_a"
    )));
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::DramCold { .. }));
    assert_eq!(pool.session("active_req").unwrap().state, SessionState::Active);

    // 4. on_kv_warm while Active holds 384 MiB (leaving 128 MiB < 256 MiB) MUST NOT preempt itself
    //    and MUST roll back cleanly with OutOfCapacity!
    let err = pool.on_kv_warm("tab_a", 60_200).unwrap_err();
    assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    assert!(matches!(pool.session("tab_a").unwrap().state, SessionState::DramCold { .. }));
    assert_eq!(pool.session("active_req").unwrap().state, SessionState::Active);
}

#[test]
fn per_seq_null_slot0_billed_once_in_vram_and_not_in_dram() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-gdn-null-slot",
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "elastic": { "tier": "vram_vmm", "chunk_mib": 16, "min_mib": 16 }
      },
      "states": {
        "kv_cache": { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16, "min_pages": 0 },
        "gdn_rec":  { "arena": "elastic", "kind": "per_seq",      "bytes_per_seq": 16777216, "initial_seqs": 1, "max_seqs": 4 }
      },
      "buffers": {
        "gdn_cap": { "arena": "vram", "kind": "input", "dtype": "u64", "shape": [1], "fill": "state_capacity", "domain": { "capacity_of": "gdn_rec" } }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "op0": {
          "params": ["inout state@elastic", "inout state@elastic", "in buffer<u64>@vram"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_cache" }, { "state": "gdn_rec" }, { "buf": "gdn_cap" }] }] }
      }
    }"#;
    let verified = Verified::from_json_str(json, None).unwrap();
    let proto = Protocol::check(&verified).unwrap();
    let lc_cfg = LifecycleConfig::from_protocol(&proto);
    assert_eq!(lc_cfg.gdn_bytes_per_seq, 16 * MIB, "single-session stride must be 1 * bytes_per_seq");

    let vmm_cfg = VmmLedgerConfig::from_protocol(&proto, 4 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    assert_eq!(pool.live_vram_usage().1, 0);
    assert_eq!(pool.live_dram_usage(), 0);

    for b in 1usize..=4 {
        let sid = format!("s{b}");
        let toks: Vec<u32> = ((b as u32) * 1000..(b as u32) * 1000 + 16).collect();
        pool.activate_session(&sid, &toks, b as u64 * 100).unwrap();
        let expected_vram_gdn = (b as u64 + 1) * 16 * MIB;
        assert_eq!(
            pool.live_vram_usage().1,
            expected_vram_gdn,
            "for B={b} active sessions, VRAM GDN must be (B+1)*16 MiB = {expected_vram_gdn}"
        );
        assert_eq!(pool.vmm().gdn_mapped_bytes(), expected_vram_gdn);
    }

    // Demote all 4 to DramCold -> VRAM GDN == 0, DRAM GDN == 4 * 16 MiB (NO null slot 0 in DRAM!).
    for b in 1usize..=4 {
        let sid = format!("s{b}");
        let acts = pool.on_finish(&sid, FinishReason::Stop, 1000 + b as u64 * 10).unwrap();
        assert!(acts.iter().any(|a| matches!(
            a,
            PoolAction::DemoteToDram { session_id, gdn_bytes, .. }
                if session_id == &sid && *gdn_bytes == 16 * MIB
        )));
    }
    assert_eq!(pool.live_vram_usage().1, 0);
    let dram_kv = 4 * 16 * 4096; // 4 sessions * 1 page (64 KiB)
    assert_eq!(pool.live_dram_usage(), dram_kv + 4 * 16 * MIB);
}

#[test]
fn orphaned_dram_pruning_cross_tier_eviction_safety_and_prefix_downgrade() {
    // 1. 100 <think>-stripped diverging turns leave 0 leaked DRAM bytes and preserve live cold siblings!
    let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        dram_budget_bytes: 128 * MIB,
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 0,
        has_spill_arena: false,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg.clone(), lc_cfg).unwrap();

    // Sibling cold session holding 32 MiB in DRAM (8K tokens).
    let sibling_toks: Vec<u32> = (900_000..908_192).collect();
    pool.activate_session("live_sibling", &sibling_toks, 10).unwrap();
    pool.on_finish("live_sibling", FinishReason::Stop, 20).unwrap();
    let sibling_dram = pool.live_dram_usage();
    assert_eq!(sibling_dram, 32 * MIB);

    // 100 diverging turns on `"chat"` sharing 1K prefix + unique 4K <think> suffix (16 MiB each -> 1.6 GiB if leaked!).
    let base_prefix: Vec<u32> = (1..=1024).collect();
    for turn in 0u32..100 {
        let mut prompt = base_prefix.clone();
        let base = 10_000 + turn * 5_000;
        prompt.extend(base..(base + 4096));
        pool.activate_session("chat", &prompt, 100 + turn as u64 * 10).unwrap();
        pool.on_finish("chat", FinishReason::Stop, 105 + turn as u64 * 10).unwrap();
    }
    // Only live_sibling (32 MiB) + Turn 99 of chat (20 MiB) should occupy DRAM; 0 leaked bytes from Turns 0..98!
    assert_eq!(pool.live_dram_usage(), 32 * MIB + 20 * MIB);
    assert!(
        pool.session("live_sibling").is_some(),
        "orphaned DRAM pruning must reclaim dead nodes BEFORE dropping live cold sessions!"
    );

    // 2. Cross-tier Union-Find safety: evicting unpinned Vram ancestor MUST demote it to Dram
    //    instead of deleting descendant DramCold / NvmeSpilled sessions!
    let mut tree = RadixPrefixTree::new(16, 1024, default_anchor_map());
    let p: Vec<u32> = (1..=32).collect(); // 2 pages = 2048 B in Vram (unpinned)
    let mut v_branch = p.clone();
    v_branch.extend(100..116); // +1 page = 1024 B in Vram (unpinned leaf)
    let mut d_branch = p.clone();
    d_branch.extend(200..216); // +1 page = 1024 B in Dram
    let mut n_branch = d_branch.clone();
    n_branch.extend(300..316); // +1 page = 1024 B in Nvme

    let mv = tree.insert_or_match(&v_branch, 100, StorageTier::Vram);
    let md = tree.insert_or_match(&d_branch, 200, StorageTier::Dram);
    let mn = tree.insert_or_match(&n_branch, 300, StorageTier::Nvme);
    let p_node = tree.longest_prefix(&p).matched_node;
    assert_eq!(tree.node_tier(p_node), Some(StorageTier::Vram));

    let (comps, _) = tree.find_evictable_components(StorageTier::Vram);
    assert_eq!(comps.len(), 1);
    assert_eq!(comps[0].reclaimable_bytes, 3072); // P (2048) + Child_V (1024)
    assert!(!comps[0].node_ids.contains(&md.leaf_node), "Dram descendant must not be in Vram component");
    assert!(!comps[0].node_ids.contains(&mn.leaf_node), "Nvme descendant must not be in Vram component");

    let reclaimed = tree.evict_component(&comps[0]);
    assert_eq!(reclaimed, 3072);
    assert!(!tree.contains_node(mv.leaf_node), "pure Vram leaf should be deleted");
    assert!(tree.contains_node(p_node), "Vram ancestor of Dram/Nvme descendants MUST NOT be deleted");
    assert_eq!(tree.node_tier(p_node), Some(StorageTier::Dram), "Vram ancestor MUST be demoted to Dram");
    assert!(tree.contains_node(md.leaf_node), "Dram descendant MUST survive intact");
    assert!(tree.contains_node(mn.leaf_node), "Nvme descendant MUST survive intact");
    assert_eq!(tree.total_bytes_in_tier(StorageTier::Vram), (0, 0));
    assert_eq!(tree.longest_prefix(&n_branch).matched_tokens, n_branch.len());

    // Also verify SessionPoolManager preserves DramCold & NvmeSpilled sessions across Vram eviction!
    let mut ct_pool = SessionPoolManager::new(
        test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB),
        LifecycleConfig {
            bytes_per_kv_token: 4096,
            page_tokens: 16,
            gdn_bytes_per_seq: 0,
            supports_device_state_demote: true,
            ..Default::default()
        },
    )
    .unwrap();
    let shared_p: Vec<u32> = (1..=16_384).collect(); // 64 MiB
    let mut s_vram_toks = shared_p.clone();
    s_vram_toks.extend(50_000..66_384);
    let mut s_dram_toks = shared_p.clone();
    s_dram_toks.extend(80_000..96_384);
    ct_pool.activate_session("s_vram", &s_vram_toks, 100).unwrap();
    ct_pool.activate_session("s_dram", &s_dram_toks, 110).unwrap();
    ct_pool.on_finish("s_dram", FinishReason::Stop, 120).unwrap(); // shared_p stays Vram (pinned by s_vram), s_dram tail -> Dram!
                                                                   // Unpin s_vram by switching backend to lazy-warm park (or testing evict_radix_components directly on unpinned Vram):
    ct_pool.set_supports_device_state_demote(false);
    ct_pool.on_finish("s_vram", FinishReason::Stop, 130).unwrap(); // s_vram -> VramIdle (unpinned!), shared_p still Vram!
    let ev = ct_pool.evict_radix_components(StorageTier::Vram, 128 * MIB);
    assert!(!ev.is_empty());
    assert!(ct_pool.session("s_dram").is_some(), "DramCold descendant session MUST survive Vram eviction!");
    assert_eq!(ct_pool.radix().longest_prefix(&s_dram_toks).matched_tokens, s_dram_toks.len());

    // 3. `reusable_prefix_len` pre-check & post-activation downgrade prevent stale `token_count`!
    let mut dg_pool = SessionPoolManager::new(
        vmm_cfg,
        LifecycleConfig { bytes_per_kv_token: 4096, page_tokens: 16, gdn_bytes_per_seq: 0, ..Default::default() },
    )
    .unwrap();
    let prompt_1k: Vec<u32> = (1..=1000).collect();
    dg_pool.activate_session("seed", &prompt_1k[..900], 10).unwrap();
    dg_pool.on_finish("seed", FinishReason::Stop, 20).unwrap();

    // Pre-check downgrade to 0: Radix matches 900, physical backend reports 0 reusable!
    let act_zero = dg_pool.activate_session_for_prefill_with_reusable("req_a", &prompt_1k, 64, Some(0), 30).unwrap();
    assert_eq!(act_zero.prefix_match.matched_tokens, 0);
    assert_eq!(act_zero.pending_prefill_tokens, 1000);
    assert_eq!(dg_pool.session("req_a").unwrap().token_count, 0);
    // Chunk 1 (0..500) commits exact 500 tokens (does NOT return early with stale 900!).
    dg_pool.commit_session_tokens("req_a", &prompt_1k[..500], 40).unwrap();
    assert_eq!(dg_pool.session("req_a").unwrap().token_count, 500);
    assert_eq!(dg_pool.session("req_a").unwrap().pending_prefill_tokens, 500);
    dg_pool.abort_prefill_session("req_a", 50).unwrap();
    assert_eq!(dg_pool.session("req_a").unwrap().token_count, 500);

    // Post-activation downgrade helper also prevents stale `token_count`!
    dg_pool.activate_session_for_prefill("req_b", &prompt_1k, 64, 60).unwrap();
    assert_eq!(dg_pool.session("req_b").unwrap().token_count, 900);
    dg_pool.downgrade_session_prefix_tokens("req_b", &prompt_1k[..200], 65).unwrap();
    assert_eq!(dg_pool.session("req_b").unwrap().token_count, 200);
    assert_eq!(dg_pool.session("req_b").unwrap().pending_prefill_tokens, 800);
    dg_pool.commit_session_tokens("req_b", &prompt_1k[..500], 70).unwrap();
    assert_eq!(dg_pool.session("req_b").unwrap().token_count, 500);
}

#[test]
fn scheduler_chunk_clamping_calib_background_progress_and_aging() {
    // 1. PrefillSlicerConfig clamps chunk bounds to `proto.total_tokens.max` and calibrates
    //    `prefill_hybrid_max_tokens` from `CalibRole::PrefillCpuThreshold`!
    let json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-slicer-clamp",
      "vars": {
        "total_tokens": { "max": 512, "role": "total_tokens" },
        "num_seqs":     { "max": 4,   "role": "num_seqs" }
      },
      "calib": {
        "HYBRID_CUTOFF": { "dtype": "u64", "default": 96, "min": 16, "max": 512, "role": "prefill_cpu_threshold" }
      },
      "arenas": { "vram": { "tier": "vram_static" } },
      "buffers": {
        "tok_in":  { "arena": "vram", "kind": "input",  "dtype": "u32", "shape": ["total_tokens"], "fill": "input_tokens" },
        "tok_out": { "arena": "vram", "kind": "output", "dtype": "u32", "shape": ["num_seqs"],     "fill": "output_tokens" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "step_op": {
          "params": ["in buffer<u32>@vram", "out buffer<u32>@vram"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [{ "calib": "HYBRID_CUTOFF" },1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 4, "tokens_per_seq": 1 },
          "calls": [{ "op": "step_op", "args": [{ "buf": "tok_in" }, { "buf": "tok_out" }] }]
        }
      }
    }"#;
    let machine_toml = r#"
schema_version = 1
[gpu]
index = 0
name = "Synthetic"
sm = "sm_89"
vram_mib = 24576
pcie_gen = 4
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = false
supports_pdl = false
[host]
total_ram_mib = 65536
pinned_limit_mib = 32768
numa_nodes = 1
gpu_local_cores = [0, 1]
isa = "avx2"
[bandwidth]
vram_gbps = 900.0
dram_gpu_local_gbps = 60.0
dram_all_numa_gbps = 60.0
pcie_h2d_solo_gbps = 25.0
pcie_h2d_overlap_gbps = 20.0
cpu_moe_overlap_gbps = 40.0
nvme_odirect_read_gbps = 6.0
nvme_odirect_write_gbps = 5.0
[calib_roles]
prefill_cpu_threshold = 256
"#;
    let machine = kaze_edge_manifest::MachineConfig::from_toml_str(machine_toml).unwrap();
    let verified = Verified::from_json_str(json, Some(&machine)).unwrap();
    let proto = Protocol::check_with_machine(&verified, Some(&machine)).unwrap();

    let cfg_proto = PrefillSlicerConfig::from_protocol(&proto);
    assert_eq!(cfg_proto.min_chunk_tokens, 512);
    assert_eq!(cfg_proto.max_chunk_tokens, 512);
    assert_eq!(cfg_proto.background_decode_budget_steps, DEFAULT_BACKGROUND_DECODE_BUDGET_STEPS);

    let cfg_mach = PrefillSlicerConfig::from_protocol_with_machine(&proto, Some(&machine));
    assert_eq!(cfg_mach.max_chunk_tokens, 512);
    assert_eq!(cfg_mach.prefill_hybrid_max_tokens, 256);

    let resolved = machine.resolve_calib(&verified.manifest().calib).unwrap();
    let cfg_calib = PrefillSlicerConfig::from_protocol_with_calib(&proto, &resolved);
    assert_eq!(cfg_calib.prefill_hybrid_max_tokens, 256);

    let mut slicer = PrefillTimeSlicer::new(cfg_mach);
    assert_eq!(slicer.chunk_tokens(false), 512);
    assert_eq!(slicer.chunk_tokens(true), 512);
    slicer.observe_prefill_throughput(512, 256.0); // 2000 tok/s -> EMA moves from 1250 -> 1437.5
    assert!((slicer.config().estimated_prefill_tok_per_sec - 1437.5).abs() < 1e-6);

    // 2. Background prefill makes bounded progress under active foreground decode (no permanent starvation!).
    let active_decode = vec!["fg_decode".to_string()];
    let mut bg_slicer = PrefillTimeSlicer::new(PrefillSlicerConfig::default());
    assert_eq!(bg_slicer.config().background_decode_budget_steps, 16);
    bg_slicer.enqueue_prefill(PrefillJob::background("bg_job", 4096, 1));
    assert_eq!(bg_slicer.decode_steps_until_background_budget(), Some(16));
    assert!(!bg_slicer.background_budget_ready());

    for step_i in 0..16 {
        let step = bg_slicer.next_step(&active_decode).unwrap();
        assert!(matches!(step, ScheduledStep::Decode { .. }), "step {step_i} should decode before stride=16");
    }
    assert!(bg_slicer.background_budget_ready());
    assert_eq!(bg_slicer.consecutive_decode_steps(), 16);
    assert_eq!(bg_slicer.decode_steps_until_background_budget(), Some(0));

    // Step 16 grants bounded Background prefill chunk!
    let bg_step = bg_slicer.next_step(&active_decode).unwrap();
    assert!(matches!(
        bg_step,
        ScheduledStep::Prefill(PrefillChunkPlan {
            ref session_id,
            chunk_tokens: 2048,
            request_priority: RequestPriority::Background,
            is_final_chunk: false,
            ..
        }) if session_id == "bg_job"
    ));
    assert_eq!(bg_slicer.consecutive_decode_steps(), 0);

    // Full interleaved schedule completes Background job cleanly instead of starving forever!
    let full_bg = PrefillTimeSlicer::new(PrefillSlicerConfig::default())
        .plan_interleaved_schedule(&PrefillJob::background("bg_job", 4096, 1), &active_decode);
    let bg_prefill_chunks = full_bg.iter().filter(|s| matches!(s, ScheduledStep::Prefill(_))).count();
    assert_eq!(bg_prefill_chunks, 2);

    // 3. Waiting-time fairness aging in ConcurrencyGate promotes starved lower-priority decode requests!
    let gate = ConcurrencyGate::new(ConcurrencyGateConfig {
        fairness_aging_ms: 500,
        fairness_aging_boost_per_step: 1,
        ..test_moe_gate_cfg()
    });
    let cands = vec![
        DecodeCandidate {
            session_id: "high_spec".into(),
            speculative_draft_tokens: 8,
            priority: 10,
            waiting_ms: 10, // effective_priority = 10
            token_count: 4096,
        },
        DecodeCandidate {
            session_id: "low_starved".into(),
            speculative_draft_tokens: 1,
            priority: 5,
            waiting_ms: 3_000, // +6 boost -> effective_priority = 11 > 10!
            token_count: 4096,
        },
    ];
    assert_eq!(gate.effective_priority(&cands[0]), 10);
    assert_eq!(gate.effective_priority(&cands[1]), 11);
    let dec = gate.select_decode_batch(&cands, Some(0.48), |_, _| 0);
    assert_eq!(dec.selected_sessions, vec!["low_starved"]);
    assert_eq!(dec.deferred_sessions, vec!["high_spec"]);
}

#[test]
fn unknown_expert_residency_and_fast_cpu_overlap_scaling() {
    let total_experts = 100 * 64 * MIB;

    // 1. Omitted `BytePool::max_bytes` -> residency = None -> preserves base_frac_q16 AND keeps ConcurrencyGate active!
    let ledger_unknown = ElasticVmmLedger::new(test_vmm_cfg(98 * 64 * MIB, 64 * MIB, 64 * MIB)).unwrap();
    assert_eq!(ledger_unknown.expert_residency_ratio(None), None);
    assert_eq!(ledger_unknown.expert_residency_ratio(Some(0)), None);
    assert_eq!(
        ledger_unknown.recommended_offload_policy(7_282, None),
        OffloadPolicy { frac_q16: 7_282, promote_min_k: 0 },
        "unknown total_experts must preserve calibrated base_frac_q16 instead of clobbering to 65536"
    );
    assert_eq!(
        ledger_unknown.recommended_offload_policy(7_282, Some(0)),
        OffloadPolicy { frac_q16: 7_282, promote_min_k: 0 }
    );

    let moe_gate = ConcurrencyGate::new(test_moe_gate_cfg());
    assert!(!moe_gate.is_full_residency_unlocked(None));
    assert_eq!(
        moe_gate.compute_b_max_offload(None, 0.0),
        1,
        "MoE ConcurrencyGate MUST remain active when residency is None"
    );
    let cands = vec![
        DecodeCandidate {
            session_id: "a".into(),
            speculative_draft_tokens: 1,
            priority: 10,
            waiting_ms: 0,
            token_count: 1024,
        },
        DecodeCandidate {
            session_id: "b".into(),
            speculative_draft_tokens: 1,
            priority: 10,
            waiting_ms: 0,
            token_count: 1024,
        },
    ];
    let moe_dec = moe_gate.select_decode_batch(&cands, None, |_, _| 0);
    assert_eq!(moe_dec.selected_sessions.len(), 1);
    assert_eq!(moe_dec.deferred_sessions.len(), 1);

    // Dense model bypasses MoE gating via `is_dense()`, NOT `ratio == 1.0`!
    let dense_gate = ConcurrencyGate::new(ConcurrencyGateConfig { hard_max_batch: 4, ..Default::default() });
    assert!(dense_gate.is_dense());
    assert_eq!(dense_gate.compute_b_max_offload(None, 0.0), 4);
    assert_eq!(dense_gate.select_decode_batch(&cands, None, |_, _| 0).selected_sessions.len(), 2);

    // 2. Fast-CPU host (p_ov = 20 GB/s, c_ov = 160 GB/s, calibrated base_frac_q16 = 7282) at r = 0.70:
    //    MUST preserve calibrated split (7282) instead of forcing 45875!
    let fast_cpu_ledger =
        ElasticVmmLedger::new(test_vmm_cfg(70 * 64 * MIB, 64 * MIB, 64 * MIB).with_overlap_bandwidths(20.0, 160.0))
            .unwrap();
    assert_eq!(
        fast_cpu_ledger.recommended_offload_policy(7_282, Some(total_experts)),
        OffloadPolicy { frac_q16: 7_282, promote_min_k: 0 }
    );
    // Also works via explicit `recommended_offload_policy_with_overlap` override:
    assert_eq!(
        fast_cpu_ledger.recommended_offload_policy_with_overlap(7_282, Some(total_experts), Some(20.0), Some(160.0)),
        OffloadPolicy { frac_q16: 7_282, promote_min_k: 0 }
    );

    // 3. Balanced host (p_ov = 35, c_ov = 35 -> ov = 0.50, weight = 0.50) at r = 0.70 blends smoothly;
    //    PCIe-fast host (p_ov = 45, c_ov = 15 -> ov = 0.75, weight = 1.0) scales to r * 65536!
    let balanced =
        fast_cpu_ledger.recommended_offload_policy_with_overlap(32_768, Some(total_experts), Some(35.0), Some(35.0));
    assert!(balanced.frac_q16 > 32_768 && balanced.frac_q16 < (0.70 * 65_536.0) as u32);
    assert_eq!(balanced.promote_min_k, 1);

    let pcie_fast =
        fast_cpu_ledger.recommended_offload_policy_with_overlap(32_768, Some(total_experts), Some(45.0), Some(15.0));
    assert_eq!(pcie_fast.frac_q16, (0.70 * 65_536.0) as u32);
    assert_eq!(pcie_fast.promote_min_k, 1);
}

#[test]
fn bounded_tracked_sessions_and_nvme_budget_lru_eviction() {
    // 1. 5,000 monotonic anonymous turns with `dram_budget_bytes = 0` stay bounded under `max_tracked_sessions`!
    for supports_demote in [true, false] {
        let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
        let lc_cfg = LifecycleConfig {
            supports_device_state_demote: supports_demote,
            dram_budget_bytes: 0,
            max_tracked_sessions: 64,
            bytes_per_kv_token: 4096,
            page_tokens: 16,
            gdn_bytes_per_seq: 0,
            ..LifecycleConfig::default()
        };
        let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
        let mut total_limit_drops = 0usize;

        // Pin one Active session to verify `max_tracked_sessions` NEVER evicts `SessionState::Active`.
        let pinned_toks: Vec<u32> = (9_000_000..9_000_032).collect();
        pool.activate_session("pinned_active", &pinned_toks, 1).unwrap();

        for i in 0u32..5_000 {
            let sid = format!("anon_{i}");
            let toks: Vec<u32> = (i * 100..(i * 100 + 32)).collect();
            let act = pool.activate_session(&sid, &toks, 10 + i as u64 * 10).unwrap();
            total_limit_drops += act
                .actions
                .iter()
                .filter(|a| matches!(a, PoolAction::DropColdSession { reason: DropReason::SessionLimitExceeded, .. }))
                .count();
            let fin = pool.on_finish(&sid, FinishReason::Stop, 15 + i as u64 * 10).unwrap();
            total_limit_drops += fin
                .iter()
                .filter(|a| matches!(a, PoolAction::DropColdSession { reason: DropReason::SessionLimitExceeded, .. }))
                .count();
            assert!(
                pool.sessions().len() <= 64,
                "tracked sessions ({}) exceeded cap 64 (supports_demote={supports_demote})",
                pool.sessions().len()
            );
        }
        assert!(total_limit_drops >= 5_000 - 63);
        assert_eq!(pool.session("pinned_active").unwrap().state, SessionState::Active);
        assert!(pool.radix().node_count() <= 128, "radix node count {} must stay bounded", pool.radix().node_count());
    }

    // 2. `nvme_budget_bytes` caps total `NvmeSpilled` footprint via oldest-spilled LRU eviction!
    let vmm_cfg = test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        dram_budget_bytes: 64 * MIB,
        nvme_budget_bytes: 300 * MIB,
        max_tracked_sessions: 1024,
        spill_policy: SpillPolicy::Always,
        has_spill_arena: true,
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 64 * MIB,
        ..LifecycleConfig::default()
    };
    let mut nvme_pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    let mut nvme_evicted = Vec::new();
    for i in 0u32..5 {
        let sid = format!("nvme_{i}");
        // 16K tokens = 64 MiB KV + 64 MiB GDN = 128 MiB per spilled session (> 64 MiB DRAM -> spills!)
        let base = 100_000 + i * 50_000;
        let toks: Vec<u32> = (base..(base + 16_384)).collect();
        nvme_pool.activate_session(&sid, &toks, i as u64 * 100).unwrap();
        let fin = nvme_pool.on_finish(&sid, FinishReason::Stop, i as u64 * 100 + 50).unwrap();
        for a in fin {
            if let PoolAction::DropColdSession { session_id, reason: DropReason::NvmeBudgetExceeded, .. } = a {
                nvme_evicted.push(session_id);
            }
        }
        assert!(
            nvme_pool.live_nvme_usage() <= 300 * MIB,
            "live NVMe usage {} exceeded 300 MiB cap at iter {i}",
            nvme_pool.live_nvme_usage()
        );
    }
    // 5 * 128 MiB = 640 MiB against 300 MiB cap -> oldest 3 (`nvme_0`, `nvme_1`, `nvme_2`) evicted!
    assert_eq!(nvme_evicted, vec!["nvme_0", "nvme_1", "nvme_2"]);
    assert!(nvme_pool.session("nvme_0").is_none());
    assert!(nvme_pool.session("nvme_3").is_some());
    assert!(nvme_pool.session("nvme_4").is_some());
}

#[test]
fn physical_page_allocator_atomic_alloc_share_cow_release_grow_shrink_and_compaction() {
    let mut alloc = PhysicalPageAllocator::new(8);
    assert_eq!(alloc.total_pages(), 8);
    assert_eq!(alloc.free_pages(), 8);
    assert_eq!(alloc.allocated_pages(), 0);
    assert_eq!(alloc.highest_allocated_page(), None);

    // Lowest page ID allocated first deterministically.
    assert_eq!(alloc.alloc_page(), Some(0));
    assert_eq!(alloc.refcount(0), 1);
    let batch = alloc.alloc_pages(3).unwrap();
    assert_eq!(batch, vec![1, 2, 3]);
    assert_eq!(alloc.allocated_pages(), 4);
    assert_eq!(alloc.free_pages(), 4);
    assert_eq!(alloc.highest_allocated_page(), Some(3));

    // Atomic alloc_pages failure MUST leave zero partial leak!
    assert!(matches!(alloc.alloc_pages(5), Err(PoolError::OutOfCapacity { .. })));
    assert_eq!(alloc.allocated_pages(), 4);
    assert_eq!(alloc.free_pages(), 4);

    // Atomic share_pages: fails closed on free or out-of-range page without partial increment.
    assert!(matches!(alloc.share_pages(&[0, 1, 7]), Err(PoolError::InvalidConfig(_))));
    assert_eq!(alloc.refcount(0), 1);
    assert_eq!(alloc.refcount(1), 1);
    assert!(matches!(alloc.share_page(99), Err(PoolError::InvalidConfig(_))));
    alloc.share_pages(&[0, 1, 2]).unwrap();
    assert_eq!(alloc.refcount(0), 2);
    assert_eq!(alloc.refcount(1), 2);
    assert_eq!(alloc.refcount(2), 2);
    assert_eq!(alloc.refcount(3), 1);

    // cow_writable_page: refcount==1 returns in-place (false); refcount>1 forks unique page (true).
    assert_eq!(alloc.cow_writable_page(3).unwrap(), (3, false));
    assert_eq!(alloc.refcount(3), 1);
    let (cow_page, copied) = alloc.cow_writable_page(2).unwrap();
    assert!(copied);
    assert_eq!(cow_page, 4);
    assert_eq!(alloc.refcount(2), 1);
    assert_eq!(alloc.refcount(4), 1);

    // Fill remaining pages 5, 6, 7 -> OOM on CoW MUST NOT decrement old refcount!
    assert_eq!(alloc.alloc_pages(3).unwrap(), vec![5, 6, 7]);
    assert_eq!(alloc.free_pages(), 0);
    assert!(matches!(alloc.cow_writable_page(0), Err(PoolError::OutOfCapacity { .. })));
    assert_eq!(alloc.refcount(0), 2);

    // Release decrements refcounts and returns pages to free set ONLY when refcount reaches 0.
    alloc.release_page(0);
    assert_eq!(alloc.refcount(0), 1);
    assert_eq!(alloc.free_pages(), 0);
    alloc.release_pages(&[0, 1, 2, 3]);
    assert_eq!(alloc.refcount(0), 0);
    assert_eq!(alloc.refcount(1), 1); // was 2 -> now 1
    assert_eq!(alloc.refcount(2), 0);
    assert_eq!(alloc.refcount(3), 0);
    assert_eq!(alloc.free_pages(), 3); // pages 0, 2, 3 free; 1, 4, 5, 6, 7 allocated

    // Tail shrink fails closed while high pages 4..=7 are allocated.
    assert_eq!(alloc.highest_allocated_page(), Some(7));
    assert!(matches!(alloc.shrink_capacity(5), Err(PoolError::OutOfCapacity { .. })));
    assert_eq!(alloc.total_pages(), 8);

    // Compaction into target_pages=4 is impossible while 5 pages (1, 4, 5, 6, 7) are allocated.
    assert_eq!(alloc.plan_compaction_for_shrink(4), None);

    // Compaction into target_pages=5 succeeds: moves high pages (5, 6, 7) into low free (0, 2, 3)!
    let moves = alloc.plan_compaction_for_shrink(5).expect("compaction into 5 pages must succeed");
    assert_eq!(moves, vec![(5, 0), (6, 2), (7, 3)]);
    alloc.apply_compaction(&moves).unwrap();
    assert_eq!(alloc.highest_allocated_page(), Some(4));
    assert_eq!(alloc.refcount(0), 1);
    assert_eq!(alloc.refcount(2), 1);
    assert_eq!(alloc.refcount(3), 1);
    assert_eq!(alloc.refcount(5), 0);
    alloc.shrink_capacity(5).unwrap();
    assert_eq!(alloc.total_pages(), 5);
    assert_eq!(alloc.allocated_pages(), 5);
    assert_eq!(alloc.free_pages(), 0);

    // Grow capacity adds tail pages 5..10 into free list deterministically.
    alloc.grow_capacity(10);
    assert_eq!(alloc.total_pages(), 10);
    assert_eq!(alloc.free_pages(), 5);
    assert_eq!(alloc.alloc_page(), Some(5));
}

#[test]
fn slot_table_one_based_allocation_slot0_exclusion_release_reuse_and_compaction() {
    // Zero-capacity table never allocates slot 0.
    let mut empty = SlotTable::new(0);
    assert_eq!(empty.max_slots(), 0);
    assert!(!empty.has_free_slot());
    assert!(matches!(empty.allocate_slot("s0"), Err(PoolError::OutOfCapacity { .. })));

    let mut table = SlotTable::new(4);
    assert_eq!(table.max_slots(), 4);
    assert_eq!(table.active_count(), 0);
    assert!(table.has_free_slot());

    // Allocates 1..=4 deterministically (never 0).
    let s1 = table.allocate_slot("sess_a").unwrap();
    let s2 = table.allocate_slot("sess_b").unwrap();
    let s3 = table.allocate_slot("sess_c").unwrap();
    let s4 = table.allocate_slot("sess_d").unwrap();
    assert_eq!([s1, s2, s3, s4], [1, 2, 3, 4]);
    assert!(!table.has_free_slot());
    assert_eq!(table.active_count(), 4);
    assert_eq!(table.slot_of("sess_b"), Some(2));
    // Idempotent re-allocation returns existing slot without consuming another.
    assert_eq!(table.allocate_slot("sess_b").unwrap(), 2);
    // 5th distinct session fails closed.
    assert!(matches!(table.allocate_slot("sess_e"), Err(PoolError::OutOfCapacity { .. })));

    // Releasing slot 2 frees slot 2; next allocation reuses lowest free slot 2.
    assert_eq!(table.release_slot("sess_b"), Some(2));
    assert_eq!(table.slot_of("sess_b"), None);
    assert_eq!(table.release_slot("sess_b"), None);
    assert!(table.has_free_slot());
    assert_eq!(table.active_count(), 3);
    assert_eq!(table.allocate_slot("sess_e").unwrap(), 2);
    assert_eq!(table.slot_of("sess_e"), Some(2));

    // Release slots 1 and 2 -> slots 3 and 4 remain active; compaction into target_slots=2 moves 3->1, 4->2!
    assert_eq!(table.release_slot("sess_a"), Some(1));
    assert_eq!(table.release_slot("sess_e"), Some(2));
    assert_eq!(table.plan_compaction_for_shrink(1), None);
    let moves = table.plan_compaction_for_shrink(2).unwrap();
    assert_eq!(moves, vec![("sess_c".to_string(), 3, 1), ("sess_d".to_string(), 4, 2)]);
    table.apply_compaction(&moves).unwrap();
    assert_eq!(table.slot_of("sess_c"), Some(1));
    assert_eq!(table.slot_of("sess_d"), Some(2));
    assert_eq!(table.highest_active_slot(), Some(2));
}

#[test]
fn b4_concurrent_sessions_cow_shared_8k_prefix_demote_and_promote_roundtrip() {
    // B=4 concurrent Active sessions sharing an 8K prefix (512 pages @ 16 tok/page, 64 KiB/page = 32 MiB),
    // diverging on distinct 1K suffixes (64 pages = 4 MiB each), with PerSeq 16 MiB/slot (`max_resident_slots = 4`).
    let vmm_cfg = test_vmm_cfg(8 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 16 * MIB,
        max_resident_slots: 4,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    assert_eq!(pool.max_resident_slots(), 4);
    assert_eq!(pool.slot_table().active_count(), 0);
    assert_eq!(pool.page_allocator().allocated_pages(), 0);

    let shared_8k: Vec<u32> = (1..=8_192).collect();
    let make_seq = |tag: u32| -> Vec<u32> {
        let mut v = shared_8k.clone();
        v.extend((tag * 100_000)..(tag * 100_000 + 1_024));
        v
    };
    let toks_a = make_seq(1);
    let toks_b = make_seq(2);
    let toks_c = make_seq(3);
    let toks_d = make_seq(4);

    let r_a = pool.activate_session("A", &toks_a, 100).unwrap();
    let r_b = pool.activate_session("B", &toks_b, 200).unwrap();
    let r_c = pool.activate_session("C", &toks_c, 300).unwrap();
    let r_d = pool.activate_session("D", &toks_d, 400).unwrap();

    // Distinct 1-based physical slots 1..=4 (slot 0 never allocated).
    assert_eq!(pool.session_slot("A"), Some(1));
    assert_eq!(pool.session_slot("B"), Some(2));
    assert_eq!(pool.session_slot("C"), Some(3));
    assert_eq!(pool.session_slot("D"), Some(4));
    assert_eq!(r_a.binding.slot_id, Some(1));
    assert_eq!(r_d.binding.slot_id, Some(4));
    assert_eq!(pool.slot_table().active_count(), 4);
    assert!(!pool.slot_table().has_free_slot());

    // Accurate `(B + 1) * gdn_bytes_per_seq = 5 * 16 MiB = 80 MiB` VRAM accounting.
    assert_eq!(pool.live_vram_usage().1, 5 * 16 * MIB);

    // All 4 sessions share the EXACT same 512 physical pages `0..512` (refcount == 4),
    // and own disjoint 64-page suffixes (`512..576`, `576..640`, `640..704`, `704..768`) with refcount == 1!
    let pt_a = pool.session_page_table("A").unwrap().to_vec();
    let pt_b = pool.session_page_table("B").unwrap().to_vec();
    let pt_c = pool.session_page_table("C").unwrap().to_vec();
    let pt_d = pool.session_page_table("D").unwrap().to_vec();
    assert_eq!(pt_a.len(), 576);
    assert_eq!(pt_b.len(), 576);
    assert_eq!(pt_c.len(), 576);
    assert_eq!(pt_d.len(), 576);
    assert_eq!(&pt_a[..512], &(0u32..512).collect::<Vec<_>>()[..]);
    assert_eq!(&pt_b[..512], &pt_a[..512]);
    assert_eq!(&pt_c[..512], &pt_a[..512]);
    assert_eq!(&pt_d[..512], &pt_a[..512]);
    assert_eq!(&pt_a[512..], &(512u32..576).collect::<Vec<_>>()[..]);
    assert_eq!(&pt_b[512..], &(576u32..640).collect::<Vec<_>>()[..]);
    assert_eq!(&pt_c[512..], &(640u32..704).collect::<Vec<_>>()[..]);
    assert_eq!(&pt_d[512..], &(704u32..768).collect::<Vec<_>>()[..]);
    assert_eq!(pool.page_allocator().allocated_pages(), 512 + 4 * 64);
    for p in 0u32..512 {
        assert_eq!(pool.page_allocator().refcount(p), 4);
    }
    for p in 512u32..768 {
        assert_eq!(pool.page_allocator().refcount(p), 1);
    }
    assert_eq!(r_b.prefix_match.matched_tokens, 8_192);
    assert_eq!(r_c.prefix_match.matched_tokens, 8_192);
    assert_eq!(r_d.prefix_match.matched_tokens, 8_192);

    // ConcurrencyGate selects all B=4 ready sequences when capacity/residency permits.
    let gate = ConcurrencyGate::new(ConcurrencyGateConfig {
        num_experts_per_layer: 256,
        top_k: 8,
        hard_max_batch: 4,
        max_resident_seqs: Some(4),
        ..ConcurrencyGateConfig::default()
    });
    let cands: Vec<DecodeCandidate> = ["A", "B", "C", "D"]
        .iter()
        .enumerate()
        .map(|(i, sid)| DecodeCandidate {
            session_id: (*sid).to_string(),
            speculative_draft_tokens: 1,
            priority: 10 - i as u32,
            waiting_ms: 0,
            token_count: 9_216,
        })
        .collect();
    let batch = gate.select_decode_batch(&cands, Some(0.96), |a, b| pool.shared_prefix_tokens(a, b));
    assert_eq!(batch.selected_sessions, vec!["A", "B", "C", "D"]);
    assert!(batch.deferred_sessions.is_empty());

    // 5th concurrent Active session E MUST fail closed (all 4 slots Active) and roll back atomically!
    let toks_e = make_seq(5);
    assert!(matches!(pool.activate_session("E", &toks_e, 450), Err(PoolError::OutOfCapacity { .. })));
    assert!(pool.session("E").is_none());
    assert_eq!(pool.slot_table().active_count(), 4);
    assert_eq!(pool.page_allocator().allocated_pages(), 768);

    // Demote Session A while B/C/D remain Active:
    // - Exposes A's exact pre-release slot + page_table via `last_released_binding("A")`
    // - Frees ONLY A's 64 unique suffix pages (512..576 -> refcount 0)
    // - Keeps ALL 512 shared prefix pages pinned at refcount == 3!
    // - Shrinks `gdn_rec` (128 MiB -> 64 MiB = slots 0..=3), compacting D (slot 4 -> slot 1)!
    let demote_a = pool.on_finish("A", FinishReason::Stop, 500).unwrap();
    assert!(demote_a.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "A")));
    let released_a = pool.take_released_binding("A").expect("must expose pre-release binding for D2H serialize");
    assert_eq!(released_a.slot_id, Some(1));
    assert_eq!(released_a.page_table, pt_a);
    let slot_compact_pos = demote_a
        .iter()
        .position(|a| matches!(a, PoolAction::CompactRecurrentSlots(m) if m == &vec![("D".to_string(), 4, 1)]))
        .expect("CompactRecurrentSlots must be emitted inline in PoolAction");
    let shrink_gdn_pos = demote_a
        .iter()
        .position(|a| {
            matches!(
                a,
                PoolAction::VmmResize(VmmResizeAction::ShrinkState { state_name, .. }) if state_name == "gdn_rec"
            )
        })
        .expect("ShrinkState(gdn_rec) must be emitted");
    assert!(slot_compact_pos < shrink_gdn_pos, "CompactRecurrentSlots MUST strictly precede ShrinkState");
    assert_eq!(pool.session_slot("D"), Some(1));
    assert_eq!(pool.session_slot("B"), Some(2));
    assert_eq!(pool.session_slot("C"), Some(3));
    assert_eq!(pool.session_slot("A"), None);
    assert_eq!(pool.session_page_table("A"), Some(&[][..]));
    assert_eq!(pool.slot_table().active_count(), 3);
    assert!(pool.slot_table().has_free_slot());
    assert_eq!(pool.live_vram_usage().1, 4 * 16 * MIB); // (3 + 1) * 16 MiB
    assert_eq!(pool.page_allocator().allocated_pages(), 512 + 3 * 64);
    for p in 0u32..512 {
        assert_eq!(pool.page_allocator().refcount(p), 3, "shared prefix page {p} must stay pinned by B/C/D");
    }
    for p in 512u32..576 {
        assert_eq!(pool.page_allocator().refcount(p), 0, "A unique suffix page {p} must be freed");
    }
    for p in 576u32..768 {
        assert_eq!(pool.page_allocator().refcount(p), 1, "B/C/D suffix page {p} must remain intact");
    }

    // Promote Session A back cleanly via `on_kv_warm`:
    // - Reclaims free slot `4` (D compacted into 1 when gdn_rec shrank to 64 MiB)
    // - Allocates 576 exclusive writable pages (disjoint from B/C/D's shared `0..512`) so H2D
    //   promotion NEVER overwrites live sibling KV pages!
    let warm_a = pool.on_kv_warm("A", 600).unwrap();
    assert!(warm_a.iter().any(|a| matches!(a, PoolAction::PromoteFromDram { session_id, .. } if session_id == "A")));
    assert_eq!(pool.session_slot("A"), Some(4));
    let restored_pt_a = pool.session_page_table("A").unwrap().to_vec();
    assert_eq!(restored_pt_a.len(), 576);
    for p in 0u32..512 {
        assert_eq!(
            pool.page_allocator().refcount(p),
            3,
            "B/C/D shared prefix page {p} must not be aliased by cold H2D"
        );
        assert!(!restored_pt_a.contains(&p), "promoted A page table must not alias live sibling page {p}");
    }
    for &p in &restored_pt_a {
        assert_eq!(pool.page_allocator().refcount(p), 1, "cold-promoted page {p} must be uniquely writable");
    }

    // Activate A (already Warming in slot 4) and grow across VMM chunk boundary during decode!
    let react_a = pool.activate_session("A", &toks_a, 700).unwrap();
    assert_eq!(react_a.binding.slot_id, Some(4));
    assert_eq!(react_a.binding.page_table, restored_pt_a);
    // Crossing 2048 total mapped pages (128 MiB -> 192 MiB): grow A from 9_216 -> 16_384 tokens (+448 pages).
    let grow_acts = pool.ensure_session_kv_capacity("A", 16_384, 800).unwrap();
    assert_eq!(pool.session_page_table("A").unwrap().len(), 1024);
    assert!(
        pool.page_allocator().total_pages() >= 1024 + 512 + 3 * 64,
        "page allocator must cover A + B/C/D after growth: grow_acts={grow_acts:?}"
    );
}

#[test]
fn declarative_vmm_bounds_paged_tokens_and_per_seq_protocol_projection() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-declarative-bounds",
      "vars": {
        "t": { "role": "total_tokens", "max": 2048 },
        "b": { "role": "num_seqs", "max": 8 }
      },
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "elastic": { "tier": "vram_vmm", "chunk_mib": 16, "min_mib": 16 }
      },
      "states": {
        "kv_cache": {
          "arena": "elastic",
          "kind": "paged_tokens",
          "bytes_per_token": 4096,
          "page_tokens": 16,
          "min_pages": 64,
          "initial_pages": 256,
          "max_pages": 4096
        },
        "gdn_rec": {
          "arena": "elastic",
          "kind": "per_seq",
          "bytes_per_seq": 16777216,
          "initial_seqs": 2,
          "max_seqs": 8
        },
        "expert_cache": {
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 268435456,
          "max_bytes": 2147483648,
          "shrink_tail_first": true
        },
        "vision_ws": {
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 0,
          "max_bytes": 67108864,
          "shrink_tail_first": true
        }
      },
      "buffers": {
        "gdn_cap": { "arena": "vram", "kind": "input", "dtype": "u64", "shape": [1], "fill": "state_capacity", "domain": { "capacity_of": "gdn_rec" } },
        "tok_in":  { "arena": "vram", "kind": "input", "dtype": "u32", "shape": ["t"], "fill": "input_tokens" },
        "tok_out": { "arena": "vram", "kind": "output", "dtype": "u32", "shape": ["b"], "fill": "output_tokens" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "step_op": {
          "params": ["in buffer<u32>@vram", "out buffer<u32>@vram", "in buffer<u64>@vram", "inout state@elastic", "inout state@elastic", "inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "vis_op": {
          "params": ["inout state@elastic"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 8, "tokens_per_seq": 1 },
          "calls": [{ "op": "step_op", "args": [{ "buf": "tok_in" }, { "buf": "tok_out" }, { "buf": "gdn_cap" }, { "state": "kv_cache" }, { "state": "gdn_rec" }, { "state": "expert_cache" }] }]
        },
        "encode_vision": {
          "role": "encode_vision",
          "transient_vmm_states": ["vision_ws"],
          "calls": [{ "op": "vis_op", "args": [{ "state": "vision_ws" }] }]
        }
      }
    }"#;
    let verified = Verified::from_json_str(json, None).unwrap();
    let proto = Protocol::check(&verified).unwrap();

    let vmm_cfg = VmmLedgerConfig::from_protocol(&proto, 2 * GIB, DEFAULT_VMM_GRANULARITY_BYTES);
    // Declarative PagedTokens bounds: 64 * 64 KiB = 4 MiB min, 256 * 64 KiB = 16 MiB init, 4096 * 64 KiB = 256 MiB max.
    assert_eq!(vmm_cfg.kv_min_bytes, 4 * MIB);
    assert_eq!(vmm_cfg.kv_initial_bytes, Some(16 * MIB));
    assert_eq!(vmm_cfg.kv_max_bytes, Some(256 * MIB));
    // Declarative PerSeq bounds (with state_capacity): 0 min, (2 + 1) * 16 MiB = 48 MiB init, (8 + 1) * 16 MiB = 144 MiB max.
    assert_eq!(vmm_cfg.gdn_min_bytes, 0);
    assert_eq!(vmm_cfg.gdn_initial_bytes, Some(48 * MIB));
    assert_eq!(vmm_cfg.gdn_max_bytes, Some(144 * MIB));
    // Declarative BytePool bounds + transient secondary state = 0 fixed bytes.
    assert_eq!(vmm_cfg.expert_cache_min_bytes, 256 * MIB);
    assert_eq!(vmm_cfg.expert_cache_max_bytes, Some(2 * GIB));
    assert_eq!(vmm_cfg.secondary_vmm_state_names, vec!["vision_ws".to_string()]);
    assert_eq!(vmm_cfg.secondary_vmm_fixed_bytes, 0);

    let lc_cfg = LifecycleConfig::from_protocol(&proto);
    assert_eq!(lc_cfg.max_resident_slots, 8);
    assert_eq!(lc_cfg.bytes_per_kv_token, 4096);
    assert_eq!(lc_cfg.page_tokens, 16);
    assert_eq!(lc_cfg.gdn_bytes_per_seq, 16 * MIB);

    let pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    let vmm = pool.vmm();
    // Startup invariant: kv + gdn + secondary + expert <= total_aligned!
    assert_eq!(vmm.kv_mapped_bytes(), 16 * MIB);
    assert_eq!(vmm.gdn_mapped_bytes(), 48 * MIB);
    assert!(
        vmm.kv_mapped_bytes() + vmm.gdn_mapped_bytes() + vmm.secondary_vmm_fixed_bytes() + vmm.expert_mapped_bytes()
            <= vmm.total_aligned_bytes()
    );
    // PhysicalPageAllocator initialized directly from `kv_mapped_bytes / page_bytes` = 16 MiB / 64 KiB = 256 pages!
    assert_eq!(pool.page_allocator().total_pages(), 256);
    assert_eq!(pool.page_allocator().free_pages(), 256);
    assert_eq!(pool.slot_table().max_slots(), 8);

    // Fail-closed ceiling checks on declarative max_pages (256 MiB) and max_seqs (144 MiB).
    let mut ledger = vmm.clone();
    assert!(matches!(ledger.reconcile(256 * MIB + 64 * 1024, 0), Err(PoolError::OutOfCapacity { .. })));
    assert!(matches!(ledger.reconcile(0, 144 * MIB + MIB), Err(PoolError::OutOfCapacity { .. })));
    ledger.reconcile(256 * MIB, 144 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 256 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 144 * MIB);
}

fn small_paged_pool() -> SessionPoolManager {
    let cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 4,
        max_resident_slots: 3,
        dram_budget_bytes: 4 * 4096,
        ..LifecycleConfig::default()
    };
    SessionPoolManager::new(test_vmm_cfg(64 * MIB, 2 * MIB, 0), cfg).unwrap()
}

#[test]
fn immediate_demotion_releases_only_committed_pages_for_warm() {
    let mut pool = small_paged_pool();
    let act = pool.activate_session_for_prefill("A", &[1, 2], 7, 10).unwrap();
    assert_eq!(act.binding.page_table.len(), 3);
    pool.commit_session_tokens("A", &[1, 2, 3], 20).unwrap();
    pool.on_finish("A", FinishReason::Stop, 30).unwrap();
    let released = pool.take_released_binding("A").unwrap();
    assert_eq!(released.page_table, act.binding.page_table[..1]);
    assert_eq!(pool.live_dram_usage(), 4 * 4096);
    assert_eq!(pool.page_allocator().allocated_pages(), 0);
    pool.on_kv_warm("A", 40).unwrap();
    assert_eq!(pool.session_page_table("A").unwrap().len(), released.page_table.len());
}

#[test]
fn mid_page_cow_uses_longest_donor_even_over_previous_session() {
    for target in ["C", "A"] {
        let mut pool = small_paged_pool();
        pool.activate_session("A", &[1, 4, 5, 6], 10).unwrap();
        pool.activate_session("B", &[1, 2, 3, 7], 20).unwrap();
        let src = pool.session_page_table("B").unwrap()[0];
        let act = pool.activate_session_for_prefill_with_reusable(target, &[1, 2, 3, 8], 0, Some(3), 30).unwrap();
        assert_eq!(act.prefix_match.matched_tokens, 3);
        assert_eq!(act.cow_copies, vec![(src, act.binding.page_table[0])]);
    }
}

#[test]
fn paged_prefill_checks_the_actual_donor_and_recomputes_if_none_remains() {
    let mut pool = small_paged_pool();
    pool.activate_session("A", &[1, 2, 3, 6], 10).unwrap();
    pool.activate_session("B", &[1, 2, 3, 7], 20).unwrap();
    let keys = [1, 2, 3, 8].map(PrefixKey::text);
    let src = pool.session_page_table("B").unwrap()[0];
    let reuse = PrefillReuse {
        max_reusable_prefix: Some(3),
        live_kv_covers: Some(&|sid, len| sid == "B" && len == 3),
        ..PrefillReuse::default()
    };
    let act = pool.activate_session_keys_for_prefill_checked("C", &keys, 0, reuse, 30).unwrap();
    assert_eq!(act.cow_copies, vec![(src, act.binding.page_table[0])]);

    let none_live = PrefillReuse { live_kv_covers: Some(&|_, _| false), ..reuse };
    let retry = pool.activate_session_keys_for_prefill_checked("C", &keys, 0, none_live, 40).unwrap();
    assert_eq!(retry.prefix_match.matched_tokens, 0);
    assert_eq!(retry.pending_prefill_tokens, keys.len());
    assert!(retry.cow_copies.is_empty());
    assert_eq!(pool.page_allocator().allocated_pages(), 3);
}

#[test]
fn idle_handoff_skips_a_more_recent_donor_with_an_uncomputed_tail() {
    let cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 4,
        gdn_bytes_per_seq: MIB,
        max_resident_slots: 2,
        stop_idle_grace_ms: 1000,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(test_vmm_cfg(64 * MIB, 2 * MIB, 0), cfg).unwrap();
    pool.activate_session("A", &[1, 2, 3, 6], 10).unwrap();
    let donor = pool.activate_session("B", &[1, 2, 3, 7], 20).unwrap();
    pool.on_finish("B", FinishReason::Stop, 30).unwrap();
    pool.on_finish("A", FinishReason::Stop, 40).unwrap();
    let reuse = PrefillReuse {
        max_reusable_prefix: Some(3),
        live_kv_covers: Some(&|sid, len| sid == "B" && len == 3),
        ..PrefillReuse::default()
    };
    let keys = [1, 2, 3, 8].map(PrefixKey::text);
    let act = pool.activate_session_keys_for_prefill_checked("C", &keys, 0, reuse, 50).unwrap();
    assert_eq!(act.prefix_match.matched_tokens, 3);
    assert_eq!(act.binding, donor.binding);
    assert!(act.cow_copies.is_empty());
    assert!(pool.session("A").is_some());
    assert!(pool.session("B").is_none());
}

#[test]
fn paged_prefill_intersects_media_keys_with_donor_validity() {
    let mut pool = small_paged_pool();
    let prompt = |hash, last| [PrefixKey::text(1), PrefixKey::media_patch(hash, 0), PrefixKey::text(last)];
    pool.activate_session_keys("A", &prompt(100, 2), 10).unwrap();
    pool.activate_session_keys("B", &prompt(200, 3), 20).unwrap();
    let reuse = PrefillReuse {
        max_reusable_prefix: Some(2),
        live_kv_covers: Some(&|sid, _| sid == "A"),
        ..PrefillReuse::default()
    };
    let act = pool.activate_session_keys_for_prefill_checked("C", &prompt(200, 4), 0, reuse, 30).unwrap();
    assert_eq!(act.prefix_match.matched_tokens, 0);
    assert!(act.cow_copies.is_empty());
}

#[test]
fn mid_page_cow_fork_and_fragmented_vmm_shrink_compaction() {
    // 1. Mid-page divergence (24 shared tokens @ page_tokens=16):
    //    Page 0 (full) is shared (refcount=2); page 1 vs page 2 are distinct writable boundary pages!
    let vmm_cfg = test_vmm_cfg(2 * GIB, 2 * MIB, 512 * MIB);
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 16 * MIB,
        max_resident_slots: 4,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    let mut seq_a: Vec<u32> = (1..=24).collect();
    seq_a.extend(100..108); // 32 tokens = 2 pages
    let mut seq_b: Vec<u32> = (1..=24).collect();
    seq_b.extend(200..208); // 32 tokens = 2 pages, diverges at token 24 (mid-page 1!)

    pool.activate_session("A", &seq_a, 100).unwrap();
    pool.activate_session("B", &seq_b, 200).unwrap();
    let pt_a = pool.session_page_table("A").unwrap().to_vec();
    let pt_b = pool.session_page_table("B").unwrap().to_vec();
    assert_eq!(pt_a, vec![0, 1]);
    assert_eq!(pt_b, vec![0, 2], "diverging partial page MUST NOT alias session A's page 1");
    assert_eq!(pool.page_allocator().refcount(0), 2);
    assert_eq!(pool.page_allocator().refcount(1), 1);
    assert_eq!(pool.page_allocator().refcount(2), 1);
    // Live VRAM usage accounts for all 3 physical pages even though Radix telescoping reports 2!
    assert_eq!(pool.live_vram_usage().0, 3 * 64 * 1024);

    // 2. Fragmented tail shrink automatically compacts high live KV pages & high live GDN slots!
    let frag_vmm = test_vmm_cfg(6 * GIB, 64 * MIB, 4 * GIB);
    let frag_lc = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 64 * MIB,
        max_resident_slots: 4,
        ..LifecycleConfig::default()
    };
    let mut fpool = SessionPoolManager::new(frag_vmm, frag_lc).unwrap();
    let toks_low: Vec<u32> = (1..=16_384).collect(); // 64 MiB KV = 1024 pages (0..1024), slot 1
    let toks_high: Vec<u32> = (50_000..66_384).collect(); // 64 MiB KV = 1024 pages (1024..2048), slot 2
    fpool.activate_session("low", &toks_low, 100).unwrap();
    fpool.activate_session("high", &toks_high, 200).unwrap();
    assert_eq!(fpool.session_slot("low"), Some(1));
    assert_eq!(fpool.session_slot("high"), Some(2));
    assert_eq!(fpool.session_page_table("high").unwrap(), &(1024u32..2048).collect::<Vec<_>>()[..]);

    // Demoting `low` shrinks kv_cache (128 MiB -> 64 MiB) and gdn_rec (192 MiB -> 128 MiB):
    // `high` compacts seamlessly from pages 1024..2048 -> 0..1024 and slot 2 -> slot 1,
    // emitted strictly BEFORE `VmmResize(ShrinkState)`!
    let fin_low = fpool.on_finish("low", FinishReason::Stop, 300).unwrap();
    let kv_compact_pos = fin_low
        .iter()
        .position(|a| matches!(a, PoolAction::CompactKvPages(_)))
        .expect("CompactKvPages must be emitted inline");
    let slot_compact_pos = fin_low
        .iter()
        .position(|a| matches!(a, PoolAction::CompactRecurrentSlots(_)))
        .expect("CompactRecurrentSlots must be emitted inline");
    let first_shrink_pos = fin_low
        .iter()
        .position(|a| matches!(a, PoolAction::VmmResize(VmmResizeAction::ShrinkState { .. })))
        .expect("ShrinkState must be emitted");
    assert!(kv_compact_pos < first_shrink_pos, "CompactKvPages must precede ShrinkState");
    assert!(slot_compact_pos < first_shrink_pos, "CompactRecurrentSlots must precede ShrinkState");
    let kv_moves: Vec<(u32, u32)> = fin_low
        .iter()
        .filter_map(|a| match a {
            PoolAction::CompactKvPages(m) => Some(m.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(kv_moves.len(), 1024);
    assert_eq!(kv_moves[0], (1024, 0));
    assert_eq!(kv_moves[1023], (2047, 1023));
    let slot_moves: Vec<(String, u32, u32)> = fin_low
        .iter()
        .filter_map(|a| match a {
            PoolAction::CompactRecurrentSlots(m) => Some(m.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(slot_moves, vec![("high".to_string(), 2, 1)]);
    assert_eq!(fpool.session_slot("high"), Some(1));
    assert_eq!(fpool.session_page_table("high").unwrap(), &(0u32..1024).collect::<Vec<_>>()[..]);
    assert_eq!(fpool.page_allocator().total_pages(), 1024);
    assert_eq!(fpool.page_allocator().allocated_pages(), 1024);
}

#[test]
fn static_kv_page_capacity_and_slot_reclamation_preemption() {
    // 1. Slot preemption: max_resident_slots=2 with plenty of VRAM; 3rd session preempts oldest ToolCallsPinned slot!
    let vmm_cfg = test_vmm_cfg(8 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 16 * MIB,
        max_resident_slots: 2,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    let a: Vec<u32> = (1..=32).collect();
    let b: Vec<u32> = (100..132).collect();
    let c: Vec<u32> = (200..232).collect();
    pool.activate_session("s1", &a, 100).unwrap();
    pool.on_finish("s1", FinishReason::ToolCalls, 150).unwrap();
    pool.activate_session("s2", &b, 200).unwrap();
    assert_eq!(pool.session_slot("s1"), Some(1));
    assert_eq!(pool.session_slot("s2"), Some(2));
    // s3 needs a slot -> preempts ToolCallsPinned s1 and claims slot 1!
    let act_s3 = pool.activate_session("s3", &c, 300).unwrap();
    assert!(act_s3
        .actions
        .iter()
        .any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "s1")));
    assert_eq!(pool.session_slot("s1"), None);
    assert_eq!(pool.session_slot("s2"), Some(2));
    assert_eq!(pool.session_slot("s3"), Some(1));

    // 2. vram_static KV enforces `static_kv_pages` strictly without elastic VMM kv_state_name!
    let static_vmm = VmmLedgerConfig {
        total_vmm_bytes: GIB,
        chunk_bytes: 64 * MIB,
        kv_state_name: None,
        gdn_state_name: None,
        expert_cache_state_name: None,
        ..VmmLedgerConfig::default()
    };
    let static_lc = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 0,
        max_resident_slots: 4,
        static_kv_pages: 4,
        ..LifecycleConfig::default()
    };
    let mut spool = SessionPoolManager::new(static_vmm, static_lc).unwrap();
    assert_eq!(spool.page_allocator().total_pages(), 4);
    let t32: Vec<u32> = (1..=32).collect(); // 2 pages
    let t48: Vec<u32> = (1000..1048).collect(); // 3 pages
    spool.activate_session("st1", &t32, 100).unwrap();
    assert_eq!(spool.page_allocator().free_pages(), 2);
    // 3 pages needed > 2 free -> fails closed and rolls back atomically!
    assert!(matches!(spool.activate_session("st2", &t48, 200), Err(PoolError::OutOfCapacity { .. })));
    assert!(spool.session("st2").is_none());
    assert_eq!(spool.page_allocator().free_pages(), 2);
}

#[test]
fn anonymous_cross_session_adopts_dram_cold_and_nvme_spilled_donors() {
    let vmm_cfg = test_vmm_cfg(8 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 16 * MIB,
        max_resident_slots: 4,
        dram_budget_bytes: 64 * MIB,
        spill_policy: SpillPolicy::Always,
        supports_device_state_demote: true,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Turn 1 (`sess_1`): 64 tokens committed -> FinishReason::Stop demotes to DramCold.
    let t1: Vec<u32> = (1..=64).collect();
    pool.activate_session("sess_1", &t1, 100).unwrap();
    let fin1 = pool.on_finish("sess_1", FinishReason::Stop, 200).unwrap();
    assert!(fin1.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "sess_1")));
    assert!(matches!(pool.session("sess_1").unwrap().state, SessionState::DramCold { .. }));

    // Turn 2 (`sess_2`, anonymous new session_id) with partial 32-token match (simulating
    // `<think>`-stripped prefill): MUST emit `PromoteFromDram` with `gdn_bytes > 0` while
    // keeping `sess_1` intact in `DramCold`!
    let mut t2: Vec<u32> = (1..=32).collect();
    t2.extend(1000..1016);
    let t2_keys: Vec<PrefixKey> = t2.iter().copied().map(PrefixKey::text).collect();
    let act2 = pool.activate_session_keys_for_prefill_with_reusable("sess_2", &t2_keys, 0, Some(32), 300).unwrap();
    assert_eq!(act2.prefix_match.matched_tokens, 32);
    assert!(
        act2.actions.iter().any(|a| matches!(
            a,
            PoolAction::PromoteFromDram { session_id, kv_bytes, gdn_bytes }
                if session_id == "sess_2" && *kv_bytes > 0 && *gdn_bytes > 0
        )),
        "anonymous sess_2 must promote from DramCold donor with non-zero KV and GDN bytes: {:?}",
        act2.actions
    );
    assert!(
        matches!(pool.session("sess_1").unwrap().state, SessionState::DramCold { .. }),
        "donor sess_1 must remain intact in DramCold"
    );

    // Turn 3 (`sess_live_child`) shares `[1..=32]` with LIVE VRAM `sess_2`: live VRAM donor
    // takes precedence so NO `PromoteFromNvme` and NO cold donor `PromoteFromDram` with GDN!
    let mut t_live: Vec<u32> = (1..=32).collect();
    t_live.extend(2000..2016);
    let t_live_keys: Vec<PrefixKey> = t_live.iter().copied().map(PrefixKey::text).collect();
    let act_live = pool
        .activate_session_keys_for_prefill_with_reusable("sess_live_child", &t_live_keys, 0, Some(32), 350)
        .unwrap();
    assert!(
        !act_live.actions.iter().any(|a| matches!(a, PoolAction::PromoteFromNvme { .. })),
        "live VRAM donor must suppress NVMe restore: {:?}",
        act_live.actions
    );
    assert!(
        !act_live.actions.iter().any(|a| matches!(a, PoolAction::PromoteFromDram { gdn_bytes, .. } if *gdn_bytes > 0)),
        "live VRAM donor must suppress cold DRAM donor adoption: {:?}",
        act_live.actions
    );

    // Clean out live sessions and force `sess_nvme` to spill to NVMe (`dram_budget_bytes = 0`).
    let vmm_nvme = test_vmm_cfg(8 * GIB, 64 * MIB, 4 * GIB);
    let lc_nvme = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 16 * MIB,
        max_resident_slots: 4,
        dram_budget_bytes: 1024,
        spill_policy: SpillPolicy::Always,
        supports_device_state_demote: true,
        ..LifecycleConfig::default()
    };
    let mut npool = SessionPoolManager::new(vmm_nvme, lc_nvme).unwrap();
    let n1: Vec<u32> = (10..=73).collect();
    npool.activate_session("nvme_donor", &n1, 100).unwrap();
    let nfin = npool.on_finish("nvme_donor", FinishReason::Stop, 200).unwrap();
    let donor_path = nfin
        .iter()
        .find_map(|a| match a {
            PoolAction::SpillToNvme { session_id, path, .. } if session_id == "nvme_donor" => Some(path.clone()),
            _ => None,
        })
        .expect("nvme_donor must spill to NVMe");
    assert!(matches!(npool.session("nvme_donor").unwrap().state, SessionState::NvmeSpilled { .. }));

    // Anonymous `nvme_child` with partial checkpoint prefix `[10..=41]` (32 tokens) MUST
    // emit `PromoteFromNvme` referencing `donor_path` followed by `PromoteFromDram`, while
    // leaving `nvme_donor` intact in `NvmeSpilled`!
    let mut n2: Vec<u32> = (10..=41).collect();
    n2.extend(9000..9010);
    let n2_keys: Vec<PrefixKey> = n2.iter().copied().map(PrefixKey::text).collect();
    let act_n2 =
        npool.activate_session_keys_for_prefill_with_reusable("nvme_child", &n2_keys, 0, Some(32), 300).unwrap();
    assert_eq!(act_n2.prefix_match.matched_tokens, 32);
    assert!(
        act_n2.actions.iter().any(|a| matches!(
            a,
            PoolAction::PromoteFromNvme { session_id, path, total_bytes }
                if session_id == "nvme_child" && path == &donor_path && *total_bytes > 0
        )),
        "anonymous nvme_child must restore from nvme_donor spill path: {:?}",
        act_n2.actions
    );
    assert!(
        act_n2.actions.iter().any(|a| matches!(
            a,
            PoolAction::PromoteFromDram { session_id, kv_bytes, gdn_bytes }
                if session_id == "nvme_child" && *kv_bytes > 0 && *gdn_bytes > 0
        )),
        "anonymous nvme_child must promote restored snapshot to VRAM: {:?}",
        act_n2.actions
    );
    assert!(
        matches!(npool.session("nvme_donor").unwrap().state, SessionState::NvmeSpilled { .. }),
        "nvme_donor must stay in NvmeSpilled after anonymous read"
    );
}

#[test]
fn preferred_cold_donor_overrides_live_vram_session_without_checkpoint() {
    let vmm_cfg = test_vmm_cfg(8 * GIB, 64 * MIB, 4 * GIB);
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 16 * MIB,
        max_resident_slots: 4,
        dram_budget_bytes: 1024,
        spill_policy: SpillPolicy::Always,
        supports_device_state_demote: true,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Session B has 64 tokens [1..=64] and spills to NVMe (carrying a `<think>` checkpoint at 32).
    let shared_64: Vec<u32> = (1..=64).collect();
    pool.activate_session("sess_b", &shared_64, 100).unwrap();
    let fin_b = pool.on_finish("sess_b", FinishReason::Stop, 150).unwrap();
    let b_path = fin_b
        .iter()
        .find_map(|a| match a {
            PoolAction::SpillToNvme { session_id, path, .. } if session_id == "sess_b" => Some(path.clone()),
            _ => None,
        })
        .expect("sess_b spills to NVMe");

    // Session A is LIVE in VRAM (`ToolCallsPinned`) with the same 64 tokens [1..=64],
    // representing a hybrid session with NO checkpoint at token 32!
    pool.activate_session("sess_a", &shared_64, 200).unwrap();
    pool.on_finish("sess_a", FinishReason::ToolCalls, 250).unwrap();

    // Session C arrives with `[1..=32, 900..908]` and backend identifies `preferred_cold_donor = Some("sess_b")`.
    // Pool MUST emit `PromoteFromNvme(sess_b)` + `PromoteFromDram(gdn_bytes > 0)` even though
    // live VRAM `sess_a` shares `[1..=32]` on the Radix tree!
    let mut prompt_c: Vec<u32> = (1..=32).collect();
    prompt_c.extend(900..908);
    let keys_c: Vec<PrefixKey> = prompt_c.iter().copied().map(PrefixKey::text).collect();
    let act_c = pool
        .activate_session_keys_for_prefill_with_reusable_and_donor("sess_c", &keys_c, 0, Some(32), Some("sess_b"), 300)
        .unwrap();
    assert_eq!(act_c.prefix_match.matched_tokens, 32);
    assert!(
        act_c.actions.iter().any(|a| matches!(
            a,
            PoolAction::PromoteFromNvme { session_id, path, .. } if session_id == "sess_c" && path == &b_path
        )),
        "preferred cold donor sess_b must emit PromoteFromNvme despite live VRAM sess_a: {:?}",
        act_c.actions
    );
    assert!(
        act_c.actions.iter().any(|a| matches!(
            a,
            PoolAction::PromoteFromDram { session_id, gdn_bytes, .. } if session_id == "sess_c" && *gdn_bytes > 0
        )),
        "preferred cold donor sess_b must emit PromoteFromDram with GDN bytes: {:?}",
        act_c.actions
    );
}

#[test]
fn dram_backing_kv_overflow_allocates_compacts_and_rolls_back_atomically_on_oob() {
    // Hybrid KV: 2 MiB chunk, 2 MiB VRAM initial (= 32 pages @ 64 KiB/page, 16 tok/page = 512 tok),
    // 4 MiB VRAM max (= 64 pages = 1024 tok), PLUS 4 MiB DRAM backing (= 64 overflow pages = 1024 tok)
    // -> total capacity 128 pages = 2048 tokens!
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 12 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(12 * MIB),
        kv_min_bytes: 2 * MIB,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(4 * MIB),
        kv_has_dram_backing: true,
        kv_backing_bytes: 4 * MIB,
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096, // 16 * 4096 = 64 KiB / page
        page_tokens: 16,
        max_resident_slots: 2,
        supports_device_state_demote: true,
        dram_budget_bytes: 64 * MIB,
        has_spill_arena: false,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 2 * MIB);
    assert_eq!(pool.page_allocator().total_pages(), 32 + 64);

    // 1. 1536-token request (= 96 pages > 64 VRAM max, <= 128 VRAM+DRAM total) MUST succeed!
    let long_prompt: Vec<u32> = (1..=1536).collect();
    let act = pool.activate_session_for_prefill("long_512k", &long_prompt, 0, 100).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB, "KV VRAM must grow to full ceiling before overflow");
    assert_eq!(pool.vmm().expert_mapped_bytes(), 8 * MIB);
    assert_eq!(act.binding.page_table.len(), 96);
    assert_eq!(act.binding.page_table[0], 0, "VRAM pages allocated first");
    assert_eq!(act.binding.page_table[63], 63);
    assert_eq!(act.binding.page_table[64], 64, "overflow pages start at live_vram_pages=64");
    assert_eq!(act.binding.page_table[95], 95);

    // While live overflow pages exist, reserving VRAM that would shrink KV below 4 MiB fails closed
    // (preserving `(pid - live_vram_pages)` invariant).
    let shrink_err = pool.set_reserved_vram_bytes(6 * MIB, 110);
    assert!(matches!(shrink_err, Err(PoolError::OutOfCapacity { .. })));
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);

    // Finish and demote `long_512k` -> frees all 96 pages and returns KV VRAM back to 2 MiB (experts 10 MiB).
    pool.commit_session_tokens("long_512k", &long_prompt, 120).unwrap();
    let _ = pool.on_finish("long_512k", FinishReason::Stop, 130).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 2 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), 10 * MIB);
    assert_eq!(pool.page_allocator().allocated_pages(), 0);

    // 2. Oversized request (2560 tokens = 160 pages > 128 total VRAM+DRAM) MUST return OutOfCapacity
    //    AND roll back 100% atomically (NO zombie Active session, NO VMM desync)!
    let huge_prompt: Vec<u32> = (10_000..12_560).collect();
    let oom = pool.activate_session_for_prefill("too_big", &huge_prompt, 0, 200);
    assert!(matches!(oom, Err(PoolError::OutOfCapacity { .. })));
    assert!(pool.session("too_big").is_none(), "failed activation must NOT leak zombie Active session");
    assert_eq!(pool.vmm().kv_mapped_bytes(), 2 * MIB, "VMM must roll back cleanly after 409");
    assert_eq!(pool.vmm().expert_mapped_bytes(), 10 * MIB, "expert_cache must not stay desynced after 409");
    assert_eq!(pool.page_allocator().allocated_pages(), 0);

    // Very next normal request after 409 MUST succeed cleanly!
    let small_prompt: Vec<u32> = (20_000..20_128).collect();
    let ok_after = pool.activate_session_for_prefill("after_409", &small_prompt, 0, 210).unwrap();
    assert_eq!(ok_after.binding.page_table.len(), 8);
    assert_eq!(pool.vmm().kv_mapped_bytes(), 2 * MIB);
    pool.commit_session_tokens("after_409", &small_prompt, 215).unwrap();
    let _ = pool.on_finish("after_409", FinishReason::Stop, 220).unwrap();

    // 3. VRAM tail-shrink compaction with `backing_pages > 0`:
    //    Grow KV VRAM to 4 MiB (64 pages) with Session A holding pages 0..40 and Session B holding 40..50,
    //    then finish Session A so KV VRAM shrinks back 64 -> 32 pages -> Session B's VRAM tail pages
    //    40..50 MUST compact down into 0..10 BEFORE VRAM unmap!
    let p_a: Vec<u32> = (30_000..30_640).collect(); // 40 pages
    let p_b: Vec<u32> = (40_000..40_160).collect(); // 10 pages
    let act_a = pool.activate_session_for_prefill("s_a", &p_a, 0, 300).unwrap();
    pool.commit_session_tokens("s_a", &p_a, 305).unwrap();
    let act_b = pool.activate_session_for_prefill("s_b", &p_b, 0, 310).unwrap();
    pool.commit_session_tokens("s_b", &p_b, 315).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);
    assert_eq!(act_a.binding.page_table[0], 0);
    assert!(act_b.binding.page_table.iter().all(|&p| (40..64).contains(&p)));

    let fin_a = pool.on_finish("s_a", FinishReason::Stop, 320).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 2 * MIB, "KV VRAM should shrink back to 32 pages");
    let compact_pos = fin_a
        .iter()
        .position(|a| matches!(a, PoolAction::CompactKvPages(_)))
        .expect("CompactKvPages must be emitted before ShrinkState");
    let shrink_pos = fin_a
        .iter()
        .position(|a| matches!(a, PoolAction::VmmResize(VmmResizeAction::ShrinkState { state_name, .. }) if state_name == "kv_cache"))
        .expect("ShrinkState(kv_cache) must be emitted");
    assert!(compact_pos < shrink_pos, "CompactKvPages must strictly precede ShrinkState(kv_cache)");
    let moves: Vec<(u32, u32)> = fin_a
        .iter()
        .filter_map(|a| match a {
            PoolAction::CompactKvPages(m) => Some(m.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(moves.len(), 10, "all 10 VRAM tail pages of s_b must compact below new_vram_pages=32");
    let b_pages = pool.session_page_table("s_b").unwrap();
    assert!(b_pages.iter().all(|&p| p < 32), "compacted s_b pages must all sit < 32: {b_pages:?}");
}

#[test]
fn stop_idle_grace_reuses_warm_vram_for_multiturn_cow_and_reclaims_on_tick_or_unrelated_request() {
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 16 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(16 * MIB),
        kv_min_bytes: 2 * MIB,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(8 * MIB),
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096, // 64 KiB/page @ 16 tok/page (32 pages = 512 tok = 2 MiB)
        page_tokens: 16,
        max_resident_slots: 4,
        supports_device_state_demote: true,
        stop_idle_grace_ms: 10_000,
        dram_budget_bytes: 64 * MIB,
        has_spill_arena: false,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Turn 1 (`turn1`, 600 tokens = 38 pages -> grows KV VRAM 2 MiB -> 4 MiB, experts 12 MiB).
    let t1_toks: Vec<u32> = (1..=600).collect();
    let act1 = pool.activate_session_for_prefill("turn1", &t1_toks, 0, 1_000).unwrap();
    pool.commit_session_tokens("turn1", &t1_toks, 1_050).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);

    // FinishReason::Stop with `stop_idle_grace_ms = 10_000` parks in `VramIdle` with ZERO D2H demotion!
    let fin1 = pool.on_finish("turn1", FinishReason::Stop, 1_100).unwrap();
    assert!(
        !fin1.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })),
        "Stop within grace window must NOT emit DemoteToDram: {fin1:?}"
    );
    assert!(matches!(pool.session("turn1").unwrap().state, SessionState::VramIdle { idle_since_ms: 1_100 }));
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);

    // Turn 2 (`turn2`, anonymous different session_id!) arrives 50ms later with non-page-aligned
    // shared prefix (580 tokens = 36 * 16 + 4 tokens, simulating `<think>` strip) + 20 new tokens:
    // MUST hit live VRAM with ZERO PromoteFromDram AND emit partial-page CoW copy for page 36!
    let mut t2_toks: Vec<u32> = (1..=580).collect();
    t2_toks.extend(9_000..9_020);
    let act2 = pool.activate_session_for_prefill("turn2", &t2_toks, 0, 1_150).unwrap();
    assert_eq!(act2.prefix_match.matched_tokens, 580);
    assert!(
        !act2.actions.iter().any(|a| matches!(a, PoolAction::PromoteFromDram { .. })),
        "anonymous Turn 2 hitting VramIdle donor must NOT pay H2D PromoteFromDram: {:?}",
        act2.actions
    );
    assert_eq!(
        act2.cow_copies.len(),
        1,
        "non-page-aligned cross-session VramIdle reuse MUST CoW-copy the partial boundary page 36"
    );
    assert_eq!(act2.cow_copies[0].0, act1.binding.page_table[36]);
    assert_eq!(act2.binding.page_table[..36], act1.binding.page_table[..36]);
    pool.commit_session_tokens("turn2", &t2_toks, 1_200).unwrap();
    let _ = pool.on_finish("turn2", FinishReason::Stop, 1_250).unwrap();

    // Unrelated short request (`other_4k`) arriving immediately while `turn1`/`turn2` hold > kv_initial
    // MUST demote unrelated VramIdle sessions and restore 100% expert_cache immediately!
    let other_toks: Vec<u32> = (50_000..50_064).collect();
    let act_other = pool.activate_session_for_prefill("other_4k", &other_toks, 0, 1_300).unwrap();
    assert!(
        act_other
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "turn1")),
        "unrelated request must demote oversized VramIdle turn1: {:?}",
        act_other.actions
    );
    assert!(
        act_other
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "turn2")),
        "unrelated request must demote oversized VramIdle turn2: {:?}",
        act_other.actions
    );
    assert_eq!(pool.vmm().kv_mapped_bytes(), 2 * MIB, "KV VRAM returns to initial floor");
    assert_eq!(pool.vmm().expert_mapped_bytes(), 14 * MIB, "expert_cache returns to 100%");
    pool.commit_session_tokens("other_4k", &other_toks, 1_350).unwrap();
    let _ = pool.on_finish("other_4k", FinishReason::Stop, 1_400).unwrap();
    assert!(matches!(pool.session("other_4k").unwrap().state, SessionState::VramIdle { idle_since_ms: 1_400 }));

    // Tick before grace expiry keeps `other_4k` warm in `VramIdle`.
    let tick_early = pool.on_tick(5_000).unwrap();
    assert!(tick_early.is_empty());
    assert!(matches!(pool.session("other_4k").unwrap().state, SessionState::VramIdle { .. }));

    // Tick after `1_400 + 10_000` expires `VramIdle` -> `DramCold`!
    let tick_exp = pool.on_tick(11_400).unwrap();
    assert!(tick_exp
        .iter()
        .any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "other_4k")));
    assert!(matches!(pool.session("other_4k").unwrap().state, SessionState::DramCold { .. }));

    // Explicit `on_tab_blur` (`/v1/kv/blur`) demotes a grace-window `VramIdle` session immediately!
    let blur_toks: Vec<u32> = (60_000..60_064).collect();
    pool.activate_session_for_prefill("tab_blur_s", &blur_toks, 0, 12_000).unwrap();
    pool.commit_session_tokens("tab_blur_s", &blur_toks, 12_010).unwrap();
    let _ = pool.on_finish("tab_blur_s", FinishReason::Stop, 12_020).unwrap();
    assert!(matches!(pool.session("tab_blur_s").unwrap().state, SessionState::VramIdle { .. }));
    let blur_acts = pool.on_tab_blur("tab_blur_s", 12_050).unwrap();
    assert!(blur_acts
        .iter()
        .any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "tab_blur_s")));
    assert!(matches!(pool.session("tab_blur_s").unwrap().state, SessionState::DramCold { .. }));
}

#[test]
fn dram_backing_grows_vram_before_overflow_and_protects_live_pages_from_hybrid_clamp() {
    // Subtest A: Partial-page CoW pushing allocated pages past `kv_vram_pages` while Radix
    // deduplicated demand stays <= `kv_initial_bytes` MUST grow `kv_vram` FIRST instead of
    // spilling prematurely into DRAM backing and pinning `kv_vram` below `kv_max_bytes`!
    let vmm_a = VmmLedgerConfig {
        total_vmm_bytes: 12 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(12 * MIB),
        kv_min_bytes: 2 * MIB,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(4 * MIB),
        kv_has_dram_backing: true,
        kv_backing_bytes: 4 * MIB,
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_a = LifecycleConfig {
        bytes_per_kv_token: 4096, // 64 KiB/page @ 16 tok/page (32 pages = 2 MiB)
        page_tokens: 16,
        max_resident_slots: 2,
        supports_device_state_demote: true,
        stop_idle_grace_ms: 10_000,
        dram_budget_bytes: 64 * MIB,
        has_spill_arena: false,
        ..LifecycleConfig::default()
    };
    let mut pool_a = SessionPoolManager::new(vmm_a, lc_a).unwrap();
    let p1: Vec<u32> = (1..=480).collect(); // 30 pages
    pool_a.activate_session_for_prefill("s1", &p1, 0, 10).unwrap();
    pool_a.commit_session_tokens("s1", &p1, 15).unwrap();
    let _ = pool_a.on_finish("s1", FinishReason::Stop, 20).unwrap();
    assert_eq!(pool_a.vmm().kv_mapped_bytes(), 2 * MIB);

    // s2 shares 470 tokens (29 full + 1 partial boundary page) + 27 new tokens (497 total -> 32 pages):
    // Radix deduplicated demand is 480 + 27 = 507 tokens (< 512 = 2 MiB), YET physical allocation
    // needs 30 (s1) + 1 (CoW) + 2 (fresh) = 33 pages > 32 kv_vram_pages!
    let mut p2: Vec<u32> = (1..=470).collect();
    p2.extend(9_000..9_027);
    let act2 = pool_a.activate_session_for_prefill("s2", &p2, 0, 30).unwrap();
    assert_eq!(pool_a.vmm().kv_mapped_bytes(), 4 * MIB, "KV VRAM must grow to 4 MiB before allocating overflow");
    assert!(
        act2.binding.page_table.iter().all(|&pid| pid < 64),
        "all s2 pages must reside in grown VRAM (0..64), not DRAM backing: {:?}",
        act2.binding.page_table
    );

    // Subtest B: Concurrent GDN growth MUST NOT clamp/shrink `kv_vram` underneath live
    // DRAM-backed overflow pages (`pid >= kv_vram_pages`) — must fail closed & roll back!
    let vmm_b = VmmLedgerConfig {
        total_vmm_bytes: 12 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB, // max_state = 8 MiB
        expert_cache_max_bytes: Some(12 * MIB),
        kv_min_bytes: 2 * MIB,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(6 * MIB),
        kv_has_dram_backing: true,
        kv_backing_bytes: 6 * MIB,
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(2 * MIB),
        gdn_max_bytes: Some(6 * MIB),
        kv_state_name: Some("kv_cache".into()),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_b = LifecycleConfig {
        bytes_per_kv_token: 4096, // 64 KiB/page (32 pages / 2 MiB)
        page_tokens: 16,
        gdn_bytes_per_seq: MIB, // 1 slot -> (1+1)*1MiB = 2 MiB; 2 slots -> (2+1)*1MiB = 3MiB -> 4 MiB aligned!
        max_resident_slots: 2,
        supports_device_state_demote: true,
        stop_idle_grace_ms: 10_000,
        dram_budget_bytes: 64 * MIB,
        has_spill_arena: false,
        ..LifecycleConfig::default()
    };
    let mut pool_b = SessionPoolManager::new(vmm_b, lc_b).unwrap();
    // s_ov needs 112 pages (> 96 VRAM max @ 6 MiB, uses 16 DRAM overflow pages 96..112).
    let ov_prompt: Vec<u32> = (1..=1792).collect();
    let act_ov = pool_b.activate_session_for_prefill("s_ov", &ov_prompt, 0, 100).unwrap();
    assert_eq!(pool_b.vmm().kv_mapped_bytes(), 6 * MIB);
    assert_eq!(pool_b.vmm().gdn_mapped_bytes(), 2 * MIB);
    assert!(act_ov.binding.page_table.iter().any(|&p| p >= 96), "must hold live overflow pages");

    // Concurrent s_b would require GDN 2 -> 4 MiB, which would force kv_vram 6 -> 4 MiB via hybrid clamp:
    // MUST fail closed with OutOfCapacity and roll back cleanly without shifting live overflow offsets!
    let b_prompt: Vec<u32> = (50_000..50_064).collect();
    let err_b = pool_b.activate_session_for_prefill("s_b", &b_prompt, 0, 110);
    assert!(matches!(err_b, Err(PoolError::OutOfCapacity { .. })), "must reject GDN growth shrinking overflow KV");
    assert!(pool_b.session("s_b").is_none(), "failed activation must roll back cleanly");
    assert_eq!(pool_b.vmm().kv_mapped_bytes(), 6 * MIB, "live overflow KV VRAM size must remain strictly pinned");
    assert_eq!(pool_b.vmm().gdn_mapped_bytes(), 2 * MIB);

    // Subtest C: `/v1/vram` reservation MUST NOT hybrid-clamp `kv_vram` below live allocated
    // VRAM pages (40 live pages cannot fit in 32 pages!), yet MUST succeed once that session
    // transitions to `VramIdle` by demoting it cleanly first!
    pool_b.commit_session_tokens("s_ov", &ov_prompt, 120).unwrap();
    let _ = pool_b.on_finish("s_ov", FinishReason::Stop, 130).unwrap();
    let _ = pool_b.on_tab_blur("s_ov", 140).unwrap();

    let p40: Vec<u32> = (70_000..70_640).collect(); // 40 pages -> kv_vram = 4 MiB (64 pages), gdn = 2 MiB
    pool_b.activate_session_for_prefill("s_40", &p40, 0, 200).unwrap();
    pool_b.commit_session_tokens("s_40", &p40, 210).unwrap();
    assert_eq!(pool_b.vmm().kv_mapped_bytes(), 4 * MIB);
    assert_eq!(pool_b.page_allocator().allocated_pages(), 40);

    // Reserve 4 MiB -> leaves max_state = 4 MiB (gdn=2 MiB + kv=2 MiB=32 pages < 40 live Active pages!):
    // MUST fail closed and preserve all 40 live VRAM pages!
    let res_err = pool_b.set_reserved_vram_bytes(4 * MIB, 220);
    assert!(
        matches!(res_err, Err(PoolError::OutOfCapacity { .. })),
        "must refuse VRAM reserve that would unmap live Active pages: {res_err:?}"
    );
    assert_eq!(pool_b.vmm().kv_mapped_bytes(), 4 * MIB);
    assert_eq!(pool_b.page_allocator().allocated_pages(), 40);

    // Finish `s_40` into `VramIdle` grace window -> now the EXACT SAME 4 MiB `/v1/vram`
    // reservation MUST demote `VramIdle` `s_40`, shrink KV to 2 MiB, and succeed!
    let _ = pool_b.on_finish("s_40", FinishReason::Stop, 230).unwrap();
    assert!(matches!(pool_b.session("s_40").unwrap().state, SessionState::VramIdle { .. }));
    let res_ok = pool_b.set_reserved_vram_bytes(4 * MIB, 240).expect("reserve must demote VramIdle and succeed");
    assert!(res_ok.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "s_40")));
    assert_eq!(pool_b.vmm().kv_mapped_bytes(), 2 * MIB);
    assert_eq!(pool_b.vmm().reserved_vram_bytes(), 4 * MIB);
}

#[test]
fn cross_session_nvme_donor_promotion_never_drops_donor_in_same_activation_batch() {
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 16 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(16 * MIB),
        kv_min_bytes: 2 * MIB,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(8 * MIB),
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        max_resident_slots: 2,
        supports_device_state_demote: true,
        dram_budget_bytes: 1, // Force immediate NVMe spill on demote
        has_spill_arena: true,
        spill_policy: SpillPolicy::Always,
        max_tracked_sessions: 2,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // 1. Donor session spills to NVMe (`NvmeSpilled`).
    let prefix: Vec<u32> = (1..=64).collect();
    pool.activate_session_for_prefill("donor", &prefix, 0, 10).unwrap();
    pool.commit_session_tokens("donor", &prefix, 20).unwrap();
    let fin_d = pool.on_finish("donor", FinishReason::Stop, 30).unwrap();
    assert!(fin_d.iter().any(|a| matches!(a, PoolAction::SpillToNvme { session_id, .. } if session_id == "donor")));
    assert!(matches!(pool.session("donor").unwrap().state, SessionState::NvmeSpilled { .. }));

    // 2. Second unrelated session fills `max_tracked_sessions = 2` (also spilled later).
    let other: Vec<u32> = (10_000..10_064).collect();
    pool.activate_session_for_prefill("other", &other, 0, 40).unwrap();
    pool.commit_session_tokens("other", &other, 50).unwrap();
    let _ = pool.on_finish("other", FinishReason::Stop, 60).unwrap();

    // 3. Anonymous Turn 2 hits `donor`'s NVMe prefix at `max_tracked_sessions = 2`:
    //    MUST emit `PromoteFromNvme` for `turn2` and MUST NOT emit `DropColdSession("donor")`
    //    in the same batch (which would unlink `donor`'s `.spill` file before async I/O reads it!).
    let mut turn2 = prefix.clone();
    turn2.extend(20_000..20_016);
    let act2 = pool.activate_session_for_prefill("turn2", &turn2, 0, 70).unwrap();
    assert!(
        act2.actions
            .iter()
            .any(|a| matches!(a, PoolAction::PromoteFromNvme { session_id, .. } if session_id == "turn2")),
        "expected PromoteFromNvme for turn2: {:?}",
        act2.actions
    );
    assert!(
        !act2
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::DropColdSession { session_id, .. } if session_id == "donor")),
        "MUST NEVER drop promoted NVMe donor in the same activation batch: {:?}",
        act2.actions
    );
    assert!(
        act2.actions
            .iter()
            .any(|a| matches!(a, PoolAction::DropColdSession { session_id, .. } if session_id == "other")),
        "unrelated oldest session `other` should absorb session-limit eviction instead: {:?}",
        act2.actions
    );
}

#[test]
fn hybrid_vram_idle_adopts_slot_in_place_for_multiturn_and_cost_gates_unrelated_preempt() {
    // Hybrid GDN (`8 MiB/seq`, `initial = 16 MiB` = 2 slots) + paged KV (`64 KiB/page` @ 16 tok)
    // with `stop_idle_grace_ms = 10_000`.
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 48 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 8 * MIB,
        expert_cache_max_bytes: Some(48 * MIB),
        kv_min_bytes: 4 * MIB,
        kv_initial_bytes: Some(4 * MIB),
        kv_max_bytes: Some(16 * MIB),
        gdn_min_bytes: 16 * MIB,
        gdn_initial_bytes: Some(16 * MIB),
        gdn_max_bytes: Some(32 * MIB),
        kv_state_name: Some("kv_cache".into()),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096, // 64 KiB/page @ 16 tok/page
        page_tokens: 16,
        gdn_bytes_per_seq: 8 * MIB,
        max_resident_slots: 4,
        supports_device_state_demote: true,
        stop_idle_grace_ms: 10_000,
        dram_budget_bytes: 128 * MIB,
        has_spill_arena: false,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();
    let initial_experts = pool.vmm().expert_mapped_bytes();

    // 1. Multi-turn anonymous `Agent` (`t1 -> t2 -> t3`) with `<think>` strip on `t2` and exact
    //    continuation on `t3`: MUST adopt `slot 1` in-place with ZERO `gdn_rec` growth,
    //    ZERO `cow_copies`, ZERO `DropColdSession`, ZERO `DemoteToDram`, and 100% experts!
    let t1: Vec<u32> = (1..=600).collect(); // 38 pages
    let act1 = pool.activate_session_for_prefill("t1", &t1, 0, 1_000).unwrap();
    assert_eq!(act1.binding.slot_id, Some(1));
    pool.commit_session_tokens("t1", &t1, 1_010).unwrap();
    let _ = pool.on_finish("t1", FinishReason::Stop, 1_020).unwrap();
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 16 * MIB);

    let mut t2: Vec<u32> = (1..=580).collect(); // 36 full + 4 partial (simulates `<think>` strip)
    t2.extend(9_000..9_030);
    let act2 = pool.activate_session_for_prefill("t2", &t2, 0, 1_050).unwrap();
    assert_eq!(act2.prefix_match.matched_tokens, 580);
    assert_eq!(act2.binding.slot_id, Some(1), "anonymous Turn 2 must adopt VramIdle slot 1 in-place");
    assert!(act2.cow_copies.is_empty(), "exclusive VramIdle handoff must need 0 CoW copies: {:?}", act2.cow_copies);
    assert!(
        !act2.actions.iter().any(|a| matches!(
            a,
            PoolAction::DropColdSession { .. }
                | PoolAction::DemoteToDram { .. }
                | PoolAction::PromoteFromDram { .. }
                | PoolAction::VmmResize(_)
        )),
        "in-place VramIdle handoff must not wipe slot, demote, promote, or resize VMM: {:?}",
        act2.actions
    );
    assert!(pool.session("t1").is_none(), "replaced VramIdle ancestor t1 must be removed cleanly");
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 16 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), initial_experts);
    pool.commit_session_tokens("t2", &t2, 1_060).unwrap();
    let _ = pool.on_finish("t2", FinishReason::Stop, 1_070).unwrap();

    let mut t3 = t2.clone();
    t3.extend(9_100..9_120);
    let act3 = pool.activate_session_for_prefill("t3", &t3, 0, 1_100).unwrap();
    assert_eq!(act3.binding.slot_id, Some(1), "Turn 3 must stay pinned on slot 1 across turns");
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 16 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), initial_experts);
    pool.commit_session_tokens("t3", &t3, 1_110).unwrap();
    let _ = pool.on_finish("t3", FinishReason::Stop, 1_120).unwrap();

    // 2. Unrelated request after LONG `t3` (`630` tokens -> 40 pages = 2.5 MiB KV >= 2 MiB = 25%
    //    of 8 MiB GDN): MUST preserve `t3` via `DemoteToDram` AND reuse `slot 1` (0 GDN growth!).
    let short_a: Vec<u32> = (50_000..50_064).collect(); // 4 pages = 256 KiB KV (< 2 MiB threshold)
    let act_sa = pool.activate_session_for_prefill("short_a", &short_a, 0, 1_200).unwrap();
    assert!(
        act_sa.actions.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "t3")),
        "long hybrid VramIdle session t3 must be preserved in DRAM: {:?}",
        act_sa.actions
    );
    assert_eq!(act_sa.binding.slot_id, Some(1), "unrelated request must reuse slot 1 without growing GDN");
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 16 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), initial_experts);
    assert!(matches!(pool.session("t3").unwrap().state, SessionState::DramCold { .. }));
    pool.commit_session_tokens("short_a", &short_a, 1_210).unwrap();
    let _ = pool.on_finish("short_a", FinishReason::Stop, 1_220).unwrap();

    // 3. Unrelated request after SHORT `short_a` (256 KiB KV < 2 MiB = 25% of 8 MiB GDN):
    //    MUST fast-evict `short_a` via `DropColdSession(VramEvicted)` (ZERO D2H `DemoteToDram`!)
    //    and reuse `slot 1` with 0 GDN growth and 100% experts!
    let short_b: Vec<u32> = (60_000..60_064).collect();
    let act_sb = pool.activate_session_for_prefill("short_b", &short_b, 0, 1_250).unwrap();
    assert!(
        !act_sb.actions.iter().any(|a| matches!(a, PoolAction::DemoteToDram { .. })),
        "short hybrid VramIdle session must NOT pay 72 MiB-class D2H DemoteToDram: {:?}",
        act_sb.actions
    );
    assert!(
        act_sb.actions.iter().any(|a| matches!(
            a,
            PoolAction::DropColdSession { session_id, reason: DropReason::VramEvicted, .. }
            if session_id == "short_a"
        )),
        "short hybrid VramIdle session must fast-evict via DropColdSession(VramEvicted): {:?}",
        act_sb.actions
    );
    assert_eq!(act_sb.binding.slot_id, Some(1));
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 16 * MIB);
    assert_eq!(pool.vmm().expert_mapped_bytes(), initial_experts);
}

#[test]
fn vmm_retains_idle_kv_up_to_initial_surplus_when_experts_at_max_and_shrinks_under_pressure() {
    // MoE host where 100% routed experts (`17_280 MiB`) fit inside `18_180 MiB` VMM alongside
    // `330 MiB` fixed secondary state, `144 MiB` active GDN, and `426 MiB` `kv_initial_bytes`
    // (`kv_min_bytes = 0`).
    let moe_cfg = VmmLedgerConfig {
        total_vmm_bytes: 18_180 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 64 * MIB,
        expert_cache_max_bytes: Some(17_280 * MIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(426 * MIB),
        kv_max_bytes: Some(4 * GIB),
        kv_has_dram_backing: true,
        kv_backing_bytes: 4 * GIB,
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(72 * MIB),
        gdn_max_bytes: Some(360 * MIB),
        kv_state_name: Some("kv_cache".into()),
        gdn_state_name: Some("rec_state".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        secondary_vmm_state_names: vec!["qsa_idx_cache".into()],
        secondary_vmm_fixed_bytes: 330 * MIB,
        ..VmmLedgerConfig::default()
    };
    let mut ledger = ElasticVmmLedger::new(moe_cfg).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 426 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 17_280 * MIB);

    // 1. Short requests (`14 MiB` -> `28 MiB` -> `10 MiB` KV with `144 MiB` GDN):
    //    GDN grows 72 -> 144 MiB once, while KV MUST stay parked at `426 MiB` with ZERO
    //    pointless ShrinkState / GrowState churn because `expert_cache` is already 100% full!
    let a1 = ledger.reconcile(28 * MIB, 144 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 426 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 144 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 17_280 * MIB);
    assert!(
        !a1.iter().any(|a| matches!(a, VmmResizeAction::ShrinkState { state_name, .. } if state_name == "kv_cache")),
        "must not shrink kv_cache when expert_cache is already capped at max_bytes: {a1:?}"
    );
    assert!(ledger.reconcile(10 * MIB, 144 * MIB).unwrap().is_empty());
    assert!(ledger.reconcile(350 * MIB, 144 * MIB).unwrap().is_empty());
    assert!(ledger.reconcile(0, 144 * MIB).unwrap().is_empty());
    assert_eq!(ledger.kv_mapped_bytes(), 426 * MIB);

    // 2. Concurrent second GDN slot (`216 MiB` GDN) leaves `354 MiB` idle surplus above 100%
    //    experts: KV immediately shrinks 426 -> 354 MiB so `expert_cache` stays at 100%!
    let a2 = ledger.reconcile(24 * MIB, 216 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 354 * MIB);
    assert_eq!(ledger.gdn_mapped_bytes(), 216 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 17_280 * MIB);
    assert!(a2.iter().any(|a| matches!(
        a,
        VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
        if state_name == "kv_cache" && *target_bytes == 354 * MIB
    )));

    // 3. Long 224K spike (`2_530 MiB` KV, `144 MiB` GDN) borrows from `expert_cache`, and on
    //    completion shrinks KV back to `426 MiB` (NOT 0!) while restoring `expert_cache` to 100%!
    let _ = ledger.reconcile(2_530 * MIB, 144 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 2_530 * MIB);
    assert!(ledger.expert_mapped_bytes() < 17_280 * MIB);
    let a3 = ledger.reconcile(10 * MIB, 144 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 426 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 17_280 * MIB);
    assert!(a3.iter().any(|a| matches!(
        a,
        VmmResizeAction::GrowState { state_name, target_bytes, .. }
        if state_name == "expert_cache" && *target_bytes == 17_280 * MIB
    )));

    // 4. External `/v1/vram` reservation (`512 MiB`) shrinks `effective_total` so idle surplus
    //    drops to 0: KV MUST immediately shrink below `kv_initial_bytes` down to actual demand!
    let _ = ledger.set_reserved_vram_bytes(512 * MIB).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 10 * MIB);
    assert_eq!(
        ledger.kv_mapped_bytes()
            + ledger.gdn_mapped_bytes()
            + ledger.expert_mapped_bytes()
            + ledger.secondary_vmm_fixed_bytes()
            + ledger.reserved_vram_bytes(),
        ledger.total_aligned_bytes()
    );

    // 5. Dense model (`expert_cache_state_name: None`) retains `kv_initial_bytes` across short
    //    requests, shrinks long spikes back to `kv_initial_bytes`, and yields on `/v1/vram`.
    let dense_cfg = VmmLedgerConfig {
        total_vmm_bytes: 4 * GIB,
        chunk_bytes: 2 * MIB,
        kv_min_bytes: 0,
        kv_initial_bytes: Some(256 * MIB),
        kv_max_bytes: Some(4 * GIB),
        kv_state_name: Some("kv_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let mut dense = ElasticVmmLedger::new(dense_cfg).unwrap();
    assert_eq!(dense.kv_mapped_bytes(), 256 * MIB);
    assert!(dense.reconcile(16 * MIB, 0).unwrap().is_empty());
    assert_eq!(dense.kv_mapped_bytes(), 256 * MIB);
    let _ = dense.reconcile(1024 * MIB, 0).unwrap();
    assert_eq!(dense.kv_mapped_bytes(), 1024 * MIB);
    let _ = dense.reconcile(16 * MIB, 0).unwrap();
    assert_eq!(dense.kv_mapped_bytes(), 256 * MIB);
    let _ = dense.set_reserved_vram_bytes(4 * GIB - 64 * MIB).unwrap();
    assert_eq!(dense.kv_mapped_bytes(), 64 * MIB);
}

#[test]
fn cold_promotion_allocates_exclusive_pages_without_sharing_live_sibling_or_cow_copies() {
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 2 * GIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 256 * MIB,
        expert_cache_max_bytes: Some(GIB),
        kv_min_bytes: 2 * MIB,
        kv_initial_bytes: Some(4 * MIB),
        kv_max_bytes: Some(256 * MIB),
        kv_state_name: Some("kv_cache".into()),
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(0),
        gdn_max_bytes: Some(256 * MIB),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let mut lcfg = LifecycleConfig {
        max_resident_slots: 4,
        page_tokens: 16,
        bytes_per_kv_token: 4096,
        gdn_bytes_per_seq: 16 * MIB,
        dram_budget_bytes: 256 * MIB,
        stop_idle_grace_ms: 0,
        ..LifecycleConfig::default()
    };
    lcfg.supports_device_state_demote = true;

    let mut pool = SessionPoolManager::new(vmm_cfg, lcfg).unwrap();

    // 1. Cold donor `sess_b` has 40 tokens (2 full pages + 8 tokens on page 2) in `DramCold`.
    let shared_40: Vec<u32> = (1..=40).collect();
    pool.activate_session("sess_b", &shared_40, 100).unwrap();
    pool.on_finish("sess_b", FinishReason::Stop, 150).unwrap();

    // 2. Live VRAM sibling `sess_a` (`ToolCallsPinned`) holds `[1..=24, 500..516]` (shares 24
    //    tokens = 1 full page + 8 mid-page tokens on page 1!).
    let mut live_a: Vec<u32> = (1..=24).collect();
    live_a.extend(500..516);
    let act_a = pool.activate_session("sess_a", &live_a, 200).unwrap();
    pool.on_finish("sess_a", FinishReason::ToolCalls, 250).unwrap();
    let a_pages: std::collections::BTreeSet<u32> = act_a.binding.page_table.iter().copied().collect();
    assert!(!a_pages.is_empty());

    // 3. `sess_c` arrives matching all 40 tokens from preferred cold donor `sess_b` (mid-page
    //    boundary on `sess_a`'s page 1!). Because `PromoteFromDram` will H2D-upload `sess_b`'s
    //    full prefix, `sess_c` MUST receive 100% exclusive pages disjoint from `sess_a` AND
    //    ZERO `cow_copies` (preventing both live shared-page H2D races and post-promote clobber!).
    let mut prompt_c = shared_40.clone();
    prompt_c.extend(900..908);
    let keys_c: Vec<PrefixKey> = prompt_c.iter().copied().map(PrefixKey::text).collect();
    let act_c = pool
        .activate_session_keys_for_prefill_with_reusable_and_donor("sess_c", &keys_c, 0, Some(40), Some("sess_b"), 300)
        .unwrap();
    assert!(
        act_c
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::PromoteFromDram { session_id, .. } if session_id == "sess_c")),
        "expected PromoteFromDram for sess_c: {:?}",
        act_c.actions
    );
    assert!(
        act_c.cow_copies.is_empty(),
        "cold promotion must NOT emit CoW copies from a live sibling: {:?}",
        act_c.cow_copies
    );
    for &pid in &act_c.binding.page_table {
        assert!(
            !a_pages.contains(&pid),
            "cold-promoted sess_c page {pid} must NOT alias live sibling sess_a pages {a_pages:?}"
        );
        assert_eq!(pool.page_allocator().refcount(pid), 1, "promoted page {pid} must be exclusively owned");
    }
}

#[test]
fn preserve_expert_cache_before_kv_grow_three_tier_waterfall_and_overflow_invariance() {
    // Geometry: total=100 MiB, chunk=2 MiB, expert_max=80 MiB (100% residency),
    // expert_min=16 MiB, gdn=4 MiB/slot, kv page=2 MiB (16 tokens * 131072 B/tok),
    // kv_initial=4 MiB, kv_max=64 MiB, kv_backing=20 MiB (10 pages).
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 100 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 16 * MIB,
        expert_cache_max_bytes: Some(80 * MIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(4 * MIB),
        kv_max_bytes: Some(64 * MIB),
        kv_has_dram_backing: true,
        kv_backing_bytes: 20 * MIB,
        kv_state_name: Some("kv_cache".into()),
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(4 * MIB),
        gdn_max_bytes: Some(16 * MIB),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        preserve_expert_cache_before_kv_grow: true,
        ..VmmLedgerConfig::default()
    };
    let lcfg = LifecycleConfig {
        max_resident_slots: 4,
        page_tokens: 16,
        bytes_per_kv_token: 131_072,
        gdn_bytes_per_seq: 4 * MIB,
        dram_budget_bytes: 64 * MIB,
        stop_idle_grace_ms: 0,
        supports_device_state_demote: true,
        ..LifecycleConfig::default()
    };

    let mut pool = SessionPoolManager::new(vmm_cfg.clone(), lcfg).unwrap();
    assert_eq!(pool.vmm().expert_mapped_bytes(), 80 * MIB);
    assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);

    // Tier 1 + Tier 2: request 24 MiB of KV (12 pages = 192 tokens).
    // `PerSeq` bills null slot 0 + slot 1 = 8 MiB of GDN, leaving
    // `100 - 80 (experts) - 8 (gdn) = 12 MiB` (6 VRAM pages) of slack VRAM!
    // Combined slack(12 MiB) + backing(20 MiB) = 32 MiB >= 24 MiB ->
    // `kv_vram` grows ONLY into the 12 MiB slack, keeps `expert_cache` at 100% (80 MiB),
    // and spills the remaining 6 pages into DRAM backing (`pid >= 6`)!
    let toks_192: Vec<u32> = (1..=192).collect();
    let act = pool.activate_session("s1", &toks_192, 100).unwrap();
    assert_eq!(pool.vmm().expert_mapped_bytes(), 80 * MIB, "expert_cache must stay 100% resident");
    assert_eq!(pool.vmm().expert_residency_ratio(Some(80 * MIB)), Some(1.0));
    assert_eq!(pool.vmm().kv_mapped_bytes(), 12 * MIB, "kv_vram must use slack VRAM without shrinking experts");
    assert_eq!(act.binding.page_table.len(), 12);
    assert!(
        act.binding.page_table.iter().any(|&pid| pid >= 6),
        "excess pages must overflow into DRAM backing: {:?}",
        act.binding.page_table
    );
    assert!(
        !act.actions
            .iter()
            .any(|a| matches!(a, PoolAction::VmmResize(VmmResizeAction::ShrinkState { state_name, .. }) if state_name == "expert_cache")),
        "must emit ZERO ShrinkState on expert_cache: {:?}",
        act.actions
    );

    // Live-overflow invariance: while s1 holds overflow pages (`pid >= 6`), activating a 2nd
    // session (growing GDN 8 -> 12 MiB) must NOT shift `kv_mapped_bytes` (12 MiB stays pinned!).
    let toks_16: Vec<u32> = (1000..1016).collect();
    let act2 = pool.activate_session("s2", &toks_16, 110).unwrap();
    assert_eq!(pool.vmm().kv_mapped_bytes(), 12 * MIB, "kv_mapped_bytes must remain invariant during live overflow");
    assert_eq!(pool.vmm().gdn_mapped_bytes(), 12 * MIB);
    assert_eq!(act2.binding.page_table.len(), 1);

    // Tier 3 emergency fallback: when required KV (40 MiB = 20 pages) exceeds
    // slack(16 MiB) + backing(20 MiB) = 36 MiB, ledger borrows ONLY the minimal 4 MiB needed
    // from `expert_cache` (80 -> 76 MiB) rather than failing or shrinking all the way to 60 MiB.
    let mut ledger = ElasticVmmLedger::new(vmm_cfg).unwrap();
    let _ = ledger.reconcile(40 * MIB, 4 * MIB).expect("Tier 3 emergency fallback must succeed");
    assert_eq!(ledger.kv_mapped_bytes(), 20 * MIB, "borrows only exact 4 MiB deficit above 16 MiB slack");
    assert_eq!(ledger.expert_mapped_bytes(), 76 * MIB, "expert_cache keeps 95% instead of dropping to 56%");
}

#[test]
fn transient_borrow_and_reclaim_shrinks_expert_cache_before_growing_transient_and_restores() {
    const MIB: u64 = 1024 * 1024;
    let cfg = VmmLedgerConfig {
        total_vmm_bytes: 100 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 40 * MIB,
        expert_cache_max_bytes: Some(100 * MIB),
        kv_min_bytes: 20 * MIB,
        kv_initial_bytes: Some(20 * MIB),
        kv_max_bytes: Some(60 * MIB),
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let mut ledger = ElasticVmmLedger::new(cfg).unwrap();
    assert_eq!(ledger.kv_mapped_bytes(), 20 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 80 * MIB);

    // Zero free slack: borrowing 12 MiB for `vision_ws` MUST shrink `expert_cache` (80 -> 68 MiB)
    // BEFORE growing `vision_ws` (0 -> 12 MiB), then update both `state_capacity` scalars.
    let plan = ledger
        .plan_transient_borrow(&[TransientStateRequest {
            state_name: "vision_ws".into(),
            current_bytes: 0,
            target_bytes: 12 * MIB,
            reclaim_bytes: 0,
        }])
        .expect("borrow 12 MiB from 80 MiB expert_cache");
    assert_eq!(ledger.expert_mapped_bytes(), 68 * MIB);
    assert_eq!(
        plan.borrow_actions,
        vec![
            VmmResizeAction::ShrinkState {
                state_name: "expert_cache".into(),
                from_bytes: 80 * MIB,
                target_bytes: 68 * MIB,
                shrink_tail_first: true,
            },
            VmmResizeAction::GrowState { state_name: "vision_ws".into(), from_bytes: 0, target_bytes: 12 * MIB },
            VmmResizeAction::UpdateStateCapacityScalar { state_name: "expert_cache".into(), active_bytes: 68 * MIB },
            VmmResizeAction::UpdateStateCapacityScalar { state_name: "vision_ws".into(), active_bytes: 12 * MIB },
        ]
    );
    // Reclaim MUST shrink `vision_ws` back to 0 FIRST, then re-grow `expert_cache` to 80 MiB.
    assert_eq!(
        plan.reclaim_actions,
        vec![
            VmmResizeAction::ShrinkState {
                state_name: "vision_ws".into(),
                from_bytes: 12 * MIB,
                target_bytes: 0,
                shrink_tail_first: true,
            },
            VmmResizeAction::GrowState {
                state_name: "expert_cache".into(),
                from_bytes: 68 * MIB,
                target_bytes: 80 * MIB,
            },
            VmmResizeAction::UpdateStateCapacityScalar { state_name: "vision_ws".into(), active_bytes: 0 },
            VmmResizeAction::UpdateStateCapacityScalar { state_name: "expert_cache".into(), active_bytes: 80 * MIB },
        ]
    );
    ledger.apply_transient_reclaim(&plan);
    assert_eq!(ledger.expert_mapped_bytes(), 80 * MIB);

    // Requesting 44 MiB would push `expert_cache` below `expert_cache_min_bytes` (40 MiB): fail closed!
    let err = ledger
        .plan_transient_borrow(&[TransientStateRequest {
            state_name: "vision_ws".into(),
            current_bytes: 0,
            target_bytes: 44 * MIB,
            reclaim_bytes: 0,
        }])
        .expect_err("must reject borrow violating expert_cache_min_bytes");
    assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    assert_eq!(ledger.expert_mapped_bytes(), 80 * MIB, "failed borrow must leave ledger untouched");
}

#[test]
fn transient_borrow_with_free_headroom_preserves_unaligned_free_slack() {
    // Case 1: expert_active = 64 MiB, expert_min = 0, pool_chunk = 64 MiB, usable_free = 8 MiB,
    // grow_needed = 68 MiB. True available VRAM = 72 MiB >= 68 MiB -> must succeed cleanly
    // (never spuriously fail with OutOfCapacity due to align_down(72, 64) == 64!).
    let cfg1 = VmmLedgerConfig {
        total_vmm_bytes: 64 * MIB,
        chunk_bytes: 64 * MIB,
        expert_cache_min_bytes: 0,
        expert_cache_max_bytes: Some(64 * MIB),
        kv_state_name: None,
        gdn_state_name: None,
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let mut ledger1 = ElasticVmmLedger::new(cfg1).unwrap();
    ledger1.resync_active_bytes(0, 0, 64 * MIB);
    let plan1 = ledger1
        .plan_transient_borrow_with_free_headroom(
            &[TransientStateRequest {
                state_name: "vision_ws".into(),
                current_bytes: 0,
                target_bytes: 68 * MIB,
                reclaim_bytes: 0,
            }],
            8 * MIB,
        )
        .expect("64 MiB donor + 8 MiB free must satisfy 68 MiB transient borrow");
    assert_eq!(ledger1.expert_mapped_bytes(), 0);
    assert!(plan1.borrow_actions.iter().any(|a| matches!(
        a,
        VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
            if state_name == "expert_cache" && *target_bytes == 0
    )));

    // Case 2: expert_active = 128 MiB, expert_min = 0, pool_chunk = 64 MiB, usable_free = 8 MiB,
    // grow_needed = 68 MiB. Deficit = 60 MiB -> shrinks only 1 chunk (64 MiB), keeping 64 MiB warm!
    let cfg2 = VmmLedgerConfig {
        total_vmm_bytes: 128 * MIB,
        chunk_bytes: 64 * MIB,
        expert_cache_min_bytes: 0,
        expert_cache_max_bytes: Some(128 * MIB),
        kv_state_name: None,
        gdn_state_name: None,
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let mut ledger2 = ElasticVmmLedger::new(cfg2).unwrap();
    ledger2.resync_active_bytes(0, 0, 128 * MIB);
    let plan2 = ledger2
        .plan_transient_borrow_with_free_headroom(
            &[TransientStateRequest {
                state_name: "vision_ws".into(),
                current_bytes: 0,
                target_bytes: 68 * MIB,
                reclaim_bytes: 0,
            }],
            8 * MIB,
        )
        .expect("128 MiB donor + 8 MiB free must shrink only 1 chunk (64 MiB)");
    assert_eq!(ledger2.expert_mapped_bytes(), 64 * MIB, "must keep 64 MiB expert_cache warm");
    ledger2.apply_transient_reclaim(&plan2);
    assert_eq!(ledger2.expert_mapped_bytes(), 128 * MIB);
}

#[test]
fn downgrade_and_decode_cow_emit_causal_pool_actions_and_fail_closed_with_rollback() {
    // Static 3-page pool: A + B share 20 tokens (page 0 full, page 1 partial).
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 64 * MIB,
        chunk_bytes: 2 * MIB,
        kv_state_name: None,
        gdn_state_name: None,
        expert_cache_state_name: None,
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 0,
        max_resident_slots: 4,
        static_kv_pages: 4,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // A uses pages 0, 1 (24 tokens).
    let toks_a: Vec<u32> = (1..=24).collect();
    pool.activate_session("A", &toks_a, 100).unwrap();
    // B shares page 0 and CoWs page 1 -> page 2 (20 tokens + 4 new).
    let mut toks_b: Vec<u32> = (1..=20).collect();
    toks_b.extend(500..504);
    let act_b = pool.activate_session("B", &toks_b, 110).unwrap();
    assert!(
        act_b.actions.iter().any(|a| matches!(a, PoolAction::CowCopyKvPages { session_id, copies } if session_id == "B" && !copies.is_empty())),
        "activate_session must emit CowCopyKvPages inline: {:?}",
        act_b.actions
    );

    // Now test `ensure_session_kv_capacity` emitting `PoolAction::CowCopyKvPages` when tail page is shared:
    // Create C sharing full 16 tokens + partial page 1 with A via exact prefix match (no extra tokens yet -> refcount(page 1) == 2).
    let vmm_cfg2 = VmmLedgerConfig {
        total_vmm_bytes: 64 * MIB,
        chunk_bytes: 2 * MIB,
        kv_state_name: None,
        gdn_state_name: None,
        expert_cache_state_name: None,
        ..VmmLedgerConfig::default()
    };
    let lc_cfg2 = LifecycleConfig {
        bytes_per_kv_token: 4096,
        page_tokens: 16,
        gdn_bytes_per_seq: 0,
        max_resident_slots: 4,
        static_kv_pages: 3,
        ..LifecycleConfig::default()
    };
    let mut pool2 = SessionPoolManager::new(vmm_cfg2, lc_cfg2).unwrap();
    let shared_20: Vec<u32> = (1..=20).collect();
    pool2.activate_session("S1", &shared_20, 10).unwrap(); // pages [0, 1]
                                                           // S2 matches all 20 tokens -> page 0 shared, page 1 CoW'd to page 2 -> total 3 pages (0 free).
    let act_s2 = pool2.activate_session("S2", &shared_20, 20).unwrap();
    assert_eq!(act_s2.binding.page_table, vec![0, 2]);
    assert_eq!(pool2.page_allocator().free_pages(), 0);

    // Downgrade S2 from 20 tokens -> 4 tokens (page 0 has refcount == 2 -> needs 1 free page, 0 available!):
    // MUST fail closed with OutOfCapacity AND roll back S2's token_count and page_table completely!
    let err = pool2.downgrade_session_prefix_tokens("S2", &shared_20[..4], 30).unwrap_err();
    assert!(matches!(err, PoolError::OutOfCapacity { .. }));
    assert_eq!(pool2.session("S2").unwrap().token_count, 20);
    assert_eq!(pool2.session_page_table("S2").unwrap(), &[0, 2]);
    assert_eq!(pool2.page_allocator().refcount(0), 2);

    // Now grow static pool (4 pages) so downgrade succeeds and emits PoolAction::CowCopyKvPages!
    let mut pool3 = SessionPoolManager::new(
        VmmLedgerConfig {
            total_vmm_bytes: 64 * MIB,
            chunk_bytes: 2 * MIB,
            kv_state_name: None,
            gdn_state_name: None,
            expert_cache_state_name: None,
            ..VmmLedgerConfig::default()
        },
        LifecycleConfig {
            bytes_per_kv_token: 4096,
            page_tokens: 16,
            gdn_bytes_per_seq: 0,
            max_resident_slots: 4,
            static_kv_pages: 4,
            ..LifecycleConfig::default()
        },
    )
    .unwrap();
    pool3.activate_session("S1", &shared_20, 10).unwrap();
    pool3.activate_session("S2", &shared_20, 20).unwrap();
    let dg_acts = pool3.downgrade_session_prefix_tokens("S2", &shared_20[..4], 30).unwrap();
    assert!(
        dg_acts.iter().any(|a| matches!(a, PoolAction::CowCopyKvPages { session_id, copies } if session_id == "S2" && copies == &vec![(0, 3)])),
        "downgrade_session_prefix must emit CowCopyKvPages for CoW'd shared page: {dg_acts:?}"
    );
    assert_eq!(pool3.session_page_table("S2").unwrap(), &[3, 2]);
    assert_eq!(pool3.page_allocator().refcount(0), 1);
    assert_eq!(pool3.page_allocator().refcount(3), 1);

    // Test `commit_session_keys` failing closed with rollback when static pages are exhausted.
    let err_commit = pool2.commit_session_tokens("S2", &(1..=40).collect::<Vec<_>>(), 40).unwrap_err();
    assert!(matches!(err_commit, PoolError::OutOfCapacity { .. }));
    assert_eq!(pool2.session("S2").unwrap().token_count, 20, "failed commit must roll back token_count");
    assert_eq!(pool2.session_page_table("S2").unwrap(), &[0, 2], "failed commit must roll back page_table");
}

#[test]
fn vmm_init_validates_expert_min_and_tracks_borrowed_transient_bytes_across_reconcile() {
    // 1. `init_state_bytes + expert_min_aligned > total_aligned` MUST fail closed in `ElasticVmmLedger::new`!
    let bad_cfg = VmmLedgerConfig {
        total_vmm_bytes: 128 * MIB,
        chunk_bytes: 64 * MIB,
        expert_cache_min_bytes: 64 * MIB,
        expert_cache_max_bytes: Some(128 * MIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(96 * MIB),
        kv_max_bytes: Some(128 * MIB),
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let init_err = ElasticVmmLedger::new(bad_cfg).unwrap_err();
    assert!(matches!(init_err, PoolError::OutOfCapacity { .. }));

    // 2. While transient VRAM is borrowed, `reconcile()` MUST NOT grow `expert_cache` or `kv_cache`
    //    into the borrowed bytes!
    let cfg = VmmLedgerConfig {
        total_vmm_bytes: 100 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 40 * MIB,
        expert_cache_max_bytes: Some(100 * MIB),
        kv_min_bytes: 20 * MIB,
        kv_initial_bytes: Some(20 * MIB),
        kv_max_bytes: Some(60 * MIB),
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let mut ledger = ElasticVmmLedger::new(cfg).unwrap();
    let plan = ledger
        .plan_transient_borrow(&[TransientStateRequest {
            state_name: "vision_ws".into(),
            current_bytes: 0,
            target_bytes: 12 * MIB,
            reclaim_bytes: 0,
        }])
        .unwrap();
    assert_eq!(ledger.borrowed_transient_bytes(), 12 * MIB);
    assert_eq!(ledger.expert_mapped_bytes(), 68 * MIB);

    // Reconcile while borrowed: `expert_cache` MUST NOT reclaim the 12 MiB held by `vision_ws`!
    let mid_acts = ledger.reconcile(20 * MIB, 0).unwrap();
    assert!(mid_acts.is_empty(), "reconcile must not oversubscribe borrowed transient bytes: {mid_acts:?}");
    assert_eq!(ledger.expert_mapped_bytes(), 68 * MIB);

    // Growing KV while borrowed must keep `kv + expert + borrowed_transient <= total_aligned`!
    let grow_acts = ledger.reconcile(30 * MIB, 0).unwrap();
    assert!(!grow_acts.is_empty());
    assert!(
        ledger.kv_mapped_bytes() + ledger.expert_mapped_bytes() + ledger.borrowed_transient_bytes()
            <= ledger.effective_total_bytes()
    );
    // Attempting to exceed `total - expert_min - borrowed_transient` (100 - 40 - 12 = 48 MiB) must fail closed!
    assert!(matches!(ledger.reconcile(50 * MIB, 0), Err(PoolError::OutOfCapacity { .. })));

    // Reclaim transient borrow -> `borrowed_transient_bytes == 0` and budget restores cleanly.
    ledger.apply_transient_reclaim(&plan);
    assert_eq!(ledger.borrowed_transient_bytes(), 0);
    let _ = ledger.reconcile(20 * MIB, 0).unwrap();
    assert_eq!(ledger.expert_mapped_bytes(), 80 * MIB);
}

#[test]
fn radix_dram_evict_component_never_silently_flips_dram_to_nvme_and_slot_table_resizes() {
    let mut tree = RadixPrefixTree::new(16, 1024, default_anchor_map());
    let parent_toks: Vec<u32> = (1..=32).collect(); // 2 pages in Dram
    let mut dram_leaf = parent_toks.clone();
    dram_leaf.extend(100..116); // 1 page pure Dram leaf
    let mut nvme_leaf = parent_toks.clone();
    nvme_leaf.extend(200..216); // 1 page Nvme descendant

    let md = tree.insert_or_match(&dram_leaf, 100, StorageTier::Dram);
    let mn = tree.insert_or_match(&nvme_leaf, 200, StorageTier::Nvme);
    let p_node = tree.longest_prefix(&parent_toks).matched_node;
    assert_eq!(tree.node_tier(p_node), Some(StorageTier::Dram));

    let (comps, _) = tree.find_evictable_components(StorageTier::Dram);
    assert_eq!(comps.len(), 1);
    let reclaimed = tree.evict_component(&comps[0]);
    // Pure Dram leaf (1024 B) is deleted; shared Dram ancestor `p_node` MUST NOT be flipped to Nvme!
    assert_eq!(reclaimed, 1024);
    assert!(!tree.contains_node(md.leaf_node));
    assert!(tree.contains_node(mn.leaf_node));
    assert_eq!(tree.node_tier(p_node), Some(StorageTier::Dram));
    assert_eq!(tree.total_bytes_in_tier(StorageTier::Nvme).0, 1024);

    // SlotTable grow_capacity / shrink_capacity symmetry with PhysicalPageAllocator.
    let mut slots = SlotTable::new(2);
    assert_eq!(slots.allocate_slot("a").unwrap(), 1);
    assert_eq!(slots.allocate_slot("b").unwrap(), 2);
    slots.grow_capacity(4);
    assert_eq!(slots.max_slots(), 4);
    assert_eq!(slots.free_count(), 2);
    assert_eq!(slots.allocate_slot("c").unwrap(), 3);
    // Cannot shrink below active slot 3: fails closed without mutating max_slots.
    assert!(matches!(slots.shrink_capacity(2), Err(PoolError::OutOfCapacity { .. })));
    assert_eq!(slots.max_slots(), 4);
    // Release b (slot 2), compact c (3 -> 2), then shrink to 2 cleanly!
    assert_eq!(slots.release_slot("b"), Some(2));
    let moves = slots.plan_compaction_for_shrink(2).unwrap();
    assert_eq!(moves, vec![("c".to_string(), 3, 2)]);
    slots.apply_compaction(&moves).unwrap();
    slots.shrink_capacity(2).unwrap();
    assert_eq!(slots.max_slots(), 2);
    assert_eq!(slots.free_count(), 0);
}

#[test]
fn on_finish_tool_calls_emits_compaction_and_vmm_shrink_before_write_through() {
    // 4 pages per 2 MiB chunk (`page_tokens = 16`, `bytes_per_kv_token = 32_768` => 512 KiB/page).
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 32 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(32 * MIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(0),
        kv_max_bytes: Some(16 * MIB),
        kv_state_name: Some("kv_cache".into()),
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(0),
        gdn_max_bytes: Some(16 * MIB),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 32_768,
        page_tokens: 16,
        gdn_bytes_per_seq: 2 * MIB,
        max_resident_slots: 4,
        supports_device_state_demote: true,
        stop_idle_grace_ms: 0,
        tool_calls_ttl_ms: 20_000,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // Activate A (64 tokens -> pages [0, 1, 2, 3], slot 1) and B (32 tokens + 64 headroom -> pages [4..10], slot 2).
    let toks_a: Vec<u32> = (1..=64).collect();
    let toks_b: Vec<u32> = (1001..=1032).collect();
    pool.activate_session("A", &toks_a, 10).unwrap();
    pool.activate_session_with_headroom("B", &toks_b, 64, 20).unwrap();
    assert_eq!(pool.session_page_table("A").unwrap(), &[0, 1, 2, 3]);
    assert_eq!(pool.session_page_table("B").unwrap(), &[4, 5, 6, 7, 8, 9]);
    assert_eq!(pool.session_slot("B"), Some(2));
    assert_eq!(pool.vmm().kv_mapped_bytes(), 6 * MIB); // 12 pages

    // Finish A (Stop): frees [0, 1, 2, 3] and slot 1; KV shrinks 12 -> 8 pages (compacting [8, 9] -> [0, 1]),
    // GDN shrinks 3 -> 2 slots (compacting B slot 2 -> 1); B now holds [4, 5, 6, 7, 0, 1].
    let fin_a = pool.on_finish("A", FinishReason::Stop, 30).unwrap();
    let compact_slot_idx = fin_a
        .iter()
        .position(|a| matches!(a, PoolAction::CompactRecurrentSlots(m) if m == &vec![("B".to_string(), 2, 1)]));
    let shrink_gdn_idx = fin_a.iter().position(|a| {
        matches!(a, PoolAction::VmmResize(VmmResizeAction::ShrinkState { state_name, .. }) if state_name == "gdn_rec")
    });
    assert!(
        compact_slot_idx.is_some() && shrink_gdn_idx.is_some() && compact_slot_idx.unwrap() < shrink_gdn_idx.unwrap(),
        "CompactRecurrentSlots must precede ShrinkState(gdn_rec): {fin_a:?}"
    );
    assert_eq!(pool.session_slot("B"), Some(1));
    assert_eq!(pool.session_page_table("B").unwrap(), &[4, 5, 6, 7, 0, 1]);

    // Finish B with ToolCalls: trims headroom [6, 7, 0, 1] leaving B on [4, 5], shrinks KV 8 -> 4 pages
    // compacting [4, 5] -> [0, 1], and schedules async DRAM write-through strictly AFTER compaction & VMM shrink!
    let fin_b = pool.on_finish("B", FinishReason::ToolCalls, 40).unwrap();
    let compact_kv_idx = fin_b
        .iter()
        .position(|a| matches!(a, PoolAction::CompactKvPages(m) if m == &vec![(4, 0), (5, 1)]))
        .expect("expected CompactKvPages([(4, 0), (5, 1)])");
    let shrink_kv_idx = fin_b
        .iter()
        .position(|a| {
            matches!(
                a,
                PoolAction::VmmResize(VmmResizeAction::ShrinkState { state_name, target_bytes, .. })
                    if state_name == "kv_cache" && *target_bytes == 2 * MIB
            )
        })
        .expect("expected ShrinkState(kv_cache -> 2 MiB)");
    let wt_idx = fin_b
        .iter()
        .position(|a| matches!(a, PoolAction::ScheduleDramWriteThrough { session_id, .. } if session_id == "B"))
        .expect("expected ScheduleDramWriteThrough for B");
    assert!(
        compact_kv_idx < shrink_kv_idx && shrink_kv_idx < wt_idx,
        "CompactKvPages ({compact_kv_idx}) < ShrinkState(kv) ({shrink_kv_idx}) < ScheduleDramWriteThrough ({wt_idx}) required: {fin_b:?}"
    );
    assert_eq!(pool.session_page_table("B").unwrap(), &[0, 1]);
}

#[test]
fn activate_session_stale_prev_pages_across_vmm_compaction_prefix_hit_and_miss() {
    let make_pool = || {
        let vmm_cfg = VmmLedgerConfig {
            total_vmm_bytes: 16 * MIB,
            chunk_bytes: 2 * MIB,
            expert_cache_min_bytes: 4 * MIB,
            expert_cache_max_bytes: Some(16 * MIB),
            kv_min_bytes: 0,
            kv_initial_bytes: Some(2 * MIB),
            kv_max_bytes: Some(8 * MIB),
            kv_state_name: Some("kv_cache".into()),
            expert_cache_state_name: Some("expert_cache".into()),
            ..VmmLedgerConfig::default()
        };
        let lc_cfg = LifecycleConfig {
            bytes_per_kv_token: 32_768, // 512 KiB/page -> 4 pages per 2 MiB chunk
            page_tokens: 16,
            gdn_bytes_per_seq: 0,
            max_resident_slots: 4,
            supports_device_state_demote: true,
            stop_idle_grace_ms: 60_000, // Parks Stop in VramIdle
            ..LifecycleConfig::default()
        };
        SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap()
    };

    let toks_a: Vec<u32> = (1..=64).collect(); // 4 pages -> [0, 1, 2, 3]
    let toks_b_t1: Vec<u32> = (1001..=1032).collect(); // 2 pages -> [4, 5]

    // Case 1: Prefix-hit Turn 2 on B evicts unrelated VramIdle A [0..3], shrinks KV 8 -> 4 pages
    // compacting B's prev_pages [4, 5] -> [0, 1], then shares/reuses compacted [0, 1] without OOB error!
    {
        let mut pool = make_pool();
        pool.activate_session("A", &toks_a, 10).unwrap();
        pool.on_finish("A", FinishReason::Stop, 20).unwrap();
        pool.activate_session("B", &toks_b_t1, 30).unwrap();
        pool.on_finish("B", FinishReason::Stop, 40).unwrap();
        assert_eq!(pool.session_page_table("A").unwrap(), &[0, 1, 2, 3]);
        assert_eq!(pool.session_page_table("B").unwrap(), &[4, 5]);
        assert_eq!(pool.vmm().kv_mapped_bytes(), 4 * MIB);

        let mut toks_b_t2 = toks_b_t1.clone();
        toks_b_t2.extend(2001..=2016); // 48 tokens (3 pages) + 16 headroom = 4 pages
        let act = pool.activate_session_with_headroom("B", &toks_b_t2, 16, 50).expect("prefix-hit turn 2 must succeed");
        assert!(
            act.actions.iter().any(|a| matches!(a, PoolAction::CompactKvPages(m) if m == &vec![(4, 0), (5, 1)])),
            "expected compaction of B [4, 5] -> [0, 1]: {:?}",
            act.actions
        );
        assert_eq!(act.binding.page_table, vec![0, 1, 2, 3]);
        assert_eq!(pool.page_allocator().total_pages(), 4);
        assert_eq!(pool.page_allocator().allocated_pages(), 4);
        for pid in 0..4u32 {
            assert_eq!(pool.page_allocator().refcount(pid), 1, "page {pid} refcount must be exactly 1");
        }
    }

    // Case 2: Prefix-miss Turn 2 on B evicts unrelated VramIdle A [0..3], shrinks KV 8 -> 4 pages
    // compacting B's prev_pages [4, 5] -> [0, 1], then releases live [0, 1] cleanly with ZERO leaked pages!
    {
        let mut pool = make_pool();
        pool.activate_session("A", &toks_a, 10).unwrap();
        pool.on_finish("A", FinishReason::Stop, 20).unwrap();
        pool.activate_session("B", &toks_b_t1, 30).unwrap();
        pool.on_finish("B", FinishReason::Stop, 40).unwrap();
        assert_eq!(pool.session_page_table("A").unwrap(), &[0, 1, 2, 3]);
        assert_eq!(pool.session_page_table("B").unwrap(), &[4, 5]);

        let toks_b_miss: Vec<u32> = (9001..=9032).collect(); // 0 shared prefix with Turn 1 (2 pages)
        let act = pool.activate_session("B", &toks_b_miss, 50).expect("prefix-miss turn 2 must succeed");
        assert!(
            act.actions.iter().any(|a| matches!(a, PoolAction::CompactKvPages(m) if m == &vec![(4, 0), (5, 1)])),
            "expected compaction of B [4, 5] -> [0, 1]: {:?}",
            act.actions
        );
        assert_eq!(act.binding.page_table, vec![0, 1]);
        assert_eq!(pool.page_allocator().total_pages(), 4);
        assert_eq!(pool.page_allocator().allocated_pages(), 2, "compacted old pages must be released with zero leaks");
        assert_eq!(pool.page_allocator().free_pages(), 2);
        assert_eq!(pool.page_allocator().refcount(0), 1);
        assert_eq!(pool.page_allocator().refcount(1), 1);
        assert_eq!(pool.page_allocator().refcount(2), 0);
        assert_eq!(pool.page_allocator().refcount(3), 0);
    }
}

#[test]
fn resync_vmm_releases_unmapped_tail_pages_and_drop_failed_spill_and_reserved_rollback() {
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 16 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(16 * MIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(8 * MIB),
        kv_state_name: Some("kv_cache".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 32_768, // 512 KiB/page -> 4 pages per 2 MiB chunk
        page_tokens: 16,
        gdn_bytes_per_seq: 0,
        max_resident_slots: 4,
        supports_device_state_demote: true,
        dram_budget_bytes: 1,
        has_spill_arena: true,
        spill_policy: SpillPolicy::Always,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    // 1. Mid-decode `GrowState(kv)` failure: `resync_vmm_active_bytes` releases unmapped tail pages
    //    (>= target_pages) BEFORE shrinking `page_allocator` capacity so shrink_capacity succeeds!
    let toks_64: Vec<u32> = (1..=64).collect();
    pool.activate_session("s1", &toks_64, 10).unwrap();
    assert_eq!(pool.page_allocator().total_pages(), 4);
    assert_eq!(pool.session_page_table("s1").unwrap(), &[0, 1, 2, 3]);

    let grow_acts = pool.ensure_session_kv_capacity("s1", 65, 20).unwrap();
    assert!(grow_acts.iter().any(|a| matches!(
        a,
        PoolAction::VmmResize(VmmResizeAction::GrowState { state_name, target_bytes, .. })
            if state_name == "kv_cache" && *target_bytes == 4 * MIB
    )));
    assert_eq!(pool.page_allocator().total_pages(), 8);
    assert_eq!(pool.session_page_table("s1").unwrap(), &[0, 1, 2, 3, 4]);

    // Simulate GPU GrowState(kv) failing (actual GPU kv_active remains 2 MiB = 4 pages).
    pool.resync_vmm_active_bytes(2 * MIB, 0, 14 * MIB);
    assert_eq!(pool.page_allocator().total_pages(), 4, "page_allocator must shrink back to live GPU mapping");
    assert_eq!(pool.page_allocator().allocated_pages(), 4);
    assert_eq!(pool.session_page_table("s1").unwrap(), &[0, 1, 2, 3]);

    // 2. `resync_reserved_vram_bytes` rolls back reservation cleanly after a failed ShrinkState.
    let _ = pool.set_reserved_vram_bytes(4 * MIB, 30).unwrap();
    assert_eq!(pool.vmm().reserved_vram_bytes(), 4 * MIB);
    pool.resync_reserved_vram_bytes(0);
    assert_eq!(pool.vmm().reserved_vram_bytes(), 0);
    assert_eq!(pool.vmm().effective_total_bytes(), 16 * MIB);

    // 3. `drop_failed_spill_session` removes a session stuck in `NvmeSpilled` and evicts its exclusive
    //    NVMe Radix nodes while leaving non-NVMe sessions untouched.
    let fin = pool.on_finish("s1", FinishReason::Stop, 40).unwrap();
    assert!(fin.iter().any(|a| matches!(a, PoolAction::SpillToNvme { session_id, .. } if session_id == "s1")));
    assert!(matches!(pool.session("s1").unwrap().state, SessionState::NvmeSpilled { .. }));
    let cleanup = pool.drop_failed_spill_session("s1");
    assert!(cleanup.iter().any(|a| matches!(a, PoolAction::DropColdSession { session_id, .. } if session_id == "s1")));
    assert!(pool.session("s1").is_none());
    assert_eq!(pool.radix().longest_prefix(&toks_64).matched_tokens, 0);
    assert!(pool.drop_failed_spill_session("s1").is_empty());
}

#[test]
fn evict_radix_components_unbinds_demoted_vram_idle_and_protects_cold_donor_chain() {
    // Part A: When `evict_radix_components(StorageTier::Vram, ...)` demotes a shared node from
    // Vram -> Dram (because a colder DramCold descendant exists), any unpinned `VramIdle` session
    // sitting on that node MUST unbind its VRAM slot & KV pages and transition cleanly to `DramCold`
    // (emitting `DemoteToDram` when `supports_device_state_demote == true`, or freeing pages without
    // emitting `DemoteToDram` when `supports_device_state_demote == false`).
    for supports_demote in [true, false] {
        let mut pool = SessionPoolManager::new(
            test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB),
            LifecycleConfig {
                bytes_per_kv_token: 4096,
                page_tokens: 16,
                gdn_bytes_per_seq: 64 * MIB,
                max_resident_slots: 4,
                supports_device_state_demote: true,
                stop_idle_grace_ms: 60_000,
                ..Default::default()
            },
        )
        .unwrap();

        let shared_p: Vec<u32> = (1..=16_384).collect(); // 64 MiB (1024 pages)
        let mut dram_child = shared_p.clone();
        dram_child.extend(50_000..66_384);

        pool.activate_session("s_vram", &shared_p, 100).unwrap();
        pool.activate_session("s_dram", &dram_child, 110).unwrap();
        pool.on_tab_blur("s_dram", 120).unwrap(); // s_dram -> DramCold; shared_p stays Vram (pinned by s_vram)
        pool.set_supports_device_state_demote(supports_demote);
        pool.on_finish("s_vram", FinishReason::Stop, 130).unwrap(); // s_vram -> VramIdle (unpinned!)
        assert!(matches!(pool.session("s_vram").unwrap().state, SessionState::VramIdle { .. }));
        assert!(pool.session_slot("s_vram").is_some());
        assert!(!pool.session_page_table("s_vram").unwrap().is_empty());

        let ev = pool.evict_radix_components(StorageTier::Vram, 64 * MIB);
        assert!(!ev.is_empty());
        assert!(pool.session("s_dram").is_some(), "DramCold descendant MUST survive Vram eviction");
        let sv = pool.session("s_vram").expect("s_vram must transition to DramCold, not vanish");
        assert!(
            matches!(sv.state, SessionState::DramCold { .. }),
            "s_vram must transition to DramCold when leaf is demoted (supports_demote={supports_demote}): {:?}",
            sv.state
        );
        assert_eq!(sv.slot_id, None, "demoted VramIdle session must release VRAM slot");
        assert!(sv.page_table.is_empty(), "demoted VramIdle session must release VRAM KV pages");
        assert_eq!(pool.page_allocator().allocated_pages(), 0, "all physical KV pages must be freed");
        assert_eq!(pool.slot_table().slot_of("s_vram"), None);
        assert_eq!(pool.live_vram_usage(), (0, 0));
        let emitted_demote =
            ev.iter().any(|a| matches!(a, PoolAction::DemoteToDram { session_id, .. } if session_id == "s_vram"));
        assert_eq!(
            emitted_demote, supports_demote,
            "DemoteToDram emission must match supports_device_state_demote={supports_demote}: {ev:?}"
        );
    }

    // Part B: `enforce_dram_budget_excluding` & `evict_radix_components_excluding` MUST protect
    // `protected_sid`'s leaf and ancestor chain from being evicted during cold-donor promotion!
    // Setup: 32 KiB/page (`page_tokens = 16`, `bytes_per_kv_token = 2048`), `dram_budget_bytes = 90 KiB`,
    // `SpillPolicy::Always` + `has_spill_arena = true`.
    // 1. `idle_v` holds `P (32 KiB) + mid (32 KiB) + tail_v (64 KiB)` in VRAM.
    // 2. `donor` holds `P + mid + tail_d (64 KiB)`, blurred to `DramCold`: only `tail_d` (64 KiB <= 90 KiB)
    //    is in Dram while `P + mid` stay in VRAM (held by `idle_v`).
    // 3. `idle_v` finishes -> `VramIdle`.
    // 4. `child` activates with `P` + preferred cold donor `"donor"` under VRAM pressure that demotes `idle_v`
    //    to `DramCold` (moving `mid (32 KiB) + tail_v (64 KiB)` to Dram => total Dram = 160 KiB > 90 KiB).
    //    `enforce_dram_budget_excluding(..., Some("donor"))` spills `idle_v`'s exclusive `tail_v` to NVMe,
    //    leaving `mid (32 KiB) + tail_d (64 KiB) = 96 KiB > 90 KiB`, hitting `evict_radix_components(Dram)`!
    //    `"donor"`'s leaf `tail_d` AND ancestor `mid` MUST remain protected with ZERO `DropColdSession("donor")`!
    let vmm_cfg = VmmLedgerConfig {
        total_vmm_bytes: 8 * MIB,
        chunk_bytes: 2 * MIB,
        expert_cache_min_bytes: 4 * MIB,
        expert_cache_max_bytes: Some(8 * MIB),
        kv_min_bytes: 0,
        kv_initial_bytes: Some(2 * MIB),
        kv_max_bytes: Some(4 * MIB),
        kv_state_name: Some("kv_cache".into()),
        gdn_min_bytes: 0,
        gdn_initial_bytes: Some(0),
        gdn_max_bytes: Some(4 * MIB),
        gdn_state_name: Some("gdn_rec".into()),
        expert_cache_state_name: Some("expert_cache".into()),
        ..VmmLedgerConfig::default()
    };
    let lc_cfg = LifecycleConfig {
        bytes_per_kv_token: 2048, // 32 KiB/page
        page_tokens: 16,
        gdn_bytes_per_seq: 0,
        max_resident_slots: 2,
        supports_device_state_demote: true,
        stop_idle_grace_ms: 60_000,
        dram_budget_bytes: 90 * 1024,
        has_spill_arena: true,
        spill_policy: SpillPolicy::Always,
        ..LifecycleConfig::default()
    };
    let mut pool = SessionPoolManager::new(vmm_cfg, lc_cfg).unwrap();

    let p_toks: Vec<u32> = (1..=16).collect(); // 32 KiB
    let mut mid_toks = p_toks.clone();
    mid_toks.extend(101..=116); // +32 KiB
    let mut idle_v_toks = mid_toks.clone();
    idle_v_toks.extend(201..=232); // +64 KiB
    let mut donor_toks = mid_toks.clone();
    donor_toks.extend(301..=332); // +64 KiB

    pool.activate_session("idle_v", &idle_v_toks, 10).unwrap();
    pool.activate_session("donor", &donor_toks, 20).unwrap();
    pool.on_tab_blur("donor", 30).unwrap(); // Only tail_d (64 KiB <= 90 KiB) moves to Dram!
    pool.on_finish("idle_v", FinishReason::Stop, 40).unwrap(); // idle_v -> VramIdle
    assert_eq!(pool.live_dram_usage(), 64 * 1024);

    // Activate `child` with preferred cold donor `"donor"` + enough headroom to require demoting `idle_v`
    // (exceeds 2 MiB chunk? Use `max_resident_slots: 2` + a 2nd active session `blocker` to force slot
    // reclamation of `idle_v`, or activate `child` directly!).
    let mut blocker_toks: Vec<u32> = (5001..=5016).collect();
    blocker_toks.push(5017);
    pool.activate_session("blocker", &blocker_toks, 45).unwrap(); // Occupies slot 2; idle_v holds slot 1!

    let mut child_keys: Vec<PrefixKey> = p_toks.iter().copied().map(PrefixKey::text).collect();
    child_keys.push(PrefixKey::text(9999));
    // Slot table has max_resident_slots = 2 (idle_v=1, blocker=2) -> activating `child` MUST reclaim `idle_v`
    // (demoting `mid (32 KiB) + tail_v (64 KiB)` to Dram -> 160 KiB > 90 KiB!), spilling `idle_v`'s tail_v
    // to NVMe and leaving `mid + tail_d = 96 KiB > 90 KiB`, exercising `evict_radix_components(Dram)`!
    let act_child = pool
        .activate_session_keys_for_prefill_with_reusable_and_donor(
            "child",
            &child_keys,
            0,
            Some(p_toks.len()),
            Some("donor"),
            50,
        )
        .expect("child activation with protected cold donor must succeed");

    assert!(
        act_child
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::PromoteFromDram { session_id, .. } if session_id == "child")),
        "expected PromoteFromDram for child: {:?}",
        act_child.actions
    );
    assert!(
        !act_child
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::DropColdSession { session_id, .. } if session_id == "donor")),
        "protected cold donor MUST NOT be dropped by enforce_dram_budget_excluding / evict_radix_components: {:?}",
        act_child.actions
    );
    assert!(
        !act_child
            .actions
            .iter()
            .any(|a| matches!(a, PoolAction::SpillToNvme { session_id, .. } if session_id == "donor")),
        "protected DramCold donor MUST NOT be spilled to NVMe during promotion: {:?}",
        act_child.actions
    );
    let donor_entry = pool.session("donor").expect("protected cold donor must remain tracked in pool");
    assert!(
        matches!(donor_entry.state, SessionState::DramCold { .. }),
        "protected DramCold donor must stay DramCold across activation: {:?}",
        donor_entry.state
    );
    assert!(pool.radix().contains_node(donor_entry.leaf_node), "donor leaf node must remain intact in Radix");
    assert_eq!(pool.radix().longest_prefix(&donor_toks).matched_tokens, donor_toks.len());

    // Also verify direct `evict_radix_components_excluding(StorageTier::Dram, ..., Some("donor"))`
    // protects `donor`'s leaf and ancestor chain while still evicting unprotected sibling subtrees!
    let mut unprot_pool = SessionPoolManager::new(
        test_vmm_cfg(16 * GIB, 64 * MIB, 4 * GIB),
        LifecycleConfig {
            bytes_per_kv_token: 4096,
            page_tokens: 16,
            gdn_bytes_per_seq: 0,
            supports_device_state_demote: true,
            ..Default::default()
        },
    )
    .unwrap();
    let shared: Vec<u32> = (1..=16_384).collect();
    let mut a_toks = shared.clone();
    a_toks.extend(40_000..48_192);
    let mut b_toks = shared.clone();
    b_toks.extend(60_000..68_192);
    unprot_pool.activate_session("donor_a", &a_toks, 10).unwrap();
    unprot_pool.on_finish("donor_a", FinishReason::Stop, 20).unwrap();
    unprot_pool.activate_session("other_b", &b_toks, 30).unwrap();
    unprot_pool.on_finish("other_b", FinishReason::Stop, 40).unwrap();

    let ev_dram = unprot_pool.evict_radix_components_excluding(StorageTier::Dram, 256 * MIB, Some("donor_a"));
    assert!(
        ev_dram.iter().any(|a| matches!(a, PoolAction::DropColdSession { session_id, .. } if session_id == "other_b")),
        "unprotected sibling other_b should be evicted: {ev_dram:?}"
    );
    assert!(
        !ev_dram.iter().any(|a| matches!(a, PoolAction::DropColdSession { session_id, .. } if session_id == "donor_a")),
        "protected donor_a must NOT be evicted: {ev_dram:?}"
    );
    assert!(unprot_pool.session("donor_a").is_some());
    assert_eq!(unprot_pool.radix().longest_prefix(&a_toks).matched_tokens, a_toks.len());
}
