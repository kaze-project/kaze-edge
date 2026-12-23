#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use kaze_edge_trace::*;

static TRACE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let id = TRACE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("kaze-edge-trace-{tag}-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn lock_free_spsc_ring_preserves_order_and_drops_without_blocking_when_full() {
    let (mut prod, mut cons) = StepTraceRing::with_capacity(16);
    assert_eq!(prod.capacity(), 16);
    assert_eq!(cons.capacity(), 16);

    for i in 0..20i64 {
        let mut r = StepTraceRow { seq: i, kv: i * 16, graph: (i % 2) == 0, accept_len: 3, ..Default::default() };
        (r.program, r.program_len) = copy_str_truncated("decode");
        (r.shape, r.shape_len) = copy_str_truncated("rows=1,seqs=1");
        (r.vars, r.vars_len) = copy_str_truncated("tokens=1,seqs=1");
        let pushed = prod.try_push(&r);
        assert_eq!(pushed, i < 16);
    }
    assert_eq!(prod.dropped(), 4);
    assert_eq!(cons.dropped(), 4);

    for expected in 0..16i64 {
        let popped = cons.try_pop().expect("row available");
        assert_eq!(popped.seq, expected);
        assert_eq!(popped.kv, expected * 16);
        assert_eq!(popped.graph, (expected % 2) == 0);
        assert_eq!(popped.program_str(), "decode");
        assert_eq!(popped.shape_str(), "rows=1,seqs=1");
        assert_eq!(popped.vars_str(), "tokens=1,seqs=1");
        assert_eq!(popped.accept_len, 3);
    }
    assert!(cons.try_pop().is_none());
}

#[test]
fn parquet_v1_roundtrip_steps_spans_metadata_and_quarter_hour_paths() {
    let dir = temp_dir("parquet-rt");
    let meta = TraceFileMetadata {
        model: "test-edge-model".into(),
        manifest_sha256: "a".repeat(64),
        version: "0.1.0".into(),
        clock_offset_ns: 1_700_000_000_000_000_000,
        extra: Default::default(),
    };
    let rows = vec![
        StepRecord {
            seq: 0,
            program: "prefill".into(),
            shape: "rows=256,seqs=1".into(),
            vars: "max_ctx=2048,seqs=1,tokens=256".into(),
            kv: 256,
            graph: false,
            start_ns: 1_700_000_000_000_000_100,
            end_ns: 1_700_000_000_005_000_100,
            accept_len: 0,
            accepted_total: 0,
            accept_lengths: String::new(),
            vmm_kv_mib: 64.0,
            vmm_expert_mib: 1024.0,
            expert_cache_hit_permille: 875,
            pcie_h2d_bytes: 1_048_576,
            nvme_read_bytes: 0,
        },
        StepRecord {
            seq: 1,
            program: "decode".into(),
            shape: "rows=1,seqs=2".into(),
            vars: "max_ctx=4096,seqs=2,tokens=2".into(),
            kv: 1024,
            graph: true,
            start_ns: 1_700_000_000_006_000_000,
            end_ns: 1_700_000_000_006_800_000,
            accept_len: 3,
            accepted_total: 0,
            accept_lengths: String::new(),
            vmm_kv_mib: 128.5,
            vmm_expert_mib: 960.0,
            expert_cache_hit_permille: 940,
            pcie_h2d_bytes: 65_536,
            nvme_read_bytes: 16_384,
        },
    ];

    // Verify UTC date/time path formatting (`date=YYYY-MM-DD/rank=0/HHMMSS.steps.parquet`).
    assert_eq!(utc_components_from_unix_secs(0), (1970, 1, 1, 0, 0, 0));
    assert_eq!(utc_components_from_unix_secs(1_700_000_000), (2023, 11, 14, 22, 13, 20));
    let steps_path = format_rotated_parquet_path(&dir, 0, 1_700_000_000, "steps.parquet");
    assert!(steps_path.ends_with("date=2023-11-14/rank=0/221320.steps.parquet"));

    write_steps_parquet(&steps_path, &rows, &meta).expect("write steps.parquet");
    assert!(!Path::new(&format!("{}.part", steps_path.display())).exists(), ".part must be atomically renamed");
    let (got_meta, got_rows) = read_steps_parquet(&steps_path).expect("read steps.parquet");
    assert_eq!(got_meta, meta);
    assert_eq!(got_rows, rows);

    let spans_path = format_rotated_parquet_path(&dir, 0, 1_700_000_000, "spans.parquet");
    let spans = vec![
        SpanRecord {
            seq: 1,
            engine: "cpu".into(),
            name: "decode".into(),
            start_ns: 100,
            end_ns: 500,
            bytes: 0,
            count: 4,
        },
        SpanRecord {
            seq: 1,
            engine: "dma".into(),
            name: "decode".into(),
            start_ns: 100,
            end_ns: 300,
            bytes: 65_536,
            count: 1,
        },
    ];
    write_spans_parquet(&spans_path, &spans, &meta).expect("write spans.parquet");
    let (span_meta, got_spans) = read_spans_parquet(&spans_path).expect("read spans.parquet");
    assert_eq!(span_meta.manifest_sha256, meta.manifest_sha256);
    assert_eq!(got_spans, spans);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn online_trace_session_rotates_and_workload_compiler_verifies_sha_and_sorts_monotonically() {
    let dir = temp_dir("workload-compile");
    let trace_dir = dir.join("traces");
    let sha_dummy = "0".repeat(64);
    let manifest_json = serde_json::json!({
        "schema_version": "edge-1",
        "model": "trace-workload-test",
        "constants": { "VOCAB": 64 },
        "vars": {
            "tokens": { "role": "total_tokens", "max": 256, "graph_mode": "dynamic" },
            "seqs": { "role": "num_seqs", "max": 4, "graph_mode": "bucket", "buckets": [1, 2, 4] },
            "max_ctx": { "role": "max_context", "max": 8192, "graph_mode": "bucket", "buckets": [512, 2048, 8192] }
        },
        "arenas": { "vram": { "tier": "vram_static" } },
        "buffers": {
            "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["tokens"] },
            "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["tokens"] },
            "in_seq": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["seqs"] },
            "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["tokens", "VOCAB"] }
        },
        "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha_dummy } },
        "ops": {
            "op_step": {
                "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "u32"],
                "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
        },
        "programs": {
            "prefill": {
                "graph": false,
                "step": { "max_seqs": 4, "tokens_per_seq": "var" },
                "calls": [{ "op": "op_step", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seq" }, { "buf": "out_logits" }, { "var": "max_ctx" }] }]
            },
            "decode": {
                "graph": true,
                "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                "calls": [{ "op": "op_step", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seq" }, { "buf": "out_logits" }, { "var": "max_ctx" }] }]
            },
            "spec": {
                "graph": true,
                "step": { "max_seqs": 4, "tokens_per_seq": 4 },
                "calls": [{ "op": "op_step", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seq" }, { "buf": "out_logits" }, { "var": "max_ctx" }] }]
            }
        }
    });
    let manifest_path = dir.join("manifest.json");
    let manifest_bytes = serde_json::to_vec_pretty(&manifest_json).unwrap();
    std::fs::write(&manifest_path, &manifest_bytes).unwrap();
    let manifest_sha = kaze_edge_manifest::sha256_hex(&manifest_bytes);

    // Emit deliberately NON-MONOTONIC trace steps (large context*seqs first, small last) + 1 unknown program.
    let mut cfg = TraceWriterConfig::new(trace_dir.clone(), "trace-workload-test".into(), manifest_sha.clone());
    cfg.record_spans = true;
    let session = OnlineTraceSession::start(cfg).expect("start online trace session");

    let push = |prog: &str, shape: &str, kv: i64, pcie: i64| {
        let mut row = StepTraceRow {
            kv,
            graph: prog == "decode",
            start_ns: session.mono_now_ns(),
            end_ns: session.mono_now_ns() + 500_000,
            accept_len: 1,
            vmm_kv_mib: 64.0,
            vmm_expert_mib: 512.0,
            expert_cache_hit_permille: 900,
            pcie_h2d_bytes: pcie,
            cpu_dispatches: 2,
            cpu_worker_ms: 0.25,
            dma_ms: 0.1,
            ..Default::default()
        };
        (row.program, row.program_len) = copy_str_truncated(prog);
        (row.shape, row.shape_len) = copy_str_truncated(shape);
        assert!(session.push_step(row, true));
    };

    // Out-of-order footprints: 8192*2=16384, 512*1=512, 2048*2=4096, 2048*1=2048
    push("decode", "rows=1,seqs=2", 7500, 4096);
    push("decode", "seqs=2,rows=1", 7900, 4096); // different shape string order -> canonicalizes to SAME bucket!
    push("prefill", "rows=128,seqs=1", 400, 8192);
    push("decode", "rows=1,seqs=2", 1800, 2048);
    push("decode", "rows=1,seqs=1", 1900, 1024);
    push("unknown_prog", "rows=1,seqs=1", 100, 0); // dropped

    let rotated_path = session.rotate_now().expect("manual rotate_now");
    assert!(Path::new(&rotated_path).is_file());
    // Rotating twice in the same second MUST succeed with distinct atomically-claimed filenames!
    let rotated_path_2 = session.rotate_now().expect("second rotate_now same second");
    assert!(Path::new(&rotated_path_2).is_file());
    assert_ne!(rotated_path, rotated_path_2);
    assert_eq!(session.flush_errors(), 0);
    session.shutdown();

    let out_toml = dir.join("workloads/serve.toml");
    let rep = compile_trace_to_workload(&manifest_path, &trace_dir, &out_toml).expect("compile workload");
    assert!(rep.pass);
    assert_eq!(rep.steps, 6);
    assert_eq!(rep.buckets, 4);
    assert_eq!(rep.dropped, 1);
    assert!(rep.fidelity_pct > 50.0 && rep.fidelity_pct <= 100.0);
    assert!(!rep.worst_bucket.is_empty());

    // Verify emitted `[[scenarios]]` is STRICTLY monotonically non-decreasing in `context * seqs`!
    let wl_text = std::fs::read_to_string(&out_toml).expect("read serve.toml");
    let wl: toml::Value = toml::from_str(&wl_text).expect("parse serve.toml");
    let scs = wl["scenarios"].as_array().expect("scenarios array");
    assert_eq!(scs.len(), 4);
    let footprints: Vec<i64> =
        scs.iter().map(|sc| sc["context"].as_integer().unwrap() * sc["seqs"].as_integer().unwrap()).collect();
    assert_eq!(footprints, vec![512, 2048, 4096, 16384], "must be monotonically sorted: {footprints:?}");

    let unused = WorkloadCompileOptions { mean_accept_length: Some(2.0), ..Default::default() };
    assert!(compile_trace_to_workload_with_options(&manifest_path, &trace_dir, &out_toml, unused)
        .unwrap_err()
        .contains("no speculative steps"));
    assert_eq!(std::fs::read_to_string(&out_toml).unwrap(), wl_text);

    // A legacy rounded B>1 mean cannot recover the actual total. A missing or short
    // fixture must leave the last usable workload untouched.
    let cfg = TraceWriterConfig::new(trace_dir.clone(), "trace-workload-test".into(), manifest_sha.clone());
    let session = OnlineTraceSession::start(cfg).unwrap();
    let mut row = StepTraceRow { kv: 500, accept_len: 2, ..Default::default() };
    (row.program, row.program_len) = copy_str_truncated("spec");
    (row.shape, row.shape_len) = copy_str_truncated("rows=4,seqs=2");
    assert!(session.push_step(row, true));
    session.rotate_now().unwrap();
    session.shutdown();
    assert!(compile_trace_to_workload(&manifest_path, &trace_dir, &out_toml).unwrap_err().contains("--spec-tokens"));
    let ids = vec![7u32; 512];
    let compile = |tokens: &[u32]| {
        compile_trace_to_workload_with_options(
            &manifest_path,
            &trace_dir,
            &out_toml,
            WorkloadCompileOptions { spec_tokens: Some(tokens), ..Default::default() },
        )
    };
    assert!(compile(&ids[..507]).unwrap_err().contains("508"));
    assert_eq!(std::fs::read_to_string(&out_toml).unwrap(), wl_text);
    compile(&ids).unwrap();
    let bound: toml::Value = toml::from_str(&std::fs::read_to_string(&out_toml).unwrap()).unwrap();
    let scs = bound["scenarios"].as_array().unwrap();
    let spec = scs.iter().find(|s| s["phase"].as_str() == Some("spec_decode")).unwrap();
    assert_eq!(spec["tokens"].as_array().unwrap().len(), 508);
    assert_eq!(scs.iter().filter(|s| s.get("tokens").is_some()).count(), 1);

    assert_eq!(spec["acceptance"].as_str(), Some("natural"));

    let exact_dir = dir.join("exact");
    let cfg = TraceWriterConfig::new(exact_dir.clone(), "test".into(), manifest_sha.clone());
    let session = OnlineTraceSession::start(cfg).unwrap();
    row.accepted_total = 5;
    row.accept_lengths[..2].copy_from_slice(&[4, 1]);
    assert!(session.push_step(row, true));
    session.rotate_now().unwrap();
    session.shutdown();
    let replay = |opts: WorkloadCompileOptions<'_>| {
        compile_trace_to_workload_with_options(&manifest_path, &exact_dir, &out_toml, opts)?;
        let text = std::fs::read_to_string(&out_toml).unwrap();
        let doc: toml::Value = toml::from_str(&text).unwrap();
        Ok::<_, String>(doc["scenarios"][0].clone())
    };
    let forced = replay(Default::default()).unwrap();
    assert_eq!(forced["acceptance"].as_str(), Some("forced"));
    assert!(forced.get("tokens").is_none());
    let p = forced["accept_length_probs"].as_array().unwrap();
    assert_eq!(p.iter().map(|v| v.as_float().unwrap()).collect::<Vec<_>>(), [0.5, 0.0, 0.0, 0.5]);
    let mean = replay(WorkloadCompileOptions {
        mean_accept_length: Some(2.75),
        acceptance_seed: Some(7),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(mean["mean_accept_length"].as_float(), Some(2.75));
    assert_eq!(mean["acceptance_seed"].as_integer(), Some(7));
    let raw = replay(WorkloadCompileOptions { spec_acceptance: Some(SpecAcceptance::RawVerify), ..Default::default() })
        .unwrap();
    assert_eq!(raw["acceptance"].as_str(), Some("raw_verify"));
    assert!(raw.get("accept_length_probs").is_none());
    let before = std::fs::read(&out_toml).unwrap();
    for opts in [
        WorkloadCompileOptions { mean_accept_length: Some(5.0), ..Default::default() },
        WorkloadCompileOptions { accept_length_probs: Some(&[1.0]), ..Default::default() },
        WorkloadCompileOptions { spec_acceptance: Some(SpecAcceptance::Natural), ..Default::default() },
        WorkloadCompileOptions { spec_tokens: Some(&ids), acceptance_seed: Some(42), ..Default::default() },
    ] {
        assert!(replay(opts).is_err());
        assert_eq!(before, std::fs::read(&out_toml).unwrap());
    }

    // Fail closed when target manifest SHA-256 differs from trace metadata!
    let other_manifest = dir.join("other_manifest.json");
    let mut altered = manifest_json.clone();
    altered["model"] = serde_json::json!("different-model");
    std::fs::write(&other_manifest, serde_json::to_vec_pretty(&altered).unwrap()).unwrap();
    let err = compile_trace_to_workload(&other_manifest, &trace_dir, &out_toml)
        .expect_err("mismatched manifest_sha256 must fail closed");
    assert!(err.contains("manifest_sha256 mismatch"), "unexpected err: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn workload_compiler_clamps_overlimit_rows_seqs_and_kv_to_manifest_bounds() {
    let dir = temp_dir("workload-clamp");
    let manifest_path = dir.join("manifest.json");
    let trace_dir = dir.join("traces");
    std::fs::create_dir_all(&trace_dir).expect("mkdir");
    let sha_dummy = "a".repeat(64);

    let manifest_json = serde_json::json!({
        "schema_version": "edge-1",
        "model": "trace-clamp-test",
        "constants": { "VOCAB": 16 },
        "vars": {
            "tokens": { "role": "total_tokens", "max": 512, "graph_mode": "dynamic" },
            "seqs": { "role": "num_seqs", "max": 2, "graph_mode": "bucket", "buckets": [1, 2] },
            "max_ctx": { "role": "max_context", "max": 2048, "graph_mode": "bucket", "buckets": [256, 1024, 2048] }
        },
        "arenas": { "vram": { "tier": "vram_static" } },
        "buffers": {
            "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["tokens"] },
            "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["tokens"] },
            "in_seq": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["seqs"] },
            "logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["tokens", "VOCAB"] }
        },
        "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": sha_dummy } },
        "ops": {
            "op": {
                "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "u32"],
                "impl": { "launches": [{ "module": "m", "entry": "e", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
        },
        "programs": {
            "prefill": {
                "graph": false,
                "step": { "max_seqs": 2, "tokens_per_seq": "var" },
                "calls": [{ "op": "op", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seq" }, { "buf": "logits" }, { "var": "max_ctx" }] }]
            },
            "decode": {
                "graph": true,
                "step": { "max_seqs": 2, "tokens_per_seq": 1 },
                "calls": [{ "op": "op", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seq" }, { "buf": "logits" }, { "var": "max_ctx" }] }]
            }
        }
    });
    let raw = serde_json::to_vec_pretty(&manifest_json).unwrap();
    std::fs::write(&manifest_path, &raw).unwrap();
    let manifest_sha = kaze_edge_manifest::sha256_hex(&raw);
    let meta = TraceFileMetadata {
        model: "trace-clamp-test".into(),
        manifest_sha256: manifest_sha,
        version: "0.1.0".into(),
        clock_offset_ns: 1_700_000_000_000_000_000,
        extra: Default::default(),
    };
    let records = vec![
        StepRecord {
            seq: 0,
            program: "prefill".into(),
            shape: "rows=1024,seqs=4".into(),
            vars: String::new(),
            kv: 9999,
            graph: false,
            start_ns: 1000,
            end_ns: 2000,
            accept_len: 0,
            accepted_total: 0,
            accept_lengths: String::new(),
            vmm_kv_mib: 0.0,
            vmm_expert_mib: 0.0,
            expert_cache_hit_permille: 0,
            pcie_h2d_bytes: 0,
            nvme_read_bytes: 0,
        },
        StepRecord {
            seq: 1,
            program: "decode".into(),
            shape: "rows=8,seqs=8".into(),
            vars: String::new(),
            kv: 2048,
            graph: true,
            start_ns: 2000,
            end_ns: 3000,
            accept_len: 1,
            accepted_total: 0,
            accept_lengths: String::new(),
            vmm_kv_mib: 0.0,
            vmm_expert_mib: 0.0,
            expert_cache_hit_permille: 0,
            pcie_h2d_bytes: 0,
            nvme_read_bytes: 0,
        },
    ];
    write_steps_parquet(&trace_dir.join("clamp.steps.parquet"), &records, &meta).unwrap();
    write_steps_parquet(&trace_dir.join("empty.steps.parquet"), &[], &meta).unwrap();

    let out_toml = dir.join("serve.toml");
    let rep = compile_trace_to_workload(&manifest_path, &trace_dir, &out_toml).expect("compile workload");
    assert!(rep.pass);
    assert_eq!(rep.steps, 2);
    assert_eq!(rep.buckets, 2);
    // Clamped steps must be reflected in BOTH `dropped` AND penalized `fidelity_pct` (never 100%!).
    assert_eq!(rep.dropped, 2, "both over-limit clamped steps must be accounted in dropped");
    assert!(rep.fidelity_pct < 20.0, "heavily clamped steps must report low fidelity_pct, got {}", rep.fidelity_pct);
    let wl: toml::Value = toml::from_str(&std::fs::read_to_string(&out_toml).unwrap()).unwrap();
    for sc in wl["scenarios"].as_array().unwrap() {
        let ctx = sc["context"].as_integer().unwrap();
        let seqs = sc["seqs"].as_integer().unwrap();
        let rows = sc["rows"].as_integer().unwrap();
        assert!((1..=2048).contains(&ctx), "context must be clamped <= max_context: {sc}");
        assert!((1..=2).contains(&seqs), "seqs must be clamped <= max_seqs: {sc}");
        assert!(rows * seqs <= 512, "rows * seqs must be clamped <= max_total_tokens: {sc}");
        assert!(rows <= ctx, "rows must be <= context: {sc}");
        if sc["phase"].as_str() == Some("decode") {
            assert_eq!(rows, 1, "decode fixed tokens_per_seq=1 must pin rows=1: {sc}");
        }
    }

    // Single-sequence manifest (NO `VarRole::NumSeqs` declared) must clamp `seqs` to 1.
    let single_manifest_path = dir.join("single_seq_manifest.json");
    let single_trace_dir = dir.join("single_traces");
    std::fs::create_dir_all(&single_trace_dir).expect("mkdir");
    let single_json = serde_json::json!({
        "schema_version": "edge-1",
        "model": "trace-single-seq",
        "constants": { "VOCAB": 16 },
        "vars": {
            "tokens": { "role": "total_tokens", "max": 256, "graph_mode": "dynamic" }
        },
        "arenas": { "vram": { "tier": "vram_static" } },
        "buffers": {
            "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["tokens"] },
            "logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["tokens", "VOCAB"] }
        },
        "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": sha_dummy } },
        "ops": {
            "op": {
                "params": ["in buffer<i32>", "out buffer<f32>"],
                "impl": { "launches": [{ "module": "m", "entry": "e", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
        },
        "programs": {
            "decode-v1\"quoted": {
                "graph": false,
                "step": { "max_seqs": 1, "tokens_per_seq": 1 },
                "calls": [{ "op": "op", "args": [{ "buf": "in_toks" }, { "buf": "logits" }] }]
            }
        }
    });
    let single_raw = serde_json::to_vec_pretty(&single_json).unwrap();
    std::fs::write(&single_manifest_path, &single_raw).unwrap();
    let single_meta = TraceFileMetadata {
        model: "trace-single-seq".into(),
        manifest_sha256: kaze_edge_manifest::sha256_hex(&single_raw),
        version: "0.1.0".into(),
        clock_offset_ns: 1_700_000_000_000_000_000,
        extra: Default::default(),
    };
    let single_rec = vec![StepRecord {
        seq: 0,
        program: "decode-v1\"quoted".into(),
        shape: "rows=1,seqs=4".into(),
        vars: String::new(),
        kv: 512,
        graph: false,
        start_ns: 1000,
        end_ns: 2000,
        accept_len: 1,
        accepted_total: 0,
        accept_lengths: String::new(),
        vmm_kv_mib: 0.0,
        vmm_expert_mib: 0.0,
        expert_cache_hit_permille: 0,
        pcie_h2d_bytes: 0,
        nvme_read_bytes: 0,
    }];
    write_steps_parquet(&single_trace_dir.join("single.steps.parquet"), &single_rec, &single_meta).unwrap();
    let single_out = dir.join("single_serve.toml");
    let single_rep = compile_trace_to_workload(&single_manifest_path, &single_trace_dir, &single_out)
        .expect("compile single-seq workload");
    assert!(single_rep.pass);
    assert_eq!(single_rep.dropped, 1);
    assert!(single_rep.fidelity_pct <= 25.0);
    // Program name containing quotes must be sanitized & TOML-escaped so serve.toml always parses cleanly!
    let single_wl: toml::Value = toml::from_str(&std::fs::read_to_string(&single_out).unwrap()).unwrap();
    assert_eq!(single_wl["scenarios"][0]["seqs"].as_integer(), Some(1));
    assert!(single_wl["scenarios"][0]["name"].as_str().unwrap().starts_with("decode_v1_quoted_"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parquet_hardening_rejects_deep_thrift_overlapping_footer_negative_values_and_nullable_columns() {
    let dir = temp_dir("parquet-harden");

    // 1. Deeply nested Thrift structs (> MAX_THRIFT_DEPTH = 32) rejected cleanly without stack overflow.
    let mut deep_footer = vec![0x1c; 40]; // delta=1, CT_STRUCT
    deep_footer.extend(std::iter::repeat_n(0u8, 40)); // CT_STOP
    let mut deep_file = Vec::new();
    deep_file.extend_from_slice(b"PAR1");
    deep_file.extend_from_slice(&deep_footer);
    deep_file.extend_from_slice(&(deep_footer.len() as u32).to_le_bytes());
    deep_file.extend_from_slice(b"PAR1");
    let deep_path = dir.join("deep.steps.parquet");
    std::fs::write(&deep_path, &deep_file).unwrap();
    let err = read_steps_parquet(&deep_path).unwrap_err();
    assert!(err.contains("depth"), "expected recursion depth error, got: {err}");

    // 2. Footer overlapping leading `PAR1` magic (`footer_start < 4`) rejected fail-closed.
    let mut overlap_file = Vec::new();
    overlap_file.extend_from_slice(b"PAR1");
    overlap_file.push(0u8); // 1-byte empty struct footer
    overlap_file.extend_from_slice(&5u32.to_le_bytes()); // claims 5-byte footer -> footer_start == 0 < 4!
    overlap_file.extend_from_slice(b"PAR1");
    let overlap_path = dir.join("overlap.steps.parquet");
    std::fs::write(&overlap_path, &overlap_file).unwrap();
    let err = read_steps_parquet(&overlap_path).unwrap_err();
    assert!(err.contains("PAR1"), "expected PAR1 overlap error, got: {err}");

    // 3. Corrupt huge list length in Thrift footer rejected before OOM allocation.
    let huge_list = vec![
        0x29, // field 2, CT_LIST
        0xfc, // len >= 15, elem CT_STRUCT
        0xff, 0xff, 0xff, 0xff, 0x07, // huge varint
        0x00,
    ];
    let mut huge_file = Vec::new();
    huge_file.extend_from_slice(b"PAR1");
    huge_file.extend_from_slice(&huge_list);
    huge_file.extend_from_slice(&(huge_list.len() as u32).to_le_bytes());
    huge_file.extend_from_slice(b"PAR1");
    let huge_path = dir.join("huge_list.steps.parquet");
    std::fs::write(&huge_path, &huge_file).unwrap();
    let err = read_steps_parquet(&huge_path).unwrap_err();
    assert!(err.contains("exceeds remaining"), "expected list length cap error, got: {err}");

    // 4. Schema column with OPTIONAL repetition_type (1) rejected instead of misparsing def levels.
    let mut opt_footer = vec![
        0x29, // field 2 (schema): CT_LIST
        0x2c, // 2 structs (root + 1 optional leaf)
        // root struct: field 4 ("schema")
        0x48, // delta=4, CT_BINARY
        6,
    ];
    opt_footer.extend_from_slice(b"schema");
    opt_footer.extend_from_slice(&[
        0x00, // stop
        // leaf struct: field 1 = INT64 (zigzag 2 -> 4), field 3 = OPTIONAL (zigzag 1 -> 2), field 4 = "seq"
        0x15, // fid=1, CT_I32
        4,    // PT_INT64 = 2 -> zigzag 4
        0x25, // delta=2 (fid=3), CT_I32
        2,    // OPTIONAL = 1 -> zigzag 2
        0x18, // delta=1 (fid=4), CT_BINARY
        3,
    ]);
    opt_footer.extend_from_slice(b"seq");
    opt_footer.extend_from_slice(&[0x00, 0x00]); // stop leaf + stop footer
    let mut opt_file = Vec::new();
    opt_file.extend_from_slice(b"PAR1");
    opt_file.extend_from_slice(&opt_footer);
    opt_file.extend_from_slice(&(opt_footer.len() as u32).to_le_bytes());
    opt_file.extend_from_slice(b"PAR1");
    let opt_path = dir.join("optional.steps.parquet");
    std::fs::write(&opt_path, &opt_file).unwrap();
    let err = read_steps_parquet(&opt_path).unwrap_err();
    assert!(err.contains("repetition_type"), "expected nullable repetition_type rejection, got: {err}");

    // 5. Writer flush error on unwritable path increments `flush_errors` and `dropped_rows` without leaking RAM.
    let blocked_dir = dir.join("blocked_trace");
    let cfg = TraceWriterConfig::new(blocked_dir.clone(), "err-test".into(), "b".repeat(64));
    let session = OnlineTraceSession::start(cfg).expect("start");
    // Replace trace_dir with a regular file so rotation fails cleanly on mkdir/create!
    std::fs::remove_dir_all(&blocked_dir).unwrap();
    std::fs::write(&blocked_dir, b"not a dir").unwrap();
    let mut row = StepTraceRow { kv: 16, ..Default::default() };
    (row.program, row.program_len) = copy_str_truncated("decode");
    assert!(session.push_step(row, true));
    assert!(session.rotate_now().is_err(), "rotate into file-backed trace_dir must fail");
    assert!(session.flush_errors() >= 1);
    assert!(session.dropped_rows() >= 1);
    session.shutdown();

    let _ = std::fs::remove_dir_all(&dir);
}
