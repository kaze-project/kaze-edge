#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use kaze_edge_manifest::{verify, Call, ConstValue, DType, Manifest, StepSpec, TokensPerSeq};
use kaze_edge_test::*;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("kaze-edge-test-{tag}-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn make_npy_f32(vals: &[f32]) -> Vec<u8> {
    let hdr_dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}", vals.len());
    let pad_len = (16 - ((10 + hdr_dict.len() + 1) % 16)) % 16;
    let hdr = format!("{hdr_dict}{}\n", " ".repeat(pad_len));
    let mut npy = Vec::new();
    npy.extend_from_slice(b"\x93NUMPY\x01\x00");
    npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    npy.extend_from_slice(hdr.as_bytes());
    for v in vals {
        npy.extend_from_slice(&v.to_le_bytes());
    }
    npy
}

#[test]
fn tensor_metrics_identical_and_perturbed() {
    let ab = f32_bytes(&[1.0, -2.0, 3.5, 0.25]);
    let bb = f32_bytes(&[1.01, -1.99, 3.49, 0.26]);

    let id = compare_tensors_bytes(DType::F32, &ab, &ab);
    assert_eq!(id.n_diff, 0);
    assert!((id.cosine_similarity - 1.0).abs() < 1e-12);
    assert_eq!(id.max_abs_diff, 0.0);
    assert_eq!(id.rel_l2_error, 0.0);

    let pert = compare_tensors_bytes(DType::F32, &ab, &bb);
    assert_eq!(pert.n_diff, 4);
    assert!(pert.cosine_similarity > 0.9999);
    assert!((pert.max_abs_diff - 0.01).abs() < 1e-5);
    assert!(pert.rel_l2_error < 0.01);
}

#[test]
fn bf16_and_fp8_decode_roundtrip() {
    let vals = [0.0f32, 1.0, -2.5, 42.0];
    let raw: Vec<u8> = vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
    let decoded = decode_to_f64(DType::Bf16, &raw);
    for (x, y) in vals.iter().zip(&decoded) {
        assert!(((*x as f64) - *y).abs() < 1e-2);
    }
    assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
    assert_eq!(fp8_e4m3_to_f32(0x40), 2.0);
    assert_eq!(fp8_e4m3_to_f32(0xb8), -1.0);
    assert!(fp8_e4m3_to_f32(0x7f).is_nan());
}

#[test]
fn logits_kl_margins_regret_and_probs() {
    // Matching argmax case: top1_regret == 0, prob_ref_of_ref == prob_ref_of_cand.
    let a = vec![5.0, 2.0, 1.0, 0.0, -1.0, -2.0];
    let b = vec![4.95, 2.05, 1.02, -0.02, -1.01, -2.0];
    let m = compare_logits_f64(&a, &b);
    assert!(m.top1_match);
    assert_eq!(m.argmax_ref, 0);
    assert_eq!(m.argmax_cand, 0);
    assert_eq!(m.rank_of_ref_argmax_in_cand, 1);
    assert_eq!(m.top5_overlap, 5);
    assert!((m.margin_ref - 3.0).abs() < 1e-12);
    assert!((m.margin_cand - 2.9).abs() < 1e-12);
    assert_eq!(m.top1_regret, 0.0);
    assert!((m.prob_ref_of_ref_argmax - m.prob_ref_of_cand_argmax).abs() < 1e-12);
    assert!(m.prob_ref_of_ref_argmax > 0.9);
    assert!(m.kl_symmetric < 1e-3);

    // Flipped argmax case: candidate picks index 1 where reference logit is 1.5 lower.
    let ref_v = vec![4.0, 2.5, 0.0, -1.0];
    let cand_v = vec![2.4, 3.1, 0.0, -1.0];
    let flip = compare_logits_f64(&ref_v, &cand_v);
    assert!(!flip.top1_match);
    assert_eq!(flip.argmax_ref, 0);
    assert_eq!(flip.argmax_cand, 1);
    assert!((flip.margin_ref - 1.5).abs() < 1e-12);
    assert!((flip.margin_cand - 0.7).abs() < 1e-12);
    assert!((flip.top1_regret - 1.5).abs() < 1e-12);
    assert!(flip.prob_ref_of_ref_argmax > flip.prob_ref_of_cand_argmax);
    assert!(flip.prob_ref_of_cand_argmax > 0.0);

    // NaN fails closed (infinite KL and regret).
    let nan_v = vec![4.0, f64::NAN, 0.0, -1.0];
    let nm = compare_logits_f64(&ref_v, &nan_v);
    assert!(!nm.top1_match);
    assert!(nm.kl_symmetric.is_infinite());
    assert!(nm.top1_regret.is_infinite());
}

#[test]
fn median_and_percentile_helpers() {
    assert_eq!(compute_median(&[]), 0.0);
    assert_eq!(compute_percentile(&[], 0.95), 0.0);
    assert_eq!(compute_median(&[7.0]), 7.0);
    assert_eq!(compute_median(&[9.0, 1.0, 5.0]), 5.0);
    assert!((compute_median(&[10.0, 2.0, 6.0, 4.0]) - 5.0).abs() < 1e-12);

    let vals: Vec<f64> = (0..=100).map(|i| i as f64).collect();
    assert!((compute_percentile(&vals, 0.0) - 0.0).abs() < 1e-12);
    assert!((compute_percentile(&vals, 0.5) - 50.0).abs() < 1e-12);
    assert!((compute_percentile(&vals, 0.95) - 95.0).abs() < 1e-12);
    assert!((compute_percentile(&vals, 95.0) - 95.0).abs() < 1e-12);
    assert!((compute_percentile(&vals, 1.0) - 100.0).abs() < 1e-12);
    assert!(compute_median(&[1.0, f64::NAN, 2.0]).is_nan());
    assert_eq!(compute_percentile(&[1.0, f64::INFINITY], 1.0), f64::INFINITY);
}

#[test]
fn dump_and_compare_dirs_roundtrip() {
    let root = temp_dir("dump-roundtrip");
    let dir_a = root.join("ref");
    let dir_b = root.join("cand");

    let a = f32_bytes(&[3.0, 1.0, 0.5, -1.0]);
    let b = f32_bytes(&[2.98, 1.02, 0.49, -1.01]);

    let ea = write_tensor_dump(&dir_a, "step_0_logits", DType::F32, vec![4], &a, Some(0), true).unwrap();
    let eb = write_tensor_dump(&dir_b, "step_0_logits", DType::F32, vec![4], &b, Some(0), true).unwrap();

    write_dump_index(
        &dir_a,
        &DumpIndex {
            model: "synthetic".into(),
            prompt_tokens: vec![1, 2],
            generated_tokens: vec![0],
            tensors: vec![ea],
        },
    )
    .unwrap();
    write_dump_index(
        &dir_b,
        &DumpIndex {
            model: "synthetic".into(),
            prompt_tokens: vec![1, 2],
            generated_tokens: vec![0],
            tensors: vec![eb],
        },
    )
    .unwrap();

    let rep = compare_dump_dirs(&dir_a, &dir_b).unwrap();
    assert!(rep.missing_in_cand.is_empty());
    assert!(rep.logits["step_0_logits"].top1_match);
    assert!(rep.logits["step_0_logits"].kl_symmetric < 1e-3);
    assert!(rep.tensors["step_0_logits"].cosine_similarity > 0.9999);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dump_comparison_requires_exact_discrete_outputs() {
    let root = temp_dir("dump-discrete");
    let dir_a = root.join("ref");
    let dir_b = root.join("cand");
    let write = |dir: &std::path::Path, dtype: DType, bytes: &[u8]| {
        let count = if dtype.is_sub_byte() { 2 } else { 1 };
        let entry = write_tensor_dump(dir, "out_tokens", dtype, vec![count], bytes, None, false).unwrap();
        write_dump_index(dir, &DumpIndex { tensors: vec![entry], ..Default::default() }).unwrap();
    };
    let compare = || compare_dump_dirs(&dir_a, &dir_b).unwrap();
    write(&dir_a, DType::I32, &100i32.to_le_bytes());
    write(&dir_b, DType::I32, &101i32.to_le_bytes());
    let rep = compare();
    assert_eq!(rep.integer_mismatches, ["out_tokens"]);
    assert_eq!(rep.tensors["out_tokens"].n_diff, 1);
    assert!(!rep.passes_thresholds(0.985, 0.05));
    write(&dir_b, DType::I64, &100i64.to_le_bytes());
    assert!(compare().passes_thresholds(0.985, 0.05));
    write(&dir_b, DType::F32, &100f32.to_le_bytes());
    assert!(!compare().passes_thresholds(0.985, 0.05));
    write(&dir_a, DType::U64, &(1u64 << 53).to_le_bytes());
    write(&dir_b, DType::I64, &((1i64 << 53) + 1).to_le_bytes());
    assert_eq!(compare().tensors["out_tokens"].n_diff, 1);
    assert!(!compare().passes_thresholds(0.985, 0.05));
    write(&dir_a, DType::U4, &[0xff]);
    write(&dir_b, DType::U4, &[0xef]);
    assert!(!compare().passes_thresholds(0.985, 0.05));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn logits_row_selection_is_reference_driven_for_npy_and_recording() {
    use kaze_edge_test::dump::{evaluate_e2e_logits_gate_filtered, evaluate_e2e_logits_gate_in_memory_filtered};

    let root = temp_dir("oracle-rows");
    let oracle = root.join("oracle");
    let recording = root.join("recording");
    let candidate = root.join("candidate");
    std::fs::create_dir_all(&oracle).unwrap();
    let mut bytes = BTreeMap::new();
    let row = [1.0, 2.0, 3.0];
    for name in ["prefill_last_logits", "step_0_logits", "step_1_logits"] {
        std::fs::write(oracle.join(format!("{name}.npy")), make_npy_f32(&row)).unwrap();
        bytes.insert(name.to_owned(), f32_bytes(&row));
    }
    let make_recording =
        |bytes| LogitsRecording::new("test", None, vec![0], vec![1, 2], row.len(), DType::F32, bytes).unwrap();
    write_logits_recording(&recording, &make_recording(bytes.clone())).unwrap();
    bytes.remove("step_1_logits");
    let cand = make_recording(bytes);
    write_logits_recording(&candidate, &cand).unwrap();
    let keep_first = |key: &str| key != "step_1_logits";
    let thresholds = LogitsGateThresholds::new(0.999, 1e-4);
    for reference in [&oracle, &recording] {
        let live = evaluate_e2e_logits_gate_in_memory_filtered(reference, &cand, thresholds, &keep_first).unwrap();
        let disk = evaluate_e2e_logits_gate_filtered(reference, &candidate, thresholds, &keep_first).unwrap();
        assert!(live.pass && disk.pass);
        assert_eq!(live.steps_compared, 2);
        assert_eq!(live.per_step, disk.per_step);
        let all = evaluate_e2e_logits_gate_in_memory_with_thresholds(reference, &cand, thresholds).unwrap();
        assert!(!all.pass);
        assert_eq!(all.missing_in_cand, ["step_1_logits"]);
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn e2e_logits_gate_reads_npy_and_bin_and_tracks_flips_and_regret() {
    let root = temp_dir("e2e-gate");
    let rdir = root.join("ref");
    let cdir = root.join("cand");
    std::fs::create_dir_all(&rdir).unwrap();
    std::fs::create_dir_all(&cdir).unwrap();

    // Step 0: margin_ref = 0.03 (< 0.05), candidate flips -> regret = 0.03 (not a confident flip)
    let mut cand_entries = Vec::new();
    std::fs::write(rdir.join("step_0_logits.npy"), make_npy_f32(&[2.03, 2.00, 0.0, -1.0])).unwrap();
    cand_entries.push(
        write_tensor_dump(
            &cdir,
            "step_0_logits",
            DType::F32,
            vec![4],
            &f32_bytes(&[1.99, 2.02, 0.0, -1.0]),
            Some(0),
            true,
        )
        .unwrap(),
    );

    // Step 1: margin_ref = 0.07 (>= 0.05, < 0.10), candidate flips -> regret = 0.07
    std::fs::write(rdir.join("step_1_logits.npy"), make_npy_f32(&[2.07, 2.00, 0.0, -1.0])).unwrap();
    cand_entries.push(
        write_tensor_dump(
            &cdir,
            "step_1_logits",
            DType::F32,
            vec![4],
            &f32_bytes(&[1.98, 2.04, 0.0, -1.0]),
            Some(1),
            true,
        )
        .unwrap(),
    );

    // Step 2: margin_ref = 0.15 (>= 0.10, < 0.20), candidate flips -> regret = 0.15
    std::fs::write(rdir.join("step_2_logits.npy"), make_npy_f32(&[2.15, 2.00, 0.0, -1.0])).unwrap();
    cand_entries.push(
        write_tensor_dump(
            &cdir,
            "step_2_logits",
            DType::F32,
            vec![4],
            &f32_bytes(&[1.95, 2.10, 0.0, -1.0]),
            Some(2),
            true,
        )
        .unwrap(),
    );

    // Step 3: margin_ref = 0.30 (>= 0.20), candidate flips -> regret = 0.30
    std::fs::write(rdir.join("step_3_logits.npy"), make_npy_f32(&[2.30, 2.00, 0.0, -1.0])).unwrap();
    cand_entries.push(
        write_tensor_dump(
            &cdir,
            "step_3_logits",
            DType::F32,
            vec![4],
            &f32_bytes(&[1.95, 2.15, 0.0, -1.0]),
            Some(3),
            true,
        )
        .unwrap(),
    );

    // Step 4: margin_ref = 2.00 (>= 0.20), candidate matches -> regret = 0.0
    std::fs::write(rdir.join("step_4_logits.npy"), make_npy_f32(&[4.00, 2.00, 0.0, -1.0])).unwrap();
    cand_entries.push(
        write_tensor_dump(
            &cdir,
            "step_4_logits",
            DType::F32,
            vec![4],
            &f32_bytes(&[3.99, 2.01, 0.0, -1.0]),
            Some(4),
            true,
        )
        .unwrap(),
    );
    write_dump_index(
        &cdir,
        &DumpIndex {
            model: "cand".into(),
            prompt_tokens: vec![1],
            generated_tokens: vec![0, 1, 2, 3, 4],
            tensors: cand_entries.clone(),
        },
    )
    .unwrap();

    let rep = evaluate_e2e_logits_gate(&rdir, &cdir, 0.99, 0.10).unwrap();
    assert!(rep.pass, "expected PASS under relaxed thresholds: {rep:?}");
    assert_eq!(rep.steps_compared, 5);
    assert_eq!(rep.top1_matches, 1);
    assert_eq!(rep.confident_flips_05, 3);
    assert_eq!(rep.confident_flips_10, 2);
    assert_eq!(rep.confident_flips_20, 1);
    assert!((rep.max_top1_regret - 0.30).abs() < 1e-4);
    assert!((rep.max_regret_05 - 0.30).abs() < 1e-4);
    assert!((rep.max_regret_10 - 0.30).abs() < 1e-4);
    assert!((rep.max_regret_20 - 0.30).abs() < 1e-4);
    assert!(rep.median_kl_sym <= rep.p95_kl_sym);
    assert!(rep.p95_kl_sym <= rep.max_kl_sym);

    // Divergent step 4 logits (with valid metadata SHA-256) must fail the numerical gate.
    cand_entries[4] = write_tensor_dump(
        &cdir,
        "step_4_logits",
        DType::F32,
        vec![4],
        &f32_bytes(&[-5.0, 8.0, 0.0, -1.0]),
        Some(4),
        true,
    )
    .unwrap();
    write_dump_index(
        &cdir,
        &DumpIndex {
            model: "cand".into(),
            prompt_tokens: vec![1],
            generated_tokens: vec![0, 1, 2, 3, 4],
            tensors: cand_entries,
        },
    )
    .unwrap();
    let bad = evaluate_e2e_logits_gate(&rdir, &cdir, 0.999, 0.05).unwrap();
    assert!(!bad.pass, "corrupted logits must FAIL gate");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn logits_recording_write_read_check_and_tamper_detection() {
    let root = temp_dir("logits-recording");
    let rec_dir = root.join("baseline");
    let cand_dir = root.join("cand");
    std::fs::create_dir_all(&cand_dir).unwrap();

    let mut steps = BTreeMap::new();
    steps.insert("prefill_last_logits".to_string(), vec![5.0, 1.0, 0.0, -2.0]);
    steps.insert("step_0_logits".to_string(), vec![1.0, 4.5, 0.5, -1.0]);
    steps.insert("step_1_logits".to_string(), vec![0.0, 0.2, 3.8, -0.5]);

    let rec = LogitsRecording::from_f64_steps(
        "synthetic-model",
        Some("deadbeef".into()),
        vec![10, 20, 30],
        vec![0, 1, 2],
        4,
        &steps,
    )
    .unwrap();
    assert_eq!(rec.step_names(), vec!["prefill_last_logits", "step_0_logits", "step_1_logits"]);
    assert_eq!(rec.meta.steps[0].argmax_token, 0);
    assert_eq!(rec.meta.steps[1].argmax_token, 1);
    assert_eq!(rec.meta.steps[2].argmax_token, 2);

    let meta = write_logits_recording(&rec_dir, &rec).unwrap();
    assert_eq!(meta.format_version, LOGITS_RECORDING_VERSION);
    assert!(rec_dir.join(LOGITS_RECORDING_META_FILE).is_file());

    let loaded = read_logits_recording(&rec_dir).unwrap();
    assert_eq!(loaded.meta, meta);

    // In-memory check_logits_recording with tiny perturbation -> PASS.
    let mut cand = BTreeMap::new();
    cand.insert("prefill_last_logits".to_string(), vec![4.98, 1.01, 0.0, -2.0]);
    cand.insert("step_0_logits".to_string(), vec![1.01, 4.49, 0.5, -1.0]);
    cand.insert("step_1_logits".to_string(), vec![0.0, 0.21, 3.79, -0.5]);
    let ok = check_logits_recording(&loaded, &cand, 0.999, 0.05).unwrap();
    assert!(ok.pass, "expected PASS: {ok:?}");
    assert_eq!(ok.steps_compared, 3);
    assert_eq!(ok.top1_matches, 3);
    assert_eq!(ok.confident_flips_05, 0);
    assert_eq!(ok.max_top1_regret, 0.0);

    // Directory gate also accepts recording.json directly as ref_dir and cand_dir.
    let cand_rec =
        LogitsRecording::from_f64_steps("synthetic-cand", None, vec![10, 20, 30], vec![0, 1, 2], 4, &cand).unwrap();
    write_logits_recording(&cand_dir, &cand_rec).unwrap();
    let dir_ok = evaluate_e2e_logits_gate(&rec_dir, &cand_dir, 0.999, 0.05).unwrap();
    assert!(dir_ok.pass);
    assert_eq!(dir_ok.steps_compared, 3);

    // Missing step must fail closed.
    cand.remove("step_1_logits");
    let miss = check_logits_recording(&loaded, &cand, 0.999, 0.05).unwrap();
    assert!(!miss.pass);
    assert_eq!(miss.missing_in_cand, vec!["step_1_logits"]);

    // Tampering with recorded binary must fail SHA-256 verification.
    let tampered = f32_bytes(&[0.0, 0.0, 0.0, 0.0]);
    std::fs::write(rec_dir.join("step_0_logits.bin"), tampered).unwrap();
    let err = read_logits_recording(&rec_dir).unwrap_err();
    assert!(err.to_string().contains("SHA-256 mismatch"), "unexpected err: {err}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn diff_manifests_on_edge_v1_tracks_spans_and_program_metadata() {
    let base_json = r#"{
      "schema_version": "edge-1",
      "model": "synthetic-ref",
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
      },
      "buffers": {
        "src_w": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "source", "bind": [{ "tensor": "src.w" }] },
        "w":     { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "weight" },
        "x":     { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "mid":   { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "y":     { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" },
        "mb.go": { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.ok": { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
      },
      "modules": {
        "m_gpu": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        },
        "m_cpu": {
          "target": "cpu_cabi",
          "source": "a.so",
          "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      },
      "ops": {
        "pack_w": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "pack_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "op_a": {
          "params": ["in buffer<f32>@vram", "in buffer<f32>@vram", "out buffer<f32>@vram", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "a_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "wait_ok": {
          "params": ["in buffer<u64>@mailbox"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "op_b": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "b_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "cpu_noop": {
          "params": ["in buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
          "impl": {
            "launches": [{
              "module": "m_cpu",
              "entry": "cpu_noop_k",
              "params": ["bytes<16>"],
              "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }]
            }]
          }
        }
      },
      "workers": {
        "w0": {
          "device": "cpu",
          "watch": { "buf": "mb.go", "mode": "nonzero_u64", "clear_on_ack": true },
          "reads": ["mb.go"],
          "writes": ["mb.ok"],
          "op": "cpu_noop",
          "args": [{ "buf": "mb.go" }, { "buf": "mb.ok" }],
          "signal": { "buf": "mb.ok", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "derive_w": {
          "derive": true,
          "calls": [{ "op": "pack_w", "args": [{ "buf": "src_w" }, { "buf": "w" }] }]
        },
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": true,
          "active_workers": ["w0"],
          "calls": [
            {
              "op": "op_a",
              "triggers_worker": "w0",
              "bypass_signals": ["mb.ok"],
              "args": [{ "buf": "x" }, { "buf": "w" }, { "buf": "mid" }, { "buf": "mb.go" }, { "buf": "mb.ok" }]
            },
            { "op": "wait_ok", "args": [{ "buf": "mb.ok" }] },
            { "op": "op_b", "args": [{ "buf": "mid" }, { "buf": "y" }] }
          ]
        }
      }
    }"#;

    let ref_m = Manifest::from_json_str(base_json).unwrap();
    verify(&ref_m, None).expect("synthetic edge-1 manifest verifies");

    // Candidate mutates op_b's entry (impl change) and decode/derive program metadata.
    let mut cand_m = ref_m.clone();
    cand_m.model = "synthetic-cand".to_string();
    if let kaze_edge_manifest::Launch::Module(ref mut ml) =
        cand_m.ops.get_mut("op_b").unwrap().implementation.launches[0]
    {
        ml.entry = "b_k_v2".to_string();
    }
    let dec = cand_m.programs.get_mut("decode").unwrap();
    dec.step = Some(StepSpec { max_seqs: 4, tokens_per_seq: TokensPerSeq::Fixed(2) });
    dec.graph = false;
    dec.active_workers.clear();
    let drv = cand_m.programs.get_mut("derive_w").unwrap();
    drv.derive = false;
    drv.init = true;

    // Source buffer is excluded from dynamic frontier_inputs (just like Weight).
    assert!(frontier_inputs(&ref_m, "derive_w", 0..1).is_empty());

    let diff = diff_manifests(&ref_m, &cand_m);
    assert!(!diff.frontier_mismatch);
    assert_eq!(diff.op_diffs.len(), 1);
    assert_eq!(diff.op_diffs[0].name, "op_b");
    assert_eq!(diff.op_diffs[0].kind, "impl");

    let dec_diff = diff.programs.iter().find(|p| p.program == "decode").unwrap();
    assert_eq!(dec_diff.spans.len(), 1);
    assert_eq!(dec_diff.spans[0].a_range(), 2..3);
    assert_eq!(dec_diff.spans[0].b_range(), 2..3);
    assert!(dec_diff.spans[0].frontier_match);
    assert!(dec_diff.metadata_diffs.iter().any(|d| d.name == "step"));
    assert!(dec_diff.metadata_diffs.iter().any(|d| d.name == "graph"));
    assert!(dec_diff.metadata_diffs.iter().any(|d| d.name == "active_workers"));

    let drv_diff = diff.programs.iter().find(|p| p.program == "derive_w").unwrap();
    assert!(drv_diff.metadata_diffs.iter().any(|d| d.name == "derive"));
    assert!(drv_diff.metadata_diffs.iter().any(|d| d.name == "init"));
    assert!(diff.program_diffs.iter().any(|d| d.name == "derive_w"));

    let summary = summarize_pair(&ref_m, &cand_m);
    assert_eq!(summary.total_spans, 1);
    assert!(!summary.frontier_mismatch);
}

#[test]
fn span_replay_verdict_precedence_and_noise_floor_evaluation() {
    assert_eq!(SpanReplayVerdict::Pass.exit_code(), 0);
    assert_eq!(SpanReplayVerdict::Fail.exit_code(), 1);
    assert_eq!(SpanReplayVerdict::Inconclusive.exit_code(), 2);

    assert_eq!(aggregate_verdicts([SpanReplayVerdict::Pass, SpanReplayVerdict::Pass]), SpanReplayVerdict::Pass);
    assert_eq!(
        aggregate_verdicts([SpanReplayVerdict::Pass, SpanReplayVerdict::Inconclusive]),
        SpanReplayVerdict::Inconclusive
    );
    assert_eq!(
        aggregate_verdicts([SpanReplayVerdict::Pass, SpanReplayVerdict::Inconclusive, SpanReplayVerdict::Fail]),
        SpanReplayVerdict::Fail
    );

    let cfg = SpanReplayConfig::default();
    assert!((cfg.rel_l2_tol - 1e-2).abs() < 1e-12);
    assert!((cfg.cos_tol - 0.999).abs() < 1e-12);
    assert!((cfg.noise_multiplier - 4.0).abs() < 1e-12);
    assert!(cfg.measure_self_noise);

    let ref_b = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let self_b = f32_bytes(&[1.01, 2.0, 3.0, 4.0]); // small self-noise
    let cand_b = f32_bytes(&[1.02, 2.0, 3.0, 4.0]); // within 4x self-noise
    let cmp_ok = evaluate_span_output(
        "out".into(),
        DType::F32,
        DType::F32,
        &ref_b,
        &cand_b,
        Some(&self_b),
        1e-4, // tight base tol, expanded by 4x self-noise
        0.999,
        4.0,
    );
    assert!(cmp_ok.pass, "expected pass after self-noise floor scaling: {cmp_ok:?}");
    assert!(cmp_ok.effective_rel_l2_tol > 1e-4);

    // Large perturbation must fail.
    let bad_b = f32_bytes(&[-1.0, 2.0, 3.0, 4.0]);
    let cmp_bad = evaluate_span_output("out".into(), DType::F32, DType::F32, &ref_b, &bad_b, None, 1e-2, 0.999, 4.0);
    assert!(!cmp_bad.pass);

    // NaN in candidate must fail closed.
    let nan_b = f32_bytes(&[f32::NAN, 2.0, 3.0, 4.0]);
    let cmp_nan = evaluate_span_output("out".into(), DType::F32, DType::F32, &ref_b, &nan_b, None, 1e-2, 0.999, 4.0);
    assert!(!cmp_nan.pass);
}

#[test]
fn invariants_spill_cost_and_logits_comparators() {
    let sc = check_spill_cost_admissibility_invariant();
    assert_eq!(sc.status, InvariantStatus::Pass, "{sc:?}");

    let ref_b = f32_bytes(&[5.0, 2.0, 1.0, -1.0]);
    let good_b = f32_bytes(&[4.99, 2.01, 1.0, -1.0]);
    let bad_b = f32_bytes(&[-2.0, 6.0, 1.0, -1.0]);

    let chunk_ok = check_prefill_chunk_invariance(DType::F32, &ref_b, &good_b, 0.999, 0.05);
    assert_eq!(chunk_ok.status, InvariantStatus::Pass);
    let chunk_bad = check_prefill_chunk_invariance(DType::F32, &ref_b, &bad_b, 0.999, 0.05);
    assert_eq!(chunk_bad.status, InvariantStatus::Fail);

    let lru_ok = check_forced_lru_eviction_invariance(DType::F32, &ref_b, &good_b, 0.999, 0.05);
    assert_eq!(lru_ok.status, InvariantStatus::Pass);

    let ov_ok = check_ram_budget_overflow_invariance(DType::F32, &ref_b, &good_b, 0.999, 0.05);
    assert_eq!(ov_ok.status, InvariantStatus::Pass);

    // Mismatched lengths fail closed.
    let mismatch = check_ram_budget_overflow_invariance(DType::F32, &ref_b, &good_b[..8], 0.999, 0.05);
    assert_eq!(mismatch.status, InvariantStatus::Fail);

    // InvariantsReport aggregation & exit codes.
    let rep_pass = InvariantsReport::from_results(vec![sc.clone(), chunk_ok, lru_ok, ov_ok]);
    assert!(rep_pass.pass);
    assert_eq!(rep_pass.passed, 4);
    assert_eq!(rep_pass.failed, 0);
    assert_eq!(rep_pass.exit_code(), 0);

    let rep_fail = InvariantsReport::from_results(vec![sc, chunk_bad]);
    assert!(!rep_fail.pass);
    assert_eq!(rep_fail.exit_code(), 1);

    let rep_skipped = InvariantsReport::from_results(vec![InvariantResult {
        id: "skipped_check".into(),
        status: InvariantStatus::Skipped,
        detail: "not applicable".into(),
        logits_metrics: None,
        tensor_metrics: None,
    }]);
    assert!(!rep_skipped.pass);
    assert_eq!(rep_skipped.exit_code(), 2);

    // Unconditional Pass (e.g. CPU SpillCost) MUST NOT mask a Skipped GPU invariant as 0 PASS.
    let rep_mixed_skip = InvariantsReport::from_results(vec![
        check_spill_cost_admissibility_invariant(),
        InvariantResult {
            id: "I3_graph_equivalence".into(),
            status: InvariantStatus::Skipped,
            detail: "program has graph=false".into(),
            logits_metrics: None,
            tensor_metrics: None,
        },
    ]);
    assert!(!rep_mixed_skip.pass);
    assert_eq!(rep_mixed_skip.passed, 1);
    assert_eq!(rep_mixed_skip.skipped, 1);
    assert_eq!(rep_mixed_skip.exit_code(), 2);
}

#[test]
fn compare_logits_and_tensors_fail_closed_on_inf_and_both_nan() {
    // +inf in logits must fail closed with infinite KL (NEVER collapsed to 0.0 via NAN.max(0.0)).
    let fin = vec![5.0, 2.0, 1.0, 0.0];
    let pos_inf = vec![f64::INFINITY, 2.0, 1.0, 0.0];
    let m_pos = compare_logits_f64(&fin, &pos_inf);
    assert!(m_pos.kl_forward.is_infinite());
    assert!(m_pos.kl_reverse.is_infinite());
    assert!(m_pos.kl_symmetric.is_infinite());
    assert!(!m_pos.top1_match);
    assert!(m_pos.top1_regret.is_infinite());
    assert_eq!(m_pos.inf_mismatch, 1);

    // Matching +inf on both sides must ALSO fail closed (overflow on both sides).
    let m_both_pos = compare_logits_f64(&pos_inf, &pos_inf);
    assert!(m_both_pos.kl_forward.is_infinite());
    assert!(m_both_pos.kl_reverse.is_infinite());
    assert!(m_both_pos.kl_symmetric.is_infinite());
    assert!(m_both_pos.cosine_similarity.is_nan());

    // Mismatched -inf (finite on one side, -inf on the other) must fail closed with infinite KL.
    let neg_inf_mask = vec![5.0, 2.0, 1.0, f64::NEG_INFINITY];
    let m_mis_neg = compare_logits_f64(&fin, &neg_inf_mask);
    assert!(m_mis_neg.kl_forward.is_infinite());
    assert!(m_mis_neg.kl_reverse.is_infinite());
    assert!(m_mis_neg.kl_symmetric.is_infinite());
    assert_eq!(m_mis_neg.inf_mismatch, 1);
    assert!(m_mis_neg.cosine_similarity.is_nan());

    // Matching -inf mask on both sides skips (pa==0 && pb==0) cleanly with finite KL and cosine.
    let neg_inf_cand = vec![4.95, 2.05, 1.02, f64::NEG_INFINITY];
    let m_match_neg = compare_logits_f64(&neg_inf_mask, &neg_inf_cand);
    assert!(m_match_neg.kl_forward.is_finite());
    assert!(m_match_neg.kl_reverse.is_finite());
    assert!(m_match_neg.kl_symmetric.is_finite());
    assert!(m_match_neg.kl_symmetric < 1e-3);
    assert!(m_match_neg.cosine_similarity.is_finite());
    assert!(m_match_neg.cosine_similarity > 0.999);
    assert!(m_match_neg.top1_match);
    assert_eq!(m_match_neg.inf_mismatch, 0);

    // All -inf on both sides (zero probability mass) fails closed.
    let all_neg = vec![f64::NEG_INFINITY; 4];
    let m_all_neg = compare_logits_f64(&all_neg, &all_neg);
    assert!(m_all_neg.kl_symmetric.is_infinite());
    assert!(!m_all_neg.top1_match);

    // All-NaN on BOTH sides must NOT report cosine=1.0, rel_l2=0.0; must fail closed everywhere.
    let all_nan = vec![f64::NAN; 4];
    let tm_nan = compare_f64_slices(&all_nan, &all_nan);
    assert_eq!(tm_nan.nan_only_one_side, 0);
    assert_eq!(tm_nan.nan_both_sides, 4);
    assert!(tm_nan.cosine_similarity.is_nan());
    assert!(tm_nan.rel_l2_error.is_infinite());

    let nan_bytes = f32_bytes(&[f32::NAN, f32::NAN, f32::NAN, f32::NAN]);
    let span_nan =
        evaluate_span_output("out".into(), DType::F32, DType::F32, &nan_bytes, &nan_bytes, None, 1e-2, 0.999, 4.0);
    assert!(!span_nan.pass, "all-NaN tensor on both sides must fail closed");
    assert_eq!(span_nan.metrics.nan_both_sides, 4);

    let lm_both_nan = compare_logits_f64(&all_nan, &all_nan);
    assert!(lm_both_nan.kl_symmetric.is_infinite());
    assert_eq!(lm_both_nan.nan_both_sides, 4);
}

#[test]
fn diff_detects_worker_op_changes_call_after_and_state_footprints() {
    let base_json = r#"{
      "schema_version": "edge-1",
      "model": "worker-diff-ref",
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "vmm":     { "tier": "vram_vmm", "chunk_mib": 2 },
        "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
      },
      "states": {
        "st_a": { "arena": "vmm", "kind": "byte_pool", "min_bytes": 2097152 }
      },
      "buffers": {
        "x":      { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "mid":    { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "side":   { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "cpu_out":{ "arena": "mailbox", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "y":      { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" },
        "mb.go":  { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.ok":  { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
      },
      "modules": {
        "m_gpu": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        },
        "m_cpu": {
          "target": "cpu_cabi",
          "source": "a.so",
          "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      },
      "ops": {
        "publish": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "pub_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "overlap": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "ov_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "wait_ok": {
          "params": ["in buffer<u64>@mailbox"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "combine": {
          "params": ["in buffer<f32>@vram", "in buffer<f32>@vram", "in buffer<f32>@mailbox", "inout state@vmm", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "comb_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "cpu_op": {
          "params": ["in buffer<u64>@mailbox", "out buffer<f32>@mailbox"],
          "impl": {
            "launches": [{
              "module": "m_cpu",
              "entry": "cpu_op_k",
              "params": ["bytes<16>"],
              "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }]
            }]
          }
        }
      },
      "workers": {
        "w0": {
          "device": "cpu",
          "watch": { "buf": "mb.go", "mode": "nonzero_u64", "clear_on_ack": true },
          "reads": ["mb.go"],
          "writes": ["cpu_out"],
          "op": "cpu_op",
          "args": [{ "buf": "mb.go" }, { "buf": "cpu_out" }],
          "signal": { "buf": "mb.ok", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": true,
          "active_workers": ["w0"],
          "calls": [
            {
              "op": "publish",
              "lane": 0,
              "triggers_worker": "w0",
              "bypass_signals": ["mb.ok"],
              "args": [{ "buf": "x" }, { "buf": "mid" }, { "buf": "mb.go" }, { "buf": "mb.ok" }]
            },
            {
              "op": "overlap",
              "lane": 1,
              "after": [0],
              "args": [{ "buf": "x" }, { "buf": "side" }]
            },
            {
              "op": "wait_ok",
              "lane": 0,
              "after": [0],
              "args": [{ "buf": "mb.ok" }]
            },
            {
              "op": "combine",
              "lane": 0,
              "after": [1, 2],
              "args": [{ "buf": "mid" }, { "buf": "side" }, { "buf": "cpu_out" }, { "state": "st_a" }, { "buf": "y" }]
            }
          ]
        }
      }
    }"#;

    let ref_m = Manifest::from_json_str(base_json).unwrap();
    verify(&ref_m, None).expect("synthetic worker manifest verifies");

    // 1. Modifying ONLY the cpu_cabi .so SHA-256 must produce a span covering publish..=wait_ok (0..3)
    //    and include worker output `cpu_out` in span writes (never silent 0 spans!).
    let mut cand_cpu = ref_m.clone();
    cand_cpu.modules.get_mut("m_cpu").unwrap().sha256 =
        "2222222222222222222222222222222222222222222222222222222222222222".to_string();
    let diff_cpu = diff_manifests(&ref_m, &cand_cpu);
    assert_eq!(diff_cpu.worker_diffs.len(), 1);
    assert_eq!(diff_cpu.worker_diffs[0].name, "w0");
    assert_eq!(diff_cpu.worker_diffs[0].kind, "op");
    let dec_cpu = &diff_cpu.programs[0];
    assert_eq!(dec_cpu.spans.len(), 1, "worker op edit must not yield 0 spans");
    assert_eq!(dec_cpu.spans[0].a_range(), 0..3);
    assert_eq!(dec_cpu.spans[0].b_range(), 0..3);
    assert!(dec_cpu.spans[0].frontier_match);
    let span_writes = call_access(&ref_m, "decode", 0..3).writes;
    assert!(span_writes.contains("cpu_out"), "worker writes must be included in span outputs");

    // 2. Modifying ONLY a worker definition (e.g. spin_budget) also expands trigger..=wait_ok.
    let mut cand_wdef = ref_m.clone();
    cand_wdef.workers.get_mut("w0").unwrap().spin_budget = Some(4096);
    let diff_wdef = diff_manifests(&ref_m, &cand_wdef);
    assert_eq!(diff_wdef.worker_diffs.len(), 1);
    assert_eq!(diff_wdef.worker_diffs[0].kind, "definition");
    assert_eq!(diff_wdef.programs[0].spans.len(), 1);
    assert_eq!(diff_wdef.programs[0].spans[0].a_range(), 0..3);
    assert_eq!(diff_wdef.programs[0].spans[0].b_range(), 0..3);

    // 3. Modifying ONLY `Call.after` must be detected by align_calls and diff_manifests.
    let mut cand_after = ref_m.clone();
    cand_after.programs.get_mut("decode").unwrap().calls[3].after = vec![2];
    let raw_after =
        align_calls(&ref_m.programs["decode"].calls, &cand_after.programs["decode"].calls, &BTreeMap::new());
    assert_eq!(raw_after, vec![(3..4, 3..4)]);
    let diff_after = diff_manifests(&ref_m, &cand_after);
    assert_eq!(diff_after.programs[0].spans.len(), 1, "Call.after edit must not be missed");
    assert_eq!(diff_after.programs[0].spans[0].a_range(), 3..4);
    assert_eq!(diff_after.programs[0].spans[0].b_range(), 3..4);

    // 4. Modifying the State touched by a span must flip `frontier_match` to false.
    let mut cand_state = ref_m.clone();
    let st_spec = cand_state.states.remove("st_a").unwrap();
    cand_state.states.insert("st_b".into(), st_spec);
    cand_state.programs.get_mut("decode").unwrap().calls[3].args[3] =
        kaze_edge_manifest::CallArg::State { state: "st_b".into(), offset: 0 };
    verify(&cand_state, None).expect("cand_state verifies");
    let diff_state = diff_manifests(&ref_m, &cand_state);
    assert!(diff_state.frontier_mismatch, "state footprint change must trigger frontier_mismatch");
    assert_eq!(diff_state.programs[0].spans.len(), 1);
    assert!(!diff_state.programs[0].spans[0].frontier_match);
}

#[test]
fn npy_rejects_big_endian_and_dump_dir_flags_length_mismatch() {
    let root = temp_dir("npy-and-len");

    let make_raw_npy = |descr: &str, payload: &[u8]| -> Vec<u8> {
        let hdr_dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (2,), }}");
        let pad_len = (16 - ((10 + hdr_dict.len() + 1) % 16)) % 16;
        let hdr = format!("{hdr_dict}{}\n", " ".repeat(pad_len));
        let mut npy = Vec::new();
        npy.extend_from_slice(b"\x93NUMPY\x01\x00");
        npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        npy.extend_from_slice(hdr.as_bytes());
        npy.extend_from_slice(payload);
        npy
    };

    // Big-endian >f4 and >f8 and ambiguous 'f4' must be rejected fail-closed.
    let be_f4 = root.join("be_f4.npy");
    std::fs::write(&be_f4, make_raw_npy(">f4", &[0u8; 8])).unwrap();
    let err = load_npy_to_f64(&be_f4).unwrap_err();
    assert!(err.to_string().contains("big-endian"), "unexpected err: {err}");

    let be_f8 = root.join("be_f8.npy");
    std::fs::write(&be_f8, make_raw_npy(">f8", &[0u8; 16])).unwrap();
    assert!(load_npy_to_f64(&be_f8).is_err());

    let ambig_f4 = root.join("ambig_f4.npy");
    std::fs::write(&ambig_f4, make_raw_npy("f4", &[0u8; 8])).unwrap();
    assert!(load_npy_to_f64(&ambig_f4).is_err());

    // Little-endian <f4 succeeds cleanly.
    let le_f4 = root.join("le_f4.npy");
    std::fs::write(&le_f4, make_raw_npy("<f4", &f32_bytes(&[1.5, -2.25]))).unwrap();
    assert_eq!(load_npy_to_f64(&le_f4).unwrap(), vec![1.5, -2.25]);

    // compare_dump_dirs records length_mismatch when ref and cand tensor sizes differ.
    let dir_a = root.join("dump_a");
    let dir_b = root.join("dump_b");
    let ea = write_tensor_dump(
        &dir_a,
        "step_0_logits",
        DType::F32,
        vec![4],
        &f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        Some(0),
        true,
    )
    .unwrap();
    let eb = write_tensor_dump(&dir_b, "step_0_logits", DType::F32, vec![2], &f32_bytes(&[1.0, 2.0]), Some(0), true)
        .unwrap();
    write_dump_index(
        &dir_a,
        &DumpIndex { model: "m".into(), prompt_tokens: vec![1], generated_tokens: vec![0], tensors: vec![ea] },
    )
    .unwrap();
    write_dump_index(
        &dir_b,
        &DumpIndex { model: "m".into(), prompt_tokens: vec![1], generated_tokens: vec![0], tensors: vec![eb] },
    )
    .unwrap();

    let rep = compare_dump_dirs(&dir_a, &dir_b).unwrap();
    assert!(rep.length_mismatch);
    assert_eq!(rep.length_mismatches.len(), 1);
    assert!(!rep.passes_thresholds(0.99, 0.05));

    let _ = std::fs::remove_dir_all(&root);
}

struct MockTarget {
    manifest: Manifest,
    calib: BTreeMap<String, ConstValue>,
    buffers: BTreeMap<String, Vec<u8>>,
    states: BTreeMap<String, (u64, u64)>,
    force_eager: bool,
    graph_captures: u64,
    graph_launches: u64,
    host_func_calls: u64,
    captured: bool,
    /// Offset added to op_b output (simulates candidate divergence or replay #2 bug).
    op_b_bias: f32,
    /// When true, corrupts the 2nd CUDA Graph launch (simulates dirty monotonic doorbell).
    corrupt_second_graph_launch: bool,
    /// When true, refuses to shrink state active bytes (simulates zero-unmap bug).
    refuse_vmm_shrink: bool,
}

impl MockTarget {
    fn new(manifest: Manifest, op_b_bias: f32) -> Self {
        let mut buffers = BTreeMap::new();
        buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        buffers.insert("mid".into(), vec![0u8; 16]);
        buffers.insert("y".into(), vec![0u8; 16]);
        let mut states = BTreeMap::new();
        states.insert("cache".into(), (0x1000_0000, 8 * 1024 * 1024));
        Self {
            manifest,
            calib: BTreeMap::new(),
            buffers,
            states,
            force_eager: false,
            graph_captures: 0,
            graph_launches: 0,
            host_func_calls: 0,
            captured: false,
            op_b_bias,
            corrupt_second_graph_launch: false,
            refuse_vmm_shrink: false,
        }
    }

    fn eval_call(&mut self, call: &Call, corrupt_replay: bool) {
        let read_f32s = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        match call.op.as_str() {
            "op_a" => {
                let x = read_f32s(&self.buffers["x"]);
                let mid: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
                self.buffers.insert("mid".into(), f32_bytes(&mid));
            }
            "op_b" => {
                let mid = read_f32s(&self.buffers["mid"]);
                let bias = if corrupt_replay { -50.0 } else { self.op_b_bias };
                let y: Vec<f32> = mid.iter().map(|v| v + 1.0 + bias).collect();
                self.buffers.insert("y".into(), f32_bytes(&y));
            }
            _ => {}
        }
    }
}

impl BufferAccess for MockTarget {
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
        let src = self.buffers.get(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
        if dst.len() > src.len() {
            return Err(TestError::Invalid("copy_d2h overflow".into()));
        }
        dst.copy_from_slice(&src[..dst.len()]);
        Ok(())
    }

    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
        let dst = self.buffers.get_mut(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
        if src.len() > dst.len() {
            return Err(TestError::Invalid("copy_h2d overflow".into()));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    }
}

impl ReplayTarget for MockTarget {
    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
        &self.calib
    }

    fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
        self.buffers.get(name).map(Vec::len).ok_or_else(|| TestError::Invalid(format!("missing `{name}`")))
    }

    fn force_eager(&self) -> bool {
        self.force_eager
    }

    fn set_force_eager(&mut self, force: bool) {
        self.force_eager = force;
    }

    fn run_program(&mut self, name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
        let prog = self
            .manifest
            .programs
            .get(name)
            .ok_or_else(|| TestError::Invalid(format!("unknown program `{name}`")))?
            .clone();
        let use_graph = prog.graph && !self.force_eager;
        if use_graph {
            if !self.captured {
                self.captured = true;
                self.graph_captures += 1;
            }
            self.graph_launches += 1;
        }
        let corrupt = use_graph && self.corrupt_second_graph_launch && self.graph_launches >= 2;
        for c in &prog.calls {
            self.eval_call(c, corrupt);
        }
        Ok(())
    }

    fn run_program_with_hook(
        &mut self,
        name: &str,
        _vars: &BTreeMap<String, u64>,
        hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
    ) -> Result<(), TestError> {
        let prog = self
            .manifest
            .programs
            .get(name)
            .ok_or_else(|| TestError::Invalid(format!("unknown program `{name}`")))?
            .clone();
        for (cidx, c) in prog.calls.iter().enumerate() {
            self.eval_call(c, false);
            hook(cidx, c, self)?;
        }
        Ok(())
    }

    fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
        self.buffers.insert("mid".into(), vec![0u8; 16]);
        self.buffers.insert("y".into(), vec![0u8; 16]);
        Ok(())
    }

    fn state_info(&self, state_name: &str) -> Option<(u64, u64)> {
        self.states.get(state_name).copied()
    }

    fn set_state_active_bytes(&mut self, state_name: &str, target_bytes: u64) -> Result<u64, TestError> {
        let entry = self
            .states
            .get_mut(state_name)
            .ok_or_else(|| TestError::Invalid(format!("unknown state `{state_name}`")))?;
        if self.refuse_vmm_shrink && target_bytes < entry.1 {
            return Ok(entry.1);
        }
        entry.1 = target_bytes;
        Ok(entry.1)
    }

    fn graph_stats(&self) -> (u64, u64, u64) {
        (self.graph_captures, self.graph_launches, self.host_func_calls)
    }
}

fn simple_two_op_manifest(op_b_entry: &str) -> Manifest {
    let json = format!(
        r#"{{
          "schema_version": "edge-1",
          "model": "mock-{op_b_entry}",
          "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
          "buffers": {{
            "x":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
            "mid": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" }},
            "y":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
          }},
          "modules": {{
            "m": {{
              "target": "cubin",
              "source": "a.cubin",
              "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
            }}
          }},
          "ops": {{
            "op_a": {{
              "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "a_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
            }},
            "op_b": {{
              "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "{op_b_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
            }}
          }},
          "programs": {{
            "decode": {{
              "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
              "graph": true,
              "calls": [
                {{ "op": "op_a", "args": [{{ "buf": "x" }}, {{ "buf": "mid" }}] }},
                {{ "op": "op_b", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
              ]
            }}
          }}
        }}"#
    );
    Manifest::from_json_str(&json).unwrap()
}

#[test]
fn pure_cpu_replay_target_invariants_and_sequential_span_replay() {
    let ref_m = simple_two_op_manifest("b_k_v1");
    let cand_m = simple_two_op_manifest("b_k_v2");
    let vars = BTreeMap::new();

    // 1. Eager vs Graph: passes on 2 clean launches (1 capture, 2 launches, 0 host_func).
    let mut target = MockTarget::new(ref_m.clone(), 0.0);
    let eg_ok = check_eager_vs_graph_invariance(&mut target, "decode", &vars, "y", DType::F32, 0.999, 0.05, &mut |t| {
        t.copy_h2d("x", &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
    })
    .unwrap();
    assert_eq!(eg_ok.status, InvariantStatus::Pass, "{eg_ok:?}");
    assert_eq!(target.graph_stats(), (1, 2, 0));

    // 2. Eager vs Graph: catches dirty monotonic doorbell on 2nd CUDA Graph launch!
    let mut buggy = MockTarget::new(ref_m.clone(), 0.0);
    buggy.corrupt_second_graph_launch = true;
    let eg_bad = check_eager_vs_graph_invariance(&mut buggy, "decode", &vars, "y", DType::F32, 0.999, 0.05, &mut |t| {
        t.copy_h2d("x", &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
    })
    .unwrap();
    assert_eq!(eg_bad.status, InvariantStatus::Fail, "2nd graph launch divergence must fail");

    // 3. VMM resize: Skipped when shrink_bytes >= orig_active, Fail when 0 bytes unmapped, Pass when shrunk & regrown.
    let mut vmm_t = MockTarget::new(ref_m.clone(), 0.0);
    let vmm_skip = check_vmm_resize_invariance(
        &mut vmm_t,
        "cache",
        8 * 1024 * 1024,
        &mut |t| {
            t.run_program("decode", &vars)?;
            let mut out = vec![0u8; 16];
            t.copy_d2h("y", &mut out)?;
            Ok(out)
        },
        DType::F32,
        0.999,
        0.05,
    )
    .unwrap();
    assert_eq!(vmm_skip.status, InvariantStatus::Skipped);

    vmm_t.refuse_vmm_shrink = true;
    let vmm_zero_unmap = check_vmm_resize_invariance(
        &mut vmm_t,
        "cache",
        4 * 1024 * 1024,
        &mut |t| {
            t.run_program("decode", &vars)?;
            let mut out = vec![0u8; 16];
            t.copy_d2h("y", &mut out)?;
            Ok(out)
        },
        DType::F32,
        0.999,
        0.05,
    )
    .unwrap();
    assert_eq!(vmm_zero_unmap.status, InvariantStatus::Fail, "0 bytes unmapped must not pass");

    vmm_t.refuse_vmm_shrink = false;
    let vmm_ok = check_vmm_resize_invariance(
        &mut vmm_t,
        "cache",
        4 * 1024 * 1024,
        &mut |t| {
            t.run_program("decode", &vars)?;
            let mut out = vec![0u8; 16];
            t.copy_d2h("y", &mut out)?;
            Ok(out)
        },
        DType::F32,
        0.999,
        0.05,
    )
    .unwrap();
    assert_eq!(vmm_ok.status, InvariantStatus::Pass, "{vmm_ok:?}");

    // 4. Sequential capture_span_reference -> drop(target_a) -> replay_span_candidate.
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let captured = {
        let mut target_a = MockTarget::new(ref_m.clone(), 0.0);
        capture_span_reference(&mut target_a, &cand_m, &cfg).unwrap()
        // target_a dropped here before target_b is constructed!
    };
    assert!(captured.has_replayable_spans());
    assert_eq!(captured.planned_span_count(), 1);

    let mut target_b_good = MockTarget::new(cand_m.clone(), 0.001);
    let rep_ok = replay_span_candidate(&captured, &mut target_b_good).unwrap();
    assert_eq!(rep_ok.verdict, SpanReplayVerdict::Pass, "{rep_ok:?}");

    let mut target_b_bad = MockTarget::new(cand_m.clone(), 10.0);
    let rep_bad = replay_span_candidate(&captured, &mut target_b_bad).unwrap();
    assert_eq!(rep_bad.verdict, SpanReplayVerdict::Fail, "{rep_bad:?}");

    // 5. Verify `ReplayTarget` is object-safe (`&mut dyn ReplayTarget`) for run_span_replay.
    let mut dyn_a = MockTarget::new(ref_m, 0.0);
    let mut dyn_b = MockTarget::new(cand_m, 0.001);
    let dyn_ref: &mut dyn ReplayTarget = &mut dyn_a;
    let dyn_cand: &mut dyn ReplayTarget = &mut dyn_b;
    let rep_dyn = run_span_replay(dyn_ref, dyn_cand, &cfg).unwrap();
    assert_eq!(rep_dyn.verdict, SpanReplayVerdict::Pass);
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect()
}

fn cross_dtype_two_op_manifest(op_b_entry: &str, y_dtype: &str, y_len: usize) -> Manifest {
    let json = format!(
        r#"{{
          "schema_version": "edge-1",
          "model": "mock-{op_b_entry}-{y_dtype}",
          "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
          "buffers": {{
            "x":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
            "mid": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" }},
            "y":   {{ "arena": "vram", "dtype": "{y_dtype}", "shape": [{y_len}], "kind": "output" }}
          }},
          "modules": {{
            "m": {{
              "target": "cubin",
              "source": "a.cubin",
              "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
            }}
          }},
          "ops": {{
            "op_a": {{
              "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "a_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
            }},
            "op_b": {{
              "params": ["in buffer<f32>@vram", "out buffer<{y_dtype}>@vram"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "{op_b_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
            }}
          }},
          "programs": {{
            "decode": {{
              "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
              "graph": true,
              "calls": [
                {{ "op": "op_a", "args": [{{ "buf": "x" }}, {{ "buf": "mid" }}] }},
                {{ "op": "op_b", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
              ]
            }}
          }}
        }}"#
    );
    let m = Manifest::from_json_str(&json).unwrap();
    verify(&m, None).expect("cross-dtype manifest verifies");
    m
}

struct TypedMockTarget {
    manifest: Manifest,
    calib: BTreeMap<String, ConstValue>,
    buffers: BTreeMap<String, Vec<u8>>,
    y_dtype: DType,
    y_len: usize,
    op_b_bias: f32,
}

impl TypedMockTarget {
    fn new(manifest: Manifest, y_dtype: DType, y_len: usize, op_b_bias: f32) -> Self {
        let mut buffers = BTreeMap::new();
        buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        buffers.insert("mid".into(), vec![0u8; 16]);
        let y_bytes = usize::try_from(y_dtype.checked_bytes_for_elems(y_len as u64).unwrap()).unwrap();
        buffers.insert("y".into(), vec![0u8; y_bytes]);
        Self { manifest, calib: BTreeMap::new(), buffers, y_dtype, y_len, op_b_bias }
    }

    fn eval_call(&mut self, call: &Call) {
        let read_f32s = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        match call.op.as_str() {
            "op_a" => {
                let x = read_f32s(&self.buffers["x"]);
                let mid: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
                self.buffers.insert("mid".into(), f32_bytes(&mid));
            }
            "op_b" => {
                let mid = read_f32s(&self.buffers["mid"]);
                let y_vals: Vec<f32> = mid.iter().take(self.y_len).map(|v| v + 1.0 + self.op_b_bias).collect();
                let raw = match self.y_dtype {
                    DType::Bf16 => bf16_bytes(&y_vals),
                    DType::F32 => f32_bytes(&y_vals),
                    other => panic!("unexpected dtype in TypedMockTarget: {other}"),
                };
                self.buffers.insert("y".into(), raw);
            }
            _ => {}
        }
    }
}

impl BufferAccess for TypedMockTarget {
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
        let src = self.buffers.get(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
        if dst.len() > src.len() {
            return Err(TestError::Invalid(format!(
                "copy_d2h overflow on `{buf_name}`: requested {} B, alloc {} B",
                dst.len(),
                src.len()
            )));
        }
        dst.copy_from_slice(&src[..dst.len()]);
        Ok(())
    }

    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
        let dst = self.buffers.get_mut(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
        if src.len() > dst.len() {
            return Err(TestError::Invalid(format!(
                "copy_h2d overflow on `{buf_name}`: provided {} B, alloc {} B",
                src.len(),
                dst.len()
            )));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    }
}

impl ReplayTarget for TypedMockTarget {
    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
        &self.calib
    }

    fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
        self.buffers.get(name).map(Vec::len).ok_or_else(|| TestError::Invalid(format!("missing `{name}`")))
    }

    fn set_force_eager(&mut self, _force: bool) {}

    fn run_program(&mut self, name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
        let calls = self.manifest.programs[name].calls.clone();
        for c in &calls {
            self.eval_call(c);
        }
        Ok(())
    }

    fn run_program_with_hook(
        &mut self,
        name: &str,
        _vars: &BTreeMap<String, u64>,
        hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
    ) -> Result<(), TestError> {
        let calls = self.manifest.programs[name].calls.clone();
        for (cidx, c) in calls.iter().enumerate() {
            self.eval_call(c);
            hook(cidx, c, self)?;
        }
        Ok(())
    }

    fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
        self.buffers.insert("mid".into(), vec![0u8; 16]);
        let y_bytes = usize::try_from(self.y_dtype.checked_bytes_for_elems(self.y_len as u64).unwrap()).unwrap();
        self.buffers.insert("y".into(), vec![0u8; y_bytes]);
        Ok(())
    }

    fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
        None
    }

    fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
        Err(TestError::Invalid(format!("unknown state `{state_name}`")))
    }

    fn graph_stats(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }
}

#[test]
fn cross_dtype_output_span_replay_bf16_and_f32() {
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };

    // 1. bf16 reference (8 B) vs f32 candidate (16 B) -> must validate bytes_b, read 16 B from cand, and PASS.
    let ref_bf16_m = cross_dtype_two_op_manifest("b_k_bf16", "bf16", 4);
    let cand_f32_m = cross_dtype_two_op_manifest("b_k_f32", "f32", 4);
    let captured = {
        let mut target_a = TypedMockTarget::new(ref_bf16_m.clone(), DType::Bf16, 4, 0.0);
        capture_span_reference(&mut target_a, &cand_f32_m, &cfg).unwrap()
    };
    assert!(captured.has_replayable_spans());
    let mut target_b_ok = TypedMockTarget::new(cand_f32_m.clone(), DType::F32, 4, 0.001);
    let rep_ok = replay_span_candidate(&captured, &mut target_b_ok).unwrap();
    assert_eq!(rep_ok.verdict, SpanReplayVerdict::Pass, "{rep_ok:?}");
    assert_eq!(rep_ok.spans.len(), 1);
    assert_eq!(rep_ok.spans[0].outputs.len(), 1);
    assert_eq!(rep_ok.spans[0].outputs[0].dtype, "bf16->f32");
    assert!(rep_ok.spans[0].outputs[0].pass);
    assert_eq!(rep_ok.spans[0].outputs[0].metrics.n_elems, 4);
    assert!(rep_ok.spans[0].outputs[0].metrics.cosine_similarity > 0.9999);

    // 2. Divergent f32 candidate against bf16 reference must FAIL (not silently truncate or pass).
    let mut target_b_bad = TypedMockTarget::new(cand_f32_m.clone(), DType::F32, 4, 10.0);
    let rep_bad = replay_span_candidate(&captured, &mut target_b_bad).unwrap();
    assert_eq!(rep_bad.verdict, SpanReplayVerdict::Fail, "{rep_bad:?}");
    assert!(!rep_bad.spans[0].outputs[0].pass);

    // 3. Reverse direction: f32 reference (16 B) vs bf16 candidate (8 B) must also replay cleanly and PASS.
    let mut ref_f32_t = TypedMockTarget::new(cand_f32_m, DType::F32, 4, 0.0);
    let mut cand_bf16_t = TypedMockTarget::new(ref_bf16_m.clone(), DType::Bf16, 4, 0.0);
    let rep_rev = run_span_replay(&mut ref_f32_t, &mut cand_bf16_t, &cfg).unwrap();
    assert_eq!(rep_rev.verdict, SpanReplayVerdict::Pass, "{rep_rev:?}");
    assert_eq!(rep_rev.spans[0].outputs[0].dtype, "f32->bf16");
    assert_eq!(rep_rev.spans[0].outputs[0].metrics.n_elems, 4);

    // 4. Same raw byte size (8 B) but different element counts (bf16 [4] vs f32 [2]) must be Inconclusive.
    let cand_f32_short_m = cross_dtype_two_op_manifest("b_k_f32_short", "f32", 2);
    let mut ref_bf16_t = TypedMockTarget::new(ref_bf16_m, DType::Bf16, 4, 0.0);
    let mut cand_short_t = TypedMockTarget::new(cand_f32_short_m, DType::F32, 2, 0.0);
    let rep_short = run_span_replay(&mut ref_bf16_t, &mut cand_short_t, &cfg).unwrap();
    assert_eq!(rep_short.verdict, SpanReplayVerdict::Inconclusive, "{rep_short:?}");
    assert!(rep_short.spans[0].reason.contains("live byte size mismatch"), "reason: {}", rep_short.spans[0].reason);
}

#[test]
fn diff_and_replay_worker_state_entries_and_monotonic_signal_buf() {
    // (a) DMA worker reading a host weight buffer + plan and writing a State (`expert_cache`)
    //     with `w.signal.buf` (`mb.ok`) NOT duplicated in `w.writes` and NOT passed to `publish`.
    let dma_state_json = r#"{
      "schema_version": "edge-1",
      "model": "worker-state-ref",
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "vmm":     { "tier": "vram_vmm", "chunk_mib": 2 },
        "host_w":  { "tier": "host_pinned" },
        "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
      },
      "states": {
        "expert_cache": { "arena": "vmm", "kind": "byte_pool", "min_bytes": 2097152 }
      },
      "buffers": {
        "x":        { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "host_w":   { "arena": "host_w", "dtype": "f32", "shape": [4], "kind": "weight", "bind": [{ "tensor": "host.w" }] },
        "dma_plan": { "arena": "mailbox", "dtype": "u64", "shape": [4], "align": 64, "kind": "workspace" },
        "y":        { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" },
        "mb.go":    { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.ok":    { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
      },
      "modules": {
        "m_gpu": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        }
      },
      "ops": {
        "plan_and_kick": {
          "params": ["in buffer<f32>@vram", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "kick_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "wait_ok": {
          "params": ["in buffer<u64>@mailbox"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "consume_cache": {
          "params": ["in buffer<f32>@vram", "in state@vmm", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "use_k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "workers": {
        "dma_w": {
          "device": "dma",
          "watch": { "buf": "mb.go", "mode": "monotonic_u64", "clear_on_ack": false },
          "reads": ["host_w", "dma_plan"],
          "writes": ["expert_cache"],
          "op": "extern:dma_gather_batch",
          "args": [{ "buf": "host_w" }, { "state": "expert_cache" }, { "buf": "dma_plan" }],
          "signal": { "buf": "mb.ok", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": true,
          "active_workers": ["dma_w"],
          "calls": [
            {
              "op": "plan_and_kick",
              "triggers_worker": "dma_w",
              "bypass_signals": ["mb.ok"],
              "args": [{ "buf": "x" }, { "buf": "dma_plan" }, { "buf": "mb.go" }, { "buf": "mb.ok" }]
            },
            {
              "op": "wait_ok",
              "args": [{ "buf": "mb.ok" }]
            },
            {
              "op": "consume_cache",
              "args": [{ "buf": "x" }, { "state": "expert_cache" }, { "buf": "y" }]
            }
          ]
        }
      }
    }"#;

    let ref_m = Manifest::from_json_str(dma_state_json).unwrap();
    verify(&ref_m, None).expect("dma state worker manifest verifies");

    // `expert_cache` MUST go into `state_writes` (never buffer `writes` or `reads`),
    // `mb.ok` MUST be in `writes` (from `w.signal.buf`), and `mb.go` MUST be in `reads`.
    let acc = call_access(&ref_m, "decode", 0..2);
    assert!(acc.state_writes.contains("expert_cache"), "state write missing: {acc:?}");
    assert!(!acc.writes.contains("expert_cache"), "state leaked into buffer writes: {acc:?}");
    assert!(!acc.reads.contains("expert_cache"), "state leaked into buffer reads: {acc:?}");
    assert!(acc.writes.contains("mb.ok"), "w.signal.buf missing from writes: {acc:?}");
    assert!(acc.reads.contains("mb.go"), "w.watch.buf missing from reads: {acc:?}");

    // Monotonic-epoch `memop:wait_u64_ge` reads `mb.ok`, which is written by `w.signal.buf`:
    // neither `mb.ok` nor `expert_cache` may appear in external `frontier_inputs`.
    let finputs = frontier_inputs(&ref_m, "decode", 0..2);
    assert_eq!(finputs, ["x".to_string()].into_iter().collect(), "unexpected frontier_inputs: {finputs:?}");

    // Candidate modifies `plan_and_kick` -> expanded span covers `0..3` (`plan_and_kick..=consume_cache`)
    // because `dma_w` writes `expert_cache` (a State) and `consume_cache` is its downstream
    // observable buffer-writing consumer (mixed buffer+State verification).
    let mut cand_m = ref_m.clone();
    cand_m.model = "worker-state-cand".into();
    if let kaze_edge_manifest::Launch::Module(ref mut ml) =
        cand_m.ops.get_mut("plan_and_kick").unwrap().implementation.launches[0]
    {
        ml.entry = "kick_k_v2".into();
    }
    verify(&cand_m, None).expect("cand dma state worker manifest verifies");

    let diff = diff_manifests(&ref_m, &cand_m);
    assert!(!diff.frontier_mismatch);
    assert_eq!(diff.programs[0].spans.len(), 1);
    assert_eq!(diff.programs[0].spans[0].a_range(), 0..3);
    assert!(diff.programs[0].spans[0].frontier_match);

    // Verify `plan_span_reference` + `run_span_replay` succeed AND actually catch `expert_cache` corruption
    // via downstream `consume_cache` (`y`).
    struct WorkerMockTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
        expert_cache: Vec<f32>,
        corrupt_state: bool,
    }
    impl WorkerMockTarget {
        fn new(manifest: Manifest, corrupt_state: bool) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
            buffers.insert("host_w".into(), f32_bytes(&[1.0, 1.0, 1.0, 1.0]));
            buffers.insert("dma_plan".into(), vec![0u8; 32]);
            buffers.insert("y".into(), vec![0u8; 16]);
            buffers.insert("mb.go".into(), vec![0u8; 8]);
            buffers.insert("mb.ok".into(), vec![0u8; 8]);
            Self { manifest, calib: BTreeMap::new(), buffers, expert_cache: vec![0.0; 4], corrupt_state }
        }
        fn eval(&mut self, call: &Call) {
            match call.op.as_str() {
                "plan_and_kick" => {
                    self.buffers
                        .insert("dma_plan".into(), [1u64, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect());
                    self.buffers.insert("mb.go".into(), 1u64.to_le_bytes().to_vec());
                    // Simulate resident DMA worker populating `expert_cache` and signaling `mb.ok`.
                    self.expert_cache =
                        if self.corrupt_state { vec![99.0, -99.0, 42.0, -42.0] } else { vec![2.0, 3.0, 4.0, 5.0] };
                    self.buffers.insert("mb.ok".into(), 1u64.to_le_bytes().to_vec());
                }
                "consume_cache" => {
                    let x: Vec<f32> =
                        self.buffers["x"].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let y: Vec<f32> = x.iter().zip(&self.expert_cache).map(|(a, b)| a + b).collect();
                    self.buffers.insert("y".into(), f32_bytes(&y));
                }
                _ => {}
            }
        }
    }
    impl BufferAccess for WorkerMockTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            let src = self.buffers.get(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
            dst.copy_from_slice(&src[..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            let dst =
                self.buffers.get_mut(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
            dst[..src.len()].copy_from_slice(src);
            Ok(())
        }
    }
    impl ReplayTarget for WorkerMockTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            self.buffers.get(name).map(Vec::len).ok_or_else(|| TestError::Invalid(format!("missing `{name}`")))
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for c in &calls {
                self.eval(c);
            }
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (cidx, c) in calls.iter().enumerate() {
                self.eval(c);
                hook(cidx, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.buffers.insert("dma_plan".into(), vec![0u8; 32]);
            self.buffers.insert("mb.go".into(), vec![0u8; 8]);
            self.buffers.insert("mb.ok".into(), vec![0u8; 8]);
            self.buffers.insert("y".into(), vec![0u8; 16]);
            self.expert_cache.fill(0.0);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(format!("unknown state `{state_name}`")))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let mut ref_t = WorkerMockTarget::new(ref_m.clone(), false);
    let mut cand_t = WorkerMockTarget::new(cand_m.clone(), false);
    let rep = run_span_replay(&mut ref_t, &mut cand_t, &cfg).unwrap();
    assert_eq!(rep.verdict, SpanReplayVerdict::Pass, "worker state span must replay cleanly: {rep:?}");
    assert_eq!(rep.spans[0].input_buffers, vec!["x".to_string()]);
    assert!(rep.spans[0].outputs.iter().any(|o| o.buffer == "y"));
    assert!(!rep.spans[0].outputs.iter().any(|o| o.buffer == "expert_cache"));

    // Corrupting `expert_cache` while keeping `dma_plan`/`mb.go`/`mb.ok` identical MUST FAIL via `y`!
    let mut ref_t2 = WorkerMockTarget::new(ref_m.clone(), false);
    let mut cand_bad_t = WorkerMockTarget::new(cand_m, true);
    let rep_bad = run_span_replay(&mut ref_t2, &mut cand_bad_t, &cfg).unwrap();
    assert_eq!(
        rep_bad.verdict,
        SpanReplayVerdict::Fail,
        "corrupted expert_cache must fail via consume_cache: {rep_bad:?}"
    );

    // (b) Also verify `w.reads` referencing a `State` routes into `state_reads` (not buffer `reads`
    //     or `frontier_inputs`) and `clear_on_ack` toggles `w.watch.buf` in `acc.writes`.
    let mut state_read_m = ref_m;
    let ec = state_read_m.states["expert_cache"].clone();
    state_read_m.states.insert("src_pool".into(), ec);
    let w = state_read_m.workers.get_mut("dma_w").unwrap();
    w.reads = vec!["src_pool".into(), "dma_plan".into()];
    w.args[0] =
        kaze_edge_manifest::WorkerArg::Call(kaze_edge_manifest::CallArg::State { state: "src_pool".into(), offset: 0 });
    // Add a standalone call triggering `dma_w` without writing `mb.go` to isolate watch/clear_on_ack tracking.
    let noop_op = kaze_edge_manifest::OpSpec {
        params: vec![],
        scratch: BTreeMap::new(),
        implementation: kaze_edge_manifest::OpImpl {
            launches: vec![kaze_edge_manifest::Launch::Module(kaze_edge_manifest::ModuleLaunch {
                module: "m_gpu".into(),
                entry: "noop_k".into(),
                grid: Some([
                    kaze_edge_manifest::Expr::Int(1),
                    kaze_edge_manifest::Expr::Int(1),
                    kaze_edge_manifest::Expr::Int(1),
                ]),
                block: Some([32, 1, 1]),
                shared_mem: None,
                params: None,
                args: None,
                when: None,
            })],
        },
    };
    state_read_m.ops.insert("noop_trig".into(), noop_op);
    state_read_m.programs.get_mut("decode").unwrap().calls.push(Call {
        op: "noop_trig".into(),
        args: vec![],
        lane: 0,
        after: vec![],
        update_on: vec![],
        triggers_worker: Some("dma_w".into()),
        bypass_signals: vec!["mb.ok".into()],
        preserve_on_reset: false,
        label: None,
    });

    let acc_no_clear = call_access(&state_read_m, "decode", 3..4);
    assert!(acc_no_clear.state_reads.contains("src_pool"));
    assert!(acc_no_clear.state_writes.contains("expert_cache"));
    assert!(!acc_no_clear.reads.contains("src_pool"));
    assert!(!acc_no_clear.writes.contains("expert_cache"));
    assert!(acc_no_clear.reads.contains("mb.go"));
    assert!(!acc_no_clear.writes.contains("mb.go"), "clear_on_ack=false must not mark watch.buf as written");
    assert!(acc_no_clear.writes.contains("mb.ok"));

    let fin_no_clear = frontier_inputs(&state_read_m, "decode", 3..4);
    assert!(fin_no_clear.contains("mb.go"), "unwritten watch.buf must be a frontier input");
    assert!(fin_no_clear.contains("dma_plan"));
    assert!(!fin_no_clear.contains("src_pool"));
    assert!(!fin_no_clear.contains("expert_cache"));

    state_read_m.workers.get_mut("dma_w").unwrap().watch.clear_on_ack = true;
    let acc_clear = call_access(&state_read_m, "decode", 3..4);
    assert!(acc_clear.writes.contains("mb.go"), "clear_on_ack=true must mark watch.buf as written");
}

#[test]
fn in_memory_logits_gate_matches_disk_gate_for_recording_and_oracle_dirs() {
    let root = temp_dir("in-mem-logits");
    let rec_ref_dir = root.join("ref_recording");
    let npy_ref_dir = root.join("ref_npy");
    let cand_disk_dir = root.join("cand_disk");
    std::fs::create_dir_all(&npy_ref_dir).unwrap();

    let mut ref_steps = BTreeMap::new();
    ref_steps.insert("prefill_last_logits".to_string(), vec![5.0, 1.0, 0.0, -2.0]);
    ref_steps.insert("step_0_logits".to_string(), vec![1.0, 4.5, 0.5, -1.0]);
    ref_steps.insert("step_1_logits".to_string(), vec![0.0, 0.2, 3.8, -0.5]);

    let mut cand_steps = BTreeMap::new();
    cand_steps.insert("prefill_last_logits".to_string(), vec![4.98, 1.01, 0.0, -2.0]);
    cand_steps.insert("step_0_logits".to_string(), vec![1.01, 4.49, 0.5, -1.0]);
    cand_steps.insert("step_1_logits".to_string(), vec![0.0, 0.21, 3.79, -0.5]);

    let ref_rec = LogitsRecording::from_f64_steps("ref-model", None, vec![1, 2], vec![0, 1], 4, &ref_steps).unwrap();
    let cand_rec = LogitsRecording::from_f64_steps("cand-model", None, vec![1, 2], vec![0, 1], 4, &cand_steps).unwrap();

    write_logits_recording(&rec_ref_dir, &ref_rec).unwrap();
    write_logits_recording(&cand_disk_dir, &cand_rec).unwrap();
    for (name, vals) in &ref_steps {
        let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        std::fs::write(npy_ref_dir.join(format!("{name}.npy")), make_npy_f32(&f32s)).unwrap();
    }

    // 1. Recording ref_dir vs in-memory candidate matches disk-roundtripped gate identically.
    let disk_rep = evaluate_e2e_logits_gate(&rec_ref_dir, &cand_disk_dir, 0.999, 0.05).unwrap();
    let mem_rep = evaluate_e2e_logits_gate_in_memory(&rec_ref_dir, &cand_rec, 0.999, 0.05).unwrap();
    assert!(mem_rep.pass);
    assert_eq!(mem_rep.steps_compared, disk_rep.steps_compared);
    assert_eq!(mem_rep.per_step, disk_rep.per_step);
    assert_eq!(mem_rep.max_kl_sym, disk_rep.max_kl_sym);
    assert_eq!(mem_rep.min_cosine_sim, disk_rep.min_cosine_sim);
    assert_eq!(mem_rep.cand_dir, "recording:cand-model");

    // 2. Oracle `.npy` ref_dir vs in-memory candidate matches disk-roundtripped gate identically.
    let npy_disk = evaluate_e2e_logits_gate(&npy_ref_dir, &cand_disk_dir, 0.999, 0.05).unwrap();
    let npy_mem = evaluate_e2e_logits_gate_in_memory(&npy_ref_dir, &cand_rec, 0.999, 0.05).unwrap();
    assert!(npy_mem.pass);
    assert_eq!(npy_mem.steps_compared, 3);
    assert_eq!(npy_mem.per_step, npy_disk.per_step);

    // 3. Pure in-memory `LogitsRecording` vs `LogitsRecording` (including cross-dtype bf16 vs f32).
    let mut bf16_step_bytes = BTreeMap::new();
    for (name, vals) in &ref_steps {
        let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        bf16_step_bytes.insert(name.clone(), bf16_bytes(&f32s));
    }
    let bf16_ref =
        LogitsRecording::new("ref-bf16", None, vec![1, 2], vec![0, 1], 4, DType::Bf16, bf16_step_bytes).unwrap();
    let rec_rep = evaluate_e2e_logits_recordings(&bf16_ref, &cand_rec, 0.999, 0.05).unwrap();
    assert!(rec_rep.pass, "cross-dtype in-memory recordings should pass: {rec_rep:?}");
    assert_eq!(rec_rep.steps_compared, 3);
    assert_eq!(rec_rep.ref_dir, "recording:ref-bf16");
    assert_eq!(rec_rep.cand_dir, "recording:cand-model");

    // 4. Missing step fails closed, and length mismatch returns Err.
    let mut cand_missing = cand_rec.clone();
    cand_missing.step_bytes.remove("step_1_logits");
    let miss_rep = evaluate_e2e_logits_recordings(&ref_rec, &cand_missing, 0.999, 0.05).unwrap();
    assert!(!miss_rep.pass);
    assert_eq!(miss_rep.missing_in_cand, vec!["step_1_logits"]);

    let mut short_steps = BTreeMap::new();
    short_steps.insert("prefill_last_logits".to_string(), vec![5.0, 1.0]);
    let short_rec = LogitsRecording::from_f64_steps("short", None, vec![1], vec![], 2, &short_steps).unwrap();
    assert!(evaluate_e2e_logits_recordings(&ref_rec, &short_rec, 0.999, 0.05).is_err());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn state_only_differing_op_coalesces_to_downstream_consumer_and_reports_trailing_state_only() {
    let make_state_manifest = |writer_entry: &str, consumer_reads_state: bool| {
        let (second_op, second_call) = if consumer_reads_state {
            (
                r#""read_kv": {
                  "params": ["in buffer<f32>@vram", "in state@vmm", "out buffer<f32>@vram"],
                  "impl": { "launches": [{ "module": "m_gpu", "entry": "read_kv_k", "grid": [1,1,1], "block": [32,1,1] }] }
                }"#,
                r#"{ "op": "read_kv", "args": [{ "buf": "x" }, { "state": "kv" }, { "buf": "y" }] }"#,
            )
        } else {
            (
                r#""copy_buf": {
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": { "launches": [{ "module": "m_gpu", "entry": "copy_buf_k", "grid": [1,1,1], "block": [32,1,1] }] }
                }"#,
                r#"{ "op": "copy_buf", "args": [{ "buf": "x" }, { "buf": "y" }] }"#,
            )
        };
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "state-only-span-test",
              "arenas": {{
                "vram": {{ "tier": "vram_static" }},
                "vmm":  {{ "tier": "vram_vmm" }}
              }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096 }}
              }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m_gpu": {{
                  "target": "cubin",
                  "source": "m.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "write_kv": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "{writer_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                {second_op}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": true,
                  "calls": [
                    {{ "op": "write_kv", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}] }},
                    {second_call}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("state-only test manifest verifies");
        m
    };

    struct StateMockTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
        kv_state: Vec<f32>,
    }
    impl StateMockTarget {
        fn new(manifest: Manifest) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect());
            buffers.insert("y".into(), vec![0u8; 16]);
            Self { manifest, calib: BTreeMap::new(), buffers, kv_state: vec![0.0; 4] }
        }
        fn eval(&mut self, c: &Call) {
            let x: Vec<f32> =
                self.buffers["x"].chunks_exact(4).map(|ch| f32::from_le_bytes(ch.try_into().unwrap())).collect();
            match c.op.as_str() {
                "write_kv" => {
                    for (dst, &src) in self.kv_state.iter_mut().zip(&x) {
                        *dst = src * 2.0;
                    }
                }
                "read_kv" => {
                    let out: Vec<u8> =
                        self.kv_state.iter().zip(&x).flat_map(|(&k, &xv)| (k + xv).to_le_bytes()).collect();
                    self.buffers.insert("y".into(), out);
                }
                "copy_buf" => {
                    let data = self.buffers["x"].clone();
                    self.buffers.insert("y".into(), data);
                }
                _ => {}
            }
        }
    }
    impl BufferAccess for StateMockTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            let src = self.buffers.get(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
            dst.copy_from_slice(&src[..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            let dst =
                self.buffers.get_mut(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
            dst[..src.len()].copy_from_slice(src);
            Ok(())
        }
    }
    impl ReplayTarget for StateMockTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            self.buffers.get(name).map(Vec::len).ok_or_else(|| TestError::Invalid(format!("missing `{name}`")))
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for c in &calls {
                self.eval(c);
            }
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (cidx, c) in calls.iter().enumerate() {
                self.eval(c);
                hook(cidx, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.kv_state.fill(0.0);
            self.buffers.insert("y".into(), vec![0u8; 16]);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(format!("unknown state `{state_name}`")))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    // Case A: State-only differing op with downstream reader coalesces cleanly to `0..2` and passes replay.
    let ref_a = make_state_manifest("write_kv_v1", true);
    let cand_a = make_state_manifest("write_kv_v2", true);
    let diff_a = diff_manifests(&ref_a, &cand_a);
    assert_eq!(diff_a.programs.len(), 1);
    assert_eq!(diff_a.programs[0].spans.len(), 1);
    assert_eq!((diff_a.programs[0].spans[0].a_start, diff_a.programs[0].spans[0].a_end), (0, 2));
    assert_eq!((diff_a.programs[0].spans[0].b_start, diff_a.programs[0].spans[0].b_end), (0, 2));
    assert!(diff_a.programs[0].spans[0].frontier_match);

    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let mut rt_a = StateMockTarget::new(ref_a);
    let mut ct_a = StateMockTarget::new(cand_a);
    let rep_a = run_span_replay(&mut rt_a, &mut ct_a, &cfg).unwrap();
    assert_eq!(rep_a.verdict, SpanReplayVerdict::Pass, "coalesced state-only span should pass: {rep_a:?}");
    assert_eq!(rep_a.spans.len(), 1);
    assert_eq!(rep_a.spans[0].outputs.len(), 1);
    assert_eq!(rep_a.spans[0].outputs[0].buffer, "y");

    // Case B: Trailing state-only differing op with no downstream reader stays tight (`0..1`) and reports
    // an informative persistent-state `Inconclusive` reason.
    let ref_b = make_state_manifest("write_kv_v1", false);
    let cand_b = make_state_manifest("write_kv_v2", false);
    let diff_b = diff_manifests(&ref_b, &cand_b);
    assert_eq!(diff_b.programs[0].spans.len(), 1);
    assert_eq!((diff_b.programs[0].spans[0].a_start, diff_b.programs[0].spans[0].a_end), (0, 1));
    assert_eq!((diff_b.programs[0].spans[0].b_start, diff_b.programs[0].spans[0].b_end), (0, 1));

    let mut rt_b = StateMockTarget::new(ref_b);
    let mut ct_b = StateMockTarget::new(cand_b);
    let rep_b = run_span_replay(&mut rt_b, &mut ct_b, &cfg).unwrap();
    assert_eq!(rep_b.verdict, SpanReplayVerdict::Inconclusive);
    assert!(
        rep_b.spans[0].reason.contains("kv") && rep_b.spans[0].reason.contains("persistent state"),
        "unexpected inconclusive reason: {}",
        rep_b.spans[0].reason
    );

    // Case C & D: Intervening unrelated buffer-writing op + state-only chain:
    //   - Case C (`write_kv -> copy_buf(out z) -> update_kv(inout kv) -> read_kv(in kv, out y)`):
    //     must coalesce all the way to `0..4` (NOT stop at `update_kv` `0..3` where only unrelated `z`
    //     would be compared!) and catch a broken candidate `write_kv`.
    //   - Case D (`write_kv -> copy_buf(out z) -> update_kv(inout kv)` with NO buffer-writing state
    //     consumer): must stay tight (`0..1`) and return `Inconclusive`, never falsely passing on `z`.
    let make_chain_manifest = |writer_entry: &str, with_final_reader: bool| {
        let final_op = if with_final_reader {
            r#",
                "read_kv": {
                  "params": ["in buffer<f32>@vram", "in state@vmm", "out buffer<f32>@vram"],
                  "impl": { "launches": [{ "module": "m_gpu", "entry": "read_kv_k", "grid": [1,1,1], "block": [32,1,1] }] }
                }"#
        } else {
            ""
        };
        let final_call = if with_final_reader {
            r#",
                    { "op": "read_kv", "args": [{ "buf": "x" }, { "state": "kv" }, { "buf": "y" }] }"#
        } else {
            ""
        };
        let y_buf = if with_final_reader {
            r#",
                "y": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }"#
        } else {
            ""
        };
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "state-chain-span-test",
              "arenas": {{
                "vram": {{ "tier": "vram_static" }},
                "vmm":  {{ "tier": "vram_vmm" }}
              }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096 }}
              }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "z": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}{y_buf}
              }},
              "modules": {{
                "m_gpu": {{
                  "target": "cubin",
                  "source": "m.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "write_kv": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "{writer_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "copy_buf": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "copy_buf_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "update_kv": {{
                  "params": ["inout state@vmm"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "update_kv_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}{final_op}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": true,
                  "calls": [
                    {{ "op": "write_kv", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}] }},
                    {{ "op": "copy_buf", "args": [{{ "buf": "x" }}, {{ "buf": "z" }}] }},
                    {{ "op": "update_kv", "args": [{{ "state": "kv" }}] }}{final_call}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("state-chain test manifest verifies");
        m
    };

    let ref_c = make_chain_manifest("write_kv_v1", true);
    let cand_c = make_chain_manifest("write_kv_v2", true);
    let diff_c = diff_manifests(&ref_c, &cand_c);
    assert_eq!(diff_c.programs[0].spans.len(), 1);
    assert_eq!((diff_c.programs[0].spans[0].a_start, diff_c.programs[0].spans[0].a_end), (0, 4));
    assert_eq!((diff_c.programs[0].spans[0].b_start, diff_c.programs[0].spans[0].b_end), (0, 4));
    assert!(diff_c.programs[0].spans[0].frontier_match);

    let ref_d = make_chain_manifest("write_kv_v1", false);
    let cand_d = make_chain_manifest("write_kv_v2", false);
    let diff_d = diff_manifests(&ref_d, &cand_d);
    assert_eq!(diff_d.programs[0].spans.len(), 1);
    assert_eq!((diff_d.programs[0].spans[0].a_start, diff_d.programs[0].spans[0].a_end), (0, 1));
    assert_eq!((diff_d.programs[0].spans[0].b_start, diff_d.programs[0].spans[0].b_end), (0, 1));

    // Case E: Pure-overwrite (`out state@vmm`) between `write_kv` and `read_kv` kills the
    // tainted state definition so `write_kv` does NOT coalesce across the overwrite into `read_kv`.
    let make_kill_manifest = |writer_entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "state-kill-span-test",
              "arenas": {{
                "vram": {{ "tier": "vram_static" }},
                "vmm":  {{ "tier": "vram_vmm" }}
              }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096 }}
              }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m_gpu": {{
                  "target": "cubin",
                  "source": "m.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "write_kv": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "{writer_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "clear_kv": {{
                  "params": ["out state@vmm"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "clear_kv_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "read_kv": {{
                  "params": ["in buffer<f32>@vram", "in state@vmm", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m_gpu", "entry": "read_kv_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": true,
                  "calls": [
                    {{ "op": "write_kv", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}] }},
                    {{ "op": "clear_kv", "args": [{{ "state": "kv" }}] }},
                    {{ "op": "read_kv", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}, {{ "buf": "y" }}] }}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("state-kill test manifest verifies");
        m
    };
    let diff_e = diff_manifests(&make_kill_manifest("write_kv_v1"), &make_kill_manifest("write_kv_v2"));
    assert_eq!(diff_e.programs[0].spans.len(), 1);
    assert_eq!((diff_e.programs[0].spans[0].a_start, diff_e.programs[0].spans[0].a_end), (0, 1));
    assert_eq!((diff_e.programs[0].spans[0].b_start, diff_e.programs[0].spans[0].b_end), (0, 1));
}

#[test]
fn static_diff_and_span_replay_cover_scratch_globals_buffers_metadata_and_derive_init() {
    let base_json = r#"{
      "schema_version": "edge-1",
      "model": "completeness-ref",
      "constants": { "DIM": 4 },
      "calib": {
        "TILE": { "dtype": "u32", "default": 4, "min": 1, "max": 8 }
      },
      "arenas": {
        "vram": { "tier": "vram_static" },
        "vmm":  { "tier": "vram_vmm", "chunk_mib": 2 }
      },
      "vars": {
        "tokens": { "max": 4, "role": "total_tokens", "graph_mode": "update_node" }
      },
      "states": {
        "cache": { "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096 }
      },
      "buffers": {
        "src_w": { "arena": "vram", "dtype": "f32", "shape": ["DIM"], "kind": "source", "bind": [{ "tensor": "w.src" }] },
        "w":     { "arena": "vram", "dtype": "f32", "shape": ["DIM"], "kind": "weight" },
        "x":     { "arena": "vram", "dtype": "f32", "shape": ["DIM"], "kind": "input" },
        "mid":   { "arena": "vram", "dtype": "f32", "shape": ["DIM"], "kind": "workspace" },
        "y":     { "arena": "vram", "dtype": "f32", "shape": ["DIM"], "kind": "output" }
      },
      "modules": {
        "m": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        }
      },
      "ops": {
        "pack_w": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": {
            "launches": [{
              "module": "m",
              "entry": "pack_k",
              "grid": [1,1,1],
              "block": [32,1,1],
              "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32"],
              "args": [{ "param": 0 }, { "param": 1 }, { "calib": "TILE" }]
            }]
          }
        },
        "init_op": {
          "params": ["out state@vmm"],
          "impl": { "launches": [{ "module": "m", "entry": "init_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "op_a": {
          "params": ["in buffer<f32>@vram", "in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": {
            "launches": [{
              "module": "m",
              "entry": "a_k",
              "grid": [1,1,1],
              "block": [32,1,1],
              "params": ["in buffer<f32>@vram", "in buffer<f32>@vram", "out buffer<f32>@vram", "u64"],
              "args": [{ "param": 0 }, { "param": 1 }, { "param": 2 }, { "var": "tokens" }]
            }]
          }
        },
        "op_b": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "scratch": {
            "tmp": { "arena": "vram", "dtype": "f32", "shape": [4] }
          },
          "impl": {
            "launches": [{
              "module": "m",
              "entry": "b_k",
              "grid": [1,1,1],
              "block": [32,1,1],
              "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "inout buffer<f32>@vram"],
              "args": [{ "param": 0 }, { "param": 1 }, { "scratch": "tmp" }]
            }]
          }
        }
      },
      "programs": {
        "derive_w": {
          "derive": true,
          "calls": [{ "op": "pack_w", "args": [{ "buf": "src_w" }, { "buf": "w" }] }]
        },
        "init_state": {
          "init": true,
          "calls": [{ "op": "init_op", "args": [{ "state": "cache" }] }]
        },
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": true,
          "calls": [
            { "op": "op_a", "update_on": ["tokens"], "args": [{ "buf": "x" }, { "buf": "w" }, { "buf": "mid" }] },
            { "op": "op_b", "args": [{ "buf": "mid" }, { "buf": "y" }] }
          ]
        }
      }
    }"#;

    let ref_m = Manifest::from_json_str(base_json).unwrap();
    verify(&ref_m, None).expect("completeness manifest verifies");

    let cfg = SpanReplayConfig {
        program: "decode".into(),
        vars: [("tokens".into(), 1)].into_iter().collect(),
        ..SpanReplayConfig::default()
    };

    // 0. Truly identical manifests return Pass without loading candidate.
    let id_cap = {
        let mut ta = MockTarget::new(ref_m.clone(), 0.0);
        capture_span_reference(&mut ta, &ref_m, &cfg).unwrap()
    };
    let id_rep = id_cap.finish_without_candidate().expect("no replayable spans for identical manifests");
    assert_eq!(id_rep.verdict, SpanReplayVerdict::Pass);
    assert!(id_rep.inconclusive_reasons.is_empty());

    // 1. Mutating `op.scratch` MUST be caught by `same_op_impl` and produce a differing span!
    let mut cand_scratch = ref_m.clone();
    cand_scratch.ops.get_mut("op_b").unwrap().scratch.get_mut("tmp").unwrap().shape =
        vec![kaze_edge_manifest::Dim::Const(8)];
    let d_scratch = diff_manifests(&ref_m, &cand_scratch);
    assert_eq!(d_scratch.op_diffs.len(), 1);
    assert_eq!(d_scratch.op_diffs[0].name, "op_b");
    assert_eq!(d_scratch.op_diffs[0].detail, "scratch");
    let dec_scratch = d_scratch.programs.iter().find(|p| p.program == "decode").unwrap();
    assert_eq!(dec_scratch.spans.len(), 1);
    assert_eq!(dec_scratch.spans[0].a_range(), 1..2);

    // 2. Mutating any global section, buffer spec, program metadata, skipped program, or derive/init
    //    program MUST NEVER produce a vacuous `Pass` (must return `Inconclusive`, exit code 2).
    let mut mutations: Vec<(&str, Manifest)> = Vec::new();

    let mut m_const = ref_m.clone();
    m_const.constants.insert("DIM".into(), ConstValue::Int(8));
    mutations.push(("constants", m_const));

    let mut m_calib = ref_m.clone();
    m_calib.calib.get_mut("TILE").unwrap().default = ConstValue::Int(2);
    mutations.push(("calib", m_calib));

    let mut m_var = ref_m.clone();
    m_var.vars.get_mut("tokens").unwrap().max = 8;
    mutations.push(("vars", m_var));

    let mut m_state = ref_m.clone();
    if let kaze_edge_manifest::StateSpec::BytePool { ref mut min_bytes, .. } = m_state.states.get_mut("cache").unwrap()
    {
        *min_bytes = 8192;
    }
    mutations.push(("states", m_state));

    let mut m_arena = ref_m.clone();
    if let kaze_edge_manifest::Arena::VramVmm { ref mut chunk_mib, .. } = m_arena.arenas.get_mut("vmm").unwrap() {
        *chunk_mib = 4;
    }
    mutations.push(("arenas", m_arena));

    let mut m_bind = ref_m.clone();
    m_bind.buffers.get_mut("src_w").unwrap().bind = vec![kaze_edge_manifest::BindEntry::Tensor("w.src_v2".into())];
    mutations.push(("buffer.bind", m_bind));

    let mut m_buf_fill = ref_m.clone();
    m_buf_fill.buffers.get_mut("y").unwrap().fill = Some(kaze_edge_manifest::Fill::Logits);
    mutations.push(("buffer.fill", m_buf_fill));

    let mut m_meta = ref_m.clone();
    m_meta.programs.get_mut("decode").unwrap().graph = false;
    mutations.push(("program.metadata", m_meta));

    let mut m_skip = ref_m.clone();
    let extra = m_skip.programs["decode"].clone();
    m_skip.programs.insert("extra_prog".into(), extra);
    mutations.push(("skipped_programs", m_skip));

    let mut m_derive = ref_m.clone();
    if let kaze_edge_manifest::Launch::Module(ref mut ml) =
        m_derive.ops.get_mut("pack_w").unwrap().implementation.launches[0]
    {
        ml.entry = "pack_k_v2".into();
    }
    mutations.push(("derive_program", m_derive));

    let mut m_init = ref_m.clone();
    if let kaze_edge_manifest::Launch::Module(ref mut ml) =
        m_init.ops.get_mut("init_op").unwrap().implementation.launches[0]
    {
        ml.entry = "init_k_v2".into();
    }
    mutations.push(("init_program", m_init));

    for (label, cand) in mutations {
        let cap = {
            let mut ta = MockTarget::new(ref_m.clone(), 0.0);
            capture_span_reference(&mut ta, &cand, &cfg).unwrap()
        };
        let rep = cap.finish_without_candidate().unwrap_or_else(|| {
            let mut tb = MockTarget::new(cand.clone(), 0.0);
            replay_span_candidate(&cap, &mut tb).unwrap()
        });
        assert_eq!(
            rep.verdict,
            SpanReplayVerdict::Inconclusive,
            "mutation `{label}` must NEVER return vacuous Pass: {rep:?}"
        );
        assert_eq!(rep.exit_code(), 2, "mutation `{label}` must exit 2");
        assert!(!rep.inconclusive_reasons.is_empty(), "mutation `{label}` must record explicit inconclusive_reasons");
    }

    // 3. Legitimate 2->1 op fusion removing a purely span-internal `Workspace` buffer (`mid`)
    //    IS covered by the replayed span and still passes when candidate matches numerically.
    let ref_fuse = simple_two_op_manifest("b_k");
    let cand_fuse_json = r#"{
      "schema_version": "edge-1",
      "model": "mock-fused",
      "arenas": { "vram": { "tier": "vram_static" } },
      "buffers": {
        "x": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "y": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": {
        "m": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        }
      },
      "ops": {
        "op_ab": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m", "entry": "ab_k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": true,
          "calls": [
            { "op": "op_ab", "args": [{ "buf": "x" }, { "buf": "y" }] }
          ]
        }
      }
    }"#;
    let cand_fuse = Manifest::from_json_str(cand_fuse_json).unwrap();
    verify(&cand_fuse, None).expect("fused manifest verifies");
    struct FusedMockTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
    }
    impl BufferAccess for FusedMockTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            dst.copy_from_slice(&self.buffers[buf_name][..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            self.buffers.get_mut(buf_name).unwrap()[..src.len()].copy_from_slice(src);
            Ok(())
        }
    }
    impl ReplayTarget for FusedMockTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            Ok(self.buffers[name].len())
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, _name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (cidx, c) in calls.iter().enumerate() {
                if c.op == "op_ab" {
                    let x: Vec<f32> = self.buffers["x"]
                        .chunks_exact(4)
                        .map(|ch| f32::from_le_bytes(ch.try_into().unwrap()))
                        .collect();
                    let y: Vec<f32> = x.iter().map(|v| v * 2.0 + 1.0).collect();
                    self.buffers.insert("y".into(), f32_bytes(&y));
                }
                hook(cidx, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.buffers.insert("y".into(), vec![0u8; 16]);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(state_name.into()))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }
    let mut ref_t = MockTarget::new(ref_fuse, 0.0);
    let mut cand_t = FusedMockTarget {
        manifest: cand_fuse,
        calib: BTreeMap::new(),
        buffers: [("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0])), ("y".into(), vec![0u8; 16])].into_iter().collect(),
    };
    let fuse_cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let fuse_rep = run_span_replay(&mut ref_t, &mut cand_t, &fuse_cfg).unwrap();
    assert_eq!(
        fuse_rep.verdict,
        SpanReplayVerdict::Pass,
        "2->1 fusion removing internal workspace must Pass: {fuse_rep:?}"
    );
    assert!(fuse_rep.inconclusive_reasons.is_empty());
}

#[test]
fn span_diff_expands_trigger_wait_bidirectionally_and_excludes_mailboxes_from_preimages() {
    let base_json = r#"{
      "schema_version": "edge-1",
      "model": "bidir-worker-ref",
      "arenas": {
        "vram":    { "tier": "vram_static" },
        "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
      },
      "buffers": {
        "x":       { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "mid":     { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "side":    { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "cpu_out": { "arena": "mailbox", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "y":       { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" },
        "mb.go":   { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.ok":   { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
      },
      "modules": {
        "m_gpu": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        },
        "m_cpu": {
          "target": "cpu_cabi",
          "source": "a.so",
          "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      },
      "ops": {
        "publish": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "inout buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "pub_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "overlap": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "ov_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "wait_ok": {
          "params": ["in buffer<u64>@mailbox"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "combine": {
          "params": ["in buffer<f32>@vram", "in buffer<f32>@vram", "in buffer<f32>@mailbox", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m_gpu", "entry": "comb_k", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "cpu_op": {
          "params": ["in buffer<u64>@mailbox", "out buffer<f32>@mailbox"],
          "impl": {
            "launches": [{
              "module": "m_cpu",
              "entry": "cpu_op_k",
              "params": ["bytes<16>"],
              "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }]
            }]
          }
        }
      },
      "workers": {
        "w0": {
          "device": "cpu",
          "watch": { "buf": "mb.go", "mode": "monotonic_u64", "clear_on_ack": false },
          "reads": ["mb.go"],
          "writes": ["cpu_out"],
          "op": "cpu_op",
          "args": [{ "buf": "mb.go" }, { "buf": "cpu_out" }],
          "signal": { "buf": "mb.ok", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": true,
          "active_workers": ["w0"],
          "calls": [
            {
              "op": "publish",
              "lane": 0,
              "triggers_worker": "w0",
              "bypass_signals": ["mb.ok"],
              "args": [{ "buf": "x" }, { "buf": "mid" }, { "buf": "mb.go" }, { "buf": "mb.ok" }]
            },
            { "op": "overlap", "lane": 1, "after": [0], "args": [{ "buf": "x" }, { "buf": "side" }] },
            { "op": "wait_ok", "lane": 0, "after": [0], "args": [{ "buf": "mb.ok" }] },
            { "op": "combine", "lane": 0, "after": [1, 2], "args": [{ "buf": "mid" }, { "buf": "side" }, { "buf": "cpu_out" }, { "buf": "y" }] }
          ]
        }
      }
    }"#;
    let ref_m = Manifest::from_json_str(base_json).unwrap();
    verify(&ref_m, None).expect("bidir worker manifest verifies");

    // 1. Modifying ONLY `wait_ok` (call 2) MUST expand backward to cover `publish..=wait_ok` (0..3).
    let mut cand_wait = ref_m.clone();
    if let kaze_edge_manifest::Launch::Builtin(ref mut bl) =
        cand_wait.ops.get_mut("wait_ok").unwrap().implementation.launches[0]
    {
        bl.entry = "memop:wait_u64_eq".into();
    }
    verify(&cand_wait, None).expect("cand_wait verifies");
    let diff_wait = diff_manifests(&ref_m, &cand_wait);
    assert_eq!(diff_wait.programs[0].spans.len(), 1);
    assert_eq!(diff_wait.programs[0].spans[0].a_range(), 0..3);
    assert_eq!(diff_wait.programs[0].spans[0].b_range(), 0..3);

    // 2. Modifying ONLY interior `overlap` (call 1) MUST expand bidirectionally to `publish..=wait_ok` (0..3).
    let mut cand_ov = ref_m.clone();
    if let kaze_edge_manifest::Launch::Module(ref mut ml) =
        cand_ov.ops.get_mut("overlap").unwrap().implementation.launches[0]
    {
        ml.entry = "ov_k_v2".into();
    }
    verify(&cand_ov, None).expect("cand_ov verifies");
    let diff_ov = diff_manifests(&ref_m, &cand_ov);
    assert_eq!(diff_ov.programs[0].spans.len(), 1);
    assert_eq!(diff_ov.programs[0].spans[0].a_range(), 0..3);
    assert_eq!(diff_ov.programs[0].spans[0].b_range(), 0..3);

    // 3. Worker mailboxes (`mb.go`, `mb.ok`) MUST be excluded from frontier pre-image injection even
    //    when `publish` takes `inout mb.go` (monotonic read-modify-write).
    let mailboxes = worker_mailbox_buffers(&ref_m, "decode");
    assert!(mailboxes.contains("mb.go"));
    assert!(mailboxes.contains("mb.ok"));

    struct MailboxGuardTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
    }
    impl MailboxGuardTarget {
        fn new(manifest: Manifest) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
            buffers.insert("mid".into(), vec![0u8; 16]);
            buffers.insert("side".into(), vec![0u8; 16]);
            buffers.insert("cpu_out".into(), vec![0u8; 16]);
            buffers.insert("y".into(), vec![0u8; 16]);
            buffers.insert("mb.go".into(), vec![0u8; 8]);
            buffers.insert("mb.ok".into(), vec![0u8; 8]);
            Self { manifest, calib: BTreeMap::new(), buffers }
        }
    }
    impl BufferAccess for MailboxGuardTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            dst.copy_from_slice(&self.buffers[buf_name][..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            assert!(
                buf_name != "mb.go" && buf_name != "mb.ok",
                "mailbox `{buf_name}` must NEVER be overwritten via frontier copy_h2d!"
            );
            self.buffers.get_mut(buf_name).unwrap()[..src.len()].copy_from_slice(src);
            Ok(())
        }
    }
    impl ReplayTarget for MailboxGuardTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            Ok(self.buffers[name].len())
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, _name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (cidx, c) in calls.iter().enumerate() {
                match c.op.as_str() {
                    "publish" => {
                        self.buffers.insert("mid".into(), self.buffers["x"].clone());
                        self.buffers.insert("mb.go".into(), 1u64.to_le_bytes().to_vec());
                        self.buffers.insert("cpu_out".into(), f32_bytes(&[2.0, 2.0, 2.0, 2.0]));
                        self.buffers.insert("mb.ok".into(), 1u64.to_le_bytes().to_vec());
                    }
                    "overlap" => {
                        self.buffers.insert("side".into(), f32_bytes(&[3.0, 3.0, 3.0, 3.0]));
                    }
                    _ => {}
                }
                hook(cidx, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            for b in ["mid", "side", "cpu_out", "y"] {
                self.buffers.insert(b.into(), vec![0u8; 16]);
            }
            self.buffers.insert("mb.go".into(), vec![0u8; 8]);
            self.buffers.insert("mb.ok".into(), vec![0u8; 8]);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(state_name.into()))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let mut ta = MailboxGuardTarget::new(ref_m);
    let mut tb = MailboxGuardTarget::new(cand_ov);
    let rep = run_span_replay(&mut ta, &mut tb, &cfg).unwrap();
    assert_eq!(rep.verdict, SpanReplayVerdict::Pass, "{rep:?}");
    assert_eq!(rep.spans[0].input_buffers, vec!["x".to_string()]);
}

#[test]
fn mixed_buffer_and_state_span_verifies_state_or_marks_inconclusive() {
    let make_fused = |entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "fused-state-{entry}",
              "arenas": {{
                "vram": {{ "tier": "vram_static" }},
                "vmm":  {{ "tier": "vram_vmm" }}
              }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096 }}
              }},
              "buffers": {{
                "x":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "mid": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" }},
                "y":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{
                  "target": "cubin",
                  "source": "a.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "fused_attn": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "proj": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "proj_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": true,
                  "calls": [
                    {{ "op": "fused_attn", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}, {{ "buf": "mid" }}] }},
                    {{ "op": "proj", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("fused attention manifest verifies");
        m
    };

    struct FusedStateTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
        kv_bytes: Vec<u8>,
        capture_state: bool,
        corrupt_buf: bool,
        corrupt_kv: bool,
    }
    impl FusedStateTarget {
        fn new(manifest: Manifest, capture_state: bool, corrupt_buf: bool, corrupt_kv: bool) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
            buffers.insert("mid".into(), vec![0u8; 16]);
            buffers.insert("y".into(), vec![0u8; 16]);
            Self {
                manifest,
                calib: BTreeMap::new(),
                buffers,
                kv_bytes: vec![0u8; 16],
                capture_state,
                corrupt_buf,
                corrupt_kv,
            }
        }
    }
    impl BufferAccess for FusedStateTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            dst.copy_from_slice(&self.buffers[buf_name][..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            self.buffers.get_mut(buf_name).unwrap()[..src.len()].copy_from_slice(src);
            Ok(())
        }
        fn supports_state_capture(&self, state_name: &str) -> bool {
            self.capture_state && state_name == "kv"
        }
        fn copy_state_d2h(&self, state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
            if self.capture_state && state_name == "kv" {
                Ok(Some(self.kv_bytes.clone()))
            } else {
                Ok(None)
            }
        }
    }
    impl ReplayTarget for FusedStateTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            Ok(self.buffers[name].len())
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, _name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (cidx, c) in calls.iter().enumerate() {
                if c.op == "fused_attn" {
                    let mid_vals = if self.corrupt_buf { [9.0, 9.0, 9.0, 9.0] } else { [2.0, 4.0, 6.0, 8.0] };
                    self.buffers.insert("mid".into(), f32_bytes(&mid_vals));
                    let kv_vals = if self.corrupt_kv { [0.0, 0.0, 0.0, 0.0] } else { [1.0, 2.0, 3.0, 4.0] };
                    self.kv_bytes = f32_bytes(&kv_vals);
                }
                hook(cidx, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.buffers.insert("mid".into(), vec![0u8; 16]);
            self.buffers.insert("y".into(), vec![0u8; 16]);
            self.kv_bytes.fill(0);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(state_name.into()))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    let ref_m = make_fused("attn_v1");
    let cand_m = make_fused("attn_v2");
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };

    // 1. Without direct state capture: matching buffer `mid` MUST return Inconclusive (never silent Pass!).
    let mut ref_nocap = FusedStateTarget::new(ref_m.clone(), false, false, false);
    let mut cand_nocap = FusedStateTarget::new(cand_m.clone(), false, false, true);
    let rep_inc = run_span_replay(&mut ref_nocap, &mut cand_nocap, &cfg).unwrap();
    assert_eq!(rep_inc.verdict, SpanReplayVerdict::Inconclusive, "{rep_inc:?}");
    assert!(rep_inc.spans[0].reason.contains("kv"), "reason: {}", rep_inc.spans[0].reason);

    // 2. Without direct state capture: broken buffer `mid` still surfaces Fail (`Fail > Inconclusive`).
    let mut ref_nocap2 = FusedStateTarget::new(ref_m.clone(), false, false, false);
    let mut cand_badbuf = FusedStateTarget::new(cand_m.clone(), false, true, false);
    let rep_fail_buf = run_span_replay(&mut ref_nocap2, &mut cand_badbuf, &cfg).unwrap();
    assert_eq!(rep_fail_buf.verdict, SpanReplayVerdict::Fail, "{rep_fail_buf:?}");

    // 3. With direct state capture: matching `mid` + matching `kv` -> Pass; corrupted `kv` -> Fail!
    let mut ref_cap = FusedStateTarget::new(ref_m.clone(), true, false, false);
    let mut cand_cap_ok = FusedStateTarget::new(cand_m.clone(), true, false, false);
    let rep_ok = run_span_replay(&mut ref_cap, &mut cand_cap_ok, &cfg).unwrap();
    assert_eq!(rep_ok.verdict, SpanReplayVerdict::Pass, "{rep_ok:?}");
    assert!(rep_ok.spans[0].outputs.iter().any(|o| o.buffer == "state:kv" && o.pass));

    let mut ref_cap2 = FusedStateTarget::new(ref_m, true, false, false);
    let mut cand_cap_badkv = FusedStateTarget::new(cand_m, true, false, true);
    let rep_bad_kv = run_span_replay(&mut ref_cap2, &mut cand_cap_badkv, &cfg).unwrap();
    assert_eq!(rep_bad_kv.verdict, SpanReplayVerdict::Fail, "{rep_bad_kv:?}");
    assert!(rep_bad_kv.spans[0].outputs.iter().any(|o| o.buffer == "state:kv" && !o.pass));
}

#[test]
fn span_replay_exact_integer_grading_frontier_dtype_lcs_after_reset_symmetry_and_when_guards() {
    // (1) Integer buffer outputs MUST require exact equality (`n_diff == 0`), never float cosine.
    let i32_ref: Vec<u8> = [100i32, 200, 300, 400].iter().flat_map(|v| v.to_le_bytes()).collect();
    let i32_off1: Vec<u8> = [101i32, 200, 300, 400].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cmp_off1 = evaluate_span_output(
        "topk_ids".into(),
        DType::I32,
        DType::I32,
        &i32_ref,
        &i32_off1,
        Some(&i32_off1), // even non-zero self-noise must NEVER relax exact integer equality
        0.5,
        0.9,
        4.0,
    );
    assert!(!cmp_off1.pass, "off-by-one i32 IDs must FAIL exact equality: {cmp_off1:?}");
    assert_eq!(cmp_off1.metrics.n_diff, 1);
    assert_eq!(cmp_off1.effective_rel_l2_tol, 0.0);

    let cmp_exact =
        evaluate_span_output("topk_ids".into(), DType::I32, DType::I32, &i32_ref, &i32_ref, None, 1e-2, 0.999, 4.0);
    assert!(cmp_exact.pass);

    // 64-bit integer values beyond f64's 2^53 mantissa must still be graded losslessly.
    let big_a: Vec<u8> = [(1u64 << 54), 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    let big_b: Vec<u8> = [(1u64 << 54) + 1, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cmp_u64 = evaluate_span_output("ids64".into(), DType::U64, DType::U64, &big_a, &big_b, None, 1e-2, 0.999, 4.0);
    assert!(!cmp_u64.pass, "u64 values differing by 1 above 2^53 must FAIL");
    assert_eq!(cmp_u64.metrics.n_diff, 1);
    let big_b_i64: Vec<u8> = [((1i64 << 54) + 1), 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cmp_cross_int =
        evaluate_span_output("ids64".into(), DType::U64, DType::I64, &big_a, &big_b_i64, None, 1e-2, 0.999, 4.0);
    assert!(!cmp_cross_int.pass, "cross-dtype u64 vs i64 differing by 1 above 2^53 must FAIL");
    assert_eq!(cmp_cross_int.metrics.n_diff, 1);

    // (2) Frontier input dtype mismatch (`bf16` vs `f16`, both 8 B) MUST be rejected as Inconclusive.
    let make_frontier_m = |mid_dtype: &str, op_b_entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "frontier-{mid_dtype}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "buffers": {{
                "x":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "mid": {{ "arena": "vram", "dtype": "{mid_dtype}", "shape": [4], "kind": "workspace" }},
                "y":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{
                  "target": "cubin",
                  "source": "a.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "op_a": {{
                  "params": ["in buffer<f32>@vram", "out buffer<{mid_dtype}>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "a_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "op_b": {{
                  "params": ["in buffer<{mid_dtype}>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{op_b_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": true,
                  "calls": [
                    {{ "op": "op_a", "args": [{{ "buf": "x" }}, {{ "buf": "mid" }}] }},
                    {{ "op": "op_b", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("frontier manifest verifies");
        m
    };
    // Keep op_a identical in interface by changing ONLY mid's dtype in a direct single-span setup:
    // span is `1..2` (`op_b` reads `mid` bf16 vs f16). Here `op_a` also changes interface so span is `0..2`,
    // therefore test direct frontier mismatch where `x` itself changes `bf16 -> f16` while `op_b` is `0..1`!
    let make_input_dt = |x_dtype: &str, entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "inp-{x_dtype}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "{x_dtype}", "shape": [4], "kind": "input" }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{
                  "target": "cubin",
                  "source": "a.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "op_b": {{
                  "params": ["in buffer<{x_dtype}>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": true,
                  "calls": [{{ "op": "op_b", "args": [{{ "buf": "x" }}, {{ "buf": "y" }}] }}]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).unwrap();
        m
    };
    let _ = make_frontier_m("bf16", "b_v1");
    let ref_bf16_in = make_input_dt("bf16", "b_v1");
    let cand_f16_in = make_input_dt("f16", "b_v2");
    let mut ta_bf16 = TypedMockTarget::new(ref_bf16_in, DType::F32, 4, 0.0);
    ta_bf16.buffers.insert("x".into(), bf16_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let cap_dt = capture_span_reference(&mut ta_bf16, &cand_f16_in, &cfg).unwrap();
    assert!(!cap_dt.has_replayable_spans(), "bf16 vs f16 frontier must NOT be scheduled for raw byte injection");
    let rep_dt = cap_dt.finish_without_candidate().unwrap();
    assert_eq!(rep_dt.verdict, SpanReplayVerdict::Inconclusive);
    assert!(rep_dt.spans[0].reason.contains("dtype mismatch"), "reason: {}", rep_dt.spans[0].reason);

    // (3) LCS relative-`after` alignment: upstream Layer-0 2->1 fusion MUST NOT collapse Layers 1..2!
    let mk_call = |op: &str, lane: u8, after: Vec<usize>| Call {
        op: op.into(),
        args: vec![],
        lane,
        after,
        update_on: vec![],
        triggers_worker: None,
        bypass_signals: vec![],
        preserve_on_reset: false,
        label: None,
    };
    let ref_calls = vec![
        mk_call("l0_norm", 0, vec![]),
        mk_call("l0_proj", 0, vec![0]),
        // Layer 1 (starts at idx 2)
        mk_call("l1_a", 0, vec![1]),
        mk_call("l1_b", 1, vec![2]),
        mk_call("l1_c", 0, vec![2, 3]),
        // Layer 2 (starts at idx 5)
        mk_call("l2_a", 0, vec![4]),
        mk_call("l2_b", 1, vec![5]),
        mk_call("l2_c", 0, vec![5, 6]),
    ];
    let cand_calls = vec![
        mk_call("l0_fused", 0, vec![]),
        // Layer 1 (shifted to idx 1, identical relative offsets!)
        mk_call("l1_a", 0, vec![0]),
        mk_call("l1_b", 1, vec![1]),
        mk_call("l1_c", 0, vec![1, 2]),
        // Layer 2 (shifted to idx 4, identical relative offsets!)
        mk_call("l2_a", 0, vec![3]),
        mk_call("l2_b", 1, vec![4]),
        mk_call("l2_c", 0, vec![4, 5]),
    ];
    let spans_lcs = align_calls(&ref_calls, &cand_calls, &BTreeMap::new());
    assert_eq!(spans_lcs, vec![(0..2, 0..1)], "upstream 2->1 fusion must keep Layers 1..2 aligned");

    // Changing a downstream `after` relative offset in Layer 2 is still detected accurately.
    let mut cand_bad_after = cand_calls;
    cand_bad_after[6].after = vec![3, 5]; // changed dep 4 -> 3
    let spans_bad_after = align_calls(&ref_calls, &cand_bad_after, &BTreeMap::new());
    assert_eq!(spans_bad_after, vec![(0..2, 0..1), (7..8, 6..7)]);

    // (4) Self-noise capture reset symmetry: reference and self-noise MUST use identical reset semantics.
    struct ResetAuditTarget {
        inner: MockTarget,
        resets: Vec<bool>,
        warm_bias: f32,
    }
    impl BufferAccess for ResetAuditTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            self.inner.copy_d2h(buf_name, dst)
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            self.inner.copy_h2d(buf_name, src)
        }
    }
    impl ReplayTarget for ResetAuditTarget {
        fn manifest(&self) -> &Manifest {
            self.inner.manifest()
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            self.inner.resolved_calib()
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            self.inner.buffer_size(name)
        }
        fn set_force_eager(&mut self, force: bool) {
            self.inner.set_force_eager(force);
        }
        fn run_program(&mut self, name: &str, vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            self.inner.run_program(name, vars)
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            self.inner.op_b_bias = self.warm_bias;
            self.inner.run_program_with_hook(name, vars, hook)
        }
        fn reset_sequence_state(&mut self, preserve_expert_cache: bool) -> Result<(), TestError> {
            self.resets.push(preserve_expert_cache);
            // Simulate warm-vs-cold cache drift if preserve_expert_cache == true!
            self.warm_bias = if preserve_expert_cache { 5.0 } else { 0.0 };
            self.inner.reset_sequence_state(preserve_expert_cache)
        }
        fn state_info(&self, state_name: &str) -> Option<(u64, u64)> {
            self.inner.state_info(state_name)
        }
        fn set_state_active_bytes(&mut self, state_name: &str, target_bytes: u64) -> Result<u64, TestError> {
            self.inner.set_state_active_bytes(state_name, target_bytes)
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            self.inner.graph_stats()
        }
    }

    let ref_m2 = simple_two_op_manifest("b_k_v1");
    let cand_m2 = simple_two_op_manifest("b_k_v2");
    let mut audit_a =
        ResetAuditTarget { inner: MockTarget::new(ref_m2.clone(), 0.0), resets: Vec::new(), warm_bias: 0.0 };
    let cap_sym = capture_span_reference(&mut audit_a, &cand_m2, &cfg).unwrap();
    assert_eq!(audit_a.resets, vec![false, false], "ref and self-noise captures must both reset with false");
    let mut tb_small_bug = MockTarget::new(cand_m2.clone(), 0.5); // clearly exceeds base 1e-2 tol
    let rep_sym = replay_span_candidate(&cap_sym, &mut tb_small_bug).unwrap();
    assert_eq!(rep_sym.verdict, SpanReplayVerdict::Fail, "zero self-noise must not mask 0.5 bias");
    assert_eq!(rep_sym.spans[0].outputs[0].noise_floor_rel_l2, Some(0.0));

    // Also test `capture_span_reference_with_setup` calls setup symmetrically twice.
    let mut setup_calls = 0usize;
    let mut audit_a2 = MockTarget::new(ref_m2, 0.0);
    let _ = capture_span_reference_with_setup(&mut audit_a2, &cand_m2, &cfg, &mut |t| {
        setup_calls += 1;
        t.reset_sequence_state(false)?;
        t.copy_h2d("x", &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
    })
    .unwrap();
    assert_eq!(setup_calls, 2);

    // (5) `Launch::when` guards: diff living exclusively in an unexercised `when` branch -> Inconclusive!
    let make_when_manifest = |prefill_entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "when-test-{prefill_entry}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "vars": {{
                "tokens": {{ "max": 8, "role": "total_tokens" }}
              }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{
                  "target": "cubin",
                  "source": "a.cubin",
                  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }}
              }},
              "ops": {{
                "op_b": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": {{
                    "launches": [
                      {{
                        "module": "m",
                        "entry": "decode_k",
                        "grid": [1,1,1],
                        "block": [32,1,1],
                        "when": {{ "var": "tokens", "min": 1, "max": 1 }}
                      }},
                      {{
                        "module": "m",
                        "entry": "{prefill_entry}",
                        "grid": [1,1,1],
                        "block": [32,1,1],
                        "when": {{ "var": "tokens", "min": 2, "max": 8 }}
                      }}
                    ]
                  }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": "var" }},
                  "graph": false,
                  "calls": [{{ "op": "op_b", "args": [{{ "buf": "x" }}, {{ "buf": "y" }}] }}]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("when manifest verifies");
        m
    };
    let ref_when = make_when_manifest("prefill_k_v1");
    let cand_when = make_when_manifest("prefill_k_v2");

    // With `tokens = 1`, ONLY the unchanged `decode_k` branch is active -> MUST be Inconclusive!
    let cfg_t1 = SpanReplayConfig {
        program: "decode".into(),
        vars: [("tokens".into(), 1)].into_iter().collect(),
        ..SpanReplayConfig::default()
    };
    let mut tw_a = MockTarget::new(ref_when.clone(), 0.0);
    let cap_t1 = capture_span_reference(&mut tw_a, &cand_when, &cfg_t1).unwrap();
    assert!(!cap_t1.has_replayable_spans());
    let rep_t1 = cap_t1.finish_without_candidate().unwrap();
    assert_eq!(rep_t1.verdict, SpanReplayVerdict::Inconclusive, "{rep_t1:?}");
    assert!(rep_t1.spans[0].reason.contains("unexercised `when`"), "reason: {}", rep_t1.spans[0].reason);

    // With `tokens = 4`, the modified `prefill_k_v1 -> prefill_k_v2` branch IS active -> replays!
    let cfg_t4 = SpanReplayConfig {
        program: "decode".into(),
        vars: [("tokens".into(), 4)].into_iter().collect(),
        ..SpanReplayConfig::default()
    };
    let mut tw_a4 = MockTarget::new(ref_when, 0.0);
    let mut tw_b4 = MockTarget::new(cand_when, 0.0);
    let rep_t4 = run_span_replay(&mut tw_a4, &mut tw_b4, &cfg_t4).unwrap();
    assert_eq!(rep_t4.verdict, SpanReplayVerdict::Pass, "{rep_t4:?}");
}

#[test]
fn invariants_not_applicable_tolerances_multi_step_and_diagnostic_hygiene() {
    // Tightened same-kernel default tolerances.
    let tols = InvariantTolerances::default();
    assert!((DEFAULT_INVARIANT_COS_TOL - 0.9999).abs() < 1e-12);
    assert!((DEFAULT_INVARIANT_KL_TOL - 1e-4).abs() < 1e-12);
    assert_eq!(tols.cos_tol, DEFAULT_INVARIANT_COS_TOL);
    assert_eq!(tols.kl_tol, DEFAULT_INVARIANT_KL_TOL);

    // `NotApplicable` yields exit 0 when paired with >= 1 Pass, and exit 2 if 0 checks passed.
    let pass_sc = check_spill_cost_admissibility_invariant();
    let na_vmm = InvariantResult::not_applicable("vmm_resize_invariance", "dense model has no byte_pool state");
    let rep_dense = InvariantsReport::from_results(vec![pass_sc.clone(), na_vmm.clone()]);
    assert!(rep_dense.pass);
    assert_eq!(rep_dense.passed, 1);
    assert_eq!(rep_dense.not_applicable, 1);
    assert_eq!(rep_dense.skipped, 0);
    assert_eq!(rep_dense.exit_code(), 0);

    let rep_only_na = InvariantsReport::from_results(vec![na_vmm.clone()]);
    assert!(!rep_only_na.pass);
    assert_eq!(rep_only_na.exit_code(), 2);

    let rep_skip_na = InvariantsReport::from_results(vec![
        pass_sc.clone(),
        na_vmm.clone(),
        InvariantResult::skipped("eager_vs_graph", "forced skip"),
    ]);
    assert!(!rep_skip_na.pass);
    assert_eq!(rep_skip_na.exit_code(), 2);

    let rep_fail_na = InvariantsReport::from_results(vec![
        na_vmm,
        InvariantResult {
            id: "I3_graph_equivalence".into(),
            status: InvariantStatus::Fail,
            detail: "mismatch".into(),
            logits_metrics: None,
            tensor_metrics: None,
        },
    ]);
    assert!(!rep_fail_na.pass);
    assert_eq!(rep_fail_na.exit_code(), 1);

    // Multi-step eager-vs-graph sequence invariance catches step-2 CUDA Graph divergence.
    let ref_m = simple_two_op_manifest("b_k_v1");
    let steps = vec![
        [("step".into(), 1)].into_iter().collect(),
        [("step".into(), 2)].into_iter().collect(),
        [("step".into(), 3)].into_iter().collect(),
    ];
    let mut clean = MockTarget::new(ref_m.clone(), 0.0);
    let seq_ok = check_eager_vs_graph_sequence_invariance(
        &mut clean,
        "decode",
        &steps,
        "y",
        DType::F32,
        DEFAULT_INVARIANT_COS_TOL,
        DEFAULT_INVARIANT_KL_TOL,
        &mut |t, idx| {
            let s = (idx + 1) as f32;
            t.copy_h2d("x", &f32_bytes(&[s, s + 1.0, s + 2.0, s + 3.0]))
        },
    )
    .unwrap();
    assert_eq!(seq_ok.status, InvariantStatus::Pass, "{seq_ok:?}");
    assert_eq!(clean.graph_stats(), (1, 3, 0));

    let mut buggy = MockTarget::new(ref_m.clone(), 0.0);
    buggy.corrupt_second_graph_launch = true;
    let seq_bad = check_eager_vs_graph_sequence_invariance(
        &mut buggy,
        "decode",
        &steps,
        "y",
        DType::F32,
        DEFAULT_INVARIANT_COS_TOL,
        DEFAULT_INVARIANT_KL_TOL,
        &mut |t, idx| {
            let s = (idx + 1) as f32;
            t.copy_h2d("x", &f32_bytes(&[s, s + 1.0, s + 2.0, s + 3.0]))
        },
    )
    .unwrap();
    assert_eq!(seq_bad.status, InvariantStatus::Fail, "{seq_bad:?}");

    // VMM unshrinkable diagnostic must not contain hardcoded private `67108864` threshold string.
    let mut vmm_t = MockTarget::new(ref_m, 0.0);
    let vmm_skip = check_vmm_resize_invariance(
        &mut vmm_t,
        "cache",
        8 * 1024 * 1024,
        &mut |t| {
            let mut out = vec![0u8; 16];
            t.copy_d2h("y", &mut out)?;
            Ok(out)
        },
        DType::F32,
        DEFAULT_INVARIANT_COS_TOL,
        DEFAULT_INVARIANT_KL_TOL,
    )
    .unwrap();
    assert_eq!(vmm_skip.status, InvariantStatus::Skipped);
    assert!(
        !vmm_skip.detail.contains("67108864"),
        "diagnostic must not hardcode private memory threshold: {}",
        vmm_skip.detail
    );
}

#[test]
fn dump_comparator_scale_gate_sha256_untyped_bin_fortran_npy_and_linear_logits_equivalence() {
    let root = temp_dir("dump-hardening");

    // 1. Scale bug (`1000.0 * x`) on a non-logits intermediate tensor has `cos == 1.0` yet MUST FAIL!
    let scale_ref = root.join("scale_ref");
    let scale_cand = root.join("scale_cand");
    let ea = write_tensor_dump(
        &scale_ref,
        "layer0_hidden",
        DType::F32,
        vec![4],
        &f32_bytes(&[1.0, -2.0, 3.0, 0.5]),
        None,
        false,
    )
    .unwrap();
    let eb = write_tensor_dump(
        &scale_cand,
        "layer0_hidden",
        DType::F32,
        vec![4],
        &f32_bytes(&[1000.0, -2000.0, 3000.0, 500.0]),
        None,
        false,
    )
    .unwrap();
    write_dump_index(
        &scale_ref,
        &DumpIndex { model: "m".into(), prompt_tokens: vec![1], generated_tokens: vec![], tensors: vec![ea] },
    )
    .unwrap();
    write_dump_index(
        &scale_cand,
        &DumpIndex { model: "m".into(), prompt_tokens: vec![1], generated_tokens: vec![], tensors: vec![eb] },
    )
    .unwrap();
    let rep_scale = compare_dump_dirs(&scale_ref, &scale_cand).unwrap();
    assert!((rep_scale.tensors["layer0_hidden"].cosine_similarity - 1.0).abs() < 1e-12);
    assert!(!rep_scale.passes_thresholds(0.999, 0.05), "1000x scaled tensor must FAIL passes_thresholds");
    assert!(!rep_scale.passes_thresholds_with_rel_l2(0.999, 0.05, 0.01));

    // 2. Tampering with a `.bin` payload after writing `metadata.json` MUST fail SHA-256 verification.
    std::fs::write(scale_cand.join("layer0_hidden.bin"), f32_bytes(&[1.0, -2.0, 3.0, 0.5])).unwrap();
    let err_sha = compare_dump_dirs(&scale_ref, &scale_cand).unwrap_err();
    assert!(err_sha.to_string().contains("SHA-256 mismatch"), "unexpected err: {err_sha}");

    // 3. `evaluate_e2e_logits_gate` validates `cand_dir/recording.json` SHA-256 and `format_version`.
    let rrec_dir = root.join("rec_ref");
    let crec_dir = root.join("rec_cand");
    let mut steps = BTreeMap::new();
    steps.insert("step_0_logits".to_string(), vec![4.0, 1.0, 0.0, -1.0]);
    let rec = LogitsRecording::from_f64_steps("m", None, vec![1], vec![0], 4, &steps).unwrap();
    write_logits_recording(&rrec_dir, &rec).unwrap();
    write_logits_recording(&crec_dir, &rec).unwrap();
    assert!(evaluate_e2e_logits_gate(&rrec_dir, &crec_dir, 0.999, 0.05).unwrap().pass);

    // Tamper candidate `.bin` without updating `recording.json` -> MUST error!
    std::fs::write(crec_dir.join("step_0_logits.bin"), f32_bytes(&[4.0, 1.0, 0.0, -0.9])).unwrap();
    let err_cand_sha = evaluate_e2e_logits_gate(&rrec_dir, &crec_dir, 0.999, 0.05).unwrap_err();
    assert!(err_cand_sha.to_string().contains("SHA-256 mismatch"), "unexpected err: {err_cand_sha}");

    // Restore bytes but tamper `format_version` in candidate `recording.json` -> MUST error!
    write_logits_recording(&crec_dir, &rec).unwrap();
    let meta_path = crec_dir.join(LOGITS_RECORDING_META_FILE);
    let meta_text =
        std::fs::read_to_string(&meta_path).unwrap().replace("\"format_version\": 1", "\"format_version\": 99");
    std::fs::write(&meta_path, meta_text).unwrap();
    let err_ver = evaluate_e2e_logits_gate(&rrec_dir, &crec_dir, 0.999, 0.05).unwrap_err();
    assert!(err_ver.to_string().contains("format_version"), "unexpected err: {err_ver}");

    // 4. Untyped raw `.bin` (e.g. raw 2-byte F16 without `recording.json` / `metadata.json`) MUST be rejected!
    let untyped_dir = root.join("untyped_bin");
    std::fs::create_dir_all(&untyped_dir).unwrap();
    std::fs::write(untyped_dir.join("step_0_logits.bin"), [0u8; 8]).unwrap();
    let err_untyped = load_named_tensor_f64(&untyped_dir, "step_0_logits", Some(4)).unwrap_err();
    assert!(err_untyped.to_string().contains("lacks explicit dtype metadata"), "unexpected err: {err_untyped}");
    let err_gate_untyped = evaluate_e2e_logits_gate(&rrec_dir, &untyped_dir, 0.999, 0.05).unwrap_err();
    assert!(err_gate_untyped.to_string().contains("lacks explicit dtype metadata"));

    // 5. `.npy` with `fortran_order: True` on >= 2D arrays MUST be rejected; 1D and C-order 2D succeed.
    let make_custom_npy = |fortran: bool, shape: &str, vals: &[f32]| -> Vec<u8> {
        let f_str = if fortran { "True" } else { "False" };
        let hdr_dict = format!("{{'descr': '<f4', 'fortran_order': {f_str}, 'shape': {shape}, }}");
        let pad_len = (16 - ((10 + hdr_dict.len() + 1) % 16)) % 16;
        let hdr = format!("{hdr_dict}{}\n", " ".repeat(pad_len));
        let mut npy = Vec::new();
        npy.extend_from_slice(b"\x93NUMPY\x01\x00");
        npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        npy.extend_from_slice(hdr.as_bytes());
        for v in vals {
            npy.extend_from_slice(&v.to_le_bytes());
        }
        npy
    };
    let npy_2d_f = root.join("f2d.npy");
    std::fs::write(&npy_2d_f, make_custom_npy(true, "(2, 3)", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
    let err_f2d = load_npy_to_f64(&npy_2d_f).unwrap_err();
    assert!(err_f2d.to_string().contains("fortran_order=True"), "unexpected err: {err_f2d}");

    let npy_3d_f = root.join("f3d.npy");
    std::fs::write(&npy_3d_f, make_custom_npy(true, "(2, 2, 2)", &[0.0; 8])).unwrap();
    assert!(load_npy_to_f64(&npy_3d_f).is_err());

    let npy_1d_f = root.join("f1d.npy");
    std::fs::write(&npy_1d_f, make_custom_npy(true, "(4,)", &[1.0, 2.0, 3.0, 4.0])).unwrap();
    assert_eq!(load_npy_to_f64(&npy_1d_f).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    let npy_2d_c = root.join("c2d.npy");
    std::fs::write(&npy_2d_c, make_custom_npy(false, "(2, 3)", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
    assert_eq!(load_npy_to_f64(&npy_2d_c).unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // 6. Bit-for-bit equivalence between O(V) `compare_logits_f64` and reference O(V log V) sort oracle.
    let oracle_sort_metrics = |a: &[f64], b: &[f64]| -> (usize, usize, f64, f64, usize, usize, usize) {
        let v = a.len().min(b.len());
        let order = |s: &[f64]| {
            let mut idx: Vec<usize> = (0..s.len()).collect();
            idx.sort_by(|&i, &j| s[j].total_cmp(&s[i]).then(i.cmp(&j)));
            idx
        };
        let oa = order(&a[..v]);
        let ob = order(&b[..v]);
        let argmax_ref = oa.first().copied().unwrap_or(0);
        let argmax_cand = ob.first().copied().unwrap_or(0);
        let ref_top1 = a.get(argmax_ref).copied().unwrap_or(f64::NEG_INFINITY);
        let ref_top2 = oa.get(1).map_or(f64::NEG_INFINITY, |&i| a[i]);
        let cand_top1 = b.get(argmax_cand).copied().unwrap_or(f64::NEG_INFINITY);
        let cand_top2 = ob.get(1).map_or(f64::NEG_INFINITY, |&i| b[i]);
        let k5 = 5.min(v);
        let top5 = oa[..k5].iter().filter(|i| ob[..k5].contains(i)).count();
        let k20 = 20.min(v);
        let top20 = oa[..k20].iter().filter(|i| ob[..k20].contains(i)).count();
        let rank = ob.iter().position(|&i| i == argmax_ref).map_or(0, |r| r + 1);
        (argmax_ref, argmax_cand, ref_top1 - ref_top2, cand_top1 - cand_top2, top5, top20, rank)
    };

    let mut cases: Vec<(Vec<f64>, Vec<f64>)> = vec![
        (vec![], vec![]),
        (vec![3.5], vec![3.25]),
        (vec![0.0, -0.0], vec![-0.0, 0.0]),
        (vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0], vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        (vec![5.0, f64::NEG_INFINITY, 2.0, f64::NEG_INFINITY], vec![4.5, f64::NEG_INFINITY, 2.5, f64::NEG_INFINITY]),
        (vec![f64::NAN, 2.0, 3.0], vec![1.0, f64::INFINITY, 3.0]),
    ];
    // Deterministic pseudo-random vocab sizes covering boundary lengths (5, 19, 20, 21, 512) with ties.
    for &n in &[5usize, 19, 20, 21, 512] {
        let mut s = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678;
        let mut next_val = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 56) as i8) as f64 * 0.25 // intentionally creates frequent ties!
        };
        let a: Vec<f64> = (0..n).map(|_| next_val()).collect();
        let b: Vec<f64> = (0..n).map(|_| next_val()).collect();
        cases.push((a, b));
    }
    for (a, b) in cases {
        let m = compare_logits_f64(&a, &b);
        let (ar, ac, mr, mc, t5, t20, rk) = oracle_sort_metrics(&a, &b);
        assert_eq!(m.argmax_ref, ar);
        assert_eq!(m.argmax_cand, ac);
        assert_eq!(m.margin_ref.to_bits(), mr.to_bits());
        assert_eq!(m.margin_cand.to_bits(), mc.to_bits());
        assert_eq!(m.top5_overlap, t5);
        assert_eq!(m.top20_overlap, t20);
        assert_eq!(m.rank_of_ref_argmax_in_cand, rk);
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn fp4_e2m1_exact_lut_and_nibble_packing_decode_and_compare() {
    // Exact IEEE/OCP MXFP4 E2M1 table across all 16 nibble values (0x0..=0xF).
    let expected: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    for (nib, &exp) in expected.iter().enumerate() {
        let got = fp4_e2m1_to_f32(nib as u8);
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "nibble 0x{nib:x}: expected {exp} ({:#x}), got {got} ({:#x})",
            exp.to_bits(),
            got.to_bits()
        );
        // Upper bits must be masked off cleanly.
        assert_eq!(fp4_e2m1_to_f32((nib as u8) | 0xf0).to_bits(), exp.to_bits());
    }
    assert!(fp4_e2m1_to_f32(0x0).is_sign_positive());
    assert!(fp4_e2m1_to_f32(0x8).is_sign_negative());

    // Packed bytes: low nibble = element 2i, high nibble = element 2i+1.
    let packed: Vec<u8> = (0u8..8).map(|i| (2 * i) | ((2 * i + 1) << 4)).collect();
    let decoded = decode_to_f64(DType::Fp4E2m1, &packed);
    assert_eq!(decoded.len(), 16);
    for (i, (&got, &exp)) in decoded.iter().zip(&expected).enumerate() {
        assert_eq!(got.to_bits(), (exp as f64).to_bits(), "elem {i} bit mismatch");
    }
    // Fp4E2m1 is floating-point, never integer.
    assert_eq!(decode_int_to_i128(DType::Fp4E2m1, &packed), None);

    // Signed-zero (+0.0 = 0x0 vs -0.0 = 0x8) in low nibble counts as signed_zero=1, max_abs_diff=0.
    let pos_zero_byte = [0x20u8]; // [+0.0, +1.0]
    let neg_zero_byte = [0x28u8]; // [-0.0, +1.0]
    let sz = compare_tensors_bytes(DType::Fp4E2m1, &pos_zero_byte, &neg_zero_byte);
    assert_eq!(sz.n_elems, 2);
    assert_eq!(sz.n_diff, 1);
    assert_eq!(sz.signed_zero, 1);
    assert_eq!(sz.max_abs_diff, 0.0);
    assert_eq!(sz.rel_l2_error, 0.0);
    assert!((sz.cosine_similarity - 1.0).abs() < 1e-12);

    // Float grading in evaluate_span_output: Fp4E2m1 passes on exact / signed-zero / small float diff,
    // and fails on large float diff or cross-dtype odd element length mismatch.
    let sz_cmp = evaluate_span_output(
        "w".into(),
        DType::Fp4E2m1,
        DType::Fp4E2m1,
        &pos_zero_byte,
        &neg_zero_byte,
        None,
        1e-2,
        0.999,
        4.0,
    );
    assert!(sz_cmp.pass, "signed-zero fp4e2m1 should pass float tolerance: {sz_cmp:?}");

    // [6.0, 4.0, 3.0, 2.0] (nibbles 7, 6, 5, 4) vs [6.0, 4.0, 3.0, 1.5] (nibbles 7, 6, 5, 3).
    let fp4_a = [0x67u8, 0x45u8];
    let fp4_b = [0x67u8, 0x35u8];
    let fp4_diff = compare_tensors_bytes(DType::Fp4E2m1, &fp4_a, &fp4_b);
    assert_eq!(fp4_diff.n_elems, 4);
    assert_eq!(fp4_diff.n_diff, 1);
    assert_eq!(fp4_diff.signed_zero, 0);
    assert!((fp4_diff.max_abs_diff - 0.5).abs() < 1e-12);
    let fp4_loose =
        evaluate_span_output("w".into(), DType::Fp4E2m1, DType::Fp4E2m1, &fp4_a, &fp4_b, None, 0.1, 0.99, 4.0);
    assert!(fp4_loose.pass, "fp4e2m1 within float rel_l2/cos must pass: {fp4_loose:?}");
    let fp4_tight =
        evaluate_span_output("w".into(), DType::Fp4E2m1, DType::Fp4E2m1, &fp4_a, &fp4_b, None, 0.01, 0.9999, 4.0);
    assert!(!fp4_tight.pass, "fp4e2m1 outside tight float tol must fail: {fp4_tight:?}");

    // Cross-dtype float comparison: Fp4E2m1 [4 elems = 2 B] vs F32 [4 elems = 16 B].
    let f32_ref = f32_bytes(&[6.0, 4.0, 3.0, 2.0]);
    let cross_ok =
        evaluate_span_output("w".into(), DType::Fp4E2m1, DType::F32, &fp4_a, &f32_ref, None, 1e-6, 0.9999, 4.0);
    assert!(cross_ok.pass, "exact fp4e2m1 -> f32 must pass: {cross_ok:?}");
    // Odd F32 element count (3 elems = 12 B) vs Fp4E2m1 (4 elems = 2 B) must fail length check.
    let f32_odd = f32_bytes(&[6.0, 4.0, 3.0]);
    let cross_odd = evaluate_span_output("w".into(), DType::Fp4E2m1, DType::F32, &fp4_a, &f32_odd, None, 1.0, 0.0, 4.0);
    assert!(!cross_odd.pass, "mismatched element count (4 vs 3) must fail");
}

#[test]
fn i4_and_u4_exact_decoding_and_exact_integer_span_grading() {
    // Verify all 16 nibble values for I4 (-8..=7) and U4 (0..=15).
    let packed: Vec<u8> = (0u8..8).map(|i| (2 * i) | ((2 * i + 1) << 4)).collect();
    let expected_i4: Vec<i128> = vec![0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
    let expected_u4: Vec<i128> = (0..16).collect();

    for nib in 0u8..16 {
        assert_eq!(i4_to_i8(nib) as i128, expected_i4[nib as usize]);
        assert_eq!(u4_to_u8(nib) as i128, expected_u4[nib as usize]);
    }

    assert_eq!(decode_int_to_i128(DType::I4, &packed), Some(expected_i4.clone()));
    assert_eq!(decode_int_to_i128(DType::U4, &packed), Some(expected_u4.clone()));
    assert_eq!(decode_to_f64(DType::I4, &packed), expected_i4.iter().map(|&v| v as f64).collect::<Vec<f64>>());
    assert_eq!(decode_to_f64(DType::U4, &packed), expected_u4.iter().map(|&v| v as f64).collect::<Vec<f64>>());

    // Exact integer grading for I4: identical bytes pass; single nibble off-by-1 fails despite high cosine.
    let i4_ref = [0x76u8, 0x87u8]; // [6, 7, 7, -8]
    let i4_off1 = [0x76u8, 0x86u8]; // [6, 7, 6, -8] (elem 2 off by 1)
    let i4_ok = evaluate_span_output("q".into(), DType::I4, DType::I4, &i4_ref, &i4_ref, None, 0.5, 0.5, 4.0);
    assert!(i4_ok.pass, "identical I4 must pass: {i4_ok:?}");
    assert_eq!(i4_ok.metrics.n_elems, 4);
    assert_eq!(i4_ok.metrics.n_diff, 0);

    let i4_fail = evaluate_span_output("q".into(), DType::I4, DType::I4, &i4_ref, &i4_off1, None, 0.5, 0.5, 4.0);
    assert!(!i4_fail.pass, "1-nibble diff in I4 must FAIL exact integer grading even with loose tol");
    assert_eq!(i4_fail.metrics.n_diff, 1);

    // Exact integer grading for U4.
    let u4_ref = [0xf0u8, 0xbau8]; // [0, 15, 10, 11]
    let u4_off1 = [0xe0u8, 0xbau8]; // [0, 14, 10, 11]
    assert!(evaluate_span_output("u".into(), DType::U4, DType::U4, &u4_ref, &u4_ref, None, 0.0, 1.0, 0.0).pass);
    let u4_fail = evaluate_span_output("u".into(), DType::U4, DType::U4, &u4_ref, &u4_off1, None, 0.5, 0.5, 4.0);
    assert!(!u4_fail.pass, "1-nibble diff in U4 must FAIL exact integer grading");
    assert_eq!(u4_fail.metrics.n_diff, 1);

    // Cross-dtype integer comparison: I4 vs I8 with matching values passes; I4 vs U4 with same raw bits
    // representing -1 vs 15 MUST fail; I4 vs Fp4E2m1 (int vs float) MUST fail closed.
    let i8_matching: Vec<u8> = [6i8, 7, 7, -8].iter().map(|&v| v as u8).collect();
    let i4_to_i8 = evaluate_span_output("q".into(), DType::I4, DType::I8, &i4_ref, &i8_matching, None, 0.0, 1.0, 0.0);
    assert!(i4_to_i8.pass, "exact I4->I8 integer equality must pass: {i4_to_i8:?}");
    assert_eq!(i4_to_i8.metrics.n_diff, 0);

    let neg_one_bits = [0x0fu8]; // I4: [-1, 0], U4: [15, 0]
    let i4_vs_u4 =
        evaluate_span_output("q".into(), DType::I4, DType::U4, &neg_one_bits, &neg_one_bits, None, 1.0, 0.0, 0.0);
    assert!(!i4_vs_u4.pass, "I4(-1) vs U4(15) must fail exact integer equality");
    assert_eq!(i4_vs_u4.metrics.n_diff, 1);

    let i4_vs_fp4 = evaluate_span_output("q".into(), DType::I4, DType::Fp4E2m1, &[0x21], &[0x42], None, 1.0, 0.0, 0.0);
    assert!(!i4_vs_fp4.pass, "int (I4) vs float (Fp4E2m1) must fail closed");
}

#[test]
fn sub_byte_dump_recording_invariants_and_span_replay_fail_closed_on_odd_counts_and_mismatches() {
    let root = temp_dir("sub-byte-e2e");

    // 1. Dump validation: valid even FP4 dump roundtrips and compares; odd shape fails closed.
    let dir_a = root.join("ref");
    let dir_b = root.join("cand");
    let fp4_raw = [0x21u8, 0x64u8]; // [0.5, 1.0, 2.0, 4.0]
    assert!(
        write_tensor_dump(&dir_a, "odd_fp4", DType::Fp4E2m1, vec![3], &fp4_raw, None, false).is_err(),
        "odd shape for fp4e2m1 must fail closed"
    );
    assert!(
        write_tensor_dump(&dir_a, "odd_i4", DType::I4, vec![2, 3], &[0u8; 3], None, false).is_err(),
        "odd innermost dim for i4 must fail closed"
    );
    assert!(
        write_tensor_dump(&dir_a, "bad_len_u4", DType::U4, vec![4], &[0u8; 3], None, false).is_err(),
        "byte length mismatch for u4 shape [4] must fail closed"
    );

    let ea = write_tensor_dump(&dir_a, "act", DType::Fp4E2m1, vec![4], &fp4_raw, None, false).unwrap();
    let eb = write_tensor_dump(&dir_b, "act", DType::Fp4E2m1, vec![4], &fp4_raw, None, false).unwrap();
    write_dump_index(
        &dir_a,
        &DumpIndex { model: "m".into(), prompt_tokens: vec![1], generated_tokens: vec![], tensors: vec![ea] },
    )
    .unwrap();
    write_dump_index(
        &dir_b,
        &DumpIndex { model: "m".into(), prompt_tokens: vec![1], generated_tokens: vec![], tensors: vec![eb] },
    )
    .unwrap();
    let drep = compare_dump_dirs(&dir_a, &dir_b).unwrap();
    assert!(!drep.length_mismatch);
    assert!(drep.passes_thresholds(0.9999, 1e-4));
    assert_eq!(load_named_tensor_f64(&dir_a, "act", None).unwrap(), Some(vec![0.5, 1.0, 2.0, 4.0]));

    // 2. LogitsRecording rejects odd vocab_size for packed sub-byte dtype, accepts even vocab_size.
    let mut odd_steps = BTreeMap::new();
    odd_steps.insert("step_0_logits".to_string(), vec![0x21, 0x64]);
    assert!(
        LogitsRecording::new("m", None, vec![1], vec![0], 3, DType::Fp4E2m1, odd_steps.clone()).is_err(),
        "odd vocab_size for fp4e2m1 recording must fail closed"
    );
    let rec = LogitsRecording::new("m", None, vec![1], vec![0], 4, DType::Fp4E2m1, odd_steps).unwrap();
    assert_eq!(rec.decode_step("step_0_logits"), Some(vec![0.5, 1.0, 2.0, 4.0]));

    // 3. Invariants comparator works on Fp4E2m1 and fails on byte length mismatch.
    let inv_ok = check_prefill_chunk_invariance(DType::Fp4E2m1, &fp4_raw, &fp4_raw, 0.9999, 1e-4);
    assert_eq!(inv_ok.status, InvariantStatus::Pass, "{inv_ok:?}");
    let inv_bad_len = check_prefill_chunk_invariance(DType::Fp4E2m1, &fp4_raw, &fp4_raw[..1], 0.9999, 1e-4);
    assert_eq!(inv_bad_len.status, InvariantStatus::Fail);

    // 4. Span replay with sub-byte outputs (Fp4E2m1 / I4 / U4) and odd-element failure.
    let make_subbyte_manifest = |b_entry: &str, y_dtype: &str, y_len: u64| {
        let s = format!(
            r#"{{
          "schema_version": "edge-1",
          "model": "subbyte-{b_entry}",
          "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
          "buffers": {{
            "x":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
            "mid": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" }},
            "y":   {{ "arena": "vram", "dtype": "{y_dtype}", "shape": [{y_len}], "kind": "output" }}
          }},
          "modules": {{
            "m": {{
              "target": "cubin",
              "source": "a.cubin",
              "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
            }}
          }},
          "ops": {{
            "op_a": {{
              "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "a_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
            }},
            "op_b": {{
              "params": ["in buffer<f32>@vram", "out buffer<{y_dtype}>@vram"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "{b_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
            }}
          }},
          "programs": {{
            "decode": {{
              "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
              "graph": true,
              "calls": [
                {{ "op": "op_a", "args": [{{ "buf": "x" }}, {{ "buf": "mid" }}] }},
                {{ "op": "op_b", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
              ]
            }}
          }}
        }}"#
        );
        Manifest::from_json_str(&s).unwrap()
    };

    struct SubByteMockTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
        y_out: Vec<u8>,
    }
    impl SubByteMockTarget {
        fn new(manifest: Manifest, y_out: Vec<u8>) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
            buffers.insert("mid".into(), vec![0u8; 16]);
            buffers.insert("y".into(), vec![0u8; y_out.len()]);
            Self { manifest, calib: BTreeMap::new(), buffers, y_out }
        }
        fn eval_call(&mut self, call: &Call) {
            match call.op.as_str() {
                "op_a" => {
                    let x = self.buffers["x"].clone();
                    self.buffers.insert("mid".into(), x);
                }
                "op_b" => {
                    self.buffers.insert("y".into(), self.y_out.clone());
                }
                _ => {}
            }
        }
    }
    impl BufferAccess for SubByteMockTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            let src = &self.buffers[buf_name];
            dst.copy_from_slice(&src[..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            let dst = self.buffers.get_mut(buf_name).unwrap();
            dst[..src.len()].copy_from_slice(src);
            Ok(())
        }
    }
    impl ReplayTarget for SubByteMockTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            Ok(self.buffers[name].len())
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            for c in self.manifest.programs[name].calls.clone() {
                self.eval_call(&c);
            }
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            for (i, c) in self.manifest.programs[name].calls.clone().iter().enumerate() {
                self.eval_call(c);
                hook(i, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.buffers.insert("mid".into(), vec![0u8; 16]);
            self.buffers.insert("y".into(), vec![0u8; self.y_out.len()]);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(format!("unknown state `{state_name}`")))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };

    // I4 exact replay: passes on identical bytes, FAILS on 1-nibble change.
    let i4_ref_m = make_subbyte_manifest("b_v1", "i4", 4);
    let i4_cand_m = make_subbyte_manifest("b_v2", "i4", 4);
    verify(&i4_ref_m, None).expect("i4 manifest verifies");
    verify(&i4_cand_m, None).expect("i4 cand verifies");
    let mut ta = SubByteMockTarget::new(i4_ref_m.clone(), vec![0x76, 0x87]);
    let mut tb_ok = SubByteMockTarget::new(i4_cand_m.clone(), vec![0x76, 0x87]);
    assert_eq!(run_span_replay(&mut ta, &mut tb_ok, &cfg).unwrap().verdict, SpanReplayVerdict::Pass);
    let mut ta2 = SubByteMockTarget::new(i4_ref_m, vec![0x76, 0x87]);
    let mut tb_bad = SubByteMockTarget::new(i4_cand_m, vec![0x76, 0x86]);
    assert_eq!(run_span_replay(&mut ta2, &mut tb_bad, &cfg).unwrap().verdict, SpanReplayVerdict::Fail);

    // Odd F32 output (3 elems = 12 B) vs Fp4E2m1 candidate MUST fail closed as Inconclusive!
    let f32_odd_m = make_subbyte_manifest("b_v1", "f32", 3);
    let fp4_cand_m = make_subbyte_manifest("b_v2", "fp4e2m1", 4);
    let mut ta_odd = SubByteMockTarget::new(f32_odd_m, f32_bytes(&[1.0, 2.0, 3.0]));
    let mut tb_fp4 = SubByteMockTarget::new(fp4_cand_m, vec![0x21, 0x64]);
    let rep_odd = run_span_replay(&mut ta_odd, &mut tb_fp4, &cfg).unwrap();
    assert_eq!(rep_odd.verdict, SpanReplayVerdict::Inconclusive, "{rep_odd:?}");
    assert!(rep_odd.spans[0].reason.contains("odd packed element count"), "reason: {}", rep_odd.spans[0].reason);

    // Unverified odd sub-byte shape [3] in manifest MUST fail closed in both span_replay and invariants!
    let fp4_odd_m = make_subbyte_manifest("b_v1", "fp4e2m1", 3);
    let fp4_odd_cand_m = make_subbyte_manifest("b_v2", "fp4e2m1", 3);
    let mut ta_odd_fp4 = SubByteMockTarget::new(fp4_odd_m.clone(), vec![0x21, 0x64]);
    let mut tb_odd_fp4 = SubByteMockTarget::new(fp4_odd_cand_m, vec![0x21, 0x64]);
    let rep_odd_fp4 = run_span_replay(&mut ta_odd_fp4, &mut tb_odd_fp4, &cfg).unwrap();
    assert_eq!(rep_odd_fp4.verdict, SpanReplayVerdict::Inconclusive, "{rep_odd_fp4:?}");

    let mut inv_t = SubByteMockTarget::new(fp4_odd_m, vec![0x21, 0x64]);
    assert!(
        check_eager_vs_graph_invariance(
            &mut inv_t,
            "decode",
            &BTreeMap::new(),
            "y",
            DType::Fp4E2m1,
            0.999,
            1e-4,
            &mut |_| Ok(())
        )
        .is_err(),
        "odd fp4e2m1 output shape must fail closed in invariants"
    );
    // Mismatched dtype between manifest (`i4`) and invariant (`fp4e2m1`) must fail closed.
    let i4_m = make_subbyte_manifest("b_v1", "i4", 4);
    let mut inv_mismatch = SubByteMockTarget::new(i4_m, vec![0x21, 0x64]);
    assert!(
        check_eager_vs_graph_invariance(
            &mut inv_mismatch,
            "decode",
            &BTreeMap::new(),
            "y",
            DType::Fp4E2m1,
            0.999,
            1e-4,
            &mut |_| Ok(())
        )
        .is_err(),
        "dtype mismatch between manifest and invariant must fail closed"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn diff_manifests_tracks_peer_copy_transient_vmm_arch_sources_and_arena_device_uma_fold() {
    let base_json = r#"{
      "schema_version": "edge-1",
      "model": "multi-gpu-diff-ref",
      "arenas": {
        "vram0": { "tier": "vram_static", "device": 0 },
        "vram1": { "tier": "vram_static", "device": 1 },
        "vmm0":  { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0, "device": 0 },
        "host0": { "tier": "host_pinned", "uma_fold": false }
      },
      "states": {
        "vision_ws": { "arena": "vmm0", "kind": "byte_pool", "min_bytes": 0, "max_bytes": 2097152 }
      },
      "buffers": {
        "x0":   { "arena": "vram0", "dtype": "f32", "shape": [4], "kind": "input" },
        "h0":   { "arena": "host0", "dtype": "f32", "shape": [4], "kind": "input" },
        "mid0": { "arena": "vram0", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "mid1": { "arena": "vram1", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "y1":   { "arena": "vram1", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": {
        "m0": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
          "arch_sources": {
            "sm_120": {
              "source": "a_sm120.cubin",
              "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            }
          }
        }
      },
      "ops": {
        "op0": {
          "params": ["in buffer<f32>@vram0", "in buffer<f32>@host0", "inout state@vmm0", "out buffer<f32>@vram0"],
          "impl": { "launches": [{ "module": "m0", "entry": "k0", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "p2p_send": {
          "params": ["inout buffer<f32>@vram0", "inout buffer<f32>@vram1", "u64"],
          "impl": {
            "launches": [{
              "entry": "extern:peer_copy",
              "args": [{ "param": 0 }, { "param": 1 }, { "param": 2 }]
            }]
          }
        },
        "op1": {
          "params": ["in buffer<f32>@vram1", "out buffer<f32>@vram1"],
          "impl": { "launches": [{ "module": "m0", "entry": "k1", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": false,
          "transient_vmm_states": ["vision_ws"],
          "calls": [
            { "op": "op0", "args": [{ "buf": "x0" }, { "buf": "h0" }, { "state": "vision_ws" }, { "buf": "mid0" }] },
            { "op": "p2p_send", "args": [{ "buf": "mid0" }, { "buf": "mid1" }, { "u64": 16 }] },
            { "op": "op1", "args": [{ "buf": "mid1" }, { "buf": "y1" }] }
          ]
        }
      }
    }"#;

    let ref_m = Manifest::from_json_str(base_json).unwrap();
    verify(&ref_m, None).expect("multi-gpu manifest must verify");

    // 1. `extern:peer_copy` read (arg 0 = mid0) & write (arg 1 = mid1) tracking in span analysis:
    //    Even though `p2p_send` declared `inout` params, pure `extern:peer_copy` marks ONLY arg 0 as read
    //    and ONLY arg 1 as write!
    let p2p_acc = call_access(&ref_m, "decode", 1..2);
    assert_eq!(p2p_acc.reads, ["mid0".to_string()].into_iter().collect());
    assert_eq!(p2p_acc.writes, ["mid1".to_string()].into_iter().collect());
    assert_eq!(frontier_inputs(&ref_m, "decode", 1..2), ["mid0".to_string()].into_iter().collect());
    assert_eq!(frontier_outputs(&ref_m, "decode", 0..1), ["mid0".to_string()].into_iter().collect());
    assert_eq!(frontier_outputs(&ref_m, "decode", 1..2), ["mid1".to_string()].into_iter().collect());

    // Also verify direct `Call { op: "extern:peer_copy", args: [src, dst, bytes] }` without an op entry,
    // plus State -> Buf observable consumer behavior (`peer_copy(vision_ws, y1, 16)` observes `vision_ws`).
    let mut direct_m = ref_m.clone();
    direct_m.programs.get_mut("decode").unwrap().calls[1].op = "extern:peer_copy".to_string();
    let direct_acc = call_access(&direct_m, "decode", 1..2);
    assert_eq!(direct_acc.reads, ["mid0".to_string()].into_iter().collect());
    assert_eq!(direct_acc.writes, ["mid1".to_string()].into_iter().collect());
    assert_eq!(frontier_inputs(&direct_m, "decode", 1..2), ["mid0".to_string()].into_iter().collect());
    assert_eq!(frontier_outputs(&direct_m, "decode", 0..1), ["mid0".to_string()].into_iter().collect());
    assert_eq!(frontier_outputs(&direct_m, "decode", 1..2), ["mid1".to_string()].into_iter().collect());

    let mut state_p2p_m = direct_m.clone();
    state_p2p_m.programs.get_mut("decode").unwrap().calls[1].args = vec![
        kaze_edge_manifest::CallArg::State { state: "vision_ws".into(), offset: 0 },
        kaze_edge_manifest::CallArg::Buf { buf: "y1".into(), offset: 0 },
        kaze_edge_manifest::CallArg::U64 { u64: 16 },
    ];
    let sp_acc = call_access(&state_p2p_m, "decode", 1..2);
    assert_eq!(sp_acc.state_reads, ["vision_ws".to_string()].into_iter().collect());
    assert_eq!(sp_acc.writes, ["y1".to_string()].into_iter().collect());
    assert!(
        unverified_state_writes(&state_p2p_m, "decode", 0..2).is_empty(),
        "peer_copy(state -> buf) must observe prior state write"
    );

    // 2. `ProgramSpec::transient_vmm_states` diff appears in `metadata_diffs`.
    let mut cand_tvmm = ref_m.clone();
    cand_tvmm.programs.get_mut("decode").unwrap().transient_vmm_states.clear();
    let d_tvmm = diff_manifests(&ref_m, &cand_tvmm);
    let dec_tvmm = d_tvmm.programs.iter().find(|p| p.program == "decode").unwrap();
    assert!(
        dec_tvmm.metadata_diffs.iter().any(|d| d.name == "transient_vmm_states" && d.kind == "changed"),
        "expected transient_vmm_states metadata diff: {:?}",
        dec_tvmm.metadata_diffs
    );

    // 3. `ModuleSpec::arch_sources` diff caught in `same_op_impl` / `op_changes` & produces spans.
    let mut cand_arch = ref_m.clone();
    cand_arch.modules.get_mut("m0").unwrap().arch_sources.get_mut("sm_120").unwrap().sha256 =
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string();
    let d_arch = diff_manifests(&ref_m, &cand_arch);
    let changed_arch = op_changes(&ref_m, &cand_arch);
    assert_eq!(changed_arch.get("op0"), Some(&"impl"));
    assert_eq!(changed_arch.get("op1"), Some(&"impl"));
    assert!(!changed_arch.contains_key("p2p_send"));
    assert!(
        d_arch.op_diffs.iter().any(|d| d.name == "op0" && d.kind == "impl" && d.detail == "arch_sources"),
        "expected arch_sources op_diff: {:?}",
        d_arch.op_diffs
    );
    let dec_arch = d_arch.programs.iter().find(|p| p.program == "decode").unwrap();
    assert_eq!(dec_arch.spans.len(), 2, "op0 (0..1) and op1 (2..3) must each produce a span: {:?}", dec_arch.spans);
    assert_eq!(dec_arch.spans[0].a_range(), 0..1);
    assert_eq!(dec_arch.spans[1].a_range(), 2..3);

    // Hex-case-only change in `arch_sources.sha256` produces 0 diffs.
    let mut cand_case = ref_m.clone();
    cand_case.modules.get_mut("m0").unwrap().arch_sources.get_mut("sm_120").unwrap().sha256 =
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".to_string();
    assert!(op_changes(&ref_m, &cand_case).is_empty());

    // Adding a new arch override also triggers op_changes.
    let mut cand_arch_add = ref_m.clone();
    cand_arch_add.modules.get_mut("m0").unwrap().arch_sources.insert(
        "sm_89".into(),
        kaze_edge_manifest::ArchModuleSource {
            source: "a_sm89.cubin".into(),
            sha256: "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".into(),
        },
    );
    assert_eq!(op_changes(&ref_m, &cand_arch_add).get("op0"), Some(&"impl"));

    // 4. `Arena::{device, uma_fold}` diffs appear in `global_diffs` with clear details,
    //    and prevent vacuous `Pass` in `capture_span_reference`.
    let mut cand_dev = ref_m.clone();
    if let kaze_edge_manifest::Arena::VramStatic { ref mut device, .. } = cand_dev.arenas.get_mut("vram1").unwrap() {
        *device = 2;
    }
    let d_dev = diff_manifests(&ref_m, &cand_dev);
    let dev_entry = d_dev.global_diffs.iter().find(|d| d.name == "arenas.vram1").expect("arenas.vram1 global_diff");
    assert_eq!(dev_entry.kind, "changed");
    assert!(dev_entry.detail.contains("device: 1 -> 2"), "unexpected detail: {}", dev_entry.detail);

    let mut cand_uma = ref_m.clone();
    if let kaze_edge_manifest::Arena::HostPinned { ref mut uma_fold, .. } = cand_uma.arenas.get_mut("host0").unwrap() {
        *uma_fold = true;
    }
    let d_uma = diff_manifests(&ref_m, &cand_uma);
    let uma_entry = d_uma.global_diffs.iter().find(|d| d.name == "arenas.host0").expect("arenas.host0 global_diff");
    assert_eq!(uma_entry.kind, "changed");
    assert!(uma_entry.detail.contains("uma_fold: false -> true"), "unexpected detail: {}", uma_entry.detail);

    // Neither `transient_vmm_states` nor `Arena.{device, uma_fold}` may return vacuous `Pass`.
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    for (label, cand) in [("transient_vmm_states", cand_tvmm), ("arena.device", cand_dev), ("arena.uma_fold", cand_uma)]
    {
        let mut ta = MockTarget::new(ref_m.clone(), 0.0);
        let cap = capture_span_reference(&mut ta, &cand, &cfg).unwrap();
        let rep = cap.finish_without_candidate().expect("metadata/global-only diff needs no candidate replay");
        assert_eq!(rep.verdict, SpanReplayVerdict::Inconclusive, "{label} must be Inconclusive: {rep:?}");
        assert_eq!(rep.exit_code(), 2);
    }

    // 5. `extern:peer_copy` DMA worker tracks arg 0 read and arg 1 write accurately,
    //    and `arch_sources` changes on an active `when`-guarded branch are NOT treated as unexercised.
    let p2p_worker_json = r#"{
      "schema_version": "edge-1",
      "model": "p2p-worker-ref",
      "arenas": {
        "vram0":   { "tier": "vram_static", "device": 0 },
        "vram1":   { "tier": "vram_static", "device": 1 },
        "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
      },
      "vars": {
        "mode": { "max": 2, "graph_mode": "bucket", "buckets": [1, 2] }
      },
      "buffers": {
        "x0":    { "arena": "vram0", "dtype": "f32", "shape": [4], "kind": "input" },
        "mid0":  { "arena": "vram0", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "mid1":  { "arena": "vram1", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "y1":    { "arena": "vram1", "dtype": "f32", "shape": [4], "kind": "output" },
        "mb.go": { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.ok": { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
      },
      "modules": {
        "m0": {
          "target": "cubin",
          "source": "a.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        },
        "m1": {
          "target": "cubin",
          "source": "b.cubin",
          "sha256": "1111111111111111111111111111111111111111111111111111111111111111",
          "arch_sources": {
            "sm_120": {
              "source": "b_sm120.cubin",
              "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            }
          }
        }
      },
      "ops": {
        "kick": {
          "params": ["in buffer<f32>@vram0", "out buffer<f32>@vram0", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
          "impl": {
            "launches": [{ "module": "m0", "entry": "kick_k", "grid": [1,1,1], "block": [32,1,1] }]
          }
        },
        "wait_ok": {
          "params": ["in buffer<u64>@mailbox"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "post": {
          "params": ["in buffer<f32>@vram1", "out buffer<f32>@vram1"],
          "impl": {
            "launches": [
              {
                "module": "m0",
                "entry": "post_fast",
                "grid": [1,1,1],
                "block": [32,1,1],
                "when": { "var": "mode", "min": 1, "max": 1 }
              },
              {
                "module": "m1",
                "entry": "post_alt",
                "grid": [1,1,1],
                "block": [32,1,1],
                "when": { "var": "mode", "min": 2, "max": 2 }
              }
            ]
          }
        }
      },
      "workers": {
        "p2p_w": {
          "device": "dma",
          "watch": { "buf": "mb.go", "mode": "monotonic_u64", "clear_on_ack": false },
          "reads": ["mid0"],
          "writes": ["mid1"],
          "op": "extern:peer_copy",
          "args": [{ "buf": "mid0" }, { "buf": "mid1" }, { "u64": 16 }],
          "signal": { "buf": "mb.ok", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": false,
          "active_workers": ["p2p_w"],
          "calls": [
            {
              "op": "kick",
              "triggers_worker": "p2p_w",
              "bypass_signals": ["mb.ok"],
              "args": [{ "buf": "x0" }, { "buf": "mid0" }, { "buf": "mb.go" }, { "buf": "mb.ok" }]
            },
            { "op": "wait_ok", "args": [{ "buf": "mb.ok" }] },
            { "op": "post", "after": [1], "args": [{ "buf": "mid1" }, { "buf": "y1" }] }
          ]
        }
      }
    }"#;
    let pw_m = Manifest::from_json_str(p2p_worker_json).unwrap();
    verify(&pw_m, None).expect("p2p worker manifest must verify");
    // Even if `worker.reads`/`worker.writes` are stripped in an unverified manifest, `extern:peer_copy`
    // worker args still record arg 0 (`mid0`) as read and arg 1 (`mid1`) as write.
    let mut pw_stripped = pw_m.clone();
    pw_stripped.workers.get_mut("p2p_w").unwrap().reads.clear();
    pw_stripped.workers.get_mut("p2p_w").unwrap().writes.clear();
    let pw_acc = call_access(&pw_stripped, "decode", 0..1);
    assert!(pw_acc.reads.contains("mid0"), "p2p worker arg 0 read missing: {pw_acc:?}");
    assert!(pw_acc.writes.contains("mid1"), "p2p worker arg 1 write missing: {pw_acc:?}");
    assert_eq!(frontier_outputs(&pw_stripped, "decode", 0..2), ["mid1".to_string()].into_iter().collect());

    // Changing `m1.arch_sources` on the active `when` branch (`mode == 2`) is planned for replay
    // (not falsely flagged as unexercised `when`), whereas `mode == 1` IS unexercised -> Inconclusive.
    let mut pw_cand = pw_m.clone();
    pw_cand.modules.get_mut("m1").unwrap().arch_sources.get_mut("sm_120").unwrap().sha256 =
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".into();
    let mut ta_when = MockTarget::new(pw_m.clone(), 0.0);
    ta_when.buffers.insert("x0".into(), vec![0u8; 16]);
    ta_when.buffers.insert("mid0".into(), vec![0u8; 16]);
    ta_when.buffers.insert("mid1".into(), vec![0u8; 16]);
    ta_when.buffers.insert("y1".into(), vec![0u8; 16]);
    ta_when.buffers.insert("mb.go".into(), vec![0u8; 8]);
    ta_when.buffers.insert("mb.ok".into(), vec![0u8; 8]);

    let cfg_active = SpanReplayConfig {
        program: "decode".into(),
        vars: [("mode".into(), 2)].into_iter().collect(),
        measure_self_noise: false,
        ..SpanReplayConfig::default()
    };
    let cap_active = capture_span_reference(&mut ta_when, &pw_cand, &cfg_active).unwrap();
    assert!(cap_active.has_replayable_spans(), "active when branch with arch_sources diff must be planned for replay");

    let cfg_inactive = SpanReplayConfig {
        program: "decode".into(),
        vars: [("mode".into(), 1)].into_iter().collect(),
        measure_self_noise: false,
        ..SpanReplayConfig::default()
    };
    let cap_inactive = capture_span_reference(&mut ta_when, &pw_cand, &cfg_inactive).unwrap();
    assert!(!cap_inactive.has_replayable_spans(), "inactive when branch with arch_sources diff must be Inconclusive");
    let rep_inactive = cap_inactive.finish_without_candidate().unwrap();
    assert!(!rep_inactive.pass);
    assert_eq!(rep_inactive.verdict, SpanReplayVerdict::Inconclusive);
    assert!(rep_inactive.spans[0].reason.contains("unexercised `when`"));
}

#[test]
fn v1_control_plane_json_schemas_for_invariants_span_and_logits_gate() {
    // 1. InvariantsReport emits `"invariants"` key, canonical IDs, and `"skip"` (never `"skipped"`).
    let ref_b = f32_bytes(&[4.0, 1.0, 0.0, -1.0]);
    let same_b = f32_bytes(&[4.0, 1.0, 0.0, -1.0]);
    let i1 = check_prefill_chunk_invariance(DType::F32, &ref_b, &same_b, 0.9999, 1e-4);
    let i2 = check_program_equivalence_invariance(DType::F32, &[("prefill_vs_decode", &ref_b, &same_b)], 0.9999, 1e-4);
    let i4 = check_batch_isolation_invariance(DType::F32, &[("slot0", &ref_b, &same_b)], 0.9999, 1e-4);
    let skip = InvariantResult::skipped("I3_graph_equivalence", "graph=false");
    let na = InvariantResult::not_applicable("I5_vmm_elasticity", "dense model");
    let rep = InvariantsReport::from_results(vec![i1, i2, skip, i4, na]);
    let v = serde_json::to_value(&rep).unwrap();
    assert_eq!(v["pass"], serde_json::json!(false));
    assert!(v.get("results").is_none(), "must emit `invariants`, not `results`");
    let invs = v["invariants"].as_array().unwrap();
    assert_eq!(invs[0]["id"], "I1_chunk_invariance");
    assert_eq!(invs[0]["status"], "pass");
    assert_eq!(invs[1]["id"], "I2_program_equivalence");
    assert_eq!(invs[2]["id"], "I3_graph_equivalence");
    assert_eq!(invs[2]["status"], "skip");
    assert_eq!(invs[3]["id"], "I4_batch_isolation");
    assert_eq!(invs[4]["id"], "I5_vmm_elasticity");
    assert_eq!(invs[4]["status"], "not_applicable");

    // 2. E2eLogitsGateReport enforces `median_kl_threshold`, `max_regret_1`, and NaN fail-closed.
    let mut ref_steps = BTreeMap::new();
    ref_steps.insert("prefill_last_logits".into(), vec![5.0, 2.0, 0.0, -1.0]);
    ref_steps.insert("step_0_logits".into(), vec![5.0, 2.0, 0.0, -1.0]);
    let rec = LogitsRecording::from_f64_steps("m", None, vec![1], vec![0], 4, &ref_steps).unwrap();

    let mut cand_ok = BTreeMap::new();
    cand_ok.insert("prefill_last_logits".into(), vec![4.98, 2.01, 0.0, -1.0]);
    cand_ok.insert("step_0_logits".into(), vec![4.99, 2.0, 0.0, -1.0]);
    let r_ok = check_logits_recording_with_thresholds(
        &rec,
        &cand_ok,
        LogitsGateThresholds {
            cos_threshold: 0.99,
            kl_threshold: 0.05,
            max_kl_threshold: None,
            median_kl_threshold: Some(0.01),
            max_regret_1: Some(0),
        },
    )
    .unwrap();
    assert!(r_ok.pass, "expected pass: {r_ok:?}");
    assert_eq!(r_ok.reason, "ok");
    assert_eq!(r_ok.logits.flips, 0);
    assert_eq!(r_ok.logits.regret_gt_1, 0);
    let rv = serde_json::to_value(&r_ok).unwrap();
    assert!(rv["logits"]["mean_kl"].is_f64());
    assert!(rv["logits"]["median_kl"].is_f64());
    assert!(rv["logits"]["p99_kl"].is_f64());
    assert!(rv["logits"]["max_kl"].is_f64());
    assert_eq!(rv["logits"]["flips"], 0);
    assert_eq!(rv["logits"]["regret_gt_1"], 0);
    assert!(rv["logits"]["max_regret"].is_f64());
    assert_eq!(rv["logits"]["noise_floor"], 0.0);

    // Regret >= 1.0 flip rejected by `max_regret_1 = Some(0)` even with generous cos/kl thresholds.
    let mut cand_flip = BTreeMap::new();
    cand_flip.insert("prefill_last_logits".into(), vec![5.0, 2.0, 0.0, -1.0]);
    cand_flip.insert("step_0_logits".into(), vec![1.5, 4.0, 0.0, -1.0]); // flip with regret = 3.0 >= 1.0
    let r_flip = check_logits_recording_with_thresholds(
        &rec,
        &cand_flip,
        LogitsGateThresholds {
            cos_threshold: 0.0,
            kl_threshold: 100.0,
            max_kl_threshold: None,
            median_kl_threshold: Some(100.0),
            max_regret_1: Some(0),
        },
    )
    .unwrap();
    assert!(!r_flip.pass);
    assert_eq!(r_flip.logits.flips, 1);
    assert_eq!(r_flip.logits.regret_gt_1, 1);
    assert!(r_flip.reason.contains("regret_gt_1"), "reason={}", r_flip.reason);

    // NaN threshold fails closed.
    let r_nan = check_logits_recording_with_thresholds(
        &rec,
        &cand_ok,
        LogitsGateThresholds {
            cos_threshold: 0.99,
            kl_threshold: f64::NAN,
            max_kl_threshold: None,
            median_kl_threshold: None,
            max_regret_1: None,
        },
    )
    .unwrap();
    assert!(!r_nan.pass);
    assert!(r_nan.reason.contains("non-finite"), "reason={}", r_nan.reason);
}

#[test]
fn p0_p1_numerical_edge_cases_e8m0_bf16_nan_all_neg_inf_logits_and_noise_multiplier() {
    // 1. OCP UE8M0(0) == 2^-127 (`0x0040_0000`), NOT 0.0.
    assert_eq!(fp8_e8m0_to_f32(0).to_bits(), 0x0040_0000);
    assert_eq!(fp8_e8m0_to_f32(0), 2.0f32.powi(-127));
    assert_eq!(fp8_e8m0_to_f32(127), 1.0);
    assert!(fp8_e8m0_to_f32(0xff).is_nan());

    // 2. `f32_to_bf16` preserves NaN as canonical quiet NaN (`0x7fc0`) for every NaN bit pattern.
    for nan_bits in [0x7f80_0001u32, 0x7fff_ffff, 0x7fc0_0000, 0xff80_0001, 0xffff_ffff] {
        let bf = f32_to_bf16(f32::from_bits(nan_bits));
        assert_eq!(bf, 0x7fc0, "NaN {nan_bits:#010x} must map to canonical qNaN 0x7fc0, got {bf:#06x}");
        assert!(bf16_to_f32(bf).is_nan());
    }
    assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
    assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);

    // 3. `compare_logits_f64`: candidate all `-inf` when `argmax_ref == 0` MUST fail top1_match & regret!
    let ref_logits = vec![5.0, 2.0, 1.0, 0.0];
    let cand_all_neg_inf = vec![f64::NEG_INFINITY; 4];
    let m1 = compare_logits_f64(&ref_logits, &cand_all_neg_inf);
    assert_eq!(m1.argmax_ref, 0);
    assert!(!m1.top1_match, "all -inf candidate must NEVER match argmax_ref == 0");
    assert!(m1.top1_regret.is_infinite());
    assert!(m1.kl_symmetric.is_infinite());
    assert!(m1.cosine_similarity.is_nan());

    let m2 = compare_logits_f64(&cand_all_neg_inf, &cand_all_neg_inf);
    assert!(!m2.top1_match);
    assert!(m2.top1_regret.is_infinite());
    assert!(m2.kl_symmetric.is_infinite());
    assert!(m2.cosine_similarity.is_nan());

    // 4. `noise_multiplier` NaN / <= 0 / +inf rejected fail-closed in `evaluate_span_output`.
    let ref_b = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    for bad_mult in [f64::NAN, 0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
        let cmp = evaluate_span_output(
            "y".into(),
            DType::F32,
            DType::F32,
            &ref_b,
            &ref_b,
            Some(&ref_b),
            1e-2,
            0.999,
            bad_mult,
        );
        assert!(!cmp.pass, "noise_multiplier={bad_mult} must fail closed");
    }
}

#[test]
fn p0_5_inout_state_consumer_and_float_typed_state_capture_grading() {
    // 1. Producer writes `kv`, unchanged downstream `InOut` consumer reads `kv` and writes observable `y`:
    //    `align_program_calls` coalesces to `0..2`, and `unverified_state_writes(0..2)` is empty!
    let make_chain = |write_entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "inout-consumer-{write_entry}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }}, "vmm": {{ "tier": "vram_vmm", "chunk_mib": 2 }} }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096, "dtype": "bf16" }}
              }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }},
                "y2": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{ "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }}
              }},
              "ops": {{
                "kv_write": {{
                  "params": ["in buffer<f32>@vram", "out state@vmm"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{write_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "paged_attn": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "attn_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": false,
                  "calls": [
                    {{ "op": "kv_write", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}] }},
                    {{ "op": "paged_attn", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}, {{ "buf": "y" }}] }},
                    {{ "op": "paged_attn", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}, {{ "buf": "y2" }}] }}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("chain verifies");
        m
    };
    let m_a = make_chain("w_v1");
    let m_b = make_chain("w_v2");
    let d = diff_manifests(&m_a, &m_b);
    let dec = d.programs.iter().find(|p| p.program == "decode").unwrap();
    assert_eq!(dec.spans.len(), 1);
    assert_eq!(dec.spans[0].a_range(), 0..2, "must coalesce through first InOut consumer without cascading to call 2");
    assert!(unverified_state_writes(&m_a, "decode", 0..2).is_empty());

    // 2. Float-typed State (`dtype: "bf16"`) captured during span replay is graded with float
    //    tolerances (small bf16 rounding passes; large error fails!).
    let make_float_state = |entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "float-state-{entry}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }}, "vmm": {{ "tier": "vram_vmm", "chunk_mib": 2 }} }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096, "dtype": "bf16" }}
              }},
              "buffers": {{
                "x": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{ "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }}
              }},
              "ops": {{
                "fused": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": false,
                  "calls": [{{ "op": "fused", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}, {{ "buf": "y" }}] }}]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("float state verifies");
        m
    };
    struct FloatStateTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
        kv_bf16: Vec<u8>,
        delta: f32,
        reset_called: bool,
    }
    impl FloatStateTarget {
        fn new(manifest: Manifest, delta: f32) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
            buffers.insert("y".into(), vec![0u8; 16]);
            let primed: Vec<u8> =
                [10.0f32, 20.0, 30.0, 40.0].iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
            Self { manifest, calib: BTreeMap::new(), buffers, kv_bf16: primed, delta, reset_called: false }
        }
    }
    impl BufferAccess for FloatStateTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            dst.copy_from_slice(&self.buffers[buf_name][..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            self.buffers.get_mut(buf_name).unwrap()[..src.len()].copy_from_slice(src);
            Ok(())
        }
        fn supports_state_capture(&self, state_name: &str) -> bool {
            state_name == "kv"
        }
        fn copy_state_d2h(&self, state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
            Ok((state_name == "kv").then(|| self.kv_bf16.clone()))
        }
    }
    impl ReplayTarget for FloatStateTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            Ok(self.buffers[name].len())
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, _name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (i, c) in calls.iter().enumerate() {
                self.buffers.insert("y".into(), f32_bytes(&[2.0, 4.0, 6.0, 8.0]));
                let prev = decode_to_f64(DType::Bf16, &self.kv_bf16);
                let next: Vec<u8> = prev
                    .iter()
                    .map(|&v| (v as f32) + 1.0 + self.delta)
                    .flat_map(|v| f32_to_bf16(v).to_le_bytes())
                    .collect();
                self.kv_bf16 = next;
                hook(i, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.reset_called = true;
            self.kv_bf16.fill(0);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(state_name.into()))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    let fm_a = make_float_state("f_v1");
    let fm_b = make_float_state("f_v2");
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };

    // Small bf16 delta (0.05 on ~20..40 -> rel_l2 < 2e-3) MUST pass with float state grading,
    // AND primed `kv_bf16` must NOT be clobbered by `reset_sequence_state(false)`!
    let mut ta = FloatStateTarget::new(fm_a.clone(), 0.0);
    let mut tb_ok = FloatStateTarget::new(fm_b.clone(), 0.05);
    let rep_ok = run_span_replay(&mut ta, &mut tb_ok, &cfg).unwrap();
    assert!(!ta.reset_called, "primed InOut State must not be clobbered by reset_sequence_state");
    assert_eq!(rep_ok.verdict, SpanReplayVerdict::Pass, "{rep_ok:?}");
    let st_out = rep_ok.spans[0].outputs.iter().find(|o| o.buffer == "state:kv").unwrap();
    assert_eq!(st_out.dtype, "bf16");
    assert!(st_out.pass);

    // Large bf16 corruption (delta = 5.0) MUST still fail!
    let mut ta2 = FloatStateTarget::new(fm_a, 0.0);
    let mut tb_bad = FloatStateTarget::new(fm_b, 5.0);
    let rep_bad = run_span_replay(&mut ta2, &mut tb_bad, &cfg).unwrap();
    assert_eq!(rep_bad.verdict, SpanReplayVerdict::Fail, "{rep_bad:?}");
}

#[test]
fn p1_cached_graph_bucket_all_batch_rows_npy_u2_and_dump_path_safety() {
    // 1. `check_eager_vs_graph_invariance` handles already-cached graph bucket AND checks ALL rows 0..B-1!
    let raw = r#"{
      "schema_version": "edge-1",
      "model": "batched-graph-inv",
      "arenas": { "vram": { "tier": "vram_static" } },
      "buffers": {
        "x": { "arena": "vram", "dtype": "f32", "shape": [2, 4], "kind": "input" },
        "y": { "arena": "vram", "dtype": "f32", "shape": [2, 4], "kind": "output" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
      },
      "ops": {
        "copy": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 2, "tokens_per_seq": 1 },
          "graph": true,
          "calls": [{ "op": "copy", "args": [{ "buf": "x" }, { "buf": "y" }] }]
        }
      }
    }"#;
    let m = Manifest::from_json_str(raw).unwrap();
    verify(&m, None).unwrap();

    struct BatchedGraphTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        y_bytes: Vec<u8>,
        force_eager: bool,
        captures: u64,
        launches: u64,
        corrupt_row0_in_graph: bool,
    }
    impl BufferAccess for BatchedGraphTarget {
        fn copy_d2h(&self, _buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            dst.copy_from_slice(&self.y_bytes[..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, _buf_name: &str, _src: &[u8]) -> Result<(), TestError> {
            Ok(())
        }
    }
    impl ReplayTarget for BatchedGraphTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, _name: &str) -> Result<usize, TestError> {
            Ok(32) // 2 rows x 4 f32
        }
        fn force_eager(&self) -> bool {
            self.force_eager
        }
        fn set_force_eager(&mut self, force: bool) {
            self.force_eager = force;
        }
        fn run_program(&mut self, _name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            if !self.force_eager {
                if self.captures == 0 {
                    self.captures += 1;
                }
                self.launches += 1;
            }
            let row0 = if !self.force_eager && self.corrupt_row0_in_graph {
                [0.0f32, 0.0, 0.0, 9.0]
            } else {
                [5.0f32, 1.0, 0.0, -1.0]
            };
            let row1 = [2.0f32, 4.0, 1.0, 0.0];
            let mut out = f32_bytes(&row0);
            out.extend_from_slice(&f32_bytes(&row1));
            self.y_bytes = out;
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            _name: &str,
            _vars: &BTreeMap<String, u64>,
            _hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(state_name.into()))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (self.captures, self.launches, 0)
        }
    }

    // Already-cached graph (`captures == 1` upfront): must PASS when both rows match!
    let mut t_cached = BatchedGraphTarget {
        manifest: m.clone(),
        calib: BTreeMap::new(),
        y_bytes: vec![0u8; 32],
        force_eager: false,
        captures: 1,
        launches: 3,
        corrupt_row0_in_graph: false,
    };
    let r_ok = check_eager_vs_graph_invariance(
        &mut t_cached,
        "decode",
        &BTreeMap::new(),
        "y",
        DType::F32,
        DEFAULT_INVARIANT_COS_TOL,
        DEFAULT_INVARIANT_KL_TOL,
        &mut |_| Ok(()),
    )
    .unwrap();
    assert_eq!(r_ok.status, InvariantStatus::Pass, "already-cached graph must pass: {r_ok:?}");

    // Row 0 corrupted while Row 1 matches: MUST FAIL (all batch rows 0..B-1 checked!).
    let mut t_bad_row0 = BatchedGraphTarget {
        manifest: m,
        calib: BTreeMap::new(),
        y_bytes: vec![0u8; 32],
        force_eager: false,
        captures: 0,
        launches: 0,
        corrupt_row0_in_graph: true,
    };
    let r_bad = check_eager_vs_graph_invariance(
        &mut t_bad_row0,
        "decode",
        &BTreeMap::new(),
        "y",
        DType::F32,
        DEFAULT_INVARIANT_COS_TOL,
        DEFAULT_INVARIANT_KL_TOL,
        &mut |_| Ok(()),
    )
    .unwrap();
    assert_eq!(r_bad.status, InvariantStatus::Fail, "corrupt batch row 0 must FAIL: {r_bad:?}");
    assert!(r_bad.detail.contains("worst_row=0"), "detail={}", r_bad.detail);

    // 2. `load_npy_to_f64` rejects ambiguous `<u2` fail-closed; `load_npy_to_f64_with_dtype(..., Some(Bf16))` decodes it.
    let root = temp_dir("npy-u2-and-path-safety");
    let u2_path = root.join("bf16_raw.npy");
    let hdr_dict = "{'descr': '<u2', 'fortran_order': False, 'shape': (2,), }";
    let pad_len = (16 - ((10 + hdr_dict.len() + 1) % 16)) % 16;
    let hdr = format!("{hdr_dict}{}\n", " ".repeat(pad_len));
    let mut npy = Vec::new();
    npy.extend_from_slice(b"\x93NUMPY\x01\x00");
    npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    npy.extend_from_slice(hdr.as_bytes());
    npy.extend_from_slice(&f32_to_bf16(1.5).to_le_bytes());
    npy.extend_from_slice(&f32_to_bf16(-2.0).to_le_bytes());
    std::fs::write(&u2_path, &npy).unwrap();
    assert!(load_npy_to_f64(&u2_path).is_err(), "ambiguous <u2 must fail closed without explicit dtype");
    let bf_vals = load_npy_to_f64_with_dtype(&u2_path, Some(DType::Bf16)).unwrap();
    assert_eq!(bf_vals, vec![1.5, -2.0]);

    // 3. Path traversal rejection in `write_tensor_dump` and `load_named_tensor_f64`.
    assert!(write_tensor_dump(&root, "../escape", DType::F32, vec![1], &f32_bytes(&[1.0]), None, false).is_err());
    assert!(write_tensor_dump(&root, "a..b", DType::F32, vec![1], &f32_bytes(&[1.0]), None, false).is_err());
    assert!(load_named_tensor_f64(&root, "../escape", None).is_err());
    assert!(load_named_tensor_f64(&root, "sub/file", None).is_err());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn p1_custom_worker_op_frontier_and_cross_program_workspace_overlap() {
    // 1. Custom `w.op` buffer args are tracked in `frontier_inputs` and `call_writes_observable_buffer`.
    let raw_worker = r#"{
      "schema_version": "edge-1",
      "model": "custom-worker-op",
      "arenas": { "vram": { "tier": "vram_static" }, "mb": { "tier": "host_pinned" } },
      "buffers": {
        "in_a":   { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "out_b":  { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" },
        "mb.go":  { "arena": "mb", "dtype": "u64", "shape": [1], "kind": "workspace" },
        "mb.ok":  { "arena": "mb", "dtype": "u64", "shape": [1], "kind": "workspace" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" },
        "cpu_m": { "target": "cpu_cabi", "source": "c.so", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "kick": {
          "params": ["out buffer<u64>@mb"],
          "impl": { "launches": [{ "module": "m", "entry": "kick_k", "grid": [1,1,1], "block": [1,1,1] }] }
        },
        "custom_cpu": {
          "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "cpu_m", "entry": "cpu_fn" }] }
        }
      },
      "workers": {
        "cw": {
          "device": "cpu",
          "watch": { "buf": "mb.go", "mode": "monotonic_u64", "clear_on_ack": false },
          "reads": [],
          "writes": [],
          "op": "custom_cpu",
          "args": [{ "buf": "in_a" }, { "buf": "out_b" }],
          "signal": { "buf": "mb.ok", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": false,
          "active_workers": ["cw"],
          "calls": [{ "op": "kick", "triggers_worker": "cw", "args": [{ "buf": "mb.go" }] }]
        }
      }
    }"#;
    let wm = Manifest::from_json_str(raw_worker).unwrap();
    let fi = frontier_inputs(&wm, "decode", 0..1);
    assert!(fi.contains("in_a"), "custom w.op read arg `in_a` must appear in frontier_inputs: {fi:?}");
    let fo = frontier_outputs(&wm, "decode", 0..1);
    assert!(fo.contains("out_b"), "custom w.op write arg `out_b` must appear in frontier_outputs: {fo:?}");

    // 2. Cross-program workspace overlap: modifying/removing a workspace buffer `mid` shared
    //    between `decode` and `prefill` MUST NOT pass when only `decode` is replayed!
    let make_two_prog = |mid_shape: u64, decode_entry: &str| {
        let s = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "cross-prog-{decode_entry}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "buffers": {{
                "x":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "mid": {{ "arena": "vram", "dtype": "f32", "shape": [{mid_shape}], "kind": "workspace" }},
                "y":   {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "m": {{ "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }}
              }},
              "ops": {{
                "op_a": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{decode_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "op_b": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "b_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "pf_a": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "pf_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": false,
                  "calls": [
                    {{ "op": "op_a", "args": [{{ "buf": "x" }}, {{ "buf": "mid" }}] }},
                    {{ "op": "op_b", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
                  ]
                }},
                "prefill": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": false,
                  "calls": [
                    {{ "op": "pf_a", "args": [{{ "buf": "x" }}, {{ "buf": "mid" }}] }},
                    {{ "op": "op_b", "args": [{{ "buf": "mid" }}, {{ "buf": "y" }}] }}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&s).unwrap();
        verify(&m, None).unwrap();
        m
    };
    let ma = make_two_prog(4, "a_v1");
    let mb = make_two_prog(8, "a_v2");
    let mut ta = MockTarget::new(ma, 0.0);
    let mut tb = MockTarget::new(mb, 0.0);
    tb.buffers.insert("mid".into(), vec![0u8; 32]);
    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };
    let rep = run_span_replay(&mut ta, &mut tb, &cfg).unwrap();
    assert_eq!(
        rep.verdict,
        SpanReplayVerdict::Inconclusive,
        "cross-program shared workspace diff must be Inconclusive: {rep:?}"
    );
    assert!(rep.inconclusive_reasons.iter().any(|r| r.contains("mid")));
}

#[test]
fn redteam_3_4_dead_workspace_state_consumer_never_silently_passes() {
    // Exact counterexample [3.4]:
    //   Call 0 (changed op): mutates `inout state kv` + writes unchanged `Output out_h`.
    //   Call 1 (unchanged op): reads `in state kv` and writes ONLY dead `Workspace ws_tmp`
    //                          (dropped from `frontier_outputs`).
    //   `kv` MUST remain unverified / in `state_outputs` and NEVER produce a silent `Pass`!
    let make_counterexample = |op0_entry: &str| {
        let raw = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "dead-ws-state-{op0_entry}",
              "arenas": {{ "vram": {{ "tier": "vram_static" }}, "vmm": {{ "tier": "vram_vmm", "chunk_mib": 2 }} }},
              "states": {{
                "kv": {{ "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096, "dtype": "f32" }}
              }},
              "buffers": {{
                "x":      {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }},
                "out_h":  {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }},
                "ws_tmp": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" }}
              }},
              "modules": {{
                "m": {{ "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }}
              }},
              "ops": {{
                "op0": {{
                  "params": ["in buffer<f32>@vram", "inout state@vmm", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "{op0_entry}", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }},
                "dead_reader": {{
                  "params": ["in state@vmm", "out buffer<f32>@vram"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "dead_k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "decode": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "graph": false,
                  "calls": [
                    {{ "op": "op0", "args": [{{ "buf": "x" }}, {{ "state": "kv" }}, {{ "buf": "out_h" }}] }},
                    {{ "op": "dead_reader", "args": [{{ "state": "kv" }}, {{ "buf": "ws_tmp" }}] }}
                  ]
                }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&raw).unwrap();
        verify(&m, None).expect("counterexample manifest verifies");
        m
    };

    let ref_m = make_counterexample("op0_v1");
    let cand_m = make_counterexample("op0_v2");

    // 1. Static checks: `ws_tmp` is NOT in `frontier_outputs(0..2)`, `kv` MUST remain in `unverified_state_writes(0..2)`,
    //    and `diff_manifests` must NOT coalesce Call 1 (dead workspace writer) as a state-observing consumer.
    assert_eq!(frontier_outputs(&ref_m, "decode", 0..2), ["out_h".to_string()].into_iter().collect());
    assert!(
        unverified_state_writes(&ref_m, "decode", 0..2).contains("kv"),
        "dead workspace writer must NOT clear unverified state `kv`"
    );
    let diff = diff_manifests(&ref_m, &cand_m);
    let dec = diff.programs.iter().find(|p| p.program == "decode").unwrap();
    assert_eq!(dec.spans.len(), 1);
    assert_eq!(dec.spans[0].a_range(), 0..1, "dead workspace consumer must not swallow state write");

    // 2. Live span replay with corrupted `kv` and unchanged `out_h`:
    struct DeadWsTarget {
        manifest: Manifest,
        calib: BTreeMap<String, ConstValue>,
        buffers: BTreeMap<String, Vec<u8>>,
        kv_bytes: Vec<u8>,
        capture_state: bool,
        corrupt_kv: bool,
    }
    impl DeadWsTarget {
        fn new(manifest: Manifest, capture_state: bool, corrupt_kv: bool) -> Self {
            let mut buffers = BTreeMap::new();
            buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
            buffers.insert("out_h".into(), vec![0u8; 16]);
            buffers.insert("ws_tmp".into(), vec![0u8; 16]);
            Self { manifest, calib: BTreeMap::new(), buffers, kv_bytes: vec![0u8; 16], capture_state, corrupt_kv }
        }
    }
    impl BufferAccess for DeadWsTarget {
        fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
            dst.copy_from_slice(&self.buffers[buf_name][..dst.len()]);
            Ok(())
        }
        fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
            self.buffers.get_mut(buf_name).unwrap()[..src.len()].copy_from_slice(src);
            Ok(())
        }
        fn supports_state_capture(&self, state_name: &str) -> bool {
            self.capture_state && state_name == "kv"
        }
        fn copy_state_d2h(&self, state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
            if self.capture_state && state_name == "kv" {
                Ok(Some(self.kv_bytes.clone()))
            } else {
                Ok(None)
            }
        }
    }
    impl ReplayTarget for DeadWsTarget {
        fn manifest(&self) -> &Manifest {
            &self.manifest
        }
        fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
            &self.calib
        }
        fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
            Ok(self.buffers[name].len())
        }
        fn set_force_eager(&mut self, _force: bool) {}
        fn run_program(&mut self, _name: &str, _vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
            Ok(())
        }
        fn run_program_with_hook(
            &mut self,
            name: &str,
            _vars: &BTreeMap<String, u64>,
            hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
        ) -> Result<(), TestError> {
            let calls = self.manifest.programs[name].calls.clone();
            for (cidx, c) in calls.iter().enumerate() {
                if c.op == "op0" {
                    // `out_h` is identical on both ref and cand; only `kv` differs!
                    self.buffers.insert("out_h".into(), f32_bytes(&[10.0, 20.0, 30.0, 40.0]));
                    let kv_vals = if self.corrupt_kv { [-99.0, -99.0, -99.0, -99.0] } else { [1.0, 2.0, 3.0, 4.0] };
                    self.kv_bytes = f32_bytes(&kv_vals);
                } else if c.op == "dead_reader" {
                    self.buffers.insert("ws_tmp".into(), self.kv_bytes.clone());
                }
                hook(cidx, c, self)?;
            }
            Ok(())
        }
        fn reset_sequence_state(&mut self, _preserve_expert_cache: bool) -> Result<(), TestError> {
            self.buffers.insert("out_h".into(), vec![0u8; 16]);
            self.buffers.insert("ws_tmp".into(), vec![0u8; 16]);
            self.kv_bytes.fill(0);
            Ok(())
        }
        fn state_info(&self, _state_name: &str) -> Option<(u64, u64)> {
            None
        }
        fn set_state_active_bytes(&mut self, state_name: &str, _target_bytes: u64) -> Result<u64, TestError> {
            Err(TestError::Invalid(state_name.into()))
        }
        fn graph_stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    let cfg = SpanReplayConfig { program: "decode".into(), vars: BTreeMap::new(), ..SpanReplayConfig::default() };

    // Without state capture -> MUST return Inconclusive (never silent Pass)!
    let mut ta_nocap = DeadWsTarget::new(ref_m.clone(), false, false);
    let mut tb_nocap = DeadWsTarget::new(cand_m.clone(), false, true);
    let rep_inc = run_span_replay(&mut ta_nocap, &mut tb_nocap, &cfg).unwrap();
    assert_eq!(rep_inc.verdict, SpanReplayVerdict::Inconclusive, "must fail closed as Inconclusive: {rep_inc:?}");
    assert!(rep_inc.spans[0].reason.contains("kv"), "reason={}", rep_inc.spans[0].reason);

    // With state capture -> `kv` is captured in `state_outputs` and corruption MUST Fail!
    let mut ta_cap = DeadWsTarget::new(ref_m.clone(), true, false);
    let mut tb_cap_bad = DeadWsTarget::new(cand_m.clone(), true, true);
    let rep_fail = run_span_replay(&mut ta_cap, &mut tb_cap_bad, &cfg).unwrap();
    assert_eq!(rep_fail.verdict, SpanReplayVerdict::Fail, "corrupted kv must fail via state_outputs: {rep_fail:?}");
    assert!(rep_fail.spans[0].outputs.iter().any(|o| o.buffer == "state:kv" && !o.pass));

    // Even when `dead_reader` IS forced inside the span (e.g., both Call 0 and Call 1 are modified),
    // `kv` MUST STILL remain in `state_outputs` and catch corruption (not cleared by dead `ws_tmp`)!
    let mut cand_both = cand_m;
    if let kaze_edge_manifest::Launch::Module(ref mut ml) =
        cand_both.ops.get_mut("dead_reader").unwrap().implementation.launches[0]
    {
        ml.entry = "dead_k_v2".into();
    }
    let diff_both = diff_manifests(&ref_m, &cand_both);
    let dec_both = diff_both.programs.iter().find(|p| p.program == "decode").unwrap();
    assert_eq!(dec_both.spans[0].a_range(), 0..2);
    let mut ta_both = DeadWsTarget::new(ref_m, true, false);
    let mut tb_both = DeadWsTarget::new(cand_both, true, true);
    let rep_both_fail = run_span_replay(&mut ta_both, &mut tb_both, &cfg).unwrap();
    assert_eq!(
        rep_both_fail.verdict,
        SpanReplayVerdict::Fail,
        "in-span dead_reader must not mask kv: {rep_both_fail:?}"
    );
    assert!(rep_both_fail.spans[0].outputs.iter().any(|o| o.buffer == "state:kv" && !o.pass));

    // 3. Positive intra-span reachability & overwrite-kill check:
    //    `kv` -> `ws1` -> `out_y` DOES verify `kv`; inserting a pure overwrite of `ws1` kills reachability!
    let chain_json = r#"{
      "schema_version": "edge-1",
      "model": "ws-chain-reachability",
      "arenas": { "vram": { "tier": "vram_static" }, "vmm": { "tier": "vram_vmm", "chunk_mib": 2 } },
      "states": { "kv": { "arena": "vmm", "kind": "byte_pool", "min_bytes": 4096, "dtype": "f32" } },
      "buffers": {
        "x":     { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" },
        "ws1":   { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "workspace" },
        "out_y": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": {
        "m": { "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
      },
      "ops": {
        "w_kv":    { "params": ["in buffer<f32>@vram", "out state@vmm"], "impl": { "launches": [{ "module": "m", "entry": "w", "grid": [1,1,1], "block": [32,1,1] }] } },
        "r_kv":    { "params": ["in state@vmm", "out buffer<f32>@vram"], "impl": { "launches": [{ "module": "m", "entry": "r", "grid": [1,1,1], "block": [32,1,1] }] } },
        "copy_b":  { "params": ["in buffer<f32>@vram", "out buffer<f32>@vram"], "impl": { "launches": [{ "module": "m", "entry": "c", "grid": [1,1,1], "block": [32,1,1] }] } }
      },
      "programs": {
        "decode": {
          "step": { "max_seqs": 1, "tokens_per_seq": 1 },
          "graph": false,
          "calls": [
            { "op": "w_kv",   "args": [{ "buf": "x" },   { "state": "kv" }] },
            { "op": "r_kv",   "args": [{ "state": "kv" }, { "buf": "ws1" }] },
            { "op": "copy_b", "args": [{ "buf": "ws1" }, { "buf": "out_y" }] }
          ]
        }
      }
    }"#;
    let chain_m = Manifest::from_json_str(chain_json).unwrap();
    verify(&chain_m, None).unwrap();
    assert!(
        unverified_state_writes(&chain_m, "decode", 0..3).is_empty(),
        "live intra-span chain kv -> ws1 -> out_y must observe kv"
    );

    // Pure overwrite of `ws1` between `r_kv` and `copy_b(ws1 -> out_y)` kills `r_kv`'s write to `ws1`!
    let mut killed_m = chain_m;
    killed_m.programs.get_mut("decode").unwrap().calls.insert(
        2,
        Call {
            label: None,
            op: "copy_b".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![
                kaze_edge_manifest::CallArg::Buf { buf: "x".into(), offset: 0 },
                kaze_edge_manifest::CallArg::Buf { buf: "ws1".into(), offset: 0 },
            ],
        },
    );
    assert!(
        unverified_state_writes(&killed_m, "decode", 0..4).contains("kv"),
        "overwritten workspace must NOT count as reaching frontier_outputs"
    );
}

#[test]
fn redteam_4_4_logits_kl_threshold_gates_mean_kl_and_optional_max_kl_threshold() {
    // 4 steps: 3 exact matches (KL = 0) + 1 mildly shifted step so `mean_kl = max_kl / 4`!
    let mut ref_steps = BTreeMap::new();
    let mut cand_steps = BTreeMap::new();
    for s in 0..4 {
        let name = format!("step_{s}_logits");
        ref_steps.insert(name.clone(), vec![5.0, 2.0, 0.0, -1.0]);
        if s < 3 {
            cand_steps.insert(name, vec![5.0, 2.0, 0.0, -1.0]);
        } else {
            // Noticeable symmetric KL without flipping top-1 or dropping cosine below 0.99.
            cand_steps.insert(name, vec![4.2, 2.6, 0.0, -1.0]);
        }
    }
    let rec = LogitsRecording::from_f64_steps("kl-gate-test", None, vec![1], vec![0], 4, &ref_steps).unwrap();

    // Measure actual `mean_kl` and `max_kl` first under generous thresholds.
    let probe =
        check_logits_recording_with_thresholds(&rec, &cand_steps, LogitsGateThresholds::new(0.9, 10.0)).unwrap();
    assert!(probe.pass);
    let mean_kl = probe.logits.mean_kl;
    let max_kl = probe.logits.max_kl;
    assert!(mean_kl > 0.0 && max_kl > mean_kl * 3.5, "expected max_kl ({max_kl}) ~= 4 * mean_kl ({mean_kl})");
    let mid_lim = (mean_kl + max_kl) * 0.5;
    assert!(mean_kl < mid_lim && mid_lim < max_kl);

    // 1. `kl_threshold = mid_lim` with `max_kl_threshold = None` MUST PASS because `mean_kl < mid_lim`!
    let r_mean_ok = check_logits_recording_with_thresholds(
        &rec,
        &cand_steps,
        LogitsGateThresholds {
            cos_threshold: 0.9,
            kl_threshold: mid_lim,
            max_kl_threshold: None,
            median_kl_threshold: None,
            max_regret_1: None,
        },
    )
    .unwrap();
    assert!(r_mean_ok.pass, "kl_threshold gates mean_kl ({mean_kl} <= {mid_lim}), got: {r_mean_ok:?}");
    assert!(r_mean_ok.max_kl_threshold.is_none());

    // 2. Setting `max_kl_threshold = Some(mid_lim)` MUST FAIL on `max_kl > max_kl_threshold`!
    let r_max_fail = check_logits_recording_with_thresholds(
        &rec,
        &cand_steps,
        LogitsGateThresholds {
            cos_threshold: 0.9,
            kl_threshold: mid_lim,
            max_kl_threshold: Some(mid_lim),
            median_kl_threshold: None,
            max_regret_1: None,
        },
    )
    .unwrap();
    assert!(!r_max_fail.pass, "max_kl_threshold ({mid_lim}) must reject max_kl ({max_kl})");
    assert!(r_max_fail.reason.contains("max_kl="), "reason={}", r_max_fail.reason);
    assert!(r_max_fail.reason.contains("max_kl_threshold="), "reason={}", r_max_fail.reason);
    assert_eq!(r_max_fail.max_kl_threshold, Some(mid_lim));

    // 3. Setting `kl_threshold` below `mean_kl` MUST FAIL on `mean_kl > kl_threshold`!
    let low_lim = mean_kl * 0.5;
    let r_mean_fail =
        check_logits_recording_with_thresholds(&rec, &cand_steps, LogitsGateThresholds::new(0.9, low_lim)).unwrap();
    assert!(!r_mean_fail.pass, "kl_threshold ({low_lim}) must reject mean_kl ({mean_kl})");
    assert!(r_mean_fail.reason.contains("mean_kl="), "reason={}", r_mean_fail.reason);

    // 4. Non-finite or negative `max_kl_threshold` fails closed!
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-6] {
        let r_bad = check_logits_recording_with_thresholds(
            &rec,
            &cand_steps,
            LogitsGateThresholds {
                cos_threshold: 0.9,
                kl_threshold: 10.0,
                max_kl_threshold: Some(bad),
                median_kl_threshold: None,
                max_regret_1: None,
            },
        )
        .unwrap();
        assert!(!r_bad.pass, "max_kl_threshold={bad} must fail closed");
        assert!(r_bad.reason.contains("non-finite or negative threshold"), "reason={}", r_bad.reason);
    }
}
