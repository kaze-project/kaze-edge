//! Regression and verification harness for `kern-edge`:
//! - Element-wise tensor comparison (cosine similarity, max/mean abs diff, relative L2 error).
//! - Logits distribution comparison (forward/reverse/symmetric KL divergence, top-k overlap,
//!   logit margins, top-1 regret, median & percentile summaries).
//! - Boundary tensor dump, `.npy`/`.bin` oracle directory comparator, and SHA-256 pinned
//!   `LogitsRecording` (`record` / `check`) format.
//! - Pure-CPU static Span Diff between `edge-1` manifests (`src/diff.rs`) and span-by-span
//!   replay harness on reference boundary pre-images with self-noise floor (`src/span_replay.rs`).
//! - Built-in reference-free mathematical invariants suite (`src/invariants.rs`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

pub mod compare;
pub mod diff;
pub mod dump;
pub mod invariants;
pub mod span_replay;

pub use compare::{
    bf16_to_f32, compare_f64_slices, compare_logits_bytes, compare_logits_f64, compare_tensors_bytes, compute_median,
    compute_percentile, decode_to_f64, f16_to_f32, f32_to_bf16, fp8_e4m3_to_f32, fp8_e5m2_to_f32, LogitsMetrics,
    TensorMetrics,
};
pub use diff::{
    align_calls, align_program_calls, call_access, diff_manifests, frontier_inputs, op_changes, worker_changes,
    AccessSet, NamedDiff, ProgramSpanDiff, Span, SpanDiff,
};
pub use dump::{
    check_logits_recording, compare_dump_dirs, evaluate_e2e_logits_gate, evaluate_e2e_logits_gate_in_memory,
    evaluate_e2e_logits_recordings, load_named_tensor_f64, load_npy_to_f64, read_dump_index, read_logits_recording,
    write_dump_index, write_logits_recording, write_tensor_dump, DirCompareReport, DumpIndex, E2eLogitsGateReport,
    LogitsRecording, LogitsRecordingMeta, LogitsRecordingStepMeta, TensorDumpEntry, LOGITS_RECORDING_META_FILE,
    LOGITS_RECORDING_VERSION,
};
pub use invariants::{
    check_eager_vs_graph_invariance, check_forced_lru_eviction_invariance, check_prefill_chunk_invariance,
    check_ram_budget_overflow_invariance, check_spill_cost_admissibility_invariant, check_vmm_resize_invariance,
    InvariantResult, InvariantStatus, InvariantsReport,
};
pub use span_replay::{
    aggregate_verdicts, capture_span_reference, evaluate_span_output, replay_span_candidate, run_span_replay,
    CapturedSpanReference, SpanOutputComparison, SpanReplayConfig, SpanReplayItem, SpanReplayReport, SpanReplayVerdict,
};

use kern_edge_manifest::{Call, ConstValue, Manifest};
use thiserror::Error;

/// Errors emitted by test and verification harnesses.
#[derive(Debug, Error)]
pub enum TestError {
    #[error("execution error: {0}")]
    Exec(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("invalid test input: {0}")]
    Invalid(String),
}

/// Read/write buffer I/O handle exposed inside [`ReplayTarget::run_program_with_hook`]
/// callbacks for capturing post-images and injecting boundary pre-images.
pub trait BufferAccess {
    /// Copies bytes from buffer `buf_name` into `dst`.
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError>;
    /// Copies `src` bytes into buffer `buf_name`.
    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError>;
}

/// Pure-CPU execution abstraction consumed by [`span_replay`] and [`invariants`],
/// keeping `kern-edge-test` completely free of GPU driver and runtime dependencies.
///
/// Inherits [`BufferAccess`] (`copy_d2h` / `copy_h2d`) so both targets and hook handles
/// share one unambiguous buffer I/O contract.
pub trait ReplayTarget: BufferAccess {
    /// Returns the verified manifest executed by this target.
    fn manifest(&self) -> &Manifest;

    /// Returns the runtime-resolved `calib` symbol table for dynamic shape evaluation.
    fn resolved_calib(&self) -> &BTreeMap<String, ConstValue>;

    /// Returns the allocated byte capacity of buffer `name`.
    fn buffer_size(&self, name: &str) -> Result<usize, TestError>;

    /// Returns whether eager execution is currently forced (used to restore prior state).
    fn force_eager(&self) -> bool {
        false
    }

    /// Forces or unforces eager execution (bypassing CUDA Graph capture/replay when `true`).
    fn set_force_eager(&mut self, force: bool);

    /// Executes program `name` with runtime `vars`.
    fn run_program(&mut self, name: &str, vars: &BTreeMap<String, u64>) -> Result<(), TestError>;

    /// Executes program `name` eagerly, invoking `hook(call_idx, call, buffers)` after each call.
    fn run_program_with_hook(
        &mut self,
        name: &str,
        vars: &BTreeMap<String, u64>,
        hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
    ) -> Result<(), TestError>;

    /// Resets per-sequence state buffers and runs `init: true` programs.
    fn reset_sequence_state(&mut self, preserve_expert_cache: bool) -> Result<(), TestError>;

    /// Returns `(base_dev_ptr, active_bytes)` for `state_name`, if allocated.
    fn state_info(&self, state_name: &str) -> Option<(u64, u64)>;

    /// Resizes `state_name`'s active physical capacity to `target_bytes`, returning the actual active bytes.
    fn set_state_active_bytes(&mut self, state_name: &str, target_bytes: u64) -> Result<u64, TestError>;

    /// Returns cumulative `(graph_captures, graph_launches, host_func_calls)` counters.
    fn graph_stats(&self) -> (u64, u64, u64);
}

/// Static span comparison summary between a reference and candidate manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanDiffSummary {
    pub ref_model: String,
    pub cand_model: String,
    pub programs_compared: usize,
    pub total_spans: usize,
    pub frontier_mismatch: bool,
}

/// Computes a structural summary between two manifests using full Span Diff.
pub fn summarize_pair(reference: &Manifest, candidate: &Manifest) -> SpanDiffSummary {
    let d = diff_manifests(reference, candidate);
    let total_spans = d.programs.iter().map(|p| p.spans.len()).sum();
    SpanDiffSummary {
        ref_model: d.ref_model,
        cand_model: d.cand_model,
        programs_compared: d.programs.len(),
        total_spans,
        frontier_mismatch: d.frontier_mismatch,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use kern_edge_manifest::{verify, DType, Manifest, StepSpec, TokensPerSeq};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kern-edge-test-{tag}-{}-{id}", std::process::id()));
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
    fn e2e_logits_gate_reads_npy_and_bin_and_tracks_flips_and_regret() {
        let root = temp_dir("e2e-gate");
        let rdir = root.join("ref");
        let cdir = root.join("cand");
        std::fs::create_dir_all(&rdir).unwrap();
        std::fs::create_dir_all(&cdir).unwrap();

        // Step 0: margin_ref = 0.03 (< 0.05), candidate flips -> regret = 0.03 (not a confident flip)
        std::fs::write(rdir.join("step_0_logits.npy"), make_npy_f32(&[2.03, 2.00, 0.0, -1.0])).unwrap();
        std::fs::write(cdir.join("step_0_logits.bin"), f32_bytes(&[1.99, 2.02, 0.0, -1.0])).unwrap();

        // Step 1: margin_ref = 0.07 (>= 0.05, < 0.10), candidate flips -> regret = 0.07
        std::fs::write(rdir.join("step_1_logits.npy"), make_npy_f32(&[2.07, 2.00, 0.0, -1.0])).unwrap();
        std::fs::write(cdir.join("step_1_logits.bin"), f32_bytes(&[1.98, 2.04, 0.0, -1.0])).unwrap();

        // Step 2: margin_ref = 0.15 (>= 0.10, < 0.20), candidate flips -> regret = 0.15
        std::fs::write(rdir.join("step_2_logits.npy"), make_npy_f32(&[2.15, 2.00, 0.0, -1.0])).unwrap();
        std::fs::write(cdir.join("step_2_logits.bin"), f32_bytes(&[1.95, 2.10, 0.0, -1.0])).unwrap();

        // Step 3: margin_ref = 0.30 (>= 0.20), candidate flips -> regret = 0.30
        std::fs::write(rdir.join("step_3_logits.npy"), make_npy_f32(&[2.30, 2.00, 0.0, -1.0])).unwrap();
        std::fs::write(cdir.join("step_3_logits.bin"), f32_bytes(&[1.95, 2.15, 0.0, -1.0])).unwrap();

        // Step 4: margin_ref = 2.00 (>= 0.20), candidate matches -> regret = 0.0
        std::fs::write(rdir.join("step_4_logits.npy"), make_npy_f32(&[4.00, 2.00, 0.0, -1.0])).unwrap();
        std::fs::write(cdir.join("step_4_logits.bin"), f32_bytes(&[3.99, 2.01, 0.0, -1.0])).unwrap();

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

        // Corrupt step 4 so the gate fails closed.
        std::fs::write(cdir.join("step_4_logits.bin"), f32_bytes(&[-5.0, 8.0, 0.0, -1.0])).unwrap();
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

        // Directory gate also accepts recording.json directly as ref_dir.
        for (name, vals) in &cand {
            let f32s: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
            std::fs::write(cand_dir.join(format!("{name}.bin")), f32_bytes(&f32s)).unwrap();
        }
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
            "src_w": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "source" },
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
        if let kern_edge_manifest::Launch::Module(ref mut ml) =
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
        let cmp_bad =
            evaluate_span_output("out".into(), DType::F32, DType::F32, &ref_b, &bad_b, None, 1e-2, 0.999, 4.0);
        assert!(!cmp_bad.pass);

        // NaN in candidate must fail closed.
        let nan_b = f32_bytes(&[f32::NAN, 2.0, 3.0, 4.0]);
        let cmp_nan =
            evaluate_span_output("out".into(), DType::F32, DType::F32, &ref_b, &nan_b, None, 1e-2, 0.999, 4.0);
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
            name: "skipped_check".into(),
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
                name: "eager_vs_graph".into(),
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
            kern_edge_manifest::CallArg::State { state: "st_b".into(), offset: 0 };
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
        let eb =
            write_tensor_dump(&dir_b, "step_0_logits", DType::F32, vec![2], &f32_bytes(&[1.0, 2.0]), Some(0), true)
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
            let dst =
                self.buffers.get_mut(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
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
        let eg_ok =
            check_eager_vs_graph_invariance(&mut target, "decode", &vars, "y", DType::F32, 0.999, 0.05, &mut |t| {
                t.copy_h2d("x", &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            })
            .unwrap();
        assert_eq!(eg_ok.status, InvariantStatus::Pass, "{eg_ok:?}");
        assert_eq!(target.graph_stats(), (1, 2, 0));

        // 2. Eager vs Graph: catches dirty monotonic doorbell on 2nd CUDA Graph launch!
        let mut buggy = MockTarget::new(ref_m.clone(), 0.0);
        buggy.corrupt_second_graph_launch = true;
        let eg_bad =
            check_eager_vs_graph_invariance(&mut buggy, "decode", &vars, "y", DType::F32, 0.999, 0.05, &mut |t| {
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
            buffers.insert("y".into(), vec![0u8; y_len * (y_dtype.bytes() as usize)]);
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
            let dst =
                self.buffers.get_mut(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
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
            self.buffers.insert("y".into(), vec![0u8; self.y_len * (self.y_dtype.bytes() as usize)]);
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
            "host_w":   { "arena": "host_w", "dtype": "f32", "shape": [4], "kind": "weight" },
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
              "params": ["in buffer<f32>@vram", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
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
                  "args": [{ "buf": "x" }, { "buf": "dma_plan" }, { "buf": "mb.go" }]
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

        // Candidate modifies `plan_and_kick` -> expanded span covers `0..2` (`plan_and_kick..=wait_ok`)
        // and `frontier_match` must hold cleanly.
        let mut cand_m = ref_m.clone();
        cand_m.model = "worker-state-cand".into();
        if let kern_edge_manifest::Launch::Module(ref mut ml) =
            cand_m.ops.get_mut("plan_and_kick").unwrap().implementation.launches[0]
        {
            ml.entry = "kick_k_v2".into();
        }
        verify(&cand_m, None).expect("cand dma state worker manifest verifies");

        let diff = diff_manifests(&ref_m, &cand_m);
        assert!(!diff.frontier_mismatch);
        assert_eq!(diff.programs[0].spans.len(), 1);
        assert_eq!(diff.programs[0].spans[0].a_range(), 0..2);
        assert!(diff.programs[0].spans[0].frontier_match);

        // Verify `plan_span_reference` + `run_span_replay` succeed (never fail with
        // "written output buffer `expert_cache` missing from reference manifest").
        struct WorkerMockTarget {
            manifest: Manifest,
            calib: BTreeMap<String, ConstValue>,
            buffers: BTreeMap<String, Vec<u8>>,
        }
        impl WorkerMockTarget {
            fn new(manifest: Manifest) -> Self {
                let mut buffers = BTreeMap::new();
                buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
                buffers.insert("host_w".into(), f32_bytes(&[1.0, 1.0, 1.0, 1.0]));
                buffers.insert("dma_plan".into(), vec![0u8; 32]);
                buffers.insert("y".into(), vec![0u8; 16]);
                buffers.insert("mb.go".into(), vec![0u8; 8]);
                buffers.insert("mb.ok".into(), vec![0u8; 8]);
                Self { manifest, calib: BTreeMap::new(), buffers }
            }
            fn eval(&mut self, call: &Call) {
                if call.op == "plan_and_kick" {
                    self.buffers
                        .insert("dma_plan".into(), [1u64, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect());
                    self.buffers.insert("mb.go".into(), 1u64.to_le_bytes().to_vec());
                    // Simulate resident DMA worker completing and signaling `mb.ok`.
                    self.buffers.insert("mb.ok".into(), 1u64.to_le_bytes().to_vec());
                }
            }
        }
        impl BufferAccess for WorkerMockTarget {
            fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
                let src =
                    self.buffers.get(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
                dst.copy_from_slice(&src[..dst.len()]);
                Ok(())
            }
            fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
                let dst = self
                    .buffers
                    .get_mut(buf_name)
                    .ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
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
        let mut ref_t = WorkerMockTarget::new(ref_m.clone());
        let mut cand_t = WorkerMockTarget::new(cand_m);
        let rep = run_span_replay(&mut ref_t, &mut cand_t, &cfg).unwrap();
        assert_eq!(rep.verdict, SpanReplayVerdict::Pass, "worker state span must replay cleanly: {rep:?}");
        assert_eq!(rep.spans[0].input_buffers, vec!["x".to_string()]);
        assert!(!rep.spans[0].outputs.iter().any(|o| o.buffer == "expert_cache"));

        // (b) Also verify `w.reads` referencing a `State` routes into `state_reads` (not buffer `reads`
        //     or `frontier_inputs`) and `clear_on_ack` toggles `w.watch.buf` in `acc.writes`.
        let mut state_read_m = ref_m;
        let ec = state_read_m.states["expert_cache"].clone();
        state_read_m.states.insert("src_pool".into(), ec);
        let w = state_read_m.workers.get_mut("dma_w").unwrap();
        w.reads = vec!["src_pool".into(), "dma_plan".into()];
        w.args[0] = kern_edge_manifest::WorkerArg::Call(kern_edge_manifest::CallArg::State {
            state: "src_pool".into(),
            offset: 0,
        });
        // Add a standalone call triggering `dma_w` without writing `mb.go` to isolate watch/clear_on_ack tracking.
        let noop_op = kern_edge_manifest::OpSpec {
            params: vec![],
            scratch: BTreeMap::new(),
            implementation: kern_edge_manifest::OpImpl {
                launches: vec![kern_edge_manifest::Launch::Module(kern_edge_manifest::ModuleLaunch {
                    module: "m_gpu".into(),
                    entry: "noop_k".into(),
                    grid: Some([
                        kern_edge_manifest::Expr::Int(1),
                        kern_edge_manifest::Expr::Int(1),
                        kern_edge_manifest::Expr::Int(1),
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

        let ref_rec =
            LogitsRecording::from_f64_steps("ref-model", None, vec![1, 2], vec![0, 1], 4, &ref_steps).unwrap();
        let cand_rec =
            LogitsRecording::from_f64_steps("cand-model", None, vec![1, 2], vec![0, 1], 4, &cand_steps).unwrap();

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
                let src =
                    self.buffers.get(buf_name).ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
                dst.copy_from_slice(&src[..dst.len()]);
                Ok(())
            }
            fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
                let dst = self
                    .buffers
                    .get_mut(buf_name)
                    .ok_or_else(|| TestError::Invalid(format!("missing `{buf_name}`")))?;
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
}
