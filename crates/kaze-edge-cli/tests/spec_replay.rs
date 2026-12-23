//! End-to-end replay from a real Parquet file. The verifier always emits one
//! token naturally and rejects malformed KV or recurrent history with count 0.
#![forbid(unsafe_code)]

use kaze_edge_manifest::sha256_hex;
use kaze_edge_mem::CudaContext;
use kaze_edge_trace::{write_steps_parquet, StepRecord, TraceFileMetadata};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(dir: &Path, args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_kaze-edge")).args(args).arg("--json").current_dir(dir).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{args:?}: {text} {}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_str(&text).unwrap()
}

const CUDA: &str = r#"
extern "C" __global__ void step(const int *tokens, const int *pos, const int *lens,
        const int *slots, const int *pages, int *state, int *kv, int *out, int *counts,
        float *logits, unsigned rows, unsigned seqs, unsigned ctx, unsigned verify) {
    if (threadIdx.x || blockIdx.x) return;
    unsigned width = rows / seqs;
    for (int b=0; b<seqs; ++b) {
        int slot = slots[b];
        int p = pos[b*width];
        bool ok = (slot > 0 && slot <= 2 && p >= 0 && p + width <= ctx);
        if (!ok) { counts[b] = 0; continue; }
        if (verify) {
            ok &= (lens[b] == p+1 && state[slot*64] == p);
            for (int j=0; j<p; ++j) {
                int page = pages[b*16 + j/4];
                ok &= page >= 0 && page < 32 && kv[(page*4+j%4)*4] == slot;
            }
        }
        int n = verify ? 1 : width;
        for (int j=0; j<n; ++j) {
            int page = pages[b*16+(p+j)/4];
            if (page >= 0 && page < 32) kv[(page*4+(p+j)%4)*4] = slot;
            else ok = false;
        }
        state[slot*64] = p+n;
        counts[b] = ok ? 1 : 0;
        for (int j=0; j<4; ++j) out[b*4+j] = tokens[b*width];
        for (int j=0; j<width*32; ++j) logits[b*width*32+j] = float(j%32);
    }
}
"#;

fn fixture(dir: &Path, gpu: &str) {
    std::fs::write(dir.join("step.cu"), CUDA).unwrap();
    let arch = CudaContext::new(gpu.parse().unwrap()).unwrap().arch_sm();
    let nvcc = std::env::var_os("CUDA_HOME")
        .map(PathBuf::from)
        .map(|p| p.join("bin/nvcc"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| "nvcc".into());
    assert!(Command::new(nvcc)
        .current_dir(dir)
        .args(["-arch", &arch, "-cubin", "step.cu", "-o", "step.cubin"])
        .status()
        .unwrap()
        .success());
    let sha = sha256_hex(&std::fs::read(dir.join("step.cubin")).unwrap());
    let mut buffers = json!({});
    for (name, fill, shape) in [
        ("tok", "input_tokens", json!(["t"])),
        ("pos", "position", json!(["t"])),
        ("lens", "seq_len", json!(["b"])),
        ("slot", "slot", json!(["b"])),
        ("pages", "page_table", json!(["b", 16])),
        ("out", "output_tokens", json!(["b", 4])),
        ("cnt", "accepted_count", json!(["b"])),
        ("logits", "logits", json!(["t", 32])),
    ] {
        let output = matches!(name, "out" | "cnt" | "logits");
        buffers[name] = json!({"arena":"v","fill":fill,"shape":shape,
            "kind":if output {"output"}else{"input"}, "dtype":if name=="logits"{"f32"}else{"i32"}});
    }
    let program = |width: Value, verify: u32| {
        json!({
            "graph":false, "step":{"max_seqs":2,"tokens_per_seq":width},
            "calls":[{"op":"step","args":[{"buf":"tok"},{"buf":"pos"},{"buf":"lens"},{"buf":"slot"},{"buf":"pages"},
                {"state":"rec"},{"state":"kv"},{"buf":"out"},{"buf":"cnt"},{"buf":"logits"},
                {"var":"t"},{"var":"b"},{"var":"c"},{"u32":verify}]}]
        })
    };
    let manifest = json!({
        "schema_version":"edge-1","model":"replay-fixture",
        "vars":{"t":{"role":"total_tokens","max":16,"graph_mode":"dynamic"},
            "b":{"role":"num_seqs","max":2,"graph_mode":"dynamic"},
            "c":{"role":"max_context","max":64,"graph_mode":"dynamic"}},
        "arenas":{"v":{"tier":"vram_static"}},
        "states":{"rec":{"kind":"per_seq","arena":"v","bytes_per_seq":256,"initial_seqs":2,"max_seqs":2},
            "kv":{"kind":"paged_tokens","arena":"v","bytes_per_token":16,"page_tokens":4,"initial_pages":32,"max_pages":32}},
        "buffers":buffers, "modules":{"m":{"target":"cubin","source":"step.cubin","sha256":sha}},
        "ops":{"step":{"params":["in buffer<i32>","in buffer<i32>","in buffer<i32>","in buffer<i32>","in buffer<i32>",
            "inout state@v","inout state@v","out buffer<i32>","out buffer<i32>","out buffer<f32>","u32","u32","u32","u32"],
            "impl":{"launches":[{"module":"m","entry":"step","grid":[1,1,1],"block":[32,1,1]}]}}},
        "programs":{"prefill":program(json!("var"),0),"decode":program(json!(1),0),"verify":program(json!(4),1)}
    });
    let bytes = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(dir.join("m.json"), &bytes).unwrap();
    // The second side keeps the position counter as test instrumentation only.
    // With no recurrent state, the benchmark has to repair just the KV suffix.
    let mut kv_only = manifest;
    kv_only["states"].as_object_mut().unwrap().remove("rec");
    kv_only["buffers"]["counters"] = json!({"arena":"v","shape":[192],"kind":"workspace","dtype":"i32"});
    kv_only["ops"]["step"]["params"][5] = json!("inout buffer<i32>");
    for program in kv_only["programs"].as_object_mut().unwrap().values_mut() {
        program["calls"][0]["args"][5] = json!({"buf":"counters"});
    }
    std::fs::write(dir.join("kv.json"), serde_json::to_vec(&kv_only).unwrap()).unwrap();
    std::fs::write(dir.join("ids.json"), serde_json::to_vec(&vec![2; 64]).unwrap()).unwrap();
    let meta = TraceFileMetadata {
        model: "replay-fixture".into(),
        manifest_sha256: sha256_hex(&bytes),
        version: "test".into(),
        clock_offset_ns: 0,
        extra: Default::default(),
    };
    let record = StepRecord {
        seq: 1,
        program: "verify".into(),
        shape: "rows=4,seqs=2".into(),
        vars: String::new(),
        kv: 32,
        graph: false,
        start_ns: 0,
        end_ns: 1,
        accept_len: 2,
        accepted_total: 5,
        accept_lengths: "4,1".into(),
        vmm_kv_mib: 0.0,
        vmm_expert_mib: 0.0,
        expert_cache_hit_permille: 0,
        pcie_h2d_bytes: 0,
        nvme_read_bytes: 0,
    };
    write_steps_parquet(&dir.join("run.steps.parquet"), &[record], &meta).unwrap();
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn trace_replay_distinguishes_measured_forced_and_raw_throughput() {
    let gpu = std::env::var("KAZE_EDGE_TEST_GPU").unwrap_or_else(|_| "0".into());
    let dir = std::env::temp_dir().join(format!("kaze-edge-replay-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let _scratch = Scratch(dir.clone());
    fixture(&dir, &gpu);
    let manifest = ["--manifest", "m.json", "--gpu", &gpu];
    let compile = |extra: &[&str]| {
        run(&dir, &[&["workload"][..], &manifest, &["--trace", ".", "--out", "w.toml"], extra].concat());
    };
    let bench = |extra: &[&str]| {
        run(
            &dir,
            &[
                &["bench"][..],
                &manifest,
                &["--kernels", ".", "--workload", "w.toml", "--iters", "6", "--warmup", "1", "--fail-on-dropped"],
                extra,
            ]
            .concat(),
        )
    };
    compile(&[]);
    let forced = bench(&[]);
    let s = &forced["scenarios"][0];
    assert_eq!(s["acceptance"], "forced");
    assert_eq!(s["mean_forced_tokens"], 2.5);
    assert_eq!(s["acceptance_seed"], 0);
    assert_eq!(s["accept_length_probs"], json!([0.5, 0.0, 0.0, 0.5]));
    assert!(s["simulated_tok_s"].as_f64().unwrap() > 0.0 && s.get("effective_tok_s").is_none());
    let compare = bench(&["--compare", "kv.json", "--compare-kernels", ".", "--abba-rounds", "1"]);
    let s = &compare["scenarios"][0];
    assert_eq!(s["ref_mean_forced_tokens"], 2.5);
    assert_eq!(s["cand_mean_forced_tokens"], 2.5);
    assert!(s.get("ref_effective_tok_s").is_none());
    assert_eq!(s["accept_length_probs"], json!([0.5, 0.0, 0.0, 0.5]));
    compile(&["--mean-accept-length", "2", "--acceptance-seed", "17"]);
    let fixed = bench(&[]);
    let s = &fixed["scenarios"][0];
    assert_eq!(s["mean_accept_length"], 2.0);
    assert_eq!(s["mean_forced_tokens"], 2.0);
    assert_eq!(s["acceptance_seed"], 17);
    assert!(s.get("accept_length_probs").is_none());
    compile(&["--spec-tokens", "ids.json"]);
    let natural = bench(&[]);
    let s = &natural["scenarios"][0];
    assert_eq!(s["acceptance"], "natural");
    assert_eq!(s["mean_accepted_tokens"], 1.0);
    assert!(s.get("effective_tok_s").is_some() && s.get("simulated_tok_s").is_none());
    compile(&["--spec-acceptance", "raw_verify"]);
    let raw = bench(&[]);
    let s = &raw["scenarios"][0];
    assert_eq!(s["acceptance"], "raw_verify");
    assert!(
        s.get("verify_tok_s").is_some() && s.get("effective_tok_s").is_none() && s.get("simulated_tok_s").is_none()
    );
}
