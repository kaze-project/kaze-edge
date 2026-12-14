//! `kern-edge test`: structured verification subcommands:
//! - `test span`       — Static Span Diff & span-by-span replay (`0 PASS / 1 FAIL / 2 INCONCLUSIVE`)
//! - `test logits`     — `record` (SHA-256 `LogitsRecording`) & `check` (KL/cosine/tail-regret gate)
//! - `test invariants` — Built-in reference-free mathematical invariants (Eager==Graph, chunks, LRU, VMM, RAM overflow, SpillCost)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kern_edge_exec::{sha256_hex, Engine, ExecError, ExecMemory};
use kern_edge_manifest::{resolve_buffer_bytes, Arena, Call, ConstValue, EvalEnv, Manifest, Protocol, StateSpec};
use kern_edge_test::{
    capture_span_reference, check_eager_vs_graph_invariance, check_forced_lru_eviction_invariance,
    check_prefill_chunk_invariance, check_ram_budget_overflow_invariance, check_spill_cost_admissibility_invariant,
    check_vmm_resize_invariance, compare_dump_dirs, diff_manifests, evaluate_e2e_logits_gate,
    evaluate_e2e_logits_gate_in_memory, read_logits_recording, replay_span_candidate, write_logits_recording,
    BufferAccess, InvariantResult, InvariantStatus, InvariantsReport, LogitsRecording, ReplayTarget, SpanReplayConfig,
    TestError, LOGITS_RECORDING_META_FILE,
};

use crate::common::{
    build_engine, build_step_vars, encode_prompt_tokens, find_decode_program, find_logits_buffer, find_prefill_program,
    format_json_output, is_variable_token_program, load_tokenizer_and_chat, load_verified_manifest,
    manifest_vocab_size, max_total_tokens, populate_step_fills, program_tokens_per_seq, read_logits_last_row,
    run_standalone_spill_cost_check, CliPinMode, EngineLoadOpts,
};
use crate::sampler::{sample_logits, Rng, SamplingParams};

/// Pure-CPU [`BufferAccess`] adapter over `&mut dyn ExecMemory` for `run_program_with_hook`.
struct ExecMemBufferAccess<'a>(&'a mut dyn ExecMemory);

impl BufferAccess for ExecMemBufferAccess<'_> {
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
        self.0.copy_d2h(buf_name, dst).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
        self.0.copy_h2d(buf_name, src).map_err(|e| TestError::Exec(e.to_string()))
    }
}

/// Adapter implementing [`kern_edge_test::BufferAccess`] and [`kern_edge_test::ReplayTarget`]
/// for a live [`kern_edge_exec::Engine`].
pub struct EngineReplayTarget<'a>(pub &'a mut Engine);

impl BufferAccess for EngineReplayTarget<'_> {
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
        self.0.memory().copy_d2h(buf_name, dst).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
        self.0.memory_mut().copy_h2d(buf_name, src).map_err(|e| TestError::Exec(e.to_string()))
    }
}

impl ReplayTarget for EngineReplayTarget<'_> {
    fn manifest(&self) -> &Manifest {
        self.0.manifest()
    }

    fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
        &self.0.resolved_calib
    }

    fn buffer_size(&self, name: &str) -> Result<usize, TestError> {
        let addr =
            self.0.memory().buffer(name).ok_or_else(|| TestError::Invalid(format!("missing buffer `{name}`")))?;
        usize::try_from(addr.bytes)
            .map_err(|_| TestError::Invalid(format!("buffer `{name}` size {} exceeds usize", addr.bytes)))
    }

    fn force_eager(&self) -> bool {
        self.0.force_eager
    }

    fn set_force_eager(&mut self, force: bool) {
        self.0.set_force_eager(force);
    }

    fn run_program(&mut self, name: &str, vars: &BTreeMap<String, u64>) -> Result<(), TestError> {
        self.0.run_program(name, vars).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn run_program_with_hook(
        &mut self,
        name: &str,
        vars: &BTreeMap<String, u64>,
        hook: &mut dyn FnMut(usize, &Call, &mut dyn BufferAccess) -> Result<(), TestError>,
    ) -> Result<(), TestError> {
        let calls = self
            .0
            .manifest()
            .programs
            .get(name)
            .ok_or_else(|| TestError::Invalid(format!("unknown program `{name}`")))?
            .calls
            .clone();
        let mut hook_err: Option<TestError> = None;
        let mut exec_hook = |cidx: usize, _label: &str, mem: &mut dyn ExecMemory| -> Result<(), ExecError> {
            let Some(call) = calls.get(cidx) else {
                return Ok(());
            };
            let mut access = ExecMemBufferAccess(mem);
            if let Err(err) = hook(cidx, call, &mut access) {
                hook_err = Some(err);
                return Err(ExecError::InvalidArg("replay hook returned error".into()));
            }
            Ok(())
        };
        let res = self.0.run_program_with_hook(name, vars, Some(&mut exec_hook));
        if let Some(err) = hook_err {
            return Err(err);
        }
        res.map_err(|e| TestError::Exec(e.to_string()))
    }

    fn reset_sequence_state(&mut self, preserve_expert_cache: bool) -> Result<(), TestError> {
        self.0.reset_sequence_state(preserve_expert_cache).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn state_info(&self, state_name: &str) -> Option<(u64, u64)> {
        self.0.memory().state(state_name).map(|s| (s.base_dev_ptr, s.active_bytes))
    }

    fn set_state_active_bytes(&mut self, state_name: &str, target_bytes: u64) -> Result<u64, TestError> {
        let actual =
            self.0.set_state_active_bytes(state_name, target_bytes).map_err(|e| TestError::Exec(e.to_string()))?;
        self.0.sync_state_capacity_buffers().map_err(|e| TestError::Exec(e.to_string()))?;
        Ok(actual)
    }

    fn graph_stats(&self) -> (u64, u64, u64) {
        let st = self.0.stats();
        (st.graph_captures, st.graph_launches, st.host_func_calls)
    }
}

pub struct TestSpanOpts {
    pub reference: PathBuf,
    pub cand: PathBuf,
    pub kernels: Option<PathBuf>,
    pub cand_kernels: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub program: Option<String>,
    pub tokens: Option<String>,
    pub rel_l2_tol: f64,
    pub cos_tol: f64,
    pub noise_multiplier: f64,
    pub static_only: bool,
    pub no_self_noise: bool,
    pub json: bool,
}

pub struct TestLogitsRecordOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub tokens: Option<String>,
    pub decode_tokens: Option<String>,
    pub prompt: Option<String>,
    pub steps: usize,
    pub out: PathBuf,
}

pub struct TestLogitsCheckOpts {
    pub ref_dir: PathBuf,
    pub cand_dir: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub kernels: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub tokens: Option<String>,
    pub decode_tokens: Option<String>,
    pub steps: Option<usize>,
    pub cos_threshold: f64,
    pub kl_threshold: f64,
    pub compare_all_tensors: bool,
    pub json: bool,
}

pub struct TestInvariantsOpts {
    pub manifest: Option<PathBuf>,
    pub kernels: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub tokens: Option<String>,
    pub cos_tol: f64,
    pub kl_tol: f64,
    pub check_chunk_prefill: bool,
    pub check_lru_eviction: bool,
    pub check_vmm_resize: bool,
    pub check_ram_budget_overflow: bool,
    pub check_spill_odirect: bool,
    pub spill_mib: u64,
    pub json: bool,
}

fn synthetic_test_tokens(count: usize, vocab_size: usize) -> Vec<i64> {
    let vocab = vocab_size.max(1);
    (0..count).map(|i| ((i * 13 + 1) % vocab) as i64).collect()
}

fn skipped_invariant(name: &str, detail: impl Into<String>) -> InvariantResult {
    InvariantResult {
        name: name.to_string(),
        status: InvariantStatus::Skipped,
        detail: detail.into(),
        logits_metrics: None,
        tensor_metrics: None,
    }
}

pub fn run_span(opts: TestSpanOpts) -> Result<i32, String> {
    let (ver_a, _mach_a) = load_verified_manifest(&opts.reference, opts.machine.as_deref())?;
    let (ver_b, _mach_b) = load_verified_manifest(&opts.cand, opts.machine.as_deref())?;
    let diff = diff_manifests(ver_a.manifest(), ver_b.manifest());

    if opts.static_only || opts.kernels.is_none() {
        let total_spans: usize = diff.programs.iter().map(|p| p.spans.len()).sum();
        let out = serde_json::json!({
            "mode": "static_span_diff",
            "ref": opts.reference.display().to_string(),
            "cand": opts.cand.display().to_string(),
            "total_spans": total_spans,
            "frontier_mismatch": diff.frontier_mismatch,
            "diff": diff,
        });
        println!("{}", format_json_output(&out, opts.json)?);
        return Ok(if diff.frontier_mismatch { 2 } else { 0 });
    }

    let kdir_a = opts.kernels.as_deref().expect("checked is_some");
    let kdir_b = opts.cand_kernels.as_deref().unwrap_or(kdir_a);

    // Phase 1: load reference engine `eng_a`, capture span pre-images / post-images / self-noise,
    // then DROP `eng_a` before allocating `eng_b` so single-GPU VRAM never OOMs.
    let (mut eng_a, tel_a) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.reference,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir: kdir_a,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: None,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: CliPinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    eng_a.run_derive_programs(tel_a.derive_already_completed).map_err(|e| e.to_string())?;
    eng_a.run_init_programs().map_err(|e| e.to_string())?;

    let manifest_a = eng_a.manifest().clone();
    let proto_a = eng_a.protocol().cloned();
    let program = opts
        .program
        .clone()
        .or_else(|| find_decode_program(&manifest_a, proto_a.as_ref()))
        .or_else(|| find_prefill_program(&manifest_a, proto_a.as_ref()))
        .ok_or_else(|| "no shared runnable program found for span replay".to_string())?;

    let vocab_a = manifest_vocab_size(&manifest_a, proto_a.as_ref(), &eng_a.resolved_calib).unwrap_or(1024);
    let is_var_prog = is_variable_token_program(&manifest_a, proto_a.as_ref(), &program);
    let fixed_k = program_tokens_per_seq(&manifest_a, &program);
    let base_tokens = match opts.tokens.as_deref() {
        Some(csv) => crate::common::parse_i64_csv(csv)?,
        None => synthetic_test_tokens(if is_var_prog { 4 } else { fixed_k }, vocab_a),
    };
    if base_tokens.is_empty() {
        return Err("`--tokens` produced an empty token sequence".to_string());
    }

    let (stage_toks, positions, seq_len) = if is_var_prog {
        let max_t = max_total_tokens(&manifest_a, proto_a.as_ref()).unwrap_or(base_tokens.len());
        let toks = base_tokens[..base_tokens.len().min(max_t)].to_vec();
        let n = toks.len();
        (toks, (0..n as i32).collect::<Vec<_>>(), n as i32)
    } else {
        // Stage exact `tokens_per_seq` tokens (supports both 1-token decode and k-token spec_decode).
        let toks: Vec<i64> = (0..fixed_k).map(|i| base_tokens[i % base_tokens.len()]).collect();
        (toks, (0..fixed_k as i32).collect::<Vec<_>>(), fixed_k as i32)
    };
    let vars = build_step_vars(&manifest_a, stage_toks.len() as u64, 1, seq_len as u64);

    populate_step_fills(
        &manifest_a,
        proto_a.as_ref(),
        eng_a.memory_mut(),
        &stage_toks,
        &positions,
        seq_len,
        &stage_toks,
        SamplingParams::default(),
    )?;

    let cfg = SpanReplayConfig {
        program,
        vars,
        rel_l2_tol: opts.rel_l2_tol,
        cos_tol: opts.cos_tol,
        noise_multiplier: opts.noise_multiplier,
        measure_self_noise: !opts.no_self_noise,
    };
    let captured = capture_span_reference(&mut EngineReplayTarget(&mut eng_a), ver_b.manifest(), &cfg)
        .map_err(|e| e.to_string())?;
    drop(eng_a);

    // Phase 2: short-circuit if there are no replayable spans (or frontier mismatch),
    // otherwise load candidate engine `eng_b` into freed VRAM and replay captured spans.
    let report = if let Some(early) = captured.finish_without_candidate() {
        early
    } else {
        let (mut eng_b, tel_b) = build_engine(&EngineLoadOpts {
            manifest_path: &opts.cand,
            machine_path: opts.machine.as_deref(),
            gpu: opts.gpu,
            kernels_dir: kdir_b,
            ram_budget: opts.ram_budget.as_deref(),
            nvme_dir: &opts.nvme_dir,
            expert_cache_mib: None,
            kv_resident: None,
            kv_backing_pages: None,
            weights_dir: opts.weights.as_deref(),
            draft_weights_dir: opts.draft_weights.as_deref(),
            kew_cache_dir: opts.kew_cache.as_deref(),
            numa_node_override: None,
            cpu_threads_override: None,
            pin_mode: CliPinMode::PinAfterFill,
            pre_evict_cache: false,
        })?;
        eng_b.run_derive_programs(tel_b.derive_already_completed).map_err(|e| e.to_string())?;
        eng_b.run_init_programs().map_err(|e| e.to_string())?;
        let manifest_b = eng_b.manifest().clone();
        let proto_b = eng_b.protocol().cloned();
        populate_step_fills(
            &manifest_b,
            proto_b.as_ref(),
            eng_b.memory_mut(),
            &stage_toks,
            &positions,
            seq_len,
            &stage_toks,
            SamplingParams::default(),
        )?;
        replay_span_candidate(&captured, &mut EngineReplayTarget(&mut eng_b)).map_err(|e| e.to_string())?
    };

    let code = report.exit_code();
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(code)
}

pub fn run_logits_record(opts: TestLogitsRecordOpts) -> Result<i32, String> {
    let manifest_bytes =
        std::fs::read(&opts.manifest).map_err(|e| format!("read manifest `{}`: {e}", opts.manifest.display()))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);

    let (tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;
    let prompt_tokens = encode_prompt_tokens(
        tokenizer.as_deref(),
        chat_renderer.as_deref(),
        opts.tokens.as_deref(),
        opts.prompt.as_deref(),
        false,
        None,
        false,
    )?;
    let forced_decode = match opts.decode_tokens.as_deref() {
        Some(csv) => crate::common::parse_i64_csv(csv)?,
        None => Vec::new(),
    };

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: None,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: CliPinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    let (recording, summary_json) =
        capture_logits_recording(&mut engine, Some(manifest_sha256), &prompt_tokens, &forced_decode, opts.steps)?;
    write_logits_recording(&opts.out, &recording).map_err(|e| e.to_string())?;

    let mut out = summary_json;
    out["out"] = serde_json::json!(opts.out.display().to_string());
    println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
    Ok(0)
}

pub fn run_logits_check(opts: TestLogitsCheckOpts) -> Result<i32, String> {
    if opts.compare_all_tensors {
        let cand_dir = opts
            .cand_dir
            .as_deref()
            .ok_or_else(|| "`--compare-all-tensors` requires `--cand-dir <DIR>`".to_string())?;
        let rep = compare_dump_dirs(&opts.ref_dir, cand_dir).map_err(|e| e.to_string())?;
        let pass = rep.passes_thresholds(opts.cos_threshold, opts.kl_threshold);
        println!("{}", format_json_output(&rep, opts.json)?);
        return Ok(if pass { 0 } else { 1 });
    }

    if let Some(ref cand_dir) = opts.cand_dir {
        let rep = evaluate_e2e_logits_gate(&opts.ref_dir, cand_dir, opts.cos_threshold, opts.kl_threshold)
            .map_err(|e| e.to_string())?;
        let pass = rep.pass;
        println!("{}", format_json_output(&rep, opts.json)?);
        return Ok(if pass { 0 } else { 1 });
    }

    // Live execution check against `--ref-dir` (oracle `.npy`/`.bin` or `LogitsRecording`).
    let manifest_path = opts.manifest.as_deref().ok_or_else(|| {
        "provide either `--cand-dir <DIR>` or `--manifest <PATH> --kernels <DIR>` for live logits check".to_string()
    })?;
    let kernels_dir = opts
        .kernels
        .as_deref()
        .ok_or_else(|| "`--kernels <DIR>` is required for live `test logits check`".to_string())?;

    let (prompt_tokens, teacher_tokens, steps) =
        resolve_logits_check_inputs(&opts.ref_dir, opts.tokens.as_deref(), opts.decode_tokens.as_deref(), opts.steps)?;

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
        manifest_path,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: None,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: CliPinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    let (recording, _) = capture_logits_recording(&mut engine, None, &prompt_tokens, &teacher_tokens, steps)?;
    let rep = evaluate_e2e_logits_gate_in_memory(&opts.ref_dir, &recording, opts.cos_threshold, opts.kl_threshold)
        .map_err(|e| e.to_string())?;

    let pass = rep.pass;
    println!("{}", format_json_output(&rep, opts.json)?);
    Ok(if pass { 0 } else { 1 })
}

pub fn run_invariants(opts: TestInvariantsOpts) -> Result<i32, String> {
    let mut report = InvariantsReport::default();

    // 1. Pure-CPU SpillCost admissibility invariant (always runs).
    report.push(check_spill_cost_admissibility_invariant());

    // 2. Optional standalone O_DIRECT zero-double-buffer SpillCost disk roundtrip.
    if opts.check_spill_odirect {
        match run_standalone_spill_cost_check(&opts.nvme_dir, opts.spill_mib) {
            Ok(v) => {
                let ok =
                    v["exact_match"].as_bool().unwrap_or(false) && v["zero_double_buffer"].as_bool().unwrap_or(false);
                report.push(InvariantResult {
                    name: "spill_cost_odirect_roundtrip".to_string(),
                    status: if ok { InvariantStatus::Pass } else { InvariantStatus::Fail },
                    detail: v.to_string(),
                    logits_metrics: None,
                    tensor_metrics: None,
                });
            }
            Err(e) => report.push(InvariantResult {
                name: "spill_cost_odirect_roundtrip".to_string(),
                status: InvariantStatus::Fail,
                detail: e,
                logits_metrics: None,
                tensor_metrics: None,
            }),
        }
    }

    // 3. Live GPU model invariants when `--manifest` and `--kernels` are supplied.
    // Emit explicit `Skipped` entries for any skipped GPU checks so exit_code() returns 2
    // instead of masking skipped GPU checks behind pure-CPU `spill_cost_admissibility`.
    let (Some(manifest_path), Some(kernels_dir)) = (opts.manifest.as_deref(), opts.kernels.as_deref()) else {
        let reason = "skipped: requires both `--manifest` and `--kernels`";
        report.push(skipped_invariant("eager_vs_graph", reason));
        if opts.check_chunk_prefill {
            report.push(skipped_invariant("prefill_chunk_invariance", reason));
        }
        if opts.check_lru_eviction {
            report.push(skipped_invariant("forced_lru_eviction_invariance", reason));
        }
        if opts.check_vmm_resize {
            report.push(skipped_invariant("vmm_resize_invariance", reason));
        }
        if opts.check_ram_budget_overflow {
            report.push(skipped_invariant("ram_budget_overflow_invariance", reason));
        }

        let code = report.exit_code();
        println!("{}", format_json_output(&report, opts.json)?);
        return Ok(code);
    };

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
        manifest_path,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: None,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: CliPinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();
    let prefill_prog = find_prefill_program(&manifest, protocol.as_ref());
    let decode_prog = find_decode_program(&manifest, protocol.as_ref());
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());

    let vocab = manifest_vocab_size(&manifest, protocol.as_ref(), &engine.resolved_calib).unwrap_or(1024);
    let prompt_tokens = match opts.tokens.as_deref() {
        Some(csv) => crate::common::parse_i64_csv(csv)?,
        None => synthetic_test_tokens(8, vocab),
    };
    if prompt_tokens.is_empty() {
        return Err("`--tokens` produced an empty token sequence".to_string());
    }

    // 3a. Eager == CUDA Graph invariance on the decode program.
    if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
        let dtype = manifest.buffers[lbuf].dtype;
        let vars = build_step_vars(&manifest, 1, 1, 1);
        let tok0 = prompt_tokens[0];
        let mut target = EngineReplayTarget(&mut engine);
        let res = check_eager_vs_graph_invariance(
            &mut target,
            dprog,
            &vars,
            lbuf,
            dtype,
            opts.cos_tol,
            opts.kl_tol,
            &mut |tgt| {
                populate_step_fills(
                    &manifest,
                    protocol.as_ref(),
                    tgt.0.memory_mut(),
                    &[tok0],
                    &[0],
                    1,
                    &[tok0],
                    SamplingParams::default(),
                )
                .map_err(TestError::Invalid)
            },
        )
        .map_err(|e| e.to_string())?;
        report.push(res);
    } else {
        report
            .push(skipped_invariant("eager_vs_graph", "manifest lacks a decode program or `fill: \"logits\"` buffer"));
    }

    // 3b. Single-chunk == multi-chunk prefill invariance.
    if opts.check_chunk_prefill {
        if let (Some(ref pprog), Some(ref lbuf)) = (&prefill_prog, &logits_buf) {
            if prompt_tokens.len() >= 2 {
                let dtype = manifest.buffers[lbuf].dtype;
                let max_chunk = max_total_tokens(&manifest, protocol.as_ref()).unwrap_or(prompt_tokens.len());
                let single_chunk = prompt_tokens.len().min(max_chunk).max(1);
                let single = run_prefill_chunks(
                    &mut engine,
                    &manifest,
                    protocol.as_ref(),
                    pprog,
                    lbuf,
                    &prompt_tokens,
                    single_chunk,
                )?;
                let half = (single_chunk / 2).max(1);
                let multi =
                    run_prefill_chunks(&mut engine, &manifest, protocol.as_ref(), pprog, lbuf, &prompt_tokens, half)?;
                report.push(check_prefill_chunk_invariance(dtype, &single, &multi, opts.cos_tol, opts.kl_tol));
            } else {
                report.push(skipped_invariant(
                    "prefill_chunk_invariance",
                    "requires at least 2 prompt tokens to compare single-chunk vs multi-chunk prefill",
                ));
            }
        } else {
            report.push(skipped_invariant(
                "prefill_chunk_invariance",
                "manifest lacks a prefill program or `fill: \"logits\"` buffer",
            ));
        }
    }

    // 3c. Forced LRU eviction invariance (warm cache vs completely reset cache).
    let mut cached_baseline_logits: Option<Vec<u8>> = None;
    if opts.check_lru_eviction {
        if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
            let dtype = manifest.buffers[lbuf].dtype;
            let warm =
                run_one_decode_logits(&mut engine, &manifest, protocol.as_ref(), dprog, lbuf, prompt_tokens[0], true)?;
            let cold =
                run_one_decode_logits(&mut engine, &manifest, protocol.as_ref(), dprog, lbuf, prompt_tokens[0], false)?;
            cached_baseline_logits = Some(cold.clone());
            report.push(check_forced_lru_eviction_invariance(dtype, &warm, &cold, opts.cos_tol, opts.kl_tol));
        } else {
            report.push(skipped_invariant(
                "forced_lru_eviction_invariance",
                "manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        }
    }

    // 3d. Elastic VMM shrink/regrow invariance (`base_dev_ptr` + logits).
    if opts.check_vmm_resize {
        if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
            let byte_pool_state = protocol
                .as_ref()
                .and_then(|p| p.byte_pool_state.as_deref())
                .and_then(|name| match manifest.states.get(name) {
                    Some(StateSpec::BytePool { min_bytes, .. }) => Some((name.to_string(), *min_bytes)),
                    _ => None,
                })
                .or_else(|| {
                    manifest.states.iter().find_map(|(k, v)| match v {
                        StateSpec::BytePool { min_bytes, .. } => Some((k.clone(), *min_bytes)),
                        _ => None,
                    })
                });
            if let Some((sname, min_bytes)) = byte_pool_state {
                let dtype = manifest.buffers[lbuf].dtype;
                let cur_active = engine.memory().state(&sname).map_or(0, |s| s.active_bytes);
                let shrink_target = (cur_active / 2).max(min_bytes);
                let tok0 = prompt_tokens[0];
                let mut target = EngineReplayTarget(&mut engine);
                let res = check_vmm_resize_invariance(
                    &mut target,
                    &sname,
                    shrink_target,
                    &mut |tgt| {
                        run_one_decode_logits(tgt.0, &manifest, protocol.as_ref(), dprog, lbuf, tok0, false)
                            .map_err(TestError::Invalid)
                    },
                    dtype,
                    opts.cos_tol,
                    opts.kl_tol,
                )
                .map_err(|e| e.to_string())?;
                report.push(res);
            } else {
                report.push(skipped_invariant(
                    "vmm_resize_invariance",
                    "manifest declares no elastic `byte_pool` state to shrink/regrow",
                ));
            }
        } else {
            report.push(skipped_invariant(
                "vmm_resize_invariance",
                "manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        }
    }

    // 3e. Optional `--ram-budget` NVMe overflow logits invariance (runs sequentially on one GPU).
    if opts.check_ram_budget_overflow {
        let has_overflowable = manifest.buffers.values().any(|b| b.overflow_arena.is_some());
        if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
            if !has_overflowable {
                report.push(skipped_invariant(
                    "ram_budget_overflow_invariance",
                    "manifest declares no buffers with `overflow_arena`",
                ));
            } else {
                let dtype = manifest.buffers[lbuf].dtype;
                let first_logits = match cached_baseline_logits {
                    Some(v) => v,
                    None => run_one_decode_logits(
                        &mut engine,
                        &manifest,
                        protocol.as_ref(),
                        dprog,
                        lbuf,
                        prompt_tokens[0],
                        false,
                    )?,
                };
                let first_overflowed = !load_tel.overflowed_buffers.is_empty();
                let overflow_probe_budget = if first_overflowed {
                    Some("0".to_string())
                } else {
                    compute_overflow_probe_budget(&manifest, &engine)
                };
                drop(engine);

                // If the initial engine already overflowed (tight `--ram-budget` or `machine.host.ram_budget_mib`),
                // force unlimited RAM (`"0"`) on Pass 2 instead of `None` (which falls back to `machine.toml`);
                // otherwise compute a tight budget that fits mandatory `respect_ram_budget: true` buffers
                // while forcing at least one overflowable buffer to spill to `nvme_direct`.
                let Some(second_budget) = overflow_probe_budget else {
                    report.push(skipped_invariant(
                        "ram_budget_overflow_invariance",
                        "manifest declares `overflow_arena` buffers only on arenas with `respect_ram_budget: false` (cannot trigger overflow)",
                    ));
                    let code = report.exit_code();
                    println!("{}", format_json_output(&report, opts.json)?);
                    return Ok(code);
                };
                let (mut eng2, tel2) = build_engine(&EngineLoadOpts {
                    manifest_path,
                    machine_path: opts.machine.as_deref(),
                    gpu: opts.gpu,
                    kernels_dir,
                    ram_budget: Some(second_budget.as_str()),
                    nvme_dir: &opts.nvme_dir,
                    expert_cache_mib: None,
                    kv_resident: None,
                    kv_backing_pages: None,
                    weights_dir: opts.weights.as_deref(),
                    draft_weights_dir: opts.draft_weights.as_deref(),
                    kew_cache_dir: opts.kew_cache.as_deref(),
                    numa_node_override: None,
                    cpu_threads_override: None,
                    pin_mode: CliPinMode::PinAfterFill,
                    pre_evict_cache: false,
                })?;
                let second_overflowed = !tel2.overflowed_buffers.is_empty();
                if first_overflowed == second_overflowed {
                    report.push(skipped_invariant(
                        "ram_budget_overflow_invariance",
                        format!(
                            "could not produce both full-RAM and overflowed configurations (pass1_overflowed={first_overflowed}, pass2_overflowed={second_overflowed})"
                        ),
                    ));
                } else {
                    eng2.run_derive_programs(tel2.derive_already_completed)
                        .map_err(|e| format!("overflow derive failed: {e}"))?;
                    eng2.run_init_programs().map_err(|e| format!("overflow init failed: {e}"))?;
                    let second_logits = run_one_decode_logits(
                        &mut eng2,
                        &manifest,
                        protocol.as_ref(),
                        dprog,
                        lbuf,
                        prompt_tokens[0],
                        false,
                    )?;
                    let (full_ram, overflow) = if first_overflowed {
                        (&second_logits, &first_logits)
                    } else {
                        (&first_logits, &second_logits)
                    };
                    report.push(check_ram_budget_overflow_invariance(
                        dtype,
                        full_ram,
                        overflow,
                        opts.cos_tol,
                        opts.kl_tol,
                    ));
                }
            }
        } else {
            report.push(skipped_invariant(
                "ram_budget_overflow_invariance",
                "manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        }
    }

    let code = report.exit_code();
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(code)
}

fn run_prefill_chunks(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prefill_prog: &str,
    logits_buf: &str,
    tokens: &[i64],
    chunk_size: usize,
) -> Result<Vec<u8>, String> {
    engine.reset_sequence_state(true).map_err(|e| e.to_string())?;
    let max_chunk = max_total_tokens(manifest, protocol).unwrap_or(chunk_size.max(1));
    let eff_chunk = chunk_size.clamp(1, max_chunk);
    let mut offset = 0usize;
    let mut last_chunk_len = 1usize;
    while offset < tokens.len() {
        let end = (offset + eff_chunk).min(tokens.len());
        let slice = &tokens[offset..end];
        let positions: Vec<i32> = (offset..end).map(|p| p as i32).collect();
        let seq_len = end as i32;
        let vars = build_step_vars(manifest, slice.len() as u64, 1, seq_len as u64);
        populate_step_fills(
            manifest,
            protocol,
            engine.memory_mut(),
            slice,
            &positions,
            seq_len,
            &tokens[..end],
            SamplingParams::default(),
        )?;
        engine.run_program(prefill_prog, &vars).map_err(|e| format!("prefill chunk offset={offset} failed: {e}"))?;
        last_chunk_len = slice.len();
        offset = end;
    }
    read_logits_last_row(manifest, engine, logits_buf, last_chunk_len)
}

fn run_one_decode_logits(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    decode_prog: &str,
    logits_buf: &str,
    token: i64,
    preserve_expert_cache: bool,
) -> Result<Vec<u8>, String> {
    engine.reset_sequence_state(preserve_expert_cache).map_err(|e| e.to_string())?;
    let vars = build_step_vars(manifest, 1, 1, 1);
    populate_step_fills(
        manifest,
        protocol,
        engine.memory_mut(),
        &[token],
        &[0],
        1,
        &[token],
        SamplingParams::default(),
    )?;
    engine.run_program(decode_prog, &vars).map_err(|e| format!("decode invariant step failed: {e}"))?;
    read_logits_last_row(manifest, engine, logits_buf, 1)
}

fn resolve_logits_check_inputs(
    ref_dir: &Path,
    tokens_csv: Option<&str>,
    decode_tokens_csv: Option<&str>,
    steps_override: Option<usize>,
) -> Result<(Vec<i64>, Vec<i64>, usize), String> {
    if ref_dir.join(LOGITS_RECORDING_META_FILE).is_file() {
        let rec = read_logits_recording(ref_dir).map_err(|e| e.to_string())?;
        let prompt = match tokens_csv {
            Some(csv) => crate::common::parse_i64_csv(csv)?,
            None => rec.meta.prompt_tokens,
        };
        let teacher = match decode_tokens_csv {
            Some(csv) => crate::common::parse_i64_csv(csv)?,
            None => rec.meta.teacher_tokens,
        };
        let n_decode = rec.meta.steps.iter().filter(|s| s.name.starts_with("step_")).count();
        let steps = steps_override.unwrap_or(n_decode);
        return Ok((prompt, teacher, steps));
    }

    // Fallback to external oracle metadata.json (prompt_ids/decode_ids or prompt_tokens/generated_tokens).
    let mut prompt = Vec::new();
    let mut teacher = Vec::new();
    let meta_path = ref_dir.join("metadata.json");
    if meta_path.is_file() {
        if let Ok(text) = std::fs::read_to_string(&meta_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                let read_arr = |keys: &[&str]| -> Vec<i64> {
                    for k in keys {
                        if let Some(arr) = val.get(*k).and_then(|v| v.as_array()) {
                            let parsed: Vec<i64> = arr.iter().filter_map(|x| x.as_i64()).collect();
                            if !parsed.is_empty() {
                                return parsed;
                            }
                        }
                    }
                    Vec::new()
                };
                prompt = read_arr(&["prompt_tokens", "prompt_ids", "input_ids"]);
                teacher = read_arr(&["decode_tokens", "teacher_tokens", "decode_ids", "generated_tokens"]);
            }
        }
    }
    if let Some(csv) = tokens_csv {
        prompt = crate::common::parse_i64_csv(csv)?;
    }
    if let Some(csv) = decode_tokens_csv {
        teacher = crate::common::parse_i64_csv(csv)?;
    }
    if prompt.is_empty() {
        return Err(format!("could not determine prompt tokens from `{}` — pass `--tokens <CSV>`", ref_dir.display()));
    }
    let mut discovered_steps = 0usize;
    while ref_dir.join(format!("step_{discovered_steps}_logits.npy")).is_file()
        || ref_dir.join(format!("step_{discovered_steps}_logits.bin")).is_file()
    {
        discovered_steps += 1;
    }
    let steps = steps_override.unwrap_or(discovered_steps.max(teacher.len()));
    Ok((prompt, teacher, steps))
}

fn capture_logits_recording(
    engine: &mut Engine,
    manifest_sha256: Option<String>,
    prompt_tokens: &[i64],
    forced_decode: &[i64],
    steps: usize,
) -> Result<(LogitsRecording, serde_json::Value), String> {
    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();
    let prefill_prog = find_prefill_program(&manifest, protocol.as_ref());
    let decode_prog = find_decode_program(&manifest, protocol.as_ref());
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref())
        .ok_or_else(|| "manifest has no logits output buffer (`fill: \"logits\"`)".to_string())?;
    let dtype = manifest.buffers[&logits_buf].dtype;

    let mut step_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut history: Vec<i64> = Vec::new();
    let mut teacher_used: Vec<i64> = Vec::new();
    let mut rng = Rng::new(42);
    let mut next_tok = forced_decode.first().copied().unwrap_or(prompt_tokens[0]);
    let mut vocab_size = 0usize;

    if let Some(ref pprog) = prefill_prog {
        let max_chunk = max_total_tokens(&manifest, protocol.as_ref()).unwrap_or(prompt_tokens.len().max(1));
        let mut offset = 0usize;
        let mut last_chunk_len = 1usize;
        while offset < prompt_tokens.len() {
            let end = (offset + max_chunk).min(prompt_tokens.len());
            let chunk = &prompt_tokens[offset..end];
            let positions: Vec<i32> = (offset..end).map(|i| i as i32).collect();
            let seq_len = end as i32;
            let vars = build_step_vars(&manifest, chunk.len() as u64, 1, seq_len as u64);
            history.extend_from_slice(chunk);
            populate_step_fills(
                &manifest,
                protocol.as_ref(),
                engine.memory_mut(),
                chunk,
                &positions,
                seq_len,
                &history,
                SamplingParams::default(),
            )?;
            engine.run_program(pprog, &vars).map_err(|e| format!("prefill `{pprog}` failed: {e}"))?;
            last_chunk_len = chunk.len();
            offset = end;
        }

        let row = read_logits_last_row(&manifest, engine, &logits_buf, last_chunk_len)?;
        vocab_size = row.len() / (dtype.bytes() as usize);
        if forced_decode.is_empty() {
            next_tok = sample_logits(dtype, &row, SamplingParams::default(), &mut rng) as i64;
        }
        step_bytes.insert("prefill_last_logits".to_string(), row);
    } else {
        history.extend_from_slice(prompt_tokens);
    }

    if let Some(ref dprog) = decode_prog {
        for step in 0..steps {
            let tok = if step < forced_decode.len() { forced_decode[step] } else { next_tok };
            teacher_used.push(tok);
            let pos = history.len() as i32;
            history.push(tok);
            let seq_len = history.len() as i32;
            let vars = build_step_vars(&manifest, 1, 1, seq_len as u64);
            populate_step_fills(
                &manifest,
                protocol.as_ref(),
                engine.memory_mut(),
                &[tok],
                &[pos],
                seq_len,
                &history,
                SamplingParams::default(),
            )?;
            engine.run_program(dprog, &vars).map_err(|e| format!("decode `{dprog}` step {step} failed: {e}"))?;

            let row = read_logits_last_row(&manifest, engine, &logits_buf, 1)?;
            vocab_size = row.len() / (dtype.bytes() as usize);
            if step + 1 >= forced_decode.len() {
                next_tok = sample_logits(dtype, &row, SamplingParams::default(), &mut rng) as i64;
            }
            step_bytes.insert(format!("step_{step}_logits"), row);
        }
    }

    let recording = LogitsRecording::new(
        manifest.model.clone(),
        manifest_sha256,
        prompt_tokens.to_vec(),
        teacher_used.clone(),
        vocab_size,
        dtype,
        step_bytes,
    )
    .map_err(|e| e.to_string())?;

    let summary = serde_json::json!({
        "status": "ok",
        "model": manifest.model,
        "vocab_size": vocab_size,
        "dtype": dtype.to_string(),
        "steps_recorded": recording.meta.steps.len(),
        "prompt_len": prompt_tokens.len(),
        "teacher_tokens": teacher_used,
    });
    Ok((recording, summary))
}

/// Pure helper choosing a Pass 2 `--ram-budget` byte cap that accommodates all mandatory
/// `respect_ram_budget: true` `host_pinned` buffers (those without `overflow_arena`) while
/// forcing at least one overflowable buffer to spill to `nvme_direct`.
fn select_overflow_probe_budget_bytes(
    mandatory_buf_bytes: u64,
    state_backing_bytes: u64,
    total_overflowable_bytes: u64,
    max_overflowable_bytes: u64,
) -> Option<u64> {
    if max_overflowable_bytes == 0 {
        return None;
    }
    let with_backing = mandatory_buf_bytes.saturating_add(state_backing_bytes);
    let cap = if total_overflowable_bytes > state_backing_bytes && with_backing > 0 {
        with_backing
    } else if mandatory_buf_bytes > 0 {
        mandatory_buf_bytes
    } else {
        (max_overflowable_bytes / 2).max(1)
    };
    Some(cap)
}

fn compute_overflow_probe_budget(manifest: &Manifest, engine: &Engine) -> Option<String> {
    let vars_max: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
    let eval_env = EvalEnv { constants: &manifest.constants, vars: &vars_max, calib: &engine.resolved_calib };

    let mut mandatory_buf_bytes: u64 = 0;
    let mut total_overflowable_bytes: u64 = 0;
    let mut max_overflowable_bytes: u64 = 0;
    for (bname, bspec) in &manifest.buffers {
        let respects_budget =
            matches!(manifest.arenas.get(&bspec.arena), Some(Arena::HostPinned { respect_ram_budget: true, .. }));
        if !respects_budget {
            continue;
        }
        // Fallback to static `resolve_buffer_bytes` so `BufferKind::Source` buffers released by
        // Pass 1's `derive: true` programs are still accounted for in Pass 2's pre-derive budget.
        let bytes = engine
            .memory()
            .buffer(bname)
            .map(|b| b.bytes)
            .or_else(|| resolve_buffer_bytes(bspec, &eval_env).ok())
            .unwrap_or(0);
        if bspec.overflow_arena.is_some() {
            total_overflowable_bytes = total_overflowable_bytes.saturating_add(bytes);
            max_overflowable_bytes = max_overflowable_bytes.max(bytes);
        } else {
            mandatory_buf_bytes = mandatory_buf_bytes.saturating_add(bytes);
        }
    }
    let mut state_backing_bytes: u64 = 0;
    for (sname, st) in &manifest.states {
        if let Some(ba) = st.backing_arena() {
            if matches!(manifest.arenas.get(ba), Some(Arena::HostPinned { respect_ram_budget: true, .. })) {
                state_backing_bytes =
                    state_backing_bytes.saturating_add(engine.memory().state(sname).map_or(0, |s| s.backing_bytes));
            }
        }
    }
    select_overflow_probe_budget_bytes(
        mandatory_buf_bytes,
        state_backing_bytes,
        total_overflowable_bytes,
        max_overflowable_bytes,
    )
    .map(|b| b.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::DType;

    #[test]
    fn overflow_probe_budget_preserves_mandatory_ram_and_triggers_spill() {
        let gib = 1024u64 * 1024 * 1024;
        // 1. Only overflowable buffer (no mandatory RAM): cap strictly below buffer size.
        assert_eq!(select_overflow_probe_budget_bytes(0, 0, 16 * 1024 * 1024, 16 * 1024 * 1024), Some(8 * 1024 * 1024));
        // 2. Mandatory ram_pool (16 GiB) + overflowable cold table (19 GiB), no state backing.
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 0, 19 * gib, 19 * gib), Some(16 * gib));
        // 3. Mandatory ram_pool (16 GiB) + budgeted KV backing (2 GiB) + overflowable cold table (19 GiB).
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 2 * gib, 19 * gib, 19 * gib), Some(18 * gib));
        // 4. Tiny overflowable buffer (4 MiB) + huge state backing (2 GiB): fall back to mandatory_buf_bytes.
        let mib = 1024u64 * 1024;
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 2 * gib, 4 * mib, 4 * mib), Some(16 * gib));
        // 5. No budgeted overflowable buffers -> None.
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 0, 0, 0), None);
    }

    #[test]
    fn resolve_logits_check_inputs_propagates_recording_corruption_instead_of_falling_through() {
        let dir = std::env::temp_dir().join(format!("kern-edge-cli-logits-rec-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut step_bytes = BTreeMap::new();
        let row: Vec<u8> = [1.0f32, 2.0f32, 3.0f32, 4.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        step_bytes.insert("prefill_last_logits".to_string(), row.clone());
        step_bytes.insert("step_0_logits".to_string(), row);
        let rec =
            LogitsRecording::new("test-model".to_string(), None, vec![10, 20], vec![30], 4, DType::F32, step_bytes)
                .expect("build recording");
        write_logits_recording(&dir, &rec).expect("write recording");

        // Valid recording resolves prompt/teacher/steps cleanly.
        let (prompt, teacher, steps) = resolve_logits_check_inputs(&dir, None, None, None).expect("valid recording");
        assert_eq!(prompt, vec![10, 20]);
        assert_eq!(teacher, vec![30]);
        assert_eq!(steps, 1);

        // Corrupt a step payload -> must fail closed with SHA-256 / recording error, NOT fall through to "pass --tokens".
        let step_file = dir.join(&rec.meta.steps[0].file);
        std::fs::write(&step_file, [0u8; 16]).expect("tamper payload");
        let err = resolve_logits_check_inputs(&dir, None, None, None).unwrap_err();
        assert!(!err.contains("pass `--tokens`"), "must propagate recording corruption, got: {err}");

        // Corrupt recording.json itself -> must also fail closed immediately.
        std::fs::write(dir.join(LOGITS_RECORDING_META_FILE), "{ not valid json").expect("corrupt json");
        let err_json = resolve_logits_check_inputs(&dir, None, None, None).unwrap_err();
        assert!(!err_json.contains("pass `--tokens`"), "must propagate JSON corruption, got: {err_json}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
