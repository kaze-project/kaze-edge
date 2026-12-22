//! `kaze-edge test`: structured verification subcommands:
//! - `test span`       — Static Span Diff & span-by-span replay (`0 PASS / 1 FAIL / 2 INCONCLUSIVE`)
//! - `test logits`     — `record` (SHA-256 `LogitsRecording`) & `check` (KL/cosine/tail-regret gate)
//! - `test invariants` — Built-in reference-free mathematical invariants (Eager==Graph, chunks, LRU, VMM, RAM overflow, SpillCost)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kaze_edge_exec::{sha256_hex, Engine, ExecError, ExecMemory};
use kaze_edge_manifest::{
    program_written_buffers, resolve_buffer_bytes, Arena, Call, ConstValue, EvalEnv, Fill, GraphMode, LogitsLayout,
    Manifest, Protocol, StateSpec, VarRole,
};
use kaze_edge_test::{
    capture_span_reference_with_setup, check_batch_isolation_invariance, check_eager_vs_graph_sequence_invariance,
    check_forced_lru_eviction_invariance, check_prefill_chunk_invariance, check_program_equivalence_invariance,
    check_ram_budget_overflow_invariance, check_spill_cost_admissibility_invariant, check_vmm_resize_invariance,
    compare_dump_dirs, diff_manifests, evaluate_e2e_logits_gate_in_memory_with_thresholds,
    evaluate_e2e_logits_gate_with_thresholds, read_logits_recording, replay_span_candidate, write_logits_recording,
    BufferAccess, InvariantResult, InvariantStatus, InvariantsReport, LogitsGateThresholds, LogitsRecording,
    ReplayTarget, SpanReplayConfig, TestError, LOGITS_RECORDING_META_FILE,
};

use kaze_edge_runtime::{
    build_engine, build_step_vars_for_program, dtype_elems_for_bytes, encode_prompt_tokens,
    ensure_paged_backings_pinned_if_overflow, find_decode_program, find_logits_buffer, find_prefill_program,
    find_spec_decode_program, format_json_output, is_variable_token_program, kv_page_tokens, load_tokenizer_and_chat,
    load_verified_manifest, manifest_vocab_size, max_context_limit, max_total_tokens, populate_step_fills,
    program_tokens_per_seq, read_logits_last_row, read_logits_last_row_into, read_logits_rows_into,
    run_standalone_spill_cost_check, EngineLoadOpts, HistoryTail, RaggedBatchFills, StepFillPlan,
};
use kaze_edge_runtime::{sample_logits, Rng, SamplingParams};

/// Stages test step inputs via `populate_step_fills` after ensuring any lazily pinned
/// `PinStrategy::PinAfterFill` `PagedTokens` host `backing_arena` is materialized when
/// `seq_len` / `positions` overflows live VRAM pages (even on manifests with bucketed `max_ctx`).
#[allow(clippy::too_many_arguments)]
fn stage_test_step_fills(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    tokens: &[i64],
    positions: &[i32],
    seq_len: i32,
    history: &[i64],
    sampling: SamplingParams,
) -> Result<(), String> {
    let max_pos_ctx = positions.iter().copied().max().map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
    let max_ctx_tokens = (seq_len.max(0) as u64).max(max_pos_ctx);
    ensure_paged_backings_pinned_if_overflow(engine, Some(max_ctx_tokens), None)?;
    populate_step_fills(manifest, protocol, engine.memory_mut(), tokens, positions, seq_len, history, sampling)
}

/// Upper bound on host-side direct state capture during `test span` (`256 MiB`) so huge multi-GiB
/// `BytePool` states fall back cleanly to `Inconclusive` instead of OOMing host RAM.
const MAX_DIRECT_STATE_CAPTURE_BYTES: u64 = 256 * 1024 * 1024;

fn mem_supports_state_capture(mem: &dyn ExecMemory, state_name: &str) -> bool {
    mem.state(state_name).is_some_and(|sr| sr.active_bytes > 0 && sr.active_bytes <= MAX_DIRECT_STATE_CAPTURE_BYTES)
}

fn mem_copy_state_d2h(mem: &dyn ExecMemory, state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
    let Some(sr) = mem.state(state_name) else {
        return Ok(None);
    };
    if sr.active_bytes == 0 || sr.active_bytes > MAX_DIRECT_STATE_CAPTURE_BYTES {
        return Ok(None);
    }
    let len = usize::try_from(sr.active_bytes).map_err(|_| {
        TestError::Invalid(format!("state `{state_name}` active_bytes {} exceeds usize", sr.active_bytes))
    })?;
    let mut buf = vec![0u8; len];
    mem.copy_state_slice_d2h(state_name, 0, &mut buf).map_err(|e| TestError::Exec(e.to_string()))?;
    Ok(Some(buf))
}

/// Pure-CPU [`BufferAccess`] adapter over `&mut dyn ExecMemory` for `run_program_with_hook`.
struct ExecMemBufferAccess<'a>(&'a mut dyn ExecMemory);

impl BufferAccess for ExecMemBufferAccess<'_> {
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
        self.0.copy_d2h(buf_name, dst).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
        self.0.copy_h2d(buf_name, src).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn supports_state_capture(&self, state_name: &str) -> bool {
        mem_supports_state_capture(self.0, state_name)
    }

    fn copy_state_d2h(&self, state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
        mem_copy_state_d2h(self.0, state_name)
    }
}

/// Adapter implementing [`kaze_edge_test::BufferAccess`] and [`kaze_edge_test::ReplayTarget`]
/// for a live [`kaze_edge_exec::Engine`].
pub struct EngineReplayTarget<'a>(pub &'a mut Engine);

impl BufferAccess for EngineReplayTarget<'_> {
    fn copy_d2h(&self, buf_name: &str, dst: &mut [u8]) -> Result<(), TestError> {
        self.0.memory().copy_d2h(buf_name, dst).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn copy_h2d(&mut self, buf_name: &str, src: &[u8]) -> Result<(), TestError> {
        self.0.memory_mut().copy_h2d(buf_name, src).map_err(|e| TestError::Exec(e.to_string()))
    }

    fn supports_state_capture(&self, state_name: &str) -> bool {
        mem_supports_state_capture(self.0.memory(), state_name)
    }

    fn copy_state_d2h(&self, state_name: &str) -> Result<Option<Vec<u8>>, TestError> {
        mem_copy_state_d2h(self.0.memory(), state_name)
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
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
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
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub tokens: Option<String>,
    pub decode_tokens: Option<String>,
    pub prompt: Option<String>,
    pub questions: Option<PathBuf>,
    pub capacity: Option<u64>,
    pub logits_buffer: Option<String>,
    pub steps: usize,
    pub seed: Option<u64>,
    pub out: PathBuf,
    pub json: bool,
}

pub struct TestLogitsCheckOpts {
    pub ref_dir: PathBuf,
    pub cand_dir: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub kernels: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub tokens: Option<String>,
    pub decode_tokens: Option<String>,
    pub steps: Option<usize>,
    pub seed: Option<u64>,
    pub max_prompts: Option<usize>,
    pub rows: Option<usize>,
    pub capacity: Option<u64>,
    pub logits_buffer: Option<String>,
    pub cos_threshold: f64,
    pub kl_threshold: f64,
    pub max_kl_threshold: Option<f64>,
    pub median_kl_threshold: Option<f64>,
    pub max_regret_1: Option<u32>,
    pub compare_all_tensors: bool,
    pub json: bool,
}

pub struct TestInvariantsOpts {
    pub manifest: Option<PathBuf>,
    pub kernels: Option<PathBuf>,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub tokens: Option<String>,
    pub cos_tol: f64,
    pub kl_tol: f64,
    pub check_chunk_prefill: bool,
    pub check_lru_eviction: bool,
    /// `None` = auto (emits `NotApplicable` / exit 0 on dense models without `BytePool`);
    /// `Some(true)` = explicitly required (emits `Skipped` / exit 2 if absent); `Some(false)` = disabled.
    pub check_vmm_resize: Option<bool>,
    pub check_ram_budget_overflow: bool,
    /// True when `--check-ram-budget-overflow` was explicitly passed (emits `Skipped` if no
    /// `overflow_arena`); false under `--check-all` (emits `NotApplicable` when absent).
    pub ram_budget_overflow_explicit: bool,
    pub check_spill_admissibility: bool,
    pub check_spill_odirect: bool,
    pub spill_mib: u64,
    pub json: bool,
}

fn synthetic_test_tokens(count: usize, vocab_size: usize) -> Vec<i64> {
    let vocab = vocab_size.max(1);
    (0..count).map(|i| ((i * 13 + 1) % vocab) as i64).collect()
}

/// Computes the default invariant prompt length (`>= 2 * max(page_tokens, 16) + 7`, guaranteeing
/// chunk size `C >= max(page_size, 16)` across at least two KV page boundaries while staying
/// within `max_context`).
fn default_invariant_prompt_len(page_tokens: usize, max_context: Option<usize>) -> usize {
    let min_chunk = page_tokens.max(16);
    let target = min_chunk.saturating_mul(2).saturating_add(7);
    match max_context {
        Some(mc) => target.min(mc.max(1)),
        None => target,
    }
}

/// Computes the multi-chunk prefill split size `C` for `I1_chunk_invariance`, ensuring
/// `C >= max(page_size, 16)` whenever `single_chunk > max(page_size, 16)`.
fn select_invariant_chunk_size(single_chunk: usize, page_tokens: usize) -> usize {
    let min_chunk = page_tokens.max(16);
    if single_chunk > min_chunk {
        (single_chunk / 2).max(min_chunk).min(single_chunk - 1)
    } else {
        (single_chunk / 2).max(1)
    }
}

/// Plans `(prime_tokens, stage_toks, positions, seq_len, full_history)` for `test span`:
/// for fixed-token `decode` / `spec_decode` spans, primes KV/recurrent state with a prefix so
/// replay exercises `pos > 0` (catching RoPE / KV / recurrent bugs invisible at `pos = 0`).
fn plan_span_replay_inputs(
    is_var_prog: bool,
    fixed_k: usize,
    base_tokens: &[i64],
    max_total: Option<usize>,
    max_ctx: Option<usize>,
    can_prime: bool,
) -> (Vec<i64>, Vec<i64>, Vec<i32>, i32, Vec<i64>) {
    if is_var_prog {
        let lim = max_total.unwrap_or(base_tokens.len()).min(max_ctx.unwrap_or(usize::MAX)).max(1);
        let toks = base_tokens[..base_tokens.len().min(lim)].to_vec();
        let n = toks.len();
        return (Vec::new(), toks.clone(), (0..n as i32).collect(), n as i32, toks);
    }

    let fixed_k = fixed_k.max(1);
    let max_prime = max_ctx.map_or(usize::MAX, |mc| mc.saturating_sub(fixed_k));
    if can_prime && base_tokens.len() > fixed_k && max_prime > 0 {
        let prime_len = (base_tokens.len() - fixed_k).min(max_prime);
        let prime_tokens = base_tokens[..prime_len].to_vec();
        let stage_toks = base_tokens[prime_len..prime_len + fixed_k].to_vec();
        let positions: Vec<i32> = (prime_len..prime_len + fixed_k).map(|p| p as i32).collect();
        let seq_len = if fixed_k > 1 { (prime_len + 1) as i32 } else { (prime_len + fixed_k) as i32 };
        let mut full_history = prime_tokens.clone();
        full_history.extend_from_slice(&stage_toks);
        (prime_tokens, stage_toks, positions, seq_len, full_history)
    } else {
        let toks: Vec<i64> = (0..fixed_k).map(|i| base_tokens[i % base_tokens.len()]).collect();
        let seq_len = if fixed_k > 1 { 1 } else { fixed_k as i32 };
        (Vec::new(), toks.clone(), (0..fixed_k as i32).collect(), seq_len, toks)
    }
}

/// Symmetrically resets `target`, primes KV/recurrent state with `prime_tokens` (via `prefill` or
/// sequential `decode`), and stages the target span's inputs.
fn setup_engine_for_span(
    target: &mut EngineReplayTarget<'_>,
    prime_tokens: &[i64],
    stage_toks: &[i64],
    positions: &[i32],
    seq_len: i32,
    full_history: &[i64],
) -> Result<(), TestError> {
    target.0.reset_sequence_state(false).map_err(|e| TestError::Exec(e.to_string()))?;
    let manifest = target.0.manifest().clone();
    let proto = target.0.protocol().cloned();

    if !prime_tokens.is_empty() {
        if let Some(pprog) = find_prefill_program(&manifest, proto.as_ref()) {
            let max_chunk = max_total_tokens(&manifest, proto.as_ref()).unwrap_or(prime_tokens.len().max(1));
            let mut offset = 0usize;
            while offset < prime_tokens.len() {
                let end = (offset + max_chunk).min(prime_tokens.len());
                let chunk = &prime_tokens[offset..end];
                let pos: Vec<i32> = (offset..end).map(|i| i as i32).collect();
                let sl = end as i32;
                let vars = build_step_vars_for_program(
                    &manifest,
                    proto.as_ref(),
                    Some(&pprog),
                    chunk.len() as u64,
                    1,
                    sl as u64,
                );
                stage_test_step_fills(
                    target.0,
                    &manifest,
                    proto.as_ref(),
                    chunk,
                    &pos,
                    sl,
                    &prime_tokens[..end],
                    SamplingParams::default(),
                )
                .map_err(TestError::Invalid)?;
                target.0.run_program(&pprog, &vars).map_err(|e| TestError::Exec(e.to_string()))?;
                offset = end;
            }
        } else if let Some(dprog) = find_decode_program(&manifest, proto.as_ref()) {
            for (i, &tok) in prime_tokens.iter().enumerate() {
                let pos = i as i32;
                let sl = pos + 1;
                let vars = build_step_vars_for_program(&manifest, proto.as_ref(), Some(&dprog), 1, 1, sl as u64);
                stage_test_step_fills(
                    target.0,
                    &manifest,
                    proto.as_ref(),
                    &[tok],
                    &[pos],
                    sl,
                    &prime_tokens[..=i],
                    SamplingParams::default(),
                )
                .map_err(TestError::Invalid)?;
                target.0.run_program(&dprog, &vars).map_err(|e| TestError::Exec(e.to_string()))?;
            }
        }
    }

    stage_test_step_fills(
        target.0,
        &manifest,
        proto.as_ref(),
        stage_toks,
        positions,
        seq_len,
        full_history,
        SamplingParams::default(),
    )
    .map_err(TestError::Invalid)?;
    Ok(())
}

/// Builds a multi-step, multi-bucket var sequence for `check_eager_vs_graph_sequence_invariance`
/// exercising persistent KV/recurrent carry across steps AND `update_node` / bucket transitions.
fn build_eager_vs_graph_steps(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    decode_prog: &str,
    n_steps: usize,
) -> Vec<BTreeMap<String, u64>> {
    let n_steps = n_steps.max(2);
    let mut steps = Vec::with_capacity(n_steps);
    for s in 0..n_steps {
        let seq_len = (s + 1) as u64;
        let mut vars = build_step_vars_for_program(manifest, protocol, Some(decode_prog), 1, 1, seq_len);
        // Exercise distinct buckets for `MaxContext` (`UpdateNode` or `Bucket`) across steps
        // while keeping `bucket >= seq_len`.
        for (vname, vspec) in &manifest.vars {
            if vspec.role == Some(VarRole::MaxContext)
                && matches!(vspec.graph_mode, GraphMode::UpdateNode | GraphMode::Bucket)
                && vspec.buckets.len() >= 2
            {
                let valid_buckets: Vec<u64> = vspec.buckets.iter().copied().filter(|&b| b >= seq_len).collect();
                if valid_buckets.len() >= 2 {
                    let chosen = valid_buckets[s % valid_buckets.len()];
                    vars.insert(vname.clone(), chosen);
                }
            }
        }
        steps.push(vars);
    }
    steps
}

pub fn run_span(opts: TestSpanOpts) -> Result<i32, String> {
    let (ver_a, _mach_a) = load_verified_manifest(&opts.reference, opts.machine.as_deref(), &opts.gpu_ordinals)?;
    let (ver_b, _mach_b) = load_verified_manifest(&opts.cand, opts.machine.as_deref(), &opts.gpu_ordinals)?;
    let diff = diff_manifests(ver_a.manifest(), ver_b.manifest());

    if opts.static_only || opts.kernels.is_none() {
        let total_spans: usize = diff.programs.iter().map(|p| p.spans.len()).sum();
        let has_inconclusive =
            diff.frontier_mismatch || !diff.global_diffs.is_empty() || !diff.program_diffs.is_empty();
        let verdict = if has_inconclusive { "inconclusive" } else { "pass" };
        let flat_spans: Vec<serde_json::Value> = diff
            .programs
            .iter()
            .flat_map(|p| {
                p.spans.iter().map(move |s| {
                    serde_json::json!({
                        "program": p.program,
                        "a_range": [s.a_start, s.a_end],
                        "b_range": [s.b_start, s.b_end],
                        "a_ops": s.a_ops,
                        "b_ops": s.b_ops,
                        "frontier_match": s.frontier_match,
                    })
                })
            })
            .collect();
        let out = serde_json::json!({
            "pass": !has_inconclusive,
            "verdict": verdict,
            "spans": flat_spans,
            "mode": "static_span_diff",
            "ref": opts.reference.display().to_string(),
            "cand": opts.cand.display().to_string(),
            "total_spans": total_spans,
            "global_diffs": diff.global_diffs.len(),
            "program_diffs": diff.program_diffs.len(),
            "frontier_mismatch": diff.frontier_mismatch,
            "diff": diff,
        });
        println!("{}", format_json_output(&out, opts.json)?);
        return Ok(if has_inconclusive { 2 } else { 0 });
    }

    let kdir_a = opts.kernels.as_deref().expect("checked is_some");
    let kdir_b = opts.cand_kernels.as_deref().unwrap_or(kdir_a);

    // Phase 1: load reference engine `eng_a`, capture span pre-images / post-images / self-noise,
    // then DROP `eng_a` before allocating `eng_b` so single-GPU VRAM never OOMs.
    let (mut eng_a, tel_a) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.reference,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir: kdir_a,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: None,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: kaze_edge_mem::PinMode::PinAfterFill,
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
    let max_ctx_a = max_context_limit(&manifest_a, proto_a.as_ref());
    let max_ctx_b = max_context_limit(ver_b.manifest(), None);
    let shared_max_ctx = match (max_ctx_a, max_ctx_b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let can_prime = !is_var_prog
        && (find_prefill_program(&manifest_a, proto_a.as_ref()).is_some()
            || find_decode_program(&manifest_a, proto_a.as_ref()).is_some());

    let default_tok_count = if is_var_prog {
        4
    } else if can_prime {
        4 + fixed_k
    } else {
        fixed_k
    };
    let base_tokens = match opts.tokens.as_deref() {
        Some(csv) => kaze_edge_runtime::parse_i64_csv(csv)?,
        None => synthetic_test_tokens(default_tok_count, vocab_a),
    };
    if base_tokens.is_empty() {
        return Err("`--tokens` produced an empty token sequence".to_string());
    }

    let (prime_tokens, stage_toks, positions, seq_len, full_history) = plan_span_replay_inputs(
        is_var_prog,
        fixed_k,
        &base_tokens,
        max_total_tokens(&manifest_a, proto_a.as_ref()),
        shared_max_ctx,
        can_prime,
    );
    let max_ctx_needed = (positions.last().copied().unwrap_or(0) + 1).max(seq_len) as u64;
    let vars = build_step_vars_for_program(
        &manifest_a,
        proto_a.as_ref(),
        Some(&program),
        stage_toks.len() as u64,
        1,
        max_ctx_needed,
    );

    let cfg = SpanReplayConfig {
        program,
        vars,
        rel_l2_tol: opts.rel_l2_tol,
        cos_tol: opts.cos_tol,
        noise_multiplier: opts.noise_multiplier,
        measure_self_noise: !opts.no_self_noise,
    };

    // Run symmetric `setup` (reset + prefill priming + fill staging) before BOTH the
    // reference capture pass and the self-noise pass so decode spans execute at `pos > 0`.
    let mut target_a = EngineReplayTarget(&mut eng_a);
    let mut setup_a = |tgt: &mut EngineReplayTarget<'_>| -> Result<(), TestError> {
        setup_engine_for_span(tgt, &prime_tokens, &stage_toks, &positions, seq_len, &full_history)
    };
    let captured = capture_span_reference_with_setup(&mut target_a, ver_b.manifest(), &cfg, &mut setup_a)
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
            gpu_ordinals: opts.gpu_ordinals.clone(),
            kernels_dir: kdir_b,
            ram_budget: opts.ram_budget.as_deref(),
            nvme_dir: &opts.nvme_dir,
            expert_cache_mib: None,
            kv_resident: None,
            kv_backing_pages: None,
            weights_dir: opts.weights.as_deref(),
            draft_weights_dir: opts.draft_weights.as_deref(),
            weight_overlays: opts.weight_overlays.clone(),
            kew_cache_dir: opts.kew_cache.as_deref(),
            numa_node_override: None,
            cpu_threads_override: None,
            pin_mode: kaze_edge_mem::PinMode::PinAfterFill,
            pre_evict_cache: false,
        })?;
        eng_b.run_derive_programs(tel_b.derive_already_completed).map_err(|e| e.to_string())?;
        eng_b.run_init_programs().map_err(|e| e.to_string())?;
        let mut target_b = EngineReplayTarget(&mut eng_b);
        setup_engine_for_span(&mut target_b, &prime_tokens, &stage_toks, &positions, seq_len, &full_history)
            .map_err(|e| e.to_string())?;
        replay_span_candidate(&captured, &mut target_b).map_err(|e| e.to_string())?
    };

    if !report.inconclusive_reasons.is_empty() {
        for reason in &report.inconclusive_reasons {
            eprintln!("span replay inconclusive: {reason}");
        }
    }
    let code = report.exit_code();
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(code)
}

/// Optional sidecar file storing per-question prompts/teacher tokens for multi-prompt `test logits`.
const LOGITS_QUESTIONS_META_FILE: &str = "questions.json";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct QuestionRecordEntry {
    prefix: String,
    prompt_tokens: Vec<i64>,
    teacher_tokens: Vec<i64>,
    steps: usize,
}

fn load_questions_prompts(
    path: &Path,
    tokenizer: Option<&kaze_edge_serve::EdgeTokenizer>,
    chat_renderer: Option<&kaze_edge_serve::ChatRenderer>,
) -> Result<Vec<Vec<i64>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read questions `{}`: {e}", path.display()))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("questions file `{}` is empty", path.display()));
    }
    let parse_item = |val: &serde_json::Value| -> Result<Vec<i64>, String> {
        if let Some(s) = val.as_str() {
            return encode_prompt_tokens(tokenizer, chat_renderer, None, Some(s), false, None, false);
        }
        if let Some(arr) = val.get("tokens").and_then(|v| v.as_array()) {
            let toks: Vec<i64> = arr.iter().filter_map(|x| x.as_i64()).collect();
            if !toks.is_empty() {
                return Ok(toks);
            }
        }
        if let Some(p) =
            val.get("prompt").or_else(|| val.get("text")).or_else(|| val.get("question")).and_then(|v| v.as_str())
        {
            return encode_prompt_tokens(tokenizer, chat_renderer, None, Some(p), false, None, false);
        }
        Err(format!(
            "unsupported question entry in `{}` (expected string or object with `prompt`/`text`/`tokens`)",
            path.display()
        ))
    };

    if trimmed.starts_with('[') {
        let arr: Vec<serde_json::Value> = serde_json::from_str(trimmed)
            .map_err(|e| format!("parse questions JSON array `{}`: {e}", path.display()))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in &arr {
            out.push(parse_item(item)?);
        }
        if out.is_empty() {
            return Err(format!("questions file `{}` contains an empty JSON array", path.display()));
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.starts_with('{') || l.starts_with('"') {
            let val: serde_json::Value = serde_json::from_str(l)
                .map_err(|e| format!("parse JSONL question line in `{}`: {e}", path.display()))?;
            out.push(parse_item(&val)?);
        } else {
            out.push(encode_prompt_tokens(tokenizer, chat_renderer, None, Some(l), false, None, false)?);
        }
    }
    if out.is_empty() {
        return Err(format!("questions file `{}` produced no prompts", path.display()));
    }
    Ok(out)
}

pub fn run_logits_record(opts: TestLogitsRecordOpts) -> Result<i32, String> {
    let manifest_bytes =
        std::fs::read(&opts.manifest).map_err(|e| format!("read manifest `{}`: {e}", opts.manifest.display()))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);

    let (tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;
    let prompt_list: Vec<Vec<i64>> = if let Some(ref qpath) = opts.questions {
        load_questions_prompts(qpath, tokenizer.as_deref(), chat_renderer.as_deref())?
    } else {
        vec![encode_prompt_tokens(
            tokenizer.as_deref(),
            chat_renderer.as_deref(),
            opts.tokens.as_deref(),
            opts.prompt.as_deref(),
            false,
            None,
            false,
        )?]
    };
    let forced_decode = match opts.decode_tokens.as_deref() {
        Some(csv) => kaze_edge_runtime::parse_i64_csv(csv)?,
        None => Vec::new(),
    };

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: opts.capacity,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: kaze_edge_mem::PinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    let (recording, mut out, questions_meta) = if prompt_list.len() == 1 {
        let (rec, summary) = capture_logits_recording(
            &mut engine,
            Some(manifest_sha256),
            &prompt_list[0],
            &forced_decode,
            opts.steps,
            opts.logits_buffer.as_deref(),
            opts.seed,
        )?;
        (rec, summary, None)
    } else {
        let mut all_step_bytes = BTreeMap::new();
        let mut q_entries = Vec::with_capacity(prompt_list.len());
        let mut vocab_size = 0usize;
        let mut dtype = kaze_edge_manifest::DType::F32;
        for (qi, ptoks) in prompt_list.iter().enumerate() {
            engine.reset_sequence_state(false).map_err(|e| format!("reset before question {qi} failed: {e}"))?;
            let (rec_i, _) = capture_logits_recording(
                &mut engine,
                None,
                ptoks,
                &forced_decode,
                opts.steps,
                opts.logits_buffer.as_deref(),
                opts.seed,
            )?;
            vocab_size = rec_i.meta.vocab_size;
            dtype = rec_i.meta.dtype;
            let prefix = format!("q{qi}_");
            for (k, v) in rec_i.step_bytes {
                all_step_bytes.insert(format!("{prefix}{k}"), v);
            }
            q_entries.push(QuestionRecordEntry {
                prefix,
                prompt_tokens: ptoks.clone(),
                teacher_tokens: rec_i.meta.teacher_tokens,
                steps: opts.steps,
            });
        }
        let rec = LogitsRecording::new(
            engine.manifest().model.clone(),
            Some(manifest_sha256),
            prompt_list[0].clone(),
            q_entries.first().map_or_else(Vec::new, |q| q.teacher_tokens.clone()),
            vocab_size,
            dtype,
            all_step_bytes,
        )
        .map_err(|e| e.to_string())?;
        let summary = serde_json::json!({
            "pass": true,
            "status": "ok",
            "model": engine.manifest().model,
            "vocab_size": vocab_size,
            "dtype": dtype.to_string(),
            "prompts_recorded": q_entries.len(),
            "steps_recorded": rec.meta.steps.len(),
        });
        (rec, summary, Some(q_entries))
    };

    write_logits_recording(&opts.out, &recording).map_err(|e| e.to_string())?;
    if let Some(q_entries) = questions_meta {
        let qpath = opts.out.join(LOGITS_QUESTIONS_META_FILE);
        let qtext = serde_json::to_string_pretty(&q_entries).map_err(|e| e.to_string())?;
        std::fs::write(&qpath, qtext).map_err(|e| format!("write `{}`: {e}", qpath.display()))?;
    }

    out["pass"] = serde_json::json!(true);
    out["out"] = serde_json::json!(opts.out.display().to_string());
    println!("{}", format_json_output(&out, opts.json)?);
    Ok(0)
}

pub fn run_logits_check(opts: TestLogitsCheckOpts) -> Result<i32, String> {
    if opts.max_prompts == Some(0) {
        return Err("`--max-prompts` must be >= 1".to_string());
    }
    let thresholds = LogitsGateThresholds {
        cos_threshold: opts.cos_threshold,
        kl_threshold: opts.kl_threshold,
        max_kl_threshold: opts.max_kl_threshold,
        median_kl_threshold: opts.median_kl_threshold,
        max_regret_1: opts.max_regret_1,
    };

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
        let rep = if (opts.max_prompts.is_some() || opts.rows.is_some())
            && opts.ref_dir.join(LOGITS_RECORDING_META_FILE).is_file()
            && cand_dir.join(LOGITS_RECORDING_META_FILE).is_file()
        {
            let full_ref = read_logits_recording(&opts.ref_dir).map_err(|e| e.to_string())?;
            let full_cand = read_logits_recording(cand_dir).map_err(|e| e.to_string())?;
            let q_meta_path = opts.ref_dir.join(LOGITS_QUESTIONS_META_FILE);
            let allowed_prefixes: Option<Vec<String>> = if q_meta_path.is_file() {
                let qtext = std::fs::read_to_string(&q_meta_path)
                    .map_err(|e| format!("read `{}`: {e}", q_meta_path.display()))?;
                let mut q_entries: Vec<QuestionRecordEntry> =
                    serde_json::from_str(&qtext).map_err(|e| format!("parse `{}`: {e}", q_meta_path.display()))?;
                if let Some(max_p) = opts.max_prompts {
                    q_entries.truncate(max_p);
                }
                Some(q_entries.into_iter().map(|q| q.prefix).collect())
            } else {
                None
            };
            let keep_step = |key: &str| -> bool {
                let suffix = match &allowed_prefixes {
                    Some(prefixes) => {
                        let Some(matched) = prefixes.iter().find(|p| key.starts_with(p.as_str())) else {
                            return false;
                        };
                        &key[matched.len()..]
                    }
                    None => key,
                };
                match opts.rows {
                    Some(max_rows) => {
                        if let Some(rest) = suffix.strip_prefix("step_").and_then(|s| s.strip_suffix("_logits")) {
                            rest.parse::<usize>().is_ok_and(|idx| idx < max_rows)
                        } else {
                            true
                        }
                    }
                    None => true,
                }
            };
            let sub_ref_bytes: BTreeMap<String, Vec<u8>> =
                full_ref.step_bytes.into_iter().filter(|(k, _)| keep_step(k)).collect();
            let sub_cand_bytes: BTreeMap<String, Vec<u8>> =
                full_cand.step_bytes.into_iter().filter(|(k, _)| keep_step(k)).collect();
            let sub_ref = LogitsRecording::new(
                full_ref.meta.model,
                full_ref.meta.manifest_sha256,
                full_ref.meta.prompt_tokens,
                full_ref.meta.teacher_tokens,
                full_ref.meta.vocab_size,
                full_ref.meta.dtype,
                sub_ref_bytes,
            )
            .map_err(|e| e.to_string())?;
            let sub_cand = LogitsRecording::new(
                full_cand.meta.model,
                full_cand.meta.manifest_sha256,
                full_cand.meta.prompt_tokens,
                full_cand.meta.teacher_tokens,
                full_cand.meta.vocab_size,
                full_cand.meta.dtype,
                sub_cand_bytes,
            )
            .map_err(|e| e.to_string())?;
            kaze_edge_test::evaluate_e2e_logits_recordings_with_thresholds(&sub_ref, &sub_cand, thresholds)
                .map_err(|e| e.to_string())?
        } else {
            evaluate_e2e_logits_gate_with_thresholds(&opts.ref_dir, cand_dir, thresholds).map_err(|e| e.to_string())?
        };
        let pass = rep.pass;
        println!("{}", format_json_output(&rep, opts.json)?);
        return Ok(if pass { 0 } else { 1 });
    }

    // Live execution check against `--ref` (oracle `.npy`/`.bin` or `LogitsRecording`).
    let manifest_path = opts.manifest.as_deref().ok_or_else(|| {
        "provide either `--cand-dir <DIR>` or `--manifest <PATH> --kernels <DIR>` for live logits check".to_string()
    })?;
    let kernels_dir = opts
        .kernels
        .as_deref()
        .ok_or_else(|| "`--kernels <DIR>` is required for live `test logits check`".to_string())?;

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
        manifest_path,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: opts.capacity,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: kaze_edge_mem::PinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    let q_meta_path = opts.ref_dir.join(LOGITS_QUESTIONS_META_FILE);
    let rep = if q_meta_path.is_file() {
        let qtext =
            std::fs::read_to_string(&q_meta_path).map_err(|e| format!("read `{}`: {e}", q_meta_path.display()))?;
        let mut q_entries: Vec<QuestionRecordEntry> =
            serde_json::from_str(&qtext).map_err(|e| format!("parse `{}`: {e}", q_meta_path.display()))?;
        if let Some(max_p) = opts.max_prompts {
            q_entries.truncate(max_p);
        }
        let full_ref = read_logits_recording(&opts.ref_dir).map_err(|e| e.to_string())?;
        let mut sub_ref_bytes = BTreeMap::new();
        let mut cand_bytes = BTreeMap::new();
        let mut vocab_size = full_ref.meta.vocab_size;
        let mut dtype = full_ref.meta.dtype;
        for (qi, qe) in q_entries.iter().enumerate() {
            engine.reset_sequence_state(false).map_err(|e| format!("reset before question {qi} failed: {e}"))?;
            let eff_steps = opts.steps.unwrap_or(qe.steps);
            let eff_steps = opts.rows.map_or(eff_steps, |r| eff_steps.min(r));
            let (rec_i, _) = capture_logits_recording(
                &mut engine,
                None,
                &qe.prompt_tokens,
                &qe.teacher_tokens,
                eff_steps,
                opts.logits_buffer.as_deref(),
                opts.seed,
            )?;
            vocab_size = rec_i.meta.vocab_size;
            dtype = rec_i.meta.dtype;
            for (k, v) in rec_i.step_bytes {
                let full_key = format!("{}{k}", qe.prefix);
                if let Some(ref_raw) = full_ref.step_bytes.get(&full_key) {
                    sub_ref_bytes.insert(full_key.clone(), ref_raw.clone());
                    cand_bytes.insert(full_key, v);
                }
            }
        }
        let sub_ref = LogitsRecording::new(
            full_ref.meta.model.clone(),
            full_ref.meta.manifest_sha256.clone(),
            full_ref.meta.prompt_tokens.clone(),
            full_ref.meta.teacher_tokens.clone(),
            full_ref.meta.vocab_size,
            full_ref.meta.dtype,
            sub_ref_bytes,
        )
        .map_err(|e| e.to_string())?;
        let cand_rec = LogitsRecording::new(
            engine.manifest().model.clone(),
            None,
            full_ref.meta.prompt_tokens,
            full_ref.meta.teacher_tokens,
            vocab_size,
            dtype,
            cand_bytes,
        )
        .map_err(|e| e.to_string())?;
        kaze_edge_test::evaluate_e2e_logits_recordings_with_thresholds(&sub_ref, &cand_rec, thresholds)
            .map_err(|e| e.to_string())?
    } else {
        let (prompt_tokens, teacher_tokens, raw_steps) = resolve_logits_check_inputs(
            &opts.ref_dir,
            opts.tokens.as_deref(),
            opts.decode_tokens.as_deref(),
            opts.steps,
        )?;
        let steps = opts.rows.map_or(raw_steps, |r| raw_steps.min(r));
        let (recording, _) = capture_logits_recording(
            &mut engine,
            None,
            &prompt_tokens,
            &teacher_tokens,
            steps,
            opts.logits_buffer.as_deref(),
            opts.seed,
        )?;
        if opts.rows.is_some() && opts.ref_dir.join(LOGITS_RECORDING_META_FILE).is_file() {
            let full_ref = read_logits_recording(&opts.ref_dir).map_err(|e| e.to_string())?;
            let sub_ref_bytes: BTreeMap<String, Vec<u8>> = recording
                .step_bytes
                .keys()
                .filter_map(|k| full_ref.step_bytes.get(k).map(|v| (k.clone(), v.clone())))
                .collect();
            let sub_ref = LogitsRecording::new(
                full_ref.meta.model,
                full_ref.meta.manifest_sha256,
                full_ref.meta.prompt_tokens,
                full_ref.meta.teacher_tokens,
                full_ref.meta.vocab_size,
                full_ref.meta.dtype,
                sub_ref_bytes,
            )
            .map_err(|e| e.to_string())?;
            kaze_edge_test::evaluate_e2e_logits_recordings_with_thresholds(&sub_ref, &recording, thresholds)
                .map_err(|e| e.to_string())?
        } else {
            evaluate_e2e_logits_gate_in_memory_with_thresholds(&opts.ref_dir, &recording, thresholds)
                .map_err(|e| e.to_string())?
        }
    };

    let pass = rep.pass;
    println!("{}", format_json_output(&rep, opts.json)?);
    Ok(if pass { 0 } else { 1 })
}

pub fn run_invariants(opts: TestInvariantsOpts) -> Result<i32, String> {
    let mut report = InvariantsReport::default();

    // 1. Optional pure-CPU SpillCost admissibility diagnostic invariant (`--check-spill-admissibility` / `--check-all`).
    if opts.check_spill_admissibility {
        report.push(check_spill_cost_admissibility_invariant());
    }

    // 2. Optional standalone O_DIRECT zero-double-buffer SpillCost disk roundtrip.
    if opts.check_spill_odirect {
        match run_standalone_spill_cost_check(&opts.nvme_dir, opts.spill_mib) {
            Ok(v) => {
                let ok =
                    v["exact_match"].as_bool().unwrap_or(false) && v["zero_double_buffer"].as_bool().unwrap_or(false);
                report.push(InvariantResult {
                    id: "spill_cost_odirect_roundtrip".to_string(),
                    status: if ok { InvariantStatus::Pass } else { InvariantStatus::Fail },
                    detail: v.to_string(),
                    logits_metrics: None,
                    tensor_metrics: None,
                });
            }
            Err(e) => report.push(InvariantResult {
                id: "spill_cost_odirect_roundtrip".to_string(),
                status: InvariantStatus::Fail,
                detail: e,
                logits_metrics: None,
                tensor_metrics: None,
            }),
        }
    }

    // 3. Live GPU model invariants when `--manifest` and `--kernels` are supplied.
    // Emit explicit `Skipped` (`"skip"`) entries for canonical GPU invariants so exit_code() returns 2
    // instead of masking skipped GPU checks behind pure-CPU `spill_cost_admissibility`.
    let (Some(manifest_path), Some(kernels_dir)) = (opts.manifest.as_deref(), opts.kernels.as_deref()) else {
        let reason = "skipped: requires both `--manifest` and `--kernels`";
        if opts.check_chunk_prefill {
            report.push(InvariantResult::skipped("I1_chunk_invariance", reason));
        }
        report.push(InvariantResult::skipped("I2_program_equivalence", reason));
        report.push(InvariantResult::skipped("I3_graph_equivalence", reason));
        report.push(InvariantResult::skipped("I4_batch_isolation", reason));
        if opts.check_vmm_resize != Some(false) {
            report.push(InvariantResult::skipped("I5_vmm_elasticity", reason));
        }
        if opts.check_lru_eviction {
            report.push(InvariantResult::skipped("forced_lru_eviction_invariance", reason));
        }
        if opts.check_ram_budget_overflow {
            report.push(InvariantResult::skipped("ram_budget_overflow_invariance", reason));
        }

        let code = report.exit_code();
        println!("{}", format_json_output(&report, opts.json)?);
        return Ok(code);
    };

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
        manifest_path,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: None,
        kv_resident: None,
        kv_backing_pages: None,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: None,
        cpu_threads_override: None,
        pin_mode: kaze_edge_mem::PinMode::PinAfterFill,
        pre_evict_cache: false,
    })?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();
    let prefill_prog = find_prefill_program(&manifest, protocol.as_ref());
    let decode_prog = find_decode_program(&manifest, protocol.as_ref());
    let spec_prog = find_spec_decode_program(&manifest, protocol.as_ref());
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());

    let vocab = manifest_vocab_size(&manifest, protocol.as_ref(), &engine.resolved_calib).unwrap_or(1024);
    let page_tokens = kv_page_tokens(&manifest, protocol.as_ref()) as usize;
    let max_ctx = max_context_limit(&manifest, protocol.as_ref());
    let default_len = default_invariant_prompt_len(page_tokens, max_ctx);
    let prompt_tokens = match opts.tokens.as_deref() {
        Some(csv) => kaze_edge_runtime::parse_i64_csv(csv)?,
        None => synthetic_test_tokens(default_len, vocab),
    };
    if prompt_tokens.is_empty() {
        return Err("`--tokens` produced an empty token sequence".to_string());
    }

    // I1: Single-chunk == multi-chunk prefill invariance with chunk size `C >= max(page_size, 16)`.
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
                    true,
                )?;
                let chunk_c = select_invariant_chunk_size(single_chunk, page_tokens);
                let multi = run_prefill_chunks(
                    &mut engine,
                    &manifest,
                    protocol.as_ref(),
                    pprog,
                    lbuf,
                    &prompt_tokens,
                    chunk_c,
                    true,
                )?;
                report.push(check_prefill_chunk_invariance(dtype, &single, &multi, opts.cos_tol, opts.kl_tol));
            } else {
                report.push(InvariantResult::skipped(
                    "I1_chunk_invariance",
                    "requires at least 2 prompt tokens to compare single-chunk vs multi-chunk prefill",
                ));
            }
        } else {
            report.push(InvariantResult::not_applicable(
                "I1_chunk_invariance",
                "manifest lacks a prefill program or `fill: \"logits\"` buffer",
            ));
        }
    }

    // I2: Program equivalence (`prefill == decode`, plus `decode == spec_decode` when `spec_decode` writes logits).
    if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
        let dtype = manifest.buffers[lbuf].dtype;
        let mut owned_pairs: Vec<(&'static str, Vec<u8>, Vec<u8>)> = Vec::new();
        if let Some(ref pprog) = prefill_prog {
            let eq_len = prompt_tokens.len().min(8).min(max_ctx.unwrap_or(usize::MAX)).max(1);
            let eq_toks = &prompt_tokens[..eq_len];
            let pf_logits =
                run_prefill_chunks(&mut engine, &manifest, protocol.as_ref(), pprog, lbuf, eq_toks, eq_len, false)?;
            let dec_logits = run_multi_step_sequence_logits(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                None,
                dprog,
                lbuf,
                eq_toks,
                false,
            )?;
            owned_pairs.push(("prefill==decode", pf_logits, dec_logits));
        }
        if let Some(ref sprog) = spec_prog {
            let spec_writes_logits = program_written_buffers(&manifest, sprog, false).contains(lbuf);
            let spec_k = program_tokens_per_seq(&manifest, sprog);
            if spec_writes_logits && spec_k >= 2 && max_ctx.is_none_or(|mc| mc >= spec_k + 2) {
                let prime_len = 2usize;
                let total = prime_len + spec_k;
                let seq: Vec<i64> = (0..total).map(|i| prompt_tokens[i % prompt_tokens.len()]).collect();
                let dec_logits = run_multi_step_sequence_logits(
                    &mut engine,
                    &manifest,
                    protocol.as_ref(),
                    prefill_prog.as_deref(),
                    dprog,
                    lbuf,
                    &seq,
                    false,
                )?;
                let spec_logits = run_spec_decode_after_prefix(
                    &mut engine,
                    &manifest,
                    protocol.as_ref(),
                    prefill_prog.as_deref(),
                    dprog,
                    sprog,
                    lbuf,
                    &seq[..prime_len],
                    &seq[prime_len..],
                )?;
                owned_pairs.push(("decode==spec_decode", dec_logits, spec_logits));
            }
        }
        if owned_pairs.is_empty() {
            report.push(InvariantResult::not_applicable(
                "I2_program_equivalence",
                "manifest has only one logits-producing step program (no prefill==decode or decode==spec_decode pair)",
            ));
        } else {
            let pair_refs: Vec<(&str, &[u8], &[u8])> =
                owned_pairs.iter().map(|(lbl, a, b)| (*lbl, a.as_slice(), b.as_slice())).collect();
            report.push(check_program_equivalence_invariance(dtype, &pair_refs, opts.cos_tol, opts.kl_tol));
        }
    } else {
        report.push(InvariantResult::not_applicable(
            "I2_program_equivalence",
            "manifest lacks a decode program or `fill: \"logits\"` buffer",
        ));
    }

    // I3: Multi-step + multi-bucket Eager == CUDA Graph sequence equivalence.
    if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
        let dtype = manifest.buffers[lbuf].dtype;
        let n_steps = prompt_tokens.len().min(4).min(max_ctx.unwrap_or(usize::MAX)).max(2);
        let step_toks: Vec<i64> = (0..n_steps).map(|i| prompt_tokens[i % prompt_tokens.len()]).collect();
        let step_vars = build_eager_vs_graph_steps(&manifest, protocol.as_ref(), dprog, n_steps);
        let mut target = EngineReplayTarget(&mut engine);
        let res = check_eager_vs_graph_sequence_invariance(
            &mut target,
            dprog,
            &step_vars,
            lbuf,
            dtype,
            opts.cos_tol,
            opts.kl_tol,
            &mut |tgt, sidx| {
                let pos = sidx as i32;
                let seq_len = pos + 1;
                stage_test_step_fills(
                    tgt.0,
                    &manifest,
                    protocol.as_ref(),
                    &[step_toks[sidx]],
                    &[pos],
                    seq_len,
                    &step_toks[..=sidx],
                    SamplingParams::default(),
                )
                .map_err(TestError::Invalid)
            },
        )
        .map_err(|e| e.to_string())?;
        report.push(res);
    } else {
        report.push(InvariantResult::not_applicable(
            "I3_graph_equivalence",
            "manifest lacks a decode program or `fill: \"logits\"` buffer",
        ));
    }

    // I4: Batch isolation (`B = 2` batched decode matches two independent `B = 1` decodes per slot).
    if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
        let max_seqs = protocol
            .as_ref()
            .and_then(|p| p.decode.as_ref().map(|d| d.max_seqs))
            .or_else(|| manifest.programs.get(dprog).and_then(|p| p.step.as_ref()).map(|s| s.max_seqs))
            .unwrap_or(1);
        let logits_layout = protocol.as_ref().and_then(|p| p.logits_layout).unwrap_or(LogitsLayout::SingleRow);
        if max_seqs >= 2 && logits_layout != LogitsLayout::SingleRow {
            let dtype = manifest.buffers[lbuf].dtype;
            let seq_a = [prompt_tokens[0], prompt_tokens[1 % prompt_tokens.len()]];
            let seq_b = [
                (prompt_tokens[0] + 7).rem_euclid(vocab.max(2) as i64),
                (prompt_tokens[1 % prompt_tokens.len()] + 11).rem_euclid(vocab.max(2) as i64),
            ];
            let solo_a = run_multi_step_sequence_logits(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                None,
                dprog,
                lbuf,
                &seq_a,
                false,
            )?;
            let solo_b = run_multi_step_sequence_logits(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                None,
                dprog,
                lbuf,
                &seq_b,
                false,
            )?;

            engine.reset_sequence_state(false).map_err(|e| e.to_string())?;
            let mut batch_fill_plan = StepFillPlan::from_engine(&engine);
            let page_tokens = usize::try_from(kv_page_tokens(&manifest, protocol.as_ref())).unwrap_or(1).max(1);
            let has_page_table = batch_fill_plan.has_fill(Fill::PageTable);
            for step in 0..2usize {
                let pos = step as i32;
                let sl = pos + 1;
                let vars = build_step_vars_for_program(&manifest, protocol.as_ref(), Some(dprog), 2, 2, sl as u64);
                ensure_paged_backings_pinned_if_overflow(&mut engine, Some((sl as u64) * 2), None)?;
                let step_tokens = [seq_a[step], seq_b[step]];
                let step_positions = [pos, pos];
                let slots = [1i32, 2i32];
                let seq_lens = [sl, sl];
                let cu_seqlens = [0i32, 1, 2];
                let token_to_seq = [0i32, 1];
                let pages_per_seq = (sl as usize).div_ceil(page_tokens).max(1);
                let pt_a: Vec<u32> = if has_page_table { (0..pages_per_seq as u32).collect() } else { Vec::new() };
                let pt_b: Vec<u32> = if has_page_table {
                    (pages_per_seq as u32..(2 * pages_per_seq) as u32).collect()
                } else {
                    Vec::new()
                };
                let pt_slices_pair: [&[u32]; 2] = [&pt_a, &pt_b];
                let page_tables: &[&[u32]] = if has_page_table { &pt_slices_pair } else { &[] };
                let histories = [HistoryTail::from_full(&seq_a[..=step]), HistoryTail::from_full(&seq_b[..=step])];
                let samplings = [SamplingParams::default()];
                let ragged = RaggedBatchFills {
                    tokens: &step_tokens,
                    positions: &step_positions,
                    positions_3d: None,
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables,
                    line_tables: &slots,
                    token_to_seq: &token_to_seq,
                    histories: &histories,
                    samplings: &samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: None,
                };
                batch_fill_plan.stage_ragged_batch_async(&mut engine, &ragged)?;
                engine
                    .run_program(dprog, &vars)
                    .map_err(|e| format!("batch isolation decode step {step} failed: {e}"))?;
            }
            let mut batch_rows = vec![Vec::new(), Vec::new()];
            read_logits_rows_into(&manifest, &engine, lbuf, logits_layout, &[0, 1], &mut batch_rows)?;
            report.push(check_batch_isolation_invariance(
                dtype,
                &[("slot0", &solo_a, &batch_rows[0]), ("slot1", &solo_b, &batch_rows[1])],
                opts.cos_tol,
                opts.kl_tol,
            ));
        } else {
            report.push(InvariantResult::not_applicable(
                "I4_batch_isolation",
                format!("not applicable: decode max_seqs={max_seqs}, logits_layout={logits_layout:?} (requires B >= 2 with per-sequence logits)"),
            ));
        }
    } else {
        report.push(InvariantResult::not_applicable(
            "I4_batch_isolation",
            "manifest lacks a decode program or `fill: \"logits\"` buffer",
        ));
    }

    // 3c. Multi-step forced LRU eviction invariance (warm populated cache vs completely wiped cache).
    let mut cached_baseline_logits: Option<Vec<u8>> = None;
    let eviction_len = prompt_tokens.len().min(16).min(max_ctx.unwrap_or(usize::MAX)).max(1);
    let eviction_tokens = &prompt_tokens[..eviction_len];
    if opts.check_lru_eviction {
        if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
            let dtype = manifest.buffers[lbuf].dtype;
            // Prime expert cache with a full multi-token workload so warm vs cold exercises real evictions.
            let _ = run_multi_step_sequence_logits(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                prefill_prog.as_deref(),
                dprog,
                lbuf,
                eviction_tokens,
                true,
            )?;
            let warm = run_multi_step_sequence_logits(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                prefill_prog.as_deref(),
                dprog,
                lbuf,
                eviction_tokens,
                true,
            )?;
            let cold = run_multi_step_sequence_logits(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                prefill_prog.as_deref(),
                dprog,
                lbuf,
                eviction_tokens,
                false,
            )?;
            cached_baseline_logits = Some(cold.clone());
            report.push(check_forced_lru_eviction_invariance(dtype, &warm, &cold, opts.cos_tol, opts.kl_tol));
        } else {
            report.push(InvariantResult::not_applicable(
                "forced_lru_eviction_invariance",
                "manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        }
    }

    // 3d. Elastic VMM shrink/regrow invariance (`base_dev_ptr` + cache-preserving logits).
    if opts.check_vmm_resize != Some(false) {
        let explicitly_requested = opts.check_vmm_resize == Some(true);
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
                })
                .filter(|(sname, _)| engine.memory().is_state_vmm(sname));
            if let Some((sname, min_bytes)) = byte_pool_state {
                let dtype = manifest.buffers[lbuf].dtype;
                let cur_active = engine.memory().state(&sname).map_or(0, |s| s.active_bytes);
                let chunk_bytes = engine.memory().state_vmm_chunk_bytes(&sname).unwrap_or(1).max(1);
                let min_aligned = min_bytes.div_ceil(chunk_bytes).saturating_mul(chunk_bytes);
                let max_shrink_target = cur_active.saturating_sub(chunk_bytes);
                let half_aligned = (cur_active / 2 / chunk_bytes).saturating_mul(chunk_bytes);
                let shrink_target = half_aligned.min(max_shrink_target).max(min_aligned);
                if cur_active < min_aligned.saturating_add(chunk_bytes) || shrink_target >= cur_active {
                    let msg = format!(
                        "elastic state `{sname}` has < 1 VMM chunk of shrink headroom (active_bytes={cur_active}, min_bytes={min_bytes}, chunk_bytes={chunk_bytes})"
                    );
                    if explicitly_requested {
                        report.push(InvariantResult::skipped("I5_vmm_elasticity", msg));
                    } else {
                        report.push(InvariantResult::not_applicable("I5_vmm_elasticity", msg));
                    }
                } else {
                    // Populate the expert cache BEFORE baseline/shrink/regrow and preserve it across
                    // resize via `reset_sequence_state(true)` so tail-shrink survival is actually tested!
                    let _ = run_multi_step_sequence_logits(
                        &mut engine,
                        &manifest,
                        protocol.as_ref(),
                        prefill_prog.as_deref(),
                        dprog,
                        lbuf,
                        eviction_tokens,
                        true,
                    )?;
                    let mut target = EngineReplayTarget(&mut engine);
                    let res = check_vmm_resize_invariance(
                        &mut target,
                        &sname,
                        shrink_target,
                        &mut |tgt| {
                            run_multi_step_sequence_logits(
                                tgt.0,
                                &manifest,
                                protocol.as_ref(),
                                prefill_prog.as_deref(),
                                dprog,
                                lbuf,
                                eviction_tokens,
                                true,
                            )
                            .map_err(TestError::Invalid)
                        },
                        dtype,
                        opts.cos_tol,
                        opts.kl_tol,
                    )
                    .map_err(|e| e.to_string())?;
                    report.push(res);
                }
            } else if explicitly_requested {
                report.push(InvariantResult::skipped(
                    "I5_vmm_elasticity",
                    "manifest declares no elastic `vram_vmm` `byte_pool` state to shrink/regrow",
                ));
            } else {
                report.push(InvariantResult::not_applicable(
                    "I5_vmm_elasticity",
                    "not applicable: dense model manifest declares no elastic `vram_vmm` `byte_pool` state",
                ));
            }
        } else if explicitly_requested {
            report.push(InvariantResult::skipped(
                "I5_vmm_elasticity",
                "manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        } else {
            report.push(InvariantResult::not_applicable(
                "I5_vmm_elasticity",
                "not applicable: manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        }
    }

    // 3e. Optional `--ram-budget` NVMe overflow logits invariance (runs sequentially on one GPU).
    if opts.check_ram_budget_overflow {
        let has_overflowable = manifest.buffers.values().any(|b| b.overflow_arena.is_some());
        if let (Some(ref dprog), Some(ref lbuf)) = (&decode_prog, &logits_buf) {
            if !has_overflowable {
                let msg = "manifest declares no buffers with `overflow_arena`";
                if opts.ram_budget_overflow_explicit {
                    report.push(InvariantResult::skipped("ram_budget_overflow_invariance", msg));
                } else {
                    report.push(InvariantResult::not_applicable("ram_budget_overflow_invariance", msg));
                }
            } else {
                let dtype = manifest.buffers[lbuf].dtype;
                let first_logits = match cached_baseline_logits {
                    Some(v) => v,
                    None => run_multi_step_sequence_logits(
                        &mut engine,
                        &manifest,
                        protocol.as_ref(),
                        prefill_prog.as_deref(),
                        dprog,
                        lbuf,
                        eviction_tokens,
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
                    report.push(InvariantResult::skipped(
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
                    gpu_ordinals: opts.gpu_ordinals.clone(),
                    kernels_dir,
                    ram_budget: Some(second_budget.as_str()),
                    nvme_dir: &opts.nvme_dir,
                    expert_cache_mib: None,
                    kv_resident: None,
                    kv_backing_pages: None,
                    weights_dir: opts.weights.as_deref(),
                    draft_weights_dir: opts.draft_weights.as_deref(),
                    weight_overlays: opts.weight_overlays.clone(),
                    kew_cache_dir: opts.kew_cache.as_deref(),
                    numa_node_override: None,
                    cpu_threads_override: None,
                    pin_mode: kaze_edge_mem::PinMode::PinAfterFill,
                    pre_evict_cache: false,
                })?;
                let second_overflowed = !tel2.overflowed_buffers.is_empty();
                if first_overflowed == second_overflowed {
                    report.push(InvariantResult::skipped(
                        "ram_budget_overflow_invariance",
                        format!(
                            "could not produce both full-RAM and overflowed configurations (pass1_overflowed={first_overflowed}, pass2_overflowed={second_overflowed})"
                        ),
                    ));
                } else {
                    eng2.run_derive_programs(tel2.derive_already_completed)
                        .map_err(|e| format!("overflow derive failed: {e}"))?;
                    eng2.run_init_programs().map_err(|e| format!("overflow init failed: {e}"))?;
                    let second_logits = run_multi_step_sequence_logits(
                        &mut eng2,
                        &manifest,
                        protocol.as_ref(),
                        prefill_prog.as_deref(),
                        dprog,
                        lbuf,
                        eviction_tokens,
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
            report.push(InvariantResult::skipped(
                "ram_budget_overflow_invariance",
                "manifest lacks a decode program or `fill: \"logits\"` buffer",
            ));
        }
    }

    let code = report.exit_code();
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(code)
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_chunks(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prefill_prog: &str,
    logits_buf: &str,
    tokens: &[i64],
    chunk_size: usize,
    preserve_expert_cache: bool,
) -> Result<Vec<u8>, String> {
    engine.reset_sequence_state(preserve_expert_cache).map_err(|e| e.to_string())?;
    let max_chunk = max_total_tokens(manifest, protocol).unwrap_or(chunk_size.max(1));
    let eff_chunk = chunk_size.clamp(1, max_chunk);
    let mut offset = 0usize;
    let mut last_chunk_len = 1usize;
    while offset < tokens.len() {
        let end = (offset + eff_chunk).min(tokens.len());
        let slice = &tokens[offset..end];
        let positions: Vec<i32> = (offset..end).map(|p| p as i32).collect();
        let seq_len = end as i32;
        let vars =
            build_step_vars_for_program(manifest, protocol, Some(prefill_prog), slice.len() as u64, 1, seq_len as u64);
        stage_test_step_fills(
            engine,
            manifest,
            protocol,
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

/// Runs a multi-token sequence (prefill prefix if available + trailing decode step, or sequential
/// decode steps on decode-only manifests) returning final logits while honoring `preserve_expert_cache`.
#[allow(clippy::too_many_arguments)]
fn run_multi_step_sequence_logits(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prefill_prog: Option<&str>,
    decode_prog: &str,
    logits_buf: &str,
    tokens: &[i64],
    preserve_expert_cache: bool,
) -> Result<Vec<u8>, String> {
    if tokens.is_empty() {
        return Err("run_multi_step_sequence_logits received empty token slice".to_string());
    }
    engine.reset_sequence_state(preserve_expert_cache).map_err(|e| e.to_string())?;
    let mut history: Vec<i64> = Vec::with_capacity(tokens.len());

    if let (Some(pprog), true) = (prefill_prog, tokens.len() >= 2) {
        let prefix = &tokens[..tokens.len() - 1];
        let max_chunk = max_total_tokens(manifest, protocol).unwrap_or(prefix.len().max(1));
        let mut offset = 0usize;
        while offset < prefix.len() {
            let end = (offset + max_chunk).min(prefix.len());
            let slice = &prefix[offset..end];
            let positions: Vec<i32> = (offset..end).map(|p| p as i32).collect();
            let seq_len = end as i32;
            let vars =
                build_step_vars_for_program(manifest, protocol, Some(pprog), slice.len() as u64, 1, seq_len as u64);
            history.extend_from_slice(slice);
            stage_test_step_fills(
                engine,
                manifest,
                protocol,
                slice,
                &positions,
                seq_len,
                &history,
                SamplingParams::default(),
            )?;
            engine.run_program(pprog, &vars).map_err(|e| format!("invariant prefill `{pprog}` failed: {e}"))?;
            offset = end;
        }
        let last_tok = tokens[tokens.len() - 1];
        let pos = history.len() as i32;
        history.push(last_tok);
        let seq_len = history.len() as i32;
        let vars = build_step_vars_for_program(manifest, protocol, Some(decode_prog), 1, 1, seq_len as u64);
        stage_test_step_fills(
            engine,
            manifest,
            protocol,
            &[last_tok],
            &[pos],
            seq_len,
            &history,
            SamplingParams::default(),
        )?;
        engine.run_program(decode_prog, &vars).map_err(|e| format!("invariant decode `{decode_prog}` failed: {e}"))?;
    } else {
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = i as i32;
            history.push(tok);
            let seq_len = history.len() as i32;
            let vars = build_step_vars_for_program(manifest, protocol, Some(decode_prog), 1, 1, seq_len as u64);
            stage_test_step_fills(
                engine,
                manifest,
                protocol,
                &[tok],
                &[pos],
                seq_len,
                &history,
                SamplingParams::default(),
            )?;
            engine
                .run_program(decode_prog, &vars)
                .map_err(|e| format!("invariant decode `{decode_prog}` step {i} failed: {e}"))?;
        }
    }
    read_logits_last_row(manifest, engine, logits_buf, 1)
}

#[allow(clippy::too_many_arguments)]
fn run_spec_decode_after_prefix(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prefill_prog: Option<&str>,
    decode_prog: &str,
    spec_prog: &str,
    logits_buf: &str,
    prefix: &[i64],
    spec_tokens: &[i64],
) -> Result<Vec<u8>, String> {
    engine.reset_sequence_state(false).map_err(|e| e.to_string())?;
    let mut history: Vec<i64> = Vec::with_capacity(prefix.len() + spec_tokens.len());
    if !prefix.is_empty() {
        if let Some(pprog) = prefill_prog {
            let positions: Vec<i32> = (0..prefix.len()).map(|p| p as i32).collect();
            let seq_len = prefix.len() as i32;
            let vars =
                build_step_vars_for_program(manifest, protocol, Some(pprog), prefix.len() as u64, 1, seq_len as u64);
            history.extend_from_slice(prefix);
            stage_test_step_fills(
                engine,
                manifest,
                protocol,
                prefix,
                &positions,
                seq_len,
                &history,
                SamplingParams::default(),
            )?;
            engine.run_program(pprog, &vars).map_err(|e| format!("spec equiv prefill `{pprog}` failed: {e}"))?;
        } else {
            for (i, &tok) in prefix.iter().enumerate() {
                let pos = i as i32;
                history.push(tok);
                let sl = history.len() as i32;
                let vars = build_step_vars_for_program(manifest, protocol, Some(decode_prog), 1, 1, sl as u64);
                stage_test_step_fills(
                    engine,
                    manifest,
                    protocol,
                    &[tok],
                    &[pos],
                    sl,
                    &history,
                    SamplingParams::default(),
                )?;
                engine.run_program(decode_prog, &vars).map_err(|e| format!("spec equiv prefix decode failed: {e}"))?;
            }
        }
    }
    let base_pos = history.len();
    let positions: Vec<i32> = (base_pos..base_pos + spec_tokens.len()).map(|p| p as i32).collect();
    history.extend_from_slice(spec_tokens);
    let seq_len = (base_pos + 1) as i32;
    let max_ctx = history.len() as u64;
    let vars = build_step_vars_for_program(manifest, protocol, Some(spec_prog), spec_tokens.len() as u64, 1, max_ctx);
    stage_test_step_fills(
        engine,
        manifest,
        protocol,
        spec_tokens,
        &positions,
        seq_len,
        &history,
        SamplingParams::default(),
    )?;
    engine.run_program(spec_prog, &vars).map_err(|e| format!("spec equiv `{spec_prog}` failed: {e}"))?;
    read_logits_last_row(manifest, engine, logits_buf, spec_tokens.len())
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
            Some(csv) => kaze_edge_runtime::parse_i64_csv(csv)?,
            None => rec.meta.prompt_tokens,
        };
        let teacher = match decode_tokens_csv {
            Some(csv) => kaze_edge_runtime::parse_i64_csv(csv)?,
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
        prompt = kaze_edge_runtime::parse_i64_csv(csv)?;
    }
    if let Some(csv) = decode_tokens_csv {
        teacher = kaze_edge_runtime::parse_i64_csv(csv)?;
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

#[allow(clippy::too_many_arguments)]
fn capture_logits_recording(
    engine: &mut Engine,
    manifest_sha256: Option<String>,
    prompt_tokens: &[i64],
    forced_decode: &[i64],
    steps: usize,
    logits_buffer_override: Option<&str>,
    seed_override: Option<u64>,
) -> Result<(LogitsRecording, serde_json::Value), String> {
    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();
    let prefill_prog = find_prefill_program(&manifest, protocol.as_ref());
    let decode_prog = find_decode_program(&manifest, protocol.as_ref());
    let logits_buf = match logits_buffer_override {
        Some(name) => {
            if !manifest.buffers.contains_key(name) {
                return Err(format!("`--logits-buffer` `{name}` not found in manifest buffers"));
            }
            name.to_string()
        }
        None => find_logits_buffer(&manifest, protocol.as_ref())
            .ok_or_else(|| "manifest has no logits output buffer (`fill: \"logits\"`)".to_string())?,
    };
    let dtype = manifest.buffers[&logits_buf].dtype;

    let mut fill_plan = StepFillPlan::from_engine(engine);
    let ngram_width = fill_plan.ngram_width();
    let mut logits_scratch: Vec<u8> = Vec::new();
    let mut step_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut history: Vec<i64> = Vec::new();
    let mut teacher_used: Vec<i64> = Vec::new();
    let mut sampling = SamplingParams::default();
    if let Some(s) = seed_override {
        sampling.seed = s;
    }
    let mut rng = Rng::new(sampling.seed);
    let mut next_tok = forced_decode.first().copied().unwrap_or(prompt_tokens[0]);
    let mut vocab_size: usize;

    if let Some(ref pprog) = prefill_prog {
        let max_chunk = max_total_tokens(&manifest, protocol.as_ref()).unwrap_or(prompt_tokens.len().max(1));
        let mut offset = 0usize;
        let mut last_chunk_len = 1usize;
        while offset < prompt_tokens.len() {
            let end = (offset + max_chunk).min(prompt_tokens.len());
            let chunk = &prompt_tokens[offset..end];
            let positions: Vec<i32> = (offset..end).map(|i| i as i32).collect();
            let seq_len = end as i32;
            let vars = build_step_vars_for_program(
                &manifest,
                protocol.as_ref(),
                Some(pprog),
                chunk.len() as u64,
                1,
                seq_len as u64,
            );
            fill_plan.stage_async(
                engine,
                chunk,
                &positions,
                seq_len,
                1,
                chunk.len(),
                HistoryTail::tail_with_extra(&history, chunk, ngram_width),
                sampling,
            )?;
            history.extend_from_slice(chunk);
            engine.run_program(pprog, &vars).map_err(|e| format!("prefill `{pprog}` failed: {e}"))?;
            last_chunk_len = chunk.len();
            offset = end;
        }

        read_logits_last_row_into(&manifest, engine, &logits_buf, last_chunk_len, &mut logits_scratch)?;
        vocab_size = dtype_elems_for_bytes(dtype, logits_scratch.len() as u64);
        if forced_decode.is_empty() {
            next_tok = sample_logits(dtype, &logits_scratch, sampling, &mut rng)
                .map_err(|e| format!("prefill logits sampling failed: {e}"))? as i64;
        }
        step_bytes.insert("prefill_last_logits".to_string(), logits_scratch.clone());
    } else if let Some(ref dprog) = decode_prog {
        // Decode-only manifest — step every prompt token through `decode_prog` so KV /
        // recurrent state is genuinely populated before capturing decode steps.
        for (pidx, &ptok) in prompt_tokens.iter().enumerate() {
            let pos = pidx as i32;
            let seq_len = pos + 1;
            let vars = build_step_vars_for_program(&manifest, protocol.as_ref(), Some(dprog), 1, 1, seq_len as u64);
            fill_plan.stage_async(
                engine,
                &[ptok],
                &[pos],
                seq_len,
                1,
                1,
                HistoryTail::tail_with_extra(&history, &[ptok], ngram_width),
                sampling,
            )?;
            history.push(ptok);
            engine
                .run_program(dprog, &vars)
                .map_err(|e| format!("decode-only prompt `{dprog}` pos {pidx} failed: {e}"))?;
        }
        read_logits_last_row_into(&manifest, engine, &logits_buf, 1, &mut logits_scratch)?;
        vocab_size = dtype_elems_for_bytes(dtype, logits_scratch.len() as u64);
        if forced_decode.is_empty() {
            next_tok = sample_logits(dtype, &logits_scratch, sampling, &mut rng)
                .map_err(|e| format!("decode-only prompt logits sampling failed: {e}"))? as i64;
        }
        step_bytes.insert("prefill_last_logits".to_string(), logits_scratch.clone());
    } else {
        return Err("manifest has neither a `prefill` nor a `decode` program for logits recording".to_string());
    }

    if let Some(ref dprog) = decode_prog {
        for step in 0..steps {
            let tok = if step < forced_decode.len() { forced_decode[step] } else { next_tok };
            teacher_used.push(tok);
            let pos = history.len() as i32;
            let seq_len = pos + 1;
            let vars = build_step_vars_for_program(&manifest, protocol.as_ref(), Some(dprog), 1, 1, seq_len as u64);
            fill_plan.stage_async(
                engine,
                &[tok],
                &[pos],
                seq_len,
                1,
                1,
                HistoryTail::tail_with_extra(&history, &[tok], ngram_width),
                sampling,
            )?;
            history.push(tok);
            engine.run_program(dprog, &vars).map_err(|e| format!("decode `{dprog}` step {step} failed: {e}"))?;

            read_logits_last_row_into(&manifest, engine, &logits_buf, 1, &mut logits_scratch)?;
            vocab_size = dtype_elems_for_bytes(dtype, logits_scratch.len() as u64);
            if step + 1 >= forced_decode.len() {
                next_tok = sample_logits(dtype, &logits_scratch, sampling, &mut rng)
                    .map_err(|e| format!("decode step {step} logits sampling failed: {e}"))?
                    as i64;
            }
            step_bytes.insert(format!("step_{step}_logits"), logits_scratch.clone());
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
    use kaze_edge_manifest::DType;

    #[test]
    fn overflow_probe_budget_preserves_mandatory_ram_and_triggers_spill() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(select_overflow_probe_budget_bytes(0, 0, 16 * 1024 * 1024, 16 * 1024 * 1024), Some(8 * 1024 * 1024));
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 0, 19 * gib, 19 * gib), Some(16 * gib));
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 2 * gib, 19 * gib, 19 * gib), Some(18 * gib));
        let mib = 1024u64 * 1024;
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 2 * gib, 4 * mib, 4 * mib), Some(16 * gib));
        assert_eq!(select_overflow_probe_budget_bytes(16 * gib, 0, 0, 0), None);
    }

    #[test]
    fn invariant_prompt_len_crosses_two_kv_page_boundaries_and_span_primes_decode() {
        assert_eq!(default_invariant_prompt_len(1, Some(4096)), 39);
        assert_eq!(default_invariant_prompt_len(16, Some(4096)), 39);
        assert_eq!(default_invariant_prompt_len(64, Some(4096)), 135);
        assert_eq!(default_invariant_prompt_len(64, Some(100)), 100);
        assert!(select_invariant_chunk_size(39, 16) >= 16);
        assert!(select_invariant_chunk_size(39, 1) >= 16);
        assert!(select_invariant_chunk_size(135, 64) >= 64);

        // Decode span priming splits `[10, 20, 30, 40, 50]` -> prime `[10, 20, 30, 40]`, decode `[50]` at pos=4, seq_len=5.
        let (prime, stage, pos, sl, hist) =
            plan_span_replay_inputs(false, 1, &[10, 20, 30, 40, 50], None, Some(128), true);
        assert_eq!(prime, vec![10, 20, 30, 40]);
        assert_eq!(stage, vec![50]);
        assert_eq!(pos, vec![4]);
        assert_eq!(sl, 5);
        assert_eq!(hist, vec![10, 20, 30, 40, 50]);

        // Spec decode (K=4) span priming uses `seq_len = prime_len + 1`.
        let (prime_s, stage_s, pos_s, sl_s, _) =
            plan_span_replay_inputs(false, 4, &[1, 2, 3, 4, 5, 6, 7, 8], None, Some(128), true);
        assert_eq!(prime_s, vec![1, 2, 3, 4]);
        assert_eq!(stage_s, vec![5, 6, 7, 8]);
        assert_eq!(pos_s, vec![4, 5, 6, 7]);
        assert_eq!(sl_s, 5);
    }

    #[test]
    fn resolve_logits_check_inputs_propagates_recording_corruption_instead_of_falling_through() {
        let dir = std::env::temp_dir().join(format!("kaze-edge-cli-logits-rec-test-{}", std::process::id()));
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

        let (prompt, teacher, steps) = resolve_logits_check_inputs(&dir, None, None, None).expect("valid recording");
        assert_eq!(prompt, vec![10, 20]);
        assert_eq!(teacher, vec![30]);
        assert_eq!(steps, 1);

        let step_file = dir.join(&rec.meta.steps[0].file);
        std::fs::write(&step_file, [0u8; 16]).expect("tamper payload");
        let err = resolve_logits_check_inputs(&dir, None, None, None).unwrap_err();
        assert!(!err.contains("pass `--tokens`"), "must propagate recording corruption, got: {err}");

        std::fs::write(dir.join(LOGITS_RECORDING_META_FILE), "{ not valid json").expect("corrupt json");
        let err_json = resolve_logits_check_inputs(&dir, None, None, None).unwrap_err();
        assert!(!err_json.contains("pass `--tokens`"), "must propagate JSON corruption, got: {err_json}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sub_byte_dtype_elems_for_bytes_builds_and_checks_logits_recordings() {
        let dir = std::env::temp_dir().join(format!("kaze-edge-cli-logits-subbyte-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        // 4 packed bytes = 8 elements for 4-bit dtypes (`Fp4E2m1`, `I4`, `U4`).
        let packed = vec![0x31u8, 0x52, 0x74, 0x60];
        for dt in [DType::Fp4E2m1, DType::I4, DType::U4] {
            let sub_dir = dir.join(dt.to_string());
            std::fs::create_dir_all(&sub_dir).expect("mkdir dtype");
            let vocab_size = dtype_elems_for_bytes(dt, packed.len() as u64);
            assert_eq!(vocab_size, 8);
            let mut step_bytes = BTreeMap::new();
            step_bytes.insert("prefill_last_logits".to_string(), packed.clone());
            step_bytes.insert("step_0_logits".to_string(), packed.clone());
            let rec =
                LogitsRecording::new("test-subbyte".to_string(), None, vec![1, 2], vec![3], vocab_size, dt, step_bytes)
                    .expect("build sub-byte LogitsRecording");
            write_logits_recording(&sub_dir, &rec).expect("write sub-byte recording");
            let gate = evaluate_e2e_logits_gate_in_memory_with_thresholds(
                &sub_dir,
                &rec,
                LogitsGateThresholds::new(0.999, 1e-4),
            )
            .expect("evaluate identical sub-byte recording");
            assert!(gate.pass, "identical sub-byte recording must pass logits gate for {dt}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
