//! `kaze-edge bench`: workload.toml throughput benchmarking with per-scenario 4-engine
//! `StepTelemetry` (`GPU / PCIe DMA / CPU / NVMe`) and optional thermal-prewarmed palindromic
//! ABBA `--compare <CAND_MANIFEST>` comparison.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use kaze_edge_exec::{Engine, StepTelemetry};
use kaze_edge_manifest::{CalibRole, Manifest, Protocol, VarRole};
use kaze_edge_serve::EdgeTokenizer;
use kaze_edge_test::{compute_median, compute_percentile};
use serde::Deserialize;

use crate::config::CliPinMode;
use kaze_edge_runtime::{
    build_engine_from_verified, build_step_vars_for_program, calib_name_for_role, encode_prompt_tokens,
    find_auxiliary_draft_program, find_decode_program, find_device_output_tokens_buffer, find_logits_buffer,
    find_prefill_program, find_spec_decode_program, find_spec_decode_programs, format_json_output, kv_page_tokens,
    load_tokenizer_and_chat, load_verified_manifest, manifest_vocab_size, max_context_limit, max_total_tokens,
    program_tokens_per_seq, read_int_buffer, read_logits_last_row_into, read_proc_rss_hwm_mib, round2, round3,
    run_engine_spill_cost_check, ElasticCliVmmController, EngineLoadOpts, HistoryTail, LoadTelemetry, SpecDecodeStep,
    StepFillPlan,
};
use kaze_edge_runtime::{sample_logits_with_scratch, Rng, SamplerScratch, SamplingContext, SamplingParams};

#[derive(Clone)]
pub struct BenchOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub workload: PathBuf,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
    pub preserve_expert_cache: bool,
    pub context_override: Option<u64>,
    pub numa_node: Option<i32>,
    pub cpu_threads: Option<usize>,
    pub pin_mode: CliPinMode,
    pub pre_evict_cache: bool,
    pub test_spill_cost: bool,
    pub warmup: usize,
    pub iters: usize,
    pub out: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub tokens: Option<String>,
    pub prompt: Option<String>,
    pub synthetic_verify: bool,
    pub compare: Option<PathBuf>,
    pub compare_kernels: Option<PathBuf>,
    pub compare_weights: Option<PathBuf>,
    pub compare_draft_weights: Option<PathBuf>,
    pub compare_kew_cache: Option<PathBuf>,
    pub compare_ram_budget: Option<String>,
    pub compare_workload: Option<PathBuf>,
    pub no_prewarm: bool,
    pub abba_rounds: usize,
    pub screen_first: bool,
    pub screen_min_delta_pct: f64,
    pub fail_on_dropped: bool,
    pub watchdog_secs: Option<u64>,
    pub json: bool,
}

fn default_scenario_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ScenarioPhase {
    Prefill,
    Decode,
    SpecDecode,
}

impl ScenarioPhase {
    fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::SpecDecode => "spec_decode",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum ScenarioTokensField {
    RowCount(u64),
    TokenIds(Vec<i64>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioSpec {
    name: String,
    phase: ScenarioPhase,
    #[serde(default)]
    rows: Option<u64>,
    #[serde(default)]
    tokens: Option<ScenarioTokensField>,
    #[serde(default)]
    seqs: Option<u64>,
    #[serde(default)]
    context: Option<u64>,
    #[serde(default = "default_scenario_weight")]
    weight: f64,
    #[serde(default)]
    warmup: Option<usize>,
    #[serde(default)]
    iters: Option<usize>,
    #[serde(default)]
    prompt: Option<String>,
}

impl ScenarioSpec {
    fn requested_rows(&self) -> Option<u64> {
        let tok_rows = match self.tokens {
            Some(ScenarioTokensField::RowCount(r)) => Some(r),
            _ => None,
        };
        self.rows.or(tok_rows).map(|r| r.max(1))
    }

    fn declared_seqs(&self) -> u64 {
        self.seqs.unwrap_or(1).max(1)
    }

    fn declared_context(&self) -> u64 {
        if self.phase == ScenarioPhase::Prefill {
            let rows = self.requested_rows().unwrap_or(1);
            self.context.map(|c| c.max(rows)).unwrap_or(rows)
        } else {
            self.context.unwrap_or(16).max(1)
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkloadFile {
    scenarios: Vec<ScenarioSpec>,
}

#[derive(Clone, Copy)]
struct BenchSide<'a> {
    manifest: &'a Path,
    kernels: &'a Path,
    weights: Option<&'a Path>,
    draft_weights: Option<&'a Path>,
    weight_overlays: &'a [(String, PathBuf)],
    kew_cache: Option<&'a Path>,
    ram_budget: Option<&'a str>,
    scenarios: &'a [ScenarioSpec],
}

#[derive(Debug, Clone)]
struct ScenarioRun {
    name: String,
    phase: String,
    program: String,
    rows: u64,
    total_rows: u64,
    seqs: u64,
    chunks: u64,
    context: u64,
    weight: f64,
    median_us: f64,
    p95_us: f64,
    spread_pct: f64,
    cv_pct: f64,
    tokens_per_sec: f64,
    mean_accepted_tokens: Option<f64>,
    verify_tok_s: Option<f64>,
    effective_tok_s: Option<f64>,
    synthetic_verify: bool,
    /// Unrounded paired telemetry snapshot from the median-latency iteration.
    telemetry_raw: StepTelemetry,
    /// Display-rounded telemetry derived from `telemetry_raw` (GB/s computed before rounding).
    telemetry_median: StepTelemetry,
    graph_captures: u64,
    node_updates: u64,
    dma_bytes_transferred: u64,
    nvme_bytes_read: u64,
    nvme_unique_sectors: u64,
    /// Live `vram_vmm` active MiB mapped to the KV state for this scenario.
    vmm_kv_mib: f64,
    /// Live `vram_vmm` active MiB mapped to `expert_cache` (`BytePool`) for this scenario.
    vmm_expert_mib: f64,
    /// Active Q0.16 offload policy `frac_q16` in effect for this scenario.
    offload_frac_q16: u32,
    /// Whether this scenario's `context` or `seqs` was clamped below the workload declaration.
    clamped_or_dropped: bool,
}

/// Checks whether `scenarios` are ordered monotonically non-decreasing in `context * seqs`.
/// Returns `Some((idx, prev_name, prev_footprint, cur_name, cur_footprint))` on the first inversion.
fn find_non_monotonic_scenario_pair(scenarios: &[ScenarioSpec]) -> Option<(usize, String, u64, String, u64)> {
    let mut prev: Option<(String, u64)> = None;
    for (idx, sc) in scenarios.iter().enumerate() {
        let name = sc.name.clone();
        let fp = sc.declared_context().saturating_mul(sc.declared_seqs());
        if let Some((ref pname, pfp)) = prev {
            if fp < pfp {
                return Some((idx, pname.clone(), pfp, name, fp));
            }
        }
        prev = Some((name, fp));
    }
    None
}

/// Computes palindromic half-pair sign agreement across completed ABBA passes
/// (`(A0, B0)`, `(B1, A1)`, ...). Returns `true` iff at least 2 complete `(ref, cand)` pairs
/// exist and EVERY pair has the same strict sign (`cand > ref` or `cand < ref`).
fn compute_consistent_pairs(pass_scores: &[(&str, f64)]) -> bool {
    let mut diffs = Vec::new();
    for pair in pass_scores.chunks_exact(2) {
        let (l0, s0) = pair[0];
        let (l1, s1) = pair[1];
        let diff = match (l0, l1) {
            ("ref", "cand") => s1 - s0,
            ("cand", "ref") => s0 - s1,
            _ => return false,
        };
        if !diff.is_finite() {
            return false;
        }
        diffs.push(diff);
    }
    if diffs.len() < 2 {
        return false;
    }
    diffs.iter().all(|&d| d > 0.0) || diffs.iter().all(|&d| d < 0.0)
}

fn check_watchdog(start: std::time::Instant, watchdog_secs: Option<u64>, context: &str) -> Result<(), String> {
    if let Some(limit) = watchdog_secs {
        let elapsed = start.elapsed().as_secs();
        if elapsed >= limit {
            return Err(format!("bench watchdog expired after {elapsed}s (limit {limit}s) during {context}"));
        }
    }
    Ok(())
}

fn parse_and_validate_workload_str(raw: &str, label: &str) -> Result<Vec<ScenarioSpec>, String> {
    let workload: WorkloadFile = toml::from_str(raw).map_err(|e| format!("invalid workload `{label}`: {e}"))?;
    if workload.scenarios.is_empty() {
        return Err(format!("workload `{label}` `[[scenarios]]` array is empty"));
    }

    // Validate scenario names, weights, and bounds up front (fail closed before allocating GPU arenas).
    let mut seen_names = BTreeSet::new();
    for (idx, sc) in workload.scenarios.iter().enumerate() {
        if sc.name.trim().is_empty() {
            return Err(format!("bench scenario #{idx} in `{label}` has empty `name`"));
        }
        if !seen_names.insert(sc.name.as_str()) {
            return Err(format!("workload `{label}` contains duplicate scenario name `{}`", sc.name));
        }
        if !sc.weight.is_finite() || sc.weight < 0.0 {
            return Err(format!("bench scenario `{}` in `{label}` has invalid weight {}", sc.name, sc.weight));
        }
        if sc.seqs == Some(0) {
            return Err(format!("bench scenario `{}` in `{label}` has invalid `seqs = 0`", sc.name));
        }
        if sc.rows == Some(0) {
            return Err(format!("bench scenario `{}` in `{label}` has invalid `rows = 0`", sc.name));
        }
        if sc.context == Some(0) {
            return Err(format!("bench scenario `{}` in `{label}` has invalid `context = 0`", sc.name));
        }
        if sc.iters == Some(0) {
            return Err(format!("bench scenario `{}` in `{label}` has invalid `iters = 0`", sc.name));
        }
        if let Some(ScenarioTokensField::TokenIds(ref ids)) = sc.tokens {
            if ids.is_empty() {
                return Err(format!("bench scenario `{}` in `{label}` has empty `tokens` array", sc.name));
            }
        }
    }
    if let Some((idx, prev_name, prev_fp, cur_name, cur_fp)) = find_non_monotonic_scenario_pair(&workload.scenarios) {
        eprintln!(
            "warning: workload `{label}` is not monotonically non-decreasing in `context * seqs` at scenario #{idx} (`{prev_name}`={prev_fp} -> `{cur_name}`={cur_fp}); mid-pass VMM/expert-cache churn may distort measurements",
        );
    }
    Ok(workload.scenarios)
}

fn load_and_validate_workload(path: &Path) -> Result<Vec<ScenarioSpec>, String> {
    let workload_text =
        std::fs::read_to_string(path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    parse_and_validate_workload_str(&workload_text, &path.display().to_string())
}

pub fn run(opts: BenchOpts) -> Result<i32, String> {
    let bench_start = std::time::Instant::now();
    let scenarios = load_and_validate_workload(&opts.workload)?;

    if let Some(ref cand_manifest) = opts.compare {
        if opts.abba_rounds == 0 {
            return Err("`--abba-rounds` must be >= 1".to_string());
        }
        let cand_scenarios = match opts.compare_workload.as_deref() {
            Some(cw) => Some(load_and_validate_workload(cw)?),
            None => None,
        };
        let (report, has_dropped) = run_compare_abba(
            &opts,
            bench_start,
            &scenarios,
            cand_manifest,
            cand_scenarios.as_deref().unwrap_or(&scenarios),
        )?;
        emit_report(opts.out.as_deref(), &report, opts.json)?;
        return Ok(if opts.fail_on_dropped && has_dropped { 1 } else { 0 });
    }

    let side = BenchSide {
        manifest: &opts.manifest,
        kernels: &opts.kernels,
        weights: opts.weights.as_deref(),
        draft_weights: opts.draft_weights.as_deref(),
        weight_overlays: &opts.weight_overlays,
        kew_cache: opts.kew_cache.as_deref(),
        ram_budget: opts.ram_budget.as_deref(),
        scenarios: &scenarios,
    };
    let (report, has_dropped) = run_single_manifest(&opts, bench_start, side)?;
    emit_report(opts.out.as_deref(), &report, opts.json)?;
    Ok(if opts.fail_on_dropped && has_dropped { 1 } else { 0 })
}

fn emit_report(out_path: Option<&Path>, report: &serde_json::Value, compact_json: bool) -> Result<(), String> {
    let text = format_json_output(report, compact_json)?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(path, &text).map_err(|e| format!("write `{}`: {e}", path.display()))?;
    }
    println!("{text}");
    Ok(())
}

/// Shared benchmark engine initializer used by single-manifest and ABBA comparison passes.
fn init_bench_engine(opts: &BenchOpts, side: BenchSide<'_>) -> Result<(Engine, LoadTelemetry), String> {
    let (verified, machine) = load_verified_manifest(side.manifest, opts.machine.as_deref(), &opts.gpu_ordinals)?;
    let proto = Protocol::check_with_machine(&verified, machine.as_ref()).ok();
    let effective_kv_backing =
        compute_effective_kv_backing(opts, side.ram_budget, verified.manifest(), proto.as_ref(), side.scenarios);

    let (mut engine, mut load_tel) = build_engine_from_verified(
        verified,
        machine,
        &EngineLoadOpts {
            manifest_path: side.manifest,
            machine_path: opts.machine.as_deref(),
            gpu: opts.gpu,
            gpu_ordinals: opts.gpu_ordinals.clone(),
            kernels_dir: side.kernels,
            ram_budget: side.ram_budget,
            nvme_dir: &opts.nvme_dir,
            expert_cache_mib: opts.expert_cache_mib,
            kv_resident: opts.kv_resident,
            kv_backing_pages: effective_kv_backing,
            weights_dir: side.weights,
            draft_weights_dir: side.draft_weights,
            weight_overlays: side.weight_overlays.to_vec(),
            kew_cache_dir: side.kew_cache,
            numa_node_override: opts.numa_node,
            cpu_threads_override: opts.cpu_threads,
            pin_mode: opts.pin_mode.to_mem_pin_mode(),
            pre_evict_cache: opts.pre_evict_cache,
        },
    )?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| e.to_string())?;
    engine.run_init_programs().map_err(|e| e.to_string())?;
    load_tel.refresh_post_derive(&engine);
    Ok((engine, load_tel))
}

/// Enforces exact scenario-name set equality plus exact `(weight, context, seqs)` equality
/// across reference and candidate workloads fail-closed (zero silent drops).
fn validate_compare_workloads(ref_scenarios: &[ScenarioSpec], cand_scenarios: &[ScenarioSpec]) -> Result<(), String> {
    let ref_map: BTreeMap<&str, &ScenarioSpec> = ref_scenarios.iter().map(|sc| (sc.name.as_str(), sc)).collect();
    let cand_map: BTreeMap<&str, &ScenarioSpec> = cand_scenarios.iter().map(|sc| (sc.name.as_str(), sc)).collect();

    let missing_in_cand: Vec<&str> = ref_map.keys().filter(|k| !cand_map.contains_key(*k)).copied().collect();
    let extra_in_cand: Vec<&str> = cand_map.keys().filter(|k| !ref_map.contains_key(*k)).copied().collect();
    if !missing_in_cand.is_empty() || !extra_in_cand.is_empty() {
        return Err(format!(
            "scenario set mismatch between reference and candidate workloads for `--compare` (missing in candidate: [{}], extra in candidate: [{}])",
            missing_in_cand.join(", "),
            extra_in_cand.join(", ")
        ));
    }
    if ref_map.is_empty() {
        return Err("no scenarios in reference and candidate workloads for `--compare`".to_string());
    }

    for (name, rsc) in &ref_map {
        let csc = cand_map[name];
        if (rsc.weight - csc.weight).abs() > 1e-6 {
            return Err(format!(
                "scenario `{name}` weight mismatch between reference ({}) and candidate ({}) workloads",
                rsc.weight, csc.weight
            ));
        }
        let rctx = rsc.declared_context();
        let cctx = csc.declared_context();
        if rctx != cctx {
            return Err(format!(
                "scenario `{name}` context mismatch between reference ({rctx}) and candidate ({cctx}) workloads"
            ));
        }
        let rseqs = rsc.declared_seqs();
        let cseqs = csc.declared_seqs();
        if rseqs != cseqs {
            return Err(format!(
                "scenario `{name}` seqs mismatch between reference ({rseqs}) and candidate ({cseqs}) workloads"
            ));
        }
    }
    Ok(())
}

/// Emits strictly palindromic `A, B, B, A` blocks per round (`rounds = 1 -> A, B, B, A`,
/// `rounds = 2 -> A, B, B, A, A, B, B, A`), guaranteeing exact linear-drift position balance.
fn build_abba_schedule<T: Copy>(rounds: usize, ref_side: T, cand_side: T) -> Vec<(&'static str, T)> {
    let rounds = rounds.clamp(1, 4);
    let mut seq = Vec::with_capacity(rounds * 4);
    for _ in 0..rounds {
        seq.push(("ref", ref_side));
        seq.push(("cand", cand_side));
        seq.push(("cand", cand_side));
        seq.push(("ref", ref_side));
    }
    seq
}

/// Computes `(spread_pct, cv_pct)` over a latency/metric slice (`(max-min)/median * 100`,
/// sample `stddev/mean * 100`).
fn compute_spread_and_cv_pct(values: &[f64]) -> (f64, f64) {
    if values.len() < 2 {
        return (0.0, 0.0);
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &v in values {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        sum += v;
    }
    let med = compute_median(values);
    let spread_pct = if med > 0.0 { ((max_v - min_v) / med) * 100.0 } else { 0.0 };
    let n = values.len() as f64;
    let mean = sum / n;
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    let cv_pct = if mean > 0.0 { (var.sqrt() / mean) * 100.0 } else { 0.0 };
    (spread_pct, cv_pct)
}

/// Computes `(mean_accepted_tokens, verify_tok_s, effective_tok_s)` for `spec_decode`.
fn compute_spec_throughput(block_k: u64, seqs: u64, median_us: f64, accepted_counts: &[usize]) -> (f64, f64, f64) {
    let mean_acc = if accepted_counts.is_empty() {
        1.0
    } else {
        (accepted_counts.iter().sum::<usize>() as f64) / (accepted_counts.len() as f64)
    };
    let verify_tok_s = if median_us > 0.0 { (block_k.saturating_mul(seqs) as f64) / (median_us * 1e-6) } else { 0.0 };
    let effective_tok_s = if median_us > 0.0 { (mean_acc * (seqs as f64)) / (median_us * 1e-6) } else { 0.0 };
    (mean_acc, verify_tok_s, effective_tok_s)
}

/// Plans `(prefill_rows, prefix_len, eff_ctx)` for a `prefill` scenario:
/// when `context > prefill_rows`, `prefix_len = eff_ctx - prefill_rows` is pre-populated before
/// timing the tail chunk at `offset = prefix_len..eff_ctx` (`max_context = eff_ctx`).
fn plan_prefill_window(rows: u64, context: u64, max_context_var: Option<u64>) -> (u64, u64, u64) {
    let rows = rows.max(1);
    let prefill_rows = max_context_var.map_or(rows, |mc| rows.min(mc.max(1)));
    let eff_ctx = max_context_var.map_or(context.max(prefill_rows), |mc| context.min(mc.max(1)).max(prefill_rows));
    let prefix_len = eff_ctx.saturating_sub(prefill_rows);
    (prefill_rows, prefix_len, eff_ctx)
}

/// Runs symmetrically prewarmed palindromic ABBA comparison (`rounds * [A, B, B, A]`), safely
/// dropping each engine between passes so full multi-layer models never exceed single-GPU VRAM.
/// Supports `--screen-first` Round-1 early stop (reusing passes 0 & 1 seamlessly on pass),
/// palindromic pair sign agreement (`consistent_pairs`), `--fail-on-dropped`, and `--watchdog-secs`.
fn run_compare_abba(
    opts: &BenchOpts,
    bench_start: std::time::Instant,
    ref_scenarios: &[ScenarioSpec],
    cand_manifest: &Path,
    cand_scenarios: &[ScenarioSpec],
) -> Result<(serde_json::Value, bool), String> {
    // Fail closed on scenario set, weight, context, or seqs mismatches before loading any GPU engine.
    validate_compare_workloads(ref_scenarios, cand_scenarios)?;
    let ref_side = BenchSide {
        manifest: opts.manifest.as_path(),
        kernels: opts.kernels.as_path(),
        weights: opts.weights.as_deref(),
        draft_weights: opts.draft_weights.as_deref(),
        weight_overlays: &opts.weight_overlays,
        kew_cache: opts.kew_cache.as_deref(),
        ram_budget: opts.ram_budget.as_deref(),
        scenarios: ref_scenarios,
    };
    let cand_side = BenchSide {
        manifest: cand_manifest,
        kernels: opts.compare_kernels.as_deref().unwrap_or(opts.kernels.as_path()),
        weights: opts.compare_weights.as_deref(),
        draft_weights: opts.compare_draft_weights.as_deref(),
        weight_overlays: &opts.weight_overlays,
        kew_cache: opts.compare_kew_cache.as_deref(),
        ram_budget: opts.compare_ram_budget.as_deref(),
        scenarios: cand_scenarios,
    };
    let rounds = opts.abba_rounds.clamp(1, 4);
    let schedule = build_abba_schedule(rounds, ref_side, cand_side);
    // Symmetric prewarm on EVERY pass; if `--no-prewarm`, enforce >= 2 warmup iters per scenario.
    let do_prewarm = !opts.no_prewarm;
    let min_warmup = if opts.no_prewarm { 2 } else { 0 };

    let mut ref_runs: BTreeMap<String, Vec<ScenarioRun>> = BTreeMap::new();
    let mut cand_runs: BTreeMap<String, Vec<ScenarioRun>> = BTreeMap::new();
    let mut ref_load_tels: Vec<LoadTelemetry> = Vec::new();
    let mut cand_load_tels: Vec<LoadTelemetry> = Vec::new();
    let mut ref_model = String::new();
    let mut cand_model = String::new();
    let mut pass_summaries = Vec::new();
    let mut pass_scores: Vec<(&'static str, f64)> = Vec::new();
    let mut screen_rejected = false;

    for (idx, &(side_label, side)) in schedule.iter().enumerate() {
        check_watchdog(bench_start, opts.watchdog_secs, &format!("ABBA pass {idx} ({side_label})"))?;
        let (model_name, sc_runs, weighted_score, load_tel) =
            measure_manifest_scenarios(opts, bench_start, side, do_prewarm, min_warmup)?;
        if side_label == "ref" {
            ref_model = model_name.clone();
            ref_load_tels.push(load_tel);
            for sr in &sc_runs {
                ref_runs.entry(sr.name.clone()).or_default().push(sr.clone());
            }
        } else {
            cand_model = model_name.clone();
            cand_load_tels.push(load_tel);
            for sr in &sc_runs {
                cand_runs.entry(sr.name.clone()).or_default().push(sr.clone());
            }
        }
        pass_scores.push((side_label, weighted_score));
        pass_summaries.push(serde_json::json!({
            "pass": idx,
            "side": side_label,
            "model": model_name,
            "weighted_score": round3(weighted_score),
        }));

        // Round-1 early screen after [A0, B0]: stop early when delta_pct < screen_min_delta_pct,
        // otherwise seamlessly reuse [A0, B0] and continue with [B1, A1, ...].
        if opts.screen_first && idx == 1 {
            let ref0 = pass_scores[0].1;
            let cand0 = pass_scores[1].1;
            let r1_delta_pct = if ref0 > 0.0 { ((cand0 / ref0) - 1.0) * 100.0 } else { f64::NEG_INFINITY };
            if !r1_delta_pct.is_finite() || r1_delta_pct < opts.screen_min_delta_pct {
                screen_rejected = true;
                break;
            }
        }
    }

    let mut comparisons = Vec::new();
    let mut ref_log_sum = 0.0f64;
    let mut cand_log_sum = 0.0f64;
    let mut weight_total = 0.0f64;

    // Preserve monotonic `workload.toml` scenario ordering instead of alphabetical `BTreeMap` order.
    for sc in ref_scenarios {
        let name = sc.name.as_str();
        let Some(r_list) = ref_runs.get(name) else {
            return Err(format!("internal ABBA mismatch: scenario `{name}` missing from reference runs"));
        };
        let Some(c_list) = cand_runs.get(name) else {
            return Err(format!("internal ABBA mismatch: scenario `{name}` missing from candidate runs"));
        };
        let ref_pass_us: Vec<f64> = r_list.iter().map(|s| s.median_us).collect();
        let cand_pass_us: Vec<f64> = c_list.iter().map(|s| s.median_us).collect();
        let ref_p95_us = compute_median(&r_list.iter().map(|s| s.p95_us).collect::<Vec<_>>());
        let cand_p95_us = compute_median(&c_list.iter().map(|s| s.p95_us).collect::<Vec<_>>());
        let ref_med_us = compute_median(&ref_pass_us);
        let cand_med_us = compute_median(&cand_pass_us);
        let (ref_spread_pct, ref_cv_pct) = compute_spread_and_cv_pct(&ref_pass_us);
        let (cand_spread_pct, cand_cv_pct) = compute_spread_and_cv_pct(&cand_pass_us);
        let ref_vmm_kv_mib = compute_median(&r_list.iter().map(|s| s.vmm_kv_mib).collect::<Vec<_>>());
        let cand_vmm_kv_mib = compute_median(&c_list.iter().map(|s| s.vmm_kv_mib).collect::<Vec<_>>());
        let ref_vmm_expert_mib = compute_median(&r_list.iter().map(|s| s.vmm_expert_mib).collect::<Vec<_>>());
        let cand_vmm_expert_mib = compute_median(&c_list.iter().map(|s| s.vmm_expert_mib).collect::<Vec<_>>());
        let ref_offload_frac_q16 = r_list.first().map_or(65_536, |s| s.offload_frac_q16);
        let cand_offload_frac_q16 = c_list.first().map_or(65_536, |s| s.offload_frac_q16);

        let ref_first = r_list.first();
        let cand_first = c_list.first();

        let ref_mean_acc: Option<f64> = if ref_first.is_some_and(|s| s.phase == "spec_decode") {
            let accs: Vec<f64> = r_list.iter().filter_map(|s| s.mean_accepted_tokens).collect();
            Some(if accs.is_empty() { 1.0 } else { compute_median(&accs) })
        } else {
            None
        };
        let cand_mean_acc: Option<f64> = if cand_first.is_some_and(|s| s.phase == "spec_decode") {
            let accs: Vec<f64> = c_list.iter().filter_map(|s| s.mean_accepted_tokens).collect();
            Some(if accs.is_empty() { 1.0 } else { compute_median(&accs) })
        } else {
            None
        };

        let ref_seqs = ref_first.map_or(1, |s| s.seqs) as f64;
        let cand_seqs = cand_first.map_or(1, |s| s.seqs) as f64;
        let ref_rows = ref_first.map_or(1, |s| s.total_rows) as f64;
        let cand_rows = cand_first.map_or(1, |s| s.total_rows) as f64;

        // Effective tok/s: for `spec_decode`, use real `mean_accepted_tokens * seqs / median_s`
        // (NEVER raw `K * seqs / median_s`).
        let ref_eff_tokens = ref_mean_acc.map_or(ref_rows, |ma| ma * ref_seqs);
        let cand_eff_tokens = cand_mean_acc.map_or(cand_rows, |ma| ma * cand_seqs);
        let ref_tps = if ref_med_us > 0.0 { ref_eff_tokens / (ref_med_us * 1e-6) } else { 0.0 };
        let cand_tps = if cand_med_us > 0.0 { cand_eff_tokens / (cand_med_us * 1e-6) } else { 0.0 };
        let speedup = if ref_tps > 0.0 { cand_tps / ref_tps } else { 0.0 };
        let w = cand_first.or(ref_first).map_or(1.0, |s| s.weight);
        if ref_tps > 0.0 && cand_tps > 0.0 && w > 0.0 {
            ref_log_sum += w * ref_tps.ln();
            cand_log_sum += w * cand_tps.ln();
            weight_total += w;
        }
        let ref_tel =
            select_median_telemetry(&ref_pass_us, &r_list.iter().map(|s| s.telemetry_raw.clone()).collect::<Vec<_>>())
                .1;
        let cand_tel =
            select_median_telemetry(&cand_pass_us, &c_list.iter().map(|s| s.telemetry_raw.clone()).collect::<Vec<_>>())
                .1;
        let geom = cand_first.or(ref_first);
        let mut entry = serde_json::json!({
            "name": name,
            "phase": geom.map_or("decode", |s| s.phase.as_str()),
            "rows": geom.map_or(1, |s| s.rows),
            "total_rows": geom.map_or(1, |s| s.total_rows),
            "seqs": geom.map_or(1, |s| s.seqs),
            "chunks": geom.map_or(1, |s| s.chunks),
            "context": geom.map_or(1, |s| s.context),
            "weight": w,
            "ref_median_ms": round3(ref_med_us / 1e3),
            "cand_median_ms": round3(cand_med_us / 1e3),
            "ref_p95_ms": round3(ref_p95_us / 1e3),
            "cand_p95_ms": round3(cand_p95_us / 1e3),
            "ref_tok_s": round2(ref_tps),
            "cand_tok_s": round2(cand_tps),
            "ref_spread_pct": round2(ref_spread_pct),
            "ref_cv_pct": round2(ref_cv_pct),
            "cand_spread_pct": round2(cand_spread_pct),
            "cand_cv_pct": round2(cand_cv_pct),
            "ref_vmm_kv_mib": round2(ref_vmm_kv_mib),
            "cand_vmm_kv_mib": round2(cand_vmm_kv_mib),
            "ref_vmm_expert_mib": round2(ref_vmm_expert_mib),
            "cand_vmm_expert_mib": round2(cand_vmm_expert_mib),
            "ref_offload_frac_q16": ref_offload_frac_q16,
            "cand_offload_frac_q16": cand_offload_frac_q16,
            "speedup": round3(speedup),
            "delta_pct": round2((speedup - 1.0) * 100.0),
            "ref_telemetry": ref_tel,
            "cand_telemetry": cand_tel,
        });
        if let Some(rma) = ref_mean_acc {
            let ref_verify = if ref_med_us > 0.0 { ref_rows / (ref_med_us * 1e-6) } else { 0.0 };
            entry["ref_mean_accepted_tokens"] = serde_json::json!(round3(rma));
            entry["ref_verify_tok_s"] = serde_json::json!(round2(ref_verify));
            entry["ref_effective_tok_s"] = serde_json::json!(round2(ref_tps));
        }
        if let Some(cma) = cand_mean_acc {
            let cand_verify = if cand_med_us > 0.0 { cand_rows / (cand_med_us * 1e-6) } else { 0.0 };
            entry["cand_mean_accepted_tokens"] = serde_json::json!(round3(cma));
            entry["cand_verify_tok_s"] = serde_json::json!(round2(cand_verify));
            entry["cand_effective_tok_s"] = serde_json::json!(round2(cand_tps));
        }
        if let (Some(rf), Some(cf)) = (ref_first, cand_first) {
            if rf.phase != cf.phase || rf.rows != cf.rows || rf.total_rows != cf.total_rows {
                entry["ref_phase"] = serde_json::json!(rf.phase);
                entry["ref_rows"] = serde_json::json!(rf.rows);
                entry["ref_total_rows"] = serde_json::json!(rf.total_rows);
            }
            if rf.context != cf.context {
                entry["ref_context"] = serde_json::json!(rf.context);
            }
            if rf.seqs != cf.seqs {
                entry["ref_seqs"] = serde_json::json!(rf.seqs);
            }
            if rf.chunks != cf.chunks {
                entry["ref_chunks"] = serde_json::json!(rf.chunks);
            }
        }
        comparisons.push(entry);
    }

    let ref_score = if weight_total > 0.0 { (ref_log_sum / weight_total).exp() } else { 0.0 };
    let cand_score = if weight_total > 0.0 { (cand_log_sum / weight_total).exp() } else { 0.0 };
    let overall_speedup = if ref_score > 0.0 { cand_score / ref_score } else { 0.0 };
    let delta_pct = round2((overall_speedup - 1.0) * 100.0);
    let consistent_pairs = !screen_rejected && compute_consistent_pairs(&pass_scores);
    let ref_load_ms = compute_median(&ref_load_tels.iter().map(|t| t.total_ms).collect::<Vec<_>>());
    let cand_load_ms = compute_median(&cand_load_tels.iter().map(|t| t.total_ms).collect::<Vec<_>>());
    let ref_vram_static_mib = compute_median(&ref_load_tels.iter().map(|t| t.vram_static_mib).collect::<Vec<_>>());
    let cand_vram_static_mib = compute_median(&cand_load_tels.iter().map(|t| t.vram_static_mib).collect::<Vec<_>>());
    let ref_rss_mib = compute_median(&ref_load_tels.iter().map(|t| t.rss_mib).collect::<Vec<_>>());
    let cand_rss_mib = compute_median(&cand_load_tels.iter().map(|t| t.rss_mib).collect::<Vec<_>>());

    let summarize_side = |runs_map: &BTreeMap<String, Vec<ScenarioRun>>,
                          weighted: f64,
                          vram_static_mib: f64,
                          rss_mib: f64,
                          load_ms: f64| {
        let mut eff_ctx = 0u64;
        let mut eff_seqs = 0u64;
        let mut dropped = 0u64;
        for list in runs_map.values() {
            if let Some(first) = list.first() {
                eff_ctx = eff_ctx.max(first.context);
                eff_seqs = eff_seqs.max(first.seqs);
                if list.iter().any(|s| s.clamped_or_dropped) {
                    dropped += 1;
                }
            }
        }
        serde_json::json!({
            "weighted": round3(weighted),
            "effective_context": eff_ctx,
            "effective_seqs": eff_seqs,
            "dropped": dropped,
            "vram_static_mib": round2(vram_static_mib),
            "rss_mib": round2(rss_mib),
            "load_ms": round2(load_ms),
        })
    };

    let ref_summary = summarize_side(&ref_runs, ref_score, ref_vram_static_mib, ref_rss_mib, ref_load_ms);
    let cand_summary = summarize_side(&cand_runs, cand_score, cand_vram_static_mib, cand_rss_mib, cand_load_ms);
    let has_dropped =
        ref_summary["dropped"].as_u64().unwrap_or(0) > 0 || cand_summary["dropped"].as_u64().unwrap_or(0) > 0;
    let status = if opts.fail_on_dropped && has_dropped { "dropped_scenarios" } else { "ok" };

    Ok((
        serde_json::json!({
            "pass": !(opts.fail_on_dropped && has_dropped),
            "status": status,
            "mode": "abba_compare",
            "screen_rejected": screen_rejected,
            "consistent_pairs": consistent_pairs,
            "delta_pct": delta_pct,
            "ref": ref_summary,
            "cand": cand_summary,
            "abba_rounds": rounds,
            "abba_passes": pass_summaries.len(),
            "ref_manifest": opts.manifest.display().to_string(),
            "cand_manifest": cand_manifest.display().to_string(),
            "ref_model": ref_model,
            "cand_model": cand_model,
            "ref_load_stats": aggregate_load_stats(&ref_load_tels),
            "cand_load_stats": aggregate_load_stats(&cand_load_tels),
            "overall_speedup": round3(overall_speedup),
            "passes": pass_summaries,
            "scenarios": comparisons,
        }),
        has_dropped,
    ))
}

fn aggregate_load_stats(samples: &[LoadTelemetry]) -> serde_json::Value {
    let Some(first) = samples.first() else {
        return serde_json::json!({});
    };
    let med = |f: fn(&LoadTelemetry) -> f64| -> f64 { compute_median(&samples.iter().map(f).collect::<Vec<_>>()) };
    serde_json::json!({
        "format": first.format,
        "pin_mode": first.pin_mode,
        "buffers_loaded": first.buffers_loaded,
        "kew_buffers_loaded": first.kew_buffers_loaded,
        "derive_already_completed": first.derive_already_completed,
        "overflowed_buffers": first.overflowed_buffers,
        "read_ms": round2(med(|t| t.read_ms)),
        "pin_ms": round2(med(|t| t.pin_ms)),
        "h2d_ms": round2(med(|t| t.h2d_ms)),
        "alloc_ms": round2(med(|t| t.alloc_ms)),
        "init_ms": round2(med(|t| t.init_ms)),
        "total_ms": round2(med(|t| t.total_ms)),
        "vram_static_mib": round2(med(|t| t.vram_static_mib)),
        "vram_vmm_mib": round2(med(|t| t.vram_vmm_mib)),
        "host_pinned_mib": round2(med(|t| t.host_pinned_mib)),
        "host_unpinned_anon_mib": round2(med(|t| t.host_unpinned_anon_mib)),
        "host_file_mmap_mib": round2(med(|t| t.host_file_mmap_mib)),
        "host_mapped_mib": round2(med(|t| t.host_mapped_mib)),
        "rss_mib": round2(med(|t| t.rss_mib)),
        "hwm_mib": round2(med(|t| t.hwm_mib)),
    })
}

fn run_single_manifest(
    opts: &BenchOpts,
    bench_start: std::time::Instant,
    side: BenchSide<'_>,
) -> Result<(serde_json::Value, bool), String> {
    let (mut engine, load_tel) = init_bench_engine(opts, side)?;
    let manifest = engine.manifest().clone();
    let mut vmm_ctrl =
        ElasticCliVmmController::try_from_engine(&engine, opts.kv_resident.is_some(), opts.preserve_expert_cache);

    let (sc_runs, weighted_score) =
        execute_scenarios(&mut engine, &mut vmm_ctrl, opts, bench_start, side.weights, side.scenarios, 0)?;

    let spill_json = if opts.test_spill_cost {
        Some(run_engine_spill_cost_check(&manifest, &mut engine, &opts.nvme_dir)?)
    } else {
        None
    };
    let (rss_now_mib, hwm_now_mib) = read_proc_rss_hwm_mib();
    let st = engine.stats();

    let kv_res_pages = calib_name_for_role(&manifest, engine.protocol(), CalibRole::KvResidentPages)
        .and_then(|k| engine.resolved_calib.get(k))
        .and_then(|c| c.as_u64());
    let kv_back_pages = calib_name_for_role(&manifest, engine.protocol(), CalibRole::KvBackingPages)
        .and_then(|k| engine.resolved_calib.get(k))
        .and_then(|c| c.as_u64());

    let results: Vec<serde_json::Value> = sc_runs
        .iter()
        .map(|s| {
            let mut obj = serde_json::json!({
                "name": s.name,
                "phase": s.phase,
                "program": s.program,
                "rows": s.rows,
                "total_rows": s.total_rows,
                "seqs": s.seqs,
                "chunks": s.chunks,
                "context": s.context,
                "weight": s.weight,
                "median_us": round2(s.median_us),
                "median_ms": round3(s.median_us / 1e3),
                "p95_us": round2(s.p95_us),
                "p95_ms": round3(s.p95_us / 1e3),
                "spread_pct": round2(s.spread_pct),
                "cv_pct": round2(s.cv_pct),
                "tokens_per_sec": round2(s.tokens_per_sec),
                "telemetry": s.telemetry_median,
                "graph_captures": s.graph_captures,
                "node_updates": s.node_updates,
                "dma_bytes_transferred": s.dma_bytes_transferred,
                "nvme_bytes_read": s.nvme_bytes_read,
                "nvme_unique_sectors": s.nvme_unique_sectors,
                "vmm_kv_mib": round2(s.vmm_kv_mib),
                "vmm_expert_mib": round2(s.vmm_expert_mib),
                "offload_frac_q16": s.offload_frac_q16,
            });
            if let Some(ma) = s.mean_accepted_tokens {
                obj["mean_accepted_tokens"] = serde_json::json!(round3(ma));
            }
            if let Some(vt) = s.verify_tok_s {
                obj["verify_tok_s"] = serde_json::json!(round2(vt));
            }
            if let Some(et) = s.effective_tok_s {
                obj["effective_tok_s"] = serde_json::json!(round2(et));
            }
            if s.phase == "spec_decode" {
                obj["synthetic_verify"] = serde_json::json!(s.synthetic_verify);
            }
            obj
        })
        .collect();

    let dropped_count = sc_runs.iter().filter(|s| s.clamped_or_dropped).count() as u64;
    let has_dropped = dropped_count > 0;
    let mut report = serde_json::json!({
        "pass": !(opts.fail_on_dropped && has_dropped),
        "status": if opts.fail_on_dropped && has_dropped { "dropped_scenarios" } else { "ok" },
        "dropped": dropped_count,
        "model": manifest.model,
        "numa_node": engine.gpu_numa_node,
        "ram_budget": opts.ram_budget,
        "kv_resident_pages": kv_res_pages,
        "kv_backing_pages": kv_back_pages,
        "load_ms": load_tel.total_ms,
        "load_stats": {
            "format": load_tel.format,
            "pin_mode": load_tel.pin_mode,
            "buffers_loaded": load_tel.buffers_loaded,
            "kew_buffers_loaded": load_tel.kew_buffers_loaded,
            "derive_already_completed": load_tel.derive_already_completed,
            "overflowed_buffers": load_tel.overflowed_buffers,
            "read_ms": load_tel.read_ms,
            "pin_ms": load_tel.pin_ms,
            "h2d_ms": load_tel.h2d_ms,
            "alloc_ms": load_tel.alloc_ms,
            "init_ms": load_tel.init_ms,
            "total_ms": load_tel.total_ms,
            "vram_static_mib": load_tel.vram_static_mib,
            "vram_vmm_mib": load_tel.vram_vmm_mib,
            "host_pinned_mib": load_tel.host_pinned_mib,
            "host_unpinned_anon_mib": load_tel.host_unpinned_anon_mib,
            "host_file_mmap_mib": load_tel.host_file_mmap_mib,
            "host_mapped_mib": load_tel.host_mapped_mib,
            "rss_mib": round2(rss_now_mib.max(load_tel.rss_mib)),
            "hwm_mib": round2(hwm_now_mib.max(load_tel.hwm_mib)),
        },
        "graph_captures": st.graph_captures,
        "graph_launches": st.graph_launches,
        "host_func_calls": st.host_func_calls,
        "node_updates": st.node_updates,
        "worker_dispatches": st.worker_dispatches,
        "dma_bytes_transferred": st.dma_bytes_transferred,
        "nvme_bytes_read": st.nvme_bytes_read,
        "nvme_unique_sectors": st.nvme_unique_sectors,
        "weighted_score": round3(weighted_score),
        "scenarios": results,
    });
    if let Some(sp) = spill_json {
        report["spill_cost"] = sp;
    }
    Ok((report, has_dropped))
}

fn measure_manifest_scenarios(
    opts: &BenchOpts,
    bench_start: std::time::Instant,
    side: BenchSide<'_>,
    do_prewarm: bool,
    min_warmup: usize,
) -> Result<(String, Vec<ScenarioRun>, f64, LoadTelemetry), String> {
    let (mut engine, mut load_tel) = init_bench_engine(opts, side)?;
    // Construct `ElasticCliVmmController` ONCE right after startup so thermal prewarm never shifts
    // `kv_initial_bytes` before formal scenario measurement.
    let mut vmm_ctrl =
        ElasticCliVmmController::try_from_engine(&engine, opts.kv_resident.is_some(), opts.preserve_expert_cache);
    if do_prewarm {
        if let Some(first_sc) = side.scenarios.first() {
            // Strip per-scenario `warmup`/`iters` overrides so thermal prewarm always stays brief.
            let mut prewarm_sc = first_sc.clone();
            prewarm_sc.warmup = None;
            prewarm_sc.iters = None;
            let prewarm_opts = BenchOpts {
                test_spill_cost: false,
                warmup: opts.warmup.clamp(1, 3),
                iters: 2,
                out: None,
                compare: None,
                compare_kernels: None,
                compare_weights: None,
                compare_draft_weights: None,
                compare_kew_cache: None,
                compare_ram_budget: None,
                compare_workload: None,
                no_prewarm: true,
                abba_rounds: 1,
                screen_first: false,
                ..opts.clone()
            };
            let _ = execute_scenarios(
                &mut engine,
                &mut vmm_ctrl,
                &prewarm_opts,
                bench_start,
                side.weights,
                std::slice::from_ref(&prewarm_sc),
                0,
            )?;
            engine
                .reset_sequence_state(false)
                .map_err(|e| format!("reset_sequence_state after thermal prewarm failed: {e}"))?;
        }
    }
    let model = engine.manifest().model.clone();
    let (runs, score) =
        execute_scenarios(&mut engine, &mut vmm_ctrl, opts, bench_start, side.weights, side.scenarios, min_warmup)?;
    // Sample live instantaneous `VmRSS` BEFORE dropping `engine` so ABBA side-by-side host RSS is
    // isolated per side (unlike monotonic process-wide `VmHWM`).
    let (rss_live_mib, hwm_live_mib) = read_proc_rss_hwm_mib();
    load_tel.rss_mib = round2(rss_live_mib.max(load_tel.rss_mib));
    load_tel.hwm_mib = round2(hwm_live_mib.max(load_tel.hwm_mib));
    Ok((model, runs, score, load_tel))
}

/// Computes `(pos_start, seq_len, eff_ctx)` for one decode / `spec_decode` benchmark step,
/// guaranteeing `pos_start + eff_rows_per_seq <= eff_ctx` and `seq_len <= max_context_var`
/// across every warmup and timed iteration.
fn decode_step_window(
    context: u64,
    max_context_var: Option<u64>,
    eff_rows_per_seq: u64,
    total_steps: usize,
    step_idx: usize,
) -> (u64, u64, u64) {
    let eff_rows = eff_rows_per_seq.max(1);
    let eff_ctx = match max_context_var {
        Some(mc) => context.min(mc).max(eff_rows.min(mc)),
        None => context.max(eff_rows),
    };
    let max_start = eff_ctx.saturating_sub(eff_rows);
    let steps = (total_steps as u64).max(1);
    let idx = step_idx as u64;
    let pos_start = if steps <= max_start.saturating_add(1) {
        // Start just below `eff_ctx` so the final timed iteration finishes right at `eff_ctx`.
        let base_start = eff_ctx.saturating_sub(eff_rows.saturating_add(steps - 1));
        base_start.saturating_add(idx)
    } else {
        // When `warmup + iters` exceeds the available context window, wrap cleanly within `[0, max_start]`.
        idx % max_start.saturating_add(1)
    };
    let seq_len = pos_start.saturating_add(eff_rows).min(eff_ctx);
    (pos_start, seq_len, eff_ctx)
}

#[inline]
fn synthetic_token_at(pos: u64, seq: u64, vocab_size: u64) -> i64 {
    let v = vocab_size.max(2);
    // Keep synthetic tokens strictly in `[1, vocab_size)` so `Fill::NgramIds` is never all zeros.
    ((((pos.wrapping_add(seq.wrapping_mul(31))).wrapping_mul(7919).wrapping_add(42)) % (v - 1)) + 1) as i64
}

fn resolve_scenario_prompt_tokens(
    sc: &ScenarioSpec,
    opts: &BenchOpts,
    tokenizer: Option<&EdgeTokenizer>,
) -> Result<Option<Vec<i64>>, String> {
    if let Some(ScenarioTokensField::TokenIds(ref ids)) = sc.tokens {
        if ids.is_empty() {
            return Err("scenario `tokens` array must not be empty".to_string());
        }
        return Ok(Some(ids.clone()));
    }
    if let Some(ref prompt_str) = sc.prompt {
        let toks = encode_prompt_tokens(tokenizer, None, None, Some(prompt_str), false, None, false)?;
        return Ok(Some(toks));
    }
    if opts.tokens.is_some() || opts.prompt.is_some() {
        let toks =
            encode_prompt_tokens(tokenizer, None, opts.tokens.as_deref(), opts.prompt.as_deref(), false, None, false)?;
        return Ok(Some(toks));
    }
    Ok(None)
}

fn compute_effective_kv_backing(
    opts: &BenchOpts,
    side_ram_budget: Option<&str>,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    scenarios: &[ScenarioSpec],
) -> Option<u64> {
    if opts.kv_backing_pages.is_some() {
        return opts.kv_backing_pages;
    }
    if side_ram_budget.is_some() {
        return None;
    }
    let backing_calib_name = calib_name_for_role(manifest, protocol, CalibRole::KvBackingPages)?;
    let page_tokens = kv_page_tokens(manifest, protocol).max(1);
    let max_seqs_var = protocol
        .as_ref()
        .and_then(|p| p.num_seqs.as_ref())
        .map(|v| v.max.max(1))
        .or_else(|| manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max.max(1)))
        .unwrap_or(1);
    let max_tokens_var = max_total_tokens(manifest, protocol).map(|v| v as u64).unwrap_or(4096);
    let max_context_var = max_context_limit(manifest, protocol).map(|v| v as u64);
    let spec_default_rows =
        find_spec_decode_program(manifest, protocol).map(|p| program_tokens_per_seq(manifest, &p) as u64).unwrap_or(1);

    let max_sc_ctx: u64 = scenarios
        .iter()
        .map(|sc| {
            let s = sc.declared_seqs().min(max_seqs_var);
            let default_rows = if sc.phase == ScenarioPhase::SpecDecode { spec_default_rows } else { 1 };
            let rows = sc.requested_rows().unwrap_or(default_rows);
            let max_rows_per_seq_chunk = (max_tokens_var / s).max(1);
            let eff_rows_per_seq = rows.min(max_rows_per_seq_chunk);
            let sc_warmup = sc.warmup.unwrap_or(opts.warmup) as u64;
            let sc_iters = sc.iters.unwrap_or(opts.iters).max(1) as u64;
            let peak_ctx = if sc.phase == ScenarioPhase::Prefill {
                let raw = sc.declared_context();
                max_context_var.map_or(raw, |mc| raw.min(mc))
            } else {
                let base_ctx = opts.context_override.unwrap_or_else(|| sc.declared_context());
                let needed = base_ctx.max(eff_rows_per_seq).saturating_add(sc_warmup.saturating_add(sc_iters));
                max_context_var.map_or(needed, |mc| needed.min(mc))
            };
            s.saturating_mul(peak_ctx)
        })
        .max()
        .unwrap_or(16);
    let needed_pages = max_sc_ctx.div_ceil(page_tokens);
    let default_pages = manifest.calib.get(backing_calib_name).and_then(|s| s.default.as_u64()).unwrap_or(0);
    (needed_pages > default_pages).then_some(needed_pages)
}

fn sample_scenario_vmm_and_policy(
    engine: &Engine,
    protocol: Option<&Protocol>,
    vmm_ctrl: Option<&ElasticCliVmmController>,
) -> (f64, f64, u32) {
    let live = engine.memory().query_vmm_active_bytes();
    let kv_name = vmm_ctrl.and_then(|c| c.ledger().config().kv_state_name.as_deref()).or_else(|| {
        protocol.and_then(|p| {
            p.kv_state_info()
                .filter(|s| s.is_elastic())
                .map(|s| s.name.as_str())
                .or_else(|| p.paged_states.first().map(String::as_str))
        })
    });
    let expert_name = vmm_ctrl.and_then(|c| c.ledger().config().expert_cache_state_name.as_deref()).or_else(|| {
        protocol.and_then(|p| {
            p.byte_pool_state_info()
                .filter(|s| s.is_elastic())
                .map(|s| s.name.as_str())
                .or_else(|| p.byte_pool_states.first().map(String::as_str))
        })
    });
    let kv_mib = kv_name.and_then(|n| live.get(n).copied()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    let expert_mib = expert_name.and_then(|n| live.get(n).copied()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    let offload_frac_q16 = engine.offload_policy()[0];
    (kv_mib, expert_mib, offload_frac_q16)
}

fn execute_scenarios(
    engine: &mut Engine,
    vmm_ctrl: &mut Option<ElasticCliVmmController>,
    opts: &BenchOpts,
    bench_start: std::time::Instant,
    side_weights: Option<&Path>,
    scenarios: &[ScenarioSpec],
    min_warmup: usize,
) -> Result<(Vec<ScenarioRun>, f64), String> {
    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();

    let max_seqs_var = protocol
        .as_ref()
        .and_then(|p| p.num_seqs.as_ref())
        .map(|v| v.max.max(1))
        .or_else(|| manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max.max(1)))
        .unwrap_or(1);
    let max_tokens_var = max_total_tokens(&manifest, protocol.as_ref()).map(|v| v as u64).unwrap_or(4096);
    let max_context_var = max_context_limit(&manifest, protocol.as_ref()).map(|v| v as u64);
    let vocab_size =
        manifest_vocab_size(&manifest, protocol.as_ref(), &engine.resolved_calib).unwrap_or(65_536).max(1) as u64;

    let needs_tok = opts.prompt.is_some() || opts.tokenizer.is_some() || scenarios.iter().any(|sc| sc.prompt.is_some());
    let tokenizer = if needs_tok { load_tokenizer_and_chat(opts.tokenizer.as_deref(), side_weights)?.0 } else { None };

    let mut fill_plan = StepFillPlan::from_engine(engine);
    let ngram_width = fill_plan.ngram_width();
    let mut logits_scratch: Vec<u8> = Vec::new();
    let mut sampler_scratch = SamplerScratch::new();
    let mut rng = Rng::new(SamplingParams::default().seed);

    let mut runs = Vec::new();
    let mut weighted_log_sum = 0.0f64;
    let mut weight_total = 0.0f64;

    for (sc_idx, sc) in scenarios.iter().enumerate() {
        let name = sc.name.as_str();
        check_watchdog(bench_start, opts.watchdog_secs, &format!("scenario `{name}`"))?;
        if sc_idx > 0 {
            engine
                .reset_sequence_state(true)
                .map_err(|e| format!("reset_sequence_state before scenario #{sc_idx} failed: {e}"))?;
            fill_plan.invalidate_cache();
        }
        let phase = sc.phase.as_str();
        let requested_rows_opt = sc.requested_rows();
        let prog_name = match sc.phase {
            ScenarioPhase::Prefill => find_prefill_program(&manifest, protocol.as_ref()).ok_or_else(|| {
                format!("bench scenario `{name}` requires a `prefill` program, but manifest has none")
            })?,
            ScenarioPhase::Decode => find_decode_program(&manifest, protocol.as_ref())
                .ok_or_else(|| format!("bench scenario `{name}` requires a `decode` program, but manifest has none"))?,
            ScenarioPhase::SpecDecode => {
                let all_spec = find_spec_decode_programs(&manifest, protocol.as_ref());
                requested_rows_opt
                    .and_then(|req| all_spec.iter().find(|(k, _)| *k as u64 == req).map(|(_, n)| n.clone()))
                    .or_else(|| find_spec_decode_program(&manifest, protocol.as_ref()))
                    .ok_or_else(|| {
                        format!("bench scenario `{name}` requires a `spec_decode` program, but manifest has none")
                    })?
            }
        };

        let default_rows = if sc.phase == ScenarioPhase::SpecDecode {
            program_tokens_per_seq(&manifest, &prog_name) as u64
        } else {
            1
        };
        let rows = requested_rows_opt.unwrap_or(default_rows);
        let declared_seqs = sc.declared_seqs();
        let prog_max_seqs =
            manifest.programs.get(&prog_name).and_then(|p| p.step).map(|s| s.max_seqs.max(1)).unwrap_or(max_seqs_var);
        let seqs = declared_seqs.min(max_seqs_var).min(prog_max_seqs);
        let context = if sc.phase == ScenarioPhase::Prefill {
            sc.declared_context()
        } else {
            opts.context_override.unwrap_or_else(|| sc.declared_context())
        };
        let declared_context = context;
        let weight = sc.weight;
        let sc_warmup = sc.warmup.unwrap_or(opts.warmup).max(min_warmup);
        let sc_iters = sc.iters.unwrap_or(opts.iters).max(1);

        let max_rows_per_seq_chunk = (max_tokens_var / seqs).max(1);
        let (prefill_rows, prefill_prefix_len, prefill_eff_ctx) =
            if phase == "prefill" { plan_prefill_window(rows, context, max_context_var) } else { (rows, 0, context) };
        let num_chunks = if phase == "prefill" { prefill_rows.div_ceil(max_rows_per_seq_chunk) } else { 1 };

        // Reconcile elastic VMM (`KV/GDN <-> ExpertCache` Shrink-Before-Grow) per scenario BEFORE
        // warmup and strictly OUTSIDE timed iterations whenever `--kv-resident` is not pinned.
        if let Some(ctrl) = vmm_ctrl.as_mut() {
            let total_steps = sc_warmup.saturating_add(sc_iters);
            let sc_required_ctx = if phase == "prefill" {
                prefill_eff_ctx
            } else if phase == "spec_decode" {
                let block_k = program_tokens_per_seq(&manifest, &prog_name) as u64;
                decode_step_window(context, max_context_var, block_k, total_steps, 0).2
            } else {
                let eff_rows = rows.min(max_rows_per_seq_chunk);
                decode_step_window(context, max_context_var, eff_rows, total_steps, 0).2
            };
            if ctrl.ensure_capacity(engine, sc_required_ctx, seqs)? {
                fill_plan.invalidate_cache();
            }
        }
        let (vmm_kv_mib, vmm_expert_mib, offload_frac_q16) =
            sample_scenario_vmm_and_policy(engine, protocol.as_ref(), vmm_ctrl.as_ref());

        let st_before = engine.stats().clone();
        let mut latencies_us = Vec::with_capacity(sc_iters);
        let mut telemetries = Vec::with_capacity(sc_iters);
        let mut accepted_counts: Vec<usize> = Vec::new();
        let mut used_synthetic_verify = false;

        let (executed_rows_per_seq, actual_total_rows, effective_context) = if phase == "prefill" {
            let run_prefill_range = |engine: &mut Engine,
                                     fill_plan: &mut StepFillPlan,
                                     start_offset: u64,
                                     end_offset: u64,
                                     max_ctx_val: u64,
                                     label: &str|
             -> Result<(f64, StepTelemetry), String> {
                let mut iter_us = 0.0f64;
                let mut agg_tel = StepTelemetry::default();
                let mut offset = start_offset;
                let mut prefix_tail = Vec::with_capacity(ngram_width);
                while offset < end_offset {
                    let chunk_rows = (end_offset - offset).min(max_rows_per_seq_chunk);
                    let chunk_total_rows = chunk_rows.saturating_mul(seqs);
                    let chunk_seq_len = (offset + chunk_rows) as i32;
                    let vars = build_step_vars_for_program(
                        &manifest,
                        protocol.as_ref(),
                        Some(&prog_name),
                        chunk_total_rows,
                        seqs,
                        max_ctx_val.max(chunk_seq_len as u64),
                    );
                    let mut tokens_chunk = Vec::with_capacity(chunk_total_rows as usize);
                    let mut positions_chunk = Vec::with_capacity(chunk_total_rows as usize);
                    for s in 0..seqs {
                        for i in 0..chunk_rows {
                            let pos = offset + i;
                            tokens_chunk.push(synthetic_token_at(pos, s, vocab_size));
                            positions_chunk.push(pos as i32);
                        }
                    }
                    // Rolling `>= ngram_width` history tail anchored at `offset - ngram_width`.
                    let hist_start = offset.saturating_sub(ngram_width as u64);
                    prefix_tail.clear();
                    for p in hist_start..offset {
                        prefix_tail.push(synthetic_token_at(p, 0, vocab_size));
                    }
                    let hist_tail = HistoryTail {
                        base_pos: hist_start as usize,
                        prefix: &prefix_tail,
                        extra: &tokens_chunk[..chunk_rows as usize],
                    };
                    fill_plan.stage_async(
                        engine,
                        &tokens_chunk,
                        &positions_chunk,
                        chunk_seq_len,
                        seqs as usize,
                        chunk_rows as usize,
                        hist_tail,
                        SamplingParams::default(),
                    )?;
                    engine
                        .run_program(&prog_name, &vars)
                        .map_err(|e| format!("bench scenario `{name}` {label} (offset={offset}) failed: {e}"))?;
                    iter_us += engine.stats().last_step_us;
                    accumulate_telemetry(&mut agg_tel, engine.last_telemetry());
                    offset += chunk_rows;
                }
                finalize_telemetry_bw(&mut agg_tel);
                Ok((iter_us, agg_tel))
            };

            // When `context > prefill_rows`, pre-populate cached prefix `[0..prefix_len)`
            // before timing the tail chunk at `[prefix_len..eff_ctx)` with `max_context = eff_ctx`.
            if prefill_prefix_len > 0 {
                engine
                    .reset_sequence_state(true)
                    .map_err(|e| format!("reset_sequence_state before cached-prefix prefill failed: {e}"))?;
                fill_plan.invalidate_cache();
                let _ =
                    run_prefill_range(engine, &mut fill_plan, 0, prefill_prefix_len, prefill_eff_ctx, "prefix_prime")?;
            }

            for w in 0..sc_warmup {
                if prefill_prefix_len == 0 {
                    engine
                        .reset_sequence_state(true)
                        .map_err(|e| format!("reset_sequence_state before prefill warmup {w} failed: {e}"))?;
                    fill_plan.invalidate_cache();
                }
                let _ = run_prefill_range(
                    engine,
                    &mut fill_plan,
                    prefill_prefix_len,
                    prefill_eff_ctx,
                    prefill_eff_ctx,
                    &format!("warmup {w}"),
                )?;
            }
            for it in 0..sc_iters {
                if prefill_prefix_len == 0 {
                    engine
                        .reset_sequence_state(true)
                        .map_err(|e| format!("reset_sequence_state before prefill iter {it} failed: {e}"))?;
                    fill_plan.invalidate_cache();
                }
                let (iter_us, tel) = run_prefill_range(
                    engine,
                    &mut fill_plan,
                    prefill_prefix_len,
                    prefill_eff_ctx,
                    prefill_eff_ctx,
                    &format!("iter {it}"),
                )?;
                latencies_us.push(iter_us);
                telemetries.push(tel);
            }
            (prefill_rows, prefill_rows.saturating_mul(seqs), prefill_eff_ctx)
        } else if phase == "spec_decode" {
            // Execute `draft_prog` + `spec_prog` via canonical `SpecDecodeStep`, read real
            // `Fill::AcceptedCount`, and fail closed without real prompt inputs unless `--synthetic-verify`.
            let scenario_prompt = resolve_scenario_prompt_tokens(sc, opts, tokenizer.as_deref())?;
            let has_real_prompt = scenario_prompt.is_some();
            if !has_real_prompt && !opts.synthetic_verify {
                return Err(format!(
                    "bench scenario `{name}` (`phase = \"spec_decode\"`) requires real prompt inputs (`--prompt`, `--tokens`, or scenario `tokens`) to measure genuine acceptance via `Fill::AcceptedCount`, or pass `--synthetic-verify` to benchmark synthetic verification throughput"
                ));
            }
            used_synthetic_verify = !has_real_prompt;

            let spec_step_res = SpecDecodeStep::for_program(&manifest, protocol.as_ref(), &prog_name);
            let block_k = program_tokens_per_seq(&manifest, &prog_name) as u64;
            let total_rows = block_k.saturating_mul(seqs);
            let total_steps = sc_warmup.saturating_add(sc_iters);
            let (_, _, eff_ctx) = decode_step_window(context, max_context_var, block_k, total_steps, 0);

            match spec_step_res {
                Ok(spec_step) => {
                    if let Some(prompt_toks) = scenario_prompt {
                        let prefill_prog = find_prefill_program(&manifest, protocol.as_ref());
                        let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());
                        let eff_ctx_spec = if eff_ctx <= block_k && max_context_var.is_none_or(|mc| mc > block_k) {
                            block_k.saturating_add(1)
                        } else {
                            eff_ctx
                        };
                        if eff_ctx_spec <= block_k {
                            return Err(format!(
                                "bench scenario `{name}` (`phase = \"spec_decode\"`): max_context ({max_context_var:?}) must exceed block_k ({block_k}) for prompt verification"
                            ));
                        }
                        let prime_budget = (eff_ctx_spec as usize).saturating_sub(spec_step.block_k).max(1);
                        let prime_slice = &prompt_toks[..prompt_toks.len().min(prime_budget)];

                        let mut prime_prompt = |engine: &mut Engine,
                                                fill_plan: &mut StepFillPlan,
                                                history: &mut Vec<i64>|
                         -> Result<i64, String> {
                            engine
                                .reset_sequence_state(true)
                                .map_err(|e| format!("reset_sequence_state before spec_decode prompt failed: {e}"))?;
                            fill_plan.invalidate_cache();
                            history.clear();
                            if let Some(ref pprog) = prefill_prog {
                                let pprog_max_seqs = manifest
                                    .programs
                                    .get(pprog)
                                    .and_then(|p| p.step)
                                    .map(|s| s.max_seqs.max(1))
                                    .unwrap_or(1);
                                let prime_seqs = seqs.min(pprog_max_seqs) as usize;
                                let max_chunk_total =
                                    max_total_tokens(&manifest, protocol.as_ref()).unwrap_or(prime_slice.len().max(1));
                                let max_chunk = (max_chunk_total / prime_seqs.max(1)).max(1);
                                let mut off = 0usize;
                                let mut last_len = 1usize;
                                while off < prime_slice.len() {
                                    let end = (off + max_chunk).min(prime_slice.len());
                                    let chunk = &prime_slice[off..end];
                                    let seq_len = end as i32;
                                    let chunk_total = chunk.len().saturating_mul(prime_seqs);
                                    let mut batched_toks = Vec::with_capacity(chunk_total);
                                    let mut batched_pos = Vec::with_capacity(chunk_total);
                                    for _ in 0..prime_seqs {
                                        batched_toks.extend_from_slice(chunk);
                                        batched_pos.extend((off..end).map(|i| i as i32));
                                    }
                                    let vars = build_step_vars_for_program(
                                        &manifest,
                                        protocol.as_ref(),
                                        Some(pprog),
                                        chunk_total as u64,
                                        prime_seqs as u64,
                                        seq_len as u64,
                                    );
                                    fill_plan.stage_async(
                                        engine,
                                        &batched_toks,
                                        &batched_pos,
                                        seq_len,
                                        prime_seqs,
                                        chunk.len(),
                                        HistoryTail::tail_with_extra(history, chunk, ngram_width),
                                        SamplingParams::default(),
                                    )?;
                                    history.extend_from_slice(chunk);
                                    engine
                                        .run_program(pprog, &vars)
                                        .map_err(|e| format!("spec_decode prompt prefill `{pprog}` failed: {e}"))?;
                                    last_len = chunk_total;
                                    off = end;
                                }
                                if let Some(obuf) = find_device_output_tokens_buffer(
                                    &manifest,
                                    protocol.as_ref(),
                                    pprog,
                                    SamplingParams::default(),
                                    logits_buf.is_some(),
                                )? {
                                    if let Some(tok) = read_int_buffer(&manifest, engine.memory(), &obuf)?.first() {
                                        return Ok(*tok);
                                    }
                                }
                                if let Some(ref lbuf) = logits_buf {
                                    read_logits_last_row_into(&manifest, engine, lbuf, last_len, &mut logits_scratch)?;
                                    let s = sample_logits_with_scratch(
                                        manifest.buffers[lbuf].dtype,
                                        &logits_scratch,
                                        SamplingParams::default(),
                                        SamplingContext::default(),
                                        &mut rng,
                                        &mut sampler_scratch,
                                    )
                                    .map_err(|e| format!("spec_decode prompt sampling failed: {e}"))?;
                                    return Ok(s.token_id as i64);
                                }
                            } else {
                                history.extend_from_slice(prime_slice);
                            }
                            Ok(*prime_slice.last().unwrap_or(&1))
                        };

                        let mut history = Vec::with_capacity(eff_ctx_spec as usize);
                        let mut cur_tok = prime_prompt(engine, &mut fill_plan, &mut history)?;
                        for step_i in 0..total_steps {
                            let base_pos = history.len();
                            if !spec_step.fits_context(base_pos) || base_pos + spec_step.block_k > eff_ctx_spec as usize
                            {
                                cur_tok = prime_prompt(engine, &mut fill_plan, &mut history)?;
                            }
                            let round_pos = history.len();
                            let res = spec_step.execute_round_batched(
                                engine,
                                &manifest,
                                protocol.as_ref(),
                                &mut fill_plan,
                                round_pos,
                                seqs as usize,
                                cur_tok,
                                &history,
                                SamplingParams::default(),
                            )?;
                            history.push(cur_tok);
                            for &tok in res.accepted_tokens.iter().take(res.accepted_count.saturating_sub(1)) {
                                history.push(tok);
                            }
                            cur_tok = *res.accepted_tokens.last().unwrap_or(&cur_tok);
                            if step_i >= sc_warmup {
                                latencies_us.push(res.round_us);
                                telemetries.push(res.telemetry);
                                accepted_counts.push(res.accepted_count);
                            }
                        }
                    } else {
                        // `--synthetic-verify` with full `SpecDecodeStep` contract (`draft + spec + AcceptedCount`).
                        let synth_history: Vec<i64> =
                            (0..eff_ctx).map(|p| synthetic_token_at(p, 0, vocab_size)).collect();
                        for step_i in 0..total_steps {
                            let (pos_start, _, _) =
                                decode_step_window(context, max_context_var, block_k, total_steps, step_i);
                            let base_pos = pos_start as usize;
                            let seed_tok = synth_history.get(base_pos).copied().unwrap_or(1);
                            let res = spec_step.execute_round_batched(
                                engine,
                                &manifest,
                                protocol.as_ref(),
                                &mut fill_plan,
                                base_pos,
                                seqs as usize,
                                seed_tok,
                                &synth_history[..base_pos],
                                SamplingParams::default(),
                            )?;
                            if step_i >= sc_warmup {
                                latencies_us.push(res.round_us);
                                telemetries.push(res.telemetry);
                                accepted_counts.push(res.accepted_count);
                            }
                        }
                    }
                }
                Err(err) if !opts.synthetic_verify => {
                    return Err(format!("bench scenario `{name}`: {err}"));
                }
                Err(_) => {
                    // Explicit `--synthetic-verify` fallback when manifest lacks `OutputTokens`/`AcceptedCount`:
                    // execute `draft_prog? + spec_prog` with unified `Fill::SeqLen = (pos_start + 1)` and
                    // rolling `HistoryTail`, reporting conservative `mean_accepted_tokens = 1.0`.
                    let draft_prog = find_auxiliary_draft_program(&manifest, protocol.as_ref());
                    let mut prefix_tail = Vec::with_capacity(ngram_width);
                    let tokens_vec: Vec<i64> = (0..total_rows).map(|i| synthetic_token_at(i, 0, vocab_size)).collect();
                    for step_i in 0..total_steps {
                        let (pos_start, seq_len_max, _) =
                            decode_step_window(context, max_context_var, block_k, total_steps, step_i);
                        let mut pos_vec = Vec::with_capacity(total_rows as usize);
                        for _s in 0..seqs {
                            for i in 0..block_k {
                                pos_vec.push((pos_start + i) as i32);
                            }
                        }
                        let hist_start = pos_start.saturating_sub(ngram_width as u64);
                        prefix_tail.clear();
                        for p in hist_start..pos_start {
                            prefix_tail.push(synthetic_token_at(p, 0, vocab_size));
                        }
                        let hist_tail = HistoryTail {
                            base_pos: hist_start as usize,
                            prefix: &prefix_tail,
                            extra: &tokens_vec[..1],
                        };
                        // Use scenario target `eff_ctx` for graph bucket selection so warmup + timed
                        // iterations stay within one CUDA Graph bucket (no mid-timed recapture).
                        let vars = build_step_vars_for_program(
                            &manifest,
                            protocol.as_ref(),
                            Some(&prog_name),
                            total_rows,
                            seqs,
                            eff_ctx,
                        );
                        let _ = seq_len_max;
                        fill_plan.stage_async(
                            engine,
                            &tokens_vec,
                            &pos_vec,
                            (pos_start + 1) as i32,
                            seqs as usize,
                            block_k as usize,
                            hist_tail,
                            SamplingParams::default(),
                        )?;
                        let t0 = std::time::Instant::now();
                        if let Some(ref dprog) = draft_prog {
                            let dvars = build_step_vars_for_program(
                                &manifest,
                                protocol.as_ref(),
                                Some(dprog),
                                total_rows,
                                seqs,
                                eff_ctx,
                            );
                            engine
                                .run_program(dprog, &dvars)
                                .map_err(|e| format!("bench scenario `{name}` draft `{dprog}` failed: {e}"))?;
                        }
                        engine
                            .run_program(&prog_name, &vars)
                            .map_err(|e| format!("bench scenario `{name}` spec_decode step {step_i} failed: {e}"))?;
                        let round_us = t0.elapsed().as_secs_f64() * 1e6;
                        if step_i >= sc_warmup {
                            latencies_us.push(round_us);
                            telemetries.push(engine.last_telemetry().clone());
                            accepted_counts.push(1);
                        }
                    }
                }
            }
            (block_k, total_rows, eff_ctx)
        } else {
            let eff_rows_per_seq = rows.min(max_rows_per_seq_chunk);
            let total_rows = eff_rows_per_seq.saturating_mul(seqs);
            let tokens_vec: Vec<i64> = (0..total_rows).map(|i| synthetic_token_at(i, 0, vocab_size)).collect();
            let total_steps = sc_warmup.saturating_add(sc_iters);
            let (_, _, eff_ctx) = decode_step_window(context, max_context_var, eff_rows_per_seq, total_steps, 0);

            let build_positions = |pos_start: u64| -> Vec<i32> {
                let mut out = Vec::with_capacity(total_rows as usize);
                for _s in 0..seqs {
                    for i in 0..eff_rows_per_seq {
                        out.push((pos_start + i) as i32);
                    }
                }
                out
            };

            let mut prefix_tail = Vec::with_capacity(ngram_width);
            for step_i in 0..total_steps {
                let (pos_start, seq_len_step, _) =
                    decode_step_window(context, max_context_var, eff_rows_per_seq, total_steps, step_i);
                let pos_step = build_positions(pos_start);
                // Pin `max_context` step var to `eff_ctx` (the scenario's target context) so warmup
                // and timed iterations never cross a CUDA Graph bucket boundary mid-loop.
                let vars = build_step_vars_for_program(
                    &manifest,
                    protocol.as_ref(),
                    Some(&prog_name),
                    total_rows,
                    seqs,
                    eff_ctx,
                );
                let hist_start = pos_start.saturating_sub(ngram_width as u64);
                prefix_tail.clear();
                for p in hist_start..pos_start {
                    prefix_tail.push(synthetic_token_at(p, 0, vocab_size));
                }
                let hist_tail = HistoryTail {
                    base_pos: hist_start as usize,
                    prefix: &prefix_tail,
                    extra: &tokens_vec[..eff_rows_per_seq as usize],
                };
                fill_plan.stage_async(
                    engine,
                    &tokens_vec,
                    &pos_step,
                    seq_len_step as i32,
                    seqs as usize,
                    eff_rows_per_seq as usize,
                    hist_tail,
                    SamplingParams::default(),
                )?;
                engine.run_program(&prog_name, &vars).map_err(|e| {
                    let kind = if step_i < sc_warmup { "warmup" } else { "iter" };
                    let idx_lbl = if step_i < sc_warmup { step_i } else { step_i - sc_warmup };
                    format!("bench scenario `{name}` {kind} {idx_lbl} failed: {e}")
                })?;
                if step_i >= sc_warmup {
                    latencies_us.push(engine.stats().last_step_us);
                    telemetries.push(engine.last_telemetry().clone());
                }
            }
            (eff_rows_per_seq, total_rows, eff_ctx)
        };

        let rows_clamped = phase != "spec_decode" && executed_rows_per_seq < rows;
        let clamped_or_dropped = effective_context < declared_context || seqs < declared_seqs || rows_clamped;
        if clamped_or_dropped {
            eprintln!(
                "[kaze-edge bench] warning: scenario `{name}` clamped (declared context={declared_context}, seqs={declared_seqs}, rows={rows}; effective context={effective_context}, seqs={seqs}, rows={executed_rows_per_seq})"
            );
        }

        let st_after = engine.stats().clone();
        let median_us = compute_median(&latencies_us);
        let p95_us = compute_percentile(&latencies_us, 0.95);
        let (spread_pct, cv_pct) = compute_spread_and_cv_pct(&latencies_us);
        let (tok_per_s, mean_accepted_tokens, verify_tok_s, effective_tok_s) = if phase == "spec_decode" {
            let (ma, vt, et) = compute_spec_throughput(executed_rows_per_seq, seqs, median_us, &accepted_counts);
            (et, Some(ma), Some(vt), Some(et))
        } else {
            let tps = if median_us > 0.0 { (actual_total_rows as f64) / (median_us * 1e-6) } else { 0.0 };
            (tps, None, None, None)
        };
        if tok_per_s > 0.0 && weight > 0.0 {
            weighted_log_sum += weight * tok_per_s.ln();
            weight_total += weight;
        }
        let (telemetry_raw, telemetry_median) = select_median_telemetry(&latencies_us, &telemetries);
        runs.push(ScenarioRun {
            name: name.to_string(),
            phase: phase.to_string(),
            program: prog_name,
            rows: executed_rows_per_seq,
            total_rows: actual_total_rows,
            seqs,
            chunks: num_chunks,
            context: effective_context,
            weight,
            median_us,
            p95_us,
            spread_pct,
            cv_pct,
            tokens_per_sec: tok_per_s,
            mean_accepted_tokens,
            verify_tok_s,
            effective_tok_s,
            synthetic_verify: used_synthetic_verify,
            telemetry_raw,
            telemetry_median,
            graph_captures: st_after.graph_captures.saturating_sub(st_before.graph_captures),
            node_updates: st_after.node_updates.saturating_sub(st_before.node_updates),
            dma_bytes_transferred: st_after.dma_bytes_transferred.saturating_sub(st_before.dma_bytes_transferred),
            nvme_bytes_read: st_after.nvme_bytes_read.saturating_sub(st_before.nvme_bytes_read),
            nvme_unique_sectors: st_after.nvme_unique_sectors.saturating_sub(st_before.nvme_unique_sectors),
            vmm_kv_mib,
            vmm_expert_mib,
            offload_frac_q16,
            clamped_or_dropped,
        });
    }

    let weighted_score = if weight_total > 0.0 { (weighted_log_sum / weight_total).exp() } else { 0.0 };
    Ok((runs, weighted_score))
}

fn accumulate_telemetry(acc: &mut StepTelemetry, step: &StepTelemetry) {
    acc.step_wall_ms += step.step_wall_ms;
    acc.gpu_stream_wall_ms += step.gpu_stream_wall_ms;
    acc.gpu_compute_ms += step.gpu_compute_ms;
    acc.gpu_wait_ms += step.gpu_wait_ms;
    acc.gpu_active_ms += step.gpu_active_ms;
    acc.pcie_transfer_ms += step.pcie_transfer_ms;
    acc.pcie_transfer_sum_ms += step.pcie_transfer_sum_ms;
    acc.pcie_bytes = acc.pcie_bytes.saturating_add(step.pcie_bytes);
    acc.cpu_worker_ms += step.cpu_worker_ms;
    acc.cpu_worker_sum_ms += step.cpu_worker_sum_ms;
    acc.cpu_dispatches = acc.cpu_dispatches.saturating_add(step.cpu_dispatches);
    acc.nvme_io_ms += step.nvme_io_ms;
    acc.nvme_io_sum_ms += step.nvme_io_sum_ms;
    acc.nvme_unique_sectors = acc.nvme_unique_sectors.saturating_add(step.nvme_unique_sectors);
    acc.nvme_bytes = acc.nvme_bytes.saturating_add(step.nvme_bytes);
    acc.vram_vmm_mib = acc.vram_vmm_mib.max(step.vram_vmm_mib);
    acc.rss_hwm_mib = acc.rss_hwm_mib.max(step.rss_hwm_mib);
}

fn finalize_telemetry_bw(tel: &mut StepTelemetry) {
    tel.pcie_gbps =
        if tel.pcie_transfer_ms > 0.0 { (tel.pcie_bytes as f64) / (tel.pcie_transfer_ms * 1e6) } else { 0.0 };
    tel.nvme_gbps = if tel.nvme_io_ms > 0.0 { (tel.nvme_bytes as f64) / (tel.nvme_io_ms * 1e6) } else { 0.0 };
}

fn round_telemetry_for_display(raw: &StepTelemetry) -> StepTelemetry {
    let mut unrounded = raw.clone();
    finalize_telemetry_bw(&mut unrounded);
    StepTelemetry {
        step_wall_ms: round3(unrounded.step_wall_ms),
        gpu_stream_wall_ms: round3(unrounded.gpu_stream_wall_ms),
        gpu_compute_ms: round3(unrounded.gpu_compute_ms),
        gpu_wait_ms: round3(unrounded.gpu_wait_ms),
        gpu_active_ms: round3(unrounded.gpu_active_ms),
        pcie_transfer_ms: round3(unrounded.pcie_transfer_ms),
        pcie_transfer_sum_ms: round3(unrounded.pcie_transfer_sum_ms),
        pcie_bytes: unrounded.pcie_bytes,
        pcie_gbps: round2(unrounded.pcie_gbps),
        cpu_worker_ms: round3(unrounded.cpu_worker_ms),
        cpu_worker_sum_ms: round3(unrounded.cpu_worker_sum_ms),
        cpu_dispatches: unrounded.cpu_dispatches,
        nvme_io_ms: round3(unrounded.nvme_io_ms),
        nvme_io_sum_ms: round3(unrounded.nvme_io_sum_ms),
        nvme_unique_sectors: unrounded.nvme_unique_sectors,
        nvme_bytes: unrounded.nvme_bytes,
        nvme_gbps: round2(unrounded.nvme_gbps),
        vram_vmm_mib: round2(unrounded.vram_vmm_mib),
        rss_hwm_mib: round2(unrounded.rss_hwm_mib),
    }
}

/// Selects the paired [`StepTelemetry`] snapshot from the median-latency iteration, computing
/// `pcie_gbps` / `nvme_gbps` from UNROUNDED floats BEFORE applying `round3`/`round2` display
/// rounding. Returns `(unrounded_snapshot, display_rounded_snapshot)`.
fn select_median_telemetry(latencies_us: &[f64], samples: &[StepTelemetry]) -> (StepTelemetry, StepTelemetry) {
    if samples.is_empty() {
        return (StepTelemetry::default(), StepTelemetry::default());
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    if latencies_us.len() == samples.len() {
        order.sort_by(|&a, &b| latencies_us[a].total_cmp(&latencies_us[b]));
    } else {
        order.sort_by(|&a, &b| samples[a].step_wall_ms.total_cmp(&samples[b].step_wall_ms));
    }
    let mut raw = samples[order[order.len() / 2]].clone();
    finalize_telemetry_bw(&mut raw);
    let display = round_telemetry_for_display(&raw);
    (raw, display)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::verify;

    fn test_bench_opts() -> BenchOpts {
        BenchOpts {
            manifest: PathBuf::from("manifest.json"),
            kernels: PathBuf::from("build"),
            weights: None,
            draft_weights: None,
            weight_overlays: Vec::new(),
            kew_cache: None,
            workload: PathBuf::from("workload.toml"),
            machine: None,
            gpu: 0,
            gpu_ordinals: vec![0],
            ram_budget: None,
            nvme_dir: PathBuf::from("/tmp/spill"),
            expert_cache_mib: None,
            kv_resident: None,
            kv_backing_pages: None,
            preserve_expert_cache: false,
            context_override: None,
            numa_node: None,
            cpu_threads: None,
            pin_mode: CliPinMode::PinAfterFill,
            pre_evict_cache: false,
            test_spill_cost: false,
            warmup: 3,
            iters: 20,
            out: None,
            tokenizer: None,
            tokens: None,
            prompt: None,
            synthetic_verify: false,
            compare: None,
            compare_kernels: None,
            compare_weights: None,
            compare_draft_weights: None,
            compare_kew_cache: None,
            compare_ram_budget: None,
            compare_workload: None,
            abba_rounds: 1,
            no_prewarm: false,
            screen_first: false,
            screen_min_delta_pct: 0.0,
            fail_on_dropped: false,
            watchdog_secs: None,
            json: false,
        }
    }

    fn build_kv_backing_test_manifest(max_ctx: u64, default_backing_pages: u64) -> Manifest {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "bench-test-model",
            "constants": { "VOCAB": 128 },
            "calib": {
                "KV_RES": { "role": "kv_resident_pages", "dtype": "u64", "default": 16, "min": 1, "max": 4096 },
                "KV_BACK": { "role": "kv_backing_pages", "dtype": "u64", "default": default_backing_pages, "min": 1, "max": 8192 }
            },
            "vars": {
                "t": { "role": "total_tokens", "max": 64, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 4, "graph_mode": "bucket", "buckets": [1, 2, 4] },
                "ctx": { "role": "max_context", "max": max_ctx, "graph_mode": "bucket", "buckets": [128, max_ctx] }
            },
            "arenas": {
                "vram": { "tier": "vram_static" },
                "host": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": false }
            },
            "states": {
                "kv": {
                    "kind": "paged_tokens",
                    "arena": "vram",
                    "backing_arena": "host",
                    "bytes_per_token": 64,
                    "page_tokens": 16,
                    "initial_pages": { "calib": "KV_RES" },
                    "backing_pages": { "calib": "KV_BACK" }
                }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["t", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_step": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "inout state", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [{
                        "label": "c0", "op": "op_step",
                        "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_logits" }, { "state": "kv" }, { "var": "ctx" }]
                    }]
                }
            }
        });
        Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse manifest")
    }

    #[test]
    fn decode_step_window_never_overshoots_max_context_or_target_context() {
        let total_steps = 3 + 20;
        let mut last_seq_len = 0;
        for step in 0..total_steps {
            let (pos_start, seq_len, eff_ctx) = decode_step_window(16_384, Some(16_384), 1, total_steps, step);
            assert_eq!(eff_ctx, 16_384);
            assert!(pos_start < 16_384, "pos_start={pos_start} overshot 16384 on step {step}");
            assert_eq!(seq_len, pos_start + 1);
            assert!(seq_len <= 16_384, "seq_len={seq_len} overshot 16384 on step {step}");
            last_seq_len = seq_len;
        }
        assert_eq!(last_seq_len, 16_384);

        for step in 0..total_steps {
            let (pos_start, seq_len, eff_ctx) = decode_step_window(16_384, Some(16_384), 5, total_steps, step);
            assert_eq!(eff_ctx, 16_384);
            assert!(pos_start + 5 <= 16_384, "spec positions [{pos_start}..{}) overshot 16384", pos_start + 5);
            assert_eq!(seq_len, pos_start + 5);
        }

        let (pos_start, seq_len, eff_ctx) = decode_step_window(32_768, Some(16_384), 1, total_steps, total_steps - 1);
        assert_eq!(eff_ctx, 16_384);
        assert_eq!(pos_start, 16_383);
        assert_eq!(seq_len, 16_384);

        for step in 0..total_steps {
            let (pos_start, seq_len, eff_ctx) = decode_step_window(16, Some(16_384), 1, total_steps, step);
            assert_eq!(eff_ctx, 16);
            assert!(pos_start < 16);
            assert!(seq_len <= 16);
        }
    }

    #[test]
    fn compute_effective_kv_backing_accounts_for_warmup_iters_and_clamps_to_max_context() {
        let m = build_kv_backing_test_manifest(2048, 4);
        let verified = verify(&m, None).expect("verify");
        let proto = Protocol::check(&verified).expect("proto");
        let opts = test_bench_opts();

        let sc_small: ScenarioSpec = toml::from_str(
            r#"
            name = "decode_64"
            phase = "decode"
            seqs = 1
            context = 64
            "#,
        )
        .unwrap();
        let pages = compute_effective_kv_backing(&opts, opts.ram_budget.as_deref(), &m, Some(&proto), &[sc_small]);
        assert_eq!(pages, Some(6), "must include warmup+iters beyond page-aligned context");

        let sc_max: ScenarioSpec = toml::from_str(
            r#"
            name = "decode_max"
            phase = "decode"
            seqs = 2
            context = 2048
            "#,
        )
        .unwrap();
        let pages_max = compute_effective_kv_backing(&opts, opts.ram_budget.as_deref(), &m, Some(&proto), &[sc_max]);
        assert_eq!(pages_max, Some(256));
    }

    #[test]
    fn validate_compare_workloads_enforces_exact_set_weight_context_and_seqs() {
        let parse = |s: &str| -> Vec<ScenarioSpec> { parse_and_validate_workload_str(s, "inline").unwrap() };
        assert!(
            parse_and_validate_workload_str(
                r#"
                [[scenarios]]
                name = "bad_key"
                phase = "decode"
                typo_field = 123
                "#,
                "inline"
            )
            .is_err(),
            "unknown scenario fields must fail closed"
        );
        let a = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            context = 4096
            seqs = 1
            weight = 0.4
            "#,
        );
        let b_ok = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "spec_decode"
            context = 4096
            seqs = 1
            weight = 0.4
            "#,
        );
        let b_extra = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            context = 4096
            seqs = 1
            weight = 0.4
            [[scenarios]]
            name = "s2"
            phase = "decode"
            context = 4096
            seqs = 1
            weight = 0.6
            "#,
        );
        let b_weight = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            context = 4096
            seqs = 1
            weight = 0.7
            "#,
        );
        let b_ctx = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            context = 8192
            seqs = 1
            weight = 0.4
            "#,
        );
        let b_seqs = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            context = 4096
            seqs = 2
            weight = 0.4
            "#,
        );

        assert!(validate_compare_workloads(&a, &b_ok).is_ok());
        assert!(validate_compare_workloads(&a, &b_extra).unwrap_err().contains("scenario set mismatch"));
        assert!(validate_compare_workloads(&a, &b_weight).unwrap_err().contains("weight mismatch"));
        assert!(validate_compare_workloads(&a, &b_ctx).unwrap_err().contains("context mismatch"));
        assert!(validate_compare_workloads(&a, &b_seqs).unwrap_err().contains("seqs mismatch"));
    }

    #[test]
    fn abba_schedule_is_strictly_palindromic_with_balanced_position_sums_for_all_rounds() {
        for rounds in 1..=4 {
            let sched = build_abba_schedule(rounds, "A", "B");
            assert_eq!(sched.len(), rounds * 4);
            let labels: Vec<&str> = sched.iter().map(|&(l, _)| l).collect();
            let rev: Vec<&str> = labels.iter().rev().copied().collect();
            assert_eq!(labels, rev, "rounds={rounds} must be strictly palindromic");

            let ref_pos_sum: usize =
                sched.iter().enumerate().filter(|(_, (l, _))| *l == "ref").map(|(i, _)| i + 1).sum();
            let cand_pos_sum: usize =
                sched.iter().enumerate().filter(|(_, (l, _))| *l == "cand").map(|(i, _)| i + 1).sum();
            assert_eq!(ref_pos_sum, cand_pos_sum, "rounds={rounds} position sums must balance exactly");
        }
        assert_eq!(
            build_abba_schedule(1, 0, 1).into_iter().map(|(l, _)| l).collect::<Vec<_>>(),
            vec!["ref", "cand", "cand", "ref"]
        );
    }

    #[test]
    fn prefill_window_plans_cached_prefix_offset_for_context_gt_rows() {
        // rows=128, context=32768 -> prefill_rows=128, prefix_len=32640, eff_ctx=32768.
        let (rows, prefix, eff_ctx) = plan_prefill_window(128, 32_768, Some(65_536));
        assert_eq!(rows, 128);
        assert_eq!(prefix, 32_640);
        assert_eq!(eff_ctx, 32_768);
        // Cold prefill rows == context -> prefix_len == 0.
        let (rows2, prefix2, eff_ctx2) = plan_prefill_window(2048, 2048, Some(65_536));
        assert_eq!((rows2, prefix2, eff_ctx2), (2048, 0, 2048));
    }

    #[test]
    fn telemetry_computes_unrounded_gbps_on_median_latency_paired_snapshot_before_display_rounding() {
        // Sub-microsecond transfer (`0.0004 ms` = 400 ns) would round to `0.000 ms` if rounded first!
        let mut fast = StepTelemetry {
            step_wall_ms: 0.5,
            gpu_stream_wall_ms: 0.4,
            gpu_wait_ms: 0.1,
            gpu_active_ms: 0.3,
            gpu_compute_ms: 0.3,
            pcie_transfer_ms: 0.0004,
            pcie_transfer_sum_ms: 0.0008,
            pcie_bytes: 16_000, // 16_000 / (0.0004 * 1e6) = 40.0 GB/s
            cpu_worker_ms: 0.1,
            cpu_worker_sum_ms: 0.2,
            cpu_dispatches: 2,
            nvme_io_ms: 0.0002,
            nvme_io_sum_ms: 0.0002,
            nvme_bytes: 4_096, // 4_096 / (0.0002 * 1e6) = 20.48 GB/s
            ..StepTelemetry::default()
        };
        let slow =
            StepTelemetry { step_wall_ms: 2.0, pcie_transfer_ms: 1.0, pcie_bytes: 1_000_000, ..Default::default() };
        let med_iter = fast.clone();
        fast.step_wall_ms = 0.2;
        let samples = vec![fast, med_iter, slow];
        let lats = vec![200.0, 500.0, 2000.0];

        let (raw, disp) = select_median_telemetry(&lats, &samples);
        assert!((raw.pcie_gbps - 40.0).abs() < 1e-6);
        assert!((raw.nvme_gbps - 20.48).abs() < 1e-6);
        assert_eq!(disp.pcie_transfer_ms, 0.0, "sub-0.5us rounds to 0.000 ms for display");
        assert_eq!(disp.pcie_gbps, 40.0, "GB/s MUST be computed BEFORE display rounding");
        assert_eq!(disp.nvme_gbps, 20.48, "NVMe GB/s MUST be computed BEFORE display rounding");
        assert_eq!(disp.gpu_wait_ms, 0.1);
        assert_eq!(disp.gpu_active_ms, 0.3);
        assert_eq!(disp.pcie_transfer_sum_ms, 0.001);
        assert_eq!(disp.cpu_worker_sum_ms, 0.2);
    }

    #[test]
    fn p95_percentile_and_spec_decode_throughput_avoid_off_by_one_and_k_fabrication() {
        // 20 sorted latencies 1..=20: true P95 (linear interpolation) is strictly < max (20.0).
        let lats: Vec<f64> = (1..=20).map(|x| x as f64 * 100.0).collect();
        let p95 = compute_percentile(&lats, 0.95);
        assert!(p95 < 2000.0 && p95 > 1900.0, "expected true P95 in (1900, 2000), got {p95}");

        // K=4, AcceptedCount=1 on 1000 us round -> mean_acc=1.0, verify=4000 tok/s, effective=1000 tok/s.
        let (ma, vt, et) = compute_spec_throughput(4, 1, 1000.0, &[1, 1, 1, 1]);
        assert_eq!(ma, 1.0);
        assert!((vt - 4000.0).abs() < 1e-6);
        assert!((et - 1000.0).abs() < 1e-6);

        let (spread, cv) = compute_spread_and_cv_pct(&[100.0, 100.0, 100.0]);
        assert_eq!(spread, 0.0);
        assert_eq!(cv, 0.0);
        let (spread2, cv2) = compute_spread_and_cv_pct(&[90.0, 100.0, 110.0]);
        assert!((spread2 - 20.0).abs() < 1e-6);
        assert!(cv2 > 9.0 && cv2 < 11.0);
    }

    #[test]
    fn abba_load_stats_aggregation_preserves_per_side_rss_vram_static_and_load_ms() {
        let mut p1 = LoadTelemetry::default_for_test();
        p1.buffers_loaded = 42;
        p1.total_ms = 1200.0;
        p1.vram_static_mib = 3072.0;
        p1.vram_vmm_mib = 16384.0;
        p1.host_pinned_mib = 2048.0;
        p1.host_unpinned_anon_mib = 512.0;
        p1.host_file_mmap_mib = 28672.0;
        p1.rss_mib = 4100.0;
        p1.hwm_mib = 45000.0; // polluted process-wide VmHWM from another pass

        let mut p2 = p1.clone();
        p2.total_ms = 1400.0;
        p2.rss_mib = 4300.0;

        let agg = aggregate_load_stats(&[p1, p2]);
        assert_eq!(agg["buffers_loaded"].as_u64(), Some(42));
        assert_eq!(agg["total_ms"].as_f64(), Some(1300.0));
        assert_eq!(agg["vram_static_mib"].as_f64(), Some(3072.0));
        assert_eq!(agg["vram_vmm_mib"].as_f64(), Some(16384.0));
        assert_eq!(agg["host_pinned_mib"].as_f64(), Some(2048.0));
        assert_eq!(agg["host_unpinned_anon_mib"].as_f64(), Some(512.0));
        assert_eq!(agg["host_file_mmap_mib"].as_f64(), Some(28672.0));
        assert_eq!(agg["rss_mib"].as_f64(), Some(4200.0));
        assert_eq!(agg["hwm_mib"].as_f64(), Some(45000.0));
    }

    #[test]
    fn consistent_pairs_and_non_monotonic_workload_detection_work_accurately() {
        // Consistent positive speedup across both palindromic pairs (A0, B0) and (B1, A1).
        assert!(compute_consistent_pairs(&[("ref", 100.0), ("cand", 110.0), ("cand", 108.0), ("ref", 99.0)]));
        // Consistent regression across both pairs is also sign-consistent.
        assert!(compute_consistent_pairs(&[("ref", 100.0), ("cand", 90.0), ("cand", 91.0), ("ref", 101.0)]));
        // Thermal-drift flip: B0 > A0, B1 < A1 -> inconsistent!
        assert!(!compute_consistent_pairs(&[("ref", 100.0), ("cand", 105.0), ("cand", 95.0), ("ref", 100.0)]));
        // Single screen-only half-pair -> not confirmed across palindromic pair.
        assert!(!compute_consistent_pairs(&[("ref", 100.0), ("cand", 110.0)]));
        // Non-finite fails closed.
        assert!(!compute_consistent_pairs(&[("ref", 100.0), ("cand", f64::NAN), ("cand", 110.0), ("ref", 100.0)]));

        let parse = |s: &str| -> Vec<ScenarioSpec> { parse_and_validate_workload_str(s, "inline").unwrap() };
        let mono = parse(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            context = 1024
            seqs = 1
            [[scenarios]]
            name = "s2"
            phase = "decode"
            context = 2048
            seqs = 2
            "#,
        );
        assert!(find_non_monotonic_scenario_pair(&mono).is_none());

        let non_mono = parse(
            r#"
            [[scenarios]]
            name = "big"
            phase = "decode"
            context = 4096
            seqs = 2
            [[scenarios]]
            name = "small"
            phase = "decode"
            context = 1024
            seqs = 1
            "#,
        );
        let inv = find_non_monotonic_scenario_pair(&non_mono).expect("must detect non-monotonic drop");
        assert_eq!(inv.0, 1);
        assert_eq!(inv.1, "big");
        assert_eq!(inv.2, 8192);
        assert_eq!(inv.3, "small");
        assert_eq!(inv.4, 1024);
    }
}
