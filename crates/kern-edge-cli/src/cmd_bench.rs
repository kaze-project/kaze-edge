//! `kern-edge bench`: workload.toml throughput benchmarking with per-scenario 4-engine
//! `StepTelemetry` (`GPU / PCIe DMA / CPU / NVMe`) and optional thermal-prewarmed ABBA
//! `--compare <CAND_MANIFEST>` comparison.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kern_edge_exec::{Engine, StepTelemetry};
use kern_edge_manifest::{sha256_file, CalibRole, Manifest, Protocol, VarRole};
use kern_edge_test::compute_median;

use crate::common::{
    build_engine_from_verified, build_step_vars, calib_name_for_role, find_decode_program, find_prefill_program,
    find_spec_decode_program, kv_page_tokens, load_verified_manifest, manifest_vocab_size, populate_step_fills_batched,
    program_tokens_per_seq, read_proc_rss_hwm_mib, round2, round3, run_engine_spill_cost_check, CliPinMode,
    EngineLoadOpts, LoadTelemetry,
};
use crate::sampler::SamplingParams;

#[derive(Clone)]
pub struct BenchOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub workload: PathBuf,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
    pub context_override: Option<u64>,
    pub numa_node: Option<i32>,
    pub cpu_threads: Option<usize>,
    pub pin_mode: CliPinMode,
    pub pre_evict_cache: bool,
    pub test_spill_cost: bool,
    pub warmup: usize,
    pub iters: usize,
    pub out: Option<PathBuf>,
    pub compare: Option<PathBuf>,
    pub compare_kernels: Option<PathBuf>,
    pub compare_weights: Option<PathBuf>,
    pub compare_draft_weights: Option<PathBuf>,
    pub compare_kew_cache: Option<PathBuf>,
    pub compare_ram_budget: Option<String>,
    pub compare_workload: Option<PathBuf>,
    pub no_prewarm: bool,
    pub abba_rounds: usize,
}

#[derive(Clone, Copy)]
struct BenchSide<'a> {
    manifest: &'a Path,
    kernels: &'a Path,
    weights: Option<&'a Path>,
    draft_weights: Option<&'a Path>,
    kew_cache: Option<&'a Path>,
    ram_budget: Option<&'a str>,
    scenarios: &'a [toml::Value],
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
    tokens_per_sec: f64,
    telemetry_median: StepTelemetry,
    graph_captures: u64,
    node_updates: u64,
    dma_bytes_transferred: u64,
    nvme_bytes_read: u64,
    nvme_unique_sectors: u64,
}

fn load_and_validate_workload(path: &Path) -> Result<Vec<toml::Value>, String> {
    let workload_text =
        std::fs::read_to_string(path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let workload: toml::Value =
        toml::from_str(&workload_text).map_err(|e| format!("invalid workload `{}`: {e}", path.display()))?;
    let scenarios = workload
        .get("scenarios")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("workload `{}` missing `[[scenarios]]` array", path.display()))?;
    if scenarios.is_empty() {
        return Err(format!("workload `{}` `[[scenarios]]` array is empty", path.display()));
    }

    // Validate scenario names and phases up front (fail closed before allocating GPU arenas).
    let mut seen_names = std::collections::BTreeSet::new();
    for (idx, sc) in scenarios.iter().enumerate() {
        let name = sc.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
        if !seen_names.insert(name) {
            return Err(format!("workload `{}` contains duplicate scenario name `{name}`", path.display()));
        }
        let phase = sc.get("phase").and_then(|v| v.as_str()).ok_or_else(|| {
            format!("bench scenario #{idx} (`{name}`) missing required `phase` (expected `prefill`, `decode`, or `spec_decode`)")
        })?;
        if !matches!(phase, "prefill" | "decode" | "spec_decode") {
            return Err(format!(
                "bench scenario #{idx} (`{name}`) has unknown phase `{phase}` (expected `prefill`, `decode`, or `spec_decode`)"
            ));
        }
    }
    Ok(scenarios.clone())
}

pub fn run(opts: BenchOpts) -> Result<(), String> {
    let scenarios = load_and_validate_workload(&opts.workload)?;

    if let Some(ref cand_manifest) = opts.compare {
        let cand_scenarios = match opts.compare_workload.as_deref() {
            Some(cw) => Some(load_and_validate_workload(cw)?),
            None => None,
        };
        let report =
            run_compare_abba(&opts, &scenarios, cand_manifest, cand_scenarios.as_deref().unwrap_or(&scenarios))?;
        return emit_report(opts.out.as_deref(), &report);
    }

    let side = BenchSide {
        manifest: &opts.manifest,
        kernels: &opts.kernels,
        weights: opts.weights.as_deref(),
        draft_weights: opts.draft_weights.as_deref(),
        kew_cache: opts.kew_cache.as_deref(),
        ram_budget: opts.ram_budget.as_deref(),
        scenarios: &scenarios,
    };
    let report = run_single_manifest(&opts, side)?;
    emit_report(opts.out.as_deref(), &report)
}

fn emit_report(out_path: Option<&Path>, report: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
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
    let manifest_sha256 =
        sha256_file(side.manifest).map_err(|e| format!("hash manifest `{}`: {e}", side.manifest.display()))?;
    let (verified, machine) = load_verified_manifest(side.manifest, opts.machine.as_deref())?;
    let proto = Protocol::check_with_machine(&verified, machine.as_ref()).ok();
    let effective_kv_backing =
        compute_effective_kv_backing(opts, side.ram_budget, verified.manifest(), proto.as_ref(), side.scenarios);

    let (mut engine, load_tel) = build_engine_from_verified(
        verified,
        machine,
        Some(manifest_sha256),
        &EngineLoadOpts {
            manifest_path: side.manifest,
            machine_path: opts.machine.as_deref(),
            gpu: opts.gpu,
            kernels_dir: side.kernels,
            ram_budget: side.ram_budget,
            nvme_dir: &opts.nvme_dir,
            expert_cache_mib: opts.expert_cache_mib,
            kv_resident: opts.kv_resident,
            kv_backing_pages: effective_kv_backing,
            weights_dir: side.weights,
            draft_weights_dir: side.draft_weights,
            kew_cache_dir: side.kew_cache,
            numa_node_override: opts.numa_node,
            cpu_threads_override: opts.cpu_threads,
            pin_mode: opts.pin_mode,
            pre_evict_cache: opts.pre_evict_cache,
        },
    )?;
    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| e.to_string())?;
    engine.run_init_programs().map_err(|e| e.to_string())?;
    Ok((engine, load_tel))
}

fn scenario_weight(sc: &toml::Value) -> f64 {
    sc.get("weight").and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64))).unwrap_or(1.0)
}

fn validate_compare_workloads(ref_scenarios: &[toml::Value], cand_scenarios: &[toml::Value]) -> Result<(), String> {
    let ref_weights: BTreeMap<&str, f64> = ref_scenarios
        .iter()
        .map(|sc| (sc.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed"), scenario_weight(sc)))
        .collect();
    let mut matched = 0usize;
    for sc in cand_scenarios {
        let name = sc.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
        if let Some(&rw) = ref_weights.get(name) {
            let cw = scenario_weight(sc);
            if (rw - cw).abs() > 1e-6 {
                return Err(format!(
                    "scenario `{name}` weight mismatch between reference ({rw}) and candidate ({cw}) workloads"
                ));
            }
            matched += 1;
        }
    }
    if matched == 0 {
        return Err("no matching scenario names between reference and candidate workloads for `--compare`".to_string());
    }
    Ok(())
}

/// Runs thermal-prewarmed ABBA interleaved comparison (`A, B, B, A` when `abba_rounds >= 2`,
/// or `A, B` when `abba_rounds == 1`) safely dropping each engine between passes so full
/// multi-layer models never exceed single-GPU VRAM. Prewarm runs in-place on pass 0's loaded
/// engine (then resets sequence/cache state) to avoid an extra full-model disk reload.
fn run_compare_abba(
    opts: &BenchOpts,
    ref_scenarios: &[toml::Value],
    cand_manifest: &Path,
    cand_scenarios: &[toml::Value],
) -> Result<serde_json::Value, String> {
    // Fail closed on disjoint scenario sets or weight mismatches before loading any GPU engine.
    validate_compare_workloads(ref_scenarios, cand_scenarios)?;
    let ref_side = BenchSide {
        manifest: opts.manifest.as_path(),
        kernels: opts.kernels.as_path(),
        weights: opts.weights.as_deref(),
        draft_weights: opts.draft_weights.as_deref(),
        kew_cache: opts.kew_cache.as_deref(),
        ram_budget: opts.ram_budget.as_deref(),
        scenarios: ref_scenarios,
    };
    let cand_side = BenchSide {
        manifest: cand_manifest,
        kernels: opts.compare_kernels.as_deref().unwrap_or(opts.kernels.as_path()),
        weights: opts.compare_weights.as_deref(),
        draft_weights: opts.compare_draft_weights.as_deref(),
        kew_cache: opts.compare_kew_cache.as_deref(),
        ram_budget: opts.compare_ram_budget.as_deref(),
        scenarios: cand_scenarios,
    };
    let rounds = opts.abba_rounds.clamp(1, 4);
    let schedule: Vec<(&str, BenchSide<'_>)> = if rounds == 1 {
        vec![("ref", ref_side), ("cand", cand_side)]
    } else {
        let mut seq = Vec::with_capacity(rounds * 2);
        for r in 0..rounds {
            if r % 2 == 0 {
                seq.push(("ref", ref_side));
                seq.push(("cand", cand_side));
            } else {
                seq.push(("cand", cand_side));
                seq.push(("ref", ref_side));
            }
        }
        seq
    };

    let mut ref_runs: BTreeMap<String, Vec<ScenarioRun>> = BTreeMap::new();
    let mut cand_runs: BTreeMap<String, Vec<ScenarioRun>> = BTreeMap::new();
    let mut ref_model = String::new();
    let mut cand_model = String::new();
    let mut pass_summaries = Vec::new();

    for (idx, &(side_label, side)) in schedule.iter().enumerate() {
        let do_prewarm = idx == 0 && !opts.no_prewarm;
        let (model_name, sc_runs, weighted_score) = measure_manifest_scenarios(opts, side, do_prewarm)?;
        if side_label == "ref" {
            ref_model = model_name.clone();
            for sr in &sc_runs {
                ref_runs.entry(sr.name.clone()).or_default().push(sr.clone());
            }
        } else {
            cand_model = model_name.clone();
            for sr in &sc_runs {
                cand_runs.entry(sr.name.clone()).or_default().push(sr.clone());
            }
        }
        pass_summaries.push(serde_json::json!({
            "pass": idx,
            "side": side_label,
            "model": model_name,
            "weighted_score": round3(weighted_score),
        }));
    }

    let mut comparisons = Vec::new();
    let mut ref_log_sum = 0.0f64;
    let mut cand_log_sum = 0.0f64;
    let mut weight_total = 0.0f64;

    for (name, r_list) in &ref_runs {
        let Some(c_list) = cand_runs.get(name) else {
            continue;
        };
        let ref_med_us = compute_median(&r_list.iter().map(|s| s.median_us).collect::<Vec<_>>());
        let cand_med_us = compute_median(&c_list.iter().map(|s| s.median_us).collect::<Vec<_>>());
        let ref_first = r_list.first();
        let cand_first = c_list.first();
        let ref_rows = ref_first.map_or(1, |s| s.total_rows) as f64;
        let cand_rows = cand_first.map_or(1, |s| s.total_rows) as f64;
        // Derive tok/s directly from exact median latency so median_ms and tok_s are always consistent.
        let ref_tps = if ref_med_us > 0.0 { ref_rows / (ref_med_us * 1e-6) } else { 0.0 };
        let cand_tps = if cand_med_us > 0.0 { cand_rows / (cand_med_us * 1e-6) } else { 0.0 };
        let speedup = if ref_tps > 0.0 { cand_tps / ref_tps } else { 0.0 };
        let w = cand_first.or(ref_first).map_or(1.0, |s| s.weight);
        if ref_tps > 0.0 && cand_tps > 0.0 && w > 0.0 {
            ref_log_sum += w * ref_tps.ln();
            cand_log_sum += w * cand_tps.ln();
            weight_total += w;
        }
        let ref_tel = median_telemetry(&r_list.iter().map(|s| s.telemetry_median.clone()).collect::<Vec<_>>());
        let cand_tel = median_telemetry(&c_list.iter().map(|s| s.telemetry_median.clone()).collect::<Vec<_>>());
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
            "ref_tok_s": round2(ref_tps),
            "cand_tok_s": round2(cand_tps),
            "speedup": round3(speedup),
            "delta_pct": round2((speedup - 1.0) * 100.0),
            "ref_telemetry": ref_tel,
            "cand_telemetry": cand_tel,
        });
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

    if comparisons.is_empty() {
        return Err("no matching scenario names between reference and candidate workloads for `--compare`".to_string());
    }

    let ref_score = if weight_total > 0.0 { (ref_log_sum / weight_total).exp() } else { 0.0 };
    let cand_score = if weight_total > 0.0 { (cand_log_sum / weight_total).exp() } else { 0.0 };
    let overall_speedup = if ref_score > 0.0 { cand_score / ref_score } else { 0.0 };

    Ok(serde_json::json!({
        "status": "ok",
        "mode": "abba_compare",
        "abba_rounds": rounds,
        "ref_manifest": opts.manifest.display().to_string(),
        "cand_manifest": cand_manifest.display().to_string(),
        "ref_model": ref_model,
        "cand_model": cand_model,
        "ref_weighted_score": round3(ref_score),
        "cand_weighted_score": round3(cand_score),
        "overall_speedup": round3(overall_speedup),
        "overall_delta_pct": round2((overall_speedup - 1.0) * 100.0),
        "passes": pass_summaries,
        "scenarios": comparisons,
    }))
}

fn run_single_manifest(opts: &BenchOpts, side: BenchSide<'_>) -> Result<serde_json::Value, String> {
    let (mut engine, load_tel) = init_bench_engine(opts, side)?;
    let manifest = engine.manifest().clone();

    let (sc_runs, weighted_score) = execute_scenarios(&mut engine, opts, side.scenarios)?;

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
            serde_json::json!({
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
                "tokens_per_sec": round2(s.tokens_per_sec),
                "telemetry": s.telemetry_median,
                "graph_captures": s.graph_captures,
                "node_updates": s.node_updates,
                "dma_bytes_transferred": s.dma_bytes_transferred,
                "nvme_bytes_read": s.nvme_bytes_read,
                "nvme_unique_sectors": s.nvme_unique_sectors,
            })
        })
        .collect();

    let mut report = serde_json::json!({
        "status": "ok",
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
            "total_ms": load_tel.total_ms,
            "vram_static_mib": load_tel.vram_static_mib,
            "vram_vmm_mib": load_tel.vram_vmm_mib,
            "host_pinned_mib": load_tel.host_pinned_mib,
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
    Ok(report)
}

fn measure_manifest_scenarios(
    opts: &BenchOpts,
    side: BenchSide<'_>,
    do_prewarm: bool,
) -> Result<(String, Vec<ScenarioRun>, f64), String> {
    let (mut engine, _load_tel) = init_bench_engine(opts, side)?;
    if do_prewarm {
        if let Some(first_sc) = side.scenarios.first() {
            // Strip per-scenario `warmup`/`iters` overrides so thermal prewarm always stays brief.
            let mut prewarm_sc = first_sc.clone();
            if let Some(tbl) = prewarm_sc.as_table_mut() {
                tbl.remove("warmup");
                tbl.remove("iters");
            }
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
                ..opts.clone()
            };
            let _ = execute_scenarios(&mut engine, &prewarm_opts, std::slice::from_ref(&prewarm_sc))?;
            engine
                .reset_sequence_state(false)
                .map_err(|e| format!("reset_sequence_state after thermal prewarm failed: {e}"))?;
        }
    }
    let model = engine.manifest().model.clone();
    let (runs, score) = execute_scenarios(&mut engine, opts, side.scenarios)?;
    Ok((model, runs, score))
}

/// Computes `(pos_start, seq_len)` for one decode / `spec_decode` benchmark step,
/// guaranteeing `pos_start + eff_rows_per_seq == seq_len <= eff_ctx` and `seq_len <= max_context_var`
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

fn compute_effective_kv_backing(
    opts: &BenchOpts,
    side_ram_budget: Option<&str>,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    scenarios: &[toml::Value],
) -> Option<u64> {
    if opts.kv_backing_pages.is_some() {
        return opts.kv_backing_pages;
    }
    if side_ram_budget.is_some() {
        return None;
    }
    let backing_calib_name = calib_name_for_role(manifest, protocol, CalibRole::KvBackingPages)?;
    let page_tokens = kv_page_tokens(manifest, protocol).max(1);
    let max_seqs_var =
        manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max.max(1)).unwrap_or(1);
    let max_tokens_var =
        manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map(|v| v.max.max(1)).unwrap_or(4096);
    let max_context_var = manifest.vars.values().find(|v| v.role == Some(VarRole::MaxContext)).map(|v| v.max.max(1));
    let spec_default_rows =
        find_spec_decode_program(manifest, protocol).map(|p| program_tokens_per_seq(manifest, &p) as u64).unwrap_or(1);

    let max_sc_ctx: u64 = scenarios
        .iter()
        .map(|sc| {
            let phase = sc.get("phase").and_then(|v| v.as_str()).unwrap_or("decode");
            let s = (sc.get("seqs").and_then(|v| v.as_integer()).unwrap_or(1).max(1) as u64).min(max_seqs_var);
            let default_rows = if phase == "spec_decode" { spec_default_rows } else { 1 };
            let rows = sc
                .get("rows")
                .or_else(|| sc.get("tokens"))
                .and_then(|v| v.as_integer())
                .map(|r| r.max(1) as u64)
                .unwrap_or(default_rows);
            let max_rows_per_seq_chunk = (max_tokens_var / s).max(1);
            let eff_rows_per_seq = rows.min(max_rows_per_seq_chunk);
            let sc_warmup =
                sc.get("warmup").and_then(|v| v.as_integer()).map(|x| x.max(0) as u64).unwrap_or(opts.warmup as u64);
            let sc_iters =
                sc.get("iters").and_then(|v| v.as_integer()).map(|x| x.max(1) as u64).unwrap_or(opts.iters as u64);
            let peak_ctx = if phase == "prefill" {
                let raw =
                    sc.get("context").and_then(|v| v.as_integer()).map(|c| c.max(rows as i64) as u64).unwrap_or(rows);
                max_context_var.map_or(raw, |mc| raw.min(mc))
            } else {
                let base_ctx = opts
                    .context_override
                    .unwrap_or_else(|| sc.get("context").and_then(|v| v.as_integer()).unwrap_or(16).max(1) as u64);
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

fn execute_scenarios(
    engine: &mut Engine,
    opts: &BenchOpts,
    scenarios: &[toml::Value],
) -> Result<(Vec<ScenarioRun>, f64), String> {
    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();

    let max_seqs_var =
        manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max.max(1)).unwrap_or(1);
    let max_tokens_var =
        manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map(|v| v.max.max(1)).unwrap_or(4096);
    let max_context_var = manifest.vars.values().find(|v| v.role == Some(VarRole::MaxContext)).map(|v| v.max.max(1));
    let vocab_size =
        manifest_vocab_size(&manifest, protocol.as_ref(), &engine.resolved_calib).unwrap_or(65_536).max(1) as u64;

    let mut runs = Vec::new();
    let mut weighted_log_sum = 0.0f64;
    let mut weight_total = 0.0f64;

    for (sc_idx, sc) in scenarios.iter().enumerate() {
        if sc_idx > 0 {
            engine
                .reset_sequence_state(true)
                .map_err(|e| format!("reset_sequence_state before scenario #{sc_idx} failed: {e}"))?;
        }

        let name = sc.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
        let phase = sc.get("phase").and_then(|v| v.as_str()).ok_or_else(|| {
            format!("bench scenario `{name}` missing required `phase` (expected `prefill`, `decode`, or `spec_decode`)")
        })?;
        let prog_name = match phase {
            "prefill" => find_prefill_program(&manifest, protocol.as_ref()).ok_or_else(|| {
                format!("bench scenario `{name}` requires a `prefill` program, but manifest has none")
            })?,
            "decode" => find_decode_program(&manifest, protocol.as_ref())
                .ok_or_else(|| format!("bench scenario `{name}` requires a `decode` program, but manifest has none"))?,
            "spec_decode" => find_spec_decode_program(&manifest, protocol.as_ref()).ok_or_else(|| {
                format!("bench scenario `{name}` requires a `spec_decode` program, but manifest has none")
            })?,
            other => {
                return Err(format!(
                    "bench scenario `{name}` has unknown phase `{other}` (expected `prefill`, `decode`, or `spec_decode`)"
                ));
            }
        };

        let default_rows =
            if phase == "spec_decode" { program_tokens_per_seq(&manifest, &prog_name) as u64 } else { 1 };
        let rows = sc
            .get("rows")
            .or_else(|| sc.get("tokens"))
            .and_then(|v| v.as_integer())
            .map(|r| r.max(1) as u64)
            .unwrap_or(default_rows);
        let seqs_raw = sc.get("seqs").and_then(|v| v.as_integer()).unwrap_or(1).max(1) as u64;
        let seqs = seqs_raw.min(max_seqs_var);
        let context = if phase == "prefill" {
            sc.get("context").and_then(|v| v.as_integer()).map(|c| c.max(rows as i64) as u64).unwrap_or(rows)
        } else {
            opts.context_override
                .unwrap_or_else(|| sc.get("context").and_then(|v| v.as_integer()).unwrap_or(16).max(1) as u64)
        };
        let weight = scenario_weight(sc);
        let sc_warmup = sc.get("warmup").and_then(|v| v.as_integer()).map(|x| x.max(0) as usize).unwrap_or(opts.warmup);
        let sc_iters = sc.get("iters").and_then(|v| v.as_integer()).map(|x| x.max(1) as usize).unwrap_or(opts.iters);

        let max_rows_per_seq_chunk = (max_tokens_var / seqs).max(1);
        let prefill_rows = if phase == "prefill" { max_context_var.map_or(rows, |mc| rows.min(mc)) } else { rows };
        let num_chunks = if phase == "prefill" { prefill_rows.div_ceil(max_rows_per_seq_chunk) } else { 1 };

        let st_before = engine.stats().clone();
        let mut latencies_us = Vec::with_capacity(sc_iters);
        let mut telemetries = Vec::with_capacity(sc_iters);

        let (executed_rows_per_seq, actual_total_rows, effective_context) = if phase == "prefill" {
            let eff_ctx = max_context_var.map_or(context.max(prefill_rows), |mc| context.min(mc).max(prefill_rows));
            let run_prefill_once = |engine: &mut Engine, label: &str| -> Result<(f64, StepTelemetry), String> {
                let mut iter_us = 0.0f64;
                let mut agg_tel = StepTelemetry::default();
                let mut offset = 0u64;
                while offset < prefill_rows {
                    let chunk_rows = (prefill_rows - offset).min(max_rows_per_seq_chunk);
                    let chunk_total_rows = chunk_rows.saturating_mul(seqs);
                    let chunk_seq_len = (offset + chunk_rows) as i32;
                    let vars = build_step_vars(&manifest, chunk_total_rows, seqs, chunk_seq_len as u64);
                    let mut tokens_chunk = Vec::with_capacity(chunk_total_rows as usize);
                    let mut positions_chunk = Vec::with_capacity(chunk_total_rows as usize);
                    for s in 0..seqs {
                        for i in 0..chunk_rows {
                            let pos = offset + i;
                            tokens_chunk.push((((pos + s * 31) * 7919 + 42) % vocab_size) as i64);
                            positions_chunk.push(pos as i32);
                        }
                    }
                    populate_step_fills_batched(
                        &manifest,
                        protocol.as_ref(),
                        engine.memory_mut(),
                        &tokens_chunk,
                        &positions_chunk,
                        chunk_seq_len,
                        seqs as usize,
                        chunk_rows as usize,
                        &tokens_chunk,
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

            for w in 0..sc_warmup {
                let _ = run_prefill_once(engine, &format!("warmup {w}"))?;
            }
            for it in 0..sc_iters {
                let (iter_us, tel) = run_prefill_once(engine, &format!("iter {it}"))?;
                latencies_us.push(iter_us);
                telemetries.push(tel);
            }
            (prefill_rows, prefill_rows.saturating_mul(seqs), eff_ctx)
        } else {
            let eff_rows_per_seq = rows.min(max_rows_per_seq_chunk);
            let total_rows = eff_rows_per_seq.saturating_mul(seqs);
            let tokens_vec: Vec<i64> = (0..total_rows).map(|i| ((i * 7919 + 42) % vocab_size) as i64).collect();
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

            for w in 0..sc_warmup {
                let (pos_start, seq_len_w, _) =
                    decode_step_window(context, max_context_var, eff_rows_per_seq, total_steps, w);
                let pos_w = build_positions(pos_start);
                let vars = build_step_vars(&manifest, total_rows, seqs, seq_len_w);
                populate_step_fills_batched(
                    &manifest,
                    protocol.as_ref(),
                    engine.memory_mut(),
                    &tokens_vec,
                    &pos_w,
                    seq_len_w as i32,
                    seqs as usize,
                    eff_rows_per_seq as usize,
                    &tokens_vec,
                    SamplingParams::default(),
                )?;
                engine
                    .run_program(&prog_name, &vars)
                    .map_err(|e| format!("bench scenario `{name}` warmup {w} failed: {e}"))?;
            }
            for it in 0..sc_iters {
                let (pos_start, seq_len_it, _) =
                    decode_step_window(context, max_context_var, eff_rows_per_seq, total_steps, sc_warmup + it);
                let pos_it = build_positions(pos_start);
                let vars = build_step_vars(&manifest, total_rows, seqs, seq_len_it);
                populate_step_fills_batched(
                    &manifest,
                    protocol.as_ref(),
                    engine.memory_mut(),
                    &tokens_vec,
                    &pos_it,
                    seq_len_it as i32,
                    seqs as usize,
                    eff_rows_per_seq as usize,
                    &tokens_vec,
                    SamplingParams::default(),
                )?;
                engine
                    .run_program(&prog_name, &vars)
                    .map_err(|e| format!("bench scenario `{name}` iter {it} failed: {e}"))?;
                latencies_us.push(engine.stats().last_step_us);
                telemetries.push(engine.last_telemetry().clone());
            }
            (eff_rows_per_seq, total_rows, eff_ctx)
        };

        let st_after = engine.stats().clone();
        let median_us = compute_median(&latencies_us);
        latencies_us.sort_by(|a, b| a.total_cmp(b));
        let p95_us = latencies_us[(latencies_us.len() * 95 / 100).min(latencies_us.len() - 1)];
        let tok_per_s = if median_us > 0.0 { (actual_total_rows as f64) / (median_us * 1e-6) } else { 0.0 };
        if tok_per_s > 0.0 && weight > 0.0 {
            weighted_log_sum += weight * tok_per_s.ln();
            weight_total += weight;
        }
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
            tokens_per_sec: tok_per_s,
            telemetry_median: median_telemetry(&telemetries),
            graph_captures: st_after.graph_captures.saturating_sub(st_before.graph_captures),
            node_updates: st_after.node_updates.saturating_sub(st_before.node_updates),
            dma_bytes_transferred: st_after.dma_bytes_transferred.saturating_sub(st_before.dma_bytes_transferred),
            nvme_bytes_read: st_after.nvme_bytes_read.saturating_sub(st_before.nvme_bytes_read),
            nvme_unique_sectors: st_after.nvme_unique_sectors.saturating_sub(st_before.nvme_unique_sectors),
        });
    }

    let weighted_score = if weight_total > 0.0 { (weighted_log_sum / weight_total).exp() } else { 0.0 };
    Ok((runs, weighted_score))
}

fn accumulate_telemetry(acc: &mut StepTelemetry, step: &StepTelemetry) {
    acc.step_wall_ms += step.step_wall_ms;
    acc.gpu_compute_ms += step.gpu_compute_ms;
    acc.pcie_transfer_ms += step.pcie_transfer_ms;
    acc.pcie_bytes = acc.pcie_bytes.saturating_add(step.pcie_bytes);
    acc.cpu_worker_ms += step.cpu_worker_ms;
    acc.cpu_dispatches = acc.cpu_dispatches.saturating_add(step.cpu_dispatches);
    acc.nvme_io_ms += step.nvme_io_ms;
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

fn median_u64(vals: &[u64]) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    let mut v = vals.to_vec();
    v.sort_unstable();
    let mid = v.len() / 2;
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        v[mid - 1] + (v[mid] - v[mid - 1]) / 2
    }
}

fn median_telemetry(samples: &[StepTelemetry]) -> StepTelemetry {
    if samples.is_empty() {
        return StepTelemetry::default();
    }
    let mut out = StepTelemetry {
        step_wall_ms: round3(compute_median(&samples.iter().map(|s| s.step_wall_ms).collect::<Vec<_>>())),
        gpu_compute_ms: round3(compute_median(&samples.iter().map(|s| s.gpu_compute_ms).collect::<Vec<_>>())),
        pcie_transfer_ms: round3(compute_median(&samples.iter().map(|s| s.pcie_transfer_ms).collect::<Vec<_>>())),
        pcie_bytes: median_u64(&samples.iter().map(|s| s.pcie_bytes).collect::<Vec<_>>()),
        pcie_gbps: 0.0,
        cpu_worker_ms: round3(compute_median(&samples.iter().map(|s| s.cpu_worker_ms).collect::<Vec<_>>())),
        cpu_dispatches: median_u64(&samples.iter().map(|s| s.cpu_dispatches).collect::<Vec<_>>()),
        nvme_io_ms: round3(compute_median(&samples.iter().map(|s| s.nvme_io_ms).collect::<Vec<_>>())),
        nvme_unique_sectors: median_u64(&samples.iter().map(|s| s.nvme_unique_sectors).collect::<Vec<_>>()),
        nvme_bytes: median_u64(&samples.iter().map(|s| s.nvme_bytes).collect::<Vec<_>>()),
        nvme_gbps: 0.0,
        vram_vmm_mib: round2(compute_median(&samples.iter().map(|s| s.vram_vmm_mib).collect::<Vec<_>>())),
        rss_hwm_mib: round2(compute_median(&samples.iter().map(|s| s.rss_hwm_mib).collect::<Vec<_>>())),
    };
    finalize_telemetry_bw(&mut out);
    out.pcie_gbps = round2(out.pcie_gbps);
    out.nvme_gbps = round2(out.nvme_gbps);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::verify;

    fn test_bench_opts() -> BenchOpts {
        BenchOpts {
            manifest: PathBuf::from("manifest.json"),
            kernels: PathBuf::from("build"),
            weights: None,
            draft_weights: None,
            kew_cache: None,
            workload: PathBuf::from("workload.toml"),
            machine: None,
            gpu: 0,
            ram_budget: None,
            nvme_dir: PathBuf::from("/tmp/spill"),
            expert_cache_mib: None,
            kv_resident: None,
            kv_backing_pages: None,
            context_override: None,
            numa_node: None,
            cpu_threads: None,
            pin_mode: CliPinMode::PinAfterFill,
            pre_evict_cache: false,
            test_spill_cost: false,
            warmup: 3,
            iters: 20,
            out: None,
            compare: None,
            compare_kernels: None,
            compare_weights: None,
            compare_draft_weights: None,
            compare_kew_cache: None,
            compare_ram_budget: None,
            compare_workload: None,
            abba_rounds: 2,
            no_prewarm: false,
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
        // 1. Decode right at `max_context_var = 16384`: must end at seq_len == 16384, never > 16384.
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

        // 2. Speculative decode (K=5) at `max_context_var = 16384`: max position < 16384, seq_len <= 16384.
        for step in 0..total_steps {
            let (pos_start, seq_len, eff_ctx) = decode_step_window(16_384, Some(16_384), 5, total_steps, step);
            assert_eq!(eff_ctx, 16_384);
            assert!(pos_start + 5 <= 16_384, "spec positions [{pos_start}..{}) overshot 16384", pos_start + 5);
            assert_eq!(seq_len, pos_start + 5);
        }

        // 3. Oversized `--context-override = 32768` clamps to `max_context_var = 16384`.
        let (pos_start, seq_len, eff_ctx) = decode_step_window(32_768, Some(16_384), 1, total_steps, total_steps - 1);
        assert_eq!(eff_ctx, 16_384);
        assert_eq!(pos_start, 16_383);
        assert_eq!(seq_len, 16_384);

        // 4. Small context (16) with warmup+iters = 23 wraps cleanly within [0, 16).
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
        let opts = test_bench_opts(); // warmup = 3, iters = 20

        // Context 64 (exactly 4 pages) + warmup(3) + iters(20) = 87 tokens -> ceil(87/16) = 6 pages > default 4.
        let sc_small: toml::Value = toml::from_str(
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

        // Context 2048 at max_context_var=2048 with seqs=2 clamps per-seq peak to 2048 -> 2*2048/16 = 256 pages.
        let sc_max: toml::Value = toml::from_str(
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
    fn validate_compare_workloads_fails_closed_before_gpu_load() {
        let a: Vec<toml::Value> = toml::from_str::<toml::Value>(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            weight = 0.4
            "#,
        )
        .unwrap()["scenarios"]
            .as_array()
            .unwrap()
            .clone();
        let b_ok: Vec<toml::Value> = toml::from_str::<toml::Value>(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "spec_decode"
            weight = 0.4
            "#,
        )
        .unwrap()["scenarios"]
            .as_array()
            .unwrap()
            .clone();
        let b_disjoint: Vec<toml::Value> = toml::from_str::<toml::Value>(
            r#"
            [[scenarios]]
            name = "s_other"
            phase = "decode"
            weight = 0.4
            "#,
        )
        .unwrap()["scenarios"]
            .as_array()
            .unwrap()
            .clone();
        let b_weight: Vec<toml::Value> = toml::from_str::<toml::Value>(
            r#"
            [[scenarios]]
            name = "s1"
            phase = "decode"
            weight = 0.7
            "#,
        )
        .unwrap()["scenarios"]
            .as_array()
            .unwrap()
            .clone();

        assert!(validate_compare_workloads(&a, &b_ok).is_ok());
        assert!(validate_compare_workloads(&a, &b_disjoint).unwrap_err().contains("no matching scenario names"));
        assert!(validate_compare_workloads(&a, &b_weight).unwrap_err().contains("weight mismatch"));
    }
}
