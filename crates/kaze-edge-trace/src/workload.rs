//! Trace-to-workload compiler (`kaze-edge workload --manifest <m> --trace <dir> --out <path> --json`).
//!
//! Reads rotated `*.steps.parquet` files under `--trace <dir>`, verifies `manifest_sha256` fail-closed,
//! buckets steps by `(program, shape, kv_bucket)` with real step counts as `weight`, computes
//! pre-GPU `fidelity_pct` and `worst_bucket`, and sorts emitted `[[scenarios]]` strictly in
//! monotonically non-decreasing `context * seqs` order to eliminate mid-pass VMM/expert-cache churn.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use kaze_edge_manifest::{
    sha256_hex, verify_with_gpu_ordinals, MachineConfig, Manifest, Protocol, TokensPerSeq, VarRole,
};
use serde::{Deserialize, Serialize};

use crate::parquet::{read_steps_parquet, StepRecord};
use crate::{ForcedAcceptance, SpecAcceptance};

/// JSON output contract emitted by `kaze-edge workload --manifest <m> --trace <dir> --out <p> --json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadCompileReport {
    pub pass: bool,
    pub steps: u64,
    pub buckets: u64,
    pub dropped: u64,
    pub fidelity_pct: f64,
    pub worst_bucket: String,
    pub out: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct BucketKey {
    program: String,
    rows_per_seq: u64,
    seqs: u64,
    kv_bucket: u64,
}

#[derive(Debug, Clone)]
struct BucketAccum {
    phase: String,
    rows: u64,
    seqs: u64,
    context: u64,
    count: u64,
    fidelity_sum: f64,
    acceptance: AcceptanceStats,
}

#[derive(Debug, Clone)]
struct CompiledScenario {
    name: String,
    phase: String,
    rows: u64,
    seqs: u64,
    context: u64,
    weight: u64,
    fidelity: f64,
    forced: Option<ForcedAcceptance>,
}

#[derive(Debug, Default, Clone)]
struct AcceptanceStats {
    accepted: u64,
    sequences: u64,
    histogram: BTreeMap<u64, u64>,
}

impl AcceptanceStats {
    fn observe(&mut self, step: &StepRecord, k: u64, seqs: u64) -> Result<(), String> {
        let total =
            if step.accepted_total == 0 && seqs == 1 { i64::from(step.accept_len) } else { step.accepted_total };
        let total = u64::try_from(total).map_err(|_| "negative accepted_total")?;
        if total < seqs || total > k.saturating_mul(seqs) {
            return Err(format!(
                "spec_decode {} needs a valid accepted_total for B={seqs}, K={k}. Recalibrate with --mean-accept-length, supply --spec-tokens, or use --spec-acceptance raw_verify",
                step.program
            ));
        }
        if !step.accept_lengths.is_empty() {
            let mut n = 0;
            let mut sum = 0u64;
            for raw in step.accept_lengths.split(',') {
                let len = raw.parse::<u64>().map_err(|_| "invalid accept_lengths")?;
                if !(1..=k).contains(&len) {
                    return Err(format!("accept_lengths entry {len} outside 1..={k}"));
                }
                n += 1;
                sum = sum.checked_add(len).ok_or("accept_lengths sum overflow")?;
                *self.histogram.entry(len).or_default() += 1;
            }
            if n != seqs || sum != total {
                return Err("accept_lengths disagrees with batch size or accepted_total".into());
            }
        } else if seqs == 1 {
            *self.histogram.entry(total).or_default() += 1;
        }
        self.sequences = self.sequences.checked_add(seqs).ok_or("sequence count overflow")?;
        self.accepted = self.accepted.checked_add(total).ok_or("accepted count overflow")?;
        Ok(())
    }

    fn calibration(&self, k: u64) -> Result<ForcedAcceptance, String> {
        if self.sequences == 0 {
            return Err("no speculative acceptance observations".into());
        }
        if k <= u64::from(u8::MAX) && self.histogram.values().sum::<u64>() == self.sequences {
            let probabilities = (1..=k)
                .map(|n| self.histogram.get(&n).copied().unwrap_or_default() as f64 / self.sequences as f64)
                .collect::<Vec<_>>();
            ForcedAcceptance::new(k, None, Some(&probabilities))
        } else {
            ForcedAcceptance::new(k, Some(self.accepted as f64 / self.sequences as f64), None)
        }
    }
}

fn collect_steps_parquet_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("read trace dir `{}`: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for ent in entries {
        let ent = ent.map_err(|e| format!("iterate trace dir `{}`: {e}", dir.display()))?;
        paths.push(ent.path());
    }
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_steps_parquet_files(&p, out)?;
        } else if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
            if fname.ends_with(".steps.parquet") {
                out.push(p);
            }
        }
    }
    Ok(())
}

fn parse_kv_pairs(s: &str) -> BTreeMap<&str, u64> {
    let mut map = BTreeMap::new();
    for part in s.split([',', ';', ' ']) {
        let p = part.trim();
        if let Some((k, v)) = p.split_once('=') {
            if let Ok(num) = v.trim().parse::<u64>() {
                map.insert(k.trim(), num);
            }
        }
    }
    map
}

fn resolve_program_phase(manifest: &Manifest, proto: Option<&Protocol>, program: &str) -> Option<&'static str> {
    if let Some(p) = proto {
        if p.prefill.as_ref().is_some_and(|x| x.name == program) {
            return Some("prefill");
        }
        if p.decode.as_ref().is_some_and(|x| x.name == program) {
            return Some("decode");
        }
        if p.spec_decode.iter().any(|x| x.name == program) {
            return Some("spec_decode");
        }
    }
    let spec = manifest.programs.get(program)?;
    let step = spec.step.as_ref()?;
    match step.tokens_per_seq {
        TokensPerSeq::Var(_) => Some("prefill"),
        TokensPerSeq::Fixed(1) => Some("decode"),
        TokensPerSeq::Fixed(k) if k > 1 => Some("spec_decode"),
        _ => None,
    }
}

fn extract_rows_and_seqs(
    manifest: &Manifest,
    proto: Option<&Protocol>,
    step: &StepRecord,
    phase: &str,
) -> Option<(u64, u64)> {
    let shape_kv = parse_kv_pairs(&step.shape);
    let vars_kv = parse_kv_pairs(&step.vars);

    let seqs_var_name = proto
        .and_then(|p| p.num_seqs.as_ref().map(|v| v.name.as_str()))
        .or_else(|| manifest.vars.iter().find(|(_, v)| v.role == Some(VarRole::NumSeqs)).map(|(k, _)| k.as_str()));
    let tokens_var_name = proto
        .and_then(|p| p.total_tokens.as_ref().map(|v| v.name.as_str()))
        .or_else(|| manifest.vars.iter().find(|(_, v)| v.role == Some(VarRole::TotalTokens)).map(|(k, _)| k.as_str()));

    let seqs = shape_kv
        .get("seqs")
        .or_else(|| shape_kv.get("b"))
        .or_else(|| seqs_var_name.and_then(|k| vars_kv.get(k)))
        .or_else(|| vars_kv.get("seqs"))
        .copied()
        .unwrap_or(1);
    if seqs == 0 {
        return None;
    }

    let default_rows = match manifest.programs.get(&step.program).and_then(|p| p.step.as_ref()) {
        Some(st) => match st.tokens_per_seq {
            TokensPerSeq::Fixed(k) => k.max(1),
            TokensPerSeq::Var(_) => 1,
        },
        None => 1,
    };

    let rows = shape_kv
        .get("rows")
        .copied()
        .or_else(|| shape_kv.get("t").copied().map(|t| (t / seqs).max(1)))
        .or_else(|| tokens_var_name.and_then(|k| vars_kv.get(k)).copied().map(|t| (t / seqs).max(1)))
        .or_else(|| vars_kv.get("tokens").copied().map(|t| (t / seqs).max(1)))
        .unwrap_or(default_rows);

    if rows == 0 {
        return None;
    }
    let _ = phase;
    Some((rows, seqs))
}

/// Snaps a raw KV token count to the smallest manifest `max_context` bucket `>= kv` (or a clean
/// power-of-two bucket `>= 16` when the manifest declares no `max_context` buckets), clamping
/// against an optional upper bound (`max_context`) without arithmetic overflow.
pub fn snap_kv_bucket_bounded(kv: u64, manifest_buckets: &[u64], max_context: Option<u64>) -> u64 {
    let mut kv = kv.max(1);
    if let Some(mc) = max_context {
        kv = kv.min(mc.max(1));
    }
    if !manifest_buckets.is_empty() {
        for &b in manifest_buckets {
            if b >= kv {
                return max_context.map_or(b, |mc| b.min(mc.max(1)));
            }
        }
        let last = *manifest_buckets.last().unwrap_or(&kv);
        return max_context.map_or(last, |mc| last.min(mc.max(1)));
    }
    let snapped = if kv <= 16 {
        16
    } else if kv > (1u64 << 63) {
        u64::MAX
    } else {
        kv.next_power_of_two()
    };
    max_context.map_or(snapped, |mc| snapped.min(mc.max(1)))
}

/// Snaps a raw KV token count to the smallest manifest `max_context` bucket `>= kv` (or a clean
/// power-of-two bucket `>= 16` when the manifest declares no `max_context` buckets).
pub fn snap_kv_bucket(kv: u64, manifest_buckets: &[u64]) -> u64 {
    snap_kv_bucket_bounded(kv, manifest_buckets, None)
}

fn sanitize_ident(s: &str) -> String {
    let clean: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    clean.trim_matches('_').to_string()
}

fn sanitize_scenario_name(program: &str, shape: &str, kv_bucket: u64) -> String {
    let clean_prog = sanitize_ident(program);
    let prog = if clean_prog.is_empty() { "prog" } else { clean_prog.as_str() };
    let clean_shape = sanitize_ident(shape);
    if clean_shape.is_empty() {
        format!("{prog}_kv{kv_bucket}")
    } else {
        format!("{prog}_{clean_shape}_kv{kv_bucket}")
    }
}

/// Compiles rotated `*.steps.parquet` serving traces into a monotonic `workload.toml` verified
/// against `manifest_path`'s SHA-256.
pub fn compile_trace_to_workload(
    manifest_path: &Path,
    trace_dir: &Path,
    out_path: &Path,
) -> Result<WorkloadCompileReport, String> {
    compile_trace_to_workload_with_machine(manifest_path, None, trace_dir, out_path)
}

/// Compiles rotated `*.steps.parquet` serving traces into a monotonic `workload.toml` verified
/// against `manifest_path`'s SHA-256 and optional `machine_path` calibration overrides.
pub fn compile_trace_to_workload_with_machine(
    manifest_path: &Path,
    machine_path: Option<&Path>,
    trace_dir: &Path,
    out_path: &Path,
) -> Result<WorkloadCompileReport, String> {
    compile_trace_to_workload_with_options(
        manifest_path,
        trace_dir,
        out_path,
        WorkloadCompileOptions { machine_path, ..Default::default() },
    )
}

/// Default to trace-calibrated replay unless an explicit prompt requests natural acceptance.
#[derive(Default)]
pub struct WorkloadCompileOptions<'a> {
    pub machine_path: Option<&'a Path>,
    pub gpu_ordinals: &'a [u32],
    pub spec_tokens: Option<&'a [u32]>,
    pub spec_acceptance: Option<SpecAcceptance>,
    pub mean_accept_length: Option<f64>,
    pub accept_length_probs: Option<&'a [f64]>,
    pub acceptance_seed: Option<u32>,
}

/// Resolve and validate every speculative bucket before replacing the workload.
pub fn compile_trace_to_workload_with_options(
    manifest_path: &Path,
    trace_dir: &Path,
    out_path: &Path,
    opts: WorkloadCompileOptions<'_>,
) -> Result<WorkloadCompileReport, String> {
    let WorkloadCompileOptions {
        machine_path,
        gpu_ordinals,
        spec_tokens,
        spec_acceptance,
        mean_accept_length,
        accept_length_probs,
        acceptance_seed,
    } = opts;
    let mode =
        spec_acceptance.unwrap_or(if spec_tokens.is_some() { SpecAcceptance::Natural } else { SpecAcceptance::Forced });
    let calibrated = mean_accept_length.is_some() || accept_length_probs.is_some();
    if spec_tokens.is_some() != (mode == SpecAcceptance::Natural) || spec_tokens.is_some_and(<[u32]>::is_empty) {
        return Err("--spec-tokens is required for natural acceptance and forbidden in other modes".into());
    }
    if mode != SpecAcceptance::Forced && (calibrated || acceptance_seed.is_some()) {
        return Err("only forced acceptance supports calibration and seed options".into());
    }
    if mean_accept_length.is_some() && accept_length_probs.is_some() {
        return Err("choose only one of --mean-accept-length and --accept-length-probs".into());
    }
    let manifest_bytes =
        std::fs::read(manifest_path).map_err(|e| format!("read manifest `{}`: {e}", manifest_path.display()))?;
    let expected_sha = sha256_hex(&manifest_bytes);
    let manifest_str = std::str::from_utf8(&manifest_bytes)
        .map_err(|e| format!("manifest `{}` is not valid UTF-8: {e}", manifest_path.display()))?;
    let manifest = Manifest::from_json_str(manifest_str).map_err(|e| e.to_string())?;
    let machine_cfg = match machine_path {
        Some(mp) => {
            let text = std::fs::read_to_string(mp).map_err(|e| format!("read machine `{}`: {e}", mp.display()))?;
            Some(MachineConfig::from_toml_str(&text).map_err(|e| format!("parse machine `{}`: {e}", mp.display()))?)
        }
        None => None,
    };
    let verified =
        verify_with_gpu_ordinals(&manifest, machine_cfg.as_ref(), gpu_ordinals).map_err(|r| r.to_string())?;
    let proto = Protocol::check_with_machine(&verified, machine_cfg.as_ref()).ok();

    let max_context_var = manifest.vars.values().find(|v| v.role == Some(VarRole::MaxContext));
    let max_context_limit = max_context_var.map(|v| v.max);
    let max_total_tokens_limit =
        manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map(|v| v.max.max(1));
    let max_seqs_limit = proto
        .as_ref()
        .and_then(|p| p.num_seqs.as_ref())
        .map(|v| v.max.max(1))
        .or_else(|| manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max.max(1)))
        .unwrap_or(1);
    let mut manifest_kv_buckets: Vec<u64> = max_context_var.map(|v| v.buckets.clone()).unwrap_or_default();
    manifest_kv_buckets.sort_unstable();
    manifest_kv_buckets.dedup();

    let mut parquet_files = Vec::new();
    collect_steps_parquet_files(trace_dir, &mut parquet_files)?;
    if parquet_files.is_empty() {
        return Err(format!("no `*.steps.parquet` files found under `{}`", trace_dir.display()));
    }

    let mut total_steps = 0u64;
    let mut dropped = 0u64;
    let mut buckets: BTreeMap<BucketKey, BucketAccum> = BTreeMap::new();

    for pfile in &parquet_files {
        let (meta, rows) = read_steps_parquet(pfile)?;
        if !meta.manifest_sha256.eq_ignore_ascii_case(&expected_sha) {
            return Err(format!(
                "trace `{}` manifest_sha256 mismatch: trace has `{}`, target manifest `{}` is `{expected_sha}`",
                pfile.display(),
                meta.manifest_sha256,
                manifest_path.display()
            ));
        }
        for step in rows {
            total_steps += 1;
            let Some(phase) = resolve_program_phase(&manifest, proto.as_ref(), &step.program) else {
                dropped += 1;
                continue;
            };
            let Some((raw_rows_per_seq, raw_seqs)) = extract_rows_and_seqs(&manifest, proto.as_ref(), &step, phase)
            else {
                dropped += 1;
                continue;
            };
            if step.kv < 0 {
                dropped += 1;
                continue;
            }
            // Clamp `seqs` and `rows_per_seq` to the manifest's declared bounds so generated
            // `serve.toml` scenarios always pass `scripts/check.py` and `bench --fail-on-dropped`.
            let prog_step = manifest.programs.get(&step.program).and_then(|p| p.step.as_ref());
            let fixed_rows = prog_step.and_then(|st| match st.tokens_per_seq {
                TokensPerSeq::Fixed(k) => Some(k.max(1)),
                TokensPerSeq::Var(_) => None,
            });
            let prog_max_seqs = prog_step.map(|st| st.max_seqs.max(1)).unwrap_or(max_seqs_limit);
            let mut seqs = raw_seqs.clamp(1, max_seqs_limit.min(prog_max_seqs));
            if let (Some(k), Some(mt)) = (fixed_rows, max_total_tokens_limit) {
                seqs = seqs.min((mt / k).max(1));
            }
            let per_seq_chunk_cap = max_total_tokens_limit.map(|mt| (mt / seqs).max(1));
            let mut rows_per_seq = fixed_rows.unwrap_or_else(|| raw_rows_per_seq.max(1));
            if let Some(cap) = per_seq_chunk_cap {
                rows_per_seq = rows_per_seq.min(cap);
            }
            if let Some(mc) = max_context_limit {
                rows_per_seq = rows_per_seq.min(mc.max(1));
            }
            let raw_kv_actual = (step.kv as u64).max(raw_rows_per_seq);
            let raw_kv = (step.kv as u64).max(rows_per_seq);
            let kv_bucket = snap_kv_bucket_bounded(raw_kv, &manifest_kv_buckets, max_context_limit).max(rows_per_seq);
            let kv_bucket = max_context_limit.map_or(kv_bucket, |mc| kv_bucket.min(mc.max(1)));

            let was_clamped = rows_per_seq != raw_rows_per_seq
                || seqs != raw_seqs
                || max_context_limit.is_some_and(|mc| raw_kv_actual > mc.max(1));
            if was_clamped {
                dropped += 1;
            }
            let kv_fid = (kv_bucket.min(raw_kv_actual) as f64) / (kv_bucket.max(raw_kv_actual).max(1) as f64);
            let rows_fid =
                (rows_per_seq.min(raw_rows_per_seq) as f64) / (rows_per_seq.max(raw_rows_per_seq).max(1) as f64);
            let seqs_fid = (seqs.min(raw_seqs) as f64) / (seqs.max(raw_seqs).max(1) as f64);
            let step_fidelity = (kv_fid * rows_fid * seqs_fid).clamp(0.0, 1.0);

            let key = BucketKey { program: step.program.clone(), rows_per_seq, seqs, kv_bucket };
            let entry = buckets.entry(key).or_insert_with(|| BucketAccum {
                phase: phase.to_string(),
                rows: rows_per_seq,
                seqs,
                context: kv_bucket,
                count: 0,
                fidelity_sum: 0.0,
                acceptance: AcceptanceStats::default(),
            });
            if phase == "spec_decode" && mode == SpecAcceptance::Forced && !calibrated {
                entry.acceptance.observe(&step, rows_per_seq, raw_seqs)?;
            }
            entry.count += 1;
            entry.fidelity_sum += step_fidelity;
        }
    }

    if buckets.is_empty() {
        return Err(format!(
            "trace `{}` produced 0 valid workload buckets (total_steps={total_steps}, dropped={dropped})",
            trace_dir.display()
        ));
    }

    if (calibrated || acceptance_seed.is_some()) && !buckets.values().any(|b| b.phase == "spec_decode") {
        return Err("forced calibration or seed supplied but the trace contains no speculative steps".into());
    }

    let mut scenarios: Vec<CompiledScenario> = Vec::with_capacity(buckets.len());
    let mut kept_fidelity_sum = 0.0f64;
    let mut worst_bucket = String::new();
    let mut worst_fidelity = f64::INFINITY;
    let mut worst_weight = 0u64;

    let mut emitted_names: BTreeSet<String> = BTreeSet::new();
    for (key, acc) in &buckets {
        let mean_fid = if acc.count > 0 { acc.fidelity_sum / (acc.count as f64) } else { 0.0 };
        kept_fidelity_sum += acc.fidelity_sum;
        let canonical_shape = format!("rows={},seqs={}", key.rows_per_seq, key.seqs);
        let bucket_label = format!("{}:{canonical_shape}:kv={}", key.program, key.kv_bucket);
        if mean_fid < worst_fidelity - 1e-12 || ((mean_fid - worst_fidelity).abs() <= 1e-12 && acc.count > worst_weight)
        {
            worst_fidelity = mean_fid;
            worst_weight = acc.count;
            worst_bucket = bucket_label;
        }
        let base_name = sanitize_scenario_name(&key.program, &canonical_shape, key.kv_bucket);
        let mut unique_name = base_name.clone();
        let mut suffix = 1usize;
        while !emitted_names.insert(unique_name.clone()) {
            unique_name = format!("{base_name}_{suffix}");
            suffix += 1;
        }

        scenarios.push(CompiledScenario {
            name: unique_name,
            phase: acc.phase.clone(),
            rows: acc.rows,
            seqs: acc.seqs,
            context: acc.context,
            weight: acc.count,
            fidelity: mean_fid,
            forced: if acc.phase == "spec_decode" && mode == SpecAcceptance::Forced {
                Some(if calibrated {
                    ForcedAcceptance::new(acc.rows, mean_accept_length, accept_length_probs)?
                } else {
                    acc.acceptance.calibration(acc.rows)?
                })
            } else {
                None
            },
        });
    }

    // Automatically sort `[[scenarios]]` in strictly monotonically non-decreasing `context * seqs`
    // order so `kaze-edge bench` never suffers mid-pass VMM/expert-cache churn.
    scenarios.sort_by(|a, b| {
        a.context
            .saturating_mul(a.seqs)
            .cmp(&b.context.saturating_mul(b.seqs))
            .then_with(|| a.context.cmp(&b.context))
            .then_with(|| a.seqs.cmp(&b.seqs))
            .then_with(|| a.phase.cmp(&b.phase))
            .then_with(|| a.rows.cmp(&b.rows))
            .then_with(|| a.name.cmp(&b.name))
    });

    let fidelity_pct =
        if total_steps > 0 { ((kept_fidelity_sum / (total_steps as f64)) * 10000.0).round() / 100.0 } else { 0.0 };

    let mut toml_out = String::new();
    toml_out.push_str("# Generated by `kaze-edge workload --trace`\n");
    toml_out.push_str(&format!("# manifest_sha256 = \"{expected_sha}\"\n"));
    toml_out.push_str(&format!(
        "# steps = {total_steps}, buckets = {}, dropped = {dropped}, fidelity_pct = {fidelity_pct:.2}\n\n",
        scenarios.len()
    ));

    for sc in &scenarios {
        toml_out.push_str("[[scenarios]]\n");
        toml_out.push_str(&format!("name = {}\n", toml::Value::String(sc.name.clone())));
        toml_out.push_str(&format!("phase = {}\n", toml::Value::String(sc.phase.clone())));
        toml_out.push_str(&format!("rows = {}\n", sc.rows));
        toml_out.push_str(&format!("seqs = {}\n", sc.seqs));
        toml_out.push_str(&format!("context = {}\n", sc.context));
        if sc.phase == "spec_decode" {
            toml_out.push_str(&format!("acceptance = \"{}\"\n", mode.as_str()));
        }
        if let Some(calibration) = &sc.forced {
            match calibration {
                ForcedAcceptance::Mean(m) => toml_out.push_str(&format!("mean_accept_length = {m:?}\n")),
                ForcedAcceptance::Probabilities(p) => toml_out.push_str(&format!("accept_length_probs = {p:?}\n")),
            }
            if let Some(seed) = acceptance_seed {
                toml_out.push_str(&format!("acceptance_seed = {seed}\n"));
            }
        } else if sc.phase == "spec_decode" && mode == SpecAcceptance::Natural {
            let needed = sc.context.saturating_sub(sc.rows).max(1);
            let ids = spec_tokens.unwrap_or_default();
            if (ids.len() as u64) < needed {
                return Err(format!(
                    "spec_decode scenario `{}` requires --spec-tokens <JSON array file> with at least {needed} token IDs (got {}), traces contain no prompts",
                    sc.name, ids.len()
                ));
            }
            let tokens = toml::Value::Array(
                ids[..needed as usize].iter().map(|&id| toml::Value::Integer(i64::from(id))).collect(),
            );
            toml_out.push_str(&format!("tokens = {tokens}\n"));
        }
        toml_out.push_str(&format!("weight = {}\n", sc.weight));
        toml_out.push_str(&format!("# bucket_fidelity_pct = {:.2}\n\n", sc.fidelity * 100.0));
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create workload output dir `{}`: {e}", parent.display()))?;
        }
    }
    std::fs::write(out_path, toml_out).map_err(|e| format!("write workload `{}`: {e}", out_path.display()))?;

    Ok(WorkloadCompileReport {
        pass: true,
        steps: total_steps,
        buckets: scenarios.len() as u64,
        dropped,
        fidelity_pct,
        worst_bucket,
        out: out_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(total: i64, lengths: &str) -> StepRecord {
        StepRecord {
            seq: 0,
            program: "verify".into(),
            shape: String::new(),
            vars: String::new(),
            kv: 0,
            graph: false,
            start_ns: 0,
            end_ns: 1,
            accept_len: 2,
            accepted_total: total,
            accept_lengths: lengths.into(),
            vmm_kv_mib: 0.0,
            vmm_expert_mib: 0.0,
            expert_cache_hit_permille: 0,
            pcie_h2d_bytes: 0,
            nvme_read_bytes: 0,
        }
    }

    #[test]
    fn partial_histograms_fall_back_to_exact_sequence_weighted_means() {
        let mut stats = AcceptanceStats::default();
        stats.observe(&record(5, "4,1"), 4, 2).unwrap();
        stats.observe(&record(23, ""), 4, 9).unwrap();
        assert_eq!(stats.calibration(4).unwrap(), ForcedAcceptance::Mean(28.0 / 11.0));
        let mut legacy = AcceptanceStats::default();
        legacy.observe(&record(0, ""), 4, 1).unwrap();
        assert_eq!(legacy.calibration(4).unwrap(), ForcedAcceptance::Probabilities(vec![0.0, 1.0, 0.0, 0.0]));
    }

    #[test]
    fn invalid_totals_and_incomplete_lengths_cannot_calibrate_a_bucket() {
        for (total, lengths) in
            [(-1, ""), (0, ""), (1, ""), (9, ""), (4, "4,1"), (5, "4"), (5, "4,0,1"), (5, "x,1"), (6, "5,1")]
        {
            assert!(AcceptanceStats::default().observe(&record(total, lengths), 4, 2).is_err());
        }
    }
}
