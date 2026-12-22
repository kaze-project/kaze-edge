//! Built-in reference-free mathematical invariants suite (`kaze-edge test invariants`):
//! - Eager == CUDA Graph numerical & execution invariance
//! - Single-chunk == multi-chunk prefill logits invariance
//! - Forced LRU eviction (warm vs cold cache) logits invariance
//! - Elastic CUDA VMM shrink/grow `base_dev_ptr` + logits invariance
//! - `--ram-budget` NVMe overflow logits invariance
//! - `SpillCost` DRAM -> NVMe admissibility boundary invariant

use std::collections::BTreeMap;

use kaze_edge_manifest::{resolve_buffer_bytes, DType, EvalEnv, EvalError};
use kaze_edge_pool::{SpillCostParams, DEFAULT_SPILL_COST_MIN_RATIO};
use serde::{Deserialize, Serialize};

use crate::compare::{
    checked_elems_from_bytes, compare_logits_bytes, compare_tensors_bytes, LogitsMetrics, TensorMetrics,
};
use crate::{ReplayTarget, TestError};

/// Default minimum cosine similarity for same-kernel mathematical invariant checks.
pub const DEFAULT_INVARIANT_COS_TOL: f64 = 0.9999;

/// Default maximum symmetric KL divergence (nats) for same-kernel mathematical invariant checks.
pub const DEFAULT_INVARIANT_KL_TOL: f64 = 1e-4;

/// Numerical tolerance thresholds for same-kernel mathematical invariant checks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InvariantTolerances {
    pub cos_tol: f64,
    pub kl_tol: f64,
}

impl Default for InvariantTolerances {
    fn default() -> Self {
        Self { cos_tol: DEFAULT_INVARIANT_COS_TOL, kl_tol: DEFAULT_INVARIANT_KL_TOL }
    }
}

/// Outcome of a single reference-free mathematical invariant check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InvariantStatus {
    Pass,
    Fail,
    /// Check could not execute even though it was requested or required (yields exit 2).
    #[serde(rename = "skip", alias = "skipped")]
    Skipped,
    /// Check does not apply to this model architecture (e.g. dense model without `BytePool`);
    /// yields exit 0 as long as at least one check passes and no check fails or is skipped.
    NotApplicable,
}

/// Detailed result of one reference-free mathematical invariant check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvariantResult {
    #[serde(alias = "name")]
    pub id: String,
    pub status: InvariantStatus,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits_metrics: Option<LogitsMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_metrics: Option<TensorMetrics>,
}

impl InvariantResult {
    /// Constructs a [`InvariantStatus::Skipped`] result (yields exit code `2`).
    pub fn skipped(id: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            status: InvariantStatus::Skipped,
            detail: detail.into(),
            logits_metrics: None,
            tensor_metrics: None,
        }
    }

    /// Constructs a [`InvariantStatus::NotApplicable`] result (yields exit code `0` when paired with passing checks).
    pub fn not_applicable(id: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            status: InvariantStatus::NotApplicable,
            detail: detail.into(),
            logits_metrics: None,
            tensor_metrics: None,
        }
    }
}

/// Aggregated report across all executed reference-free invariant checks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InvariantsReport {
    pub pass: bool,
    #[serde(alias = "results")]
    pub invariants: Vec<InvariantResult>,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    #[serde(default)]
    pub not_applicable: usize,
}

impl InvariantsReport {
    /// Builds an aggregated report from a list of individual invariant results.
    pub fn from_results(results: Vec<InvariantResult>) -> Self {
        let mut rep = Self::default();
        for r in results {
            rep.push(r);
        }
        rep
    }

    /// Appends one [`InvariantResult`] and updates aggregate counters and `pass`.
    pub fn push(&mut self, result: InvariantResult) {
        match result.status {
            InvariantStatus::Pass => self.passed += 1,
            InvariantStatus::Fail => self.failed += 1,
            InvariantStatus::Skipped => self.skipped += 1,
            InvariantStatus::NotApplicable => self.not_applicable += 1,
        }
        self.invariants.push(result);
        self.pass = self.failed == 0 && self.skipped == 0 && self.passed > 0;
    }

    /// Returns the unified test exit code (`0 = Pass`, `1 = Fail`, `2 = Inconclusive / any skipped`).
    /// [`InvariantStatus::NotApplicable`] checks do not trigger exit `2` as long as at least one
    /// check passed and no check failed or was skipped.
    pub const fn exit_code(&self) -> i32 {
        if self.failed > 0 {
            1
        } else if self.skipped > 0 || self.passed == 0 {
            2
        } else {
            0
        }
    }
}

fn evaluate_logits_pair(
    id: &str,
    dtype: DType,
    ref_bytes: &[u8],
    cand_bytes: &[u8],
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    if ref_bytes.is_empty()
        || cand_bytes.is_empty()
        || ref_bytes.len() != cand_bytes.len()
        || checked_elems_from_bytes(dtype, ref_bytes.len()).is_none()
    {
        return InvariantResult {
            id: id.to_string(),
            status: InvariantStatus::Fail,
            detail: format!(
                "invalid or mismatched logits byte length: ref={} B, cand={} B, dtype={dtype}",
                ref_bytes.len(),
                cand_bytes.len()
            ),
            logits_metrics: None,
            tensor_metrics: None,
        };
    }

    let tm = compare_tensors_bytes(dtype, ref_bytes, cand_bytes);
    let lm = compare_logits_bytes(dtype, ref_bytes, cand_bytes);
    let ok = cos_tol.is_finite()
        && kl_tol.is_finite()
        && lm.nan_only_one_side == 0
        && lm.nan_both_sides == 0
        && lm.inf_mismatch == 0
        && tm.nan_only_one_side == 0
        && tm.nan_both_sides == 0
        && tm.inf_mismatch == 0
        && lm.cosine_similarity.is_finite()
        && lm.cosine_similarity >= cos_tol
        && lm.kl_symmetric.is_finite()
        && lm.kl_symmetric <= kl_tol;

    let detail = format!(
        "cos={:.6} (min {cos_tol:.6}), kl_sym={:.6} (max {kl_tol:.6}), top1_match={}, regret={:.6}, rel_l2={:.6}",
        lm.cosine_similarity, lm.kl_symmetric, lm.top1_match, lm.top1_regret, tm.rel_l2_error
    );

    InvariantResult {
        id: id.to_string(),
        status: if ok { InvariantStatus::Pass } else { InvariantStatus::Fail },
        detail,
        logits_metrics: Some(lm),
        tensor_metrics: Some(tm),
    }
}

fn is_worse_invariant_result(prev: &InvariantResult, cand: &InvariantResult) -> bool {
    match (prev.status, cand.status) {
        (InvariantStatus::Pass, InvariantStatus::Fail) => true,
        (InvariantStatus::Fail, InvariantStatus::Pass) => false,
        _ => {
            let p_kl = prev.logits_metrics.as_ref().map_or(0.0, |m| m.kl_symmetric);
            let c_kl = cand.logits_metrics.as_ref().map_or(0.0, |m| m.kl_symmetric);
            if c_kl.is_nan() && !p_kl.is_nan() {
                true
            } else if p_kl.is_nan() {
                false
            } else {
                c_kl > p_kl
            }
        }
    }
}

fn evaluate_logits_rows(
    id: &str,
    dtype: DType,
    ref_full: &[u8],
    cand_full: &[u8],
    row_bytes: usize,
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    if ref_full.is_empty()
        || cand_full.is_empty()
        || ref_full.len() != cand_full.len()
        || row_bytes == 0
        || ref_full.len() % row_bytes != 0
    {
        return evaluate_logits_pair(id, dtype, ref_full, cand_full, cos_tol, kl_tol);
    }
    let n_rows = ref_full.len() / row_bytes;
    let mut worst: Option<(usize, InvariantResult)> = None;
    for r in 0..n_rows {
        let start = r * row_bytes;
        let end = start + row_bytes;
        let cmp = evaluate_logits_pair(id, dtype, &ref_full[start..end], &cand_full[start..end], cos_tol, kl_tol);
        if worst.as_ref().is_none_or(|(_, prev)| is_worse_invariant_result(prev, &cmp)) {
            worst = Some((r, cmp));
        }
    }
    let (worst_row, mut res) = worst.expect("n_rows >= 1");
    if n_rows > 1 {
        res.detail = format!("rows={n_rows} worst_row={worst_row} ({})", res.detail);
    }
    res
}

fn live_and_row_bytes<T: ReplayTarget + ?Sized>(
    target: &T,
    output_buf: &str,
    dtype: DType,
    vars: &BTreeMap<String, u64>,
) -> Result<(usize, usize), TestError> {
    let total_bytes = target.buffer_size(output_buf)?;
    let min_unit_bytes = dtype.byte_width_if_whole().unwrap_or(1) as usize;
    let manifest = target.manifest();
    let live_bytes = if let Some(spec) = manifest.buffers.get(output_buf) {
        if spec.dtype != dtype {
            return Err(TestError::Invalid(format!(
                "output buffer `{output_buf}` dtype mismatch: manifest has `{}`, invariant expects `{dtype}`",
                spec.dtype
            )));
        }
        let env = EvalEnv { constants: &manifest.constants, vars, calib: target.resolved_calib() };
        match resolve_buffer_bytes(spec, &env) {
            Ok(b) => {
                let b_usize = usize::try_from(b).map_err(|_| {
                    TestError::Invalid(format!("output buffer `{output_buf}` resolved byte size {b} overflows usize"))
                })?;
                b_usize.min(total_bytes).max(min_unit_bytes.min(total_bytes))
            }
            Err(EvalError::UnknownIdent(_)) => total_bytes,
            Err(err) if spec.dtype.is_sub_byte() => {
                return Err(TestError::Invalid(format!(
                    "output buffer `{output_buf}` has invalid packed shape for `{dtype}`: {err}"
                )));
            }
            Err(_) => total_bytes,
        }
    } else {
        total_bytes
    };
    let row_bytes = if let Some(spec) = manifest.buffers.get(output_buf) {
        let env = EvalEnv { constants: &manifest.constants, vars, calib: target.resolved_calib() };
        match spec.shape.last().and_then(|d| d.eval(&env).ok()) {
            Some(v) => match dtype.checked_bytes_for_elems(v).and_then(|b| usize::try_from(b).ok()) {
                Some(rb) if rb > 0 && rb <= live_bytes => rb,
                None if dtype.is_sub_byte() => {
                    return Err(TestError::Invalid(format!(
                        "output buffer `{output_buf}` innermost dimension {v} is not valid for packed dtype `{dtype}`"
                    )));
                }
                _ => live_bytes,
            },
            None => live_bytes,
        }
    } else {
        live_bytes
    };
    Ok((live_bytes, row_bytes))
}

/// Verifies Eager vs CUDA Graph numerical & execution invariance on `program`:
/// runs an eager reference pass followed by at least 2 CUDA Graph launches (capturing on launch 1
/// if not already cached, and replaying without recapture on launch 2) so dirty monotonic doorbells
/// and unreset mailboxes are caught. Compares ALL batch rows `0..B-1` in `output_buf`.
/// Asserts `ran_eager`, zero recaptures on launch 2 (and `captures_delta == 1` when starting from a
/// cold graph cache), `launches_delta >= 2`, and `host_func_delta == 0`.
pub fn check_eager_vs_graph_invariance<T: ReplayTarget + ?Sized>(
    target: &mut T,
    program: &str,
    vars: &BTreeMap<String, u64>,
    output_buf: &str,
    dtype: DType,
    cos_tol: f64,
    kl_tol: f64,
    stage_inputs: &mut dyn FnMut(&mut T) -> Result<(), TestError>,
) -> Result<InvariantResult, TestError> {
    let prog_graph = target
        .manifest()
        .programs
        .get(program)
        .ok_or_else(|| TestError::Invalid(format!("unknown program `{program}`")))?
        .graph;
    if !prog_graph {
        return Ok(InvariantResult::not_applicable(
            "I3_graph_equivalence",
            format!("program `{program}` has graph=false"),
        ));
    }

    let (live_bytes, row_bytes) = live_and_row_bytes(target, output_buf, dtype, vars)?;

    let prev_force_eager = target.force_eager();
    let run_result = (|| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, bool, u64, u64, u64, u64, u64), TestError> {
        // 1. Eager reference run (full state + cache reset so Eager and Graph see identical residency).
        target.reset_sequence_state(false)?;
        stage_inputs(target)?;
        target.set_force_eager(true);
        let (ecap0, elaunch0, ehost0) = target.graph_stats();
        target.run_program(program, vars)?;
        let (ecap1, elaunch1, ehost1) = target.graph_stats();
        let ran_eager = ecap1 == ecap0 && elaunch1 == elaunch0 && ehost1 == ehost0;
        let mut eager_full = vec![0u8; live_bytes];
        target.copy_d2h(output_buf, &mut eager_full)?;

        // 2. CUDA Graph launch 1 (captures if cold, or replays if bucket is already cached).
        target.set_force_eager(false);
        let (gcap0, glaunch0, ghost0) = target.graph_stats();
        target.reset_sequence_state(false)?;
        stage_inputs(target)?;
        target.run_program(program, vars)?;
        let (gcap_after_1, _, _) = target.graph_stats();
        let mut graph1_full = vec![0u8; live_bytes];
        target.copy_d2h(output_buf, &mut graph1_full)?;

        // 3. CUDA Graph launch 2 (MUST replay cached graph without recapturing to catch dirty
        //    monotonic doorbells/mailboxes).
        target.reset_sequence_state(false)?;
        stage_inputs(target)?;
        target.run_program(program, vars)?;
        let (gcap1, glaunch1, ghost1) = target.graph_stats();
        let mut graph2_full = vec![0u8; live_bytes];
        target.copy_d2h(output_buf, &mut graph2_full)?;

        let launch1_captures = gcap_after_1.saturating_sub(gcap0);
        let replay_captures = gcap1.saturating_sub(gcap_after_1);
        let launches_delta = glaunch1.saturating_sub(glaunch0);
        let host_func_delta = ghost1.saturating_sub(ghost0);
        Ok((
            eager_full,
            graph1_full,
            graph2_full,
            ran_eager,
            gcap0,
            launch1_captures,
            replay_captures,
            launches_delta,
            host_func_delta,
        ))
    })();
    target.set_force_eager(prev_force_eager);

    let (
        eager_full,
        graph1_full,
        graph2_full,
        ran_eager,
        gcap0,
        launch1_captures,
        replay_captures,
        launches_delta,
        host_func_delta,
    ) = run_result?;
    let cmp_launch1 =
        evaluate_logits_rows("I3_graph_equivalence", dtype, &eager_full, &graph1_full, row_bytes, cos_tol, kl_tol);
    let cmp_replay =
        evaluate_logits_rows("I3_graph_equivalence", dtype, &eager_full, &graph2_full, row_bytes, cos_tol, kl_tol);

    let mut res = if is_worse_invariant_result(&cmp_replay, &cmp_launch1) {
        let mut r = cmp_launch1;
        r.detail = format!("launch1 mismatch ({}); replay=({})", r.detail, cmp_replay.detail);
        r
    } else {
        cmp_replay
    };

    let captures_delta = launch1_captures.saturating_add(replay_captures);
    let captures_ok = replay_captures == 0 && if gcap0 == 0 { launch1_captures == 1 } else { launch1_captures <= 1 };
    let exec_ok = ran_eager && captures_ok && launches_delta >= 2 && host_func_delta == 0;
    if !exec_ok {
        let expected_caps = if gcap0 == 0 { "1" } else { "0..=1 (replay_captures=0)" };
        res.status = InvariantStatus::Fail;
        res.detail = format!(
            "{}; execution check failed (ran_eager={ran_eager}, captures_delta={captures_delta} [expected {expected_caps}], replay_captures={replay_captures} [expected 0], launches_delta={launches_delta} [expected >=2], host_func_delta={host_func_delta} [expected 0])",
            res.detail
        );
    } else {
        res.detail = format!(
            "{}; captures_delta={captures_delta}, launches_delta={launches_delta}, host_func_delta={host_func_delta}",
            res.detail
        );
    }
    Ok(res)
}

/// Multi-step, multi-bucket Eager vs CUDA Graph invariance check on `program`:
/// resets state once and executes `steps` sequentially (without intermediate resets) under Eager
/// and then under CUDA Graph, exercising persistent KV/recurrent carry, `update_node` transitions,
/// and multiple graph buckets across all batch rows `0..B-1`. Asserts every step matches within
/// `(cos_tol, kl_tol)`, `ran_eager`, at least one cached/captured graph, `launches_delta >= steps.len()`,
/// and `host_func_delta == 0`.
pub fn check_eager_vs_graph_sequence_invariance<T: ReplayTarget + ?Sized>(
    target: &mut T,
    program: &str,
    steps: &[BTreeMap<String, u64>],
    output_buf: &str,
    dtype: DType,
    cos_tol: f64,
    kl_tol: f64,
    stage_step: &mut dyn FnMut(&mut T, usize) -> Result<(), TestError>,
) -> Result<InvariantResult, TestError> {
    if steps.len() < 2 {
        return Err(TestError::Invalid(
            "check_eager_vs_graph_sequence_invariance requires at least 2 steps".to_string(),
        ));
    }
    let prog_graph = target
        .manifest()
        .programs
        .get(program)
        .ok_or_else(|| TestError::Invalid(format!("unknown program `{program}`")))?
        .graph;
    if !prog_graph {
        return Ok(InvariantResult::not_applicable(
            "I3_graph_equivalence",
            format!("program `{program}` has graph=false"),
        ));
    }

    let prev_force_eager = target.force_eager();
    let run_result =
        (|| -> Result<(Vec<(Vec<u8>, usize)>, Vec<(Vec<u8>, usize)>, bool, u64, u64, u64, u64), TestError> {
            // 1. Multi-step eager sequence.
            target.reset_sequence_state(false)?;
            target.set_force_eager(true);
            let (ecap0, elaunch0, ehost0) = target.graph_stats();
            let mut eager_outs = Vec::with_capacity(steps.len());
            for (sidx, vars) in steps.iter().enumerate() {
                stage_step(target, sidx)?;
                target.run_program(program, vars)?;
                let (live_bytes, row_bytes) = live_and_row_bytes(target, output_buf, dtype, vars)?;
                let mut full = vec![0u8; live_bytes];
                target.copy_d2h(output_buf, &mut full)?;
                eager_outs.push((full, row_bytes));
            }
            let (ecap1, elaunch1, ehost1) = target.graph_stats();
            let ran_eager = ecap1 == ecap0 && elaunch1 == elaunch0 && ehost1 == ehost0;

            // 2. Multi-step CUDA Graph sequence.
            target.set_force_eager(false);
            let (gcap0, glaunch0, ghost0) = target.graph_stats();
            target.reset_sequence_state(false)?;
            let mut graph_outs = Vec::with_capacity(steps.len());
            for (sidx, vars) in steps.iter().enumerate() {
                stage_step(target, sidx)?;
                target.run_program(program, vars)?;
                let (live_bytes, row_bytes) = live_and_row_bytes(target, output_buf, dtype, vars)?;
                let mut full = vec![0u8; live_bytes];
                target.copy_d2h(output_buf, &mut full)?;
                graph_outs.push((full, row_bytes));
            }
            let (gcap1, glaunch1, ghost1) = target.graph_stats();

            let captures_delta = gcap1.saturating_sub(gcap0);
            let launches_delta = glaunch1.saturating_sub(glaunch0);
            let host_func_delta = ghost1.saturating_sub(ghost0);
            Ok((eager_outs, graph_outs, ran_eager, gcap0, captures_delta, launches_delta, host_func_delta))
        })();
    target.set_force_eager(prev_force_eager);

    let (eager_outs, graph_outs, ran_eager, gcap0, captures_delta, launches_delta, host_func_delta) = run_result?;

    let mut chosen: Option<(usize, InvariantResult)> = None;
    for (sidx, ((eb, row_bytes), (gb, _))) in eager_outs.iter().zip(&graph_outs).enumerate() {
        let cmp = evaluate_logits_rows("I3_graph_equivalence", dtype, eb, gb, *row_bytes, cos_tol, kl_tol);
        if chosen.as_ref().is_none_or(|(_, prev)| is_worse_invariant_result(prev, &cmp)) {
            chosen = Some((sidx, cmp));
        }
    }

    let (worst_step, mut res) = chosen.expect("steps.len() >= 2");
    let min_launches = steps.len() as u64;
    let captures_ok = gcap0 > 0 || captures_delta >= 1;
    let exec_ok = ran_eager && captures_ok && launches_delta >= min_launches && host_func_delta == 0;
    if !exec_ok {
        let expected_caps = if gcap0 == 0 { ">=1" } else { ">=0 (cached)" };
        res.status = InvariantStatus::Fail;
        res.detail = format!(
            "steps={} worst_step={} ({}); execution check failed (ran_eager={ran_eager}, captures_delta={captures_delta} [expected {expected_caps}], launches_delta={launches_delta} [expected >={min_launches}], host_func_delta={host_func_delta} [expected 0])",
            steps.len(),
            worst_step,
            res.detail
        );
    } else {
        res.detail = format!(
            "steps={} worst_step={} ({}); captures_delta={captures_delta}, launches_delta={launches_delta}, host_func_delta={host_func_delta}",
            steps.len(),
            worst_step,
            res.detail
        );
    }
    Ok(res)
}

/// Verifies single-chunk vs multi-chunk prefill logits invariance (`I1_chunk_invariance`).
pub fn check_prefill_chunk_invariance(
    dtype: DType,
    single_chunk_logits: &[u8],
    multi_chunk_logits: &[u8],
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    evaluate_logits_pair("I1_chunk_invariance", dtype, single_chunk_logits, multi_chunk_logits, cos_tol, kl_tol)
}

/// Verifies program equivalence (`I2_program_equivalence`: e.g. `prefill == decode`,
/// `decode == spec_decode`) across one or more `(label, ref_logits, cand_logits)` pairs.
pub fn check_program_equivalence_invariance(
    dtype: DType,
    pairs: &[(&str, &[u8], &[u8])],
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    if pairs.is_empty() {
        return InvariantResult::not_applicable("I2_program_equivalence", "no comparable program pairs present");
    }
    let mut worst: Option<InvariantResult> = None;
    let mut parts = Vec::with_capacity(pairs.len());
    for &(label, ref_b, cand_b) in pairs {
        let cmp = evaluate_logits_pair("I2_program_equivalence", dtype, ref_b, cand_b, cos_tol, kl_tol);
        parts.push(format!("{label}: [{}]", cmp.detail));
        if worst.as_ref().is_none_or(|prev| is_worse_invariant_result(prev, &cmp)) {
            worst = Some(cmp);
        }
    }
    let mut out = worst.expect("pairs non-empty");
    out.detail = parts.join("; ");
    out
}

/// Verifies batch isolation (`I4_batch_isolation`: batched `B >= 2` output matches independent `B = 1`
/// sequences for every slot in the batch).
pub fn check_batch_isolation_invariance(
    dtype: DType,
    slot_pairs: &[(&str, &[u8], &[u8])],
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    if slot_pairs.is_empty() {
        return InvariantResult::not_applicable("I4_batch_isolation", "batch isolation requires max_seqs >= 2");
    }
    let mut worst: Option<InvariantResult> = None;
    let mut parts = Vec::with_capacity(slot_pairs.len());
    for &(label, solo_b, batch_b) in slot_pairs {
        let cmp = evaluate_logits_pair("I4_batch_isolation", dtype, solo_b, batch_b, cos_tol, kl_tol);
        parts.push(format!("{label}: [{}]", cmp.detail));
        if worst.as_ref().is_none_or(|prev| is_worse_invariant_result(prev, &cmp)) {
            worst = Some(cmp);
        }
    }
    let mut out = worst.expect("slot_pairs non-empty");
    out.detail = parts.join("; ");
    out
}

/// Verifies logits invariance across forced LRU expert cache eviction (warm vs cold cache).
pub fn check_forced_lru_eviction_invariance(
    dtype: DType,
    warm_logits: &[u8],
    cold_evicted_logits: &[u8],
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    evaluate_logits_pair("forced_lru_eviction_invariance", dtype, warm_logits, cold_evicted_logits, cos_tol, kl_tol)
}

/// Verifies CUDA VMM elastic state resize invariance (`I5_vmm_elasticity`):
/// 1. Physical active bytes strictly shrink (`shrunk_active < orig_active`) and regrow cleanly.
/// 2. `base_dev_ptr` stays identical across shrink to `shrink_bytes` and regrow to original capacity.
/// 3. Model logits stay numerically invariant across both the shrunk and regrown runs.
pub fn check_vmm_resize_invariance<T: ReplayTarget + ?Sized>(
    target: &mut T,
    state_name: &str,
    shrink_bytes: u64,
    run_and_read: &mut dyn FnMut(&mut T) -> Result<Vec<u8>, TestError>,
    dtype: DType,
    cos_tol: f64,
    kl_tol: f64,
) -> Result<InvariantResult, TestError> {
    let Some((orig_base, orig_active)) = target.state_info(state_name) else {
        return Ok(InvariantResult {
            id: "I5_vmm_elasticity".to_string(),
            status: InvariantStatus::Skipped,
            detail: format!("state `{state_name}` not present in target"),
            logits_metrics: None,
            tensor_metrics: None,
        });
    };
    if orig_base == 0 {
        return Ok(InvariantResult {
            id: "I5_vmm_elasticity".to_string(),
            status: InvariantStatus::Skipped,
            detail: format!("state `{state_name}` has no mapped device base pointer"),
            logits_metrics: None,
            tensor_metrics: None,
        });
    }
    if shrink_bytes >= orig_active {
        return Ok(InvariantResult::skipped(
            "I5_vmm_elasticity",
            format!(
                "state `{state_name}` cannot shrink: shrink_bytes ({shrink_bytes}) >= orig_active ({orig_active}); ensure active state capacity strictly exceeds `min_bytes` (by at least one VMM chunk) to test VMM unmap/remap"
            ),
        ));
    }

    let baseline_logits = run_and_read(target)?;

    let resize_res = (|| -> Result<(u64, u64, Vec<u8>, u64, u64, Vec<u8>), TestError> {
        let shrunk_active = target.set_state_active_bytes(state_name, shrink_bytes)?;
        let (shrunk_base, _) = target
            .state_info(state_name)
            .ok_or_else(|| TestError::Invalid(format!("state `{state_name}` missing after shrink")))?;
        let shrunk_logits = run_and_read(target)?;

        let regrown_active = target.set_state_active_bytes(state_name, orig_active)?;
        let (regrown_base, _) = target
            .state_info(state_name)
            .ok_or_else(|| TestError::Invalid(format!("state `{state_name}` missing after regrow")))?;
        let regrown_logits = run_and_read(target)?;

        Ok((shrunk_active, shrunk_base, shrunk_logits, regrown_active, regrown_base, regrown_logits))
    })();

    let (shrunk_active, shrunk_base, shrunk_logits, regrown_active, regrown_base, regrown_logits) = match resize_res {
        Ok(v) => v,
        Err(e) => {
            let _ = target.set_state_active_bytes(state_name, orig_active);
            return Err(e);
        }
    };

    let actually_shrunk = shrunk_active < orig_active;
    let regrown_ok = regrown_active == orig_active;
    let ptr_invariant = shrunk_base == orig_base && regrown_base == orig_base;
    let cmp_shrink =
        evaluate_logits_pair("I5_vmm_elasticity", dtype, &baseline_logits, &shrunk_logits, cos_tol, kl_tol);
    let cmp_regrow =
        evaluate_logits_pair("I5_vmm_elasticity", dtype, &baseline_logits, &regrown_logits, cos_tol, kl_tol);

    // Report the worse numerical comparison so any regression on shrink OR regrow surfaces cleanly.
    let chosen = if is_worse_invariant_result(&cmp_shrink, &cmp_regrow) { &cmp_regrow } else { &cmp_shrink };

    let all_ok = actually_shrunk
        && regrown_ok
        && ptr_invariant
        && cmp_shrink.status == InvariantStatus::Pass
        && cmp_regrow.status == InvariantStatus::Pass;

    let detail = format!(
        "state={state_name} shrunk={actually_shrunk} regrown={regrown_ok} base_ptr_invariant={ptr_invariant} (orig={orig_base:#x}, shrunk={shrunk_base:#x}, regrown={regrown_base:#x}), active_bytes={orig_active}->{shrunk_active}->{regrown_active}; shrink=({}); regrow=({})",
        cmp_shrink.detail, cmp_regrow.detail
    );

    Ok(InvariantResult {
        id: "I5_vmm_elasticity".to_string(),
        status: if all_ok { InvariantStatus::Pass } else { InvariantStatus::Fail },
        detail,
        logits_metrics: chosen.logits_metrics.clone(),
        tensor_metrics: chosen.tensor_metrics.clone(),
    })
}

/// Verifies logits invariance when `--ram-budget` overflows eligible weights/tables to `nvme_direct`.
pub fn check_ram_budget_overflow_invariance(
    dtype: DType,
    full_ram_logits: &[u8],
    overflow_logits: &[u8],
    cos_tol: f64,
    kl_tol: f64,
) -> InvariantResult {
    evaluate_logits_pair("ram_budget_overflow_invariance", dtype, full_ram_logits, overflow_logits, cos_tol, kl_tol)
}

/// Verifies `SpillCost` admission (`kaze_edge_pool::SpillCostParams::spill_cost_admit`) across
/// representative boundary conditions:
/// - Admits when `1.25 * (write_ms + read_ms) < recompute_ms`
/// - Rejects when `1.25 * (write_ms + read_ms) >= recompute_ms`
/// - Handles zero bytes and zero/negative bandwidth safely without panic or false admission.
pub fn check_spill_cost_admissibility_invariant() -> InvariantResult {
    // 1.0 GB @ 5.0 GB/s write (200 ms) + 10.0 GB/s read (100 ms) => raw I/O = 300 ms, 1.25x threshold = 375 ms.
    let one_gb: u64 = 1_000_000_000;
    // 64 MiB @ 5.0 GB/s write (~13.42 ms) + 6.8 GB/s read (~9.87 ms) => 1.25x threshold ~ 29.11 ms.
    let kv_64mib: u64 = 64 * 1024 * 1024;

    let cases: &[(&str, f64, u64, f64, f64, bool)] = &[
        ("admit_clearly_above_threshold", 500.0, one_gb, 5.0, 10.0, true),
        ("admit_just_above_threshold", 375.1, one_gb, 5.0, 10.0, true),
        ("reject_exact_threshold_boundary", 375.0, one_gb, 5.0, 10.0, false),
        ("reject_equal_raw_io_below_margin", 300.0, one_gb, 5.0, 10.0, false),
        ("reject_recompute_cheaper_than_spill", 100.0, one_gb, 5.0, 10.0, false),
        ("admit_realistic_64mib_kv_spill", 40.0, kv_64mib, 5.0, 6.8, true),
        ("reject_realistic_64mib_kv_spill", 20.0, kv_64mib, 5.0, 6.8, false),
        ("reject_zero_bytes", 1000.0, 0, 5.0, 10.0, false),
        ("reject_zero_write_bw", 1000.0, one_gb, 0.0, 10.0, false),
        ("reject_zero_read_bw", 1000.0, one_gb, 5.0, 0.0, false),
        ("reject_negative_write_bw", 1000.0, one_gb, -5.0, 10.0, false),
        ("reject_negative_read_bw", 1000.0, one_gb, 5.0, -10.0, false),
        ("reject_zero_recompute_ms", 0.0, one_gb, 5.0, 10.0, false),
    ];

    let mut failures = Vec::new();
    for &(label, recompute_ms, bytes, write_gbps, read_gbps, expected) in cases {
        let actual =
            SpillCostParams::spill_cost_admit(recompute_ms, bytes, write_gbps, read_gbps, DEFAULT_SPILL_COST_MIN_RATIO);
        if actual != expected {
            failures.push(format!("{label}: expected {expected}, got {actual}"));
        }
    }

    if failures.is_empty() {
        InvariantResult {
            id: "spill_cost_admissibility".to_string(),
            status: InvariantStatus::Pass,
            detail: format!("all {} SpillCost boundary cases passed", cases.len()),
            logits_metrics: None,
            tensor_metrics: None,
        }
    } else {
        InvariantResult {
            id: "spill_cost_admissibility".to_string(),
            status: InvariantStatus::Fail,
            detail: format!("SpillCost boundary failures: {}", failures.join("; ")),
            logits_metrics: None,
            tensor_metrics: None,
        }
    }
}
