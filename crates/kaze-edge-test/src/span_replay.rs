//! Span-by-span replay harness comparing reference (`A`) vs candidate (`B`) targets on `A`'s
//! boundary pre-images, with optional self-replay noise floor calibration and split
//! capture/replay helpers (`capture_span_reference` + `replay_span_candidate`) so single-GPU
//! callers can drop `A` before allocating `B`.

use std::collections::{BTreeMap, BTreeSet};

use kaze_edge_manifest::{
    derive_written_buffers, program_reads_buffer, program_written_buffers, resolve_arena_tier, resolve_buffer_bytes,
    ArenaTier, BufferKind, Call, DType, EvalEnv, EvalError, Fill, Launch, Manifest,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::compare::{
    checked_bytes_for_elems_usize, checked_elems_from_bytes, compare_f64_slices, compare_tensors_bytes,
    decode_int_to_i128, decode_to_f64, TensorMetrics,
};
use crate::diff::{
    call_access, diff_manifests, frontier_inputs, frontier_outputs, module_signature, op_changes,
    unverified_state_writes_in_calls_checked, worker_changes, worker_mailbox_buffers, ProgramSpanDiff, Span, SpanDiff,
};
use crate::{BufferAccess, ReplayTarget, TestError};

/// Unified pass/fail/inconclusive verdict for span replay (`0 = Pass`, `1 = Fail`, `2 = Inconclusive`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanReplayVerdict {
    Pass,
    Fail,
    Inconclusive,
}

impl SpanReplayVerdict {
    /// Returns the CLI exit code (`0 = Pass`, `1 = Fail`, `2 = Inconclusive`).
    pub const fn exit_code(self) -> i32 {
        match self {
            SpanReplayVerdict::Pass => 0,
            SpanReplayVerdict::Fail => 1,
            SpanReplayVerdict::Inconclusive => 2,
        }
    }

    /// Combines two verdicts with fail-closed precedence (`Fail > Inconclusive > Pass`).
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (SpanReplayVerdict::Fail, _) | (_, SpanReplayVerdict::Fail) => SpanReplayVerdict::Fail,
            (SpanReplayVerdict::Inconclusive, _) | (_, SpanReplayVerdict::Inconclusive) => {
                SpanReplayVerdict::Inconclusive
            }
            (SpanReplayVerdict::Pass, SpanReplayVerdict::Pass) => SpanReplayVerdict::Pass,
        }
    }
}

/// Aggregates a sequence of span verdicts using `Fail > Inconclusive > Pass`.
pub fn aggregate_verdicts(verdicts: impl IntoIterator<Item = SpanReplayVerdict>) -> SpanReplayVerdict {
    verdicts.into_iter().fold(SpanReplayVerdict::Pass, SpanReplayVerdict::combine)
}

/// Configuration for [`run_span_replay`] and [`capture_span_reference`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanReplayConfig {
    pub program: String,
    pub vars: BTreeMap<String, u64>,
    pub rel_l2_tol: f64,
    pub cos_tol: f64,
    pub noise_multiplier: f64,
    pub measure_self_noise: bool,
}

impl Default for SpanReplayConfig {
    fn default() -> Self {
        Self {
            program: String::new(),
            vars: BTreeMap::new(),
            rel_l2_tol: 1e-2,
            cos_tol: 0.999,
            noise_multiplier: 4.0,
            measure_self_noise: true,
        }
    }
}

/// Per-buffer numerical comparison for one output written inside a replayed span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanOutputComparison {
    pub buffer: String,
    pub dtype: String,
    pub metrics: TensorMetrics,
    pub noise_floor_rel_l2: Option<f64>,
    pub effective_rel_l2_tol: f64,
    pub pass: bool,
}

/// Replay result for one differing span (`A[a_start..a_end]` vs `B[b_start..b_end]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanReplayItem {
    pub a_range: (usize, usize),
    pub b_range: (usize, usize),
    pub a_ops: Vec<String>,
    pub b_ops: Vec<String>,
    pub frontier_match: bool,
    pub input_buffers: Vec<String>,
    pub outputs: Vec<SpanOutputComparison>,
    pub verdict: SpanReplayVerdict,
    pub reason: String,
}

/// Complete span-by-span replay report across all differing spans of one shared program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanReplayReport {
    pub pass: bool,
    pub ref_model: String,
    pub cand_model: String,
    pub program: String,
    pub spans: Vec<SpanReplayItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inconclusive_reasons: Vec<String>,
    pub verdict: SpanReplayVerdict,
}

impl SpanReplayReport {
    /// Returns the CLI exit code corresponding to `self.verdict` (`0`, `1`, or `2`).
    pub const fn exit_code(&self) -> i32 {
        self.verdict.exit_code()
    }
}

/// Evaluates one output buffer against tolerance and optional self-replay noise floor.
///
/// Integer buffers (`dtype_a.is_integer() || dtype_b.is_integer()`) are ALWAYS graded by exact
/// element equality (`n_diff == 0`), never by floating-point cosine similarity or self-noise scaling.
pub fn evaluate_span_output(
    buffer: String,
    dtype_a: DType,
    dtype_b: DType,
    ref_bytes: &[u8],
    cand_bytes: &[u8],
    self_replay_bytes: Option<&[u8]>,
    rel_l2_tol: f64,
    cos_tol: f64,
    noise_multiplier: f64,
) -> SpanOutputComparison {
    let elems_a = checked_elems_from_bytes(dtype_a, ref_bytes.len());
    let elems_b = checked_elems_from_bytes(dtype_b, cand_bytes.len());
    let len_ok = matches!((elems_a, elems_b), (Some(ea), Some(eb)) if ea == eb);

    let mut metrics = if dtype_a == dtype_b {
        compare_tensors_bytes(dtype_a, ref_bytes, cand_bytes)
    } else {
        let a = decode_to_f64(dtype_a, ref_bytes);
        let b = decode_to_f64(dtype_b, cand_bytes);
        compare_f64_slices(&a, &b)
    };

    let noise_floor_rel_l2 =
        self_replay_bytes.map(|self_bytes| compare_tensors_bytes(dtype_a, ref_bytes, self_bytes).rel_l2_error);

    let dtype = if dtype_a == dtype_b { dtype_a.to_string() } else { format!("{dtype_a}->{dtype_b}") };

    if dtype_a.is_integer() || dtype_b.is_integer() {
        let both_int = dtype_a.is_integer() && dtype_b.is_integer();
        if both_int && dtype_a != dtype_b {
            if let (Some(ia), Some(ib)) =
                (decode_int_to_i128(dtype_a, ref_bytes), decode_int_to_i128(dtype_b, cand_bytes))
            {
                let common = ia.len().min(ib.len());
                let diff_common = (0..common).filter(|&i| ia[i] != ib[i]).count();
                metrics.n_diff = diff_common + ia.len().abs_diff(ib.len());
            }
        }
        let pass = len_ok && both_int && metrics.n_diff == 0;
        return SpanOutputComparison { buffer, dtype, metrics, noise_floor_rel_l2, effective_rel_l2_tol: 0.0, pass };
    }

    let noise_mult_ok = noise_multiplier.is_finite() && noise_multiplier > 0.0;
    let floor_ok = noise_floor_rel_l2.is_none_or(f64::is_finite);
    let effective_rel_l2_tol = match noise_floor_rel_l2 {
        Some(floor) if floor.is_finite() && noise_mult_ok => rel_l2_tol.max(floor * noise_multiplier),
        _ if !noise_mult_ok => f64::NAN,
        _ => rel_l2_tol,
    };

    let pass = len_ok
        && floor_ok
        && noise_mult_ok
        && rel_l2_tol.is_finite()
        && rel_l2_tol >= 0.0
        && cos_tol.is_finite()
        && effective_rel_l2_tol.is_finite()
        && metrics.nan_only_one_side == 0
        && metrics.nan_both_sides == 0
        && metrics.inf_mismatch == 0
        && metrics.rel_l2_error.is_finite()
        && metrics.cosine_similarity.is_finite()
        && metrics.rel_l2_error <= effective_rel_l2_tol
        && metrics.cosine_similarity >= cos_tol;

    SpanOutputComparison { buffer, dtype, metrics, noise_floor_rel_l2, effective_rel_l2_tol, pass }
}

#[derive(Debug, Clone)]
struct PlannedInput {
    name: String,
    bytes: usize,
    dtype: DType,
}

#[derive(Debug, Clone)]
struct PlannedOutput {
    name: String,
    bytes_a: usize,
    bytes_b: usize,
    dtype_a: DType,
    dtype_b: DType,
}

#[derive(Debug, Clone)]
struct PlannedStateOutput {
    name: String,
    dtype_a: Option<DType>,
    dtype_b: Option<DType>,
}

#[derive(Debug, Clone)]
struct PlannedSpan {
    span_idx: usize,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    inputs: Vec<PlannedInput>,
    outputs: Vec<PlannedOutput>,
    state_outputs: Vec<PlannedStateOutput>,
    unverified_states: Vec<String>,
}

enum SpanPlan {
    Replay(PlannedSpan),
    Inconclusive(SpanReplayItem),
}

/// Reference-side boundary pre-images, outputs, and optional self-noise baseline captured
/// by [`capture_span_reference`]. Pure CPU data that outlives `target_a`, allowing callers
/// on single-GPU machines to drop `target_a` before allocating `target_b` and calling
/// [`replay_span_candidate`].
#[derive(Debug, Clone)]
pub struct CapturedSpanReference {
    ref_model: String,
    cand_model: String,
    cfg: SpanReplayConfig,
    spans: Vec<Span>,
    planned: Vec<PlannedSpan>,
    pre_inconclusive: BTreeMap<usize, SpanReplayItem>,
    manifest_inconclusive_reasons: Vec<String>,
    pre_images: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
    ref_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
    self_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
    ref_states: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
    self_states: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
}

impl CapturedSpanReference {
    /// Returns `true` if at least one differing span requires candidate replay on `target_b`.
    pub fn has_replayable_spans(&self) -> bool {
        !self.planned.is_empty()
    }

    /// Total number of differing spans detected in `cfg.program`.
    pub fn total_spans(&self) -> usize {
        self.spans.len()
    }

    /// Number of spans scheduled for live candidate replay.
    pub fn planned_span_count(&self) -> usize {
        self.planned.len()
    }

    /// Manifest-level reasons (outside individual spans) that preclude a `Pass` verdict.
    pub fn manifest_inconclusive_reasons(&self) -> &[String] {
        &self.manifest_inconclusive_reasons
    }

    /// If no spans require candidate replay (`!self.has_replayable_spans()`), returns the
    /// finalized [`SpanReplayReport`] immediately so the caller can skip loading `target_b`.
    pub fn finish_without_candidate(&self) -> Option<SpanReplayReport> {
        if !self.planned.is_empty() {
            return None;
        }
        let items: Vec<SpanReplayItem> = self.pre_inconclusive.values().cloned().collect();
        let mut verdict = aggregate_verdicts(items.iter().map(|s| s.verdict));
        if !self.manifest_inconclusive_reasons.is_empty() {
            verdict = verdict.combine(SpanReplayVerdict::Inconclusive);
        }
        Some(SpanReplayReport {
            pass: verdict == SpanReplayVerdict::Pass,
            ref_model: self.ref_model.clone(),
            cand_model: self.cand_model.clone(),
            program: self.cfg.program.clone(),
            spans: items,
            inconclusive_reasons: self.manifest_inconclusive_reasons.clone(),
            verdict,
        })
    }
}

fn is_manifest_nvme_direct(manifest: &Manifest, buf_name: &str) -> bool {
    manifest
        .buffers
        .get(buf_name)
        .is_some_and(|spec| resolve_arena_tier(manifest, &spec.arena) == Some(ArenaTier::NvmeDirect))
}

fn live_buffer_bytes<T: ReplayTarget + ?Sized>(
    target: &T,
    buf_name: &str,
    vars: &BTreeMap<String, u64>,
    allocated: usize,
) -> Result<usize, String> {
    let manifest = target.manifest();
    let Some(spec) = manifest.buffers.get(buf_name) else {
        return Ok(allocated);
    };
    let env = EvalEnv { constants: &manifest.constants, vars, calib: target.resolved_calib() };
    match resolve_buffer_bytes(spec, &env) {
        Ok(live_u64) => {
            let live = usize::try_from(live_u64)
                .map_err(|_| format!("buffer `{buf_name}` resolved byte size {live_u64} overflows usize"))?;
            Ok(if live == 0 { allocated } else { live.min(allocated) })
        }
        Err(EvalError::UnknownIdent(_)) => Ok(allocated),
        Err(err) if spec.dtype.is_sub_byte() => {
            Err(format!("buffer `{buf_name}` has invalid packed shape for `{}`: {err}", spec.dtype))
        }
        Err(_) => Ok(allocated),
    }
}

fn check_reference_buffer<A: ReplayTarget + ?Sized>(
    target_a: &A,
    cand_manifest: &Manifest,
    buf_name: &str,
    role: &str,
    vars: &BTreeMap<String, u64>,
) -> Result<(usize, DType, DType), String> {
    let manifest_a = target_a.manifest();
    let Some(spec_a) = manifest_a.buffers.get(buf_name) else {
        return Err(format!("{role} buffer `{buf_name}` missing from reference manifest"));
    };
    let Some(spec_b) = cand_manifest.buffers.get(buf_name) else {
        return Err(format!("{role} buffer `{buf_name}` missing from candidate manifest"));
    };
    if is_manifest_nvme_direct(manifest_a, buf_name) || is_manifest_nvme_direct(cand_manifest, buf_name) {
        return Err(format!("{role} buffer `{buf_name}` resides on non-host-mapped nvme_direct tier"));
    }
    let alloc_a = target_a
        .buffer_size(buf_name)
        .map_err(|e| format!("{role} buffer `{buf_name}` missing in reference target ({e})"))?;
    let live_a = live_buffer_bytes(target_a, buf_name, vars, alloc_a)?;
    if live_a == 0 {
        return Err(format!("{role} buffer `{buf_name}` has zero live byte size in reference target"));
    }
    Ok((live_a, spec_a.dtype, spec_b.dtype))
}

fn check_candidate_buffer<B: ReplayTarget + ?Sized>(
    target_b: &B,
    input: &PlannedInput,
    role: &str,
    vars: &BTreeMap<String, u64>,
) -> Result<(), String> {
    let buf_name = &input.name;
    let manifest_b = target_b.manifest();
    let Some(spec_b) = manifest_b.buffers.get(buf_name) else {
        return Err(format!("{role} buffer `{buf_name}` missing from candidate manifest"));
    };
    if spec_b.dtype != input.dtype {
        return Err(format!(
            "{role} buffer `{buf_name}` dtype mismatch: ref=`{}`, cand=`{}` (cannot inject raw frontier bytes across dtypes)",
            input.dtype, spec_b.dtype
        ));
    }
    if is_manifest_nvme_direct(manifest_b, buf_name) {
        return Err(format!("{role} buffer `{buf_name}` resides on non-host-mapped nvme_direct tier"));
    }
    let alloc_b = target_b
        .buffer_size(buf_name)
        .map_err(|e| format!("{role} buffer `{buf_name}` missing in candidate target ({e})"))?;
    let live_b = live_buffer_bytes(target_b, buf_name, vars, alloc_b)?;
    if live_b == 0 || live_b != input.bytes {
        return Err(format!(
            "{role} buffer `{buf_name}` live byte size mismatch: ref={} B, cand={live_b} B",
            input.bytes
        ));
    }
    Ok(())
}

fn check_candidate_output_buffer<B: ReplayTarget + ?Sized>(
    target_b: &B,
    out: &PlannedOutput,
    vars: &BTreeMap<String, u64>,
) -> Result<(), String> {
    let manifest_b = target_b.manifest();
    let Some(spec_b) = manifest_b.buffers.get(&out.name) else {
        return Err(format!("written output buffer `{}` missing from candidate manifest", out.name));
    };
    if spec_b.dtype != out.dtype_b {
        return Err(format!(
            "written output buffer `{}` candidate dtype mismatch: planned `{}`, target `{}`",
            out.name, out.dtype_b, spec_b.dtype
        ));
    }
    if is_manifest_nvme_direct(manifest_b, &out.name) {
        return Err(format!("written output buffer `{}` resides on non-host-mapped nvme_direct tier", out.name));
    }
    let alloc_b = target_b
        .buffer_size(&out.name)
        .map_err(|e| format!("written output buffer `{}` missing in candidate target ({e})", out.name))?;
    let live_b = live_buffer_bytes(target_b, &out.name, vars, alloc_b)?;
    let Some(expected_elems) = checked_elems_from_bytes(out.dtype_a, out.bytes_a) else {
        return Err(format!(
            "written output buffer `{}` planned reference byte size {} B is not aligned to `{}` ({} bits)",
            out.name,
            out.bytes_a,
            out.dtype_a,
            out.dtype_a.bits()
        ));
    };
    let actual_elems = checked_elems_from_bytes(out.dtype_b, live_b);
    if live_b == 0 || live_b != out.bytes_b || actual_elems != Some(expected_elems) {
        let actual_str = actual_elems.map_or_else(|| "misaligned".to_string(), |n| n.to_string());
        return Err(format!(
            "written output buffer `{}` live byte size mismatch: expected {} B ({expected_elems} elems x `{}` from ref {} B `{}`), cand={live_b} B ({actual_str} elems x `{}`)",
            out.name, out.bytes_b, out.dtype_b, out.bytes_a, out.dtype_a, spec_b.dtype
        ));
    }
    Ok(())
}

fn launch_active_for_vars(launch: &Launch, vars: &BTreeMap<String, u64>) -> bool {
    match launch.when() {
        Some(w) => {
            let val = vars.get(&w.var).copied().unwrap_or(0);
            w.holds(val)
        }
        None => true,
    }
}

fn active_launch_signature(m: &Manifest, launch: &Launch) -> serde_json::Value {
    match launch {
        Launch::Module(ml) => {
            let mod_sig = m.modules.get(&ml.module).map(module_signature);
            json!({
                "kind": "module",
                "module": ml.module,
                "module_sig": mod_sig,
                "entry": ml.entry,
                "params": ml.params,
                "grid": ml.grid,
                "block": ml.block,
                "shared_mem": ml.shared_mem,
                "args": ml.args,
            })
        }
        Launch::Builtin(bl) => json!({
            "kind": "builtin",
            "entry": bl.entry,
            "params": bl.params,
            "args": bl.args,
            "algo": bl.algo,
        }),
    }
}

fn active_span_execution_signature(
    m: &Manifest,
    calls: &[Call],
    span_start: usize,
    vars: &BTreeMap<String, u64>,
    when_vars: &mut BTreeSet<String>,
) -> Vec<serde_json::Value> {
    let mut sigs = Vec::new();
    for (rel_idx, call) in calls.iter().enumerate() {
        let Some(op) = m.ops.get(&call.op) else {
            continue;
        };
        let mut active_launches = Vec::new();
        for launch in &op.implementation.launches {
            if let Some(w) = launch.when() {
                when_vars.insert(w.var.clone());
            }
            if launch_active_for_vars(launch, vars) {
                active_launches.push(active_launch_signature(m, launch));
            }
        }
        if active_launches.is_empty() {
            continue;
        }
        let abs_idx = span_start + rel_idx;
        let mut rel_after: Vec<isize> = call.after.iter().map(|&dep| dep as isize - abs_idx as isize).collect();
        rel_after.sort_unstable();
        let worker_sig = call.triggers_worker.as_deref().map(|wname| {
            let wspec = m.workers.get(wname);
            let wop_sig = wspec.and_then(|w| m.ops.get(&w.op)).map(|wop| {
                let wlaunches: Vec<serde_json::Value> =
                    wop.implementation.launches.iter().map(|l| active_launch_signature(m, l)).collect();
                json!({ "params": wop.params, "scratch": wop.scratch, "launches": wlaunches })
            });
            json!({ "name": wname, "spec": wspec, "op": wop_sig })
        });
        sigs.push(json!({
            "args": call.args,
            "lane": call.lane,
            "rel_after": rel_after,
            "update_on": call.update_on,
            "worker": worker_sig,
            "bypass_signals": call.bypass_signals,
            "preserve_on_reset": call.preserve_on_reset,
            "scratch": op.scratch,
            "launches": active_launches,
        }));
    }
    sigs
}

/// Evaluates `Launch::when` guards across `span` for `vars`. If at least one launch in the span
/// carries a `when` guard AND the active execution sequences on both sides are completely identical
/// for `vars`, then the diff lives exclusively inside an unexercised `when` branch and cannot be
/// graded `Pass`.
fn check_unexercised_when_branch(
    manifest_a: &Manifest,
    cand_manifest: &Manifest,
    program: &str,
    span: &Span,
    vars: &BTreeMap<String, u64>,
) -> Option<String> {
    let calls_a = &manifest_a.programs.get(program)?.calls;
    let calls_b = &cand_manifest.programs.get(program)?.calls;
    if span.a_end > calls_a.len() || span.b_end > calls_b.len() {
        return None;
    }
    let mut when_vars = BTreeSet::new();
    let sig_a =
        active_span_execution_signature(manifest_a, &calls_a[span.a_range()], span.a_start, vars, &mut when_vars);
    let sig_b =
        active_span_execution_signature(cand_manifest, &calls_b[span.b_range()], span.b_start, vars, &mut when_vars);
    if !when_vars.is_empty() && sig_a == sig_b {
        let var_list: Vec<&str> = when_vars.iter().map(String::as_str).collect();
        return Some(format!(
            "diff lives exclusively inside unexercised `when` branch(es) on [{}] for active vars {vars:?}",
            var_list.join(", ")
        ));
    }
    None
}

fn plan_span_reference<A: ReplayTarget + ?Sized>(
    span_idx: usize,
    span: &Span,
    target_a: &A,
    cand_manifest: &Manifest,
    program: &str,
    vars: &BTreeMap<String, u64>,
) -> SpanPlan {
    let manifest_a = target_a.manifest();
    let mut mailboxes = worker_mailbox_buffers(manifest_a, program);
    mailboxes.extend(worker_mailbox_buffers(cand_manifest, program));
    let mut inputs_set = frontier_inputs(manifest_a, program, span.a_range());
    // Never inject worker synchronization mailboxes (`watch.buf`, `signal.buf`, `bypass_signals`)
    // as frontier pre-images: overwriting live/monotonic doorbells can deadlock or spuriously wake workers.
    inputs_set.retain(|buf| !mailboxes.contains(buf));
    let input_names: Vec<String> = inputs_set.iter().cloned().collect();
    let inconclusive = |reason: String| {
        SpanPlan::Inconclusive(SpanReplayItem {
            a_range: (span.a_start, span.a_end),
            b_range: (span.b_start, span.b_end),
            a_ops: span.a_ops.clone(),
            b_ops: span.b_ops.clone(),
            frontier_match: span.frontier_match,
            input_buffers: input_names.clone(),
            outputs: Vec::new(),
            verdict: SpanReplayVerdict::Inconclusive,
            reason,
        })
    };

    if !span.frontier_match {
        return inconclusive("frontier inputs/writes/states mismatch between reference and candidate span".into());
    }
    if span.a_end <= span.a_start || span.b_end <= span.b_start {
        return inconclusive("empty call range on reference or candidate side of span".into());
    }
    if let Some(reason) = check_unexercised_when_branch(manifest_a, cand_manifest, program, span, vars) {
        return inconclusive(reason);
    }

    let writes = frontier_outputs(manifest_a, program, span.a_range());
    let changed_ops = op_changes(manifest_a, cand_manifest);
    let changed_workers = worker_changes(manifest_a, cand_manifest, &changed_ops);
    let unverified = manifest_a.programs.get(program).map_or_else(BTreeSet::new, |p| {
        let end = span.a_end.min(p.calls.len());
        let start = span.a_start.min(end);
        unverified_state_writes_in_calls_checked(manifest_a, &p.calls[start..end], &writes, |c| {
            changed_ops.contains_key(&c.op)
                || c.triggers_worker.as_deref().is_some_and(|w| changed_workers.contains_key(w))
        })
    });
    let mut state_outputs = Vec::new();
    let mut unverified_states = Vec::new();
    for st in unverified {
        if target_a.supports_state_capture(&st) {
            if let (Some(spec_a), Some(spec_b)) = (manifest_a.states.get(&st), cand_manifest.states.get(&st)) {
                state_outputs.push(PlannedStateOutput { name: st, dtype_a: spec_a.dtype(), dtype_b: spec_b.dtype() });
                continue;
            }
        }
        unverified_states.push(st);
    }

    if writes.is_empty() && state_outputs.is_empty() {
        if !unverified_states.is_empty() {
            return inconclusive(format!(
                "span writes persistent state(s) [{}] with no downstream buffer-writing consumer in program `{program}` and direct state capture is unavailable",
                unverified_states.join(", ")
            ));
        }
        return inconclusive("span writes no comparable output buffers".into());
    }

    let mut inputs = Vec::with_capacity(inputs_set.len());
    for buf in &inputs_set {
        match check_reference_buffer(target_a, cand_manifest, buf, "frontier input", vars) {
            Ok((bytes, dt_a, dt_b)) => {
                if dt_a != dt_b {
                    return inconclusive(format!(
                        "frontier input buffer `{buf}` dtype mismatch: ref=`{dt_a}`, cand=`{dt_b}` (cannot inject raw frontier bytes across dtypes)"
                    ));
                }
                if checked_elems_from_bytes(dt_a, bytes).is_none() {
                    return inconclusive(format!(
                        "frontier input buffer `{buf}` reference live byte size {bytes} B is not aligned to dtype `{dt_a}` ({} bits)",
                        dt_a.bits()
                    ));
                }
                inputs.push(PlannedInput { name: buf.clone(), bytes, dtype: dt_a });
            }
            Err(reason) => return inconclusive(reason),
        }
    }

    let mut outputs = Vec::with_capacity(writes.len());
    for buf in &writes {
        match check_reference_buffer(target_a, cand_manifest, buf, "written output", vars) {
            Ok((bytes_a, dt_a, dt_b)) => {
                let Some(elems) = checked_elems_from_bytes(dt_a, bytes_a) else {
                    return inconclusive(format!(
                        "written output buffer `{buf}` reference live byte size {bytes_a} B is not aligned to dtype `{dt_a}` ({} bits)",
                        dt_a.bits()
                    ));
                };
                let Some(bytes_b) = checked_bytes_for_elems_usize(dt_b, elems) else {
                    return inconclusive(format!(
                        "written output buffer `{buf}` cannot represent {elems} elements in candidate dtype `{dt_b}` (odd packed element count or byte size overflow)"
                    ));
                };
                outputs.push(PlannedOutput { name: buf.clone(), bytes_a, bytes_b, dtype_a: dt_a, dtype_b: dt_b });
            }
            Err(reason) => return inconclusive(reason),
        }
    }

    SpanPlan::Replay(PlannedSpan {
        span_idx,
        a_start: span.a_start,
        a_end: span.a_end,
        b_start: span.b_start,
        b_end: span.b_end,
        inputs,
        outputs,
        state_outputs,
        unverified_states,
    })
}

fn validate_planned_span_on_candidate<B: ReplayTarget + ?Sized>(
    plan: &PlannedSpan,
    target_b: &B,
    program: &str,
    vars: &BTreeMap<String, u64>,
) -> Result<(), String> {
    let Some(prog_b) = target_b.manifest().programs.get(program) else {
        return Err(format!("program `{program}` missing in candidate target"));
    };
    if plan.b_end > prog_b.calls.len() {
        return Err(format!(
            "candidate program `{program}` has {} calls, fewer than planned span end {}",
            prog_b.calls.len(),
            plan.b_end
        ));
    }
    for input in &plan.inputs {
        check_candidate_buffer(target_b, input, "frontier input", vars)?;
    }
    for out in &plan.outputs {
        check_candidate_output_buffer(target_b, out, vars)?;
    }
    Ok(())
}

fn read_input_buffers<B: BufferAccess + ?Sized>(
    bufs: &B,
    specs: &[PlannedInput],
) -> Result<BTreeMap<String, Vec<u8>>, TestError> {
    let mut out = BTreeMap::new();
    for spec in specs {
        let mut buf = vec![0u8; spec.bytes];
        bufs.copy_d2h(&spec.name, &mut buf)?;
        out.insert(spec.name.clone(), buf);
    }
    Ok(out)
}

fn read_state_outputs<B: BufferAccess + ?Sized>(
    bufs: &B,
    states: &[PlannedStateOutput],
) -> Result<BTreeMap<String, Vec<u8>>, TestError> {
    let mut out = BTreeMap::new();
    for st in states {
        if let Some(bytes) = bufs.copy_state_d2h(&st.name)? {
            out.insert(st.name.clone(), bytes);
        }
    }
    Ok(out)
}

fn read_output_buffers<B: BufferAccess + ?Sized>(
    bufs: &B,
    specs: &[PlannedOutput],
    byte_len: impl Fn(&PlannedOutput) -> usize,
) -> Result<BTreeMap<String, Vec<u8>>, TestError> {
    let mut out = BTreeMap::new();
    for spec in specs {
        let mut buf = vec![0u8; byte_len(spec)];
        bufs.copy_d2h(&spec.name, &mut buf)?;
        out.insert(spec.name.clone(), buf);
    }
    Ok(out)
}

fn write_buffers<B: BufferAccess + ?Sized>(bufs: &mut B, data: &BTreeMap<String, Vec<u8>>) -> Result<(), TestError> {
    for (name, bytes) in data {
        bufs.copy_h2d(name, bytes)?;
    }
    Ok(())
}

fn snapshot_staged_inputs_and_carry<T: ReplayTarget + ?Sized>(
    target: &T,
    program: &str,
) -> Result<BTreeMap<String, Vec<u8>>, TestError> {
    let manifest = target.manifest();
    let mailboxes = worker_mailbox_buffers(manifest, program);
    let mut snap = BTreeMap::new();
    for (name, spec) in &manifest.buffers {
        if !matches!(spec.kind, BufferKind::Input | BufferKind::Carry) {
            continue;
        }
        if mailboxes.contains(name) {
            continue;
        }
        if matches!(spec.fill, Some(Fill::StateCapacity | Fill::OffloadPolicy)) {
            continue;
        }
        if is_manifest_nvme_direct(manifest, name) {
            continue;
        }
        let Ok(bytes) = target.buffer_size(name) else {
            continue;
        };
        if bytes == 0 {
            continue;
        }
        let mut raw = vec![0u8; bytes];
        target.copy_d2h(name, &mut raw)?;
        snap.insert(name.clone(), raw);
    }
    Ok(snap)
}

type SpanCaptureMap = BTreeMap<usize, BTreeMap<String, Vec<u8>>>;

fn capture_reference_spans<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cfg: &SpanReplayConfig,
    planned: &[PlannedSpan],
) -> Result<(SpanCaptureMap, SpanCaptureMap, SpanCaptureMap), TestError> {
    let mut pre_images: SpanCaptureMap = BTreeMap::new();
    let mut ref_outputs: SpanCaptureMap = BTreeMap::new();
    let mut ref_states: SpanCaptureMap = BTreeMap::new();

    for p in planned {
        if p.a_start == 0 {
            pre_images.insert(p.span_idx, read_input_buffers(target_a, &p.inputs)?);
        }
    }

    let mut hook = |cidx: usize, _call: &Call, bufs: &mut dyn BufferAccess| -> Result<(), TestError> {
        for p in planned {
            if cidx == p.a_end - 1 {
                ref_outputs.insert(p.span_idx, read_output_buffers(bufs, &p.outputs, |o| o.bytes_a)?);
                if !p.state_outputs.is_empty() {
                    ref_states.insert(p.span_idx, read_state_outputs(bufs, &p.state_outputs)?);
                }
            }
            if p.a_start > 0 && cidx == p.a_start - 1 {
                pre_images.insert(p.span_idx, read_input_buffers(bufs, &p.inputs)?);
            }
        }
        Ok(())
    };
    target_a.run_program_with_hook(&cfg.program, &cfg.vars, &mut hook)?;
    Ok((pre_images, ref_outputs, ref_states))
}

fn capture_self_noise_spans<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cfg: &SpanReplayConfig,
    planned: &[PlannedSpan],
    pre_images: &SpanCaptureMap,
) -> Result<(SpanCaptureMap, SpanCaptureMap), TestError> {
    for p in planned {
        if p.a_start == 0 {
            if let Some(pre) = pre_images.get(&p.span_idx) {
                write_buffers(target_a, pre)?;
            }
        }
    }

    let mut self_outputs: SpanCaptureMap = BTreeMap::new();
    let mut self_states: SpanCaptureMap = BTreeMap::new();
    let mut hook = |cidx: usize, _call: &Call, bufs: &mut dyn BufferAccess| -> Result<(), TestError> {
        // Read finished span post-images before injecting any subsequent span's pre-image.
        for p in planned {
            if cidx == p.a_end - 1 {
                self_outputs.insert(p.span_idx, read_output_buffers(bufs, &p.outputs, |o| o.bytes_a)?);
                if !p.state_outputs.is_empty() {
                    self_states.insert(p.span_idx, read_state_outputs(bufs, &p.state_outputs)?);
                }
            }
        }
        for p in planned {
            if p.a_start > 0 && cidx == p.a_start - 1 {
                if let Some(pre) = pre_images.get(&p.span_idx) {
                    write_buffers(bufs, pre)?;
                }
            }
        }
        Ok(())
    };
    target_a.run_program_with_hook(&cfg.program, &cfg.vars, &mut hook)?;
    Ok((self_outputs, self_states))
}

fn replay_candidate_spans<B: ReplayTarget + ?Sized>(
    target_b: &mut B,
    cfg: &SpanReplayConfig,
    planned: &[&PlannedSpan],
    pre_images: &SpanCaptureMap,
) -> Result<(SpanCaptureMap, SpanCaptureMap), TestError> {
    for p in planned {
        if p.b_start == 0 {
            if let Some(pre) = pre_images.get(&p.span_idx) {
                write_buffers(target_b, pre)?;
            }
        }
    }

    let mut cand_outputs: SpanCaptureMap = BTreeMap::new();
    let mut cand_states: SpanCaptureMap = BTreeMap::new();
    let mut hook = |cidx: usize, _call: &Call, bufs: &mut dyn BufferAccess| -> Result<(), TestError> {
        // Read finished span post-images before injecting any subsequent span's pre-image.
        for p in planned {
            if cidx == p.b_end - 1 {
                cand_outputs.insert(p.span_idx, read_output_buffers(bufs, &p.outputs, |o| o.bytes_b)?);
                if !p.state_outputs.is_empty() {
                    cand_states.insert(p.span_idx, read_state_outputs(bufs, &p.state_outputs)?);
                }
            }
        }
        for p in planned {
            if p.b_start > 0 && cidx == p.b_start - 1 {
                if let Some(pre) = pre_images.get(&p.span_idx) {
                    write_buffers(bufs, pre)?;
                }
            }
        }
        Ok(())
    };
    target_b.run_program_with_hook(&cfg.program, &cfg.vars, &mut hook)?;
    Ok((cand_outputs, cand_states))
}

#[allow(clippy::too_many_arguments)]
fn finalize_span_item(
    span: &Span,
    plan: &PlannedSpan,
    ref_map: Option<&BTreeMap<String, Vec<u8>>>,
    self_map: Option<&BTreeMap<String, Vec<u8>>>,
    cand_map: Option<&BTreeMap<String, Vec<u8>>>,
    ref_state_map: Option<&BTreeMap<String, Vec<u8>>>,
    self_state_map: Option<&BTreeMap<String, Vec<u8>>>,
    cand_state_map: Option<&BTreeMap<String, Vec<u8>>>,
    cfg: &SpanReplayConfig,
) -> SpanReplayItem {
    let input_buffers: Vec<String> = plan.inputs.iter().map(|i| i.name.clone()).collect();
    let (Some(ref_out), Some(cand_out)) = (ref_map, cand_map) else {
        return SpanReplayItem {
            a_range: (span.a_start, span.a_end),
            b_range: (span.b_start, span.b_end),
            a_ops: span.a_ops.clone(),
            b_ops: span.b_ops.clone(),
            frontier_match: span.frontier_match,
            input_buffers,
            outputs: Vec::new(),
            verdict: SpanReplayVerdict::Inconclusive,
            reason: "span execution did not reach capture boundary".to_string(),
        };
    };

    let mut outputs = Vec::with_capacity(plan.outputs.len() + plan.state_outputs.len());
    let mut failing = Vec::new();
    for out in &plan.outputs {
        let buf_name = &out.name;
        let Some(ref_bytes) = ref_out.get(buf_name) else {
            return SpanReplayItem {
                a_range: (span.a_start, span.a_end),
                b_range: (span.b_start, span.b_end),
                a_ops: span.a_ops.clone(),
                b_ops: span.b_ops.clone(),
                frontier_match: span.frontier_match,
                input_buffers,
                outputs,
                verdict: SpanReplayVerdict::Inconclusive,
                reason: format!("reference output buffer `{buf_name}` was not captured"),
            };
        };
        let Some(cand_bytes) = cand_out.get(buf_name) else {
            return SpanReplayItem {
                a_range: (span.a_start, span.a_end),
                b_range: (span.b_start, span.b_end),
                a_ops: span.a_ops.clone(),
                b_ops: span.b_ops.clone(),
                frontier_match: span.frontier_match,
                input_buffers,
                outputs,
                verdict: SpanReplayVerdict::Inconclusive,
                reason: format!("candidate output buffer `{buf_name}` was not captured"),
            };
        };
        let self_bytes = self_map.and_then(|m| m.get(buf_name)).map(Vec::as_slice);
        let cmp = evaluate_span_output(
            buf_name.clone(),
            out.dtype_a,
            out.dtype_b,
            ref_bytes,
            cand_bytes,
            self_bytes,
            cfg.rel_l2_tol,
            cfg.cos_tol,
            cfg.noise_multiplier,
        );
        if !cmp.pass {
            failing.push(buf_name.clone());
        }
        outputs.push(cmp);
    }

    let mut unverified_states = plan.unverified_states.clone();
    for st in &plan.state_outputs {
        let ref_s = ref_state_map.and_then(|m| m.get(&st.name));
        let cand_s = cand_state_map.and_then(|m| m.get(&st.name));
        let (Some(ref_bytes), Some(cand_bytes)) = (ref_s, cand_s) else {
            unverified_states.push(st.name.clone());
            continue;
        };
        let self_bytes = self_state_map.and_then(|m| m.get(&st.name)).map(Vec::as_slice);
        let cmp = match (st.dtype_a, st.dtype_b) {
            (Some(dt_a), Some(dt_b)) if !dt_a.is_integer() && !dt_b.is_integer() => evaluate_span_output(
                format!("state:{}", st.name),
                dt_a,
                dt_b,
                ref_bytes,
                cand_bytes,
                self_bytes,
                cfg.rel_l2_tol,
                cfg.cos_tol,
                cfg.noise_multiplier,
            ),
            (Some(dt_a), Some(dt_b)) => evaluate_span_output(
                format!("state:{}", st.name),
                dt_a,
                dt_b,
                ref_bytes,
                cand_bytes,
                self_bytes,
                0.0,
                1.0,
                0.0,
            ),
            _ => evaluate_span_output(
                format!("state:{}", st.name),
                DType::U8,
                DType::U8,
                ref_bytes,
                cand_bytes,
                self_bytes,
                0.0,
                1.0,
                0.0,
            ),
        };
        if !cmp.pass {
            failing.push(format!("state:{}", st.name));
        }
        outputs.push(cmp);
    }

    let (verdict, reason) = if !failing.is_empty() {
        (SpanReplayVerdict::Fail, format!("output buffer(s) exceeded tolerance: {}", failing.join(", ")))
    } else if !unverified_states.is_empty() {
        (
            SpanReplayVerdict::Inconclusive,
            format!(
                "span writes unverified persistent state(s) [{}] with no downstream buffer-writing consumer and no direct state capture",
                unverified_states.join(", ")
            ),
        )
    } else {
        (SpanReplayVerdict::Pass, "all span outputs within tolerance".to_string())
    };

    SpanReplayItem {
        a_range: (span.a_start, span.a_end),
        b_range: (span.b_start, span.b_end),
        a_ops: span.a_ops.clone(),
        b_ops: span.b_ops.clone(),
        frontier_match: span.frontier_match,
        input_buffers,
        outputs,
        verdict,
        reason,
    }
}

fn buffer_touched_by_other_program(m: &Manifest, program: &str, bname: &str) -> bool {
    if derive_written_buffers(m).contains(bname) {
        return true;
    }
    for (pname, prog) in &m.programs {
        if pname == program {
            continue;
        }
        if !prog.calls.is_empty() {
            let acc = call_access(m, pname, 0..prog.calls.len());
            if acc.reads.contains(bname) || acc.writes.contains(bname) {
                return true;
            }
        }
        if program_written_buffers(m, pname, false).contains(bname) || program_reads_buffer(m, pname, bname) {
            return true;
        }
    }
    false
}

fn buffer_touched_outside_planned_in_program(
    m: &Manifest,
    program: &str,
    bname: &str,
    planned_ranges: &[std::ops::Range<usize>],
) -> (bool, bool) {
    let Some(prog) = m.programs.get(program) else {
        return (false, false);
    };
    let mut touched_inside = false;
    let mut touched_outside = false;
    for idx in 0..prog.calls.len() {
        let acc = call_access(m, program, idx..idx + 1);
        if acc.reads.contains(bname) || acc.writes.contains(bname) {
            if planned_ranges.iter().any(|r| r.contains(&idx)) {
                touched_inside = true;
            } else {
                touched_outside = true;
            }
        }
    }
    (touched_inside, touched_outside)
}

fn is_buffer_diff_covered_by_planned_spans(
    manifest_a: &Manifest,
    cand_manifest: &Manifest,
    program: &str,
    bname: &str,
    planned: &[PlannedSpan],
) -> bool {
    if planned.is_empty() {
        return false;
    }
    if buffer_touched_by_other_program(manifest_a, program, bname)
        || buffer_touched_by_other_program(cand_manifest, program, bname)
    {
        return false;
    }
    let ranges_a: Vec<std::ops::Range<usize>> = planned.iter().map(|p| p.a_start..p.a_end).collect();
    let ranges_b: Vec<std::ops::Range<usize>> = planned.iter().map(|p| p.b_start..p.b_end).collect();
    let (in_a, out_a) = buffer_touched_outside_planned_in_program(manifest_a, program, bname, &ranges_a);
    let (in_b, out_b) = buffer_touched_outside_planned_in_program(cand_manifest, program, bname, &ranges_b);
    if out_a || out_b || (!in_a && !in_b) {
        return false;
    }
    let is_frontier_input = planned.iter().any(|p| p.inputs.iter().any(|i| i.name == bname));
    let is_compared_output = planned.iter().any(|p| p.outputs.iter().any(|o| o.name == bname));
    match (manifest_a.buffers.get(bname), cand_manifest.buffers.get(bname)) {
        (Some(spec), None) | (None, Some(spec)) => {
            // Purely span-internal Workspace eliminated by fusion or added by splitting.
            spec.kind == BufferKind::Workspace
                && spec.fill.is_none()
                && spec.bind.is_empty()
                && !is_frontier_input
                && !is_compared_output
        }
        (Some(ra), Some(cb)) => {
            let contract_same = ra.kind == cb.kind
                && ra.fill == cb.fill
                && ra.bind == cb.bind
                && ra.domain == cb.domain
                && ra.reset_before_exec == cb.reset_before_exec
                && ra.preserve_on_reset == cb.preserve_on_reset;
            if !contract_same || is_frontier_input {
                return false;
            }
            if ra.kind == BufferKind::Workspace && !is_compared_output {
                return true;
            }
            matches!(ra.kind, BufferKind::Workspace | BufferKind::Output)
                && is_compared_output
                && ra.arena == cb.arena
                && ra.overflow_arena == cb.overflow_arena
                && ra.shape == cb.shape
        }
        (None, None) => false,
    }
}

fn collect_manifest_inconclusive_reasons(
    manifest_a: &Manifest,
    cand_manifest: &Manifest,
    diff: &SpanDiff,
    program: &str,
    prog_diff: &ProgramSpanDiff,
    planned: &[PlannedSpan],
) -> Vec<String> {
    let mut reasons = Vec::new();
    if !diff.global_diffs.is_empty() {
        let names: Vec<&str> = diff.global_diffs.iter().map(|d| d.name.as_str()).collect();
        reasons.push(format!("manifest global diff(s) not covered by span replay: {}", names.join(", ")));
    }
    if !prog_diff.metadata_diffs.is_empty() {
        let names: Vec<&str> = prog_diff.metadata_diffs.iter().map(|d| d.name.as_str()).collect();
        reasons.push(format!("program `{program}` metadata diff(s) not covered by span replay: {}", names.join(", ")));
    }
    if !diff.skipped_programs.is_empty() {
        reasons.push(format!("program(s) present on only one side: {}", diff.skipped_programs.join(", ")));
    }
    for pd in &diff.program_diffs {
        if pd.name != program {
            reasons.push(format!(
                "{} program `{}` changed ({}); pre-step derivation/initialization not replayed by `{program}`",
                pd.kind, pd.name, pd.detail
            ));
        }
    }
    for bdiff in &diff.buffer_diffs {
        if !is_buffer_diff_covered_by_planned_spans(manifest_a, cand_manifest, program, &bdiff.name, planned) {
            let detail =
                if bdiff.detail.is_empty() { bdiff.kind.clone() } else { format!("{}: {}", bdiff.kind, bdiff.detail) };
            reasons.push(format!("buffer `{}` diff ({detail}) is not covered by replayed spans", bdiff.name));
        }
    }
    reasons
}

/// Phase 1 of sequential span-by-span replay with an explicit caller-supplied `setup` closure
/// invoked symmetrically before BOTH the reference capture pass AND the self-noise capture pass
/// (e.g., `reset_sequence_state(false)` + prefill priming + input staging), guaranteeing identical
/// reset/cache/KV state across reference and self-noise captures.
pub fn capture_span_reference_with_setup<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cand_manifest: &Manifest,
    cfg: &SpanReplayConfig,
    setup: &mut dyn FnMut(&mut A) -> Result<(), TestError>,
) -> Result<CapturedSpanReference, TestError> {
    capture_span_reference_impl(target_a, cand_manifest, cfg, Some(setup))
}

/// Phase 1 of sequential span-by-span replay: diffs `target_a.manifest()` against `cand_manifest`,
/// captures boundary pre-images, reference outputs, and optional self-noise outputs from `target_a`,
/// and returns a pure-CPU [`CapturedSpanReference`].
///
/// When `cfg.measure_self_noise` is `true`, resets `target_a` with identical `reset_sequence_state(false)`
/// semantics + restored staged inputs before BOTH the reference pass and the self-noise pass so
/// warm-vs-cold cache drift never inflates the self-noise tolerance.
///
/// Callers on single-GPU machines can drop `target_a` after this call before allocating `target_b`
/// and passing it to [`replay_span_candidate`].
pub fn capture_span_reference<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cand_manifest: &Manifest,
    cfg: &SpanReplayConfig,
) -> Result<CapturedSpanReference, TestError> {
    capture_span_reference_impl(target_a, cand_manifest, cfg, None)
}

fn validate_span_replay_config(cfg: &SpanReplayConfig) -> Result<(), TestError> {
    if !cfg.rel_l2_tol.is_finite() || cfg.rel_l2_tol < 0.0 {
        return Err(TestError::Invalid(format!(
            "SpanReplayConfig.rel_l2_tol must be finite and >= 0.0, got {}",
            cfg.rel_l2_tol
        )));
    }
    if !cfg.cos_tol.is_finite() {
        return Err(TestError::Invalid(format!("SpanReplayConfig.cos_tol must be finite, got {}", cfg.cos_tol)));
    }
    if !cfg.noise_multiplier.is_finite() || cfg.noise_multiplier <= 0.0 {
        return Err(TestError::Invalid(format!(
            "SpanReplayConfig.noise_multiplier must be finite and > 0.0, got {}",
            cfg.noise_multiplier
        )));
    }
    Ok(())
}

fn capture_span_reference_impl<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cand_manifest: &Manifest,
    cfg: &SpanReplayConfig,
    mut setup: Option<&mut dyn FnMut(&mut A) -> Result<(), TestError>>,
) -> Result<CapturedSpanReference, TestError> {
    validate_span_replay_config(cfg)?;
    let diff = diff_manifests(target_a.manifest(), cand_manifest);
    let prog_diff = diff.programs.iter().find(|p| p.program == cfg.program).ok_or_else(|| {
        TestError::Invalid(format!(
            "program `{}` is not present in both reference and candidate manifests",
            cfg.program
        ))
    })?;

    let mut planned = Vec::new();
    let mut pre_inconclusive: BTreeMap<usize, SpanReplayItem> = BTreeMap::new();
    for (idx, span) in prog_diff.spans.iter().enumerate() {
        match plan_span_reference(idx, span, target_a, cand_manifest, &cfg.program, &cfg.vars) {
            SpanPlan::Replay(p) => planned.push(p),
            SpanPlan::Inconclusive(item) => {
                pre_inconclusive.insert(idx, item);
            }
        }
    }

    let manifest_inconclusive_reasons = collect_manifest_inconclusive_reasons(
        target_a.manifest(),
        cand_manifest,
        &diff,
        &cfg.program,
        prog_diff,
        &planned,
    );

    let (pre_images, ref_outputs, self_outputs, ref_states, self_states) = if planned.is_empty() {
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new())
    } else if let Some(ref mut setup_fn) = setup {
        setup_fn(target_a)?;
        let (pre_images, ref_outputs, ref_states) = capture_reference_spans(target_a, cfg, &planned)?;
        let (self_outputs, self_states) = if cfg.measure_self_noise {
            setup_fn(target_a)?;
            capture_self_noise_spans(target_a, cfg, &planned, &pre_images)?
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };
        (pre_images, ref_outputs, self_outputs, ref_states, self_states)
    } else if cfg.measure_self_noise {
        let prog_acc = target_a
            .manifest()
            .programs
            .get(&cfg.program)
            .map_or_else(Default::default, |p| call_access(target_a.manifest(), &cfg.program, 0..p.calls.len()));
        let staged_a = snapshot_staged_inputs_and_carry(target_a, &cfg.program)?;
        if prog_acc.state_reads.is_empty() {
            // Stateless w.r.t. persistent `State`: symmetrically reset and restore staged
            // `Input` + primed `Carry` buffers before BOTH reference and self-noise captures.
            target_a.reset_sequence_state(false)?;
            write_buffers(target_a, &staged_a)?;
            let (pre_images, ref_outputs, ref_states) = capture_reference_spans(target_a, cfg, &planned)?;
            target_a.reset_sequence_state(false)?;
            write_buffers(target_a, &staged_a)?;
            let (self_outputs, self_states) = capture_self_noise_spans(target_a, cfg, &planned, &pre_images)?;
            (pre_images, ref_outputs, self_outputs, ref_states, self_states)
        } else if prog_acc.state_reads.is_disjoint(&prog_acc.state_writes) {
            // Program only reads persistent `State` (never mutates a state it reads): preserve
            // primed `State` untouched across BOTH trials and restore staged `Input` + `Carry`.
            let (pre_images, ref_outputs, ref_states) = capture_reference_spans(target_a, cfg, &planned)?;
            write_buffers(target_a, &staged_a)?;
            let (self_outputs, self_states) = capture_self_noise_spans(target_a, cfg, &planned, &pre_images)?;
            (pre_images, ref_outputs, self_outputs, ref_states, self_states)
        } else {
            // Program reads AND mutates persistent `State` without a caller `setup` closure:
            // never call `reset_sequence_state(false)` (which would clobber primed KV/GDN state),
            // and avoid measuring bogus self-noise against post-step mutated state.
            let (pre_images, ref_outputs, ref_states) = capture_reference_spans(target_a, cfg, &planned)?;
            (pre_images, ref_outputs, BTreeMap::new(), ref_states, BTreeMap::new())
        }
    } else {
        let (pre_images, ref_outputs, ref_states) = capture_reference_spans(target_a, cfg, &planned)?;
        (pre_images, ref_outputs, BTreeMap::new(), ref_states, BTreeMap::new())
    };

    Ok(CapturedSpanReference {
        ref_model: diff.ref_model,
        cand_model: diff.cand_model,
        cfg: cfg.clone(),
        spans: prog_diff.spans.clone(),
        planned,
        pre_inconclusive,
        manifest_inconclusive_reasons,
        pre_images,
        ref_outputs,
        self_outputs,
        ref_states,
        self_states,
    })
}

/// Phase 2 of sequential span-by-span replay: injects reference boundary pre-images from
/// `captured` into `target_b`, captures candidate post-images, and evaluates all spans.
pub fn replay_span_candidate<B: ReplayTarget + ?Sized>(
    captured: &CapturedSpanReference,
    target_b: &mut B,
) -> Result<SpanReplayReport, TestError> {
    validate_span_replay_config(&captured.cfg)?;
    if let Some(report) = captured.finish_without_candidate() {
        return Ok(report);
    }

    let mut active_planned: Vec<&PlannedSpan> = Vec::with_capacity(captured.planned.len());
    let mut side_b_inconclusive: BTreeMap<usize, SpanReplayItem> = BTreeMap::new();
    for plan in &captured.planned {
        match validate_planned_span_on_candidate(plan, target_b, &captured.cfg.program, &captured.cfg.vars) {
            Ok(()) => active_planned.push(plan),
            Err(reason) => {
                let span = &captured.spans[plan.span_idx];
                side_b_inconclusive.insert(
                    plan.span_idx,
                    SpanReplayItem {
                        a_range: (span.a_start, span.a_end),
                        b_range: (span.b_start, span.b_end),
                        a_ops: span.a_ops.clone(),
                        b_ops: span.b_ops.clone(),
                        frontier_match: span.frontier_match,
                        input_buffers: plan.inputs.iter().map(|i| i.name.clone()).collect(),
                        outputs: Vec::new(),
                        verdict: SpanReplayVerdict::Inconclusive,
                        reason,
                    },
                );
            }
        }
    }

    let (cand_outputs, cand_states) = if active_planned.is_empty() {
        (BTreeMap::new(), BTreeMap::new())
    } else {
        replay_candidate_spans(target_b, &captured.cfg, &active_planned, &captured.pre_images)?
    };

    let planned_by_idx: BTreeMap<usize, &PlannedSpan> = active_planned.into_iter().map(|p| (p.span_idx, p)).collect();
    let mut items = Vec::with_capacity(captured.spans.len());
    for (idx, span) in captured.spans.iter().enumerate() {
        if let Some(inc) = captured.pre_inconclusive.get(&idx) {
            items.push(inc.clone());
        } else if let Some(inc) = side_b_inconclusive.remove(&idx) {
            items.push(inc);
        } else if let Some(plan) = planned_by_idx.get(&idx) {
            items.push(finalize_span_item(
                span,
                plan,
                captured.ref_outputs.get(&idx),
                captured.self_outputs.get(&idx),
                cand_outputs.get(&idx),
                captured.ref_states.get(&idx),
                captured.self_states.get(&idx),
                cand_states.get(&idx),
                &captured.cfg,
            ));
        }
    }

    let mut verdict = aggregate_verdicts(items.iter().map(|s| s.verdict));
    if !captured.manifest_inconclusive_reasons.is_empty() {
        verdict = verdict.combine(SpanReplayVerdict::Inconclusive);
    }
    Ok(SpanReplayReport {
        pass: verdict == SpanReplayVerdict::Pass,
        ref_model: captured.ref_model.clone(),
        cand_model: captured.cand_model.clone(),
        program: captured.cfg.program.clone(),
        spans: items,
        inconclusive_reasons: captured.manifest_inconclusive_reasons.clone(),
        verdict,
    })
}

/// Runs span-by-span replay comparing `target_a` (reference) against `target_b` (candidate)
/// on `target_a`'s captured boundary pre-images for every differing span of `cfg.program`.
pub fn run_span_replay<A: ReplayTarget + ?Sized, B: ReplayTarget + ?Sized>(
    target_a: &mut A,
    target_b: &mut B,
    cfg: &SpanReplayConfig,
) -> Result<SpanReplayReport, TestError> {
    let cand_manifest = target_b.manifest().clone();
    let captured = capture_span_reference(target_a, &cand_manifest, cfg)?;
    replay_span_candidate(&captured, target_b)
}
