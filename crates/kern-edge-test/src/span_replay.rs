//! Span-by-span replay harness comparing reference (`A`) vs candidate (`B`) targets on `A`'s
//! boundary pre-images, with optional self-replay noise floor calibration and split
//! capture/replay helpers (`capture_span_reference` + `replay_span_candidate`) so single-GPU
//! callers can drop `A` before allocating `B`.

use std::collections::BTreeMap;

use kern_edge_manifest::{ArenaTier, BufferKind, Call, DType, EvalEnv, Fill, Manifest};
use serde::{Deserialize, Serialize};

use crate::compare::{compare_f64_slices, compare_tensors_bytes, decode_to_f64, TensorMetrics};
use crate::diff::{call_access, diff_manifests, frontier_inputs, Span};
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
    pub ref_model: String,
    pub cand_model: String,
    pub program: String,
    pub spans: Vec<SpanReplayItem>,
    pub verdict: SpanReplayVerdict,
}

impl SpanReplayReport {
    /// Returns the CLI exit code corresponding to `self.verdict` (`0`, `1`, or `2`).
    pub const fn exit_code(&self) -> i32 {
        self.verdict.exit_code()
    }
}

/// Evaluates one output buffer against tolerance and optional self-replay noise floor.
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
    let wa = dtype_a.bytes() as usize;
    let wb = dtype_b.bytes() as usize;
    let elems_a = ref_bytes.len() / wa;
    let elems_b = cand_bytes.len() / wb;
    let len_ok = elems_a == elems_b && ref_bytes.len() % wa == 0 && cand_bytes.len() % wb == 0;

    let metrics = if dtype_a == dtype_b {
        compare_tensors_bytes(dtype_a, ref_bytes, cand_bytes)
    } else {
        let a = decode_to_f64(dtype_a, ref_bytes);
        let b = decode_to_f64(dtype_b, cand_bytes);
        compare_f64_slices(&a, &b)
    };

    let noise_floor_rel_l2 =
        self_replay_bytes.map(|self_bytes| compare_tensors_bytes(dtype_a, ref_bytes, self_bytes).rel_l2_error);

    let floor_ok = noise_floor_rel_l2.is_none_or(f64::is_finite);
    let effective_rel_l2_tol = match noise_floor_rel_l2 {
        Some(floor) if floor.is_finite() => rel_l2_tol.max(floor * noise_multiplier.max(0.0)),
        _ => rel_l2_tol,
    };

    let pass = len_ok
        && floor_ok
        && metrics.nan_only_one_side == 0
        && metrics.nan_both_sides == 0
        && metrics.inf_mismatch == 0
        && metrics.rel_l2_error.is_finite()
        && metrics.cosine_similarity.is_finite()
        && metrics.rel_l2_error <= effective_rel_l2_tol
        && metrics.cosine_similarity >= cos_tol;

    let dtype = if dtype_a == dtype_b { dtype_a.to_string() } else { format!("{dtype_a}->{dtype_b}") };

    SpanOutputComparison { buffer, dtype, metrics, noise_floor_rel_l2, effective_rel_l2_tol, pass }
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
struct PlannedSpan {
    span_idx: usize,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    inputs: Vec<(String, usize)>,
    outputs: Vec<PlannedOutput>,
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
    pre_images: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
    ref_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
    self_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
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

    /// If no spans require candidate replay (`!self.has_replayable_spans()`), returns the
    /// finalized [`SpanReplayReport`] immediately so the caller can skip loading `target_b`.
    pub fn finish_without_candidate(&self) -> Option<SpanReplayReport> {
        if !self.planned.is_empty() {
            return None;
        }
        let items: Vec<SpanReplayItem> = self.pre_inconclusive.values().cloned().collect();
        let verdict = aggregate_verdicts(items.iter().map(|s| s.verdict));
        Some(SpanReplayReport {
            ref_model: self.ref_model.clone(),
            cand_model: self.cand_model.clone(),
            program: self.cfg.program.clone(),
            spans: items,
            verdict,
        })
    }
}

fn is_manifest_nvme_direct(manifest: &Manifest, buf_name: &str) -> bool {
    manifest
        .buffers
        .get(buf_name)
        .and_then(|spec| manifest.arenas.get(&spec.arena))
        .is_some_and(|arena| arena.tier() == ArenaTier::NvmeDirect)
}

fn live_buffer_bytes<T: ReplayTarget + ?Sized>(
    target: &T,
    buf_name: &str,
    vars: &BTreeMap<String, u64>,
    allocated: usize,
) -> usize {
    let manifest = target.manifest();
    let Some(spec) = manifest.buffers.get(buf_name) else {
        return allocated;
    };
    let env = EvalEnv { constants: &manifest.constants, vars, calib: target.resolved_calib() };
    let mut elems = 1u64;
    for dim in &spec.shape {
        let Ok(d) = dim.eval(&env) else {
            return allocated;
        };
        elems = elems.saturating_mul(d);
    }
    let live = elems.saturating_mul(spec.dtype.bytes()) as usize;
    if live == 0 {
        allocated
    } else {
        live.min(allocated)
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
    let live_a = live_buffer_bytes(target_a, buf_name, vars, alloc_a);
    if live_a == 0 {
        return Err(format!("{role} buffer `{buf_name}` has zero live byte size in reference target"));
    }
    Ok((live_a, spec_a.dtype, spec_b.dtype))
}

fn check_candidate_buffer<B: ReplayTarget + ?Sized>(
    target_b: &B,
    buf_name: &str,
    expected_live_bytes: usize,
    role: &str,
    vars: &BTreeMap<String, u64>,
) -> Result<(), String> {
    let manifest_b = target_b.manifest();
    if !manifest_b.buffers.contains_key(buf_name) {
        return Err(format!("{role} buffer `{buf_name}` missing from candidate manifest"));
    }
    if is_manifest_nvme_direct(manifest_b, buf_name) {
        return Err(format!("{role} buffer `{buf_name}` resides on non-host-mapped nvme_direct tier"));
    }
    let alloc_b = target_b
        .buffer_size(buf_name)
        .map_err(|e| format!("{role} buffer `{buf_name}` missing in candidate target ({e})"))?;
    let live_b = live_buffer_bytes(target_b, buf_name, vars, alloc_b);
    if live_b == 0 || live_b != expected_live_bytes {
        return Err(format!(
            "{role} buffer `{buf_name}` live byte size mismatch: ref={expected_live_bytes} B, cand={live_b} B"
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
    let live_b = live_buffer_bytes(target_b, &out.name, vars, alloc_b);
    let wa = out.dtype_a.bytes() as usize;
    let wb = out.dtype_b.bytes() as usize;
    let expected_elems = out.bytes_a / wa;
    let actual_elems = live_b / wb;
    if live_b == 0 || live_b % wb != 0 || live_b != out.bytes_b || actual_elems != expected_elems {
        return Err(format!(
            "written output buffer `{}` live byte size mismatch: expected {} B ({expected_elems} elems x `{}` from ref {} B `{}`), cand={live_b} B ({actual_elems} elems x `{}`)",
            out.name, out.bytes_b, out.dtype_b, out.bytes_a, out.dtype_a, spec_b.dtype
        ));
    }
    Ok(())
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
    let inputs_set = frontier_inputs(manifest_a, program, span.a_range());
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

    let acc = call_access(manifest_a, program, span.a_range());
    let writes = acc.writes;
    if writes.is_empty() {
        if !acc.state_writes.is_empty() {
            let names: Vec<&str> = acc.state_writes.iter().map(String::as_str).collect();
            return inconclusive(format!(
                "span writes only persistent state(s) [{}] with no downstream buffer-writing consumer in program `{program}`",
                names.join(", ")
            ));
        }
        return inconclusive("span writes no comparable output buffers".into());
    }

    let mut inputs = Vec::with_capacity(inputs_set.len());
    for buf in &inputs_set {
        match check_reference_buffer(target_a, cand_manifest, buf, "frontier input", vars) {
            Ok((bytes, _, _)) => inputs.push((buf.clone(), bytes)),
            Err(reason) => return inconclusive(reason),
        }
    }

    let mut outputs = Vec::with_capacity(writes.len());
    for buf in &writes {
        match check_reference_buffer(target_a, cand_manifest, buf, "written output", vars) {
            Ok((bytes_a, dt_a, dt_b)) => {
                let wa = dt_a.bytes() as usize;
                let wb = dt_b.bytes() as usize;
                if wa == 0 || wb == 0 || bytes_a % wa != 0 {
                    return inconclusive(format!(
                        "written output buffer `{buf}` reference live byte size {bytes_a} B is not aligned to dtype `{dt_a}` ({wa} B)"
                    ));
                }
                let elems = bytes_a / wa;
                let Some(bytes_b) = elems.checked_mul(wb) else {
                    return inconclusive(format!(
                        "written output buffer `{buf}` candidate byte size overflow ({elems} elems x {wb} B for `{dt_b}`)"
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
    for (buf, bytes) in &plan.inputs {
        check_candidate_buffer(target_b, buf, *bytes, "frontier input", vars)?;
    }
    for out in &plan.outputs {
        check_candidate_output_buffer(target_b, out, vars)?;
    }
    Ok(())
}

fn read_buffers<B: BufferAccess + ?Sized>(
    bufs: &B,
    specs: &[(String, usize)],
) -> Result<BTreeMap<String, Vec<u8>>, TestError> {
    let mut out = BTreeMap::new();
    for (name, bytes) in specs {
        let mut buf = vec![0u8; *bytes];
        bufs.copy_d2h(name, &mut buf)?;
        out.insert(name.clone(), buf);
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

fn snapshot_staged_inputs<T: ReplayTarget + ?Sized>(target: &T) -> Result<BTreeMap<String, Vec<u8>>, TestError> {
    let manifest = target.manifest();
    let mut snap = BTreeMap::new();
    for (name, spec) in &manifest.buffers {
        if spec.kind != BufferKind::Input {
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

fn capture_reference_spans<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cfg: &SpanReplayConfig,
    planned: &[PlannedSpan],
) -> Result<(BTreeMap<usize, BTreeMap<String, Vec<u8>>>, BTreeMap<usize, BTreeMap<String, Vec<u8>>>), TestError> {
    let mut pre_images: BTreeMap<usize, BTreeMap<String, Vec<u8>>> = BTreeMap::new();
    let mut ref_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>> = BTreeMap::new();

    for p in planned {
        if p.a_start == 0 {
            pre_images.insert(p.span_idx, read_buffers(target_a, &p.inputs)?);
        }
    }

    let mut hook = |cidx: usize, _call: &Call, bufs: &mut dyn BufferAccess| -> Result<(), TestError> {
        for p in planned {
            if cidx == p.a_end - 1 {
                ref_outputs.insert(p.span_idx, read_output_buffers(bufs, &p.outputs, |o| o.bytes_a)?);
            }
            if p.a_start > 0 && cidx == p.a_start - 1 {
                pre_images.insert(p.span_idx, read_buffers(bufs, &p.inputs)?);
            }
        }
        Ok(())
    };
    target_a.run_program_with_hook(&cfg.program, &cfg.vars, &mut hook)?;
    Ok((pre_images, ref_outputs))
}

fn capture_self_noise_spans<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cfg: &SpanReplayConfig,
    planned: &[PlannedSpan],
    staged_inputs_a: &BTreeMap<String, Vec<u8>>,
    pre_images: &BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
) -> Result<BTreeMap<usize, BTreeMap<String, Vec<u8>>>, TestError> {
    target_a.reset_sequence_state(true)?;
    write_buffers(target_a, staged_inputs_a)?;

    for p in planned {
        if p.a_start == 0 {
            if let Some(pre) = pre_images.get(&p.span_idx) {
                write_buffers(target_a, pre)?;
            }
        }
    }

    let mut self_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>> = BTreeMap::new();
    let mut hook = |cidx: usize, _call: &Call, bufs: &mut dyn BufferAccess| -> Result<(), TestError> {
        // Read finished span post-images before injecting any subsequent span's pre-image.
        for p in planned {
            if cidx == p.a_end - 1 {
                self_outputs.insert(p.span_idx, read_output_buffers(bufs, &p.outputs, |o| o.bytes_a)?);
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
    Ok(self_outputs)
}

fn replay_candidate_spans<B: ReplayTarget + ?Sized>(
    target_b: &mut B,
    cfg: &SpanReplayConfig,
    planned: &[&PlannedSpan],
    pre_images: &BTreeMap<usize, BTreeMap<String, Vec<u8>>>,
) -> Result<BTreeMap<usize, BTreeMap<String, Vec<u8>>>, TestError> {
    for p in planned {
        if p.b_start == 0 {
            if let Some(pre) = pre_images.get(&p.span_idx) {
                write_buffers(target_b, pre)?;
            }
        }
    }

    let mut cand_outputs: BTreeMap<usize, BTreeMap<String, Vec<u8>>> = BTreeMap::new();
    let mut hook = |cidx: usize, _call: &Call, bufs: &mut dyn BufferAccess| -> Result<(), TestError> {
        // Read finished span post-images before injecting any subsequent span's pre-image.
        for p in planned {
            if cidx == p.b_end - 1 {
                cand_outputs.insert(p.span_idx, read_output_buffers(bufs, &p.outputs, |o| o.bytes_b)?);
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
    Ok(cand_outputs)
}

fn finalize_span_item(
    span: &Span,
    plan: &PlannedSpan,
    ref_map: Option<&BTreeMap<String, Vec<u8>>>,
    self_map: Option<&BTreeMap<String, Vec<u8>>>,
    cand_map: Option<&BTreeMap<String, Vec<u8>>>,
    cfg: &SpanReplayConfig,
) -> SpanReplayItem {
    let input_buffers: Vec<String> = plan.inputs.iter().map(|(n, _)| n.clone()).collect();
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

    let mut outputs = Vec::with_capacity(plan.outputs.len());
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

    let (verdict, reason) = if failing.is_empty() {
        (SpanReplayVerdict::Pass, "all span outputs within tolerance".to_string())
    } else {
        (SpanReplayVerdict::Fail, format!("output buffer(s) exceeded tolerance: {}", failing.join(", ")))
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

/// Phase 1 of sequential span-by-span replay: diffs `target_a.manifest()` against `cand_manifest`,
/// captures boundary pre-images, reference outputs, and optional self-noise outputs from `target_a`,
/// and returns a pure-CPU [`CapturedSpanReference`].
///
/// Callers on single-GPU machines can drop `target_a` after this call before allocating `target_b`
/// and passing it to [`replay_span_candidate`].
pub fn capture_span_reference<A: ReplayTarget + ?Sized>(
    target_a: &mut A,
    cand_manifest: &Manifest,
    cfg: &SpanReplayConfig,
) -> Result<CapturedSpanReference, TestError> {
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

    let (pre_images, ref_outputs, self_outputs) = if planned.is_empty() {
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new())
    } else {
        let staged_inputs_a = snapshot_staged_inputs(target_a)?;
        let (pre_images, ref_outputs) = capture_reference_spans(target_a, cfg, &planned)?;
        let self_outputs = if cfg.measure_self_noise {
            capture_self_noise_spans(target_a, cfg, &planned, &staged_inputs_a, &pre_images)?
        } else {
            BTreeMap::new()
        };
        (pre_images, ref_outputs, self_outputs)
    };

    Ok(CapturedSpanReference {
        ref_model: diff.ref_model,
        cand_model: diff.cand_model,
        cfg: cfg.clone(),
        spans: prog_diff.spans.clone(),
        planned,
        pre_inconclusive,
        pre_images,
        ref_outputs,
        self_outputs,
    })
}

/// Phase 2 of sequential span-by-span replay: injects reference boundary pre-images from
/// `captured` into `target_b`, captures candidate post-images, and evaluates all spans.
pub fn replay_span_candidate<B: ReplayTarget + ?Sized>(
    captured: &CapturedSpanReference,
    target_b: &mut B,
) -> Result<SpanReplayReport, TestError> {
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
                        input_buffers: plan.inputs.iter().map(|(n, _)| n.clone()).collect(),
                        outputs: Vec::new(),
                        verdict: SpanReplayVerdict::Inconclusive,
                        reason,
                    },
                );
            }
        }
    }

    let cand_outputs = if active_planned.is_empty() {
        BTreeMap::new()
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
                &captured.cfg,
            ));
        }
    }

    let verdict = aggregate_verdicts(items.iter().map(|s| s.verdict));
    Ok(SpanReplayReport {
        ref_model: captured.ref_model.clone(),
        cand_model: captured.cand_model.clone(),
        program: captured.cfg.program.clone(),
        spans: items,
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
