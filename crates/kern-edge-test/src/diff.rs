//! Static structural Span Diff between a reference and candidate `edge-1` manifest.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;

use kern_edge_manifest::{
    BufferKind, Call, CallArg, Dir, Launch, LaunchArg, Manifest, OpSpec, ParamType, ProgramSpec, WorkerArg,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// One aligned differing run of calls in a shared program (`A[a] vs B[b]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub a_start: usize,
    pub a_end: usize,
    pub b_start: usize,
    pub b_end: usize,
    pub a_ops: Vec<String>,
    pub b_ops: Vec<String>,
    pub frontier_match: bool,
}

impl Span {
    pub fn a_range(&self) -> Range<usize> {
        self.a_start..self.a_end
    }
    pub fn b_range(&self) -> Range<usize> {
        self.b_start..self.b_end
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedDiff {
    pub name: String,
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramSpanDiff {
    pub program: String,
    pub ref_calls: usize,
    pub cand_calls: usize,
    pub shared_calls: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metadata_diffs: Vec<NamedDiff>,
    pub spans: Vec<Span>,
}

/// Complete pure-CPU structural Span Diff between two `edge-1` manifests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanDiff {
    pub ref_model: String,
    pub cand_model: String,
    pub op_diffs: Vec<NamedDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worker_diffs: Vec<NamedDiff>,
    pub buffer_diffs: Vec<NamedDiff>,
    pub programs: Vec<ProgramSpanDiff>,
    pub skipped_programs: Vec<String>,
    pub frontier_mismatch: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AccessSet {
    pub reads: BTreeSet<String>,
    pub writes: BTreeSet<String>,
    pub state_reads: BTreeSet<String>,
    pub state_writes: BTreeSet<String>,
}

fn same_op_impl(ma: &Manifest, x: &OpSpec, mb: &Manifest, y: &OpSpec) -> bool {
    if json!(x.implementation) != json!(y.implementation) {
        return false;
    }
    let sha = |m: &Manifest, l: &Launch| {
        l.module().and_then(|name| m.modules.get(name)).map(|md| md.sha256.to_ascii_lowercase())
    };
    x.implementation.launches.iter().zip(&y.implementation.launches).all(|(a, b)| sha(ma, a) == sha(mb, b))
}

pub fn op_changes(ma: &Manifest, mb: &Manifest) -> BTreeMap<String, &'static str> {
    let names: BTreeSet<&String> = ma.ops.keys().chain(mb.ops.keys()).collect();
    names
        .into_iter()
        .filter_map(|n| {
            let kind = match (ma.ops.get(n), mb.ops.get(n)) {
                (Some(_), None) => "removed",
                (None, Some(_)) => "added",
                (Some(x), Some(y)) if x.params != y.params => "interface",
                (Some(x), Some(y)) if !same_op_impl(ma, x, mb, y) => "impl",
                _ => return None,
            };
            Some((n.clone(), kind))
        })
        .collect()
}

pub fn worker_changes(
    ma: &Manifest,
    mb: &Manifest,
    changed_ops: &BTreeMap<String, &str>,
) -> BTreeMap<String, &'static str> {
    let names: BTreeSet<&String> = ma.workers.keys().chain(mb.workers.keys()).collect();
    names
        .into_iter()
        .filter_map(|n| {
            let kind = match (ma.workers.get(n), mb.workers.get(n)) {
                (Some(_), None) => "removed",
                (None, Some(_)) => "added",
                (Some(wa), Some(wb)) if json!(wa) != json!(wb) => "definition",
                (Some(wa), Some(_)) if changed_ops.contains_key(&wa.op) => "op",
                _ => return None,
            };
            Some((n.clone(), kind))
        })
        .collect()
}

fn calls_access(m: &Manifest, calls: &[Call]) -> AccessSet {
    let mut acc = AccessSet::default();
    for c in calls {
        if let Some(op) = m.ops.get(&c.op) {
            for (arg, param) in c.args.iter().zip(&op.params) {
                match (arg, param) {
                    (CallArg::Buf { buf, .. }, ParamType::Buf { dir, .. }) => {
                        if matches!(dir, Dir::In | Dir::InOut) {
                            acc.reads.insert(buf.clone());
                        }
                        if matches!(dir, Dir::Out | Dir::InOut) {
                            acc.writes.insert(buf.clone());
                        }
                    }
                    (CallArg::State { state, .. }, ParamType::State { dir, .. }) => {
                        if matches!(dir, Dir::In | Dir::InOut) {
                            acc.state_reads.insert(state.clone());
                        }
                        if matches!(dir, Dir::Out | Dir::InOut) {
                            acc.state_writes.insert(state.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(wname) = c.triggers_worker.as_deref() {
            if let Some(w) = m.workers.get(wname) {
                acc.reads.insert(w.watch.buf.clone());
                if w.watch.clear_on_ack {
                    acc.writes.insert(w.watch.buf.clone());
                }
                acc.writes.insert(w.signal.buf.clone());
                for name in &w.reads {
                    if m.states.contains_key(name) {
                        acc.state_reads.insert(name.clone());
                    } else {
                        acc.reads.insert(name.clone());
                    }
                }
                for name in &w.writes {
                    if m.states.contains_key(name) {
                        acc.state_writes.insert(name.clone());
                    } else {
                        acc.writes.insert(name.clone());
                    }
                }
                if let Some(wop) = m.ops.get(&w.op) {
                    for (warg, param) in w.args.iter().zip(&wop.params) {
                        if let (WorkerArg::Call(CallArg::State { state, .. }), ParamType::State { dir, .. }) =
                            (warg, param)
                        {
                            if matches!(dir, Dir::In | Dir::InOut) {
                                acc.state_reads.insert(state.clone());
                            }
                            if matches!(dir, Dir::Out | Dir::InOut) {
                                acc.state_writes.insert(state.clone());
                            }
                        }
                    }
                }
            }
        }
    }
    acc
}

pub fn call_access(m: &Manifest, prog: &str, range: Range<usize>) -> AccessSet {
    let Some(p) = m.programs.get(prog) else {
        return AccessSet::default();
    };
    let end = range.end.min(p.calls.len());
    let start = range.start.min(end);
    calls_access(m, &p.calls[start..end])
}

pub fn frontier_inputs(m: &Manifest, prog: &str, range: Range<usize>) -> BTreeSet<String> {
    let mut written = BTreeSet::new();
    let mut inputs = BTreeSet::new();
    let Some(p) = m.programs.get(prog) else {
        return inputs;
    };
    let end = range.end.min(p.calls.len());
    let start = range.start.min(end);
    let record_buf_read = |buf: &str, written: &BTreeSet<String>, inputs: &mut BTreeSet<String>| {
        if !written.contains(buf)
            && m.buffers.get(buf).is_some_and(|b| !matches!(b.kind, BufferKind::Weight | BufferKind::Source))
        {
            inputs.insert(buf.to_string());
        }
    };
    for c in &p.calls[start..end] {
        if let Some(op) = m.ops.get(&c.op) {
            for (arg, param) in c.args.iter().zip(&op.params) {
                if let (CallArg::Buf { buf, .. }, ParamType::Buf { dir, .. }) = (arg, param) {
                    if matches!(dir, Dir::In | Dir::InOut) {
                        record_buf_read(buf, &written, &mut inputs);
                    }
                    if matches!(dir, Dir::Out | Dir::InOut) {
                        written.insert(buf.clone());
                    }
                }
            }
        }
        if let Some(wname) = c.triggers_worker.as_deref() {
            if let Some(w) = m.workers.get(wname) {
                record_buf_read(&w.watch.buf, &written, &mut inputs);
                for name in &w.reads {
                    if !m.states.contains_key(name) {
                        record_buf_read(name, &written, &mut inputs);
                    }
                }
                if w.watch.clear_on_ack {
                    written.insert(w.watch.buf.clone());
                }
                written.insert(w.signal.buf.clone());
                for name in &w.writes {
                    if !m.states.contains_key(name) {
                        written.insert(name.clone());
                    }
                }
            }
        }
    }
    inputs
}

fn is_memop_wait_entry(entry: &str) -> bool {
    matches!(entry, "memop:wait_u64_ge" | "memop:wait_u64_eq" | "memop:wait_u32_ge" | "memop:wait_u32_eq")
}

fn call_memop_wait_buffers(m: &Manifest, call: &Call) -> Vec<String> {
    let mut waited = Vec::new();
    let Some(op) = m.ops.get(&call.op) else {
        return waited;
    };
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        if !is_memop_wait_entry(&b.entry) {
            continue;
        }
        let target_param_idx = match &b.args {
            Some(largs) => match largs.first() {
                Some(LaunchArg::Param { param }) => Some(*param),
                _ => None,
            },
            None => Some(0),
        };
        if let Some(pidx) = target_param_idx {
            if let Some(CallArg::Buf { buf, .. }) = call.args.get(pidx) {
                waited.push(buf.clone());
            }
        }
    }
    waited
}

fn map_triggers_to_waits(m: &Manifest, calls: &[Call]) -> BTreeMap<usize, usize> {
    let mut pending_by_sig: BTreeMap<&str, VecDeque<usize>> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for (idx, call) in calls.iter().enumerate() {
        for sig_buf in call_memop_wait_buffers(m, call) {
            if let Some(q) = pending_by_sig.get_mut(sig_buf.as_str()) {
                if let Some(ti) = q.pop_front() {
                    out.insert(ti, idx);
                }
            }
        }
        if let Some(wname) = call.triggers_worker.as_deref() {
            if let Some(wspec) = m.workers.get(wname) {
                pending_by_sig.entry(wspec.signal.buf.as_str()).or_default().push_back(idx);
            }
        }
    }
    out
}

fn expand_tainted_triggers(tainted: &mut [bool], trigger_to_wait: &BTreeMap<usize, usize>) {
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..tainted.len() {
            if tainted[i] {
                if let Some(&wi) = trigger_to_wait.get(&i) {
                    let end = wi.min(tainted.len().saturating_sub(1));
                    for slot in &mut tainted[i..=end] {
                        if !*slot {
                            *slot = true;
                            changed = true;
                        }
                    }
                }
            }
        }
    }
}

fn align_calls_with_taints(
    pa: &[Call],
    pb: &[Call],
    changed: &BTreeMap<String, &str>,
    tainted_a: &[bool],
    tainted_b: &[bool],
) -> Vec<(Range<usize>, Range<usize>)> {
    let key = |c: &Call, side: &str, force_diff: bool| {
        let args =
            json!([c.args, c.lane, c.after, c.update_on, c.triggers_worker, c.bypass_signals, c.preserve_on_reset]);
        if force_diff || changed.contains_key(&c.op) {
            format!("{}@{side}#{args}", c.op)
        } else {
            format!("{}#{args}", c.op)
        }
    };
    let ka: Vec<String> =
        pa.iter().enumerate().map(|(i, c)| key(c, "A", tainted_a.get(i).copied().unwrap_or(false))).collect();
    let kb: Vec<String> =
        pb.iter().enumerate().map(|(j, c)| key(c, "B", tainted_b.get(j).copied().unwrap_or(false))).collect();
    let (n, m) = (ka.len(), kb.len());
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if ka[i] == kb[j] { dp[i + 1][j + 1] + 1 } else { dp[i + 1][j].max(dp[i][j + 1]) };
        }
    }
    let mut out = Vec::new();
    let (mut i, mut j, mut ia, mut ib) = (0, 0, 0, 0);
    while i < n && j < m {
        if ka[i] == kb[j] {
            if i > ia || j > ib {
                out.push((ia..i, ib..j));
            }
            i += 1;
            j += 1;
            ia = i;
            ib = j;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    if ia < n || ib < m {
        out.push((ia..n, ib..m));
    }
    out
}

/// Aligns two call sequences via LCS; calls to changed ops never match across sides.
pub fn align_calls(pa: &[Call], pb: &[Call], changed: &BTreeMap<String, &str>) -> Vec<(Range<usize>, Range<usize>)> {
    align_calls_with_taints(pa, pb, changed, &[], &[])
}

fn call_writes_observable_buffer(m: &Manifest, call: &Call) -> bool {
    let worker_doorbells = call
        .triggers_worker
        .as_deref()
        .and_then(|wname| m.workers.get(wname))
        .map(|w| (w.watch.buf.as_str(), w.signal.buf.as_str()));

    if let Some(op) = m.ops.get(&call.op) {
        for (arg, param) in call.args.iter().zip(&op.params) {
            if let (CallArg::Buf { buf, .. }, ParamType::Buf { dir: Dir::Out | Dir::InOut, .. }) = (arg, param) {
                if worker_doorbells.is_none_or(|(watch, sig)| buf != watch && buf != sig) {
                    return true;
                }
            }
        }
    }
    if let Some(wname) = call.triggers_worker.as_deref() {
        if let Some(w) = m.workers.get(wname) {
            if w.writes.iter().any(|name| !m.states.contains_key(name)) {
                return true;
            }
        }
    }
    false
}

/// Scans forward from `after_idx` propagating state dependencies across intermediate state-only
/// calls until it finds the earliest call that reads a tainted state AND writes at least one
/// observable (non-doorbell) output buffer. Returns `None` if no such consumer exists, so the
/// caller keeps the span tight and fails closed as `Inconclusive` instead of pulling in unrelated
/// intermediate buffer writes.
fn find_state_consumer(
    m: &Manifest,
    calls: &[Call],
    after_idx: usize,
    written_states: &BTreeSet<String>,
) -> Option<usize> {
    if written_states.is_empty() || after_idx >= calls.len() {
        return None;
    }
    let mut tainted_states = written_states.clone();
    for idx in after_idx..calls.len() {
        let c_acc = calls_access(m, &calls[idx..idx + 1]);
        if !c_acc.state_reads.is_disjoint(&tainted_states) {
            if call_writes_observable_buffer(m, &calls[idx]) {
                return Some(idx);
            }
            tainted_states.extend(c_acc.state_writes);
        } else if !c_acc.state_writes.is_empty() {
            // Pure overwrite (`dir: out` without reading) kills prior tainted definitions.
            for killed in &c_acc.state_writes {
                tainted_states.remove(killed);
            }
            if tainted_states.is_empty() {
                break;
            }
        }
    }
    None
}

/// Aligns two program call sequences, marking calls that trigger changed workers and expanding
/// differing spans forward to cover each triggered worker's matching `memop:wait` consumer call
/// as well as the earliest downstream consumer of state-only differing spans.
pub fn align_program_calls(
    ma: &Manifest,
    mb: &Manifest,
    pa: &[Call],
    pb: &[Call],
    changed_ops: &BTreeMap<String, &str>,
    changed_workers: &BTreeMap<String, &str>,
) -> Vec<(Range<usize>, Range<usize>)> {
    let t2w_a = map_triggers_to_waits(ma, pa);
    let t2w_b = map_triggers_to_waits(mb, pb);

    let mut tainted_a: Vec<bool> = pa
        .iter()
        .map(|c| {
            changed_ops.contains_key(&c.op)
                || c.triggers_worker.as_deref().is_some_and(|w| changed_workers.contains_key(w))
        })
        .collect();
    let mut tainted_b: Vec<bool> = pb
        .iter()
        .map(|c| {
            changed_ops.contains_key(&c.op)
                || c.triggers_worker.as_deref().is_some_and(|w| changed_workers.contains_key(w))
        })
        .collect();

    expand_tainted_triggers(&mut tainted_a, &t2w_a);
    expand_tainted_triggers(&mut tainted_b, &t2w_b);

    loop {
        let spans = align_calls_with_taints(pa, pb, changed_ops, &tainted_a, &tainted_b);
        let mut newly_tainted = false;
        for (ra, rb) in &spans {
            for idx in ra.clone() {
                if let Some(&wi) = t2w_a.get(&idx) {
                    if !tainted_a[wi] {
                        tainted_a[idx] = true;
                        newly_tainted = true;
                    }
                }
            }
            for idx in rb.clone() {
                if let Some(&wi) = t2w_b.get(&idx) {
                    if !tainted_b[wi] {
                        tainted_b[idx] = true;
                        newly_tainted = true;
                    }
                }
            }
            // Coalesce state-only spans (no written buffers, only persistent state mutations)
            // forward to the earliest downstream call that reads any mutated state so replay
            // can compare observable output buffers without dumping entire state arenas.
            if !ra.is_empty() {
                let acc_a = calls_access(ma, &pa[ra.clone()]);
                if acc_a.writes.is_empty() && !acc_a.state_writes.is_empty() {
                    if let Some(consumer) = find_state_consumer(ma, pa, ra.end, &acc_a.state_writes) {
                        for slot in &mut tainted_a[ra.end..=consumer] {
                            if !*slot {
                                *slot = true;
                                newly_tainted = true;
                            }
                        }
                    }
                }
            }
            if !rb.is_empty() {
                let acc_b = calls_access(mb, &pb[rb.clone()]);
                if acc_b.writes.is_empty() && !acc_b.state_writes.is_empty() {
                    if let Some(consumer) = find_state_consumer(mb, pb, rb.end, &acc_b.state_writes) {
                        for slot in &mut tainted_b[rb.end..=consumer] {
                            if !*slot {
                                *slot = true;
                                newly_tainted = true;
                            }
                        }
                    }
                }
            }
        }
        if !newly_tainted {
            return spans;
        }
        expand_tainted_triggers(&mut tainted_a, &t2w_a);
        expand_tainted_triggers(&mut tainted_b, &t2w_b);
    }
}

fn program_metadata_diffs(pa: &ProgramSpec, pb: &ProgramSpec) -> Vec<NamedDiff> {
    let mut out = Vec::new();
    if pa.derive != pb.derive {
        out.push(NamedDiff {
            name: "derive".to_string(),
            kind: "changed".to_string(),
            detail: format!("{} -> {}", pa.derive, pb.derive),
        });
    }
    if pa.init != pb.init {
        out.push(NamedDiff {
            name: "init".to_string(),
            kind: "changed".to_string(),
            detail: format!("{} -> {}", pa.init, pb.init),
        });
    }
    if pa.step != pb.step {
        out.push(NamedDiff {
            name: "step".to_string(),
            kind: "changed".to_string(),
            detail: format!("{} -> {}", json!(pa.step), json!(pb.step)),
        });
    }
    if pa.role != pb.role {
        out.push(NamedDiff {
            name: "role".to_string(),
            kind: "changed".to_string(),
            detail: format!("{} -> {}", json!(pa.role), json!(pb.role)),
        });
    }
    if pa.graph != pb.graph {
        out.push(NamedDiff {
            name: "graph".to_string(),
            kind: "changed".to_string(),
            detail: format!("{} -> {}", pa.graph, pb.graph),
        });
    }
    let wa: BTreeSet<&str> = pa.active_workers.iter().map(String::as_str).collect();
    let wb: BTreeSet<&str> = pb.active_workers.iter().map(String::as_str).collect();
    if wa != wb {
        out.push(NamedDiff {
            name: "active_workers".to_string(),
            kind: "changed".to_string(),
            detail: format!("{wa:?} -> {wb:?}"),
        });
    }
    out
}

/// Computes the complete static Span Diff between `reference` and `candidate`.
pub fn diff_manifests(reference: &Manifest, candidate: &Manifest) -> SpanDiff {
    let changed = op_changes(reference, candidate);
    let changed_workers = worker_changes(reference, candidate, &changed);
    let mut diff =
        SpanDiff { ref_model: reference.model.clone(), cand_model: candidate.model.clone(), ..Default::default() };

    for (name, kind) in &changed {
        let detail = match *kind {
            "interface" => {
                format!("{} -> {} params", reference.ops[name].params.len(), candidate.ops[name].params.len())
            }
            _ => kind.to_string(),
        };
        diff.op_diffs.push(NamedDiff { name: name.clone(), kind: (*kind).to_string(), detail });
    }

    for (name, kind) in &changed_workers {
        let detail = match *kind {
            "op" => {
                let op_name = &reference.workers[name].op;
                let op_kind = changed.get(op_name).copied().unwrap_or("changed");
                format!("op `{op_name}` ({op_kind})")
            }
            _ => kind.to_string(),
        };
        diff.worker_diffs.push(NamedDiff { name: name.clone(), kind: (*kind).to_string(), detail });
    }

    for bname in reference.buffers.keys().chain(candidate.buffers.keys()).collect::<BTreeSet<_>>() {
        let kind = match (reference.buffers.get(bname), candidate.buffers.get(bname)) {
            (Some(a), Some(b)) if json!(a) != json!(b) => "changed",
            (Some(_), None) => "removed",
            (None, Some(_)) => "added",
            _ => continue,
        };
        diff.buffer_diffs.push(NamedDiff { name: bname.clone(), kind: kind.to_string(), detail: String::new() });
    }

    for (pname, pa) in &reference.programs {
        let Some(pb) = candidate.programs.get(pname) else {
            diff.skipped_programs.push(format!("{pname} (only in ref)"));
            continue;
        };
        let raw_spans = align_program_calls(reference, candidate, &pa.calls, &pb.calls, &changed, &changed_workers);
        let mut spans = Vec::with_capacity(raw_spans.len());
        let mut diff_a_calls = 0usize;
        for (ra, rb) in raw_spans {
            diff_a_calls += ra.len();
            let ia = frontier_inputs(reference, pname, ra.clone());
            let ib = frontier_inputs(candidate, pname, rb.clone());
            let acc_a = call_access(reference, pname, ra.clone());
            let acc_b = call_access(candidate, pname, rb.clone());
            let frontier_match = ia == ib
                && acc_a.writes == acc_b.writes
                && acc_a.state_reads == acc_b.state_reads
                && acc_a.state_writes == acc_b.state_writes;
            if !frontier_match {
                diff.frontier_mismatch = true;
            }
            spans.push(Span {
                a_start: ra.start,
                a_end: ra.end,
                b_start: rb.start,
                b_end: rb.end,
                a_ops: pa.calls[ra].iter().map(|c| c.op.clone()).collect(),
                b_ops: pb.calls[rb].iter().map(|c| c.op.clone()).collect(),
                frontier_match,
            });
        }
        let metadata_diffs = program_metadata_diffs(pa, pb);
        diff.programs.push(ProgramSpanDiff {
            program: pname.clone(),
            ref_calls: pa.calls.len(),
            cand_calls: pb.calls.len(),
            shared_calls: pa.calls.len().saturating_sub(diff_a_calls),
            metadata_diffs,
            spans,
        });
    }
    for pname in candidate.programs.keys() {
        if !reference.programs.contains_key(pname) {
            diff.skipped_programs.push(format!("{pname} (only in cand)"));
        }
    }

    diff
}
