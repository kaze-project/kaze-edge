//! Static structural Span Diff between a reference and candidate `edge-1` manifest.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;

use kaze_edge_manifest::{
    parse_memop, Arena, BufferKind, BufferSpec, Call, CallArg, Dir, Launch, LaunchArg, Manifest, ModuleSpec,
    ModuleTarget, OpSpec, ParamType, ProgramSpec, WorkerArg,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub global_diffs: Vec<NamedDiff>,
    pub op_diffs: Vec<NamedDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worker_diffs: Vec<NamedDiff>,
    pub buffer_diffs: Vec<NamedDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub program_diffs: Vec<NamedDiff>,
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

pub(crate) type ModuleSig = (ModuleTarget, String, BTreeMap<String, (String, String)>);

pub(crate) fn module_signature(md: &ModuleSpec) -> ModuleSig {
    let arch_sigs = md
        .arch_sources
        .iter()
        .map(|(arch, src)| (arch.clone(), (src.source.clone(), src.sha256.to_ascii_lowercase())))
        .collect();
    (md.target, md.sha256.to_ascii_lowercase(), arch_sigs)
}

fn same_primary_module_sigs(ma: &Manifest, x: &OpSpec, mb: &Manifest, y: &OpSpec) -> bool {
    let primary_sig = |m: &Manifest, l: &Launch| {
        l.module().and_then(|name| m.modules.get(name)).map(|md| (md.target, md.sha256.to_ascii_lowercase()))
    };
    x.implementation
        .launches
        .iter()
        .zip(&y.implementation.launches)
        .all(|(a, b)| primary_sig(ma, a) == primary_sig(mb, b))
}

fn same_op_impl(ma: &Manifest, x: &OpSpec, mb: &Manifest, y: &OpSpec) -> bool {
    if x.scratch != y.scratch {
        return false;
    }
    if json!(x.implementation) != json!(y.implementation) {
        return false;
    }
    let module_sig = |m: &Manifest, l: &Launch| l.module().and_then(|name| m.modules.get(name)).map(module_signature);
    x.implementation
        .launches
        .iter()
        .zip(&y.implementation.launches)
        .all(|(a, b)| module_sig(ma, a) == module_sig(mb, b))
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

fn is_pure_peer_copy_op(op: &OpSpec) -> bool {
    !op.implementation.launches.is_empty()
        && op.implementation.launches.iter().all(|l| matches!(l, Launch::Builtin(b) if b.entry == "extern:peer_copy"))
}

fn peer_copy_call_args<'a>(m: &'a Manifest, c: &'a Call) -> Vec<(Option<&'a CallArg>, Option<&'a CallArg>)> {
    let mut pairs = Vec::new();
    if c.op == "extern:peer_copy" {
        pairs.push((c.args.first(), c.args.get(1)));
        return pairs;
    }
    let Some(op) = m.ops.get(&c.op) else {
        return pairs;
    };
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        if b.entry != "extern:peer_copy" {
            continue;
        }
        let resolve = |slot: usize| -> Option<&'a CallArg> {
            match &b.args {
                Some(largs) => match largs.get(slot) {
                    Some(LaunchArg::Param { param }) => c.args.get(*param),
                    _ => None,
                },
                None => c.args.get(slot),
            }
        };
        pairs.push((resolve(0), resolve(1)));
    }
    pairs
}

fn record_call_arg_access(acc: &mut AccessSet, arg: &CallArg, is_write: bool) {
    match arg {
        CallArg::Buf { buf, .. } => {
            if is_write {
                acc.writes.insert(buf.clone());
            } else {
                acc.reads.insert(buf.clone());
            }
        }
        CallArg::State { state, .. } => {
            if is_write {
                acc.state_writes.insert(state.clone());
            } else {
                acc.state_reads.insert(state.clone());
            }
        }
        _ => {}
    }
}

fn calls_access(m: &Manifest, calls: &[Call]) -> AccessSet {
    let mut acc = AccessSet::default();
    for c in calls {
        let pure_peer_copy = m.ops.get(&c.op).is_some_and(is_pure_peer_copy_op);
        if !pure_peer_copy {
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
        }
        for (src, dst) in peer_copy_call_args(m, c) {
            if let Some(arg) = src {
                record_call_arg_access(&mut acc, arg, false);
            }
            if let Some(arg) = dst {
                record_call_arg_access(&mut acc, arg, true);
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
                if w.op == "extern:peer_copy" {
                    if let Some(WorkerArg::Call(arg)) = w.args.first() {
                        record_call_arg_access(&mut acc, arg, false);
                    }
                    if let Some(WorkerArg::Call(arg)) = w.args.get(1) {
                        record_call_arg_access(&mut acc, arg, true);
                    }
                } else if let Some(wop) = m.ops.get(&w.op) {
                    for (warg, param) in w.args.iter().zip(&wop.params) {
                        match (warg, param) {
                            (WorkerArg::Call(CallArg::State { state, .. }), ParamType::State { dir, .. }) => {
                                if matches!(dir, Dir::In | Dir::InOut) {
                                    acc.state_reads.insert(state.clone());
                                }
                                if matches!(dir, Dir::Out | Dir::InOut) {
                                    acc.state_writes.insert(state.clone());
                                }
                            }
                            (WorkerArg::Call(CallArg::Buf { buf, .. }), ParamType::Buf { dir, .. }) => {
                                if matches!(dir, Dir::In | Dir::InOut) {
                                    acc.reads.insert(buf.clone());
                                }
                                if matches!(dir, Dir::Out | Dir::InOut) {
                                    acc.writes.insert(buf.clone());
                                }
                            }
                            _ => {}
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
        let mut op_writes: Vec<String> = Vec::new();
        let pure_peer_copy = m.ops.get(&c.op).is_some_and(is_pure_peer_copy_op);
        if !pure_peer_copy {
            if let Some(op) = m.ops.get(&c.op) {
                for (arg, param) in c.args.iter().zip(&op.params) {
                    if let (CallArg::Buf { buf, .. }, ParamType::Buf { dir, .. }) = (arg, param) {
                        if matches!(dir, Dir::In | Dir::InOut) {
                            record_buf_read(buf, &written, &mut inputs);
                        }
                        if matches!(dir, Dir::Out | Dir::InOut) {
                            op_writes.push(buf.clone());
                        }
                    }
                }
            }
        }
        for (src, dst) in peer_copy_call_args(m, c) {
            if let Some(CallArg::Buf { buf, .. }) = src {
                record_buf_read(buf, &written, &mut inputs);
            }
            if let Some(CallArg::Buf { buf, .. }) = dst {
                op_writes.push(buf.clone());
            }
        }
        written.extend(op_writes);

        // Triggered worker wakes after the triggering op writes its doorbell and payload buffers.
        if let Some(wname) = c.triggers_worker.as_deref() {
            if let Some(w) = m.workers.get(wname) {
                let mut worker_writes: Vec<String> = Vec::new();
                record_buf_read(&w.watch.buf, &written, &mut inputs);
                for name in &w.reads {
                    if !m.states.contains_key(name) {
                        record_buf_read(name, &written, &mut inputs);
                    }
                }
                if w.op == "extern:peer_copy" {
                    if let Some(WorkerArg::Call(CallArg::Buf { buf, .. })) = w.args.first() {
                        record_buf_read(buf, &written, &mut inputs);
                    }
                    if let Some(WorkerArg::Call(CallArg::Buf { buf, .. })) = w.args.get(1) {
                        worker_writes.push(buf.clone());
                    }
                } else if let Some(wop) = m.ops.get(&w.op) {
                    for (warg, param) in w.args.iter().zip(&wop.params) {
                        if let (WorkerArg::Call(CallArg::Buf { buf, .. }), ParamType::Buf { dir, .. }) = (warg, param) {
                            if matches!(dir, Dir::In | Dir::InOut) {
                                record_buf_read(buf, &written, &mut inputs);
                            }
                            if matches!(dir, Dir::Out | Dir::InOut) {
                                worker_writes.push(buf.clone());
                            }
                        }
                    }
                }
                if w.watch.clear_on_ack {
                    worker_writes.push(w.watch.buf.clone());
                }
                worker_writes.push(w.signal.buf.clone());
                for name in &w.writes {
                    if !m.states.contains_key(name) {
                        worker_writes.push(name.clone());
                    }
                }
                written.extend(worker_writes);
            }
        }
    }
    inputs
}

fn buffer_escapes_after(m: &Manifest, calls: &[Call], after_idx: usize, buf: &str) -> bool {
    let is_workspace = m.buffers.get(buf).is_some_and(|spec| spec.kind == BufferKind::Workspace);
    if !is_workspace {
        return true;
    }
    for idx in (after_idx + 1)..calls.len() {
        let c_acc = calls_access(m, &calls[idx..idx + 1]);
        if c_acc.reads.contains(buf) {
            return true;
        }
        if c_acc.writes.contains(buf) {
            // Pure overwrite without reading kills prior definition.
            return false;
        }
    }
    false
}

fn frontier_outputs_in_calls(m: &Manifest, calls: &[Call], range: Range<usize>) -> BTreeSet<String> {
    let mut outputs = BTreeSet::new();
    let end = range.end.min(calls.len());
    let start = range.start.min(end);
    if start == end {
        return outputs;
    }
    let acc = calls_access(m, &calls[start..end]);
    for buf in acc.writes {
        if buffer_escapes_after(m, calls, end - 1, &buf) {
            outputs.insert(buf);
        }
    }
    outputs
}

/// Computes the live (escaping) frontier output buffers written inside `prog[range]`:
/// includes every non-`Workspace` buffer written inside the range (e.g. `Output`, `Carry`),
/// plus any `Workspace` buffer written inside the range that may be read by a subsequent call
/// in `prog[range.end..]` before being unconditionally overwritten. Purely span-internal
/// `Workspace` intermediates (such as buffers eliminated by 2->1 kernel fusion) are excluded.
pub fn frontier_outputs(m: &Manifest, prog: &str, range: Range<usize>) -> BTreeSet<String> {
    let Some(p) = m.programs.get(prog) else {
        return BTreeSet::new();
    };
    frontier_outputs_in_calls(m, &p.calls, range)
}

/// Returns the deterministic set of worker synchronization mailbox buffers (`watch.buf`,
/// completion `signal.buf`, and any `bypass_signals` declared in `prog`) that must never be
/// injected as frontier pre-images during span replay.
pub fn worker_mailbox_buffers(m: &Manifest, prog: &str) -> BTreeSet<String> {
    let mut mailboxes = BTreeSet::new();
    for w in m.workers.values() {
        mailboxes.insert(w.watch.buf.clone());
        mailboxes.insert(w.signal.buf.clone());
    }
    if let Some(p) = m.programs.get(prog) {
        for c in &p.calls {
            for sig in &c.bypass_signals {
                mailboxes.insert(sig.clone());
            }
        }
    }
    mailboxes
}

fn call_memop_wait_buffers(m: &Manifest, call: &Call) -> Vec<String> {
    let mut waited = Vec::new();
    let Some(op) = m.ops.get(&call.op) else {
        return waited;
    };
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        if !parse_memop(&b.entry).is_some_and(|info| info.is_wait) {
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

/// Bidirectionally expands taint across every `[trigger_idx ..= wait_idx]` worker interval:
/// if ANY call inside `[trigger_idx ..= wait_idx]` (trigger, interior overlap op, or `memop:wait`)
/// is tainted, the entire interval is tainted to fixed point so Phase-2 replay never starts
/// mid-flight or injects `mb.done == 0` ahead of a `memop:wait`.
fn expand_tainted_triggers(tainted: &mut [bool], trigger_to_wait: &BTreeMap<usize, usize>) {
    if tainted.is_empty() {
        return;
    }
    let last = tainted.len() - 1;
    let mut changed = true;
    while changed {
        changed = false;
        for (&ti, &wi) in trigger_to_wait {
            let lo = ti.min(last);
            let hi = wi.min(last);
            if lo <= hi && tainted[lo..=hi].iter().any(|&t| t) {
                for slot in &mut tainted[lo..=hi] {
                    if !*slot {
                        *slot = true;
                        changed = true;
                    }
                }
            }
        }
    }
}

fn range_overlaps_interval(r: &Range<usize>, ti: usize, wi: usize) -> bool {
    if r.is_empty() {
        // An empty span sits between `r.start - 1` and `r.start`; if strictly inside `(ti, wi]`,
        // an insertion/deletion occurred while the async worker was in flight.
        r.start > ti && r.start <= wi
    } else {
        r.start <= wi && r.end > ti
    }
}

fn align_calls_with_taints(
    pa: &[Call],
    pb: &[Call],
    changed: &BTreeMap<String, &str>,
    tainted_a: &[bool],
    tainted_b: &[bool],
) -> Vec<(Range<usize>, Range<usize>)> {
    let key = |idx: usize, c: &Call, side: &str, force_diff: bool| {
        let mut rel_after: Vec<isize> = c.after.iter().map(|&dep| dep as isize - idx as isize).collect();
        rel_after.sort_unstable();
        let args =
            json!([c.args, c.lane, rel_after, c.update_on, c.triggers_worker, c.bypass_signals, c.preserve_on_reset]);
        if force_diff || changed.contains_key(&c.op) {
            format!("{}@{side}#{args}", c.op)
        } else {
            format!("{}#{args}", c.op)
        }
    };
    let ka: Vec<String> =
        pa.iter().enumerate().map(|(i, c)| key(i, c, "A", tainted_a.get(i).copied().unwrap_or(false))).collect();
    let kb: Vec<String> =
        pb.iter().enumerate().map(|(j, c)| key(j, c, "B", tainted_b.get(j).copied().unwrap_or(false))).collect();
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

fn call_non_doorbell_writes(m: &Manifest, call: &Call) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let worker_doorbells = call
        .triggers_worker
        .as_deref()
        .and_then(|wname| m.workers.get(wname))
        .map(|w| (w.watch.buf.as_str(), w.signal.buf.as_str()));
    let is_doorbell = |buf: &str| worker_doorbells.is_some_and(|(watch, sig)| buf == watch || buf == sig);

    let pure_peer_copy = m.ops.get(&call.op).is_some_and(is_pure_peer_copy_op);
    if !pure_peer_copy {
        if let Some(op) = m.ops.get(&call.op) {
            for (arg, param) in call.args.iter().zip(&op.params) {
                if let (CallArg::Buf { buf, .. }, ParamType::Buf { dir: Dir::Out | Dir::InOut, .. }) = (arg, param) {
                    if !is_doorbell(buf) {
                        out.insert(buf.clone());
                    }
                }
            }
        }
    }
    for (_, dst) in peer_copy_call_args(m, call) {
        if let Some(CallArg::Buf { buf, .. }) = dst {
            if !is_doorbell(buf) {
                out.insert(buf.clone());
            }
        }
    }
    if let Some(wname) = call.triggers_worker.as_deref() {
        if let Some(w) = m.workers.get(wname) {
            for name in &w.writes {
                if name != &w.watch.buf && name != &w.signal.buf && !m.states.contains_key(name) {
                    out.insert(name.clone());
                }
            }
            if w.op == "extern:peer_copy" {
                if let Some(WorkerArg::Call(CallArg::Buf { buf, .. })) = w.args.get(1) {
                    if buf != &w.watch.buf && buf != &w.signal.buf {
                        out.insert(buf.clone());
                    }
                }
            } else if let Some(wop) = m.ops.get(&w.op) {
                for (warg, param) in w.args.iter().zip(&wop.params) {
                    if let (
                        WorkerArg::Call(CallArg::Buf { buf, .. }),
                        ParamType::Buf { dir: Dir::Out | Dir::InOut, .. },
                    ) = (warg, param)
                    {
                        if buf != &w.watch.buf && buf != &w.signal.buf {
                            out.insert(buf.clone());
                        }
                    }
                }
            }
        }
    }
    out
}

/// Exact O(N) backward liveness over `calls` against `frontier_outs`: returns `reaches[i] == true`
/// iff at least one non-doorbell buffer written by `calls[i]` reaches `frontier_outs` (either
/// directly or via a live, non-overwritten intra-span read -> write buffer chain).
fn call_reaches_frontier_outputs(m: &Manifest, calls: &[Call], frontier_outs: &BTreeSet<String>) -> Vec<bool> {
    let mut reaches = vec![false; calls.len()];
    let mut live: BTreeSet<String> = frontier_outs.clone();
    for i in (0..calls.len()).rev() {
        let call = &calls[i];
        let writes_nd = call_non_doorbell_writes(m, call);
        let c_acc = calls_access(m, &calls[i..i + 1]);
        let hits_live = writes_nd.iter().any(|b| live.contains(b));
        reaches[i] = hits_live;
        // Pure overwrite (`writes` without reading) kills prior definitions of that buffer.
        for w in &c_acc.writes {
            if !c_acc.reads.contains(w) {
                live.remove(w);
            }
        }
        if hits_live {
            let doorbells = call
                .triggers_worker
                .as_deref()
                .and_then(|wname| m.workers.get(wname))
                .map(|w| (w.watch.buf.as_str(), w.signal.buf.as_str()));
            for r in c_acc.reads {
                if doorbells.is_none_or(|(watch, sig)| r != watch && r != sig) {
                    live.insert(r);
                }
            }
        }
    }
    reaches
}

fn call_writes_escaping_buffer(m: &Manifest, calls: &[Call], idx: usize) -> bool {
    call_non_doorbell_writes(m, &calls[idx]).iter().any(|buf| buffer_escapes_after(m, calls, idx, buf))
}

/// Returns the set of `State` names written inside `calls` whose mutations are NOT subsequently
/// observed by a consumer (either `In` or `InOut`) within `calls` whose non-doorbell buffer write
/// reaches `frontier_outs`.
///
/// When `is_changed` marks a call as modified across manifests, its own `InOut` state write
/// still needs downstream verification (so two adjacent changed `InOut` calls never mask a bug
/// in the second call's state write). An unchanged downstream `InOut` consumer that reads an
/// already-unverified state and writes a buffer reaching `frontier_outs` verifies that prior write.
pub(crate) fn unverified_state_writes_in_calls_checked(
    m: &Manifest,
    calls: &[Call],
    frontier_outs: &BTreeSet<String>,
    mut is_changed: impl FnMut(&Call) -> bool,
) -> BTreeSet<String> {
    let reaches_frontier = call_reaches_frontier_outputs(m, calls, frontier_outs);
    let mut unverified = BTreeSet::new();
    for (i, call) in calls.iter().enumerate() {
        let c_acc = calls_access(m, &calls[i..i + 1]);
        let writes_obs = reaches_frontier[i];
        let call_changed = is_changed(call);
        let mut observed_unchanged_inout = BTreeSet::new();
        if writes_obs {
            for s in &c_acc.state_reads {
                if unverified.remove(s) && c_acc.state_writes.contains(s) && !call_changed {
                    observed_unchanged_inout.insert(s.clone());
                }
            }
        }
        for s in c_acc.state_writes {
            if !observed_unchanged_inout.contains(&s) {
                unverified.insert(s);
            }
        }
    }
    unverified
}

/// Returns the set of `State` names written inside `prog[range]` that are not subsequently
/// observed by a frontier-reaching buffer-writing consumer inside `prog[range]`.
pub fn unverified_state_writes(m: &Manifest, prog: &str, range: Range<usize>) -> BTreeSet<String> {
    let Some(p) = m.programs.get(prog) else {
        return BTreeSet::new();
    };
    let end = range.end.min(p.calls.len());
    let start = range.start.min(end);
    let frontier_outs = frontier_outputs_in_calls(m, &p.calls, start..end);
    unverified_state_writes_in_calls_checked(m, &p.calls[start..end], &frontier_outs, |_| false)
}

/// Scans forward from `after_idx` propagating state dependencies across intermediate state-only
/// (or dead-workspace-only) calls until it finds the earliest call that reads `written_state`
/// (via `In` or `InOut`) AND writes at least one escaping (non-doorbell, non-dead-workspace)
/// buffer. Returns `None` if no such consumer exists, so the caller keeps the span tight and
/// verifies the state directly or fails closed as `Inconclusive`.
fn find_state_consumer(m: &Manifest, calls: &[Call], after_idx: usize, written_state: &str) -> Option<usize> {
    if after_idx >= calls.len() {
        return None;
    }
    let mut tainted_states = BTreeSet::new();
    tainted_states.insert(written_state.to_string());
    for idx in after_idx..calls.len() {
        let c_acc = calls_access(m, &calls[idx..idx + 1]);
        if !c_acc.state_reads.is_disjoint(&tainted_states) {
            let writes_obs = call_writes_escaping_buffer(m, calls, idx);
            if writes_obs {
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

/// Aligns two program call sequences, marking calls that trigger changed workers, bidirectionally
/// expanding any span overlapping `[trigger_idx ..= wait_idx]` to cover the full async worker
/// interval, and coalescing any span with unverified `state_writes` (both state-only and mixed
/// buffer+`State` spans) forward to the earliest observable downstream consumer of each state.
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
        let last_a = tainted_a.len().saturating_sub(1);
        let last_b = tainted_b.len().saturating_sub(1);
        for (ra, rb) in &spans {
            if !tainted_a.is_empty() {
                for (&ti, &wi) in &t2w_a {
                    if range_overlaps_interval(ra, ti, wi) {
                        for slot in &mut tainted_a[ti.min(last_a)..=wi.min(last_a)] {
                            if !*slot {
                                *slot = true;
                                newly_tainted = true;
                            }
                        }
                    }
                }
            }
            if !tainted_b.is_empty() {
                for (&ti, &wi) in &t2w_b {
                    if range_overlaps_interval(rb, ti, wi) {
                        for slot in &mut tainted_b[ti.min(last_b)..=wi.min(last_b)] {
                            if !*slot {
                                *slot = true;
                                newly_tainted = true;
                            }
                        }
                    }
                }
            }
            // Coalesce ANY span with unverified `state_writes` (both state-only and mixed
            // buffer+`State` spans) forward to the earliest observable downstream reader of each
            // mutated state so KV/GDN/cache mutations are never left silently unverified.
            if !ra.is_empty() {
                let f_outs_a = frontier_outputs_in_calls(ma, pa, ra.clone());
                let unv_a = unverified_state_writes_in_calls_checked(ma, &pa[ra.clone()], &f_outs_a, |c| {
                    changed_ops.contains_key(&c.op)
                        || c.triggers_worker.as_deref().is_some_and(|w| changed_workers.contains_key(w))
                });
                for st in &unv_a {
                    if let Some(consumer) = find_state_consumer(ma, pa, ra.end, st) {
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
                let f_outs_b = frontier_outputs_in_calls(mb, pb, rb.clone());
                let unv_b = unverified_state_writes_in_calls_checked(mb, &pb[rb.clone()], &f_outs_b, |c| {
                    changed_ops.contains_key(&c.op)
                        || c.triggers_worker.as_deref().is_some_and(|w| changed_workers.contains_key(w))
                });
                for st in &unv_b {
                    if let Some(consumer) = find_state_consumer(mb, pb, rb.end, st) {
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
    let ta: BTreeSet<&str> = pa.transient_vmm_states.iter().map(String::as_str).collect();
    let tb: BTreeSet<&str> = pb.transient_vmm_states.iter().map(String::as_str).collect();
    if ta != tb {
        out.push(NamedDiff {
            name: "transient_vmm_states".to_string(),
            kind: "changed".to_string(),
            detail: format!("{ta:?} -> {tb:?}"),
        });
    }
    out
}

fn arena_diff_detail(a: &Arena, b: &Arena) -> String {
    let mut parts = Vec::new();
    if a.tier() != b.tier() {
        parts.push(format!("tier: {} -> {}", a.tier(), b.tier()));
    }
    if a.device() != b.device() {
        let fmt_dev = |d: Option<u32>| d.map_or_else(|| "none".to_string(), |idx| idx.to_string());
        parts.push(format!("device: {} -> {}", fmt_dev(a.device()), fmt_dev(b.device())));
    }
    if a.uma_fold() != b.uma_fold() {
        parts.push(format!("uma_fold: {} -> {}", a.uma_fold(), b.uma_fold()));
    }
    let ja = json!(a);
    let jb = json!(b);
    if parts.is_empty() {
        format!("{ja} -> {jb}")
    } else {
        format!("{} ({ja} -> {jb})", parts.join(", "))
    }
}

fn diff_arenas(a: &BTreeMap<String, Arena>, b: &BTreeMap<String, Arena>, out: &mut Vec<NamedDiff>) {
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for k in keys {
        match (a.get(k), b.get(k)) {
            (Some(va), Some(vb)) if va != vb => {
                out.push(NamedDiff {
                    name: format!("arenas.{k}"),
                    kind: "changed".to_string(),
                    detail: arena_diff_detail(va, vb),
                });
            }
            (Some(_), None) => out.push(NamedDiff {
                name: format!("arenas.{k}"),
                kind: "removed".to_string(),
                detail: "only in ref".to_string(),
            }),
            (None, Some(_)) => out.push(NamedDiff {
                name: format!("arenas.{k}"),
                kind: "added".to_string(),
                detail: "only in cand".to_string(),
            }),
            _ => {}
        }
    }
}

fn diff_named_map<T: Serialize>(
    section: &str,
    a: &BTreeMap<String, T>,
    b: &BTreeMap<String, T>,
    out: &mut Vec<NamedDiff>,
) {
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for k in keys {
        match (a.get(k), b.get(k)) {
            (Some(va), Some(vb)) => {
                let ja = json!(va);
                let jb = json!(vb);
                if ja != jb {
                    out.push(NamedDiff {
                        name: format!("{section}.{k}"),
                        kind: "changed".to_string(),
                        detail: format!("{ja} -> {jb}"),
                    });
                }
            }
            (Some(_), None) => out.push(NamedDiff {
                name: format!("{section}.{k}"),
                kind: "removed".to_string(),
                detail: "only in ref".to_string(),
            }),
            (None, Some(_)) => out.push(NamedDiff {
                name: format!("{section}.{k}"),
                kind: "added".to_string(),
                detail: "only in cand".to_string(),
            }),
            (None, None) => {}
        }
    }
}

fn buffer_diff_detail(a: &BufferSpec, b: &BufferSpec) -> String {
    let mut fields = Vec::new();
    if a.arena != b.arena {
        fields.push(format!("arena: {} -> {}", a.arena, b.arena));
    }
    if a.dtype != b.dtype {
        fields.push(format!("dtype: {} -> {}", a.dtype, b.dtype));
    }
    if a.shape != b.shape {
        fields.push("shape".to_string());
    }
    if a.kind != b.kind {
        fields.push("kind".to_string());
    }
    if a.align != b.align {
        fields.push("align".to_string());
    }
    if a.reset_before_exec != b.reset_before_exec {
        fields.push("reset_before_exec".to_string());
    }
    if a.fill != b.fill {
        fields.push("fill".to_string());
    }
    if a.domain != b.domain {
        fields.push("domain".to_string());
    }
    if a.bind != b.bind {
        fields.push("bind".to_string());
    }
    if a.overflow_arena != b.overflow_arena {
        fields.push("overflow_arena".to_string());
    }
    if a.preserve_on_reset != b.preserve_on_reset {
        fields.push("preserve_on_reset".to_string());
    }
    fields.join(", ")
}

fn derive_init_kind(derive: bool, init: bool) -> Option<&'static str> {
    match (derive, init) {
        (true, true) => Some("derive+init"),
        (true, false) => Some("derive"),
        (false, true) => Some("init"),
        (false, false) => None,
    }
}

/// Computes the complete static Span Diff between `reference` and `candidate`.
pub fn diff_manifests(reference: &Manifest, candidate: &Manifest) -> SpanDiff {
    let changed = op_changes(reference, candidate);
    let changed_workers = worker_changes(reference, candidate, &changed);
    let mut diff =
        SpanDiff { ref_model: reference.model.clone(), cand_model: candidate.model.clone(), ..Default::default() };

    diff_named_map("constants", &reference.constants, &candidate.constants, &mut diff.global_diffs);
    diff_named_map("calib", &reference.calib, &candidate.calib, &mut diff.global_diffs);
    diff_named_map("vars", &reference.vars, &candidate.vars, &mut diff.global_diffs);
    diff_named_map("states", &reference.states, &candidate.states, &mut diff.global_diffs);
    diff_arenas(&reference.arenas, &candidate.arenas, &mut diff.global_diffs);

    for (name, kind) in &changed {
        let detail = match *kind {
            "interface" => {
                format!("{} -> {} params", reference.ops[name].params.len(), candidate.ops[name].params.len())
            }
            "impl" => {
                let ra = &reference.ops[name];
                let rb = &candidate.ops[name];
                if ra.scratch != rb.scratch && json!(ra.implementation) == json!(rb.implementation) {
                    "scratch".to_string()
                } else if ra.scratch == rb.scratch
                    && json!(ra.implementation) == json!(rb.implementation)
                    && same_primary_module_sigs(reference, ra, candidate, rb)
                {
                    "arch_sources".to_string()
                } else {
                    "impl".to_string()
                }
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
        let (kind, detail) = match (reference.buffers.get(bname), candidate.buffers.get(bname)) {
            (Some(a), Some(b)) if json!(a) != json!(b) => ("changed", buffer_diff_detail(a, b)),
            (Some(_), None) => ("removed", "only in ref".to_string()),
            (None, Some(_)) => ("added", "only in cand".to_string()),
            _ => continue,
        };
        diff.buffer_diffs.push(NamedDiff { name: bname.clone(), kind: kind.to_string(), detail });
    }

    for (pname, pa) in &reference.programs {
        let Some(pb) = candidate.programs.get(pname) else {
            diff.skipped_programs.push(format!("{pname} (only in ref)"));
            if let Some(di_kind) = derive_init_kind(pa.derive, pa.init) {
                diff.program_diffs.push(NamedDiff {
                    name: pname.clone(),
                    kind: di_kind.to_string(),
                    detail: "removed in candidate".to_string(),
                });
            }
            continue;
        };
        let raw_spans = align_program_calls(reference, candidate, &pa.calls, &pb.calls, &changed, &changed_workers);
        let mut spans = Vec::with_capacity(raw_spans.len());
        let mut diff_a_calls = 0usize;
        for (ra, rb) in raw_spans {
            diff_a_calls += ra.len();
            let ia = frontier_inputs(reference, pname, ra.clone());
            let ib = frontier_inputs(candidate, pname, rb.clone());
            let oa = frontier_outputs(reference, pname, ra.clone());
            let ob = frontier_outputs(candidate, pname, rb.clone());
            let acc_a = call_access(reference, pname, ra.clone());
            let acc_b = call_access(candidate, pname, rb.clone());
            let frontier_match = ia == ib
                && oa == ob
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
        if let Some(di_kind) = derive_init_kind(pa.derive || pb.derive, pa.init || pb.init) {
            if !spans.is_empty() || !metadata_diffs.is_empty() {
                diff.program_diffs.push(NamedDiff {
                    name: pname.clone(),
                    kind: di_kind.to_string(),
                    detail: format!("{} differing span(s), {} metadata diff(s)", spans.len(), metadata_diffs.len()),
                });
            }
        }
        diff.programs.push(ProgramSpanDiff {
            program: pname.clone(),
            ref_calls: pa.calls.len(),
            cand_calls: pb.calls.len(),
            shared_calls: pa.calls.len().saturating_sub(diff_a_calls),
            metadata_diffs,
            spans,
        });
    }
    for (pname, pb) in &candidate.programs {
        if !reference.programs.contains_key(pname) {
            diff.skipped_programs.push(format!("{pname} (only in cand)"));
            if let Some(di_kind) = derive_init_kind(pb.derive, pb.init) {
                diff.program_diffs.push(NamedDiff {
                    name: pname.clone(),
                    kind: di_kind.to_string(),
                    detail: "added in candidate".to_string(),
                });
            }
        }
    }

    diff
}
