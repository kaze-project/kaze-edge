use super::rules_programs::CallWait;
use super::*;

// ---------------------------------------------------------------------------
// Rules 4, 6 & 7c: Program Deadlock Freedom, Vector-Clock Races, Stream Join
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Resource<'a> {
    Buffer(&'a str),
    State(&'a str),
    Scratch(&'a str),
}

impl std::fmt::Display for Resource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Resource::Buffer(b) => write!(f, "buffer `{b}`"),
            Resource::State(s) => write!(f, "state `{s}`"),
            Resource::Scratch(o) => write!(f, "scratch of op `{o}`"),
        }
    }
}

#[derive(Debug, Clone)]
enum EventKind {
    GpuCall(usize),
    WorkerExec { trigger_call: usize, worker_name: String },
}

struct EventNode<'a> {
    kind: EventKind,
    timelines: Vec<usize>,
    vc: Vec<u32>,
    touches: Vec<(Resource<'a>, bool)>,
}

fn gpu_call_touches<'a>(manifest: &'a Manifest, call: &'a Call) -> Vec<(Resource<'a>, bool)> {
    let Some(op) = manifest.ops.get(&call.op) else {
        return Vec::new();
    };
    let mut map: BTreeMap<Resource<'a>, bool> = BTreeMap::new();
    for (arg, param) in call.args.iter().zip(&op.params) {
        let writes = param.dir().is_some_and(|d| d != Dir::In);
        match arg {
            CallArg::Buf { buf, .. } => {
                *map.entry(Resource::Buffer(buf.as_str())).or_insert(false) |= writes;
            }
            CallArg::State { state, .. } => {
                *map.entry(Resource::State(state.as_str())).or_insert(false) |= writes;
            }
            _ => {}
        }
    }
    if !op.scratch.is_empty() {
        *map.entry(Resource::Scratch(call.op.as_str())).or_insert(false) |= true;
    }
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        if b.entry != "extern:peer_copy" {
            continue;
        }
        let default_args: Vec<LaunchArg>;
        let largs: &[LaunchArg] = match &b.args {
            Some(a) => a.as_slice(),
            None => {
                default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
                &default_args
            }
        };
        for (slot, writes) in [(0usize, false), (1usize, true)] {
            if let Some(LaunchArg::Param { param: pidx }) = largs.get(slot) {
                match call.args.get(*pidx) {
                    Some(CallArg::Buf { buf, .. }) => {
                        *map.entry(Resource::Buffer(buf.as_str())).or_insert(false) |= writes;
                    }
                    Some(CallArg::State { state, .. }) => {
                        *map.entry(Resource::State(state.as_str())).or_insert(false) |= writes;
                    }
                    _ => {}
                }
            }
        }
    }
    map.into_iter().collect()
}

fn worker_exec_touches<'a>(worker: &'a WorkerSpec, manifest: &'a Manifest) -> Vec<(Resource<'a>, bool)> {
    let mut map: BTreeMap<Resource<'a>, bool> = BTreeMap::new();
    *map.entry(Resource::Buffer(worker.watch.buf.as_str())).or_insert(false) |= worker.watch.clear_on_ack;
    *map.entry(Resource::Buffer(worker.signal.buf.as_str())).or_insert(false) |= true;
    for r in &worker.reads {
        let res =
            if manifest.states.contains_key(r) { Resource::State(r.as_str()) } else { Resource::Buffer(r.as_str()) };
        *map.entry(res).or_insert(false) |= false;
    }
    for w in &worker.writes {
        let res =
            if manifest.states.contains_key(w) { Resource::State(w.as_str()) } else { Resource::Buffer(w.as_str()) };
        *map.entry(res).or_insert(false) |= true;
    }
    // Also derive directed accesses directly from worker.op + worker.args so forged
    // worker.reads/writes declarations can never hide Rule 6 cross-device races.
    let mark_arg = |map: &mut BTreeMap<Resource<'a>, bool>, arg: &'a WorkerArg, writes: bool| match arg {
        WorkerArg::Call(CallArg::Buf { buf, .. }) => {
            *map.entry(Resource::Buffer(buf.as_str())).or_insert(false) |= writes;
        }
        WorkerArg::Call(CallArg::State { state, .. }) => {
            *map.entry(Resource::State(state.as_str())).or_insert(false) |= writes;
        }
        _ => {}
    };
    match worker.op.as_str() {
        "extern:dma_gather_batch" | "extern:dma_gather_2d" => {
            if let Some(a0) = worker.args.first() {
                mark_arg(&mut map, a0, false);
            }
            if let Some(a1) = worker.args.get(1) {
                mark_arg(&mut map, a1, true);
            }
            if let Some(a2) = worker.args.get(2) {
                mark_arg(&mut map, a2, false);
            }
        }
        "extern:peer_copy" => {
            if let Some(a0) = worker.args.first() {
                mark_arg(&mut map, a0, false);
            }
            if let Some(a1) = worker.args.get(1) {
                mark_arg(&mut map, a1, true);
            }
        }
        "extern:nvme_gather_fixed" => {
            if let Some(a0) = worker.args.first() {
                mark_arg(&mut map, a0, false);
            }
            if let Some(a1) = worker.args.get(1) {
                mark_arg(&mut map, a1, false);
            }
            if let Some(a2) = worker.args.get(2) {
                mark_arg(&mut map, a2, true);
            }
        }
        op_name => {
            if let Some(op) = manifest.ops.get(op_name) {
                for (warg, param) in worker.args.iter().zip(&op.params) {
                    let writes = param.dir().is_some_and(|d| d != Dir::In);
                    mark_arg(&mut map, warg, writes);
                }
            }
        }
    }
    map.into_iter().collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WatchWriteGuard {
    None,
    Unconditional,
    Conditional(When),
    MultipleConditional,
}

struct TriggerAnalysis {
    watch_guard: WatchWriteGuard,
    is_unconditional_memop_trigger: bool,
    writes_zero_watch: bool,
    writable_buf_guards: BTreeMap<String, WatchWriteGuard>,
}

fn is_literal_zero_memop_val(manifest: &Manifest, call: &Call, val_arg: Option<&LaunchArg>) -> bool {
    match val_arg {
        Some(
            LaunchArg::U64 { u64: 0 }
            | LaunchArg::U32 { u32: 0 }
            | LaunchArg::I64 { i64: 0 }
            | LaunchArg::I32 { i32: 0 }
            | LaunchArg::U8 { u8: 0 }
            | LaunchArg::I8 { i8: 0 },
        ) => true,
        Some(LaunchArg::Constant { constant }) => manifest.constants.get(constant).and_then(|c| c.as_u64()) == Some(0),
        Some(LaunchArg::Expr { expr: Expr::Int(0) }) => true,
        Some(LaunchArg::Param { param }) => match call.args.get(*param) {
            Some(
                CallArg::U64 { u64: 0 }
                | CallArg::U32 { u32: 0 }
                | CallArg::I64 { i64: 0 }
                | CallArg::I32 { i32: 0 }
                | CallArg::U8 { u8: 0 }
                | CallArg::I8 { i8: 0 },
            ) => true,
            Some(CallArg::Constant { constant }) => {
                manifest.constants.get(constant).and_then(|c| c.as_u64()) == Some(0)
            }
            Some(CallArg::Expr { expr: Expr::Int(0) }) => true,
            _ => false,
        },
        _ => false,
    }
}

fn merge_write_guard(cur: WatchWriteGuard, when: Option<&When>) -> WatchWriteGuard {
    match (cur, when) {
        (_, None) | (WatchWriteGuard::Unconditional, _) => WatchWriteGuard::Unconditional,
        (WatchWriteGuard::None, Some(w)) => WatchWriteGuard::Conditional(w.clone()),
        (WatchWriteGuard::Conditional(existing), Some(w)) if existing == *w => WatchWriteGuard::Conditional(existing),
        (WatchWriteGuard::Conditional(_), Some(_)) | (WatchWriteGuard::MultipleConditional, _) => {
            WatchWriteGuard::MultipleConditional
        }
    }
}

fn analyze_trigger_call(manifest: &Manifest, op: &OpSpec, call: &Call, watch_buf: &str) -> TriggerAnalysis {
    let mut watch_guard = WatchWriteGuard::None;
    let mut has_module_launch = false;
    let mut has_memop_watch_write = false;
    let mut writes_zero_watch = false;
    let mut writable_buf_guards: BTreeMap<String, WatchWriteGuard> = BTreeMap::new();

    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                has_module_launch = true;
                for (pidx, (arg, param)) in call.args.iter().zip(&op.params).enumerate() {
                    if !matches!(param, ParamType::Buf { dir: Dir::Out | Dir::InOut, .. }) {
                        continue;
                    }
                    let CallArg::Buf { buf, offset: 0 } = arg else { continue };
                    if !launch_references_param(launch, pidx) {
                        continue;
                    }
                    let entry = writable_buf_guards.entry(buf.clone()).or_insert(WatchWriteGuard::None);
                    let next = merge_write_guard(entry.clone(), m.when.as_ref());
                    *entry = next;
                    if buf == watch_buf {
                        watch_guard = merge_write_guard(watch_guard, m.when.as_ref());
                    }
                }
            }
            Launch::Builtin(b) => {
                if let Some(minfo) = parse_memop(&b.entry) {
                    if minfo.is_wait {
                        continue;
                    }
                    let target_pidx = match &b.args {
                        Some(a) => match a.first() {
                            Some(LaunchArg::Param { param }) => Some(*param),
                            _ => None,
                        },
                        None => Some(0),
                    };
                    let default_val_arg = LaunchArg::Param { param: 1 };
                    let val_arg = match &b.args {
                        Some(a) => a.get(1),
                        None => Some(&default_val_arg),
                    };
                    if let Some(pidx) = target_pidx {
                        if matches!(op.params.get(pidx), Some(ParamType::Buf { dir: Dir::Out | Dir::InOut, .. })) {
                            if let Some(CallArg::Buf { buf, offset: 0 }) = call.args.get(pidx) {
                                let entry = writable_buf_guards.entry(buf.clone()).or_insert(WatchWriteGuard::None);
                                let next = merge_write_guard(entry.clone(), b.when.as_ref());
                                *entry = next;
                                if buf == watch_buf {
                                    has_memop_watch_write = true;
                                    watch_guard = merge_write_guard(watch_guard, b.when.as_ref());
                                    if is_literal_zero_memop_val(manifest, call, val_arg) {
                                        writes_zero_watch = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (pidx, (arg, param)) in call.args.iter().zip(&op.params).enumerate() {
                        if !matches!(param, ParamType::Buf { dir: Dir::Out | Dir::InOut, .. }) {
                            continue;
                        }
                        let CallArg::Buf { buf, offset: 0 } = arg else { continue };
                        if !launch_references_param(launch, pidx) {
                            continue;
                        }
                        let entry = writable_buf_guards.entry(buf.clone()).or_insert(WatchWriteGuard::None);
                        let next = merge_write_guard(entry.clone(), b.when.as_ref());
                        *entry = next;
                        if buf == watch_buf {
                            watch_guard = merge_write_guard(watch_guard, b.when.as_ref());
                        }
                    }
                }
            }
        }
    }

    let is_unconditional_memop_trigger =
        !has_module_launch && has_memop_watch_write && matches!(watch_guard, WatchWriteGuard::Unconditional);
    TriggerAnalysis { watch_guard, is_unconditional_memop_trigger, writes_zero_watch, writable_buf_guards }
}

fn resolve_call_gpu_timelines(manifest: &Manifest, call: &Call) -> Vec<(u32, u8)> {
    let mut devices = BTreeSet::new();
    if let Some(op) = manifest.ops.get(&call.op) {
        let default_args: Vec<LaunchArg> = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
        for launch in &op.implementation.launches {
            match launch {
                Launch::Module(m) => {
                    if manifest.modules.get(&m.module).is_some_and(|ms| ms.target == ModuleTarget::Cubin) {
                        let largs = m.args.as_deref().unwrap_or(&default_args);
                        for la in largs {
                            collect_launch_arg_vram_devices(manifest, op, call, la, &mut devices);
                        }
                    }
                }
                Launch::Builtin(b) => {
                    let largs = b.args.as_deref().unwrap_or(&default_args);
                    if b.entry == "extern:peer_copy" {
                        if largs.len() >= 2 {
                            if let Some(Some(sd)) = resolve_peer_copy_arg_device(manifest, op, call, &largs[0]) {
                                devices.insert(sd);
                            }
                            if let Some(Some(dd)) = resolve_peer_copy_arg_device(manifest, op, call, &largs[1]) {
                                devices.insert(dd);
                            }
                        }
                    } else {
                        for la in largs {
                            collect_launch_arg_vram_devices(manifest, op, call, la, &mut devices);
                        }
                    }
                }
            }
        }
    }
    if devices.is_empty() {
        vec![(0, call.lane)]
    } else {
        devices.into_iter().map(|d| (d, call.lane)).collect()
    }
}

fn bypass_guard_covers(buf_guard: &WatchWriteGuard, trigger_guard: &WatchWriteGuard) -> bool {
    match (buf_guard, trigger_guard) {
        (WatchWriteGuard::Unconditional, _) => true,
        (WatchWriteGuard::Conditional(bw), WatchWriteGuard::Conditional(tw)) => bw == tw,
        _ => false,
    }
}

pub(super) fn verify_program_liveness_and_races(
    manifest: &Manifest,
    pname: &str,
    prog: &ProgramSpec,
    active_workers: &BTreeSet<String>,
    call_waits: &[Vec<CallWait>],
    report: &mut VerifyReport,
) {
    let n = prog.calls.len();
    let ploc = format!("programs.{pname}");
    let call_desc = |i: usize| -> String {
        let c = &prog.calls[i];
        match &c.label {
            Some(l) => format!("{ploc}.calls[{i}]({l}, lane {})", c.lane),
            None => format!("{ploc}.calls[{i}](lane {})", c.lane),
        }
    };

    let call_dev_lanes: Vec<Vec<(u32, u8)>> =
        prog.calls.iter().map(|c| resolve_call_gpu_timelines(manifest, c)).collect();
    let mut gpu_tl_set: BTreeSet<(u32, u8)> = BTreeSet::new();
    gpu_tl_set.insert((0, 0));
    for dls in &call_dev_lanes {
        for &dl in dls {
            gpu_tl_set.insert(dl);
        }
    }
    let gpu_to_tl: BTreeMap<(u32, u8), usize> = gpu_tl_set.iter().enumerate().map(|(idx, &dl)| (dl, idx)).collect();
    let num_gpu_tls = gpu_to_tl.len();
    let call_gpu_tls: Vec<Vec<usize>> =
        call_dev_lanes.iter().map(|dls| dls.iter().map(|dl| gpu_to_tl[dl]).collect()).collect();

    // Step 1: GPU-only vector clocks keyed by `(device_id, lane)` for exact DAG ancestor queries (`u ->+ v`)
    let mut gpu_vc: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut last_on_tl: Vec<Option<usize>> = vec![None; num_gpu_tls];
    for (i, c) in prog.calls.iter().enumerate() {
        let tls = &call_gpu_tls[i];
        let mut vc = vec![0u32; num_gpu_tls];
        for &tl in tls {
            if let Some(prev) = last_on_tl[tl] {
                for k in 0..num_gpu_tls {
                    vc[k] = vc[k].max(gpu_vc[prev][k]);
                }
            }
        }
        for &dep in &c.after {
            if dep < i {
                for k in 0..num_gpu_tls {
                    vc[k] = vc[k].max(gpu_vc[dep][k]);
                }
            }
        }
        for &tl in tls {
            vc[tl] += 1;
            last_on_tl[tl] = Some(i);
        }
        gpu_vc.push(vc);
    }

    let gpu_happens_before = |u: usize, v: usize| -> bool {
        if u >= v {
            return false;
        }
        call_gpu_tls[u].iter().any(|&u_tl| gpu_vc[u][u_tl] <= gpu_vc[v][u_tl])
    };

    // Rule 7c: Multi-lane `graph: true` programs must join all side lanes back to lane 0 before end
    if prog.graph && num_gpu_tls > 1 {
        let last_idx = n - 1;
        if prog.calls[last_idx].lane != 0 {
            report.push(
                "E07_GRAPH_UNJOINED_LANE",
                call_desc(last_idx),
                "multi-lane `graph: true` program must end on lane 0 after joining all side lanes",
            );
        } else {
            for (&(_dev, lane), &tl) in &gpu_to_tl {
                if lane == 0 {
                    continue;
                }
                if let Some(side_last) = last_on_tl[tl] {
                    if !gpu_happens_before(side_last, last_idx) {
                        report.push(
                            "E07_GRAPH_UNJOINED_LANE",
                            call_desc(side_last),
                            format!(
                                "side lane {lane} is never joined back into lane 0 before program end {}",
                                call_desc(last_idx)
                            ),
                        );
                    }
                }
            }
        }
    }

    // Step 2 (Rule 4): Validate trigger watch-buffer writes, match every `memop:wait(S)` to a
    // fresh strictly preceding trigger call in FIFO order with matching `when` guards, and enforce
    // bypass args on `.cubin` trigger ops.
    let mut trigger_analyses: BTreeMap<usize, TriggerAnalysis> = BTreeMap::new();
    for (ti, call) in prog.calls.iter().enumerate() {
        let Some(wname) = call.triggers_worker.as_deref() else { continue };
        let Some(wspec) = manifest.workers.get(wname) else { continue };
        let Some(op) = manifest.ops.get(&call.op) else { continue };
        let analysis = analyze_trigger_call(manifest, op, call, &wspec.watch.buf);
        match &analysis.watch_guard {
            WatchWriteGuard::None => {
                report.push(
                    "E04_TRIGGER_NO_WATCH_WRITE",
                    call_desc(ti),
                    format!(
                        "call triggers worker `{wname}`, but op `{}` never writes watch buffer `{}` at offset 0",
                        call.op, wspec.watch.buf
                    ),
                );
            }
            WatchWriteGuard::MultipleConditional => {
                report.push(
                    "E04_WHEN_MISMATCH",
                    call_desc(ti),
                    format!(
                        "call triggers worker `{wname}` via multiple conditional launches with distinct `when` guards on watch buffer `{}`",
                        wspec.watch.buf
                    ),
                );
            }
            WatchWriteGuard::Unconditional | WatchWriteGuard::Conditional(_) => {}
        }
        if analysis.writes_zero_watch && matches!(wspec.watch.mode, WatchMode::NonzeroU32 | WatchMode::NonzeroU64) {
            report.push(
                "E04_WATCH_ZERO_WRITE",
                call_desc(ti),
                format!(
                    "call triggers worker `{wname}` (`{:?}`), but memop writes literal 0 to watch buffer `{}` (worker will never wake)",
                    wspec.watch.mode, wspec.watch.buf
                ),
            );
        }
        // On `.cubin`/module trigger ops (and conditional memop triggers), every declared
        // `bypass_signals` buffer must be passed as a writable (`out`/`inout`) buffer arg at offset 0.
        if !analysis.is_unconditional_memop_trigger {
            for sig in &call.bypass_signals {
                let writable_ok = analysis
                    .writable_buf_guards
                    .get(sig)
                    .is_some_and(|bg| bypass_guard_covers(bg, &analysis.watch_guard));
                if !writable_ok {
                    report.push(
                        "E04_DEADLOCK_NO_BYPASS",
                        call_desc(ti),
                        format!(
                            "trigger op `{}` declares bypass signal `{sig}`, but does not pass `{sig}` as a writable (`out`/`inout`) buffer arg at offset 0 bound to a launch",
                            call.op
                        ),
                    );
                }
            }
        }
        trigger_analyses.insert(ti, analysis);
    }

    let mut matched_wait_triggers: Vec<Vec<(usize, String)>> = vec![Vec::new(); n];
    let mut consumed_triggers: BTreeSet<(usize, String)> = BTreeSet::new();

    for (wi, waits) in call_waits.iter().enumerate() {
        for wait in waits {
            let sig_buf = &wait.sig_buf;
            let mut candidate: Option<(usize, String)> = None;
            // FIFO matching: pair each wait with the earliest unmatched preceding trigger.
            for (ti, tcall) in prog.calls.iter().enumerate().take(wi) {
                if !gpu_happens_before(ti, wi) {
                    continue;
                }
                let Some(wname) = tcall.triggers_worker.as_deref() else {
                    continue;
                };
                if !active_workers.contains(wname) {
                    continue;
                }
                let Some(wspec) = manifest.workers.get(wname) else {
                    continue;
                };
                if wspec.signal.buf == *sig_buf && !consumed_triggers.contains(&(ti, sig_buf.clone())) {
                    candidate = Some((ti, wname.to_string()));
                    break;
                }
            }

            match candidate {
                None => {
                    report.push(
                        "E04_DEADLOCK_DANGLING_WAIT",
                        call_desc(wi),
                        format!(
                            "memop:wait on `{sig_buf}` has no preceding unmatched `triggers_worker` call whose active worker signals `{sig_buf}`"
                        ),
                    );
                }
                Some((ti, wname)) => {
                    if wait.offset != 0 {
                        report.push(
                            "E04_WAIT_OFFSET_MISMATCH",
                            call_desc(wi),
                            format!(
                                "memop:wait on `{sig_buf}` uses non-zero byte offset {}, which cannot match worker `{wname}` signal (workers always signal offset 0)",
                                wait.offset
                            ),
                        );
                    }
                    consumed_triggers.insert((ti, sig_buf.clone()));

                    let is_memop_trigger = trigger_analyses.get(&ti).is_some_and(|a| a.is_unconditional_memop_trigger);
                    if !is_memop_trigger && !prog.calls[ti].bypass_signals.iter().any(|s| s == sig_buf) {
                        report.push(
                            "E04_DEADLOCK_NO_BYPASS",
                            call_desc(ti),
                            format!(
                                "call triggers worker `{wname}` for wait {} on `{sig_buf}`, but `bypass_signals` does not include `{sig_buf}` (empty-work deadlock hazard)",
                                call_desc(wi)
                            ),
                        );
                    }

                    // Enforce matching `when` guards between trigger and wait; never inject
                    // a happens-before edge for mismatched or unguarded conditional waits.
                    let when_ok = match (trigger_analyses.get(&ti).map(|a| &a.watch_guard), &wait.when) {
                        (Some(WatchWriteGuard::Unconditional), None) => true,
                        (Some(WatchWriteGuard::Conditional(tw)), Some(ww)) if tw == ww => true,
                        (Some(WatchWriteGuard::Unconditional), Some(ww)) => {
                            report.push(
                                "E04_WHEN_MISMATCH",
                                call_desc(wi),
                                format!(
                                    "conditional memop:wait (`when: {}`) cannot synchronize unconditional trigger {} on `{sig_buf}`",
                                    ww.var,
                                    call_desc(ti)
                                ),
                            );
                            false
                        }
                        (Some(WatchWriteGuard::Conditional(tw)), None) => {
                            report.push(
                                "E04_WHEN_MISMATCH",
                                call_desc(wi),
                                format!(
                                    "unconditional memop:wait on `{sig_buf}` cannot pair with conditional trigger {} (`when: {}`) (deadlock when guard is false)",
                                    call_desc(ti),
                                    tw.var
                                ),
                            );
                            false
                        }
                        (Some(WatchWriteGuard::Conditional(tw)), Some(ww)) => {
                            report.push(
                                "E04_WHEN_MISMATCH",
                                call_desc(wi),
                                format!(
                                    "memop:wait `when` guard ({}: {:?}..={:?}) does not match trigger {} `when` guard ({}: {:?}..={:?})",
                                    ww.var,
                                    ww.min,
                                    ww.max,
                                    call_desc(ti),
                                    tw.var,
                                    tw.min,
                                    tw.max
                                ),
                            );
                            false
                        }
                        _ => false,
                    };
                    if when_ok {
                        matched_wait_triggers[wi].push((ti, wname));
                    }
                }
            }
        }
    }

    // Every trigger of a non-cancelable worker must be waited on before program exit.
    for (ti, call) in prog.calls.iter().enumerate() {
        let Some(wname) = call.triggers_worker.as_deref() else { continue };
        if !active_workers.contains(wname) {
            continue;
        }
        let Some(wspec) = manifest.workers.get(wname) else { continue };
        if !wspec.cancelable && !consumed_triggers.contains(&(ti, wspec.signal.buf.clone())) {
            report.push(
                "E04_UNWAITED_TRIGGER",
                call_desc(ti),
                format!(
                    "call triggers non-cancelable worker `{wname}`, but no subsequent `memop:wait` waits on signal `{}` before program exit",
                    wspec.signal.buf
                ),
            );
        }
    }

    // Step 3 (Rule 6): Unified Vector-Clock Race Check across GPU `(device, lane)` + resident workers
    let worker_to_tl: BTreeMap<&str, usize> =
        active_workers.iter().enumerate().map(|(idx, name)| (name.as_str(), num_gpu_tls + idx)).collect();
    let total_timelines = num_gpu_tls + worker_to_tl.len();

    let mut events: Vec<EventNode<'_>> = Vec::with_capacity(n + active_workers.len());
    let mut call_event_idx: Vec<usize> = vec![0; n];
    let mut trigger_work_event: BTreeMap<(usize, String), usize> = BTreeMap::new();
    let mut last_event_on_tl: Vec<Option<usize>> = vec![None; total_timelines];

    for (i, c) in prog.calls.iter().enumerate() {
        let tls = &call_gpu_tls[i];
        let mut vc = vec![0u32; total_timelines];

        for &tl in tls {
            if let Some(prev_ev) = last_event_on_tl[tl] {
                for k in 0..total_timelines {
                    vc[k] = vc[k].max(events[prev_ev].vc[k]);
                }
            }
        }
        for &dep in &c.after {
            if dep < i {
                let dep_ev = call_event_idx[dep];
                for k in 0..total_timelines {
                    vc[k] = vc[k].max(events[dep_ev].vc[k]);
                }
            }
        }
        for (ti, wname) in &matched_wait_triggers[i] {
            if let Some(&wev) = trigger_work_event.get(&(*ti, wname.clone())) {
                for k in 0..total_timelines {
                    vc[k] = vc[k].max(events[wev].vc[k]);
                }
            }
        }

        for &tl in tls {
            vc[tl] += 1;
        }
        let ev_id = events.len();
        events.push(EventNode {
            kind: EventKind::GpuCall(i),
            timelines: tls.clone(),
            vc,
            touches: gpu_call_touches(manifest, c),
        });
        call_event_idx[i] = ev_id;
        for &tl in tls {
            last_event_on_tl[tl] = Some(ev_id);
        }

        if let Some(wname) = &c.triggers_worker {
            if let (Some(&wtl), Some(wspec)) = (worker_to_tl.get(wname.as_str()), manifest.workers.get(wname)) {
                let mut wvc = events[ev_id].vc.clone();
                if let Some(prev_wev) = last_event_on_tl[wtl] {
                    for k in 0..total_timelines {
                        wvc[k] = wvc[k].max(events[prev_wev].vc[k]);
                    }
                }
                wvc[wtl] += 1;
                let wev_id = events.len();
                events.push(EventNode {
                    kind: EventKind::WorkerExec { trigger_call: i, worker_name: wname.clone() },
                    timelines: vec![wtl],
                    vc: wvc,
                    touches: worker_exec_touches(wspec, manifest),
                });
                trigger_work_event.insert((i, wname.clone()), wev_id);
                last_event_on_tl[wtl] = Some(wev_id);
            }
        }
    }

    let mut by_resource: BTreeMap<Resource<'_>, Vec<Vec<(usize, bool)>>> = BTreeMap::new();
    let event_desc = |ev: &EventNode<'_>| -> String {
        match &ev.kind {
            EventKind::GpuCall(ci) => call_desc(*ci),
            EventKind::WorkerExec { trigger_call, worker_name } => {
                format!("worker `{worker_name}` triggered by {}", call_desc(*trigger_call))
            }
        }
    };

    for (ev_id, ev) in events.iter().enumerate() {
        for &(res, writes) in &ev.touches {
            let tl_lists = by_resource.entry(res).or_insert_with(|| vec![Vec::new(); total_timelines]);
            let mut reported_against: BTreeSet<usize> = BTreeSet::new();
            for (other_tl, accesses) in tl_lists.iter().enumerate() {
                if ev.timelines.contains(&other_tl) {
                    continue;
                }
                for &(other_ev_id, other_writes) in accesses.iter().rev() {
                    let other_ev = &events[other_ev_id];
                    let other_before_cur = other_ev.timelines.iter().any(|&tl| other_ev.vc[tl] <= ev.vc[tl]);
                    if other_before_cur {
                        break;
                    }
                    let cur_before_other = ev.timelines.iter().any(|&tl| ev.vc[tl] <= other_ev.vc[tl]);
                    if !cur_before_other && (writes || other_writes) && reported_against.insert(other_ev_id) {
                        let is_cross_device = matches!(ev.kind, EventKind::WorkerExec { .. })
                            || matches!(other_ev.kind, EventKind::WorkerExec { .. });
                        let code = if is_cross_device { "E06_CROSS_DEVICE_RACE" } else { "E06_LANE_RACE" };
                        let (a_mode, b_mode) =
                            (if other_writes { "writes" } else { "reads" }, if writes { "writes" } else { "reads" });
                        report.push(
                            code,
                            event_desc(ev),
                            format!(
                                "data race on {res}: {} {a_mode} it concurrently with {} which {b_mode} it without synchronizing happens-before edge",
                                event_desc(other_ev),
                                event_desc(ev)
                            ),
                        );
                    }
                }
            }
            for &tl in &ev.timelines {
                tl_lists[tl].push((ev_id, writes));
            }
        }
    }
}
