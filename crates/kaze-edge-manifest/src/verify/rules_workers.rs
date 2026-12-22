use super::*;

// ---------------------------------------------------------------------------
// Rule 2b + Rule 3a + Rule 5a: Workers validation
// ---------------------------------------------------------------------------

pub(super) fn verify_rule2_3_5_workers(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let interval_env = IntervalEnv {
        constants: &manifest.constants,
        vars_min: &ctx.vars_min,
        vars_max: &ctx.vars_max,
        calib_min: &ctx.calib_min,
        calib_max: &ctx.calib_max,
    };

    for (wname, w) in &manifest.workers {
        let loc = format!("workers.{wname}");

        if w.cancelable && w.device != WorkerDevice::Nvme {
            ctx.report.push(
                "E01_UNSUPPORTED_CANCELABLE",
                &loc,
                format!("`cancelable: true` is only supported on `nvme` workers, found `{}`", w.device),
            );
        }

        // Enforce WatchMode <-> clear_on_ack invariant to prevent infinite dispatch storms.
        match w.watch.mode {
            WatchMode::NonzeroU32 | WatchMode::NonzeroU64 if !w.watch.clear_on_ack => {
                ctx.report.push(
                    "E04_WATCH_CLEAR_REQUIRED",
                    format!("{loc}.watch"),
                    format!(
                        "worker `{wname}` watch mode `{:?}` requires `clear_on_ack: true` to prevent infinite re-dispatch storms",
                        w.watch.mode
                    ),
                );
            }
            WatchMode::MonotonicU32 | WatchMode::MonotonicU64 if w.watch.clear_on_ack => {
                ctx.report.push(
                    "E04_WATCH_CLEAR_FORBIDDEN",
                    format!("{loc}.watch"),
                    format!("worker `{wname}` watch mode `{:?}` forbids `clear_on_ack: true`", w.watch.mode),
                );
            }
            _ => {}
        }

        if let Some(th) = &w.threads {
            ctx.used.mark_expr(th, manifest);
            let mut tvars = Vec::new();
            collect_expr_vars(th, manifest, &mut tvars);
            if !tvars.is_empty() {
                ctx.report.push(
                    "E01_WORKER_VAR",
                    &loc,
                    format!("worker threads expression cannot reference dynamic vars {tvars:?}"),
                );
            }
            match th.eval_interval(&interval_env) {
                Ok((lo, hi)) => {
                    if lo == 0 {
                        ctx.report.push("E01_WORKER_THREADS", &loc, "worker threads lower bound must be >= 1");
                    }
                    if hi == 0 {
                        ctx.report.push("E01_WORKER_THREADS", &loc, "worker threads upper bound must be >= 1");
                    }
                }
                Err(e) => ctx.report.push("E01_WORKER_THREADS", &loc, format!("worker threads expr error: {e}")),
            }
        }
        if let Some(sb) = &w.scratch_bytes {
            let sloc = format!("{loc}.scratch_bytes");
            ctx.used.mark_expr(sb, manifest);
            let mut svars = Vec::new();
            collect_expr_vars(sb, manifest, &mut svars);
            if !svars.is_empty() {
                ctx.report.push(
                    "E01_WORKER_VAR",
                    &sloc,
                    format!("worker scratch_bytes expression cannot reference dynamic vars {svars:?}"),
                );
            }
            match sb.eval_interval(&interval_env) {
                Ok((lo, hi)) => {
                    if !(WORKER_SCRATCH_MIN_BYTES..=WORKER_SCRATCH_MAX_BYTES).contains(&lo) {
                        ctx.report.push(
                            "E01_WORKER_SCRATCH_BYTES",
                            &sloc,
                            format!(
                                "worker scratch_bytes lower bound ({lo}) must be in [{WORKER_SCRATCH_MIN_BYTES}, {WORKER_SCRATCH_MAX_BYTES}]"
                            ),
                        );
                    }
                    if !(WORKER_SCRATCH_MIN_BYTES..=WORKER_SCRATCH_MAX_BYTES).contains(&hi) {
                        ctx.report.push(
                            "E01_WORKER_SCRATCH_BYTES",
                            &sloc,
                            format!(
                                "worker scratch_bytes upper bound ({hi}) must be in [{WORKER_SCRATCH_MIN_BYTES}, {WORKER_SCRATCH_MAX_BYTES}]"
                            ),
                        );
                    }
                }
                Err(e) => ctx.report.push(
                    "E01_WORKER_SCRATCH_BYTES",
                    &sloc,
                    format!("worker scratch_bytes interval error: {e}"),
                ),
            }
        }

        // Validate watch & signal mailbox buffers
        verify_worker_mailbox_buf(
            manifest,
            &w.watch.buf,
            w.watch.mode.expected_dtype(),
            "watch",
            &format!("{loc}.watch ({:?})", w.watch.mode),
            &loc,
            &mut ctx.used,
            &mut ctx.signal_buf_accesses,
            &mut ctx.replay_reset_required,
            &mut ctx.report,
        );
        verify_worker_mailbox_buf(
            manifest,
            &w.signal.buf,
            w.signal.mode.expected_dtype(),
            "signal",
            &format!("{loc}.signal ({:?})", w.signal.mode),
            &loc,
            &mut ctx.used,
            &mut ctx.signal_buf_accesses,
            &mut ctx.replay_reset_required,
            &mut ctx.report,
        );

        // Rule 3: watch.buf and signal.buf must be distinct buffers
        if w.watch.buf == w.signal.buf {
            ctx.report.push(
                "E03_FALSE_SHARING",
                &loc,
                format!(
                    "worker watch and signal share the same buffer `{}` (must be separate 64B-aligned buffers)",
                    w.watch.buf
                ),
            );
        }

        // Validate worker.reads & worker.writes existence and arena isolation
        let used_in_derive = manifest.programs.values().any(|p| {
            p.derive
                && (p.active_workers.iter().any(|wn| wn == wname)
                    || p.calls.iter().any(|c| c.triggers_worker.as_deref() == Some(wname.as_str())))
        });
        let used_outside_derive = manifest.programs.values().any(|p| {
            !p.derive
                && (p.active_workers.iter().any(|wn| wn == wname)
                    || p.calls.iter().any(|c| c.triggers_worker.as_deref() == Some(wname.as_str())))
        });
        let derive_only_worker = used_in_derive && !used_outside_derive;

        let mut decl_reads: BTreeSet<String> = BTreeSet::new();
        let mut decl_writes: BTreeSet<String> = BTreeSet::new();
        for r in &w.reads {
            decl_reads.insert(r.clone());
            check_worker_mem_tier(
                manifest,
                w.device,
                r,
                false,
                derive_only_worker,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        }
        for wr in &w.writes {
            decl_writes.insert(wr.clone());
            check_worker_mem_tier(
                manifest,
                w.device,
                wr,
                true,
                derive_only_worker,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        }

        // Validate worker.op and worker.args exact match with reads/writes
        if let Some(ext) = w.op.strip_prefix("extern:") {
            verify_worker_extern_op(
                manifest,
                w,
                ext,
                derive_only_worker,
                &ctx.buffer_max_bytes,
                &ctx.state_max_bytes,
                &decl_reads,
                &decl_writes,
                &interval_env,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        } else if let Some(op) = manifest.ops.get(&w.op) {
            ctx.used.ops.insert(w.op.clone());
            verify_worker_manifest_op(
                manifest,
                w,
                op,
                &ctx.buffer_max_bytes,
                &ctx.state_max_bytes,
                &decl_reads,
                &decl_writes,
                &interval_env,
                &loc,
                &mut ctx.used,
                &mut ctx.report,
            );
        } else {
            ctx.report.push("E01_UNKNOWN_OP", &loc, format!("worker references unknown op `{}`", w.op));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_mailbox_buf(
    manifest: &Manifest,
    buf_name: &str,
    expected_dt: DType,
    role_kind: &str,
    reason: &str,
    loc: &str,
    used: &mut UsageTracker,
    signal_buf_accesses: &mut BTreeMap<String, Vec<(u64, String)>>,
    replay_reset_required: &mut BTreeMap<String, String>,
    report: &mut VerifyReport,
) {
    let Some(buf) = manifest.buffers.get(buf_name) else {
        report.push("E01_UNKNOWN_BUFFER", loc, format!("{role_kind} references unknown buffer `{buf_name}`"));
        return;
    };
    used.buffers.insert(buf_name.to_string());
    signal_buf_accesses.entry(buf_name.to_string()).or_default().push((0, format!("{loc}.{role_kind}")));
    replay_reset_required.entry(buf_name.to_string()).or_insert_with(|| reason.to_string());

    let (dtype_code, arena_code) = if role_kind == "watch" {
        ("E02_WORKER_WATCH_DTYPE", "E02_WORKER_WATCH_ARENA")
    } else {
        ("E02_WORKER_SIGNAL_DTYPE", "E02_WORKER_SIGNAL_ARENA")
    };
    if buf.dtype != expected_dt {
        report.push(
            dtype_code,
            loc,
            format!("{role_kind} buffer `{buf_name}` has dtype `{}`, expected `{expected_dt}`", buf.dtype),
        );
    }
    match manifest.arenas.get(&buf.arena) {
        Some(Arena::HostMapped { coherent: true, .. }) => {}
        Some(Arena::HostMapped { coherent: false, .. }) => report.push(
            arena_code,
            loc,
            format!("{role_kind} buffer `{buf_name}` arena `{}` must have `coherent: true`", buf.arena),
        ),
        Some(other) => report.push(
            arena_code,
            loc,
            format!("{role_kind} buffer `{buf_name}` must be in a `host_mapped` arena, found `{}`", other.tier()),
        ),
        None => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn check_worker_mem_tier(
    manifest: &Manifest,
    device: WorkerDevice,
    mem_name: &str,
    is_write: bool,
    derive_only_worker: bool,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if let Some(b) = manifest.buffers.get(mem_name) {
        used.buffers.insert(mem_name.to_string());
        if is_write {
            let allowed_write = match b.kind {
                BufferKind::Workspace | BufferKind::Carry | BufferKind::Output => true,
                BufferKind::Weight => derive_only_worker,
                BufferKind::Input | BufferKind::Source => false,
            };
            if !allowed_write {
                report.push(
                    "E01_IMMUTABLE_WRITE",
                    loc,
                    format!("worker writes immutable `{}` buffer `{mem_name}`", b.kind),
                );
            }
            if derive_only_worker && b.overflow_arena.is_some() {
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("derive worker cannot write buffer `{mem_name}` with `overflow_arena`"),
                );
            }
        }
        if b.kind == BufferKind::Source && !derive_only_worker {
            report.push(
                "E01_SOURCE_OUTSIDE_DERIVE",
                loc,
                format!("`source` buffer `{mem_name}` may only be read by a `derive: true` worker"),
            );
        }
        if let Some(worst_tier) = buffer_worst_case_tier(manifest, b) {
            if worker_forbids_tier(device, worst_tier) {
                let extra = if b.overflow_arena.is_some() { " (via overflow_arena)" } else { "" };
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("{device} worker cannot access `{mem_name}` in `{worst_tier}` arena `{}`{extra}", b.arena),
                );
            }
        }
        if device == WorkerDevice::Dma && arena_is_unpinned_host(manifest, &b.arena) {
            report.push(
                "E02_ARENA_ISOLATION",
                loc,
                format!(
                    "dma worker cannot access unpinned `pin_strategy: \"none\"` buffer `{mem_name}` in arena `{}`",
                    b.arena
                ),
            );
        }
    } else if let Some(s) = manifest.states.get(mem_name) {
        used.states.insert(mem_name.to_string());
        if let Some(arena) = manifest.arenas.get(s.arena()) {
            let tier = arena.tier();
            if worker_forbids_tier(device, tier) {
                report.push(
                    "E02_ARENA_ISOLATION",
                    loc,
                    format!("{device} worker cannot access state `{mem_name}` in `{tier}` arena `{}`", s.arena()),
                );
            }
        }
    } else {
        report.push("E01_UNKNOWN_MEM", loc, format!("worker references unknown buffer/state `{mem_name}`"));
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_extern_op(
    manifest: &Manifest,
    w: &WorkerSpec,
    ext: &str,
    derive_only_worker: bool,
    buffer_max_bytes: &BTreeMap<String, u64>,
    state_max_bytes: &BTreeMap<String, u64>,
    decl_reads: &BTreeSet<String>,
    decl_writes: &BTreeSet<String>,
    interval_env: &IntervalEnv<'_>,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if ext.is_empty() {
        report.push("E01_EXTERN_NAME", loc, "worker extern op name must not be empty");
    } else if !is_known_extern(&w.op) {
        report.push(
            "E01_UNKNOWN_EXTERN",
            loc,
            format!("unsupported worker extern op `{}` (supported: {})", w.op, KNOWN_EXTERN_OPS.join(", ")),
        );
    }
    let is_dma = ext == "dma_gather_batch" || ext == "dma_gather_2d";
    let is_nvme = ext == "nvme_gather_fixed";
    let is_peer_copy = ext == "peer_copy";

    if ext.starts_with("nvme_") && w.device != WorkerDevice::Nvme {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("extern op `{}` requires `device: \"nvme\"`, found `{}`", w.op, w.device),
        );
    } else if (ext.starts_with("dma_") || is_peer_copy) && w.device != WorkerDevice::Dma {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("extern op `{}` requires `device: \"dma\"`, found `{}`", w.op, w.device),
        );
    } else if ext.starts_with("cublaslt_") {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("GPU extern op `{}` cannot run on `{}` worker", w.op, w.device),
        );
    }
    if (is_dma || is_nvme) && !(3..=4).contains(&w.args.len()) {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("extern op `{}` expects 3 or 4 args, found {}", w.op, w.args.len()),
        );
    } else if is_peer_copy && w.args.len() != 3 {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("extern op `extern:peer_copy` expects 3 args [src, dst, bytes], found {}", w.args.len()),
        );
    }

    let mut expected_reads: BTreeSet<String> = BTreeSet::new();
    let mut expected_writes: BTreeSet<String> = BTreeSet::new();
    let mut dma_vram_devices: BTreeSet<u32> = BTreeSet::new();
    let mut peer_src_dev: Option<Option<u32>> = None;
    let mut peer_dst_dev: Option<Option<u32>> = None;

    for (ai, warg) in w.args.iter().enumerate() {
        let aloc = format!("{loc}.args[{ai}]");
        let is_dma_src = is_dma && ai == 0;
        let is_dma_dst = is_dma && ai == 1;
        let is_dma_plan = is_dma && ai == 2;
        let is_peer_src = is_peer_copy && ai == 0;
        let is_peer_dst = is_peer_copy && ai == 1;
        let is_peer_bytes = is_peer_copy && ai == 2;
        let is_nvme_src = is_nvme && ai == 0;
        let is_nvme_req = is_nvme && ai == 1;
        let is_nvme_dst = is_nvme && ai == 2;
        let is_write_slot = is_dma_dst || is_nvme_dst || is_peer_dst;

        // Validate exact per-slot arg kind for `dma_*`, `peer_copy`, and `nvme_gather_fixed`.
        if is_dma_src || is_dma_dst || is_peer_src || is_peer_dst {
            if !matches!(warg, WorkerArg::Call(CallArg::Buf { .. } | CallArg::State { .. })) {
                report.push("E01_WORKER_ARG", &aloc, format!("`{}` arg[{ai}] must be a buffer or state", w.op));
            }
        } else if is_dma_plan || is_nvme_src || is_nvme_req || is_nvme_dst {
            if !matches!(warg, WorkerArg::Call(CallArg::Buf { .. })) {
                report.push(
                    "E01_WORKER_ARG",
                    &aloc,
                    format!("`{}` arg[{ai}] must be a buffer (not state/scalar/watch_value)", w.op),
                );
            }
        } else if ((is_dma || is_nvme) && ai == 3) || is_peer_bytes {
            match warg {
                WorkerArg::WatchValue { watch_value: true } => {}
                WorkerArg::Call(
                    CallArg::U64 { .. }
                    | CallArg::U32 { .. }
                    | CallArg::U8 { .. }
                    | CallArg::I64 { .. }
                    | CallArg::I32 { .. }
                    | CallArg::I8 { .. }
                    | CallArg::Constant { .. }
                    | CallArg::Calib { .. }
                    | CallArg::Expr { .. },
                ) => {}
                WorkerArg::WatchValue { watch_value: false } => {}
                other => {
                    report.push(
                        "E01_WORKER_ARG",
                        &aloc,
                        format!(
                            "`{}` arg[{ai}] must be `watch_value: true` or static integer scalar, found `{other:?}`",
                            w.op
                        ),
                    );
                }
            }
        }

        match warg {
            WorkerArg::WatchValue { watch_value: true } => {}
            WorkerArg::WatchValue { watch_value: false } => {
                report.push("E01_WORKER_ARG", &aloc, "watch_value must be `true`");
            }
            WorkerArg::Call(CallArg::Buf { buf, offset }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    used.buffers.insert(buf.clone());
                    if is_write_slot {
                        let allowed_write = match bspec.kind {
                            BufferKind::Workspace | BufferKind::Carry | BufferKind::Output => true,
                            BufferKind::Weight => derive_only_worker,
                            BufferKind::Input | BufferKind::Source => false,
                        };
                        if !allowed_write {
                            report.push(
                                "E01_IMMUTABLE_WRITE",
                                &aloc,
                                format!("worker extern op `{}` writes immutable `{}` buffer `{buf}`", w.op, bspec.kind),
                            );
                        }
                    }
                    if is_nvme_src && *offset != 0 {
                        report.push(
                            "E01_OFFSET_OOB",
                            &aloc,
                            format!("`extern:nvme_gather_fixed` src buffer `{buf}` requires offset 0 (found {offset})"),
                        );
                    }
                    if let Some(&max_b) = buffer_max_bytes.get(buf) {
                        if *offset >= max_b {
                            report.push(
                                "E01_OFFSET_OOB",
                                &aloc,
                                format!("offset {offset} >= buffer `{buf}` max bytes {max_b}"),
                            );
                        }
                    }
                    if (is_dma_plan || is_nvme_req) && (*offset % 8 != 0) {
                        report.push(
                            "E01_OFFSET_ALIGN",
                            &aloc,
                            format!(
                                "{} buffer `{buf}` offset {offset} must be 8-byte aligned",
                                if is_dma_plan { "dma plan" } else { "nvme req" }
                            ),
                        );
                    }
                    if let Some(worst_tier) = buffer_worst_case_tier(manifest, bspec) {
                        if worker_forbids_tier(w.device, worst_tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{} worker cannot pass `{buf}` in `{worst_tier}` arena `{}`",
                                    w.device, bspec.arena
                                ),
                            );
                        }
                        if (is_dma_plan || is_nvme_req || is_nvme_dst)
                            && !matches!(worst_tier, ArenaTier::HostMapped | ArenaTier::HostPinned)
                        {
                            let role_label = if is_dma_plan {
                                "dma worker plan"
                            } else if is_nvme_req {
                                "nvme worker req"
                            } else {
                                "nvme worker dst"
                            };
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{role_label} buffer `{buf}` must stay in `host_mapped` or `host_pinned` (no overflow_arena), found `{worst_tier}`"
                                ),
                            );
                        }
                    }
                    if w.device == WorkerDevice::Dma && arena_is_unpinned_host(manifest, &bspec.arena) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            &aloc,
                            format!(
                                "dma worker cannot pass unpinned `pin_strategy: \"none\"` buffer `{buf}` in arena `{}`",
                                bspec.arena
                            ),
                        );
                    }
                    let buf_dev = manifest.arenas.get(&bspec.arena).and_then(Arena::device);
                    if is_dma {
                        if let Some(d) = buf_dev {
                            dma_vram_devices.insert(d);
                        }
                    } else if is_peer_src {
                        peer_src_dev = Some(buf_dev);
                        if buf_dev.is_none() || bspec.overflow_arena.is_some() {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "`extern:peer_copy` src `{buf}` must reside in a `vram_static` or `vram_vmm` arena"
                                ),
                            );
                        }
                    } else if is_peer_dst {
                        peer_dst_dev = Some(buf_dev);
                        if buf_dev.is_none() || bspec.overflow_arena.is_some() {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "`extern:peer_copy` dst `{buf}` must reside in a `vram_static` or `vram_vmm` arena"
                                ),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
                if is_write_slot {
                    expected_writes.insert(buf.clone());
                } else if is_dma_src || is_dma_plan || is_nvme_src || is_nvme_req || is_peer_src {
                    expected_reads.insert(buf.clone());
                }
            }
            WorkerArg::Call(CallArg::State { state, offset }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    used.states.insert(state.clone());
                    if *offset > 0 {
                        if let Some(&max_b) = state_max_bytes.get(state) {
                            if *offset >= max_b {
                                report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= state `{state}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    if let Some(aspec) = manifest.arenas.get(sspec.arena()) {
                        let tier = aspec.tier();
                        if worker_forbids_tier(w.device, tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{} worker cannot pass state `{state}` in `{tier}` arena `{}`",
                                    w.device,
                                    sspec.arena()
                                ),
                            );
                        }
                        let st_dev = aspec.device();
                        if is_dma {
                            if let Some(d) = st_dev {
                                dma_vram_devices.insert(d);
                            }
                        } else if is_peer_src {
                            peer_src_dev = Some(st_dev);
                            if st_dev.is_none() {
                                report.push(
                                    "E02_ARENA_ISOLATION",
                                    &aloc,
                                    format!("`extern:peer_copy` src state `{state}` must reside in `vram_static` or `vram_vmm`"),
                                );
                            }
                        } else if is_peer_dst {
                            peer_dst_dev = Some(st_dev);
                            if st_dev.is_none() {
                                report.push(
                                    "E02_ARENA_ISOLATION",
                                    &aloc,
                                    format!("`extern:peer_copy` dst state `{state}` must reside in `vram_static` or `vram_vmm`"),
                                );
                            }
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
                if is_write_slot {
                    expected_writes.insert(state.clone());
                } else if is_dma_src || is_peer_src {
                    expected_reads.insert(state.clone());
                }
            }
            WorkerArg::Call(CallArg::Var { var }) => {
                if manifest.vars.contains_key(var) {
                    used.vars.insert(var.clone());
                } else {
                    report.push("E01_UNKNOWN_VAR", &aloc, format!("unknown var `{var}`"));
                }
                report.push(
                    "E01_WORKER_VAR",
                    &aloc,
                    format!("worker extern args cannot reference dynamic var `{var}`"),
                );
            }
            WorkerArg::Call(CallArg::Calib { calib }) => {
                if let Some(cspec) = manifest.calib.get(calib) {
                    used.calibs.insert(calib.clone());
                    if cspec.dtype == CalibDType::F32 || cspec.min.as_u64().is_none() {
                        report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("worker extern scalar calib `{calib}` must be a non-negative integer"),
                        );
                    } else if is_nvme && ai == 3 && cspec.min.as_u64() == Some(0) {
                        report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("`extern:nvme_gather_fixed` row_bytes calib `{calib}` lower bound must be >= 1"),
                        );
                    }
                } else {
                    report.push("E01_UNKNOWN_CALIB", &aloc, format!("unknown calib `{calib}`"));
                }
            }
            WorkerArg::Call(CallArg::Constant { constant }) => {
                if let Some(val) = manifest.constants.get(constant) {
                    used.constants.insert(constant.clone());
                    match val.as_u64() {
                        Some(0) if is_nvme && ai == 3 => report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("`extern:nvme_gather_fixed` row_bytes constant `{constant}` must be >= 1"),
                        ),
                        Some(_) => {}
                        None => report.push(
                            "E01_WORKER_ARG",
                            &aloc,
                            format!("worker extern scalar constant `{constant}` must be a non-negative integer"),
                        ),
                    }
                } else {
                    report.push("E01_UNKNOWN_CONSTANT", &aloc, format!("unknown constant `{constant}`"));
                }
            }
            WorkerArg::Call(CallArg::Expr { expr }) => {
                used.mark_expr(expr, manifest);
                let mut evars = Vec::new();
                collect_expr_vars(expr, manifest, &mut evars);
                if !evars.is_empty() {
                    report.push(
                        "E01_WORKER_VAR",
                        &aloc,
                        format!("worker extern expr cannot reference dynamic vars {evars:?}"),
                    );
                }
                match expr.eval_interval(interval_env) {
                    Ok((lo, hi)) => {
                        if is_nvme && ai == 3 && lo == 0 {
                            report.push(
                                "E01_WORKER_ARG",
                                &aloc,
                                "`extern:nvme_gather_fixed` row_bytes expr lower bound must be >= 1",
                            );
                        }
                        if is_nvme && ai == 3 && hi == 0 {
                            report.push(
                                "E01_WORKER_ARG",
                                &aloc,
                                "`extern:nvme_gather_fixed` row_bytes expr upper bound must be >= 1",
                            );
                        }
                    }
                    Err(e) => report.push("E01_EXPR_EVAL", &aloc, format!("worker extern expr interval error: {e}")),
                }
            }
            WorkerArg::Call(CallArg::I64 { i64: v }) => {
                if *v < 0 || (is_nvme && ai == 3 && *v == 0) {
                    report.push("E01_WORKER_ARG", &aloc, format!("invalid worker extern integer literal {v}"));
                }
            }
            WorkerArg::Call(CallArg::I32 { i32: v }) => {
                if *v < 0 || (is_nvme && ai == 3 && *v == 0) {
                    report.push("E01_WORKER_ARG", &aloc, format!("invalid worker extern integer literal {v}"));
                }
            }
            WorkerArg::Call(CallArg::I8 { i8: v }) => {
                if *v < 0 || (is_nvme && ai == 3 && *v == 0) {
                    report.push("E01_WORKER_ARG", &aloc, format!("invalid worker extern integer literal {v}"));
                }
            }
            WorkerArg::Call(CallArg::U64 { u64: 0 })
            | WorkerArg::Call(CallArg::U32 { u32: 0 })
            | WorkerArg::Call(CallArg::U8 { u8: 0 })
                if is_nvme && ai == 3 =>
            {
                report.push("E01_WORKER_ARG", &aloc, "`extern:nvme_gather_fixed` row_bytes must be >= 1");
            }
            WorkerArg::Call(_) => {}
        }
    }

    // Same-device VRAM isolation for DMA workers; cross-device enforcement for `extern:peer_copy`.
    if is_dma && dma_vram_devices.len() > 1 {
        report.push(
            "E02_DEVICE_MISMATCH",
            loc,
            format!(
                "worker extern `{}` cannot span multiple VRAM devices {:?} (use `extern:peer_copy` for cross-device copies)",
                w.op, dma_vram_devices
            ),
        );
    }
    if is_peer_copy {
        if let (Some(Some(sd)), Some(Some(dd))) = (peer_src_dev, peer_dst_dev) {
            if sd == dd {
                report.push(
                    "E02_DEVICE_MISMATCH",
                    loc,
                    format!("`extern:peer_copy` requires distinct GPU devices for src and dst (both are device {sd})"),
                );
            }
        }
    }

    // Exact directed `reads` and `writes` reconciliation.
    if is_dma || is_nvme || is_peer_copy {
        for extra in expected_reads.difference(decl_reads) {
            report.push(
                "E02_WORKER_RW_ESCAPE",
                loc,
                format!("worker.args reads `{extra}`, which is missing from worker.reads"),
            );
        }
        for missing in decl_reads.difference(&expected_reads) {
            report.push(
                "E02_WORKER_RW_MISMATCH",
                loc,
                format!("worker.reads declares `{missing}`, which is not read by worker.args"),
            );
        }
        for extra in expected_writes.difference(decl_writes) {
            report.push(
                "E02_WORKER_RW_ESCAPE",
                loc,
                format!("worker.args writes `{extra}`, which is missing from worker.writes"),
            );
        }
        for missing in decl_writes.difference(&expected_writes) {
            report.push(
                "E02_WORKER_RW_MISMATCH",
                loc,
                format!("worker.writes declares `{missing}`, which is not written by worker.args"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_worker_manifest_op(
    manifest: &Manifest,
    w: &WorkerSpec,
    op: &OpSpec,
    buffer_max_bytes: &BTreeMap<String, u64>,
    state_max_bytes: &BTreeMap<String, u64>,
    decl_reads: &BTreeSet<String>,
    decl_writes: &BTreeSet<String>,
    interval_env: &IntervalEnv<'_>,
    loc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if w.device != WorkerDevice::Cpu {
        report.push(
            "E02_ARENA_ISOLATION",
            loc,
            format!("{} worker cannot reference manifest op `{}` (requires a matching `extern:*` op)", w.device, w.op),
        );
    }
    if w.device == WorkerDevice::Cpu {
        if op.implementation.launches.len() != 1 {
            report.push(
                "E01_WORKER_MULTI_LAUNCH",
                loc,
                format!(
                    "cpu worker op `{}` must have exactly 1 launch (found {})",
                    w.op,
                    op.implementation.launches.len()
                ),
            );
        }
        if !op.scratch.is_empty() {
            report.push(
                "E01_WORKER_SCRATCH",
                loc,
                format!(
                    "cpu worker op `{}` cannot declare op scratch ({:?})",
                    w.op,
                    op.scratch.keys().collect::<Vec<_>>()
                ),
            );
        }
    }
    for (li, launch) in op.implementation.launches.iter().enumerate() {
        let lloc = format!("{loc} (op `{}` launch[{li}])", w.op);
        if w.device == WorkerDevice::Cpu && launch.when().is_some() {
            report.push(
                "E01_WORKER_WHEN",
                &lloc,
                format!("cpu worker op `{}` launch cannot have a `when` guard", w.op),
            );
        }
        match launch {
            Launch::Module(m) => {
                if let Some(mspec) = manifest.modules.get(&m.module) {
                    if w.device == WorkerDevice::Cpu && mspec.target != ModuleTarget::CpuCabi {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            &lloc,
                            format!(
                                "cpu worker cannot run `{}` module `{}` (requires cpu_cabi)",
                                mspec.target, m.module
                            ),
                        );
                    }
                }
                if w.device == WorkerDevice::Cpu {
                    if let Some(largs) = &m.args {
                        for larg in largs {
                            if let LaunchArg::Pack { pack } = larg {
                                for field in &pack.fields {
                                    match &field.src {
                                        PackFieldSrc::Scratch(s) => report.push(
                                            "E01_WORKER_PACK_SRC",
                                            &lloc,
                                            format!("cpu worker pack cannot reference op scratch `{s}`"),
                                        ),
                                        PackFieldSrc::Var(v) => report.push(
                                            "E01_WORKER_PACK_SRC",
                                            &lloc,
                                            format!("cpu worker pack cannot reference dynamic var `{v}`"),
                                        ),
                                        PackFieldSrc::Expr(e) => {
                                            let mut evars = Vec::new();
                                            collect_expr_vars(e, manifest, &mut evars);
                                            if !evars.is_empty() {
                                                report.push(
                                                    "E01_WORKER_PACK_SRC",
                                                    &lloc,
                                                    format!(
                                                        "cpu worker pack expr cannot reference dynamic vars {evars:?}"
                                                    ),
                                                );
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Launch::Builtin(b) => {
                if w.device == WorkerDevice::Cpu {
                    report.push(
                        "E02_ARENA_ISOLATION",
                        &lloc,
                        format!("cpu worker cannot run builtin launch `{}` (requires cpu_cabi module)", b.entry),
                    );
                }
            }
        }
    }
    if w.args.len() != op.params.len() {
        report.push(
            "E01_WORKER_ARITY",
            loc,
            format!("worker.args has {} items, but op `{}` expects {} params", w.args.len(), w.op, op.params.len()),
        );
    }
    let mut arg_reads = BTreeSet::new();
    let mut arg_writes = BTreeSet::new();
    for (ai, (warg, param)) in w.args.iter().zip(&op.params).enumerate() {
        let aloc = format!("{loc}.args[{ai}]");
        match (warg, param) {
            (WorkerArg::WatchValue { watch_value }, ParamType::Scalar(st)) => {
                if !watch_value {
                    report.push("E01_WORKER_ARG", &aloc, "watch_value must be `true`");
                }
                if !matches!(st, ScalarType::U64 | ScalarType::I64 | ScalarType::U32 | ScalarType::I32) {
                    report.push(
                        "E01_ARG_TYPE",
                        &aloc,
                        format!("watch_value requires integer scalar param, found `{st}`"),
                    );
                }
            }
            (WorkerArg::WatchValue { .. }, other) => {
                report.push("E01_ARG_TYPE", &aloc, format!("watch_value cannot bind to param `{other}`"));
            }
            (WorkerArg::Call(CallArg::Buf { buf, offset }), ParamType::Buf { dir, dtype, arena }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    used.buffers.insert(buf.clone());
                    if bspec.dtype != *dtype {
                        report.push(
                            "E01_ARG_DTYPE",
                            &aloc,
                            format!("buffer `{buf}` has dtype `{}`, op expects `{dtype}`", bspec.dtype),
                        );
                    }
                    if let Some(req) = arena {
                        if !arena_matches_constraint(manifest, &bspec.arena, req) {
                            report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!("buffer `{buf}` is in arena `{}`, op param requires `@{req}`", bspec.arena),
                            );
                        }
                    }
                    if *offset > 0 {
                        if let Some(&max_b) = buffer_max_bytes.get(buf) {
                            if *offset >= max_b {
                                report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= buffer `{buf}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    if let Some(worst_tier) = buffer_worst_case_tier(manifest, bspec) {
                        if worker_forbids_tier(w.device, worst_tier) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "{} worker cannot pass `{buf}` in `{worst_tier}` arena `{}`",
                                    w.device, bspec.arena
                                ),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
                if matches!(dir, Dir::In | Dir::InOut) {
                    arg_reads.insert(buf.clone());
                }
                if matches!(dir, Dir::Out | Dir::InOut) {
                    arg_writes.insert(buf.clone());
                }
            }
            (WorkerArg::Call(CallArg::State { state, offset }), ParamType::State { dir, arena }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    used.states.insert(state.clone());
                    if *offset > 0 {
                        if let Some(&max_b) = state_max_bytes.get(state) {
                            if *offset >= max_b {
                                report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= state `{state}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    if let Some(req) = arena {
                        if !arena_matches_constraint(manifest, sspec.arena(), req) {
                            report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!("state `{state}` is in arena `{}`, op param requires `@{req}`", sspec.arena()),
                            );
                        }
                    }
                } else {
                    report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
                if matches!(dir, Dir::In | Dir::InOut) {
                    arg_reads.insert(state.clone());
                }
                if matches!(dir, Dir::Out | Dir::InOut) {
                    arg_writes.insert(state.clone());
                }
            }
            (WorkerArg::Call(carg), ParamType::Scalar(st)) => {
                match carg {
                    CallArg::Var { var } => {
                        report.push(
                            "E01_WORKER_VAR",
                            &aloc,
                            format!("cpu worker args cannot reference dynamic var `{var}`"),
                        );
                    }
                    CallArg::Expr { expr } => {
                        let mut evars = Vec::new();
                        collect_expr_vars(expr, manifest, &mut evars);
                        if !evars.is_empty() {
                            report.push(
                                "E01_WORKER_VAR",
                                &aloc,
                                format!("cpu worker expr arg cannot reference dynamic vars {evars:?}"),
                            );
                        }
                    }
                    _ => {}
                }
                check_scalar_arg_compat(*st, carg, manifest, interval_env, used, &aloc, report);
            }
            (WorkerArg::Call(carg), other) => {
                report.push(
                    "E01_ARG_TYPE",
                    &aloc,
                    format!("worker arg `{carg:?}` is incompatible with op param `{other}`"),
                );
            }
        }
    }
    for extra in arg_reads.difference(decl_reads) {
        report.push(
            "E02_WORKER_RW_ESCAPE",
            loc,
            format!("worker.args reads `{extra}`, which is missing from worker.reads"),
        );
    }
    for missing in decl_reads.difference(&arg_reads) {
        report.push(
            "E02_WORKER_RW_MISMATCH",
            loc,
            format!("worker.reads declares `{missing}`, which is not read by worker.args"),
        );
    }
    for extra in arg_writes.difference(decl_writes) {
        report.push(
            "E02_WORKER_RW_ESCAPE",
            loc,
            format!("worker.args writes `{extra}`, which is missing from worker.writes"),
        );
    }
    for missing in decl_writes.difference(&arg_writes) {
        report.push(
            "E02_WORKER_RW_MISMATCH",
            loc,
            format!("worker.writes declares `{missing}`, which is not written by worker.args"),
        );
    }
}
