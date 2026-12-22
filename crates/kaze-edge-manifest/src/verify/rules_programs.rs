use super::*;

// ---------------------------------------------------------------------------
// Rules 1f, 2c, 3b, 4, 5b, 6, 7: Programs & Calls
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_to_7_programs(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let total_tokens_var_max = ctx.total_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);
    let num_seqs_var_max = ctx.num_seqs_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);
    let mut seen_program_roles: BTreeMap<ProgramRole, &str> = BTreeMap::new();

    for (pname, prog) in &manifest.programs {
        let ploc = format!("programs.{pname}");
        let role_count =
            (prog.derive as u8) + (prog.init as u8) + (prog.step.is_some() as u8) + (prog.role.is_some() as u8);
        if role_count > 1 {
            ctx.report.push(
                "E01_PROGRAM_ROLE",
                &ploc,
                "program roles `derive`, `init`, `step`, and auxiliary `role` are mutually exclusive",
            );
        }
        if let Some(role) = prog.role {
            if let Some(prev) = seen_program_roles.insert(role, pname.as_str()) {
                ctx.report.push(
                    "E01_PROGRAM_ROLE",
                    &ploc,
                    format!("multiple programs declare role `{role}`: `{prev}` and `{pname}`"),
                );
            }
        }
        if let Some(step) = prog.step {
            if step.max_seqs == 0 {
                ctx.report.push("E01_STEP_SHAPE", &ploc, "step.max_seqs must be >= 1");
            }
            if let TokensPerSeq::Fixed(k) = step.tokens_per_seq {
                if k == 0 {
                    ctx.report.push("E01_STEP_SHAPE", &ploc, "step.tokens_per_seq must be >= 1 or \"var\"");
                } else if let Some(ttmax) = total_tokens_var_max {
                    if step.max_seqs.saturating_mul(k) > ttmax {
                        ctx.report.push(
                            "E01_STEP_SHAPE",
                            &ploc,
                            format!(
                                "step.max_seqs * tokens_per_seq ({} * {k}) exceeds total_tokens var max ({ttmax})",
                                step.max_seqs
                            ),
                        );
                    }
                }
            }
            if let Some(smax) = num_seqs_var_max {
                if step.max_seqs > smax {
                    ctx.report.push(
                        "E01_STEP_SHAPE",
                        &ploc,
                        format!("step.max_seqs ({}) exceeds num_seqs var max ({smax})", step.max_seqs),
                    );
                }
            }
        }
        if prog.calls.is_empty() {
            ctx.report.push("E01_PROGRAM_EMPTY", &ploc, "program must have at least one call");
            continue;
        }

        let mut active_worker_set: BTreeSet<String> = BTreeSet::new();
        for wname in &prog.active_workers {
            if !active_worker_set.insert(wname.clone()) {
                ctx.report.push("E01_DUPLICATE_ACTIVE_WORKER", &ploc, format!("duplicate active_worker `{wname}`"));
            }
            if manifest.workers.contains_key(wname) {
                ctx.used.workers.insert(wname.clone());
            } else {
                ctx.report.push(
                    "E01_UNKNOWN_WORKER",
                    &ploc,
                    format!("active_workers references unknown worker `{wname}`"),
                );
            }
        }

        // Validate `transient_vmm_states` (must exist, reside in `vram_vmm`, and allow shrinking to 0).
        if !prog.transient_vmm_states.is_empty() {
            let interval_env = IntervalEnv {
                constants: &manifest.constants,
                vars_min: &ctx.vars_min,
                vars_max: &ctx.vars_max,
                calib_min: &ctx.calib_min,
                calib_max: &ctx.calib_max,
            };
            let mut seen_transient: BTreeSet<&str> = BTreeSet::new();
            for st_name in &prog.transient_vmm_states {
                let tloc = format!("{ploc}.transient_vmm_states");
                if !seen_transient.insert(st_name.as_str()) {
                    ctx.report.push(
                        "E01_TRANSIENT_VMM_STATE",
                        &tloc,
                        format!("duplicate transient_vmm_states entry `{st_name}`"),
                    );
                    continue;
                }
                let Some(st_spec) = manifest.states.get(st_name) else {
                    ctx.report.push(
                        "E01_UNKNOWN_STATE",
                        &tloc,
                        format!("transient_vmm_states references unknown state `{st_name}`"),
                    );
                    continue;
                };
                ctx.used.states.insert(st_name.clone());
                let is_vmm = matches!(manifest.arenas.get(st_spec.arena()), Some(Arena::VramVmm { .. }));
                if !is_vmm {
                    ctx.report.push(
                        "E01_TRANSIENT_VMM_STATE",
                        &tloc,
                        format!(
                            "transient VMM state `{st_name}` must reside in a `vram_vmm` arena (found arena `{}`)",
                            st_spec.arena()
                        ),
                    );
                    continue;
                }
                let has_state_cap = manifest.buffers.values().any(|b| {
                    b.fill == Some(Fill::StateCapacity)
                        && b.domain.as_ref().and_then(|d| d.capacity_of.as_deref()) == Some(st_name.as_str())
                });
                let can_shrink_to_zero = match st_spec {
                    StateSpec::BytePool { min_bytes, max_bytes, .. } => {
                        if max_bytes.is_none() {
                            ctx.report.push(
                                "E01_TRANSIENT_VMM_STATE",
                                &tloc,
                                format!(
                                    "transient VMM byte_pool state `{st_name}` must declare `max_bytes` so its borrow footprint is bounded"
                                ),
                            );
                        }
                        *min_bytes == 0
                    }
                    StateSpec::PagedTokens { min_pages, initial_pages, .. } => match min_pages {
                        Some(mp) => mp.eval_interval(&interval_env) == Ok((0, 0)),
                        None => initial_pages.is_none() || has_state_cap,
                    },
                    StateSpec::PerSeq { .. } => has_state_cap,
                };
                if !can_shrink_to_zero {
                    ctx.report.push(
                        "E01_TRANSIENT_VMM_STATE",
                        &tloc,
                        format!(
                            "transient VMM state `{st_name}` must allow shrinking to 0 bytes (set `min_bytes: 0`, `min_pages: 0`, omit `initial_pages`, or attach a `state_capacity` fill)"
                        ),
                    );
                }
            }
        }

        let mut call_waits: Vec<Vec<CallWait>> = vec![Vec::new(); prog.calls.len()];
        for (ci, call) in prog.calls.iter().enumerate() {
            verify_program_call(ctx, pname, prog, ci, call, &active_worker_set, &mut call_waits[ci]);
        }

        verify_program_liveness_and_races(manifest, pname, prog, &active_worker_set, &call_waits, &mut ctx.report);
    }
}

#[derive(Debug, Clone)]
pub(super) struct CallWait {
    pub(super) sig_buf: String,
    pub(super) offset: u64,
    pub(super) when: Option<When>,
}

struct CallLaunchKinds {
    has_gpu_launch: bool,
    has_cpu_launch: bool,
    has_dma_extern: bool,
    has_peer_copy: bool,
}

fn verify_program_call<'a>(
    ctx: &mut VerifyCtx<'a>,
    pname: &str,
    prog: &ProgramSpec,
    ci: usize,
    call: &'a Call,
    active_worker_set: &BTreeSet<String>,
    call_waits_out: &mut Vec<CallWait>,
) {
    let manifest = ctx.manifest;
    let ploc = format!("programs.{pname}");
    let cloc = match &call.label {
        Some(lbl) => format!("{ploc}.calls[{ci}]({lbl})"),
        None => format!("{ploc}.calls[{ci}]"),
    };

    let update_on_set = verify_call_metadata(ctx, pname, prog, ci, call, active_worker_set, &cloc);

    let Some(op) = manifest.ops.get(&call.op) else {
        ctx.report.push("E01_UNKNOWN_OP", &cloc, format!("unknown op `{}`", call.op));
        return;
    };
    ctx.used.ops.insert(call.op.clone());

    if call.args.len() != op.params.len() {
        ctx.report.push(
            "E01_CALL_ARITY",
            &cloc,
            format!("call passes {} args, but op `{}` expects {} params", call.args.len(), call.op, op.params.len()),
        );
    }

    let kinds = classify_and_verify_call_op_launches(manifest, pname, prog, call, op, &cloc, &mut ctx.report);
    verify_call_args(ctx, pname, prog, call, op, &kinds, &cloc);
    verify_call_memop_launches(ctx, prog, call, op, &cloc, call_waits_out);

    // Rule 7b: CUDA Graph var discipline on grid, shared_mem, when, builtins, and args
    if prog.graph {
        verify_rule7_graph_var_discipline(manifest, op, call, &update_on_set, &cloc, &mut ctx.report);
    }
}

fn verify_call_metadata<'a>(
    ctx: &mut VerifyCtx<'_>,
    pname: &str,
    prog: &ProgramSpec,
    ci: usize,
    call: &'a Call,
    active_worker_set: &BTreeSet<String>,
    cloc: &str,
) -> BTreeSet<&'a str> {
    let manifest = ctx.manifest;

    if call.preserve_on_reset && !prog.init {
        ctx.report.push(
            "E01_PRESERVE_ON_RESET",
            cloc,
            format!("`preserve_on_reset: true` on a call is only valid inside an `init: true` program (`{pname}` is not `init: true`)"),
        );
    }

    // Rule 1: `after` indices strictly < ci, no duplicates
    let mut seen_after = BTreeSet::new();
    for &dep in &call.after {
        if dep >= ci {
            ctx.report.push(
                "E01_AFTER_ORDER",
                cloc,
                format!("`after` index {dep} must be strictly less than call index {ci}"),
            );
        }
        if !seen_after.insert(dep) {
            ctx.report.push("E01_AFTER_DUP", cloc, format!("duplicate `after` index {dep}"));
        }
    }

    // Validate triggers_worker
    if let Some(wname) = &call.triggers_worker {
        if manifest.workers.contains_key(wname) {
            ctx.used.workers.insert(wname.clone());
            if !active_worker_set.contains(wname) {
                ctx.report.push(
                    "E04_TRIGGER_INACTIVE_WORKER",
                    cloc,
                    format!("triggers_worker `{wname}` is not listed in program.active_workers"),
                );
            }
        } else {
            ctx.report.push("E01_UNKNOWN_WORKER", cloc, format!("triggers_worker references unknown worker `{wname}`"));
        }
    }

    // Validate bypass_signals
    for sig in &call.bypass_signals {
        if manifest.buffers.contains_key(sig) {
            ctx.used.buffers.insert(sig.clone());
        } else {
            ctx.report.push("E01_UNKNOWN_BUFFER", cloc, format!("bypass_signals references unknown buffer `{sig}`"));
        }
    }

    // Validate update_on
    let mut update_on_set: BTreeSet<&'a str> = BTreeSet::new();
    for vname in &call.update_on {
        if let Some(vspec) = manifest.vars.get(vname) {
            ctx.used.vars.insert(vname.clone());
            update_on_set.insert(vname.as_str());
            if vspec.graph_mode != GraphMode::UpdateNode {
                ctx.report.push(
                    "E07_UPDATE_ON_MODE",
                    cloc,
                    format!("update_on var `{vname}` has graph_mode `{:?}`, expected `update_node`", vspec.graph_mode),
                );
            }
        } else {
            ctx.report.push("E01_UNKNOWN_VAR", cloc, format!("update_on references unknown var `{vname}`"));
        }
    }

    update_on_set
}

fn classify_and_verify_call_op_launches(
    manifest: &Manifest,
    pname: &str,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    cloc: &str,
    report: &mut VerifyReport,
) -> CallLaunchKinds {
    let mut has_gpu_launch = false;
    let mut has_cpu_launch = false;
    let mut has_dma_extern = false;
    let mut has_peer_copy = false;
    let mut has_host_blocking_extern = false;

    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                if let Some(mspec) = manifest.modules.get(&m.module) {
                    match mspec.target {
                        ModuleTarget::Cubin => has_gpu_launch = true,
                        ModuleTarget::CpuCabi => has_cpu_launch = true,
                    }
                }
            }
            Launch::Builtin(b) => {
                if b.entry.starts_with("extern:cublaslt_") {
                    has_gpu_launch = true;
                } else if b.entry == "extern:dma_gather_2d" {
                    has_dma_extern = true;
                } else if b.entry == "extern:peer_copy" {
                    has_peer_copy = true;
                } else if b.entry == "extern:dma_gather_batch" || b.entry == "extern:nvme_gather_fixed" {
                    report.push(
                        "E02_ARENA_ISOLATION",
                        cloc,
                        format!(
                            "worker-only extern `{}` in op `{}` cannot be called directly from program `{pname}` (dispatch via a resident worker)",
                            b.entry, call.op
                        ),
                    );
                    if b.entry.starts_with("extern:nvme_") {
                        has_host_blocking_extern = true;
                    } else {
                        has_dma_extern = true;
                    }
                } else if b.entry.starts_with("extern:nvme_")
                    || b.entry.starts_with("extern:host_")
                    || b.entry.starts_with("extern:sync")
                {
                    has_host_blocking_extern = true;
                }
            }
        }
    }

    if prog.graph && (has_cpu_launch || has_host_blocking_extern) {
        report.push(
            "E07_GRAPH_HOST_BLOCKING",
            cloc,
            format!(
                "program `{pname}` has `graph: true`, which forbids host-blocking op `{}` (move CPU/NVMe work to an out-of-graph worker)",
                call.op
            ),
        );
    }

    CallLaunchKinds { has_gpu_launch, has_cpu_launch, has_dma_extern, has_peer_copy }
}

fn verify_call_args(
    ctx: &mut VerifyCtx<'_>,
    pname: &str,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    kinds: &CallLaunchKinds,
    cloc: &str,
) {
    let manifest = ctx.manifest;
    let interval_env = IntervalEnv {
        constants: &manifest.constants,
        vars_min: &ctx.vars_min,
        vars_max: &ctx.vars_max,
        calib_min: &ctx.calib_min,
        calib_max: &ctx.calib_max,
    };

    // Call args against op params + Rule 2 call-site arena isolation
    for (ai, (arg, param)) in call.args.iter().zip(&op.params).enumerate() {
        let aloc = format!("{cloc}.args[{ai}]");
        match (arg, param) {
            (CallArg::Buf { buf, offset }, ParamType::Buf { dir, dtype, arena }) => {
                if let Some(bspec) = manifest.buffers.get(buf) {
                    ctx.used.buffers.insert(buf.clone());
                    if bspec.dtype != *dtype {
                        ctx.report.push(
                            "E01_ARG_DTYPE",
                            &aloc,
                            format!("buffer `{buf}` has dtype `{}`, op `{}` expects `{dtype}`", bspec.dtype, call.op),
                        );
                    }
                    if let Some(req) = arena {
                        if !arena_matches_constraint(manifest, &bspec.arena, req) {
                            ctx.report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!(
                                    "buffer `{buf}` is in arena `{}`, op `{}` requires `@{req}`",
                                    bspec.arena, call.op
                                ),
                            );
                        }
                    }
                    if *offset > 0 {
                        if let Some(&max_b) = ctx.buffer_max_bytes.get(buf) {
                            if *offset >= max_b {
                                ctx.report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= buffer `{buf}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    let is_write = matches!(dir, Dir::Out | Dir::InOut);
                    if is_write {
                        let allowed_write = match bspec.kind {
                            BufferKind::Workspace | BufferKind::Carry | BufferKind::Output => true,
                            BufferKind::Weight => prog.derive,
                            BufferKind::Input | BufferKind::Source => false,
                        };
                        if !allowed_write {
                            ctx.report.push(
                                "E01_IMMUTABLE_WRITE",
                                &aloc,
                                format!("cannot write `{}` buffer `{buf}` in program `{pname}`", bspec.kind),
                            );
                        }
                        if prog.derive && bspec.overflow_arena.is_some() {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!(
                                    "derive program `{pname}` cannot write buffer `{buf}` with `overflow_arena` `{}` (derived buffers must reside in RAM/VRAM, not NVMe overflow)",
                                    bspec.overflow_arena.as_deref().unwrap_or("")
                                ),
                            );
                        }
                    }
                    if bspec.kind == BufferKind::Source && !prog.derive {
                        ctx.report.push(
                            "E01_SOURCE_OUTSIDE_DERIVE",
                            &aloc,
                            format!("`source` buffer `{buf}` may only be read in a `derive: true` program"),
                        );
                    }
                    if let Some(worst_tier) = buffer_worst_case_tier(manifest, bspec) {
                        let extra = if bspec.overflow_arena.is_some() { " (via overflow_arena)" } else { "" };
                        if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                            && worst_tier == ArenaTier::NvmeDirect
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("GPU/DMA op `{}` cannot access nvme_direct buffer `{buf}`{extra}", call.op),
                            );
                        }
                        if kinds.has_cpu_launch
                            && matches!(worst_tier, ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("cpu_cabi op `{}` cannot access `{worst_tier}` buffer `{buf}`{extra}", call.op),
                            );
                        }
                    }
                    if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                        && arena_is_unpinned_host(manifest, &bspec.arena)
                    {
                        ctx.report.push(
                            "E02_ARENA_ISOLATION",
                            &aloc,
                            format!(
                                "GPU/DMA op `{}` cannot access unpinned `pin_strategy: \"none\"` buffer `{buf}` in arena `{}`",
                                call.op, bspec.arena
                            ),
                        );
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_BUFFER", &aloc, format!("unknown buffer `{buf}`"));
                }
            }
            (CallArg::State { state, offset }, ParamType::State { arena, .. }) => {
                if let Some(sspec) = manifest.states.get(state) {
                    ctx.used.states.insert(state.clone());
                    if *offset > 0 {
                        if let Some(&max_b) = ctx.state_max_bytes.get(state) {
                            if *offset >= max_b {
                                ctx.report.push(
                                    "E01_OFFSET_OOB",
                                    &aloc,
                                    format!("offset {offset} >= state `{state}` max bytes {max_b}"),
                                );
                            }
                        }
                    }
                    let mut effective_arena = sspec.arena();
                    if let Some(req) = arena {
                        if arena_matches_constraint(manifest, sspec.arena(), req) {
                            effective_arena = sspec.arena();
                        } else if let Some(ba) =
                            sspec.backing_arena().filter(|ba| arena_matches_constraint(manifest, ba, req))
                        {
                            effective_arena = ba;
                        } else {
                            ctx.report.push(
                                "E02_ARENA_MISMATCH",
                                &aloc,
                                format!(
                                    "state `{state}` is in arena `{}`, op `{}` requires `@{req}`",
                                    sspec.arena(),
                                    call.op
                                ),
                            );
                        }
                    }
                    if let Some(aspec) = manifest.arenas.get(effective_arena) {
                        let tier = aspec.tier();
                        if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                            && tier == ArenaTier::NvmeDirect
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("GPU/DMA op `{}` cannot access nvme_direct state `{state}`", call.op),
                            );
                        }
                        if kinds.has_cpu_launch
                            && matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                        {
                            ctx.report.push(
                                "E02_ARENA_ISOLATION",
                                &aloc,
                                format!("cpu_cabi op `{}` cannot access `{tier}` state `{state}`", call.op),
                            );
                        }
                    }
                    if (kinds.has_gpu_launch || kinds.has_dma_extern || kinds.has_peer_copy)
                        && arena_is_unpinned_host(manifest, effective_arena)
                    {
                        ctx.report.push(
                            "E02_ARENA_ISOLATION",
                            &aloc,
                            format!(
                                "GPU/DMA op `{}` cannot access unpinned `pin_strategy: \"none\"` state `{state}` in arena `{effective_arena}`",
                                call.op
                            ),
                        );
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_STATE", &aloc, format!("unknown state `{state}`"));
                }
            }
            (carg, ParamType::Scalar(st)) => {
                check_scalar_arg_compat(*st, carg, manifest, &interval_env, &mut ctx.used, &aloc, &mut ctx.report);
            }
            (carg, other) => {
                ctx.report.push(
                    "E01_ARG_TYPE",
                    &aloc,
                    format!("call arg `{carg:?}` is incompatible with op param `{other}`"),
                );
            }
        }
    }

    // `extern:dma_gather_2d` inside `graph: true` programs cannot perform H2H memcpy nodes.
    if prog.graph && kinds.has_dma_extern {
        for launch in &op.implementation.launches {
            let Launch::Builtin(b) = launch else { continue };
            if b.entry != "extern:dma_gather_2d" {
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
            if largs.len() >= 2 {
                let src_tier = resolve_call_launch_arg_tier(manifest, op, call, &largs[0]);
                let dst_tier = resolve_call_launch_arg_tier(manifest, op, call, &largs[1]);
                if matches!(src_tier, Some(ArenaTier::HostPinned | ArenaTier::HostMapped))
                    && matches!(dst_tier, Some(ArenaTier::HostPinned | ArenaTier::HostMapped))
                {
                    ctx.report.push(
                        "E07_GRAPH_H2H_DMA",
                        cloc,
                        format!(
                            "`extern:dma_gather_2d` in `graph: true` program `{pname}` cannot perform host-to-host copy (`{}` -> `{}`)",
                            src_tier.expect("matched"),
                            dst_tier.expect("matched"),
                        ),
                    );
                }
            }
        }
    }
    // Rule 2: Same-device VRAM isolation for GPU / cuBLASLt / DMA launches, and explicit
    // cross-device `vram_* -> vram_*` enforcement for `extern:peer_copy`.
    verify_call_device_isolation(manifest, op, call, cloc, &mut ctx.report);
}

fn resolve_call_arg_vram_device(manifest: &Manifest, op: &OpSpec, call: &Call, param_idx: usize) -> Option<u32> {
    match call.args.get(param_idx)? {
        CallArg::Buf { buf, .. } => {
            let bspec = manifest.buffers.get(buf)?;
            if bspec.overflow_arena.is_some() {
                return None;
            }
            manifest.arenas.get(&bspec.arena).and_then(Arena::device)
        }
        CallArg::State { state, .. } => {
            let sspec = manifest.states.get(state)?;
            let effective = match op.params.get(param_idx) {
                Some(ParamType::State { arena: Some(req), .. })
                    if !arena_matches_constraint(manifest, sspec.arena(), req) =>
                {
                    sspec
                        .backing_arena()
                        .filter(|ba| arena_matches_constraint(manifest, ba, req))
                        .unwrap_or_else(|| sspec.arena())
                }
                _ => sspec.arena(),
            };
            manifest.arenas.get(effective).and_then(Arena::device)
        }
        _ => None,
    }
}

pub(super) fn collect_launch_arg_vram_devices(
    manifest: &Manifest,
    op: &OpSpec,
    call: &Call,
    larg: &LaunchArg,
    out: &mut BTreeSet<u32>,
) {
    match larg {
        LaunchArg::Param { param } => {
            if let Some(dev) = resolve_call_arg_vram_device(manifest, op, call, *param) {
                out.insert(dev);
            }
        }
        LaunchArg::Scratch { scratch } => {
            if let Some(sspec) = op.scratch.get(scratch) {
                if let Some(dev) = sspec.arena.as_deref().and_then(|a| manifest.arenas.get(a)).and_then(Arena::device) {
                    out.insert(dev);
                }
            }
        }
        LaunchArg::Pack { pack } => {
            for field in &pack.fields {
                match &field.src {
                    PackFieldSrc::Param(pidx) => {
                        if let Some(dev) = resolve_call_arg_vram_device(manifest, op, call, *pidx) {
                            out.insert(dev);
                        }
                    }
                    PackFieldSrc::Scratch(sname) => {
                        if let Some(sspec) = op.scratch.get(sname) {
                            if let Some(dev) =
                                sspec.arena.as_deref().and_then(|a| manifest.arenas.get(a)).and_then(Arena::device)
                            {
                                out.insert(dev);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

pub(super) fn resolve_peer_copy_arg_device(
    manifest: &Manifest,
    op: &OpSpec,
    call: &Call,
    larg: &LaunchArg,
) -> Option<Option<u32>> {
    match larg {
        LaunchArg::Param { param } => match call.args.get(*param) {
            Some(CallArg::Buf { buf, .. }) => {
                let bspec = manifest.buffers.get(buf)?;
                if bspec.overflow_arena.is_some() {
                    return Some(None);
                }
                Some(manifest.arenas.get(&bspec.arena).and_then(Arena::device))
            }
            Some(CallArg::State { state, .. }) => {
                let _ = manifest.states.get(state)?;
                Some(resolve_call_arg_vram_device(manifest, op, call, *param))
            }
            _ => None,
        },
        LaunchArg::Scratch { scratch } => {
            let sspec = op.scratch.get(scratch)?;
            match sspec.arena.as_deref() {
                Some(a) => Some(manifest.arenas.get(a).and_then(Arena::device)),
                None => Some(Some(0)),
            }
        }
        _ => None,
    }
}

fn verify_call_device_isolation(manifest: &Manifest, op: &OpSpec, call: &Call, cloc: &str, report: &mut VerifyReport) {
    let default_args: Vec<LaunchArg> = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                let is_gpu = manifest.modules.get(&m.module).is_some_and(|ms| ms.target == ModuleTarget::Cubin);
                if !is_gpu {
                    continue;
                }
                let largs = m.args.as_deref().unwrap_or(&default_args);
                let mut devices = BTreeSet::new();
                for la in largs {
                    collect_launch_arg_vram_devices(manifest, op, call, la, &mut devices);
                }
                if devices.len() > 1 {
                    report.push(
                        "E02_DEVICE_MISMATCH",
                        cloc,
                        format!(
                            "GPU op `{}` accesses VRAM arenas/states across multiple devices {:?} in one launch (use `extern:peer_copy` between devices)",
                            call.op, devices
                        ),
                    );
                }
            }
            Launch::Builtin(b) => {
                let largs = b.args.as_deref().unwrap_or(&default_args);
                if b.entry == "extern:peer_copy" {
                    if largs.len() >= 2 {
                        let src_dev = resolve_peer_copy_arg_device(manifest, op, call, &largs[0]);
                        let dst_dev = resolve_peer_copy_arg_device(manifest, op, call, &largs[1]);
                        if matches!(src_dev, Some(None)) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                cloc,
                                format!(
                                    "`extern:peer_copy` in op `{}` requires `src` (arg 0) to reside in a `vram_static` or `vram_vmm` arena",
                                    call.op
                                ),
                            );
                        }
                        if matches!(dst_dev, Some(None)) {
                            report.push(
                                "E02_ARENA_ISOLATION",
                                cloc,
                                format!(
                                    "`extern:peer_copy` in op `{}` requires `dst` (arg 1) to reside in a `vram_static` or `vram_vmm` arena",
                                    call.op
                                ),
                            );
                        }
                        if let (Some(Some(sd)), Some(Some(dd))) = (src_dev, dst_dev) {
                            if sd == dd {
                                report.push(
                                    "E02_DEVICE_MISMATCH",
                                    cloc,
                                    format!(
                                        "`extern:peer_copy` in op `{}` requires distinct GPU devices for src and dst (both are device {sd})",
                                        call.op
                                    ),
                                );
                            }
                        }
                    }
                } else if b.entry.starts_with("extern:cublaslt_") || b.entry == "extern:dma_gather_2d" {
                    let mut devices = BTreeSet::new();
                    for la in largs {
                        collect_launch_arg_vram_devices(manifest, op, call, la, &mut devices);
                    }
                    if devices.len() > 1 {
                        report.push(
                            "E02_DEVICE_MISMATCH",
                            cloc,
                            format!(
                                "`{}` in op `{}` cannot access VRAM arenas/states across multiple devices {:?} (use `extern:peer_copy`)",
                                b.entry, call.op, devices
                            ),
                        );
                    }
                }
            }
        }
    }
}

fn resolve_call_launch_arg_tier(manifest: &Manifest, op: &OpSpec, call: &Call, larg: &LaunchArg) -> Option<ArenaTier> {
    match larg {
        LaunchArg::Param { param } => match call.args.get(*param) {
            Some(CallArg::Buf { buf, .. }) => {
                manifest.buffers.get(buf).and_then(|b| buffer_worst_case_tier(manifest, b))
            }
            Some(CallArg::State { state, .. }) => {
                let sspec = manifest.states.get(state)?;
                let effective = match op.params.get(*param) {
                    Some(ParamType::State { arena: Some(req), .. })
                        if !arena_matches_constraint(manifest, sspec.arena(), req) =>
                    {
                        sspec
                            .backing_arena()
                            .filter(|ba| arena_matches_constraint(manifest, ba, req))
                            .unwrap_or_else(|| sspec.arena())
                    }
                    _ => sspec.arena(),
                };
                manifest.arenas.get(effective).map(|a| a.tier())
            }
            _ => None,
        },
        LaunchArg::Scratch { scratch } => {
            let sspec = op.scratch.get(scratch)?;
            match sspec.arena.as_deref() {
                Some(a) => manifest.arenas.get(a).map(|ar| ar.tier()),
                None => Some(ArenaTier::VramStatic),
            }
        }
        _ => None,
    }
}

fn verify_call_memop_launches(
    ctx: &mut VerifyCtx<'_>,
    prog: &ProgramSpec,
    call: &Call,
    op: &OpSpec,
    cloc: &str,
    call_waits_out: &mut Vec<CallWait>,
) {
    let manifest = ctx.manifest;
    for launch in &op.implementation.launches {
        let Launch::Builtin(b) = launch else { continue };
        let Some(minfo) = parse_memop(&b.entry) else { continue };
        let default_args: Vec<LaunchArg>;
        let largs: &[LaunchArg] = match &b.args {
            Some(a) => a.as_slice(),
            None => {
                default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
                &default_args
            }
        };
        let Some(LaunchArg::Param { param: pidx }) = largs.first() else {
            // Non-Param target already reported as E02_MEMOP_TARGET / E02_MEMOP_ARITY in verify_builtin_launch.
            continue;
        };
        let Some(CallArg::Buf { buf, offset }) = call.args.get(*pidx) else { continue };
        let Some(bspec) = manifest.buffers.get(buf) else { continue };

        if bspec.dtype != minfo.dtype {
            ctx.report.push(
                "E02_MEMOP_WIDTH",
                cloc,
                format!("`{}` requires buffer<{}>, but `{buf}` is `{}`", b.entry, minfo.dtype, bspec.dtype),
            );
        }
        match manifest.arenas.get(&bspec.arena) {
            Some(Arena::HostMapped { coherent: true, .. }) => {
                ctx.signal_buf_accesses
                    .entry(buf.clone())
                    .or_default()
                    .push((*offset, format!("{cloc} ({})", b.entry)));
                if prog.graph {
                    ctx.replay_reset_required.entry(buf.clone()).or_insert_with(|| format!("{cloc} ({})", b.entry));
                }
            }
            Some(Arena::HostMapped { coherent: false, .. }) => {
                ctx.report.push(
                    "E02_MEMOP_ARENA",
                    cloc,
                    format!("`{}` requires coherent host_mapped arena on `{buf}`", b.entry),
                );
            }
            Some(Arena::VramStatic { .. } | Arena::VramVmm { .. }) => {
                if prog.graph {
                    ctx.report.push(
                        "E05_REPLAY_UNSAFE",
                        cloc,
                        format!(
                            "`{}` in `graph: true` program cannot target VRAM buffer `{buf}` (memop targets under `graph: true` must be coherent `host_mapped` with `reset_before_exec: 0`)",
                            b.entry
                        ),
                    );
                }
            }
            Some(other) => {
                ctx.report.push(
                    "E02_MEMOP_ARENA",
                    cloc,
                    format!(
                        "`{}` cannot target `{}` buffer `{buf}` (must be host_mapped or coherent VRAM)",
                        b.entry,
                        other.tier()
                    ),
                );
            }
            None => {}
        }
        if minfo.is_wait {
            call_waits_out.push(CallWait { sig_buf: buf.clone(), offset: *offset, when: b.when.clone() });
        }
    }
}

fn collect_call_arg_vars<'a>(carg: &'a CallArg, manifest: &Manifest, out: &mut Vec<&'a str>) {
    match carg {
        CallArg::Var { var } => out.push(var.as_str()),
        CallArg::Expr { expr } => collect_expr_vars(expr, manifest, out),
        _ => {}
    }
}

fn collect_launch_arg_vars<'a>(la: &'a LaunchArg, call: &'a Call, manifest: &Manifest, out: &mut Vec<&'a str>) {
    match la {
        LaunchArg::Param { param } => {
            if let Some(carg) = call.args.get(*param) {
                collect_call_arg_vars(carg, manifest, out);
            }
        }
        LaunchArg::Var { var } => out.push(var.as_str()),
        LaunchArg::Expr { expr } => collect_expr_vars(expr, manifest, out),
        LaunchArg::Pack { pack } => {
            for f in &pack.fields {
                match &f.src {
                    PackFieldSrc::Param(pidx) => {
                        if let Some(carg) = call.args.get(*pidx) {
                            collect_call_arg_vars(carg, manifest, out);
                        }
                    }
                    PackFieldSrc::Var(v) => out.push(v.as_str()),
                    PackFieldSrc::Expr(e) => collect_expr_vars(e, manifest, out),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn verify_rule7_graph_var_discipline(
    manifest: &Manifest,
    op: &OpSpec,
    call: &Call,
    update_on_set: &BTreeSet<&str>,
    cloc: &str,
    report: &mut VerifyReport,
) {
    let has_cubin_module = op.implementation.launches.iter().any(|l| {
        matches!(l, Launch::Module(m) if manifest.modules.get(&m.module).is_some_and(|ms| ms.target == ModuleTarget::Cubin))
    });
    if !call.update_on.is_empty() && !has_cubin_module {
        report.push(
            "E07_GRAPH_UPDATE_ON_BUILTIN",
            cloc,
            format!(
                "call `update_on` ({:?}) requires an op with a `.cubin` module launch (op `{}` has none)",
                call.update_on, call.op
            ),
        );
    }

    let mut when_vars: Vec<&str> = Vec::new();
    let mut builtin_vars: Vec<(&str, &str)> = Vec::new();
    let mut grid_vars: Vec<&str> = Vec::new();
    let mut module_arg_vars: Vec<&str> = Vec::new();
    let mut all_call_arg_vars: Vec<&str> = Vec::new();

    for carg in &call.args {
        collect_call_arg_vars(carg, manifest, &mut all_call_arg_vars);
    }

    for launch in &op.implementation.launches {
        match launch {
            Launch::Module(m) => {
                if let Some(w) = &m.when {
                    when_vars.push(w.var.as_str());
                }
                if let Some(grid) = &m.grid {
                    for gexpr in grid {
                        collect_expr_vars(gexpr, manifest, &mut grid_vars);
                    }
                }
                if let Some(smem) = &m.shared_mem {
                    collect_expr_vars(smem, manifest, &mut module_arg_vars);
                }
                if let Some(largs) = &m.args {
                    for la in largs {
                        collect_launch_arg_vars(la, call, manifest, &mut module_arg_vars);
                    }
                } else {
                    module_arg_vars.extend(all_call_arg_vars.iter().copied());
                }
            }
            Launch::Builtin(b) => {
                if let Some(w) = &b.when {
                    when_vars.push(w.var.as_str());
                }
                let mut bvars = Vec::new();
                if let Some(largs) = &b.args {
                    for la in largs {
                        collect_launch_arg_vars(la, call, manifest, &mut bvars);
                    }
                } else {
                    bvars.extend(all_call_arg_vars.iter().copied());
                }
                for v in bvars {
                    builtin_vars.push((v, b.entry.as_str()));
                }
            }
        }
    }

    // `when.var` under `graph: true` MUST be `GraphMode::Bucket` (never `UpdateNode` or `Dynamic`).
    let mut reported_when = BTreeSet::new();
    for v in when_vars {
        if !reported_when.insert(v) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            if vspec.graph_mode != GraphMode::Bucket {
                report.push(
                    "E07_GRAPH_WHEN_NOT_BUCKET",
                    cloc,
                    format!(
                        "launch `when` guard var `{v}` has graph_mode `{:?}`, which is forbidden under `graph: true` (must be `bucket`)",
                        vspec.graph_mode
                    ),
                );
            }
        }
    }

    // `Launch::Builtin` cannot use `UpdateNode` (must be `Bucket`); `Dynamic` is also forbidden.
    let mut reported_builtin = BTreeSet::new();
    for (v, entry) in builtin_vars {
        if !reported_builtin.insert((v, entry)) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            match vspec.graph_mode {
                GraphMode::Bucket => {}
                GraphMode::UpdateNode => {
                    report.push(
                        "E07_GRAPH_UPDATE_ON_BUILTIN",
                        cloc,
                        format!(
                            "update_node var `{v}` is forbidden in builtin launch `{entry}` under `graph: true` (use `graph_mode: \"bucket\"`)"
                        ),
                    );
                }
                GraphMode::Dynamic => {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_ARGS",
                        cloc,
                        format!(
                            "dynamic var `{v}` is forbidden in builtin launch `{entry}` under `graph: true` (use `graph_mode: \"bucket\"`)"
                        ),
                    );
                }
            }
        }
    }

    let mut reported_grid = BTreeSet::new();
    for v in grid_vars {
        if !reported_grid.insert(v) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            match vspec.graph_mode {
                GraphMode::Bucket => {}
                GraphMode::UpdateNode => {
                    if !update_on_set.contains(v) {
                        report.push(
                            "E07_GRAPH_MISSING_UPDATE_ON",
                            cloc,
                            format!("update_node var `{v}` used in grid requires `update_on: [\"{v}\"]`"),
                        );
                    }
                }
                GraphMode::Dynamic => {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_GRID",
                        cloc,
                        format!("dynamic var `{v}` is forbidden in `grid` under `graph: true`"),
                    );
                }
            }
        }
    }

    let mut reported_arg = BTreeSet::new();
    for v in module_arg_vars {
        if !reported_arg.insert(v) {
            continue;
        }
        if let Some(vspec) = manifest.vars.get(v) {
            match vspec.graph_mode {
                GraphMode::Bucket => {}
                GraphMode::UpdateNode => {
                    if !update_on_set.contains(v) {
                        report.push(
                            "E07_GRAPH_MISSING_UPDATE_ON",
                            cloc,
                            format!("update_node var `{v}` used in args/launch requires `update_on: [\"{v}\"]`"),
                        );
                    }
                }
                GraphMode::Dynamic => {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_ARGS",
                        cloc,
                        format!("dynamic var `{v}` is forbidden directly in kernel args under `graph: true` (pass via device buffer or declare `bucket`/`update_node`)"),
                    );
                }
            }
        }
    }

    // Catch any remaining Dynamic var passed in call.args even if not forwarded by launch.args.
    for v in all_call_arg_vars {
        if reported_arg.contains(v) || reported_builtin.iter().any(|(bv, _)| *bv == v) {
            continue;
        }
        if reported_arg.insert(v) {
            if let Some(vspec) = manifest.vars.get(v) {
                if vspec.graph_mode == GraphMode::Dynamic {
                    report.push(
                        "E07_GRAPH_DYNAMIC_VAR_IN_ARGS",
                        cloc,
                        format!("dynamic var `{v}` is forbidden directly in call args under `graph: true` (pass via device buffer or declare `bucket`/`update_node`)"),
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 3: 64B Cache-Line Anti-False-Sharing Isolation on Mailbox Buffers
// ---------------------------------------------------------------------------

pub(super) fn verify_rule3_mailbox_isolation(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    for (buf_name, accesses) in &ctx.signal_buf_accesses {
        if let Some(bspec) = manifest.buffers.get(buf_name) {
            if bspec.align.is_none_or(|a| a < MAILBOX_CACHE_LINE_BYTES) {
                let roles: Vec<&str> = accesses.iter().map(|(_, r)| r.as_str()).collect();
                ctx.report.push(
                    "E03_FALSE_SHARING",
                    format!("buffers.{buf_name}"),
                    format!(
                        "mailbox signal buffer touched by {} must explicitly declare `align >= 64` (found {:?})",
                        roles.join(", "),
                        bspec.align
                    ),
                );
            }
        }
        let mut distinct_offsets: BTreeSet<u64> = BTreeSet::new();
        for (off, role) in accesses {
            if off % MAILBOX_CACHE_LINE_BYTES != 0 {
                ctx.report.push(
                    "E03_FALSE_SHARING",
                    format!("buffers.{buf_name}"),
                    format!("signal offset {off} in {role} is not 64-byte aligned"),
                );
            }
            distinct_offsets.insert(*off);
        }
        let offs: Vec<u64> = distinct_offsets.into_iter().collect();
        for win in offs.windows(2) {
            if win[0] / MAILBOX_CACHE_LINE_BYTES == win[1] / MAILBOX_CACHE_LINE_BYTES {
                ctx.report.push(
                    "E03_FALSE_SHARING",
                    format!("buffers.{buf_name}"),
                    format!(
                        "signal offsets {} and {} share 64B cache line {}",
                        win[0],
                        win[1],
                        win[0] / MAILBOX_CACHE_LINE_BYTES
                    ),
                );
            }
        }
    }

    match compute_layout_raw(manifest, &ctx.vars_max, &ctx.calib_max) {
        Ok(layout) => {
            for arena_layout in layout.arenas.values() {
                if arena_layout.tier != ArenaTier::HostMapped {
                    continue;
                }
                for i in 0..arena_layout.buffers.len() {
                    let a = &arena_layout.buffers[i];
                    let a_is_sig = ctx.signal_buf_accesses.contains_key(&a.name);
                    let a_cl_start = a.offset / MAILBOX_CACHE_LINE_BYTES;
                    let a_cl_end = (a.offset + a.bytes.max(1) - 1) / MAILBOX_CACHE_LINE_BYTES;
                    for b in &arena_layout.buffers[i + 1..] {
                        let b_is_sig = ctx.signal_buf_accesses.contains_key(&b.name);
                        if !a_is_sig && !b_is_sig {
                            continue;
                        }
                        let b_cl_start = b.offset / MAILBOX_CACHE_LINE_BYTES;
                        let b_cl_end = (b.offset + b.bytes.max(1) - 1) / MAILBOX_CACHE_LINE_BYTES;
                        if a_cl_start <= b_cl_end && b_cl_start <= a_cl_end {
                            ctx.report.push(
                                "E03_FALSE_SHARING",
                                format!("arenas.{}", arena_layout.name),
                                format!(
                                    "mailbox buffers `{}` ([{}, {})) and `{}` ([{}, {})) overlap on a 64B cache line",
                                    a.name,
                                    a.offset,
                                    a.offset + a.bytes,
                                    b.name,
                                    b.offset,
                                    b.offset + b.bytes
                                ),
                            );
                        }
                    }
                }
            }
        }
        Err(LayoutError::ArenaOverflow { arena }) => {
            ctx.report.push(
                "E01_ARENA_OVERFLOW",
                format!("arenas.{arena}"),
                format!("total aligned buffer bytes in arena `{arena}` overflow u64"),
            );
        }
        Err(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Rule 5: Graph Replay Safety (`reset_before_exec: 0`)
// ---------------------------------------------------------------------------

pub(super) fn verify_rule5_replay_safety(ctx: &mut VerifyCtx<'_>) {
    for (buf_name, reason) in &ctx.replay_reset_required {
        if let Some(bspec) = ctx.manifest.buffers.get(buf_name) {
            if bspec.reset_before_exec != Some(0) {
                ctx.report.push(
                    "E05_REPLAY_UNSAFE",
                    format!("buffers.{buf_name}"),
                    format!(
                        "mailbox signal buffer used by {reason} must explicitly declare `\"reset_before_exec\": 0` to prevent dirty counters across CUDA Graph replays (found {:?})",
                        bspec.reset_before_exec
                    ),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1g: Strict Unused Declarations Check (Fail-Closed)
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_unused_decls(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    for name in manifest.arenas.keys() {
        if !ctx.used.arenas.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("arenas.{name}"),
                format!("arena `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.constants.keys() {
        if !ctx.used.constants.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("constants.{name}"),
                format!("constant `{name}` is declared but never used"),
            );
        }
    }
    let has_offload_policy_fill = manifest.buffers.values().any(|b| b.fill == Some(Fill::OffloadPolicy));
    let has_cpu_worker = manifest.workers.values().any(|w| w.device == WorkerDevice::Cpu);
    let has_prefill_program = manifest.programs.values().any(|p| p.step.is_some_and(|s| s.tokens_per_seq.is_var()));
    let has_paged_state = manifest.states.values().any(|s| matches!(s, StateSpec::PagedTokens { .. }));
    let has_paged_backing_state =
        manifest.states.values().any(|s| matches!(s, StateSpec::PagedTokens { backing_arena: Some(_), .. }));
    for (name, cspec) in &manifest.calib {
        let consumed_by_runtime_role = matches!(
            cspec.role,
            Some(CalibRole::OffloadFracQ16) if has_offload_policy_fill
        ) || matches!(
            cspec.role,
            Some(CalibRole::CpuWorkers) if has_cpu_worker
        ) || matches!(
            cspec.role,
            Some(CalibRole::PrefillCpuThreshold) if has_prefill_program
        ) || matches!(
            cspec.role,
            Some(CalibRole::KvResidentPages) if has_paged_state
        ) || matches!(
            cspec.role,
            Some(CalibRole::KvBackingPages) if has_paged_backing_state
        );
        if !consumed_by_runtime_role && !ctx.used.calibs.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("calib.{name}"),
                format!("calib `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.vars.keys() {
        if !ctx.used.vars.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("vars.{name}"),
                format!("var `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.states.keys() {
        if !ctx.used.states.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("states.{name}"),
                format!("state `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.buffers.keys() {
        if !ctx.used.buffers.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("buffers.{name}"),
                format!("buffer `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.modules.keys() {
        if !ctx.used.modules.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("modules.{name}"),
                format!("module `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.ops.keys() {
        if !ctx.used.ops.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("ops.{name}"),
                format!("op `{name}` is declared but never used"),
            );
        }
    }
    for name in manifest.workers.keys() {
        if !ctx.used.workers.contains(name) {
            ctx.report.push(
                "E01_UNUSED_DECL",
                format!("workers.{name}"),
                format!("worker `{name}` is declared but never used"),
            );
        }
    }
}
