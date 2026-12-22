use super::*;

// ---------------------------------------------------------------------------
// Rule 1e + Rule 2a: Ops (params, scratch, launches, HW limits, static arena check)
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_and_2_ops(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    // An op can run on several devices. Its launch interval must fit every actual
    // target, independent of unrelated GPUs in the inventory.
    let mut targets: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
    for call in manifest.programs.values().flat_map(|prog| &prog.calls) {
        let device = manifest.call_target_device(call, 0, |_| None);
        targets.entry(&call.op).or_default().insert(device);
    }
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };

    for (op_name, op) in &manifest.ops {
        let loc = format!("ops.{op_name}");
        let (max_shared_mem, unrecognized_sm) = targets
            .get(op_name.as_str())
            .into_iter()
            .flatten()
            .map(|d| effective_max_shared_mem(ctx.devices.get(d).copied()))
            .min_by_key(|(limit, _)| *limit)
            .unwrap_or_else(|| effective_max_shared_mem(ctx.devices.get(&0).copied()));
        if op.implementation.launches.is_empty() {
            ctx.report.push("E01_OP_NO_LAUNCHES", &loc, "op must have at least one launch");
        }

        for (pi, p) in op.params.iter().enumerate() {
            if let Some(a) = p.arena() {
                if manifest.arenas.contains_key(a) {
                    ctx.used.arenas.insert(a.to_string());
                } else if parse_arena_tier_name(a).is_none() {
                    ctx.report.push(
                        "E01_UNKNOWN_ARENA",
                        format!("{loc}.params[{pi}]"),
                        format!("unknown arena or tier `@{a}`"),
                    );
                }
            }
        }

        let mut used_scratches: BTreeSet<String> = BTreeSet::new();
        for (sname, sspec) in &op.scratch {
            let sloc = format!("{loc}.scratch.{sname}");
            if let Some(a) = &sspec.arena {
                if let Some(aspec) = manifest.arenas.get(a) {
                    ctx.used.arenas.insert(a.clone());
                    if aspec.tier() == ArenaTier::NvmeDirect {
                        ctx.report.push(
                            "E02_ARENA_ISOLATION",
                            &sloc,
                            format!("op scratch `{sname}` cannot reside in `nvme_direct` arena `{a}`"),
                        );
                    }
                } else {
                    ctx.report.push("E01_UNKNOWN_ARENA", &sloc, format!("unknown scratch arena `{a}`"));
                }
            }
            for dim in &sspec.shape {
                ctx.used.mark_dim(dim, manifest);
            }
            if let Err(err) = resolve_scratch_bytes(sspec, &env_min) {
                ctx.report.push(
                    "E01_SCRATCH_SIZE",
                    &sloc,
                    format!("invalid scratch shape or overflow at lower bounds: {err}"),
                );
            }
            if let Err(err) = resolve_scratch_bytes(sspec, &env_max) {
                ctx.report.push(
                    "E01_SCRATCH_SIZE",
                    &sloc,
                    format!("invalid scratch shape or overflow at upper bounds: {err}"),
                );
            }
            if let Some(al) = sspec.align {
                if al == 0 || !al.is_power_of_two() {
                    ctx.report.push("E01_SCRATCH_ALIGN", &sloc, "scratch align must be power of two >= 1");
                }
            }
        }

        for (li, launch) in op.implementation.launches.iter().enumerate() {
            let lloc = format!("{loc}.impl.launches[{li}]");
            verify_op_launch(
                manifest,
                op,
                launch,
                max_shared_mem,
                unrecognized_sm,
                &ctx.vars_min,
                &ctx.vars_max,
                &ctx.calib_min,
                &ctx.calib_max,
                &loc,
                &lloc,
                &mut ctx.used,
                &mut used_scratches,
                &mut ctx.report,
            );
        }

        for sname in op.scratch.keys() {
            if !used_scratches.contains(sname) {
                ctx.report.push(
                    "E01_UNUSED_SCRATCH",
                    format!("{loc}.scratch.{sname}"),
                    "declared op scratch is never referenced by any launch",
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_op_launch(
    manifest: &Manifest,
    op: &OpSpec,
    launch: &Launch,
    max_shared_mem: u64,
    unrecognized_sm: Option<&str>,
    vars_min_base: &BTreeMap<String, u64>,
    vars_max_base: &BTreeMap<String, u64>,
    calib_min: &BTreeMap<String, ConstValue>,
    calib_max: &BTreeMap<String, ConstValue>,
    op_loc: &str,
    lloc: &str,
    used: &mut UsageTracker,
    used_scratches: &mut BTreeSet<String>,
    report: &mut VerifyReport,
) {
    let (lparams_opt, when_opt, largs_opt) = match launch {
        Launch::Module(m) => (m.params.as_ref(), m.when.as_ref(), m.args.as_ref()),
        Launch::Builtin(b) => (b.params.as_ref(), b.when.as_ref(), b.args.as_ref()),
    };

    if let Some(lparams) = lparams_opt {
        for (pi, p) in lparams.iter().enumerate() {
            if let Some(a) = p.arena() {
                if manifest.arenas.contains_key(a) {
                    used.arenas.insert(a.to_string());
                } else if parse_arena_tier_name(a).is_none() {
                    report.push(
                        "E01_UNKNOWN_ARENA",
                        format!("{lloc}.params[{pi}]"),
                        format!("unknown arena or tier `@{a}`"),
                    );
                }
            }
        }
    }

    if let Some(w) = when_opt {
        if let Some(vspec) = manifest.vars.get(&w.var) {
            used.vars.insert(w.var.clone());
            if let Some(0) = w.max {
                report.push("E01_WHEN_RANGE", lloc, format!("when.max on var `{}` must be >= 1", w.var));
            }
            if let (Some(lo), Some(hi)) = (w.min, w.max) {
                if lo > hi {
                    report.push("E01_WHEN_RANGE", lloc, format!("when.min ({lo}) > when.max ({hi})"));
                }
            }
            if let Some(lo) = w.min {
                if lo > vspec.max {
                    report.push(
                        "E01_WHEN_RANGE",
                        lloc,
                        format!("when.min ({lo}) exceeds var `{}` max ({})", w.var, vspec.max),
                    );
                }
            }
        } else {
            report.push("E01_UNKNOWN_VAR", lloc, format!("when references unknown var `{}`", w.var));
        }
    }
    let _ = (vars_min_base, vars_max_base);
    let (narrowed_min, narrowed_max) = launch_var_bounds(manifest, when_opt);

    let interval_env = IntervalEnv {
        constants: &manifest.constants,
        vars_min: &narrowed_min,
        vars_max: &narrowed_max,
        calib_min,
        calib_max,
    };

    let (is_builtin, module_target) = match launch {
        Launch::Module(m) => {
            let tgt = manifest.modules.get(&m.module).map(|ms| ms.target);
            verify_module_launch(
                manifest,
                op,
                m,
                max_shared_mem,
                unrecognized_sm,
                &interval_env,
                op_loc,
                lloc,
                used,
                report,
            );
            (false, tgt)
        }
        Launch::Builtin(b) => {
            verify_builtin_launch(manifest, op, b, &interval_env, lloc, report);
            (true, None)
        }
    };

    if let Some(largs) = largs_opt {
        verify_launch_args(
            manifest,
            op,
            lparams_opt,
            when_opt,
            largs,
            is_builtin,
            module_target,
            &interval_env,
            lloc,
            used,
            used_scratches,
            report,
        );
    } else if let Some(lp) = lparams_opt {
        // Symmetric `ml.args: None, ml.params: Some` check:
        // When `args` is omitted, runtime forwards `op.params` 1:1 into the launch ABI, so
        // `op.params` and `ml.params` must match exactly in arity and per-slot ABI width/type.
        if op.params.len() != lp.len() {
            report.push(
                "E01_LAUNCH_ARITY",
                lloc,
                format!(
                    "launch omits `args` (forwarding {} op params) but declares {} launch params",
                    op.params.len(),
                    lp.len()
                ),
            );
        }
        for (pi, (op_p, lp_p)) in op.params.iter().zip(lp.iter()).enumerate() {
            verify_param_to_launch_param(manifest, op_p, lp_p, true, &format!("{lloc}.params[{pi}]"), report);
        }
    }
}

fn scalar_param_widening_compat(src: ScalarType, dst: ScalarType, exact_width: bool) -> bool {
    if exact_width && src.bytes() != dst.bytes() {
        return false;
    }
    if src == dst {
        return true;
    }
    if exact_width {
        return false;
    }
    matches!(
        (src, dst),
        (ScalarType::U8, ScalarType::U32 | ScalarType::I32 | ScalarType::U64 | ScalarType::I64)
            | (ScalarType::I8, ScalarType::I32 | ScalarType::I64)
            | (ScalarType::U32, ScalarType::U64 | ScalarType::I64)
            | (ScalarType::I32, ScalarType::I64)
    )
}

fn verify_param_to_launch_param(
    manifest: &Manifest,
    op_param: &ParamType,
    launch_param: &ParamType,
    exact_width: bool,
    loc: &str,
    report: &mut VerifyReport,
) {
    match (op_param, launch_param) {
        (
            ParamType::Buf { dir: op_dir, dtype: op_dt, arena: op_arena },
            ParamType::Buf { dir: lp_dir, dtype: lp_dt, arena: lp_arena },
        ) => {
            if op_dt != lp_dt {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("op param buffer<{op_dt}> is incompatible with launch param buffer<{lp_dt}>"),
                );
            }
            if matches!(lp_dir, Dir::Out | Dir::InOut) && *op_dir == Dir::In {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("read-only `in` op param cannot bind to writable `{lp_dir}` launch param"),
                );
            }
            if let (Some(oa), Some(la)) = (op_arena.as_deref(), lp_arena.as_deref()) {
                if manifest.arenas.contains_key(oa) && !arena_matches_constraint(manifest, oa, la) {
                    report.push(
                        "E02_ARENA_MISMATCH",
                        loc,
                        format!("op param arena `@{oa}` does not satisfy launch param constraint `@{la}`"),
                    );
                } else if let (Some(ot), Some(lt)) = (parse_arena_tier_name(oa), parse_arena_tier_name(la)) {
                    if ot != lt {
                        report.push(
                            "E02_ARENA_MISMATCH",
                            loc,
                            format!("op param tier `@{oa}` does not match launch param tier `@{la}`"),
                        );
                    }
                }
            }
        }
        (ParamType::State { dir: op_dir, arena: op_arena }, ParamType::State { dir: lp_dir, arena: lp_arena }) => {
            if matches!(lp_dir, Dir::Out | Dir::InOut) && *op_dir == Dir::In {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("read-only `in` state param cannot bind to writable `{lp_dir}` launch param"),
                );
            }
            if let (Some(oa), Some(la)) = (op_arena.as_deref(), lp_arena.as_deref()) {
                if manifest.arenas.contains_key(oa) && !arena_matches_constraint(manifest, oa, la) {
                    report.push(
                        "E02_ARENA_MISMATCH",
                        loc,
                        format!("op state param arena `@{oa}` does not satisfy launch param constraint `@{la}`"),
                    );
                } else if let (Some(ot), Some(lt)) = (parse_arena_tier_name(oa), parse_arena_tier_name(la)) {
                    if ot != lt {
                        report.push(
                            "E02_ARENA_MISMATCH",
                            loc,
                            format!("op state param tier `@{oa}` does not match launch param tier `@{la}`"),
                        );
                    }
                }
            }
        }
        (ParamType::Scalar(op_st), ParamType::Scalar(lp_st)) => {
            if !scalar_param_widening_compat(*op_st, *lp_st, exact_width) {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!(
                        "op scalar param `{op_st}` ({}B) is incompatible with launch param `{lp_st}` ({}B)",
                        op_st.bytes(),
                        lp_st.bytes()
                    ),
                );
            }
        }
        (ParamType::Bytes(a), ParamType::Bytes(b)) => {
            if a != b {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    loc,
                    format!("op param `bytes<{a}>` does not match launch param `bytes<{b}>`"),
                );
            }
        }
        _ => {
            report.push(
                "E01_LAUNCH_ARG_TYPE",
                loc,
                format!("op param `{op_param}` is incompatible with launch param `{launch_param}`"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_module_launch(
    manifest: &Manifest,
    op: &OpSpec,
    m: &ModuleLaunch,
    max_shared_mem: u64,
    unrecognized_sm: Option<&str>,
    interval_env: &IntervalEnv<'_>,
    op_loc: &str,
    lloc: &str,
    used: &mut UsageTracker,
    report: &mut VerifyReport,
) {
    if m.entry.trim().is_empty() {
        report.push("E01_LAUNCH_ENTRY", lloc, "module launch entry must not be empty");
    }
    let target = manifest.modules.get(&m.module).map(|ms| ms.target);
    if target.is_some() {
        used.modules.insert(m.module.clone());
    } else {
        report.push("E01_UNKNOWN_MODULE", lloc, format!("unknown module `{}`", m.module));
    }

    let param_used_by_launch = |pi: usize| -> bool {
        match &m.args {
            None => true,
            Some(largs) => largs.iter().any(|la| match la {
                LaunchArg::Param { param } => *param == pi,
                LaunchArg::Pack { pack } => {
                    pack.fields.iter().any(|f| matches!(f.src, PackFieldSrc::Param(p) if p == pi))
                }
                _ => false,
            }),
        }
    };

    match target {
        Some(ModuleTarget::Cubin) => {
            match &m.grid {
                None => report.push("E01_LAUNCH_GRID", lloc, "GPU module launch must specify `grid`"),
                Some(grid) => {
                    let limits = [MAX_GRID_X, MAX_GRID_YZ, MAX_GRID_YZ];
                    for (axis, (gexpr, &lim)) in grid.iter().zip(&limits).enumerate() {
                        used.mark_expr(gexpr, manifest);
                        match gexpr.eval_interval(interval_env) {
                            Ok((lo, hi)) => {
                                if lo == 0 || lo > lim {
                                    report.push(
                                        "E01_GRID_LIMIT",
                                        lloc,
                                        format!("grid[{axis}] lower bound {lo} outside [1, {lim}]"),
                                    );
                                }
                                if hi == 0 || hi > lim {
                                    report.push(
                                        "E01_GRID_LIMIT",
                                        lloc,
                                        format!("grid[{axis}] upper bound {hi} outside [1, {lim}]"),
                                    );
                                }
                            }
                            Err(e) => report.push(
                                "E01_GRID_EVAL",
                                lloc,
                                format!("grid[{axis}] failed interval bounds check: {e}"),
                            ),
                        }
                    }
                }
            }
            match m.block {
                None => report.push("E01_LAUNCH_BLOCK", lloc, "GPU module launch must specify `block`"),
                Some([bx, by, bz]) => {
                    let threads = (bx as u64) * (by as u64) * (bz as u64);
                    if bx == 0
                        || by == 0
                        || bz == 0
                        || bx > MAX_BLOCK_XY
                        || by > MAX_BLOCK_XY
                        || bz > MAX_BLOCK_Z
                        || threads > MAX_BLOCK_THREADS
                    {
                        report.push(
                            "E01_BLOCK_LIMIT",
                            lloc,
                            format!(
                                "block [{bx}, {by}, {bz}] ({threads} threads) exceeds CUDA limits (max 1024 threads, z <= 64)"
                            ),
                        );
                    }
                }
            }
            if let Some(smem) = &m.shared_mem {
                used.mark_expr(smem, manifest);
                match smem.eval_interval(interval_env) {
                    Ok((_, hi)) if hi > max_shared_mem => {
                        let msg = if let Some(sm) = unrecognized_sm {
                            format!(
                                "shared_mem upper bound {hi} exceeds conservative 48 KiB fallback cap ({max_shared_mem}) for unrecognized SM `{sm}`; set `gpu.max_shared_mem_bytes` in `machine.toml` (via `kaze-edge calibrate`)"
                            )
                        } else {
                            format!("shared_mem upper bound {hi} exceeds hardware cap {max_shared_mem}")
                        };
                        report.push("E01_SMEM_LIMIT", lloc, msg);
                    }
                    Ok(_) => {}
                    Err(e) => {
                        report.push("E01_SMEM_EVAL", lloc, format!("shared_mem failed interval bounds check: {e}"))
                    }
                }
            }
            let mut param_vram_devices: BTreeSet<u32> = BTreeSet::new();
            for (pi, p) in op.params.iter().enumerate() {
                if !param_used_by_launch(pi) {
                    continue;
                }
                if let Some(a) = p.arena() {
                    if let Some(dev) = manifest.arenas.get(a).and_then(Arena::device) {
                        param_vram_devices.insert(dev);
                    }
                    if resolve_arena_tier(manifest, a) == Some(ArenaTier::NvmeDirect) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!("GPU target module `{}` cannot access nvme_direct arena `@{a}`", m.module),
                        );
                    } else if arena_is_unpinned_host(manifest, a) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!(
                                "GPU target module `{}` cannot access unpinned `pin_strategy: \"none\"` arena `@{a}`",
                                m.module
                            ),
                        );
                    }
                }
            }
            if param_vram_devices.len() > 1 {
                report.push(
                    "E02_DEVICE_MISMATCH",
                    lloc,
                    format!(
                        "GPU module `{}` cannot span multiple VRAM devices {:?} in a single launch (use `extern:peer_copy` for cross-device transfers)",
                        m.module, param_vram_devices
                    ),
                );
            }
        }
        Some(ModuleTarget::CpuCabi) => {
            if m.grid.is_some() || m.block.is_some() || m.shared_mem.is_some() {
                report.push(
                    "E01_CPU_GEOMETRY",
                    lloc,
                    "cpu_cabi module launch must not specify GPU grid/block/shared_mem",
                );
            }
            if let Some(largs) = &m.args {
                if !matches!(largs.as_slice(), [LaunchArg::Pack { .. }]) {
                    report.push(
                        "E01_CPU_LAUNCH_ARGS",
                        lloc,
                        "cpu_cabi module launch `args` must be omitted or a single `[{\"pack\": ...}]` entry",
                    );
                }
            }
            for (pi, p) in op.params.iter().enumerate() {
                if !param_used_by_launch(pi) {
                    continue;
                }
                if let Some(a) = p.arena() {
                    if matches!(
                        resolve_arena_tier(manifest, a),
                        Some(ArenaTier::VramStatic | ArenaTier::VramVmm | ArenaTier::NvmeDirect)
                    ) {
                        report.push(
                            "E02_ARENA_ISOLATION",
                            format!("{op_loc}.params[{pi}]"),
                            format!("cpu_cabi module `{}` cannot access device/nvme arena `@{a}`", m.module),
                        );
                    }
                }
            }
        }
        None => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_extern_ptr_arg(
    op: &OpSpec,
    arg: &LaunchArg,
    expected_dtype: Option<DType>,
    must_be_readable: bool,
    must_be_writable: bool,
    role: &str,
    entry: &str,
    loc: &str,
    report: &mut VerifyReport,
) {
    match arg {
        LaunchArg::Param { param: pidx } => {
            let Some(p) = op.params.get(*pidx) else {
                // OOB reported in verify_launch_args.
                return;
            };
            match p {
                ParamType::Buf { dir, dtype, .. } => {
                    if must_be_readable && *dir == Dir::Out {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} param {pidx} must be `in` or `inout` (not `out`)"),
                        );
                    }
                    if must_be_writable && *dir == Dir::In {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} param {pidx} must be `out` or `inout` (not `in`)"),
                        );
                    }
                    if let Some(exp) = expected_dtype {
                        if *dtype != exp {
                            report.push(
                                "E01_EXTERN_ARG_TYPE",
                                loc,
                                format!("`{entry}` {role} param {pidx} requires buffer<{exp}>, found buffer<{dtype}>"),
                            );
                        }
                    }
                }
                ParamType::State { dir, .. } => {
                    if must_be_readable && *dir == Dir::Out {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} state param {pidx} must be `in` or `inout` (not `out`)"),
                        );
                    }
                    if must_be_writable && *dir == Dir::In {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} state param {pidx} must be `out` or `inout` (not `in`)"),
                        );
                    }
                }
                other => {
                    report.push(
                        "E01_EXTERN_ARG_TYPE",
                        loc,
                        format!("`{entry}` {role} param {pidx} must be a buffer/state pointer, found `{other}`"),
                    );
                }
            }
        }
        LaunchArg::Scratch { scratch } => {
            if let Some(sspec) = op.scratch.get(scratch) {
                if let Some(exp) = expected_dtype {
                    if sspec.dtype != exp {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!(
                                "`{entry}` {role} scratch `{scratch}` has dtype `{}`, expected `{exp}`",
                                sspec.dtype
                            ),
                        );
                    }
                }
            }
        }
        other => {
            report.push(
                "E01_EXTERN_ARG_TYPE",
                loc,
                format!("`{entry}` {role} must be a buffer/state/scratch pointer, found `{other:?}`"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_extern_uint_arg(
    manifest: &Manifest,
    op: &OpSpec,
    arg: &LaunchArg,
    role: &str,
    entry: &str,
    interval_env: &IntervalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) -> Option<u64> {
    match arg {
        LaunchArg::Param { param: pidx } => {
            if let Some(p) = op.params.get(*pidx) {
                match p {
                    ParamType::Scalar(
                        ScalarType::I32
                        | ScalarType::U32
                        | ScalarType::I64
                        | ScalarType::U64
                        | ScalarType::U8
                        | ScalarType::I8,
                    ) => {}
                    other => report.push(
                        "E01_EXTERN_ARG_TYPE",
                        loc,
                        format!("`{entry}` {role} param {pidx} must be an integer scalar, found `{other}`"),
                    ),
                }
            }
            None
        }
        LaunchArg::U64 { u64: v } => Some(*v),
        LaunchArg::U32 { u32: v } => Some(*v as u64),
        LaunchArg::U8 { u8: v } => Some(*v as u64),
        LaunchArg::I64 { i64: v } => {
            if *v < 0 {
                report.push("E01_EXTERN_ARG_TYPE", loc, format!("`{entry}` {role} must be >= 0 (found {v})"));
                None
            } else {
                Some(*v as u64)
            }
        }
        LaunchArg::I32 { i32: v } => {
            if *v < 0 {
                report.push("E01_EXTERN_ARG_TYPE", loc, format!("`{entry}` {role} must be >= 0 (found {v})"));
                None
            } else {
                Some(*v as u64)
            }
        }
        LaunchArg::I8 { i8: v } => {
            if *v < 0 {
                report.push("E01_EXTERN_ARG_TYPE", loc, format!("`{entry}` {role} must be >= 0 (found {v})"));
                None
            } else {
                Some(*v as u64)
            }
        }
        LaunchArg::Var { .. } => None,
        LaunchArg::Constant { constant } => {
            if let Some(val) = manifest.constants.get(constant) {
                match val.as_u64() {
                    Some(v) => Some(v),
                    None => {
                        report.push(
                            "E01_EXTERN_ARG_TYPE",
                            loc,
                            format!("`{entry}` {role} constant `{constant}` must be a non-negative integer"),
                        );
                        None
                    }
                }
            } else {
                None
            }
        }
        LaunchArg::Calib { calib } => {
            if let Some(cspec) = manifest.calib.get(calib) {
                if cspec.dtype == CalibDType::F32 || cspec.min.as_u64().is_none() {
                    report.push(
                        "E01_EXTERN_ARG_TYPE",
                        loc,
                        format!("`{entry}` {role} calib `{calib}` must be a non-negative integer"),
                    );
                }
            }
            None
        }
        LaunchArg::Expr { expr } => {
            if let Ok((lo, hi)) = expr.eval_interval(interval_env) {
                if lo == hi {
                    Some(lo)
                } else {
                    None
                }
            } else {
                None
            }
        }
        other => {
            report.push(
                "E01_EXTERN_ARG_TYPE",
                loc,
                format!("`{entry}` {role} must be a non-negative integer scalar, found `{other:?}`"),
            );
            None
        }
    }
}

fn verify_builtin_launch(
    manifest: &Manifest,
    op: &OpSpec,
    b: &BuiltinLaunch,
    interval_env: &IntervalEnv<'_>,
    lloc: &str,
    report: &mut VerifyReport,
) {
    let default_args: Vec<LaunchArg>;
    let largs: &[LaunchArg] = match &b.args {
        Some(a) => a.as_slice(),
        None => {
            default_args = (0..op.params.len()).map(|param| LaunchArg::Param { param }).collect();
            &default_args
        }
    };

    if b.entry.starts_with("memop:") {
        if b.algo.is_some() {
            report.push("E01_EXTERN_ALGO", lloc, "`algo` is only valid on `extern:cublaslt_*` launches");
        }
        let Some(info) = parse_memop(&b.entry) else {
            report.push("E01_UNKNOWN_MEMOP", lloc, format!("unsupported memop `{}`", b.entry));
            return;
        };
        if largs.len() != 2 {
            report.push(
                "E02_MEMOP_ARITY",
                lloc,
                format!("`{}` expects 2 args [target_buf, value], found {}", b.entry, largs.len()),
            );
            return;
        }
        let fits_memop_val = |v: u64| info.dtype == DType::U64 || v <= u32::MAX as u64;
        let val_width_ok = match (&largs[1], info.dtype) {
            (LaunchArg::U64 { .. }, DType::U64) | (LaunchArg::U32 { .. }, DType::U32) => true,
            (LaunchArg::Var { var }, _) => manifest.vars.get(var).is_none_or(|vspec| fits_memop_val(vspec.max)),
            (LaunchArg::Calib { calib }, _) => manifest.calib.get(calib).is_none_or(|cspec| {
                cspec.dtype != CalibDType::F32
                    && cspec.min.as_u64().is_some()
                    && cspec.max.as_u64().is_some_and(fits_memop_val)
            }),
            (LaunchArg::Constant { constant }, _) => {
                manifest.constants.get(constant).is_none_or(|val| val.as_u64().is_some_and(fits_memop_val))
            }
            (LaunchArg::Expr { expr }, _) => match expr.eval_interval(interval_env) {
                Ok((_, hi)) => fits_memop_val(hi),
                Err(_) => true, // Expression eval errors are reported by verify_launch_args.
            },
            (LaunchArg::Param { param: vpidx }, expected_dt) => match op.params.get(*vpidx) {
                Some(ParamType::Scalar(ScalarType::U64)) => expected_dt == DType::U64,
                Some(ParamType::Scalar(ScalarType::U32)) => expected_dt == DType::U32,
                Some(_) => false,
                None => true,
            },
            _ => false,
        };
        if !val_width_ok {
            report.push("E02_MEMOP_WIDTH", lloc, format!("`{}` expects `{}` value argument", b.entry, info.dtype));
        }
        match &largs[0] {
            LaunchArg::Param { param: pidx } => {
                if let Some(p) = op.params.get(*pidx) {
                    match p {
                        ParamType::Buf { dir, dtype, arena } => {
                            if !info.is_wait && *dir == Dir::In {
                                report.push(
                                    "E02_MEMOP_DIR",
                                    lloc,
                                    format!(
                                        "`{}` writes target param {pidx}, which must be `out` or `inout` (not `in`)",
                                        b.entry
                                    ),
                                );
                            }
                            if *dtype != info.dtype {
                                report.push(
                                    "E02_MEMOP_WIDTH",
                                    lloc,
                                    format!(
                                        "`{}` requires buffer<{}>, but param {pidx} is buffer<{dtype}>",
                                        b.entry, info.dtype
                                    ),
                                );
                            }
                            if let Some(a) = arena {
                                if matches!(
                                    resolve_arena_tier(manifest, a),
                                    Some(ArenaTier::HostPinned | ArenaTier::NvmeDirect)
                                ) {
                                    report.push(
                                        "E02_MEMOP_ARENA",
                                        lloc,
                                        format!(
                                            "`{}` cannot target arena `@{a}` (requires host_mapped or coherent VRAM)",
                                            b.entry
                                        ),
                                    );
                                }
                            }
                        }
                        _ => report.push(
                            "E02_MEMOP_TARGET",
                            lloc,
                            format!("`{}` target param {pidx} must be a buffer", b.entry),
                        ),
                    }
                }
            }
            other => {
                report.push(
                    "E02_MEMOP_TARGET",
                    lloc,
                    format!(
                        "`{}` target arg[0] must be a buffer param (`{{\"param\": idx}}`), found `{other:?}`",
                        b.entry
                    ),
                );
            }
        }
    } else if let Some(ext) = b.entry.strip_prefix("extern:") {
        if ext.is_empty() {
            report.push("E01_EXTERN_NAME", lloc, "extern op name must not be empty");
            return;
        }
        if !is_known_extern(&b.entry) {
            report.push(
                "E01_UNKNOWN_EXTERN",
                lloc,
                format!("unsupported extern op `{}` (supported: {})", b.entry, KNOWN_EXTERN_OPS.join(", ")),
            );
            return;
        }
        let is_cublaslt = ext.starts_with("cublaslt_");
        if let Some(algo) = b.algo {
            if !is_cublaslt {
                report.push(
                    "E01_EXTERN_ALGO",
                    lloc,
                    format!("`algo` is only valid on `extern:cublaslt_*`, not `{}`", b.entry),
                );
            } else if algo.id < 0 || algo.split_k < 0 {
                report.push(
                    "E01_EXTERN_ALGO",
                    lloc,
                    format!(
                        "`{}` GemmAlgo requires id >= 0 and split_k >= 0 (found id={}, split_k={})",
                        b.entry, algo.id, algo.split_k
                    ),
                );
            }
        }

        match b.entry.as_str() {
            "extern:cublaslt_bf16_tn"
            | "extern:cublaslt_bf16_tn_acc"
            | "extern:cublaslt_bf16_tn_f32"
            | "extern:cublaslt_bf16_tn_f32_acc" => {
                let c_dtype = if b.entry.contains("_f32") { DType::F32 } else { DType::Bf16 };
                let is_acc = b.entry.ends_with("_acc");
                if !(6..=8).contains(&largs.len()) {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!(
                            "`{}` expects 6..=8 args [a, w, c, m, n, k, (ldc), (a_stride)], found {}",
                            b.entry,
                            largs.len()
                        ),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        Some(DType::Bf16),
                        true,
                        false,
                        "a",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        Some(DType::Bf16),
                        true,
                        false,
                        "w",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[2],
                        Some(c_dtype),
                        is_acc,
                        true,
                        "c",
                        &b.entry,
                        &format!("{lloc}.args[2]"),
                        report,
                    );
                    let names = ["m", "n", "k", "ldc", "a_stride"];
                    for (idx, role) in names.iter().enumerate() {
                        if let Some(arg) = largs.get(3 + idx) {
                            verify_extern_uint_arg(
                                manifest,
                                op,
                                arg,
                                role,
                                &b.entry,
                                interval_env,
                                &format!("{lloc}.args[{}]", 3 + idx),
                                report,
                            );
                        }
                    }
                }
            }
            "extern:cublaslt_fp8_tn"
            | "extern:cublaslt_fp8_tn_acc"
            | "extern:cublaslt_fp8_tn_f32"
            | "extern:cublaslt_fp8_tn_f32_acc" => {
                let c_dtype = if b.entry.contains("_f32") { DType::F32 } else { DType::Bf16 };
                let is_acc = b.entry.ends_with("_acc");
                if !(8..=9).contains(&largs.len()) {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!(
                            "`{}` expects 8 or 9 args [a, w, c, a_scale, w_scale, m, n, k, (ldc)], found {}",
                            b.entry,
                            largs.len()
                        ),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        Some(DType::Fp8E4m3),
                        true,
                        false,
                        "a",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        Some(DType::Fp8E4m3),
                        true,
                        false,
                        "w",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[2],
                        Some(c_dtype),
                        is_acc,
                        true,
                        "c",
                        &b.entry,
                        &format!("{lloc}.args[2]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[3],
                        Some(DType::F32),
                        true,
                        false,
                        "a_scale",
                        &b.entry,
                        &format!("{lloc}.args[3]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[4],
                        Some(DType::F32),
                        true,
                        false,
                        "w_scale",
                        &b.entry,
                        &format!("{lloc}.args[4]"),
                        report,
                    );
                    let names = ["m", "n", "k", "ldc"];
                    for (idx, role) in names.iter().enumerate() {
                        if let Some(arg) = largs.get(5 + idx) {
                            let val = verify_extern_uint_arg(
                                manifest,
                                op,
                                arg,
                                role,
                                &b.entry,
                                interval_env,
                                &format!("{lloc}.args[{}]", 5 + idx),
                                report,
                            );
                            if *role == "k" {
                                if let Some(kv) = val {
                                    if kv > 0 && kv % 16 != 0 {
                                        report.push(
                                            "E01_EXTERN_ARG_TYPE",
                                            format!("{lloc}.args[7]"),
                                            format!("`{}` k ({kv}) must be a multiple of 16", b.entry),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "extern:dma_gather_2d" => {
                if !matches!(largs.len(), 2 | 3 | 6) {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!(
                            "`extern:dma_gather_2d` expects 2, 3, or 6 args [src, dst, (copy_bytes | src_pitch, dst_pitch, width_bytes, height)], found {}",
                            largs.len()
                        ),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        None,
                        true,
                        false,
                        "src",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        None,
                        false,
                        true,
                        "dst",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    if largs.len() == 3 {
                        verify_extern_uint_arg(
                            manifest,
                            op,
                            &largs[2],
                            "copy_bytes",
                            &b.entry,
                            interval_env,
                            &format!("{lloc}.args[2]"),
                            report,
                        );
                    } else if largs.len() == 6 {
                        for (idx, role) in ["src_pitch", "dst_pitch", "width_bytes", "height"].iter().enumerate() {
                            verify_extern_uint_arg(
                                manifest,
                                op,
                                &largs[2 + idx],
                                role,
                                &b.entry,
                                interval_env,
                                &format!("{lloc}.args[{}]", 2 + idx),
                                report,
                            );
                        }
                    }
                }
            }
            "extern:peer_copy" => {
                if largs.len() != 3 {
                    report.push(
                        "E01_EXTERN_ARITY",
                        lloc,
                        format!("`extern:peer_copy` expects 3 args [src, dst, bytes], found {}", largs.len()),
                    );
                } else {
                    verify_extern_ptr_arg(
                        op,
                        &largs[0],
                        None,
                        true,
                        false,
                        "src",
                        &b.entry,
                        &format!("{lloc}.args[0]"),
                        report,
                    );
                    verify_extern_ptr_arg(
                        op,
                        &largs[1],
                        None,
                        false,
                        true,
                        "dst",
                        &b.entry,
                        &format!("{lloc}.args[1]"),
                        report,
                    );
                    verify_extern_uint_arg(
                        manifest,
                        op,
                        &largs[2],
                        "bytes",
                        &b.entry,
                        interval_env,
                        &format!("{lloc}.args[2]"),
                        report,
                    );
                }
            }
            // Worker-only externs (`extern:dma_gather_batch`, `extern:nvme_gather_fixed`) are
            // rejected if called directly from a program in `classify_and_verify_call_op_launches`.
            _ => {}
        }
    } else {
        report.push(
            "E01_BUILTIN_ENTRY",
            lloc,
            format!("builtin launch entry `{}` must start with `memop:` or `extern:`", b.entry),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_launch_arg_against_param(
    manifest: &Manifest,
    op: &OpSpec,
    arg: &LaunchArg,
    expected: &ParamType,
    interval_env: &IntervalEnv<'_>,
    aloc: &str,
    report: &mut VerifyReport,
) {
    match arg {
        LaunchArg::Param { param } => {
            if let Some(op_p) = op.params.get(*param) {
                verify_param_to_launch_param(manifest, op_p, expected, false, aloc, report);
            }
        }
        LaunchArg::Scratch { scratch } => {
            if let Some(sspec) = op.scratch.get(scratch) {
                match expected {
                    ParamType::Buf { dtype, arena, .. } => {
                        if sspec.dtype != *dtype {
                            report.push(
                                "E01_LAUNCH_ARG_TYPE",
                                aloc,
                                format!(
                                    "scratch `{scratch}` has dtype `{}`, launch param expects `{dtype}`",
                                    sspec.dtype
                                ),
                            );
                        }
                        if let (Some(sa), Some(req)) = (sspec.arena.as_deref(), arena.as_deref()) {
                            if !arena_matches_constraint(manifest, sa, req) {
                                report.push(
                                    "E02_ARENA_MISMATCH",
                                    aloc,
                                    format!("scratch `{scratch}` is in arena `{sa}`, launch param requires `@{req}`"),
                                );
                            }
                        }
                    }
                    other => {
                        report.push(
                            "E01_LAUNCH_ARG_TYPE",
                            aloc,
                            format!("scratch `{scratch}` must bind to buffer param, found `{other}`"),
                        );
                    }
                }
            }
        }
        LaunchArg::Var { var } => match expected {
            ParamType::Scalar(st) => {
                if let Some(vspec) = manifest.vars.get(var) {
                    check_u64_fits_scalar(vspec.max, *st, &format!("var `{var}`"), aloc, report);
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("var `{var}` must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::Calib { calib } => match expected {
            ParamType::Scalar(st) => {
                if let Some(cspec) = manifest.calib.get(calib) {
                    let compat = matches!(
                        (cspec.dtype, *st),
                        (CalibDType::U32, ScalarType::U32 | ScalarType::U64 | ScalarType::I64)
                            | (CalibDType::I32, ScalarType::I32 | ScalarType::I64)
                            | (CalibDType::U64, ScalarType::U64)
                            | (CalibDType::I64, ScalarType::I64)
                            | (CalibDType::F32, ScalarType::F32)
                    ) || (cspec.dtype == CalibDType::U32
                        && *st == ScalarType::I32
                        && cspec.max.as_u64().is_some_and(|v| v <= i32::MAX as u64));
                    if !compat {
                        report.push(
                            "E01_LAUNCH_ARG_TYPE",
                            aloc,
                            format!("calib `{calib}` (`{}`) does not fit launch param `{st}`", cspec.dtype),
                        );
                    }
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("calib `{calib}` must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::Constant { constant } => match expected {
            ParamType::Scalar(st) => {
                if let Some(val) = manifest.constants.get(constant) {
                    match st {
                        ScalarType::F32 => {
                            if !val.as_f64().is_finite() {
                                report.push("E01_ARG_VALUE", aloc, format!("constant `{constant}` is not finite"));
                            }
                        }
                        _ => match val.as_u64() {
                            Some(v) => check_u64_fits_scalar(v, *st, &format!("constant `{constant}`"), aloc, report),
                            None => {
                                if let Some(iv) = val.as_i64() {
                                    let fits = match st {
                                        ScalarType::I32 => iv >= i32::MIN as i64 && iv <= i32::MAX as i64,
                                        ScalarType::I64 => true,
                                        ScalarType::I8 => iv >= i8::MIN as i64 && iv <= i8::MAX as i64,
                                        _ => false,
                                    };
                                    if !fits {
                                        report.push(
                                            "E01_ARG_RANGE",
                                            aloc,
                                            format!("constant `{constant}` ({iv}) does not fit `{st}`"),
                                        );
                                    }
                                } else {
                                    report.push(
                                        "E01_LAUNCH_ARG_TYPE",
                                        aloc,
                                        format!("constant `{constant}` is not an integer for `{st}`"),
                                    );
                                }
                            }
                        },
                    }
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("constant `{constant}` must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::Expr { expr } => match expected {
            ParamType::Scalar(st) => {
                if let Ok((_, hi)) = expr.eval_interval(interval_env) {
                    check_u64_fits_scalar(hi, *st, "expression", aloc, report);
                }
            }
            other => {
                report.push(
                    "E01_LAUNCH_ARG_TYPE",
                    aloc,
                    format!("expr arg must bind to scalar param, found `{other}`"),
                );
            }
        },
        LaunchArg::I32 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::I32 | ScalarType::I64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `i32` literal"));
            }
        }
        LaunchArg::U32 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::U32 | ScalarType::U64 | ScalarType::I64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `u32` literal"));
            }
        }
        LaunchArg::I64 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::I64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `i64` literal"));
            }
        }
        LaunchArg::U64 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::U64)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `u64` literal"));
            }
        }
        LaunchArg::F32 { f32: v } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::F32)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `f32` literal"));
            } else if !v.is_finite() {
                report.push("E01_ARG_VALUE", aloc, "f32 launch argument must be finite");
            }
        }
        LaunchArg::U8 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::U8)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `u8` literal"));
            }
        }
        LaunchArg::I8 { .. } => {
            if !matches!(expected, ParamType::Scalar(ScalarType::I8)) {
                report.push("E01_LAUNCH_ARG_TYPE", aloc, format!("expected `{expected}`, found `i8` literal"));
            }
        }
        LaunchArg::Pack { .. } => {
            // Pack checks are handled directly in `verify_launch_args`.
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_launch_args(
    manifest: &Manifest,
    op: &OpSpec,
    lparams_opt: Option<&Vec<ParamType>>,
    when_opt: Option<&When>,
    largs: &[LaunchArg],
    is_builtin: bool,
    module_target: Option<ModuleTarget>,
    interval_env: &IntervalEnv<'_>,
    lloc: &str,
    used: &mut UsageTracker,
    used_scratches: &mut BTreeSet<String>,
    report: &mut VerifyReport,
) {
    // For module launches, resolve `expected_params = ml.params.as_deref().unwrap_or(&op.params)`
    // symmetrically; for builtin launches, arity/types come from the builtin contract
    // unless `b.params` is explicitly declared.
    let expected_params: Option<&[ParamType]> = if is_builtin {
        lparams_opt.map(Vec::as_slice)
    } else {
        Some(lparams_opt.map(Vec::as_slice).unwrap_or(&op.params))
    };

    if let Some(ep) = expected_params {
        if largs.len() != ep.len() {
            report.push(
                "E01_LAUNCH_ARITY",
                lloc,
                format!("launch specifies {} args but expects {} params", largs.len(), ep.len()),
            );
        }
    }

    let check_scratch_target = |sname: &str, aloc: &str, rep: &mut VerifyReport| {
        let Some(sspec) = op.scratch.get(sname) else {
            return;
        };
        match module_target {
            Some(ModuleTarget::CpuCabi) => {
                let is_host = sspec
                    .arena
                    .as_deref()
                    .and_then(|a| manifest.arenas.get(a))
                    .is_some_and(|a| matches!(a.tier(), ArenaTier::HostPinned | ArenaTier::HostMapped));
                if !is_host {
                    rep.push(
                        "E02_ARENA_ISOLATION",
                        aloc,
                        format!(
                            "cpu_cabi scratch `{sname}` must explicitly reside in `host_pinned` or `host_mapped` (found {:?})",
                            sspec.arena
                        ),
                    );
                }
            }
            Some(ModuleTarget::Cubin) => {
                if let Some(sa) = sspec.arena.as_deref() {
                    if arena_is_unpinned_host(manifest, sa) {
                        rep.push(
                            "E02_ARENA_ISOLATION",
                            aloc,
                            format!(
                                "GPU launch cannot access unpinned `pin_strategy: \"none\"` scratch `{sname}` in arena `{sa}`"
                            ),
                        );
                    }
                }
            }
            None => {}
        }
    };

    for (ai, arg) in largs.iter().enumerate() {
        let aloc = format!("{lloc}.args[{ai}]");
        match arg {
            LaunchArg::Param { param } => {
                if *param >= op.params.len() {
                    report.push(
                        "E01_PARAM_OOB",
                        &aloc,
                        format!("param index {param} out of range (op has {} params)", op.params.len()),
                    );
                }
            }
            LaunchArg::Scratch { scratch } => {
                if op.scratch.contains_key(scratch) {
                    used_scratches.insert(scratch.clone());
                    check_scratch_target(scratch, &aloc, report);
                } else {
                    report.push("E01_UNKNOWN_SCRATCH", &aloc, format!("unknown op scratch `{scratch}`"));
                }
            }
            LaunchArg::Var { var } => {
                if manifest.vars.contains_key(var) {
                    used.vars.insert(var.clone());
                } else {
                    report.push("E01_UNKNOWN_VAR", &aloc, format!("unknown var `{var}`"));
                }
            }
            LaunchArg::Calib { calib } => {
                if manifest.calib.contains_key(calib) {
                    used.calibs.insert(calib.clone());
                } else {
                    report.push("E01_UNKNOWN_CALIB", &aloc, format!("unknown calib `{calib}`"));
                }
            }
            LaunchArg::Constant { constant } => {
                if manifest.constants.contains_key(constant) {
                    used.constants.insert(constant.clone());
                } else {
                    report.push("E01_UNKNOWN_CONSTANT", &aloc, format!("unknown constant `{constant}`"));
                }
            }
            LaunchArg::Expr { expr } => {
                used.mark_expr(expr, manifest);
                if let Err(e) = expr.eval_interval(interval_env) {
                    report.push("E01_EXPR_EVAL", &aloc, format!("expr interval error: {e}"));
                }
            }
            LaunchArg::Pack { pack } => {
                if is_builtin {
                    report.push("E01_PACK_TYPE", &aloc, "builtin launches do not support `pack` arguments");
                } else {
                    match lparams_opt.and_then(|v| v.get(ai)) {
                        Some(ParamType::Bytes(n)) if *n == pack.size => {}
                        Some(ParamType::Bytes(n)) => report.push(
                            "E01_PACK_SIZE",
                            &aloc,
                            format!("pack size {} does not match launch param bytes<{n}>", pack.size),
                        ),
                        Some(other) => report.push(
                            "E01_PACK_TYPE",
                            &aloc,
                            format!("pack arg requires bytes<n> launch param, found `{other}`"),
                        ),
                        None if lparams_opt.is_none() => report.push(
                            "E01_PACK_PARAMS_REQUIRED",
                            &aloc,
                            format!(
                                "launch using `pack` must explicitly declare `params` with `bytes<{}>` at index {ai}",
                                pack.size
                            ),
                        ),
                        None => {}
                    }
                }
                if let Err(err) = PackPlan::from_launch_pack(pack, &op.params, manifest, when_opt) {
                    report.push("E01_PACK_INVALID", &aloc, err.to_string());
                }
                for field in &pack.fields {
                    match &field.src {
                        PackFieldSrc::Scratch(s) => {
                            if op.scratch.contains_key(s) {
                                used_scratches.insert(s.clone());
                                check_scratch_target(s, &aloc, report);
                            } else {
                                report.push(
                                    "E01_UNKNOWN_SCRATCH",
                                    &aloc,
                                    format!("pack references unknown op scratch `{s}`"),
                                );
                            }
                        }
                        PackFieldSrc::Var(v) => {
                            if manifest.vars.contains_key(v) {
                                used.vars.insert(v.clone());
                            } else {
                                report.push("E01_UNKNOWN_VAR", &aloc, format!("pack references unknown var `{v}`"));
                            }
                        }
                        PackFieldSrc::Calib(c) => {
                            if manifest.calib.contains_key(c) {
                                used.calibs.insert(c.clone());
                            } else {
                                report.push("E01_UNKNOWN_CALIB", &aloc, format!("pack references unknown calib `{c}`"));
                            }
                        }
                        PackFieldSrc::Constant(c) => {
                            if manifest.constants.contains_key(c) {
                                used.constants.insert(c.clone());
                            } else {
                                report.push(
                                    "E01_UNKNOWN_CONSTANT",
                                    &aloc,
                                    format!("pack references unknown constant `{c}`"),
                                );
                            }
                        }
                        PackFieldSrc::Expr(e) => {
                            used.mark_expr(e, manifest);
                            if let Err(err) = e.eval_interval(interval_env) {
                                report.push("E01_EXPR_EVAL", &aloc, format!("pack expr interval error: {err}"));
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if let Some(exp_param) = expected_params.and_then(|ep| ep.get(ai)) {
            verify_launch_arg_against_param(manifest, op, arg, exp_param, interval_env, &aloc, report);
        }
    }
}
