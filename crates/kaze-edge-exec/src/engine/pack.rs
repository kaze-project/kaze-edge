//! Call argument resolution, pack layout materialization, and worker argument compilation.

use super::*;

/// Evaluates grid, shared memory, and materialized `.cubin` kernel parameter buffers into reusable
/// caller-owned scratch vectors.
///
/// Enforces exact arity AND per-slot byte width against `expected_params = ml.params.unwrap_or(&op.params)`
/// on BOTH `ml.args: Some` and `ml.args: None` branches before returning, preventing any `unsafe`
/// OOB read in `cuLaunchKernel` or `cuGraphExecKernelNodeSetParams_v2`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_cubin_launch_params_into(
    manifest: &Manifest,
    mem: &dyn ExecMemory,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    call: &Call,
    ml: &ModuleLaunch,
    env: &EvalEnv<'_>,
    rvals_scratch: &mut Vec<RVal>,
    storage: &mut Vec<Vec<u8>>,
) -> Result<([u32; 3], u32), ExecError> {
    let grid = if let Some(g) = &ml.grid {
        let mut out = [1u32; 3];
        for (i, expr) in g.iter().enumerate() {
            let val = expr.eval(env).map_err(|e| ExecError::InvalidArg(format!("grid[{i}]: {e}")))?;
            out[i] = u32::try_from(val)
                .map_err(|_| ExecError::InvalidArg(format!("grid[{i}] value {val} exceeds u32::MAX")))?;
        }
        out
    } else {
        [1, 1, 1]
    };
    let smem = if let Some(sm) = &ml.shared_mem {
        let val = sm.eval(env).map_err(|e| ExecError::InvalidArg(format!("shared_mem: {e}")))?;
        u32::try_from(val).map_err(|_| ExecError::InvalidArg(format!("shared_mem value {val} exceeds u32::MAX")))?
    } else {
        0
    };

    rvals_scratch.clear();
    for (i, arg) in call.args.iter().enumerate() {
        let ptype = op.params.get(i);
        rvals_scratch.push(resolve_one_call_arg(manifest, mem, arg, ptype, env)?);
    }

    let expected_params = ml.params.as_deref().unwrap_or(&op.params);
    let expected_len = expected_params.len();
    if storage.len() != expected_len {
        storage.resize_with(expected_len, Vec::new);
    }

    if let Some(largs) = &ml.args {
        if largs.len() != expected_len {
            return Err(ExecError::InvalidArg(format!(
                "op `{op_name}` launch `{}::{}` provides {} launch args, but expected {} params",
                ml.module,
                ml.entry,
                largs.len(),
                expected_len
            )));
        }
        for (idx, (larg, expected_pt)) in largs.iter().zip(expected_params).enumerate() {
            materialize_launch_arg_into(
                manifest,
                op_scratches,
                op_name,
                op,
                ml.when.as_ref(),
                larg,
                expected_pt,
                rvals_scratch,
                env,
                false,
                &mut storage[idx],
            )?;
        }
    } else {
        if rvals_scratch.len() != expected_len {
            return Err(ExecError::InvalidArg(format!(
                "op `{op_name}` launch `{}::{}` has {} call args, but expected {} params",
                ml.module,
                ml.entry,
                rvals_scratch.len(),
                expected_len
            )));
        }
        for (idx, (rval, expected_pt)) in rvals_scratch.iter().zip(expected_params).enumerate() {
            let w = expected_pt.size_bytes() as usize;
            let slot = &mut storage[idx];
            if slot.len() != w {
                slot.resize(w, 0);
            }
            rval.write_bytes(w, false, slot)?;
        }
    }

    // Final fail-closed invariant check before any driver call reads `storage`.
    if storage.len() != expected_len {
        return Err(ExecError::InvalidArg(format!(
            "op `{op_name}` launch `{}::{}` materialized {} param slots, expected {expected_len}",
            ml.module,
            ml.entry,
            storage.len()
        )));
    }
    for (idx, (slot, expected_pt)) in storage.iter().zip(expected_params).enumerate() {
        let exp_bytes = expected_pt.size_bytes() as usize;
        if slot.len() != exp_bytes {
            return Err(ExecError::InvalidArg(format!(
                "op `{op_name}` launch `{}::{}` param[{idx}] width mismatch: materialized {} B, expected {exp_bytes} B",
                ml.module,
                ml.entry,
                slot.len()
            )));
        }
    }

    Ok((grid, smem))
}

pub(super) fn resolve_scalar_or_ptr_launch_arg_with(
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    larg: &LaunchArg,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
) -> Result<RVal, ExecError> {
    match larg {
        LaunchArg::Param { param } => call_rvals
            .get(*param)
            .copied()
            .ok_or_else(|| ExecError::InvalidArg(format!("op `{op_name}`: param {param} out of range"))),
        LaunchArg::Scratch { scratch } => {
            let sc = op_scratches
                .get(&(op_name.to_string(), scratch.clone()))
                .ok_or_else(|| ExecError::InvalidArg(format!("op `{op_name}`: unknown scratch `{scratch}`")))?;
            Ok(RVal::Ptr { dev_ptr: sc.dev_ptr, host_ptr: sc.host_ptr, bytes: sc.bytes, allow_null_dev_ptr: false })
        }
        LaunchArg::Var { var } => {
            let v = env.vars.get(var).copied().ok_or_else(|| ExecError::InvalidArg(format!("unknown var `{var}`")))?;
            Ok(RVal::U64(v))
        }
        LaunchArg::Calib { calib } => resolve_const_rval(
            env.calib.get(calib).copied().ok_or_else(|| ExecError::InvalidArg(format!("unknown calib `{calib}`")))?,
        ),
        LaunchArg::Constant { constant } => resolve_const_rval(
            env.constants
                .get(constant)
                .copied()
                .ok_or_else(|| ExecError::InvalidArg(format!("unknown constant `{constant}`")))?,
        ),
        LaunchArg::Expr { expr } => {
            Ok(RVal::U64(expr.eval(env).map_err(|e| ExecError::InvalidArg(format!("expr eval: {e}")))?))
        }
        LaunchArg::I32 { i32: v } => Ok(RVal::I32(*v)),
        LaunchArg::U32 { u32: v } => Ok(RVal::U32(*v)),
        LaunchArg::I64 { i64: v } => Ok(RVal::I64(*v)),
        LaunchArg::U64 { u64: v } => Ok(RVal::U64(*v)),
        LaunchArg::F32 { f32: v } => Ok(RVal::F32(*v)),
        LaunchArg::U8 { u8: v } => Ok(RVal::U8(*v)),
        LaunchArg::I8 { i8: v } => Ok(RVal::I8(*v)),
        LaunchArg::Pack { .. } => {
            Err(ExecError::InvalidArg(format!("op `{op_name}`: pack arg not valid for builtin scalar/ptr op")))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_launch_arg_into(
    manifest: &Manifest,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    when: Option<&When>,
    larg: &LaunchArg,
    expected_pt: &ParamType,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
    use_host_ptr: bool,
    dst: &mut Vec<u8>,
) -> Result<(), ExecError> {
    if let LaunchArg::Pack { pack } = larg {
        return materialize_pack_into(
            manifest,
            op_scratches,
            op_name,
            op,
            when,
            pack,
            call_rvals,
            env,
            use_host_ptr,
            dst,
        );
    }
    let rval = resolve_scalar_or_ptr_launch_arg_with(op_scratches, op_name, larg, call_rvals, env)?;
    let width = expected_pt.size_bytes() as usize;
    if dst.len() != width {
        dst.resize(width, 0);
    }
    rval.write_bytes(width, use_host_ptr, dst)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_pack_into(
    manifest: &Manifest,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    when: Option<&When>,
    pack: &Pack,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
    use_host_ptr: bool,
    img: &mut Vec<u8>,
) -> Result<(), ExecError> {
    let plan = PackPlan::from_launch_pack(pack, &op.params, manifest, when)
        .map_err(|e| ExecError::InvalidArg(format!("op `{op_name}` pack plan error: {e}")))?;
    let need = plan.size as usize;
    if img.len() != need {
        img.resize(need, 0);
    }
    img.fill(0);
    for field in &plan.fields {
        let at = field.offset as usize;
        let w = field.width as usize;
        let rval = match &field.src {
            PackFieldSrc::Param(pidx) => call_rvals
                .get(*pidx)
                .copied()
                .ok_or_else(|| ExecError::InvalidArg(format!("pack param {pidx} out of range")))?,
            PackFieldSrc::Scratch(sname) => {
                let sc = op_scratches.get(&(op_name.to_string(), sname.clone())).ok_or_else(|| {
                    ExecError::InvalidArg(format!("op `{op_name}`: unknown scratch `{sname}` in pack"))
                })?;
                RVal::Ptr { dev_ptr: sc.dev_ptr, host_ptr: sc.host_ptr, bytes: sc.bytes, allow_null_dev_ptr: false }
            }
            PackFieldSrc::Var(v) => {
                let val = env
                    .vars
                    .get(v)
                    .copied()
                    .ok_or_else(|| ExecError::InvalidArg(format!("unknown var `{v}` in pack")))?;
                RVal::U64(val)
            }
            PackFieldSrc::Calib(c) => {
                let cv = env
                    .calib
                    .get(c)
                    .copied()
                    .ok_or_else(|| ExecError::InvalidArg(format!("unknown calib `{c}` in pack")))?;
                resolve_const_rval(cv)?
            }
            PackFieldSrc::Constant(c) => {
                let cv = env
                    .constants
                    .get(c)
                    .copied()
                    .ok_or_else(|| ExecError::InvalidArg(format!("unknown constant `{c}` in pack")))?;
                resolve_const_rval(cv)?
            }
            PackFieldSrc::Expr(e) => {
                let val = e.eval(env).map_err(|err| ExecError::InvalidArg(format!("pack expr eval: {err}")))?;
                RVal::U64(val)
            }
            PackFieldSrc::I32(v) => RVal::I32(*v),
            PackFieldSrc::U32(v) => RVal::U32(*v),
            PackFieldSrc::I64(v) => RVal::I64(*v),
            PackFieldSrc::U64(v) => RVal::U64(*v),
            PackFieldSrc::F32(v) => RVal::F32(*v),
            PackFieldSrc::U8(v) => RVal::U8(*v),
            PackFieldSrc::I8(v) => RVal::I8(*v),
        };
        let dst = checked_pack_slice(img, at, w)?;
        rval.write_bytes(w, use_host_ptr, dst)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_pack_with(
    manifest: &Manifest,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    when: Option<&When>,
    pack: &Pack,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
    use_host_ptr: bool,
) -> Result<Vec<u8>, ExecError> {
    let mut img = Vec::new();
    materialize_pack_into(manifest, op_scratches, op_name, op, when, pack, call_rvals, env, use_host_ptr, &mut img)?;
    Ok(img)
}

pub(super) fn calib_name_for_role<'a>(
    manifest: &'a Manifest,
    protocol: Option<&'a Protocol>,
    role: CalibRole,
) -> Option<&'a str> {
    if let Some(proto) = protocol {
        return proto.calib_name(role);
    }
    manifest.calib.iter().find(|(_, spec)| spec.role == Some(role)).map(|(name, _)| name.as_str())
}

pub(super) fn resolve_const_rval(cv: ConstValue) -> Result<RVal, ExecError> {
    match cv {
        ConstValue::Uint(v) => Ok(RVal::U64(v)),
        ConstValue::Int(v) => Ok(RVal::I64(v)),
        ConstValue::Float(v) => Ok(RVal::F32(v as f32)),
    }
}

pub(super) fn is_lazy_pinnable_paged_backing(manifest: &Manifest, state_name: &str) -> bool {
    let Some(sspec) = manifest.states.get(state_name) else {
        return false;
    };
    if !matches!(sspec, StateSpec::PagedTokens { .. }) {
        return false;
    }
    sspec.backing_arena().is_some_and(|ba| {
        matches!(manifest.arenas.get(ba), Some(Arena::HostPinned { pin_strategy: PinStrategy::PinAfterFill, .. }))
    })
}

pub(super) fn program_uses_state_backing_in_builtin(
    manifest: &Manifest,
    prog: &ProgramSpec,
    state_name: &str,
    sspec: &StateSpec,
) -> bool {
    let Some(ba) = sspec.backing_arena() else {
        return false;
    };
    for call in &prog.calls {
        let Some(op) = manifest.ops.get(&call.op) else {
            continue;
        };
        let has_builtin = op.implementation.launches.iter().any(|l| matches!(l, Launch::Builtin(_)));
        if !has_builtin {
            continue;
        }
        for (i, arg) in call.args.iter().enumerate() {
            if let CallArg::State { state, .. } = arg {
                if state == state_name {
                    if let Some(ParamType::State { arena: Some(req), .. }) = op.params.get(i) {
                        if !arena_matches_constraint(manifest, sspec.arena(), req)
                            && arena_matches_constraint(manifest, ba, req)
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Returns `true` when a `CallArg::State` bound to `ptype` routes to the state's host
/// `backing_arena` rather than its primary VRAM arena.
pub(super) fn state_arg_uses_backing(manifest: &Manifest, state: &str, ptype: Option<&ParamType>) -> bool {
    match (ptype, manifest.states.get(state)) {
        (Some(ParamType::State { arena: Some(req), .. }), Some(sspec)) => sspec.backing_arena().is_some_and(|ba| {
            !arena_matches_constraint(manifest, sspec.arena(), req) && arena_matches_constraint(manifest, ba, req)
        }),
        _ => false,
    }
}

/// Collects the maximum non-zero byte offset (`offset > 0`) for every primary
/// `CallArg::State { state, offset }` executed during capture of `prog` under `vars`
/// (skipping launches disabled by `when` guards and excluding host `backing_arena` bindings).
pub(super) fn collect_captured_state_nonzero_offsets(
    manifest: &Manifest,
    prog: &ProgramSpec,
    vars: &BTreeMap<String, u64>,
) -> BTreeMap<String, u64> {
    let mut max_offsets: BTreeMap<String, u64> = BTreeMap::new();
    for call in &prog.calls {
        let Some(op) = manifest.ops.get(&call.op) else {
            continue;
        };
        let any_active_launch = op
            .implementation
            .launches
            .iter()
            .any(|l| l.when().is_none_or(|w| w.holds(vars.get(&w.var).copied().unwrap_or(0))));
        if !any_active_launch {
            continue;
        }
        for (i, arg) in call.args.iter().enumerate() {
            if let CallArg::State { state, offset } = arg {
                if *offset > 0 && !state_arg_uses_backing(manifest, state, op.params.get(i)) {
                    let entry = max_offsets.entry(state.clone()).or_insert(0);
                    if *offset > *entry {
                        *entry = *offset;
                    }
                }
            }
        }
    }
    max_offsets
}

pub(super) fn resolve_one_call_arg(
    manifest: &Manifest,
    mem: &dyn ExecMemory,
    arg: &CallArg,
    ptype: Option<&ParamType>,
    env: &EvalEnv<'_>,
) -> Result<RVal, ExecError> {
    match arg {
        CallArg::Buf { buf, offset } => {
            let addr = mem.buffer(buf).ok_or_else(|| ExecError::InvalidArg(format!("unknown buffer `{buf}`")))?;
            if *offset > addr.bytes {
                return Err(ExecError::InvalidArg(format!(
                    "buffer `{buf}` offset {offset} exceeds size {}",
                    addr.bytes
                )));
            }
            let off_usize = usize::try_from(*offset)
                .map_err(|_| ExecError::InvalidArg(format!("buffer `{buf}` offset {offset} exceeds usize")))?;
            // SAFETY: `*offset <= addr.bytes` was verified above, so `p.add(off_usize)` stays within allocation bounds.
            let host_ptr = addr.host_ptr.map(|p| unsafe { p.add(off_usize) });
            let dev_ptr = if addr.dev_ptr != 0 {
                addr.dev_ptr
                    .checked_add(*offset)
                    .ok_or_else(|| ExecError::InvalidArg(format!("buffer `{buf}` dev_ptr + {offset} overflows u64")))?
            } else {
                0
            };
            Ok(RVal::Ptr { dev_ptr, host_ptr, bytes: addr.bytes - *offset, allow_null_dev_ptr: false })
        }
        CallArg::State { state, offset } => {
            let st = mem.state(state).ok_or_else(|| ExecError::InvalidArg(format!("unknown state `{state}`")))?;
            // Route to the state's host backing arena when the param explicitly constrains `@<arena_or_tier>`
            // to a target that does NOT match the state's primary arena but DOES match `backing_arena` by name or tier.
            let use_backing = state_arg_uses_backing(manifest, state, ptype);
            if use_backing {
                let base_host_ptr = st.backing_host_ptr.filter(|p| !p.is_null()).ok_or_else(|| {
                    ExecError::InvalidArg(format!(
                        "state `{state}` selected backing arena, but backing_host_ptr is absent"
                    ))
                })?;
                if *offset > st.backing_bytes {
                    return Err(ExecError::InvalidArg(format!(
                        "state `{state}` backing offset {offset} exceeds backing_bytes {}",
                        st.backing_bytes
                    )));
                }
                let off_usize = usize::try_from(*offset)
                    .map_err(|_| ExecError::InvalidArg(format!("state `{state}` offset {offset} exceeds usize")))?;
                // SAFETY: `*offset <= st.backing_bytes` was verified above and `base_host_ptr` is non-null.
                let host_ptr = Some(unsafe { base_host_ptr.add(off_usize) });
                let dev_ptr = if st.backing_dev_ptr != 0 {
                    st.backing_dev_ptr.checked_add(*offset).ok_or_else(|| {
                        ExecError::InvalidArg(format!("state `{state}` backing_dev_ptr + {offset} overflows u64"))
                    })?
                } else {
                    0
                };
                let allow_null_dev_ptr =
                    dev_ptr == 0 && st.active_bytes > 0 && is_lazy_pinnable_paged_backing(manifest, state);
                Ok(RVal::Ptr { dev_ptr, host_ptr, bytes: st.backing_bytes - *offset, allow_null_dev_ptr })
            } else {
                if *offset > st.active_bytes || (st.active_bytes > 0 && *offset >= st.active_bytes) {
                    return Err(ExecError::InvalidArg(format!(
                        "state `{state}` offset {offset} out of bounds for active_bytes {}",
                        st.active_bytes
                    )));
                }
                let dev_ptr = st.base_dev_ptr.checked_add(*offset).ok_or_else(|| {
                    ExecError::InvalidArg(format!("state `{state}` base_dev_ptr + {offset} overflows u64"))
                })?;
                // Primary state storage resides in GPU VRAM: never leak `backing_host_ptr` here!
                Ok(RVal::Ptr {
                    dev_ptr,
                    host_ptr: None,
                    bytes: st.active_bytes.saturating_sub(*offset),
                    allow_null_dev_ptr: false,
                })
            }
        }
        CallArg::Var { var } => {
            let v = env.vars.get(var).copied().ok_or_else(|| ExecError::InvalidArg(format!("unknown var `{var}`")))?;
            Ok(coerce_u64_to_param(v, ptype))
        }
        CallArg::Calib { calib } => {
            let cv = env
                .calib
                .get(calib)
                .copied()
                .ok_or_else(|| ExecError::InvalidArg(format!("unknown calib `{calib}`")))?;
            resolve_const_rval(cv)
        }
        CallArg::Constant { constant } => {
            let cv = env
                .constants
                .get(constant)
                .copied()
                .ok_or_else(|| ExecError::InvalidArg(format!("unknown constant `{constant}`")))?;
            resolve_const_rval(cv)
        }
        CallArg::Expr { expr } => {
            let v = expr.eval(env).map_err(|e| ExecError::InvalidArg(format!("call expr eval: {e}")))?;
            Ok(coerce_u64_to_param(v, ptype))
        }
        CallArg::I32 { i32: v } => Ok(RVal::I32(*v)),
        CallArg::U32 { u32: v } => Ok(RVal::U32(*v)),
        CallArg::I64 { i64: v } => Ok(RVal::I64(*v)),
        CallArg::U64 { u64: v } => Ok(RVal::U64(*v)),
        CallArg::F32 { f32: v } => Ok(RVal::F32(*v)),
        CallArg::U8 { u8: v } => Ok(RVal::U8(*v)),
        CallArg::I8 { i8: v } => Ok(RVal::I8(*v)),
    }
}

pub(super) fn coerce_u64_to_param(v: u64, ptype: Option<&ParamType>) -> RVal {
    match ptype {
        Some(ParamType::Scalar(ScalarType::I32)) => RVal::I32(v as i32),
        Some(ParamType::Scalar(ScalarType::U32)) => RVal::U32(v as u32),
        Some(ParamType::Scalar(ScalarType::I64)) => RVal::I64(v as i64),
        Some(ParamType::Scalar(ScalarType::U8)) => RVal::U8(v as u8),
        Some(ParamType::Scalar(ScalarType::I8)) => RVal::I8(v as i8),
        _ => RVal::U64(v),
    }
}

pub(super) fn pack_rvals_c_struct(
    rvals: &[RVal],
    params: &[ParamType],
    use_host_ptr: bool,
) -> Result<AlignedPackBuf, ExecError> {
    let mut buf = AlignedPackBuf::default();
    let mut max_align = 1usize;
    for (rv, pt) in rvals.iter().zip(params) {
        let sz = pt.size_bytes() as usize;
        let align = sz.clamp(1, 8);
        max_align = max_align.max(align);
        let pad = (align - (buf.len() % align)) % align;
        buf.resize_zeroed(buf.len() + pad);
        let start = buf.len();
        buf.resize_zeroed(start + sz);
        rv.write_bytes(sz, use_host_ptr, &mut buf.as_bytes_mut()[start..start + sz])?;
    }
    let tail_pad = (max_align - (buf.len() % max_align)) % max_align;
    buf.resize_zeroed(buf.len() + tail_pad);
    Ok(buf)
}

pub(super) fn checked_pack_slice(buf: &mut [u8], at: usize, w: usize) -> Result<&mut [u8], ExecError> {
    let end = at
        .checked_add(w)
        .ok_or_else(|| ExecError::InvalidArg(format!("worker pack field offset {at} + width {w} overflows usize")))?;
    if end > buf.len() {
        return Err(ExecError::InvalidArg(format!("worker pack field [{at}, {end}) exceeds pack size {}", buf.len())));
    }
    Ok(&mut buf[at..end])
}

pub(super) fn compile_worker_pack_template(
    manifest: &Manifest,
    resolved_calib: &BTreeMap<String, ConstValue>,
    mem: &dyn ExecMemory,
    worker: &WorkerSpec,
    op: &OpSpec,
    ml: &ModuleLaunch,
) -> Result<CpuPackTemplate, ExecError> {
    let empty_vars = BTreeMap::new();
    let env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: resolved_calib };

    // Resolve each WorkerArg to either Some(RVal) or None (for WatchValue).
    let mut resolved_args: Vec<Option<RVal>> = Vec::with_capacity(worker.args.len());
    for (i, warg) in worker.args.iter().enumerate() {
        let ptype = op.params.get(i);
        match warg {
            WorkerArg::WatchValue { watch_value: true } => resolved_args.push(None),
            WorkerArg::WatchValue { watch_value: false } => resolved_args.push(Some(RVal::U64(0))),
            WorkerArg::Call(carg) => {
                resolved_args.push(Some(resolve_one_call_arg(manifest, mem, carg, ptype, &env)?));
            }
        }
    }

    // Case A: explicit Pack in `launch.args` (fail closed on any other launch.args for cpu_cabi)
    match ml.args.as_deref() {
        Some([LaunchArg::Pack { pack }]) => {
            let plan = PackPlan::from_launch_pack(pack, &op.params, manifest, ml.when.as_ref())
                .map_err(|e| ExecError::InvalidArg(format!("worker `{}` pack plan error: {e}", worker.op)))?;
            let mut bytes = AlignedPackBuf::zeroed(plan.size as usize);
            let mut patches = Vec::new();
            for field in &plan.fields {
                let at = field.offset as usize;
                let w = field.width as usize;
                let dst = checked_pack_slice(bytes.as_bytes_mut(), at, w)?;
                match &field.src {
                    PackFieldSrc::Param(pidx) => match resolved_args.get(*pidx).copied().flatten() {
                        Some(rv) => {
                            rv.write_bytes(w, true, dst)?;
                        }
                        None => {
                            // This field receives `watch_value` on every doorbell firing!
                            patches.push((at, w));
                        }
                    },
                    PackFieldSrc::Calib(c) => {
                        let cv = env
                            .calib
                            .get(c)
                            .copied()
                            .ok_or_else(|| ExecError::InvalidArg(format!("unknown calib `{c}` in worker pack")))?;
                        resolve_const_rval(cv)?.write_bytes(w, true, dst)?;
                    }
                    PackFieldSrc::Constant(c) => {
                        let cv =
                            env.constants.get(c).copied().ok_or_else(|| {
                                ExecError::InvalidArg(format!("unknown constant `{c}` in worker pack"))
                            })?;
                        resolve_const_rval(cv)?.write_bytes(w, true, dst)?;
                    }
                    PackFieldSrc::Expr(e) => {
                        let val =
                            e.eval(&env).map_err(|err| ExecError::InvalidArg(format!("worker pack expr: {err}")))?;
                        RVal::U64(val).write_bytes(w, true, dst)?;
                    }
                    PackFieldSrc::I32(v) => RVal::I32(*v).write_bytes(w, true, dst)?,
                    PackFieldSrc::U32(v) => RVal::U32(*v).write_bytes(w, true, dst)?,
                    PackFieldSrc::I64(v) => RVal::I64(*v).write_bytes(w, true, dst)?,
                    PackFieldSrc::U64(v) => RVal::U64(*v).write_bytes(w, true, dst)?,
                    PackFieldSrc::F32(v) => RVal::F32(*v).write_bytes(w, true, dst)?,
                    PackFieldSrc::U8(v) => RVal::U8(*v).write_bytes(w, true, dst)?,
                    PackFieldSrc::I8(v) => RVal::I8(*v).write_bytes(w, true, dst)?,
                    other => {
                        return Err(ExecError::InvalidArg(format!("unsupported field {other:?} in cpu worker pack")));
                    }
                }
            }
            return Ok(CpuPackTemplate { bytes, watch_value_patches: patches });
        }
        Some(_) => {
            return Err(ExecError::InvalidArg(format!(
                "cpu worker op `{}` launch args must be omitted or a single `pack` object",
                worker.op
            )));
        }
        None => {}
    }

    // Case B: automatic C-struct alignment over `op.params`
    let mut bytes = AlignedPackBuf::default();
    let mut patches = Vec::new();
    let mut max_align = 1usize;
    for (pidx, pt) in op.params.iter().enumerate() {
        let sz = pt.size_bytes() as usize;
        let align = sz.clamp(1, 8);
        max_align = max_align.max(align);
        let pad = (align - (bytes.len() % align)) % align;
        bytes.resize_zeroed(bytes.len() + pad);
        let start = bytes.len();
        bytes.resize_zeroed(start + sz);
        match resolved_args.get(pidx).copied().flatten() {
            Some(rv) => {
                rv.write_bytes(sz, true, &mut bytes.as_bytes_mut()[start..start + sz])?;
            }
            None => {
                patches.push((start, sz));
            }
        }
    }
    let tail_pad = (max_align - (bytes.len() % max_align)) % max_align;
    bytes.resize_zeroed(bytes.len() + tail_pad);
    Ok(CpuPackTemplate { bytes, watch_value_patches: patches })
}

pub(super) fn resolve_dma_endpoint(
    wname: &str,
    arg_idx: usize,
    warg: &WorkerArg,
    mem: &dyn ExecMemory,
    require_pinned_host: bool,
    state_active_bytes: &BTreeMap<String, Arc<AtomicU64>>,
) -> Result<DmaEndpoint, ExecError> {
    match warg {
        WorkerArg::Call(CallArg::Buf { buf, offset }) => {
            let addr = mem
                .buffer(buf)
                .ok_or_else(|| ExecError::Worker(format!("worker `{wname}` arg[{arg_idx}] unknown buf `{buf}`")))?;
            if *offset > addr.bytes {
                return Err(ExecError::Worker(format!(
                    "worker `{wname}` buf `{buf}` offset {offset} > {} B",
                    addr.bytes
                )));
            }
            let off_usize = usize::try_from(*offset).map_err(|_| {
                ExecError::Worker(format!("worker `{wname}` buf `{buf}` offset {offset} exceeds usize"))
            })?;
            // SAFETY: `*offset <= addr.bytes` was verified above, so `p.add(off_usize)` stays within allocation bounds.
            let host_ptr = addr.host_ptr.map(|p| unsafe { p.add(off_usize) } as usize);
            let dev_ptr = if addr.dev_ptr != 0 {
                addr.dev_ptr.checked_add(*offset).ok_or_else(|| {
                    ExecError::Worker(format!("worker `{wname}` buf `{buf}` dev_ptr + {offset} overflows u64"))
                })?
            } else {
                0
            };
            if host_ptr.is_none() && dev_ptr == 0 {
                return Err(ExecError::Worker(format!(
                    "worker `{wname}` arg[{arg_idx}] buf `{buf}` has neither host_ptr nor non-zero dev_ptr"
                )));
            }
            if require_pinned_host && host_ptr.is_some() && dev_ptr == 0 {
                return Err(ExecError::Worker(format!(
                    "dma worker `{wname}` arg[{arg_idx}] host buf `{buf}` is unpinned/unregistered (dev_ptr == 0); DMA requires pinned/mapped host memory"
                )));
            }
            Ok(DmaEndpoint {
                name: buf.clone(),
                is_state: false,
                is_host: host_ptr.is_some(),
                host_ptr,
                dev_ptr,
                offset: *offset,
                base_bytes: addr.bytes - *offset,
                live_state_bytes: None,
            })
        }
        WorkerArg::Call(CallArg::State { state, offset }) => {
            let st = mem
                .state(state)
                .ok_or_else(|| ExecError::Worker(format!("worker `{wname}` arg[{arg_idx}] unknown state `{state}`")))?;
            if st.base_dev_ptr == 0 {
                return Err(ExecError::Worker(format!(
                    "worker `{wname}` arg[{arg_idx}] state `{state}` has null base_dev_ptr"
                )));
            }
            if *offset > st.reserved_bytes {
                return Err(ExecError::Worker(format!(
                    "worker `{wname}` state `{state}` offset {offset} > reserved_bytes {}",
                    st.reserved_bytes
                )));
            }
            let dev_ptr = st.base_dev_ptr.checked_add(*offset).ok_or_else(|| {
                ExecError::Worker(format!("worker `{wname}` state `{state}` base_dev_ptr + {offset} overflows u64"))
            })?;
            Ok(DmaEndpoint {
                name: state.clone(),
                is_state: true,
                is_host: false,
                host_ptr: None,
                dev_ptr,
                offset: *offset,
                base_bytes: st.active_bytes.saturating_sub(*offset),
                live_state_bytes: state_active_bytes.get(state).cloned(),
            })
        }
        other => Err(ExecError::Worker(format!("worker `{wname}` arg[{arg_idx}] must be buf or state, got {other:?}"))),
    }
}

pub(super) fn eval_worker_scalar(warg: &WorkerArg, env: &EvalEnv<'_>) -> Option<u64> {
    match warg {
        WorkerArg::Call(CallArg::U64 { u64: v }) => Some(*v),
        WorkerArg::Call(CallArg::I64 { i64: v }) => (*v >= 0).then_some(*v as u64),
        WorkerArg::Call(CallArg::U32 { u32: v }) => Some(*v as u64),
        WorkerArg::Call(CallArg::I32 { i32: v }) => (*v >= 0).then_some(*v as u64),
        WorkerArg::Call(CallArg::Constant { constant }) => env.constants.get(constant).and_then(|c| c.as_u64()),
        WorkerArg::Call(CallArg::Calib { calib }) => env.calib.get(calib).and_then(|c| c.as_u64()),
        WorkerArg::Call(CallArg::Expr { expr }) => expr.eval(env).ok(),
        _ => None,
    }
}

pub(super) fn infer_buffer_row_bytes(manifest: &Manifest, buf_name: &str, env: &EvalEnv<'_>) -> usize {
    let Some(spec) = manifest.buffers.get(buf_name) else {
        return 0;
    };
    if spec.shape.len() < 2 {
        return 0;
    }
    resolve_shape_bytes(spec.dtype, &spec.shape[1..], env).ok().and_then(|b| usize::try_from(b).ok()).unwrap_or(0)
}
