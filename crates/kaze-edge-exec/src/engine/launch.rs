//! Eager/graph kernel launches, memops, cuBLASLt GEMMs, peer copies, and direct CPU calls.

use super::*;

impl Engine {
    /// Enqueues an eager program onto lane streams (across primary and secondary GPUs when present)
    /// without performing the final `stream0` sync; returns an RAII [`EagerEventsGuard`] so callers
    /// record `step_timer.end` BEFORE a single `cuStreamSynchronize(stream0)`.
    pub(super) fn issue_program_eager(
        &mut self,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
        eager_hook: &mut Option<EagerHook<'_>>,
        armed_guard: &mut ArmedWorkersGuard,
        record_wait_timers: bool,
    ) -> Result<EagerEventsGuard, ExecError> {
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;
        let call_devs = self.plan_program_call_devices(prog);
        let events = if self.secondary_devices.is_empty() {
            ProgramEvents::create_single_device(drv, prog, self.primary_device)?
        } else {
            ProgramEvents::create_multi_device(drv, prog, self.primary_device, &call_devs, &self.secondary_devices)?
        };
        let mut side_streams = Vec::with_capacity(events.used_side_streams.len());
        for &(dev_id, lane) in &events.used_side_streams {
            side_streams.push(self.device_lane_stream(dev_id, lane)?);
        }
        let mut eager_guard = EagerEventsGuard::new(drv, stream0, side_streams, events);

        let used_side = eager_guard.events.as_ref().expect("events present").used_side_streams.clone();
        if !used_side.is_empty() {
            let fork_ev = eager_guard.events.as_ref().expect("events present").fork_ev;
            // SAFETY: `fork_ev` and `stream0` are valid handles on the primary context.
            let rc = unsafe { (drv.cuEventRecord)(fork_ev, stream0) };
            drv.check(rc, "cuEventRecord(fork)")?;
            for &(dev_id, lane) in &used_side {
                let (sec_ctx, s) = self.device_lane_stream(dev_id, lane)?;
                let _g = bind_device_ctx(&self.ctx, sec_ctx.as_ref())?;
                // SAFETY: `s` is valid on its owning context and `fork_ev` is a live CUDA event.
                let rc = unsafe { (drv.cuStreamWaitEvent)(s, fork_ev, 0) };
                drv.check(rc, "cuStreamWaitEvent(fork)")?;
            }
        }

        for (cidx, call) in prog.calls.iter().enumerate() {
            let lane = call.lane as usize;
            let (exec_dev, signal_dev) = call_devs[cidx];
            let (exec_ctx_opt, exec_stream) = self.device_lane_stream(exec_dev, lane)?;

            for &dep_idx in &call.after {
                let dep_lane = prog.calls[dep_idx].lane as usize;
                let (_, dep_signal_dev) = call_devs[dep_idx];
                if dep_lane != lane || dep_signal_dev != exec_dev {
                    let (_, ev) = eager_guard.events.as_ref().expect("events present").call_events[&dep_idx];
                    let _g = bind_device_ctx(&self.ctx, exec_ctx_opt.as_ref())?;
                    // SAFETY: `exec_stream` is valid on `exec_dev` and `ev` is a live CUDA event.
                    let rc = unsafe { (drv.cuStreamWaitEvent)(exec_stream, ev, 0) };
                    drv.check(rc, "cuStreamWaitEvent(after)")?;
                }
            }

            {
                let extra_events = &mut eager_guard.events.as_mut().expect("events present").extra_events;
                self.issue_call(
                    call,
                    exec_dev,
                    vars,
                    false,
                    None,
                    Some(armed_guard),
                    record_wait_timers,
                    Some(extra_events),
                )?;
            }

            if let Some(&(_, ev)) = eager_guard.events.as_ref().expect("events present").call_events.get(&cidx) {
                let (sig_ctx_opt, sig_stream) = self.device_lane_stream(signal_dev, lane)?;
                let _g = bind_device_ctx(&self.ctx, sig_ctx_opt.as_ref())?;
                // SAFETY: `ev` was created on `signal_dev` and `sig_stream` belongs to `signal_dev`.
                let rc = unsafe { (drv.cuEventRecord)(ev, sig_stream) };
                drv.check(rc, "cuEventRecord(call)")?;
            }

            if let Some(hook) = eager_hook.as_deref_mut() {
                // Synchronize primary lane 0 and all active side streams (across all devices) before
                // invoking the hook so multi-lane / multi-GPU buffer snapshots are never racy.
                // SAFETY: `stream0` is a live stream on primary context.
                let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
                drv.check(rc, "cuStreamSynchronize(hook lane 0)")?;
                for &(dev_id, side_lane) in &used_side {
                    let (sec_ctx, s) = self.device_lane_stream(dev_id, side_lane)?;
                    let _g = bind_device_ctx(&self.ctx, sec_ctx.as_ref())?;
                    // SAFETY: `s` is a live stream on its owning context.
                    let rc = unsafe { (drv.cuStreamSynchronize)(s) };
                    drv.check(rc, &format!("cuStreamSynchronize(hook dev {dev_id} lane {side_lane})"))?;
                }
                let label = call.label.as_deref().unwrap_or(&call.op);
                hook(cidx, label, &mut self.memory)?;
            }
        }

        for &(dev_id, lane) in &used_side {
            let (_, ev) = eager_guard.events.as_ref().expect("events present").join_events[&(dev_id, lane)];
            let (sec_ctx, s) = self.device_lane_stream(dev_id, lane)?;
            {
                let _g = bind_device_ctx(&self.ctx, sec_ctx.as_ref())?;
                // SAFETY: `ev` was created on `dev_id` and `s` belongs to `dev_id`.
                let rc = unsafe { (drv.cuEventRecord)(ev, s) };
                drv.check(rc, "cuEventRecord(join)")?;
            }
            // SAFETY: `stream0` belongs to primary context (now current) and `ev` is a live event.
            let rc = unsafe { (drv.cuStreamWaitEvent)(stream0, ev, 0) };
            drv.check(rc, "cuStreamWaitEvent(join)")?;
        }
        Ok(eager_guard)
    }

    /// Issues all active launches of one `Call` onto its target device and lane stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_call(
        &mut self,
        call: &Call,
        target_dev: u32,
        vars: &BTreeMap<String, u64>,
        capturing: bool,
        mut update_tracker: Option<&mut GraphUpdateTracker<'_>>,
        mut armed_guard: Option<&mut ArmedWorkersGuard>,
        record_wait_timers: bool,
        mut extra_events: Option<&mut Vec<(Option<Arc<CudaContext>>, CUevent)>>,
    ) -> Result<(), ExecError> {
        let op = self
            .ops
            .get(&call.op)
            .cloned()
            .ok_or_else(|| ExecError::InvalidArg(format!("unknown op `{}`", call.op)))?;

        let drv = self.ctx.driver();
        let lane = call.lane as usize;
        let is_primary = target_dev == self.primary_device;

        for (lidx, launch) in op.implementation.launches.iter().enumerate() {
            // Check optional `when` guard (and record its captured state on `update_on` calls).
            let when = match launch {
                Launch::Module(m) => m.when.as_ref(),
                Launch::Builtin(b) => b.when.as_ref(),
            };
            if let Some(w) = when {
                let val = vars.get(&w.var).copied().unwrap_or(0);
                let active = w.holds(val);
                if let Some(ref mut tracker) = update_tracker {
                    tracker.when_guards.push((tracker.call_idx, lidx, active));
                }
                if !active {
                    continue;
                }
            }

            match launch {
                Launch::Module(ml) => {
                    let target = self
                        .verified
                        .manifest()
                        .modules
                        .get(&ml.module)
                        .ok_or_else(|| ExecError::Module(format!("unknown module `{}`", ml.module)))?
                        .target;
                    match target {
                        ModuleTarget::Cubin => {
                            let (grid, smem, mut storage) =
                                self.prepare_cubin_launch_params(&call.op, &op, call, ml, vars)?;
                            let block = ml.block.unwrap_or([1, 1, 1]);
                            let (_dev_guard, stream, func) = if is_primary {
                                let func = self.modules.get_cubin_func(&ml.module, &ml.entry)?;
                                // SAFETY: `func` was retrieved from loaded module `ml.module` on the active context.
                                unsafe {
                                    self.modules.ensure_cubin_shared_mem(&ml.module, func, smem)?;
                                }
                                (None, self.lanes[lane].stream, func)
                            } else {
                                let sec = self.secondary_devices.get_mut(&target_dev).ok_or_else(|| {
                                    ExecError::InvalidArg(format!(
                                        "CUDA device {target_dev} is not provisioned in Engine"
                                    ))
                                })?;
                                let g = sec.ctx.make_current_guard()?;
                                let func = sec.modules.get_cubin_func(&ml.module, &ml.entry)?;
                                // SAFETY: `func` was retrieved from loaded module `ml.module` on `sec.ctx`.
                                unsafe {
                                    sec.modules.ensure_cubin_shared_mem(&ml.module, func, smem)?;
                                }
                                (Some(g), sec.lanes[lane].stream, func)
                            };

                            // Snapshot existing graph nodes immediately before THIS single `.cubin` launch
                            // so non-deterministic `cuGraphGetNodes` order or cuBLASLt kernel nodes can
                            // never be mis-zipped onto `UpdatableNode`.
                            if let Some(ref mut tracker) = update_tracker {
                                let cap_graph = get_capturing_graph(drv, tracker.stream0)?;
                                for n in list_graph_nodes(drv, cap_graph)? {
                                    tracker.seen_nodes.insert(n as usize);
                                }
                            }

                            let mut ptrs: Vec<*mut c_void> =
                                storage.iter_mut().map(|b| b.as_mut_ptr() as *mut c_void).collect();
                            // SAFETY: `func` ABI was verified by `ModuleRegistry::load_and_verify_for_arch`,
                            // `prepare_cubin_launch_params` enforced exact arity + per-slot byte width
                            // fail-closed, and `ptrs` points into live `storage`.
                            let rc = unsafe {
                                (drv.cuLaunchKernel)(
                                    func,
                                    grid[0],
                                    grid[1],
                                    grid[2],
                                    block[0],
                                    block[1],
                                    block[2],
                                    smem,
                                    stream,
                                    ptrs.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                )
                            };
                            drv.check(
                                rc,
                                &format!("cuLaunchKernel({}::{} grid={grid:?} block={block:?})", ml.module, ml.entry),
                            )?;

                            if let Some(ref mut tracker) = update_tracker {
                                let cap_graph = get_capturing_graph(drv, tracker.stream0)?;
                                let mut new_kernel_nodes = Vec::new();
                                for n in list_graph_nodes(drv, cap_graph)? {
                                    if tracker.seen_nodes.insert(n as usize) {
                                        let mut nty = -1;
                                        // SAFETY: `n` is a live node handle returned by `cuGraphGetNodes`.
                                        let rc = unsafe { (drv.cuGraphNodeGetType)(n, &mut nty) };
                                        drv.check(rc, "cuGraphNodeGetType")?;
                                        if nty == CU_GRAPH_NODE_TYPE_KERNEL {
                                            new_kernel_nodes.push(n);
                                        }
                                    }
                                }
                                if new_kernel_nodes.len() != 1 {
                                    return Err(ExecError::GraphCapture(format!(
                                        "update_on call[{}] `{}` launch[{lidx}] (`{}::{}`): expected exactly 1 captured kernel node, found {}",
                                        tracker.call_idx,
                                        call.op,
                                        ml.module,
                                        ml.entry,
                                        new_kernel_nodes.len()
                                    )));
                                }
                                let node = new_kernel_nodes[0];
                                let mut captured_params = CUDA_KERNEL_NODE_PARAMS::default();
                                // SAFETY: `node` is a live `CU_GRAPH_NODE_TYPE_KERNEL` node from `cap_graph`.
                                let rc = unsafe { (drv.cuGraphKernelNodeGetParams_v2)(node, &mut captured_params) };
                                drv.check(rc, "cuGraphKernelNodeGetParams_v2")?;
                                if captured_params.func != func {
                                    return Err(ExecError::GraphCapture(format!(
                                        "update_on call[{}] `{}` launch[{lidx}] (`{}::{}`): captured kernel node func ({:?}) != launched func ({:?})",
                                        tracker.call_idx,
                                        call.op,
                                        ml.module,
                                        ml.entry,
                                        captured_params.func,
                                        func
                                    )));
                                }
                                let update_var_indices: Vec<usize> = call
                                    .update_on
                                    .iter()
                                    .filter_map(|vn| self.update_var_names.iter().position(|u| u == vn))
                                    .collect();
                                let param_count = storage.len();
                                tracker.updatable.push(UpdatableNode {
                                    call_idx: tracker.call_idx,
                                    launch_idx: lidx,
                                    graph_node: node,
                                    module: ml.module.clone(),
                                    func,
                                    block,
                                    update_var_indices,
                                    param_storage: storage,
                                    param_ptrs: vec![std::ptr::null_mut(); param_count],
                                    rvals_scratch: Vec::with_capacity(call.args.len()),
                                });
                            }
                        }
                        ModuleTarget::CpuCabi => {
                            if capturing {
                                return Err(ExecError::GraphCapture(format!(
                                    "call `{}` invokes cpu_cabi op `{}` directly inside a CUDA Graph; use a resident worker + memop instead",
                                    call.label.as_deref().unwrap_or(&call.op),
                                    call.op
                                )));
                            }
                            let (sec_ctx, stream) = self.device_lane_stream(target_dev, lane)?;
                            self.issue_direct_cpu_call(
                                &op,
                                call,
                                ml,
                                vars,
                                sec_ctx.as_ref(),
                                stream,
                                armed_guard.as_deref_mut(),
                            )?;
                        }
                    }
                }
                Launch::Builtin(bl) => {
                    // Allow static `Launch::Builtin` launches inside `update_on` calls as long as
                    // they do not reference `UpdateNode` or `Dynamic` vars (matching verifier Rule 7).
                    if let Some(ref tracker) = update_tracker {
                        if builtin_launch_uses_update_or_dynamic_var(self.verified.manifest(), call, bl) {
                            return Err(ExecError::GraphCapture(format!(
                                "update_on call[{}] `{}` launch[{lidx}] (`{}`): in-place update_node is unsupported on builtin launches referencing update_node/dynamic vars; use graph_mode = \"bucket\"",
                                tracker.call_idx, call.op, bl.entry
                            )));
                        }
                    }
                    if bl.entry.starts_with("memop:") {
                        let (sec_ctx, stream) = self.device_lane_stream(target_dev, lane)?;
                        let _g = if is_primary { None } else { Some(bind_device_ctx(&self.ctx, sec_ctx.as_ref())?) };
                        self.issue_memop(&op, call, bl, vars, stream, record_wait_timers && !capturing && is_primary)?;
                    } else if bl.entry.starts_with("extern:") {
                        self.issue_extern(
                            &op,
                            call,
                            bl,
                            vars,
                            target_dev,
                            lane,
                            capturing,
                            extra_events.as_deref_mut(),
                        )?;
                    } else {
                        return Err(ExecError::InvalidArg(format!(
                            "unknown builtin entry `{}` in op `{}`",
                            bl.entry, call.op
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    fn prepare_cubin_launch_params(
        &self,
        op_name: &str,
        op: &OpSpec,
        call: &Call,
        ml: &ModuleLaunch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<([u32; 3], u32, Vec<Vec<u8>>), ExecError> {
        let manifest = self.verified.manifest();
        let env = EvalEnv { constants: &manifest.constants, vars, calib: &self.resolved_calib };
        let mut rvals = Vec::with_capacity(call.args.len());
        let expected_len = ml.params.as_deref().unwrap_or(&op.params).len();
        let mut storage = Vec::with_capacity(expected_len);
        let (grid, smem) = prepare_cubin_launch_params_into(
            manifest,
            &self.memory,
            &self.op_scratches,
            op_name,
            op,
            call,
            ml,
            &env,
            &mut rvals,
            &mut storage,
        )?;
        Ok((grid, smem, storage))
    }

    pub(super) fn resolve_builtin_args(
        &self,
        call: &Call,
        op: &OpSpec,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<RVal>, ExecError> {
        let env = EvalEnv { constants: &self.verified.manifest().constants, vars, calib: &self.resolved_calib };
        let call_rvals = self.resolve_call_args(&call.args, &op.params, &env)?;
        if let Some(largs) = &bl.args {
            largs
                .iter()
                .map(|la| resolve_scalar_or_ptr_launch_arg_with(&self.op_scratches, &call.op, la, &call_rvals, &env))
                .collect()
        } else {
            Ok(call_rvals)
        }
    }

    fn issue_memop(
        &mut self,
        op: &OpSpec,
        call: &Call,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
        stream: CUstream,
        record_wait_timers: bool,
    ) -> Result<(), ExecError> {
        let resolved = self.resolve_builtin_args(call, op, bl, vars)?;
        if resolved.len() < 2 {
            return Err(ExecError::InvalidArg(format!(
                "{} expects 2 args [mailbox_buf, value], got {}",
                bl.entry,
                resolved.len()
            )));
        }
        let dev_ptr = resolved[0].as_dev_ptr()?;
        let val = resolved[1].as_u64()?;
        let info = validate_memop_value(&bl.entry, val)?;
        let drv = self.ctx.driver();

        let timer_pair = if info.is_wait && record_wait_timers {
            let pair = self.wait_timer_pool.next_pair()?;
            // SAFETY: `pair.0` and `stream` are valid handles on the bound CUDA context.
            let rc_ev = unsafe { (drv.cuEventRecord)(pair.0, stream) };
            drv.check(rc_ev, "cuEventRecord(wait_start)")?;
            Some(pair)
        } else {
            None
        };

        // CRITICAL: Always use `_v2` MemOp symbols with `CUdeviceptr`, NEVER `FLUSH`!
        // SAFETY: `stream` is valid and `dev_ptr` points to a mapped coherent mailbox word verified by manifest rules.
        let rc = unsafe {
            match (info.is_wait, info.is_eq, info.dtype) {
                (true, false, DType::U64) => {
                    (drv.cuStreamWaitValue64_v2)(stream, dev_ptr, val, CU_STREAM_WAIT_VALUE_GEQ)
                }
                (true, true, DType::U64) => (drv.cuStreamWaitValue64_v2)(stream, dev_ptr, val, CU_STREAM_WAIT_VALUE_EQ),
                (true, false, DType::U32) => {
                    (drv.cuStreamWaitValue32_v2)(stream, dev_ptr, val as u32, CU_STREAM_WAIT_VALUE_GEQ)
                }
                (true, true, DType::U32) => {
                    (drv.cuStreamWaitValue32_v2)(stream, dev_ptr, val as u32, CU_STREAM_WAIT_VALUE_EQ)
                }
                (false, _, DType::U64) => {
                    (drv.cuStreamWriteValue64_v2)(stream, dev_ptr, val, CU_STREAM_WRITE_VALUE_DEFAULT)
                }
                (false, _, DType::U32) => {
                    (drv.cuStreamWriteValue32_v2)(stream, dev_ptr, val as u32, CU_STREAM_WRITE_VALUE_DEFAULT)
                }
                _ => {
                    return Err(ExecError::InvalidArg(format!("unsupported memop `{}`", bl.entry)));
                }
            }
        };
        drv.check(rc, &bl.entry)?;

        if let Some((_, end_ev)) = timer_pair {
            // SAFETY: `end_ev` and `stream` are valid handles on the bound CUDA context.
            let rc_ev = unsafe { (drv.cuEventRecord)(end_ev, stream) };
            drv.check(rc_ev, "cuEventRecord(wait_end)")?;
            self.wait_timer_pool.commit();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn issue_extern(
        &mut self,
        op: &OpSpec,
        call: &Call,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
        target_dev: u32,
        lane: usize,
        capturing: bool,
        extra_events: Option<&mut Vec<(Option<Arc<CudaContext>>, CUevent)>>,
    ) -> Result<(), ExecError> {
        let args = self.resolve_builtin_args(call, op, bl, vars)?;
        if bl.entry == "extern:peer_copy" {
            return self.issue_extern_peer_copy(call, bl, &args, lane, capturing, extra_events);
        }
        if bl.entry == "extern:dma_gather_2d" {
            let (sec_ctx, stream) = self.device_lane_stream(target_dev, lane)?;
            let _g = if target_dev == self.primary_device {
                None
            } else {
                Some(bind_device_ctx(&self.ctx, sec_ctx.as_ref())?)
            };
            return self.issue_extern_dma_gather_2d(&args, stream, capturing);
        }
        self.issue_extern_cublaslt(bl, &args, target_dev, lane)
    }

    fn issue_extern_peer_copy(
        &self,
        call: &Call,
        bl: &BuiltinLaunch,
        args: &[RVal],
        lane: usize,
        capturing: bool,
        extra_events: Option<&mut Vec<(Option<Arc<CudaContext>>, CUevent)>>,
    ) -> Result<(), ExecError> {
        if capturing {
            return Err(ExecError::GraphCapture(
                "extern:peer_copy is not supported inside a single-device CUDA Graph capture".into(),
            ));
        }
        let src_dev = self.resolve_peer_copy_endpoint_device(call, bl, 0)?;
        let dst_dev = self.resolve_peer_copy_endpoint_device(call, bl, 1)?;
        let plan = validate_peer_copy_args(args, src_dev, dst_dev)?;
        let (src_ctx_opt, src_stream) = self.device_lane_stream(plan.src_dev, lane)?;
        let (dst_ctx_opt, dst_stream) = self.device_lane_stream(plan.dst_dev, lane)?;
        let drv = self.ctx.driver();

        struct PeerEventCleanupGuard<'a> {
            primary: &'a CudaContext,
            drv: &'static CudaDriver,
            streams_to_sync: Vec<(Option<Arc<CudaContext>>, CUstream)>,
            events: Vec<(Option<Arc<CudaContext>>, CUevent)>,
            committed: bool,
        }
        impl Drop for PeerEventCleanupGuard<'_> {
            fn drop(&mut self) {
                if self.committed {
                    return;
                }
                for (ctx_opt, s) in self.streams_to_sync.drain(..) {
                    if let Ok(_g) = bind_device_ctx(self.primary, ctx_opt.as_ref()) {
                        // SAFETY: `s` belongs to the bound context; sync before destroying temporary events.
                        let _ = unsafe { (self.drv.cuStreamSynchronize)(s) };
                    }
                }
                for (ctx_opt, ev) in self.events.drain(..) {
                    if !ev.is_null() {
                        if let Ok(_g) = bind_device_ctx(self.primary, ctx_opt.as_ref()) {
                            // SAFETY: `ev` was created on the bound context and synchronized above.
                            unsafe {
                                let _ = (self.drv.cuEventDestroy_v2)(ev);
                            }
                        }
                    }
                }
            }
        }

        let mut ev_guard = PeerEventCleanupGuard {
            primary: &self.ctx,
            drv,
            streams_to_sync: Vec::with_capacity(2),
            events: Vec::with_capacity(2),
            committed: false,
        };

        // 1. Record `src_ready_ev` on `(src_dev, lane)` so `dst_stream` waits for prior writes on `src_dev`.
        let src_ready_ev = {
            let _g = bind_device_ctx(&self.ctx, src_ctx_opt.as_ref())?;
            let mut ev: CUevent = std::ptr::null_mut();
            // SAFETY: Owning context of `src_dev` is current and `&mut ev` is valid storage.
            drv.check(unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate(peer src)")?;
            ev_guard.events.push((src_ctx_opt.clone(), ev));
            ev_guard.streams_to_sync.push((src_ctx_opt.clone(), src_stream));
            // SAFETY: `ev` and `src_stream` both belong to `src_dev`'s current context.
            drv.check(unsafe { (drv.cuEventRecord)(ev, src_stream) }, "cuEventRecord(peer src)")?;
            ev
        };

        // 2. Make `(dst_dev, lane)` wait on `src_ready_ev`, enqueue `peer_copy_async`, and record `dst_done_ev`.
        let dst_done_ev = {
            let _g = bind_device_ctx(&self.ctx, dst_ctx_opt.as_ref())?;
            ev_guard.streams_to_sync.push((dst_ctx_opt.clone(), dst_stream));
            // SAFETY: `dst_stream` belongs to `dst_dev` (current context) and `src_ready_ev` is a live event.
            let rc_wait = unsafe { (drv.cuStreamWaitEvent)(dst_stream, src_ready_ev, 0) };
            drv.check(rc_wait, "cuStreamWaitEvent(peer dst<-src)")?;
            if plan.bytes > 0 {
                // SAFETY: `validate_peer_copy_args` checked non-null pointers and byte bounds on both
                // `src_dev` and `dst_dev`, and `dst_stream` is a live stream on `dst_dev`.
                unsafe {
                    self.memory.peer_copy_async(
                        plan.dst_dev,
                        plan.dst_ptr,
                        plan.src_dev,
                        plan.src_ptr,
                        plan.bytes,
                        dst_stream,
                    )?;
                }
            }
            let mut ev: CUevent = std::ptr::null_mut();
            // SAFETY: Owning context of `dst_dev` is current and `&mut ev` is valid storage.
            drv.check(unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate(peer dst)")?;
            ev_guard.events.push((dst_ctx_opt.clone(), ev));
            // SAFETY: `ev` and `dst_stream` both belong to `dst_dev`'s current context.
            drv.check(unsafe { (drv.cuEventRecord)(ev, dst_stream) }, "cuEventRecord(peer dst)")?;
            ev
        };

        // 3. Make `(src_dev, lane)` wait on `dst_done_ev` so subsequent writes to `src` never race the copy.
        {
            let _g = bind_device_ctx(&self.ctx, src_ctx_opt.as_ref())?;
            // SAFETY: `src_stream` belongs to `src_dev` (current context) and `dst_done_ev` is a live event.
            let rc_wait = unsafe { (drv.cuStreamWaitEvent)(src_stream, dst_done_ev, 0) };
            drv.check(rc_wait, "cuStreamWaitEvent(peer src<-dst)")?;
        }

        // Transfer event ownership to caller sink if supplied; otherwise `ev_guard` syncs and destroys cleanly on drop.
        if let Some(list) = extra_events {
            list.append(&mut ev_guard.events);
            ev_guard.committed = true;
        }
        Ok(())
    }

    pub(super) fn device_lane_stream(
        &self,
        dev_id: u32,
        lane: usize,
    ) -> Result<(Option<Arc<CudaContext>>, CUstream), ExecError> {
        if dev_id == self.primary_device {
            let l = self.lanes.get(lane).ok_or_else(|| {
                ExecError::InvalidArg(format!("lane {lane} out of range (lanes={})", self.lanes.len()))
            })?;
            Ok((None, l.stream))
        } else {
            let sec = self
                .secondary_devices
                .get(&dev_id)
                .ok_or_else(|| ExecError::InvalidArg(format!("CUDA device {dev_id} is not provisioned in Engine")))?;
            let l = sec.lanes.get(lane).ok_or_else(|| {
                ExecError::InvalidArg(format!("device {dev_id} lane {lane} out of range (lanes={})", sec.lanes.len()))
            })?;
            Ok((Some(Arc::clone(&sec.ctx)), l.stream))
        }
    }

    fn call_arg_vram_device(&self, arg: &CallArg) -> Option<u32> {
        let manifest = self.verified.manifest();
        match arg {
            CallArg::Buf { buf, .. } => self.memory.buffer_device(buf).or_else(|| {
                manifest.buffers.get(buf).and_then(|b| manifest.arenas.get(&b.arena)).and_then(Arena::device)
            }),
            CallArg::State { state, .. } => self.memory.state_device(state).or_else(|| {
                manifest.states.get(state).and_then(|s| manifest.arenas.get(s.arena())).and_then(Arena::device)
            }),
            _ => None,
        }
    }

    pub(super) fn call_target_device(&self, call: &Call) -> u32 {
        if self.secondary_devices.is_empty() {
            return self.primary_device;
        }
        for arg in &call.args {
            if let Some(dev) = self.call_arg_vram_device(arg) {
                return dev;
            }
        }
        self.primary_device
    }

    fn resolve_peer_copy_endpoint_device(
        &self,
        call: &Call,
        bl: &BuiltinLaunch,
        slot: usize,
    ) -> Result<u32, ExecError> {
        let call_arg = match bl.args.as_deref() {
            None => call.args.get(slot).ok_or_else(|| {
                ExecError::InvalidArg(format!("extern:peer_copy in `{}` missing arg[{slot}]", call.op))
            })?,
            Some(largs) => match largs.get(slot) {
                Some(LaunchArg::Param { param }) => call.args.get(*param).ok_or_else(|| {
                    ExecError::InvalidArg(format!("extern:peer_copy in `{}` param {param} out of range", call.op))
                })?,
                Some(LaunchArg::Scratch { scratch }) => {
                    let manifest = self.verified.manifest();
                    let sdev = manifest
                        .ops
                        .get(&call.op)
                        .and_then(|o| o.scratch.get(scratch))
                        .and_then(|s| s.arena.as_deref())
                        .and_then(|a| manifest.arenas.get(a))
                        .and_then(Arena::device)
                        .unwrap_or(self.primary_device);
                    return Ok(sdev);
                }
                other => {
                    return Err(ExecError::InvalidArg(format!(
                        "extern:peer_copy in `{}` arg[{slot}] must be a VRAM buffer or state, got {other:?}",
                        call.op
                    )));
                }
            },
        };
        self.call_arg_vram_device(call_arg).ok_or_else(|| {
            ExecError::InvalidArg(format!(
                "extern:peer_copy in `{}` arg[{slot}] must reside in a `vram_static` or `vram_vmm` arena",
                call.op
            ))
        })
    }

    fn plan_program_call_devices(&self, prog: &ProgramSpec) -> Vec<(u32, u32)> {
        if self.secondary_devices.is_empty() {
            return vec![(self.primary_device, self.primary_device); prog.calls.len()];
        }
        let mut out = Vec::with_capacity(prog.calls.len());
        for call in &prog.calls {
            let mut peer_pair = None;
            if let Some(op) = self.ops.get(&call.op) {
                for launch in &op.implementation.launches {
                    if let Launch::Builtin(bl) = launch {
                        if bl.entry == "extern:peer_copy" {
                            let sdev =
                                self.resolve_peer_copy_endpoint_device(call, bl, 0).unwrap_or(self.primary_device);
                            let ddev =
                                self.resolve_peer_copy_endpoint_device(call, bl, 1).unwrap_or(self.primary_device);
                            peer_pair = Some((sdev, ddev));
                            break;
                        }
                    }
                }
            }
            if let Some(pair) = peer_pair {
                out.push(pair);
            } else {
                let dev = self.call_target_device(call);
                out.push((dev, dev));
            }
        }
        out
    }

    pub(super) fn program_uses_secondary_device(&self, prog: &ProgramSpec) -> bool {
        if self.secondary_devices.is_empty() {
            return false;
        }
        self.plan_program_call_devices(prog)
            .into_iter()
            .any(|(ed, sd)| ed != self.primary_device || sd != self.primary_device)
    }

    fn issue_extern_dma_gather_2d(&self, args: &[RVal], stream: CUstream, capturing: bool) -> Result<(), ExecError> {
        let drv = self.ctx.driver();
        let (s_dev, s_host, s_bytes) = match args.first().copied() {
            Some(RVal::Ptr { dev_ptr, host_ptr, bytes, .. }) => (dev_ptr, host_ptr, bytes),
            other => {
                return Err(ExecError::InvalidArg(format!("extern:dma_gather_2d arg0 must be ptr, got {other:?}")));
            }
        };
        let (d_dev, d_host, d_bytes) = match args.get(1).copied() {
            Some(RVal::Ptr { dev_ptr, host_ptr, bytes, .. }) => (dev_ptr, host_ptr, bytes),
            other => {
                return Err(ExecError::InvalidArg(format!("extern:dma_gather_2d arg1 must be ptr, got {other:?}")));
            }
        };
        // Fail closed on unpinned/unregistered host buffers (`dev_ptr == 0`) or null device pointers.
        if s_dev == 0 {
            return Err(ExecError::InvalidArg(if s_host.is_some() {
                "extern:dma_gather_2d src host buffer is unpinned/unregistered (dev_ptr == 0); DMA requires pinned/mapped host memory".into()
            } else {
                "extern:dma_gather_2d src device pointer is null".into()
            }));
        }
        if d_dev == 0 {
            return Err(ExecError::InvalidArg(if d_host.is_some() {
                "extern:dma_gather_2d dst host buffer is unpinned/unregistered (dev_ptr == 0); DMA requires pinned/mapped host memory".into()
            } else {
                "extern:dma_gather_2d dst device pointer is null".into()
            }));
        }
        if args.len() == 6 {
            let src_pitch_u64 = args[2].as_u64()?;
            let dst_pitch_u64 = args[3].as_u64()?;
            let width_bytes_u64 = args[4].as_u64()?;
            let height_u64 = args[5].as_u64()?;
            if width_bytes_u64 == 0 || height_u64 == 0 {
                return Ok(());
            }
            if capturing && s_host.is_some() && d_host.is_some() {
                return Err(ExecError::GraphCapture(
                    "extern:dma_gather_2d host-to-host 2D copy is not allowed during CUDA Graph capture".into(),
                ));
            }
            validate_dma_2d_bounds(0, src_pitch_u64, width_bytes_u64, height_u64, s_bytes, "extern:dma_gather_2d src")?;
            validate_dma_2d_bounds(0, dst_pitch_u64, width_bytes_u64, height_u64, d_bytes, "extern:dma_gather_2d dst")?;
            let src_pitch = usize::try_from(src_pitch_u64)
                .map_err(|_| ExecError::InvalidArg("extern:dma_gather_2d src_pitch overflows usize".into()))?;
            let dst_pitch = usize::try_from(dst_pitch_u64)
                .map_err(|_| ExecError::InvalidArg("extern:dma_gather_2d dst_pitch overflows usize".into()))?;
            let width_bytes = usize::try_from(width_bytes_u64)
                .map_err(|_| ExecError::InvalidArg("extern:dma_gather_2d width_bytes overflows usize".into()))?;
            let height = usize::try_from(height_u64)
                .map_err(|_| ExecError::InvalidArg("extern:dma_gather_2d height overflows usize".into()))?;
            let mut cp = CUDA_MEMCPY2D {
                srcPitch: src_pitch,
                dstPitch: dst_pitch,
                WidthInBytes: width_bytes,
                Height: height,
                ..Default::default()
            };
            if let Some(sh) = s_host {
                cp.srcMemoryType = CU_MEMORYTYPE_HOST;
                cp.srcHost = sh as *const c_void;
            } else {
                cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                cp.srcDevice = s_dev;
            }
            if let Some(dh) = d_host {
                cp.dstMemoryType = CU_MEMORYTYPE_HOST;
                cp.dstHost = dh as *mut c_void;
            } else {
                cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                cp.dstDevice = d_dev;
            }
            // SAFETY: Bounds checks above ensure both 2D src and dst extents lie within live buffers.
            let rc = unsafe { (drv.cuMemcpy2DAsync_v2)(&cp, stream) };
            return drv.check(rc, "cuMemcpy2DAsync_v2(extern:dma_gather_2d)").map_err(ExecError::from);
        }
        if args.len() != 2 && args.len() != 3 {
            return Err(ExecError::InvalidArg(format!(
                "extern:dma_gather_2d expects 2, 3, or 6 args, got {}",
                args.len()
            )));
        }
        let copy_bytes_u64 = if args.len() == 3 { args[2].as_u64()? } else { s_bytes.min(d_bytes) };
        if copy_bytes_u64 == 0 {
            return Ok(());
        }
        if copy_bytes_u64 > s_bytes {
            return Err(ExecError::InvalidArg(format!(
                "extern:dma_gather_2d: copy_bytes ({copy_bytes_u64}) exceeds src capacity ({s_bytes} B)"
            )));
        }
        if copy_bytes_u64 > d_bytes {
            return Err(ExecError::InvalidArg(format!(
                "extern:dma_gather_2d: copy_bytes ({copy_bytes_u64}) exceeds dst capacity ({d_bytes} B)"
            )));
        }
        let copy_bytes = usize::try_from(copy_bytes_u64)
            .map_err(|_| ExecError::InvalidArg("extern:dma_gather_2d copy_bytes overflows usize".into()))?;
        match (s_host, d_host) {
            (Some(sh), None) => {
                // SAFETY: Bounds checks above ensure `sh` and `d_dev` cover at least `copy_bytes` bytes.
                let rc = unsafe { (drv.cuMemcpyHtoDAsync_v2)(d_dev, sh as *const c_void, copy_bytes, stream) };
                drv.check(rc, "cuMemcpyHtoDAsync_v2(extern:dma_gather_2d)").map_err(ExecError::from)
            }
            (None, None) => {
                // SAFETY: Bounds checks above ensure `s_dev` and `d_dev` cover at least `copy_bytes` bytes.
                let rc = unsafe { (drv.cuMemcpyDtoDAsync_v2)(d_dev, s_dev, copy_bytes, stream) };
                drv.check(rc, "cuMemcpyDtoDAsync_v2(extern:dma_gather_2d)").map_err(ExecError::from)
            }
            (None, Some(dh)) => {
                // SAFETY: Bounds checks above ensure `s_dev` and `dh` cover at least `copy_bytes` bytes.
                let rc = unsafe { (drv.cuMemcpyDtoHAsync_v2)(dh as *mut c_void, s_dev, copy_bytes, stream) };
                drv.check(rc, "cuMemcpyDtoHAsync_v2(extern:dma_gather_2d)").map_err(ExecError::from)
            }
            (Some(sh), Some(dh)) => {
                if capturing {
                    return Err(ExecError::GraphCapture(
                        "extern:dma_gather_2d host-to-host CPU copy is not allowed during CUDA Graph capture".into(),
                    ));
                }
                // Synchronize stream before CPU copy so any prior GPU writes to `sh` are visible.
                // SAFETY: `stream` is a live non-capturing stream on the bound CUDA context.
                let rc = unsafe { (drv.cuStreamSynchronize)(stream) };
                drv.check(rc, "cuStreamSynchronize(extern:dma_gather_2d H2H)")?;
                // SAFETY: Bounds checks above verify `copy_bytes <= s_bytes.min(d_bytes)`;
                // `ptr::copy` safely handles potentially overlapping host regions.
                unsafe {
                    std::ptr::copy(sh, dh, copy_bytes);
                }
                Ok(())
            }
        }
    }

    fn issue_extern_cublaslt(
        &mut self,
        bl: &BuiltinLaunch,
        args: &[RVal],
        target_dev: u32,
        lane: usize,
    ) -> Result<(), ExecError> {
        let _dev_guard = if target_dev != self.primary_device {
            let sec = self.secondary_devices.get(&target_dev).ok_or_else(|| {
                ExecError::InvalidArg(format!("CUDA device {target_dev} is not provisioned in Engine"))
            })?;
            Some(sec.ctx.make_current_guard()?)
        } else {
            None
        };
        let (stream, cublas) = if target_dev == self.primary_device {
            let s = self.lanes[lane].stream;
            let c = self.lanes[lane].ensure_cublas()?;
            (s, c)
        } else {
            let sec = self.secondary_devices.get_mut(&target_dev).expect("checked above");
            let s = sec.lanes[lane].stream;
            let c = sec.lanes[lane].ensure_cublas()?;
            (s, c)
        };
        let f32_out = bl.entry.contains("_f32");
        let beta = if bl.entry.ends_with("_acc") { 1.0 } else { 0.0 };

        match bl.entry.as_str() {
            "extern:cublaslt_bf16_tn"
            | "extern:cublaslt_bf16_tn_acc"
            | "extern:cublaslt_bf16_tn_f32"
            | "extern:cublaslt_bf16_tn_f32_acc" => {
                let g = parse_cublaslt_bf16_args(&bl.entry, args)?;
                // SAFETY: `stream` and resolved device pointers `g.a`, `g.w`, `g.c` are valid for `[m, n, k]`.
                unsafe {
                    cublas.gemm_bf16_tn(
                        stream,
                        g.a,
                        g.w,
                        g.c,
                        g.m,
                        g.n,
                        g.k,
                        g.ldc,
                        g.a_stride,
                        f32_out,
                        beta,
                        bl.algo.as_ref(),
                    )
                }
            }
            "extern:cublaslt_fp8_tn"
            | "extern:cublaslt_fp8_tn_acc"
            | "extern:cublaslt_fp8_tn_f32"
            | "extern:cublaslt_fp8_tn_f32_acc" => {
                let g = parse_cublaslt_fp8_args(&bl.entry, args)?;
                // SAFETY: `stream` and resolved device pointers `g.a`, `g.w`, `g.c`, `g.sa`, `g.sw` are valid.
                unsafe {
                    cublas.gemm_fp8_tn(
                        stream,
                        g.a,
                        g.w,
                        g.c,
                        g.sa,
                        g.sw,
                        g.m,
                        g.n,
                        g.k,
                        g.ldc,
                        f32_out,
                        beta,
                        bl.algo.as_ref(),
                    )
                }
            }
            other => Err(ExecError::InvalidArg(format!("unsupported extern op `{other}`"))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn issue_direct_cpu_call(
        &mut self,
        op: &OpSpec,
        call: &Call,
        ml: &ModuleLaunch,
        vars: &BTreeMap<String, u64>,
        sec_ctx: Option<&Arc<CudaContext>>,
        stream: CUstream,
        armed_guard: Option<&mut ArmedWorkersGuard>,
    ) -> Result<(), ExecError> {
        // Synchronize the owning GPU stream (primary or secondary context) before reading
        // host_mapped/host_pinned inputs on CPU.
        {
            let _g = bind_device_ctx(&self.ctx, sec_ctx)?;
            // SAFETY: `stream` is a valid stream on the bound owning CUDA context.
            let rc = unsafe { (self.ctx.driver().cuStreamSynchronize)(stream) };
            self.ctx.driver().check(rc, "cuStreamSynchronize(before direct cpu_cabi)")?;
        }
        let env = EvalEnv { constants: &self.verified.manifest().constants, vars, calib: &self.resolved_calib };
        let call_rvals = self.resolve_call_args(&call.args, &op.params, &env)?;
        let pack_buf = match ml.args.as_deref() {
            None => pack_rvals_c_struct(&call_rvals, &op.params, true)?,
            Some([LaunchArg::Pack { pack }]) => AlignedPackBuf::from_bytes(&self.materialize_pack(
                &call.op,
                op,
                ml.when.as_ref(),
                pack,
                &call_rvals,
                &env,
                true,
            )?),
            Some(_) => {
                return Err(ExecError::InvalidArg(format!(
                    "cpu_cabi op `{}` launch args must be omitted or a single `pack` object",
                    call.op
                )));
            }
        };

        let op_fn = self.modules.get_cpu_op(&ml.module, &ml.entry)?;
        // Respect clamped `CalibRole::CpuWorkers` first, then clamped override.
        let num_threads = calib_name_for_role(self.verified.manifest(), self.protocol.as_ref(), CalibRole::CpuWorkers)
            .and_then(|cname| self.resolved_calib.get(cname))
            .and_then(|c| c.as_u64())
            .map(|v| v as usize)
            .or(self.cpu_threads_override)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .max(1);
        if self.direct_cpu_pool.as_ref().is_none_or(|p| p.num_workers() as usize != num_threads) {
            self.direct_cpu_pool = Some(CpuThreadPool::new_with_options(
                num_threads,
                NumaPolicy::GpuLocal,
                self.gpu_numa_node,
                4096,
                self.cpu_scratch_bytes,
                &self.claimed_worker_cores,
                Some(Arc::clone(&self.cancel_flag)),
            )?);
        }
        let pool = self.direct_cpu_pool.as_ref().expect("direct_cpu_pool initialized");
        if let Some(guard) = armed_guard {
            pool.arm_helpers();
            guard.set_direct_pool(Arc::clone(&pool.shared));
        }
        let ctx = pool.make_ctx(self.step_counter, 0);
        let t_cpu = Instant::now();
        // SAFETY: `op_fn` was ABI-verified by `ModuleRegistry` and `pack_buf` is 8-byte aligned.
        let rc = unsafe { op_fn(pack_buf.as_ptr(), pack_buf.len() as u32, &ctx) };
        let elapsed_ns = t_cpu.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.direct_cpu_busy_ns = self.direct_cpu_busy_ns.saturating_add(elapsed_ns);
        self.direct_cpu_dispatches = self.direct_cpu_dispatches.saturating_add(1);
        if rc != 0 {
            return Err(ExecError::Worker(format!("direct cpu_cabi op `{}` returned error code {rc}", call.op)));
        }
        Ok(())
    }

    fn resolve_call_args(
        &self,
        args: &[CallArg],
        params: &[ParamType],
        env: &EvalEnv<'_>,
    ) -> Result<Vec<RVal>, ExecError> {
        let mut out = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let ptype = params.get(i);
            let rval = resolve_one_call_arg(self.verified.manifest(), &self.memory, arg, ptype, env)?;
            out.push(rval);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_pack(
        &self,
        op_name: &str,
        op: &OpSpec,
        when: Option<&When>,
        pack: &Pack,
        call_rvals: &[RVal],
        env: &EvalEnv<'_>,
        use_host_ptr: bool,
    ) -> Result<Vec<u8>, ExecError> {
        materialize_pack_with(
            self.verified.manifest(),
            &self.op_scratches,
            op_name,
            op,
            when,
            pack,
            call_rvals,
            env,
            use_host_ptr,
        )
    }
}

/// Validates a `memop:*` entry name and value range fail-closed.
///
/// Rejects values exceeding `i32::MAX` / `i64::MAX` on `GEQ` waits (CUDA's modular signed
/// comparison wraps negative values!) and values exceeding `u32::MAX` on 32-bit `EQ` / `write`.
pub(super) fn validate_memop_value(entry: &str, val: u64) -> Result<MemOpInfo, ExecError> {
    let info = parse_memop(entry).ok_or_else(|| ExecError::InvalidArg(format!("unsupported memop `{entry}`")))?;
    match (info.is_wait, info.is_eq, info.dtype) {
        (true, false, DType::U32) => {
            if val > i32::MAX as u64 {
                return Err(ExecError::InvalidArg(format!(
                    "{entry} value {val} exceeds i32::MAX ({}) required for GEQ modular comparison",
                    i32::MAX
                )));
            }
        }
        (true, false, DType::U64) => {
            if val > i64::MAX as u64 {
                return Err(ExecError::InvalidArg(format!(
                    "{entry} value {val} exceeds i64::MAX ({}) required for GEQ modular comparison",
                    i64::MAX
                )));
            }
        }
        (_, _, DType::U32) => {
            if val > u32::MAX as u64 {
                return Err(ExecError::InvalidArg(format!("{entry} value {val} exceeds u32::MAX ({})", u32::MAX)));
            }
        }
        (_, _, DType::U64) => {}
        (_, _, other) => {
            return Err(ExecError::InvalidArg(format!("unsupported memop dtype `{other}` for `{entry}`")));
        }
    }
    Ok(info)
}

pub(super) fn program_has_memop_wait(manifest: &Manifest, prog: &ProgramSpec) -> bool {
    prog.calls.iter().any(|call| {
        manifest.ops.get(&call.op).is_some_and(|op| {
            op.implementation
                .launches
                .iter()
                .any(|l| matches!(l, Launch::Builtin(bl) if parse_memop(&bl.entry).is_some_and(|info| info.is_wait)))
        })
    })
}

pub(super) fn var_is_non_bucket(manifest: &Manifest, name: &str) -> bool {
    manifest.vars.get(name).is_some_and(|v| v.graph_mode != GraphMode::Bucket)
}

pub(super) fn call_arg_uses_non_bucket_var(manifest: &Manifest, arg: &CallArg) -> bool {
    match arg {
        CallArg::Var { var } => var_is_non_bucket(manifest, var),
        CallArg::Expr { expr } => {
            let mut idents = Vec::new();
            expr.referenced_idents(&mut idents);
            idents.into_iter().any(|id| var_is_non_bucket(manifest, id))
        }
        _ => false,
    }
}

pub(super) fn launch_arg_uses_non_bucket_var(manifest: &Manifest, call: &Call, larg: &LaunchArg) -> bool {
    match larg {
        LaunchArg::Var { var } => var_is_non_bucket(manifest, var),
        LaunchArg::Expr { expr } => {
            let mut idents = Vec::new();
            expr.referenced_idents(&mut idents);
            idents.into_iter().any(|id| var_is_non_bucket(manifest, id))
        }
        LaunchArg::Param { param } => {
            call.args.get(*param).is_some_and(|ca| call_arg_uses_non_bucket_var(manifest, ca))
        }
        LaunchArg::Pack { pack } => pack.fields.iter().any(|f| match &f.src {
            PackFieldSrc::Var(v) => var_is_non_bucket(manifest, v),
            PackFieldSrc::Expr(e) => {
                let mut idents = Vec::new();
                e.referenced_idents(&mut idents);
                idents.into_iter().any(|id| var_is_non_bucket(manifest, id))
            }
            PackFieldSrc::Param(p) => call.args.get(*p).is_some_and(|ca| call_arg_uses_non_bucket_var(manifest, ca)),
            _ => false,
        }),
        _ => false,
    }
}

/// Returns `true` iff a `Launch::Builtin` inside an `update_on` call references any `UpdateNode`
/// or `Dynamic` var (matching `kaze-edge-manifest` Rule 7).
pub(super) fn builtin_launch_uses_update_or_dynamic_var(manifest: &Manifest, call: &Call, bl: &BuiltinLaunch) -> bool {
    if let Some(ref w) = bl.when {
        if var_is_non_bucket(manifest, &w.var) {
            return true;
        }
    }
    if let Some(ref largs) = bl.args {
        largs.iter().any(|la| launch_arg_uses_non_bucket_var(manifest, call, la))
    } else {
        call.args.iter().any(|ca| call_arg_uses_non_bucket_var(manifest, ca))
    }
}

/// Validated cross-device peer copy arguments resolved for `extern:peer_copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PeerCopyPlan {
    pub(super) src_dev: u32,
    pub(super) src_ptr: CUdeviceptr,
    pub(super) dst_dev: u32,
    pub(super) dst_ptr: CUdeviceptr,
    pub(super) bytes: usize,
}

pub(super) fn validate_peer_copy_args(args: &[RVal], src_dev: u32, dst_dev: u32) -> Result<PeerCopyPlan, ExecError> {
    if args.len() != 3 {
        return Err(ExecError::InvalidArg(format!(
            "extern:peer_copy expects 3 args [src, dst, bytes], got {}",
            args.len()
        )));
    }
    let (src_ptr, src_bytes) = match args[0] {
        RVal::Ptr { dev_ptr, bytes, .. } if dev_ptr != 0 => (dev_ptr, bytes),
        RVal::Ptr { .. } => {
            return Err(ExecError::InvalidArg("extern:peer_copy src device pointer is null".into()));
        }
        other => {
            return Err(ExecError::InvalidArg(format!("extern:peer_copy arg0 must be ptr, got {other:?}")));
        }
    };
    let (dst_ptr, dst_bytes) = match args[1] {
        RVal::Ptr { dev_ptr, bytes, .. } if dev_ptr != 0 => (dev_ptr, bytes),
        RVal::Ptr { .. } => {
            return Err(ExecError::InvalidArg("extern:peer_copy dst device pointer is null".into()));
        }
        other => {
            return Err(ExecError::InvalidArg(format!("extern:peer_copy arg1 must be ptr, got {other:?}")));
        }
    };
    if src_dev == dst_dev {
        return Err(ExecError::InvalidArg(format!(
            "extern:peer_copy requires distinct GPU devices for src and dst (both are device {src_dev})"
        )));
    }
    let copy_bytes_u64 = args[2].as_u64()?;
    if copy_bytes_u64 > src_bytes {
        return Err(ExecError::InvalidArg(format!(
            "extern:peer_copy: bytes ({copy_bytes_u64}) exceeds src capacity ({src_bytes} B)"
        )));
    }
    if copy_bytes_u64 > dst_bytes {
        return Err(ExecError::InvalidArg(format!(
            "extern:peer_copy: bytes ({copy_bytes_u64}) exceeds dst capacity ({dst_bytes} B)"
        )));
    }
    let bytes = usize::try_from(copy_bytes_u64)
        .map_err(|_| ExecError::InvalidArg("extern:peer_copy bytes overflows usize".into()))?;
    Ok(PeerCopyPlan { src_dev, src_ptr, dst_dev, dst_ptr, bytes })
}

pub(super) fn bind_device_ctx(
    primary: &CudaContext,
    sec: Option<&Arc<CudaContext>>,
) -> Result<CudaContextGuard, ExecError> {
    match sec {
        Some(c) => Ok(c.make_current_guard()?),
        None => Ok(primary.make_current_guard()?),
    }
}

pub(super) struct CublasBf16Args {
    pub(super) a: u64,
    pub(super) w: u64,
    pub(super) c: u64,
    pub(super) m: u64,
    pub(super) n: u64,
    pub(super) k: u64,
    pub(super) ldc: u64,
    pub(super) a_stride: u64,
}

pub(super) fn parse_cublaslt_bf16_args(entry: &str, args: &[RVal]) -> Result<CublasBf16Args, ExecError> {
    match args {
        [a, w, c, m, n, k] => Ok(CublasBf16Args {
            a: a.as_dev_ptr()?,
            w: w.as_dev_ptr()?,
            c: c.as_dev_ptr()?,
            m: m.as_u64()?,
            n: n.as_u64()?,
            k: k.as_u64()?,
            ldc: n.as_u64()?,
            a_stride: k.as_u64()?,
        }),
        [a, w, c, m, n, k, ldc] => Ok(CublasBf16Args {
            a: a.as_dev_ptr()?,
            w: w.as_dev_ptr()?,
            c: c.as_dev_ptr()?,
            m: m.as_u64()?,
            n: n.as_u64()?,
            k: k.as_u64()?,
            ldc: ldc.as_u64()?,
            a_stride: k.as_u64()?,
        }),
        [a, w, c, m, n, k, ldc, a_stride] => Ok(CublasBf16Args {
            a: a.as_dev_ptr()?,
            w: w.as_dev_ptr()?,
            c: c.as_dev_ptr()?,
            m: m.as_u64()?,
            n: n.as_u64()?,
            k: k.as_u64()?,
            ldc: ldc.as_u64()?,
            a_stride: a_stride.as_u64()?,
        }),
        _ => Err(ExecError::InvalidArg(format!(
            "{entry} expects 6..=8 args [a, w, c, m, n, k, (ldc), (a_stride)], got {}",
            args.len()
        ))),
    }
}

pub(super) struct CublasFp8Args {
    pub(super) a: u64,
    pub(super) w: u64,
    pub(super) c: u64,
    pub(super) sa: u64,
    pub(super) sw: u64,
    pub(super) m: u64,
    pub(super) n: u64,
    pub(super) k: u64,
    pub(super) ldc: u64,
}

pub(super) fn parse_cublaslt_fp8_args(entry: &str, args: &[RVal]) -> Result<CublasFp8Args, ExecError> {
    match args {
        [a, w, c, sa, sw, m, n, k] => Ok(CublasFp8Args {
            a: a.as_dev_ptr()?,
            w: w.as_dev_ptr()?,
            c: c.as_dev_ptr()?,
            sa: sa.as_dev_ptr()?,
            sw: sw.as_dev_ptr()?,
            m: m.as_u64()?,
            n: n.as_u64()?,
            k: k.as_u64()?,
            ldc: n.as_u64()?,
        }),
        [a, w, c, sa, sw, m, n, k, ldc] => Ok(CublasFp8Args {
            a: a.as_dev_ptr()?,
            w: w.as_dev_ptr()?,
            c: c.as_dev_ptr()?,
            sa: sa.as_dev_ptr()?,
            sw: sw.as_dev_ptr()?,
            m: m.as_u64()?,
            n: n.as_u64()?,
            k: k.as_u64()?,
            ldc: ldc.as_u64()?,
        }),
        _ => Err(ExecError::InvalidArg(format!(
            "{entry} expects 8 or 9 args [a, w, c, a_scale, w_scale, m, n, k, (ldc)], got {}",
            args.len()
        ))),
    }
}
