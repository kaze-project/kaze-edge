//! Program execution lifecycle, transient VMM borrowing, CUDA Graph capture/replay, and prewarm.

use super::*;

impl Engine {
    /// Executes all `derive: true` programs in deterministic manifest order unless
    /// `skip_if_completed` is true (e.g., weights were loaded from a post-`derive` `.kew`),
    /// frees all `BufferKind::Source` allocations, and reclaims any freed VRAM into auto-sized
    /// `vram_vmm` `BytePool` states.
    pub fn run_derive_programs(&mut self, skip_if_completed: bool) -> Result<usize, ExecError> {
        if self.derive_executed {
            return Ok(0);
        }
        if skip_if_completed {
            let _ = self.memory.release_source_buffers()?;
            let reclaimed = self.memory.reclaim_free_vram_for_byte_pools()?;
            if reclaimed > 0 {
                self.refresh_state_active_bytes_from_memory()?;
                self.state_capacity_dirty = true;
            }
            if self.graphs.is_empty() {
                self.last_layout_epoch = self.memory.layout_epoch();
            }
            self.derive_executed = true;
            return Ok(0);
        }
        let init_vars = default_init_vars(self.verified.manifest(), self.protocol.as_ref());
        let names: Vec<String> = if let Some(proto) = &self.protocol {
            proto.derive_programs.clone()
        } else {
            self.verified.manifest().programs.iter().filter(|(_, p)| p.derive).map(|(n, _)| n.clone()).collect()
        };
        for pname in &names {
            self.run_program(pname, &init_vars)?;
        }
        for pname in &names {
            if let Some(&(pid, _)) = self.programs.get(pname) {
                self.graphs.retain(|k, _| k.prog_id != pid);
                self.prewarmed_configs.retain(|(id, _)| *id != pid);
            }
        }
        let _ = self.memory.release_source_buffers()?;
        let reclaimed = self.memory.reclaim_free_vram_for_byte_pools()?;
        if reclaimed > 0 {
            self.refresh_state_active_bytes_from_memory()?;
            self.state_capacity_dirty = true;
        }
        if self.graphs.is_empty() {
            self.last_layout_epoch = self.memory.layout_epoch();
        }
        self.derive_executed = true;
        self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        Ok(names.len())
    }

    /// Executes all `init: true` programs in deterministic manifest order.
    pub fn run_init_programs(&mut self) -> Result<usize, ExecError> {
        let init_vars = default_init_vars(self.verified.manifest(), self.protocol.as_ref());
        let names: Vec<String> = if let Some(proto) = &self.protocol {
            proto.init_programs.clone()
        } else {
            self.verified.manifest().programs.iter().filter(|(_, p)| p.init).map(|(n, _)| n.clone()).collect()
        };
        for pname in &names {
            self.run_program(pname, &init_vars)?;
        }
        Ok(names.len())
    }

    /// Resets all per-sequence mutable state (`PerSeq` / `PagedTokens` states and their host
    /// backings, non-weight/non-preserved carry & workspace/output/input buffers, op scratches,
    /// mailboxes, and non-preserved `init: true` calls) between independent prompts while
    /// keeping loaded weights and captured CUDA Graphs intact.
    ///
    /// When `preserve_expert_cache` is `true`, `byte_pool` states, carry buffers declared with
    /// `preserve_on_reset: true`, and `init: true` calls declared with `preserve_on_reset: true`
    /// remain intact across prompts. When `false`, everything is reset.
    pub fn reset_sequence_state(&mut self, preserve_expert_cache: bool) -> Result<(), ExecError> {
        self.last_staged_inputs.clear();
        self.ctx.bind()?;
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;

        // Wait for all prior GPU work on every lane (across primary and secondary GPUs) before clearing memory.
        for (idx, lane) in self.lanes.iter().enumerate() {
            // SAFETY: `lane.stream` is a valid CUDA stream on the bound context.
            let rc = unsafe { (drv.cuStreamSynchronize)(lane.stream) };
            drv.check(rc, &format!("cuStreamSynchronize(lane {idx} before reset_sequence_state)"))?;
        }
        for (&dev_id, sec) in &self.secondary_devices {
            let _g = sec.ctx.make_current_guard()?;
            for (idx, lane) in sec.lanes.iter().enumerate() {
                // SAFETY: `lane.stream` is a valid CUDA stream on `sec.ctx`.
                let rc = unsafe { (drv.cuStreamSynchronize)(lane.stream) };
                drv.check(rc, &format!("cuStreamSynchronize(dev {dev_id} lane {idx} before reset_sequence_state)"))?;
            }
        }

        let preserved_carry_bufs: BTreeSet<String> = if preserve_expert_cache {
            if let Some(proto) = &self.protocol {
                proto.preserved_carry_buffers.clone()
            } else {
                self.verified
                    .manifest()
                    .buffers
                    .iter()
                    .filter(|(_, b)| b.kind == BufferKind::Carry && b.preserve_on_reset)
                    .map(|(n, _)| n.clone())
                    .collect()
            }
        } else {
            BTreeSet::new()
        };

        // 1. Zero per-sequence persistent states (`PagedTokens` / `PerSeq` + full host backings).
        for (sname, sspec) in &self.verified.manifest().states {
            if preserve_expert_cache && matches!(sspec, StateSpec::BytePool { .. }) {
                continue;
            }
            if let Some(st) = self.memory.state(sname) {
                if st.base_dev_ptr != 0 && st.active_bytes > 0 {
                    let dev_len = usize::try_from(st.active_bytes).map_err(|_| {
                        ExecError::InvalidArg(format!("state `{sname}` active_bytes {} exceeds usize", st.active_bytes))
                    })?;
                    let st_dev = self
                        .memory
                        .state_device(sname)
                        .or_else(|| self.verified.manifest().arenas.get(sspec.arena()).and_then(Arena::device))
                        .unwrap_or(self.primary_device);
                    if let Some(sec) = self.secondary_devices.get(&st_dev) {
                        let _g = sec.ctx.make_current_guard()?;
                        let sec_stream = sec.lanes[0].stream;
                        // SAFETY: `st.base_dev_ptr` is mapped for at least `dev_len` bytes on `sec.ctx`.
                        let rc = unsafe { (drv.cuMemsetD8Async)(st.base_dev_ptr, 0, dev_len, sec_stream) };
                        drv.check(rc, &format!("cuMemsetD8Async(state {sname} dev {st_dev})"))?;
                    } else {
                        // SAFETY: `st.base_dev_ptr` is mapped for at least `dev_len` bytes on `stream0`.
                        let rc = unsafe { (drv.cuMemsetD8Async)(st.base_dev_ptr, 0, dev_len, stream0) };
                        drv.check(rc, &format!("cuMemsetD8Async(state {sname})"))?;
                    }
                }
                if st.backing_host_ptr.is_some() && st.backing_bytes > 0 {
                    self.memory.zero_state_backing(sname)?;
                }
            }
        }

        // 2. Zero all non-weight/non-source, non-preserved buffers (per-sequence carry, workspace,
        //    output, and input buffers except `fill: "state_capacity"` / `fill: "offload_policy"`).
        for (bname, bspec) in &self.verified.manifest().buffers {
            if matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
                continue;
            }
            if preserved_carry_bufs.contains(bname) {
                continue;
            }
            if matches!(bspec.fill, Some(Fill::StateCapacity | Fill::OffloadPolicy)) {
                continue;
            }
            if let Some(addr) = self.memory.buffer(bname) {
                if addr.bytes == 0 {
                    continue;
                }
                if addr.host_ptr.is_some() {
                    // Route through `ExecMemory::zero_buffer` so `pin_strategy: "none"` anonymous
                    // host buffers use `madvise(MADV_DONTNEED)` without faulting RSS.
                    self.memory.zero_buffer(bname)?;
                } else if addr.dev_ptr != 0 {
                    let len = usize::try_from(addr.bytes).map_err(|_| {
                        ExecError::InvalidArg(format!("buffer `{bname}` byte size {} exceeds usize", addr.bytes))
                    })?;
                    let buf_dev = self
                        .memory
                        .buffer_device(bname)
                        .or_else(|| self.verified.manifest().arenas.get(&bspec.arena).and_then(Arena::device))
                        .unwrap_or(self.primary_device);
                    if let Some(sec) = self.secondary_devices.get(&buf_dev) {
                        let _g = sec.ctx.make_current_guard()?;
                        let sec_stream = sec.lanes[0].stream;
                        // SAFETY: `addr.dev_ptr` is valid for `len` bytes on `sec.ctx`.
                        let rc = unsafe { (drv.cuMemsetD8Async)(addr.dev_ptr, 0, len, sec_stream) };
                        drv.check(rc, &format!("cuMemsetD8Async(buf {bname} dev {buf_dev})"))?;
                    } else {
                        // SAFETY: `addr.dev_ptr` is valid for `len` bytes on `stream0`.
                        let rc = unsafe { (drv.cuMemsetD8Async)(addr.dev_ptr, 0, len, stream0) };
                        drv.check(rc, &format!("cuMemsetD8Async(buf {bname})"))?;
                    }
                }
            }
        }

        // 3. Zero op-private scratches (if any), routed by host vs device allocation.
        for ((op_name, sc_name), sc) in &self.op_scratches {
            if sc.bytes == 0 {
                continue;
            }
            let len = usize::try_from(sc.bytes).map_err(|_| {
                ExecError::InvalidArg(format!("scratch `{op_name}.{sc_name}` size {} exceeds usize", sc.bytes))
            })?;
            if let Some(hptr) = sc.host_ptr {
                if !hptr.is_null() {
                    // SAFETY: `hptr` owns at least `len` writable host bytes and all GPU work is synced.
                    unsafe {
                        std::ptr::write_bytes(hptr, 0, len);
                    }
                }
            } else if sc.dev_ptr != 0 {
                if sc.dev_id != self.primary_device {
                    let sec = self.secondary_devices.get(&sc.dev_id).ok_or_else(|| {
                        ExecError::InvalidArg(format!(
                            "scratch `{op_name}.{sc_name}` references unprovisioned CUDA device {}",
                            sc.dev_id
                        ))
                    })?;
                    let _g = sec.ctx.make_current_guard()?;
                    let sec_stream = sec.lanes[0].stream;
                    // SAFETY: `sc.dev_ptr` was allocated with size `len` on `sec.ctx`, synced below.
                    let rc = unsafe { (drv.cuMemsetD8Async)(sc.dev_ptr, 0, len, sec_stream) };
                    drv.check(rc, &format!("cuMemsetD8Async(scratch {op_name}.{sc_name} dev {})", sc.dev_id))?;
                } else {
                    // SAFETY: `sc.dev_ptr` was allocated with size `len` by `allocate_op_scratches`.
                    let rc = unsafe { (drv.cuMemsetD8Async)(sc.dev_ptr, 0, len, stream0) };
                    drv.check(rc, &format!("cuMemsetD8Async(scratch {op_name}.{sc_name})"))?;
                }
            }
        }

        // Synchronize async memsets across all devices and publish host writes before re-running `init` kernels.
        // SAFETY: `stream0` is a valid stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
        drv.check(rc, "cuStreamSynchronize(after reset_sequence_state memset)")?;
        for (&dev_id, sec) in &self.secondary_devices {
            let _g = sec.ctx.make_current_guard()?;
            // SAFETY: `sec.lanes[0].stream` is a valid stream on `sec.ctx`.
            let rc_sec = unsafe { (drv.cuStreamSynchronize)(sec.lanes[0].stream) };
            drv.check(rc_sec, &format!("cuStreamSynchronize(dev {dev_id} after reset_sequence_state memset)"))?;
        }
        if let Some(ref mut slab) = self.fill_staging {
            slab.reset_after_sync();
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        // Restore any `reset_before_exec` mailbox sentinels, `state_capacity`, and `offload_policy` scalars.
        self.memory.reset_mailboxes();
        self.state_capacity_dirty = true;
        self.offload_policy_dirty = true;
        self.sync_state_capacity_buffers()?;
        self.sync_offload_policy_buffers()?;
        self.flush_staged_fills()?;

        // 4. Re-run non-preserved calls from every `init: true` program.
        //    Captured CUDA Graphs in `self.graphs` stay intact and reused across all prompts!
        let init_vars = default_init_vars(self.verified.manifest(), self.protocol.as_ref());
        let init_prog_names: Vec<String> = if let Some(proto) = &self.protocol {
            proto.init_programs.clone()
        } else {
            self.verified.manifest().programs.iter().filter(|(_, p)| p.init).map(|(n, _)| n.clone()).collect()
        };
        let init_progs: Vec<(String, ProgramSpec)> = init_prog_names
            .into_iter()
            .filter_map(|pname| {
                let pspec = self.verified.manifest().programs.get(&pname)?;
                let filtered = filter_init_program_for_reset(pspec, preserve_expert_cache);
                (!filtered.calls.is_empty()).then_some((pname, filtered))
            })
            .collect();

        for (pname, filtered_prog) in init_progs {
            self.run_adhoc_eager_program(&format!("reset:{pname}"), &filtered_prog, &init_vars)?;
        }

        Ok(())
    }

    /// Invalidates ONLY preserved expert-cache metadata (`BufferKind::Carry` buffers and
    /// `init: true` calls marked `preserve_on_reset: true`) without disturbing live KV/GDN
    /// sequence states. Called after a transient VMM borrow shrinks and regrows a `BytePool`
    /// donor (`zero_on_grow = false`) whose newly mapped tail frames hold uninitialized VRAM.
    fn invalidate_preserved_cache_metadata(&mut self) -> Result<(), ExecError> {
        let preserved_carry_bufs: BTreeSet<String> = if let Some(proto) = &self.protocol {
            proto.preserved_carry_buffers.clone()
        } else {
            self.verified
                .manifest()
                .buffers
                .iter()
                .filter(|(_, b)| b.kind == BufferKind::Carry && b.preserve_on_reset)
                .map(|(n, _)| n.clone())
                .collect()
        };

        let init_prog_names: Vec<String> = if let Some(proto) = &self.protocol {
            proto.init_programs.clone()
        } else {
            self.verified.manifest().programs.iter().filter(|(_, p)| p.init).map(|(n, _)| n.clone()).collect()
        };
        let preserved_init_progs: Vec<(String, ProgramSpec)> = init_prog_names
            .into_iter()
            .filter_map(|pname| {
                let pspec = self.verified.manifest().programs.get(&pname)?;
                let filtered = filter_init_program_for_preserved_cache_only(pspec);
                (!filtered.calls.is_empty()).then_some((pname, filtered))
            })
            .collect();

        if preserved_carry_bufs.is_empty() && preserved_init_progs.is_empty() {
            return Ok(());
        }

        self.ctx.bind()?;
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;
        self.sync_all_lanes()?;

        for bname in &preserved_carry_bufs {
            let Some(bspec) = self.verified.manifest().buffers.get(bname) else {
                continue;
            };
            let Some(addr) = self.memory.buffer(bname) else {
                continue;
            };
            if addr.bytes == 0 {
                continue;
            }
            if addr.host_ptr.is_some() {
                self.memory.zero_buffer(bname)?;
            } else if addr.dev_ptr != 0 {
                let len = usize::try_from(addr.bytes).map_err(|_| {
                    ExecError::InvalidArg(format!(
                        "preserved carry buffer `{bname}` byte size {} exceeds usize",
                        addr.bytes
                    ))
                })?;
                let buf_dev = self
                    .memory
                    .buffer_device(bname)
                    .or_else(|| self.verified.manifest().arenas.get(&bspec.arena).and_then(Arena::device))
                    .unwrap_or(self.primary_device);
                if let Some(sec) = self.secondary_devices.get(&buf_dev) {
                    let _g = sec.ctx.make_current_guard()?;
                    let sec_stream = sec.lanes[0].stream;
                    // SAFETY: `addr.dev_ptr` is valid for `len` bytes on `sec.ctx`.
                    let rc = unsafe { (drv.cuMemsetD8Async)(addr.dev_ptr, 0, len, sec_stream) };
                    drv.check(rc, &format!("cuMemsetD8Async(preserved carry {bname} dev {buf_dev})"))?;
                } else {
                    // SAFETY: `addr.dev_ptr` is valid for `len` bytes on `stream0`.
                    let rc = unsafe { (drv.cuMemsetD8Async)(addr.dev_ptr, 0, len, stream0) };
                    drv.check(rc, &format!("cuMemsetD8Async(preserved carry {bname})"))?;
                }
            }
        }

        // SAFETY: `stream0` is a valid stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
        drv.check(rc, "cuStreamSynchronize(after preserved carry invalidation)")?;
        for (&dev_id, sec) in &self.secondary_devices {
            let _g = sec.ctx.make_current_guard()?;
            // SAFETY: `sec.lanes[0].stream` is a valid stream on `sec.ctx`.
            let rc_sec = unsafe { (drv.cuStreamSynchronize)(sec.lanes[0].stream) };
            drv.check(rc_sec, &format!("cuStreamSynchronize(dev {dev_id} after preserved carry invalidation)"))?;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        if !preserved_init_progs.is_empty() {
            let init_vars = default_init_vars(self.verified.manifest(), self.protocol.as_ref());
            for (pname, filtered_prog) in preserved_init_progs {
                self.run_adhoc_eager_program(&format!("invalidate_cache:{pname}"), &filtered_prog, &init_vars)?;
            }
        }
        Ok(())
    }

    fn run_adhoc_eager_program(
        &mut self,
        label: &str,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        let effective_vars = normalize_vars(self.verified.manifest(), vars, false);
        self.prewarm_program_cuda_state(None, prog, &effective_vars)?;

        self.step_counter += 1;
        let step_id = self.step_counter;

        self.memory.reset_mailboxes();
        for wname in &prog.active_workers {
            if let Some(w) = self.workers.get(wname) {
                w.reset_for_step();
            }
        }
        self.sync_dirty_control_buffers_before_arm()?;

        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;
        let mut guard = ArmedWorkersGuard::new(drv, stream0);
        for sec in self.secondary_devices.values() {
            guard.push_secondary_ctx(Arc::clone(&sec.ctx));
        }
        for wname in &prog.active_workers {
            let w = self
                .workers
                .get(wname)
                .ok_or_else(|| ExecError::Worker(format!("program `{label}` lists unknown active_worker `{wname}`")))?;
            w.arm(step_id)?;
            guard.push_worker(Arc::clone(w));
        }
        if let Some(ref pool) = self.direct_cpu_pool {
            pool.arm_helpers();
            guard.set_direct_pool(Arc::clone(&pool.shared));
        }

        let mut no_hook: Option<EagerHook<'_>> = None;
        let mut eager_guard = self.issue_program_eager(prog, &effective_vars, &mut no_hook, &mut guard, false)?;
        guard.set_stream_launched();
        // SAFETY: `stream0` is a valid stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
        drv.check(rc, &format!("cuStreamSynchronize({label})"))?;
        guard.mark_stream_synced();
        eager_guard.mark_synced();
        drop(eager_guard);
        if let Some(ref mut slab) = self.fill_staging {
            slab.reset_after_sync();
        }

        let worker_err = guard.finish();
        if let Some(err) = worker_err {
            return Err(ExecError::Worker(err));
        }
        Ok(())
    }

    /// Executes a named program with the given dynamic `vars`, strictly adhering to the
    /// 5-step execution lifecycle (`Reset -> Update/ControlSync -> Arm -> Launch -> Sync/Quiesce`).
    pub fn run_program(&mut self, program_name: &str, vars: &BTreeMap<String, u64>) -> Result<(), ExecError> {
        self.run_program_with_hook(program_name, vars, None)
    }

    /// Executes a named program; when `eager_hook` is `Some` (debug/checkpoint dump mode),
    /// forces eager execution and calls `hook(call_idx, label, memory)` after matching calls.
    pub fn run_program_with_hook(
        &mut self,
        program_name: &str,
        vars: &BTreeMap<String, u64>,
        eager_hook: Option<EagerHook<'_>>,
    ) -> Result<(), ExecError> {
        // Bracket `t0` around the FULL step so `bench` never hides host setup/sync/teardown tax.
        let t0 = Instant::now();
        self.ctx.bind()?;

        let (prog_id, prog) = self
            .programs
            .get(program_name)
            .map(|(id, p)| (*id, Arc::clone(p)))
            .ok_or_else(|| ExecError::InvalidArg(format!("unknown program `{program_name}`")))?;

        let want_wait_timing = self.profile_gpu_waits && program_has_memop_wait(self.verified.manifest(), &prog);
        let uses_secondary = !self.secondary_devices.is_empty() && self.program_uses_secondary_device(&prog);
        let use_graph = prog.graph && !self.force_eager && eager_hook.is_none() && !want_wait_timing && !uses_secondary;

        if use_graph {
            // Fail closed on unsnapped `GraphMode::Bucket` vars to prevent unbounded graph explosion.
            validate_graph_bucket_vars(self.verified.manifest(), vars).map_err(ExecError::InvalidArg)?;
        }

        self.sync_if_layout_epoch_changed()?;
        self.auto_pin_required_state_backings(prog_id, vars)?;

        if self.state_capacity_dirty_flag.swap(false, Ordering::AcqRel) {
            self.state_capacity_dirty = true;
            self.refresh_state_active_bytes_from_memory()?;
        }
        if self.preserved_cache_dirty_flag.load(Ordering::Acquire) {
            self.invalidate_preserved_cache_metadata()?;
            self.preserved_cache_dirty_flag.store(false, Ordering::Release);
        }

        if prog.transient_vmm_states.is_empty() {
            return self.run_program_with_hook_inner(t0, program_name, prog_id, &prog, vars, eager_hook, use_graph);
        }

        let mut transient_guard = TransientVmmGuard::new(
            self.memory.clone(),
            self.state_active_bytes.clone(),
            Arc::clone(&self.state_capacity_dirty_flag),
            Arc::clone(&self.preserved_cache_dirty_flag),
        );
        let borrow_res = self.borrow_transient_vmm_states(&prog.transient_vmm_states, &mut transient_guard);
        let body_res = match borrow_res {
            Ok(()) => self.run_program_with_hook_inner(t0, program_name, prog_id, &prog, vars, eager_hook, use_graph),
            Err(e) => Err(e),
        };
        let reclaim_res = self.reclaim_transient_vmm_states(&mut transient_guard);
        body_res?;
        reclaim_res
    }

    /// Overrides the usable free VRAM slack seen by transient VMM borrow planning
    /// (`Some(0)` forces shrinking `expert_cache` via [`ElasticVmmLedger`] before growing
    /// transient VMM states; useful for deterministic tight-VRAM testing).
    pub fn set_transient_vmm_free_headroom_override(&mut self, bytes: Option<u64>) {
        self.transient_vmm_free_headroom_override = bytes;
    }

    /// Updates externally reserved VRAM bytes (e.g. via `POST /v1/vram {"reserve_mib": N}`) so
    /// transient VMM borrow planning never consumes VRAM reserved for external workloads.
    pub fn set_external_vram_reserved_bytes(&mut self, bytes: u64) {
        self.external_vram_reserved_bytes = bytes;
    }

    fn build_transient_vmm_ledger(
        &self,
        requests: &[TransientStateRequest],
    ) -> Result<(ElasticVmmLedger, u64), ExecError> {
        let manifest = self.verified.manifest();
        let transient_all: BTreeSet<&str> =
            manifest.programs.values().flat_map(|p| p.transient_vmm_states.iter().map(String::as_str)).collect();
        let gran = self.memory.vmm_granularity_bytes().max(DEFAULT_VMM_GRANULARITY_BYTES);
        let is_elastic_state = |sname: &str| {
            manifest
                .states
                .get(sname)
                .and_then(|st| manifest.arenas.get(st.arena()))
                .is_some_and(|a| matches!(a, Arena::VramVmm { .. }))
        };

        // Pick primary non-transient elastic KV / GDN / expert_cache states.
        let expert_state_name = self
            .protocol
            .as_ref()
            .and_then(|p| p.byte_pool_state.as_ref())
            .filter(|n| !transient_all.contains(n.as_str()) && is_elastic_state(n))
            .cloned()
            .or_else(|| {
                manifest
                    .states
                    .iter()
                    .find(|(n, st)| {
                        !transient_all.contains(n.as_str())
                            && matches!(st, StateSpec::BytePool { .. })
                            && is_elastic_state(n)
                    })
                    .map(|(n, _)| n.clone())
            });
        let kv_state_name = self
            .protocol
            .as_ref()
            .and_then(|p| p.kv_state.as_ref())
            .filter(|n| !transient_all.contains(n.as_str()) && is_elastic_state(n))
            .cloned()
            .or_else(|| {
                manifest
                    .states
                    .iter()
                    .find(|(n, st)| {
                        !transient_all.contains(n.as_str())
                            && matches!(st, StateSpec::PagedTokens { .. })
                            && is_elastic_state(n)
                    })
                    .map(|(n, _)| n.clone())
            });
        let gdn_state_name = self
            .protocol
            .as_ref()
            .and_then(|p| p.per_seq_state.as_ref())
            .filter(|n| !transient_all.contains(n.as_str()) && is_elastic_state(n))
            .cloned()
            .or_else(|| {
                manifest
                    .states
                    .iter()
                    .find(|(n, st)| {
                        !transient_all.contains(n.as_str())
                            && matches!(st, StateSpec::PerSeq { .. })
                            && is_elastic_state(n)
                    })
                    .map(|(n, _)| n.clone())
            });

        let kv_active = kv_state_name.as_deref().and_then(|n| self.memory.state(n)).map_or(0, |s| s.active_bytes);
        let gdn_active = gdn_state_name.as_deref().and_then(|n| self.memory.state(n)).map_or(0, |s| s.active_bytes);
        let expert_active =
            expert_state_name.as_deref().and_then(|n| self.memory.state(n)).map_or(0, |s| s.active_bytes);
        let expert_min = expert_state_name.as_deref().and_then(|n| self.memory.state_min_bytes(n)).unwrap_or(0);
        let expert_shrink_tail =
            expert_state_name.as_deref().and_then(|n| manifest.states.get(n)).is_none_or(|st| match st {
                StateSpec::BytePool { shrink_tail_first, .. } => *shrink_tail_first,
                _ => true,
            });

        let mut secondary_fixed = 0u64;
        for (sname, st) in &manifest.states {
            if transient_all.contains(sname.as_str()) || !is_elastic_state(sname) {
                continue;
            }
            let is_primary = kv_state_name.as_deref() == Some(sname.as_str())
                || gdn_state_name.as_deref() == Some(sname.as_str())
                || expert_state_name.as_deref() == Some(sname.as_str());
            if is_primary {
                continue;
            }
            let _ = st;
            secondary_fixed = secondary_fixed.saturating_add(self.memory.state(sname).map_or(0, |s| s.active_bytes));
        }

        let current_transient: u64 = requests.iter().map(|r| r.current_bytes).fold(0u64, u64::saturating_add);
        let total_grow_needed: u64 =
            requests.iter().map(|r| r.target_bytes.saturating_sub(r.current_bytes)).fold(0u64, u64::saturating_add);

        let live_vmm_used = kv_active
            .saturating_add(gdn_active)
            .saturating_add(secondary_fixed)
            .saturating_add(expert_active)
            .saturating_add(current_transient);
        let usable_free = match self.transient_vmm_free_headroom_override {
            Some(v) => v,
            None => match self.ctx.mem_info() {
                Ok((free, _)) => {
                    let net_free = free.saturating_sub(self.external_vram_reserved_bytes);
                    if expert_state_name.is_some() && expert_active > expert_min {
                        net_free.saturating_sub(TRANSIENT_VRAM_SAFETY_RESERVE_BYTES)
                    } else {
                        net_free
                    }
                }
                Err(_) => total_grow_needed,
            },
        };
        // Only engage donor chunk alignment when free headroom alone cannot satisfy the borrow;
        // when donor shrinking IS required, honor the actual `VramVmmPool::chunk_bytes()` of the
        // donor pool so `shrink_tail_to` always unmaps complete physical VMM handles.
        let chunk_bytes = if total_grow_needed > usable_free {
            if let Some(ref ename) = expert_state_name {
                let pool_chunk = self
                    .memory
                    .state_vmm_chunk_bytes(ename)
                    .or_else(|| {
                        manifest.states.get(ename).and_then(|st| manifest.arenas.get(st.arena())).and_then(
                            |a| match a {
                                Arena::VramVmm { chunk_mib, .. } => Some((*chunk_mib).saturating_mul(1024 * 1024)),
                                _ => None,
                            },
                        )
                    })
                    .unwrap_or(gran);
                let aligned_mc = align_up(pool_chunk.max(gran), gran).unwrap_or(gran);
                if expert_active >= aligned_mc {
                    aligned_mc
                } else {
                    gran
                }
            } else {
                gran
            }
        } else {
            gran
        };
        // Keep unaligned `usable_free` out of `total_vmm_bytes` (where `ElasticVmmLedger::new`'s
        // `align_down(..., chunk_bytes)` would truncate up to `chunk_bytes - 1` of live free VRAM!)
        // and forward it directly as exact `external_free_bytes` slack into `plan_transient_borrow_with_free_headroom`.
        let total_vmm_bytes = live_vmm_used.max(chunk_bytes);

        let cfg = VmmLedgerConfig {
            total_vmm_bytes,
            chunk_bytes,
            expert_cache_min_bytes: expert_min,
            expert_cache_max_bytes: expert_state_name.as_ref().map(|_| expert_active.max(expert_min)),
            kv_min_bytes: kv_active,
            kv_initial_bytes: kv_state_name.as_ref().map(|_| kv_active),
            kv_max_bytes: kv_state_name.as_ref().map(|_| kv_active),
            gdn_min_bytes: gdn_active,
            gdn_initial_bytes: gdn_state_name.as_ref().map(|_| gdn_active),
            gdn_max_bytes: gdn_state_name.as_ref().map(|_| gdn_active),
            kv_state_name,
            gdn_state_name,
            expert_cache_state_name: expert_state_name,
            secondary_vmm_fixed_bytes: secondary_fixed,
            shrink_tail_first: expert_shrink_tail,
            ..VmmLedgerConfig::default()
        };
        let mut ledger = ElasticVmmLedger::new(cfg)
            .map_err(|e| ExecError::InvalidArg(format!("transient ElasticVmmLedger init failed: {e}")))?;
        ledger.resync_active_bytes(kv_active, gdn_active, expert_active);
        Ok((ledger, usable_free))
    }

    fn apply_vmm_resize_actions(&mut self, actions: &[VmmResizeAction]) -> Result<(), ExecError> {
        for act in actions {
            match act {
                VmmResizeAction::ShrinkState { state_name, target_bytes, .. } => {
                    let actual = self.set_state_active_bytes(state_name, *target_bytes)?;
                    if actual > *target_bytes {
                        return Err(ExecError::InvalidArg(format!(
                            "transient VMM shrink of `{state_name}` to {target_bytes} B only reached {actual} B \
                             (pool chunk granularity mismatch)"
                        )));
                    }
                }
                VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                    let _ = self.set_state_active_bytes(state_name, *target_bytes)?;
                }
                VmmResizeAction::UpdateStateCapacityScalar { .. } => {
                    self.state_capacity_dirty = true;
                }
            }
        }
        Ok(())
    }

    fn borrow_transient_vmm_states(
        &mut self,
        state_names: &[String],
        guard: &mut TransientVmmGuard,
    ) -> Result<(), ExecError> {
        let mut requests = Vec::with_capacity(state_names.len());
        for st_name in state_names {
            let st = self
                .memory
                .state(st_name)
                .ok_or_else(|| ExecError::InvalidArg(format!("transient VMM state `{st_name}` not found in memory")))?;
            let reclaim_bytes = self.memory.state_min_bytes(st_name).unwrap_or(0);
            let target_bytes =
                if st.active_bytes == 0 && st.reserved_bytes > 0 { st.reserved_bytes } else { st.active_bytes };
            requests.push(TransientStateRequest {
                state_name: st_name.clone(),
                current_bytes: st.active_bytes,
                target_bytes,
                reclaim_bytes,
            });
        }

        let (mut ledger, usable_free) = self.build_transient_vmm_ledger(&requests)?;
        let plan = ledger
            .plan_transient_borrow_with_free_headroom(&requests, usable_free)
            .map_err(|e| ExecError::InvalidArg(format!("transient VMM borrow rejected by ElasticVmmLedger: {e}")))?;
        let donor_shrunk = plan.borrow_actions.iter().any(|act| match act {
            VmmResizeAction::ShrinkState { state_name, from_bytes, target_bytes, .. } => {
                target_bytes < from_bytes
                    && matches!(self.verified.manifest().states.get(state_name), Some(StateSpec::BytePool { .. }))
            }
            _ => false,
        });
        guard.reclaim_actions = plan.reclaim_actions;
        guard.donor_byte_pool_shrunk = donor_shrunk;
        self.apply_vmm_resize_actions(&plan.borrow_actions)?;
        if self.state_capacity_dirty && !self.state_capacity_targets.is_empty() {
            self.sync_state_capacity_buffers()?;
        }
        Ok(())
    }

    fn reclaim_transient_vmm_states(&mut self, guard: &mut TransientVmmGuard) -> Result<(), ExecError> {
        guard.reclaimed = true;
        let donor_shrunk = guard.donor_byte_pool_shrunk;
        let actions = std::mem::take(&mut guard.reclaim_actions);
        let mut first_err: Option<ExecError> = None;
        for act in actions {
            match act {
                VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
                | VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                    if let Err(e) = self.set_state_active_bytes(&state_name, target_bytes) {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
                VmmResizeAction::UpdateStateCapacityScalar { .. } => {
                    self.state_capacity_dirty = true;
                }
            }
        }
        if self.state_capacity_dirty && !self.state_capacity_targets.is_empty() {
            if let Err(e) = self.sync_state_capacity_buffers().and_then(|()| self.flush_staged_fills()) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        // When a `BytePool` donor (`expert_cache`, `zero_on_grow = false`) was shrunk and regrown,
        // newly mapped tail frames hold uninitialized VRAM; invalidate preserved cache metadata so
        // subsequent decode steps never read stale entries from uninitialized tail frames.
        if donor_shrunk {
            if let Err(e) = self.invalidate_preserved_cache_metadata() {
                // Keep dirty flag armed so the next `run_program` retries invalidation even if an
                // earlier `body_res?` masks `reclaim_res`.
                self.preserved_cache_dirty_flag.store(true, Ordering::Release);
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        self.stats.last_telemetry.vram_vmm_mib = self.cached_vram_vmm_bytes as f64 / (1024.0 * 1024.0);
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_program_with_hook_inner(
        &mut self,
        t0: Instant,
        program_name: &str,
        prog_id: usize,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
        mut eager_hook: Option<EagerHook<'_>>,
        use_graph: bool,
    ) -> Result<(), ExecError> {
        self.sync_if_layout_epoch_changed()?;
        if self.memory_mut_touched {
            self.refresh_state_active_bytes_from_memory()?;
            self.memory_mut_touched = false;
        }
        let graph_key = self.make_graph_key(prog_id, vars);
        let update_vals = self.extract_update_vals(vars);
        let mut cached_effective_vars: Option<BTreeMap<String, u64>> = None;

        // Cold path: eager execution OR first-time CUDA Graph capture (ZERO armed workers during prewarm/capture!).
        let graph_missing = use_graph && !self.graphs.contains_key(&graph_key);
        if !use_graph || graph_missing {
            if graph_missing {
                // Ensure `stream0` is completely quiescent before `cuStreamBeginCapture_v2`.
                self.flush_staged_fills()?;
            }
            let eff = normalize_vars(self.verified.manifest(), vars, use_graph);
            self.prewarm_program_cuda_state(Some(prog_id), prog, &eff)?;
            if graph_missing {
                let captured = self.capture_graph(prog, &eff, &update_vals)?;
                self.graphs.insert(graph_key.clone(), captured);
                self.stats.graph_captures += 1;
                self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
            }
            cached_effective_vars = Some(eff);
        }

        // Snapshot per-worker counters into pre-allocated buffer (0 allocs!) for accurate per-step
        // `max_busy_ms` (wall span) and `sum_busy_ms` deltas.
        for (idx, w) in self.worker_list.iter().enumerate() {
            self.worker_pre_snap[idx] = WorkerPreSnap {
                cpu_busy_ns: w.cpu_busy_ns(),
                cpu_dispatches: w.cpu_dispatch_count(),
                dma_busy_ns: w.dma_busy_ns(),
                dma_bytes: w.dma_bytes_transferred(),
                nvme_busy_ns: w.nvme_busy_ns(),
                nvme_sectors: w.nvme_unique_sectors(),
                nvme_bytes: w.nvme_bytes_read(),
            };
        }
        self.direct_cpu_busy_ns = 0;
        self.direct_cpu_dispatches = 0;
        self.wait_timer_pool.reset();

        self.step_counter += 1;
        let step_id = self.step_counter;

        // STEP 1: Reset all `reset_before_exec` mailbox buffers (Host SeqCst) + worker counters.
        self.memory.reset_mailboxes();
        for wname in &prog.active_workers {
            if let Some(w) = self.workers.get(wname) {
                w.reset_for_step();
            }
        }

        // STEP 1.5 (BEFORE arming workers!):
        // - Sync dirty `state_capacity`/`offload_policy` buffers asynchronously via pinned staging.
        // - Perform single-lookup `update_on` partial node updates strictly before arming workers.
        self.sync_dirty_control_buffers_before_arm()?;
        let graph_exec = if use_graph {
            Some(self.update_graph_nodes_if_needed(&graph_key, prog, vars, &update_vals)?)
        } else {
            None
        };

        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;
        let mut guard = ArmedWorkersGuard::new(drv, stream0);
        for sec in self.secondary_devices.values() {
            guard.push_secondary_ctx(Arc::clone(&sec.ctx));
        }
        let exec_res = (|| -> Result<(), ExecError> {
            // STEP 2: Arm `active_workers` (ONLY during real launch/exec, NEVER during capture!).
            for wname in &prog.active_workers {
                let w = self.workers.get(wname).ok_or_else(|| {
                    ExecError::Worker(format!("program `{program_name}` lists unknown active_worker `{wname}`"))
                })?;
                w.arm(step_id)?;
                guard.push_worker(Arc::clone(w));
            }
            if !use_graph {
                if let Some(ref pool) = self.direct_cpu_pool {
                    pool.arm_helpers();
                    guard.set_direct_pool(Arc::clone(&pool.shared));
                }
            }

            let do_step_timer = self.record_step_timing || self.profile_gpu_waits;

            // STEP 4: Single `cuGraphLaunch` OR eager multi-lane execution, optionally bracketed by CUDA timing events.
            if do_step_timer {
                // SAFETY: `step_timer.start` and `stream0` are valid handles on the bound CUDA context.
                let rc_start = unsafe { (drv.cuEventRecord)(self.step_timer.start, stream0) };
                drv.check(rc_start, "cuEventRecord(step_start)")?;
            }

            let mut eager_guard: Option<EagerEventsGuard> = None;
            if let Some(exec) = graph_exec {
                // SAFETY: `exec` is a valid instantiated graph executable for `stream0`.
                let rc_launch = unsafe { (drv.cuGraphLaunch)(exec, stream0) };
                drv.check(rc_launch, &format!("cuGraphLaunch({program_name})"))?;
                guard.set_stream_launched();
                self.stats.graph_launches += 1;
            } else {
                let eff = cached_effective_vars.as_ref().expect("eager path initialized cached_effective_vars");
                let eg = self.issue_program_eager(prog, eff, &mut eager_hook, &mut guard, true)?;
                guard.set_stream_launched();
                eager_guard = Some(eg);
                self.stats.eager_runs += 1;
            }

            // Record `step_timer.end` BEFORE `cuStreamSynchronize` so eager sync/event-drop never
            // pollutes `gpu_stream_wall_ms`.
            let end_err = if do_step_timer {
                // SAFETY: `step_timer.end` and `stream0` are valid handles on the bound CUDA context.
                let rc_end = unsafe { (drv.cuEventRecord)(self.step_timer.end, stream0) };
                drv.check(rc_end, "cuEventRecord(step_end)").err()
            } else {
                None
            };

            // STEP 5 (part A): Single `cuStreamSynchronize(stream0)` before disarming workers or destroying events.
            // SAFETY: `stream0` is a valid stream on the bound CUDA context.
            let rc_sync = unsafe { (drv.cuStreamSynchronize)(stream0) };
            drv.check(rc_sync, &format!("cuStreamSynchronize({program_name})"))?;
            guard.mark_stream_synced();
            if let Some(mut eg) = eager_guard {
                eg.mark_synced();
                drop(eg);
            }
            if let Some(ref mut slab) = self.fill_staging {
                slab.reset_after_sync();
            }
            if let Some(e) = end_err {
                return Err(e.into());
            }
            Ok(())
        })();

        // STEP 5 (part B): Always quiesce every armed worker and disarm `direct_cpu_pool`.
        let worker_err = guard.finish();

        // Aggregate cumulative stats + per-step max (wall span) and sum busy durations.
        let mut total_dispatches = 0u64;
        let mut total_dma_bytes = 0u64;
        let mut total_nvme_sectors = 0u64;
        let mut total_nvme_bytes = 0u64;

        let mut step_cpu_max_ns = 0u64;
        let mut step_cpu_sum_ns = 0u64;
        let mut step_cpu_dispatches = 0u64;
        let mut step_dma_max_ns = 0u64;
        let mut step_dma_sum_ns = 0u64;
        let mut step_dma_bytes = 0u64;
        let mut step_nvme_max_ns = 0u64;
        let mut step_nvme_sum_ns = 0u64;
        let mut step_nvme_sectors = 0u64;
        let mut step_nvme_bytes = 0u64;

        for (idx, w) in self.worker_list.iter().enumerate() {
            let pre = self.worker_pre_snap[idx];
            total_dispatches = total_dispatches.saturating_add(w.dispatch_count());

            let c_busy = w.cpu_busy_ns();
            let c_disp = w.cpu_dispatch_count();
            let c_delta = c_busy.saturating_sub(pre.cpu_busy_ns);
            step_cpu_max_ns = step_cpu_max_ns.max(c_delta);
            step_cpu_sum_ns = step_cpu_sum_ns.saturating_add(c_delta);
            step_cpu_dispatches = step_cpu_dispatches.saturating_add(c_disp.saturating_sub(pre.cpu_dispatches));

            let d_busy = w.dma_busy_ns();
            let d_bytes = w.dma_bytes_transferred();
            let d_delta = d_busy.saturating_sub(pre.dma_busy_ns);
            step_dma_max_ns = step_dma_max_ns.max(d_delta);
            step_dma_sum_ns = step_dma_sum_ns.saturating_add(d_delta);
            step_dma_bytes = step_dma_bytes.saturating_add(d_bytes.saturating_sub(pre.dma_bytes));
            total_dma_bytes = total_dma_bytes.saturating_add(d_bytes);

            let n_busy = w.nvme_busy_ns();
            let n_sec = w.nvme_unique_sectors();
            let n_bytes = w.nvme_bytes_read();
            let n_delta = n_busy.saturating_sub(pre.nvme_busy_ns);
            step_nvme_max_ns = step_nvme_max_ns.max(n_delta);
            step_nvme_sum_ns = step_nvme_sum_ns.saturating_add(n_delta);
            step_nvme_sectors = step_nvme_sectors.saturating_add(n_sec.saturating_sub(pre.nvme_sectors));
            step_nvme_bytes = step_nvme_bytes.saturating_add(n_bytes.saturating_sub(pre.nvme_bytes));
            total_nvme_sectors = total_nvme_sectors.saturating_add(n_sec);
            total_nvme_bytes = total_nvme_bytes.saturating_add(n_bytes);
        }
        self.stats.worker_dispatches = total_dispatches;
        self.stats.dma_bytes_transferred = total_dma_bytes;
        self.stats.nvme_unique_sectors = total_nvme_sectors;
        self.stats.nvme_bytes_read = total_nvme_bytes;

        let mut gpu_ms_f32 = 0.0f32;
        if exec_res.is_ok() && (self.record_step_timing || self.profile_gpu_waits) {
            // SAFETY: Both `step_timer.start` and `step_timer.end` have completed on `stream0`.
            let rc =
                unsafe { (drv.cuEventElapsedTime_v2)(&mut gpu_ms_f32, self.step_timer.start, self.step_timer.end) };
            if rc != CUDA_SUCCESS {
                gpu_ms_f32 = 0.0;
            }
        }
        let gpu_stream_wall_ms = f64::from(gpu_ms_f32.max(0.0));
        let gpu_wait_ms = if exec_res.is_ok() {
            self.wait_timer_pool.harvest_wait_ms(self.step_timer.start).min(gpu_stream_wall_ms)
        } else {
            self.wait_timer_pool.reset();
            0.0
        };
        let gpu_active_ms = (gpu_stream_wall_ms - gpu_wait_ms).max(0.0);
        let gpu_compute_ms = gpu_active_ms;

        let pcie_transfer_ms = step_dma_max_ns as f64 / 1e6;
        let pcie_transfer_sum_ms = step_dma_sum_ns as f64 / 1e6;
        let pcie_bytes = step_dma_bytes;
        let pcie_gbps = if pcie_transfer_ms > 0.0 { (pcie_bytes as f64) / (pcie_transfer_ms * 1e6) } else { 0.0 };

        // Include direct `cpu_cabi` call busy time & dispatch counts.
        let cpu_worker_ms = step_cpu_max_ns.saturating_add(self.direct_cpu_busy_ns) as f64 / 1e6;
        let cpu_worker_sum_ms = step_cpu_sum_ns.saturating_add(self.direct_cpu_busy_ns) as f64 / 1e6;
        let cpu_dispatches = step_cpu_dispatches.saturating_add(self.direct_cpu_dispatches);

        let nvme_io_ms = step_nvme_max_ns as f64 / 1e6;
        let nvme_io_sum_ms = step_nvme_sum_ns as f64 / 1e6;
        let nvme_unique_sectors = step_nvme_sectors;
        let nvme_bytes = step_nvme_bytes;
        let nvme_gbps = if nvme_io_ms > 0.0 { (nvme_bytes as f64) / (nvme_io_ms * 1e6) } else { 0.0 };

        if self.sample_proc_memory_per_step {
            self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
            self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        }
        let vram_vmm_mib = self.cached_vram_vmm_bytes as f64 / (1024.0 * 1024.0);
        let rss_hwm_mib = self.cached_rss_hwm_bytes as f64 / (1024.0 * 1024.0);

        let elapsed_secs = t0.elapsed().as_secs_f64();
        let elapsed_us = elapsed_secs * 1e6;
        let step_wall_ms = elapsed_secs * 1e3;

        self.stats.last_step_us = elapsed_us;
        self.stats.last_telemetry = StepTelemetry {
            step_wall_ms,
            gpu_stream_wall_ms,
            gpu_compute_ms,
            gpu_wait_ms,
            gpu_active_ms,
            pcie_transfer_ms,
            pcie_transfer_sum_ms,
            pcie_bytes,
            pcie_gbps,
            cpu_worker_ms,
            cpu_worker_sum_ms,
            cpu_dispatches,
            nvme_io_ms,
            nvme_io_sum_ms,
            nvme_unique_sectors,
            nvme_bytes,
            nvme_gbps,
            vram_vmm_mib,
            rss_hwm_mib,
        };
        if prog.step.is_some() {
            if self.stats.step_latencies_us.len() >= MAX_STEP_LATENCIES_HISTORY {
                self.stats.step_latencies_us.pop_front();
            }
            self.stats.step_latencies_us.push_back(elapsed_us);
        }

        exec_res?;
        if let Some(err) = worker_err {
            return Err(ExecError::Worker(err));
        }
        Ok(())
    }

    fn make_graph_key(&self, prog_id: usize, vars: &BTreeMap<String, u64>) -> GraphKey {
        let manifest = self.verified.manifest();
        let len = self.bucket_var_names.len();
        let buckets = if len <= 8 {
            let mut vals = [0u64; 8];
            for (i, vname) in self.bucket_var_names.iter().enumerate() {
                let vspec = &manifest.vars[vname];
                vals[i] = vars.get(vname).copied().unwrap_or_else(|| {
                    if vspec.buckets.is_empty() {
                        1
                    } else {
                        vspec.snap_bucket(1)
                    }
                });
            }
            SmallVarVals::Inline { len: len as u8, vals }
        } else {
            let mut vals = Vec::with_capacity(len);
            for vname in &self.bucket_var_names {
                let vspec = &manifest.vars[vname];
                vals.push(vars.get(vname).copied().unwrap_or_else(|| {
                    if vspec.buckets.is_empty() {
                        1
                    } else {
                        vspec.snap_bucket(1)
                    }
                }));
            }
            SmallVarVals::Heap(vals)
        };
        GraphKey { prog_id, buckets }
    }

    fn extract_update_vals(&self, vars: &BTreeMap<String, u64>) -> SmallVarVals {
        let manifest = self.verified.manifest();
        let len = self.update_var_names.len();
        if len <= 8 {
            let mut vals = [0u64; 8];
            for (i, vname) in self.update_var_names.iter().enumerate() {
                let vspec = &manifest.vars[vname];
                let raw = vars.get(vname).copied().unwrap_or(1);
                vals[i] = if vspec.buckets.is_empty() { raw } else { vspec.snap_bucket(raw) };
            }
            SmallVarVals::Inline { len: len as u8, vals }
        } else {
            let mut vals = Vec::with_capacity(len);
            for vname in &self.update_var_names {
                let vspec = &manifest.vars[vname];
                let raw = vars.get(vname).copied().unwrap_or(1);
                vals.push(if vspec.buckets.is_empty() { raw } else { vspec.snap_bucket(raw) });
            }
            SmallVarVals::Heap(vals)
        }
    }

    /// Pre-warms cuBLASLt contexts, algorithm heuristics, lazy-loaded cuBLASLt kernels, and
    /// dynamic shared-memory opt-ins for all active launches in `prog` on an idle GPU with
    /// ZERO armed workers (preventing `libcuda.so.1` context `pthread_rwlock` lock inversion
    /// against concurrent `dma` worker `cuMemcpyHtoDAsync_v2` calls during eager `prefill`).
    ///
    /// Routes ALL cuBLASLt prewarm outputs through [`PrewarmScratchGuard`] so live `Workspace`,
    /// `Output`, `State`, and `Carry` buffers are never clobbered between programs, prewarms
    /// actual `beta` (`0.0` vs `1.0`), and memoizes `(prog_id, vars)` completion.
    fn prewarm_program_cuda_state(
        &mut self,
        prog_id: Option<usize>,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        let memo_key = prog_id.map(|id| build_prewarm_memo_key(id, self.verified.manifest(), vars));
        if let Some(ref mk) = memo_key {
            if self.prewarmed_configs.contains(mk) {
                return Ok(());
            }
        }

        let mut touched_lanes: BTreeSet<(u32, usize)> = BTreeSet::new();
        let mut prewarm_scratches: BTreeMap<u32, PrewarmScratchGuard> = BTreeMap::new();
        prewarm_scratches.insert(self.primary_device, PrewarmScratchGuard::new(self.ctx.driver(), None));

        for call in &prog.calls {
            let op = self
                .ops
                .get(&call.op)
                .cloned()
                .ok_or_else(|| ExecError::InvalidArg(format!("unknown op `{}`", call.op)))?;
            let target_dev = self.call_target_device(call);

            for launch in &op.implementation.launches {
                if let Some(w) = launch.when() {
                    let val = vars.get(&w.var).copied().unwrap_or(0);
                    if !w.holds(val) {
                        continue;
                    }
                }

                match launch {
                    Launch::Module(ml) => self.prewarm_cubin_shared_mem(target_dev, ml, vars)?,
                    Launch::Builtin(bl) if bl.entry.starts_with("extern:cublaslt_") => {
                        let drv = self.ctx.driver();
                        let sec_ctx = self.secondary_devices.get(&target_dev).map(|s| Arc::clone(&s.ctx));
                        let scratch = prewarm_scratches
                            .entry(target_dev)
                            .or_insert_with(|| PrewarmScratchGuard::new(drv, sec_ctx));
                        self.prewarm_cublaslt_launch(target_dev, call, &op, bl, vars, &mut touched_lanes, scratch)?;
                    }
                    Launch::Builtin(_) => {}
                }
            }
        }

        for (dev_id, lane) in touched_lanes {
            let (sec_ctx, stream) = self.device_lane_stream(dev_id, lane)?;
            let _g = bind_device_ctx(&self.ctx, sec_ctx.as_ref())?;
            // SAFETY: `stream` is a valid stream on its owning CUDA context.
            let rc = unsafe { (self.ctx.driver().cuStreamSynchronize)(stream) };
            self.ctx.driver().check(rc, "cuStreamSynchronize(prewarm)")?;
        }
        for scratch in prewarm_scratches.values_mut() {
            scratch.streams.clear();
        }
        if let Some(mk) = memo_key {
            self.prewarmed_configs.insert(mk);
        }
        Ok(())
    }

    fn prewarm_cubin_shared_mem(
        &mut self,
        target_dev: u32,
        ml: &ModuleLaunch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        let manifest = self.verified.manifest();
        if !manifest.modules.get(&ml.module).is_some_and(|m| m.target == ModuleTarget::Cubin) {
            return Ok(());
        }
        let Some(s) = &ml.shared_mem else {
            return Ok(());
        };
        let env = EvalEnv { constants: &manifest.constants, vars, calib: &self.resolved_calib };
        let smem_u64 = s.eval(&env).map_err(|e| ExecError::InvalidArg(format!("shared_mem: {e}")))?;
        let smem = u32::try_from(smem_u64)
            .map_err(|_| ExecError::InvalidArg(format!("shared_mem value {smem_u64} exceeds u32::MAX")))?;
        if smem > 48 * 1024 {
            if target_dev == self.primary_device {
                let func = self.modules.get_cubin_func(&ml.module, &ml.entry)?;
                // SAFETY: `func` was retrieved from loaded module `ml.module` on the active context.
                unsafe {
                    self.modules.ensure_cubin_shared_mem(&ml.module, func, smem)?;
                }
            } else {
                let sec = self.secondary_devices.get_mut(&target_dev).ok_or_else(|| {
                    ExecError::InvalidArg(format!("CUDA device {target_dev} is not provisioned in Engine"))
                })?;
                let _g = sec.ctx.make_current_guard()?;
                let func = sec.modules.get_cubin_func(&ml.module, &ml.entry)?;
                // SAFETY: `func` was retrieved from loaded module `ml.module` on `sec.ctx`.
                unsafe {
                    sec.modules.ensure_cubin_shared_mem(&ml.module, func, smem)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prewarm_cublaslt_launch(
        &mut self,
        target_dev: u32,
        call: &Call,
        op: &OpSpec,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
        touched_lanes: &mut BTreeSet<(u32, usize)>,
        prewarm_scratch: &mut PrewarmScratchGuard,
    ) -> Result<(), ExecError> {
        let lane = call.lane as usize;
        let args = self.resolve_builtin_args(call, op, bl, vars)?;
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
        let beta_nonzero = beta != 0.0;

        match bl.entry.as_str() {
            "extern:cublaslt_bf16_tn"
            | "extern:cublaslt_bf16_tn_acc"
            | "extern:cublaslt_bf16_tn_f32"
            | "extern:cublaslt_bf16_tn_f32_acc" => {
                let Ok(g) = parse_cublaslt_bf16_args(&bl.entry, &args) else {
                    return Ok(());
                };
                if g.m == 0 || g.n == 0 || g.k == 0 {
                    return Ok(());
                }
                let key = CublasAlgoKey {
                    is_fp8: false,
                    m: g.m,
                    n: g.n,
                    k: g.k,
                    ldc: g.ldc,
                    a_stride: g.a_stride,
                    f32_out,
                    beta_nonzero,
                    pinned: bl.algo,
                };
                if cublas.is_warmed(key) {
                    return Ok(());
                }
                let Some((warm_c, warm_m, warm_ldc)) =
                    prewarm_scratch.resolve_scratch_output(g.m, g.n, g.ldc, f32_out, stream)?
                else {
                    return Ok(());
                };
                touched_lanes.insert((target_dev, lane));
                // SAFETY: `stream` and resolved device pointers `g.a`, `g.w`, `warm_c` are valid on this context.
                unsafe {
                    cublas.gemm_bf16_tn(
                        stream,
                        g.a,
                        g.w,
                        warm_c,
                        warm_m,
                        g.n,
                        g.k,
                        warm_ldc,
                        g.a_stride,
                        f32_out,
                        beta,
                        bl.algo.as_ref(),
                    )?;
                }
                // When output > 64 MiB fell back to `warm_m = 1`, mark the requested key warmed so
                // subsequent chunks do not re-allocate scratch every step.
                if warm_m != g.m || warm_ldc != g.ldc {
                    cublas.mark_warmed(key);
                }
            }
            "extern:cublaslt_fp8_tn"
            | "extern:cublaslt_fp8_tn_acc"
            | "extern:cublaslt_fp8_tn_f32"
            | "extern:cublaslt_fp8_tn_f32_acc" => {
                let Ok(g) = parse_cublaslt_fp8_args(&bl.entry, &args) else {
                    return Ok(());
                };
                if g.m == 0 || g.n == 0 || g.k == 0 {
                    return Ok(());
                }
                let key = CublasAlgoKey {
                    is_fp8: true,
                    m: g.m,
                    n: g.n,
                    k: g.k,
                    ldc: g.ldc,
                    a_stride: g.k,
                    f32_out,
                    beta_nonzero,
                    pinned: bl.algo,
                };
                if cublas.is_warmed(key) {
                    return Ok(());
                }
                let Some((warm_c, warm_m, warm_ldc)) =
                    prewarm_scratch.resolve_scratch_output(g.m, g.n, g.ldc, f32_out, stream)?
                else {
                    return Ok(());
                };
                touched_lanes.insert((target_dev, lane));
                // SAFETY: `stream` and resolved device pointers `g.a`, `g.w`, `warm_c`, `g.sa`, `g.sw` are valid.
                unsafe {
                    cublas.gemm_fp8_tn(
                        stream,
                        g.a,
                        g.w,
                        warm_c,
                        g.sa,
                        g.sw,
                        warm_m,
                        g.n,
                        g.k,
                        warm_ldc,
                        f32_out,
                        beta,
                        bl.algo.as_ref(),
                    )?;
                }
                if warm_m != g.m || warm_ldc != g.ldc {
                    cublas.mark_warmed(key);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Captures a `graph: true` program into a single `CUgraphExec` (WITHOUT arming workers!).
    fn capture_graph(
        &mut self,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
        update_vals: &SmallVarVals,
    ) -> Result<CapturedGraph, ExecError> {
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;

        // Ensure cuBLASLt contexts exist ONLY on lanes with an active (`when`-satisfied)
        // `extern:cublaslt_*` launch so unused lanes do not waste 32 MiB VRAM.
        for call in &prog.calls {
            let op = &self.verified.manifest().ops[&call.op];
            let has_active_cublas = op.implementation.launches.iter().any(|l| {
                l.entry().starts_with("extern:cublaslt_")
                    && l.when().is_none_or(|w| w.holds(vars.get(&w.var).copied().unwrap_or(0)))
            });
            if has_active_cublas {
                let _ = self.lanes[call.lane as usize].ensure_cublas()?;
            }
        }

        // Pre-create events outside capture (creating events inside capture is unnecessary overhead).
        let events = ProgramEvents::create_single_device(drv, prog, self.primary_device)?;

        // RAII guard ensures `cuStreamEndCapture` runs even on early `?` or panic unwind.
        let capture_guard = StreamCaptureGuard::begin(drv, stream0)?;

        let mut updatable = Vec::new();
        let mut when_guards = Vec::new();
        // Fork lane 0 -> all used side lanes so every side lane joins lane 0's capture!
        if !events.used_side_streams.is_empty() {
            // SAFETY: `events.fork_ev` and `stream0` are valid handles on the bound CUDA context.
            let rc = unsafe { (drv.cuEventRecord)(events.fork_ev, stream0) };
            drv.check(rc, "cuEventRecord(fork)")?;
            for &(_dev, lane) in &events.used_side_streams {
                // SAFETY: `self.lanes[lane].stream` and `events.fork_ev` are valid handles on this context.
                let rc = unsafe { (drv.cuStreamWaitEvent)(self.lanes[lane].stream, events.fork_ev, 0) };
                drv.check(rc, "cuStreamWaitEvent(fork)")?;
            }
        }

        let mut seen_nodes: BTreeSet<usize> = BTreeSet::new();
        for (cidx, call) in prog.calls.iter().enumerate() {
            let lane = call.lane as usize;
            let stream = self.lanes[lane].stream;

            // Cross-lane `after` dependencies.
            for &dep_idx in &call.after {
                let dep_lane = prog.calls[dep_idx].lane as usize;
                if dep_lane != lane {
                    let (_, ev) = events.call_events[&dep_idx];
                    // SAFETY: `stream` and `ev` are valid handles on this context.
                    let rc = unsafe { (drv.cuStreamWaitEvent)(stream, ev, 0) };
                    drv.check(rc, "cuStreamWaitEvent(after)")?;
                }
            }

            let mut tracker = (!call.update_on.is_empty()).then_some(GraphUpdateTracker {
                stream0,
                call_idx: cidx,
                seen_nodes: &mut seen_nodes,
                updatable: &mut updatable,
                when_guards: &mut when_guards,
            });

            let target_dev = self.primary_device;
            self.issue_call(call, target_dev, vars, true, tracker.as_mut(), None, false, None)?;

            if let Some(&(_, ev)) = events.call_events.get(&cidx) {
                // SAFETY: `ev` and `stream` are valid handles on this context.
                let rc = unsafe { (drv.cuEventRecord)(ev, stream) };
                drv.check(rc, "cuEventRecord(call)")?;
            }
        }

        // Join all side lanes back into lane 0 before cuStreamEndCapture!
        for &(dev, lane) in &events.used_side_streams {
            let (_, ev) = events.join_events[&(dev, lane)];
            // SAFETY: `ev` and `self.lanes[lane].stream` are valid handles on this context.
            let rc = unsafe { (drv.cuEventRecord)(ev, self.lanes[lane].stream) };
            drv.check(rc, "cuEventRecord(join)")?;
            // SAFETY: `stream0` and `ev` are valid handles on this context.
            let rc = unsafe { (drv.cuStreamWaitEvent)(stream0, ev, 0) };
            drv.check(rc, "cuStreamWaitEvent(join)")?;
        }

        let graph = capture_guard.end_capture()?;
        drop(events);

        let mut exec: CUgraphExec = std::ptr::null_mut();
        // SAFETY: `graph` is a valid captured CUDA graph handle.
        let inst_rc = unsafe { (drv.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        if let Err(e) = drv.check(inst_rc, "cuGraphInstantiateWithFlags") {
            // SAFETY: Clean up `graph` if instantiation failed.
            unsafe {
                let _ = (drv.cuGraphDestroy)(graph);
            }
            return Err(e.into());
        }

        // SAFETY: `exec` and `stream0` are valid handles on this context.
        let rc_upload = unsafe { (drv.cuGraphUpload)(exec, stream0) };
        if let Err(e) = drv.check(rc_upload, "cuGraphUpload") {
            // SAFETY: Clean up `exec` and `graph` if upload failed.
            unsafe {
                let _ = (drv.cuGraphExecDestroy)(exec);
                let _ = (drv.cuGraphDestroy)(graph);
            }
            return Err(e.into());
        }

        let state_max_nonzero_offsets = collect_captured_state_nonzero_offsets(self.verified.manifest(), prog, vars);
        Ok(CapturedGraph {
            drv,
            graph,
            exec,
            updatable,
            when_guards,
            state_max_nonzero_offsets,
            last_update_vals: Some(update_vals.clone()),
        })
    }

    /// Updates ONLY `update_on` kernel nodes whose declared `update_on` variables changed via
    /// `cuGraphExecKernelNodeSetParams_v2` using pre-allocated parameter storage,
    /// returning the graph executable handle from a single `self.graphs` lookup.
    fn update_graph_nodes_if_needed(
        &mut self,
        graph_key: &GraphKey,
        prog: &ProgramSpec,
        raw_vars: &BTreeMap<String, u64>,
        update_vals: &SmallVarVals,
    ) -> Result<CUgraphExec, ExecError> {
        let Some(cg) = self.graphs.get_mut(graph_key) else {
            return Err(ExecError::GraphCapture("captured graph missing from cache".into()));
        };
        let exec = cg.exec;
        if (cg.updatable.is_empty() && cg.when_guards.is_empty()) || cg.last_update_vals.as_ref() == Some(update_vals) {
            return Ok(exec);
        }

        let manifest = self.verified.manifest();
        let eff_vars = normalize_vars(manifest, raw_vars, true);
        // Reject any `when` guard truth-value transition on `update_on` calls (would require topology recapture).
        check_when_guards_unchanged(manifest, prog, &cg.when_guards, &eff_vars)?;

        let prev_vals = cg.last_update_vals.take();
        let cur_slice = update_vals.as_slice();
        let drv = self.ctx.driver();
        let env = EvalEnv { constants: &manifest.constants, vars: &eff_vars, calib: &self.resolved_calib };

        for node_info in &mut cg.updatable {
            // Skip nodes whose declared `update_on` vars did not change since the last update.
            if let Some(ref prev) = prev_vals {
                let prev_slice = prev.as_slice();
                let node_changed = node_info.update_var_indices.is_empty()
                    || node_info.update_var_indices.iter().any(|&vidx| prev_slice.get(vidx) != cur_slice.get(vidx));
                if !node_changed {
                    continue;
                }
            }

            let call = &prog.calls[node_info.call_idx];
            let op = &manifest.ops[&call.op];
            let launch = &op.implementation.launches[node_info.launch_idx];
            let Launch::Module(ml) = launch else {
                return Err(ExecError::GraphCapture(format!(
                    "update_on call[{}] `{}` launch[{}]: non-module launch cannot be updated in-place",
                    node_info.call_idx, call.op, node_info.launch_idx
                )));
            };

            let (grid, smem) = prepare_cubin_launch_params_into(
                manifest,
                &self.memory,
                &self.op_scratches,
                &call.op,
                op,
                call,
                ml,
                &env,
                &mut node_info.rvals_scratch,
                &mut node_info.param_storage,
            )?;

            // Ensure dynamic shared memory opt-in attribute covers updated `sharedMemBytes`.
            // SAFETY: `node_info.func` was resolved from `node_info.module` during capture on the bound context.
            unsafe {
                self.modules.ensure_cubin_shared_mem(&node_info.module, node_info.func, smem)?;
            }

            node_info.param_ptrs.clear();
            for slot in &mut node_info.param_storage {
                node_info.param_ptrs.push(slot.as_mut_ptr() as *mut c_void);
            }
            let params = CUDA_KERNEL_NODE_PARAMS {
                func: node_info.func,
                gridDimX: grid[0],
                gridDimY: grid[1],
                gridDimZ: grid[2],
                blockDimX: node_info.block[0],
                blockDimY: node_info.block[1],
                blockDimZ: node_info.block[2],
                sharedMemBytes: smem,
                kernelParams: node_info.param_ptrs.as_mut_ptr(),
                extra: std::ptr::null_mut(),
                kern: std::ptr::null_mut(),
                ctx: std::ptr::null_mut(),
            };
            // SAFETY: `exec` and `node_info.graph_node` belong to the same `CapturedGraph`,
            // `param_storage` arity & per-slot widths were verified fail-closed, and `param_ptrs`
            // points into live `param_storage` for the duration of this call.
            let rc = unsafe { (drv.cuGraphExecKernelNodeSetParams_v2)(exec, node_info.graph_node, &params) };
            drv.check(rc, "cuGraphExecKernelNodeSetParams_v2")?;
            self.stats.node_updates += 1;
        }

        cg.last_update_vals = Some(update_vals.clone());
        Ok(exec)
    }
}

pub(super) fn check_when_guards_unchanged(
    manifest: &Manifest,
    prog: &ProgramSpec,
    when_guards: &[(usize, usize, bool)],
    vars: &BTreeMap<String, u64>,
) -> Result<(), ExecError> {
    for &(call_idx, launch_idx, captured_active) in when_guards {
        let call = &prog.calls[call_idx];
        let op = &manifest.ops[&call.op];
        let launch = &op.implementation.launches[launch_idx];
        let when = match launch {
            Launch::Module(m) => m.when.as_ref(),
            Launch::Builtin(b) => b.when.as_ref(),
        };
        if let Some(w) = when {
            let val = vars.get(&w.var).copied().unwrap_or(0);
            let now_active = w.holds(val);
            if now_active != captured_active {
                return Err(ExecError::GraphCapture(format!(
                    "update_on call[{call_idx}] `{}` launch[{launch_idx}]: `when` guard on `{}` transitioned ({captured_active} -> {now_active}), which is unsupported by in-place node updates",
                    call.op, w.var
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn get_capturing_graph(drv: &CudaDriver, stream: CUstream) -> Result<CUgraph, ExecError> {
    let mut status = 0;
    let mut id = 0u64;
    let mut graph: CUgraph = std::ptr::null_mut();
    // SAFETY: `stream` is a valid CUDA stream and output pointers are valid stack references.
    let rc = unsafe {
        (drv.cuStreamGetCaptureInfo_v2)(
            stream,
            &mut status,
            &mut id,
            &mut graph,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    drv.check(rc, "cuStreamGetCaptureInfo_v2")?;
    if status != CU_STREAM_CAPTURE_STATUS_ACTIVE || graph.is_null() {
        return Err(ExecError::GraphCapture("stream is not actively capturing a CUDA Graph".to_string()));
    }
    Ok(graph)
}

/// Filters an `init: true` program to retain ONLY `preserve_on_reset: true` calls (preserving
/// transitive `after` ordering across skipped non-preserved calls), used to re-initialize
/// preserved expert-cache metadata after a transient VMM borrow shrinks and regrows `expert_cache`.
pub(super) fn filter_init_program_for_preserved_cache_only(pspec: &ProgramSpec) -> ProgramSpec {
    let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut skipped_retained_deps: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); pspec.calls.len()];
    let mut new_calls = Vec::new();
    for (old_idx, call) in pspec.calls.iter().enumerate() {
        let mut resolved_deps = BTreeSet::new();
        for &dep in &call.after {
            if let Some(&new_dep) = old_to_new.get(&dep) {
                resolved_deps.insert(new_dep);
            } else if dep < old_idx {
                resolved_deps.extend(skipped_retained_deps[dep].iter().copied());
            }
        }
        if !call.preserve_on_reset {
            skipped_retained_deps[old_idx] = resolved_deps;
            continue;
        }
        let new_idx = new_calls.len();
        old_to_new.insert(old_idx, new_idx);
        let mut cloned = call.clone();
        cloned.after = resolved_deps.into_iter().collect();
        new_calls.push(cloned);
    }
    let mut out = pspec.clone();
    out.graph = false;
    out.calls = new_calls;
    out
}

/// Filters an `init: true` program for `reset_sequence_state`, preserving transitive `after`
/// ordering across any skipped `preserve_on_reset: true` calls.
pub(super) fn filter_init_program_for_reset(pspec: &ProgramSpec, preserve_expert_cache: bool) -> ProgramSpec {
    let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut skipped_retained_deps: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); pspec.calls.len()];
    let mut new_calls = Vec::new();
    for (old_idx, call) in pspec.calls.iter().enumerate() {
        let mut resolved_deps = BTreeSet::new();
        for &dep in &call.after {
            if let Some(&new_dep) = old_to_new.get(&dep) {
                resolved_deps.insert(new_dep);
            } else if dep < old_idx {
                resolved_deps.extend(skipped_retained_deps[dep].iter().copied());
            }
        }
        if preserve_expert_cache && call.preserve_on_reset {
            skipped_retained_deps[old_idx] = resolved_deps;
            continue;
        }
        let new_idx = new_calls.len();
        old_to_new.insert(old_idx, new_idx);
        let mut cloned = call.clone();
        cloned.after = resolved_deps.into_iter().collect();
        new_calls.push(cloned);
    }
    let mut out = pspec.clone();
    out.graph = false;
    out.calls = new_calls;
    out
}

pub(super) fn default_init_vars(manifest: &Manifest, protocol: Option<&Protocol>) -> BTreeMap<String, u64> {
    let mut vars = if let Some(proto) = protocol { proto.build_vars(1, 1, 1) } else { BTreeMap::new() };
    for (vname, vspec) in &manifest.vars {
        vars.entry(vname.clone()).or_insert_with(|| match vspec.role {
            Some(VarRole::TotalTokens) | Some(VarRole::NumSeqs) => 1u64.min(vspec.max),
            Some(VarRole::MaxContext) => {
                if vspec.buckets.is_empty() {
                    0
                } else {
                    vspec.snap_bucket(1)
                }
            }
            Some(VarRole::NumMedia) | Some(VarRole::MediaTokens) | None => 0,
        });
    }
    vars
}

pub(super) fn list_graph_nodes(drv: &CudaDriver, graph: CUgraph) -> Result<Vec<CUgraphNode>, ExecError> {
    let mut n = 0usize;
    // SAFETY: `graph` is a live `CUgraph` handle; querying count with null output pointer is valid.
    let rc_cnt = unsafe { (drv.cuGraphGetNodes)(graph, std::ptr::null_mut(), &mut n) };
    drv.check(rc_cnt, "cuGraphGetNodes(count)")?;
    let mut nodes = vec![std::ptr::null_mut(); n];
    if n > 0 {
        // SAFETY: `nodes` has capacity for `n` `CUgraphNode` handles returned by the count query.
        let rc_list = unsafe { (drv.cuGraphGetNodes)(graph, nodes.as_mut_ptr(), &mut n) };
        drv.check(rc_list, "cuGraphGetNodes(list)")?;
        nodes.truncate(n);
    }
    Ok(nodes)
}
