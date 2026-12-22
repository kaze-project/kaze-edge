//! Engine initialization, worker spawning, and op-private scratch allocation.

use super::*;

impl Engine {
    /// Initializes the execution engine on `gpu_index` from a [`Verified`] manifest:
    /// - Validates `Protocol::check_with_machine` fail-closed when any program sets `step: Some(_)`,
    /// - Resolves `calib` from `machine.toml` (or manifest defaults),
    /// - Loads and SHA-256 + `cuFuncGetParamInfo` verifies all `.cubin` & `cpu_cabi` `.so` modules,
    /// - Creates per-lane CUDA streams and reusable timing events,
    /// - Spawns resident NUMA-pinned CPU/DMA/NVMe workers (parked at 0% CPU until armed!).
    pub fn init(
        verified: Verified,
        machine: Option<MachineConfig>,
        gpu_index: u32,
        kernels_dir: &std::path::Path,
        memory: Box<dyn ExecMemory>,
    ) -> Result<Self, ExecError> {
        Self::init_with_options(verified, machine, gpu_index, kernels_dir, memory, EngineOptions::default())
    }

    /// Initializes the execution engine with explicit NUMA-node, CPU-thread, KV-page, and protocol options.
    pub fn init_with_options(
        verified: Verified,
        machine: Option<MachineConfig>,
        gpu_index: u32,
        kernels_dir: &std::path::Path,
        memory: Box<dyn ExecMemory>,
        options: EngineOptions,
    ) -> Result<Self, ExecError> {
        Self::init_internal(verified, machine, gpu_index, kernels_dir, memory, options, true)
    }

    /// Initializes the execution engine using two-phase staged `Source -> derive -> release` loading:
    /// 1. Loads modules, lanes, and op scratches WITHOUT spawning resident workers yet.
    /// 2. Executes all `derive: true` programs and immediately releases `BufferKind::Source`
    ///    buffers (reclaiming freed VRAM into auto-sized `BytePool` states).
    /// 3. Invokes `post_derive_load(&mut MemoryManager)` so deferred `host_pinned` weights load
    ///    into reclaimed RAM without overlapping `Source` buffers in peak RSS (`VmHWM`).
    /// 4. Refreshes state snapshots and spawns all resident CPU/DMA/NVMe workers with final
    ///    pinned pointers, returning a fully initialized `Engine` (`run_derive_programs` becomes
    ///    an idempotent no-op).
    pub fn init_with_post_derive_loader<R, F>(
        verified: Verified,
        machine: Option<MachineConfig>,
        gpu_index: u32,
        kernels_dir: &std::path::Path,
        memory: kaze_edge_mem::MemoryManager,
        options: EngineOptions,
        post_derive_load: F,
    ) -> Result<(Self, R), ExecError>
    where
        F: FnOnce(&mut kaze_edge_mem::MemoryManager) -> Result<R, ExecError>,
    {
        let mut engine =
            Self::init_internal(verified, machine, gpu_index, kernels_dir, Box::new(memory), options, false)?;
        let _ = engine.run_derive_programs(false)?;
        let load_res = engine.memory.with_memory_manager_mut(post_derive_load)?;
        engine.finish_deferred_worker_init()?;
        Ok((engine, load_res))
    }

    fn init_internal(
        verified: Verified,
        machine: Option<MachineConfig>,
        gpu_index: u32,
        kernels_dir: &std::path::Path,
        memory: Box<dyn ExecMemory>,
        options: EngineOptions,
        spawn_workers_now: bool,
    ) -> Result<Self, ExecError> {
        let manifest = verified.manifest();
        let declares_step_programs = manifest.programs.values().any(|p| p.step.is_some());
        let protocol = match Protocol::check_with_machine(&verified, machine.as_ref()) {
            Ok(p) => Some(p),
            Err(e) => {
                if declares_step_programs && !options.allow_non_protocol {
                    return Err(ExecError::InvalidArg(format!("serving Protocol check failed: {e}")));
                }
                None
            }
        };
        let shared_mem = SharedExecMemory::new(memory);
        let requested_devices: BTreeSet<u32> = manifest.arenas.values().filter_map(Arena::device).collect();
        let is_multi_gpu_manifest = requested_devices.iter().any(|&d| d > 0);
        let mem_contexts = shared_mem.device_contexts();
        let mem_ordinals: BTreeMap<u32, u32> =
            mem_contexts.iter().map(|(&ldev, c)| (ldev, c.device_ordinal())).collect();
        let primary_device =
            resolve_primary_logical_device(is_multi_gpu_manifest, gpu_index, &requested_devices, &mem_ordinals);
        let ctx = match mem_contexts.get(&primary_device) {
            Some(c) => {
                c.set_current()?;
                Arc::clone(c)
            }
            None => {
                let fallback_phys = if is_multi_gpu_manifest { primary_device } else { gpu_index };
                Arc::new(CudaContext::retain(fallback_phys)?)
            }
        };
        let drv = ctx.driver();
        let primary_phys_ordinal = ctx.device_ordinal();

        // Resolve calib constants (machine.toml overrides -> defaults), then apply typed CalibRole overrides.
        let mut resolved_calib = if let Some(ref cfg) = machine {
            cfg.resolve_calib(&manifest.calib)
                .map_err(|e| ExecError::InvalidArg(format!("calib resolution failed: {e}")))?
        } else {
            manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect()
        };
        let clamped_cpu_threads_override = options.cpu_threads_override.map(|threads| {
            let raw = (threads.max(1) as u64).min(128);
            if let Some(cname) = calib_name_for_role(manifest, protocol.as_ref(), CalibRole::CpuWorkers) {
                let spec = &manifest.calib[cname];
                let lo = spec.min.as_u64().unwrap_or(1);
                let hi = spec.max.as_u64().unwrap_or(128);
                let clamped = raw.clamp(lo, hi);
                resolved_calib.insert(cname.to_string(), ConstValue::Uint(clamped));
                clamped as usize
            } else {
                raw as usize
            }
        });
        if let Some(kv_res) = options.kv_resident_pages_override {
            if let Some(cname) = calib_name_for_role(manifest, protocol.as_ref(), CalibRole::KvResidentPages) {
                let spec = &manifest.calib[cname];
                let lo = spec.min.as_u64().unwrap_or(1);
                let hi = spec.max.as_u64().unwrap_or(u64::MAX);
                resolved_calib.insert(cname.to_string(), ConstValue::Uint(kv_res.clamp(lo, hi)));
            }
        }
        if let Some(kv_back) = options.kv_backing_pages_override {
            if let Some(cname) = calib_name_for_role(manifest, protocol.as_ref(), CalibRole::KvBackingPages) {
                let spec = &manifest.calib[cname];
                let lo = spec.min.as_u64().unwrap_or(1);
                let hi = spec.max.as_u64().unwrap_or(u64::MAX);
                resolved_calib.insert(cname.to_string(), ConstValue::Uint(kv_back.clamp(lo, hi)));
            }
        }

        let default_frac = calib_name_for_role(manifest, protocol.as_ref(), CalibRole::OffloadFracQ16)
            .and_then(|cname| resolved_calib.get(cname))
            .and_then(|c| c.as_u64())
            .unwrap_or(65_536) as u32;
        let offload_policy = [default_frac, 0u32];

        let gpu_numa_node = options.numa_node_override.unwrap_or_else(|| {
            machine
                .as_ref()
                .and_then(|m| m.gpu_by_index(primary_phys_ordinal))
                .map(|g| g.numa_node)
                .unwrap_or_else(|| detect_gpu_numa_node(drv, ctx.device()).map_or(-1, |n| n as i32))
        });

        let cpu_scratch_bytes = options.cpu_scratch_bytes.unwrap_or(THREAD_SCRATCH_BYTES).max(64);
        let cancel_flag = Arc::new(AtomicU32::new(0));

        // Pre-index programs (`Arc<ProgramSpec>`), ops (`Arc<OpSpec>`), bucket/update var lists,
        // and control-buffer targets once at init for zero per-step cloning/scanning.
        let mut programs = BTreeMap::new();
        for (prog_id, (pname, pspec)) in manifest.programs.iter().enumerate() {
            programs.insert(pname.clone(), (prog_id, Arc::new(pspec.clone())));
        }
        let mut ops = BTreeMap::new();
        for (oname, ospec) in &manifest.ops {
            ops.insert(oname.clone(), Arc::new(ospec.clone()));
        }
        let mut bucket_var_names = Vec::new();
        let mut update_var_names = Vec::new();
        let mut exact_max_ctx_var = None;
        for (vname, vspec) in &manifest.vars {
            match vspec.graph_mode {
                GraphMode::Bucket => bucket_var_names.push(vname.clone()),
                GraphMode::UpdateNode => update_var_names.push(vname.clone()),
                GraphMode::Dynamic => {}
            }
            if exact_max_ctx_var.is_none()
                && vspec.role == Some(VarRole::MaxContext)
                && vspec.graph_mode != GraphMode::Bucket
            {
                exact_max_ctx_var = Some(vname.clone());
            }
        }
        let mut state_capacity_targets = Vec::new();
        if let Some(ref proto) = protocol {
            for (target_state, fb) in &proto.state_capacities {
                state_capacity_targets.push((target_state.clone(), fb.name.clone()));
            }
        } else {
            for (bname, bspec) in &manifest.buffers {
                if bspec.fill == Some(Fill::StateCapacity) {
                    if let Some(target_state) = bspec.domain.as_ref().and_then(|d| d.capacity_of.as_deref()) {
                        state_capacity_targets.push((target_state.to_string(), bname.clone()));
                    }
                }
            }
        }
        let mut offload_policy_targets = Vec::new();
        if let Some(ref proto) = protocol {
            if let Some(fb) = proto.fill(Fill::OffloadPolicy) {
                offload_policy_targets.push((fb.name.clone(), fb.dtype));
            }
        } else {
            for (bname, bspec) in &manifest.buffers {
                if bspec.fill == Some(Fill::OffloadPolicy) {
                    offload_policy_targets.push((bname.clone(), bspec.dtype));
                }
            }
        }

        // Load & SHA-256 + ABI verify all kernel modules for primary device architecture.
        let primary_arch = ctx.arch_sm();
        let mut modules =
            ModuleRegistry::load_and_verify_for_arch(Arc::clone(&ctx), &verified, kernels_dir, Some(&primary_arch))?;

        // Determine maximum lane index across all programs.
        let max_lane =
            manifest.programs.values().flat_map(|p| p.calls.iter().map(|c| c.lane as usize)).max().unwrap_or(0);
        let mut lanes = Vec::with_capacity(max_lane + 1);
        for _ in 0..=max_lane {
            lanes.push(LaneCtx::new(Arc::clone(&ctx))?);
        }
        let step_timer = StepTimerEvents::new(drv)?;
        let wait_timer_pool = WaitTimerPool::new(drv);

        // Provision per-device execution state ONLY when secondary GPUs are declared in arenas
        // (zero extra contexts, streams, or modules on single-GPU manifests).
        let mut secondary_devices: BTreeMap<u32, DeviceExecState> = BTreeMap::new();
        if is_multi_gpu_manifest {
            let mut all_dev_ids: BTreeSet<u32> = requested_devices;
            all_dev_ids.extend(mem_contexts.keys().copied());
            for dev_id in all_dev_ids {
                if dev_id == primary_device {
                    continue;
                }
                let dev_ctx = match mem_contexts.get(&dev_id) {
                    Some(c) => Arc::clone(c),
                    None => Arc::new(CudaContext::retain(dev_id)?),
                };
                let _dev_guard = dev_ctx.make_current_guard()?;
                let dev_arch = dev_ctx.arch_sm();
                let dev_modules = ModuleRegistry::load_cubins_for_arch(
                    Arc::clone(&dev_ctx),
                    &verified,
                    kernels_dir,
                    Some(&dev_arch),
                )?;
                let mut dev_lanes = Vec::with_capacity(max_lane + 1);
                for _ in 0..=max_lane {
                    dev_lanes.push(LaneCtx::new(Arc::clone(&dev_ctx))?);
                }
                secondary_devices
                    .insert(dev_id, DeviceExecState { ctx: dev_ctx, lanes: dev_lanes, modules: dev_modules });
            }
            ctx.set_current()?;
        }

        // Allocate op-private scratch buffers routed by their declared arena tier, device, and UMA fold.
        let uma_active = ctx.is_integrated()
            || shared_mem.is_uma_active()
            || machine.as_ref().and_then(|m| m.gpu_by_index(primary_phys_ordinal)).is_some_and(|g| g.integrated);
        let op_scratches = allocate_op_scratches(
            &ctx,
            manifest,
            &resolved_calib,
            gpu_numa_node,
            primary_device,
            uma_active,
            &secondary_devices,
        )?;

        // Build lock-free per-state `AtomicU64` active-byte snapshots shared with DMA workers,
        // plus precomputed metadata for any lazily pinnable `PagedTokens` host `backing_arena`.
        let mut state_active_bytes = BTreeMap::new();
        let mut last_synced_state_bytes = BTreeMap::new();
        for sname in manifest.states.keys() {
            let active = shared_mem.state(sname).map_or(0, |s| s.active_bytes);
            state_active_bytes.insert(sname.clone(), Arc::new(AtomicU64::new(active)));
            last_synced_state_bytes.insert(sname.clone(), active);
        }
        let mut lazy_paged_backings = Vec::new();
        for (sname, sspec) in &manifest.states {
            if !is_lazy_pinnable_paged_backing(manifest, sname) {
                continue;
            }
            let StateSpec::PagedTokens { bytes_per_token, page_tokens, .. } = sspec else {
                continue;
            };
            let pt = (*page_tokens).max(1);
            let pb = bytes_per_token.saturating_mul(pt);
            if pb == 0 {
                continue;
            }
            let Some(sr) = shared_mem.state(sname) else {
                continue;
            };
            if sr.backing_bytes == 0 {
                continue;
            }
            let mut builtin_in_program = vec![false; programs.len()];
            for &(prog_id, ref prog) in programs.values() {
                if let Some(slot) = builtin_in_program.get_mut(prog_id) {
                    *slot = program_uses_state_backing_in_builtin(manifest, prog, sname, sspec);
                }
            }
            let atom = Arc::clone(&state_active_bytes[sname]);
            lazy_paged_backings.push(LazyPagedBackingInfo {
                state_name: sname.clone(),
                page_tokens: pt,
                page_bytes: pb,
                active_bytes_atom: atom,
                pinned: sr.backing_dev_ptr != 0,
                builtin_in_program,
            });
        }
        let has_unpinned_lazy_backing = lazy_paged_backings.iter().any(|b| !b.pinned);
        let cached_vram_vmm_bytes = shared_mem.vram_vmm_active_bytes();
        let cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;

        let record_step_timing_flag = Arc::new(AtomicBool::new(true));

        // Spawn resident CPU / DMA / NVMe workers (parked until armed!) unless deferred
        // until after `post_derive_load` populates final pinned host weight pointers.
        let (workers, claimed_worker_cores) = if spawn_workers_now {
            spawn_workers(
                manifest,
                protocol.as_ref(),
                &resolved_calib,
                gpu_numa_node,
                clamped_cpu_threads_override,
                cpu_scratch_bytes,
                &cancel_flag,
                &record_step_timing_flag,
                &state_active_bytes,
                &ctx,
                primary_device,
                &secondary_devices,
                &shared_mem,
                &mut modules,
            )?
        } else {
            (BTreeMap::new(), BTreeSet::new())
        };
        let worker_list: Vec<Arc<WorkerReactor>> = workers.values().cloned().collect();
        let worker_pre_snap = vec![WorkerPreSnap::default(); worker_list.len()];
        let last_layout_epoch = shared_mem.layout_epoch();

        let readonly_input_buffers =
            compute_readonly_input_buffers(verified.manifest(), &state_capacity_targets, &offload_policy_targets);

        Ok(Self {
            verified,
            protocol,
            machine,
            resolved_calib,
            gpu_index: primary_phys_ordinal,
            primary_device,
            gpu_numa_node,
            force_eager: false,
            profile_gpu_waits: false,
            record_step_timing: true,
            record_step_timing_flag,
            sample_proc_memory_per_step: false,
            cpu_threads_override: clamped_cpu_threads_override,
            cpu_scratch_bytes,
            cancel_flag,
            offload_policy,
            offload_policy_dirty: true,
            state_capacity_dirty: true,
            state_capacity_dirty_flag: Arc::new(AtomicBool::new(false)),
            preserved_cache_dirty_flag: Arc::new(AtomicBool::new(false)),
            external_vram_reserved_bytes: 0,
            memory_mut_touched: false,
            derive_executed: false,
            transient_vmm_free_headroom_override: None,
            cached_vram_vmm_bytes,
            cached_rss_hwm_bytes,
            direct_cpu_busy_ns: 0,
            direct_cpu_dispatches: 0,
            programs,
            ops,
            bucket_var_names,
            update_var_names,
            exact_max_ctx_var,
            state_capacity_targets,
            offload_policy_targets,
            state_active_bytes,
            last_synced_state_bytes,
            lazy_paged_backings,
            has_unpinned_lazy_backing,
            prewarmed_configs: PrewarmedConfigLru::default(),
            worker_pre_snap,
            workers,
            worker_list,
            claimed_worker_cores,
            direct_cpu_pool: None,
            graphs: BTreeMap::new(),
            last_layout_epoch,
            step_timer,
            wait_timer_pool,
            lanes,
            secondary_devices,
            fill_staging: None,
            readonly_input_buffers,
            last_staged_inputs: BTreeMap::new(),
            op_scratches,
            modules,
            memory: shared_mem,
            ctx,
            step_counter: 0,
            stats: ExecStats::default(),
        })
    }

    fn finish_deferred_worker_init(&mut self) -> Result<(), ExecError> {
        self.refresh_state_active_bytes_from_memory()?;
        self.sync_all_lanes_and_invalidate_graphs()?;
        self.last_layout_epoch = self.memory.layout_epoch();
        self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
        self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let (workers, claimed_worker_cores) = spawn_workers(
            self.verified.manifest(),
            self.protocol.as_ref(),
            &self.resolved_calib,
            self.gpu_numa_node,
            self.cpu_threads_override,
            self.cpu_scratch_bytes,
            &self.cancel_flag,
            &self.record_step_timing_flag,
            &self.state_active_bytes,
            &self.ctx,
            self.primary_device,
            &self.secondary_devices,
            &self.memory,
            &mut self.modules,
        )?;
        self.worker_list = workers.values().cloned().collect();
        self.worker_pre_snap = vec![WorkerPreSnap::default(); self.worker_list.len()];
        self.workers = workers;
        self.claimed_worker_cores = claimed_worker_cores;
        // Drop any pre-derive `direct_cpu_pool` created before resident CPU/DMA/NVMe workers were
        // spawned so subsequent direct `cpu_cabi` ops recreate it excluding `self.claimed_worker_cores`.
        self.direct_cpu_pool = None;
        Ok(())
    }
}

/// Resolves the **logical** manifest device ID to use as `Engine::primary_device`.
///
/// `MemoryManager::device_contexts()` keys contexts by logical manifest device ID (`0`, `1`, ...),
/// where e.g. `--gpu 1,2` maps logical `0 -> phys 1` and logical `1 -> phys 2`. Confusing the
/// caller's physical `gpu_index` with a logical manifest ID would alias primary and secondary
/// contexts onto the same physical GPU and skip another logical GPU.
pub(super) fn resolve_primary_logical_device(
    is_multi_gpu_manifest: bool,
    gpu_index: u32,
    requested_devices: &BTreeSet<u32>,
    mem_device_ordinals: &BTreeMap<u32, u32>,
) -> u32 {
    if !is_multi_gpu_manifest || mem_device_ordinals.get(&0) == Some(&gpu_index) {
        return 0;
    }
    if let Some((&logical_dev, _)) = mem_device_ordinals.iter().find(|&(_, &phys)| phys == gpu_index) {
        return logical_dev;
    }
    if mem_device_ordinals.contains_key(&0) || requested_devices.contains(&0) {
        return 0;
    }
    gpu_index
}

/// Computes strictly read-only `BufferKind::Input` buffers (never written by any op, worker,
/// `Fill::StateCapacity`, or `Fill::OffloadPolicy`, and never cleared by `reset_before_exec`)
/// so `stage_fill_async` can safely skip redundant H2D copies when identical small payloads
/// repeat across decode steps.
pub(super) fn compute_readonly_input_buffers(
    manifest: &Manifest,
    state_capacity_targets: &[(String, String)],
    offload_policy_targets: &[(String, DType)],
) -> BTreeSet<String> {
    let mut readonly_input_buffers: BTreeSet<String> = manifest
        .buffers
        .iter()
        .filter(|(_, b)| b.kind == BufferKind::Input && b.reset_before_exec.is_none())
        .map(|(name, _)| name.clone())
        .collect();
    for (_, bname) in state_capacity_targets {
        readonly_input_buffers.remove(bname);
    }
    for (bname, _) in offload_policy_targets {
        readonly_input_buffers.remove(bname);
    }
    for prog in manifest.programs.values() {
        for call in &prog.calls {
            if let Some(op) = manifest.ops.get(&call.op) {
                for (arg, ptype) in call.args.iter().zip(op.params.iter()) {
                    if let (CallArg::Buf { buf, .. }, ParamType::Buf { dir, .. }) = (arg, ptype) {
                        if *dir != Dir::In {
                            readonly_input_buffers.remove(buf);
                        }
                    }
                }
            } else {
                for arg in &call.args {
                    if let CallArg::Buf { buf, .. } = arg {
                        readonly_input_buffers.remove(buf);
                    }
                }
            }
        }
    }
    for wspec in manifest.workers.values() {
        for arg in &wspec.args {
            if let WorkerArg::Call(CallArg::Buf { buf, .. }) = arg {
                readonly_input_buffers.remove(buf);
            }
        }
        for w in &wspec.writes {
            readonly_input_buffers.remove(w);
        }
        readonly_input_buffers.remove(&wspec.watch.buf);
        readonly_input_buffers.remove(&wspec.signal.buf);
    }
    readonly_input_buffers
}

/// Assigns each CPU worker `(name, num_workers, numa_policy, scratch_bytes)` to a shared
/// [`CpuThreadPool`] group index. Workers that are mutually exclusive across all programs
/// (`!active_workers` overlap) and share identical `(num_workers, numa_policy, scratch_bytes)`
/// reuse a single `Arc<CpuThreadPool>` without duplicating threads or physical cores.
pub(super) fn plan_cpu_worker_pool_groups(
    manifest: &Manifest,
    cpu_workers: &[(String, usize, NumaPolicy, usize)],
) -> Vec<usize> {
    let mut conflicts: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for prog in manifest.programs.values() {
        for (i, a) in prog.active_workers.iter().enumerate() {
            for b in prog.active_workers.iter().skip(i + 1) {
                if a != b {
                    conflicts.entry(a.as_str()).or_default().insert(b.as_str());
                    conflicts.entry(b.as_str()).or_default().insert(a.as_str());
                }
            }
        }
    }

    struct GroupMeta<'a> {
        key: (usize, NumaPolicy, usize),
        members: Vec<&'a str>,
    }
    let mut groups: Vec<GroupMeta<'_>> = Vec::new();
    let mut assignment = Vec::with_capacity(cpu_workers.len());
    for (wname, nw, policy, scratch) in cpu_workers {
        let key = (*nw, *policy, *scratch);
        let w_conflicts = conflicts.get(wname.as_str());
        let found_group = groups
            .iter()
            .position(|g| g.key == key && g.members.iter().all(|&m| w_conflicts.is_none_or(|cs| !cs.contains(m))));
        match found_group {
            Some(gid) => {
                groups[gid].members.push(wname.as_str());
                assignment.push(gid);
            }
            None => {
                let gid = groups.len();
                groups.push(GroupMeta { key, members: vec![wname.as_str()] });
                assignment.push(gid);
            }
        }
    }
    assignment
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_workers(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    gpu_numa_node: i32,
    cpu_threads_override: Option<usize>,
    cpu_scratch_bytes: usize,
    cancel_flag: &Arc<AtomicU32>,
    record_step_timing_flag: &Arc<AtomicBool>,
    state_active_bytes: &BTreeMap<String, Arc<AtomicU64>>,
    ctx: &Arc<CudaContext>,
    primary_device: u32,
    secondary_devices: &BTreeMap<u32, DeviceExecState>,
    shared_mem: &SharedExecMemory,
    modules: &mut ModuleRegistry,
) -> Result<(BTreeMap<String, Arc<WorkerReactor>>, BTreeSet<u32>), ExecError> {
    let mut out = BTreeMap::new();
    let max_vars: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
    let env = EvalEnv { constants: &manifest.constants, vars: &max_vars, calib: resolved_calib };
    let mem: &dyn ExecMemory = shared_mem;

    // Spawn CPU workers first so DMA/NVMe reactors pick dedicated unclaimed physical cores
    // and concurrent CPU workers claim disjoint cores, while mutually exclusive program CPU
    // workers share one `Arc<CpuThreadPool>` (0 duplicate threads or wasted cores).
    let mut ordered_workers: Vec<(&String, &WorkerSpec)> = manifest.workers.iter().collect();
    ordered_workers.sort_by_key(|(_, ws)| match ws.device {
        WorkerDevice::Cpu => 0u8,
        WorkerDevice::Dma => 1u8,
        WorkerDevice::Nvme => 2u8,
    });
    let mut claimed_cpu_cores: BTreeSet<u32> = BTreeSet::new();
    let mut aux_reactor_cores: BTreeSet<u32> = BTreeSet::new();
    let mut aux_slot: usize = 0;

    // Pre-compute pool sharing groups across all CPU workers before spawning.
    let mut cpu_worker_specs: Vec<(String, usize, NumaPolicy, usize)> = Vec::new();
    for (wname, wspec) in &ordered_workers {
        if wspec.device != WorkerDevice::Cpu {
            continue;
        }
        let num_workers = match &wspec.threads {
            Some(expr) => {
                expr.eval(&env).map_err(|e| ExecError::Worker(format!("worker `{wname}` threads: {e}")))? as usize
            }
            None => calib_name_for_role(manifest, protocol, CalibRole::CpuWorkers)
                .and_then(|cname| resolved_calib.get(cname))
                .and_then(|c| c.as_u64())
                .map(|v| v as usize)
                .or(cpu_threads_override)
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        }
        .max(1);
        let worker_scratch_bytes = match &wspec.scratch_bytes {
            Some(expr) => {
                let val =
                    expr.eval(&env).map_err(|e| ExecError::Worker(format!("worker `{wname}` scratch_bytes: {e}")))?;
                usize::try_from(val)
                    .map_err(|_| ExecError::Worker(format!("worker `{wname}` scratch_bytes {val} exceeds usize")))?
                    .max(64)
            }
            None => cpu_scratch_bytes,
        };
        cpu_worker_specs.push((
            (*wname).clone(),
            num_workers,
            wspec.numa.unwrap_or(NumaPolicy::GpuLocal),
            worker_scratch_bytes,
        ));
    }
    let cpu_pool_groups = plan_cpu_worker_pool_groups(manifest, &cpu_worker_specs);
    let mut cpu_group_by_name: BTreeMap<String, usize> = BTreeMap::new();
    for ((wname, _, _, _), &gid) in cpu_worker_specs.iter().zip(cpu_pool_groups.iter()) {
        cpu_group_by_name.insert(wname.clone(), gid);
    }
    let mut shared_cpu_pools: BTreeMap<usize, Arc<CpuThreadPool>> = BTreeMap::new();

    for (wname, wspec) in ordered_workers {
        let watch_addr = mem
            .buffer(&wspec.watch.buf)
            .ok_or_else(|| ExecError::Worker(format!("worker `{wname}` watch buf `{}` not found", wspec.watch.buf)))?;
        let signal_addr = mem.buffer(&wspec.signal.buf).ok_or_else(|| {
            ExecError::Worker(format!("worker `{wname}` signal buf `{}` not found", wspec.signal.buf))
        })?;
        let watch_host_ptr = watch_addr.host_ptr.ok_or_else(|| {
            ExecError::Worker(format!(
                "worker `{wname}` watch buf `{}` has no host_ptr (must be host_mapped)",
                wspec.watch.buf
            ))
        })? as usize;
        let signal_host_ptr = signal_addr.host_ptr.ok_or_else(|| {
            ExecError::Worker(format!(
                "worker `{wname}` signal buf `{}` has no host_ptr (must be host_mapped)",
                wspec.signal.buf
            ))
        })? as usize;

        match wspec.device {
            WorkerDevice::Cpu => {
                let op = manifest.ops.get(&wspec.op).ok_or_else(|| {
                    ExecError::Worker(format!("worker `{wname}` references unknown op `{}`", wspec.op))
                })?;
                // Fail closed if a resident CPU worker op declares != 1 launch or a `when` guard.
                if op.implementation.launches.len() != 1 {
                    return Err(ExecError::Worker(format!(
                        "cpu worker `{wname}` op `{}` must have exactly 1 launch, found {}",
                        wspec.op,
                        op.implementation.launches.len()
                    )));
                }
                let Launch::Module(ml) = &op.implementation.launches[0] else {
                    return Err(ExecError::Worker(format!(
                        "cpu worker `{wname}` op `{}` must launch a cpu_cabi module",
                        wspec.op
                    )));
                };
                if ml.when.is_some() {
                    return Err(ExecError::Worker(format!(
                        "cpu worker `{wname}` op `{}` does not support `when` guards on resident worker launches",
                        wspec.op
                    )));
                }
                let op_fn = modules.get_cpu_op(&ml.module, &ml.entry)?;
                let pack_template = compile_worker_pack_template(manifest, resolved_calib, mem, wspec, op, ml)?;

                // Evaluate `wspec.threads` first so fixed `threads = 1` is respected while
                // `threads = { calib: "CPU_WORKERS" }` picks up the clamped `resolved_calib` override.
                let num_workers = match &wspec.threads {
                    Some(expr) => {
                        expr.eval(&env).map_err(|e| ExecError::Worker(format!("worker `{wname}` threads: {e}")))?
                            as usize
                    }
                    None => calib_name_for_role(manifest, protocol, CalibRole::CpuWorkers)
                        .and_then(|cname| resolved_calib.get(cname))
                        .and_then(|c| c.as_u64())
                        .map(|v| v as usize)
                        .or(cpu_threads_override)
                        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
                };

                let worker_scratch_bytes = match &wspec.scratch_bytes {
                    Some(expr) => {
                        let val = expr
                            .eval(&env)
                            .map_err(|e| ExecError::Worker(format!("worker `{wname}` scratch_bytes: {e}")))?;
                        usize::try_from(val)
                            .map_err(|_| {
                                ExecError::Worker(format!("worker `{wname}` scratch_bytes {val} exceeds usize"))
                            })?
                            .max(64)
                    }
                    None => cpu_scratch_bytes,
                };

                let numa_policy = wspec.numa.unwrap_or(NumaPolicy::GpuLocal);
                let spin_budget = wspec.spin_budget.unwrap_or(32768);
                let group_id = cpu_group_by_name.get(wname).copied();
                let worker_cfg = CpuWorkerConfig {
                    name: wname.clone(),
                    op_fn,
                    pack_template,
                    watch_host_ptr,
                    watch_mode: wspec.watch.mode,
                    clear_on_ack: wspec.watch.clear_on_ack,
                    signal_host_ptr,
                    signal_mode: wspec.signal.mode,
                    signal_value: wspec.signal.value,
                    num_workers: num_workers.max(1),
                    numa_policy,
                    gpu_numa_node,
                    spin_budget,
                    scratch_bytes: worker_scratch_bytes,
                    excluded_cores: claimed_cpu_cores.clone(),
                    cancel_flag: Some(Arc::clone(cancel_flag)),
                };
                let reactor = if let Some(gid) = group_id {
                    if let Some(existing_pool) = shared_cpu_pools.get(&gid) {
                        CpuWorkerReactor::spawn_with_pool(worker_cfg, Arc::clone(existing_pool))?
                    } else {
                        let r = CpuWorkerReactor::spawn(worker_cfg)?;
                        claimed_cpu_cores.extend(r.pinned_cores().iter().copied());
                        shared_cpu_pools.insert(gid, Arc::clone(r.pool()));
                        r
                    }
                } else {
                    let r = CpuWorkerReactor::spawn(worker_cfg)?;
                    claimed_cpu_cores.extend(r.pinned_cores().iter().copied());
                    r
                };
                out.insert(wname.clone(), Arc::new(WorkerReactor::Cpu(reactor)));
            }
            WorkerDevice::Dma => {
                let dma_op = match wspec.op.as_str() {
                    "extern:dma_gather_batch" => DmaWorkerOp::GatherBatch,
                    "extern:dma_gather_2d" => DmaWorkerOp::Gather2d,
                    other => {
                        return Err(ExecError::Worker(format!(
                            "dma worker `{wname}` unsupported op `{other}` (expected `extern:dma_gather_batch` or `extern:dma_gather_2d`)"
                        )));
                    }
                };
                if wspec.args.len() < 3 {
                    return Err(ExecError::Worker(format!(
                        "dma worker `{wname}` expects >= 3 args [src, dst, plan_buf], got {}",
                        wspec.args.len()
                    )));
                }
                let src = resolve_dma_endpoint(wname, 0, &wspec.args[0], mem, true, state_active_bytes)?;
                let dst = resolve_dma_endpoint(wname, 1, &wspec.args[1], mem, true, state_active_bytes)?;
                let plan_ep = resolve_dma_endpoint(wname, 2, &wspec.args[2], mem, true, state_active_bytes)?;
                let plan_host_ptr = plan_ep.host_ptr.ok_or_else(|| {
                    ExecError::Worker(format!(
                        "dma worker `{wname}` plan buf `{}` has no host_ptr (must be host_mapped/host_pinned)",
                        plan_ep.name
                    ))
                })?;

                let dma_target_dev = [&wspec.args[0], &wspec.args[1]].iter().find_map(|warg| match warg {
                    WorkerArg::Call(CallArg::Buf { buf, .. }) => mem.buffer_device(buf).or_else(|| {
                        manifest.buffers.get(buf).and_then(|b| manifest.arenas.get(&b.arena)).and_then(Arena::device)
                    }),
                    WorkerArg::Call(CallArg::State { state, .. }) => mem.state_device(state).or_else(|| {
                        manifest.states.get(state).and_then(|s| manifest.arenas.get(s.arena())).and_then(Arena::device)
                    }),
                    _ => None,
                });
                let dma_cuda_ctx = match dma_target_dev {
                    Some(dev) if dev != primary_device => {
                        let sec = secondary_devices.get(&dev).ok_or_else(|| {
                            ExecError::Worker(format!("dma worker `{wname}` targets unprovisioned CUDA device {dev}"))
                        })?;
                        Arc::clone(&sec.ctx)
                    }
                    _ => Arc::clone(ctx),
                };

                let dma_pin_core = select_aux_reactor_core(gpu_numa_node, &claimed_cpu_cores, aux_slot);
                if let Some(c) = dma_pin_core {
                    aux_reactor_cores.insert(c);
                }
                let reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
                    name: wname.clone(),
                    ctx: dma_cuda_ctx,
                    memory: shared_mem.clone(),
                    op: dma_op,
                    src,
                    dst,
                    plan_host_ptr,
                    plan_bytes: plan_ep.base_bytes,
                    watch_host_ptr,
                    watch_mode: wspec.watch.mode,
                    clear_on_ack: wspec.watch.clear_on_ack,
                    signal_host_ptr,
                    signal_dev_ptr: signal_addr.dev_ptr,
                    signal_mode: wspec.signal.mode,
                    signal_value: wspec.signal.value,
                    pin_core: dma_pin_core,
                    spin_budget: wspec.spin_budget.unwrap_or(32768),
                    record_timing: Arc::clone(record_step_timing_flag),
                })?;
                aux_slot += 1;
                out.insert(wname.clone(), Arc::new(WorkerReactor::Dma(reactor)));
            }
            WorkerDevice::Nvme => {
                if wspec.op != "extern:nvme_gather_fixed" {
                    return Err(ExecError::Worker(format!(
                        "nvme worker `{wname}` unsupported op `{}` (expected `extern:nvme_gather_fixed`)",
                        wspec.op
                    )));
                }
                if wspec.args.len() < 3 {
                    return Err(ExecError::Worker(format!(
                        "nvme worker `{wname}` expects >= 3 args [src_buf, req_buf, dst_buf], got {}",
                        wspec.args.len()
                    )));
                }
                let (src_buf_name, src_base_offset) = match &wspec.args[0] {
                    WorkerArg::Call(CallArg::Buf { buf, offset }) => (buf.clone(), *offset),
                    other => {
                        return Err(ExecError::Worker(format!(
                            "nvme worker `{wname}` arg[0] must be a source buffer, got {other:?}"
                        )));
                    }
                };
                if let Some(src_addr) = mem.buffer(&src_buf_name) {
                    if src_base_offset > src_addr.bytes {
                        return Err(ExecError::Worker(format!(
                            "nvme worker `{wname}` src buf `{src_buf_name}` offset {src_base_offset} > {} B",
                            src_addr.bytes
                        )));
                    }
                }
                let req_ep = resolve_dma_endpoint(wname, 1, &wspec.args[1], mem, false, state_active_bytes)?;
                let dst_ep = resolve_dma_endpoint(wname, 2, &wspec.args[2], mem, false, state_active_bytes)?;
                let req_host_ptr = req_ep.host_ptr.ok_or_else(|| {
                    ExecError::Worker(format!("nvme worker `{wname}` req buf `{}` has no host_ptr", req_ep.name))
                })?;
                let dst_host_ptr = dst_ep.host_ptr.ok_or_else(|| {
                    ExecError::Worker(format!("nvme worker `{wname}` dst buf `{}` has no host_ptr", dst_ep.name))
                })?;
                let mut default_row_bytes = infer_buffer_row_bytes(manifest, &src_buf_name, &env);
                if let Some(arg3) = wspec.args.get(3) {
                    if let Some(rb) = eval_worker_scalar(arg3, &env) {
                        if rb > 0 {
                            default_row_bytes = rb as usize;
                        }
                    }
                }

                let nvme_pin_core = select_aux_reactor_core(gpu_numa_node, &claimed_cpu_cores, aux_slot);
                if let Some(c) = nvme_pin_core {
                    aux_reactor_cores.insert(c);
                }
                let reactor = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
                    name: wname.clone(),
                    memory: shared_mem.clone(),
                    src_buf_name,
                    src_base_offset,
                    req_host_ptr,
                    req_bytes: req_ep.base_bytes,
                    dst_host_ptr,
                    dst_bytes: dst_ep.base_bytes,
                    default_row_bytes,
                    cancelable: wspec.cancelable,
                    watch_host_ptr,
                    watch_mode: wspec.watch.mode,
                    clear_on_ack: wspec.watch.clear_on_ack,
                    signal_host_ptr,
                    signal_mode: wspec.signal.mode,
                    signal_value: wspec.signal.value,
                    pin_core: nvme_pin_core,
                    spin_budget: wspec.spin_budget.unwrap_or(32768),
                    shared_cancel: Some(Arc::clone(cancel_flag)),
                })?;
                aux_slot += 1;
                out.insert(wname.clone(), Arc::new(WorkerReactor::Nvme(reactor)));
            }
        }
    }
    let mut claimed_worker_cores = claimed_cpu_cores;
    claimed_worker_cores.extend(aux_reactor_cores);
    Ok((out, claimed_worker_cores))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn allocate_op_scratches(
    primary_ctx: &Arc<CudaContext>,
    manifest: &Manifest,
    resolved_calib: &BTreeMap<String, ConstValue>,
    gpu_numa_node: i32,
    primary_device: u32,
    uma_active: bool,
    secondary_devices: &BTreeMap<u32, DeviceExecState>,
) -> Result<BTreeMap<(String, String), OwnedScratch>, ExecError> {
    let drv = primary_ctx.driver();
    let mut out = BTreeMap::new();
    let max_vars: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
    let env = EvalEnv { constants: &manifest.constants, vars: &max_vars, calib: resolved_calib };
    let gpu_numa_opt = (gpu_numa_node >= 0).then_some(gpu_numa_node as u32);
    let mut zeroed_vram_scratch = false;

    for (op_name, op) in &manifest.ops {
        for (sname, sspec) in &op.scratch {
            let arena_spec = match &sspec.arena {
                Some(aname) => Some((
                    aname.as_str(),
                    manifest.arenas.get(aname).ok_or_else(|| {
                        ExecError::InvalidArg(format!(
                            "op `{op_name}` scratch `{sname}` references unknown arena `{aname}`"
                        ))
                    })?,
                )),
                None => None,
            };
            let bytes = resolve_scratch_bytes(sspec, &env)
                .map_err(|e| ExecError::InvalidArg(format!("op `{op_name}` scratch `{sname}` size: {e}")))?
                .max(256);
            let bytes_usize = usize::try_from(bytes).map_err(|_| {
                ExecError::InvalidArg(format!("op `{op_name}` scratch `{sname}` size {bytes} exceeds usize"))
            })?;

            match arena_spec {
                None | Some((_, Arena::VramStatic { .. } | Arena::VramVmm { .. })) => {
                    let target_dev = arena_spec.and_then(|(_, a)| a.device()).unwrap_or(primary_device);
                    let uma_fold_req = matches!(arena_spec, Some((_, Arena::VramStatic { uma_fold: true, .. })));
                    let sec_ctx_opt = if target_dev != primary_device {
                        let sec = secondary_devices.get(&target_dev).ok_or_else(|| {
                            ExecError::InvalidArg(format!(
                                "op `{op_name}` scratch `{sname}` targets unprovisioned CUDA device {target_dev}"
                            ))
                        })?;
                        Some(Arc::clone(&sec.ctx))
                    } else {
                        None
                    };
                    let target_ctx = sec_ctx_opt.as_ref().unwrap_or(primary_ctx);
                    let fold_uma = uma_fold_req && (target_ctx.is_integrated() || uma_active);
                    let _sec_guard = sec_ctx_opt.as_ref().map(|c| c.make_current_guard()).transpose()?;
                    if fold_uma {
                        let mapped_len = kaze_edge_mem::os::page_align_up(bytes_usize).ok_or_else(|| {
                            ExecError::InvalidArg(format!(
                                "op `{op_name}` scratch `{sname}` size {bytes_usize} overflows page alignment"
                            ))
                        })?;
                        let pin_node = if target_dev == primary_device {
                            gpu_numa_opt
                        } else {
                            let n = target_ctx.numa_node();
                            (n >= 0).then_some(n as u32)
                        };
                        let host_ptr = alloc_numa_anon_pages(mapped_len, pin_node)?;
                        let reg_flags = CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE;
                        // SAFETY: `(host_ptr, mapped_len)` is a fresh OS-page-aligned anonymous mapping.
                        let rc = unsafe { (drv.cuMemHostRegister_v2)(host_ptr as *mut c_void, mapped_len, reg_flags) };
                        if let Err(e) = drv.check(rc, &format!("cuMemHostRegister_v2(uma scratch {op_name}.{sname})")) {
                            // SAFETY: Releases `host_ptr` on registration error.
                            unsafe { free_numa_anon_pages(host_ptr, mapped_len) };
                            return Err(e.into());
                        }
                        let mut dev_ptr = 0u64;
                        // SAFETY: `host_ptr` was registered with `CU_MEMHOSTREGISTER_DEVICEMAP` above.
                        let rc2 =
                            unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut dev_ptr, host_ptr as *mut c_void, 0) };
                        if let Err(e) =
                            drv.check(rc2, &format!("cuMemHostGetDevicePointer_v2(uma scratch {op_name}.{sname})"))
                        {
                            // SAFETY: Unregisters and frees `host_ptr` on error.
                            unsafe {
                                let _ = (drv.cuMemHostUnregister)(host_ptr as *mut c_void);
                                free_numa_anon_pages(host_ptr, mapped_len);
                            }
                            return Err(e.into());
                        }
                        out.insert(
                            (op_name.clone(), sname.clone()),
                            OwnedScratch {
                                drv,
                                dev_id: target_dev,
                                dev_ctx: sec_ctx_opt,
                                dev_ptr,
                                host_ptr: Some(host_ptr),
                                mapped_len,
                                bytes,
                            },
                        );
                    } else {
                        let mut dev_ptr = 0u64;
                        // SAFETY: `cuMemAlloc_v2` allocates `bytes_usize` bytes on the currently bound CUDA context.
                        let rc = unsafe { (drv.cuMemAlloc_v2)(&mut dev_ptr, bytes_usize) };
                        drv.check(rc, &format!("cuMemAlloc_v2(scratch {op_name}.{sname})"))?;
                        // SAFETY: `dev_ptr` owns `bytes_usize` device bytes.
                        let rc_zero = unsafe { (drv.cuMemsetD8_v2)(dev_ptr, 0, bytes_usize) };
                        if let Err(e) = drv.check(rc_zero, &format!("cuMemsetD8_v2(scratch {op_name}.{sname})")) {
                            // SAFETY: Frees `dev_ptr` on zero-init error.
                            unsafe {
                                let _ = (drv.cuMemFree_v2)(dev_ptr);
                            }
                            return Err(e.into());
                        }
                        if sec_ctx_opt.is_some() {
                            // SAFETY: Synchronize legacy stream 0 on secondary device context.
                            let rc_s = unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) };
                            drv.check(rc_s, "cuStreamSynchronize(secondary scratch init)")?;
                        } else {
                            zeroed_vram_scratch = true;
                        }
                        out.insert(
                            (op_name.clone(), sname.clone()),
                            OwnedScratch {
                                drv,
                                dev_id: target_dev,
                                dev_ctx: sec_ctx_opt,
                                dev_ptr,
                                host_ptr: None,
                                mapped_len: 0,
                                bytes,
                            },
                        );
                    }
                }
                Some((_, Arena::HostPinned { numa, .. } | Arena::HostMapped { numa, .. })) => {
                    let mapped_len = kaze_edge_mem::os::page_align_up(bytes_usize).ok_or_else(|| {
                        ExecError::InvalidArg(format!(
                            "op `{op_name}` scratch `{sname}` size {bytes_usize} overflows page alignment"
                        ))
                    })?;
                    let pin_node = match numa {
                        NumaPolicy::GpuLocal => gpu_numa_opt,
                        NumaPolicy::NumaTp | NumaPolicy::Any => None,
                    };
                    let host_ptr = alloc_numa_anon_pages(mapped_len, pin_node)?;
                    let reg_flags = CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE;
                    // SAFETY: `(host_ptr, mapped_len)` is a fresh OS-page-aligned anonymous mapping.
                    let rc = unsafe { (drv.cuMemHostRegister_v2)(host_ptr as *mut c_void, mapped_len, reg_flags) };
                    if let Err(e) = drv.check(rc, &format!("cuMemHostRegister_v2(scratch {op_name}.{sname})")) {
                        // SAFETY: Releases `host_ptr` on registration error.
                        unsafe { free_numa_anon_pages(host_ptr, mapped_len) };
                        return Err(e.into());
                    }
                    let mut dev_ptr = 0u64;
                    // SAFETY: `host_ptr` was registered with `CU_MEMHOSTREGISTER_DEVICEMAP` above.
                    let rc2 = unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut dev_ptr, host_ptr as *mut c_void, 0) };
                    if let Err(e) = drv.check(rc2, &format!("cuMemHostGetDevicePointer_v2(scratch {op_name}.{sname})"))
                    {
                        // SAFETY: Unregisters and frees `host_ptr` on error.
                        unsafe {
                            let _ = (drv.cuMemHostUnregister)(host_ptr as *mut c_void);
                            free_numa_anon_pages(host_ptr, mapped_len);
                        }
                        return Err(e.into());
                    }
                    out.insert(
                        (op_name.clone(), sname.clone()),
                        OwnedScratch {
                            drv,
                            dev_id: primary_device,
                            dev_ctx: None,
                            dev_ptr,
                            host_ptr: Some(host_ptr),
                            mapped_len,
                            bytes,
                        },
                    );
                }
                Some((aname, Arena::NvmeDirect { .. })) => {
                    return Err(ExecError::InvalidArg(format!(
                        "op `{op_name}` scratch `{sname}` cannot reside in nvme_direct arena `{aname}`"
                    )));
                }
            }
        }
    }
    if zeroed_vram_scratch {
        // Synchronize legacy stream 0 so `CU_STREAM_NON_BLOCKING` engine lanes never race
        // `cuMemsetD8_v2` zero-initialization.
        // SAFETY: Legacy stream 0 (`null`) is always valid on the currently bound CUDA context.
        let rc = unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) };
        drv.check(rc, "cuStreamSynchronize(legacy stream 0 after allocate_op_scratches)")?;
    }
    Ok(out)
}
