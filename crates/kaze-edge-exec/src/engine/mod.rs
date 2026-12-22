//! Single-Graph CUDA Graph execution engine with multi-lane concurrency,
//! `memop:*` v2 nodes, `update_node` partial parameter updates, `extern:cublaslt_*`,
//! and the 5-step execution lifecycle (`Reset -> Arm -> Inputs/Update -> Launch -> Sync/Quiesce`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use kaze_edge_manifest::{
    align_up, arena_matches_constraint, normalize_vars, parse_memop, resolve_scratch_bytes, resolve_shape_bytes,
    validate_graph_bucket_vars, Arena, BufferKind, BuiltinLaunch, CalibRole, Call, CallArg, ConstValue, DType, Dir,
    EvalEnv, Fill, GraphMode, Launch, LaunchArg, MachineConfig, Manifest, MemOpInfo, ModuleLaunch, ModuleTarget,
    NumaPolicy, OpSpec, Pack, PackFieldSrc, PackPlan, ParamType, PinStrategy, ProgramSpec, Protocol, ScalarType,
    StateSpec, VarRole, Verified, When, WorkerArg, WorkerDevice, WorkerSpec,
};
use kaze_edge_mem::cuda_driver::{
    CUdeviceptr, CUevent, CUgraph, CUgraphExec, CUgraphNode, CUstream, CudaContext, CudaContextGuard, CudaDriver,
    CUDA_KERNEL_NODE_PARAMS, CUDA_MEMCPY2D, CUDA_SUCCESS, CU_EVENT_DISABLE_TIMING, CU_GRAPH_NODE_TYPE_KERNEL,
    CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST,
    CU_STREAM_CAPTURE_STATUS_ACTIVE, CU_STREAM_WAIT_VALUE_EQ, CU_STREAM_WAIT_VALUE_GEQ, CU_STREAM_WRITE_VALUE_DEFAULT,
};
use kaze_edge_pool::{
    ElasticVmmLedger, TransientStateRequest, VmmLedgerConfig, VmmResizeAction, DEFAULT_VMM_GRANULARITY_BYTES,
};

use crate::cpu_worker::{
    select_aux_reactor_core, AlignedPackBuf, CpuPackTemplate, CpuThreadPool, CpuWorkerConfig, CpuWorkerReactor,
    WorkerReactor, THREAD_SCRATCH_BYTES,
};
use crate::cublaslt::CublasAlgoKey;
use crate::dma_worker::{validate_dma_2d_bounds, DmaEndpoint, DmaWorkerConfig, DmaWorkerOp, DmaWorkerReactor};
use crate::memory::{alloc_numa_anon_pages, detect_gpu_numa_node, free_numa_anon_pages, ExecMemory, SharedExecMemory};
use crate::module::ModuleRegistry;
use crate::nvme_worker::{NvmeWorkerConfig, NvmeWorkerReactor};
use crate::ExecError;

mod init;
mod launch;
mod pack;
mod run;
mod types;

#[cfg(test)]
mod tests;

use launch::*;
use pack::*;
use run::*;
use types::*;
pub use types::{EagerHook, EngineOptions, ExecStats, StepTelemetry, MAX_STEP_LATENCIES_HISTORY};

/// Pure-Rust heterogeneous execution engine (CUDA Graph + MemOp v2 + NUMA CPU/DMA/NVMe workers).
///
/// Field declaration order defines Rust's exact `Drop` order (after `Drop::drop` sets `cancel_flag`,
/// synchronizes secondary/primary contexts, and binds `ctx`):
/// 1. `workers` & `worker_list` & `direct_cpu_pool` (join all CPU/DMA/NVMe threads before unmapping any memory),
/// 2. `graphs` (destroy `CUgraphExec`/`CUgraph` while modules and context are alive),
/// 3. `step_timer` & `wait_timer_pool` (destroy CUDA timing events while context is alive),
/// 4. `lanes` (destroy primary streams & cuBLASLt handles while context is alive),
/// 5. `secondary_devices` (synchronize & destroy secondary device streams/modules on each owning context),
/// 6. `fill_staging` & `op_scratches` (unregister pinned staging & free device/host scratch buffers),
/// 7. `modules` (unload primary `.cubin` modules and close `.so` libraries),
/// 8. `memory` (free VRAM/VMM/pinned/mapped allocations),
/// 9. `ctx` (release primary CUDA context LAST!).
pub struct Engine {
    verified: Verified,
    protocol: Option<Protocol>,
    pub machine: Option<MachineConfig>,
    pub resolved_calib: BTreeMap<String, ConstValue>,
    pub gpu_index: u32,
    primary_device: u32,
    pub gpu_numa_node: i32,
    pub force_eager: bool,
    profile_gpu_waits: bool,
    record_step_timing: bool,
    record_step_timing_flag: Arc<AtomicBool>,
    sample_proc_memory_per_step: bool,
    cpu_threads_override: Option<usize>,
    cpu_scratch_bytes: usize,
    cancel_flag: Arc<AtomicU32>,
    offload_policy: [u32; 2],
    offload_policy_dirty: bool,
    state_capacity_dirty: bool,
    state_capacity_dirty_flag: Arc<AtomicBool>,
    preserved_cache_dirty_flag: Arc<AtomicBool>,
    external_vram_reserved_bytes: u64,
    memory_mut_touched: bool,
    derive_executed: bool,
    transient_vmm_free_headroom_override: Option<u64>,
    cached_vram_vmm_bytes: u64,
    cached_rss_hwm_bytes: u64,
    direct_cpu_busy_ns: u64,
    direct_cpu_dispatches: u64,

    // Pre-indexed zero-clone metadata tables.
    programs: BTreeMap<String, (usize, Arc<ProgramSpec>)>,
    ops: BTreeMap<String, Arc<OpSpec>>,
    bucket_var_names: Vec<String>,
    update_var_names: Vec<String>,
    exact_max_ctx_var: Option<String>,
    state_capacity_targets: Vec<(String, String)>,
    offload_policy_targets: Vec<(String, DType)>,
    state_active_bytes: BTreeMap<String, Arc<AtomicU64>>,
    last_synced_state_bytes: BTreeMap<String, u64>,
    lazy_paged_backings: Vec<LazyPagedBackingInfo>,
    has_unpinned_lazy_backing: bool,
    prewarmed_configs: PrewarmedConfigLru,
    worker_pre_snap: Vec<WorkerPreSnap>,

    workers: BTreeMap<String, Arc<WorkerReactor>>,
    worker_list: Vec<Arc<WorkerReactor>>,
    claimed_worker_cores: BTreeSet<u32>,
    direct_cpu_pool: Option<CpuThreadPool>,
    graphs: BTreeMap<GraphKey, CapturedGraph>,
    last_layout_epoch: u64,
    step_timer: StepTimerEvents,
    wait_timer_pool: WaitTimerPool,
    lanes: Vec<LaneCtx>,
    secondary_devices: BTreeMap<u32, DeviceExecState>,
    fill_staging: Option<PinnedStagingSlab>,
    readonly_input_buffers: BTreeSet<String>,
    last_staged_inputs: BTreeMap<String, Vec<u8>>,
    op_scratches: BTreeMap<(String, String), OwnedScratch>,
    modules: ModuleRegistry,
    memory: SharedExecMemory,
    ctx: Arc<CudaContext>,
    step_counter: u64,
    stats: ExecStats,
}

// SAFETY: CUDA primary contexts, streams, graphs, and loaded modules are safe to transfer across
// threads when synchronized via exclusive `&mut self` access (e.g. `Mutex<Engine>`), and every
// execution entry point binds `self.ctx.bind()?` onto the calling thread.
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        self.request_cancel();
        for sec in self.secondary_devices.values() {
            let _ = sec.ctx.synchronize();
        }
        let _ = self.ctx.synchronize();
        let _ = self.ctx.set_current();
    }
}

impl Engine {
    /// Read-only view of the immutable, statically verified [`Manifest`].
    pub fn manifest(&self) -> &Manifest {
        self.verified.manifest()
    }

    pub fn verified(&self) -> &Verified {
        &self.verified
    }

    pub fn protocol(&self) -> Option<&Protocol> {
        self.protocol.as_ref()
    }

    pub fn driver(&self) -> &'static CudaDriver {
        self.ctx.driver()
    }

    pub fn memory(&self) -> &dyn ExecMemory {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut dyn ExecMemory {
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            let _ = self.flush_staged_fills();
        }
        self.last_staged_inputs.clear();
        self.memory_mut_touched = true;
        &mut self.memory
    }

    /// Shared cooperative cancellation flag wired to every `KazeCpuCtx::cancel_flag`.
    pub fn cancel_flag(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.cancel_flag)
    }

    /// Signals cooperative cancellation to in-flight CPU/NVMe workers and direct `cpu_cabi` ops.
    pub fn request_cancel(&self) {
        self.cancel_flag.store(1, Ordering::Release);
        for w in &self.worker_list {
            w.request_cancel();
        }
    }

    /// Clears cooperative cancellation flag prior to launching a new request/step.
    pub fn reset_cancel(&self) {
        self.cancel_flag.store(0, Ordering::Release);
    }

    /// Enables or disables per-wait CUDA timing instrumentation for `gpu_wait_ms` / `gpu_active_ms`.
    /// When enabled on programs containing `memop:wait_*`, executes via instrumented eager launches.
    pub fn set_profile_gpu_waits(&mut self, enable: bool) {
        self.profile_gpu_waits = enable;
    }

    /// Enables or disables per-step CUDA timing events (`step_timer.start`/`end` and
    /// `cuEventElapsedTime_v2`). Defaults to `true` for benchmarks/diagnostics; serving hot loops
    /// can disable it to eliminate per-token `cuEventRecord` overhead.
    pub fn set_record_step_timing(&mut self, enable: bool) {
        self.record_step_timing = enable;
        self.record_step_timing_flag.store(enable, Ordering::Relaxed);
    }

    /// Opt-in per-step `/proc/self/status` and VMM memory sampling (defaults to `false` to avoid
    /// hot-loop syscall overhead; use [`Self::sample_memory_telemetry`] for on-demand snapshots).
    pub fn set_sample_proc_memory_per_step(&mut self, enable: bool) {
        self.sample_proc_memory_per_step = enable;
    }

    /// Samples live `vram_vmm` active bytes and `/proc/self/status` `VmHWM`, refreshing cached
    /// telemetry values and returning `(vram_vmm_mib, rss_hwm_mib)`.
    pub fn sample_memory_telemetry(&mut self) -> (f64, f64) {
        self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
        self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let vmm_mib = self.cached_vram_vmm_bytes as f64 / (1024.0 * 1024.0);
        let hwm_mib = self.cached_rss_hwm_bytes as f64 / (1024.0 * 1024.0);
        self.stats.last_telemetry.vram_vmm_mib = vmm_mib;
        self.stats.last_telemetry.rss_hwm_mib = hwm_mib;
        (vmm_mib, hwm_mib)
    }

    /// Stages input/fill bytes asynchronously onto `lanes[0].stream` via a persistent NUMA-local
    /// pinned host staging slab (or directly into host memory for host-resident buffers), avoiding
    /// legacy stream-0 sync barriers during steady-state decode.
    ///
    /// Staged transfers are ordered on `lanes[0].stream` ahead of the next [`Self::run_program`] /
    /// [`Self::run_program_with_hook`] launch. Call [`Self::flush_staged_fills`] only if inspecting
    /// staged device memory directly via `memory().copy_d2h()` without launching a program.
    pub fn stage_fill_async(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError> {
        const MAX_DEDUP_BYTES: usize = 4096;
        let can_dedup = data.len() <= MAX_DEDUP_BYTES && self.readonly_input_buffers.contains(buf_name);
        if can_dedup {
            if let Some(prev) = self.last_staged_inputs.get(buf_name) {
                if prev.as_slice() == data {
                    return Ok(());
                }
            }
        }
        let addr = self
            .memory
            .buffer(buf_name)
            .ok_or_else(|| ExecError::InvalidArg(format!("unknown buffer `{buf_name}`")))?;
        if (data.len() as u64) > addr.bytes {
            return Err(ExecError::InvalidArg(format!(
                "stage_fill_async of {} B exceeds buffer `{buf_name}` size {} B",
                data.len(),
                addr.bytes
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        // Exclude `ArenaTier::VramStatic` (including `UmaFolded`) so UMA device buffers stay
        // stream-ordered on `lanes[0].stream` via `copy_h2d_async` instead of racing GPU kernels
        // with an unsynchronized host `memcpy`.
        let copy_res = if (addr.host_ptr.is_some() && addr.tier != kaze_edge_manifest::ArenaTier::VramStatic)
            || self.memory.buffer_device(buf_name).is_some_and(|dev| dev != self.primary_device)
        {
            self.memory.copy_h2d(buf_name, data)
        } else {
            self.ctx.bind()?;
            let drv = self.ctx.driver();
            let stream0 = self.lanes[0].stream;
            let gpu_numa = (self.gpu_numa_node >= 0).then_some(self.gpu_numa_node as u32);
            if self.fill_staging.is_none() {
                self.fill_staging = Some(PinnedStagingSlab::new(drv, PinnedStagingSlab::INITIAL_CAP, gpu_numa)?);
            }
            let slab = self.fill_staging.as_mut().expect("fill_staging initialized");
            let staged = slab.stage_copy(stream0, data)?;
            // SAFETY: `stream0` is valid on the bound context, and `staged` lives inside `self.fill_staging`
            // whose cursor only wraps or frees after `cuStreamSynchronize(stream0)`.
            unsafe { self.memory.copy_h2d_async(buf_name, staged, stream0) }
        };
        if let Err(err) = copy_res {
            self.last_staged_inputs.remove(buf_name);
            return Err(err);
        }
        if can_dedup {
            let entry = self.last_staged_inputs.entry(buf_name.to_owned()).or_default();
            entry.clear();
            entry.extend_from_slice(data);
        } else {
            self.last_staged_inputs.remove(buf_name);
        }
        Ok(())
    }

    /// Batched convenience wrapper over [`Self::stage_fill_async`].
    pub fn stage_fills_async(&mut self, writes: &[(&str, &[u8])]) -> Result<(), ExecError> {
        for &(buf_name, data) in writes {
            self.stage_fill_async(buf_name, data)?;
        }
        Ok(())
    }

    /// Synchronizes `lanes[0].stream` and resets the persistent pinned staging slab cursor.
    pub fn flush_staged_fills(&mut self) -> Result<(), ExecError> {
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            self.ctx.bind()?;
            let drv = self.ctx.driver();
            let stream0 = self.lanes[0].stream;
            // SAFETY: `stream0` is a live CUDA stream on the bound context.
            let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
            drv.check(rc, "cuStreamSynchronize(flush_staged_fills)")?;
            if let Some(ref mut slab) = self.fill_staging {
                slab.reset_after_sync();
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> &ExecStats {
        &self.stats
    }

    pub fn last_telemetry(&self) -> &StepTelemetry {
        &self.stats.last_telemetry
    }

    pub fn set_force_eager(&mut self, eager: bool) {
        self.force_eager = eager;
    }

    /// Updates the live offload policy (`[frac_q16, promote_min_k]`) staged into any
    /// `fill: "offload_policy"` buffers before launch (dirty-tracked — zero redundant H2D copies).
    pub fn set_offload_policy(&mut self, frac_q16: u32, promote_min_k: u32) {
        let next = [frac_q16, promote_min_k];
        if next != self.offload_policy {
            self.offload_policy = next;
            self.offload_policy_dirty = true;
        }
    }

    /// Returns the current `[frac_q16, promote_min_k]` offload policy.
    pub fn offload_policy(&self) -> [u32; 2] {
        self.offload_policy
    }

    /// Updates a state's live active capacity (e.g. `expert_cache` cap), refreshes the lock-free
    /// DMA atomic snapshot, and marks `fill: "state_capacity"` buffers dirty.
    ///
    /// When shrinking (`bytes < prev_active`), flushes staged fills and synchronizes all primary
    /// and secondary GPU lanes BEFORE unmapping VMM pages so no in-flight kernel faults.
    pub fn set_state_active_bytes(&mut self, state_name: &str, bytes: u64) -> Result<u64, ExecError> {
        let prev_st = self.memory.state(state_name);
        let prev_active = prev_st.map_or(0, |s| s.active_bytes);
        let prev_backing_dp = prev_st.map_or(0, |s| s.backing_dev_ptr);
        if bytes < prev_active {
            if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
                self.flush_staged_fills()?;
            }
            self.sync_all_lanes()?;
        }
        let actual = self.memory.set_state_active_bytes(state_name, bytes)?;
        let new_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        if prev_backing_dp == 0 && new_backing_dp != 0 {
            self.mark_lazy_backing_pinned(state_name);
            self.sync_all_lanes_and_invalidate_graphs()?;
            self.last_layout_epoch = self.memory.layout_epoch();
        } else {
            self.invalidate_graphs_for_state_active_bytes(state_name, actual)?;
        }
        if let Some(atom) = self.state_active_bytes.get(state_name) {
            atom.store(actual, Ordering::Release);
        }
        if self.last_synced_state_bytes.get(state_name).copied() != Some(actual) {
            self.state_capacity_dirty = true;
        }
        self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
        self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        Ok(actual)
    }

    fn sync_if_layout_epoch_changed(&mut self) -> Result<(), ExecError> {
        let cur_epoch = self.memory.layout_epoch();
        if cur_epoch != self.last_layout_epoch {
            self.sync_all_lanes_and_invalidate_graphs()?;
            self.refresh_state_active_bytes_from_memory()?;
            self.last_layout_epoch = self.memory.layout_epoch();
        }
        Ok(())
    }

    fn sync_all_lanes(&self) -> Result<(), ExecError> {
        self.ctx.bind()?;
        let drv = self.ctx.driver();
        for (idx, lane) in self.lanes.iter().enumerate() {
            // SAFETY: `lane.stream` is a live CUDA stream on the bound primary context.
            let rc = unsafe { (drv.cuStreamSynchronize)(lane.stream) };
            drv.check(rc, &format!("cuStreamSynchronize(lane {idx} before graph invalidation)"))?;
        }
        for (&dev_id, sec) in &self.secondary_devices {
            let _g = sec.ctx.make_current_guard()?;
            for (idx, lane) in sec.lanes.iter().enumerate() {
                // SAFETY: `lane.stream` is a live CUDA stream on `sec.ctx`.
                let rc = unsafe { (drv.cuStreamSynchronize)(lane.stream) };
                drv.check(rc, &format!("cuStreamSynchronize(dev {dev_id} lane {idx} before graph invalidation)"))?;
            }
        }
        Ok(())
    }

    fn sync_all_lanes_and_invalidate_graphs(&mut self) -> Result<(), ExecError> {
        self.sync_all_lanes()?;
        self.graphs.clear();
        self.prewarmed_configs.clear();
        self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        Ok(())
    }

    /// Selectively invalidates ONLY cached CUDA Graphs that captured a primary
    /// `CallArg::State { state, offset }` with `offset > 0` where `actual <= max_off`.
    fn invalidate_graphs_for_state_active_bytes(&mut self, state_name: &str, actual: u64) -> Result<(), ExecError> {
        let any_stale = self
            .graphs
            .values()
            .any(|cg| state_nonzero_offsets_invalidated(&cg.state_max_nonzero_offsets, state_name, actual));
        if any_stale {
            self.sync_all_lanes()?;
            retain_graphs_for_state_active_bytes(
                &mut self.graphs,
                |cg| &cg.state_max_nonzero_offsets,
                state_name,
                actual,
            );
        }
        Ok(())
    }

    fn mark_lazy_backing_pinned(&mut self, state_name: &str) {
        let mut any_unpinned = false;
        for b in &mut self.lazy_paged_backings {
            if b.state_name == state_name {
                b.pinned = true;
            }
            if !b.pinned {
                any_unpinned = true;
            }
        }
        self.has_unpinned_lazy_backing = any_unpinned;
    }

    /// Lazily touches and CUDA-pins a `PagedTokens` state's `PinStrategy::PinAfterFill` host
    /// `backing_arena` before the first overflow page (`pid >= active_pages`) is accessed by GPU.
    ///
    /// Fast-paths in O(1) when already pinned or unpinnable. On the one-time `0 -> non-zero`
    /// `backing_dev_ptr` transition, drains active GPU streams and clears captured CUDA Graphs so
    /// subsequent launches capture the live non-zero `backing_dev_ptr`.
    pub fn ensure_state_backing_pinned(&mut self, state_name: &str) -> Result<bool, ExecError> {
        if !self.has_unpinned_lazy_backing {
            return Ok(false);
        }
        if !self.lazy_paged_backings.iter().any(|b| !b.pinned && b.state_name == state_name) {
            return Ok(false);
        }
        let Some(sr) = self.memory.state(state_name) else {
            self.mark_lazy_backing_pinned(state_name);
            return Ok(false);
        };
        if sr.backing_bytes == 0 || sr.backing_dev_ptr != 0 {
            self.mark_lazy_backing_pinned(state_name);
            return Ok(false);
        }
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            self.flush_staged_fills()?;
        }
        self.sync_all_lanes()?;
        let changed = self.memory.ensure_state_backing_pinned(state_name)?;
        self.mark_lazy_backing_pinned(state_name);
        if changed {
            self.graphs.clear();
            self.prewarmed_configs.clear();
            self.last_layout_epoch = self.memory.layout_epoch();
            self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        }
        Ok(changed)
    }

    /// Ensures every lazily pinnable `PinStrategy::PinAfterFill` `PagedTokens` host `backing_arena`
    /// is materialized and CUDA-pinned before a step that overflows live VRAM pages (either via
    /// explicit `max_explicit_page_id >= active_pages` or contiguous `max_ctx_tokens` exceeding
    /// `active_pages * page_tokens`).
    ///
    /// Zero `RwLock`, zero `BTreeMap` lookup, and zero heap allocation on the hot path.
    pub fn ensure_paged_backings_pinned_if_overflow(
        &mut self,
        max_ctx_tokens: Option<u64>,
        max_explicit_page_id: Option<u32>,
    ) -> Result<(), ExecError> {
        if !self.has_unpinned_lazy_backing || (max_ctx_tokens.is_none() && max_explicit_page_id.is_none()) {
            return Ok(());
        }
        if self.memory_mut_touched {
            self.refresh_state_active_bytes_from_memory()?;
            self.memory_mut_touched = false;
            if !self.has_unpinned_lazy_backing {
                return Ok(());
            }
        }
        for idx in 0..self.lazy_paged_backings.len() {
            let b = &self.lazy_paged_backings[idx];
            if b.pinned {
                continue;
            }
            let active_pages = b.active_bytes_atom.load(Ordering::Relaxed) / b.page_bytes;
            let overflow_by_pid = max_explicit_page_id.is_some_and(|pid| u64::from(pid) >= active_pages);
            let overflow_by_ctx = max_ctx_tokens.is_some_and(|toks| toks.div_ceil(b.page_tokens) > active_pages);
            if overflow_by_pid || overflow_by_ctx {
                let sname = b.state_name.clone();
                let _ = self.ensure_state_backing_pinned(&sname)?;
            }
        }
        Ok(())
    }

    /// Ensures any lazy `PagedTokens` host `backing_arena` that MUST be pinned for `prog_id` is
    /// materialized before capture/execution (zero `RwLock`, zero `prog.calls` scan on hot path):
    /// - Always pins when `self.protocol.is_none()` (raw standalone manifest without protocol
    ///   page-table overflow tracking),
    /// - Always pins when `active_bytes == 0` (0 VRAM pages -> page 0 lives in host backing),
    /// - Always pins when `prog_id` passes `state@backing` to a builtin/extern op (`dma_gather_2d`,
    ///   `peer_copy`, `cublaslt_*`),
    /// - Always pins when a non-bucketed `VarRole::MaxContext` var in `vars` exceeds the state's
    ///   live VRAM page capacity (`active_pages * page_tokens`).
    fn auto_pin_required_state_backings(
        &mut self,
        prog_id: usize,
        vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        if !self.has_unpinned_lazy_backing {
            return Ok(());
        }
        if self.memory_mut_touched {
            self.refresh_state_active_bytes_from_memory()?;
            self.memory_mut_touched = false;
            if !self.has_unpinned_lazy_backing {
                return Ok(());
            }
        }
        let exact_max_ctx = self.exact_max_ctx_var.as_deref().and_then(|v| vars.get(v).copied());
        let no_protocol = self.protocol.is_none();
        for idx in 0..self.lazy_paged_backings.len() {
            let b = &self.lazy_paged_backings[idx];
            if b.pinned {
                continue;
            }
            let active_bytes = b.active_bytes_atom.load(Ordering::Relaxed);
            let overflow_by_max_ctx =
                exact_max_ctx.is_some_and(|mc| mc.div_ceil(b.page_tokens) > active_bytes / b.page_bytes);
            let must_pin = no_protocol
                || active_bytes == 0
                || overflow_by_max_ctx
                || b.builtin_in_program.get(prog_id).copied().unwrap_or(false);
            if must_pin {
                let sname = b.state_name.clone();
                let _ = self.ensure_state_backing_pinned(&sname)?;
            }
        }
        Ok(())
    }

    /// Zeroes a single sequence slot inside a `PerSeq` persistent state (and its host backing if present).
    pub fn reset_state_slot(&mut self, state_name: &str, slot: usize) -> Result<(), ExecError> {
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            self.flush_staged_fills()?;
        }
        self.memory.reset_state_slot(state_name, slot)
    }

    /// Copies discontiguous physical pages `page_ids` from a `PagedTokens` state into contiguous `out`.
    pub fn copy_state_pages_d2h(&self, state_name: &str, page_ids: &[u32], out: &mut [u8]) -> Result<(), ExecError> {
        self.memory.copy_state_pages_d2h(state_name, page_ids, out)
    }

    /// Copies contiguous host slice `data` into discontiguous physical pages `page_ids` of a `PagedTokens` state.
    pub fn copy_state_pages_h2d(&mut self, state_name: &str, page_ids: &[u32], data: &[u8]) -> Result<(), ExecError> {
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            self.flush_staged_fills()?;
        }
        let prev_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        self.memory.copy_state_pages_h2d(state_name, page_ids, data)?;
        let new_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        if prev_backing_dp == 0 && new_backing_dp != 0 {
            self.mark_lazy_backing_pinned(state_name);
            self.sync_all_lanes_and_invalidate_graphs()?;
            self.last_layout_epoch = self.memory.layout_epoch();
        }
        Ok(())
    }

    /// Copies `(src_offset, dst_offset, len_bytes)` byte slices inside persistent state
    /// `state_name` directly on GPU via `cuMemcpyDtoDAsync_v2` (zero host bounce allocations or
    /// PCIe transfers).
    pub fn copy_state_slices_d2d(&mut self, state_name: &str, copies: &[(u64, u64, u64)]) -> Result<(), ExecError> {
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            self.flush_staged_fills()?;
        }
        self.memory.copy_state_slices_d2d(state_name, copies)
    }

    /// Copies `(src_page, dst_page)` physical pages inside a `PagedTokens` state directly on GPU
    /// via `cuMemcpyDtoDAsync_v2` (zero host bounce allocations or PCIe transfers).
    pub fn copy_state_pages_d2d(&mut self, state_name: &str, page_moves: &[(u32, u32)]) -> Result<(), ExecError> {
        if self.fill_staging.as_ref().is_some_and(|s| s.cursor > 0) {
            self.flush_staged_fills()?;
        }
        let prev_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        self.memory.copy_state_pages_d2d(state_name, page_moves)?;
        let new_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        if prev_backing_dp == 0 && new_backing_dp != 0 {
            self.mark_lazy_backing_pinned(state_name);
            self.sync_all_lanes_and_invalidate_graphs()?;
            self.last_layout_epoch = self.memory.layout_epoch();
        }
        Ok(())
    }

    /// Returns the resolved minimum physical byte floor for persistent state `state_name`.
    pub fn state_min_bytes(&self, state_name: &str) -> Option<u64> {
        self.memory.state_min_bytes(state_name)
    }

    /// Returns the logical GPU device index owning VRAM buffer `name` (`None` for host/NVMe or unknown).
    pub fn buffer_device(&self, name: &str) -> Option<u32> {
        self.memory.buffer_device(name)
    }

    /// Returns the logical GPU device index owning persistent state `name` (`None` if unknown).
    pub fn state_device(&self, name: &str) -> Option<u32> {
        self.memory.state_device(name)
    }

    /// Issues an asynchronous cross-GPU peer copy of `bytes` from `(src_dev, src_ptr)` to
    /// `(dst_dev, dst_ptr)` on `stream`.
    ///
    /// # Safety
    /// `src_ptr` and `dst_ptr` must be valid device allocations for `bytes` on `src_dev` and
    /// `dst_dev` respectively, and `stream` must be a valid `CUstream` (or null).
    pub unsafe fn peer_copy_async(
        &self,
        dst_dev: u32,
        dst_ptr: CUdeviceptr,
        src_dev: u32,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), ExecError> {
        // SAFETY: Caller upholds `ExecMemory::peer_copy_async` safety invariants.
        unsafe { self.memory.peer_copy_async(dst_dev, dst_ptr, src_dev, src_ptr, bytes, stream) }
    }

    fn refresh_state_active_bytes_from_memory(&mut self) -> Result<(), ExecError> {
        let mut any_graph_stale = false;
        for (sname, atom) in &self.state_active_bytes {
            if let Some(st) = self.memory.state(sname) {
                atom.store(st.active_bytes, Ordering::Release);
                if self.last_synced_state_bytes.get(sname).copied() != Some(st.active_bytes) {
                    self.state_capacity_dirty = true;
                }
                if !any_graph_stale
                    && self.graphs.values().any(|cg| {
                        state_nonzero_offsets_invalidated(&cg.state_max_nonzero_offsets, sname, st.active_bytes)
                    })
                {
                    any_graph_stale = true;
                }
            }
        }
        if self.has_unpinned_lazy_backing {
            let mut newly_pinned = false;
            let mut any_unpinned = false;
            for b in &mut self.lazy_paged_backings {
                if !b.pinned {
                    let now_pinned = self
                        .memory
                        .state(&b.state_name)
                        .is_none_or(|sr| sr.backing_bytes == 0 || sr.backing_dev_ptr != 0);
                    if now_pinned {
                        b.pinned = true;
                        newly_pinned = true;
                    } else {
                        any_unpinned = true;
                    }
                }
            }
            self.has_unpinned_lazy_backing = any_unpinned;
            if newly_pinned {
                self.sync_all_lanes_and_invalidate_graphs()?;
                self.last_layout_epoch = self.memory.layout_epoch();
                any_graph_stale = false;
            }
        }
        if any_graph_stale && !self.graphs.is_empty() {
            self.sync_all_lanes()?;
            let mem = &self.memory;
            self.graphs.retain(|_, cg| {
                !cg.state_max_nonzero_offsets.iter().any(|(sname, &max_off)| {
                    max_off > 0 && mem.state(sname).is_some_and(|st| st.active_bytes <= max_off)
                })
            });
        }
        self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
        Ok(())
    }

    /// Writes `fill: "state_capacity"` input buffers from live `state.active_bytes` via async
    /// staging on `lanes[0].stream` and clears `state_capacity_dirty`.
    pub fn sync_state_capacity_buffers(&mut self) -> Result<(), ExecError> {
        for i in 0..self.state_capacity_targets.len() {
            let target_state = self.state_capacity_targets[i].0.clone();
            let buf_name = self.state_capacity_targets[i].1.clone();
            let st = self.memory.state(&target_state).ok_or_else(|| {
                ExecError::InvalidArg(format!("buffer `{buf_name}` capacity_of unknown state `{target_state}`"))
            })?;
            if let Some(atom) = self.state_active_bytes.get(&target_state) {
                atom.store(st.active_bytes, Ordering::Release);
            }
            let bytes = st.active_bytes.to_ne_bytes();
            self.stage_fill_async(&buf_name, &bytes)?;
            self.last_synced_state_bytes.insert(target_state, st.active_bytes);
        }
        self.state_capacity_dirty = false;
        Ok(())
    }

    /// Writes `fill: "offload_policy"` input buffers from `self.offload_policy` (`[frac_q16, promote_min_k]`)
    /// via async staging on `lanes[0].stream` and clears `offload_policy_dirty`.
    pub fn sync_offload_policy_buffers(&mut self) -> Result<(), ExecError> {
        let policy = self.offload_policy;
        for i in 0..self.offload_policy_targets.len() {
            let (buf_name, dtype) = self.offload_policy_targets[i].clone();
            let Some(addr) = self.memory.buffer(&buf_name) else {
                continue;
            };
            match dtype {
                DType::U32 => {
                    let mut bytes = [0u8; 8];
                    bytes[0..4].copy_from_slice(&policy[0].to_ne_bytes());
                    bytes[4..8].copy_from_slice(&policy[1].to_ne_bytes());
                    let n = (addr.bytes as usize).min(bytes.len());
                    self.stage_fill_async(&buf_name, &bytes[..n])?;
                }
                DType::U64 => {
                    let mut bytes = [0u8; 16];
                    bytes[0..8].copy_from_slice(&u64::from(policy[0]).to_ne_bytes());
                    bytes[8..16].copy_from_slice(&u64::from(policy[1]).to_ne_bytes());
                    let n = (addr.bytes as usize).min(bytes.len());
                    self.stage_fill_async(&buf_name, &bytes[..n])?;
                }
                other => {
                    return Err(ExecError::InvalidArg(format!(
                        "buffer `{buf_name}` has fill=offload_policy with unsupported dtype `{other}`"
                    )));
                }
            }
        }
        self.offload_policy_dirty = false;
        Ok(())
    }

    fn sync_dirty_control_buffers_before_arm(&mut self) -> Result<(), ExecError> {
        if self.memory_mut_touched {
            self.refresh_state_active_bytes_from_memory()?;
            self.memory_mut_touched = false;
        }
        if self.state_capacity_dirty && !self.state_capacity_targets.is_empty() {
            self.sync_state_capacity_buffers()?;
        } else {
            self.state_capacity_dirty = false;
        }
        if self.offload_policy_dirty && !self.offload_policy_targets.is_empty() {
            self.sync_offload_policy_buffers()?;
        } else {
            self.offload_policy_dirty = false;
        }
        Ok(())
    }
}
