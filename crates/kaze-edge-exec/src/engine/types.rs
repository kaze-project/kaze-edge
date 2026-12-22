//! Internal and public data types, telemetry structs, and RAII guards for [`Engine`](super::Engine).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use kaze_edge_manifest::{Manifest, ProgramSpec, VarRole};
use kaze_edge_mem::cuda_driver::{
    CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUstream, CudaContext, CudaDriver, CUDA_SUCCESS,
    CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING,
};
use kaze_edge_pool::VmmResizeAction;
use serde::Serialize;

use crate::cpu_worker::{PoolShared, WorkerReactor};
use crate::cublaslt::CublasLtStreamCtx;
use crate::memory::{alloc_numa_anon_pages, free_numa_anon_pages, ExecMemory, SharedExecMemory};
use crate::module::ModuleRegistry;
use crate::ExecError;

/// Maximum number of recent step latencies retained in [`ExecStats::step_latencies_us`].
pub const MAX_STEP_LATENCIES_HISTORY: usize = 4096;

/// Eager per-call inspection/injection callback passed to [`Engine::run_program_with_hook`].
pub type EagerHook<'a> = &'a mut dyn FnMut(usize, &str, &mut dyn ExecMemory) -> Result<(), ExecError>;

/// Per-step 4-engine hardware telemetry (GPU / PCIe DMA / CPU / NVMe + VRAM/RSS).
#[derive(Debug, Clone, Default, Serialize)]
pub struct StepTelemetry {
    /// End-to-end host wall-clock duration of the full step (`run_program_with_hook`) in milliseconds.
    pub step_wall_ms: f64,
    /// Total GPU stream wall span (`step_timer.start..step_timer.end`) in milliseconds.
    pub gpu_stream_wall_ms: f64,
    /// Active GPU compute time in milliseconds (equals `gpu_active_ms`; excludes measured `memop:wait_*` stalls).
    pub gpu_compute_ms: f64,
    /// Hardware GPU time spent stalled in `memop:wait_*` calls in milliseconds (eager / `profile_gpu_waits` mode).
    pub gpu_wait_ms: f64,
    /// Active GPU execution time (`(gpu_stream_wall_ms - gpu_wait_ms).max(0.0)`) in milliseconds.
    pub gpu_active_ms: f64,
    /// Max hardware PCIe DMA busy span across parallel DMA workers in milliseconds (used for `pcie_gbps`).
    pub pcie_transfer_ms: f64,
    /// Sum of hardware PCIe DMA busy durations across all DMA workers in milliseconds.
    pub pcie_transfer_sum_ms: f64,
    /// Bytes transferred over PCIe (`HtoD`/`DtoH`, excluding VRAM `DtoD`) by `workers(device="dma")`.
    pub pcie_bytes: u64,
    /// Effective PCIe DMA bandwidth (`pcie_bytes / pcie_transfer_ms`) in GB/s.
    pub pcie_gbps: f64,
    /// Max busy span across parallel CPU workers plus direct `cpu_cabi` calls in milliseconds.
    pub cpu_worker_ms: f64,
    /// Sum of busy durations across all CPU workers plus direct `cpu_cabi` calls in milliseconds.
    pub cpu_worker_sum_ms: f64,
    /// Number of CPU worker and direct `cpu_cabi` dispatches during this step.
    pub cpu_dispatches: u64,
    /// Max busy span across parallel NVMe workers (`bytes_read_odirect > 0`) in milliseconds.
    pub nvme_io_ms: f64,
    /// Sum of busy durations across all NVMe workers (`bytes_read_odirect > 0`) in milliseconds.
    pub nvme_io_sum_ms: f64,
    /// Deduplicated 4096B NVMe sectors read during this step.
    pub nvme_unique_sectors: u64,
    /// `O_DIRECT` bytes read from NVMe during this step.
    pub nvme_bytes: u64,
    /// Effective NVMe read bandwidth (`nvme_bytes / nvme_io_ms`) in GB/s.
    pub nvme_gbps: f64,
    /// Current active `vram_vmm` mapped memory in MiB (cached; refreshed on resize/capture/explicit query).
    pub vram_vmm_mib: f64,
    /// Process peak resident set size (`VmHWM`) in MiB (cached; refreshed on resize/capture/explicit query).
    pub rss_hwm_mib: f64,
}

impl StepTelemetry {
    /// Combine consecutive, non-overlapping launches (such as draft and verifier).
    pub fn accumulate(&mut self, step: &Self) {
        self.step_wall_ms += step.step_wall_ms;
        self.gpu_stream_wall_ms += step.gpu_stream_wall_ms;
        self.gpu_compute_ms += step.gpu_compute_ms;
        self.gpu_wait_ms += step.gpu_wait_ms;
        self.gpu_active_ms += step.gpu_active_ms;
        self.pcie_transfer_ms += step.pcie_transfer_ms;
        self.pcie_transfer_sum_ms += step.pcie_transfer_sum_ms;
        self.pcie_bytes = self.pcie_bytes.saturating_add(step.pcie_bytes);
        self.cpu_worker_ms += step.cpu_worker_ms;
        self.cpu_worker_sum_ms += step.cpu_worker_sum_ms;
        self.cpu_dispatches = self.cpu_dispatches.saturating_add(step.cpu_dispatches);
        self.nvme_io_ms += step.nvme_io_ms;
        self.nvme_io_sum_ms += step.nvme_io_sum_ms;
        self.nvme_unique_sectors = self.nvme_unique_sectors.saturating_add(step.nvme_unique_sectors);
        self.nvme_bytes = self.nvme_bytes.saturating_add(step.nvme_bytes);
        self.vram_vmm_mib = self.vram_vmm_mib.max(step.vram_vmm_mib);
        self.rss_hwm_mib = self.rss_hwm_mib.max(step.rss_hwm_mib);
    }

    /// Recompute effective bandwidth from unrounded byte and timing totals.
    pub fn refresh_bandwidth(&mut self) {
        self.pcie_gbps =
            if self.pcie_transfer_ms > 0.0 { (self.pcie_bytes as f64) / (self.pcie_transfer_ms * 1e6) } else { 0.0 };
        self.nvme_gbps = if self.nvme_io_ms > 0.0 { (self.nvme_bytes as f64) / (self.nvme_io_ms * 1e6) } else { 0.0 };
    }
}

/// Runtime execution instrumentation counters (used by verification & benchmarks).
#[derive(Debug, Clone, Default)]
pub struct ExecStats {
    /// Total `cuGraphLaunch` calls executed across all programs.
    pub graph_launches: u64,
    /// Total eager (`graph: false` or forced eager) program runs.
    pub eager_runs: u64,
    /// Total `cuLaunchHostFunc` / `cudaLaunchHostFunc` calls (structurally always 0!).
    pub host_func_calls: u64,
    /// Total `cuGraphExecKernelNodeSetParams_v2` partial node updates (`update_node`).
    pub node_updates: u64,
    /// Total CUDA Graph captures performed.
    pub graph_captures: u64,
    /// Total resident worker dispatches across all workers.
    pub worker_dispatches: u64,
    /// Total bytes transferred by `workers(device="dma")` over PCIe Copy Engine.
    pub dma_bytes_transferred: u64,
    /// Total deduplicated 4096B NVMe sectors read by `workers(device="nvme")`.
    pub nvme_unique_sectors: u64,
    /// Total `O_DIRECT` bytes read from NVMe by `workers(device="nvme")`.
    pub nvme_bytes_read: u64,
    /// Duration of the most recent program execution in microseconds.
    pub last_step_us: f64,
    /// Per-step latency ring buffer in microseconds (capped at [`MAX_STEP_LATENCIES_HISTORY`]).
    pub step_latencies_us: VecDeque<f64>,
    /// Detailed 4-engine hardware telemetry from the most recent program execution.
    pub last_telemetry: StepTelemetry,
}

/// Resolved runtime value for a single argument slot.
#[derive(Debug, Clone, Copy)]
pub(super) enum RVal {
    Ptr { dev_ptr: u64, host_ptr: Option<*mut u8>, bytes: u64, allow_null_dev_ptr: bool },
    U64(u64),
    I64(i64),
    U32(u32),
    I32(i32),
    F32(f32),
    U8(u8),
    I8(i8),
}

impl RVal {
    pub(super) fn as_u64(self) -> Result<u64, ExecError> {
        match self {
            RVal::Ptr { dev_ptr, .. } => Ok(dev_ptr),
            RVal::U64(v) => Ok(v),
            RVal::I64(v) => Ok(v as u64),
            RVal::U32(v) => Ok(v as u64),
            RVal::I32(v) => Ok(v as u64),
            RVal::U8(v) => Ok(v as u64),
            RVal::I8(v) => Ok(v as u64),
            RVal::F32(v) => Ok(v.to_bits() as u64),
        }
    }

    pub(super) fn as_dev_ptr(self) -> Result<u64, ExecError> {
        match self {
            RVal::Ptr { dev_ptr, .. } if dev_ptr != 0 => Ok(dev_ptr),
            RVal::Ptr { .. } => Err(ExecError::InvalidArg(
                "GPU pointer argument references unpinned/unmapped host buffer (dev_ptr == 0)".into(),
            )),
            _ => Err(ExecError::InvalidArg(format!("expected pointer arg, got {self:?}"))),
        }
    }

    pub(super) fn write_bytes(self, width: usize, use_host_ptr: bool, dst: &mut [u8]) -> Result<(), ExecError> {
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(ExecError::InvalidArg(format!("unsupported arg width {width} (must be 1, 2, 4, or 8)")));
        }
        if dst.len() < width {
            return Err(ExecError::InvalidArg(format!("pack buffer too small: need {width}, got {}", dst.len())));
        }
        match (self, width) {
            (RVal::Ptr { dev_ptr, host_ptr, allow_null_dev_ptr, .. }, 8) => {
                let p = if use_host_ptr {
                    host_ptr.ok_or_else(|| {
                        ExecError::InvalidArg("CPU pack references VRAM buffer without host_ptr".into())
                    })? as u64
                } else {
                    if dev_ptr == 0 && !allow_null_dev_ptr {
                        return Err(ExecError::InvalidArg(
                            "GPU pack references unpinned/unmapped host buffer (dev_ptr == 0)".into(),
                        ));
                    }
                    dev_ptr
                };
                dst[..8].copy_from_slice(&p.to_ne_bytes());
            }
            (RVal::Ptr { .. }, _) => {
                return Err(ExecError::InvalidArg(format!("pointer argument strictly requires width 8 (got {width})")));
            }
            (RVal::F32(v), 4) => dst[..4].copy_from_slice(&v.to_ne_bytes()),
            (RVal::F32(_), _) => {
                return Err(ExecError::InvalidArg(format!("f32 argument strictly requires width 4 (got {width})")));
            }
            (_, 8) => dst[..8].copy_from_slice(&self.as_u64()?.to_ne_bytes()),
            (_, 4) => dst[..4].copy_from_slice(&(self.as_u64()? as u32).to_ne_bytes()),
            (_, 2) => dst[..2].copy_from_slice(&(self.as_u64()? as u16).to_ne_bytes()),
            (_, 1) => dst[0] = self.as_u64()? as u8,
            _ => unreachable!("width checked to be in {{1, 2, 4, 8}}"),
        }
        Ok(())
    }
}

/// Per-lane CUDA stream + cuBLASLt context bound to its owning [`CudaContext`].
pub(super) struct LaneCtx {
    pub(super) ctx: Arc<CudaContext>,
    pub(super) stream: CUstream,
    pub(super) cublas: Option<CublasLtStreamCtx>,
}

impl LaneCtx {
    pub(super) fn new(ctx: Arc<CudaContext>) -> Result<Self, ExecError> {
        let _guard = ctx.make_current_guard()?;
        let drv = ctx.driver();
        let mut stream: CUstream = std::ptr::null_mut();
        // SAFETY: `cuStreamCreate` initializes `stream` on the bound `ctx`.
        let rc = unsafe { (drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) };
        drv.check(rc, "cuStreamCreate")?;
        Ok(Self { ctx, stream, cublas: None })
    }

    pub(super) fn ensure_cublas(&mut self) -> Result<&CublasLtStreamCtx, ExecError> {
        if self.cublas.is_none() {
            self.cublas = Some(CublasLtStreamCtx::new(Arc::clone(&self.ctx))?);
        }
        Ok(self.cublas.as_ref().expect("just initialized"))
    }
}

impl Drop for LaneCtx {
    fn drop(&mut self) {
        let _guard = self.ctx.make_current_guard();
        self.cublas = None;
        if !self.stream.is_null() {
            let drv = self.ctx.driver();
            // SAFETY: `self.stream` was created on `self.ctx` (bound above) and is destroyed before `ctx`.
            unsafe {
                let _ = (drv.cuStreamDestroy_v2)(self.stream);
            }
        }
    }
}

/// Reusable CUDA timing events for per-step GPU compute latency measurement.
pub(super) struct StepTimerEvents {
    pub(super) drv: &'static CudaDriver,
    pub(super) start: CUevent,
    pub(super) end: CUevent,
}

impl StepTimerEvents {
    pub(super) fn new(drv: &'static CudaDriver) -> Result<Self, ExecError> {
        let mut start: CUevent = std::ptr::null_mut();
        let mut end: CUevent = std::ptr::null_mut();
        // SAFETY: `cuEventCreate` initializes timing-enabled events on the bound CUDA context.
        let rc_start = unsafe { (drv.cuEventCreate)(&mut start, CU_EVENT_DEFAULT) };
        drv.check(rc_start, "cuEventCreate(step_start)")?;
        // SAFETY: `cuEventCreate` initializes timing-enabled events on the bound CUDA context.
        let rc_end = unsafe { (drv.cuEventCreate)(&mut end, CU_EVENT_DEFAULT) };
        if let Err(e) = drv.check(rc_end, "cuEventCreate(step_end)") {
            // SAFETY: Clean up `start` event if `end` creation fails.
            unsafe {
                let _ = (drv.cuEventDestroy_v2)(start);
            }
            return Err(e.into());
        }
        Ok(Self { drv, start, end })
    }
}

impl Drop for StepTimerEvents {
    fn drop(&mut self) {
        // SAFETY: Both timing events were created by `cuEventCreate` and are destroyed before `ctx`.
        unsafe {
            if !self.end.is_null() {
                let _ = (self.drv.cuEventDestroy_v2)(self.end);
            }
            if !self.start.is_null() {
                let _ = (self.drv.cuEventDestroy_v2)(self.start);
            }
        }
    }
}

/// Reusable pool of CUDA timing event pairs bracketing `memop:wait_*` calls during eager /
/// `profile_gpu_waits` runs to separate active GPU compute from off-GPU wait stalls.
pub(super) struct WaitTimerPool {
    pub(super) drv: &'static CudaDriver,
    pub(super) pairs: Vec<(CUevent, CUevent)>,
    pub(super) recorded: usize,
}

impl WaitTimerPool {
    pub(super) fn new(drv: &'static CudaDriver) -> Self {
        Self { drv, pairs: Vec::new(), recorded: 0 }
    }

    pub(super) fn reset(&mut self) {
        self.recorded = 0;
    }

    pub(super) fn next_pair(&mut self) -> Result<(CUevent, CUevent), ExecError> {
        if self.recorded < self.pairs.len() {
            return Ok(self.pairs[self.recorded]);
        }
        let mut start: CUevent = std::ptr::null_mut();
        let mut end: CUevent = std::ptr::null_mut();
        // SAFETY: Active CUDA context and valid `&mut start` out-pointer.
        let rc_start = unsafe { (self.drv.cuEventCreate)(&mut start, CU_EVENT_DEFAULT) };
        self.drv.check(rc_start, "cuEventCreate(wait_start)")?;
        // SAFETY: Active CUDA context and valid `&mut end` out-pointer.
        let rc_end = unsafe { (self.drv.cuEventCreate)(&mut end, CU_EVENT_DEFAULT) };
        if let Err(e) = self.drv.check(rc_end, "cuEventCreate(wait_end)") {
            // SAFETY: Destroys `start` on `end` creation failure.
            unsafe {
                let _ = (self.drv.cuEventDestroy_v2)(start);
            }
            return Err(e.into());
        }
        self.pairs.push((start, end));
        Ok((start, end))
    }

    pub(super) fn commit(&mut self) {
        if self.recorded < self.pairs.len() {
            self.recorded += 1;
        }
    }

    /// Computes non-overlapping merged wait stall time (ms) across all recorded `memop:wait_*`
    /// pairs relative to `step_start`. Must only be called after `cuStreamSynchronize(stream0)`.
    pub(super) fn harvest_wait_ms(&mut self, step_start: CUevent) -> f64 {
        if self.recorded == 0 {
            return 0.0;
        }
        let mut intervals: Vec<(f64, f64)> = Vec::with_capacity(self.recorded);
        for &(w_start, w_end) in &self.pairs[..self.recorded] {
            let mut s_ms = 0.0f32;
            let mut e_ms = 0.0f32;
            // SAFETY: Stream synchronized so `step_start`, `w_start`, and `w_end` have all completed.
            let rc1 = unsafe { (self.drv.cuEventElapsedTime_v2)(&mut s_ms, step_start, w_start) };
            // SAFETY: Stream synchronized so `step_start`, `w_start`, and `w_end` have all completed.
            let rc2 = unsafe { (self.drv.cuEventElapsedTime_v2)(&mut e_ms, step_start, w_end) };
            if rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && s_ms.is_finite() && e_ms.is_finite() && e_ms > s_ms {
                intervals.push((f64::from(s_ms.max(0.0)), f64::from(e_ms.max(0.0))));
            }
        }
        self.recorded = 0;
        if intervals.is_empty() {
            return 0.0;
        }
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut total = 0.0f64;
        let (mut cur_s, mut cur_e) = intervals[0];
        for (s, e) in intervals.into_iter().skip(1) {
            if s <= cur_e {
                cur_e = cur_e.max(e);
            } else {
                total += cur_e - cur_s;
                cur_s = s;
                cur_e = e;
            }
        }
        total += cur_e - cur_s;
        total
    }
}

impl Drop for WaitTimerPool {
    fn drop(&mut self) {
        for (start, end) in self.pairs.drain(..) {
            // SAFETY: `Engine::drop` synchronizes context before dropping `wait_timer_pool`.
            unsafe {
                if !end.is_null() {
                    let _ = (self.drv.cuEventDestroy_v2)(end);
                }
                if !start.is_null() {
                    let _ = (self.drv.cuEventDestroy_v2)(start);
                }
            }
        }
    }
}

/// Persistent NUMA-local CUDA-registered pinned host staging slab enabling zero-legacy-stream-sync
/// asynchronous fill staging on `lanes[0].stream`.
pub(super) struct PinnedStagingSlab {
    pub(super) drv: &'static CudaDriver,
    pub(super) ptr: *mut u8,
    pub(super) cap: usize,
    pub(super) cursor: usize,
    pub(super) gpu_numa: Option<u32>,
}

impl PinnedStagingSlab {
    pub(super) const INITIAL_CAP: usize = 1024 * 1024;
    pub(super) const MAX_AUTO_GROW_CAP: usize = 16 * 1024 * 1024;

    pub(super) fn new(drv: &'static CudaDriver, initial_cap: usize, gpu_numa: Option<u32>) -> Result<Self, ExecError> {
        let cap = kaze_edge_mem::os::page_align_up(initial_cap.max(Self::INITIAL_CAP))
            .ok_or_else(|| ExecError::InvalidArg("fill staging slab size overflow".into()))?;
        Self::new_exact_aligned(drv, cap, gpu_numa)
    }

    pub(super) fn new_exact_aligned(
        drv: &'static CudaDriver,
        cap: usize,
        gpu_numa: Option<u32>,
    ) -> Result<Self, ExecError> {
        let ptr = alloc_numa_anon_pages(cap, gpu_numa)?;
        let flags = CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE;
        // SAFETY: `(ptr, cap)` is a fresh page-aligned anonymous mapping.
        let rc = unsafe { (drv.cuMemHostRegister_v2)(ptr as *mut c_void, cap, flags) };
        if let Err(e) = drv.check(rc, "cuMemHostRegister_v2(fill staging slab)") {
            // SAFETY: Releases `ptr` on registration failure.
            unsafe {
                free_numa_anon_pages(ptr, cap);
            }
            return Err(e.into());
        }
        Ok(Self { drv, ptr, cap, cursor: 0, gpu_numa })
    }

    pub(super) fn stage_copy(&mut self, stream: CUstream, data: &[u8]) -> Result<&[u8], ExecError> {
        let needed = data.len().max(1).next_multiple_of(64);
        if self.cursor.saturating_add(needed) > self.cap {
            // Synchronize `stream` so all earlier async H2D copies from this slab finish before reuse/growth.
            // SAFETY: `stream` is a live CUDA stream on the bound context.
            let rc = unsafe { (self.drv.cuStreamSynchronize)(stream) };
            self.drv.check(rc, "cuStreamSynchronize(fill staging wrap/grow)")?;
            let cumulative_needed = self.cursor.saturating_add(needed);
            self.cursor = 0;
            // Grow both when a single payload exceeds `cap` AND when cumulative multi-fill steps
            // wrap the slab (up to `MAX_AUTO_GROW_CAP`), eliminating repeated per-step sync stalls.
            if needed > self.cap || (cumulative_needed > self.cap && self.cap < Self::MAX_AUTO_GROW_CAP) {
                let target_cap = if needed > self.cap {
                    needed.next_power_of_two().max(self.cap.saturating_mul(2))
                } else {
                    cumulative_needed.next_power_of_two().max(self.cap.saturating_mul(2)).min(Self::MAX_AUTO_GROW_CAP)
                };
                let aligned_cap = kaze_edge_mem::os::page_align_up(target_cap)
                    .ok_or_else(|| ExecError::InvalidArg("fill staging slab size overflow".into()))?;
                let replacement = Self::new_exact_aligned(self.drv, aligned_cap, self.gpu_numa)?;
                *self = replacement;
            }
        }
        let start = self.cursor;
        // SAFETY: `start + data.len() <= self.cap` verified above and `self.ptr` is exclusively owned.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), data.len()) };
        dst.copy_from_slice(data);
        self.cursor = start + needed;
        Ok(dst)
    }

    pub(super) fn reset_after_sync(&mut self) {
        self.cursor = 0;
    }
}

impl Drop for PinnedStagingSlab {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            // SAFETY: `self.ptr` was registered with `cuMemHostRegister_v2` and allocated by `alloc_numa_anon_pages`.
            unsafe {
                let _ = (self.drv.cuMemHostUnregister)(self.ptr as *mut c_void);
                free_numa_anon_pages(self.ptr, self.cap);
            }
        }
    }
}

/// Compact zero-allocation key storage for up to 8 dynamic bucket/update vars.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SmallVarVals {
    Inline { len: u8, vals: [u64; 8] },
    Heap(Vec<u64>),
}

impl SmallVarVals {
    pub(super) fn as_slice(&self) -> &[u64] {
        match self {
            SmallVarVals::Inline { len, vals } => &vals[..(*len as usize)],
            SmallVarVals::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct GraphKey {
    pub(super) prog_id: usize,
    pub(super) buckets: SmallVarVals,
}

/// Kernel node handle tracked inside a captured CUDA Graph for `update_on` partial updates.
pub(super) struct UpdatableNode {
    pub(super) call_idx: usize,
    pub(super) launch_idx: usize,
    pub(super) graph_node: CUgraphNode,
    pub(super) module: String,
    pub(super) func: CUfunction,
    pub(super) block: [u32; 3],
    /// Indices into `Engine::update_var_names` corresponding to `call.update_on` (enables per-node filtering).
    pub(super) update_var_indices: Vec<usize>,
    /// Pre-allocated per-parameter byte slots sized once at capture time (zero per-update heap allocs).
    pub(super) param_storage: Vec<Vec<u8>>,
    /// Pre-allocated `kernelParams` pointer array pointing into `param_storage`.
    pub(super) param_ptrs: Vec<*mut c_void>,
    /// Pre-allocated scratch for `resolve_call_args`.
    pub(super) rvals_scratch: Vec<RVal>,
}

/// Captured single-graph CUDA Graph executable + owned `CUgraph` (kept alive for `update_node`).
pub(super) struct CapturedGraph {
    pub(super) drv: &'static CudaDriver,
    pub(super) graph: CUgraph,
    pub(super) exec: CUgraphExec,
    pub(super) updatable: Vec<UpdatableNode>,
    /// `(call_idx, launch_idx, was_active)` recorded at capture time for `when`-guarded launches
    /// inside `update_on` calls so runtime transitions fail closed instead of silently mis-executing.
    pub(super) when_guards: Vec<(usize, usize, bool)>,
    /// Maximum non-zero byte offset (`offset > 0`) captured per primary `CallArg::State { state, offset }`.
    /// Enables selective invalidation only when VMM shrinks a state to `active_bytes <= max_off`.
    pub(super) state_max_nonzero_offsets: BTreeMap<String, u64>,
    pub(super) last_update_vals: Option<SmallVarVals>,
}

/// Returns `true` when a captured graph recording `state_max_nonzero_offsets` becomes out of
/// bounds after `state_name`'s active VMM byte capacity changes to `actual_active_bytes`.
pub(super) fn state_nonzero_offsets_invalidated(
    state_max_nonzero_offsets: &BTreeMap<String, u64>,
    state_name: &str,
    actual_active_bytes: u64,
) -> bool {
    state_max_nonzero_offsets.get(state_name).is_some_and(|&max_off| max_off > 0 && actual_active_bytes <= max_off)
}

/// Selectively removes cached graphs invalidated by `state_name` having `actual_active_bytes`,
/// retaining all graphs with `offset == 0` or `actual_active_bytes > max_off`.
pub(super) fn retain_graphs_for_state_active_bytes<K: Ord, V>(
    graphs: &mut BTreeMap<K, V>,
    mut offsets_of: impl FnMut(&V) -> &BTreeMap<String, u64>,
    state_name: &str,
    actual_active_bytes: u64,
) -> usize {
    let before = graphs.len();
    graphs.retain(|_, v| !state_nonzero_offsets_invalidated(offsets_of(v), state_name, actual_active_bytes));
    before - graphs.len()
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        // SAFETY: `exec` and `graph` are owned CUDA graph handles destroyed before `ctx`.
        unsafe {
            if !self.exec.is_null() {
                let _ = (self.drv.cuGraphExecDestroy)(self.exec);
            }
            if !self.graph.is_null() {
                let _ = (self.drv.cuGraphDestroy)(self.graph);
            }
        }
    }
}

/// Per-secondary-GPU execution context, streams, cuBLASLt contexts, and arch-matched `.cubin` modules.
pub(super) struct DeviceExecState {
    pub(super) ctx: Arc<CudaContext>,
    pub(super) lanes: Vec<LaneCtx>,
    pub(super) modules: ModuleRegistry,
}

impl Drop for DeviceExecState {
    fn drop(&mut self) {
        let _guard = self.ctx.make_current_guard().ok();
        let _ = self.ctx.synchronize();
        self.lanes.clear();
        self.modules.cubins.clear();
    }
}

/// Scratch allocation owned by the engine for op-private `op.scratch` declarations.
pub(super) struct OwnedScratch {
    pub(super) drv: &'static CudaDriver,
    pub(super) dev_id: u32,
    pub(super) dev_ctx: Option<Arc<CudaContext>>,
    pub(super) dev_ptr: u64,
    pub(super) host_ptr: Option<*mut u8>,
    pub(super) mapped_len: usize,
    pub(super) bytes: u64,
}

impl Drop for OwnedScratch {
    fn drop(&mut self) {
        let _ctx_guard = self.dev_ctx.as_ref().and_then(|c| c.make_current_guard().ok());
        if let Some(hp) = self.host_ptr {
            // SAFETY: `hp` was registered with `cuMemHostRegister_v2` and allocated by `alloc_numa_anon_pages`.
            unsafe {
                let _ = (self.drv.cuMemHostUnregister)(hp as *mut c_void);
                free_numa_anon_pages(hp, self.mapped_len);
            }
        } else if self.dev_ptr != 0 {
            // SAFETY: `dev_ptr` was allocated by `cuMemAlloc_v2` and is freed before `ctx`.
            unsafe {
                let _ = (self.drv.cuMemFree_v2)(self.dev_ptr);
            }
        }
    }
}

/// Minimum VRAM safety reserve kept unallocated when sizing transient VMM slack against
/// an active `expert_cache` donor (`256 MiB`, matching `kaze-edge-mem::MIN_VRAM_SAFETY_BYTES`).
pub(super) const TRANSIENT_VRAM_SAFETY_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// RAII guard guaranteeing every transient VMM state borrowed via [`ElasticVmmLedger`] shrinks
/// back to its `min_bytes` (`0`) and any shrunk donor (`expert_cache`) re-grows to its exact
/// pre-borrow footprint on normal return, error, or panic unwind, marking `state_capacity` and
/// preserved-cache dirty flags so subsequent runs stay coherent even after an unwind.
pub(super) struct TransientVmmGuard {
    pub(super) memory: SharedExecMemory,
    pub(super) reclaim_actions: Vec<VmmResizeAction>,
    pub(super) state_atoms: BTreeMap<String, Arc<AtomicU64>>,
    pub(super) state_capacity_dirty_flag: Arc<AtomicBool>,
    pub(super) preserved_cache_dirty_flag: Arc<AtomicBool>,
    pub(super) donor_byte_pool_shrunk: bool,
    pub(super) reclaimed: bool,
}

impl TransientVmmGuard {
    pub(super) fn new(
        memory: SharedExecMemory,
        state_atoms: BTreeMap<String, Arc<AtomicU64>>,
        state_capacity_dirty_flag: Arc<AtomicBool>,
        preserved_cache_dirty_flag: Arc<AtomicBool>,
    ) -> Self {
        Self {
            memory,
            reclaim_actions: Vec::new(),
            state_atoms,
            state_capacity_dirty_flag,
            preserved_cache_dirty_flag,
            donor_byte_pool_shrunk: false,
            reclaimed: false,
        }
    }
}

impl Drop for TransientVmmGuard {
    fn drop(&mut self) {
        if self.reclaimed {
            return;
        }
        let mut touched_any = false;
        for act in self.reclaim_actions.drain(..) {
            match act {
                VmmResizeAction::ShrinkState { state_name, target_bytes, .. }
                | VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                    touched_any = true;
                    if let Ok(actual) = self.memory.set_state_active_bytes(&state_name, target_bytes) {
                        if let Some(a) = self.state_atoms.get(&state_name) {
                            a.store(actual, Ordering::Release);
                        }
                    }
                }
                VmmResizeAction::UpdateStateCapacityScalar { .. } => {
                    touched_any = true;
                }
            }
        }
        if touched_any {
            self.state_capacity_dirty_flag.store(true, Ordering::Release);
        }
        if self.donor_byte_pool_shrunk {
            self.preserved_cache_dirty_flag.store(true, Ordering::Release);
        }
    }
}

/// RAII guard guaranteeing every armed worker is quiesced and `direct_cpu_pool` is disarmed
/// even on early `?` error or panic unwind. Zero heap allocations for `<= 8` workers.
pub(super) struct ArmedWorkersGuard {
    pub(super) drv: &'static CudaDriver,
    pub(super) stream0: CUstream,
    pub(super) secondary_ctxs: Vec<Arc<CudaContext>>,
    pub(super) inline: [Option<Arc<WorkerReactor>>; 8],
    pub(super) inline_len: usize,
    pub(super) overflow: Vec<Arc<WorkerReactor>>,
    pub(super) direct_pool: Option<Arc<PoolShared>>,
    pub(super) stream_launched_unsynced: bool,
    pub(super) finished: bool,
}

impl ArmedWorkersGuard {
    pub(super) fn new(drv: &'static CudaDriver, stream0: CUstream) -> Self {
        Self {
            drv,
            stream0,
            secondary_ctxs: Vec::new(),
            inline: [None, None, None, None, None, None, None, None],
            inline_len: 0,
            overflow: Vec::new(),
            direct_pool: None,
            stream_launched_unsynced: false,
            finished: false,
        }
    }

    pub(super) fn push_secondary_ctx(&mut self, ctx: Arc<CudaContext>) {
        self.secondary_ctxs.push(ctx);
    }

    pub(super) fn push_worker(&mut self, w: Arc<WorkerReactor>) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = Some(w);
            self.inline_len += 1;
        } else {
            self.overflow.push(w);
        }
    }

    pub(super) fn set_direct_pool(&mut self, pool: Arc<PoolShared>) {
        self.direct_pool = Some(pool);
    }

    pub(super) fn set_stream_launched(&mut self) {
        self.stream_launched_unsynced = true;
    }

    pub(super) fn mark_stream_synced(&mut self) {
        self.stream_launched_unsynced = false;
    }

    pub(super) fn finish(mut self) -> Option<String> {
        self.finished = true;
        let mut first_err: Option<String> = None;
        for slot in &mut self.inline[..self.inline_len] {
            if let Some(w) = slot.take() {
                w.quiesce();
                if let Some(err) = w.take_error() {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        for w in self.overflow.drain(..) {
            w.quiesce();
            if let Some(err) = w.take_error() {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(pool) = self.direct_pool.take() {
            pool.quiesce_helpers();
        }
        first_err
    }
}

impl Drop for ArmedWorkersGuard {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if self.stream_launched_unsynced && !self.stream0.is_null() {
            // Drain GPU work across all touched devices before disarming workers so in-flight
            // `memop:wait` or VMM unmaps cannot deadlock or fault.
            for sec_ctx in &self.secondary_ctxs {
                let _ = sec_ctx.synchronize();
            }
            // SAFETY: `self.stream0` is a live CUDA stream on the bound context.
            unsafe {
                let _ = (self.drv.cuStreamSynchronize)(self.stream0);
            }
            self.stream_launched_unsynced = false;
        }
        for slot in &mut self.inline[..self.inline_len] {
            if let Some(w) = slot.take() {
                w.quiesce();
            }
        }
        for w in self.overflow.drain(..) {
            w.quiesce();
        }
        if let Some(pool) = self.direct_pool.take() {
            pool.quiesce_helpers();
        }
    }
}

/// RAII guard guaranteeing `cuStreamEndCapture` always terminates an active capture on early `?`
/// or panic unwind so `stream0` is never left poisoned.
pub(super) struct StreamCaptureGuard {
    pub(super) drv: &'static CudaDriver,
    pub(super) stream: CUstream,
    pub(super) active: bool,
}

impl StreamCaptureGuard {
    pub(super) fn begin(drv: &'static CudaDriver, stream: CUstream) -> Result<Self, ExecError> {
        // SAFETY: `stream` is a live non-capturing stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamBeginCapture_v2)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        drv.check(rc, "cuStreamBeginCapture_v2")?;
        Ok(Self { drv, stream, active: true })
    }

    pub(super) fn end_capture(mut self) -> Result<CUgraph, ExecError> {
        self.active = false;
        let mut graph: CUgraph = std::ptr::null_mut();
        // SAFETY: `self.stream` is actively capturing; `graph` receives the resulting `CUgraph`.
        let rc = unsafe { (self.drv.cuStreamEndCapture)(self.stream, &mut graph) };
        if let Err(e) = self.drv.check(rc, "cuStreamEndCapture") {
            if !graph.is_null() {
                // SAFETY: Cleans up any partial graph returned alongside an error code.
                unsafe {
                    let _ = (self.drv.cuGraphDestroy)(graph);
                }
            }
            return Err(e.into());
        }
        Ok(graph)
    }
}

impl Drop for StreamCaptureGuard {
    fn drop(&mut self) {
        if self.active {
            let mut graph: CUgraph = std::ptr::null_mut();
            // SAFETY: Ends the active capture on error/unwind so `self.stream` is never left poisoned.
            unsafe {
                let _ = (self.drv.cuStreamEndCapture)(self.stream, &mut graph);
                if !graph.is_null() {
                    let _ = (self.drv.cuGraphDestroy)(graph);
                }
            }
            self.active = false;
        }
    }
}

/// RAII guard owning `ProgramEvents` for an eager launch, ensuring all active streams across
/// primary and secondary devices are synchronized before `cuEventDestroy_v2` runs even on early
/// error or panic unwind.
pub(super) struct EagerEventsGuard {
    pub(super) drv: &'static CudaDriver,
    pub(super) stream0: CUstream,
    pub(super) side_streams: Vec<(Option<Arc<CudaContext>>, CUstream)>,
    pub(super) events: Option<ProgramEvents>,
    pub(super) synced: bool,
}

impl EagerEventsGuard {
    pub(super) fn new(
        drv: &'static CudaDriver,
        stream0: CUstream,
        side_streams: Vec<(Option<Arc<CudaContext>>, CUstream)>,
        events: ProgramEvents,
    ) -> Self {
        Self { drv, stream0, side_streams, events: Some(events), synced: false }
    }

    pub(super) fn mark_synced(&mut self) {
        self.synced = true;
    }
}

impl Drop for EagerEventsGuard {
    fn drop(&mut self) {
        if !self.synced {
            // SAFETY: Synchronize all streams that may still reference `ProgramEvents` before destroying them.
            unsafe {
                let _ = (self.drv.cuStreamSynchronize)(self.stream0);
                for (ctx_opt, s) in &self.side_streams {
                    let _g = ctx_opt.as_ref().and_then(|c| c.make_current_guard().ok());
                    let _ = (self.drv.cuStreamSynchronize)(*s);
                }
            }
        }
        self.events = None;
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct WorkerPreSnap {
    pub(super) cpu_busy_ns: u64,
    pub(super) cpu_dispatches: u64,
    pub(super) dma_busy_ns: u64,
    pub(super) dma_bytes: u64,
    pub(super) nvme_busy_ns: u64,
    pub(super) nvme_sectors: u64,
    pub(super) nvme_bytes: u64,
}

/// Optional runtime overrides for `Engine::init_with_options`.
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineOptions {
    /// Override target NUMA node for CPU/DMA/NVMe worker core pinning (e.g. `Some(2)` local vs `Some(0)` remote).
    pub numa_node_override: Option<i32>,
    /// Override `CalibRole::CpuWorkers` calib / worker thread count (clamped to `[calib.min, calib.max]`).
    pub cpu_threads_override: Option<usize>,
    /// Override `CalibRole::KvResidentPages` calib for streaming KV cache capacity.
    pub kv_resident_pages_override: Option<u64>,
    /// Override `CalibRole::KvBackingPages` calib for host RAM KV backing capacity.
    pub kv_backing_pages_override: Option<u64>,
    /// Opt out of fail-closed `Protocol::check_with_machine` validation when a manifest declares
    /// `step: Some(_)` programs (defaults to `false`).
    pub allow_non_protocol: bool,
    /// Per-worker NUMA-bound CPU thread scratch size in bytes (`None` defaults to `256 * 1024`).
    pub cpu_scratch_bytes: Option<usize>,
}

/// Precomputed metadata for a lazily pinnable `PinStrategy::PinAfterFill` `PagedTokens` host
/// `backing_arena` so hot-path overflow checks incur zero `RwLock`, zero `BTreeMap` lookup, and
/// zero per-step `prog.calls` scanning.
pub(super) struct LazyPagedBackingInfo {
    pub(super) state_name: String,
    pub(super) page_tokens: u64,
    pub(super) page_bytes: u64,
    pub(super) active_bytes_atom: Arc<AtomicU64>,
    pub(super) pinned: bool,
    /// Indexed by dense `prog_id` (`0..Engine::programs.len()`): true iff that program passes
    /// `state@backing` to a builtin/extern op (`dma_gather_2d`, `peer_copy`, `cublaslt_*`).
    pub(super) builtin_in_program: Vec<bool>,
}

/// Bounded LRU memoization cache for [`Engine::prewarm_program_cuda_state`] preventing
/// unbounded memory growth in long-running `serve` sessions.
pub(super) type PrewarmKey = (usize, Vec<(String, u64)>);

pub(super) const PREWARMED_CONFIGS_CAP: usize = 256;

#[derive(Default)]
pub(super) struct PrewarmedConfigLru {
    pub(super) set: BTreeSet<PrewarmKey>,
    pub(super) order: VecDeque<PrewarmKey>,
}

impl PrewarmedConfigLru {
    pub(super) fn contains(&self, key: &PrewarmKey) -> bool {
        self.set.contains(key)
    }

    pub(super) fn insert(&mut self, key: PrewarmKey) {
        if self.set.contains(&key) {
            return;
        }
        if self.order.len() >= PREWARMED_CONFIGS_CAP {
            if let Some(evicted) = self.order.pop_front() {
                self.set.remove(&evicted);
            }
        }
        self.order.push_back(key.clone());
        self.set.insert(key);
    }

    pub(super) fn clear(&mut self) {
        self.set.clear();
        self.order.clear();
    }

    pub(super) fn retain<F: FnMut(&PrewarmKey) -> bool>(&mut self, mut f: F) {
        self.order.retain(|k| f(k));
        self.set.clear();
        for k in &self.order {
            self.set.insert(k.clone());
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.set.len()
    }
}

/// Builds a prewarm memoization key retaining only GEMM/shape-relevant vars (excluding
/// `VarRole::MaxContext` so varying KV context lengths never churn prewarm scans or bloat the cache).
pub(super) fn build_prewarm_memo_key(prog_id: usize, manifest: &Manifest, vars: &BTreeMap<String, u64>) -> PrewarmKey {
    let relevant: Vec<(String, u64)> = vars
        .iter()
        .filter(|(k, _)| manifest.vars.get(*k).is_none_or(|v| v.role != Some(VarRole::MaxContext)))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    (prog_id, relevant)
}

pub(super) struct PrewarmScratchGuard {
    pub(super) drv: &'static CudaDriver,
    pub(super) dev_ctx: Option<Arc<CudaContext>>,
    pub(super) streams: BTreeSet<usize>,
    pub(super) per_stream: BTreeMap<usize, (u64, u64)>,
    pub(super) allocs: Vec<u64>,
}

impl PrewarmScratchGuard {
    pub(super) const MAX_PREWARM_SCRATCH_BYTES: u64 = 64 * 1024 * 1024;

    pub(super) fn new(drv: &'static CudaDriver, dev_ctx: Option<Arc<CudaContext>>) -> Self {
        Self { drv, dev_ctx, streams: BTreeSet::new(), per_stream: BTreeMap::new(), allocs: Vec::new() }
    }

    pub(super) fn ensure_bytes(&mut self, bytes: u64, stream: CUstream) -> Result<u64, ExecError> {
        let req = bytes.max(256);
        let stream_key = stream as usize;
        self.streams.insert(stream_key);
        if let Some(&(cur_ptr, cur_bytes)) = self.per_stream.get(&stream_key) {
            if cur_ptr != 0 && cur_bytes >= req {
                return Ok(cur_ptr);
            }
        }
        let req_usize = usize::try_from(req)
            .map_err(|_| ExecError::InvalidArg(format!("prewarm scratch size {req} exceeds usize")))?;
        let mut dptr: u64 = 0;
        // SAFETY: Active CUDA context and valid `&mut dptr` out-pointer.
        let rc = unsafe { (self.drv.cuMemAlloc_v2)(&mut dptr, req_usize) };
        self.drv.check(rc, &format!("cuMemAlloc_v2(prewarm scratch {req} B)"))?;
        self.allocs.push(dptr);
        // Zero freshly allocated per-stream scratch so `beta = 1.0` (`_acc`) prewarms never read
        // uninitialized VRAM and concurrent streams never race on a shared scratch buffer.
        // SAFETY: `dptr` owns `req_usize` device bytes and `stream` is valid on this context.
        let rc_zero = unsafe { (self.drv.cuMemsetD8Async)(dptr, 0, req_usize, stream) };
        self.drv.check(rc_zero, &format!("cuMemsetD8Async(prewarm scratch {req} B)"))?;
        self.per_stream.insert(stream_key, (dptr, req));
        Ok(dptr)
    }

    /// Always resolves a temporary per-stream scratch output buffer — NEVER writes into live
    /// `Workspace`, `Output`, `State`, or `Carry` buffers.
    pub(super) fn resolve_scratch_output(
        &mut self,
        m: u64,
        n: u64,
        ldc: u64,
        f32_out: bool,
        stream: CUstream,
    ) -> Result<Option<(u64, u64, u64)>, ExecError> {
        let elem_bytes = if f32_out { 4u64 } else { 2u64 };
        let full_need = m.checked_mul(ldc).and_then(|e| e.checked_mul(elem_bytes));
        if let Some(nb) = full_need.filter(|&nb| nb <= Self::MAX_PREWARM_SCRATCH_BYTES) {
            Ok(Some((self.ensure_bytes(nb, stream)?, m, ldc)))
        } else if let Some(small_nb) = n.checked_mul(elem_bytes).filter(|&nb| nb <= Self::MAX_PREWARM_SCRATCH_BYTES) {
            Ok(Some((self.ensure_bytes(small_nb, stream)?, 1, n)))
        } else {
            Ok(None)
        }
    }
}

impl Drop for PrewarmScratchGuard {
    fn drop(&mut self) {
        let _g = self.dev_ctx.as_ref().and_then(|c| c.make_current_guard().ok());
        // SAFETY: Synchronizes every deduplicated stream touched during prewarm before freeing temp scratches.
        unsafe {
            for &s in &self.streams {
                let _ = (self.drv.cuStreamSynchronize)(s as CUstream);
            }
            for &dptr in &self.allocs {
                if dptr != 0 {
                    let _ = (self.drv.cuMemFree_v2)(dptr);
                }
            }
        }
    }
}

pub(super) struct GraphUpdateTracker<'a> {
    pub(super) stream0: CUstream,
    pub(super) call_idx: usize,
    pub(super) seen_nodes: &'a mut BTreeSet<usize>,
    pub(super) updatable: &'a mut Vec<UpdatableNode>,
    pub(super) when_guards: &'a mut Vec<(usize, usize, bool)>,
}

pub(super) struct ProgramEvents {
    pub(super) drv: &'static CudaDriver,
    pub(super) fork_ev: CUevent,
    pub(super) call_events: BTreeMap<usize, (Option<Arc<CudaContext>>, CUevent)>,
    pub(super) join_events: BTreeMap<(u32, usize), (Option<Arc<CudaContext>>, CUevent)>,
    pub(super) used_side_streams: Vec<(u32, usize)>,
    pub(super) extra_events: Vec<(Option<Arc<CudaContext>>, CUevent)>,
}

impl ProgramEvents {
    pub(super) fn create_single_device(
        drv: &'static CudaDriver,
        prog: &ProgramSpec,
        primary_device: u32,
    ) -> Result<Self, ExecError> {
        let mut used_side = BTreeSet::new();
        let mut needs_event = BTreeSet::new();
        for call in &prog.calls {
            if call.lane > 0 {
                used_side.insert((primary_device, call.lane as usize));
            }
            for &dep in &call.after {
                if prog.calls[dep].lane != call.lane {
                    needs_event.insert(dep);
                }
            }
        }

        let make_ev = || -> Result<CUevent, ExecError> {
            let mut ev: CUevent = std::ptr::null_mut();
            // SAFETY: `cuEventCreate` initializes `ev` on the currently bound CUDA context.
            let rc = unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING) };
            drv.check(rc, "cuEventCreate")?;
            Ok(ev)
        };

        let mut events = Self {
            drv,
            fork_ev: std::ptr::null_mut(),
            call_events: BTreeMap::new(),
            join_events: BTreeMap::new(),
            used_side_streams: used_side.iter().copied().collect(),
            extra_events: Vec::new(),
        };
        if !used_side.is_empty() {
            events.fork_ev = make_ev()?;
        }
        for dep in needs_event {
            events.call_events.insert(dep, (None, make_ev()?));
        }
        for &(dev, lane) in &used_side {
            events.join_events.insert((dev, lane), (None, make_ev()?));
        }
        Ok(events)
    }

    pub(super) fn create_multi_device(
        drv: &'static CudaDriver,
        prog: &ProgramSpec,
        primary_device: u32,
        call_devs: &[(u32, u32)],
        secondary_devices: &BTreeMap<u32, DeviceExecState>,
    ) -> Result<Self, ExecError> {
        let mut used_side: BTreeSet<(u32, usize)> = BTreeSet::new();
        let mut needs_event: BTreeSet<usize> = BTreeSet::new();
        for (cidx, call) in prog.calls.iter().enumerate() {
            let lane = call.lane as usize;
            let (exec_dev, signal_dev) = call_devs[cidx];
            if (exec_dev, lane) != (primary_device, 0) {
                used_side.insert((exec_dev, lane));
            }
            if (signal_dev, lane) != (primary_device, 0) {
                used_side.insert((signal_dev, lane));
            }
            for &dep in &call.after {
                let dep_lane = prog.calls[dep].lane as usize;
                let (_, dep_signal_dev) = call_devs[dep];
                if dep_lane != lane || dep_signal_dev != exec_dev {
                    needs_event.insert(dep);
                }
            }
        }

        let make_ev_on_dev = |dev: u32| -> Result<(Option<Arc<CudaContext>>, CUevent), ExecError> {
            let sec_opt = if dev == primary_device {
                None
            } else {
                let sec = secondary_devices
                    .get(&dev)
                    .ok_or_else(|| ExecError::InvalidArg(format!("CUDA device {dev} is not provisioned in Engine")))?;
                Some(Arc::clone(&sec.ctx))
            };
            let _g = sec_opt.as_ref().map(|c| c.make_current_guard()).transpose()?;
            let mut ev: CUevent = std::ptr::null_mut();
            // SAFETY: Owning device context is current and `&mut ev` is valid storage.
            let rc = unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING) };
            drv.check(rc, "cuEventCreate")?;
            Ok((sec_opt, ev))
        };

        let mut events = Self {
            drv,
            fork_ev: std::ptr::null_mut(),
            call_events: BTreeMap::new(),
            join_events: BTreeMap::new(),
            used_side_streams: used_side.iter().copied().collect(),
            extra_events: Vec::new(),
        };
        if !used_side.is_empty() {
            events.fork_ev = make_ev_on_dev(primary_device)?.1;
        }
        for dep in needs_event {
            let (_, dep_signal_dev) = call_devs[dep];
            events.call_events.insert(dep, make_ev_on_dev(dep_signal_dev)?);
        }
        for &(dev, lane) in &used_side {
            events.join_events.insert((dev, lane), make_ev_on_dev(dev)?);
        }
        Ok(events)
    }
}

impl Drop for ProgramEvents {
    fn drop(&mut self) {
        // SAFETY: All non-null event handles were created by `ProgramEvents` and callers
        // synchronize all active streams before dropping `ProgramEvents`.
        unsafe {
            if !self.fork_ev.is_null() {
                let _ = (self.drv.cuEventDestroy_v2)(self.fork_ev);
            }
            for (ctx_opt, ev) in self.call_events.values() {
                let _g = ctx_opt.as_ref().and_then(|c| c.make_current_guard().ok());
                let _ = (self.drv.cuEventDestroy_v2)(*ev);
            }
            for (ctx_opt, ev) in self.join_events.values() {
                let _g = ctx_opt.as_ref().and_then(|c| c.make_current_guard().ok());
                let _ = (self.drv.cuEventDestroy_v2)(*ev);
            }
            for (ctx_opt, ev) in self.extra_events.drain(..) {
                let _g = ctx_opt.as_ref().and_then(|c| c.make_current_guard().ok());
                let _ = (self.drv.cuEventDestroy_v2)(ev);
            }
        }
    }
}
