//! Single-Graph CUDA Graph execution engine with multi-lane concurrency,
//! `memop:*` v2 nodes, `update_node` partial parameter updates, `extern:cublaslt_*`,
//! and the 5-step execution lifecycle (`Reset -> Arm -> Inputs/Update -> Launch -> Sync/Quiesce`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use kaze_edge_manifest::{
    align_up, arena_matches_constraint, normalize_vars, parse_memop, resolve_scratch_bytes, resolve_shape_bytes,
    validate_graph_bucket_vars, Arena, BufferKind, BuiltinLaunch, CalibRole, Call, CallArg, ConstValue, DType, Dir,
    EvalEnv, Fill, GraphMode, Launch, LaunchArg, MachineConfig, Manifest, MemOpInfo, ModuleLaunch, ModuleTarget,
    NumaPolicy, OpSpec, Pack, PackFieldSrc, PackPlan, ParamType, PinStrategy, ProgramSpec, Protocol, ScalarType,
    StateSpec, VarRole, Verified, WorkerArg, WorkerDevice, WorkerSpec,
};
use kaze_edge_mem::cuda_driver::{
    CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUstream, CudaContext, CudaContextGuard,
    CudaDriver, CUDA_KERNEL_NODE_PARAMS, CUDA_MEMCPY2D, CUDA_SUCCESS, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING,
    CU_GRAPH_NODE_TYPE_KERNEL, CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE, CU_MEMORYTYPE_DEVICE,
    CU_MEMORYTYPE_HOST, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_CAPTURE_STATUS_ACTIVE, CU_STREAM_NON_BLOCKING,
    CU_STREAM_WAIT_VALUE_EQ, CU_STREAM_WAIT_VALUE_GEQ, CU_STREAM_WRITE_VALUE_DEFAULT,
};
use kaze_edge_pool::{
    ElasticVmmLedger, TransientStateRequest, VmmLedgerConfig, VmmResizeAction, DEFAULT_VMM_GRANULARITY_BYTES,
};
use serde::Serialize;

use crate::cpu_worker::{
    select_aux_reactor_core, AlignedPackBuf, CpuPackTemplate, CpuThreadPool, CpuWorkerConfig, CpuWorkerReactor,
    PoolShared, WorkerReactor, THREAD_SCRATCH_BYTES,
};
use crate::cublaslt::{CublasAlgoKey, CublasLtStreamCtx};
use crate::dma_worker::{validate_dma_2d_bounds, DmaEndpoint, DmaWorkerConfig, DmaWorkerOp, DmaWorkerReactor};
use crate::memory::{alloc_numa_anon_pages, detect_gpu_numa_node, free_numa_anon_pages, ExecMemory, SharedExecMemory};
use crate::module::ModuleRegistry;
use crate::nvme_worker::{NvmeWorkerConfig, NvmeWorkerReactor};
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
enum RVal {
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
    fn as_u64(self) -> Result<u64, ExecError> {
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

    fn as_dev_ptr(self) -> Result<u64, ExecError> {
        match self {
            RVal::Ptr { dev_ptr, .. } if dev_ptr != 0 => Ok(dev_ptr),
            RVal::Ptr { .. } => Err(ExecError::InvalidArg(
                "GPU pointer argument references unpinned/unmapped host buffer (dev_ptr == 0)".into(),
            )),
            _ => Err(ExecError::InvalidArg(format!("expected pointer arg, got {self:?}"))),
        }
    }

    fn write_bytes(self, width: usize, use_host_ptr: bool, dst: &mut [u8]) -> Result<(), ExecError> {
        if !matches!(width, 1 | 4 | 8) {
            return Err(ExecError::InvalidArg(format!("unsupported arg width {width} (must be 1, 4, or 8)")));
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
            (_, 1) => dst[0] = self.as_u64()? as u8,
            _ => unreachable!("width checked to be in {{1, 4, 8}}"),
        }
        Ok(())
    }
}

/// Per-lane CUDA stream + cuBLASLt context.
struct LaneCtx {
    drv: &'static CudaDriver,
    stream: CUstream,
    cublas: Option<CublasLtStreamCtx>,
}

impl LaneCtx {
    fn new(drv: &'static CudaDriver) -> Result<Self, ExecError> {
        let mut stream: CUstream = std::ptr::null_mut();
        // SAFETY: `cuStreamCreate` initializes `stream` on the currently bound CUDA context.
        let rc = unsafe { (drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) };
        drv.check(rc, "cuStreamCreate")?;
        Ok(Self { drv, stream, cublas: None })
    }

    fn ensure_cublas(&mut self) -> Result<&CublasLtStreamCtx, ExecError> {
        if self.cublas.is_none() {
            self.cublas = Some(CublasLtStreamCtx::new(self.drv)?);
        }
        Ok(self.cublas.as_ref().expect("just initialized"))
    }
}

impl Drop for LaneCtx {
    fn drop(&mut self) {
        self.cublas = None;
        if !self.stream.is_null() {
            // SAFETY: `self.stream` was created by `cuStreamCreate` and is destroyed before `ctx`.
            unsafe {
                let _ = (self.drv.cuStreamDestroy_v2)(self.stream);
            }
        }
    }
}

/// Reusable CUDA timing events for per-step GPU compute latency measurement.
struct StepTimerEvents {
    drv: &'static CudaDriver,
    start: CUevent,
    end: CUevent,
}

impl StepTimerEvents {
    fn new(drv: &'static CudaDriver) -> Result<Self, ExecError> {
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
struct WaitTimerPool {
    drv: &'static CudaDriver,
    pairs: Vec<(CUevent, CUevent)>,
    recorded: usize,
}

impl WaitTimerPool {
    fn new(drv: &'static CudaDriver) -> Self {
        Self { drv, pairs: Vec::new(), recorded: 0 }
    }

    fn reset(&mut self) {
        self.recorded = 0;
    }

    fn next_pair(&mut self) -> Result<(CUevent, CUevent), ExecError> {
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

    fn commit(&mut self) {
        if self.recorded < self.pairs.len() {
            self.recorded += 1;
        }
    }

    /// Computes non-overlapping merged wait stall time (ms) across all recorded `memop:wait_*`
    /// pairs relative to `step_start`. Must only be called after `cuStreamSynchronize(stream0)`.
    fn harvest_wait_ms(&mut self, step_start: CUevent) -> f64 {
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
struct PinnedStagingSlab {
    drv: &'static CudaDriver,
    ptr: *mut u8,
    cap: usize,
    cursor: usize,
    gpu_numa: Option<u32>,
}

impl PinnedStagingSlab {
    const INITIAL_CAP: usize = 1024 * 1024;
    const MAX_AUTO_GROW_CAP: usize = 16 * 1024 * 1024;

    fn new(drv: &'static CudaDriver, initial_cap: usize, gpu_numa: Option<u32>) -> Result<Self, ExecError> {
        let cap = kaze_edge_mem::os::page_align_up(initial_cap.max(Self::INITIAL_CAP))
            .ok_or_else(|| ExecError::InvalidArg("fill staging slab size overflow".into()))?;
        Self::new_exact_aligned(drv, cap, gpu_numa)
    }

    fn new_exact_aligned(drv: &'static CudaDriver, cap: usize, gpu_numa: Option<u32>) -> Result<Self, ExecError> {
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

    fn stage_copy(&mut self, stream: CUstream, data: &[u8]) -> Result<&[u8], ExecError> {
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

    fn reset_after_sync(&mut self) {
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
enum SmallVarVals {
    Inline { len: u8, vals: [u64; 8] },
    Heap(Vec<u64>),
}

impl SmallVarVals {
    fn as_slice(&self) -> &[u64] {
        match self {
            SmallVarVals::Inline { len, vals } => &vals[..(*len as usize)],
            SmallVarVals::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GraphKey {
    prog_id: usize,
    buckets: SmallVarVals,
}

/// Kernel node handle tracked inside a captured CUDA Graph for `update_on` partial updates.
struct UpdatableNode {
    call_idx: usize,
    launch_idx: usize,
    graph_node: CUgraphNode,
    module: String,
    func: CUfunction,
    block: [u32; 3],
    /// Indices into `Engine::update_var_names` corresponding to `call.update_on` (enables per-node filtering).
    update_var_indices: Vec<usize>,
    /// Pre-allocated per-parameter byte slots sized once at capture time (zero per-update heap allocs).
    param_storage: Vec<Vec<u8>>,
    /// Pre-allocated `kernelParams` pointer array pointing into `param_storage`.
    param_ptrs: Vec<*mut c_void>,
    /// Pre-allocated scratch for `resolve_call_args`.
    rvals_scratch: Vec<RVal>,
}

/// Captured single-graph CUDA Graph executable + owned `CUgraph` (kept alive for `update_node`).
struct CapturedGraph {
    drv: &'static CudaDriver,
    graph: CUgraph,
    exec: CUgraphExec,
    updatable: Vec<UpdatableNode>,
    /// `(call_idx, launch_idx, was_active)` recorded at capture time for `when`-guarded launches
    /// inside `update_on` calls so runtime transitions fail closed instead of silently mis-executing.
    when_guards: Vec<(usize, usize, bool)>,
    last_update_vals: Option<SmallVarVals>,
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
struct DeviceExecState {
    ctx: Arc<CudaContext>,
    lanes: Vec<LaneCtx>,
    modules: ModuleRegistry,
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
struct OwnedScratch {
    drv: &'static CudaDriver,
    dev_ctx: Option<Arc<CudaContext>>,
    dev_ptr: u64,
    host_ptr: Option<*mut u8>,
    mapped_len: usize,
    bytes: u64,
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
const TRANSIENT_VRAM_SAFETY_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// Computes strictly read-only `BufferKind::Input` buffers (never written by any op, worker,
/// `Fill::StateCapacity`, or `Fill::OffloadPolicy`, and never cleared by `reset_before_exec`)
/// so `stage_fill_async` can safely skip redundant H2D copies when identical small payloads
/// repeat across decode steps.
fn compute_readonly_input_buffers(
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

/// RAII guard guaranteeing every transient VMM state borrowed via [`ElasticVmmLedger`] shrinks
/// back to its `min_bytes` (`0`) and any shrunk donor (`expert_cache`) re-grows to its exact
/// pre-borrow footprint on normal return, error, or panic unwind, marking `state_capacity` and
/// preserved-cache dirty flags so subsequent runs stay coherent even after an unwind.
struct TransientVmmGuard {
    memory: SharedExecMemory,
    reclaim_actions: Vec<VmmResizeAction>,
    state_atoms: BTreeMap<String, Arc<AtomicU64>>,
    state_capacity_dirty_flag: Arc<AtomicBool>,
    preserved_cache_dirty_flag: Arc<AtomicBool>,
    donor_byte_pool_shrunk: bool,
    reclaimed: bool,
}

impl TransientVmmGuard {
    fn new(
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
struct ArmedWorkersGuard {
    drv: &'static CudaDriver,
    stream0: CUstream,
    secondary_ctxs: Vec<Arc<CudaContext>>,
    inline: [Option<Arc<WorkerReactor>>; 8],
    inline_len: usize,
    overflow: Vec<Arc<WorkerReactor>>,
    direct_pool: Option<Arc<PoolShared>>,
    stream_launched_unsynced: bool,
    finished: bool,
}

impl ArmedWorkersGuard {
    fn new(drv: &'static CudaDriver, stream0: CUstream) -> Self {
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

    fn push_secondary_ctx(&mut self, ctx: Arc<CudaContext>) {
        self.secondary_ctxs.push(ctx);
    }

    fn push_worker(&mut self, w: Arc<WorkerReactor>) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = Some(w);
            self.inline_len += 1;
        } else {
            self.overflow.push(w);
        }
    }

    fn set_direct_pool(&mut self, pool: Arc<PoolShared>) {
        self.direct_pool = Some(pool);
    }

    fn set_stream_launched(&mut self) {
        self.stream_launched_unsynced = true;
    }

    fn mark_stream_synced(&mut self) {
        self.stream_launched_unsynced = false;
    }

    fn finish(mut self) -> Option<String> {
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
struct StreamCaptureGuard {
    drv: &'static CudaDriver,
    stream: CUstream,
    active: bool,
}

impl StreamCaptureGuard {
    fn begin(drv: &'static CudaDriver, stream: CUstream) -> Result<Self, ExecError> {
        // SAFETY: `stream` is a live non-capturing stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamBeginCapture_v2)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        drv.check(rc, "cuStreamBeginCapture_v2")?;
        Ok(Self { drv, stream, active: true })
    }

    fn end_capture(mut self) -> Result<CUgraph, ExecError> {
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
struct EagerEventsGuard {
    drv: &'static CudaDriver,
    stream0: CUstream,
    side_streams: Vec<(Option<Arc<CudaContext>>, CUstream)>,
    events: Option<ProgramEvents>,
    synced: bool,
}

impl EagerEventsGuard {
    fn new(
        drv: &'static CudaDriver,
        stream0: CUstream,
        side_streams: Vec<(Option<Arc<CudaContext>>, CUstream)>,
        events: ProgramEvents,
    ) -> Self {
        Self { drv, stream0, side_streams, events: Some(events), synced: false }
    }

    fn mark_synced(&mut self) {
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
struct WorkerPreSnap {
    cpu_busy_ns: u64,
    cpu_dispatches: u64,
    dma_busy_ns: u64,
    dma_bytes: u64,
    nvme_busy_ns: u64,
    nvme_sectors: u64,
    nvme_bytes: u64,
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
struct LazyPagedBackingInfo {
    state_name: String,
    page_tokens: u64,
    page_bytes: u64,
    active_bytes_atom: Arc<AtomicU64>,
    pinned: bool,
    /// Indexed by dense `prog_id` (`0..Engine::programs.len()`): true iff that program passes
    /// `state@backing` to a builtin/extern op (`dma_gather_2d`, `peer_copy`, `cublaslt_*`).
    builtin_in_program: Vec<bool>,
}

/// Bounded LRU memoization cache for [`Engine::prewarm_program_cuda_state`] preventing
/// unbounded memory growth in long-running `serve` sessions.
type PrewarmKey = (usize, Vec<(String, u64)>);

const PREWARMED_CONFIGS_CAP: usize = 256;

#[derive(Default)]
struct PrewarmedConfigLru {
    set: BTreeSet<PrewarmKey>,
    order: VecDeque<PrewarmKey>,
}

impl PrewarmedConfigLru {
    fn contains(&self, key: &PrewarmKey) -> bool {
        self.set.contains(key)
    }

    fn insert(&mut self, key: PrewarmKey) {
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

    fn clear(&mut self) {
        self.set.clear();
        self.order.clear();
    }

    fn retain<F: FnMut(&PrewarmKey) -> bool>(&mut self, mut f: F) {
        self.order.retain(|k| f(k));
        self.set.clear();
        for k in &self.order {
            self.set.insert(k.clone());
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.set.len()
    }
}

/// Builds a prewarm memoization key retaining only GEMM/shape-relevant vars (excluding
/// `VarRole::MaxContext` so varying KV context lengths never churn prewarm scans or bloat the cache).
fn build_prewarm_memo_key(prog_id: usize, manifest: &Manifest, vars: &BTreeMap<String, u64>) -> PrewarmKey {
    let relevant: Vec<(String, u64)> = vars
        .iter()
        .filter(|(k, _)| manifest.vars.get(*k).is_none_or(|v| v.role != Some(VarRole::MaxContext)))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    (prog_id, relevant)
}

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
    aux_reactor_cores: BTreeSet<u32>,
    direct_cpu_pool: Option<CpuThreadPool>,
    graphs: BTreeMap<GraphKey, CapturedGraph>,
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
    ctx: CudaContext,
    step_counter: u64,
    stats: ExecStats,
}

// SAFETY: CUDA primary contexts, streams, graphs, and loaded modules are safe to transfer across
// threads when synchronized via exclusive `&mut self` access (e.g. `Mutex<Engine>`), and every
// execution entry point binds `self.ctx.bind()?` onto the calling thread.
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        self.cancel_flag.store(1, Ordering::Release);
        for sec in self.secondary_devices.values() {
            let _ = sec.ctx.synchronize();
        }
        let _ = self.ctx.synchronize();
        let _ = self.ctx.set_current();
    }
}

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
        let ctx = CudaContext::retain(gpu_index)?;
        let drv = ctx.driver();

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
                .map(|m| m.gpu.numa_node)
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
        let mut modules = ModuleRegistry::load_and_verify_for_arch(drv, &verified, kernels_dir, Some(&primary_arch))?;

        // Determine maximum lane index across all programs.
        let max_lane =
            manifest.programs.values().flat_map(|p| p.calls.iter().map(|c| c.lane as usize)).max().unwrap_or(0);
        let mut lanes = Vec::with_capacity(max_lane + 1);
        for _ in 0..=max_lane {
            lanes.push(LaneCtx::new(drv)?);
        }
        let step_timer = StepTimerEvents::new(drv)?;
        let wait_timer_pool = WaitTimerPool::new(drv);

        let shared_mem = SharedExecMemory::new(memory);

        // Provision per-device execution state ONLY when secondary GPUs are declared in arenas
        // (zero extra contexts, streams, or modules on single-GPU manifests).
        let requested_devices: BTreeSet<u32> = manifest.arenas.values().filter_map(Arena::device).collect();
        let is_multi_gpu_manifest = requested_devices.iter().any(|&d| d > 0);
        let primary_device = if is_multi_gpu_manifest { gpu_index } else { 0 };
        let mut secondary_devices: BTreeMap<u32, DeviceExecState> = BTreeMap::new();
        if is_multi_gpu_manifest {
            let mem_contexts = shared_mem.device_contexts();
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
                let dev_modules = ModuleRegistry::load_cubins_for_arch(drv, &verified, kernels_dir, Some(&dev_arch))?;
                let mut dev_lanes = Vec::with_capacity(max_lane + 1);
                for _ in 0..=max_lane {
                    dev_lanes.push(LaneCtx::new(drv)?);
                }
                secondary_devices
                    .insert(dev_id, DeviceExecState { ctx: dev_ctx, lanes: dev_lanes, modules: dev_modules });
            }
            ctx.set_current()?;
        }

        // Allocate op-private scratch buffers routed by their declared arena tier and device.
        let op_scratches =
            allocate_op_scratches(drv, manifest, &resolved_calib, gpu_numa_node, primary_device, &secondary_devices)?;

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
        let (workers, aux_reactor_cores) = if spawn_workers_now {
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

        let readonly_input_buffers =
            compute_readonly_input_buffers(verified.manifest(), &state_capacity_targets, &offload_policy_targets);

        Ok(Self {
            verified,
            protocol,
            machine,
            resolved_calib,
            gpu_index,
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
            aux_reactor_cores,
            direct_cpu_pool: None,
            graphs: BTreeMap::new(),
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
        self.refresh_state_active_bytes_from_memory();
        self.graphs.clear();
        self.prewarmed_configs.clear();
        self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
        self.cached_rss_hwm_bytes = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let (workers, aux_reactor_cores) = spawn_workers(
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
        self.aux_reactor_cores = aux_reactor_cores;
        // Lesson #5: drop any pre-derive `direct_cpu_pool` created before auxiliary DMA/NVMe
        // reactors were spawned so subsequent direct `cpu_cabi` ops recreate it excluding
        // `self.aux_reactor_cores`.
        self.direct_cpu_pool = None;
        Ok(())
    }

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

    /// Signals cooperative cancellation to in-flight CPU worker and direct `cpu_cabi` ops.
    pub fn request_cancel(&self) {
        self.cancel_flag.store(1, Ordering::Release);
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
    pub fn set_state_active_bytes(&mut self, state_name: &str, bytes: u64) -> Result<u64, ExecError> {
        let prev_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        let actual = self.memory.set_state_active_bytes(state_name, bytes)?;
        let new_backing_dp = self.memory.state(state_name).map_or(0, |s| s.backing_dev_ptr);
        if prev_backing_dp == 0 && new_backing_dp != 0 {
            self.mark_lazy_backing_pinned(state_name);
            self.sync_all_lanes_and_invalidate_graphs()?;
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
            self.refresh_state_active_bytes_from_memory();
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
            self.refresh_state_active_bytes_from_memory();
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

    fn refresh_state_active_bytes_from_memory(&mut self) {
        for (sname, atom) in &self.state_active_bytes {
            if let Some(st) = self.memory.state(sname) {
                atom.store(st.active_bytes, Ordering::Release);
                if self.last_synced_state_bytes.get(sname).copied() != Some(st.active_bytes) {
                    self.state_capacity_dirty = true;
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
                self.graphs.clear();
                self.prewarmed_configs.clear();
            }
        }
        self.cached_vram_vmm_bytes = self.memory.vram_vmm_active_bytes();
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
            self.refresh_state_active_bytes_from_memory();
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
                self.refresh_state_active_bytes_from_memory();
                self.state_capacity_dirty = true;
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
            self.refresh_state_active_bytes_from_memory();
            self.state_capacity_dirty = true;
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
                if let Some(ref sec_ctx) = sc.dev_ctx {
                    let _g = sec_ctx.make_current_guard()?;
                    // SAFETY: `sc.dev_ptr` was allocated with size `len` on `sec_ctx`.
                    let rc = unsafe { (drv.cuMemsetD8_v2)(sc.dev_ptr, 0, len) };
                    drv.check(rc, &format!("cuMemsetD8_v2(scratch {op_name}.{sc_name})"))?;
                    // SAFETY: Synchronize legacy stream 0 on `sec_ctx`.
                    let rc_s = unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) };
                    drv.check(rc_s, "cuStreamSynchronize(secondary scratch reset)")?;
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

        self.auto_pin_required_state_backings(prog_id, vars)?;

        if self.state_capacity_dirty_flag.swap(false, Ordering::AcqRel) {
            self.state_capacity_dirty = true;
            self.refresh_state_active_bytes_from_memory();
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
                if touched_lanes.insert((target_dev, lane)) {
                    prewarm_scratch.streams.push(stream);
                }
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
                if touched_lanes.insert((target_dev, lane)) {
                    prewarm_scratch.streams.push(stream);
                }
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

        Ok(CapturedGraph { drv, graph, exec, updatable, when_guards, last_update_vals: Some(update_vals.clone()) })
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

    /// Enqueues an eager program onto lane streams (across primary and secondary GPUs when present)
    /// without performing the final `stream0` sync; returns an RAII [`EagerEventsGuard`] so callers
    /// record `step_timer.end` BEFORE a single `cuStreamSynchronize(stream0)`.
    fn issue_program_eager(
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
    fn issue_call(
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
                            let stream = self.lanes[lane].stream;
                            self.issue_direct_cpu_call(&op, call, ml, vars, stream, armed_guard.as_deref_mut())?;
                        }
                        other => {
                            return Err(ExecError::Module(format!("unsupported module target `{other}` on CUDA host")));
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

    fn resolve_builtin_args(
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

        // 1. Record `src_ready_ev` on `(src_dev, lane)` so `dst_stream` waits for prior writes on `src_dev`.
        let src_ready_ev = {
            let _g = bind_device_ctx(&self.ctx, src_ctx_opt.as_ref())?;
            let mut ev: CUevent = std::ptr::null_mut();
            // SAFETY: Owning context of `src_dev` is current and `&mut ev` is valid storage.
            drv.check(unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate(peer src)")?;
            // SAFETY: `ev` and `src_stream` both belong to `src_dev`'s current context.
            if let Err(e) = drv.check(unsafe { (drv.cuEventRecord)(ev, src_stream) }, "cuEventRecord(peer src)") {
                // SAFETY: Destroy `ev` on record error while `src_dev` context is current.
                unsafe {
                    let _ = (drv.cuEventDestroy_v2)(ev);
                }
                return Err(e.into());
            }
            ev
        };
        let mut owned_events = extra_events;
        if let Some(ref mut list) = owned_events {
            list.push((src_ctx_opt.clone(), src_ready_ev));
        }

        // 2. Make `(dst_dev, lane)` wait on `src_ready_ev`, enqueue `peer_copy_async`, and record `dst_done_ev`.
        let dst_done_ev = {
            let _g = bind_device_ctx(&self.ctx, dst_ctx_opt.as_ref())?;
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
            // SAFETY: `ev` and `dst_stream` both belong to `dst_dev`'s current context.
            if let Err(e) = drv.check(unsafe { (drv.cuEventRecord)(ev, dst_stream) }, "cuEventRecord(peer dst)") {
                // SAFETY: Destroy `ev` on record error while `dst_dev` context is current.
                unsafe {
                    let _ = (drv.cuEventDestroy_v2)(ev);
                }
                return Err(e.into());
            }
            ev
        };
        if let Some(ref mut list) = owned_events {
            list.push((dst_ctx_opt.clone(), dst_done_ev));
        }

        // 3. Make `(src_dev, lane)` wait on `dst_done_ev` so subsequent writes to `src` never race the copy.
        {
            let _g = bind_device_ctx(&self.ctx, src_ctx_opt.as_ref())?;
            // SAFETY: `src_stream` belongs to `src_dev` (current context) and `dst_done_ev` is a live event.
            let rc_wait = unsafe { (drv.cuStreamWaitEvent)(src_stream, dst_done_ev, 0) };
            drv.check(rc_wait, "cuStreamWaitEvent(peer src<-dst)")?;
        }

        // If caller did not supply an event lifetime sink, synchronize and destroy temporary events now.
        if owned_events.is_none() {
            {
                let _g = bind_device_ctx(&self.ctx, dst_ctx_opt.as_ref())?;
                // SAFETY: `dst_stream` and `dst_done_ev` belong to `dst_dev`.
                let _ = unsafe { (drv.cuStreamSynchronize)(dst_stream) };
                // SAFETY: `dst_done_ev` is no longer referenced after stream sync.
                unsafe {
                    let _ = (drv.cuEventDestroy_v2)(dst_done_ev);
                }
            }
            {
                let _g = bind_device_ctx(&self.ctx, src_ctx_opt.as_ref())?;
                // SAFETY: `src_stream` and `src_ready_ev` belong to `src_dev`.
                let _ = unsafe { (drv.cuStreamSynchronize)(src_stream) };
                // SAFETY: `src_ready_ev` is no longer referenced after stream sync.
                unsafe {
                    let _ = (drv.cuEventDestroy_v2)(src_ready_ev);
                }
            }
        }
        Ok(())
    }

    fn device_lane_stream(&self, dev_id: u32, lane: usize) -> Result<(Option<Arc<CudaContext>>, CUstream), ExecError> {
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

    fn call_target_device(&self, call: &Call) -> u32 {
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

    fn program_uses_secondary_device(&self, prog: &ProgramSpec) -> bool {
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

    fn issue_direct_cpu_call(
        &mut self,
        op: &OpSpec,
        call: &Call,
        ml: &ModuleLaunch,
        vars: &BTreeMap<String, u64>,
        stream: CUstream,
        armed_guard: Option<&mut ArmedWorkersGuard>,
    ) -> Result<(), ExecError> {
        // Synchronize GPU stream before reading host_mapped/host_pinned inputs on CPU.
        // SAFETY: `stream` is a valid stream on the bound CUDA context.
        let rc = unsafe { (self.ctx.driver().cuStreamSynchronize)(stream) };
        self.ctx.driver().check(rc, "cuStreamSynchronize(before direct cpu_cabi)")?;
        let env = EvalEnv { constants: &self.verified.manifest().constants, vars, calib: &self.resolved_calib };
        let call_rvals = self.resolve_call_args(&call.args, &op.params, &env)?;
        let pack_buf = match ml.args.as_deref() {
            None => pack_rvals_c_struct(&call_rvals, &op.params, true)?,
            Some([LaunchArg::Pack { pack }]) => {
                AlignedPackBuf::from_bytes(&self.materialize_pack(&call.op, op, pack, &call_rvals, &env, true)?)
            }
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
                &self.aux_reactor_cores,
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

    fn materialize_pack(
        &self,
        op_name: &str,
        op: &OpSpec,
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
            pack,
            call_rvals,
            env,
            use_host_ptr,
        )
    }
}

// ---------------------------------------------------------------------------
// Helpers: argument resolution, worker compilation, scratches, events
// ---------------------------------------------------------------------------

/// Evaluates grid, shared memory, and materialized `.cubin` kernel parameter buffers into reusable
/// caller-owned scratch vectors.
///
/// Enforces exact arity AND per-slot byte width against `expected_params = ml.params.unwrap_or(&op.params)`
/// on BOTH `ml.args: Some` and `ml.args: None` branches before returning, preventing any `unsafe`
/// OOB read in `cuLaunchKernel` or `cuGraphExecKernelNodeSetParams_v2`.
#[allow(clippy::too_many_arguments)]
fn prepare_cubin_launch_params_into(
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

fn resolve_scalar_or_ptr_launch_arg_with(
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
fn materialize_launch_arg_into(
    manifest: &Manifest,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    larg: &LaunchArg,
    expected_pt: &ParamType,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
    use_host_ptr: bool,
    dst: &mut Vec<u8>,
) -> Result<(), ExecError> {
    if let LaunchArg::Pack { pack } = larg {
        return materialize_pack_into(manifest, op_scratches, op_name, op, pack, call_rvals, env, use_host_ptr, dst);
    }
    let rval = resolve_scalar_or_ptr_launch_arg_with(op_scratches, op_name, larg, call_rvals, env)?;
    let width = expected_pt.size_bytes() as usize;
    if dst.len() != width {
        dst.resize(width, 0);
    }
    rval.write_bytes(width, use_host_ptr, dst)
}

/// Validates a `memop:*` entry name and value range fail-closed.
///
/// Rejects values exceeding `i32::MAX` / `i64::MAX` on `GEQ` waits (CUDA's modular signed
/// comparison wraps negative values!) and values exceeding `u32::MAX` on 32-bit `EQ` / `write`.
fn validate_memop_value(entry: &str, val: u64) -> Result<MemOpInfo, ExecError> {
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

fn program_has_memop_wait(manifest: &Manifest, prog: &ProgramSpec) -> bool {
    prog.calls.iter().any(|call| {
        manifest.ops.get(&call.op).is_some_and(|op| {
            op.implementation
                .launches
                .iter()
                .any(|l| matches!(l, Launch::Builtin(bl) if parse_memop(&bl.entry).is_some_and(|info| info.is_wait)))
        })
    })
}

fn var_is_non_bucket(manifest: &Manifest, name: &str) -> bool {
    manifest.vars.get(name).is_some_and(|v| v.graph_mode != GraphMode::Bucket)
}

fn call_arg_uses_non_bucket_var(manifest: &Manifest, arg: &CallArg) -> bool {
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

fn launch_arg_uses_non_bucket_var(manifest: &Manifest, call: &Call, larg: &LaunchArg) -> bool {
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
fn builtin_launch_uses_update_or_dynamic_var(manifest: &Manifest, call: &Call, bl: &BuiltinLaunch) -> bool {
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

struct PrewarmScratchGuard {
    drv: &'static CudaDriver,
    dev_ctx: Option<Arc<CudaContext>>,
    streams: Vec<CUstream>,
    allocs: Vec<u64>,
    cur_ptr: u64,
    cur_bytes: u64,
}

impl PrewarmScratchGuard {
    const MAX_PREWARM_SCRATCH_BYTES: u64 = 64 * 1024 * 1024;

    fn new(drv: &'static CudaDriver, dev_ctx: Option<Arc<CudaContext>>) -> Self {
        Self { drv, dev_ctx, streams: Vec::new(), allocs: Vec::new(), cur_ptr: 0, cur_bytes: 0 }
    }

    fn ensure_bytes(&mut self, bytes: u64, stream: CUstream) -> Result<u64, ExecError> {
        let req = bytes.max(256);
        if self.cur_ptr != 0 && self.cur_bytes >= req {
            return Ok(self.cur_ptr);
        }
        let req_usize = usize::try_from(req)
            .map_err(|_| ExecError::InvalidArg(format!("prewarm scratch size {req} exceeds usize")))?;
        let mut dptr: u64 = 0;
        // SAFETY: Active CUDA context and valid `&mut dptr` out-pointer.
        let rc = unsafe { (self.drv.cuMemAlloc_v2)(&mut dptr, req_usize) };
        self.drv.check(rc, &format!("cuMemAlloc_v2(prewarm scratch {req} B)"))?;
        self.allocs.push(dptr);
        if !self.streams.contains(&stream) {
            self.streams.push(stream);
        }
        // Zero freshly allocated scratch so `beta = 1.0` (`_acc`) prewarms never read uninitialized VRAM.
        // SAFETY: `dptr` owns `req_usize` device bytes and `stream` is valid on this context.
        let rc_zero = unsafe { (self.drv.cuMemsetD8Async)(dptr, 0, req_usize, stream) };
        self.drv.check(rc_zero, &format!("cuMemsetD8Async(prewarm scratch {req} B)"))?;
        self.cur_ptr = dptr;
        self.cur_bytes = req;
        Ok(dptr)
    }

    /// Always resolves a temporary scratch output buffer — NEVER writes into live `Workspace`,
    /// `Output`, `State`, or `Carry` buffers.
    fn resolve_scratch_output(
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
        // SAFETY: Synchronizes every stream touched during prewarm before freeing temp scratches.
        unsafe {
            for &s in &self.streams {
                let _ = (self.drv.cuStreamSynchronize)(s);
            }
            for &dptr in &self.allocs {
                if dptr != 0 {
                    let _ = (self.drv.cuMemFree_v2)(dptr);
                }
            }
        }
    }
}

/// Validated cross-device peer copy arguments resolved for `extern:peer_copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PeerCopyPlan {
    src_dev: u32,
    src_ptr: CUdeviceptr,
    dst_dev: u32,
    dst_ptr: CUdeviceptr,
    bytes: usize,
}

fn validate_peer_copy_args(args: &[RVal], src_dev: u32, dst_dev: u32) -> Result<PeerCopyPlan, ExecError> {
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

fn bind_device_ctx(primary: &CudaContext, sec: Option<&Arc<CudaContext>>) -> Result<CudaContextGuard, ExecError> {
    match sec {
        Some(c) => Ok(c.make_current_guard()?),
        None => Ok(primary.make_current_guard()?),
    }
}

struct CublasBf16Args {
    a: u64,
    w: u64,
    c: u64,
    m: u64,
    n: u64,
    k: u64,
    ldc: u64,
    a_stride: u64,
}

fn parse_cublaslt_bf16_args(entry: &str, args: &[RVal]) -> Result<CublasBf16Args, ExecError> {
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

struct CublasFp8Args {
    a: u64,
    w: u64,
    c: u64,
    sa: u64,
    sw: u64,
    m: u64,
    n: u64,
    k: u64,
    ldc: u64,
}

fn parse_cublaslt_fp8_args(entry: &str, args: &[RVal]) -> Result<CublasFp8Args, ExecError> {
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

fn check_when_guards_unchanged(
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

#[allow(clippy::too_many_arguments)]
fn materialize_pack_into(
    manifest: &Manifest,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    pack: &Pack,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
    use_host_ptr: bool,
    img: &mut Vec<u8>,
) -> Result<(), ExecError> {
    let plan = PackPlan::from_pack_with_manifest(pack, &op.params, manifest)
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
            PackFieldSrc::TensorMap(_) => {
                return Err(ExecError::InvalidArg(
                    "TMA tensormap argument packing is not supported by this runtime".to_string(),
                ));
            }
        };
        let dst = checked_pack_slice(img, at, w)?;
        rval.write_bytes(w, use_host_ptr, dst)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn materialize_pack_with(
    manifest: &Manifest,
    op_scratches: &BTreeMap<(String, String), OwnedScratch>,
    op_name: &str,
    op: &OpSpec,
    pack: &Pack,
    call_rvals: &[RVal],
    env: &EvalEnv<'_>,
    use_host_ptr: bool,
) -> Result<Vec<u8>, ExecError> {
    let mut img = Vec::new();
    materialize_pack_into(manifest, op_scratches, op_name, op, pack, call_rvals, env, use_host_ptr, &mut img)?;
    Ok(img)
}

struct GraphUpdateTracker<'a> {
    stream0: CUstream,
    call_idx: usize,
    seen_nodes: &'a mut BTreeSet<usize>,
    updatable: &'a mut Vec<UpdatableNode>,
    when_guards: &'a mut Vec<(usize, usize, bool)>,
}

struct ProgramEvents {
    drv: &'static CudaDriver,
    fork_ev: CUevent,
    call_events: BTreeMap<usize, (Option<Arc<CudaContext>>, CUevent)>,
    join_events: BTreeMap<(u32, usize), (Option<Arc<CudaContext>>, CUevent)>,
    used_side_streams: Vec<(u32, usize)>,
    extra_events: Vec<(Option<Arc<CudaContext>>, CUevent)>,
}

impl ProgramEvents {
    fn create_single_device(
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

    fn create_multi_device(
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

fn calib_name_for_role<'a>(manifest: &'a Manifest, protocol: Option<&'a Protocol>, role: CalibRole) -> Option<&'a str> {
    if let Some(proto) = protocol {
        return proto.calib_name(role);
    }
    manifest.calib.iter().find(|(_, spec)| spec.role == Some(role)).map(|(name, _)| name.as_str())
}

fn resolve_const_rval(cv: ConstValue) -> Result<RVal, ExecError> {
    match cv {
        ConstValue::Uint(v) => Ok(RVal::U64(v)),
        ConstValue::Int(v) => Ok(RVal::I64(v)),
        ConstValue::Float(v) => Ok(RVal::F32(v as f32)),
    }
}

fn is_lazy_pinnable_paged_backing(manifest: &Manifest, state_name: &str) -> bool {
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

fn program_uses_state_backing_in_builtin(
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

fn resolve_one_call_arg(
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
            let use_backing = match (ptype, manifest.states.get(state)) {
                (Some(ParamType::State { arena: Some(req), .. }), Some(sspec)) => {
                    sspec.backing_arena().is_some_and(|ba| {
                        !arena_matches_constraint(manifest, sspec.arena(), req)
                            && arena_matches_constraint(manifest, ba, req)
                    })
                }
                _ => false,
            };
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
                if *offset > st.reserved_bytes {
                    return Err(ExecError::InvalidArg(format!(
                        "state `{state}` offset {offset} exceeds reserved_bytes {}",
                        st.reserved_bytes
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

fn coerce_u64_to_param(v: u64, ptype: Option<&ParamType>) -> RVal {
    match ptype {
        Some(ParamType::Scalar(ScalarType::I32)) => RVal::I32(v as i32),
        Some(ParamType::Scalar(ScalarType::U32)) => RVal::U32(v as u32),
        Some(ParamType::Scalar(ScalarType::I64)) => RVal::I64(v as i64),
        Some(ParamType::Scalar(ScalarType::U8)) => RVal::U8(v as u8),
        Some(ParamType::Scalar(ScalarType::I8)) => RVal::I8(v as i8),
        _ => RVal::U64(v),
    }
}

fn pack_rvals_c_struct(rvals: &[RVal], params: &[ParamType], use_host_ptr: bool) -> Result<AlignedPackBuf, ExecError> {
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

fn checked_pack_slice(buf: &mut [u8], at: usize, w: usize) -> Result<&mut [u8], ExecError> {
    let end = at
        .checked_add(w)
        .ok_or_else(|| ExecError::InvalidArg(format!("worker pack field offset {at} + width {w} overflows usize")))?;
    if end > buf.len() {
        return Err(ExecError::InvalidArg(format!("worker pack field [{at}, {end}) exceeds pack size {}", buf.len())));
    }
    Ok(&mut buf[at..end])
}

fn compile_worker_pack_template(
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
            let plan = PackPlan::from_pack_with_manifest(pack, &op.params, manifest)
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

fn resolve_dma_endpoint(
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

fn eval_worker_scalar(warg: &WorkerArg, env: &EvalEnv<'_>) -> Option<u64> {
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

fn infer_buffer_row_bytes(manifest: &Manifest, buf_name: &str, env: &EvalEnv<'_>) -> usize {
    let Some(spec) = manifest.buffers.get(buf_name) else {
        return 0;
    };
    if spec.shape.len() < 2 {
        return 0;
    }
    resolve_shape_bytes(spec.dtype, &spec.shape[1..], env).ok().and_then(|b| usize::try_from(b).ok()).unwrap_or(0)
}

/// Assigns each CPU worker `(name, num_workers, numa_policy, scratch_bytes)` to a shared
/// [`CpuThreadPool`] group index. Workers that are mutually exclusive across all programs
/// (`!active_workers` overlap) and share identical `(num_workers, numa_policy, scratch_bytes)`
/// reuse a single `Arc<CpuThreadPool>` without duplicating threads or physical cores.
fn plan_cpu_worker_pool_groups(manifest: &Manifest, cpu_workers: &[(String, usize, NumaPolicy, usize)]) -> Vec<usize> {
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
fn spawn_workers(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    gpu_numa_node: i32,
    cpu_threads_override: Option<usize>,
    cpu_scratch_bytes: usize,
    cancel_flag: &Arc<AtomicU32>,
    record_step_timing_flag: &Arc<AtomicBool>,
    state_active_bytes: &BTreeMap<String, Arc<AtomicU64>>,
    ctx: &CudaContext,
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
                        sec.ctx.raw_ctx() as usize
                    }
                    _ => ctx.raw_ctx() as usize,
                };

                let dma_pin_core = select_aux_reactor_core(gpu_numa_node, &claimed_cpu_cores, aux_slot);
                if let Some(c) = dma_pin_core {
                    aux_reactor_cores.insert(c);
                }
                let reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
                    name: wname.clone(),
                    drv: ctx.driver(),
                    cuda_ctx: dma_cuda_ctx,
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
                })?;
                aux_slot += 1;
                out.insert(wname.clone(), Arc::new(WorkerReactor::Nvme(reactor)));
            }
        }
    }
    Ok((out, aux_reactor_cores))
}

fn allocate_op_scratches(
    drv: &'static CudaDriver,
    manifest: &Manifest,
    resolved_calib: &BTreeMap<String, ConstValue>,
    gpu_numa_node: i32,
    primary_device: u32,
    secondary_devices: &BTreeMap<u32, DeviceExecState>,
) -> Result<BTreeMap<(String, String), OwnedScratch>, ExecError> {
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
                    let _sec_guard = sec_ctx_opt.as_ref().map(|c| c.make_current_guard()).transpose()?;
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
                        OwnedScratch { drv, dev_ctx: sec_ctx_opt, dev_ptr, host_ptr: None, mapped_len: 0, bytes },
                    );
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
                        OwnedScratch { drv, dev_ctx: None, dev_ptr, host_ptr: Some(host_ptr), mapped_len, bytes },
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

fn get_capturing_graph(drv: &CudaDriver, stream: CUstream) -> Result<CUgraph, ExecError> {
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
fn filter_init_program_for_preserved_cache_only(pspec: &ProgramSpec) -> ProgramSpec {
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
fn filter_init_program_for_reset(pspec: &ProgramSpec, preserve_expert_cache: bool) -> ProgramSpec {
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

fn default_init_vars(manifest: &Manifest, protocol: Option<&Protocol>) -> BTreeMap<String, u64> {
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

fn list_graph_nodes(drv: &CudaDriver, graph: CUgraph) -> Result<Vec<CUgraphNode>, ExecError> {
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

#[cfg(test)]
mod reset_tests {
    use super::*;
    use kaze_edge_manifest::{verify, ArenaTier};

    #[test]
    fn reset_filter_uses_typed_preserve_on_reset_without_name_sniffing() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "reset-filter-unit",
          "arenas": {
            "vram": { "tier": "vram_static" }
          },
          "buffers": {
            "cache_meta_a": { "arena": "vram", "dtype": "i32", "shape": [16], "kind": "carry", "preserve_on_reset": true },
            "cache_meta_b": { "arena": "vram", "dtype": "i32", "shape": [32], "kind": "carry", "preserve_on_reset": true },
            "seq_state_a":  { "arena": "vram", "dtype": "i32", "shape": [16], "kind": "carry" },
            "seq_state_b":  { "arena": "vram", "dtype": "i32", "shape": [8],  "kind": "carry" },
            "lru.unmarked": { "arena": "vram", "dtype": "bf16", "shape": [16], "kind": "carry" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "init_cache": {
              "params": ["out buffer<i32>@vram", "out buffer<i32>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "init_cache", "grid": [1,1,1], "block": [32,1,1] }] }
            },
            "init_seq": {
              "params": ["out buffer<i32>@vram", "out buffer<i32>@vram", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "init_seq", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "init": {
              "init": true,
              "calls": [
                {
                  "op": "init_cache",
                  "label": "init.cache",
                  "preserve_on_reset": true,
                  "args": [{ "buf": "cache_meta_a" }, { "buf": "cache_meta_b" }]
                },
                {
                  "op": "init_seq",
                  "label": "init.seq",
                  "args": [{ "buf": "seq_state_a" }, { "buf": "seq_state_b" }, { "buf": "lru.unmarked" }]
                }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let verified = verify(&m, None).expect("verify manifest");
        let proto = Protocol::check(&verified).expect("protocol check");

        // Only carry buffers explicitly marked `preserve_on_reset: true` are preserved;
        // buffers named `lru.*` without `preserve_on_reset: true` are NOT preserved.
        assert!(proto.preserved_carry_buffers.contains("cache_meta_a"));
        assert!(proto.preserved_carry_buffers.contains("cache_meta_b"));
        assert!(!proto.preserved_carry_buffers.contains("seq_state_a"));
        assert!(!proto.preserved_carry_buffers.contains("seq_state_b"));
        assert!(!proto.preserved_carry_buffers.contains("lru.unmarked"));

        let init_prog = &m.programs["init"];
        let keep_preserved = filter_init_program_for_reset(init_prog, true);
        assert_eq!(keep_preserved.calls.len(), 1);
        assert_eq!(keep_preserved.calls[0].op, "init_seq");

        let reset_all = filter_init_program_for_reset(init_prog, false);
        assert_eq!(reset_all.calls.len(), 2);
        assert_eq!(reset_all.calls[0].op, "init_cache");
        assert_eq!(reset_all.calls[1].op, "init_seq");
    }

    #[test]
    fn checked_pack_slice_rejects_overflow_and_oob() {
        let mut buf = [0u8; 16];
        assert!(checked_pack_slice(&mut buf, 8, 8).is_ok());
        assert!(checked_pack_slice(&mut buf, 12, 8).is_err());
        assert!(checked_pack_slice(&mut buf, usize::MAX - 2, 4).is_err());
    }

    #[test]
    fn default_init_vars_uses_roles_not_magic_names() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "var-role-unit",
          "vars": {
            "n_tok":   { "max": 8, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 8] },
            "tokens":  { "max": 8, "graph_mode": "dynamic" },
            "seqs":    { "max": 4, "graph_mode": "dynamic" },
            "ctx_len": { "max": 8192, "role": "max_context", "graph_mode": "update_node", "buckets": [1024, 8192] }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": ["n_tok", "tokens", "seqs"], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "op0": {
              "params": ["out buffer<u32>@vram", "u32"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "init": {
              "init": true,
              "calls": [{ "op": "op0", "args": [{ "buf": "b" }, { "var": "ctx_len" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let v = verify(&m, None).expect("verify manifest");
        let proto = Protocol::check(&v).expect("protocol check");
        let init_vars = default_init_vars(&m, Some(&proto));
        assert_eq!(init_vars.get("n_tok"), Some(&1));
        assert_eq!(init_vars.get("ctx_len"), Some(&1024));
        // Unroled vars named "tokens" and "seqs" must NOT be sniffed to 1.
        assert_eq!(init_vars.get("tokens"), Some(&0));
        assert_eq!(init_vars.get("seqs"), Some(&0));
    }

    #[derive(Default)]
    struct MockMem {
        buffers: BTreeMap<String, crate::memory::BufferAddr>,
        states: BTreeMap<String, crate::memory::StateRegion>,
    }

    impl ExecMemory for MockMem {
        fn buffer(&self, name: &str) -> Option<crate::memory::BufferAddr> {
            self.buffers.get(name).copied()
        }
        fn state(&self, name: &str) -> Option<crate::memory::StateRegion> {
            self.states.get(name).copied()
        }
        fn set_state_active_bytes(&mut self, _name: &str, active_bytes: u64) -> Result<u64, ExecError> {
            Ok(active_bytes)
        }
        fn reset_mailboxes(&self) {}
        fn copy_h2d(&mut self, _buf_name: &str, _data: &[u8]) -> Result<(), ExecError> {
            Ok(())
        }
        fn copy_d2h(&self, _buf_name: &str, _out: &mut [u8]) -> Result<(), ExecError> {
            Ok(())
        }
        fn buffer_names(&self) -> Vec<String> {
            self.buffers.keys().cloned().collect()
        }
        unsafe fn nvme_gather_fixed(
            &self,
            _buf_name: &str,
            _byte_offsets: &[u64],
            _row_bytes: usize,
            _dst_host_ptr: *mut u8,
            _cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<crate::memory::NvmeGatherStats, ExecError> {
            Err(ExecError::Unsupported("mock".into()))
        }
    }

    #[test]
    fn rval_write_bytes_enforces_widths_64bit_and_pointer_rules() {
        let mut buf = [0u8; 8];

        // 1B / 4B / 8B scalar writes including > u32::MAX values without truncation.
        RVal::U8(0xAB).write_bytes(1, false, &mut buf[..1]).unwrap();
        assert_eq!(buf[0], 0xAB);

        RVal::I32(-42).write_bytes(4, false, &mut buf[..4]).unwrap();
        assert_eq!(i32::from_ne_bytes(buf[..4].try_into().unwrap()), -42);

        let big_u64 = 0x1234_5678_9ABC_DEF0u64;
        RVal::U64(big_u64).write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), big_u64);

        let neg_i64 = -0x0001_0000_0000_0005i64;
        RVal::I64(neg_i64).write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(i64::from_ne_bytes(buf), neg_i64);

        RVal::F32(3.5).write_bytes(4, false, &mut buf[..4]).unwrap();
        assert_eq!(f32::from_ne_bytes(buf[..4].try_into().unwrap()), 3.5);
        assert!(RVal::F32(3.5).write_bytes(8, false, &mut buf).is_err());
        assert!(RVal::F32(3.5).write_bytes(1, false, &mut buf[..1]).is_err());

        // Unsupported widths (0, 2, 3, 16) and undersized dst fail closed.
        for bad_w in [0usize, 2, 3, 16] {
            assert!(RVal::U64(1).write_bytes(bad_w, false, &mut [0u8; 16]).is_err());
        }
        assert!(RVal::U64(1).write_bytes(8, false, &mut [0u8; 4]).is_err());

        // Pointer rules: width strictly 8, respects use_host_ptr, rejects missing host_ptr.
        let mut dummy = 0u64;
        let hp = (&mut dummy as *mut u64).cast::<u8>();
        let ptr_both =
            RVal::Ptr { dev_ptr: 0xDEAD_BEEF_1234_5678, host_ptr: Some(hp), bytes: 64, allow_null_dev_ptr: false };
        ptr_both.write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), 0xDEAD_BEEF_1234_5678);
        ptr_both.write_bytes(8, true, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), hp as u64);
        assert!(ptr_both.write_bytes(4, false, &mut buf[..4]).is_err());
        assert!(ptr_both.write_bytes(4, true, &mut buf[..4]).is_err());
        assert!(ptr_both.write_bytes(1, false, &mut buf[..1]).is_err());

        let ptr_dev_only = RVal::Ptr { dev_ptr: 0x1000, host_ptr: None, bytes: 64, allow_null_dev_ptr: false };
        assert!(ptr_dev_only.write_bytes(8, true, &mut buf).is_err());
    }

    #[test]
    fn materialize_pack_preserves_64bit_fields_and_rejects_narrow_pointers() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "pack64-unit",
          "constants": {
            "BIG_CONST": 5000000000
          },
          "calib": {
            "BIG_CALIB": { "dtype": "u64", "default": 6000000000, "min": 1, "max": 9000000000 }
          },
          "vars": {
            "big_var": { "max": 8000000000, "graph_mode": "dynamic" }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u8", "shape": [64], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "pack_op": {
              "params": ["out buffer<u8>@vram"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k",
                  "params": ["bytes<48>"],
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1],
                  "args": [{
                    "pack": {
                      "size": 48,
                      "fields": [
                        { "at": 0,  "param": 0 },
                        { "at": 8,  "calib": "BIG_CALIB" },
                        { "at": 16, "constant": "BIG_CONST" },
                        { "at": 24, "var": "big_var" },
                        { "at": 32, "expr": { "add": ["BIG_CONST", "big_var"] } },
                        { "at": 40, "f32": 2.25 },
                        { "at": 44, "u8": 7 }
                      ]
                    }
                  }]
                }]
              }
            }
          },
          "programs": {
            "p": {
              "calls": [{ "op": "pack_op", "args": [{ "buf": "b" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse pack64 manifest");
        let _verified = verify(&m, None).expect("verify pack64 manifest");
        let op = &m.ops["pack_op"];
        let Launch::Module(ml) = &op.implementation.launches[0] else {
            panic!("expected module launch");
        };
        let Some([LaunchArg::Pack { pack }]) = ml.args.as_deref() else {
            panic!("expected pack launch arg");
        };

        let mut vars = BTreeMap::new();
        vars.insert("big_var".to_string(), 7_000_000_000u64);
        let mut calib = BTreeMap::new();
        calib.insert("BIG_CALIB".to_string(), ConstValue::Uint(6_500_000_000u64));
        let env = EvalEnv { constants: &m.constants, vars: &vars, calib: &calib };
        let rvals =
            [RVal::Ptr { dev_ptr: 0x0000_7FFF_1122_3344, host_ptr: None, bytes: 64, allow_null_dev_ptr: false }];

        let img = materialize_pack_with(&m, &BTreeMap::new(), "pack_op", op, pack, &rvals, &env, false)
            .expect("materialize 64-bit pack");
        assert_eq!(img.len(), 48);
        assert_eq!(u64::from_ne_bytes(img[0..8].try_into().unwrap()), 0x0000_7FFF_1122_3344);
        assert_eq!(u64::from_ne_bytes(img[8..16].try_into().unwrap()), 6_500_000_000u64);
        assert_eq!(u64::from_ne_bytes(img[16..24].try_into().unwrap()), 5_000_000_000u64);
        assert_eq!(u64::from_ne_bytes(img[24..32].try_into().unwrap()), 7_000_000_000u64);
        assert_eq!(u64::from_ne_bytes(img[32..40].try_into().unwrap()), 12_000_000_000u64);
        assert_eq!(f32::from_ne_bytes(img[40..44].try_into().unwrap()), 2.25);
        assert_eq!(img[44], 7);

        // Explicitly narrowing a pointer field to width 4 must fail closed.
        let mut bad_pack = pack.clone();
        bad_pack.fields[0].width = Some(4);
        assert!(materialize_pack_with(&m, &BTreeMap::new(), "pack_op", op, &bad_pack, &rvals, &env, false).is_err());
    }

    #[test]
    fn compile_worker_pack_template_preserves_64bit_and_rejects_non_pack_args() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "worker-pack64-unit",
          "constants": { "BIG_C": 5000000000 },
          "calib": {
            "BIG_K": { "dtype": "u64", "default": 6000000000, "min": 1, "max": 9000000000 }
          },
          "arenas": {
            "mailbox": { "tier": "host_mapped", "coherent": true }
          },
          "buffers": {
            "mb.data":  { "arena": "mailbox", "dtype": "u64", "shape": [4], "kind": "workspace", "align": 64 },
            "mb.ready": { "arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 },
            "mb.done":  { "arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }
          },
          "modules": {
            "c": { "target": "cpu_cabi", "source": "c.so", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "wop": {
              "params": ["inout buffer<u64>@mailbox", "u64"],
              "impl": {
                "launches": [{
                  "module": "c",
                  "entry": "wop_fn",
                  "params": ["bytes<32>"],
                  "args": [{
                    "pack": {
                      "size": 32,
                      "fields": [
                        { "at": 0,  "param": 0 },
                        { "at": 8,  "param": 1 },
                        { "at": 16, "calib": "BIG_K" },
                        { "at": 24, "constant": "BIG_C" }
                      ]
                    }
                  }]
                }]
              }
            }
          },
          "workers": {
            "w": {
              "device": "cpu",
              "watch":  { "buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": true },
              "reads":  ["mb.data"],
              "writes": ["mb.data"],
              "op":     "wop",
              "args":   [{ "buf": "mb.data" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "store_release_u64", "value": 1 }
            }
          },
          "programs": {
            "p": { "active_workers": ["w"], "calls": [] }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse worker-pack64 manifest");
        let mut storage = [0u64; 4];
        let mut mem = MockMem::default();
        mem.buffers.insert(
            "mb.data".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0x1000,
                host_ptr: Some(storage.as_mut_ptr().cast::<u8>()),
                bytes: 32,
                tier: ArenaTier::HostMapped,
                align: 64,
                reset_before_exec: None,
            },
        );
        let mut calib = BTreeMap::new();
        calib.insert("BIG_K".to_string(), ConstValue::Uint(6_123_456_789u64));
        let op = &m.ops["wop"];
        let Launch::Module(ml) = &op.implementation.launches[0] else {
            panic!("expected module launch");
        };
        let tmpl = compile_worker_pack_template(&m, &calib, &mem, &m.workers["w"], op, ml)
            .expect("compile 64-bit worker pack");
        let mut out = AlignedPackBuf::with_byte_capacity(32);
        tmpl.materialize(0xABCD_EF01_2345_6789, &mut out);
        let b = out.as_bytes();
        assert_eq!(u64::from_ne_bytes(b[0..8].try_into().unwrap()), storage.as_mut_ptr() as u64);
        assert_eq!(u64::from_ne_bytes(b[8..16].try_into().unwrap()), 0xABCD_EF01_2345_6789);
        assert_eq!(u64::from_ne_bytes(b[16..24].try_into().unwrap()), 6_123_456_789u64);
        assert_eq!(u64::from_ne_bytes(b[24..32].try_into().unwrap()), 5_000_000_000u64);

        // Non-pack explicit launch args on cpu_cabi must fail closed.
        let mut bad_ml = ml.clone();
        bad_ml.args = Some(vec![LaunchArg::Param { param: 0 }]);
        assert!(compile_worker_pack_template(&m, &calib, &mem, &m.workers["w"], op, &bad_ml).is_err());
    }

    #[test]
    fn normalize_vars_snaps_update_node_buckets_and_preserves_other_vars() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "norm-vars-unit",
          "vars": {
            "tokens":    { "max": 64,   "graph_mode": "bucket",      "buckets": [1, 16, 64] },
            "max_ctx":   { "max": 8192, "graph_mode": "update_node", "buckets": [1024, 4096, 8192] },
            "raw_dyn":   { "max": 256,  "graph_mode": "update_node" }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } },
          "ops": { "op": { "params": ["out buffer<u32>@vram"], "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } } },
          "programs": { "p": { "calls": [{ "op": "op", "args": [{ "buf": "b" }] }] } }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse norm-vars manifest");
        let mut vars = BTreeMap::new();
        vars.insert("tokens".to_string(), 5);
        vars.insert("max_ctx".to_string(), 1500);
        vars.insert("raw_dyn".to_string(), 77);
        let norm = normalize_vars(&m, &vars, false);
        assert_eq!(norm.get("tokens"), Some(&5), "Bucket var must not be altered when for_graph=false");
        assert_eq!(norm.get("max_ctx"), Some(&4096), "UpdateNode var with buckets must snap to ceiling");
        assert_eq!(norm.get("raw_dyn"), Some(&77), "Unbucketed UpdateNode var must keep exact value");

        let norm_graph = normalize_vars(&m, &vars, true);
        assert_eq!(norm_graph.get("tokens"), Some(&16), "Bucket var must snap when for_graph=true");

        // Missing bucketed UpdateNode var defaults to snap_bucket(1).
        let empty_norm = normalize_vars(&m, &BTreeMap::new(), false);
        assert_eq!(empty_norm.get("max_ctx"), Some(&1024));
    }

    #[test]
    fn when_guard_transition_fails_closed() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "when-guard-unit",
          "vars": {
            "tokens": { "max": 8, "graph_mode": "bucket", "buckets": [1, 8] }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } },
          "ops": {
            "guarded": {
              "params": ["out buffer<u32>@vram"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k",
                  "grid": [1,1,1],
                  "block": [32,1,1],
                  "when": { "var": "tokens", "min": 1, "max": 1 }
                }]
              }
            }
          },
          "programs": {
            "p": { "calls": [{ "op": "guarded", "args": [{ "buf": "b" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse when-guard manifest");
        let prog = &m.programs["p"];
        let guards = vec![(0usize, 0usize, true)];

        let mut same = BTreeMap::new();
        same.insert("tokens".to_string(), 1);
        assert!(check_when_guards_unchanged(&m, prog, &guards, &same).is_ok());

        let mut flipped = BTreeMap::new();
        flipped.insert("tokens".to_string(), 8);
        let err = check_when_guards_unchanged(&m, prog, &guards, &flipped)
            .expect_err("when guard transition must fail closed");
        assert!(matches!(err, ExecError::GraphCapture(_)), "expected GraphCapture, got {err:?}");
    }

    #[test]
    fn resolve_one_call_arg_state_never_leaks_backing_host_ptr_and_matches_by_tier() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "state-resolve-unit",
          "arenas": {
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64 },
            "ram_pool": { "tier": "host_pinned" }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "page_tokens": 16,
              "bytes_per_token": 64,
              "initial_pages": 4,
              "backing_arena": "ram_pool",
              "backing_pages": 2
            }
          },
          "buffers": {},
          "modules": {},
          "ops": {},
          "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse state manifest");
        let mut backing_slab = vec![0u8; 2048];
        let backing_ptr = backing_slab.as_mut_ptr();
        let mut mem = MockMem::default();
        // Deliberately set active_bytes (4096) > backing_bytes (2048) to mirror the elastic VMM growth case.
        mem.states.insert(
            "kv_cache".to_string(),
            crate::memory::StateRegion {
                base_dev_ptr: 0x1000_0000,
                reserved_bytes: 8192,
                active_bytes: 4096,
                backing_host_ptr: Some(backing_ptr),
                backing_dev_ptr: 0x3000_0000,
                backing_bytes: 2048,
            },
        );
        let empty_vars = BTreeMap::new();
        let empty_calib = BTreeMap::new();
        let env = EvalEnv { constants: &m.constants, vars: &empty_vars, calib: &empty_calib };
        let arg = CallArg::State { state: "kv_cache".to_string(), offset: 256 };

        // 1. Primary arena by name (`state@elastic`), by tier (`state@vram_vmm`), or unconstrained (`state`):
        //    MUST ALWAYS return `host_ptr == None` and VRAM `active_bytes`.
        for ptype in [
            Some(ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some("elastic".to_string()) }),
            Some(ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some("vram_vmm".to_string()) }),
            Some(ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: None }),
            None,
        ] {
            let rv = resolve_one_call_arg(&m, &mem, &arg, ptype.as_ref(), &env).expect("resolve primary state");
            match rv {
                RVal::Ptr { dev_ptr, host_ptr, bytes, .. } => {
                    assert_eq!(dev_ptr, 0x1000_0000 + 256);
                    assert!(host_ptr.is_none(), "primary VRAM state must NEVER leak backing_host_ptr for {ptype:?}");
                    assert_eq!(bytes, 4096 - 256);
                }
                other => panic!("expected Ptr, got {other:?}"),
            }
        }

        // 2. Backing arena matched by exact name (`state@ram_pool`) AND by tier (`state@host_pinned`).
        for req in ["ram_pool", "host_pinned"] {
            let ptype = ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some(req.to_string()) };
            let rv = resolve_one_call_arg(&m, &mem, &arg, Some(&ptype), &env).expect("resolve backing state");
            match rv {
                RVal::Ptr { dev_ptr, host_ptr, bytes, .. } => {
                    assert_eq!(dev_ptr, 0x3000_0000 + 256);
                    assert_eq!(host_ptr, Some(backing_ptr.wrapping_add(256)));
                    assert_eq!(bytes, 2048 - 256);
                }
                other => panic!("expected Ptr, got {other:?}"),
            }
        }

        // 3. Selecting backing arena when `backing_host_ptr` is None must fail closed.
        mem.states.get_mut("kv_cache").unwrap().backing_host_ptr = None;
        let ptype = ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some("host_pinned".to_string()) };
        assert!(resolve_one_call_arg(&m, &mem, &arg, Some(&ptype), &env).is_err());
    }

    #[test]
    fn resolve_dma_endpoint_rejects_null_dev_and_host_ptrs() {
        let mut mem = MockMem::default();
        mem.buffers.insert(
            "ssd_buf".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0,
                host_ptr: None,
                bytes: 4096,
                tier: ArenaTier::NvmeDirect,
                align: 4096,
                reset_before_exec: None,
            },
        );
        mem.states.insert(
            "null_state".to_string(),
            crate::memory::StateRegion {
                base_dev_ptr: 0,
                reserved_bytes: 4096,
                active_bytes: 4096,
                backing_host_ptr: None,
                backing_dev_ptr: 0,
                backing_bytes: 0,
            },
        );
        let mut unpinned_host = [0u8; 64];
        mem.buffers.insert(
            "unpinned_host".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0,
                host_ptr: Some(unpinned_host.as_mut_ptr()),
                bytes: 64,
                tier: kaze_edge_manifest::ArenaTier::HostPinned,
                align: 64,
                reset_before_exec: None,
            },
        );
        let empty_states = BTreeMap::new();
        let buf_arg = WorkerArg::Call(CallArg::Buf { buf: "ssd_buf".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 0, &buf_arg, &mem, true, &empty_states).is_err());
        let st_arg = WorkerArg::Call(CallArg::State { state: "null_state".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 1, &st_arg, &mem, true, &empty_states).is_err());
        // Unpinned host buffer (`dev_ptr == 0`) fails closed when `require_pinned_host == true`,
        // while NVMe staging (`require_pinned_host == false`) allows host-only buffers.
        let host_arg = WorkerArg::Call(CallArg::Buf { buf: "unpinned_host".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 0, &host_arg, &mem, true, &empty_states).is_err());
        assert!(resolve_dma_endpoint("nvme0", 2, &host_arg, &mem, false, &empty_states).is_ok());
    }

    #[test]
    fn engine_init_fails_closed_on_invalid_step_protocol_by_default() {
        // Two decode programs (`tokens_per_seq: 1`) pass `verify()` but fail `Protocol::check_with_machine`.
        let json = r#"{
          "schema_version": "edge-1",
          "model": "bad-proto-unit",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "op": {
              "params": ["out buffer<u32>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "decode_a": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{ "op": "op", "args": [{ "buf": "b" }] }]
            },
            "decode_b": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{ "op": "op", "args": [{ "buf": "b" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse bad-proto manifest");
        let verified = verify(&m, None).expect("verify bad-proto manifest");
        let err = Engine::init_with_options(
            verified,
            None,
            0,
            std::path::Path::new("."),
            Box::new(MockMem::default()),
            EngineOptions::default(),
        )
        .err()
        .expect("Engine::init_with_options must fail closed on invalid step protocol");
        assert!(err.to_string().contains("serving Protocol check failed"), "unexpected error: {err}");
    }

    #[test]
    fn prepare_cubin_launch_params_enforces_symmetric_arity_and_width() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "cubin-params-unit",
          "vars": {
            "big_v": { "max": 8000000000, "graph_mode": "dynamic" }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u8", "shape": [64], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "op_args_some_params_none": {
              "params": ["out buffer<u8>@vram", "u64"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k1",
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1],
                  "args": [{ "param": 0 }, { "u64": 5000000000 }]
                }]
              }
            },
            "op_args_none_params_some": {
              "params": ["out buffer<u8>@vram", "u64"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k2",
                  "params": ["out buffer<u8>@vram", "u64"],
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1]
                }]
              }
            }
          },
          "programs": {
            "p": {
              "calls": [
                { "op": "op_args_some_params_none", "args": [{ "buf": "b" }, { "var": "big_v" }] },
                { "op": "op_args_none_params_some", "args": [{ "buf": "b" }, { "var": "big_v" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let mut mem = MockMem::default();
        mem.buffers.insert(
            "b".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0x1000_2000,
                host_ptr: None,
                bytes: 64,
                tier: ArenaTier::VramStatic,
                align: 64,
                reset_before_exec: None,
            },
        );
        let mut vars = BTreeMap::new();
        vars.insert("big_v".to_string(), 7_000_000_000u64);
        let empty_calib = BTreeMap::new();
        let env = EvalEnv { constants: &m.constants, vars: &vars, calib: &empty_calib };
        let empty_scratches = BTreeMap::new();

        // 1. Valid `ml.args: Some, ml.params: None` enforces `op.params` (8B ptr + 8B u64).
        let op1 = &m.ops["op_args_some_params_none"];
        let Launch::Module(ml1) = &op1.implementation.launches[0] else { panic!() };
        let mut rvals = Vec::new();
        let mut storage = Vec::new();
        prepare_cubin_launch_params_into(
            &m,
            &mem,
            &empty_scratches,
            "op_args_some_params_none",
            op1,
            &m.programs["p"].calls[0],
            ml1,
            &env,
            &mut rvals,
            &mut storage,
        )
        .expect("valid ml.args: Some, ml.params: None");
        assert_eq!(storage.len(), 2);
        assert_eq!(storage[0].len(), 8);
        assert_eq!(storage[1].len(), 8);
        assert_eq!(u64::from_ne_bytes(storage[1].as_slice().try_into().unwrap()), 5_000_000_000u64);

        // 1b. Arity mismatch on `ml.args: Some, ml.params: None` MUST fail closed.
        let mut bad_ml1 = ml1.clone();
        bad_ml1.args = Some(vec![LaunchArg::Param { param: 0 }]);
        assert!(
            prepare_cubin_launch_params_into(
                &m,
                &mem,
                &empty_scratches,
                "op_args_some_params_none",
                op1,
                &m.programs["p"].calls[0],
                &bad_ml1,
                &env,
                &mut rvals,
                &mut storage,
            )
            .is_err(),
            "arity mismatch on ml.args: Some must fail closed"
        );

        // 2. Valid `ml.args: None, ml.params: Some` uses `ml.params` widths (8B ptr + 8B u64).
        let op2 = &m.ops["op_args_none_params_some"];
        let Launch::Module(ml2) = &op2.implementation.launches[0] else { panic!() };
        prepare_cubin_launch_params_into(
            &m,
            &mem,
            &empty_scratches,
            "op_args_none_params_some",
            op2,
            &m.programs["p"].calls[1],
            ml2,
            &env,
            &mut rvals,
            &mut storage,
        )
        .expect("valid ml.args: None, ml.params: Some");
        assert_eq!(storage.len(), 2);
        assert_eq!(storage[1].len(), 8);
        assert_eq!(u64::from_ne_bytes(storage[1].as_slice().try_into().unwrap()), 7_000_000_000u64);

        // 2b. Arity mismatch on `ml.args: None, ml.params: Some` MUST fail closed.
        let mut bad_ml2 = ml2.clone();
        bad_ml2.params =
            Some(vec![op2.params[0].clone(), ParamType::Scalar(ScalarType::U64), ParamType::Scalar(ScalarType::U32)]);
        assert!(
            prepare_cubin_launch_params_into(
                &m,
                &mem,
                &empty_scratches,
                "op_args_none_params_some",
                op2,
                &m.programs["p"].calls[1],
                &bad_ml2,
                &env,
                &mut rvals,
                &mut storage,
            )
            .is_err(),
            "arity mismatch on ml.args: None, ml.params: Some must fail closed"
        );
    }

    #[test]
    fn validate_memop_value_enforces_signed_geq_and_u32_bounds() {
        assert!(validate_memop_value("memop:wait_u32_ge", i32::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:wait_u32_ge", (i32::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:wait_u32_eq", u32::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:wait_u32_eq", (u32::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:write_u32", u32::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:write_u32", (u32::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:wait_u64_ge", i64::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:wait_u64_ge", (i64::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:wait_u64_eq", u64::MAX).is_ok());
        assert!(validate_memop_value("memop:write_u64", u64::MAX).is_ok());
        assert!(validate_memop_value("memop:bogus", 1).is_err());
    }

    #[test]
    fn filter_init_program_for_reset_preserves_transitive_after_edges() {
        let mk_call = |op: &str, preserve: bool, after: Vec<usize>| Call {
            label: Some(op.to_string()),
            op: op.to_string(),
            lane: 0,
            after,
            triggers_worker: None,
            bypass_signals: vec![],
            update_on: vec![],
            preserve_on_reset: preserve,
            args: vec![],
        };
        // Graph: 0(keep) -> 1(skip) -> 2(skip) -> 3(keep), plus 4(keep) -> 5(skip) -> 6(keep)
        let prog = ProgramSpec {
            derive: false,
            init: true,
            role: None,
            step: None,
            graph: true,
            active_workers: vec![],
            transient_vmm_states: vec![],
            calls: vec![
                mk_call("c0", false, vec![]),
                mk_call("c1_skip", true, vec![0]),
                mk_call("c2_skip", true, vec![1]),
                mk_call("c3", false, vec![2]),
                mk_call("c4", false, vec![]),
                mk_call("c5_skip", true, vec![0, 4]),
                mk_call("c6", false, vec![5]),
            ],
        };
        let filtered = filter_init_program_for_reset(&prog, true);
        assert!(!filtered.graph);
        let names: Vec<&str> = filtered.calls.iter().map(|c| c.op.as_str()).collect();
        assert_eq!(names, vec!["c0", "c3", "c4", "c6"]);
        assert_eq!(filtered.calls[0].after, Vec::<usize>::new());
        assert_eq!(filtered.calls[1].after, vec![0], "c3 must inherit transitive dep c0 across c1_skip->c2_skip");
        assert_eq!(filtered.calls[2].after, Vec::<usize>::new());
        assert_eq!(filtered.calls[3].after, vec![0, 2], "c6 must inherit transitive deps c0 and c4 across c5_skip");
    }

    #[test]
    fn builtin_launch_uses_update_or_dynamic_var_matches_rule7() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "builtin-update-on-unit",
          "vars": {
            "tok":     { "max": 8,    "graph_mode": "bucket",      "buckets": [1, 8] },
            "max_ctx": { "max": 4096, "graph_mode": "update_node", "buckets": [1024, 4096] },
            "dyn_v":   { "max": 64,   "graph_mode": "dynamic" }
          },
          "arenas": { "mb": { "tier": "host_mapped", "coherent": true } },
          "buffers": { "sig": { "arena": "mb", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": {},
          "ops": {},
          "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let call_with_update_arg = Call {
            label: None,
            op: "mixed".to_string(),
            lane: 0,
            after: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            update_on: vec!["max_ctx".to_string()],
            preserve_on_reset: false,
            args: vec![
                CallArg::Buf { buf: "sig".to_string(), offset: 0 },
                CallArg::Var { var: "max_ctx".to_string() },
                CallArg::Var { var: "tok".to_string() },
            ],
        };
        // Static memop referencing only param 0 (`sig`) and const `1` does NOT use UpdateNode/Dynamic.
        let static_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::U32 { u32: 1 }]),
            when: None,
            algo: None,
        };
        assert!(!builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &static_bl));

        // Builtin forwarding param 2 (`tok`, Bucket) does NOT use UpdateNode/Dynamic.
        let bucket_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Param { param: 2 }]),
            when: None,
            algo: None,
        };
        assert!(!builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &bucket_bl));

        // Builtin forwarding param 1 (`max_ctx`, UpdateNode) MUST be flagged.
        let update_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Param { param: 1 }]),
            when: None,
            algo: None,
        };
        assert!(builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &update_bl));

        // Builtin referencing `dyn_v` directly MUST be flagged.
        let dyn_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Var { var: "dyn_v".to_string() }]),
            when: None,
            algo: None,
        };
        assert!(builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &dyn_bl));
    }

    #[test]
    fn sub_byte_dtypes_infer_row_bytes_and_validate_peer_copy_args() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "sub-byte-row-unit",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": {
            "w_fp4": { "arena": "vram", "dtype": "fp4e2m1", "shape": [4, 64], "kind": "weight", "bind": ["a"] },
            "w_i4":  { "arena": "vram", "dtype": "i4",      "shape": [4, 2, 16], "kind": "weight", "bind": ["b"] },
            "w_u4":  { "arena": "vram", "dtype": "u4",      "shape": [8, 32], "kind": "weight", "bind": ["c"] }
          },
          "modules": {},
          "ops": {},
          "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse sub-byte manifest");
        let empty_vars = BTreeMap::new();
        let empty_calib = BTreeMap::new();
        let env = EvalEnv { constants: &m.constants, vars: &empty_vars, calib: &empty_calib };
        assert_eq!(infer_buffer_row_bytes(&m, "w_fp4", &env), 32);
        assert_eq!(infer_buffer_row_bytes(&m, "w_i4", &env), 16);
        assert_eq!(infer_buffer_row_bytes(&m, "w_u4", &env), 16);

        let src = RVal::Ptr { dev_ptr: 0x1000, host_ptr: None, bytes: 256, allow_null_dev_ptr: false };
        let dst = RVal::Ptr { dev_ptr: 0x2000, host_ptr: None, bytes: 256, allow_null_dev_ptr: false };
        let plan = validate_peer_copy_args(&[src, dst, RVal::U64(128)], 0, 1).expect("valid peer_copy");
        assert_eq!(plan, PeerCopyPlan { src_dev: 0, src_ptr: 0x1000, dst_dev: 1, dst_ptr: 0x2000, bytes: 128 });

        // Zero-byte copy validates cleanly.
        let zplan = validate_peer_copy_args(&[src, dst, RVal::U64(0)], 0, 1).expect("zero-byte peer_copy");
        assert_eq!(zplan.bytes, 0);

        // Negatives: wrong arity, same device, null ptr, OOB bytes.
        assert!(validate_peer_copy_args(&[src, dst], 0, 1).is_err());
        assert!(validate_peer_copy_args(&[src, dst, RVal::U64(64)], 0, 0).is_err());
        assert!(validate_peer_copy_args(
            &[RVal::Ptr { dev_ptr: 0, host_ptr: None, bytes: 256, allow_null_dev_ptr: false }, dst, RVal::U64(64)],
            0,
            1
        )
        .is_err());
        assert!(validate_peer_copy_args(&[src, dst, RVal::U64(512)], 0, 1).is_err());
    }

    #[test]
    fn peer_copy_multi_device_exec_path_and_cross_stream_events() {
        use kaze_edge_mem::VramBuffer;
        use std::process::Command;
        use std::sync::Mutex;

        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx0 = Arc::new(CudaContext::retain(gpu).expect("retain CUDA context"));
        let arch = ctx0.arch_sm();

        let dir = std::env::temp_dir().join(format!("kaze_edge_peer_copy_exec_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp dir");

        let cu_src = r#"
#include <stdint.h>
extern "C" __global__ void dev0_add(const uint32_t* x, uint32_t* h) {
    uint32_t i = threadIdx.x;
    if (i < 64u) {
        h[i] = x[i] + 10u;
    }
}
extern "C" __global__ void dev1_mul(const uint32_t* h, uint32_t* y) {
    uint32_t i = threadIdx.x;
    if (i < 64u) {
        y[i] = h[i] * 2u;
    }
}
"#;
        let cu_path = dir.join("peer_ops.cu");
        let cubin_path = dir.join("peer_ops.cubin");
        std::fs::write(&cu_path, cu_src).expect("write peer_ops.cu");
        let nvcc = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::PathBuf::from(h).join("bin").join("nvcc"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| {
                let fb = std::path::PathBuf::from("/usr/local/cuda/bin/nvcc");
                if fb.is_file() {
                    fb
                } else {
                    std::path::PathBuf::from("nvcc")
                }
            });
        let status = Command::new(&nvcc)
            .args([
                format!("-arch={arch}").as_str(),
                "-cubin",
                "-O3",
                cu_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .status()
            .expect("invoke nvcc");
        assert!(status.success(), "nvcc failed compiling peer_ops.cu");
        let cubin_sha = kaze_edge_manifest::sha256_hex(&std::fs::read(&cubin_path).expect("read cubin"));

        let json = format!(
            r#"{{
          "schema_version": "edge-1",
          "model": "peer-copy-exec-unit",
          "arenas": {{
            "vram0": {{ "tier": "vram_static", "device": 0 }},
            "vram1": {{ "tier": "vram_static", "device": 1 }}
          }},
          "buffers": {{
            "x0": {{ "arena": "vram0", "dtype": "u32", "shape": [64], "kind": "input" }},
            "h0": {{ "arena": "vram0", "dtype": "u32", "shape": [64], "kind": "workspace" }},
            "h1": {{ "arena": "vram1", "dtype": "u32", "shape": [64], "kind": "workspace" }},
            "y1": {{ "arena": "vram1", "dtype": "u32", "shape": [64], "kind": "output" }}
          }},
          "modules": {{
            "m": {{ "target": "cubin", "source": "peer_ops.cubin", "sha256": "{cubin_sha}" }}
          }},
          "ops": {{
            "op_dev0": {{
              "params": ["in buffer<u32>@vram0", "out buffer<u32>@vram0"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "dev0_add", "grid": [1, 1, 1], "block": [64, 1, 1] }}] }}
            }},
            "op_p2p": {{
              "params": ["in buffer<u32>@vram0", "out buffer<u32>@vram1", "u64"],
              "impl": {{ "launches": [{{ "entry": "extern:peer_copy" }}] }}
            }},
            "op_dev1": {{
              "params": ["in buffer<u32>@vram1", "out buffer<u32>@vram1"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "dev1_mul", "grid": [1, 1, 1], "block": [64, 1, 1] }}] }}
            }}
          }},
          "programs": {{
            "p": {{
              "calls": [
                {{ "label": "d0",  "op": "op_dev0", "lane": 0, "args": [{{ "buf": "x0" }}, {{ "buf": "h0" }}] }},
                {{ "label": "p2p", "op": "op_p2p",  "lane": 0, "args": [{{ "buf": "h0" }}, {{ "buf": "h1" }}, {{ "u64": 256 }}] }},
                {{ "label": "d1",  "op": "op_dev1", "lane": 1, "after": [1], "args": [{{ "buf": "h1" }}, {{ "buf": "y1" }}] }}
              ]
            }}
          }}
        }}"#
        );
        let m = Manifest::from_json_str(&json).expect("parse peer-copy manifest");
        let verified = verify(&m, None).expect("verify peer-copy manifest");

        struct RecordingPeerMem {
            ctx0: Arc<CudaContext>,
            vram: BTreeMap<String, VramBuffer>,
            devices: BTreeMap<String, u32>,
            recorded_copies: Arc<Mutex<Vec<(u32, u32, usize)>>>,
        }

        impl ExecMemory for RecordingPeerMem {
            fn buffer(&self, name: &str) -> Option<crate::memory::BufferAddr> {
                let vb = self.vram.get(name)?;
                Some(crate::memory::BufferAddr {
                    dev_ptr: vb.dev_ptr(),
                    host_ptr: None,
                    bytes: vb.bytes(),
                    tier: ArenaTier::VramStatic,
                    align: 256,
                    reset_before_exec: None,
                })
            }
            fn state(&self, _name: &str) -> Option<crate::memory::StateRegion> {
                None
            }
            fn set_state_active_bytes(&mut self, _name: &str, active_bytes: u64) -> Result<u64, ExecError> {
                Ok(active_bytes)
            }
            fn reset_mailboxes(&self) {}
            fn copy_h2d(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError> {
                Ok(self.vram.get(buf_name).unwrap().copy_from_host(0, data)?)
            }
            fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
                Ok(self.vram.get(buf_name).unwrap().copy_to_host(0, out)?)
            }
            fn buffer_names(&self) -> Vec<String> {
                self.vram.keys().cloned().collect()
            }
            fn buffer_device(&self, name: &str) -> Option<u32> {
                self.devices.get(name).copied()
            }
            fn device_context(&self, device: u32) -> Option<Arc<CudaContext>> {
                (device == 0 || device == 1).then(|| Arc::clone(&self.ctx0))
            }
            fn device_contexts(&self) -> BTreeMap<u32, Arc<CudaContext>> {
                BTreeMap::from([(0, Arc::clone(&self.ctx0)), (1, Arc::clone(&self.ctx0))])
            }
            unsafe fn peer_copy_async(
                &self,
                dst_dev: u32,
                dst_ptr: CUdeviceptr,
                src_dev: u32,
                src_ptr: CUdeviceptr,
                bytes: usize,
                stream: CUstream,
            ) -> Result<(), ExecError> {
                self.recorded_copies.lock().unwrap().push((src_dev, dst_dev, bytes));
                let drv = self.ctx0.driver();
                // SAFETY: Both buffers are live 256B `VramBuffer`s on `ctx0` and `stream` is valid.
                let rc = unsafe { (drv.cuMemcpyDtoDAsync_v2)(dst_ptr, src_ptr, bytes, stream) };
                drv.check(rc, "cuMemcpyDtoDAsync_v2(test peer_copy_async)")?;
                Ok(())
            }
            unsafe fn nvme_gather_fixed(
                &self,
                _buf_name: &str,
                _byte_offsets: &[u64],
                _row_bytes: usize,
                _dst_host_ptr: *mut u8,
                _cancel: Option<&std::sync::atomic::AtomicBool>,
            ) -> Result<crate::memory::NvmeGatherStats, ExecError> {
                Err(ExecError::Unsupported("mock".into()))
            }
        }

        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut vram = BTreeMap::new();
        let mut devices = BTreeMap::new();
        for (name, dev) in [("x0", 0u32), ("h0", 0), ("h1", 1), ("y1", 1)] {
            vram.insert(name.to_string(), VramBuffer::alloc_zeroed(Arc::clone(&ctx0), 256).expect("alloc vram"));
            devices.insert(name.to_string(), dev);
        }
        let mem = RecordingPeerMem { ctx0: Arc::clone(&ctx0), vram, devices, recorded_copies: Arc::clone(&recorded) };

        let mut engine = Engine::init(verified, None, gpu, &dir, Box::new(mem)).expect("init multi-device engine");
        assert_eq!(engine.buffer_device("x0"), Some(0));
        assert_eq!(engine.buffer_device("y1"), Some(1));
        let input: Vec<u32> = (0..64u32).map(|i| i * 3 + 1).collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_ne_bytes()).collect();
        engine.memory_mut().copy_h2d("x0", &input_bytes).expect("copy x0");

        engine.run_program("p", &BTreeMap::new()).expect("run multi-device peer_copy program");

        let mut out_bytes = vec![0u8; 256];
        engine.memory().copy_d2h("y1", &mut out_bytes).expect("read y1");
        let output: Vec<u32> = out_bytes.chunks_exact(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        for (i, &got) in output.iter().enumerate() {
            let expected = (input[i] + 10) * 2;
            assert_eq!(got, expected, "y1[{i}] mismatch");
        }
        let copies = recorded.lock().unwrap().clone();
        assert_eq!(copies, vec![(0, 1, 256)], "extern:peer_copy must invoke peer_copy_async(0 -> 1, 256 B)");

        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pinned_staging_slab_auto_grows_on_cumulative_wrap() {
        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let Ok(ctx) = CudaContext::retain(gpu) else {
            return;
        };
        let _guard = ctx.make_current_guard().expect("bind ctx");
        let drv = ctx.driver();

        // Construct a small 64 KiB slab and stage two 48 KiB fills within the same step:
        // cumulative size (`96 KiB > 64 KiB`) MUST trigger one-time auto-growth (`64 KiB -> 128 KiB`)
        // so subsequent `48 KiB + 48 KiB` steps fit without wrapping or calling `cuStreamSynchronize`!
        let mut slab = PinnedStagingSlab::new_exact_aligned(drv, 64 * 1024, None).expect("alloc 64 KiB slab");
        assert_eq!(slab.cap, 64 * 1024);

        let payload_a = vec![0x5Au8; 48 * 1024];
        let payload_b = vec![0xA5u8; 48 * 1024];
        {
            let staged_a = slab.stage_copy(std::ptr::null_mut(), &payload_a).expect("stage a");
            assert_eq!(staged_a, payload_a.as_slice());
        }
        assert_eq!(slab.cap, 64 * 1024);
        {
            let staged_b = slab.stage_copy(std::ptr::null_mut(), &payload_b).expect("stage b triggers grow");
            assert_eq!(staged_b, payload_b.as_slice());
        }
        assert!(slab.cap >= 128 * 1024, "cumulative wrap must auto-grow slab above 64 KiB (got {} B)", slab.cap);
        let cap_after_grow = slab.cap;

        // After reset_after_sync, a full `48 KiB + 48 KiB` step fits with ZERO wrap/regrowth!
        slab.reset_after_sync();
        let _ = slab.stage_copy(std::ptr::null_mut(), &payload_a).expect("steady stage a");
        let _ = slab.stage_copy(std::ptr::null_mut(), &payload_b).expect("steady stage b");
        assert_eq!(slab.cap, cap_after_grow);
        assert_eq!(slab.cursor, 96 * 1024);
    }

    #[test]
    fn state_capacity_fill_buffers_are_never_classified_as_readonly_inputs() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "state-cap-readonly-regression",
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0 }
            },
            "states": {
                "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 0, "max_bytes": 8388608 }
            },
            "buffers": {
                "cap_expert_bytes": {
                    "arena": "vram",
                    "dtype": "u64",
                    "shape": [1],
                    "kind": "input",
                    "fill": "state_capacity",
                    "domain": { "capacity_of": "expert_cache" }
                },
                "pure_in": {
                    "arena": "vram",
                    "dtype": "u32",
                    "shape": [1],
                    "kind": "input"
                }
            },
            "modules": {},
            "ops": {},
            "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let state_capacity_targets = vec![("expert_cache".to_string(), "cap_expert_bytes".to_string())];
        let ro = compute_readonly_input_buffers(&m, &state_capacity_targets, &[]);
        assert!(
            !ro.contains("cap_expert_bytes"),
            "Fill::StateCapacity buffer must NEVER be treated as an immutable readonly input"
        );
        assert!(ro.contains("pure_in"), "plain unread/unwritten input buffer remains eligible for readonly dedup");
    }

    #[test]
    fn prewarm_memo_key_excludes_max_ctx_and_lru_caps_entries() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "prewarm-key-test",
            "vars": {
                "tokens": { "max": 4096, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 64, 512] },
                "max_ctx": { "max": 32768, "role": "max_context", "graph_mode": "update_node" }
            },
            "arenas": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let vars_short = BTreeMap::from([("tokens".to_string(), 64), ("max_ctx".to_string(), 1024)]);
        let vars_long = BTreeMap::from([("tokens".to_string(), 64), ("max_ctx".to_string(), 16384)]);
        let k1 = build_prewarm_memo_key(0, &m, &vars_short);
        let k2 = build_prewarm_memo_key(0, &m, &vars_long);
        assert_eq!(k1, k2, "varying max_ctx must produce identical prewarm memo key");

        let mut lru = PrewarmedConfigLru::default();
        for i in 0..(PREWARMED_CONFIGS_CAP + 32) {
            lru.insert((0, vec![("tokens".to_string(), i as u64)]));
        }
        assert_eq!(lru.len(), PREWARMED_CONFIGS_CAP, "prewarmed_configs LRU must stay bounded");
        assert!(!lru.contains(&(0, vec![("tokens".to_string(), 0)])), "oldest key must be evicted");
        assert!(lru.contains(&(0, vec![("tokens".to_string(), (PREWARMED_CONFIGS_CAP + 31) as u64)])));
    }

    #[test]
    fn cpu_worker_pool_grouping_shares_mutually_exclusive_and_separates_concurrent() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "pool-group-test",
            "arenas": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": {
                "prefill": { "calls": [], "active_workers": ["w_prefill"] },
                "decode":  { "calls": [], "active_workers": ["w_decode", "w_aux_cpu"] }
            }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let specs = vec![
            ("w_prefill".to_string(), 8, NumaPolicy::GpuLocal, 65536),
            ("w_decode".to_string(), 8, NumaPolicy::GpuLocal, 65536),
            ("w_aux_cpu".to_string(), 8, NumaPolicy::GpuLocal, 65536),
        ];
        let groups = plan_cpu_worker_pool_groups(&m, &specs);
        assert_eq!(groups[0], groups[1], "mutually exclusive w_prefill and w_decode must share one CpuThreadPool");
        assert_ne!(groups[1], groups[2], "concurrent w_decode and w_aux_cpu in decode must stay disjoint");
    }
}
