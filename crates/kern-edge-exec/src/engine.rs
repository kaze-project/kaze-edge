//! Single-Graph CUDA Graph execution engine with multi-lane concurrency,
//! `memop:*` v2 nodes, `update_node` partial parameter updates, `extern:cublaslt_*`,
//! and the 5-step execution lifecycle (`Reset -> Arm -> Inputs/Update -> Launch -> Sync/Quiesce`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::time::Instant;

use kern_edge_manifest::{
    Arena, ArenaTier, BufferKind, BuiltinLaunch, CalibRole, Call, CallArg, ConstValue, DType, EvalEnv, Fill, GraphMode,
    Launch, LaunchArg, MachineConfig, Manifest, ModuleLaunch, ModuleTarget, NumaPolicy, OpSpec, Pack, PackFieldSrc,
    PackPlan, ParamType, ProgramSpec, Protocol, ScalarType, StateSpec, VarRole, Verified, WorkerArg, WorkerDevice,
    WorkerSpec,
};
use kern_edge_mem::cuda_driver::{
    CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUstream, CudaContext, CudaDriver, CUDA_KERNEL_NODE_PARAMS,
    CUDA_MEMCPY2D, CUDA_SUCCESS, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_GRAPH_NODE_TYPE_KERNEL,
    CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_CAPTURE_STATUS_ACTIVE, CU_STREAM_NON_BLOCKING,
    CU_STREAM_WAIT_VALUE_EQ, CU_STREAM_WAIT_VALUE_GEQ, CU_STREAM_WRITE_VALUE_DEFAULT,
};
use serde::Serialize;

use crate::cpu_worker::{
    select_aux_reactor_core, AlignedPackBuf, CpuPackTemplate, CpuThreadPool, CpuWorkerConfig, CpuWorkerReactor,
    WorkerReactor,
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
    /// End-to-end host wall-clock duration of the step in milliseconds.
    pub step_wall_ms: f64,
    /// GPU stream elapsed time measured via CUDA timing events in milliseconds.
    pub gpu_compute_ms: f64,
    /// PCIe DMA worker active busy time in milliseconds.
    pub pcie_transfer_ms: f64,
    /// Bytes transferred by `workers(device="dma")` during this step.
    pub pcie_bytes: u64,
    /// Effective PCIe DMA bandwidth (`pcie_bytes / pcie_transfer_ms`) in GB/s.
    pub pcie_gbps: f64,
    /// CPU worker reactor active busy time in milliseconds.
    pub cpu_worker_ms: f64,
    /// Number of CPU worker dispatches during this step.
    pub cpu_dispatches: u64,
    /// NVMe worker reactor active busy time in milliseconds.
    pub nvme_io_ms: f64,
    /// Deduplicated 4096B NVMe sectors read during this step.
    pub nvme_unique_sectors: u64,
    /// `O_DIRECT` bytes read from NVMe during this step.
    pub nvme_bytes: u64,
    /// Effective NVMe read bandwidth (`nvme_bytes / nvme_io_ms`) in GB/s.
    pub nvme_gbps: f64,
    /// Current active `vram_vmm` mapped memory in MiB.
    pub vram_vmm_mib: f64,
    /// Process peak resident set size (`VmHWM`) in MiB.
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
    Ptr { dev_ptr: u64, host_ptr: Option<*mut u8>, bytes: u64 },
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
            (RVal::Ptr { dev_ptr, host_ptr, .. }, 8) => {
                let p = if use_host_ptr {
                    host_ptr.ok_or_else(|| {
                        ExecError::InvalidArg("CPU pack references VRAM buffer without host_ptr".into())
                    })? as u64
                } else {
                    if dev_ptr == 0 {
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

/// Kernel node handle tracked inside a captured CUDA Graph for `update_on` partial updates.
struct UpdatableNode {
    call_idx: usize,
    launch_idx: usize,
    graph_node: CUgraphNode,
    module: String,
    func: CUfunction,
    block: [u32; 3],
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
    last_update_vars: Option<BTreeMap<String, u64>>,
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

/// Scratch allocation owned by the engine for op-private `op.scratch` declarations.
struct OwnedScratch {
    drv: &'static CudaDriver,
    dev_ptr: u64,
    host_ptr: Option<*mut u8>,
    mapped_len: usize,
    bytes: u64,
}

impl Drop for OwnedScratch {
    fn drop(&mut self) {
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

/// Optional runtime overrides for `Engine::init_with_options`.
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineOptions {
    /// Override target NUMA node for CPU/DMA/NVMe worker core pinning (e.g. `Some(2)` local vs `Some(0)` remote).
    pub numa_node_override: Option<i32>,
    /// Override `CalibRole::CpuWorkers` calib / worker thread count.
    pub cpu_threads_override: Option<usize>,
    /// Override `CalibRole::KvResidentPages` calib for streaming KV cache capacity.
    pub kv_resident_pages_override: Option<u64>,
    /// Override `CalibRole::KvBackingPages` calib for host RAM KV backing capacity.
    pub kv_backing_pages_override: Option<u64>,
    /// Opt out of fail-closed `Protocol::check_with_machine` validation when a manifest declares
    /// `step: Some(_)` programs (defaults to `false`).
    pub allow_non_protocol: bool,
}

/// Pure-Rust heterogeneous execution engine (CUDA Graph + MemOp v2 + NUMA CPU/DMA/NVMe workers).
///
/// Field declaration order defines Rust's exact `Drop` order (after `Drop::drop` binds `ctx`
/// and calls `cuCtxSynchronize`):
/// 1. `workers` & `direct_cpu_pool` (join all CPU/DMA/NVMe threads before unmapping any memory),
/// 2. `graphs` (destroy `CUgraphExec`/`CUgraph` while modules and context are alive),
/// 3. `step_timer` (destroy CUDA timing events while context is alive),
/// 4. `lanes` (destroy streams & cuBLASLt handles while context is alive),
/// 5. `op_scratches` (free device/host scratch buffers),
/// 6. `modules` (unload `.cubin` modules and close `.so` libraries),
/// 7. `memory` (free VRAM/VMM/pinned/mapped allocations),
/// 8. `ctx` (release CUDA primary context LAST!).
pub struct Engine {
    verified: Verified,
    protocol: Option<Protocol>,
    pub machine: Option<MachineConfig>,
    pub resolved_calib: BTreeMap<String, ConstValue>,
    pub gpu_index: u32,
    pub gpu_numa_node: i32,
    pub force_eager: bool,
    cpu_threads_override: Option<usize>,
    offload_policy: [u32; 2],

    workers: BTreeMap<String, WorkerReactor>,
    direct_cpu_pool: Option<CpuThreadPool>,
    graphs: BTreeMap<(String, Vec<(String, u64)>), CapturedGraph>,
    step_timer: StepTimerEvents,
    lanes: Vec<LaneCtx>,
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
        let _ = self.ctx.synchronize();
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
        if let Some(threads) = options.cpu_threads_override {
            let clamped = (threads.max(1) as u64).min(128);
            if let Some(cname) = calib_name_for_role(manifest, protocol.as_ref(), CalibRole::CpuWorkers) {
                let spec = &manifest.calib[cname];
                let lo = spec.min.as_u64().unwrap_or(1);
                let hi = spec.max.as_u64().unwrap_or(128);
                resolved_calib.insert(cname.to_string(), ConstValue::Uint(clamped.clamp(lo, hi)));
            }
        }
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

        // Load & SHA-256 + ABI verify all kernel modules from the verified manifest.
        let mut modules = ModuleRegistry::load_and_verify(drv, &verified, kernels_dir)?;

        // Determine maximum lane index across all programs.
        let max_lane =
            manifest.programs.values().flat_map(|p| p.calls.iter().map(|c| c.lane as usize)).max().unwrap_or(0);
        let mut lanes = Vec::with_capacity(max_lane + 1);
        for _ in 0..=max_lane {
            lanes.push(LaneCtx::new(drv)?);
        }
        let step_timer = StepTimerEvents::new(drv)?;

        // Allocate op-private scratch buffers routed by their declared arena tier.
        let op_scratches = allocate_op_scratches(drv, manifest, &resolved_calib, gpu_numa_node)?;

        let shared_mem = SharedExecMemory::new(memory);

        // Spawn resident CPU / DMA / NVMe workers (parked until armed!).
        let workers = spawn_workers(
            manifest,
            protocol.as_ref(),
            &resolved_calib,
            gpu_numa_node,
            options.cpu_threads_override,
            &ctx,
            &shared_mem,
            &mut modules,
        )?;

        Ok(Self {
            verified,
            protocol,
            machine,
            resolved_calib,
            gpu_index,
            gpu_numa_node,
            force_eager: false,
            cpu_threads_override: options.cpu_threads_override,
            offload_policy,
            workers,
            direct_cpu_pool: None,
            graphs: BTreeMap::new(),
            step_timer,
            lanes,
            op_scratches,
            modules,
            memory: shared_mem,
            ctx,
            step_counter: 0,
            stats: ExecStats::default(),
        })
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
        &mut self.memory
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
    /// `fill: "offload_policy"` buffers during Step 3 (outside CUDA Graph — zero recapture).
    pub fn set_offload_policy(&mut self, frac_q16: u32, promote_min_k: u32) {
        self.offload_policy = [frac_q16, promote_min_k];
    }

    /// Returns the current `[frac_q16, promote_min_k]` offload policy.
    pub fn offload_policy(&self) -> [u32; 2] {
        self.offload_policy
    }

    /// Updates a state's live active capacity (e.g. `expert_cache` cap) and refreshes any
    /// `fill: "state_capacity"` buffers before launch.
    pub fn set_state_active_bytes(&mut self, state_name: &str, bytes: u64) -> Result<u64, ExecError> {
        self.memory.set_state_active_bytes(state_name, bytes)
    }

    /// Writes `fill: "state_capacity"` input buffers from live `state.active_bytes`.
    pub fn sync_state_capacity_buffers(&mut self) -> Result<(), ExecError> {
        if let Some(proto) = &self.protocol {
            for (target_state, fb) in &proto.state_capacities {
                let st = self.memory.state(target_state).ok_or_else(|| {
                    ExecError::InvalidArg(format!("buffer `{}` capacity_of unknown state `{target_state}`", fb.name))
                })?;
                let bytes = st.active_bytes.to_ne_bytes();
                self.memory.copy_h2d(&fb.name, &bytes)?;
            }
            return Ok(());
        }
        for (bname, bspec) in &self.verified.manifest().buffers {
            if bspec.fill == Some(Fill::StateCapacity) {
                let target_state = bspec.domain.as_ref().and_then(|d| d.capacity_of.as_deref()).ok_or_else(|| {
                    ExecError::InvalidArg(format!(
                        "buffer `{bname}` has fill=state_capacity without domain.capacity_of"
                    ))
                })?;
                let st = self.memory.state(target_state).ok_or_else(|| {
                    ExecError::InvalidArg(format!("buffer `{bname}` capacity_of unknown state `{target_state}`"))
                })?;
                let bytes = st.active_bytes.to_ne_bytes();
                self.memory.copy_h2d(bname, &bytes)?;
            }
        }
        Ok(())
    }

    /// Writes `fill: "offload_policy"` input buffers from `self.offload_policy` (`[frac_q16, promote_min_k]`).
    pub fn sync_offload_policy_buffers(&mut self) -> Result<(), ExecError> {
        if let Some(proto) = &self.protocol {
            if let Some(fb) = proto.fill(Fill::OffloadPolicy) {
                write_offload_policy_buffer(&mut self.memory, &fb.name, fb.dtype, self.offload_policy)?;
            }
            return Ok(());
        }
        for (bname, bspec) in &self.verified.manifest().buffers {
            if bspec.fill == Some(Fill::OffloadPolicy) {
                write_offload_policy_buffer(&mut self.memory, bname, bspec.dtype, self.offload_policy)?;
            }
        }
        Ok(())
    }

    /// Executes all `derive: true` programs in deterministic manifest order unless
    /// `skip_if_completed` is true (e.g., weights were loaded from a post-`derive` `.kew`),
    /// then frees all `BufferKind::Source` allocations so source buffers live only during `derive`.
    pub fn run_derive_programs(&mut self, skip_if_completed: bool) -> Result<usize, ExecError> {
        if skip_if_completed {
            let _ = self.memory.release_source_buffers()?;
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
            self.graphs.retain(|(k, _), _| k != pname);
        }
        let _ = self.memory.release_source_buffers()?;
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
        self.ctx.bind()?;
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;

        // Wait for all prior GPU work on every lane to complete before clearing VRAM/host memory.
        for (idx, lane) in self.lanes.iter().enumerate() {
            // SAFETY: `lane.stream` is a valid CUDA stream on the bound context.
            let rc = unsafe { (drv.cuStreamSynchronize)(lane.stream) };
            drv.check(rc, &format!("cuStreamSynchronize(lane {idx} before reset_sequence_state)"))?;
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
                    // SAFETY: `st.base_dev_ptr` is mapped for at least `dev_len` bytes on `stream0`.
                    let rc = unsafe { (drv.cuMemsetD8Async)(st.base_dev_ptr, 0, dev_len, stream0) };
                    drv.check(rc, &format!("cuMemsetD8Async(state {sname})"))?;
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
                let len = usize::try_from(addr.bytes).map_err(|_| {
                    ExecError::InvalidArg(format!("buffer `{bname}` byte size {} exceeds usize", addr.bytes))
                })?;
                if let Some(hptr) = addr.host_ptr {
                    if !hptr.is_null() {
                        // SAFETY: `hptr` is valid for `len` bytes and no workers or GPU kernels are active.
                        unsafe {
                            std::ptr::write_bytes(hptr, 0, len);
                        }
                    }
                } else if addr.dev_ptr != 0 {
                    // SAFETY: `addr.dev_ptr` is valid for `len` bytes on `stream0`.
                    let rc = unsafe { (drv.cuMemsetD8Async)(addr.dev_ptr, 0, len, stream0) };
                    drv.check(rc, &format!("cuMemsetD8Async(buf {bname})"))?;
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
                // SAFETY: `sc.dev_ptr` was allocated with size `len` by `allocate_op_scratches`.
                let rc = unsafe { (drv.cuMemsetD8Async)(sc.dev_ptr, 0, len, stream0) };
                drv.check(rc, &format!("cuMemsetD8Async(scratch {op_name}.{sc_name})"))?;
            }
        }

        // Synchronize async memsets and publish host writes before re-running `init` kernels.
        // SAFETY: `stream0` is a valid stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
        drv.check(rc, "cuStreamSynchronize(after reset_sequence_state memset)")?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        // Restore any `reset_before_exec` mailbox sentinels, `state_capacity`, and `offload_policy` scalars.
        self.memory.reset_mailboxes();
        self.sync_state_capacity_buffers()?;
        self.sync_offload_policy_buffers()?;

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

    fn run_adhoc_eager_program(
        &mut self,
        label: &str,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        let effective_vars = self.normalize_vars(vars);
        self.prewarm_program_cuda_state(prog, &effective_vars)?;

        self.step_counter += 1;
        let step_id = self.step_counter;

        self.memory.reset_mailboxes();
        for wname in &prog.active_workers {
            if let Some(w) = self.workers.get(wname) {
                w.reset_for_step();
            }
        }

        let mut armed_workers: Vec<&str> = Vec::with_capacity(prog.active_workers.len());
        let exec_res = (|| -> Result<(), ExecError> {
            for wname in &prog.active_workers {
                let w = self.workers.get(wname).ok_or_else(|| {
                    ExecError::Worker(format!("program `{label}` lists unknown active_worker `{wname}`"))
                })?;
                w.arm(step_id)?;
                armed_workers.push(wname.as_str());
            }
            self.sync_state_capacity_buffers()?;
            self.sync_offload_policy_buffers()?;
            let mut no_hook: Option<EagerHook<'_>> = None;
            self.issue_program_eager(prog, &effective_vars, &mut no_hook)?;
            let stream0 = self.lanes[0].stream;
            // SAFETY: `stream0` is a valid stream on the bound CUDA context.
            let rc = unsafe { (self.ctx.driver().cuStreamSynchronize)(stream0) };
            self.ctx.driver().check(rc, &format!("cuStreamSynchronize({label})"))?;
            Ok(())
        })();

        let mut worker_err: Option<String> = None;
        for wname in armed_workers {
            if let Some(w) = self.workers.get(wname) {
                w.quiesce();
                if let Some(err) = w.take_error() {
                    if worker_err.is_none() {
                        worker_err = Some(err);
                    }
                }
            }
        }

        exec_res?;
        if let Some(err) = worker_err {
            return Err(ExecError::Worker(err));
        }
        Ok(())
    }

    /// Executes a named program with the given dynamic `vars`, strictly adhering to the
    /// 5-step execution lifecycle (`Reset -> Arm -> Inputs/Update -> Launch -> Sync/Quiesce`).
    pub fn run_program(&mut self, program_name: &str, vars: &BTreeMap<String, u64>) -> Result<(), ExecError> {
        self.run_program_with_hook(program_name, vars, None)
    }

    /// Executes a named program; when `eager_hook` is `Some` (debug/checkpoint dump mode),
    /// forces eager execution and calls `hook(call_idx, label, memory)` after matching calls.
    pub fn run_program_with_hook(
        &mut self,
        program_name: &str,
        vars: &BTreeMap<String, u64>,
        mut eager_hook: Option<EagerHook<'_>>,
    ) -> Result<(), ExecError> {
        self.ctx.bind()?;
        let prog = self
            .verified
            .manifest()
            .programs
            .get(program_name)
            .ok_or_else(|| ExecError::InvalidArg(format!("unknown program `{program_name}`")))?
            .clone();

        let effective_vars = self.normalize_vars(vars);
        let use_graph = prog.graph && !self.force_eager && eager_hook.is_none();
        let bucket_key = self.bucket_key(program_name, &effective_vars);
        let update_vars = self.extract_update_vars(&effective_vars);

        // Pre-warm cuBLASLt handles, heuristic algos, lazy-loaded kernels, and dynamic smem
        // BEFORE capture OR BEFORE arming workers for eager execution. This prevents driver
        // context pthread_rwlock lock inversion between lazy cublasLt loading and armed DMA workers.
        if !use_graph || !self.graphs.contains_key(&bucket_key) {
            self.prewarm_program_cuda_state(&prog, &effective_vars)?;
        }

        // If graph mode and not yet captured, capture FIRST without arming any workers!
        if use_graph && !self.graphs.contains_key(&bucket_key) {
            let captured = self.capture_graph(&prog, &effective_vars, &update_vars)?;
            self.graphs.insert(bucket_key.clone(), captured);
            self.stats.graph_captures += 1;
        }

        // Snapshot cumulative worker counters before the step so StepTelemetry records exact per-step deltas.
        let mut pre_cpu_busy_ns = 0u64;
        let mut pre_cpu_dispatches = 0u64;
        let mut pre_dma_busy_ns = 0u64;
        let mut pre_dma_bytes = 0u64;
        let mut pre_nvme_busy_ns = 0u64;
        let mut pre_nvme_sectors = 0u64;
        let mut pre_nvme_bytes = 0u64;
        for w in self.workers.values() {
            pre_cpu_busy_ns = pre_cpu_busy_ns.saturating_add(w.cpu_busy_ns());
            pre_cpu_dispatches = pre_cpu_dispatches.saturating_add(w.cpu_dispatch_count());
            pre_dma_busy_ns = pre_dma_busy_ns.saturating_add(w.dma_busy_ns());
            pre_dma_bytes = pre_dma_bytes.saturating_add(w.dma_bytes_transferred());
            pre_nvme_busy_ns = pre_nvme_busy_ns.saturating_add(w.nvme_busy_ns());
            pre_nvme_sectors = pre_nvme_sectors.saturating_add(w.nvme_unique_sectors());
            pre_nvme_bytes = pre_nvme_bytes.saturating_add(w.nvme_bytes_read());
        }

        self.step_counter += 1;
        let step_id = self.step_counter;

        // STEP 1: Reset all `reset_before_exec` mailbox buffers (Host SeqCst) + worker counters.
        self.memory.reset_mailboxes();
        for wname in &prog.active_workers {
            if let Some(w) = self.workers.get(wname) {
                w.reset_for_step();
            }
        }

        // Guard ensures Step 5 (quiesce) ALWAYS runs for every armed worker even on early error.
        let mut armed_workers: Vec<&str> = Vec::with_capacity(prog.active_workers.len());
        let t0 = Instant::now();
        let exec_res = (|| -> Result<(), ExecError> {
            // STEP 2: Arm `active_workers` (ONLY during real launch/exec, NEVER during capture!).
            for wname in &prog.active_workers {
                let w = self.workers.get(wname).ok_or_else(|| {
                    ExecError::Worker(format!("program `{program_name}` lists unknown active_worker `{wname}`"))
                })?;
                w.arm(step_id)?;
                armed_workers.push(wname.as_str());
            }

            // STEP 3: Update state_capacity/offload_policy buffers and any changed `update_on` graph nodes.
            self.sync_state_capacity_buffers()?;
            self.sync_offload_policy_buffers()?;
            if use_graph {
                self.update_graph_nodes_if_needed(&bucket_key, &prog, &effective_vars, &update_vars)?;
            }

            // STEP 4: Single `cuGraphLaunch` OR eager multi-lane execution, bracketed by CUDA timing events.
            let stream0 = self.lanes[0].stream;
            // SAFETY: `step_timer.start` and `stream0` are valid handles on the bound CUDA context.
            let rc_start = unsafe { (self.ctx.driver().cuEventRecord)(self.step_timer.start, stream0) };
            self.ctx.driver().check(rc_start, "cuEventRecord(step_start)")?;
            if use_graph {
                let exec = self.graphs[&bucket_key].exec;
                // SAFETY: `exec` is a valid instantiated graph executable for `stream0`.
                let rc_launch = unsafe { (self.ctx.driver().cuGraphLaunch)(exec, stream0) };
                self.ctx.driver().check(rc_launch, &format!("cuGraphLaunch({program_name})"))?;
                self.stats.graph_launches += 1;
            } else {
                self.issue_program_eager(&prog, &effective_vars, &mut eager_hook)?;
                self.stats.eager_runs += 1;
            }
            // SAFETY: `step_timer.end` and `stream0` are valid handles on the bound CUDA context.
            let rc_end = unsafe { (self.ctx.driver().cuEventRecord)(self.step_timer.end, stream0) };
            let end_err = self.ctx.driver().check(rc_end, "cuEventRecord(step_end)").err();

            // STEP 5 (part A): Always synchronize `stream0` once work has been launched so
            // resident workers are never disarmed while an in-flight graph awaits `memop:wait`.
            // SAFETY: `stream0` is a valid stream on the bound CUDA context.
            let rc_sync = unsafe { (self.ctx.driver().cuStreamSynchronize)(stream0) };
            self.ctx.driver().check(rc_sync, &format!("cuStreamSynchronize({program_name})"))?;
            if let Some(e) = end_err {
                return Err(e.into());
            }
            Ok(())
        })();

        // STEP 5 (part B): Always quiesce every armed worker and collect dispatch counts / errors.
        let mut worker_err: Option<String> = None;
        for wname in armed_workers {
            if let Some(w) = self.workers.get(wname) {
                w.quiesce();
                if let Some(err) = w.take_error() {
                    if worker_err.is_none() {
                        worker_err = Some(err);
                    }
                }
            }
        }

        let mut total_dispatches = 0u64;
        let mut post_cpu_busy_ns = 0u64;
        let mut post_cpu_dispatches = 0u64;
        let mut post_dma_busy_ns = 0u64;
        let mut total_dma_bytes = 0u64;
        let mut post_nvme_busy_ns = 0u64;
        let mut total_nvme_sectors = 0u64;
        let mut total_nvme_bytes = 0u64;
        for w in self.workers.values() {
            total_dispatches = total_dispatches.saturating_add(w.dispatch_count());
            post_cpu_busy_ns = post_cpu_busy_ns.saturating_add(w.cpu_busy_ns());
            post_cpu_dispatches = post_cpu_dispatches.saturating_add(w.cpu_dispatch_count());
            post_dma_busy_ns = post_dma_busy_ns.saturating_add(w.dma_busy_ns());
            total_dma_bytes = total_dma_bytes.saturating_add(w.dma_bytes_transferred());
            post_nvme_busy_ns = post_nvme_busy_ns.saturating_add(w.nvme_busy_ns());
            total_nvme_sectors = total_nvme_sectors.saturating_add(w.nvme_unique_sectors());
            total_nvme_bytes = total_nvme_bytes.saturating_add(w.nvme_bytes_read());
        }
        self.stats.worker_dispatches = total_dispatches;
        self.stats.dma_bytes_transferred = total_dma_bytes;
        self.stats.nvme_unique_sectors = total_nvme_sectors;
        self.stats.nvme_bytes_read = total_nvme_bytes;

        let elapsed_secs = t0.elapsed().as_secs_f64();
        let elapsed_us = elapsed_secs * 1e6;
        let step_wall_ms = elapsed_secs * 1e3;

        let mut gpu_ms_f32 = 0.0f32;
        if exec_res.is_ok() {
            // SAFETY: Both `step_timer.start` and `step_timer.end` have completed on `stream0`.
            let rc = unsafe {
                (self.ctx.driver().cuEventElapsedTime_v2)(&mut gpu_ms_f32, self.step_timer.start, self.step_timer.end)
            };
            if rc != CUDA_SUCCESS {
                gpu_ms_f32 = 0.0;
            }
        }
        let gpu_compute_ms = f64::from(gpu_ms_f32.max(0.0));
        let pcie_transfer_ms = post_dma_busy_ns.saturating_sub(pre_dma_busy_ns) as f64 / 1e6;
        let pcie_bytes = total_dma_bytes.saturating_sub(pre_dma_bytes);
        let pcie_gbps = if pcie_transfer_ms > 0.0 { (pcie_bytes as f64) / (pcie_transfer_ms * 1e6) } else { 0.0 };
        let cpu_worker_ms = post_cpu_busy_ns.saturating_sub(pre_cpu_busy_ns) as f64 / 1e6;
        let cpu_dispatches = post_cpu_dispatches.saturating_sub(pre_cpu_dispatches);
        let nvme_io_ms = post_nvme_busy_ns.saturating_sub(pre_nvme_busy_ns) as f64 / 1e6;
        let nvme_unique_sectors = total_nvme_sectors.saturating_sub(pre_nvme_sectors);
        let nvme_bytes = total_nvme_bytes.saturating_sub(pre_nvme_bytes);
        let nvme_gbps = if nvme_io_ms > 0.0 { (nvme_bytes as f64) / (nvme_io_ms * 1e6) } else { 0.0 };
        let vram_vmm_mib = self.memory.vram_vmm_active_bytes() as f64 / (1024.0 * 1024.0);
        let rss_hwm_mib = kern_edge_mem::read_proc_mem_status().peak_rss_bytes as f64 / (1024.0 * 1024.0);

        self.stats.last_step_us = elapsed_us;
        self.stats.last_telemetry = StepTelemetry {
            step_wall_ms,
            gpu_compute_ms,
            pcie_transfer_ms,
            pcie_bytes,
            pcie_gbps,
            cpu_worker_ms,
            cpu_dispatches,
            nvme_io_ms,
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

    /// Snaps `update_node` vars that declare discrete `buckets` via [`VarSpec::snap_bucket`] so
    /// CUDA Graph node updates and eager launches observe identical bucketized ceilings.
    fn normalize_vars(&self, vars: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
        normalize_vars_for_manifest(self.verified.manifest(), vars)
    }

    fn bucket_key(&self, program_name: &str, vars: &BTreeMap<String, u64>) -> (String, Vec<(String, u64)>) {
        let mut key_vars = Vec::new();
        for (vname, vspec) in &self.verified.manifest().vars {
            if vspec.graph_mode == GraphMode::Bucket {
                let val = vars.get(vname).copied().unwrap_or(1);
                key_vars.push((vname.clone(), val));
            }
        }
        (program_name.to_string(), key_vars)
    }

    fn extract_update_vars(&self, vars: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for (vname, vspec) in &self.verified.manifest().vars {
            if vspec.graph_mode == GraphMode::UpdateNode {
                let raw = vars.get(vname).copied().unwrap_or(0);
                let val = if vspec.buckets.is_empty() { raw } else { vspec.snap_bucket(raw) };
                out.insert(vname.clone(), val);
            }
        }
        out
    }

    fn is_safe_prewarm_output_arg(&self, call: &Call, bl: &BuiltinLaunch) -> bool {
        let call_arg = match bl.args.as_ref().and_then(|a| a.get(2)) {
            Some(LaunchArg::Scratch { .. }) => return true,
            Some(LaunchArg::Param { param }) => call.args.get(*param),
            Some(_) => return false,
            None => call.args.get(2),
        };
        match call_arg {
            Some(CallArg::Buf { buf, .. }) => matches!(
                self.verified.manifest().buffers.get(buf).map(|b| b.kind),
                Some(BufferKind::Workspace | BufferKind::Output)
            ),
            _ => false,
        }
    }

    /// Pre-warms cuBLASLt contexts, algorithm heuristics, lazy-loaded cuBLASLt kernels, and
    /// dynamic shared-memory opt-ins for all active launches in `prog` on an idle GPU with
    /// ZERO armed workers (preventing `libcuda.so.1` context `pthread_rwlock` lock inversion
    /// against concurrent `dma` worker `cuMemcpyHtoDAsync_v2` calls during eager `prefill`).
    ///
    /// When a cuBLASLt GEMM targets a `State` or `Carry` buffer, redirects the warmup write
    /// (`beta = 0.0`) into a temporary device scratch buffer so live persistent state is never
    /// clobbered while still warming the kernel and heuristic cache.
    fn prewarm_program_cuda_state(
        &mut self,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        let mut touched_lanes: BTreeSet<usize> = BTreeSet::new();
        let mut prewarm_scratch = PrewarmScratchGuard::new(self.ctx.driver());

        for call in &prog.calls {
            let op = self
                .verified
                .manifest()
                .ops
                .get(&call.op)
                .ok_or_else(|| ExecError::InvalidArg(format!("unknown op `{}`", call.op)))?
                .clone();

            for launch in &op.implementation.launches {
                let when = match launch {
                    Launch::Module(m) => m.when.as_ref(),
                    Launch::Builtin(b) => b.when.as_ref(),
                };
                if let Some(w) = when {
                    let val = vars.get(&w.var).copied().unwrap_or(0);
                    if !w.holds(val) {
                        continue;
                    }
                }

                match launch {
                    Launch::Module(ml) => self.prewarm_cubin_shared_mem(ml, vars)?,
                    Launch::Builtin(bl) if bl.entry.starts_with("extern:cublaslt_") => {
                        self.prewarm_cublaslt_launch(call, &op, bl, vars, &mut touched_lanes, &mut prewarm_scratch)?;
                    }
                    Launch::Builtin(_) => {}
                }
            }
        }

        for lane in touched_lanes {
            // SAFETY: `self.lanes[lane].stream` is a valid stream on the bound CUDA context.
            let rc = unsafe { (self.ctx.driver().cuStreamSynchronize)(self.lanes[lane].stream) };
            self.ctx.driver().check(rc, "cuStreamSynchronize(prewarm)")?;
        }
        prewarm_scratch.streams.clear();
        Ok(())
    }

    fn prewarm_cubin_shared_mem(&mut self, ml: &ModuleLaunch, vars: &BTreeMap<String, u64>) -> Result<(), ExecError> {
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
            let func = self.modules.get_cubin_func(&ml.module, &ml.entry)?;
            // SAFETY: `func` was retrieved from loaded module `ml.module` on the active context.
            unsafe {
                self.modules.ensure_cubin_shared_mem(&ml.module, func, smem)?;
            }
        }
        Ok(())
    }

    fn prewarm_cublaslt_launch(
        &mut self,
        call: &Call,
        op: &OpSpec,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
        touched_lanes: &mut BTreeSet<usize>,
        prewarm_scratch: &mut PrewarmScratchGuard,
    ) -> Result<(), ExecError> {
        let lane = call.lane as usize;
        let args = self.resolve_builtin_args(call, op, bl, vars)?;
        let safe_output = self.is_safe_prewarm_output_arg(call, bl);
        let stream = self.lanes[lane].stream;
        let cublas = self.lanes[lane].ensure_cublas()?;
        let pinned_id = bl.algo.as_ref().map(|a| a.id);
        let f32_out = bl.entry.contains("_f32");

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
                    pinned_id,
                };
                if cublas.is_warmed(key) {
                    return Ok(());
                }
                let Some((warm_c, warm_m, warm_ldc)) =
                    prewarm_scratch.resolve_output(safe_output, g.c, g.m, g.n, g.ldc, f32_out)?
                else {
                    return Ok(());
                };
                if touched_lanes.insert(lane) {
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
                        0.0,
                        bl.algo.as_ref(),
                    )?;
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
                    pinned_id,
                };
                if cublas.is_warmed(key) {
                    return Ok(());
                }
                let Some((warm_c, warm_m, warm_ldc)) =
                    prewarm_scratch.resolve_output(safe_output, g.c, g.m, g.n, g.ldc, f32_out)?
                else {
                    return Ok(());
                };
                if touched_lanes.insert(lane) {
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
                        0.0,
                        bl.algo.as_ref(),
                    )?;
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
        update_vars: &BTreeMap<String, u64>,
    ) -> Result<CapturedGraph, ExecError> {
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;

        // Ensure cuBLASLt contexts exist on every lane that uses extern:cublaslt_* BEFORE capture!
        for call in &prog.calls {
            let op = &self.verified.manifest().ops[&call.op];
            if op.implementation.launches.iter().any(|l| l.entry().starts_with("extern:cublaslt_")) {
                let _ = self.lanes[call.lane as usize].ensure_cublas()?;
            }
        }

        // Pre-create events outside capture (creating events inside capture is unnecessary overhead).
        let events = ProgramEvents::create(drv, prog)?;

        // SAFETY: `stream0` is a valid non-capturing stream on the bound CUDA context.
        let rc = unsafe { (drv.cuStreamBeginCapture_v2)(stream0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        drv.check(rc, "cuStreamBeginCapture_v2")?;

        let mut updatable = Vec::new();
        let mut when_guards = Vec::new();
        let record_res = (|| -> Result<(), ExecError> {
            // Fork lane 0 -> all used side lanes so every side lane joins lane 0's capture!
            if !events.used_side_lanes.is_empty() {
                // SAFETY: `events.fork_ev` and `stream0` are valid handles on the bound CUDA context.
                let rc = unsafe { (drv.cuEventRecord)(events.fork_ev, stream0) };
                drv.check(rc, "cuEventRecord(fork)")?;
                for &lane in &events.used_side_lanes {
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
                        let ev = events.call_events[&dep_idx];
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

                self.issue_call(call, vars, true, tracker.as_mut())?;

                if let Some(&ev) = events.call_events.get(&cidx) {
                    // SAFETY: `ev` and `stream` are valid handles on this context.
                    let rc = unsafe { (drv.cuEventRecord)(ev, stream) };
                    drv.check(rc, "cuEventRecord(call)")?;
                }
            }

            // Join all side lanes back into lane 0 before cuStreamEndCapture!
            for &lane in &events.used_side_lanes {
                let ev = events.join_events[&lane];
                // SAFETY: `ev` and `self.lanes[lane].stream` are valid handles on this context.
                let rc = unsafe { (drv.cuEventRecord)(ev, self.lanes[lane].stream) };
                drv.check(rc, "cuEventRecord(join)")?;
                // SAFETY: `stream0` and `ev` are valid handles on this context.
                let rc = unsafe { (drv.cuStreamWaitEvent)(stream0, ev, 0) };
                drv.check(rc, "cuStreamWaitEvent(join)")?;
            }
            Ok(())
        })();

        // Always end capture so the stream is never left poisoned.
        let mut graph: CUgraph = std::ptr::null_mut();
        // SAFETY: `stream0` is currently capturing; `graph` receives the resulting `CUgraph`.
        let end_rc = unsafe { (drv.cuStreamEndCapture)(stream0, &mut graph) };

        drop(events);

        if let Err(e) = record_res {
            if !graph.is_null() {
                // SAFETY: `graph` was produced by `cuStreamEndCapture` and is being cleaned up on error.
                unsafe {
                    let _ = (drv.cuGraphDestroy)(graph);
                }
            }
            return Err(e);
        }
        drv.check(end_rc, "cuStreamEndCapture")?;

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

        Ok(CapturedGraph { drv, graph, exec, updatable, when_guards, last_update_vars: Some(update_vars.clone()) })
    }

    /// Updates `update_on` kernel nodes in-place via `cuGraphExecKernelNodeSetParams_v2`
    /// without recapturing the graph!
    fn update_graph_nodes_if_needed(
        &mut self,
        bucket_key: &(String, Vec<(String, u64)>),
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
        update_vars: &BTreeMap<String, u64>,
    ) -> Result<(), ExecError> {
        let needs_update = {
            let cg = &self.graphs[bucket_key];
            (!cg.updatable.is_empty() || !cg.when_guards.is_empty())
                && cg.last_update_vars.as_ref() != Some(update_vars)
        };
        if !needs_update {
            return Ok(());
        }

        let drv = self.ctx.driver();
        let mut updates_to_apply: Vec<(CUgraphExec, CUgraphNode, String, CUDA_KERNEL_NODE_PARAMS, Vec<Vec<u8>>)> =
            Vec::new();

        {
            let cg = &self.graphs[bucket_key];
            // Reject any `when` guard truth-value transition on `update_on` calls (would require topology recapture).
            check_when_guards_unchanged(self.verified.manifest(), prog, &cg.when_guards, vars)?;

            let exec = cg.exec;
            for node_info in &cg.updatable {
                let call = &prog.calls[node_info.call_idx];
                let op = &self.verified.manifest().ops[&call.op];
                let launch = &op.implementation.launches[node_info.launch_idx];
                let Launch::Module(ml) = launch else {
                    return Err(ExecError::GraphCapture(format!(
                        "update_on call[{}] `{}` launch[{}]: non-module launch cannot be updated in-place",
                        node_info.call_idx, call.op, node_info.launch_idx
                    )));
                };
                let (grid, smem, storage) = self.prepare_cubin_launch_params(&call.op, op, call, ml, vars)?;
                let params = CUDA_KERNEL_NODE_PARAMS {
                    func: node_info.func,
                    gridDimX: grid[0],
                    gridDimY: grid[1],
                    gridDimZ: grid[2],
                    blockDimX: node_info.block[0],
                    blockDimY: node_info.block[1],
                    blockDimZ: node_info.block[2],
                    sharedMemBytes: smem,
                    kernelParams: std::ptr::null_mut(),
                    extra: std::ptr::null_mut(),
                    kern: std::ptr::null_mut(),
                    ctx: std::ptr::null_mut(),
                };
                updates_to_apply.push((exec, node_info.graph_node, node_info.module.clone(), params, storage));
            }
        }

        // Clear cached update vars BEFORE mutating graph nodes so any partial failure forces re-sync.
        if let Some(cg) = self.graphs.get_mut(bucket_key) {
            cg.last_update_vars = None;
        }

        for (exec, graph_node, module, mut params, mut storage) in updates_to_apply {
            // Ensure dynamic shared memory opt-in attribute covers updated `sharedMemBytes`.
            // SAFETY: `params.func` was resolved from `module` during capture on the bound context.
            unsafe {
                self.modules.ensure_cubin_shared_mem(&module, params.func, params.sharedMemBytes)?;
            }
            let mut ptrs: Vec<*mut c_void> = storage.iter_mut().map(|b| b.as_mut_ptr() as *mut c_void).collect();
            params.kernelParams = ptrs.as_mut_ptr();
            // SAFETY: `exec` and `graph_node` are live handles from the same `CapturedGraph`, and `ptrs` points into live `storage` for the duration of the call.
            let rc = unsafe { (drv.cuGraphExecKernelNodeSetParams_v2)(exec, graph_node, &params) };
            drv.check(rc, "cuGraphExecKernelNodeSetParams_v2")?;
            self.stats.node_updates += 1;
        }

        if let Some(cg) = self.graphs.get_mut(bucket_key) {
            cg.last_update_vars = Some(update_vars.clone());
        }
        Ok(())
    }

    fn issue_program_eager(
        &mut self,
        prog: &ProgramSpec,
        vars: &BTreeMap<String, u64>,
        eager_hook: &mut Option<EagerHook<'_>>,
    ) -> Result<(), ExecError> {
        let drv = self.ctx.driver();
        let stream0 = self.lanes[0].stream;
        let events = ProgramEvents::create(drv, prog)?;

        let res = (|| -> Result<(), ExecError> {
            if !events.used_side_lanes.is_empty() {
                // SAFETY: `events.fork_ev` and `stream0` are valid handles on this context.
                let rc = unsafe { (drv.cuEventRecord)(events.fork_ev, stream0) };
                drv.check(rc, "cuEventRecord(fork)")?;
                for &lane in &events.used_side_lanes {
                    // SAFETY: `self.lanes[lane].stream` and `events.fork_ev` are valid handles on this context.
                    let rc = unsafe { (drv.cuStreamWaitEvent)(self.lanes[lane].stream, events.fork_ev, 0) };
                    drv.check(rc, "cuStreamWaitEvent(fork)")?;
                }
            }

            for (cidx, call) in prog.calls.iter().enumerate() {
                let lane = call.lane as usize;
                let stream = self.lanes[lane].stream;

                for &dep_idx in &call.after {
                    let dep_lane = prog.calls[dep_idx].lane as usize;
                    if dep_lane != lane {
                        let ev = events.call_events[&dep_idx];
                        // SAFETY: `stream` and `ev` are valid handles on this context.
                        let rc = unsafe { (drv.cuStreamWaitEvent)(stream, ev, 0) };
                        drv.check(rc, "cuStreamWaitEvent(after)")?;
                    }
                }

                self.issue_call(call, vars, false, None)?;

                if let Some(&ev) = events.call_events.get(&cidx) {
                    // SAFETY: `ev` and `stream` are valid handles on this context.
                    let rc = unsafe { (drv.cuEventRecord)(ev, stream) };
                    drv.check(rc, "cuEventRecord(call)")?;
                }

                if let Some(hook) = eager_hook.as_deref_mut() {
                    // Synchronize lane 0 and all active side lanes before invoking the hook so
                    // multi-lane buffer snapshots and writes are never racy.
                    // SAFETY: `stream0` and every `self.lanes[side_lane].stream` are live streams.
                    let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
                    drv.check(rc, "cuStreamSynchronize(hook lane 0)")?;
                    for &side_lane in &events.used_side_lanes {
                        // SAFETY: `self.lanes[side_lane].stream` is a live stream on this context.
                        let rc = unsafe { (drv.cuStreamSynchronize)(self.lanes[side_lane].stream) };
                        drv.check(rc, &format!("cuStreamSynchronize(hook lane {side_lane})"))?;
                    }
                    let label = call.label.as_deref().unwrap_or(&call.op);
                    hook(cidx, label, &mut self.memory)?;
                }
            }

            for &lane in &events.used_side_lanes {
                let ev = events.join_events[&lane];
                // SAFETY: `ev` and `self.lanes[lane].stream` are valid handles on this context.
                let rc = unsafe { (drv.cuEventRecord)(ev, self.lanes[lane].stream) };
                drv.check(rc, "cuEventRecord(join)")?;
                // SAFETY: `stream0` and `ev` are valid handles on this context.
                let rc = unsafe { (drv.cuStreamWaitEvent)(stream0, ev, 0) };
                drv.check(rc, "cuStreamWaitEvent(join)")?;
            }
            // Wait for stream0 (and all joined side lanes) to finish BEFORE destroying events so
            // cuEventDestroy_v2 never races with active GPU or DMA worker work.
            // SAFETY: `stream0` is a valid stream on this context.
            let rc = unsafe { (drv.cuStreamSynchronize)(stream0) };
            drv.check(rc, "cuStreamSynchronize(eager)")?;
            Ok(())
        })();

        if res.is_err() {
            // Drain all active streams before destroying program events on error.
            // SAFETY: `stream0` and all `used_side_lanes` streams are valid handles on this context.
            unsafe {
                let _ = (drv.cuStreamSynchronize)(stream0);
                for &side_lane in &events.used_side_lanes {
                    let _ = (drv.cuStreamSynchronize)(self.lanes[side_lane].stream);
                }
            }
        }
        drop(events);
        res
    }

    /// Issues all active launches of one `Call` onto its lane stream.
    fn issue_call(
        &mut self,
        call: &Call,
        vars: &BTreeMap<String, u64>,
        capturing: bool,
        mut update_tracker: Option<&mut GraphUpdateTracker<'_>>,
    ) -> Result<(), ExecError> {
        let op = self
            .verified
            .manifest()
            .ops
            .get(&call.op)
            .ok_or_else(|| ExecError::InvalidArg(format!("unknown op `{}`", call.op)))?
            .clone();

        let drv = self.ctx.driver();
        let lane = call.lane as usize;
        let stream = self.lanes[lane].stream;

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
                            let func = self.modules.get_cubin_func(&ml.module, &ml.entry)?;
                            // SAFETY: `func` was retrieved from loaded module `ml.module` on the active context.
                            unsafe {
                                self.modules.ensure_cubin_shared_mem(&ml.module, func, smem)?;
                            }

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
                            // SAFETY: `func` ABI was verified by `ModuleRegistry::load_and_verify` and `ptrs` points into live `storage`.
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
                                tracker.updatable.push(UpdatableNode {
                                    call_idx: tracker.call_idx,
                                    launch_idx: lidx,
                                    graph_node: node,
                                    module: ml.module.clone(),
                                    func,
                                    block,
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
                            self.issue_direct_cpu_call(&op, call, ml, vars, stream)?;
                        }
                        other => {
                            return Err(ExecError::Module(format!("unsupported module target `{other}` on CUDA host")));
                        }
                    }
                }
                Launch::Builtin(bl) => {
                    if let Some(ref tracker) = update_tracker {
                        return Err(ExecError::GraphCapture(format!(
                            "update_on call[{}] `{}` launch[{lidx}] (`{}`): in-place update_node is unsupported on builtin launches; use graph_mode = \"bucket\"",
                            tracker.call_idx, call.op, bl.entry
                        )));
                    }
                    if bl.entry.starts_with("memop:") {
                        self.issue_memop(&op, call, bl, vars, stream)?;
                    } else if bl.entry.starts_with("extern:") {
                        self.issue_extern(&op, call, bl, vars, lane, capturing)?;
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
        let env = EvalEnv { constants: &self.verified.manifest().constants, vars, calib: &self.resolved_calib };
        let grid = if let Some(g) = &ml.grid {
            let mut out = [1u32; 3];
            for (i, expr) in g.iter().enumerate() {
                let val = expr.eval(&env).map_err(|e| ExecError::InvalidArg(format!("grid[{i}]: {e}")))?;
                out[i] = u32::try_from(val)
                    .map_err(|_| ExecError::InvalidArg(format!("grid[{i}] value {val} exceeds u32::MAX")))?;
            }
            out
        } else {
            [1, 1, 1]
        };
        let smem = if let Some(sm) = &ml.shared_mem {
            let val = sm.eval(&env).map_err(|e| ExecError::InvalidArg(format!("shared_mem: {e}")))?;
            u32::try_from(val).map_err(|_| ExecError::InvalidArg(format!("shared_mem value {val} exceeds u32::MAX")))?
        } else {
            0
        };

        let call_rvals = self.resolve_call_args(&call.args, &op.params, &env)?;
        let storage = if let Some(largs) = &ml.args {
            let mut out = Vec::with_capacity(largs.len());
            for (idx, larg) in largs.iter().enumerate() {
                let param_ty = ml.params.as_ref().and_then(|ps| ps.get(idx));
                let bytes = self.materialize_launch_arg(op_name, op, larg, param_ty, &call_rvals, &env, false)?;
                out.push(bytes);
            }
            out
        } else {
            let mut out = Vec::with_capacity(call_rvals.len());
            for (rval, ptype) in call_rvals.iter().zip(&op.params) {
                let w = ptype.size_bytes() as usize;
                let mut buf = vec![0u8; w];
                rval.write_bytes(w, false, &mut buf)?;
                out.push(buf);
            }
            out
        };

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
            largs.iter().map(|la| self.resolve_scalar_or_ptr_launch_arg(&call.op, la, &call_rvals, &env)).collect()
        } else {
            Ok(call_rvals)
        }
    }

    fn issue_memop(
        &self,
        op: &OpSpec,
        call: &Call,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
        stream: CUstream,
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
        let drv = self.ctx.driver();

        // CRITICAL: Always use `_v2` MemOp symbols with `CUdeviceptr`, NEVER `FLUSH`!
        // SAFETY: `stream` is valid and `dev_ptr` points to a mapped coherent mailbox word verified by manifest rules.
        let rc = unsafe {
            match bl.entry.as_str() {
                "memop:wait_u64_ge" => (drv.cuStreamWaitValue64_v2)(stream, dev_ptr, val, CU_STREAM_WAIT_VALUE_GEQ),
                "memop:wait_u64_eq" => (drv.cuStreamWaitValue64_v2)(stream, dev_ptr, val, CU_STREAM_WAIT_VALUE_EQ),
                "memop:wait_u32_ge" => {
                    (drv.cuStreamWaitValue32_v2)(stream, dev_ptr, val as u32, CU_STREAM_WAIT_VALUE_GEQ)
                }
                "memop:wait_u32_eq" => {
                    (drv.cuStreamWaitValue32_v2)(stream, dev_ptr, val as u32, CU_STREAM_WAIT_VALUE_EQ)
                }
                "memop:write_u64" => (drv.cuStreamWriteValue64_v2)(stream, dev_ptr, val, CU_STREAM_WRITE_VALUE_DEFAULT),
                "memop:write_u32" => {
                    (drv.cuStreamWriteValue32_v2)(stream, dev_ptr, val as u32, CU_STREAM_WRITE_VALUE_DEFAULT)
                }
                other => {
                    return Err(ExecError::InvalidArg(format!("unsupported memop `{other}`")));
                }
            }
        };
        drv.check(rc, &bl.entry).map_err(ExecError::from)
    }

    fn issue_extern(
        &mut self,
        op: &OpSpec,
        call: &Call,
        bl: &BuiltinLaunch,
        vars: &BTreeMap<String, u64>,
        lane: usize,
        capturing: bool,
    ) -> Result<(), ExecError> {
        let args = self.resolve_builtin_args(call, op, bl, vars)?;
        if bl.entry == "extern:dma_gather_2d" {
            let stream = self.lanes[lane].stream;
            return self.issue_extern_dma_gather_2d(&args, stream, capturing);
        }
        self.issue_extern_cublaslt(bl, &args, lane)
    }

    fn issue_extern_dma_gather_2d(&self, args: &[RVal], stream: CUstream, capturing: bool) -> Result<(), ExecError> {
        let drv = self.ctx.driver();
        let (s_dev, s_host, s_bytes) = match args.first().copied() {
            Some(RVal::Ptr { dev_ptr, host_ptr, bytes }) => (dev_ptr, host_ptr, bytes),
            other => {
                return Err(ExecError::InvalidArg(format!("extern:dma_gather_2d arg0 must be ptr, got {other:?}")));
            }
        };
        let (d_dev, d_host, d_bytes) = match args.get(1).copied() {
            Some(RVal::Ptr { dev_ptr, host_ptr, bytes }) => (dev_ptr, host_ptr, bytes),
            other => {
                return Err(ExecError::InvalidArg(format!("extern:dma_gather_2d arg1 must be ptr, got {other:?}")));
            }
        };
        if s_host.is_none() && s_dev == 0 {
            return Err(ExecError::InvalidArg("extern:dma_gather_2d src device pointer is null".into()));
        }
        if d_host.is_none() && d_dev == 0 {
            return Err(ExecError::InvalidArg("extern:dma_gather_2d dst device pointer is null".into()));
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

    fn issue_extern_cublaslt(&mut self, bl: &BuiltinLaunch, args: &[RVal], lane: usize) -> Result<(), ExecError> {
        let stream = self.lanes[lane].stream;
        let cublas = self.lanes[lane].ensure_cublas()?;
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
        let num_threads = self
            .cpu_threads_override
            .or_else(|| {
                calib_name_for_role(self.verified.manifest(), self.protocol.as_ref(), CalibRole::CpuWorkers)
                    .and_then(|cname| self.resolved_calib.get(cname))
                    .and_then(|c| c.as_u64())
                    .map(|v| v as usize)
            })
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .max(1);
        if self.direct_cpu_pool.as_ref().is_none_or(|p| p.num_workers() as usize != num_threads) {
            self.direct_cpu_pool =
                Some(CpuThreadPool::new(num_threads, NumaPolicy::GpuLocal, self.gpu_numa_node, 4096)?);
        }
        let pool = self.direct_cpu_pool.as_ref().expect("direct_cpu_pool initialized");
        let ctx = pool.make_ctx(self.step_counter, 0);
        // SAFETY: `op_fn` was ABI-verified by `ModuleRegistry` and `pack_buf` is 8-byte aligned.
        let rc = unsafe { op_fn(pack_buf.as_ptr(), pack_buf.len() as u32, &ctx) };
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

    fn resolve_scalar_or_ptr_launch_arg(
        &self,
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
                let sc = self
                    .op_scratches
                    .get(&(op_name.to_string(), scratch.clone()))
                    .ok_or_else(|| ExecError::InvalidArg(format!("op `{op_name}`: unknown scratch `{scratch}`")))?;
                Ok(RVal::Ptr { dev_ptr: sc.dev_ptr, host_ptr: sc.host_ptr, bytes: sc.bytes })
            }
            LaunchArg::Var { var } => {
                let v =
                    env.vars.get(var).copied().ok_or_else(|| ExecError::InvalidArg(format!("unknown var `{var}`")))?;
                Ok(RVal::U64(v))
            }
            LaunchArg::Calib { calib } => resolve_const_rval(
                env.calib
                    .get(calib)
                    .copied()
                    .ok_or_else(|| ExecError::InvalidArg(format!("unknown calib `{calib}`")))?,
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
    fn materialize_launch_arg(
        &self,
        op_name: &str,
        op: &OpSpec,
        larg: &LaunchArg,
        param_ty: Option<&ParamType>,
        call_rvals: &[RVal],
        env: &EvalEnv<'_>,
        use_host_ptr: bool,
    ) -> Result<Vec<u8>, ExecError> {
        if let LaunchArg::Pack { pack } = larg {
            return self.materialize_pack(op_name, op, pack, call_rvals, env, use_host_ptr);
        }
        let rval = self.resolve_scalar_or_ptr_launch_arg(op_name, larg, call_rvals, env)?;
        let width = if let Some(pt) = param_ty {
            pt.size_bytes() as usize
        } else {
            let manifest = self.verified.manifest();
            match larg {
                LaunchArg::Param { param } => op.params.get(*param).map(|p| p.size_bytes() as usize).unwrap_or(8),
                LaunchArg::Scratch { .. } | LaunchArg::I64 { .. } | LaunchArg::U64 { .. } => 8,
                LaunchArg::U8 { .. } | LaunchArg::I8 { .. } => 1,
                LaunchArg::Calib { calib } => manifest.calib.get(calib).map(|c| c.dtype.bytes() as usize).unwrap_or(4),
                LaunchArg::Var { var } => {
                    if manifest.vars.get(var).is_some_and(|v| v.max > u32::MAX as u64) {
                        8
                    } else {
                        4
                    }
                }
                LaunchArg::Constant { .. } | LaunchArg::Expr { .. } => match rval {
                    RVal::U64(v) if v > u32::MAX as u64 => 8,
                    RVal::I64(v) if v < i32::MIN as i64 || v > i32::MAX as i64 => 8,
                    _ => 4,
                },
                _ => 4,
            }
        };
        let mut buf = vec![0u8; width];
        rval.write_bytes(width, use_host_ptr, &mut buf)?;
        Ok(buf)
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

struct PrewarmScratchGuard {
    drv: &'static CudaDriver,
    streams: Vec<CUstream>,
    allocs: Vec<u64>,
    cur_ptr: u64,
    cur_bytes: u64,
}

impl PrewarmScratchGuard {
    const MAX_PREWARM_SCRATCH_BYTES: u64 = 64 * 1024 * 1024;

    fn new(drv: &'static CudaDriver) -> Self {
        Self { drv, streams: Vec::new(), allocs: Vec::new(), cur_ptr: 0, cur_bytes: 0 }
    }

    fn ensure_bytes(&mut self, bytes: u64) -> Result<u64, ExecError> {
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
        self.cur_ptr = dptr;
        self.cur_bytes = req;
        Ok(dptr)
    }

    fn resolve_output(
        &mut self,
        safe_output: bool,
        c: u64,
        m: u64,
        n: u64,
        ldc: u64,
        f32_out: bool,
    ) -> Result<Option<(u64, u64, u64)>, ExecError> {
        if safe_output {
            return Ok(Some((c, m, ldc)));
        }
        let elem_bytes = if f32_out { 4u64 } else { 2u64 };
        let full_need = m.checked_mul(ldc).and_then(|e| e.checked_mul(elem_bytes));
        if let Some(nb) = full_need.filter(|&nb| nb <= Self::MAX_PREWARM_SCRATCH_BYTES) {
            Ok(Some((self.ensure_bytes(nb)?, m, ldc)))
        } else if let Some(small_nb) = n.checked_mul(elem_bytes).filter(|&nb| nb <= Self::MAX_PREWARM_SCRATCH_BYTES) {
            Ok(Some((self.ensure_bytes(small_nb)?, 1, n)))
        } else {
            Ok(None)
        }
    }
}

impl Drop for PrewarmScratchGuard {
    fn drop(&mut self) {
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

fn normalize_vars_for_manifest(manifest: &Manifest, vars: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
    let mut out = vars.clone();
    for (vname, vspec) in &manifest.vars {
        if vspec.graph_mode == GraphMode::UpdateNode && !vspec.buckets.is_empty() {
            let raw = out.get(vname).copied().unwrap_or(1);
            out.insert(vname.clone(), vspec.snap_bucket(raw));
        }
    }
    out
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
    let plan = PackPlan::from_pack_with_manifest(pack, &op.params, manifest)
        .map_err(|e| ExecError::InvalidArg(format!("op `{op_name}` pack plan error: {e}")))?;
    let mut img = vec![0u8; plan.size as usize];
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
                RVal::Ptr { dev_ptr: sc.dev_ptr, host_ptr: sc.host_ptr, bytes: sc.bytes }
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
        let dst = checked_pack_slice(&mut img, at, w)?;
        rval.write_bytes(w, use_host_ptr, dst)?;
    }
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
    call_events: BTreeMap<usize, CUevent>,
    join_events: BTreeMap<usize, CUevent>,
    used_side_lanes: Vec<usize>,
}

impl ProgramEvents {
    fn create(drv: &'static CudaDriver, prog: &ProgramSpec) -> Result<Self, ExecError> {
        let mut used_side = BTreeSet::new();
        let mut needs_event = BTreeSet::new();
        for call in &prog.calls {
            if call.lane > 0 {
                used_side.insert(call.lane as usize);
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
            used_side_lanes: used_side.iter().copied().collect(),
        };
        if !used_side.is_empty() {
            events.fork_ev = make_ev()?;
        }
        for dep in needs_event {
            events.call_events.insert(dep, make_ev()?);
        }
        for &lane in &used_side {
            events.join_events.insert(lane, make_ev()?);
        }
        Ok(events)
    }
}

impl Drop for ProgramEvents {
    fn drop(&mut self) {
        // SAFETY: All non-null event handles were created by `ProgramEvents::create` and callers
        // synchronize all active streams before dropping `ProgramEvents`.
        unsafe {
            if !self.fork_ev.is_null() {
                let _ = (self.drv.cuEventDestroy_v2)(self.fork_ev);
            }
            for &ev in self.call_events.values() {
                let _ = (self.drv.cuEventDestroy_v2)(ev);
            }
            for &ev in self.join_events.values() {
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

fn write_offload_policy_buffer(
    mem: &mut SharedExecMemory,
    bname: &str,
    dtype: DType,
    policy: [u32; 2],
) -> Result<(), ExecError> {
    let Some(addr) = mem.buffer(bname) else {
        return Ok(());
    };
    match dtype {
        DType::U32 => {
            let mut bytes = [0u8; 8];
            bytes[0..4].copy_from_slice(&policy[0].to_ne_bytes());
            bytes[4..8].copy_from_slice(&policy[1].to_ne_bytes());
            let n = (addr.bytes as usize).min(bytes.len());
            mem.copy_h2d(bname, &bytes[..n])
        }
        DType::U64 => {
            let mut bytes = [0u8; 16];
            bytes[0..8].copy_from_slice(&u64::from(policy[0]).to_ne_bytes());
            bytes[8..16].copy_from_slice(&u64::from(policy[1]).to_ne_bytes());
            let n = (addr.bytes as usize).min(bytes.len());
            mem.copy_h2d(bname, &bytes[..n])
        }
        other => Err(ExecError::InvalidArg(format!(
            "buffer `{bname}` has fill=offload_policy with unsupported dtype `{other}`"
        ))),
    }
}

fn resolve_const_rval(cv: ConstValue) -> Result<RVal, ExecError> {
    match cv {
        ConstValue::Uint(v) => Ok(RVal::U64(v)),
        ConstValue::Int(v) => Ok(RVal::I64(v)),
        ConstValue::Float(v) => Ok(RVal::F32(v as f32)),
    }
}

fn parse_arena_tier_name(s: &str) -> Option<ArenaTier> {
    match s {
        "vram_static" => Some(ArenaTier::VramStatic),
        "vram_vmm" => Some(ArenaTier::VramVmm),
        "host_pinned" => Some(ArenaTier::HostPinned),
        "host_mapped" => Some(ArenaTier::HostMapped),
        "nvme_direct" => Some(ArenaTier::NvmeDirect),
        _ => None,
    }
}

fn arena_matches_constraint(manifest: &Manifest, actual_arena: &str, req: &str) -> bool {
    if actual_arena == req {
        return true;
    }
    if let (Some(actual), Some(req_tier)) = (manifest.arenas.get(actual_arena), parse_arena_tier_name(req)) {
        return actual.tier() == req_tier;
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
            Ok(RVal::Ptr { dev_ptr, host_ptr, bytes: addr.bytes - *offset })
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
                Ok(RVal::Ptr { dev_ptr, host_ptr, bytes: st.backing_bytes - *offset })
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
                Ok(RVal::Ptr { dev_ptr, host_ptr: None, bytes: st.active_bytes.saturating_sub(*offset) })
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
) -> Result<DmaEndpoint, ExecError> {
    match warg {
        WorkerArg::Call(CallArg::Buf { buf, offset }) => {
            let addr = mem
                .buffer(buf)
                .ok_or_else(|| ExecError::Worker(format!("dma worker `{wname}` arg[{arg_idx}] unknown buf `{buf}`")))?;
            if *offset > addr.bytes {
                return Err(ExecError::Worker(format!(
                    "dma worker `{wname}` buf `{buf}` offset {offset} > {} B",
                    addr.bytes
                )));
            }
            let off_usize = usize::try_from(*offset).map_err(|_| {
                ExecError::Worker(format!("dma worker `{wname}` buf `{buf}` offset {offset} exceeds usize"))
            })?;
            // SAFETY: `*offset <= addr.bytes` was verified above, so `p.add(off_usize)` stays within allocation bounds.
            let host_ptr = addr.host_ptr.map(|p| unsafe { p.add(off_usize) } as usize);
            let dev_ptr = if addr.dev_ptr != 0 {
                addr.dev_ptr.checked_add(*offset).ok_or_else(|| {
                    ExecError::Worker(format!("dma worker `{wname}` buf `{buf}` dev_ptr + {offset} overflows u64"))
                })?
            } else {
                0
            };
            if host_ptr.is_none() && dev_ptr == 0 {
                return Err(ExecError::Worker(format!(
                    "dma worker `{wname}` arg[{arg_idx}] buf `{buf}` has neither host_ptr nor non-zero dev_ptr"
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
            })
        }
        WorkerArg::Call(CallArg::State { state, offset }) => {
            let st = mem.state(state).ok_or_else(|| {
                ExecError::Worker(format!("dma worker `{wname}` arg[{arg_idx}] unknown state `{state}`"))
            })?;
            if st.base_dev_ptr == 0 {
                return Err(ExecError::Worker(format!(
                    "dma worker `{wname}` arg[{arg_idx}] state `{state}` has null base_dev_ptr"
                )));
            }
            if *offset > st.reserved_bytes {
                return Err(ExecError::Worker(format!(
                    "dma worker `{wname}` state `{state}` offset {offset} > reserved_bytes {}",
                    st.reserved_bytes
                )));
            }
            let dev_ptr = st.base_dev_ptr.checked_add(*offset).ok_or_else(|| {
                ExecError::Worker(format!("dma worker `{wname}` state `{state}` base_dev_ptr + {offset} overflows u64"))
            })?;
            Ok(DmaEndpoint {
                name: state.clone(),
                is_state: true,
                is_host: false,
                host_ptr: None,
                dev_ptr,
                offset: *offset,
                base_bytes: st.active_bytes.saturating_sub(*offset),
            })
        }
        other => {
            Err(ExecError::Worker(format!("dma worker `{wname}` arg[{arg_idx}] must be buf or state, got {other:?}")))
        }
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
    let mut elems = 1u64;
    for dim in &spec.shape[1..] {
        let Ok(d) = dim.eval(env) else {
            return 0;
        };
        let Some(p) = elems.checked_mul(d) else {
            return 0;
        };
        elems = p;
    }
    elems.saturating_mul(spec.dtype.bytes()) as usize
}

#[allow(clippy::too_many_arguments)]
fn spawn_workers(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    resolved_calib: &BTreeMap<String, ConstValue>,
    gpu_numa_node: i32,
    cpu_threads_override: Option<usize>,
    ctx: &CudaContext,
    shared_mem: &SharedExecMemory,
    modules: &mut ModuleRegistry,
) -> Result<BTreeMap<String, WorkerReactor>, ExecError> {
    let mut out = BTreeMap::new();
    let max_vars: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
    let env = EvalEnv { constants: &manifest.constants, vars: &max_vars, calib: resolved_calib };
    let mem: &dyn ExecMemory = shared_mem;

    // Spawn CPU workers first so DMA/NVMe reactors pick dedicated unclaimed physical cores
    // and never contend with pinned CPU compute worker threads!
    let mut ordered_workers: Vec<(&String, &WorkerSpec)> = manifest.workers.iter().collect();
    ordered_workers.sort_by_key(|(_, ws)| match ws.device {
        WorkerDevice::Cpu => 0u8,
        WorkerDevice::Dma => 1u8,
        WorkerDevice::Nvme => 2u8,
    });
    let mut claimed_cpu_cores: BTreeSet<u32> = BTreeSet::new();
    let mut aux_slot: usize = 0;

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
                let Launch::Module(ml) =
                    op.implementation.launches.first().ok_or_else(|| {
                        ExecError::Worker(format!("worker `{wname}` op `{}` has no launch", wspec.op))
                    })?
                else {
                    return Err(ExecError::Worker(format!(
                        "cpu worker `{wname}` op `{}` must launch a cpu_cabi module",
                        wspec.op
                    )));
                };
                let op_fn = modules.get_cpu_op(&ml.module, &ml.entry)?;
                let pack_template = compile_worker_pack_template(manifest, resolved_calib, mem, wspec, op, ml)?;

                let num_workers = if let Some(forced) = cpu_threads_override {
                    forced
                } else {
                    match &wspec.threads {
                        Some(expr) => {
                            expr.eval(&env).map_err(|e| ExecError::Worker(format!("worker `{wname}` threads: {e}")))?
                                as usize
                        }
                        None => calib_name_for_role(manifest, protocol, CalibRole::CpuWorkers)
                            .and_then(|cname| resolved_calib.get(cname))
                            .and_then(|c| c.as_u64())
                            .map(|v| v as usize)
                            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
                    }
                };

                let reactor = CpuWorkerReactor::spawn(CpuWorkerConfig {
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
                    numa_policy: wspec.numa.unwrap_or(NumaPolicy::GpuLocal),
                    gpu_numa_node,
                    spin_budget: wspec.spin_budget.unwrap_or(32768),
                })?;
                claimed_cpu_cores.extend(reactor.pinned_cores().iter().copied());
                out.insert(wname.clone(), WorkerReactor::Cpu(reactor));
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
                let src = resolve_dma_endpoint(wname, 0, &wspec.args[0], mem)?;
                let dst = resolve_dma_endpoint(wname, 1, &wspec.args[1], mem)?;
                let plan_ep = resolve_dma_endpoint(wname, 2, &wspec.args[2], mem)?;
                let plan_host_ptr = plan_ep.host_ptr.ok_or_else(|| {
                    ExecError::Worker(format!(
                        "dma worker `{wname}` plan buf `{}` has no host_ptr (must be host_mapped/host_pinned)",
                        plan_ep.name
                    ))
                })?;

                let reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
                    name: wname.clone(),
                    drv: ctx.driver(),
                    cuda_ctx: ctx.raw_ctx() as usize,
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
                    pin_core: select_aux_reactor_core(gpu_numa_node, &claimed_cpu_cores, aux_slot),
                    spin_budget: wspec.spin_budget.unwrap_or(32768),
                })?;
                aux_slot += 1;
                out.insert(wname.clone(), WorkerReactor::Dma(reactor));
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
                let src_buf_name = match &wspec.args[0] {
                    WorkerArg::Call(CallArg::Buf { buf, .. }) => buf.clone(),
                    other => {
                        return Err(ExecError::Worker(format!(
                            "nvme worker `{wname}` arg[0] must be a source buffer, got {other:?}"
                        )));
                    }
                };
                let req_ep = resolve_dma_endpoint(wname, 1, &wspec.args[1], mem)?;
                let dst_ep = resolve_dma_endpoint(wname, 2, &wspec.args[2], mem)?;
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

                let reactor = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
                    name: wname.clone(),
                    memory: shared_mem.clone(),
                    src_buf_name,
                    req_host_ptr,
                    req_bytes: req_ep.base_bytes,
                    dst_host_ptr,
                    dst_bytes: dst_ep.base_bytes,
                    default_row_bytes,
                    queue_depth: wspec.queue_depth.unwrap_or(64),
                    cancelable: wspec.cancelable,
                    watch_host_ptr,
                    watch_mode: wspec.watch.mode,
                    clear_on_ack: wspec.watch.clear_on_ack,
                    signal_host_ptr,
                    signal_mode: wspec.signal.mode,
                    signal_value: wspec.signal.value,
                    pin_core: select_aux_reactor_core(gpu_numa_node, &claimed_cpu_cores, aux_slot),
                    spin_budget: wspec.spin_budget.unwrap_or(32768),
                })?;
                aux_slot += 1;
                out.insert(wname.clone(), WorkerReactor::Nvme(reactor));
            }
        }
    }
    Ok(out)
}

fn allocate_op_scratches(
    drv: &'static CudaDriver,
    manifest: &Manifest,
    resolved_calib: &BTreeMap<String, ConstValue>,
    gpu_numa_node: i32,
) -> Result<BTreeMap<(String, String), OwnedScratch>, ExecError> {
    let mut out = BTreeMap::new();
    let max_vars: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
    let env = EvalEnv { constants: &manifest.constants, vars: &max_vars, calib: resolved_calib };
    let gpu_numa_opt = (gpu_numa_node >= 0).then_some(gpu_numa_node as u32);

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
            let mut elems = 1u64;
            for d in &sspec.shape {
                let dim = d
                    .eval(&env)
                    .map_err(|e| ExecError::InvalidArg(format!("op `{op_name}` scratch `{sname}` dim: {e}")))?;
                elems = elems
                    .checked_mul(dim)
                    .ok_or_else(|| ExecError::InvalidArg(format!("op `{op_name}` scratch `{sname}` overflow")))?;
            }
            let bytes = elems
                .checked_mul(sspec.dtype.bytes())
                .ok_or_else(|| ExecError::InvalidArg(format!("op `{op_name}` scratch `{sname}` byte overflow")))?
                .max(256);
            let bytes_usize = usize::try_from(bytes).map_err(|_| {
                ExecError::InvalidArg(format!("op `{op_name}` scratch `{sname}` size {bytes} exceeds usize"))
            })?;

            match arena_spec {
                None | Some((_, Arena::VramStatic {} | Arena::VramVmm { .. })) => {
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
                    out.insert(
                        (op_name.clone(), sname.clone()),
                        OwnedScratch { drv, dev_ptr, host_ptr: None, mapped_len: 0, bytes },
                    );
                }
                Some((_, Arena::HostPinned { numa, .. } | Arena::HostMapped { numa, .. })) => {
                    let mapped_len = kern_edge_mem::os::page_align_up(bytes_usize).ok_or_else(|| {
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
                        OwnedScratch { drv, dev_ptr, host_ptr: Some(host_ptr), mapped_len, bytes },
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

fn filter_init_program_for_reset(pspec: &ProgramSpec, preserve_expert_cache: bool) -> ProgramSpec {
    let mut old_to_new = BTreeMap::new();
    let mut new_calls = Vec::new();
    for (old_idx, call) in pspec.calls.iter().enumerate() {
        if preserve_expert_cache && call.preserve_on_reset {
            continue;
        }
        let new_idx = new_calls.len();
        old_to_new.insert(old_idx, new_idx);
        let mut cloned = call.clone();
        cloned.after = call.after.iter().filter_map(|dep| old_to_new.get(dep).copied()).collect();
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
            None => 0,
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
    use kern_edge_manifest::verify;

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
        let ptr_both = RVal::Ptr { dev_ptr: 0xDEAD_BEEF_1234_5678, host_ptr: Some(hp), bytes: 64 };
        ptr_both.write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), 0xDEAD_BEEF_1234_5678);
        ptr_both.write_bytes(8, true, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), hp as u64);
        assert!(ptr_both.write_bytes(4, false, &mut buf[..4]).is_err());
        assert!(ptr_both.write_bytes(4, true, &mut buf[..4]).is_err());
        assert!(ptr_both.write_bytes(1, false, &mut buf[..1]).is_err());

        let ptr_dev_only = RVal::Ptr { dev_ptr: 0x1000, host_ptr: None, bytes: 64 };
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
        let rvals = [RVal::Ptr { dev_ptr: 0x0000_7FFF_1122_3344, host_ptr: None, bytes: 64 }];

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
        let norm = normalize_vars_for_manifest(&m, &vars);
        assert_eq!(norm.get("tokens"), Some(&5), "Bucket var must not be altered by normalize_vars");
        assert_eq!(norm.get("max_ctx"), Some(&4096), "UpdateNode var with buckets must snap to ceiling");
        assert_eq!(norm.get("raw_dyn"), Some(&77), "Unbucketed UpdateNode var must keep exact value");

        // Missing bucketed UpdateNode var defaults to snap_bucket(1).
        let empty_norm = normalize_vars_for_manifest(&m, &BTreeMap::new());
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
            Some(ParamType::State { dir: kern_edge_manifest::Dir::InOut, arena: Some("elastic".to_string()) }),
            Some(ParamType::State { dir: kern_edge_manifest::Dir::InOut, arena: Some("vram_vmm".to_string()) }),
            Some(ParamType::State { dir: kern_edge_manifest::Dir::InOut, arena: None }),
            None,
        ] {
            let rv = resolve_one_call_arg(&m, &mem, &arg, ptype.as_ref(), &env).expect("resolve primary state");
            match rv {
                RVal::Ptr { dev_ptr, host_ptr, bytes } => {
                    assert_eq!(dev_ptr, 0x1000_0000 + 256);
                    assert!(host_ptr.is_none(), "primary VRAM state must NEVER leak backing_host_ptr for {ptype:?}");
                    assert_eq!(bytes, 4096 - 256);
                }
                other => panic!("expected Ptr, got {other:?}"),
            }
        }

        // 2. Backing arena matched by exact name (`state@ram_pool`) AND by tier (`state@host_pinned`).
        for req in ["ram_pool", "host_pinned"] {
            let ptype = ParamType::State { dir: kern_edge_manifest::Dir::InOut, arena: Some(req.to_string()) };
            let rv = resolve_one_call_arg(&m, &mem, &arg, Some(&ptype), &env).expect("resolve backing state");
            match rv {
                RVal::Ptr { dev_ptr, host_ptr, bytes } => {
                    assert_eq!(dev_ptr, 0x3000_0000 + 256);
                    assert_eq!(host_ptr, Some(backing_ptr.wrapping_add(256)));
                    assert_eq!(bytes, 2048 - 256);
                }
                other => panic!("expected Ptr, got {other:?}"),
            }
        }

        // 3. Selecting backing arena when `backing_host_ptr` is None must fail closed.
        mem.states.get_mut("kv_cache").unwrap().backing_host_ptr = None;
        let ptype = ParamType::State { dir: kern_edge_manifest::Dir::InOut, arena: Some("host_pinned".to_string()) };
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
        let buf_arg = WorkerArg::Call(CallArg::Buf { buf: "ssd_buf".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 0, &buf_arg, &mem).is_err());
        let st_arg = WorkerArg::Call(CallArg::State { state: "null_state".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 1, &st_arg, &mem).is_err());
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
}
