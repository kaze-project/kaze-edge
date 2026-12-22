//! Resident independent Hardware PCIe Copy Engine worker (`workers(device="dma")`).
//!
//! Runs a dedicated reactor thread bound to the Engine's CUDA primary context with its own
//! `CU_STREAM_NON_BLOCKING` stream (`dma_stream`), watching a `host_mapped` doorbell
//! (`monotonic_u32`/`u64` or `nonzero_u32`/`u64`), issuing `cuMemcpyHtoDAsync_v2` /
//! `cuMemcpyDtoDAsync_v2` / `cuMemcpyDtoHAsync_v2` / `cuMemcpy2DAsync_v2` with **0 GPU SM usage**,
//! and signaling completion directly back into the single CUDA Graph via hardware
//! `cuStreamWriteValue32_v2` / `cuStreamWriteValue64_v2` (or `store_release_*`).

use std::ffi::c_void;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use kaze_edge_manifest::{SignalMode, SignalValue, WatchMode};
use kaze_edge_mem::cuda_driver::{
    CUdeviceptr, CUevent, CUstream, CudaContext, CudaDriver, CUDA_MEMCPY2D, CUDA_SUCCESS, CU_EVENT_DEFAULT,
    CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, CU_STREAM_NON_BLOCKING, CU_STREAM_WRITE_VALUE_DEFAULT,
};

use crate::cpu_worker::{
    check_ptr_align, pin_current_thread_to_cpu, poll_doorbell, required_signal_align, required_watch_align,
    resolve_signal_payload, validate_watch_clear_on_ack, write_signal, WORKER_IDLE_PARK_MS,
};
use crate::memory::{ExecMemory, SharedExecMemory};
use crate::ExecError;

/// Which built-in DMA extern op this worker executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaWorkerOp {
    /// `extern:dma_gather_batch`:
    /// Plan header `{ u32 count, u32 flags }` followed by `count` entries of
    /// `{ u64 src_offset, u64 dst_offset, u64 num_bytes }` (24 B each).
    GatherBatch,
    /// `extern:dma_gather_2d`:
    /// Plan header `{ u32 count, u32 flags }` followed by `count` entries of
    /// `{ u64 src_offset, u64 src_pitch, u64 dst_offset, u64 dst_pitch, u64 width_bytes, u64 height }` (48 B each).
    Gather2d,
}

/// Resolved source or destination endpoint of a DMA worker transfer.
#[derive(Debug, Clone)]
pub struct DmaEndpoint {
    pub name: String,
    pub is_state: bool,
    pub is_host: bool,
    pub host_ptr: Option<usize>,
    pub dev_ptr: CUdeviceptr,
    pub offset: u64,
    pub base_bytes: u64,
    /// Lock-free snapshot of a primary VRAM state's live `active_bytes` updated on
    /// `set_state_active_bytes` / `arm()` so hot DMA dispatches acquire zero `RwLock`s.
    pub live_state_bytes: Option<Arc<AtomicU64>>,
}

impl DmaEndpoint {
    /// Returns current valid byte capacity from `self.offset` without taking any lock.
    fn live_bytes(&self) -> u64 {
        if self.is_state && !self.is_host {
            if let Some(ref atom) = self.live_state_bytes {
                return atom.load(Ordering::Acquire).saturating_sub(self.offset);
            }
        }
        self.base_bytes
    }
}

#[derive(Clone, Copy, Default)]
struct DmaTransferStats {
    /// Bytes moved over PCIe (`HtoD` / `DtoH`); strictly 0 for VRAM-to-VRAM `DtoD` copies.
    pcie_bytes: u64,
    /// Total bytes transferred across all directions.
    _total_bytes: u64,
}

/// Checked bounds validation for 2D strided DMA copies.
///
/// Validates `width_bytes <= pitch` and `offset + (height - 1) * pitch + width_bytes <= cap`
/// without integer overflow.
pub(crate) fn validate_dma_2d_bounds(
    offset: u64,
    pitch: u64,
    width_bytes: u64,
    height: u64,
    cap: u64,
    label: &str,
) -> Result<(), ExecError> {
    if width_bytes == 0 || height == 0 {
        return Ok(());
    }
    if width_bytes > pitch {
        return Err(ExecError::InvalidArg(format!("{label}: width_bytes ({width_bytes}) exceeds pitch ({pitch})")));
    }
    let span = (height - 1)
        .checked_mul(pitch)
        .and_then(|rows| rows.checked_add(width_bytes))
        .ok_or_else(|| ExecError::InvalidArg(format!("{label}: 2D extent overflow")))?;
    let end = offset
        .checked_add(span)
        .ok_or_else(|| ExecError::InvalidArg(format!("{label}: offset + 2D extent overflow")))?;
    if end > cap {
        return Err(ExecError::InvalidArg(format!("{label}: 2D range [{offset}, +{span}) exceeds capacity ({cap} B)")));
    }
    Ok(())
}

/// Configuration for spawning a resident `DmaWorkerReactor`.
pub struct DmaWorkerConfig {
    pub name: String,
    pub ctx: Arc<CudaContext>,
    pub memory: SharedExecMemory,
    pub op: DmaWorkerOp,
    pub src: DmaEndpoint,
    pub dst: DmaEndpoint,
    pub plan_host_ptr: usize,
    pub plan_bytes: u64,
    pub watch_host_ptr: usize,
    pub watch_mode: WatchMode,
    pub clear_on_ack: bool,
    pub signal_host_ptr: usize,
    pub signal_dev_ptr: CUdeviceptr,
    pub signal_mode: SignalMode,
    pub signal_value: SignalValue,
    /// Optional dedicated physical core outside pinned CPU compute worker cores (None = OS-scheduled).
    pub pin_core: Option<u32>,
    pub spin_budget: u64,
    /// Shared flag controlling whether CUDA timing events (`cuEventRecord` / `cuEventElapsedTime_v2`)
    /// are emitted on `dma_stream`. When `false`, serving incurs zero CUDA timing event overhead.
    pub record_timing: Arc<AtomicBool>,
}

struct DmaControl {
    armed: AtomicBool,
    in_dispatch: AtomicBool,
    sync_req: AtomicBool,
    parked: AtomicBool,
    quiesce_waiters: AtomicBool,
    shutdown: AtomicBool,
    has_error: AtomicBool,
    record_timing: Arc<AtomicBool>,
    last_monotonic: AtomicU64,
    dispatches: AtomicU64,
    bytes_transferred: AtomicU64,
    busy_ns: AtomicU64,
    state_mu: Mutex<()>,
    state_cv: Condvar,
    idle_cv: Condvar,
    last_error: Mutex<Option<String>>,
}

/// Active resident DMA worker driving an independent hardware PCIe Copy Engine stream.
pub struct DmaWorkerReactor {
    pub name: String,
    ctrl: Arc<DmaControl>,
    /// Standalone state-capacity sync entries `(state_name, atomic_bytes)` populated only when
    /// `DmaWorkerConfig.{src,dst}.live_state_bytes` was not supplied by `Engine`.
    standalone_state_sync: Vec<(String, Arc<AtomicU64>)>,
    standalone_memory: Option<SharedExecMemory>,
    thread: Option<JoinHandle<()>>,
}

impl DmaWorkerReactor {
    pub fn spawn(mut cfg: DmaWorkerConfig) -> Result<Self, ExecError> {
        validate_watch_clear_on_ack(&cfg.name, cfg.watch_mode, cfg.clear_on_ack)?;
        if cfg.watch_host_ptr == 0 || cfg.plan_host_ptr == 0 {
            return Err(ExecError::Worker(format!(
                "dma worker `{}`: watch and plan host pointers must be non-null mapped addresses",
                cfg.name
            )));
        }
        // Fail closed when a host DMA endpoint is unpinned/unmapped (`dev_ptr == 0`).
        for (role, ep) in [("src", &cfg.src), ("dst", &cfg.dst)] {
            if ep.is_host && ep.dev_ptr == 0 {
                return Err(ExecError::Worker(format!(
                    "dma worker `{}`: {role} host endpoint `{}` is unpinned/unmapped (dev_ptr == 0); DMA requires CUDA-pinned memory",
                    cfg.name, ep.name
                )));
            }
        }
        check_ptr_align(&cfg.name, "plan_host_ptr", cfg.plan_host_ptr as u64, std::mem::align_of::<u64>())?;
        check_ptr_align(&cfg.name, "watch_host_ptr", cfg.watch_host_ptr as u64, required_watch_align(cfg.watch_mode))?;
        let sig_align = required_signal_align(cfg.signal_mode);
        match cfg.signal_mode {
            SignalMode::StreamWriteU32 | SignalMode::StreamWriteU64 => {
                if cfg.signal_dev_ptr == 0 {
                    return Err(ExecError::Worker(format!(
                        "dma worker `{}`: stream_write signal requires non-zero signal_dev_ptr",
                        cfg.name
                    )));
                }
                check_ptr_align(&cfg.name, "signal_dev_ptr", cfg.signal_dev_ptr, sig_align)?;
                if cfg.signal_host_ptr != 0 {
                    check_ptr_align(&cfg.name, "signal_host_ptr", cfg.signal_host_ptr as u64, sig_align)?;
                }
            }
            SignalMode::StoreReleaseU32 | SignalMode::StoreReleaseU64 => {
                if cfg.signal_host_ptr == 0 {
                    return Err(ExecError::Worker(format!(
                        "dma worker `{}`: store_release signal requires non-null signal_host_ptr",
                        cfg.name
                    )));
                }
                check_ptr_align(&cfg.name, "signal_host_ptr", cfg.signal_host_ptr as u64, sig_align)?;
            }
        }

        // Ensure every primary VRAM state endpoint has a lock-free `AtomicU64` capacity snapshot.
        let mut standalone_state_sync = Vec::new();
        for ep in [&mut cfg.src, &mut cfg.dst] {
            if ep.is_state && !ep.is_host && ep.live_state_bytes.is_none() {
                let init_active =
                    cfg.memory.state(&ep.name).map_or(ep.base_bytes.saturating_add(ep.offset), |s| s.active_bytes);
                let atom = Arc::new(AtomicU64::new(init_active));
                standalone_state_sync.push((ep.name.clone(), Arc::clone(&atom)));
                ep.live_state_bytes = Some(atom);
            }
        }
        let standalone_memory = (!standalone_state_sync.is_empty()).then(|| cfg.memory.clone());

        let ctrl = Arc::new(DmaControl {
            armed: AtomicBool::new(false),
            in_dispatch: AtomicBool::new(false),
            sync_req: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            quiesce_waiters: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            record_timing: Arc::clone(&cfg.record_timing),
            last_monotonic: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            state_mu: Mutex::new(()),
            state_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            last_error: Mutex::new(None),
        });

        let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let name_clone = cfg.name.clone();
        let ctrl_clone = Arc::clone(&ctrl);

        let thread = thread::Builder::new()
            .name(format!("kaze-dma-{}", cfg.name))
            .spawn(move || {
                if let Some(core) = cfg.pin_core {
                    pin_current_thread_to_cpu(core);
                }
                dma_reactor_loop(cfg, ctrl_clone, init_tx);
            })
            .map_err(|e| ExecError::Worker(format!("failed to spawn dma reactor: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => {
                Ok(Self { name: name_clone, ctrl, standalone_state_sync, standalone_memory, thread: Some(thread) })
            }
            Ok(Err(msg)) => {
                let _ = thread.join();
                Err(ExecError::Worker(msg))
            }
            Err(_) => {
                let _ = thread.join();
                Err(ExecError::Worker(format!("dma worker `{name_clone}` terminated during stream initialization")))
            }
        }
    }

    pub fn reset_for_step(&self) {
        self.ctrl.last_monotonic.store(0, Ordering::SeqCst);
        if self.ctrl.has_error.swap(false, Ordering::AcqRel) {
            let mut err = self.ctrl.last_error.lock().unwrap_or_else(|e| e.into_inner());
            *err = None;
        }
    }

    pub fn arm(&self, _step_id: u64) {
        if let Some(ref mem) = self.standalone_memory {
            for (sname, atom) in &self.standalone_state_sync {
                if let Some(st) = mem.state(sname) {
                    atom.store(st.active_bytes, Ordering::Release);
                }
            }
        }
        self.ctrl.sync_req.store(false, Ordering::Release);
        self.ctrl.armed.store(true, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.state_cv.notify_all();
        }
    }

    /// Disarms the DMA reactor and waits until any in-flight Copy Engine commands and stream
    /// work have fully synchronized so Step 1 mailbox resets never race.
    pub fn quiesce(&self) {
        self.ctrl.sync_req.store(true, Ordering::SeqCst);
        self.ctrl.armed.store(false, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.state_cv.notify_all();
        }
        let mut spins = 0u32;
        while (self.ctrl.in_dispatch.load(Ordering::Acquire) || self.ctrl.sync_req.load(Ordering::Acquire))
            && !self.ctrl.shutdown.load(Ordering::Acquire)
        {
            if spins < 2048 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let mut g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                self.ctrl.quiesce_waiters.store(true, Ordering::SeqCst);
                while (self.ctrl.in_dispatch.load(Ordering::SeqCst) || self.ctrl.sync_req.load(Ordering::SeqCst))
                    && !self.ctrl.shutdown.load(Ordering::Acquire)
                {
                    g = self.ctrl.idle_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                self.ctrl.quiesce_waiters.store(false, Ordering::SeqCst);
                break;
            }
        }
    }

    pub fn take_error(&self) -> Option<String> {
        if !self.ctrl.has_error.swap(false, Ordering::AcqRel) {
            return None;
        }
        self.ctrl.last_error.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub fn dispatch_count(&self) -> u64 {
        self.ctrl.dispatches.load(Ordering::Relaxed)
    }

    pub fn bytes_transferred(&self) -> u64 {
        self.ctrl.bytes_transferred.load(Ordering::Relaxed)
    }

    pub fn busy_ns(&self) -> u64 {
        self.ctrl.busy_ns.load(Ordering::Relaxed)
    }

    pub fn set_record_timing(&self, enable: bool) {
        self.ctrl.record_timing.store(enable, Ordering::Relaxed);
    }
}

impl Drop for DmaWorkerReactor {
    fn drop(&mut self) {
        {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.shutdown.store(true, Ordering::Release);
            self.ctrl.armed.store(false, Ordering::Release);
            self.ctrl.sync_req.store(false, Ordering::Release);
            self.ctrl.state_cv.notify_all();
            self.ctrl.idle_cv.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

/// Reusable pool of CUDA timing event pairs recorded on `dma_stream` and harvested on `quiesce()`.
struct TimingEventPool {
    drv: &'static CudaDriver,
    pairs: Vec<(CUevent, CUevent)>,
    recorded: usize,
}

impl TimingEventPool {
    const INITIAL_PAIRS: usize = 64;

    fn new(drv: &'static CudaDriver) -> Self {
        let mut pool = Self { drv, pairs: Vec::with_capacity(Self::INITIAL_PAIRS), recorded: 0 };
        for _ in 0..Self::INITIAL_PAIRS {
            if pool.push_pair().is_err() {
                break;
            }
        }
        pool
    }

    fn push_pair(&mut self) -> Result<(CUevent, CUevent), ExecError> {
        let mut start: CUevent = std::ptr::null_mut();
        let mut end: CUevent = std::ptr::null_mut();
        // SAFETY: Active CUDA context bound on reactor thread; valid `&mut start` out-pointer.
        let rc_start = unsafe { (self.drv.cuEventCreate)(&mut start, CU_EVENT_DEFAULT) };
        self.drv.check(rc_start, "cuEventCreate(dma start)")?;
        // SAFETY: Active CUDA context bound on reactor thread; valid `&mut end` out-pointer.
        let rc_end = unsafe { (self.drv.cuEventCreate)(&mut end, CU_EVENT_DEFAULT) };
        if let Err(e) = self.drv.check(rc_end, "cuEventCreate(dma end)") {
            // SAFETY: Destroys `start` created above on `end` creation failure.
            unsafe {
                let _ = (self.drv.cuEventDestroy_v2)(start);
            }
            return Err(e.into());
        }
        self.pairs.push((start, end));
        Ok((start, end))
    }

    fn next_pair(&mut self) -> Option<(CUevent, CUevent)> {
        if self.recorded < self.pairs.len() {
            Some(self.pairs[self.recorded])
        } else {
            self.push_pair().ok()
        }
    }

    fn commit_recorded(&mut self) {
        if self.recorded < self.pairs.len() {
            self.recorded += 1;
        }
    }

    /// Accumulates hardware Copy Engine transfer time (in nanoseconds) across all pairs recorded
    /// since the last harvest. Must only be called after `cuStreamSynchronize(dma_stream)`.
    fn harvest_elapsed_ns(&mut self) -> u64 {
        let mut total_ns = 0u64;
        for &(start, end) in &self.pairs[..self.recorded] {
            let mut ms = 0.0f32;
            // SAFETY: Caller synchronized `dma_stream` so both `start` and `end` have completed.
            let rc = unsafe { (self.drv.cuEventElapsedTime_v2)(&mut ms, start, end) };
            if rc == CUDA_SUCCESS && ms.is_finite() && ms > 0.0 {
                total_ns = total_ns.saturating_add((f64::from(ms) * 1e6).round() as u64);
            }
        }
        self.recorded = 0;
        total_ns
    }
}

impl Drop for TimingEventPool {
    fn drop(&mut self) {
        for (start, end) in self.pairs.drain(..) {
            // SAFETY: Reactor synchronized `dma_stream` before dropping `TimingEventPool`.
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

fn dma_reactor_loop(cfg: DmaWorkerConfig, ctrl: Arc<DmaControl>, init_tx: std::sync::mpsc::Sender<Result<(), String>>) {
    let drv = cfg.ctx.driver();
    if let Err(e) = cfg.ctx.set_current() {
        let _ = init_tx.send(Err(e.to_string()));
        return;
    }

    let mut dma_stream: CUstream = std::ptr::null_mut();
    if let Err(e) = drv.check(
        // SAFETY: Context is bound above and `&mut dma_stream` is valid writable storage.
        unsafe { (drv.cuStreamCreate)(&mut dma_stream, CU_STREAM_NON_BLOCKING) },
        "cuStreamCreate(dma)",
    ) {
        let _ = init_tx.send(Err(e.to_string()));
        return;
    }
    let mut timing_pool = TimingEventPool::new(drv);
    let mut batch_scratch: Vec<DmaCopyInterval> = Vec::with_capacity(64);
    let mut batch_2d_scratch: Vec<CUDA_MEMCPY2D> = Vec::with_capacity(64);
    let _ = init_tx.send(Ok(()));

    let spin_budget = cfg.spin_budget.max(1024);
    let mut seq = 0u64;
    let mut idle_spins = 0u64;
    let mut dispatched_since_sync = false;

    loop {
        if ctrl.shutdown.load(Ordering::Acquire) {
            // SAFETY: Synchronize `dma_stream` before destroying timing events and the stream itself.
            unsafe {
                let _ = (drv.cuStreamSynchronize)(dma_stream);
            }
            drop(timing_pool);
            // SAFETY: `dma_stream` was created on this thread and synchronized above.
            unsafe {
                let _ = (drv.cuStreamDestroy_v2)(dma_stream);
            }
            return;
        }

        if !ctrl.armed.load(Ordering::Acquire) {
            idle_spins = 0;
            seq = 0;
            // Drain any pending async Copy Engine operations requested by quiesce() and harvest
            // hardware PCIe transfer timing only when `record_timing` recorded event pairs.
            if ctrl.sync_req.load(Ordering::Acquire) {
                if dispatched_since_sync || timing_pool.recorded > 0 {
                    // SAFETY: `dma_stream` is owned exclusively by this reactor thread.
                    let _ = unsafe { (drv.cuStreamSynchronize)(dma_stream) };
                    dispatched_since_sync = false;
                }
                if timing_pool.recorded > 0 {
                    let hw_ns = timing_pool.harvest_elapsed_ns();
                    if hw_ns > 0 {
                        ctrl.busy_ns.fetch_add(hw_ns, Ordering::Relaxed);
                    }
                }
                ctrl.sync_req.store(false, Ordering::SeqCst);
                if ctrl.quiesce_waiters.load(Ordering::SeqCst) {
                    let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                    ctrl.idle_cv.notify_all();
                }
            }
            let idle_start = Instant::now();
            let mut grace_spins = 0u32;
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::Acquire)
                && !ctrl.sync_req.load(Ordering::Acquire)
            {
                grace_spins += 1;
                if grace_spins <= 512 {
                    std::hint::spin_loop();
                } else {
                    if grace_spins & 63 == 0 && idle_start.elapsed() >= Duration::from_millis(WORKER_IDLE_PARK_MS) {
                        break;
                    }
                    thread::yield_now();
                }
            }
            if ctrl.shutdown.load(Ordering::Acquire)
                || ctrl.armed.load(Ordering::Acquire)
                || ctrl.sync_req.load(Ordering::Acquire)
            {
                continue;
            }
            let mut guard = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.parked.store(true, Ordering::SeqCst);
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::SeqCst)
                && !ctrl.sync_req.load(Ordering::SeqCst)
            {
                guard = ctrl.state_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            ctrl.parked.store(false, Ordering::SeqCst);
            continue;
        }

        if let Some(watch_val) =
            poll_doorbell(cfg.watch_host_ptr, cfg.watch_mode, cfg.clear_on_ack, &ctrl.last_monotonic)
        {
            idle_spins = 0;
            seq += 1;
            ctrl.in_dispatch.store(true, Ordering::Release);

            // Ensure all GPU/CPU writes to `plan_buf` prior to the doorbell store are visible.
            fence(Ordering::Acquire);
            dispatched_since_sync = true;

            let ev_pair = if ctrl.record_timing.load(Ordering::Relaxed) {
                timing_pool.next_pair().filter(|&(start, _)| {
                    // SAFETY: `start` and `dma_stream` are owned by this reactor thread.
                    unsafe { (drv.cuEventRecord)(start, dma_stream) == CUDA_SUCCESS }
                })
            } else {
                None
            };
            let res = match cfg.op {
                DmaWorkerOp::GatherBatch => execute_dma_gather_batch(&cfg, dma_stream, &mut batch_scratch),
                DmaWorkerOp::Gather2d => execute_dma_gather_2d(&cfg, dma_stream, &mut batch_2d_scratch),
            };
            // Only credit PCIe HtoD/DtoH transfers into `pcie_transfer_ms` & `pcie_bytes`,
            // excluding VRAM-to-VRAM `DtoD` copies.
            if let (Some((_, end)), Ok(stats)) = (ev_pair, &res) {
                if stats.pcie_bytes > 0 {
                    // SAFETY: `end` and `dma_stream` are owned by this reactor thread.
                    if unsafe { (drv.cuEventRecord)(end, dma_stream) == CUDA_SUCCESS } {
                        timing_pool.commit_recorded();
                    }
                }
            }
            ctrl.dispatches.fetch_add(1, Ordering::Relaxed);

            match res {
                Ok(stats) => {
                    if stats.pcie_bytes > 0 {
                        ctrl.bytes_transferred.fetch_add(stats.pcie_bytes, Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    let mut err = ctrl.last_error.lock().unwrap_or_else(|x| x.into_inner());
                    if err.is_none() {
                        *err = Some(format!("dma worker `{}`: {e}", cfg.name));
                    }
                    ctrl.has_error.store(true, Ordering::Release);
                }
            }

            // Always signal completion (even on error) so GPU CUDA Graph never deadlocks;
            // Engine checks `take_error()` immediately after stream synchronization.
            let payload = resolve_signal_payload(cfg.signal_value, cfg.watch_mode, watch_val, seq);
            if let Err(sig_err) = emit_dma_signal(&cfg, dma_stream, payload) {
                let mut err = ctrl.last_error.lock().unwrap_or_else(|x| x.into_inner());
                if err.is_none() {
                    *err = Some(format!("dma worker `{}` signal failed: {sig_err}", cfg.name));
                }
                ctrl.has_error.store(true, Ordering::Release);
                // Synchronize `dma_stream` before host fallback store so prior DMA copies complete first.
                // SAFETY: `dma_stream` is owned exclusively by this reactor thread.
                let _ = unsafe { (drv.cuStreamSynchronize)(dma_stream) };
                // Fallback direct host release store to prevent GPU deadlock if stream write failed.
                if cfg.signal_host_ptr != 0 {
                    write_signal(
                        cfg.signal_host_ptr,
                        cfg.signal_mode,
                        cfg.signal_value,
                        cfg.watch_mode,
                        watch_val,
                        seq,
                    );
                }
            }

            ctrl.in_dispatch.store(false, Ordering::SeqCst);
            if ctrl.quiesce_waiters.load(Ordering::SeqCst) {
                let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                ctrl.idle_cv.notify_all();
            }
            continue;
        }

        idle_spins += 1;
        if idle_spins < spin_budget {
            std::hint::spin_loop();
        } else {
            thread::yield_now();
            idle_spins = spin_budget / 2;
        }
    }
}

#[derive(Clone, Copy)]
enum CopyDir {
    HtoD,
    DtoD,
    DtoH,
}

fn resolve_copy_dir(flags: u32, src: &DmaEndpoint, dst: &DmaEndpoint) -> Result<CopyDir, ExecError> {
    match flags {
        0 => match (src.is_host, dst.is_host) {
            (true, false) => Ok(CopyDir::HtoD),
            (false, false) => Ok(CopyDir::DtoD),
            (false, true) => Ok(CopyDir::DtoH),
            (true, true) => {
                Err(ExecError::InvalidArg("dma auto direction does not support host->host transfers".into()))
            }
        },
        1 => Ok(CopyDir::HtoD),
        2 => Ok(CopyDir::DtoD),
        3 => Ok(CopyDir::DtoH),
        other => Err(ExecError::InvalidArg(format!(
            "unknown dma_plan flags `{other}` (expected 0=auto, 1=HtoD, 2=DtoD, 3=DtoH)"
        ))),
    }
}

fn checked_dev_addr(ep: &DmaEndpoint, off: u64, ctx: &str) -> Result<CUdeviceptr, ExecError> {
    if ep.dev_ptr == 0 {
        return Err(ExecError::InvalidArg(format!("{ctx}: requires non-zero dev_ptr on `{}`", ep.name)));
    }
    ep.dev_ptr
        .checked_add(off)
        .ok_or_else(|| ExecError::InvalidArg(format!("{ctx}: device pointer overflow on `{}`", ep.name)))
}

fn checked_host_addr(ep: &DmaEndpoint, off: u64, ctx: &str) -> Result<usize, ExecError> {
    let base = ep
        .host_ptr
        .filter(|&p| p != 0)
        .ok_or_else(|| ExecError::InvalidArg(format!("{ctx}: requires non-null host_ptr on `{}`", ep.name)))?;
    let off_usize = usize::try_from(off)
        .map_err(|_| ExecError::InvalidArg(format!("{ctx}: offset {off} overflows usize on `{}`", ep.name)))?;
    base.checked_add(off_usize)
        .ok_or_else(|| ExecError::InvalidArg(format!("{ctx}: host pointer overflow on `{}`", ep.name)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DmaCopyInterval {
    src_off: u64,
    dst_off: u64,
    num_bytes: u64,
}

/// Coalesces consecutive contiguous `(src_off, dst_off, num_bytes)` intervals into a single
/// larger transfer (`next.src_off == cur.src_off + cur.num_bytes && next.dst_off == cur.dst_off + cur.num_bytes`),
/// reducing per-copy CUDA driver launch overhead on contiguous expert/KV gathers.
fn try_coalesce_interval(cur: &mut DmaCopyInterval, next: DmaCopyInterval) -> bool {
    let Some(cur_src_end) = cur.src_off.checked_add(cur.num_bytes) else {
        return false;
    };
    let Some(cur_dst_end) = cur.dst_off.checked_add(cur.num_bytes) else {
        return false;
    };
    if next.src_off == cur_src_end && next.dst_off == cur_dst_end {
        if let Some(merged_len) = cur.num_bytes.checked_add(next.num_bytes) {
            if usize::try_from(merged_len).is_ok() {
                cur.num_bytes = merged_len;
                return true;
            }
        }
    }
    false
}

fn issue_dma_copy_interval(
    cfg: &DmaWorkerConfig,
    dir: CopyDir,
    interval: DmaCopyInterval,
    stream: CUstream,
) -> Result<(), ExecError> {
    let byte_count = usize::try_from(interval.num_bytes)
        .map_err(|_| ExecError::InvalidArg("dma_gather_batch interval num_bytes overflows usize".into()))?;
    let drv = cfg.ctx.driver();
    match dir {
        CopyDir::HtoD => {
            let src_addr = checked_host_addr(&cfg.src, interval.src_off, "dma_gather_batch HtoD src")?;
            let dst_addr = checked_dev_addr(&cfg.dst, interval.dst_off, "dma_gather_batch HtoD dst")?;
            drv.check(
                // SAFETY: Bounds and non-null/checked-pointer checks above ensure valid live ranges.
                unsafe { (drv.cuMemcpyHtoDAsync_v2)(dst_addr, src_addr as *const c_void, byte_count, stream) },
                "cuMemcpyHtoDAsync_v2(dma_gather_batch)",
            )?;
        }
        CopyDir::DtoD => {
            let src_addr = checked_dev_addr(&cfg.src, interval.src_off, "dma_gather_batch DtoD src")?;
            let dst_addr = checked_dev_addr(&cfg.dst, interval.dst_off, "dma_gather_batch DtoD dst")?;
            drv.check(
                // SAFETY: Bounds and non-null/checked-pointer checks above ensure valid live device ranges.
                unsafe { (drv.cuMemcpyDtoDAsync_v2)(dst_addr, src_addr, byte_count, stream) },
                "cuMemcpyDtoDAsync_v2(dma_gather_batch)",
            )?;
        }
        CopyDir::DtoH => {
            let src_addr = checked_dev_addr(&cfg.src, interval.src_off, "dma_gather_batch DtoH src")?;
            let dst_addr = checked_host_addr(&cfg.dst, interval.dst_off, "dma_gather_batch DtoH dst")?;
            drv.check(
                // SAFETY: Bounds and non-null/checked-pointer checks above ensure valid live ranges.
                unsafe { (drv.cuMemcpyDtoHAsync_v2)(dst_addr as *mut c_void, src_addr, byte_count, stream) },
                "cuMemcpyDtoHAsync_v2(dma_gather_batch)",
            )?;
        }
    }
    Ok(())
}

fn validate_interval_endpoints(cfg: &DmaWorkerConfig, dir: CopyDir, iv: DmaCopyInterval) -> Result<(), ExecError> {
    let _ = usize::try_from(iv.num_bytes)
        .map_err(|_| ExecError::InvalidArg("dma_gather_batch interval num_bytes overflows usize".into()))?;
    match dir {
        CopyDir::HtoD => {
            let _ = checked_host_addr(&cfg.src, iv.src_off, "dma_gather_batch HtoD src")?;
            let _ = checked_dev_addr(&cfg.dst, iv.dst_off, "dma_gather_batch HtoD dst")?;
        }
        CopyDir::DtoD => {
            let _ = checked_dev_addr(&cfg.src, iv.src_off, "dma_gather_batch DtoD src")?;
            let _ = checked_dev_addr(&cfg.dst, iv.dst_off, "dma_gather_batch DtoD dst")?;
        }
        CopyDir::DtoH => {
            let _ = checked_dev_addr(&cfg.src, iv.src_off, "dma_gather_batch DtoH src")?;
            let _ = checked_host_addr(&cfg.dst, iv.dst_off, "dma_gather_batch DtoH dst")?;
        }
    }
    Ok(())
}

fn execute_dma_gather_batch(
    cfg: &DmaWorkerConfig,
    stream: CUstream,
    scratch: &mut Vec<DmaCopyInterval>,
) -> Result<DmaTransferStats, ExecError> {
    if cfg.plan_bytes < 8 {
        return Err(ExecError::InvalidArg(format!("dma_plan buffer too small ({} B < 8 B header)", cfg.plan_bytes)));
    }
    let plan = cfg.plan_host_ptr as *const u8;
    // SAFETY: `cfg.plan_bytes >= 8` and 8-byte alignment of `plan_host_ptr` were verified in `spawn`.
    let count = unsafe { std::ptr::read_volatile(plan as *const u32) } as usize;
    // SAFETY: Offset 4 is 4-byte aligned inside the 8-byte aligned plan header.
    let flags = unsafe { std::ptr::read_volatile(plan.add(4) as *const u32) };
    if count == 0 {
        return Ok(DmaTransferStats::default());
    }

    let req_plan_bytes = (count as u64)
        .checked_mul(24)
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| ExecError::InvalidArg(format!("dma_gather_batch plan count={count} overflows byte size")))?;
    if req_plan_bytes > cfg.plan_bytes {
        return Err(ExecError::InvalidArg(format!(
            "dma_gather_batch plan count={count} requires {req_plan_bytes} B > {} B",
            cfg.plan_bytes
        )));
    }

    let dir = resolve_copy_dir(flags, &cfg.src, &cfg.dst)?;
    let src_cap = cfg.src.live_bytes();
    let dst_cap = cfg.dst.live_bytes();
    let mut total_bytes = 0u64;
    scratch.clear();

    // Pass 1 (all-or-nothing): validate and coalesce EVERY entry BEFORE issuing any async copy,
    // so an out-of-bounds entry midway through the batch never leaves partial transfers in flight.
    for i in 0..count {
        // SAFETY: `8 + count * 24 <= cfg.plan_bytes` verified above and 8-byte alignment preserved (`8 + i * 24`).
        let entry = unsafe { plan.add(8 + i * 24) };
        // SAFETY: `entry` is 8-byte aligned with 24 readable bytes inside the mapped plan buffer.
        let src_off = unsafe { std::ptr::read_volatile(entry as *const u64) };
        // SAFETY: Offset 8 is 8-byte aligned inside the 24-byte plan entry.
        let dst_off = unsafe { std::ptr::read_volatile(entry.add(8) as *const u64) };
        // SAFETY: Offset 16 is 8-byte aligned inside the 24-byte plan entry.
        let num_bytes = unsafe { std::ptr::read_volatile(entry.add(16) as *const u64) };
        if num_bytes == 0 {
            continue;
        }
        if src_off.checked_add(num_bytes).is_none_or(|e| e > src_cap) {
            return Err(ExecError::InvalidArg(format!(
                "dma_gather_batch entry[{i}] src [{src_off}, +{num_bytes}) exceeds `{}` ({src_cap} B)",
                cfg.src.name
            )));
        }
        if dst_off.checked_add(num_bytes).is_none_or(|e| e > dst_cap) {
            return Err(ExecError::InvalidArg(format!(
                "dma_gather_batch entry[{i}] dst [{dst_off}, +{num_bytes}) exceeds `{}` ({dst_cap} B)",
                cfg.dst.name
            )));
        }
        let next = DmaCopyInterval { src_off, dst_off, num_bytes };
        validate_interval_endpoints(cfg, dir, next)?;
        if let Some(last) = scratch.last_mut() {
            if !try_coalesce_interval(last, next) {
                scratch.push(next);
            }
        } else {
            scratch.push(next);
        }
        total_bytes = total_bytes.saturating_add(num_bytes);
    }

    // Pass 2: issue all validated coalesced intervals.
    for &iv in scratch.iter() {
        issue_dma_copy_interval(cfg, dir, iv, stream)?;
    }

    let pcie_bytes = if matches!(dir, CopyDir::DtoD) { 0 } else { total_bytes };
    Ok(DmaTransferStats { pcie_bytes, _total_bytes: total_bytes })
}

fn execute_dma_gather_2d(
    cfg: &DmaWorkerConfig,
    stream: CUstream,
    scratch: &mut Vec<CUDA_MEMCPY2D>,
) -> Result<DmaTransferStats, ExecError> {
    if cfg.plan_bytes < 8 {
        return Err(ExecError::InvalidArg(format!("dma_plan2d buffer too small ({} B < 8 B header)", cfg.plan_bytes)));
    }
    let plan = cfg.plan_host_ptr as *const u8;
    // SAFETY: `cfg.plan_bytes >= 8` and 8-byte alignment of `plan_host_ptr` were verified in `spawn`.
    let count = unsafe { std::ptr::read_volatile(plan as *const u32) } as usize;
    // SAFETY: Offset 4 is 4-byte aligned inside the 8-byte aligned header.
    let flags = unsafe { std::ptr::read_volatile(plan.add(4) as *const u32) };
    if count == 0 {
        return Ok(DmaTransferStats::default());
    }

    let req_plan_bytes = (count as u64)
        .checked_mul(48)
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| ExecError::InvalidArg(format!("dma_gather_2d plan count={count} overflows byte size")))?;
    if req_plan_bytes > cfg.plan_bytes {
        return Err(ExecError::InvalidArg(format!(
            "dma_gather_2d plan count={count} requires {req_plan_bytes} B > {} B",
            cfg.plan_bytes
        )));
    }

    let dir = resolve_copy_dir(flags, &cfg.src, &cfg.dst)?;
    let src_cap = cfg.src.live_bytes();
    let dst_cap = cfg.dst.live_bytes();
    let drv = cfg.ctx.driver();
    let mut total_bytes = 0u64;
    scratch.clear();

    // Pass 1 (all-or-nothing): validate every 2D descriptor before enqueueing any async transfer.
    for i in 0..count {
        // SAFETY: `8 + count * 48 <= cfg.plan_bytes` verified above and 8-byte alignment preserved (`8 + i * 48`).
        let entry = unsafe { plan.add(8 + i * 48) };
        // SAFETY: `entry` is 8-byte aligned with 48 readable bytes inside the mapped 2D plan buffer.
        let src_off = unsafe { std::ptr::read_volatile(entry as *const u64) };
        // SAFETY: Offset 8 is 8-byte aligned inside the 48-byte entry.
        let src_pitch = unsafe { std::ptr::read_volatile(entry.add(8) as *const u64) };
        // SAFETY: Offset 16 is 8-byte aligned inside the 48-byte entry.
        let dst_off = unsafe { std::ptr::read_volatile(entry.add(16) as *const u64) };
        // SAFETY: Offset 24 is 8-byte aligned inside the 48-byte entry.
        let dst_pitch = unsafe { std::ptr::read_volatile(entry.add(24) as *const u64) };
        // SAFETY: Offset 32 is 8-byte aligned inside the 48-byte entry.
        let width_bytes = unsafe { std::ptr::read_volatile(entry.add(32) as *const u64) };
        // SAFETY: Offset 40 is 8-byte aligned inside the 48-byte entry.
        let height = unsafe { std::ptr::read_volatile(entry.add(40) as *const u64) };
        if width_bytes == 0 || height == 0 {
            continue;
        }

        // Zero heap allocations on the hot success path (format entry context only on error).
        validate_dma_2d_bounds(src_off, src_pitch, width_bytes, height, src_cap, "dma_gather_2d src")
            .map_err(|e| ExecError::InvalidArg(format!("dma_gather_2d entry[{i}] src `{}`: {e}", cfg.src.name)))?;
        validate_dma_2d_bounds(dst_off, dst_pitch, width_bytes, height, dst_cap, "dma_gather_2d dst")
            .map_err(|e| ExecError::InvalidArg(format!("dma_gather_2d entry[{i}] dst `{}`: {e}", cfg.dst.name)))?;

        let src_pitch_usize = usize::try_from(src_pitch)
            .map_err(|_| ExecError::InvalidArg(format!("dma_gather_2d entry[{i}] src_pitch overflows usize")))?;
        let dst_pitch_usize = usize::try_from(dst_pitch)
            .map_err(|_| ExecError::InvalidArg(format!("dma_gather_2d entry[{i}] dst_pitch overflows usize")))?;
        let width_usize = usize::try_from(width_bytes)
            .map_err(|_| ExecError::InvalidArg(format!("dma_gather_2d entry[{i}] width_bytes overflows usize")))?;
        let height_usize = usize::try_from(height)
            .map_err(|_| ExecError::InvalidArg(format!("dma_gather_2d entry[{i}] height overflows usize")))?;

        let mut cp = CUDA_MEMCPY2D {
            srcPitch: src_pitch_usize,
            dstPitch: dst_pitch_usize,
            WidthInBytes: width_usize,
            Height: height_usize,
            ..Default::default()
        };

        match dir {
            CopyDir::HtoD => {
                let src_addr = checked_host_addr(&cfg.src, src_off, "dma_gather_2d HtoD src")
                    .map_err(|e| ExecError::InvalidArg(format!("entry[{i}]: {e}")))?;
                let dst_addr = checked_dev_addr(&cfg.dst, dst_off, "dma_gather_2d HtoD dst")
                    .map_err(|e| ExecError::InvalidArg(format!("entry[{i}]: {e}")))?;
                cp.srcMemoryType = CU_MEMORYTYPE_HOST;
                cp.srcHost = src_addr as *const c_void;
                cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                cp.dstDevice = dst_addr;
            }
            CopyDir::DtoD => {
                let src_addr = checked_dev_addr(&cfg.src, src_off, "dma_gather_2d DtoD src")
                    .map_err(|e| ExecError::InvalidArg(format!("entry[{i}]: {e}")))?;
                let dst_addr = checked_dev_addr(&cfg.dst, dst_off, "dma_gather_2d DtoD dst")
                    .map_err(|e| ExecError::InvalidArg(format!("entry[{i}]: {e}")))?;
                cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                cp.srcDevice = src_addr;
                cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                cp.dstDevice = dst_addr;
            }
            CopyDir::DtoH => {
                let src_addr = checked_dev_addr(&cfg.src, src_off, "dma_gather_2d DtoH src")
                    .map_err(|e| ExecError::InvalidArg(format!("entry[{i}]: {e}")))?;
                let dst_addr = checked_host_addr(&cfg.dst, dst_off, "dma_gather_2d DtoH dst")
                    .map_err(|e| ExecError::InvalidArg(format!("entry[{i}]: {e}")))?;
                cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                cp.srcDevice = src_addr;
                cp.dstMemoryType = CU_MEMORYTYPE_HOST;
                cp.dstHost = dst_addr as *mut c_void;
            }
        }
        scratch.push(cp);
        total_bytes = total_bytes.saturating_add(width_bytes.saturating_mul(height));
    }

    // Pass 2: issue all validated 2D descriptors.
    for cp in scratch.iter() {
        drv.check(
            // SAFETY: Bounds and non-null/checked-pointer checks above ensure valid 2D extents.
            unsafe { (drv.cuMemcpy2DAsync_v2)(cp, stream) },
            "cuMemcpy2DAsync_v2(dma_gather_2d)",
        )?;
    }

    let pcie_bytes = if matches!(dir, CopyDir::DtoD) { 0 } else { total_bytes };
    Ok(DmaTransferStats { pcie_bytes, _total_bytes: total_bytes })
}

fn emit_dma_signal(cfg: &DmaWorkerConfig, stream: CUstream, payload: u64) -> Result<(), ExecError> {
    let drv = cfg.ctx.driver();
    match cfg.signal_mode {
        SignalMode::StreamWriteU32 => drv
            .check(
                // SAFETY: `cfg.signal_dev_ptr` is a verified 4B-aligned `host_mapped` mailbox word and `stream` is valid.
                unsafe {
                    (drv.cuStreamWriteValue32_v2)(
                        stream,
                        cfg.signal_dev_ptr,
                        payload as u32,
                        CU_STREAM_WRITE_VALUE_DEFAULT,
                    )
                },
                "cuStreamWriteValue32_v2(dma)",
            )
            .map_err(ExecError::from),
        SignalMode::StreamWriteU64 => drv
            .check(
                // SAFETY: `cfg.signal_dev_ptr` is a verified 8B-aligned `host_mapped` mailbox word and `stream` is valid.
                unsafe {
                    (drv.cuStreamWriteValue64_v2)(stream, cfg.signal_dev_ptr, payload, CU_STREAM_WRITE_VALUE_DEFAULT)
                },
                "cuStreamWriteValue64_v2(dma)",
            )
            .map_err(ExecError::from),
        SignalMode::StoreReleaseU32 => {
            drv.check(
                // SAFETY: `stream` is the DMA reactor's owned CUDA stream.
                unsafe { (drv.cuStreamSynchronize)(stream) },
                "cuStreamSynchronize(dma_signal)",
            )?;
            // SAFETY: `cfg.signal_host_ptr` is a verified 4B-aligned live mailbox `u32`.
            unsafe {
                let atom = &*(cfg.signal_host_ptr as *const std::sync::atomic::AtomicU32);
                atom.store(payload as u32, Ordering::Release);
            }
            Ok(())
        }
        SignalMode::StoreReleaseU64 => {
            drv.check(
                // SAFETY: `stream` is the DMA reactor's owned CUDA stream.
                unsafe { (drv.cuStreamSynchronize)(stream) },
                "cuStreamSynchronize(dma_signal)",
            )?;
            // SAFETY: `cfg.signal_host_ptr` is a verified 8B-aligned live mailbox `u64`.
            unsafe {
                let atom = &*(cfg.signal_host_ptr as *const AtomicU64);
                atom.store(payload, Ordering::Release);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{verify, Manifest, SignalSpecialValue};
    use kaze_edge_mem::cuda_driver::CudaContext;
    use kaze_edge_mem::{MemConfig, MemoryManager, PinMode};
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicU32;

    fn test_gpu_index() -> u32 {
        std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
    }

    fn make_dma_test_manifest() -> Manifest {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "dma_unit_test",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "buffers": {
            "src_host":     { "arena": "ram_pool", "dtype": "u8",  "shape": [65536], "kind": "weight", "bind": ["src_host.weight"] },
            "dst_vram":     { "arena": "vram",     "dtype": "u8",  "shape": [65536], "kind": "workspace" },
            "mb.dma_plan":  { "arena": "mailbox",  "dtype": "u64", "shape": [64],    "kind": "workspace", "align": 64 },
            "mb.dma_ready": { "arena": "mailbox",  "dtype": "u32", "shape": [1],     "kind": "workspace", "align": 64, "reset_before_exec": 0 },
            "mb.dma_done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1],     "kind": "workspace", "align": 64, "reset_before_exec": 0 }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "touch": {
              "params": ["in buffer<u8>@ram_pool", "out buffer<u8>@vram", "in buffer<u64>@mailbox", "out buffer<u32>@mailbox", "out buffer<u32>@mailbox"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": {
              "init": true,
              "calls": [{
                "op": "touch",
                "args": [{ "buf": "src_host" }, { "buf": "dst_vram" }, { "buf": "mb.dma_plan" }, { "buf": "mb.dma_ready" }, { "buf": "mb.dma_done" }]
              }]
            }
          }
        }"#;
        Manifest::from_json_str(json).expect("valid dma test manifest")
    }

    #[test]
    fn validate_dma_2d_bounds_rejects_invalid_extents() {
        assert!(validate_dma_2d_bounds(128, 256, 64, 4, 960, "exact").is_ok());
        assert!(validate_dma_2d_bounds(128, 256, 64, 4, 959, "oob").is_err());
        assert!(validate_dma_2d_bounds(0, 32, 64, 1, 1024, "width_gt_pitch").is_err());
        assert!(validate_dma_2d_bounds(u64::MAX - 8, 64, 16, 2, u64::MAX, "overflow").is_err());
        assert!(validate_dma_2d_bounds(0, u64::MAX, 16, 3, u64::MAX, "mul_overflow").is_err());
    }

    #[test]
    fn checked_dma_addrs_reject_zero_dev_ptr_and_overflow() {
        let zero_dev = DmaEndpoint {
            name: "nvme_buf".to_string(),
            is_state: false,
            is_host: false,
            host_ptr: None,
            dev_ptr: 0,
            offset: 0,
            base_bytes: 1024,
            live_state_bytes: None,
        };
        assert!(checked_dev_addr(&zero_dev, 0, "test").is_err());

        let high_dev = DmaEndpoint { dev_ptr: u64::MAX - 8, ..zero_dev.clone() };
        assert!(checked_dev_addr(&high_dev, 16, "test").is_err());
        assert_eq!(checked_dev_addr(&high_dev, 8, "test").unwrap(), u64::MAX);

        let no_host = DmaEndpoint { host_ptr: None, ..zero_dev.clone() };
        assert!(checked_host_addr(&no_host, 0, "test").is_err());

        let high_host = DmaEndpoint { host_ptr: Some(usize::MAX - 8), ..zero_dev };
        assert!(checked_host_addr(&high_host, 16, "test").is_err());
        assert_eq!(checked_host_addr(&high_host, 8, "test").unwrap(), usize::MAX);
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn dma_gather_batch_and_2d_stream_write_gpu_roundtrip() {
        let gpu = test_gpu_index();
        let ctx = Arc::new(CudaContext::retain(gpu).expect("retain test GPU"));
        let manifest = make_dma_test_manifest();
        let verified = verify(&manifest, None).expect("verify dma test manifest");
        let mut mgr = MemoryManager::allocate_with_pin_mode(
            gpu as i32,
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            None,
            PinMode::PinAfterFill,
        )
        .expect("allocate MemoryManager");
        mgr.pin_all_host_pinned().expect("pin host_pinned");
        let mut shared = SharedExecMemory::new(Box::new(mgr));

        // Populate host_pinned source with deterministic byte pattern.
        let mut src_data = vec![0u8; 65536];
        for (i, b) in src_data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8;
        }
        shared.copy_h2d("src_host", &src_data).expect("fill src_host");

        let src_addr = shared.buffer("src_host").unwrap();
        let dst_addr = shared.buffer("dst_vram").unwrap();
        let plan_addr = shared.buffer("mb.dma_plan").unwrap();
        let ready_addr = shared.buffer("mb.dma_ready").unwrap();
        let done_addr = shared.buffer("mb.dma_done").unwrap();

        // 1. Test `extern:dma_gather_batch` with StreamWriteU32 + WatchSeq (incl. bypass jump & count=0).
        {
            let reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
                name: "test_dma_batch".to_string(),
                ctx: Arc::clone(&ctx),
                memory: shared.clone(),
                op: DmaWorkerOp::GatherBatch,
                src: DmaEndpoint {
                    name: "src_host".to_string(),
                    is_state: false,
                    is_host: true,
                    host_ptr: src_addr.host_ptr.map(|p| p as usize),
                    dev_ptr: src_addr.dev_ptr,
                    offset: 0,
                    base_bytes: src_addr.bytes,
                    live_state_bytes: None,
                },
                dst: DmaEndpoint {
                    name: "dst_vram".to_string(),
                    is_state: false,
                    is_host: false,
                    host_ptr: None,
                    dev_ptr: dst_addr.dev_ptr,
                    offset: 0,
                    base_bytes: dst_addr.bytes,
                    live_state_bytes: None,
                },
                plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
                plan_bytes: plan_addr.bytes,
                watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
                watch_mode: WatchMode::MonotonicU32,
                clear_on_ack: false,
                signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
                signal_dev_ptr: done_addr.dev_ptr,
                signal_mode: SignalMode::StreamWriteU32,
                signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
                pin_core: None,
                spin_budget: 4096,
                record_timing: Arc::new(AtomicBool::new(true)),
            })
            .expect("spawn dma batch reactor");

            shared.reset_mailboxes();
            reactor.reset_for_step();
            reactor.arm(1);

            let plan_u32 = plan_addr.host_ptr.unwrap() as *mut u32;
            let plan_u64 = plan_addr.host_ptr.unwrap() as *mut u64;
            // SAFETY: `ready_addr` and `done_addr` are 64B-aligned 4-byte mailbox words owned by `shared`.
            let ready = unsafe { &*(ready_addr.host_ptr.unwrap() as *const AtomicU32) };
            // SAFETY: `done_addr` is a 64B-aligned 4-byte mailbox word owned by `shared`.
            let done = unsafe { &*(done_addr.host_ptr.unwrap() as *const AtomicU32) };

            // Dispatch #1 (seq=1): 3 non-contiguous HtoD chunks.
            // SAFETY: `mb.dma_plan` has 64 u64s (512 B); header + 3 entries use 80 B <= 512 B.
            unsafe {
                std::ptr::write_volatile(plan_u32, 3);
                std::ptr::write_volatile(plan_u32.add(1), 0); // auto HtoD
                                                              // Entry 0: src[1024..+2048] -> dst[0..+2048]
                std::ptr::write_volatile(plan_u64.add(1), 1024);
                std::ptr::write_volatile(plan_u64.add(2), 0);
                std::ptr::write_volatile(plan_u64.add(3), 2048);
                // Entry 1: src[8192..+4096] -> dst[4096..+4096]
                std::ptr::write_volatile(plan_u64.add(4), 8192);
                std::ptr::write_volatile(plan_u64.add(5), 4096);
                std::ptr::write_volatile(plan_u64.add(6), 4096);
                // Entry 2: src[32768..+1024] -> dst[16384..+1024]
                std::ptr::write_volatile(plan_u64.add(7), 32768);
                std::ptr::write_volatile(plan_u64.add(8), 16384);
                std::ptr::write_volatile(plan_u64.add(9), 1024);
            }
            ready.store(1, Ordering::Release);
            while done.load(Ordering::Acquire) < 1 {
                std::hint::spin_loop();
            }

            // Dispatch #2 (monotonic bypass jump to seq=5 with count=0 no-op!).
            // SAFETY: Header offsets 0 and 4 lie inside `mb.dma_plan`.
            unsafe {
                std::ptr::write_volatile(plan_u32, 0);
                std::ptr::write_volatile(plan_u32.add(1), 0);
            }
            ready.store(5, Ordering::Release);
            while done.load(Ordering::Acquire) < 5 {
                std::hint::spin_loop();
            }

            reactor.quiesce();
            assert!(reactor.take_error().is_none());
            assert_eq!(reactor.dispatch_count(), 2);
            assert_eq!(reactor.bytes_transferred(), 2048 + 4096 + 1024);
            assert!(reactor.busy_ns() > 0, "CUDA event timing must report positive hardware Copy Engine ns");

            let mut vram_back = vec![0u8; 65536];
            shared.copy_d2h("dst_vram", &mut vram_back).expect("read dst_vram");
            assert_eq!(&vram_back[0..2048], &src_data[1024..3072]);
            assert_eq!(&vram_back[4096..8192], &src_data[8192..12288]);
            assert_eq!(&vram_back[16384..17408], &src_data[32768..33792]);
        }

        // 2. Test `extern:dma_gather_2d` (`cuMemcpy2DAsync_v2` strided 2D copy).
        {
            let zeros = vec![0u8; 65536];
            shared.copy_h2d("dst_vram", &zeros).expect("zero dst_vram");
            let reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
                name: "test_dma_2d".to_string(),
                ctx: Arc::clone(&ctx),
                memory: shared.clone(),
                op: DmaWorkerOp::Gather2d,
                src: DmaEndpoint {
                    name: "src_host".to_string(),
                    is_state: false,
                    is_host: true,
                    host_ptr: src_addr.host_ptr.map(|p| p as usize),
                    dev_ptr: src_addr.dev_ptr,
                    offset: 0,
                    base_bytes: src_addr.bytes,
                    live_state_bytes: None,
                },
                dst: DmaEndpoint {
                    name: "dst_vram".to_string(),
                    is_state: false,
                    is_host: false,
                    host_ptr: None,
                    dev_ptr: dst_addr.dev_ptr,
                    offset: 0,
                    base_bytes: dst_addr.bytes,
                    live_state_bytes: None,
                },
                plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
                plan_bytes: plan_addr.bytes,
                watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
                watch_mode: WatchMode::MonotonicU32,
                clear_on_ack: false,
                signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
                signal_dev_ptr: done_addr.dev_ptr,
                signal_mode: SignalMode::StreamWriteU32,
                signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
                pin_core: None,
                spin_budget: 4096,
                record_timing: Arc::new(AtomicBool::new(true)),
            })
            .expect("spawn dma 2d reactor");

            shared.reset_mailboxes();
            reactor.reset_for_step();
            reactor.arm(2);

            let plan_u32 = plan_addr.host_ptr.unwrap() as *mut u32;
            let plan_u64 = plan_addr.host_ptr.unwrap() as *mut u64;
            // SAFETY: `ready_addr` and `done_addr` are 64B-aligned 4-byte mailbox words owned by `shared`.
            let ready = unsafe { &*(ready_addr.host_ptr.unwrap() as *const AtomicU32) };
            // SAFETY: `done_addr` is a 64B-aligned 4-byte mailbox word owned by `shared`.
            let done = unsafe { &*(done_addr.host_ptr.unwrap() as *const AtomicU32) };

            // Copy 4 rows of width=64 B from src_pitch=256 (starting at offset 128)
            // into dst_pitch=128 (starting at offset 512).
            // SAFETY: `mb.dma_plan` has 512 B; header + 1 2D entry use 56 B <= 512 B.
            unsafe {
                std::ptr::write_volatile(plan_u32, 1);
                std::ptr::write_volatile(plan_u32.add(1), 0);
                std::ptr::write_volatile(plan_u64.add(1), 128); // src_offset
                std::ptr::write_volatile(plan_u64.add(2), 256); // src_pitch
                std::ptr::write_volatile(plan_u64.add(3), 512); // dst_offset
                std::ptr::write_volatile(plan_u64.add(4), 128); // dst_pitch
                std::ptr::write_volatile(plan_u64.add(5), 64); // width_bytes
                std::ptr::write_volatile(plan_u64.add(6), 4); // height
            }
            ready.store(1, Ordering::Release);
            while done.load(Ordering::Acquire) < 1 {
                std::hint::spin_loop();
            }
            reactor.quiesce();
            assert!(reactor.take_error().is_none());
            assert_eq!(reactor.bytes_transferred(), 256);

            let mut vram_back = vec![0u8; 65536];
            shared.copy_d2h("dst_vram", &mut vram_back).expect("read dst_vram");
            for r in 0..4usize {
                assert_eq!(&vram_back[512 + r * 128..512 + r * 128 + 64], &src_data[128 + r * 256..128 + r * 256 + 64]);
            }
        }

        // 3. Reject misaligned plan_host_ptr (4B offset) and misaligned signal_dev_ptr (4B offset for u64).
        let base_ep = DmaEndpoint {
            name: "src_host".to_string(),
            is_state: false,
            is_host: true,
            host_ptr: src_addr.host_ptr.map(|p| p as usize),
            dev_ptr: src_addr.dev_ptr,
            offset: 0,
            base_bytes: src_addr.bytes,
            live_state_bytes: None,
        };
        let dst_ep = DmaEndpoint {
            name: "dst_vram".to_string(),
            is_state: false,
            is_host: false,
            host_ptr: None,
            dev_ptr: dst_addr.dev_ptr,
            offset: 0,
            base_bytes: dst_addr.bytes,
            live_state_bytes: None,
        };
        let misaligned_plan = DmaWorkerReactor::spawn(DmaWorkerConfig {
            name: "bad_plan_align".to_string(),
            ctx: Arc::clone(&ctx),
            memory: shared.clone(),
            op: DmaWorkerOp::GatherBatch,
            src: base_ep.clone(),
            dst: dst_ep.clone(),
            plan_host_ptr: (plan_addr.host_ptr.unwrap() as usize) + 4,
            plan_bytes: plan_addr.bytes - 4,
            watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_dev_ptr: done_addr.dev_ptr,
            signal_mode: SignalMode::StreamWriteU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            record_timing: Arc::new(AtomicBool::new(true)),
        })
        .err()
        .expect("must reject 4B-aligned plan_host_ptr");
        assert!(misaligned_plan.to_string().contains("8-byte aligned"), "unexpected error: {misaligned_plan}");

        let misaligned_sig = DmaWorkerReactor::spawn(DmaWorkerConfig {
            name: "bad_sig_align".to_string(),
            ctx: Arc::clone(&ctx),
            memory: shared.clone(),
            op: DmaWorkerOp::GatherBatch,
            src: base_ep.clone(),
            dst: dst_ep.clone(),
            plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
            plan_bytes: plan_addr.bytes,
            watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_dev_ptr: done_addr.dev_ptr + 4,
            signal_mode: SignalMode::StreamWriteU64,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            record_timing: Arc::new(AtomicBool::new(true)),
        })
        .err()
        .expect("must reject 4B-aligned signal_dev_ptr for StreamWriteU64");
        assert!(misaligned_sig.to_string().contains("8-byte aligned"), "unexpected error: {misaligned_sig}");

        // 4. Reject invalid `clear_on_ack` and unpinned host endpoint (`dev_ptr == 0`).
        let bad_clear = DmaWorkerReactor::spawn(DmaWorkerConfig {
            name: "bad_dma_clear".to_string(),
            ctx: Arc::clone(&ctx),
            memory: shared.clone(),
            op: DmaWorkerOp::GatherBatch,
            src: base_ep.clone(),
            dst: dst_ep.clone(),
            plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
            plan_bytes: plan_addr.bytes,
            watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: true,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_dev_ptr: done_addr.dev_ptr,
            signal_mode: SignalMode::StreamWriteU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            record_timing: Arc::new(AtomicBool::new(true)),
        })
        .err()
        .expect("MonotonicU32 with clear_on_ack=true must fail closed");
        assert!(bad_clear.to_string().contains("clear_on_ack"), "unexpected error: {bad_clear}");

        let mut unpinned_ep = base_ep;
        unpinned_ep.dev_ptr = 0;
        let bad_unpinned = DmaWorkerReactor::spawn(DmaWorkerConfig {
            name: "bad_unpinned_host".to_string(),
            ctx: Arc::clone(&ctx),
            memory: shared.clone(),
            op: DmaWorkerOp::GatherBatch,
            src: unpinned_ep,
            dst: dst_ep.clone(),
            plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
            plan_bytes: plan_addr.bytes,
            watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_dev_ptr: done_addr.dev_ptr,
            signal_mode: SignalMode::StreamWriteU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            record_timing: Arc::new(AtomicBool::new(true)),
        })
        .err()
        .expect("unpinned host endpoint (dev_ptr == 0) must fail closed");
        assert!(bad_unpinned.to_string().contains("dev_ptr == 0"), "unexpected error: {bad_unpinned}");

        // 5. VRAM DtoD gather_batch must transfer exact bytes while reporting pcie_bytes == 0 and
        // pcie_transfer_ms (busy_ns) == 0, and `live_bytes()` reads AtomicU64 lock-free.
        let live_cap = Arc::new(AtomicU64::new(65536));
        let mut dtod_src = dst_ep.clone();
        dtod_src.is_state = true;
        dtod_src.live_state_bytes = Some(Arc::clone(&live_cap));
        assert_eq!(dtod_src.live_bytes(), 65536);
        live_cap.store(32768, Ordering::Release);
        assert_eq!(dtod_src.live_bytes(), 32768);
        live_cap.store(65536, Ordering::Release);

        let dtod_reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
            name: "test_dtod_vram".to_string(),
            ctx: Arc::clone(&ctx),
            memory: shared.clone(),
            op: DmaWorkerOp::GatherBatch,
            src: dtod_src,
            dst: dst_ep,
            plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
            plan_bytes: plan_addr.bytes,
            watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_dev_ptr: done_addr.dev_ptr,
            signal_mode: SignalMode::StreamWriteU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            record_timing: Arc::new(AtomicBool::new(true)),
        })
        .expect("spawn DtoD DMA reactor");
        // Write 1024 B copy within dst_vram: [0..1024) -> [4096..5120)
        // SAFETY: `plan_addr`, `ready_addr`, `done_addr` are aligned `host_mapped` buffers.
        unsafe {
            let p = plan_addr.host_ptr.unwrap() as *mut u64;
            *p.add(0) = 1;
            *p.add(1) = 0;
            *p.add(2) = 4096;
            *p.add(3) = 1024;
            (*(ready_addr.host_ptr.unwrap() as *const AtomicU32)).store(0, Ordering::SeqCst);
            (*(done_addr.host_ptr.unwrap() as *const AtomicU32)).store(0, Ordering::SeqCst);
        }
        dtod_reactor.reset_for_step();
        dtod_reactor.arm(1);
        // SAFETY: `ready_addr` and `done_addr` are coherent aligned u32 mailboxes.
        unsafe {
            (*(ready_addr.host_ptr.unwrap() as *const AtomicU32)).store(1, Ordering::Release);
            let done_atom = &*(done_addr.host_ptr.unwrap() as *const AtomicU32);
            while done_atom.load(Ordering::Acquire) < 1 {
                std::hint::spin_loop();
            }
        }
        dtod_reactor.quiesce();
        assert!(dtod_reactor.take_error().is_none());
        assert_eq!(dtod_reactor.dispatch_count(), 1);
        assert_eq!(dtod_reactor.bytes_transferred(), 0, "VRAM DtoD must NOT be counted as pcie_bytes");
        assert_eq!(dtod_reactor.busy_ns(), 0, "VRAM DtoD must NOT be counted as pcie_transfer_ms");

        // 6. Disabling `record_timing` skips CUDA timing events (`busy_ns == 0`) while still
        // transferring contiguous coalesced intervals accurately.
        {
            let record_flag = Arc::new(AtomicBool::new(false));
            let reactor = DmaWorkerReactor::spawn(DmaWorkerConfig {
                name: "test_dma_notiming_coalesce".to_string(),
                ctx: Arc::clone(&ctx),
                memory: shared.clone(),
                op: DmaWorkerOp::GatherBatch,
                src: DmaEndpoint {
                    name: "src_host".to_string(),
                    is_state: false,
                    is_host: true,
                    host_ptr: src_addr.host_ptr.map(|p| p as usize),
                    dev_ptr: src_addr.dev_ptr,
                    offset: 0,
                    base_bytes: src_addr.bytes,
                    live_state_bytes: None,
                },
                dst: DmaEndpoint {
                    name: "dst_vram".to_string(),
                    is_state: false,
                    is_host: false,
                    host_ptr: None,
                    dev_ptr: dst_addr.dev_ptr,
                    offset: 0,
                    base_bytes: dst_addr.bytes,
                    live_state_bytes: None,
                },
                plan_host_ptr: plan_addr.host_ptr.unwrap() as usize,
                plan_bytes: plan_addr.bytes,
                watch_host_ptr: ready_addr.host_ptr.unwrap() as usize,
                watch_mode: WatchMode::MonotonicU32,
                clear_on_ack: false,
                signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
                signal_dev_ptr: done_addr.dev_ptr,
                signal_mode: SignalMode::StreamWriteU32,
                signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
                pin_core: None,
                spin_budget: 4096,
                record_timing: Arc::clone(&record_flag),
            })
            .expect("spawn no-timing coalescing reactor");
            let zeros = vec![0u8; 65536];
            shared.copy_h2d("dst_vram", &zeros).expect("zero dst_vram");
            shared.reset_mailboxes();
            reactor.reset_for_step();
            reactor.arm(10);
            let plan_u32 = plan_addr.host_ptr.unwrap() as *mut u32;
            let plan_u64 = plan_addr.host_ptr.unwrap() as *mut u64;
            // SAFETY: `plan_addr`, `ready_addr`, `done_addr` are valid 64B-aligned mailbox buffers.
            unsafe {
                // Two contiguous entries [2048..4096)->[0..2048) and [4096..6144)->[2048..4096)
                // plus one discontiguous entry [16384..17408)->[8192..9216).
                std::ptr::write_volatile(plan_u32, 3);
                std::ptr::write_volatile(plan_u32.add(1), 0);
                std::ptr::write_volatile(plan_u64.add(1), 2048);
                std::ptr::write_volatile(plan_u64.add(2), 0);
                std::ptr::write_volatile(plan_u64.add(3), 2048);
                std::ptr::write_volatile(plan_u64.add(4), 4096);
                std::ptr::write_volatile(plan_u64.add(5), 2048);
                std::ptr::write_volatile(plan_u64.add(6), 2048);
                std::ptr::write_volatile(plan_u64.add(7), 16384);
                std::ptr::write_volatile(plan_u64.add(8), 8192);
                std::ptr::write_volatile(plan_u64.add(9), 1024);
                (*(ready_addr.host_ptr.unwrap() as *const AtomicU32)).store(1, Ordering::Release);
                let done_atom = &*(done_addr.host_ptr.unwrap() as *const AtomicU32);
                while done_atom.load(Ordering::Acquire) < 1 {
                    std::hint::spin_loop();
                }
            }
            reactor.quiesce();
            assert!(reactor.take_error().is_none());
            assert_eq!(reactor.bytes_transferred(), 5120);
            assert_eq!(reactor.busy_ns(), 0, "record_timing == false must emit zero CUDA timing events");
            let mut vram_back = vec![0u8; 65536];
            shared.copy_d2h("dst_vram", &mut vram_back).expect("read dst_vram");
            assert_eq!(&vram_back[0..4096], &src_data[2048..6144]);
            assert_eq!(&vram_back[8192..9216], &src_data[16384..17408]);

            // 7. All-or-nothing pre-validation: entry[0] valid, entry[1] OOB -> ZERO bytes written!
            shared.copy_h2d("dst_vram", &zeros).expect("zero dst_vram");
            shared.reset_mailboxes();
            reactor.reset_for_step();
            reactor.arm(11);
            // SAFETY: `plan_addr`, `ready_addr`, `done_addr` are valid 64B-aligned mailbox buffers.
            unsafe {
                std::ptr::write_volatile(plan_u32, 2);
                std::ptr::write_volatile(plan_u32.add(1), 0);
                // Entry 0: valid 2048B copy
                std::ptr::write_volatile(plan_u64.add(1), 0);
                std::ptr::write_volatile(plan_u64.add(2), 0);
                std::ptr::write_volatile(plan_u64.add(3), 2048);
                // Entry 1: out-of-bounds dst offset (exceeds 65536 B)
                std::ptr::write_volatile(plan_u64.add(4), 0);
                std::ptr::write_volatile(plan_u64.add(5), 65536);
                std::ptr::write_volatile(plan_u64.add(6), 1024);
                (*(ready_addr.host_ptr.unwrap() as *const AtomicU32)).store(1, Ordering::Release);
                let done_atom = &*(done_addr.host_ptr.unwrap() as *const AtomicU32);
                while done_atom.load(Ordering::Acquire) < 1 {
                    std::hint::spin_loop();
                }
            }
            reactor.quiesce();
            assert!(reactor.take_error().is_some(), "OOB entry[1] must record error");
            shared.copy_d2h("dst_vram", &mut vram_back).expect("read dst_vram");
            assert!(vram_back.iter().all(|&b| b == 0), "invalid entry[1] must prevent partial copy of valid entry[0]");
        }
    }

    #[test]
    fn dma_interval_coalescer_merges_contiguous_runs_only() {
        let mut cur = DmaCopyInterval { src_off: 1024, dst_off: 0, num_bytes: 2048 };
        assert!(try_coalesce_interval(&mut cur, DmaCopyInterval { src_off: 3072, dst_off: 2048, num_bytes: 4096 }));
        assert_eq!(cur, DmaCopyInterval { src_off: 1024, dst_off: 0, num_bytes: 6144 });

        // Non-contiguous dst_off must NOT merge.
        assert!(!try_coalesce_interval(&mut cur, DmaCopyInterval { src_off: 7168, dst_off: 8192, num_bytes: 1024 }));
        // Non-contiguous src_off must NOT merge.
        assert!(!try_coalesce_interval(&mut cur, DmaCopyInterval { src_off: 8192, dst_off: 6144, num_bytes: 1024 }));
        assert_eq!(cur, DmaCopyInterval { src_off: 1024, dst_off: 0, num_bytes: 6144 });
    }
}
