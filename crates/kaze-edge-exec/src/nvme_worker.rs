//! Resident asynchronous NVMe `O_DIRECT` + `io_uring`/AIO gather worker (`workers(device="nvme")`).
//!
//! Polls a `host_mapped` doorbell (`monotonic_u32`/`u64` or `nonzero_u32`/`u64`), executes
//! `extern:nvme_gather_fixed` via `ExecMemory::nvme_gather_fixed` (`kaze-edge-mem` LBA-sorted
//! 4096B sector-deduplicated `io_uring`/AIO `O_DIRECT` reads, or transparent host `memcpy`
//! fast-path when the source buffer did not overflow `--ram-budget`), honors cooperative
//! `cancelable` cancellation on step quiesce, and releases `signal.buf` back to the GPU Graph.

use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use kaze_edge_manifest::{SignalMode, SignalValue, WatchMode};

use crate::cpu_worker::{
    check_ptr_align, pin_current_thread_to_cpu, poll_doorbell, required_signal_align, required_watch_align,
    validate_watch_clear_on_ack, write_signal, WORKER_IDLE_PARK_MS,
};
use crate::memory::{ExecMemory, SharedExecMemory};
use crate::ExecError;

/// Configuration for spawning a resident `NvmeWorkerReactor`.
pub struct NvmeWorkerConfig {
    pub name: String,
    pub memory: SharedExecMemory,
    pub src_buf_name: String,
    /// Constant base byte offset added to every gather request offset (from `worker.args[0].offset`).
    pub src_base_offset: u64,
    pub req_host_ptr: usize,
    pub req_bytes: u64,
    pub dst_host_ptr: usize,
    pub dst_bytes: u64,
    pub default_row_bytes: usize,
    pub cancelable: bool,
    pub watch_host_ptr: usize,
    pub watch_mode: WatchMode,
    pub clear_on_ack: bool,
    pub signal_host_ptr: usize,
    pub signal_mode: SignalMode,
    pub signal_value: SignalValue,
    /// Optional dedicated physical core outside pinned CPU compute worker cores (None = OS-scheduled).
    pub pin_core: Option<u32>,
    pub spin_budget: u64,
    /// Optional shared engine cooperative cancellation flag mirrored into `ctrl.cancel`.
    pub shared_cancel: Option<Arc<AtomicU32>>,
}

struct NvmeControl {
    armed: AtomicBool,
    in_dispatch: AtomicBool,
    quiesce_req: AtomicBool,
    parked: AtomicBool,
    quiesce_waiters: AtomicBool,
    cancel: AtomicBool,
    shared_cancel: Option<Arc<AtomicU32>>,
    shutdown: AtomicBool,
    has_error: AtomicBool,
    last_monotonic: AtomicU64,
    dispatches: AtomicU64,
    unique_sectors: AtomicU64,
    bytes_read_odirect: AtomicU64,
    busy_ns: AtomicU64,
    state_mu: Mutex<()>,
    state_cv: Condvar,
    idle_cv: Condvar,
    last_error: Mutex<Option<String>>,
}

/// Active resident NVMe worker servicing `extern:nvme_gather_fixed`.
pub struct NvmeWorkerReactor {
    pub name: String,
    cancelable: bool,
    ctrl: Arc<NvmeControl>,
    thread: Option<JoinHandle<()>>,
}

impl NvmeWorkerReactor {
    pub fn spawn(cfg: NvmeWorkerConfig) -> Result<Self, ExecError> {
        validate_watch_clear_on_ack(&cfg.name, cfg.watch_mode, cfg.clear_on_ack)?;
        if cfg.watch_host_ptr == 0 || cfg.signal_host_ptr == 0 || cfg.req_host_ptr == 0 || cfg.dst_host_ptr == 0 {
            return Err(ExecError::Worker(format!(
                "nvme worker `{}`: watch, signal, req, and dst host pointers must be non-null",
                cfg.name
            )));
        }
        check_ptr_align(&cfg.name, "req_host_ptr", cfg.req_host_ptr as u64, std::mem::align_of::<u64>())?;
        check_ptr_align(&cfg.name, "watch_host_ptr", cfg.watch_host_ptr as u64, required_watch_align(cfg.watch_mode))?;
        check_ptr_align(
            &cfg.name,
            "signal_host_ptr",
            cfg.signal_host_ptr as u64,
            required_signal_align(cfg.signal_mode),
        )?;

        let ctrl = Arc::new(NvmeControl {
            armed: AtomicBool::new(false),
            in_dispatch: AtomicBool::new(false),
            quiesce_req: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            quiesce_waiters: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
            shared_cancel: cfg.shared_cancel.clone(),
            shutdown: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            last_monotonic: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            unique_sectors: AtomicU64::new(0),
            bytes_read_odirect: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            state_mu: Mutex::new(()),
            state_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            last_error: Mutex::new(None),
        });

        let name_clone = cfg.name.clone();
        let cancelable = cfg.cancelable;
        let ctrl_clone = Arc::clone(&ctrl);

        let thread = thread::Builder::new()
            .name(format!("kaze-nvme-{}", cfg.name))
            .spawn(move || {
                if let Some(core) = cfg.pin_core {
                    pin_current_thread_to_cpu(core);
                }
                nvme_reactor_loop(cfg, ctrl_clone);
            })
            .map_err(|e| ExecError::Worker(format!("failed to spawn nvme reactor: {e}")))?;

        Ok(Self { name: name_clone, cancelable, ctrl, thread: Some(thread) })
    }

    pub fn reset_for_step(&self) {
        self.ctrl.last_monotonic.store(0, Ordering::SeqCst);
        self.ctrl.cancel.store(false, Ordering::SeqCst);
        if self.ctrl.has_error.swap(false, Ordering::AcqRel) {
            let mut err = self.ctrl.last_error.lock().unwrap_or_else(|e| e.into_inner());
            *err = None;
        }
    }

    pub fn arm(&self, _step_id: u64) {
        self.ctrl.quiesce_req.store(false, Ordering::Release);
        let pre_cancelled =
            self.cancelable && self.ctrl.shared_cancel.as_ref().is_some_and(|f| f.load(Ordering::Acquire) != 0);
        self.ctrl.cancel.store(pre_cancelled, Ordering::Release);
        self.ctrl.armed.store(true, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.state_cv.notify_all();
        }
    }

    /// Cooperatively cancels any in-flight or imminent `O_DIRECT` gather when `cancelable == true`.
    pub fn request_cancel(&self) {
        if self.cancelable {
            self.ctrl.cancel.store(true, Ordering::Release);
        }
    }

    /// Disarms the NVMe worker, cooperatively cancelling any in-flight `O_DIRECT` gather if
    /// `cancelable == true`, and waits until the reactor thread enters the disarmed path and
    /// resets `seq = 0`.
    pub fn quiesce(&self) {
        if self.cancelable {
            self.ctrl.cancel.store(true, Ordering::Release);
        }
        self.ctrl.quiesce_req.store(true, Ordering::SeqCst);
        self.ctrl.armed.store(false, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.state_cv.notify_all();
        }
        let mut spins = 0u32;
        while (self.ctrl.in_dispatch.load(Ordering::Acquire) || self.ctrl.quiesce_req.load(Ordering::Acquire))
            && !self.ctrl.shutdown.load(Ordering::Acquire)
        {
            if spins < 2048 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let mut g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                self.ctrl.quiesce_waiters.store(true, Ordering::SeqCst);
                while (self.ctrl.in_dispatch.load(Ordering::SeqCst) || self.ctrl.quiesce_req.load(Ordering::SeqCst))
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

    pub fn unique_sectors(&self) -> u64 {
        self.ctrl.unique_sectors.load(Ordering::Relaxed)
    }

    pub fn bytes_read_odirect(&self) -> u64 {
        self.ctrl.bytes_read_odirect.load(Ordering::Relaxed)
    }

    pub fn busy_ns(&self) -> u64 {
        self.ctrl.busy_ns.load(Ordering::Relaxed)
    }
}

impl Drop for NvmeWorkerReactor {
    fn drop(&mut self) {
        {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.cancel.store(true, Ordering::Release);
            self.ctrl.shutdown.store(true, Ordering::Release);
            self.ctrl.armed.store(false, Ordering::Release);
            self.ctrl.quiesce_req.store(false, Ordering::Release);
            self.ctrl.state_cv.notify_all();
            self.ctrl.idle_cv.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn nvme_reactor_loop(cfg: NvmeWorkerConfig, ctrl: Arc<NvmeControl>) {
    let spin_budget = cfg.spin_budget.max(1024);
    let mut offsets: Vec<u64> = Vec::with_capacity(64);
    let mut seq = 0u64;
    let mut idle_spins = 0u64;

    loop {
        if ctrl.shutdown.load(Ordering::Acquire) {
            return;
        }

        if !ctrl.armed.load(Ordering::Acquire) {
            idle_spins = 0;
            seq = 0;
            if ctrl.quiesce_req.load(Ordering::Acquire) {
                ctrl.quiesce_req.store(false, Ordering::SeqCst);
                if ctrl.quiesce_waiters.load(Ordering::SeqCst) {
                    let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                    ctrl.idle_cv.notify_all();
                }
            }
            let idle_start = Instant::now();
            let mut grace_spins = 0u32;
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::Acquire)
                && !ctrl.quiesce_req.load(Ordering::Acquire)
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
                || ctrl.quiesce_req.load(Ordering::Acquire)
            {
                continue;
            }
            let mut guard = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.parked.store(true, Ordering::SeqCst);
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::SeqCst)
                && !ctrl.quiesce_req.load(Ordering::SeqCst)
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

            // Ensure all GPU/CPU writes to `req_buf` prior to doorbell are visible.
            fence(Ordering::Acquire);

            let cancel_opt = if cfg.cancelable {
                if cfg.shared_cancel.as_ref().is_some_and(|f| f.load(Ordering::Acquire) != 0) {
                    ctrl.cancel.store(true, Ordering::Release);
                }
                Some(&ctrl.cancel)
            } else {
                None
            };
            let t_io = Instant::now();
            let res = execute_nvme_gather(&cfg, &mut offsets, cancel_opt);
            let elapsed_ns = t_io.elapsed().as_nanos() as u64;
            ctrl.dispatches.fetch_add(1, Ordering::Relaxed);

            match res {
                Ok(stats) => {
                    // Only attribute time to `nvme_io_ms` when real `O_DIRECT` NVMe bytes were read
                    // (excluding RAM fast-path `memcpy` and empty `count == 0` no-ops).
                    if stats.bytes_read_odirect > 0 {
                        ctrl.busy_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
                    }
                    ctrl.unique_sectors.fetch_add(stats.unique_sectors_read as u64, Ordering::Relaxed);
                    ctrl.bytes_read_odirect.fetch_add(stats.bytes_read_odirect, Ordering::Relaxed);
                }
                Err(e) => {
                    let mut err = ctrl.last_error.lock().unwrap_or_else(|x| x.into_inner());
                    if err.is_none() {
                        *err = Some(format!("nvme worker `{}`: {e}", cfg.name));
                    }
                    ctrl.has_error.store(true, Ordering::Release);
                }
            }

            // Release completion signal to `host_mapped` mailbox (globally orders writes to
            // staging buffer before GPU `memop:wait` observes completion!).
            write_signal(cfg.signal_host_ptr, cfg.signal_mode, cfg.signal_value, cfg.watch_mode, watch_val, seq);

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

fn execute_nvme_gather(
    cfg: &NvmeWorkerConfig,
    offsets: &mut Vec<u64>,
    cancel: Option<&AtomicBool>,
) -> Result<kaze_edge_mem::NvmeGatherStats, ExecError> {
    if cfg.req_bytes < 8 {
        return Err(ExecError::InvalidArg(format!(
            "nvme_gather_fixed req buffer too small ({} B < 8 B header)",
            cfg.req_bytes
        )));
    }
    let req = cfg.req_host_ptr as *const u8;
    // SAFETY: `cfg.req_bytes >= 8` and 8-byte alignment of `req_host_ptr` were verified in `spawn`.
    let count = unsafe { std::ptr::read_volatile(req as *const u32) } as usize;
    // SAFETY: Offset 4 is 4-byte aligned inside the 8-byte aligned header.
    let hdr_row_bytes = unsafe { std::ptr::read_volatile(req.add(4) as *const u32) } as usize;
    if count == 0 {
        return Ok(kaze_edge_mem::NvmeGatherStats {
            rows_requested: 0,
            unique_sectors_read: 0,
            bytes_read_odirect: 0,
            cancelled: false,
        });
    }

    let row_bytes = if hdr_row_bytes > 0 {
        hdr_row_bytes
    } else if cfg.default_row_bytes > 0 {
        cfg.default_row_bytes
    } else {
        return Err(ExecError::InvalidArg(
            "nvme_gather_fixed: row_bytes is 0 in both req header and worker args".into(),
        ));
    };

    let req_needed = 8u64.saturating_add((count as u64).saturating_mul(8));
    if req_needed > cfg.req_bytes {
        return Err(ExecError::InvalidArg(format!(
            "nvme_gather_fixed count={count} requires {req_needed} B > req_bytes ({} B)",
            cfg.req_bytes
        )));
    }
    let dst_needed = (count as u64).saturating_mul(row_bytes as u64);
    if dst_needed > cfg.dst_bytes {
        return Err(ExecError::InvalidArg(format!(
            "nvme_gather_fixed output ({count} * {row_bytes} = {dst_needed} B) exceeds dst_bytes ({} B)",
            cfg.dst_bytes
        )));
    }

    offsets.clear();
    offsets.reserve(count);
    for i in 0..count {
        // SAFETY: `8 + count * 8 <= cfg.req_bytes` and 8-byte alignment verified above.
        let off = unsafe { std::ptr::read_volatile(req.add(8 + i * 8) as *const u64) };
        let eff_off = cfg.src_base_offset.checked_add(off).ok_or_else(|| {
            ExecError::InvalidArg(format!(
                "nvme_gather_fixed entry[{i}] offset ({} + {off}) overflows u64",
                cfg.src_base_offset
            ))
        })?;
        offsets.push(eff_off);
    }

    // SAFETY: `count * row_bytes <= cfg.dst_bytes` verified above and `dst_host_ptr` is a live writable buffer.
    unsafe { cfg.memory.nvme_gather_fixed(&cfg.src_buf_name, offsets, row_bytes, cfg.dst_host_ptr as *mut u8, cancel) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{verify, Manifest, SignalSpecialValue};
    use kaze_edge_mem::{LoadOptions, MemConfig, MemoryManager, PinMode};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU32;

    fn test_gpu_index() -> i32 {
        std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
    }

    fn write_tiny_safetensors(dir: &std::path::Path, name: &str, data: &[u8], shape: &[usize]) {
        std::fs::create_dir_all(dir).expect("mkdir safetensors");
        let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        let header =
            format!(r#"{{"{name}":{{"dtype":"U8","shape":[{shape_str}],"data_offsets":[0,{}]}}}}"#, data.len());
        let mut hbytes = header.into_bytes();
        while hbytes.len() % 8 != 0 {
            hbytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hbytes.len() + data.len());
        file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hbytes);
        file_bytes.extend_from_slice(data);
        std::fs::write(dir.join("model.safetensors"), file_bytes).expect("write safetensors");
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn nvme_gather_fixed_odirect_overflow_roundtrip() {
        // Table of 2048 rows x 128 B = 262,144 B (256 KiB) with ram_budget = 64 KiB
        // forces `ram.table` to overflow to real 4096B `O_DIRECT` NVMe under spill_dir!
        let json = r#"{
          "schema_version": "edge-1",
          "model": "nvme_unit_test",
          "arenas": {
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "buffers": {
            "ram.table":  { "arena": "ram_pool", "dtype": "u8",  "shape": [2048, 128], "kind": "weight", "overflow_arena": "ssd_ro", "bind": ["table.weight"] },
            "ram.stage":  { "arena": "ram_pool", "dtype": "u8",  "shape": [16, 128],   "kind": "workspace" },
            "mb.req_ids": { "arena": "mailbox",  "dtype": "u64", "shape": [32],        "kind": "workspace", "align": 64 },
            "mb.req":     { "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 },
            "mb.done":    { "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }
          },
          "modules": {},
          "ops": {
            "kick_nvme": {
              "params": ["out buffer<u32>@mailbox", "u32"],
              "impl": { "launches": [{ "entry": "memop:write_u32" }] }
            },
            "wait_nvme": {
              "params": ["in buffer<u32>@mailbox", "u32"],
              "impl": { "launches": [{ "entry": "memop:wait_u32_ge" }] }
            }
          },
          "workers": {
            "nvme_w": {
              "device": "nvme",
              "cancelable": true,
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["ram.table", "mb.req_ids"],
              "writes": ["ram.stage"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ram.table" }, { "buf": "mb.req_ids" }, { "buf": "ram.stage" }, { "u64": 128 }],
              "signal": { "buf": "mb.done", "mode": "store_release_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "p": {
              "active_workers": ["nvme_w"],
              "calls": [
                { "op": "kick_nvme", "triggers_worker": "nvme_w", "args": [{ "buf": "mb.req" }, { "u32": 1 }] },
                { "op": "wait_nvme", "args": [{ "buf": "mb.done" }, { "u32": 1 }] }
              ]
            }
          }
        }"#;
        let manifest = Manifest::from_json_str(json).expect("valid nvme test manifest");
        let verified = verify(&manifest, None).expect("verify nvme test manifest");

        let table_bytes = 2048 * 128;
        let mut table = vec![0u8; table_bytes];
        for row in 0..2048usize {
            for col in 0..128usize {
                table[row * 128 + col] = ((row.wrapping_mul(17) ^ col.wrapping_mul(31)) & 0xFF) as u8;
            }
        }
        let pid = std::process::id();
        let wdir = std::env::temp_dir().join(format!("kaze_edge_nvme_test_wt_{pid}"));
        let spill_root = std::env::var_os("KAZE_EDGE_SPILL_DIR")
            .map(PathBuf::from)
            .filter(|p| std::fs::create_dir_all(p).is_ok())
            .unwrap_or_else(|| std::env::temp_dir().join("kaze-edge-spill"));
        let spill_dir = spill_root.join(format!("unit_nvme_{pid}"));
        let _ = std::fs::create_dir_all(&spill_dir);
        write_tiny_safetensors(&wdir, "table.weight", &table, &[2048, 128]);

        let gpu = test_gpu_index();
        let mem_cfg = MemConfig {
            ram_budget_bytes: 64 * 1024, // 64 KiB < 256 KiB table -> overflows `ram.table`!
            gpu_numa_node: -1,
        };
        let mut mgr = MemoryManager::allocate_with_pin_mode(
            gpu,
            &verified,
            mem_cfg,
            &BTreeMap::new(),
            None,
            PinMode::PinAfterFill,
        )
        .expect("allocate MemoryManager");
        mgr.set_nvme_spill_dir(spill_dir.clone());
        assert!(mgr.is_overflowed("ram.table"), "ram.table must overflow to ssd_ro");
        mgr.load_weights_with_options(
            &verified,
            &wdir,
            LoadOptions { pin_mode: PinMode::PinAfterFill, pre_evict_page_cache: false, num_threads: Some(2) },
        )
        .expect("load overflowed weight to O_DIRECT NVMe");
        mgr.pin_all_host_pinned().expect("pin host_pinned");

        let req_addr = *mgr.buffer("mb.req_ids").unwrap();
        let stage_addr = *mgr.buffer("ram.stage").unwrap();
        let watch_addr = *mgr.buffer("mb.req").unwrap();
        let done_addr = *mgr.buffer("mb.done").unwrap();

        let shared = SharedExecMemory::new(Box::new(mgr));
        let reactor = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
            name: "test_nvme_gather".to_string(),
            memory: shared.clone(),
            src_buf_name: "ram.table".to_string(),
            src_base_offset: 0,
            req_host_ptr: req_addr.host_ptr.unwrap() as usize,
            req_bytes: req_addr.bytes,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            cancelable: true,
            watch_host_ptr: watch_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
            pin_core: None,
            spin_budget: 4096,
            shared_cancel: None,
        })
        .expect("spawn nvme reactor");

        shared.reset_mailboxes();
        reactor.reset_for_step();
        reactor.arm(1);

        // Request 16 rows (16 x 128 B sparse gather), out-of-order + duplicate sector.
        let rows: [usize; 16] = [2047, 0, 1, 33, 512, 1023, 1024, 15, 777, 1999, 32, 34, 64, 128, 255, 1700];
        let req_u32 = req_addr.host_ptr.unwrap() as *mut u32;
        let req_u64 = req_addr.host_ptr.unwrap() as *mut u64;
        // SAFETY: `watch_addr` and `done_addr` are 64B-aligned 4-byte mailbox buffers owned by `shared`.
        let watch = unsafe { &*(watch_addr.host_ptr.unwrap() as *const AtomicU32) };
        // SAFETY: `done_addr` is a 64B-aligned 4-byte mailbox buffer owned by `shared`.
        let done = unsafe { &*(done_addr.host_ptr.unwrap() as *const AtomicU32) };

        // SAFETY: `mb.req_ids` has 32 u64s (256 B); header + 16 offsets use 136 B <= 256 B.
        unsafe {
            std::ptr::write_volatile(req_u32, 16);
            std::ptr::write_volatile(req_u32.add(1), 128);
            for (i, &r) in rows.iter().enumerate() {
                std::ptr::write_volatile(req_u64.add(1 + i), (r * 128) as u64);
            }
        }
        watch.store(1, Ordering::Release);
        while done.load(Ordering::Acquire) < 1 {
            std::hint::spin_loop();
        }

        // Also test empty count=0 no-op with monotonic jump to 4.
        // SAFETY: Header offsets 0 and 4 lie inside `mb.req_ids`.
        unsafe {
            std::ptr::write_volatile(req_u32, 0);
            std::ptr::write_volatile(req_u32.add(1), 128);
        }
        watch.store(4, Ordering::Release);
        while done.load(Ordering::Acquire) < 4 {
            std::hint::spin_loop();
        }

        reactor.quiesce();
        assert!(reactor.take_error().is_none());
        assert_eq!(reactor.dispatch_count(), 2);
        assert!(reactor.unique_sectors() > 0, "must perform real O_DIRECT NVMe reads");
        assert!(reactor.bytes_read_odirect() > 0);

        let mut gathered = vec![0u8; 16 * 128];
        shared.copy_d2h("ram.stage", &mut gathered).expect("read staging buffer");
        for (i, &r) in rows.iter().enumerate() {
            assert_eq!(
                &gathered[i * 128..(i + 1) * 128],
                &table[r * 128..(r + 1) * 128],
                "mismatch on gathered row {i} (src row {r})"
            );
        }

        // Verify spawn rejects misaligned req_host_ptr (4B offset) and watch_host_ptr (4B offset for u64).
        let bad_req = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
            name: "bad_nvme_req_align".to_string(),
            memory: shared.clone(),
            src_buf_name: "ram.table".to_string(),
            src_base_offset: 0,
            req_host_ptr: (req_addr.host_ptr.unwrap() as usize) + 4,
            req_bytes: req_addr.bytes - 4,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            cancelable: true,
            watch_host_ptr: watch_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            shared_cancel: None,
        })
        .err()
        .expect("must reject 4B-aligned req_host_ptr");
        assert!(bad_req.to_string().contains("8-byte aligned"), "unexpected error: {bad_req}");

        let bad_watch = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
            name: "bad_nvme_watch_align".to_string(),
            memory: shared.clone(),
            src_buf_name: "ram.table".to_string(),
            src_base_offset: 0,
            req_host_ptr: req_addr.host_ptr.unwrap() as usize,
            req_bytes: req_addr.bytes,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            cancelable: true,
            watch_host_ptr: (watch_addr.host_ptr.unwrap() as usize) + 4,
            watch_mode: WatchMode::MonotonicU64,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            shared_cancel: None,
        })
        .err()
        .expect("must reject 4B-aligned watch_host_ptr for MonotonicU64");
        assert!(bad_watch.to_string().contains("8-byte aligned"), "unexpected error: {bad_watch}");

        // Verify invalid `clear_on_ack` fails closed.
        let bad_clear = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
            name: "bad_nvme_clear".to_string(),
            memory: shared.clone(),
            src_buf_name: "ram.table".to_string(),
            src_base_offset: 0,
            req_host_ptr: req_addr.host_ptr.unwrap() as usize,
            req_bytes: req_addr.bytes,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            cancelable: true,
            watch_host_ptr: watch_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::NonzeroU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
            shared_cancel: None,
        })
        .err()
        .expect("NonzeroU32 with clear_on_ack=false must fail closed");
        assert!(bad_clear.to_string().contains("clear_on_ack"), "unexpected error: {bad_clear}");

        // Verify non-zero `src_base_offset` shifts gather offsets cleanly.
        let base_row = 100usize;
        let offset_reactor = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
            name: "offset_nvme".to_string(),
            memory: shared.clone(),
            src_buf_name: "ram.table".to_string(),
            src_base_offset: (base_row * 128) as u64,
            req_host_ptr: req_addr.host_ptr.unwrap() as usize,
            req_bytes: req_addr.bytes,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            cancelable: false,
            watch_host_ptr: watch_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
            pin_core: None,
            spin_budget: 1024,
            shared_cancel: None,
        })
        .expect("spawn offset NVMe reactor");
        // SAFETY: `req_addr`, `watch_addr`, `done_addr` are aligned `host_mapped` buffers.
        unsafe {
            let p = req_addr.host_ptr.unwrap() as *mut u64;
            *p.add(0) = (128u64 << 32) | 2u64;
            *p.add(1) = 0; // -> row 100
            *p.add(2) = 5 * 128; // -> row 105
            (*(watch_addr.host_ptr.unwrap() as *const AtomicU32)).store(0, Ordering::SeqCst);
            (*(done_addr.host_ptr.unwrap() as *const AtomicU32)).store(0, Ordering::SeqCst);
        }
        offset_reactor.reset_for_step();
        offset_reactor.arm(1);
        // SAFETY: Aligned coherent u32 mailboxes.
        unsafe {
            (*(watch_addr.host_ptr.unwrap() as *const AtomicU32)).store(1, Ordering::Release);
            let done_atom = &*(done_addr.host_ptr.unwrap() as *const AtomicU32);
            while done_atom.load(Ordering::Acquire) < 1 {
                std::hint::spin_loop();
            }
        }
        offset_reactor.quiesce();
        assert!(offset_reactor.take_error().is_none());
        let mut off_out = vec![0u8; 2 * 128];
        shared.copy_d2h_offset("ram.stage", 0, &mut off_out).expect("read offset stage");
        assert_eq!(&off_out[0..128], &table[100 * 128..101 * 128]);
        assert_eq!(&off_out[128..256], &table[105 * 128..106 * 128]);

        // Verify count == 0 dispatch adds 0 ns to `busy_ns` (`nvme_io_ms == 0` when bytes_read == 0).
        let busy_before = offset_reactor.busy_ns();
        // SAFETY: `req_addr`, `watch_addr`, `done_addr` are aligned `host_mapped` buffers.
        unsafe {
            let p = req_addr.host_ptr.unwrap() as *mut u64;
            *p.add(0) = 0;
            (*(watch_addr.host_ptr.unwrap() as *const AtomicU32)).store(0, Ordering::SeqCst);
            (*(done_addr.host_ptr.unwrap() as *const AtomicU32)).store(0, Ordering::SeqCst);
        }
        offset_reactor.reset_for_step();
        offset_reactor.arm(2);
        // SAFETY: Aligned coherent u32 mailboxes.
        unsafe {
            (*(watch_addr.host_ptr.unwrap() as *const AtomicU32)).store(1, Ordering::Release);
            let done_atom = &*(done_addr.host_ptr.unwrap() as *const AtomicU32);
            while done_atom.load(Ordering::Acquire) < 1 {
                std::hint::spin_loop();
            }
        }
        offset_reactor.quiesce();
        assert_eq!(offset_reactor.busy_ns(), busy_before, "0-byte NVMe gather must not inflate nvme_io_ms");
        drop(offset_reactor);

        drop(reactor);
        drop(shared);
        let _ = std::fs::remove_dir_all(&wdir);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }
}
