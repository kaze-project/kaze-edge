//! Resident asynchronous NVMe `O_DIRECT` + `io_uring`/AIO gather worker (`workers(device="nvme")`).
//!
//! Polls a `host_mapped` doorbell (`monotonic_u32`/`u64` or `nonzero_u32`/`u64`), executes
//! `extern:nvme_gather_fixed` via `ExecMemory::nvme_gather_fixed` (`kern-edge-mem` LBA-sorted
//! 4096B sector-deduplicated `io_uring`/AIO `O_DIRECT` reads, or transparent host `memcpy`
//! fast-path when the source buffer did not overflow `--ram-budget`), honors cooperative
//! `cancelable` cancellation on step quiesce, and releases `signal.buf` back to the GPU Graph.

use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use kern_edge_manifest::{SignalMode, SignalValue, WatchMode};

use crate::cpu_worker::{
    check_ptr_align, pin_current_thread_to_cpu, poll_doorbell, required_signal_align, required_watch_align,
    write_signal,
};
use crate::memory::{ExecMemory, SharedExecMemory};
use crate::ExecError;

/// Configuration for spawning a resident `NvmeWorkerReactor`.
pub struct NvmeWorkerConfig {
    pub name: String,
    pub memory: SharedExecMemory,
    pub src_buf_name: String,
    pub req_host_ptr: usize,
    pub req_bytes: u64,
    pub dst_host_ptr: usize,
    pub dst_bytes: u64,
    pub default_row_bytes: usize,
    pub queue_depth: u32,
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
}

struct NvmeControl {
    armed: AtomicBool,
    in_dispatch: AtomicBool,
    quiesce_req: AtomicBool,
    cancel: AtomicBool,
    shutdown: AtomicBool,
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
            cancel: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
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
            .name(format!("kern-nvme-{}", cfg.name))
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
        let mut err = self.ctrl.last_error.lock().unwrap_or_else(|e| e.into_inner());
        *err = None;
    }

    pub fn arm(&self, _step_id: u64) {
        let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.ctrl.quiesce_req.store(false, Ordering::Release);
        self.ctrl.cancel.store(false, Ordering::Release);
        self.ctrl.armed.store(true, Ordering::Release);
        self.ctrl.state_cv.notify_all();
    }

    /// Disarms the NVMe worker, cooperatively cancelling any in-flight `O_DIRECT` gather if
    /// `cancelable == true`, and waits until the reactor thread enters the disarmed path and
    /// resets `seq = 0`.
    pub fn quiesce(&self) {
        let mut g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
        if self.cancelable {
            self.ctrl.cancel.store(true, Ordering::Release);
        }
        self.ctrl.quiesce_req.store(true, Ordering::Release);
        self.ctrl.armed.store(false, Ordering::Release);
        self.ctrl.state_cv.notify_all();
        while (self.ctrl.in_dispatch.load(Ordering::Acquire) || self.ctrl.quiesce_req.load(Ordering::Acquire))
            && !self.ctrl.shutdown.load(Ordering::Acquire)
        {
            g = self.ctrl.idle_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn take_error(&self) -> Option<String> {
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
    let mut offsets: Vec<u64> = Vec::with_capacity(cfg.queue_depth.max(64) as usize);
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
                let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                ctrl.quiesce_req.store(false, Ordering::Release);
                ctrl.idle_cv.notify_all();
            }
            let mut guard = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::Acquire)
                && !ctrl.quiesce_req.load(Ordering::Acquire)
            {
                guard = ctrl.state_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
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

            let cancel_opt = if cfg.cancelable { Some(&ctrl.cancel) } else { None };
            let t_io = Instant::now();
            let res = execute_nvme_gather(&cfg, &mut offsets, cancel_opt);
            ctrl.busy_ns.fetch_add(t_io.elapsed().as_nanos() as u64, Ordering::Relaxed);
            ctrl.dispatches.fetch_add(1, Ordering::Relaxed);

            match res {
                Ok(stats) => {
                    ctrl.unique_sectors.fetch_add(stats.unique_sectors_read as u64, Ordering::Relaxed);
                    ctrl.bytes_read_odirect.fetch_add(stats.bytes_read_odirect, Ordering::Relaxed);
                }
                Err(e) => {
                    let mut err = ctrl.last_error.lock().unwrap_or_else(|x| x.into_inner());
                    if err.is_none() {
                        *err = Some(format!("nvme worker `{}`: {e}", cfg.name));
                    }
                }
            }

            // Release completion signal to `host_mapped` mailbox (globally orders writes to
            // staging buffer before GPU `memop:wait` observes completion!).
            write_signal(cfg.signal_host_ptr, cfg.signal_mode, cfg.signal_value, cfg.watch_mode, watch_val, seq);

            {
                let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                ctrl.in_dispatch.store(false, Ordering::Release);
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
) -> Result<kern_edge_mem::NvmeGatherStats, ExecError> {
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
        return Ok(kern_edge_mem::NvmeGatherStats {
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
        offsets.push(off);
    }

    // SAFETY: `count * row_bytes <= cfg.dst_bytes` verified above and `dst_host_ptr` is a live writable buffer.
    unsafe { cfg.memory.nvme_gather_fixed(&cfg.src_buf_name, offsets, row_bytes, cfg.dst_host_ptr as *mut u8, cancel) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::{verify, Manifest, SignalSpecialValue};
    use kern_edge_mem::{LoadOptions, MemConfig, MemoryManager, PinMode};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU32;

    fn test_gpu_index() -> i32 {
        std::env::var("KERN_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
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
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "touch": {
              "params": ["in buffer<u8>@ram_pool", "out buffer<u8>@ram_pool", "in buffer<u64>@mailbox", "out buffer<u32>@mailbox", "out buffer<u32>@mailbox"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": {
              "init": true,
              "calls": [{
                "op": "touch",
                "args": [{ "buf": "ram.table" }, { "buf": "ram.stage" }, { "buf": "mb.req_ids" }, { "buf": "mb.req" }, { "buf": "mb.done" }]
              }]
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
        let wdir = std::env::temp_dir().join(format!("kern_edge_nvme_test_wt_{pid}"));
        let spill_root = std::env::var_os("KERN_EDGE_SPILL_DIR")
            .map(PathBuf::from)
            .filter(|p| std::fs::create_dir_all(p).is_ok())
            .unwrap_or_else(|| std::env::temp_dir().join("kern-edge-spill"));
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
            LoadOptions {
                pin_mode: PinMode::PinAfterFill,
                pre_evict_page_cache: false,
                num_threads: Some(2),
                manifest_sha256: None,
            },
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
            req_host_ptr: req_addr.host_ptr.unwrap() as usize,
            req_bytes: req_addr.bytes,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            queue_depth: 64,
            cancelable: true,
            watch_host_ptr: watch_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
            pin_core: None,
            spin_budget: 4096,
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
            req_host_ptr: (req_addr.host_ptr.unwrap() as usize) + 4,
            req_bytes: req_addr.bytes - 4,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            queue_depth: 64,
            cancelable: true,
            watch_host_ptr: watch_addr.host_ptr.unwrap() as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
        })
        .err()
        .expect("must reject 4B-aligned req_host_ptr");
        assert!(bad_req.to_string().contains("8-byte aligned"), "unexpected error: {bad_req}");

        let bad_watch = NvmeWorkerReactor::spawn(NvmeWorkerConfig {
            name: "bad_nvme_watch_align".to_string(),
            memory: shared.clone(),
            src_buf_name: "ram.table".to_string(),
            req_host_ptr: req_addr.host_ptr.unwrap() as usize,
            req_bytes: req_addr.bytes,
            dst_host_ptr: stage_addr.host_ptr.unwrap() as usize,
            dst_bytes: stage_addr.bytes,
            default_row_bytes: 128,
            queue_depth: 64,
            cancelable: true,
            watch_host_ptr: (watch_addr.host_ptr.unwrap() as usize) + 4,
            watch_mode: WatchMode::MonotonicU64,
            clear_on_ack: false,
            signal_host_ptr: done_addr.host_ptr.unwrap() as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Const(1),
            pin_core: None,
            spin_budget: 1024,
        })
        .err()
        .expect("must reject 4B-aligned watch_host_ptr for MonotonicU64");
        assert!(bad_watch.to_string().contains("8-byte aligned"), "unexpected error: {bad_watch}");

        drop(reactor);
        drop(shared);
        let _ = std::fs::remove_dir_all(&wdir);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }
}
