//! Hardware calibration probe (`kern-edge calibrate`) producing `machine.toml`.
//!
//! Measures:
//! - GPU properties (name, SM, VRAM, max opt-in shared memory, PCIe gen/lanes, PCIe Root Complex NUMA node `G`),
//! - Live CUDA Graph MemOp v2 capture + replay self-check (`cuStreamWriteValue64_v2` /
//!   `cuStreamWaitValue64_v2` on `host_mapped` `CUdeviceptr`, zero `FLUSH` flag),
//! - CUDA VMM support (`VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`),
//! - Host RAM, NUMA topology, physical GPU-local cores, and CPU SIMD ISA tier (`x86_64` and `aarch64`),
//! - VRAM D2D bandwidth, GPU-local DRAM vs all-NUMA DRAM bandwidth, solo PCIe H2D bandwidth,
//! - Overlapped PCIe H2D + CPU streaming GEMV bandwidth (`p_ov`, `c_ov` -> `offload_frac_q16`),
//! - Optional NVMe `O_DIRECT` 4096B-aligned sequential write & read bandwidth (`--nvme-dir`).

use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use kern_edge_manifest::{
    BandwidthInfo, CalibRole, ConstValue, GpuInfo, HostInfo, MachineConfig, MACHINE_SCHEMA_VERSION,
};
use kern_edge_mem::cuda_driver::{
    CUdeviceptr, CUevent, CUgraph, CUgraphExec, CUstream, CudaContext, CudaDriver,
    CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CU_EVENT_DEFAULT, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_NON_BLOCKING, CU_STREAM_WAIT_VALUE_GEQ,
    CU_STREAM_WRITE_VALUE_DEFAULT,
};
use kern_edge_mem::os;

use crate::cpu_worker::{numa_node_physical_cores, numa_nodes_by_distance, pin_current_thread_to_cpu};
use crate::memory::{alloc_numa_anon_pages, detect_gpu_numa_node, free_numa_anon_pages};
use crate::ExecError;

// ---------------------------------------------------------------------------
// RAII guards preventing UAF and CUDA/OS leaks on any early `?` error path
// ---------------------------------------------------------------------------

struct NumaHostGuard {
    ptr: *mut u8,
    bytes: usize,
    reg_drv: Option<&'static CudaDriver>,
}

impl NumaHostGuard {
    fn alloc(bytes: usize, numa_node: Option<u32>) -> Result<Self, ExecError> {
        let ptr = alloc_numa_anon_pages(bytes, numa_node)?;
        Ok(Self { ptr, bytes, reg_drv: None })
    }

    fn register_cuda(&mut self, drv: &'static CudaDriver, label: &str) -> Result<(), ExecError> {
        let mapped_len = os::page_align_up(self.bytes)
            .ok_or_else(|| ExecError::InvalidArg(format!("{label}: buffer size {} overflows alignment", self.bytes)))?;
        // SAFETY: `(self.ptr, mapped_len)` is a live OS-page-aligned anonymous mapping owned by `self`.
        let rc = unsafe {
            (drv.cuMemHostRegister_v2)(
                self.ptr as *mut c_void,
                mapped_len,
                CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE,
            )
        };
        drv.check(rc, label)?;
        self.reg_drv = Some(drv);
        Ok(())
    }
}

impl Drop for NumaHostGuard {
    fn drop(&mut self) {
        if let Some(drv) = self.reg_drv {
            // SAFETY: Unregisters `self.ptr` registered in `register_cuda` before unmapping.
            unsafe {
                let _ = (drv.cuMemHostUnregister)(self.ptr as *mut c_void);
            }
        }
        // SAFETY: `self.ptr` and `self.bytes` came from `alloc_numa_anon_pages` and are freed once.
        unsafe {
            free_numa_anon_pages(self.ptr, self.bytes);
        }
    }
}

struct CudaVramGuard {
    drv: &'static CudaDriver,
    ptr: CUdeviceptr,
}

impl CudaVramGuard {
    fn alloc(drv: &'static CudaDriver, bytes: usize, label: &str) -> Result<Self, ExecError> {
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: Active CUDA context and valid `&mut ptr` out-pointer.
        drv.check(unsafe { (drv.cuMemAlloc_v2)(&mut ptr, bytes) }, label)?;
        Ok(Self { drv, ptr })
    }
}

impl Drop for CudaVramGuard {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Frees device allocation owned by `self` once.
            unsafe {
                let _ = (self.drv.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

struct CudaStreamGuard {
    drv: &'static CudaDriver,
    stream: CUstream,
}

impl CudaStreamGuard {
    fn new(drv: &'static CudaDriver, label: &str) -> Result<Self, ExecError> {
        let mut stream: CUstream = std::ptr::null_mut();
        // SAFETY: Active CUDA context and valid `&mut stream` out-pointer.
        drv.check(unsafe { (drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) }, label)?;
        Ok(Self { drv, stream })
    }
}

impl Drop for CudaStreamGuard {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            // Synchronize before destroying so any earlier buffers outlive queued transfers on error.
            // SAFETY: `self.stream` is a live CUDA stream owned by `self`.
            unsafe {
                let _ = (self.drv.cuStreamSynchronize)(self.stream);
                let _ = (self.drv.cuStreamDestroy_v2)(self.stream);
            }
        }
    }
}

struct CudaEventGuard {
    drv: &'static CudaDriver,
    ev: CUevent,
}

impl CudaEventGuard {
    fn new(drv: &'static CudaDriver, label: &str) -> Result<Self, ExecError> {
        let mut ev: CUevent = std::ptr::null_mut();
        // SAFETY: Active CUDA context and valid `&mut ev` out-pointer.
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DEFAULT) }, label)?;
        Ok(Self { drv, ev })
    }
}

impl Drop for CudaEventGuard {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            // SAFETY: `self.ev` is a live CUDA event owned by `self`.
            unsafe {
                let _ = (self.drv.cuEventDestroy_v2)(self.ev);
            }
        }
    }
}

struct CudaGraphGuard {
    drv: &'static CudaDriver,
    graph: CUgraph,
}

impl Drop for CudaGraphGuard {
    fn drop(&mut self) {
        if !self.graph.is_null() {
            // SAFETY: `self.graph` is a live CUDA graph owned by `self`.
            unsafe {
                let _ = (self.drv.cuGraphDestroy)(self.graph);
            }
        }
    }
}

struct CudaGraphExecGuard {
    drv: &'static CudaDriver,
    exec: CUgraphExec,
}

impl Drop for CudaGraphExecGuard {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            // SAFETY: `self.exec` is a live instantiated CUDA graph owned by `self`.
            unsafe {
                let _ = (self.drv.cuGraphExecDestroy)(self.exec);
            }
        }
    }
}

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct TempProbeFileGuard {
    fd: i32,
    cpath: CString,
}

impl Drop for TempProbeFileGuard {
    fn drop(&mut self) {
        // SAFETY: `self.fd` is an owned open fd and `self.cpath` is a valid NUL-terminated path.
        unsafe {
            let _ = os::close_fd(self.fd);
            let _ = os::unlink_path(self.cpath.as_ptr());
        }
    }
}

/// Runs full hardware calibration on `gpu_index` and optional `nvme_dir`, returning `MachineConfig`.
pub fn calibrate_machine(gpu_index: u32, nvme_dir: Option<&Path>) -> Result<MachineConfig, ExecError> {
    let ctx = CudaContext::retain(gpu_index)?;
    let drv = ctx.driver();
    let dev = ctx.device();

    // 1. GPU identity & hardware attributes
    let name = drv.device_name(dev)?;
    let major = drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let sm = format!("sm_{major}{minor}");

    let mut total_vram_bytes: usize = 0;
    drv.check(
        // SAFETY: `dev` is a valid CUDA device and `&mut total_vram_bytes` is writable.
        unsafe { (drv.cuDeviceTotalMem_v2)(&mut total_vram_bytes, dev) },
        "cuDeviceTotalMem_v2",
    )?;
    let vram_mib = (total_vram_bytes as u64) / (1024 * 1024);

    let max_shared_mem_bytes = drv
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        .ok()
        .filter(|&v| v > 0)
        .map(|v| v as u64);

    let bdf = drv.device_pci_bus_id(dev).unwrap_or_default();
    let pcie = os::probe_pcie_link(&bdf);
    let (pcie_gen, pcie_lanes) = (pcie.gen, pcie.width);
    let gpu_numa_opt = detect_gpu_numa_node(drv, dev);
    let numa_node = gpu_numa_opt.map_or(-1, |n| n as i32);

    let attr_memop64 = drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS).unwrap_or(0) != 0;
    let live_memop_ok =
        if attr_memop64 { self_check_memop_v2_graph(drv, gpu_numa_opt).unwrap_or(false) } else { false };
    let supports_memop_u64 = attr_memop64 && live_memop_ok;

    let supports_vmm =
        drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED).unwrap_or(0) != 0;
    let supports_tma = major >= 9;
    let supports_pdl = major >= 9;

    // 2. Host RAM, NUMA topology, physical cores, and CPU ISA (via kern_edge_mem::os)
    let total_ram_mib = os::probe_host_ram().map_or(0, |r| r.total_bytes / (1024 * 1024));
    // NVIDIA driver pinning bypasses RLIMIT_MEMLOCK; budget ~75% of total RAM as safe pinned cap.
    let pinned_limit_mib = (total_ram_mib * 3) / 4;
    let topo = os::detect_numa_topology();
    let numa_nodes = topo.num_nodes;
    let base_node = gpu_numa_opt.unwrap_or(0);
    let gpu_local_cores = {
        let c =
            topo.node_physical_cores.get(&base_node).cloned().unwrap_or_else(|| numa_node_physical_cores(base_node));
        if c.is_empty() {
            let n = thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
            (0..n as u32).collect()
        } else {
            c
        }
    };
    let same_socket_cores = collect_same_socket_physical_cores(base_node, &gpu_local_cores);
    let all_phys_cores = collect_all_physical_cores(&topo, &gpu_local_cores);
    let isa = os::probe_cpu_isa();

    // 3. GPU VRAM & PCIe / CPU overlap bandwidth benchmarks
    let vram_gbps = bench_vram_d2d_gbps(drv)?;
    let dram_gpu_local_gbps = bench_dram_bandwidth_gbps(&same_socket_cores, Some(base_node));
    let dram_all_numa_gbps = bench_dram_bandwidth_gbps(&all_phys_cores, None);
    let pcie_h2d_solo_gbps = bench_pcie_h2d_solo_gbps(drv, gpu_numa_opt)?;
    let (pcie_h2d_overlap_gbps, cpu_moe_overlap_gbps) =
        bench_pcie_cpu_overlap_gbps(drv, gpu_numa_opt, &same_socket_cores)?;

    // 4. Optional NVMe O_DIRECT benchmark
    let (nvme_odirect_read_gbps, nvme_odirect_write_gbps) = match nvme_dir {
        Some(dir) => bench_nvme_odirect_gbps(dir)?,
        None => (0.0, 0.0),
    };

    // 5. Emit hardware-measured initial calib recommendations via typed CalibRole & canonical keys
    let denom = pcie_h2d_overlap_gbps + cpu_moe_overlap_gbps;
    let frac_q16 = if denom > 0.0 {
        ((65536.0 * (pcie_h2d_overlap_gbps / denom)).round() as u64).clamp(1024, 65535)
    } else {
        16384
    };
    let cpu_workers = same_socket_cores.len().clamp(1, 128) as u64;

    let mut calib = BTreeMap::new();
    calib.insert(CalibRole::OffloadFracQ16.machine_key().to_string(), ConstValue::Uint(frac_q16));
    calib.insert(CalibRole::CpuWorkers.machine_key().to_string(), ConstValue::Uint(cpu_workers));

    let mut calib_roles = BTreeMap::new();
    calib_roles.insert(CalibRole::OffloadFracQ16, ConstValue::Uint(frac_q16));
    calib_roles.insert(CalibRole::CpuWorkers, ConstValue::Uint(cpu_workers));

    Ok(MachineConfig {
        schema_version: MACHINE_SCHEMA_VERSION,
        gpu: GpuInfo {
            index: gpu_index,
            name,
            sm,
            vram_mib,
            max_shared_mem_bytes,
            pcie_gen,
            pcie_lanes,
            numa_node,
            supports_memop_u64,
            supports_vmm,
            supports_tma,
            supports_pdl,
        },
        host: HostInfo { total_ram_mib, pinned_limit_mib, numa_nodes, gpu_local_cores, isa, ram_budget_mib: 0 },
        bandwidth: BandwidthInfo {
            vram_gbps: round1(vram_gbps),
            dram_gpu_local_gbps: round1(dram_gpu_local_gbps),
            dram_all_numa_gbps: round1(dram_all_numa_gbps),
            pcie_h2d_solo_gbps: round1(pcie_h2d_solo_gbps),
            pcie_h2d_overlap_gbps: round1(pcie_h2d_overlap_gbps),
            cpu_moe_overlap_gbps: round1(cpu_moe_overlap_gbps),
            nvme_odirect_read_gbps: round1(nvme_odirect_read_gbps),
            nvme_odirect_write_gbps: round1(nvme_odirect_write_gbps),
        },
        calib,
        calib_roles,
    })
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Live MemOp v2 CUDA Graph capture & replay self-check on mapped NUMA-local memory.
fn self_check_memop_v2_graph(drv: &'static CudaDriver, gpu_numa: Option<u32>) -> Result<bool, ExecError> {
    let mut host_buf = NumaHostGuard::alloc(4096, gpu_numa)?;
    host_buf.register_cuda(drv, "memop self-check cuMemHostRegister_v2")?;

    let mut dev_ptr: CUdeviceptr = 0;
    drv.check(
        // SAFETY: `host_buf.ptr` was just registered with `CU_MEMHOSTREGISTER_DEVICEMAP`.
        unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut dev_ptr, host_buf.ptr as *mut c_void, 0) },
        "memop self-check cuMemHostGetDevicePointer_v2",
    )?;

    // Declared after `host_buf` so `stream` synchronizes and drops BEFORE `host_buf` unregisters/unmaps.
    let stream = CudaStreamGuard::new(drv, "memop self-check cuStreamCreate")?;

    let dev_doorbell = dev_ptr;
    let dev_done = dev_ptr + 64; // separate 64B cache line
    let host_doorbell = host_buf.ptr as usize;
    let host_done = (host_buf.ptr as usize) + 64;

    drv.check(
        // SAFETY: `stream` is live and non-blocking.
        unsafe { (drv.cuStreamBeginCapture_v2)(stream.stream, CU_STREAM_CAPTURE_MODE_GLOBAL) },
        "memop self-check BeginCapture",
    )?;
    // SAFETY: `dev_doorbell` and `dev_done` are 64B-aligned mapped device words inside the 4096B page.
    let r1 = unsafe { (drv.cuStreamWriteValue64_v2)(stream.stream, dev_doorbell, 1, CU_STREAM_WRITE_VALUE_DEFAULT) };
    // SAFETY: `dev_done` is a 64B-aligned mapped device word.
    let r2 = unsafe { (drv.cuStreamWaitValue64_v2)(stream.stream, dev_done, 1, CU_STREAM_WAIT_VALUE_GEQ) };
    // SAFETY: `dev_doorbell` is a 64B-aligned mapped device word.
    let r3 = unsafe { (drv.cuStreamWriteValue64_v2)(stream.stream, dev_doorbell, 2, CU_STREAM_WRITE_VALUE_DEFAULT) };
    let mut raw_graph: CUgraph = std::ptr::null_mut();
    // SAFETY: Ends the capture begun above on `stream`.
    let r4 = unsafe { (drv.cuStreamEndCapture)(stream.stream, &mut raw_graph) };
    let graph = CudaGraphGuard { drv, graph: raw_graph };

    if r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0 || graph.graph.is_null() {
        return Ok(false);
    }

    let mut raw_exec: CUgraphExec = std::ptr::null_mut();
    // SAFETY: `graph.graph` is a valid captured `CUgraph`.
    let ri = unsafe { (drv.cuGraphInstantiateWithFlags)(&mut raw_exec, graph.graph, 0) };
    drop(graph);
    if ri != 0 || raw_exec.is_null() {
        return Ok(false);
    }
    let exec = CudaGraphExecGuard { drv, exec: raw_exec };

    // Run 2 replays verifying clean reset + doorbell handoff; `thread::scope` + `StopOnDrop`
    // guarantee the helper thread always joins before `exec`, `stream`, or `host_buf` drop.
    let mut ok = true;
    for _ in 0..2 {
        // SAFETY: `host_doorbell` and `host_done` are 64B-aligned `AtomicU64` words inside `host_buf`.
        unsafe {
            (&*(host_doorbell as *const AtomicU64)).store(0, Ordering::SeqCst);
            (&*(host_done as *const AtomicU64)).store(0, Ordering::SeqCst);
        }
        let stop = AtomicBool::new(false);
        let saw_ok = AtomicBool::new(false);

        thread::scope(|s| -> Result<(), ExecError> {
            let _stop_guard = StopOnDrop(&stop);
            s.spawn(|| {
                let t0 = Instant::now();
                // SAFETY: `host_buf` outlives `thread::scope`, keeping both atomics valid until join.
                let db = unsafe { &*(host_doorbell as *const AtomicU64) };
                // SAFETY: `host_buf` outlives `thread::scope`, keeping both atomics valid until join.
                let dn = unsafe { &*(host_done as *const AtomicU64) };
                while !stop.load(Ordering::Acquire) && t0.elapsed() < Duration::from_secs(2) {
                    if db.load(Ordering::Acquire) >= 1 {
                        saw_ok.store(true, Ordering::Release);
                        dn.store(1, Ordering::Release);
                        return;
                    }
                    std::hint::spin_loop();
                }
                dn.store(1, Ordering::Release);
            });

            // SAFETY: `exec.exec` and `stream.stream` are live.
            drv.check(unsafe { (drv.cuGraphLaunch)(exec.exec, stream.stream) }, "memop self-check launch")?;
            // SAFETY: `stream.stream` is live.
            drv.check(unsafe { (drv.cuStreamSynchronize)(stream.stream) }, "memop self-check sync")?;
            Ok(())
        })?;

        // SAFETY: `host_doorbell` and `host_done` remain valid until `host_buf` drops at function end.
        let final_db = unsafe { (&*(host_doorbell as *const AtomicU64)).load(Ordering::Acquire) };
        // SAFETY: `host_done` remains valid until `host_buf` drops at function end.
        let final_dn = unsafe { (&*(host_done as *const AtomicU64)).load(Ordering::Acquire) };
        if !saw_ok.load(Ordering::Acquire) || final_db != 2 || final_dn != 1 {
            ok = false;
        }
    }

    Ok(ok)
}

fn bench_vram_d2d_gbps(drv: &'static CudaDriver) -> Result<f64, ExecError> {
    let bytes: usize = 256 * 1024 * 1024;
    let src = CudaVramGuard::alloc(drv, bytes, "vram bench alloc src")?;
    let dst = CudaVramGuard::alloc(drv, bytes, "vram bench alloc dst")?;
    let stream = CudaStreamGuard::new(drv, "vram bench stream")?;
    let ev0 = CudaEventGuard::new(drv, "vram bench ev0")?;
    let ev1 = CudaEventGuard::new(drv, "vram bench ev1")?;

    let iters = 10usize;
    // SAFETY: `src` and `dst` each own `bytes` device bytes; `stream`, `ev0`, `ev1` are live.
    let ms = unsafe {
        drv.check((drv.cuMemcpyDtoDAsync_v2)(dst.ptr, src.ptr, bytes, stream.stream), "d2d warmup")?;
        drv.check((drv.cuStreamSynchronize)(stream.stream), "d2d sync")?;

        drv.check((drv.cuEventRecord)(ev0.ev, stream.stream), "ev0 rec")?;
        for _ in 0..iters {
            drv.check((drv.cuMemcpyDtoDAsync_v2)(dst.ptr, src.ptr, bytes, stream.stream), "d2d")?;
        }
        drv.check((drv.cuEventRecord)(ev1.ev, stream.stream), "ev1 rec")?;
        drv.check((drv.cuEventSynchronize)(ev1.ev), "ev1 sync")?;

        let mut ms = 0.0f32;
        drv.check((drv.cuEventElapsedTime_v2)(&mut ms, ev0.ev, ev1.ev), "elapsed")?;
        ms
    };
    // D2D moves 2 * bytes (read + write) on VRAM memory bus.
    let total_gb = (2.0 * (bytes as f64) * (iters as f64)) / 1e9;
    let secs = (ms as f64) / 1e3;
    Ok(if secs > 0.0 { total_gb / secs } else { 0.0 })
}

fn bench_dram_bandwidth_gbps(cores: &[u32], mbind_node: Option<u32>) -> f64 {
    let n_threads = cores.len().max(1);
    let per_thread_bytes: usize = 64 * 1024 * 1024;
    let total_bytes = per_thread_bytes * n_threads;
    let Ok(buf) = NumaHostGuard::alloc(total_bytes, mbind_node) else {
        return 0.0;
    };
    let base_addr = buf.ptr as usize;

    // Parallel first-touch (important when mbind_node is None for all-NUMA bandwidth!).
    thread::scope(|s| {
        for (ti, &core) in cores.iter().enumerate() {
            let ptr = base_addr + ti * per_thread_bytes;
            s.spawn(move || {
                pin_current_thread_to_cpu(core);
                // SAFETY: Each thread writes its disjoint `[ti * per_thread_bytes, +per_thread_bytes)` slice
                // and `thread::scope` joins all threads before `buf` is read or unmapped.
                unsafe {
                    std::ptr::write_bytes(ptr as *mut u8, (ti as u8).wrapping_add(1), per_thread_bytes);
                }
            });
        }
    });

    let passes = 6usize;
    let t0 = Instant::now();
    thread::scope(|s| {
        for (ti, &core) in cores.iter().enumerate() {
            let ptr = base_addr + ti * per_thread_bytes;
            s.spawn(move || {
                pin_current_thread_to_cpu(core);
                // SAFETY: `[ptr, +per_thread_bytes)` is page-aligned, initialized above, and read-only until join.
                let slice = unsafe { std::slice::from_raw_parts(ptr as *const u64, per_thread_bytes / 8) };
                let mut acc0 = 0u64;
                let mut acc1 = 0u64;
                let mut acc2 = 0u64;
                let mut acc3 = 0u64;
                for _ in 0..passes {
                    let mut i = 0;
                    while i + 4 <= slice.len() {
                        acc0 = acc0.wrapping_add(slice[i]);
                        acc1 = acc1.wrapping_add(slice[i + 1]);
                        acc2 = acc2.wrapping_add(slice[i + 2]);
                        acc3 = acc3.wrapping_add(slice[i + 3]);
                        i += 4;
                    }
                }
                std::hint::black_box(acc0 ^ acc1 ^ acc2 ^ acc3);
            });
        }
    });
    let elapsed = t0.elapsed().as_secs_f64();

    let total_gb = ((total_bytes as f64) * (passes as f64)) / 1e9;
    if elapsed > 0.0 {
        total_gb / elapsed
    } else {
        0.0
    }
}

fn bench_pcie_h2d_solo_gbps(drv: &'static CudaDriver, gpu_numa: Option<u32>) -> Result<f64, ExecError> {
    let bytes: usize = 128 * 1024 * 1024;
    let mut host_buf = NumaHostGuard::alloc(bytes, gpu_numa)?;
    host_buf.register_cuda(drv, "pcie solo cuMemHostRegister_v2")?;
    let dev_buf = CudaVramGuard::alloc(drv, bytes, "pcie solo alloc")?;
    // Declared after `host_buf` and `dev_buf` so `stream` synchronizes and destroys before they free.
    let stream = CudaStreamGuard::new(drv, "pcie solo stream")?;
    let ev0 = CudaEventGuard::new(drv, "pcie solo ev0")?;
    let ev1 = CudaEventGuard::new(drv, "pcie solo ev1")?;

    let iters = 8usize;
    // SAFETY: `dev_buf`, `host_buf`, `stream`, `ev0`, `ev1` are live for all transfers.
    let ms = unsafe {
        for _ in 0..3 {
            drv.check(
                (drv.cuMemcpyHtoDAsync_v2)(dev_buf.ptr, host_buf.ptr as *const c_void, bytes, stream.stream),
                "h2d warmup",
            )?;
        }
        drv.check((drv.cuStreamSynchronize)(stream.stream), "h2d warmup sync")?;

        drv.check((drv.cuEventRecord)(ev0.ev, stream.stream), "ev0 rec")?;
        for _ in 0..iters {
            drv.check(
                (drv.cuMemcpyHtoDAsync_v2)(dev_buf.ptr, host_buf.ptr as *const c_void, bytes, stream.stream),
                "h2d",
            )?;
        }
        drv.check((drv.cuEventRecord)(ev1.ev, stream.stream), "ev1 rec")?;
        drv.check((drv.cuEventSynchronize)(ev1.ev), "ev1 sync")?;

        let mut ms = 0.0f32;
        drv.check((drv.cuEventElapsedTime_v2)(&mut ms, ev0.ev, ev1.ev), "elapsed")?;
        ms
    };

    let total_gb = ((bytes as f64) * (iters as f64)) / 1e9;
    let secs = (ms as f64) / 1e3;
    Ok(if secs > 0.0 { total_gb / secs } else { 0.0 })
}

/// Measures simultaneous PCIe H2D (`p_ov`) and CPU streaming GEMV (`c_ov`)
/// bandwidths on GPU-local pinned host DRAM to compute exact `offload_frac_q16`.
fn bench_pcie_cpu_overlap_gbps(
    drv: &'static CudaDriver,
    gpu_numa: Option<u32>,
    cores: &[u32],
) -> Result<(f64, f64), ExecError> {
    let pcie_bytes: usize = 128 * 1024 * 1024;
    let mut pcie_host = NumaHostGuard::alloc(pcie_bytes, gpu_numa)?;
    pcie_host.register_cuda(drv, "overlap cuMemHostRegister_v2")?;

    let n_threads = cores.len().max(1);
    let cpu_chunk: usize = 32 * 1024 * 1024;
    let cpu_total = cpu_chunk * n_threads;
    let cpu_host = NumaHostGuard::alloc(cpu_total, gpu_numa)?;

    let dev_buf = CudaVramGuard::alloc(drv, pcie_bytes, "overlap vram alloc")?;
    // Declared after host/device buffers so `stream` drains and drops before any memory is freed.
    let stream = CudaStreamGuard::new(drv, "overlap stream")?;
    let ev0 = CudaEventGuard::new(drv, "overlap ev0")?;
    let ev1 = CudaEventGuard::new(drv, "overlap ev1")?;

    // SAFETY: `dev_buf`, `pcie_host`, and `stream` are live.
    unsafe {
        drv.check(
            (drv.cuMemcpyHtoDAsync_v2)(dev_buf.ptr, pcie_host.ptr as *const c_void, pcie_bytes, stream.stream),
            "overlap warmup",
        )?;
        drv.check((drv.cuStreamSynchronize)(stream.stream), "overlap warmup sync")?;
    }

    let stop = AtomicBool::new(false);
    let cpu_bytes_done = AtomicU64::new(0);
    let cpu_base = cpu_host.ptr as usize;
    let iters = 10usize;

    // `thread::scope` + `StopOnDrop` guarantee all CPU workers stop and join BEFORE `cpu_host`,
    // `pcie_host`, `dev_buf`, or `stream` drop — even if any CUDA call fails early.
    let stop_ref = &stop;
    let done_ref = &cpu_bytes_done;
    let wall_s = thread::scope(|s| -> Result<f64, ExecError> {
        let _stop_guard = StopOnDrop(stop_ref);
        for (ti, &core) in cores.iter().enumerate() {
            let ptr = cpu_base + ti * cpu_chunk;
            s.spawn(move || {
                pin_current_thread_to_cpu(core);
                // SAFETY: `[ptr, +cpu_chunk)` is initialized and live until `thread::scope` joins all threads.
                let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, cpu_chunk) };
                let mut lut = [0.0f32; 256];
                for (i, v) in lut.iter_mut().enumerate() {
                    *v = (i as f32) * 0.00390625;
                }
                let mut x = [1.0f32; 16];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = 0.1 + (i as f32) * 0.05;
                }
                let mut sum = 0.0f32;
                let mut local_bytes = 0u64;
                while !stop_ref.load(Ordering::Relaxed) {
                    let mut i = 0usize;
                    while i + 16 <= data.len() {
                        let mut acc = 0.0f32;
                        for j in 0..16 {
                            acc += lut[data[i + j] as usize] * x[j];
                        }
                        sum += acc;
                        i += 16;
                    }
                    local_bytes += data.len() as u64;
                }
                std::hint::black_box(sum);
                done_ref.fetch_add(local_bytes, Ordering::Relaxed);
            });
        }

        let t0 = Instant::now();
        // SAFETY: `dev_buf`, `pcie_host`, `stream`, `ev0`, `ev1` are live for the timed transfers.
        unsafe {
            drv.check((drv.cuEventRecord)(ev0.ev, stream.stream), "ev0")?;
            for _ in 0..iters {
                drv.check(
                    (drv.cuMemcpyHtoDAsync_v2)(dev_buf.ptr, pcie_host.ptr as *const c_void, pcie_bytes, stream.stream),
                    "overlap h2d",
                )?;
            }
            drv.check((drv.cuEventRecord)(ev1.ev, stream.stream), "ev1")?;
            drv.check((drv.cuEventSynchronize)(ev1.ev), "ev1 sync")?;
        }
        Ok(t0.elapsed().as_secs_f64())
    })?;

    let mut ms = 0.0f32;
    // SAFETY: `ev0`/`ev1` completed above.
    drv.check(unsafe { (drv.cuEventElapsedTime_v2)(&mut ms, ev0.ev, ev1.ev) }, "elapsed")?;

    let p_ov = if ms > 0.0 { ((pcie_bytes as f64) * (iters as f64) / 1e9) / ((ms as f64) / 1e3) } else { 0.0 };
    let c_ov = if wall_s > 0.0 { (cpu_bytes_done.load(Ordering::Relaxed) as f64 / 1e9) / wall_s } else { 0.0 };
    Ok((p_ov, c_ov))
}

fn bench_nvme_odirect_gbps(dir: &Path) -> Result<(f64, f64), ExecError> {
    std::fs::create_dir_all(dir)
        .map_err(|e| ExecError::Io(format!("failed to create nvme calibration dir `{}`: {e}", dir.display())))?;
    let probe_path = dir.join(format!(".kern_edge_calib_odirect_{}.tmp", std::process::id()));
    let cpath = CString::new(probe_path.to_string_lossy().as_bytes())
        .map_err(|e| ExecError::Io(format!("invalid nvme path: {e}")))?;

    let chunk_bytes: usize = 8 * 1024 * 1024; // 8 MiB, OS-page & 4096B aligned
    let num_chunks: usize = 32; // 256 MiB total
    let total_bytes = chunk_bytes * num_chunks;

    let buf = NumaHostGuard::alloc(chunk_bytes, None)?;
    // SAFETY: `buf.ptr` owns `chunk_bytes` writable page-aligned bytes.
    unsafe {
        std::ptr::write_bytes(buf.ptr, 0xA5, chunk_bytes);
    }

    // SAFETY: `cpath` is a NUL-terminated path and mode `0o644` is supplied for `O_CREAT`.
    let fd = unsafe { os::open_file(cpath.as_ptr(), os::O_CREAT | os::O_RDWR | os::O_TRUNC | os::O_DIRECT, 0o644) };
    if fd < 0 {
        return Err(ExecError::Io(format!(
            "O_DIRECT open({}) failed: {}",
            probe_path.display(),
            std::io::Error::last_os_error()
        )));
    }
    let probe_guard = TempProbeFileGuard { fd, cpath };

    // Sequential O_DIRECT write
    let tw0 = Instant::now();
    for i in 0..num_chunks {
        let mut written = 0usize;
        while written < chunk_bytes {
            let off = (i * chunk_bytes + written) as i64;
            // SAFETY: `buf.ptr.add(written)` is valid readable memory of `chunk_bytes - written` bytes.
            let n = unsafe {
                os::pwrite_fd(probe_guard.fd, buf.ptr.add(written) as *const c_void, chunk_bytes - written, off)
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(ExecError::Io(format!("O_DIRECT pwrite failed: {err}")));
            }
            if n == 0 {
                return Err(ExecError::Io("O_DIRECT pwrite returned 0 bytes".into()));
            }
            written += n as usize;
        }
    }
    // SAFETY: `probe_guard.fd` is a valid open file descriptor.
    unsafe {
        let _ = os::fsync_fd(probe_guard.fd);
    }
    let tw = tw0.elapsed().as_secs_f64();

    // Sequential O_DIRECT read
    let tr0 = Instant::now();
    for i in 0..num_chunks {
        let mut read_done = 0usize;
        while read_done < chunk_bytes {
            let off = (i * chunk_bytes + read_done) as i64;
            // SAFETY: `buf.ptr.add(read_done)` is valid writable memory of `chunk_bytes - read_done` bytes.
            let n = unsafe {
                os::pread_fd(probe_guard.fd, buf.ptr.add(read_done) as *mut c_void, chunk_bytes - read_done, off)
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(ExecError::Io(format!("O_DIRECT pread failed: {err}")));
            }
            if n == 0 {
                return Err(ExecError::Io("O_DIRECT pread hit unexpected EOF".into()));
            }
            read_done += n as usize;
        }
    }
    let tr = tr0.elapsed().as_secs_f64();

    let gb = (total_bytes as f64) / 1e9;
    let read_gbps = if tr > 0.0 { gb / tr } else { 0.0 };
    let write_gbps = if tw > 0.0 { gb / tw } else { 0.0 };
    Ok((read_gbps, write_gbps))
}

fn collect_same_socket_physical_cores(base_node: u32, fallback: &[u32]) -> Vec<u32> {
    let mut cores = Vec::new();
    for (dist, node_id) in numa_nodes_by_distance(base_node) {
        // Distance <= 15 captures local node (10) + same-socket SNC sibling (11), excluding remote sockets (20+).
        if dist <= 15 {
            cores.extend(numa_node_physical_cores(node_id));
        }
    }
    if cores.is_empty() {
        fallback.to_vec()
    } else {
        cores.sort_unstable();
        cores.dedup();
        cores
    }
}

fn collect_all_physical_cores(topo: &os::NumaTopology, fallback: &[u32]) -> Vec<u32> {
    let mut cores: Vec<u32> = topo.node_physical_cores.values().flat_map(|v| v.iter().copied()).collect();
    if cores.is_empty() {
        fallback.to_vec()
    } else {
        cores.sort_unstable();
        cores.dedup();
        cores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_pcie_link_returns_zero_for_uma_empty_bdf() {
        assert_eq!(os::probe_pcie_link(""), os::PcieLinkInfo { gen: 0, width: 0 });
        assert_eq!(os::probe_pcie_link("nonexistent_bdf_0000"), os::PcieLinkInfo { gen: 0, width: 0 });
    }

    #[test]
    fn collect_all_physical_cores_handles_sparse_numa_node_ids() {
        let mut node_physical_cores = BTreeMap::new();
        node_physical_cores.insert(0, vec![0, 1]);
        node_physical_cores.insert(4, vec![16, 17]);
        node_physical_cores.insert(9, vec![32, 33]);
        let topo = os::NumaTopology { num_nodes: 3, node_cpus: BTreeMap::new(), node_physical_cores };
        assert_eq!(collect_all_physical_cores(&topo, &[0]), vec![0, 1, 16, 17, 32, 33]);
    }

    #[test]
    fn probe_cpu_isa_parses_arch_features() {
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu avx2 avx512f avx512_bf16\n"), "avx512_bf16");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu amx_tile amx_bf16\n"), "amx");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu sse2\n"), "scalar");
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd sve sve2\n"), "sve2");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd i8mm bf16\n"), "i8mm");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd\n"), "neon");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp\n"), "scalar");
        }
    }
}
