//! Hardware calibration probe (`kaze-edge calibrate`) producing `machine.toml`.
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
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use kaze_edge_manifest::{
    BandwidthInfo, CalibRole, ConstValue, GpuInfo, HostInfo, IoEngine, MachineConfig, P2pLinkInfo,
    MACHINE_SCHEMA_VERSION,
};
use kaze_edge_mem::cuda_driver::{
    CUdeviceptr, CUevent, CUgraph, CUgraphExec, CUstream, CudaContext, CudaDriver,
    CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CU_EVENT_DEFAULT, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING, CU_STREAM_WAIT_VALUE_GEQ,
    CU_STREAM_WRITE_VALUE_DEFAULT,
};
use kaze_edge_mem::{os, retain_in_flight_dma_buf, AlignedBuf, DirectFile, NvmeDirectEngine};

use crate::cpu_worker::{numa_node_physical_cores, numa_nodes_by_distance, pin_current_thread_to_cpu};
use crate::memory::{
    alloc_numa_anon_pages, alloc_numa_anon_pages_untouched, detect_gpu_numa_node, free_numa_anon_pages,
};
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

    fn alloc_untouched(bytes: usize, numa_node: Option<u32>) -> Result<Self, ExecError> {
        let ptr = alloc_numa_anon_pages_untouched(bytes, numa_node)?;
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

struct CtxVramGuard<'a> {
    ctx: &'a CudaContext,
    ptr: CUdeviceptr,
}

impl<'a> CtxVramGuard<'a> {
    fn alloc(ctx: &'a CudaContext, bytes: usize, label: &str) -> Result<Self, ExecError> {
        let _g = ctx.make_current_guard()?;
        let drv = ctx.driver();
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: `ctx` is current on this thread and `&mut ptr` is valid writable storage.
        drv.check(unsafe { (drv.cuMemAlloc_v2)(&mut ptr, bytes) }, label)?;
        Ok(Self { ctx, ptr })
    }
}

impl Drop for CtxVramGuard<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _g = self.ctx.make_current_guard().ok();
            // SAFETY: Frees device allocation owned by `self` on its owning `self.ctx`.
            unsafe {
                let _ = (self.ctx.driver().cuMemFree_v2)(self.ptr);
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

struct UnlinkProbeGuard(PathBuf);

impl Drop for UnlinkProbeGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Deterministic incompressible byte generator (SplitMix64) defeating GPU/NVMe zero-compression.
fn fill_incompressible_bytes(dst: &mut [u8], seed: u64) {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut chunks = dst.chunks_exact_mut(8);
    for chunk in &mut chunks {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let bytes = state.to_le_bytes();
        rem.copy_from_slice(&bytes[..rem.len()]);
    }
}

/// Number of GPU-local physical cores reserved for DMA/NVMe reactors and Engine control.
pub(crate) fn reserved_aux_cores(same_socket_core_count: usize) -> usize {
    if same_socket_core_count >= 8 {
        2
    } else if same_socket_core_count >= 3 {
        1
    } else {
        0
    }
}

/// Resolves the owning NUMA node for physical core `core` from `topo`.
fn core_numa_node(topo: &os::NumaTopology, core: u32) -> Option<u32> {
    for (&nid, cores) in &topo.node_physical_cores {
        if cores.contains(&core) {
            return Some(nid);
        }
    }
    for (&nid, cpus) in &topo.node_cpus {
        if cpus.contains(&core) {
            return Some(nid);
        }
    }
    None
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
    let integrated = ctx.is_integrated();

    // 2. Host RAM, NUMA topology, physical cores, and CPU ISA (via kaze_edge_mem::os)
    let total_ram_mib = os::probe_host_ram().map_or(0, |r| r.total_bytes / (1024 * 1024));
    let available_ram_mib = os::probe_mem_available_bytes().map_or(0, |b| b / (1024 * 1024));
    // NVIDIA driver pinning bypasses RLIMIT_MEMLOCK; budget ~75% of total RAM as safe pinned cap.
    let pinned_limit_mib = (total_ram_mib * 3) / 4;
    let topo = os::cached_numa_topology();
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
    let all_phys_cores = collect_all_physical_cores(topo, &gpu_local_cores);
    let isa = os::probe_cpu_isa();
    let cpu_features = os::probe_cpu_features();

    // Reserve 1-2 GPU-local physical cores so DMA/NVMe/Engine control keep local cores.
    let reserve = reserved_aux_cores(same_socket_cores.len());
    let cpu_workers = same_socket_cores.len().saturating_sub(reserve).clamp(1, 128) as u64;
    let overlap_cores = &same_socket_cores[..(cpu_workers as usize).min(same_socket_cores.len())];

    // 3. GPU VRAM & PCIe / CPU overlap bandwidth benchmarks
    // Probe PCIe link under active load during/right after solo H2D so ASPM Gen1 idle is avoided.
    let vram_gbps = bench_vram_d2d_gbps(drv)?;
    // On single-NUMA hosts (or when all same-socket cores belong to `gpu_numa_opt`), bind
    // explicitly to `gpu_numa_opt`; on multi-node SNC sockets, let each worker bind to its own node.
    let local_dram_mbind = if numa_nodes <= 1
        || gpu_numa_opt.is_some_and(|gn| same_socket_cores.iter().all(|&c| core_numa_node(topo, c) == Some(gn)))
    {
        gpu_numa_opt
    } else {
        None
    };
    let dram_gpu_local_gbps = bench_dram_bandwidth_gbps(&same_socket_cores, local_dram_mbind, topo);
    let dram_all_numa_gbps = bench_dram_bandwidth_gbps(&all_phys_cores, None, topo);
    let (pcie_h2d_solo_gbps, pcie_active) = bench_pcie_h2d_solo_gbps(drv, gpu_numa_opt, &bdf)?;
    let (pcie_gen, pcie_lanes) = if integrated { (0, 0) } else { (pcie_active.gen, pcie_active.width) };
    // Skip redundant PCIe-vs-CPU overlap benchmark on integrated UMA hosts (shared memory controller).
    let (pcie_h2d_overlap_gbps, cpu_moe_overlap_gbps) =
        if integrated { (0.0, 0.0) } else { bench_pcie_cpu_overlap_gbps(drv, gpu_numa_opt, overlap_cores)? };

    // 4. Optional NVMe O_DIRECT benchmark (QD >= 32 via NvmeDirectEngine on incompressible data).
    let (nvme_odirect_read_gbps, nvme_odirect_write_gbps) = match nvme_dir {
        Some(dir) => bench_nvme_odirect_gbps(dir)?,
        None => (0.0, 0.0),
    };

    // 5. Emit hardware-measured initial calib recommendations via typed `[calib_roles]` only
    //    (leaving `[calib]` empty for user/manifest-specific overrides).
    //    On integrated UMA hosts (e.g. LPDDR5X unified memory), CPU and GPU share one physical
    //    memory controller and `uma_fold: true` removes PCIe hops, so keep routed work on GPU
    //    (`offload_frac_q16 = 65536`, `prefill_cpu_threshold = 16`) rather than splitting 50/50.
    let (frac_q16, prefill_cpu_threshold) = if integrated {
        (65536u64, 16u64)
    } else {
        let denom = pcie_h2d_overlap_gbps + cpu_moe_overlap_gbps;
        let frac = if denom > 0.0 {
            ((65536.0 * (pcie_h2d_overlap_gbps / denom)).round() as u64).clamp(1024, 65536)
        } else {
            16384
        };
        let prefill_thr = if pcie_h2d_overlap_gbps > 0.0 && cpu_moe_overlap_gbps > 0.0 {
            ((64.0 * (cpu_moe_overlap_gbps / pcie_h2d_overlap_gbps)).round() as u64).clamp(16, 512)
        } else {
            64
        };
        (frac, prefill_thr)
    };

    let calib = BTreeMap::new();

    let mut calib_roles = BTreeMap::new();
    calib_roles.insert(CalibRole::OffloadFracQ16, ConstValue::Uint(frac_q16));
    calib_roles.insert(CalibRole::CpuWorkers, ConstValue::Uint(cpu_workers));
    calib_roles.insert(CalibRole::PrefillCpuThreshold, ConstValue::Uint(prefill_cpu_threshold));

    let primary_gpu = GpuInfo {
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
        integrated,
    };

    // 6. Multi-GPU inventory (`gpus`) and pairwise P2P connectivity/bandwidth (`p2p_links`).
    let (gpus, p2p_links) = probe_multi_gpu_inventory_and_p2p(&ctx, &primary_gpu)?;
    ctx.set_current()?;

    Ok(MachineConfig {
        schema_version: MACHINE_SCHEMA_VERSION,
        gpu: primary_gpu,
        host: HostInfo {
            total_ram_mib,
            available_ram_mib,
            pinned_limit_mib,
            numa_nodes,
            gpu_local_cores,
            isa,
            cpu_features,
            ram_budget_mib: 0,
        },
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
        gpus,
        p2p_links,
    })
}

fn probe_secondary_gpu_info(sec_ctx: &CudaContext) -> Result<GpuInfo, ExecError> {
    let _guard = sec_ctx.make_current_guard()?;
    let drv = sec_ctx.driver();
    let dev = sec_ctx.device();
    let name = drv.device_name(dev)?;
    let (major, _minor) = sec_ctx.compute_capability();
    let sm = sec_ctx.arch_sm();
    let vram_mib = sec_ctx.total_mem()? / (1024 * 1024);
    let max_shared_mem_bytes = drv
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        .ok()
        .filter(|&v| v > 0)
        .map(|v| v as u64);
    let bdf = sec_ctx.pci_bus_id();
    let gpu_numa_opt = detect_gpu_numa_node(drv, dev);
    let numa_node = gpu_numa_opt.map_or(-1, |n| n as i32);
    let integrated = sec_ctx.is_integrated();
    // Run a brief active H2D DMA burst BEFORE probing sysfs PCIe link speed/width so secondary
    // GPUs wake out of PCIe Gen1/Gen2 ASPM power-saving idle before reading negotiated link state.
    let pcie = if !integrated && !bdf.is_empty() {
        probe_active_pcie_link_brief(drv, gpu_numa_opt, bdf).unwrap_or_else(|_| os::probe_pcie_link(bdf))
    } else {
        os::PcieLinkInfo::default()
    };
    let attr_memop64 = drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS).unwrap_or(0) != 0;
    let live_memop_ok =
        if attr_memop64 { self_check_memop_v2_graph(drv, gpu_numa_opt).unwrap_or(false) } else { false };
    let supports_memop_u64 = attr_memop64 && live_memop_ok;
    let supports_vmm =
        drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED).unwrap_or(0) != 0;
    Ok(GpuInfo {
        index: sec_ctx.device_ordinal(),
        name,
        sm,
        vram_mib,
        max_shared_mem_bytes,
        pcie_gen: if integrated { 0 } else { pcie.gen },
        pcie_lanes: if integrated { 0 } else { pcie.width },
        numa_node,
        supports_memop_u64,
        supports_vmm,
        supports_tma: major >= 9,
        supports_pdl: major >= 9,
        integrated,
    })
}

fn probe_active_pcie_link_brief(
    drv: &'static CudaDriver,
    gpu_numa: Option<u32>,
    bdf: &str,
) -> Result<os::PcieLinkInfo, ExecError> {
    let bytes: usize = 16 * 1024 * 1024;
    let mut host_buf = NumaHostGuard::alloc(bytes, gpu_numa)?;
    host_buf.register_cuda(drv, "sec pcie wake cuMemHostRegister_v2")?;
    let dev_buf = CudaVramGuard::alloc(drv, bytes, "sec pcie wake alloc")?;
    let stream = CudaStreamGuard::new(drv, "sec pcie wake stream")?;
    // SAFETY: `dev_buf`, `host_buf`, and `stream` are live on the active secondary context.
    unsafe {
        for _ in 0..4 {
            drv.check(
                (drv.cuMemcpyHtoDAsync_v2)(dev_buf.ptr, host_buf.ptr as *const c_void, bytes, stream.stream),
                "sec pcie wake h2d",
            )?;
        }
    }
    let active = os::probe_pcie_link(bdf);
    // SAFETY: `stream` is live on the active secondary context.
    drv.check(unsafe { (drv.cuStreamSynchronize)(stream.stream) }, "sec pcie wake sync")?;
    Ok(if active.gen > 0 { active } else { os::probe_pcie_link(bdf) })
}

fn bench_p2p_copy_gbps(
    drv: &'static CudaDriver,
    src_ctx: &CudaContext,
    dst_ctx: &CudaContext,
) -> Result<f64, ExecError> {
    let _ = drv.enable_peer_access(src_ctx, dst_ctx);
    let _ = drv.enable_peer_access(dst_ctx, src_ctx);

    let bytes: usize = 64 * 1024 * 1024;
    let seed_chunk: usize = 8 * 1024 * 1024;
    let src_buf = CtxVramGuard::alloc(src_ctx, bytes, "p2p bench alloc src")?;
    let dst_buf = CtxVramGuard::alloc(dst_ctx, bytes, "p2p bench alloc dst")?;

    let mut seed_host = vec![0u8; seed_chunk];
    fill_incompressible_bytes(&mut seed_host, 0x5032_5043_4F50_5901);
    {
        let _g_src = src_ctx.make_current_guard()?;
        let src_stream = CudaStreamGuard::new(drv, "p2p bench src fill stream")?;
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(seed_chunk);
            // SAFETY: `src_buf` owns `bytes` bytes on `src_ctx` (current) and `seed_host` has `>= take` bytes.
            let rc_fill = unsafe {
                (drv.cuMemcpyHtoDAsync_v2)(
                    src_buf.ptr + (off as u64),
                    seed_host.as_ptr() as *const c_void,
                    take,
                    src_stream.stream,
                )
            };
            drv.check(rc_fill, "p2p bench src fill")?;
            off += take;
        }
        // SAFETY: `src_stream` is live on `src_ctx`.
        drv.check(unsafe { (drv.cuStreamSynchronize)(src_stream.stream) }, "p2p bench src fill sync")?;
    }

    let iters = 8usize;
    let ms = {
        let _g_dst = dst_ctx.make_current_guard()?;
        let stream = CudaStreamGuard::new(drv, "p2p bench dst stream")?;
        let ev0 = CudaEventGuard::new(drv, "p2p bench ev0")?;
        let ev1 = CudaEventGuard::new(drv, "p2p bench ev1")?;

        // SAFETY: `src_buf` and `dst_buf` each own `bytes` device bytes on their respective retained contexts.
        unsafe {
            for _ in 0..2 {
                drv.memcpy_peer_async(dst_buf.ptr, dst_ctx, src_buf.ptr, src_ctx, bytes, stream.stream)?;
            }
            drv.check((drv.cuStreamSynchronize)(stream.stream), "p2p warmup sync")?;
            drv.check((drv.cuEventRecord)(ev0.ev, stream.stream), "p2p ev0 rec")?;
            for _ in 0..iters {
                drv.memcpy_peer_async(dst_buf.ptr, dst_ctx, src_buf.ptr, src_ctx, bytes, stream.stream)?;
            }
            drv.check((drv.cuEventRecord)(ev1.ev, stream.stream), "p2p ev1 rec")?;
            drv.check((drv.cuEventSynchronize)(ev1.ev), "p2p ev1 sync")?;
            let mut ms = 0.0f32;
            drv.check((drv.cuEventElapsedTime_v2)(&mut ms, ev0.ev, ev1.ev), "p2p elapsed")?;
            ms
        }
    };
    let total_gb = ((bytes as f64) * (iters as f64)) / 1e9;
    let secs = (ms as f64) / 1e3;
    Ok(if secs > 0.0 { total_gb / secs } else { 0.0 })
}

pub(crate) fn probe_multi_gpu_inventory_and_p2p(
    primary_ctx: &CudaContext,
    primary_gpu: &GpuInfo,
) -> Result<(Vec<GpuInfo>, Vec<P2pLinkInfo>), ExecError> {
    let drv = primary_ctx.driver();
    let dev_count = drv.device_count()?;
    let primary_idx = primary_gpu.index;
    let mut gpus = Vec::with_capacity(dev_count as usize);
    let mut secondary_ctxs: BTreeMap<u32, CudaContext> = BTreeMap::new();

    for idx in 0..dev_count {
        if idx == primary_idx {
            gpus.push(primary_gpu.clone());
        } else {
            let sec_ctx = CudaContext::retain(idx)?;
            let info = probe_secondary_gpu_info(&sec_ctx)?;
            gpus.push(info);
            secondary_ctxs.insert(idx, sec_ctx);
        }
    }

    let mut p2p_links = Vec::new();
    for src_dev in 0..dev_count {
        for dst_dev in 0..dev_count {
            if src_dev == dst_dev {
                continue;
            }
            let p2p_accessible = drv.can_access_peer(src_dev, dst_dev).unwrap_or(false);
            let bandwidth_gbps = if p2p_accessible {
                let src_c = if src_dev == primary_idx { primary_ctx } else { &secondary_ctxs[&src_dev] };
                let dst_c = if dst_dev == primary_idx { primary_ctx } else { &secondary_ctxs[&dst_dev] };
                bench_p2p_copy_gbps(drv, src_c, dst_c).unwrap_or(0.0)
            } else {
                0.0
            };
            p2p_links.push(P2pLinkInfo {
                src_device: src_dev,
                dst_device: dst_dev,
                p2p_accessible,
                bandwidth_gbps: round1(bandwidth_gbps),
            });
        }
    }

    Ok((gpus, p2p_links))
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
        unsafe { (drv.cuStreamBeginCapture_v2)(stream.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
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
    let seed_chunk: usize = 16 * 1024 * 1024;
    let src = CudaVramGuard::alloc(drv, bytes, "vram bench alloc src")?;
    let dst = CudaVramGuard::alloc(drv, bytes, "vram bench alloc dst")?;
    let mut seed_host = vec![0u8; seed_chunk];
    fill_incompressible_bytes(&mut seed_host, 0x5652_414D_4432_4401);
    let stream = CudaStreamGuard::new(drv, "vram bench stream")?;
    let ev0 = CudaEventGuard::new(drv, "vram bench ev0")?;
    let ev1 = CudaEventGuard::new(drv, "vram bench ev1")?;

    let iters = 10usize;
    // Populate `src` with incompressible non-zero bytes to defeat lossless VRAM compression.
    // SAFETY: `src` and `dst` each own `bytes` device bytes; `stream`, `ev0`, `ev1` are live.
    let ms = unsafe {
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(seed_chunk);
            drv.check(
                (drv.cuMemcpyHtoDAsync_v2)(
                    src.ptr + (off as u64),
                    seed_host.as_ptr() as *const c_void,
                    take,
                    stream.stream,
                ),
                "vram bench fill incompressible",
            )?;
            off += take;
        }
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

/// Probes the host's last-level cache (LLC) size in bytes from Linux sysfs (`/sys/devices/system/cpu/cpu0/cache`),
/// returning `0` when unavailable.
pub(crate) fn probe_llc_bytes() -> usize {
    probe_llc_bytes_in_dir(Path::new("/sys/devices/system/cpu/cpu0/cache"))
}

pub(crate) fn probe_llc_bytes_in_dir(cache_dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut best_level = 0u32;
    let mut best_bytes = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(level_str) = std::fs::read_to_string(path.join("level")) else {
            continue;
        };
        let Ok(size_str) = std::fs::read_to_string(path.join("size")) else {
            continue;
        };
        let level: u32 = level_str.trim().parse().unwrap_or(0);
        let bytes = parse_sysfs_cache_size(size_str.trim()).unwrap_or(0);
        if level > best_level || (level == best_level && bytes > best_bytes) {
            best_level = level;
            best_bytes = bytes;
        }
    }
    best_bytes
}

fn parse_sysfs_cache_size(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (num_str, mult) = if let Some(v) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        (v, 1024usize)
    } else if let Some(v) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        (v, 1024usize * 1024)
    } else if let Some(v) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
        (v, 1024usize * 1024 * 1024)
    } else {
        (s, 1usize)
    };
    num_str.trim().parse::<usize>().ok()?.checked_mul(mult)
}

// ---------------------------------------------------------------------------
// Runtime-dispatched SIMD streaming kernels for DRAM & CPU overlap calibration
// ---------------------------------------------------------------------------

#[inline]
fn dram_read_scalar(slice: &[u64]) -> u64 {
    let mut acc0 = 0u64;
    let mut acc1 = 0u64;
    let mut acc2 = 0u64;
    let mut acc3 = 0u64;
    let mut i = 0usize;
    while i + 4 <= slice.len() {
        acc0 = acc0.wrapping_add(slice[i]);
        acc1 = acc1.wrapping_add(slice[i + 1]);
        acc2 = acc2.wrapping_add(slice[i + 2]);
        acc3 = acc3.wrapping_add(slice[i + 3]);
        i += 4;
    }
    while i < slice.len() {
        acc0 = acc0.wrapping_add(slice[i]);
        i += 1;
    }
    acc0 ^ acc1 ^ acc2 ^ acc3
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dram_read_avx512(slice: &[u64]) -> u64 {
    // Fixed 8-lane (512-bit) chunks with 4-way unrolling: LLVM lowers directly to ZMM `vpaddq`
    // under `avx512f` while remaining compatible with the workspace 1.85.0 MSRV.
    let mut a0 = [0u64; 8];
    let mut a1 = [0u64; 8];
    let mut a2 = [0u64; 8];
    let mut a3 = [0u64; 8];
    let chunks = slice.chunks_exact(32);
    let rem = chunks.remainder();
    for ch in chunks {
        for k in 0..8 {
            a0[k] = a0[k].wrapping_add(ch[k]);
            a1[k] = a1[k].wrapping_add(ch[8 + k]);
            a2[k] = a2[k].wrapping_add(ch[16 + k]);
            a3[k] = a3[k].wrapping_add(ch[24 + k]);
        }
    }
    let mut out = 0u64;
    for k in 0..8 {
        out ^= a0[k].wrapping_add(a1[k]).wrapping_add(a2[k].wrapping_add(a3[k]));
    }
    if !rem.is_empty() {
        out ^= dram_read_scalar(rem);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dram_read_avx2(slice: &[u64]) -> u64 {
    use std::arch::x86_64::{__m256i, _mm256_add_epi64, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256};
    let mut v0 = _mm256_setzero_si256();
    let mut v1 = _mm256_setzero_si256();
    let mut v2 = _mm256_setzero_si256();
    let mut v3 = _mm256_setzero_si256();
    let mut i = 0usize;
    let ptr = slice.as_ptr();
    while i + 16 <= slice.len() {
        // SAFETY: `i + 16 <= slice.len()` keeps all 4 unaligned 32B vector loads strictly in bounds.
        unsafe {
            v0 = _mm256_add_epi64(v0, _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()));
            v1 = _mm256_add_epi64(v1, _mm256_loadu_si256(ptr.add(i + 4).cast::<__m256i>()));
            v2 = _mm256_add_epi64(v2, _mm256_loadu_si256(ptr.add(i + 8).cast::<__m256i>()));
            v3 = _mm256_add_epi64(v3, _mm256_loadu_si256(ptr.add(i + 12).cast::<__m256i>()));
        }
        i += 16;
    }
    let sum = _mm256_add_epi64(_mm256_add_epi64(v0, v1), _mm256_add_epi64(v2, v3));
    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` holds 4 `u64` elements (32 bytes) for unaligned 256-bit store.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum);
    }
    let mut out = lanes.iter().fold(0u64, |a, &b| a ^ b);
    if i < slice.len() {
        out ^= dram_read_scalar(&slice[i..]);
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dram_read_neon(slice: &[u64]) -> u64 {
    use std::arch::aarch64::{vaddq_u64, vdupq_n_u64, vgetq_lane_u64, vld1q_u64};
    let mut v0 = vdupq_n_u64(0);
    let mut v1 = vdupq_n_u64(0);
    let mut v2 = vdupq_n_u64(0);
    let mut v3 = vdupq_n_u64(0);
    let mut i = 0usize;
    let ptr = slice.as_ptr();
    while i + 8 <= slice.len() {
        // SAFETY: `i + 8 <= slice.len()` keeps all 4 16B NEON loads strictly in bounds.
        unsafe {
            v0 = vaddq_u64(v0, vld1q_u64(ptr.add(i)));
            v1 = vaddq_u64(v1, vld1q_u64(ptr.add(i + 2)));
            v2 = vaddq_u64(v2, vld1q_u64(ptr.add(i + 4)));
            v3 = vaddq_u64(v3, vld1q_u64(ptr.add(i + 6)));
        }
        i += 8;
    }
    let sum = vaddq_u64(vaddq_u64(v0, v1), vaddq_u64(v2, v3));
    let mut out = vgetq_lane_u64::<0>(sum) ^ vgetq_lane_u64::<1>(sum);
    if i < slice.len() {
        out ^= dram_read_scalar(&slice[i..]);
    }
    out
}

fn dram_read_sub_chunk(slice: &[u64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime CPUID verified `avx512f` support.
            return unsafe { dram_read_avx512(slice) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime CPUID verified `avx2` support.
            return unsafe { dram_read_avx2(slice) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check verified `neon` support.
            return unsafe { dram_read_neon(slice) };
        }
    }
    dram_read_scalar(slice)
}

#[inline]
fn fmadd_scalar(sub: &[f32], x: &[f32; 8]) -> f32 {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    let mut j = 0usize;
    while j + 8 <= sub.len() {
        a0 += sub[j] * x[0];
        a1 += sub[j + 1] * x[1];
        a2 += sub[j + 2] * x[2];
        a3 += sub[j + 3] * x[3];
        a4 += sub[j + 4] * x[4];
        a5 += sub[j + 5] * x[5];
        a6 += sub[j + 6] * x[6];
        a7 += sub[j + 7] * x[7];
        j += 8;
    }
    (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fmadd_avx512(sub: &[f32], x: &[f32; 8]) -> f32 {
    // Fixed 16-lane (512-bit) chunks with 4-way unrolling: LLVM lowers directly to ZMM `vfmadd231ps`
    // under `avx512f` while remaining compatible with the workspace 1.85.0 MSRV.
    let x16 = [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]];
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let mut a2 = [0.0f32; 16];
    let mut a3 = [0.0f32; 16];
    let chunks = sub.chunks_exact(64);
    let rem = chunks.remainder();
    for ch in chunks {
        for k in 0..16 {
            a0[k] = ch[k].mul_add(x16[k], a0[k]);
            a1[k] = ch[16 + k].mul_add(x16[k], a1[k]);
            a2[k] = ch[32 + k].mul_add(x16[k], a2[k]);
            a3[k] = ch[48 + k].mul_add(x16[k], a3[k]);
        }
    }
    let mut out = 0.0f32;
    for k in 0..16 {
        out += (a0[k] + a1[k]) + (a2[k] + a3[k]);
    }
    if !rem.is_empty() {
        out += fmadd_scalar(rem, x);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fmadd_avx2_fma(sub: &[f32], x: &[f32; 8]) -> f32 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};
    // SAFETY: `x` holds 8 `f32` elements (32 bytes).
    let vx = unsafe { _mm256_loadu_ps(x.as_ptr()) };
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut j = 0usize;
    let ptr = sub.as_ptr();
    while j + 32 <= sub.len() {
        // SAFETY: `j + 32 <= sub.len()` keeps all 4 32B vector loads strictly in bounds.
        unsafe {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j + 8)), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j + 16)), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(j + 24)), vx, a3);
        }
        j += 32;
    }
    let sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds 8 `f32` elements (32 bytes).
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
    }
    let mut out: f32 = lanes.iter().copied().sum();
    if j < sub.len() {
        out += fmadd_scalar(&sub[j..], x);
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fmadd_neon(sub: &[f32], x: &[f32; 8]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_f32, vgetq_lane_f32, vld1q_f32};
    // SAFETY: `x` holds 8 `f32` elements (two 16B NEON vectors).
    let (vx0, vx1) = unsafe { (vld1q_f32(x.as_ptr()), vld1q_f32(x.as_ptr().add(4))) };
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut j = 0usize;
    let ptr = sub.as_ptr();
    while j + 16 <= sub.len() {
        // SAFETY: `j + 16 <= sub.len()` keeps all 4 16B NEON loads strictly in bounds.
        unsafe {
            a0 = vfmaq_f32(a0, vld1q_f32(ptr.add(j)), vx0);
            a1 = vfmaq_f32(a1, vld1q_f32(ptr.add(j + 4)), vx1);
            a2 = vfmaq_f32(a2, vld1q_f32(ptr.add(j + 8)), vx0);
            a3 = vfmaq_f32(a3, vld1q_f32(ptr.add(j + 12)), vx1);
        }
        j += 16;
    }
    let sum = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    let mut out =
        vgetq_lane_f32::<0>(sum) + vgetq_lane_f32::<1>(sum) + vgetq_lane_f32::<2>(sum) + vgetq_lane_f32::<3>(sum);
    if j < sub.len() {
        out += fmadd_scalar(&sub[j..], x);
    }
    out
}

fn overlap_fmadd_sub_chunk(sub: &[f32], x: &[f32; 8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime CPUID verified `avx512f` support.
            return unsafe { fmadd_avx512(sub, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime CPUID verified `avx2` and `fma` support.
            return unsafe { fmadd_avx2_fma(sub, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check verified `neon` support.
            return unsafe { fmadd_neon(sub, x) };
        }
    }
    fmadd_scalar(sub, x)
}

fn bench_dram_bandwidth_gbps(cores: &[u32], mbind_node: Option<u32>, topo: &os::NumaTopology) -> f64 {
    if cores.is_empty() {
        return 0.0;
    }
    const DEFAULT_PER_THREAD_BYTES: usize = 64 * 1024 * 1024;
    const SUB_CHUNK_BYTES: usize = 256 * 1024;
    const SUB_CHUNK_U64S: usize = SUB_CHUNK_BYTES / 8;
    const WINDOW_MS: u64 = 400;

    let n_threads = cores.len();
    // Ensure total sweep footprint strictly exceeds 2x LLC (3x LLC target, >= 64 MiB per thread
    // when RAM allows) so measured bandwidth reflects true DRAM rather than L3 residency.
    let llc_bytes = probe_llc_bytes();
    let min_total_for_llc = llc_bytes.saturating_mul(3);
    let mut per_thread_bytes = DEFAULT_PER_THREAD_BYTES.max(min_total_for_llc.div_ceil(n_threads));
    // Cap total DRAM probe allocation at <= 25% of currently available host RAM (still >= 4 MiB/thread).
    if let Some(avail) = os::probe_mem_available_bytes() {
        let cap_per_thread = ((avail as usize) / 4) / n_threads;
        if cap_per_thread >= 4 * 1024 * 1024 {
            per_thread_bytes = per_thread_bytes.min(cap_per_thread);
        }
    }
    per_thread_bytes = per_thread_bytes.div_ceil(SUB_CHUNK_BYTES) * SUB_CHUNK_BYTES;
    let total_bytes = per_thread_bytes * n_threads;
    // Allocate UNTOUCHED anonymous pages so parallel worker threads perform true local NUMA first-touch.
    let Ok(buf) = NumaHostGuard::alloc_untouched(total_bytes, mbind_node) else {
        return 0.0;
    };
    let base_addr = buf.ptr as usize;
    let start_barrier = Barrier::new(n_threads + 1);
    let end_barrier = Barrier::new(n_threads + 1);
    let stop = AtomicBool::new(false);
    let bytes_read = AtomicU64::new(0);
    let stop_ref = &stop;
    let bytes_ref = &bytes_read;

    // Barrier-scoped fixed time window (~400 ms) with 256 KiB sub-chunk accounting:
    // workers synchronize on BOTH `start_barrier` and `end_barrier` so `elapsed` exactly brackets
    // all credited `bytes_read` without skewing heterogeneous big.LITTLE / P+E cores.
    let elapsed = thread::scope(|s| {
        let _stop_guard = StopOnDrop(stop_ref);
        for (ti, &core) in cores.iter().enumerate() {
            let ptr = base_addr + ti * per_thread_bytes;
            let local_node = mbind_node.or_else(|| core_numa_node(topo, core));
            let sb = &start_barrier;
            let eb = &end_barrier;
            s.spawn(move || {
                pin_current_thread_to_cpu(core);
                // Bind each worker's page-aligned slice to its own core's NUMA node when `mbind_node` is `None`
                // so SNC / multi-socket threads never cross-contend on a single node.
                if mbind_node.is_none() {
                    if let Some(node) = local_node {
                        if node < 64 {
                            // SAFETY: `[ptr, +per_thread_bytes)` is a disjoint page-aligned sub-region of `buf`.
                            let _ = unsafe {
                                os::mbind_pages(ptr as *mut u8, per_thread_bytes, os::NumaBindTarget::SingleNode(node))
                            };
                        }
                    }
                }
                // Parallel first-touch faulting physical pages onto this worker's local NUMA node.
                // SAFETY: Each thread owns its disjoint `[ptr, +per_thread_bytes)` slice until join.
                unsafe {
                    std::ptr::write_bytes(ptr as *mut u8, (ti as u8).wrapping_add(1), per_thread_bytes);
                }
                // SAFETY: `[ptr, +per_thread_bytes)` is 256 KiB aligned and initialized above.
                let slice = unsafe { std::slice::from_raw_parts(ptr as *const u64, per_thread_bytes / 8) };
                // Warmup read pass (warms TLB, prefetcher, and core turbo clocks before `t0`).
                std::hint::black_box(dram_read_sub_chunk(slice));

                sb.wait();
                let mut acc = 0u64;
                let mut local_bytes = 0u64;
                let mut off = 0usize;
                while !stop_ref.load(Ordering::Relaxed) {
                    let end = (off + SUB_CHUNK_U64S).min(slice.len());
                    acc ^= dram_read_sub_chunk(&slice[off..end]);
                    local_bytes = local_bytes.saturating_add(((end - off) * 8) as u64);
                    off = if end >= slice.len() { 0 } else { end };
                }
                std::hint::black_box(acc);
                bytes_ref.fetch_add(local_bytes, Ordering::Relaxed);
                eb.wait();
            });
        }

        // Exclude thread spawn, pinning, first-touch, warmup, and join from `t0`, while bracketing
        // exact worker completion via `end_barrier`.
        start_barrier.wait();
        let t0 = Instant::now();
        thread::sleep(Duration::from_millis(WINDOW_MS));
        stop_ref.store(true, Ordering::Release);
        end_barrier.wait();
        t0.elapsed().as_secs_f64()
    });

    let total_gb = (bytes_read.load(Ordering::Acquire) as f64) / 1e9;
    if elapsed > 0.0 {
        total_gb / elapsed
    } else {
        0.0
    }
}

fn bench_pcie_h2d_solo_gbps(
    drv: &'static CudaDriver,
    gpu_numa: Option<u32>,
    bdf: &str,
) -> Result<(f64, os::PcieLinkInfo), ExecError> {
    let bytes: usize = 128 * 1024 * 1024;
    let mut host_buf = NumaHostGuard::alloc(bytes, gpu_numa)?;
    // SAFETY: `host_buf.ptr` owns `bytes` writable bytes before CUDA registration.
    fill_incompressible_bytes(unsafe { std::slice::from_raw_parts_mut(host_buf.ptr, bytes) }, 0x5043_4945_534F_4C4F);
    host_buf.register_cuda(drv, "pcie solo cuMemHostRegister_v2")?;
    let dev_buf = CudaVramGuard::alloc(drv, bytes, "pcie solo alloc")?;
    // Declared after `host_buf` and `dev_buf` so `stream` synchronizes and destroys before they free.
    let stream = CudaStreamGuard::new(drv, "pcie solo stream")?;
    let ev0 = CudaEventGuard::new(drv, "pcie solo ev0")?;
    let ev1 = CudaEventGuard::new(drv, "pcie solo ev1")?;

    let iters = 8usize;
    let mut active_link = os::PcieLinkInfo::default();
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
        // Probe active negotiated PCIe link speed/width WHILE DMA is saturating the link.
        if !bdf.is_empty() {
            active_link = os::probe_pcie_link(bdf);
        }
        drv.check((drv.cuEventSynchronize)(ev1.ev), "ev1 sync")?;
        if active_link.gen == 0 && !bdf.is_empty() {
            active_link = os::probe_pcie_link(bdf);
        }

        let mut ms = 0.0f32;
        drv.check((drv.cuEventElapsedTime_v2)(&mut ms, ev0.ev, ev1.ev), "elapsed")?;
        ms
    };

    let total_gb = ((bytes as f64) * (iters as f64)) / 1e9;
    let secs = (ms as f64) / 1e3;
    Ok((if secs > 0.0 { total_gb / secs } else { 0.0 }, active_link))
}

/// Measures simultaneous PCIe H2D (`p_ov`) and CPU streaming FMADD (`c_ov`)
/// bandwidths on GPU-local host DRAM to compute exact `offload_frac_q16`.
fn bench_pcie_cpu_overlap_gbps(
    drv: &'static CudaDriver,
    gpu_numa: Option<u32>,
    cores: &[u32],
) -> Result<(f64, f64), ExecError> {
    bench_pcie_cpu_overlap_gbps_iters(drv, gpu_numa, cores, 16)
}

fn bench_pcie_cpu_overlap_gbps_iters(
    drv: &'static CudaDriver,
    gpu_numa: Option<u32>,
    cores: &[u32],
    iters: usize,
) -> Result<(f64, f64), ExecError> {
    let pcie_bytes: usize = 128 * 1024 * 1024;
    let mut pcie_host = NumaHostGuard::alloc(pcie_bytes, gpu_numa)?;
    // SAFETY: `pcie_host.ptr` owns `pcie_bytes` writable bytes.
    fill_incompressible_bytes(
        unsafe { std::slice::from_raw_parts_mut(pcie_host.ptr, pcie_bytes) },
        0x5043_4945_4F56_4C50,
    );
    pcie_host.register_cuda(drv, "overlap cuMemHostRegister_v2")?;

    let n_threads = cores.len().max(1);
    let cpu_chunk: usize = 32 * 1024 * 1024;
    const SUB_CHUNK_BYTES: usize = 256 * 1024; // 256 KiB (~15-50 us per core) stop-flag granularity
    const SUB_CHUNK_F32S: usize = SUB_CHUNK_BYTES / 4;
    let cpu_total = cpu_chunk * n_threads;
    let cpu_host = NumaHostGuard::alloc_untouched(cpu_total, gpu_numa)?;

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
    let start_barrier = Barrier::new(n_threads + 1);

    // `thread::scope` + `StopOnDrop` guarantee all CPU workers stop and join BEFORE `cpu_host`,
    // `pcie_host`, `dev_buf`, or `stream` drop — even if any CUDA call fails early.
    let stop_ref = &stop;
    let done_ref = &cpu_bytes_done;
    let sb_ref = &start_barrier;
    let wall_s = thread::scope(|s| -> Result<f64, ExecError> {
        let _stop_guard = StopOnDrop(stop_ref);
        let worker_cores: Vec<u32> = if cores.is_empty() { vec![0] } else { cores.to_vec() };
        for (ti, core) in worker_cores.into_iter().enumerate() {
            let ptr = cpu_base + ti * cpu_chunk;
            s.spawn(move || {
                pin_current_thread_to_cpu(core);
                // Initialize disjoint `cpu_chunk` with deterministic non-zero f32 values.
                // SAFETY: `[ptr, +cpu_chunk)` is 4B+ aligned, disjoint per worker, and live until scope join.
                let data_mut = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, cpu_chunk / 4) };
                for (k, slot) in data_mut.iter_mut().enumerate() {
                    let byte = ((ti.wrapping_mul(131) ^ k.wrapping_mul(17)).wrapping_add(1) & 0xFF) as u8;
                    *slot = (f32::from(byte) - 127.5) * 0.0078125;
                }
                let data: &[f32] = data_mut;

                // Streaming vectorizable 8-lane FMADD kernel (auto-vectorizes to AVX2/AVX-512/NEON).
                let x = [0.125f32, -0.25, 0.375, -0.5, 0.625, -0.75, 0.875, -0.1875];
                let mut sum = 0.0f32;
                let mut local_bytes = 0u64;

                // Wait until all pinned workers are initialized before `cuEventRecord(ev0)`.
                sb_ref.wait();

                let mut off = 0usize;
                while !stop_ref.load(Ordering::Acquire) {
                    let end = off + SUB_CHUNK_F32S;
                    sum += overlap_fmadd_sub_chunk(&data[off..end], &x);
                    // Credit ONLY sub-chunks completed strictly before `stop` fires.
                    if !stop_ref.load(Ordering::Acquire) {
                        local_bytes += SUB_CHUNK_BYTES as u64;
                    } else {
                        break;
                    }
                    off = if end >= data.len() { 0 } else { end };
                }
                std::hint::black_box(sum);
                done_ref.fetch_add(local_bytes, Ordering::Relaxed);
            });
        }

        // Release all pinned streaming workers synchronously BEFORE `cuEventRecord(ev0)`.
        sb_ref.wait();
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
        // Stop CPU workers immediately at the exact end of the PCIe window so post-PCIe work is never credited.
        stop_ref.store(true, Ordering::Release);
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
    bench_nvme_odirect_gbps_sized(dir, 1024 * 1024 * 1024)
}

fn bench_nvme_odirect_gbps_sized(dir: &Path, total_bytes: usize) -> Result<(f64, f64), ExecError> {
    std::fs::create_dir_all(dir)
        .map_err(|e| ExecError::Io(format!("failed to create nvme calibration dir `{}`: {e}", dir.display())))?;
    let probe_path = dir.join(format!(".kaze_edge_calib_odirect_{}.tmp", std::process::id()));
    let _unlink_guard = UnlinkProbeGuard(probe_path.clone());

    const QD: usize = 64;
    const SUB_BLOCK_BYTES: usize = 1024 * 1024; // 1 MiB per SQE -> 64 MiB per QD=64 batch
    let slab_bytes = QD * SUB_BLOCK_BYTES;
    let total_aligned = total_bytes.max(slab_bytes).div_ceil(slab_bytes) * slab_bytes;
    let num_slabs = total_aligned / slab_bytes;

    let engine = NvmeDirectEngine::new(IoEngine::Auto, QD as u32, 4096)?;
    let mut buf = Some(AlignedBuf::new(slab_bytes, 4096)?);
    fill_incompressible_bytes(buf.as_mut().expect("buf live").as_mut_slice(), 0x4E56_4D45_4341_4C49);

    // QD=64 incompressible O_DIRECT write via NvmeDirectEngine (matching read_batch queue depth).
    let write_file = DirectFile::create_readwrite(&probe_path)?;
    let mut write_reqs: Vec<(u64, *const u8, usize)> = Vec::with_capacity(QD);
    let tw0 = Instant::now();
    for s in 0..num_slabs {
        write_reqs.clear();
        let slab_off = (s * slab_bytes) as u64;
        let base_ptr = buf.as_ref().expect("buf live").as_ptr();
        for q in 0..QD {
            let foff = slab_off + (q * SUB_BLOCK_BYTES) as u64;
            // SAFETY: `q * SUB_BLOCK_BYTES < slab_bytes` stays within disjoint 1 MiB slots of `buf`.
            let src = unsafe { base_ptr.add(q * SUB_BLOCK_BYTES) };
            write_reqs.push((foff, src, SUB_BLOCK_BYTES));
        }
        // SAFETY: All `write_reqs` point to disjoint 4096B-aligned 1 MiB regions inside `buf`.
        if let Err(e) = unsafe { engine.write_batch(&write_file, &write_reqs) } {
            if engine.is_poisoned() {
                if let Some(leaked) = buf.take() {
                    retain_in_flight_dma_buf(leaked);
                }
            }
            return Err(e.into());
        }
    }
    write_file.sync_all()?;
    let tw = tw0.elapsed().as_secs_f64();
    drop(write_file);

    // QD=64 incompressible O_DIRECT read via NvmeDirectEngine (`io_uring` / Linux AIO).
    let read_file = DirectFile::open_readonly(&probe_path)?;
    let mut reqs: Vec<(u64, *mut u8, usize)> = Vec::with_capacity(QD);
    let tr0 = Instant::now();
    for s in 0..num_slabs {
        reqs.clear();
        let slab_off = (s * slab_bytes) as u64;
        let base_mut = buf.as_mut().expect("buf live").as_mut_ptr();
        for q in 0..QD {
            let foff = slab_off + (q * SUB_BLOCK_BYTES) as u64;
            // SAFETY: `q * SUB_BLOCK_BYTES < slab_bytes` stays within disjoint 1 MiB slots of `buf`.
            let dst = unsafe { base_mut.add(q * SUB_BLOCK_BYTES) };
            reqs.push((foff, dst, SUB_BLOCK_BYTES));
        }
        // SAFETY: All `reqs` point to disjoint 4096B-aligned 1 MiB regions inside `buf`.
        if let Err(e) = unsafe { engine.read_batch(&read_file, &reqs) } {
            if engine.is_poisoned() {
                if let Some(leaked) = buf.take() {
                    retain_in_flight_dma_buf(leaked);
                }
            }
            return Err(e.into());
        }
    }
    let tr = tr0.elapsed().as_secs_f64();
    drop(read_file);

    let gb = (total_aligned as f64) / 1e9;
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
            assert_eq!(
                os::probe_cpu_isa_from_cpuinfo(
                    "flags : fpu avx2 fma f16c avx512f avx512bw avx512vl avx512dq avx512_vnni avx512_bf16\n"
                ),
                "avx512_bf16"
            );
            assert_eq!(
                os::probe_cpu_isa_from_cpuinfo(
                    "flags : fpu avx512f avx512bw avx512vl avx512dq fma f16c avx512_vnni avx512_bf16 amx_tile amx_bf16 amx_int8\n"
                ),
                "amx"
            );
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu sse2\n"), "scalar");
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd sve sve2 bf16 i8mm\n"), "sve2");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd i8mm bf16\n"), "i8mm");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd\n"), "neon");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp\n"), "scalar");
        }
    }

    #[test]
    fn reserved_aux_cores_reserves_local_cores_for_aux_reactors() {
        assert_eq!(reserved_aux_cores(1), 0);
        assert_eq!(reserved_aux_cores(2), 0);
        assert_eq!(reserved_aux_cores(3), 1);
        assert_eq!(reserved_aux_cores(7), 1);
        assert_eq!(reserved_aux_cores(8), 2);
        assert_eq!(reserved_aux_cores(24), 2);
    }

    #[test]
    fn alloc_numa_anon_pages_untouched_places_pages_on_worker_local_numa_nodes() {
        let topo = os::cached_numa_topology();
        let nodes: Vec<(u32, u32)> =
            topo.node_physical_cores.iter().filter_map(|(&nid, cores)| cores.first().map(|&c| (nid, c))).collect();
        if nodes.len() < 2 {
            return;
        }
        let slice_bytes = 2 * 1024 * 1024usize;
        let total = slice_bytes * nodes.len();
        let buf = NumaHostGuard::alloc_untouched(total, None).expect("alloc untouched");
        let base = buf.ptr as usize;
        thread::scope(|s| {
            for (idx, &(nid, core)) in nodes.iter().enumerate() {
                let ptr = base + idx * slice_bytes;
                s.spawn(move || {
                    pin_current_thread_to_cpu(core);
                    if nid < 64 {
                        // SAFETY: `[ptr, +slice_bytes)` is a disjoint 2 MiB page-aligned sub-region of `buf`.
                        let _ = unsafe {
                            os::mbind_pages(ptr as *mut u8, slice_bytes, os::NumaBindTarget::SingleNode(nid))
                        };
                    }
                    // SAFETY: Disjoint slice owned by this worker until scope join.
                    unsafe {
                        std::ptr::write_bytes(ptr as *mut u8, (idx as u8) + 1, slice_bytes);
                    }
                    // SAFETY: `ptr` points to a live mapped anonymous page owned by `buf`.
                    let actual_res = unsafe { os::query_page_numa_node(ptr as *const u8) };
                    if let Ok(actual) = actual_res {
                        if actual >= 0 {
                            assert_eq!(
                                actual as u32, nid,
                                "page first-touched on core {core} must reside on NUMA node {nid}"
                            );
                        }
                    }
                });
            }
        });
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn calibrate_benchmarks_overlap_stability_nvme_qd64_and_active_pcie_link() {
        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = CudaContext::retain(gpu).expect("retain CUDA context");
        let drv = ctx.driver();
        let dev = ctx.device();
        let bdf = drv.device_pci_bus_id(dev).unwrap_or_default();
        let gpu_numa = detect_gpu_numa_node(drv, dev);
        let topo = os::cached_numa_topology();
        let base_node = gpu_numa.unwrap_or(0);
        let local_cores =
            topo.node_physical_cores.get(&base_node).cloned().filter(|c| !c.is_empty()).unwrap_or_else(|| vec![0]);
        let same_socket = collect_same_socket_physical_cores(base_node, &local_cores);
        let overlap_n = same_socket.len().saturating_sub(reserved_aux_cores(same_socket.len())).clamp(1, 8);
        let overlap_cores = &same_socket[..overlap_n];

        // 1. Solo H2D + active-load PCIe link probe.
        let (solo_gbps, active_link) = bench_pcie_h2d_solo_gbps(drv, gpu_numa, &bdf).expect("solo h2d");
        assert!(solo_gbps > 1.0, "solo PCIe H2D must be > 1 GB/s, got {solo_gbps:.2}");
        if !bdf.is_empty() && active_link.width > 0 {
            assert!(
                active_link.gen >= 2,
                "active-load PCIe link gen on `{bdf}` must exceed Gen1 ASPM idle, got Gen{} x{}",
                active_link.gen,
                active_link.width
            );
        }

        // 2. Overlap PCIe+CPU stability across iteration counts & bounded by solo.
        let (p8, c8) = bench_pcie_cpu_overlap_gbps_iters(drv, gpu_numa, overlap_cores, 8).expect("overlap 8");
        let (p16, c16) = bench_pcie_cpu_overlap_gbps_iters(drv, gpu_numa, overlap_cores, 16).expect("overlap 16");
        assert!(p8 > 1.0 && p16 > 1.0, "overlap PCIe must be positive: p8={p8:.2}, p16={p16:.2}");
        assert!(c8 > 1.0 && c16 > 1.0, "overlap CPU must be positive: c8={c8:.2}, c16={c16:.2}");
        assert!(
            p16 <= solo_gbps * 1.15,
            "overlap PCIe ({p16:.2} GB/s) must not artificially exceed solo ({solo_gbps:.2} GB/s)"
        );
        let rel_diff_c = ((c16 - c8).abs()) / c16.max(c8);
        assert!(
            rel_diff_c < 0.35,
            "overlap CPU bandwidth must be stable across iter counts (no overshoot bug): c8={c8:.2}, c16={c16:.2}"
        );

        // 3. NVMe O_DIRECT QD=64 incompressible probe cleans up probe file.
        let nvme_dir = std::env::var_os("KAZE_EDGE_SPILL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("kaze-edge-spill"))
            .join(format!("calib_qd64_test_{}", std::process::id()));
        let (rd, wr) = bench_nvme_odirect_gbps_sized(&nvme_dir, 128 * 1024 * 1024).expect("nvme qd64 bench");
        assert!(rd > 0.05 && wr > 0.05, "NVMe QD=64 O_DIRECT must report positive bandwidth: rd={rd:.2}, wr={wr:.2}");
        let leftover = std::fs::read_dir(&nvme_dir).map(|it| it.count()).unwrap_or(0);
        let _ = std::fs::remove_dir_all(&nvme_dir);
        assert_eq!(leftover, 0, "NVMe calibration probe file must be unlinked on exit");
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn calibrate_machine_populates_uma_available_ram_gpus_and_p2p_links() {
        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = CudaContext::retain(gpu).expect("retain CUDA context");
        let drv = ctx.driver();
        let dev_count = drv.device_count().expect("device_count");
        let expected_integrated = ctx.is_integrated();
        drop(ctx);

        let cfg = calibrate_machine(gpu, None).expect("calibrate_machine");
        assert_eq!(cfg.gpu.index, gpu);
        assert_eq!(cfg.gpu.integrated, expected_integrated);
        assert!(cfg.host.total_ram_mib > 0, "total_ram_mib must be positive");
        assert!(
            cfg.host.available_ram_mib > 0 && cfg.host.available_ram_mib <= cfg.host.total_ram_mib,
            "available_ram_mib ({}) must be in (0, total_ram_mib ({})]",
            cfg.host.available_ram_mib,
            cfg.host.total_ram_mib
        );
        assert_eq!(cfg.gpus.len(), dev_count as usize, "gpus inventory must cover all visible CUDA devices");
        assert_eq!(cfg.gpu_by_index(gpu), Some(&cfg.gpu));
        let expected_links = (dev_count as usize).saturating_mul((dev_count as usize).saturating_sub(1));
        assert_eq!(cfg.p2p_links.len(), expected_links, "p2p_links must cover all ordered distinct GPU pairs");
        for link in &cfg.p2p_links {
            assert_ne!(link.src_device, link.dst_device);
            if link.p2p_accessible {
                assert!(
                    link.bandwidth_gbps > 0.0,
                    "accessible P2P link {}->{} must report positive bandwidth",
                    link.src_device,
                    link.dst_device
                );
            } else {
                assert_eq!(link.bandwidth_gbps, 0.0);
            }
        }
        assert!(cfg.calib.is_empty(), "machine recommendations must live exclusively in [calib_roles]");
        assert!(!cfg.calib_roles.is_empty(), "[calib_roles] must contain hardware-measured recommendations");
        assert!(!cfg.host.cpu_features.is_empty(), "host.cpu_features must be populated on Linux");
        let toml = cfg.to_toml_string().expect("serialize MachineConfig");
        let parsed = MachineConfig::from_toml_str(&toml).expect("round-trip MachineConfig");
        assert_eq!(parsed, cfg);
    }
}
