//! Five-tier physical memory allocator, dynamic `dlopen("libcuda.so.1")` `_v2` CUDA driver,
//! CUDA VMM (`vram_vmm`), NUMA affinity (`SYS_mbind`), `Pin-After-Fill`, `--ram-budget`
//! accounting & NVMe overflow routing, 64B cache-line isolated `host_mapped` mailbox
//! (`host_ptr` + `CUdeviceptr`), `O_DIRECT` NVMe (`io_uring` / `SYS_io_setup` / `pread`),
//! fast multi-threaded `.safetensors` loader, and 4096B-aligned `.kew` container.

pub mod arena;
pub mod cuda_driver;
pub mod kew;
pub mod manager;
pub mod numa;
pub mod nvme;
pub mod os;
pub mod safetensors;

pub use arena::{
    HostMappedArena, HostPinnedRegion, MappedRegion, PinMode, RamBudgetGuard, RamBudgetLedger, SegmentedFileMmap,
    VramBuffer, VramVmmPool,
};
pub use cuda_driver::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUmodule, CUresult,
    CUstream, CudaContext, CudaContextGuard, CudaDriver, CUDA_KERNEL_NODE_PARAMS, CUDA_MEMCPY2D, CUDA_SUCCESS,
};
pub use kew::{
    canonical_manifest_sha256, pack_kew, pack_kew_from_memory, pack_kew_from_memory_with_context, pack_kew_selective,
    pack_kew_selective_with_context, KewReader, KewVramLoadItem, PackMode, DEFAULT_MAX_SHARD_BYTES,
};
pub use manager::{
    peek_kew_derive_completed, plan_staged_derive_deferred_weights, AllocateOptions, BufferAddr, LoadOptions,
    MemoryManager, NvmeGatherHandle, StateBackingOdirectHandle, StateRegion, TierBytesBreakdown, WeightLoadFilter,
    WeightLoadStats,
};
pub use numa::{
    advise_hugepage, advise_random, cached_numa_topology, detect_gpu_numa_node, detect_numa_topology, fadvise_dontneed,
    mbind_pages, numa_node_physical_cores, numa_nodes_by_distance, parse_byte_size, parse_cpulist,
    parse_mem_available_bytes, parse_numa_distances_for_online_nodes, parse_pcie_link_speed_gen,
    physical_cores_from_cpus, pin_current_thread_to_cpu, probe_cpu_features, probe_cpu_features_from_cpuinfo,
    probe_cpu_isa, probe_host_ram, probe_mem_available_bytes, probe_pcie_link, probe_pcie_link_in_dir,
    query_page_numa_node, read_exact_at, read_proc_mem_status, DynLib, HostRamInfo, NumaBindTarget, NumaTopology,
    PcieLinkInfo, ProcMemStatus,
};
pub use nvme::{
    read_bytes_odirect, restore_aligned_buf, restore_region_odirect, retain_in_flight_dma_buf, spill_aligned_buf,
    spill_region_odirect, write_bytes_odirect_atomic, AlignedBuf, DirectFile, NvmeBacking, NvmeDirectEngine,
    NvmeGatherStats, NvmeShardSegment, OdirectStreamReader, OdirectStreamWriter, PageAlignedBytes,
    SegmentedNvmeBacking, SPILL_CHUNK_BYTES,
};
pub use safetensors::{CopyOp, SafetensorsIndex, TensorMeta};

use kaze_edge_manifest::ArenaTier;
use thiserror::Error;

/// Errors returned by memory arena allocation, mapping, I/O, and weight loading routines.
#[derive(Debug, Error)]
pub enum MemError {
    #[error("RAM budget exceeded: requested {requested_bytes} B exceeds remaining {remaining_bytes} B")]
    RamBudgetExceeded { requested_bytes: u64, remaining_bytes: u64 },
    #[error("invalid alignment {align} for arena tier `{tier}`")]
    InvalidAlignment { tier: ArenaTier, align: u64 },
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("CUDA driver error in `{op}`: {message} (code {code})")]
    CudaDriver { op: String, code: i32, message: String },
    #[error("OS error in `{op}`: {source}")]
    Os {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("weight loading error: {0}")]
    Weights(String),
}

/// Runtime memory configuration controlling NUMA placement and `--ram-budget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemConfig {
    /// Optional host pinned RAM cap in bytes (`0` = unrestricted).
    pub ram_budget_bytes: u64,
    /// PCIe Root Complex NUMA node of the target GPU (`-1` = auto-detect from sysfs).
    pub gpu_numa_node: i32,
}

impl Default for MemConfig {
    fn default() -> Self {
        Self { ram_budget_bytes: 0, gpu_numa_node: -1 }
    }
}
