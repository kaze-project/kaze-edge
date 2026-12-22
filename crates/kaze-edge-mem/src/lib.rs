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
    physical_cores_from_cpus, pin_current_thread_to_cpu, probe_cpu_isa, probe_host_ram, probe_mem_available_bytes,
    probe_pcie_link, probe_pcie_link_in_dir, query_page_numa_node, read_exact_at, read_proc_mem_status, DynLib,
    HostRamInfo, NumaBindTarget, NumaTopology, PcieLinkInfo, ProcMemStatus,
};
pub use nvme::{
    read_bytes_odirect, restore_aligned_buf, restore_region_odirect, spill_aligned_buf, spill_region_odirect,
    write_bytes_odirect_atomic, AlignedBuf, DirectFile, NvmeBacking, NvmeDirectEngine, NvmeGatherStats,
    NvmeShardSegment, OdirectStreamReader, OdirectStreamWriter, PageAlignedBytes, SegmentedNvmeBacking,
    SPILL_CHUNK_BYTES,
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

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{
        verify, verify_artifacts, verify_artifacts_with_options, ArtifactCheckOptions, ConstValue, IoEngine, KewIndex,
        Manifest, NumaPolicy, KEW_INDEX_FILENAME,
    };
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn test_gpu_index() -> i32 {
        std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
    }

    fn spill_test_dir(tag: &str) -> PathBuf {
        let root = std::env::var_os("KAZE_EDGE_SPILL_DIR")
            .map(PathBuf::from)
            .filter(|p| fs::create_dir_all(p).is_ok())
            .unwrap_or_else(|| std::env::temp_dir().join("kaze-edge-spill-test"));
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = root.join(format!("test_{}_{}_{}", std::process::id(), tag, id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create spill test dir");
        dir
    }

    fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[u64], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut off = 0u64;
        for &(name, dtype, shape, data) in tensors {
            let end = off + data.len() as u64;
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [off, end],
                }),
            );
            off = end;
        }
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut f = fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for &(_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn cpu_parse_byte_size_and_ram_budget_ledger() {
        assert_eq!(parse_byte_size("32G").unwrap(), 32 * 1024 * 1024 * 1024);
        assert_eq!(parse_byte_size("32GiB").unwrap(), 32 * 1024 * 1024 * 1024);
        assert_eq!(parse_byte_size("512M").unwrap(), 512 * 1024 * 1024);
        assert_eq!(parse_byte_size("4096").unwrap(), 4096);
        assert!(parse_byte_size("bad").is_err());

        let ledger = RamBudgetLedger::new(1024);
        let g1 = ledger.try_reserve(600).unwrap();
        assert_eq!(ledger.used_bytes(), 600);
        assert_eq!(ledger.remaining_bytes(), 424);
        assert!(!ledger.would_fit(500));
        assert!(matches!(
            ledger.try_reserve(500),
            Err(MemError::RamBudgetExceeded { requested_bytes: 500, remaining_bytes: 424 })
        ));
        drop(g1);
        assert_eq!(ledger.used_bytes(), 0);
        let _g2 = ledger.try_reserve(1024).unwrap();
        assert_eq!(ledger.remaining_bytes(), 0);
    }

    #[test]
    fn cpu_os_portability_helpers_and_guards() {
        let ps = os::page_size();
        assert!(ps >= 4096 && ps.is_power_of_two());
        assert_eq!(os::page_align_up(0), Some(ps));
        assert_eq!(os::page_align_up(1), Some(ps));
        assert_eq!(os::page_align_up(ps), Some(ps));
        assert_eq!(os::page_align_up(ps + 1), Some(2 * ps));
        assert_eq!(os::page_align_up(usize::MAX), None);

        assert_eq!(os::parse_cpulist("12-17,36-41\n"), vec![12, 13, 14, 15, 16, 17, 36, 37, 38, 39, 40, 41]);
        assert_eq!(os::parse_cpulist("4,0,2-3,2"), vec![0, 2, 3, 4]);
        assert!(os::physical_cores_from_cpus(&[]).is_empty());
        assert!(!os::numa_nodes_by_distance(0).is_empty());

        // `mbind_pages` must reject InterleaveMask(0) and out-of-range SingleNode(64) fail-closed.
        let (ptr, mapped_len) = os::mmap_anonymous(ps).expect("mmap 1 page");
        // SAFETY: `(ptr, mapped_len)` is a live page-aligned anonymous mapping.
        unsafe {
            assert!(matches!(
                os::mbind_pages(ptr, mapped_len, NumaBindTarget::InterleaveMask(0)),
                Err(MemError::InvalidArgument(_))
            ));
            assert!(matches!(
                os::mbind_pages(ptr, mapped_len, NumaBindTarget::SingleNode(64)),
                Err(MemError::InvalidArgument(_))
            ));
            os::munmap_region(ptr, mapped_len);
        }
    }

    #[test]
    fn cpu_safetensors_load_into_slice_rejects_overlap_bad_shard_and_zero_interleave() {
        let dir = spill_test_dir("st_soundness");
        let a: Vec<u8> = (0u8..32).collect();
        let b: Vec<u8> = (100u8..132).collect();
        write_safetensors_file(&dir.join("s.safetensors"), &[("a", "U8", &[4, 8], &a), ("b", "U8", &[4, 8], &b)]);
        let idx = SafetensorsIndex::open(&dir).unwrap();
        let meta_a = idx.get("a").unwrap();
        let meta_b = idx.get("b").unwrap();

        // 1. Overlapping contiguous CopyOps must be rejected before parallel writes.
        let overlap_contig = vec![
            CopyOp {
                shard_idx: meta_a.shard_idx,
                src_file_offset: meta_a.file_offset,
                dst_offset: 0,
                row_bytes: 16,
                rows: 1,
                src_pitch: 16,
                dst_pitch: 16,
            },
            CopyOp {
                shard_idx: meta_b.shard_idx,
                src_file_offset: meta_b.file_offset,
                dst_offset: 8,
                row_bytes: 16,
                rows: 1,
                src_pitch: 16,
                dst_pitch: 16,
            },
        ];
        let mut dst = vec![0u8; 32];
        let err = idx.load_into_slice(&overlap_contig, &mut dst, 2).expect_err("must reject overlapping copies");
        assert!(err.to_string().contains("overlapping"), "got: {err}");

        // 2. Overlapping strided 2D CopyOps must be rejected.
        let overlap_strided = vec![
            CopyOp {
                shard_idx: meta_a.shard_idx,
                src_file_offset: meta_a.file_offset,
                dst_offset: 0,
                row_bytes: 8,
                rows: 2,
                src_pitch: 8,
                dst_pitch: 16,
            },
            CopyOp {
                shard_idx: meta_b.shard_idx,
                src_file_offset: meta_b.file_offset,
                dst_offset: 4,
                row_bytes: 8,
                rows: 2,
                src_pitch: 8,
                dst_pitch: 16,
            },
        ];
        assert!(idx.load_into_slice(&overlap_strided, &mut dst, 2).is_err());

        // 3. Disjoint interleaved strided 2D CopyOps (overlapping bounding boxes, disjoint rows) succeed.
        let disjoint_strided = vec![
            CopyOp {
                shard_idx: meta_a.shard_idx,
                src_file_offset: meta_a.file_offset,
                dst_offset: 0,
                row_bytes: 8,
                rows: 2,
                src_pitch: 8,
                dst_pitch: 16,
            },
            CopyOp {
                shard_idx: meta_b.shard_idx,
                src_file_offset: meta_b.file_offset,
                dst_offset: 8,
                row_bytes: 8,
                rows: 2,
                src_pitch: 8,
                dst_pitch: 16,
            },
        ];
        dst.fill(0);
        idx.load_into_slice(&disjoint_strided, &mut dst, 2).expect("disjoint interleaved strided copies succeed");
        assert_eq!(&dst[0..8], &a[0..8]);
        assert_eq!(&dst[8..16], &b[0..8]);
        assert_eq!(&dst[16..24], &a[8..16]);
        assert_eq!(&dst[24..32], &b[8..16]);

        // 4. Out-of-bounds shard_idx must be rejected cleanly.
        let bad_shard = vec![CopyOp {
            shard_idx: 99,
            src_file_offset: 0,
            dst_offset: 0,
            row_bytes: 8,
            rows: 1,
            src_pitch: 8,
            dst_pitch: 8,
        }];
        let err = idx.load_into_slice(&bad_shard, &mut dst, 1).expect_err("must reject bad shard_idx");
        assert!(err.to_string().contains("shard_idx"), "got: {err}");

        // 5. Self-overlapping 2D op (`dst_pitch < row_bytes`) must be rejected.
        let bad_pitch = vec![CopyOp {
            shard_idx: meta_a.shard_idx,
            src_file_offset: meta_a.file_offset,
            dst_offset: 0,
            row_bytes: 8,
            rows: 2,
            src_pitch: 8,
            dst_pitch: 4,
        }];
        assert!(idx.load_into_slice(&bad_pitch, &mut dst, 1).is_err());

        // 6. Arithmetic overflow in `(rows - 1) * dst_pitch + row_bytes` must be rejected.
        let overflow_op = vec![CopyOp {
            shard_idx: meta_a.shard_idx,
            src_file_offset: meta_a.file_offset,
            dst_offset: 0,
            row_bytes: 8,
            rows: u64::MAX,
            src_pitch: 8,
            dst_pitch: 16,
        }];
        assert!(idx.load_into_slice(&overflow_op, &mut dst, 1).is_err());

        // 7. `interleave.rows == 0` must fail closed instead of dividing by zero.
        let zero_inter_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [8, 8], "kind": "weight",
                "bind": [{ "tensor": "a", "interleave": { "with": "b", "rows": 0 } }]
            }"#,
        )
        .unwrap();
        let err = idx
            .plan_buffer_copies("zero_inter", &zero_inter_spec, 64)
            .expect_err("interleave.rows == 0 must return Err");
        assert!(err.to_string().contains("interleave rows must be > 0"), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_odirect_all_engines_on_real_nvme() {
        let dir = spill_test_dir("nvme_odirect");
        let file_path = dir.join("odirect_test.bin");
        let payload_len = 16 * 1024; // 4 x 4096B blocks

        let mut wbuf = AlignedBuf::new(payload_len, 4096).unwrap();
        for (i, b) in wbuf.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xff) as u8;
        }

        // Write using the default auto-selected NVMe I/O engine (`io_uring` when available).
        let auto_eng = NvmeDirectEngine::new(IoEngine::Auto, 16, 4096).unwrap();
        {
            let wf = DirectFile::create_readwrite(&file_path).unwrap();
            auto_eng.write_at(&wf, 0, &wbuf).unwrap();
        }

        // Read back and verify across io_uring, Linux AIO, and pread!
        for pref in [IoEngine::IoUring, IoEngine::Aio, IoEngine::Pread] {
            let eng = NvmeDirectEngine::new(pref, 16, 4096).unwrap();
            assert_eq!(eng.active_engine(), pref);
            let rf = DirectFile::open_readonly(&file_path).unwrap();
            let mut rbuf = AlignedBuf::new(payload_len, 4096).unwrap();
            eng.read_at(&rf, 0, &mut rbuf).unwrap();
            assert_eq!(rbuf.as_slice(), wbuf.as_slice(), "engine {pref:?} mismatch");

            // Also test batched multi-offset read (2 non-contiguous 4 KiB blocks)
            let mut b0 = AlignedBuf::new(4096, 4096).unwrap();
            let mut b1 = AlignedBuf::new(4096, 4096).unwrap();
            // SAFETY: `b0` and `b1` are distinct 4096B-aligned writable `AlignedBuf`s.
            unsafe {
                eng.read_batch(&rf, &[(8192, b0.as_mut_ptr(), 4096), (4096, b1.as_mut_ptr(), 4096)]).unwrap();
            }
            assert_eq!(b0.as_slice(), &wbuf.as_slice()[8192..12288]);
            assert_eq!(b1.as_slice(), &wbuf.as_slice()[4096..8192]);

            // Unaligned offset must fail closed
            assert!(matches!(
                // SAFETY: `b0` is 4096B-aligned; intentional unaligned file offset tests fail-closed validation.
                unsafe { eng.read_raw_aligned(&rf, 512, b0.as_mut_ptr(), 4096) },
                Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, .. })
            ));

            // Multi-op batch where one op reads past EOF (short I/O) must reap ALL in-flight
            // completions before returning Err and leave the ring clean for subsequent valid reads!
            let mut b2 = AlignedBuf::new(4096, 4096).unwrap();
            // SAFETY: `b0`, `b1`, and `b2` are distinct 4096B-aligned writable `AlignedBuf`s.
            let err = unsafe {
                eng.read_batch(
                    &rf,
                    &[
                        (0, b0.as_mut_ptr(), 4096),
                        (payload_len as u64 + 4096, b1.as_mut_ptr(), 4096),
                        (4096, b2.as_mut_ptr(), 4096),
                    ],
                )
            }
            .expect_err("read past EOF must fail");
            assert!(
                matches!(err, MemError::InvalidArgument(_) | MemError::Os { .. }),
                "engine {pref:?} unexpected err: {err}"
            );

            // Subsequent valid read on the SAME engine instance must succeed cleanly (zero stale CQEs!).
            rbuf.as_mut_slice().fill(0);
            eng.read_at(&rf, 0, &mut rbuf).expect("subsequent read after error must succeed cleanly");
            assert_eq!(rbuf.as_slice(), wbuf.as_slice(), "engine {pref:?} stale CQE corruption");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_vmm_reserve_grow_shrink_preserves_base_ptr_and_low_data() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA test device");
        let gran = VramVmmPool::query_granularity(&ctx).unwrap();
        assert!(
            gran > 0 && gran.is_power_of_two() && gran % 4096 == 0,
            "VMM granularity must be a 4 KiB-aligned power of two, got {gran}"
        );

        let mut pool = VramVmmPool::new(Arc::clone(&ctx), 4 * gran, 2 * gran, gran).unwrap();
        let base_ptr = pool.base_ptr();
        assert_ne!(base_ptr, 0);
        assert_eq!(pool.active_bytes(), 2 * gran);
        assert_eq!(pool.reserved_bytes(), 4 * gran);

        // Write sentinel pattern into the first chunk (low addresses)
        let pattern: Vec<u8> = (0..4096).map(|i| ((i * 17 + 5) & 0xff) as u8).collect();
        let drv = ctx.driver();
        drv.check(
            // SAFETY: `base_ptr` maps `2 * gran >= 4096` writable VRAM bytes and `pattern` has 4096 bytes.
            unsafe { (drv.cuMemcpyHtoD_v2)(base_ptr, pattern.as_ptr().cast::<c_void>(), pattern.len()) },
            "cuMemcpyHtoD_v2(vmm_low)",
        )
        .unwrap();

        // Grow to 4 chunks (8 MiB): base_ptr invariant
        let grown = pool.grow_to(4 * gran).unwrap();
        assert_eq!(grown, 4 * gran);
        assert_eq!(pool.base_ptr(), base_ptr);

        // Shrink tail down to 1 chunk (2 MiB): base_ptr invariant & low-address data intact!
        let shrunk = pool.shrink_tail_to(gran).unwrap();
        assert_eq!(shrunk, gran);
        assert_eq!(pool.base_ptr(), base_ptr);
        assert_eq!(pool.active_bytes(), gran);

        let mut readback = vec![0u8; pattern.len()];
        drv.check(
            // SAFETY: Low chunk `[base_ptr, +gran)` remains mapped after tail shrink.
            unsafe { (drv.cuMemcpyDtoH_v2)(readback.as_mut_ptr().cast::<c_void>(), base_ptr, readback.len()) },
            "cuMemcpyDtoH_v2(vmm_low)",
        )
        .unwrap();
        assert_eq!(readback, pattern, "low-address data must survive tail shrink");

        // Grow back up to 3 chunks (6 MiB): base_ptr STILL invariant!
        let regrown = pool.grow_to(3 * gran).unwrap();
        assert_eq!(regrown, 3 * gran);
        assert_eq!(pool.base_ptr(), base_ptr);
    }

    #[test]
    fn gpu_numa_mbind_pin_after_fill_exceeds_ulimit_and_exposes_uva_dev_ptr() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA test device");
        let gpu_node = ctx.numa_node();

        // 16 MiB > 8 MiB RLIMIT_MEMLOCK — proves Pin-After-Fill bypasses ulimit -l!
        let bytes = 16 * 1024 * 1024;
        let mut reg =
            HostPinnedRegion::alloc_unpinned(Arc::clone(&ctx), bytes, NumaPolicy::GpuLocal, gpu_node, None).unwrap();
        assert!(!reg.is_pinned());
        assert_eq!(reg.dev_ptr(), None);

        // Fill unpinned pages directly (first-touch lands on bound NUMA node)
        for (i, b) in reg.as_mut_slice().iter_mut().enumerate() {
            *b = ((i ^ (i >> 8)) & 0xff) as u8;
        }

        // Verify actual physical page residency via SYS_move_pages when NUMA node detected
        if gpu_node >= 0 {
            // SAFETY: `reg.host_ptr()` points to a live, faulted page owned by `reg`.
            let actual_node = unsafe { query_page_numa_node(reg.host_ptr()) }.unwrap();
            assert_eq!(actual_node, gpu_node, "expected page on GPU NUMA node {gpu_node}, got {actual_node}");
        }

        // Pin-After-Fill via cuMemHostRegister_v2 + cuMemHostGetDevicePointer_v2
        let dev_ptr = reg.pin().unwrap();
        assert!(reg.is_pinned());
        assert_eq!(reg.dev_ptr(), Some(dev_ptr));
        assert_ne!(dev_ptr, 0);

        // Verify GPU can directly DtoD-read from UVA dev_ptr!
        let vbuf = VramBuffer::alloc(Arc::clone(&ctx), 4096).unwrap();
        let drv = ctx.driver();
        drv.check(
            // SAFETY: `vbuf` and pinned UVA `dev_ptr` each cover at least 4096 valid bytes.
            unsafe { (drv.cuMemcpyDtoD_v2)(vbuf.dev_ptr(), dev_ptr, 4096) },
            "cuMemcpyDtoD_v2(uva_to_vram)",
        )
        .unwrap();
        let mut out = vec![0u8; 4096];
        vbuf.copy_to_host(0, &mut out).unwrap();
        assert_eq!(&out[..], &reg.as_slice()[..4096]);
    }

    #[test]
    fn gpu_mailbox_64b_isolation_reset_and_memop_v2_capture() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA test device");
        let mut mb = HostMappedArena::new(Arc::clone(&ctx), 4096, NumaPolicy::GpuLocal, ctx.numa_node()).unwrap();

        let ready = mb.alloc_isolated(8, 64, Some(0)).unwrap();
        let done = mb.alloc_isolated(8, 64, Some(0)).unwrap();
        assert_eq!(ready.host_ptr % 64, 0);
        assert_eq!(ready.dev_ptr % 64, 0);
        assert_eq!(done.host_ptr % 64, 0);
        assert_eq!(done.dev_ptr % 64, 0);
        assert_ne!(ready.host_ptr / 64, done.host_ptr / 64);
        assert_ne!(ready.dev_ptr / 64, done.dev_ptr / 64);

        // Simulate dirty counters from prior step, then verify reset_before_exec_all clears both
        // SAFETY: `ready` and `done` are 64B-aligned 8-byte mailbox regions owned by `mb`.
        unsafe {
            ready.store_u64_release(42);
            done.store_u64_release(99);
        }
        mb.reset_before_exec_all();
        // SAFETY: `ready` and `done` remain valid 64B-aligned 8-byte regions.
        unsafe {
            assert_eq!(ready.load_u64_acquire(), 0);
            assert_eq!(done.load_u64_acquire(), 0);
        }

        // Verify cuStreamWriteValue64_v2 writes to mapped dev_ptr and CPU sees it on host_ptr
        let drv = ctx.driver();
        let mut stream: crate::cuda_driver::CUstream = std::ptr::null_mut();
        drv.check(
            // SAFETY: Context is active and `&mut stream` is valid writable storage.
            unsafe { (drv.cuStreamCreate)(&mut stream, crate::cuda_driver::CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )
        .unwrap();
        drv.check(
            // SAFETY: `stream` is valid and `ready.dev_ptr` is an 8B-aligned device-mapped mailbox word.
            unsafe {
                (drv.cuStreamWriteValue64_v2)(
                    stream,
                    ready.dev_ptr,
                    0xDEAD_BEEF_CAFE_BABE,
                    crate::cuda_driver::CU_STREAM_WRITE_VALUE_DEFAULT,
                )
            },
            "cuStreamWriteValue64_v2",
        )
        .unwrap();
        // SAFETY: `stream` is a live `CUstream` created above.
        drv.check(unsafe { (drv.cuStreamSynchronize)(stream) }, "cuStreamSynchronize").unwrap();
        // SAFETY: `stream` completed above; `ready` is a valid 64B-aligned `u64` mailbox.
        assert_eq!(unsafe { ready.load_u64_acquire() }, 0xDEAD_BEEF_CAFE_BABE);
        // SAFETY: Destroys `stream` once after synchronizing.
        unsafe {
            let _ = (drv.cuStreamDestroy_v2)(stream);
        }
    }

    #[test]
    fn gpu_host_mapped_register_reset_rejects_out_of_slab_and_unaligned() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA test device");
        let mut mb = HostMappedArena::new(Arc::clone(&ctx), 4096, NumaPolicy::GpuLocal, ctx.numa_node()).unwrap();
        let base = mb.host_base();
        let cap = mb.capacity_bytes();

        // Out-of-slab pointers (before base, past end, straddling end, overflow) must fail closed.
        assert!(matches!(
            mb.register_reset(MappedRegion { host_ptr: base.saturating_sub(64), dev_ptr: 0, bytes: 8 }, 0),
            Err(MemError::InvalidArgument(_))
        ));
        assert!(matches!(
            mb.register_reset(MappedRegion { host_ptr: base + cap, dev_ptr: 0, bytes: 8 }, 0),
            Err(MemError::InvalidArgument(_))
        ));
        assert!(matches!(
            mb.register_reset(MappedRegion { host_ptr: base + cap - 4, dev_ptr: 0, bytes: 8 }, 0),
            Err(MemError::InvalidArgument(_))
        ));
        assert!(matches!(
            mb.register_reset(MappedRegion { host_ptr: usize::MAX - 2, dev_ptr: 0, bytes: 8 }, 0),
            Err(MemError::InvalidArgument(_))
        ));

        // Misaligned atomic reset inside the slab must also fail closed.
        assert!(matches!(
            mb.register_reset(MappedRegion { host_ptr: base + 2, dev_ptr: mb.dev_base() + 2, bytes: 4 }, 0),
            Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, .. })
        ));
        assert!(matches!(
            mb.register_reset(MappedRegion { host_ptr: base + 4, dev_ptr: mb.dev_base() + 4, bytes: 8 }, 0),
            Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, .. })
        ));

        // Valid in-slab aligned registration succeeds and resets properly.
        let valid = mb.alloc_isolated(8, 64, None).unwrap();
        // SAFETY: `valid` is a 64B-aligned 8-byte region owned by `mb`.
        unsafe { valid.store_u64_release(0x1234_5678) };
        mb.register_reset(valid, 7).expect("in-slab aligned register_reset must succeed");
        mb.reset_before_exec_all();
        // SAFETY: `valid` remains valid and aligned.
        assert_eq!(unsafe { valid.load_u64_acquire() }, 7);
    }

    #[test]
    fn gpu_host_mapped_capacity_sizing_respects_allocation_order() {
        // Alphabetical order: `mb.a_big` (8192B, align 64) then `mb.z_small` (64B, align 4096).
        // `ordered_bufs` size-sorted order: `mb.z_small` (64B, align 4096) then `mb.a_big` (8192B, align 64)
        // plus another `mb.b_page` (128B, align 4096) that forces 4096B padding between them.
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "mapped-order-test",
          "arenas": {
            "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "buffers": {
            "mb.a_small": { "arena": "mailbox", "dtype": "u8", "shape": [64],   "align": 64,   "kind": "workspace" },
            "mb.b_page":  { "arena": "mailbox", "dtype": "u8", "shape": [128],  "align": 4096, "kind": "workspace" },
            "mb.c_mid":   { "arena": "mailbox", "dtype": "u8", "shape": [256],  "align": 64,   "kind": "workspace" },
            "mb.d_page2": { "arena": "mailbox", "dtype": "u8", "shape": [512],  "align": 4096, "kind": "workspace" },
            "mb.e_page3": { "arena": "mailbox", "dtype": "u8", "shape": [1024], "align": 4096, "kind": "workspace" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "noop": {
              "params": ["out buffer<u8>@mailbox", "out buffer<u8>@mailbox", "out buffer<u8>@mailbox",
                         "out buffer<u8>@mailbox", "out buffer<u8>@mailbox"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "noop", "args": [
              { "buf": "mb.a_small" }, { "buf": "mb.b_page" }, { "buf": "mb.c_mid" },
              { "buf": "mb.d_page2" }, { "buf": "mb.e_page3" }
            ]}] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .expect("exact allocation-order host_mapped sizing must never exhaust slab");
        assert_eq!(mgr.buffer("mb.b_page").unwrap().host_ptr.unwrap() as usize % 4096, 0);
        assert_eq!(mgr.buffer("mb.d_page2").unwrap().host_ptr.unwrap() as usize % 4096, 0);
        assert_eq!(mgr.buffer("mb.e_page3").unwrap().host_ptr.unwrap() as usize % 4096, 0);
    }

    #[test]
    fn gpu_memory_manager_ram_budget_safetensors_and_kew_roundtrip() {
        let dir = spill_test_dir("mgr_e2e");
        let st_dir = dir.join("hf_st");
        let kew_dir = dir.join("packed_kew");
        fs::create_dir_all(&st_dir).unwrap();

        // Synthetic checkpoint with 2 shards: dense BF16 + 2 FP8 experts + u8 packed mix
        let dense_bytes: Vec<u8> = (0..512).map(|i| (i & 0xff) as u8).collect(); // [16, 16] BF16
        let exp0_g: Vec<u8> = vec![0x11u8; 256];
        let exp0_u: Vec<u8> = vec![0x22u8; 256];
        let exp1_g: Vec<u8> = vec![0x33u8; 256];
        let exp1_u: Vec<u8> = vec![0x44u8; 256];
        write_safetensors_file(
            &st_dir.join("model-00001-of-00002.safetensors"),
            &[
                ("dense.w", "BF16", &[16, 16], &dense_bytes),
                ("e0.gate", "F8_E4M3", &[16, 16], &exp0_g),
                ("e0.up", "F8_E4M3", &[16, 16], &exp0_u),
            ],
        );
        write_safetensors_file(
            &st_dir.join("model-00002-of-00002.safetensors"),
            &[("e1.gate", "F8_E4M3", &[16, 16], &exp1_g), ("e1.up", "F8_E4M3", &[16, 16], &exp1_u)],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "mem-e2e-test",
          "arenas": {
            "vram":      { "tier": "vram_static" },
            "elastic":   { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "ram_stage": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": false },
            "mailbox":   { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":    { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 2097152, "shrink_tail_first": true }
          },
          "buffers": {
            "w_dense":     { "arena": "vram",      "dtype": "bf16",    "shape": [16, 16], "kind": "weight", "bind": ["dense.w"] },
            "ram.experts": { "arena": "ram_pool",  "dtype": "fp8e4m3", "shape": [2, 512], "kind": "weight",
                             "bind": ["e0.gate", "e0.up", "e1.gate", "e1.up"], "overflow_arena": "ssd_ro" },
            "ram.stg":     { "arena": "ram_stage", "dtype": "fp8e4m3", "shape": [2, 512], "align": 4096, "kind": "workspace" },
            "mb.ready":    { "arena": "mailbox",   "dtype": "u32",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":     { "arena": "mailbox",   "dtype": "u32",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":      { "arena": "mailbox",   "dtype": "i64",     "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd" }
          },
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "noop": {
              "params": ["in buffer<bf16>@vram", "in buffer<fp8e4m3>@ram_stage", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "workers": {
            "nv": {
              "device": "nvme",
              "watch":  { "buf": "mb.ready", "mode": "monotonic_u32" },
              "reads":  ["ram.experts", "mb.ids"],
              "writes": ["ram.stg"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ram.experts" }, { "buf": "mb.ids" }, { "buf": "ram.stg" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "step_p": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nv"],
              "calls": [
                { "op": "ring", "triggers_worker": "nv", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.ready" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "noop", "args": [{ "buf": "w_dense" }, { "buf": "ram.stg" }, { "state": "expert_cache" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).expect("test manifest verifies");
        let gpu = test_gpu_index();

        // 1. Test unrestricted allocate + safetensors Pin-After-Fill + H2D load + expert_cache cap
        let calib = BTreeMap::<String, ConstValue>::new();
        let cap_4mib = 4 * 1024 * 1024;
        let mut mgr = MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib, Some(cap_4mib))
            .expect("allocate unrestricted");
        assert_eq!(mgr.state("expert_cache").unwrap().active_bytes, cap_4mib);
        assert_eq!(mgr.state("expert_cache").unwrap().backing_bytes, 0);
        assert_eq!(mgr.buffer("ram.experts").unwrap().dev_ptr, 0, "deferred Pin-After-Fill before load");

        let stats = mgr.load_weights(&verified, &st_dir).expect("load safetensors");
        assert_eq!(stats.format, "safetensors");
        assert_eq!(stats.buffers_loaded, 2);
        assert_ne!(mgr.buffer("ram.experts").unwrap().dev_ptr, 0, "pinned after load!");

        let mut got_dense = vec![0u8; 512];
        mgr.copy_from_buffer("w_dense", &mut got_dense).unwrap();
        assert_eq!(got_dense, dense_bytes);

        let mut got_exp = vec![0u8; 1024];
        mgr.copy_from_buffer("ram.experts", &mut got_exp).unwrap();
        assert_eq!(&got_exp[0..256], &exp0_g[..]);
        assert_eq!(&got_exp[256..512], &exp0_u[..]);
        assert_eq!(&got_exp[512..768], &exp1_g[..]);
        assert_eq!(&got_exp[768..1024], &exp1_u[..]);

        // 2. Test `pack_kew` -> Rule 8 verify_artifacts -> zero-copy O_DIRECT KewReader load.
        let kew_idx = pack_kew(&verified, None, &st_dir, &kew_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();
        assert_eq!(kew_idx.buffers.len(), 2);
        let expected_fp = kaze_edge_manifest::kew_weights_fingerprint(
            &m,
            kew_idx.buffers.keys().map(String::as_str),
            kew_idx.derive_completed,
        );
        assert_eq!(kew_idx.manifest_sha256.as_deref(), Some(expected_fp.as_str()));
        verify_artifacts(&verified, None, Some(&kew_dir)).expect("packed .kew passes Rule 8");

        let mut mgr_kew = MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib, Some(cap_4mib))
            .expect("allocate for kew");
        let kstats = mgr_kew.load_weights(&verified, &kew_dir).expect("load .kew O_DIRECT");
        assert_eq!(kstats.format, "kew");
        assert_eq!(kstats.buffers_loaded, 2);
        let mut got_exp_kew = vec![0u8; 1024];
        mgr_kew.copy_from_buffer("ram.experts", &mut got_exp_kew).unwrap();
        assert_eq!(got_exp_kew, got_exp);

        // 3. Test `--ram-budget` overflow routing (budget = 4096 mailbox + 512B < 1024B ram.experts WITH overflow_arena)
        let overflow_cfg = MemConfig { ram_budget_bytes: 4096 + 512, ..MemConfig::default() };
        let mgr_ov = MemoryManager::allocate_on_gpu(gpu, &verified, overflow_cfg, &calib, Some(cap_4mib))
            .expect("overflow_arena routes over-budget buffer to nvme_direct");
        assert!(mgr_ov.is_overflowed("ram.experts"));
        assert_eq!(mgr_ov.buffer("ram.experts").unwrap().tier, ArenaTier::NvmeDirect);

        // 4. Test `--ram-budget` hard rejection (WITHOUT overflow_arena)
        let mut m_no_ov = m.clone();
        m_no_ov.buffers.get_mut("ram.experts").unwrap().overflow_arena = None;
        m_no_ov.arenas.remove("ssd_ro");
        let verified_no_ov = verify(&m_no_ov, None).expect("no-overflow manifest verifies");
        let err = MemoryManager::allocate_on_gpu(gpu, &verified_no_ov, overflow_cfg, &calib, Some(cap_4mib))
            .err()
            .expect("must reject over-budget buffer without overflow_arena");
        assert!(matches!(err, MemError::RamBudgetExceeded { .. }), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_kew_rejects_model_manifest_sha256_and_logical_bytes_mismatch() {
        let dir = spill_test_dir("kew_integrity");
        let st_dir = dir.join("st");
        let kew_dir = dir.join("kew");
        fs::create_dir_all(&st_dir).unwrap();

        let vram_w: Vec<u8> = (0..512).map(|i| (i & 0xff) as u8).collect();
        let ram_w: Vec<u8> = (0..1024).map(|i| ((i * 3) & 0xff) as u8).collect();
        let nvme_w: Vec<u8> = (0..4096).map(|i| ((i * 7) & 0xff) as u8).collect();
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[("v.w", "U8", &[512], &vram_w), ("r.w", "U8", &[1024], &ram_w), ("n.w", "U8", &[4096], &nvme_w)],
        );

        let clean_json = r#"{
          "schema_version": "edge-1",
          "model": "kew-integrity-model",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "w_vram":  { "arena": "vram",     "dtype": "u8",  "shape": [512],  "kind": "weight", "bind": ["v.w"] },
            "w_ram":   { "arena": "ram_pool", "dtype": "u8",  "shape": [1024], "kind": "weight", "bind": ["r.w"] },
            "w_nvme":  { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["n.w"] },
            "ram.stg": { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "mb.req":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done": { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":  { "arena": "mailbox",  "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "ring":  { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait":  { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "use_w": { "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool", "in buffer<u8>@ram_pool"], "impl": { "launches": [{ "module": "m", "entry": "u", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "workers": {
            "nv": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["w_nvme", "mb.ids"],
              "writes": ["ram.stg"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "w_nvme" }, { "buf": "mb.ids" }, { "buf": "ram.stg" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "p": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nv"],
              "calls": [
                { "op": "ring",  "triggers_worker": "nv", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait",  "args": [{ "buf": "mb.done" }] },
                { "op": "use_w", "args": [{ "buf": "w_vram" }, { "buf": "w_ram" }, { "buf": "ram.stg" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(clean_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();
        let calib = BTreeMap::new();

        let orig_idx = pack_kew(&verified, None, &st_dir, &kew_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();
        let idx_path = kew_dir.join(KEW_INDEX_FILENAME);

        let write_idx = |idx: &KewIndex| {
            fs::write(&idx_path, idx.to_json_pretty().unwrap()).unwrap();
        };

        // 1. Model name mismatch fails closed.
        let mut bad_model = orig_idx.clone();
        bad_model.model = "wrong-model".to_string();
        write_idx(&bad_model);
        let mut mgr = MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib, None).unwrap();
        let err = mgr.load_weights(&verified, &kew_dir).expect_err("must reject model mismatch");
        assert!(err.to_string().contains("model"), "got: {err}");

        // 2. Manifest SHA-256 mismatch fails closed (even when derive_completed == true).
        let mut bad_hash = orig_idx.clone();
        bad_hash.derive_completed = true;
        bad_hash.manifest_sha256 = Some("0".repeat(64));
        write_idx(&bad_hash);
        let err = mgr.load_weights(&verified, &kew_dir).expect_err("must reject manifest_sha256 mismatch");
        assert!(err.to_string().contains("manifest_sha256"), "got: {err}");

        // 3. Missing manifest_sha256 fails closed.
        let mut no_hash = orig_idx.clone();
        no_hash.manifest_sha256 = None;
        write_idx(&no_hash);
        let err = mgr.load_weights(&verified, &kew_dir).expect_err("must reject missing manifest_sha256");
        assert!(err.to_string().contains("manifest_sha256"), "got: {err}");

        // 4. Caller-supplied custom raw-file manifest_sha256 succeeds when matching LoadOptions.
        let custom_hash = "ab".repeat(32);
        let mut raw_hash_idx = orig_idx.clone();
        raw_hash_idx.manifest_sha256 = Some(custom_hash.clone());
        write_idx(&raw_hash_idx);
        mgr.load_weights_with_options(
            &verified,
            &kew_dir,
            LoadOptions { manifest_sha256: Some(custom_hash), ..LoadOptions::default() },
        )
        .expect("matching caller-supplied manifest_sha256 must succeed");

        // 5. `entry.logical_bytes != expected_bytes` must be rejected across VRAM, pinned, and NVMe!
        for buf_name in ["w_vram", "w_ram", "w_nvme"] {
            let mut bad_len = orig_idx.clone();
            bad_len.buffers.get_mut(buf_name).unwrap().logical_bytes -= 16;
            write_idx(&bad_len);
            let mut mgr_len =
                MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib, None).unwrap();
            let err = mgr_len
                .load_weights(&verified, &kew_dir)
                .expect_err(&format!("must reject logical_bytes mismatch on {buf_name}"));
            assert!(err.to_string().contains("logical_bytes"), "buf {buf_name} got: {err}");
        }

        // 6. Out-of-bounds shard index in `read_nvme_range` must return Err (no index panic).
        let mut bad_shard = orig_idx.clone();
        bad_shard.buffers.get_mut("w_nvme").unwrap().shard = 99;
        write_idx(&bad_shard);
        let reader = KewReader::open(&kew_dir, IoEngine::Auto).unwrap();
        let mut out_buf = AlignedBuf::new(4096, 4096).unwrap();
        let err = reader.read_nvme_range("w_nvme", 0, &mut out_buf).expect_err("must reject out-of-bounds shard");
        assert!(err.to_string().contains("out of bounds"), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_state_backing_bytes_and_vmm_granularity_invariants() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "backing-bytes-test",
          "calib": {
            "KV_INIT": { "dtype": "u64", "default": 64,  "min": 1, "max": 4096, "role": "kv_resident_pages" },
            "KV_BACK": { "dtype": "u64", "default": 256, "min": 1, "max": 8192, "role": "kv_backing_pages" }
          },
          "arenas": {
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 1024,
              "page_tokens": 16,
              "initial_pages": { "calib": "KV_INIT" },
              "backing_pages": { "calib": "KV_BACK" },
              "backing_arena": "ram_pool"
            },
            "expert_cache": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 2097152,
              "max_bytes": 8388608,
              "shrink_tail_first": true,
              "backing_arena": "ram_pool"
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "3333333333333333333333333333333333333333333333333333333333333333" }
          },
          "ops": {
            "op0": {
              "params": ["inout state@elastic", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_cache" }, { "state": "expert_cache" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr = MemoryManager::allocate_on_gpu(
            test_gpu_index(),
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            Some(2 * 1024 * 1024),
        )
        .unwrap();

        let gran = mgr.vmm_granularity_bytes();
        assert!(gran >= 4096 && gran.is_power_of_two());
        // Pass A honors the arena's `chunk_mib` (64 MiB) clamped to the state's 4 MiB VA reservation.
        assert_eq!(mgr.state_vmm_chunk_bytes("kv_cache"), Some((4 * 1024 * 1024u64).max(gran)));
        assert!(mgr.state_vmm_chunk_bytes("expert_cache").is_some());
        assert_eq!(mgr.state_vmm_chunk_bytes("missing_state"), None);

        // `KV_INIT = 64` -> 64 * 16 * 1024 = 1 MiB (aligned up to `gran` = 2 MiB active VRAM);
        // `KV_BACK = 256` -> 256 * 16 * 1024 = 4 MiB exact host backing!
        let kv = *mgr.state("kv_cache").unwrap();
        assert_eq!(kv.active_bytes, (1024 * 1024u64).max(gran));
        assert_eq!(kv.backing_bytes, 4 * 1024 * 1024);
        assert!(kv.backing_host_ptr.is_some());

        // Growing `expert_cache` from 2 MiB to 4 MiB (into `kv_cache` VA headroom) must update
        // `active_bytes` to 4 MiB while keeping `backing_bytes` fixed at the original 2 MiB allocation!
        let exp_before = *mgr.state("expert_cache").unwrap();
        assert_eq!(exp_before.active_bytes, 2 * 1024 * 1024);
        assert_eq!(exp_before.backing_bytes, 2 * 1024 * 1024);
        assert_eq!(exp_before.reserved_bytes, 4 * 1024 * 1024);
        let grown = mgr.set_state_active_bytes("expert_cache", 4 * 1024 * 1024).unwrap();
        assert_eq!(grown, 4 * 1024 * 1024);
        let exp_after = *mgr.state("expert_cache").unwrap();
        assert_eq!(exp_after.active_bytes, 4 * 1024 * 1024);
        assert_eq!(exp_after.backing_bytes, 2 * 1024 * 1024);
    }

    #[test]
    fn safetensors_reads_real_checkpoint_headers_when_env_set() {
        let Ok(ckpt_env) = std::env::var("KAZE_EDGE_TEST_WEIGHTS") else {
            return;
        };
        let ckpt = Path::new(&ckpt_env);
        if !ckpt.is_dir() {
            return;
        }
        let idx = SafetensorsIndex::open(ckpt).expect("open safetensors headers");
        assert!(idx.shard_count() > 0);
        assert!(idx.tensor_names().next().is_some());
    }

    #[test]
    fn safetensors_segment_rows_cols_interleave_and_u8_raw_concat() {
        let dir = spill_test_dir("st_segments");
        // Matrix A [4, 4] of u8: row r col c = r*10 + c
        let mut a = Vec::new();
        let mut b = Vec::new();
        for r in 0u8..4 {
            for c in 0u8..4 {
                a.push(r * 10 + c);
                b.push(100 + r * 10 + c);
            }
        }
        // F32 scale [2] = [1.0f32, 2.0f32] (8 bytes)
        let mut scale = Vec::new();
        scale.extend_from_slice(&1.0f32.to_le_bytes());
        scale.extend_from_slice(&2.0f32.to_le_bytes());

        write_safetensors_file(
            &dir.join("seg.safetensors"),
            &[("a", "U8", &[4, 4], &a), ("b", "U8", &[4, 4], &b), ("s", "F32", &[2], &scale)],
        );

        let idx = SafetensorsIndex::open(&dir).unwrap();

        // 1. 2D sub-slice rows [1, 3) cols [1, 3) -> 2x2 = 4 bytes: [11, 12, 21, 22]
        let slice_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [2, 2], "kind": "weight",
                "bind": [{ "tensor": "a", "rows": [1, 3], "cols": [1, 3] }]
            }"#,
        )
        .unwrap();
        let copies = idx.plan_buffer_copies("slice_b", &slice_spec, 4).unwrap();
        let mut out = vec![0u8; 4];
        idx.load_into_slice(&copies, &mut out, 2).unwrap();
        assert_eq!(out, vec![11, 12, 21, 22]);

        // 2. Interleave A and B in 2-row blocks: A[0..2], B[0..2], A[2..4], B[2..4]
        let inter_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [8, 4], "kind": "weight",
                "bind": [{ "tensor": "a", "interleave": { "with": "b", "rows": 2 } }]
            }"#,
        )
        .unwrap();
        let icopies = idx.plan_buffer_copies("inter_b", &inter_spec, 32).unwrap();
        let mut iout = vec![0u8; 32];
        idx.load_into_slice(&icopies, &mut iout, 2).unwrap();
        assert_eq!(&iout[0..8], &a[0..8]);
        assert_eq!(&iout[8..16], &b[0..8]);
        assert_eq!(&iout[16..24], &a[8..16]);
        assert_eq!(&iout[24..32], &b[8..16]);

        // 3. `u8` buffer must NOT bypass dtype validation when binding a non-u8 (`F32`) tensor!
        let mismatch_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [24], "kind": "weight",
                "bind": ["a", "s"]
            }"#,
        )
        .unwrap();
        let err = idx
            .plan_buffer_copies("mismatch_u8", &mismatch_spec, 24)
            .expect_err("u8 buffer must reject mismatched F32 tensor dtype");
        assert!(err.to_string().contains("dtype mismatch"), "got: {err}");

        // Same-dtype multi-tensor concat (`u8` + `u8` = 32B) succeeds cleanly.
        let concat_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [32], "kind": "weight",
                "bind": ["a", "b"]
            }"#,
        )
        .unwrap();
        let ccopies = idx.plan_buffer_copies("concat_u8", &concat_spec, 32).unwrap();
        let mut cout = vec![0u8; 32];
        idx.load_into_slice(&ccopies, &mut cout, 2).unwrap();
        assert_eq!(&cout[0..16], &a[..]);
        assert_eq!(&cout[16..32], &b[..]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_memory_manager_dynamic_state_resize_preserves_base_ptr() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "vmm-resize-test",
          "arenas": {
            "vram":    { "tier": "vram_static" },
            "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 }
          },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 8388608, "shrink_tail_first": true }
          },
          "buffers": {
            "expert_cap": { "arena": "vram", "dtype": "u64", "shape": [1], "kind": "input", "fill": "state_capacity",
                            "domain": { "capacity_of": "expert_cache" } }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee" }
          },
          "ops": {
            "op0": {
              "params": ["in buffer<u64>@vram", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "buf": "expert_cap" }, { "state": "expert_cache" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();

        let calib = BTreeMap::new();
        let cap_6mib = 6 * 1024 * 1024;
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &calib, Some(cap_6mib))
                .expect("allocate");
        let base = mgr.state("expert_cache").unwrap().base_dev_ptr;
        assert_eq!(mgr.state("expert_cache").unwrap().active_bytes, cap_6mib);

        // Shrink tail to 2 MiB -> base_dev_ptr unchanged
        let shrunk = mgr.set_state_active_bytes("expert_cache", 2 * 1024 * 1024).unwrap();
        assert_eq!(shrunk, 2 * 1024 * 1024);
        assert_eq!(mgr.state("expert_cache").unwrap().base_dev_ptr, base);
        assert_eq!(mgr.state("expert_cache").unwrap().active_bytes, 2 * 1024 * 1024);

        // Grow back to 8 MiB -> base_dev_ptr unchanged
        let grown = mgr.set_state_active_bytes("expert_cache", 8 * 1024 * 1024).unwrap();
        assert_eq!(grown, 8 * 1024 * 1024);
        assert_eq!(mgr.state("expert_cache").unwrap().base_dev_ptr, base);
    }

    #[test]
    fn gpu_numa_override_binds_both_host_pinned_and_mailbox_and_naive_pin_mode_works() {
        let dir = spill_test_dir("numa_pin_mode");
        let w_data: Vec<u8> = (0..65536).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
        write_safetensors_file(&dir.join("m.safetensors"), &[("w0", "U8", &[65536], &w_data)]);

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "numa-pin-test",
          "constants": { "EXPERT_BYTES": 2097152, "TOTAL_EXPERTS": 64 },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "states": {
            "expert_cache": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 67108864,
              "max_bytes": { "mul": ["TOTAL_EXPERTS", "EXPERT_BYTES"] },
              "shrink_tail_first": true
            }
          },
          "buffers": {
            "ram.w0":   { "arena": "ram_pool", "dtype": "u8",  "shape": [65536], "kind": "weight", "bind": ["w0"] },
            "mb.ready": { "arena": "mailbox",  "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "vram.tmp": { "arena": "vram",     "dtype": "u8",  "shape": [1024], "kind": "workspace" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff" }
          },
          "ops": {
            "op0": {
              "params": ["in buffer<u8>@ram_pool", "out buffer<u64>@mailbox", "out buffer<u8>@vram", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "op0", "args": [
              { "buf": "ram.w0" }, { "buf": "mb.ready" }, { "buf": "vram.tmp" }, { "state": "expert_cache" }
            ]}] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();
        let calib = BTreeMap::new();
        let topo = detect_numa_topology();

        // 1. Verify NUMA override binds BOTH `ram_pool` and `mailbox` to node 2 and node 0!
        if topo.num_nodes >= 3 {
            for target_node in [2i32, 0i32] {
                let cfg = MemConfig { ram_budget_bytes: 0, gpu_numa_node: target_node };
                // Also verify auto-sizing when expert_cache_cap_bytes == None caps at StateSpec::BytePool::max_bytes = 128 MiB
                // (or scales down cleanly to >= min_bytes = 64 MiB when GPU free VRAM is tight on shared hosts).
                let probe_ctx = CudaContext::new(gpu).unwrap();
                let (free_vram, _) = probe_ctx.mem_info().unwrap();
                drop(probe_ctx);
                let mut mgr =
                    MemoryManager::allocate_with_pin_mode(gpu, &verified, cfg, &calib, None, PinMode::PinAfterFill)
                        .unwrap();
                let ec_active = mgr.state("expert_cache").unwrap().active_bytes;
                assert!(
                    (64 * 1024 * 1024..=128 * 1024 * 1024).contains(&ec_active),
                    "expected expert_cache active_bytes in [64 MiB, 128 MiB], got {ec_active}"
                );
                if free_vram >= 1024 * 1024 * 1024 + 256 * 1024 * 1024 {
                    assert_eq!(ec_active, 128 * 1024 * 1024);
                }
                let stats = mgr
                    .load_weights_with_options(
                        &verified,
                        &dir,
                        LoadOptions {
                            pin_mode: PinMode::PinAfterFill,
                            pre_evict_page_cache: true,
                            num_threads: Some(2),
                            manifest_sha256: None,
                        },
                    )
                    .unwrap();
                assert_eq!(stats.pin_mode, PinMode::PinAfterFill);
                assert!(stats.rss_bytes > 0);
                assert!(stats.peak_rss_bytes >= stats.rss_bytes);
                assert_eq!(stats.host_pinned_bytes, 65536);

                let ram_ptr = mgr.buffer("ram.w0").unwrap().host_ptr.unwrap();
                let mb_ptr = mgr.buffer("mb.ready").unwrap().host_ptr.unwrap();
                // SAFETY: `ram_ptr` and `mb_ptr` point to live faulted buffers owned by `mgr`.
                let ram_node = unsafe { query_page_numa_node(ram_ptr) }.unwrap();
                // SAFETY: `mb_ptr` points to a live faulted mailbox buffer owned by `mgr`.
                let mb_node = unsafe { query_page_numa_node(mb_ptr) }.unwrap();
                assert_eq!(ram_node, target_node, "ram_pool must land on node {target_node}");
                assert_eq!(mb_node, target_node, "mailbox must land on node {target_node}");
            }
        }

        // 2. Verify NaiveHostAlloc mode loads identical bytes and reports PinMode::NaiveHostAlloc
        let mut mgr_naive = MemoryManager::allocate_with_pin_mode(
            gpu,
            &verified,
            MemConfig::default(),
            &calib,
            Some(4 * 1024 * 1024),
            PinMode::NaiveHostAlloc,
        )
        .unwrap();
        assert_ne!(mgr_naive.buffer("ram.w0").unwrap().dev_ptr, 0, "NaiveHostAlloc pins upfront");
        let nstats = mgr_naive
            .load_weights_with_options(
                &verified,
                &dir,
                LoadOptions {
                    pin_mode: PinMode::NaiveHostAlloc,
                    pre_evict_page_cache: true,
                    num_threads: Some(2),
                    manifest_sha256: None,
                },
            )
            .unwrap();
        assert_eq!(nstats.pin_mode, PinMode::NaiveHostAlloc);
        let mut got = vec![0u8; 65536];
        mgr_naive.copy_from_buffer("ram.w0", &mut got).unwrap();
        assert_eq!(got, w_data);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn bench_real_large_checkpoint_load() {
        let mpath = std::env::var("KAZE_EDGE_TEST_MANIFEST")
            .expect("set KAZE_EDGE_TEST_MANIFEST for ignored large-checkpoint benchmark");
        let wpath_str = std::env::var("KAZE_EDGE_TEST_WEIGHTS")
            .expect("set KAZE_EDGE_TEST_WEIGHTS for ignored large-checkpoint benchmark");
        let wpath = Path::new(&wpath_str);
        let mode =
            match std::env::var("KAZE_EDGE_BENCH_PIN_MODE").unwrap_or_else(|_| "pin-after-fill".to_string()).as_str() {
                "naive-host-alloc" => PinMode::NaiveHostAlloc,
                _ => PinMode::PinAfterFill,
            };
        let numa_override: i32 = std::env::var("KAZE_EDGE_BENCH_NUMA").ok().and_then(|s| s.parse().ok()).unwrap_or(-1);

        let manifest = Manifest::from_file(Path::new(&mpath)).expect("parse manifest");
        let verified = verify(&manifest, None).expect("manifest passes static rules");

        let resolved_calib: BTreeMap<String, ConstValue> =
            manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect();
        let mem_cfg = MemConfig { ram_budget_bytes: 0, gpu_numa_node: numa_override };

        let mut mgr =
            MemoryManager::allocate_with_pin_mode(test_gpu_index(), &verified, mem_cfg, &resolved_calib, None, mode)
                .expect("MemoryManager::allocate");

        let stats = mgr
            .load_weights_with_options(
                &verified,
                wpath,
                LoadOptions {
                    pin_mode: mode,
                    pre_evict_page_cache: true,
                    num_threads: Some(16),
                    manifest_sha256: None,
                },
            )
            .expect("load_weights");
        assert!(stats.buffers_loaded > 0);
        assert!(stats.peak_rss_bytes >= stats.rss_bytes);
    }

    #[test]
    fn nvme_gather_fixed_dedup_cancel_and_ram_budget_overflow() {
        let dir = spill_test_dir("nvme_overflow");
        let st_dir = dir.join("st");
        let kew_dir = dir.join("kew");
        let spill_dir = dir.join("spill");
        fs::create_dir_all(&st_dir).unwrap();
        fs::create_dir_all(&spill_dir).unwrap();

        // Mandatory host_pinned expert weight (4 KiB) + overflowable lookup table (512 rows x 128B = 64 KiB)
        let exp_bytes: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let mut table_bytes = vec![0u8; 512 * 128];
        for row in 0..512usize {
            for col in 0..128usize {
                table_bytes[row * 128 + col] = ((row * 31 + col * 13 + 5) & 0xff) as u8;
            }
        }
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[("exp.w", "F8_E4M3", &[4096], &exp_bytes), ("tbl.w", "F8_E4M3", &[512, 128], &table_bytes)],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "overflow-test",
          "arenas": {
            "vram":      { "tier": "vram_static" },
            "ram_pool":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "ram_stage": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "none", "respect_ram_budget": false },
            "mailbox":   { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":    { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "ram.aa_lookup":  { "arena": "ram_pool",  "dtype": "fp8e4m3", "shape": [512, 128], "kind": "weight",
                                "bind": ["tbl.w"], "overflow_arena": "ssd_ro" },
            "ram.zz_experts": { "arena": "ram_pool",  "dtype": "fp8e4m3", "shape": [4096], "kind": "weight",
                                "bind": ["exp.w"] },
            "ram.stg":        { "arena": "ram_stage", "dtype": "fp8e4m3", "shape": [512, 128], "align": 4096, "kind": "workspace" },
            "mb.ready":       { "arena": "mailbox",   "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":        { "arena": "mailbox",   "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":         { "arena": "mailbox",   "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" },
            "vram.out":       { "arena": "vram",      "dtype": "u8",  "shape": [16], "kind": "output" }
          },
          "modules": {
            "m": { "target": "cubin",    "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
            "c": { "target": "cpu_cabi", "source": "c.so",    "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "cpu_consume": {
              "params": ["in buffer<fp8e4m3>@ram_stage"],
              "impl": { "launches": [{ "module": "c", "entry": "consume", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] }
            },
            "noop": {
              "params": ["in buffer<fp8e4m3>@ram_pool", "out buffer<u8>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "workers": {
            "nv": {
              "device": "nvme",
              "watch":  { "buf": "mb.ready", "mode": "monotonic_u32" },
              "reads":  ["ram.aa_lookup", "mb.ids"],
              "writes": ["ram.stg"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ram.aa_lookup" }, { "buf": "mb.ids" }, { "buf": "ram.stg" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "p": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nv"],
              "calls": [
                { "op": "ring", "triggers_worker": "nv", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.ready" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "cpu_consume", "args": [{ "buf": "ram.stg" }] },
                { "op": "noop", "args": [{ "buf": "ram.zz_experts" }, { "buf": "vram.out" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        // Notice `ram.aa_lookup` sorts BEFORE `ram.zz_experts`, yet with budget = 8 KiB,
        // priority allocation MUST keep non-overflowable `ram.zz_experts` (4 KiB) in RAM
        // and overflow `ram.aa_lookup` (64 KiB) to `nvme_direct`!
        let calib = BTreeMap::new();
        let tight_cfg = MemConfig { ram_budget_bytes: 8192, ..MemConfig::default() };

        // 1. Test raw `.safetensors` zero-copy direct `O_DIRECT` overflow (`SegmentedNvmeBacking`,
        //    zero startup temp file copy!) + sector-dedup `nvme_gather_fixed` + cancel, AND
        //    explicitly test `materialize_nvme_backing` temp-file RAII cleanup.
        {
            let mut mgr = MemoryManager::allocate_on_gpu(gpu, &verified, tight_cfg, &calib, None).unwrap();
            mgr.set_nvme_spill_dir(&spill_dir);
            assert!(!mgr.is_overflowed("ram.zz_experts"));
            assert!(mgr.is_overflowed("ram.aa_lookup"));
            assert_eq!(mgr.buffer("ram.aa_lookup").unwrap().tier, ArenaTier::NvmeDirect);

            let stats = mgr.load_weights(&verified, &st_dir).unwrap();
            assert_eq!(stats.nvme_overflow_buffers, 1);
            assert_eq!(stats.host_pinned_bytes, 4096);
            // Direct zero-copy `O_DIRECT` over original `.safetensors` shard: 0 temp files in `spill_dir`!
            let seg_backing = mgr.segmented_nvme_backing("ram.aa_lookup").expect("zero-copy SegmentedNvmeBacking");
            assert_eq!(seg_backing.shard_count(), 1);
            assert!(mgr.nvme_backing("ram.aa_lookup").is_none(), "direct shard O_DIRECT avoids temp file");
            assert_eq!(
                fs::read_dir(&spill_dir).unwrap().count(),
                0,
                "zero temp spill files created for contiguous raw safetensors overflow"
            );

            // Request 6 UNSORTED rows of 128B spanning low + high sectors.
            let row_ids = [511u64, 32, 31, 5, 1, 0];
            let byte_offs: Vec<u64> = row_ids.iter().map(|&r| r * 128).collect();
            let mut dst = vec![0u8; row_ids.len() * 128];
            // SAFETY: `dst` holds `row_ids.len() * 128` writable bytes.
            let gstats =
                unsafe { mgr.nvme_gather_fixed("ram.aa_lookup", &byte_offs, 128, dst.as_mut_ptr(), None) }.unwrap();
            assert!(!gstats.cancelled);
            assert_eq!(gstats.rows_requested, 6);
            assert!(
                gstats.unique_sectors_read <= 4 && gstats.unique_sectors_read >= 3,
                "must deduplicate overlapping sectors (got {})",
                gstats.unique_sectors_read
            );
            assert_eq!(gstats.bytes_read_odirect, (gstats.unique_sectors_read as u64) * 4096);
            for (i, &r) in row_ids.iter().enumerate() {
                let rs = (r as usize) * 128;
                assert_eq!(&dst[i * 128..(i + 1) * 128], &table_bytes[rs..rs + 128]);
            }

            // `copy_range_from_buffer` must transparently read from `SegmentedNvmeBacking` too.
            let mut slice_back = vec![0u8; 512];
            mgr.copy_range_from_buffer("ram.aa_lookup", 31 * 128, &mut slice_back).unwrap();
            assert_eq!(&slice_back[..], &table_bytes[31 * 128..35 * 128]);

            // Cooperative cancellation test
            let cancel = std::sync::atomic::AtomicBool::new(true);
            // SAFETY: `dst` holds `row_ids.len() * 128` writable bytes.
            let cstats =
                unsafe { mgr.nvme_gather_fixed("ram.aa_lookup", &byte_offs, 128, dst.as_mut_ptr(), Some(&cancel)) }
                    .unwrap();
            assert!(cstats.cancelled);
            assert_eq!(cstats.bytes_read_odirect, 0);
        }
        // Verify materialized temp-file fallback (`materialize_nvme_backing`) auto-deletes on Drop!
        let mat_path = spill_dir.join("explicit_mat.bin");
        {
            let st_idx = SafetensorsIndex::open(&st_dir).unwrap();
            let copies = st_idx.plan_buffer_copies("ram.aa_lookup", &m.buffers["ram.aa_lookup"], 512 * 128).unwrap();
            let eng = NvmeDirectEngine::new(kaze_edge_manifest::IoEngine::Auto, 16, 4096).unwrap();
            let backing = st_idx.materialize_nvme_backing(&copies, 512 * 128, &mat_path, &eng, 2).unwrap();
            assert!(backing.temp_owned);
            assert!(mat_path.is_file());
        }
        assert!(!mat_path.exists(), "temp materialized backing file must be auto-deleted on Drop");

        // 2. Test zero-copy `.kew` overflow backing (`temp_owned == false`, 0 disk copy!)
        pack_kew(&verified, None, &st_dir, &kew_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();
        let mut mgr_kew = MemoryManager::allocate_on_gpu(gpu, &verified, tight_cfg, &calib, None).unwrap();
        let kstats = mgr_kew.load_weights(&verified, &kew_dir).unwrap();
        assert_eq!(kstats.format, "kew");
        assert_eq!(kstats.nvme_overflow_buffers, 1);
        let kbacking = mgr_kew.nvme_backing("ram.aa_lookup").expect(".kew NvmeBacking");
        assert!(!kbacking.temp_owned, ".kew backing must be zero-copy direct on shard");
        let mut kdst = vec![0u8; 2 * 128];
        // SAFETY: `kdst` holds `2 * 128` writable bytes.
        unsafe {
            mgr_kew.nvme_gather_fixed("ram.aa_lookup", &[7 * 128, 300 * 128], 128, kdst.as_mut_ptr(), None).unwrap();
        }
        assert_eq!(&kdst[0..128], &table_bytes[7 * 128..8 * 128]);
        assert_eq!(&kdst[128..256], &table_bytes[300 * 128..301 * 128]);

        // 3. Test transparent RAM fast-path of `nvme_gather_fixed` when unrestricted!
        let mut mgr_ram = MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib, None).unwrap();
        mgr_ram.load_weights(&verified, &st_dir).unwrap();
        assert!(!mgr_ram.is_overflowed("ram.aa_lookup"));
        let mut rdst = vec![0u8; 128];
        // SAFETY: `rdst` holds 128 writable bytes.
        let rstats =
            unsafe { mgr_ram.nvme_gather_fixed("ram.aa_lookup", &[42 * 128], 128, rdst.as_mut_ptr(), None).unwrap() };
        assert_eq!(rstats.bytes_read_odirect, 0);
        assert_eq!(&rdst[..], &table_bytes[42 * 128..43 * 128]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_double_buffer_odirect_spill_and_restore_no_rss_spike() {
        // 1. Zero-double-buffer 64 MiB spill & restore on NVMe proving peak RSS delta ~0
        let dir = spill_test_dir("spill_zero_rss");
        let spill_path = dir.join("session_kv_64m.spill");
        let gpu = test_gpu_index();
        let ctx = CudaContext::new(gpu).expect("open CUDA test device");
        let bytes = 64 * 1024 * 1024usize; // 64 MiB (4 x 16 MiB chunks!)
        let mut region =
            HostPinnedRegion::alloc_pinned_zeroed(Arc::clone(&ctx), bytes, NumaPolicy::GpuLocal, ctx.numa_node(), None)
                .unwrap();

        // Fill 64 MiB with deterministic pattern (verify every 4 KiB page + edges)
        let slice = region.as_mut_slice();
        for (i, chunk) in slice.chunks_exact_mut(8).enumerate() {
            let v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13);
            chunk.copy_from_slice(&v.to_le_bytes());
        }

        let engine = NvmeDirectEngine::new(IoEngine::Auto, 32, 4096).unwrap();
        // SAFETY: `region` owns `bytes` readable 4096B-aligned host bytes.
        let written = unsafe { spill_region_odirect(&engine, &spill_path, region.host_ptr(), bytes as u64).unwrap() };
        assert_eq!(written, bytes as u64);

        // Zero destination region in place, then snapshot VmHWM before restore
        region.as_mut_slice().fill(0);
        let before = read_proc_mem_status();

        // SAFETY: `region` owns `bytes` writable 4096B-aligned host bytes.
        let restored =
            unsafe { restore_region_odirect(&engine, &spill_path, region.host_ptr(), bytes as u64).unwrap() };
        assert_eq!(restored, bytes as u64);
        let after = read_proc_mem_status();

        // Peak RSS must NOT jump by 64 MiB (zero intermediate heap copy -> delta < 4 MiB!)
        let hwm_delta = after.peak_rss_bytes.saturating_sub(before.peak_rss_bytes);
        assert!(
            hwm_delta < 4 * 1024 * 1024,
            "zero-double-buffer restore spiked VmHWM by {} MiB!",
            hwm_delta / (1024 * 1024)
        );

        // Bit-exact verification across all 64 MiB!
        for (i, chunk) in region.as_slice().chunks_exact(8).enumerate() {
            let expected = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13).to_le_bytes();
            assert_eq!(chunk, &expected[..], "mismatch at qword {i}");
        }

        // 2. End-to-end MemoryManager state backing full + per-session slice spill/restore!
        let state_manifest = r#"{
          "schema_version": "edge-1",
          "model": "state-spill-test",
          "calib": {
            "KV_PAGES": { "dtype": "u64", "default": 128, "min": 1, "max": 4096, "role": "kv_resident_pages" }
          },
          "arenas": {
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 1024,
              "page_tokens": 16,
              "initial_pages": { "calib": "KV_PAGES" },
              "backing_arena": "ram_pool",
              "spill_arena": "ssd_ro",
              "spill_policy": "spill_cost"
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "op0": {
              "params": ["inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_cache" }] }] }
          }
        }"#;
        let sm = Manifest::from_json_str(state_manifest).unwrap();
        let sm_verified = verify(&sm, None).unwrap();
        let mut calib = BTreeMap::new();
        calib.insert("KV_PAGES".to_string(), ConstValue::Uint(128)); // 128 * 16 * 1024 = 2 MiB
        let mut smgr = MemoryManager::allocate_on_gpu(gpu, &sm_verified, MemConfig::default(), &calib, None).unwrap();
        let sr = *smgr.state("kv_cache").unwrap();
        let bhp = sr.backing_host_ptr.expect("kv_cache host_pinned backing");
        let bsize = sr.active_bytes as usize;
        assert_eq!(bsize, 2 * 1024 * 1024);
        assert_eq!(sr.backing_bytes, 2 * 1024 * 1024);

        let full_pat: Vec<u8> = (0..bsize).map(|i| ((i * 19 + 11) & 0xff) as u8).collect();
        // SAFETY: `bhp` points to `bsize` writable bytes owned by `smgr` (`kv_cache` host backing).
        unsafe { std::ptr::copy_nonoverlapping(full_pat.as_ptr(), bhp, bsize) };

        let state_full_path = dir.join("kv_full.spill");
        let wfull = smgr.spill_state_backing_odirect("kv_cache", &state_full_path).unwrap();
        assert_eq!(wfull, bsize as u64);
        // SAFETY: `bhp` points to `bsize` writable bytes owned by `smgr`.
        unsafe { std::ptr::write_bytes(bhp, 0, bsize) };
        let rfull = smgr.restore_state_backing_odirect("kv_cache", &state_full_path).unwrap();
        assert_eq!(rfull, bsize as u64);
        // SAFETY: `bhp` points to `bsize` initialized bytes owned by `smgr`.
        let got_full = unsafe { std::slice::from_raw_parts(bhp, bsize) };
        assert_eq!(got_full, &full_pat[..]);

        // Per-session slice spill/restore (offset 4096, non-4096-multiple len 12345 B!)
        let slice_off = 4096u64;
        let slice_len = 12345u64;
        let slice_path = dir.join("kv_sess0.spill");
        let wslice = smgr.spill_state_backing_slice_odirect("kv_cache", slice_off, slice_len, &slice_path).unwrap();
        assert_eq!(wslice, 16384); // 12345 rounded up to 4096
                                   // SAFETY: `[slice_off, slice_off + slice_len) <= bsize` inside `smgr`'s host backing.
        unsafe { std::ptr::write_bytes(bhp.add(slice_off as usize), 0xAA, slice_len as usize) };
        smgr.restore_state_backing_slice_odirect("kv_cache", slice_off, slice_len, &slice_path).unwrap();
        // SAFETY: `[slice_off, slice_off + slice_len) <= bsize` inside `smgr`'s host backing.
        let got_slice = unsafe { std::slice::from_raw_parts(bhp.add(slice_off as usize), slice_len as usize) };
        assert_eq!(got_slice, &full_pat[slice_off as usize..(slice_off + slice_len) as usize]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_window_clipping_contiguous_and_strided_exact() {
        let dir = spill_test_dir("stream_clip");
        // 8x10 matrix (80 B) + contiguous 37 B vector
        let mat: Vec<u8> = (0u8..80).collect();
        let vec_b: Vec<u8> = (100u8..137).collect();
        write_safetensors_file(
            &dir.join("s.safetensors"),
            &[("mat", "U8", &[8, 10], &mat), ("vec_b", "U8", &[37], &vec_b)],
        );
        let st = SafetensorsIndex::open(&dir).unwrap();

        // Buffer combines strided 2D sub-slice (rows [1,7) cols [2,8) -> 6x6 = 36 B) + vec_b (37 B) = 73 B
        let spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [73], "kind": "weight",
                "bind": [{ "tensor": "mat", "rows": [1, 7], "cols": [2, 8] }, "vec_b"]
            }"#,
        )
        .unwrap();
        let copies = st.plan_buffer_copies("mixed", &spec, 73).unwrap();

        let mut expected = vec![0u8; 73];
        st.load_into_slice(&copies, &mut expected, 2).unwrap();

        // Stream in tiny 11-byte windows cutting right across strided rows & op boundaries!
        let mut streamed = vec![0u8; 73];
        let mut win_start = 0u64;
        while win_start < 73 {
            let win_end = (win_start + 11).min(73);
            let clipped = crate::safetensors::clip_copies_to_window(&copies, win_start, win_end);
            if !clipped.is_empty() {
                st.load_into_slice(&clipped, &mut streamed[win_start as usize..win_end as usize], 2).unwrap();
            }
            win_start = win_end;
        }
        assert_eq!(streamed, expected);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn draft_prefix_overlays_selective_kew_and_post_derive_roundtrip() {
        let gpu = test_gpu_index();
        // 1. Hybrid selective `.kew` base + `.safetensors` `draft::` overlay loading test (always runs).
        let dir = spill_test_dir("kew_plus_draft_overlay");
        let base_dir = dir.join("base_st");
        let draft_dir = dir.join("draft_st");
        let base_kew_dir = dir.join("base_kew");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();

        let base_w: Vec<u8> = (0..256).map(|i| ((i * 3 + 1) & 0xff) as u8).collect();
        let draft_w: Vec<u8> = (0..256).map(|i| ((i * 7 + 9) & 0xff) as u8).collect();
        // Deliberately use the SAME raw tensor name `"norm.weight"` in both base and draft checkpoints
        // to prove `"draft::norm.weight"` eliminates collisions!
        write_safetensors_file(&base_dir.join("model.safetensors"), &[("norm.weight", "BF16", &[128], &base_w)]);
        write_safetensors_file(&draft_dir.join("model.safetensors"), &[("norm.weight", "BF16", &[128], &draft_w)]);

        let combined_json = r#"{
          "schema_version": "edge-1",
          "model": "base-plus-draft",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }
          },
          "buffers": {
            "w_base":  { "arena": "ram_pool", "dtype": "bf16", "shape": [128], "kind": "weight", "bind": ["norm.weight"] },
            "w_draft": { "arena": "vram",     "dtype": "bf16", "shape": [128], "kind": "weight", "bind": ["draft::norm.weight"] }
          },
          "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": "4444444444444444444444444444444444444444444444444444444444444444" } },
          "ops": { "op": { "params": ["in buffer<bf16>@ram_pool", "in buffer<bf16>@vram"], "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } } },
          "programs": { "p": { "init": true, "calls": [{ "op": "op", "args": [{ "buf": "w_base" }, { "buf": "w_draft" }] }] } }
        }"#;
        let combined = Manifest::from_json_str(combined_json).unwrap();
        let combined_verified = verify(&combined, None).unwrap();
        // Pack only the base `host_pinned` tier into `.kew`, leaving `draft::` on `.safetensors`.
        pack_kew_selective(
            &combined_verified,
            None,
            &base_dir,
            &[],
            &base_kew_dir,
            DEFAULT_MAX_SHARD_BYTES,
            PackMode::OnlyTier(ArenaTier::HostPinned),
            None,
        )
        .unwrap();

        let calib = BTreeMap::new();
        let mut mgr =
            MemoryManager::allocate_on_gpu(gpu, &combined_verified, MemConfig::default(), &calib, None).unwrap();
        let stats = mgr
            .load_weights_with_overlays(
                &combined_verified,
                &base_kew_dir,
                &[("draft::", &draft_dir)],
                LoadOptions::default(),
            )
            .unwrap();
        assert_eq!(stats.format, "hybrid_kew_safetensors");
        assert_eq!(stats.kew_buffers_loaded, 1);
        assert_eq!(stats.buffers_loaded, 2);

        let mut got_base = vec![0u8; 256];
        let mut got_draft = vec![0u8; 256];
        mgr.copy_from_buffer("w_base", &mut got_base).unwrap();
        mgr.copy_from_buffer("w_draft", &mut got_draft).unwrap();
        assert_eq!(got_base, base_w);
        assert_eq!(got_draft, draft_w);

        // 2. Selective `--only-tier nvme_direct` pack + hybrid `--kew-cache` load + post-`derive` pack!
        let sel_dir = dir.join("sel_st");
        let sel_kew_dir = dir.join("sel_kew");
        let post_derive_kew_dir = dir.join("post_derive_kew");
        fs::create_dir_all(&sel_dir).unwrap();
        let w_vram: Vec<u8> = (0..256).map(|i| ((i * 5 + 3) & 0xff) as u8).collect();
        let w_tbl: Vec<u8> = (0..4096).map(|i| ((i * 11 + 17) & 0xff) as u8).collect();
        write_safetensors_file(
            &sel_dir.join("model.safetensors"),
            &[("vram.w", "U8", &[256], &w_vram), ("tbl.w", "U8", &[4096], &w_tbl)],
        );
        let sel_json = r#"{
          "schema_version": "edge-1",
          "model": "selective-derive-test",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local" },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "raw_src":  { "arena": "vram",     "dtype": "u8",  "shape": [256],  "kind": "source", "bind": ["vram.w"] },
            "derived":  { "arena": "vram",     "dtype": "u8",  "shape": [256],  "kind": "weight" },
            "ssd.tbl":  { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["tbl.w"] },
            "ram.stg":  { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "mb.req":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":   { "arena": "mailbox",  "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": "5555555555555555555555555555555555555555555555555555555555555555" } },
          "ops": {
            "der":   { "params": ["in buffer<u8>@vram", "out buffer<u8>@vram"], "impl": { "launches": [{ "module": "m", "entry": "d", "grid": [1,1,1], "block": [32,1,1] }] } },
            "ring":  { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait":  { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "use_w": { "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool"], "impl": { "launches": [{ "module": "m", "entry": "u", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "workers": {
            "nv": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["ssd.tbl", "mb.ids"],
              "writes": ["ram.stg"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ssd.tbl" }, { "buf": "mb.ids" }, { "buf": "ram.stg" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "d": { "derive": true, "calls": [{ "op": "der", "args": [{ "buf": "raw_src" }, { "buf": "derived" }] }] },
            "p": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nv"],
              "calls": [
                { "op": "ring",  "triggers_worker": "nv", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait",  "args": [{ "buf": "mb.done" }] },
                { "op": "use_w", "args": [{ "buf": "derived" }, { "buf": "ram.stg" }] }
              ]
            }
          }
        }"#;
        let sel_manifest = Manifest::from_json_str(sel_json).unwrap();
        let sel_verified = verify(&sel_manifest, None).unwrap();

        // Pack ONLY `nvme_direct` tier -> partial `.kew` has ONLY `ssd.tbl`!
        let partial_idx = pack_kew_selective(
            &sel_verified,
            None,
            &sel_dir,
            &[],
            &sel_kew_dir,
            DEFAULT_MAX_SHARD_BYTES,
            PackMode::OnlyTier(ArenaTier::NvmeDirect),
            None,
        )
        .unwrap();
        assert!(partial_idx.partial);
        assert!(!partial_idx.derive_completed);
        assert_eq!(partial_idx.buffers.len(), 1);
        assert!(partial_idx.buffers.contains_key("ssd.tbl"));
        // Partial `.kew` passed as sole weights_dir fails closed; hybrid options pass cleanly!
        assert!(verify_artifacts(&sel_verified, None, Some(&sel_kew_dir)).is_err());
        verify_artifacts_with_options(
            &sel_verified,
            &ArtifactCheckOptions {
                weights_dir: Some(&sel_dir),
                kew_cache_dir: Some(&sel_kew_dir),
                ..Default::default()
            },
        )
        .unwrap();

        // Hybrid load: `ssd.tbl` zero-copy from partial `.kew`, `raw_src` from `.safetensors`!
        let mut hmgr = MemoryManager::allocate_on_gpu(gpu, &sel_verified, MemConfig::default(), &calib, None).unwrap();
        let hstats =
            hmgr.load_weights_hybrid(&sel_verified, &sel_dir, &[], Some(&sel_kew_dir), LoadOptions::default()).unwrap();
        assert_eq!(hstats.format, "hybrid_kew_safetensors");
        assert_eq!(hstats.kew_buffers_loaded, 1);
        assert_eq!(hstats.buffers_loaded, 2);
        assert!(!hstats.derive_already_completed);
        assert!(!hmgr.nvme_backing("ssd.tbl").unwrap().temp_owned);

        // Simulate `derive` writing transformed bytes into `derived`, release `source` buffers,
        // then pack post-`derive` `.kew`!
        let derived_pat: Vec<u8> = w_vram.iter().map(|b| b ^ 0xA5).collect();
        hmgr.copy_to_buffer("derived", &derived_pat).unwrap();
        assert_eq!(hmgr.release_source_buffers().unwrap(), 256);
        assert!(hmgr.buffer("raw_src").is_none());
        let derived_idx = pack_kew_from_memory(
            &sel_verified,
            &hmgr,
            &post_derive_kew_dir,
            DEFAULT_MAX_SHARD_BYTES,
            PackMode::All,
            true,
            None,
        )
        .unwrap();
        assert!(derived_idx.derive_completed);
        assert!(!derived_idx.buffers.contains_key("raw_src"));
        assert!(derived_idx.buffers.contains_key("derived"));
        assert!(derived_idx.buffers.contains_key("ssd.tbl"));
        verify_artifacts(&sel_verified, None, Some(&post_derive_kew_dir)).unwrap();

        // Reload from post-`derive` `.kew` -> `derive_already_completed == true`, `raw_src` auto-released,
        // `derived` + `ssd.tbl` exact!
        let mut dmgr = MemoryManager::allocate_on_gpu(gpu, &sel_verified, MemConfig::default(), &calib, None).unwrap();
        let dstats = dmgr.load_weights(&sel_verified, &post_derive_kew_dir).unwrap();
        assert_eq!(dstats.format, "kew_derived");
        assert!(dstats.derive_already_completed);
        assert!(dmgr.buffer("raw_src").is_none());
        let mut got_der = vec![0u8; 256];
        dmgr.copy_from_buffer("derived", &mut got_der).unwrap();
        assert_eq!(got_der, derived_pat);
        let mut got_tbl = vec![0u8; 4096];
        dmgr.copy_from_buffer("ssd.tbl", &mut got_tbl).unwrap();
        assert_eq!(got_tbl, w_tbl);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_os_probes_dynlib_and_file_io_isolation() {
        // 1. /proc/meminfo parsing & live host probe
        let parsed =
            os::parse_proc_meminfo("MemTotal:       16384 kB\nMemFree:        1024 kB\nMemAvailable:   8192 kB\n")
                .unwrap();
        assert_eq!(parsed.total_bytes, 16384 * 1024);
        assert_eq!(parsed.available_bytes, 8192 * 1024);
        let fallback_avail = os::parse_proc_meminfo("MemTotal: 4096 kB\n").unwrap();
        assert_eq!(fallback_avail.total_bytes, 4096 * 1024);
        assert_eq!(fallback_avail.available_bytes, 4096 * 1024);
        assert!(os::parse_proc_meminfo("Unrelated: 123\n").is_none());

        let live_ram = os::probe_host_ram().expect("Linux host must expose /proc/meminfo");
        assert!(live_ram.total_bytes > 0);
        assert!(live_ram.available_bytes > 0);

        // 2. PCIe link probe returns zero for empty / UMA / unknown BDF
        assert_eq!(os::probe_pcie_link(""), os::PcieLinkInfo { gen: 0, width: 0 });
        assert_eq!(os::probe_pcie_link("nonexistent_bdf_0000"), os::PcieLinkInfo { gen: 0, width: 0 });

        // 3. CPU ISA detection
        assert!(!os::probe_cpu_isa().is_empty());
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu avx2 avx512f avx512_bf16\n"), "avx512_bf16");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu amx_tile amx_bf16\n"), "amx");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu avx2 avx512f avx512_vnni\n"), "avx512_vnni");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("flags : fpu sse2\n"), "scalar");
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd sve sve2\n"), "sve2");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd i8mm bf16\n"), "i8mm");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd bf16\n"), "bf16");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp asimd\n"), "neon");
            assert_eq!(os::probe_cpu_isa_from_cpuinfo("Features : fp\n"), "scalar");
        }

        // 4. DynLib safe dlopen/dlsym/Drop wrapper
        assert!(os::DynLib::open_name("libnonexistent_kaze_edge_xyz.so.99").is_err());
        let libm = os::DynLib::open_first(&["libm.so.6", "libm.so"]).expect("open libm");
        assert!(libm.symbol_raw("sqrt").is_ok());
        assert!(libm.symbol_raw("definitely_missing_symbol_xyz").is_err());
        assert!(libm.symbol_raw_opt("definitely_missing_symbol_xyz").is_none());

        // 5. OS-isolated read_exact_at & fadvise_dontneed
        let dir = spill_test_dir("os_file_io");
        let p = dir.join("sample.bin");
        fs::write(&p, b"0123456789abcdef").unwrap();
        let f = fs::File::open(&p).unwrap();
        let mut buf = [0u8; 6];
        os::read_exact_at(&f, &mut buf, 4).unwrap();
        assert_eq!(&buf, b"456789");
        os::fadvise_dontneed(&f, 0, 16);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_host_mapped_atomic_reset_all_sizes_and_concurrent_sync() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA test device");
        let mut mb = HostMappedArena::new(Arc::clone(&ctx), 4096, NumaPolicy::GpuLocal, ctx.numa_node()).unwrap();

        let r4 = mb.alloc_isolated(4, 64, Some(0x1122_3344)).unwrap();
        let r8 = mb.alloc_isolated(8, 64, Some(0x0102_0304_0506_0708)).unwrap();
        // 27 bytes (> 8B reset to 0): 8B header + 2*8B qwords + 3B tail
        let r27 = mb.alloc_isolated(27, 64, Some(0)).unwrap();
        // < 8B non-4B entries: 3 bytes and 5 bytes
        let r3 = mb.alloc_isolated(3, 64, Some(0x5A)).unwrap();
        let r5 = mb.alloc_isolated(5, 64, Some(0xA5)).unwrap();

        // Dirty all regions before reset
        // SAFETY: Every allocated region owns its exact byte length inside `mb`.
        unsafe {
            std::ptr::write_bytes(r4.as_mut_ptr(), 0xFF, r4.bytes);
            std::ptr::write_bytes(r8.as_mut_ptr(), 0xFF, r8.bytes);
            std::ptr::write_bytes(r27.as_mut_ptr(), 0xEE, r27.bytes);
            std::ptr::write_bytes(r3.as_mut_ptr(), 0x11, r3.bytes);
            std::ptr::write_bytes(r5.as_mut_ptr(), 0x22, r5.bytes);
        }

        // Exercise concurrent `&self` calls under `Sync` to confirm strictly atomic, race-free resets.
        let mb_ref = &mb;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    for _ in 0..32 {
                        mb_ref.reset_before_exec_all();
                    }
                });
            }
        });

        // SAFETY: All threads joined above; regions remain live and owned by `mb`.
        unsafe {
            assert_eq!(r4.load_u32_acquire(), 0x1122_3344);
            assert_eq!(r8.load_u64_acquire(), 0x0102_0304_0506_0708);
            assert_eq!(std::slice::from_raw_parts(r27.as_mut_ptr(), 27), &[0u8; 27]);
            assert_eq!(std::slice::from_raw_parts(r3.as_mut_ptr(), 3), &[0x5Au8; 3]);
            assert_eq!(std::slice::from_raw_parts(r5.as_mut_ptr(), 5), &[0xA5u8; 5]);
        }
    }

    #[test]
    fn gpu_state_backing_full_spill_restore_when_backing_exceeds_active() {
        let dir = spill_test_dir("backing_gt_active");
        let spill_path = dir.join("kv_full_backing.spill");
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "backing-gt-active-test",
          "calib": {
            "KV_INIT": { "dtype": "u64", "default": 64,  "min": 1, "max": 4096, "role": "kv_resident_pages" },
            "KV_BACK": { "dtype": "u64", "default": 256, "min": 1, "max": 8192, "role": "kv_backing_pages" }
          },
          "arenas": {
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 1024,
              "page_tokens": 16,
              "initial_pages": { "calib": "KV_INIT" },
              "backing_pages": { "calib": "KV_BACK" },
              "backing_arena": "ram_pool",
              "spill_arena": "ssd_ro",
              "spill_policy": "spill_cost"
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "6666666666666666666666666666666666666666666666666666666666666666" }
          },
          "ops": {
            "op0": {
              "params": ["inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "state": "kv_cache" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();

        let sr = *mgr.state("kv_cache").unwrap();
        assert_eq!(sr.backing_bytes, 4 * 1024 * 1024);
        assert!(sr.backing_bytes > sr.active_bytes, "backing_bytes must exceed active_bytes");
        let bhp = sr.backing_host_ptr.expect("host_pinned backing present");
        let total = sr.backing_bytes as usize;

        let pat: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(31) ^ (i >> 9)) & 0xff) as u8).collect();
        // SAFETY: `bhp` owns `total == sr.backing_bytes` writable host bytes.
        unsafe { std::ptr::copy_nonoverlapping(pat.as_ptr(), bhp, total) };

        let written = mgr.spill_state_backing_odirect("kv_cache", &spill_path).unwrap();
        assert_eq!(written, sr.backing_bytes, "must spill full backing_bytes, not truncated to active_bytes");

        // SAFETY: `bhp` owns `total` writable host bytes.
        unsafe { std::ptr::write_bytes(bhp, 0, total) };
        let restored = mgr.restore_state_backing_odirect("kv_cache", &spill_path).unwrap();
        assert_eq!(restored, sr.backing_bytes, "must restore full backing_bytes");

        // SAFETY: `bhp` owns `total` initialized host bytes.
        let got = unsafe { std::slice::from_raw_parts(bhp, total) };
        assert_eq!(got, &pat[..], "all bytes including [active_bytes..backing_bytes) must match");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_pin_strategy_none_never_pins_across_safetensors_kew_and_pin_all() {
        let dir = spill_test_dir("pin_strategy_none");
        let st_dir = dir.join("st");
        let kew_dir = dir.join("kew");
        fs::create_dir_all(&st_dir).unwrap();

        let data: Vec<u8> = (0..8192).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
        write_safetensors_file(&st_dir.join("model.safetensors"), &[("w", "U8", &[8192], &data)]);

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "pin-none-test",
          "arenas": {
            "ram_unpinned": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "none" }
          },
          "buffers": {
            "ram.w":  { "arena": "ram_unpinned", "dtype": "u8", "shape": [8192], "kind": "weight", "bind": ["w"] },
            "ram.ws": { "arena": "ram_unpinned", "dtype": "u8", "shape": [4096], "kind": "workspace" }
          },
          "modules": {
            "c": { "target": "cpu_cabi", "source": "c.so", "sha256": "7777777777777777777777777777777777777777777777777777777777777777" }
          },
          "ops": {
            "op0": {
              "params": ["in buffer<u8>@ram_unpinned", "out buffer<u8>@ram_unpinned"],
              "impl": { "launches": [{ "module": "c", "entry": "k", "params": ["bytes<16>"], "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "op0", "args": [{ "buf": "ram.w" }, { "buf": "ram.ws" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();
        let calib = BTreeMap::new();

        pack_kew(&verified, None, &st_dir, &kew_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();

        for pin_mode in [PinMode::PinAfterFill, PinMode::NaiveHostAlloc] {
            for load_dir in [&st_dir, &kew_dir] {
                let mut mgr =
                    MemoryManager::allocate_with_pin_mode(gpu, &verified, MemConfig::default(), &calib, None, pin_mode)
                        .unwrap();
                assert_eq!(mgr.buffer("ram.w").unwrap().dev_ptr, 0);
                assert_eq!(mgr.buffer("ram.ws").unwrap().dev_ptr, 0);

                mgr.load_weights(&verified, load_dir).unwrap();
                assert_eq!(mgr.buffer("ram.w").unwrap().dev_ptr, 0, "PinStrategy::None must not pin during load");
                assert_eq!(mgr.buffer("ram.ws").unwrap().dev_ptr, 0);

                mgr.pin_all_host_pinned().unwrap();
                assert_eq!(mgr.buffer("ram.w").unwrap().dev_ptr, 0, "PinStrategy::None must not pin in pin_all");
                assert_eq!(mgr.buffer("ram.ws").unwrap().dev_ptr, 0);

                let mut got = vec![0u8; 8192];
                mgr.copy_from_buffer("ram.w", &mut got).unwrap();
                assert_eq!(got, data);
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_release_source_buffers_frees_all_tiers_and_refunds_ram_budget() {
        let dir = spill_test_dir("release_source");
        let st_dir = dir.join("st");
        let spill_dir = dir.join("spill");
        fs::create_dir_all(&st_dir).unwrap();
        fs::create_dir_all(&spill_dir).unwrap();

        let src_vram = vec![0x11u8; 4096];
        let src_ram = vec![0x22u8; 8192];
        let src_mb = vec![0x55u8; 64];
        let src_nvme = vec![0x33u8; 4096];
        let keep_ram = vec![0x44u8; 4096];
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[
                ("sv", "U8", &[4096], &src_vram),
                ("sr", "U8", &[8192], &src_ram),
                ("smb", "U8", &[64], &src_mb),
                ("sn", "U8", &[4096], &src_nvme),
                ("kr", "U8", &[4096], &keep_ram),
            ],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "release-source-test",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mb_src":   { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "src.vram": { "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "source", "bind": ["sv"] },
            "src.ram":  { "arena": "ram_pool", "dtype": "u8",  "shape": [8192], "kind": "source", "bind": ["sr"] },
            "src.mb":   { "arena": "mb_src",   "dtype": "u8",  "shape": [64],   "align": 64, "kind": "source", "bind": ["smb"] },
            "src.nvme": { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "source", "bind": ["sn"] },
            "ram.stg":  { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "mb.req":   { "arena": "mailbox",  "dtype": "u32", "shape": [1],    "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1],    "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":   { "arena": "mailbox",  "dtype": "i64", "shape": [1],    "align": 64, "kind": "input", "fill": "ngram_ids" },
            "w.derived":{ "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "weight" },
            "w.keep":   { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "kind": "weight", "bind": ["kr"] }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "8888888888888888888888888888888888888888888888888888888888888888" }
          },
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "der": {
              "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool", "in buffer<u8>@mb_src", "in buffer<u8>@ram_pool", "out buffer<u8>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "d", "grid": [1,1,1], "block": [32,1,1] }] }
            },
            "run_w": {
              "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool"],
              "impl": { "launches": [{ "module": "m", "entry": "r", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "workers": {
            "nv_src": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["src.nvme", "mb.ids"],
              "writes": ["ram.stg"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "src.nvme" }, { "buf": "mb.ids" }, { "buf": "ram.stg" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "d": {
              "derive": true,
              "active_workers": ["nv_src"],
              "calls": [
                { "op": "ring", "triggers_worker": "nv_src", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "der", "args": [
                  { "buf": "src.vram" }, { "buf": "src.ram" }, { "buf": "src.mb" }, { "buf": "ram.stg" }, { "buf": "w.derived" }
                ]}
              ]
            },
            "p": {
              "init": true,
              "calls": [{ "op": "run_w", "args": [{ "buf": "w.derived" }, { "buf": "w.keep" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        // Budget covers `src.ram` (8192) + `ram.stg` (4096) + `w.keep` (4096) + `mb_src` (4096) + `mailbox` (4096) = 24576 B
        let cfg = MemConfig { ram_budget_bytes: 24 * 1024, ..MemConfig::default() };
        let mut mgr = MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, cfg, &BTreeMap::new(), None).unwrap();
        mgr.set_nvme_spill_dir(&spill_dir);
        mgr.load_weights(&verified, &st_dir).unwrap();

        let (vram_before, _, ram_before, mapped_before) = mgr.tier_bytes();
        assert_eq!(vram_before, 8192);
        assert_eq!(ram_before, 16384);
        assert!(mapped_before >= 8192);
        assert_eq!(mgr.ram_budget().used_bytes(), 16384 + mapped_before);
        let nvme_tmp_path = mgr.nvme_backing("src.nvme").unwrap().file_path.clone();
        assert!(nvme_tmp_path.is_file());

        let freed = mgr.release_source_buffers().unwrap();
        let (vram_after, _, ram_after, mapped_after) = mgr.tier_bytes();
        let freed_mapped = mapped_before - mapped_after;
        assert!(freed_mapped >= 4096, "source-only host_mapped arena must be released");
        assert!(mapped_after >= 4096, "non-source mailbox arena must stay allocated");
        // VRAM (4096) + host_pinned (8192) + source-only host_mapped slab + temp nvme spill (4096)
        assert_eq!(freed, 4096 + 8192 + freed_mapped + 4096);

        assert_eq!(vram_after, 4096);
        assert_eq!(ram_after, 8192);
        assert_eq!(
            mgr.ram_budget().used_bytes(),
            8192 + mapped_after,
            "RAM budget must be refunded on source release (including source-only host_mapped arena)"
        );
        assert!(!nvme_tmp_path.exists(), "temp materialized source NVMe file must be deleted");

        assert!(mgr.buffer("src.vram").is_none());
        assert!(mgr.buffer("src.ram").is_none());
        assert!(mgr.buffer("src.mb").is_none());
        assert!(mgr.buffer("src.nvme").is_none());
        assert!(mgr.buffer("w.derived").is_some());
        assert!(mgr.buffer("w.keep").is_some());
        assert!(mgr.buffer("mb.req").is_some());

        // Idempotent second call frees 0 bytes
        assert_eq!(mgr.release_source_buffers().unwrap(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_file_mmap_readonly_lazy_state_backing_and_state_d2h_h2d_roundtrip() {
        let dir = spill_test_dir("file_mmap_and_state_copy");
        let st_dir = dir.join("st");
        fs::create_dir_all(&st_dir).unwrap();

        let weight_bytes: Vec<u8> = (0..16_384usize).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        write_safetensors_file(&st_dir.join("model.safetensors"), &[("cold_tbl", "U8", &[16_384], &weight_bytes)]);

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "mmap-and-state-copy-test",
          "arenas": {
            "vmm":     { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "ram_ro":  { "tier": "host_pinned", "numa": "any", "pin_strategy": "none", "respect_ram_budget": false }
          },
          "states": {
            "gdn": { "arena": "vmm", "kind": "per_seq", "bytes_per_seq": 8192, "backing_arena": "ram_ro" }
          },
          "buffers": {
            "w.cold": { "arena": "ram_ro", "dtype": "u8", "shape": [16384], "kind": "weight", "bind": [{ "tensor": "cold_tbl" }] }
          },
          "modules": {
            "m": { "target": "cubin",    "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" },
            "c": { "target": "cpu_cabi", "source": "c.so",    "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "use_cpu": {
              "params": ["in buffer<u8>@ram_ro"],
              "impl": { "launches": [{ "module": "c", "entry": "k_cpu", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] }
            },
            "use_gpu": {
              "params": ["inout state@vmm"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": {
              "init": true,
              "calls": [
                { "op": "use_cpu", "args": [{ "buf": "w.cold" }] },
                { "op": "use_gpu", "args": [{ "state": "gdn" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();
        mgr.load_weights(&verified, &st_dir).unwrap();

        // 1. Read-only file mmap serves exact bytes, rejects writes fail-closed, and is excluded
        //    from pinned DRAM accounting (`tier_bytes().2 == 0`, `file_mmap_bytes() == 16384`).
        let mut readback = vec![0u8; weight_bytes.len()];
        mgr.copy_from_buffer("w.cold", &mut readback).unwrap();
        assert_eq!(readback, weight_bytes);
        assert!(mgr.copy_to_buffer("w.cold", &readback).is_err(), "read-only file-mmapped buffer must reject writes");
        assert_eq!(mgr.tier_bytes().2, 0, "file-mmapped weight must not count against pinned DRAM");
        assert_eq!(mgr.file_mmap_bytes(), weight_bytes.len() as u64);

        // 2. `backing_arena` with `pin_strategy: "none"` stays unpinned (`backing_dev_ptr == 0`)
        //    and resets cleanly to zero via `madvise(MADV_DONTNEED)` (`zero_state_backing`).
        let gdn_region = mgr.state("gdn").expect("gdn state");
        assert!(gdn_region.backing_host_ptr.is_some());
        assert_eq!(gdn_region.backing_dev_ptr, 0, "pin_strategy=none backing must stay lazily unpinned");
        let backing_ptr = gdn_region.backing_host_ptr.expect("backing ptr");
        // SAFETY: `backing_ptr` owns `gdn_region.backing_bytes` writable unpinned host bytes.
        unsafe {
            std::ptr::write_bytes(backing_ptr, 0x5A, 4096);
        }
        mgr.zero_state_backing("gdn").unwrap();
        // SAFETY: `backing_ptr` remains mapped after `MADV_DONTNEED` and faults zero pages on read.
        let zeroed = unsafe { std::slice::from_raw_parts(backing_ptr, 4096) };
        assert!(zeroed.iter().all(|&b| b == 0), "MADV_DONTNEED reset must yield zero bytes");

        // 3. `copy_to_state` / `copy_from_state` roundtrip bit-exact on `PerSeq` device state.
        let pat: Vec<u8> = (0..4096usize).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        mgr.copy_to_state("gdn", &pat).unwrap();
        let mut got = vec![0u8; pat.len()];
        mgr.copy_from_state("gdn", &mut got).unwrap();
        assert_eq!(got, pat);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_file_mmap_skips_derive_written_and_misaligned_weights() {
        let dir = spill_test_dir("file_mmap_guards");
        let st_dir = dir.join("st");
        fs::create_dir_all(&st_dir).unwrap();

        let derive_w: Vec<u8> = (0..4096usize).map(|i| (i & 0xFF) as u8).collect();
        // Second tensor starts at odd offset (+3 bytes) so `align: 64` CANNOT use file mmap directly.
        let pad_w: Vec<u8> = vec![1, 2, 3];
        let aligned_w: Vec<u8> = (0..4096usize).map(|i| ((i * 13) & 0xFF) as u8).collect();
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[
                ("t_derive", "U8", &[4096], &derive_w),
                ("t_pad", "U8", &[3], &pad_w),
                ("t_align64", "U8", &[4096], &aligned_w),
            ],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "mmap-guards-test",
          "arenas": {
            "ram_ro": { "tier": "host_pinned", "numa": "any", "pin_strategy": "none", "respect_ram_budget": false }
          },
          "buffers": {
            "w.derive":  { "arena": "ram_ro", "dtype": "u8", "shape": [4096], "kind": "weight", "bind": [{ "tensor": "t_derive" }] },
            "w.align64": { "arena": "ram_ro", "dtype": "u8", "shape": [4096], "align": 64, "kind": "weight", "bind": [{ "tensor": "t_align64" }] }
          },
          "modules": {
            "c": { "target": "cpu_cabi", "source": "c.so", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "mutate_w": {
              "params": ["inout buffer<u8>@ram_ro"],
              "impl": { "launches": [{ "module": "c", "entry": "mutate_w", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] }
            },
            "read_w": {
              "params": ["in buffer<u8>@ram_ro"],
              "impl": { "launches": [{ "module": "c", "entry": "read_w", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] }
            }
          },
          "programs": {
            "d": { "derive": true, "calls": [{ "op": "mutate_w", "args": [{ "buf": "w.derive" }] }] },
            "p": { "init": true,   "calls": [{ "op": "read_w",   "args": [{ "buf": "w.align64" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();
        mgr.load_weights(&verified, &st_dir).unwrap();

        // Both buffers must remain writable anonymous copies (never PROT_READ file mmap).
        assert_eq!(mgr.file_mmap_bytes(), 0);
        mgr.copy_to_buffer("w.derive", &vec![0x77u8; 4096]).unwrap();
        let mut rb = vec![0u8; 4096];
        mgr.copy_from_buffer("w.align64", &mut rb).unwrap();
        assert_eq!(rb, aligned_w);
        assert!(mgr.buffer("w.align64").unwrap().host_ptr.unwrap() as usize % 64 == 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_mmap_file_readonly_subpage_offset_and_bounds_check() {
        let dir = spill_test_dir("cpu_mmap_ro");
        let path = dir.join("blob.bin");
        let payload: Vec<u8> = (0..12_345usize).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        fs::write(&path, &payload).unwrap();

        let file = fs::File::open(&path).unwrap();
        // Sub-page offset (5000 = 4096 + 904) spanning across page boundaries.
        let (base, data, map_len) = crate::os::mmap_file_readonly(&file, 5000, 4096).unwrap();
        // SAFETY: `data` points to `4096` valid readable bytes inside `[base, base + map_len)`.
        let slice = unsafe { std::slice::from_raw_parts(data, 4096) };
        assert_eq!(slice, &payload[5000..9096]);
        // SAFETY: Releases the live mapping once after `slice` is no longer referenced.
        unsafe { crate::os::munmap_region(base, map_len) };

        // Out-of-bounds range must fail closed before calling `mmap` (prevents SIGBUS).
        assert!(crate::os::mmap_file_readonly(&file, 10_000, 4096).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vmm_stream_sync_nonblocking_and_event_elapsed_time() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA device");
        let drv = ctx.driver();
        let gran = VramVmmPool::query_granularity(&ctx).unwrap();

        // 1. VramBuffer::zero must sync stream 0 so a CU_STREAM_NON_BLOCKING D2H sees all zeros.
        let vbuf = VramBuffer::alloc_zeroed(Arc::clone(&ctx), 65536).unwrap();
        let non_zero = vec![0xA5u8; 65536];
        vbuf.copy_from_host(0, &non_zero).unwrap();
        vbuf.zero().unwrap();

        let mut nb_stream: CUstream = std::ptr::null_mut();
        // SAFETY: Context is active and `&mut nb_stream` is valid writable storage.
        drv.check(
            unsafe {
                (drv.cuStreamCreate)(&mut nb_stream, 1 /* CU_STREAM_NON_BLOCKING */)
            },
            "cuStreamCreate",
        )
        .unwrap();
        let mut h_out = vec![0xFFu8; 65536];
        // SAFETY: `h_out` and `vbuf.dev_ptr()` are valid for 65536 bytes on `nb_stream`.
        drv.check(
            unsafe {
                (drv.cuMemcpyDtoHAsync_v2)(h_out.as_mut_ptr().cast::<c_void>(), vbuf.dev_ptr(), 65536, nb_stream)
            },
            "cuMemcpyDtoHAsync_v2(vbuf)",
        )
        .unwrap();
        // SAFETY: `nb_stream` is a live CUDA stream owned by this test.
        drv.check(unsafe { (drv.cuStreamSynchronize)(nb_stream) }, "cuStreamSynchronize(nb)").unwrap();
        assert!(h_out.iter().all(|&b| b == 0), "VramBuffer::zero must sync stream 0 before non-blocking access");

        // 2. VramVmmPool::grow_to / shrink_tail_to must sync stream 0 before returning / unmapping.
        let mut pool = VramVmmPool::new(Arc::clone(&ctx), gran * 4, gran, gran).unwrap();
        let pat0 = vec![0x3Cu8; 4096];
        // SAFETY: `[0..4096)` is mapped in `pool`.
        drv.check(
            unsafe { (drv.cuMemcpyHtoD_v2)(pool.base_ptr(), pat0.as_ptr().cast::<c_void>(), pat0.len()) },
            "cuMemcpyHtoD_v2(chunk0)",
        )
        .unwrap();
        pool.grow_to(gran * 2).unwrap();
        assert_eq!(pool.chunk_count(), 2);

        // Read newly grown chunk immediately on non-blocking stream: must observe clean zeros.
        let mut chunk1_head = vec![0xEEu8; 4096];
        // SAFETY: `[gran..gran + 4096)` is mapped in `pool`.
        drv.check(
            unsafe {
                (drv.cuMemcpyDtoHAsync_v2)(
                    chunk1_head.as_mut_ptr().cast::<c_void>(),
                    pool.base_ptr() + gran,
                    chunk1_head.len(),
                    nb_stream,
                )
            },
            "cuMemcpyDtoHAsync_v2(chunk1)",
        )
        .unwrap();
        // SAFETY: `nb_stream` is a live CUDA stream owned by this test.
        drv.check(unsafe { (drv.cuStreamSynchronize)(nb_stream) }, "cuStreamSynchronize(nb2)").unwrap();
        assert!(chunk1_head.iter().all(|&b| b == 0), "grow_to must sync cuMemsetD8_v2");

        // Shrink tail chunk and confirm chunk 0 data + CUDA context remain healthy.
        pool.shrink_tail_to(gran).unwrap();
        assert_eq!(pool.chunk_count(), 1);
        let mut got0 = vec![0u8; pat0.len()];
        // SAFETY: `[0..4096)` remains mapped in `pool`.
        drv.check(
            unsafe { (drv.cuMemcpyDtoH_v2)(got0.as_mut_ptr().cast::<c_void>(), pool.base_ptr(), got0.len()) },
            "cuMemcpyDtoH_v2(chunk0)",
        )
        .unwrap();
        assert_eq!(got0, pat0);

        // 3. OOM rollback path: request an impossible chunk size (> total VRAM) and verify clean Err.
        let (_, total_vram) = ctx.mem_info().unwrap();
        let impossible_chunk = kaze_edge_manifest::align_up(total_vram + 64 * 1024 * 1024, gran).unwrap();
        assert!(
            VramVmmPool::new(Arc::clone(&ctx), impossible_chunk, impossible_chunk, impossible_chunk).is_err(),
            "allocating > total VRAM must fail cleanly without poisoning CUDA context"
        );

        // 4. `cuEventElapsedTime_v2` (or CUDA 12.x `cuEventElapsedTime` fallback) works cleanly.
        let mut ev0: CUevent = std::ptr::null_mut();
        let mut ev1: CUevent = std::ptr::null_mut();
        // SAFETY: Context is active and event pointers are valid writable storage.
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev0, 0) }, "cuEventCreate(0)").unwrap();
        // SAFETY: Context is active and event pointers are valid writable storage.
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev1, 0) }, "cuEventCreate(1)").unwrap();
        // SAFETY: Events and `nb_stream` are live CUDA handles owned by this test.
        drv.check(unsafe { (drv.cuEventRecord)(ev0, nb_stream) }, "cuEventRecord(0)").unwrap();
        // SAFETY: Events and `nb_stream` are live CUDA handles owned by this test.
        drv.check(unsafe { (drv.cuEventRecord)(ev1, nb_stream) }, "cuEventRecord(1)").unwrap();
        // SAFETY: `ev1` was recorded on `nb_stream`.
        drv.check(unsafe { (drv.cuEventSynchronize)(ev1) }, "cuEventSynchronize(1)").unwrap();
        let mut elapsed_ms: f32 = -1.0;
        // SAFETY: Both events completed above and `&mut elapsed_ms` is valid writable storage.
        drv.check(unsafe { (drv.cuEventElapsedTime_v2)(&mut elapsed_ms, ev0, ev1) }, "cuEventElapsedTime").unwrap();
        assert!(elapsed_ms >= 0.0, "expected non-negative elapsed ms, got {elapsed_ms}");

        // SAFETY: Destroys test CUDA handles after synchronization.
        unsafe {
            let _ = (drv.cuEventDestroy_v2)(ev0);
            let _ = (drv.cuEventDestroy_v2)(ev1);
            let _ = (drv.cuStreamDestroy_v2)(nb_stream);
        }
    }

    #[test]
    fn nvme_async_batch_over_qd_and_error_recovery() {
        let dir = spill_test_dir("nvme_async_batch");
        let path = dir.join("blob.bin");
        let n_sectors = 96usize; // Exceeds QD=64 to exercise multi-submission & EAGAIN/EBUSY draining.
        let total = n_sectors * 4096;
        let mut payload = vec![0u8; total];
        for s in 0..n_sectors {
            let base = s * 4096;
            for b in 0..4096 {
                payload[base + b] = ((s * 37 + b * 13 + 7) & 0xFF) as u8;
            }
        }
        fs::write(&path, &payload).unwrap();

        for eng_kind in [IoEngine::IoUring, IoEngine::Aio, IoEngine::Pread] {
            let engine = NvmeDirectEngine::new(eng_kind, 64, 4096).unwrap();
            assert!(!engine.is_poisoned());
            let backing = NvmeBacking::open_existing(path.clone(), 0, total as u64, total as u64, 4096, false).unwrap();

            // 1. Batch > QD=64: gather 96 rows (one per sector) in reverse order.
            let offs: Vec<u64> = (0..n_sectors).rev().map(|s| (s * 4096 + 128) as u64).collect();
            let mut dst = vec![0u8; n_sectors * 64];
            // SAFETY: `dst` has room for `n_sectors * 64` writable bytes.
            let stats = unsafe { engine.gather_fixed(&backing, &offs, 64, dst.as_mut_ptr(), None) }.unwrap();
            assert_eq!(stats.rows_requested, n_sectors);
            assert_eq!(stats.unique_sectors_read, n_sectors);
            for (i, &off) in offs.iter().enumerate() {
                let src_off = off as usize;
                assert_eq!(&dst[i * 64..(i + 1) * 64], &payload[src_off..src_off + 64]);
            }

            // 2. Subsequent valid gather on the SAME engine must stay clean (0 stale CQEs).
            let mut dst2 = vec![0u8; 4 * 64];
            let offs2 = [0u64, 4096, 8192, (n_sectors as u64 - 1) * 4096];
            // SAFETY: `dst2` has room for `4 * 64` writable bytes.
            unsafe { engine.gather_fixed(&backing, &offs2, 64, dst2.as_mut_ptr(), None) }.unwrap();
            for (i, &off) in offs2.iter().enumerate() {
                assert_eq!(&dst2[i * 64..(i + 1) * 64], &payload[off as usize..off as usize + 64]);
            }
            assert!(!engine.is_poisoned());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn elastic_vmm_va_reservation_bidirectional_and_static_forbid_resize() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-elastic-vmm",
          "vars": {
            "S": { "max": 2, "role": "num_seqs" },
            "T": { "max": 32, "role": "total_tokens" }
          },
          "arenas": {
            "vram":    { "tier": "vram_static" },
            "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 131072,
              "page_tokens": 16,
              "initial_pages": 1
            },
            "gdn_state": {
              "arena": "elastic",
              "kind": "per_seq",
              "bytes_per_seq": 1048576
            },
            "static_st": {
              "arena": "vram",
              "kind": "per_seq",
              "bytes_per_seq": 4096
            },
            "expert_cache": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 2097152,
              "max_bytes": 16777216,
              "shrink_tail_first": true
            }
          },
          "buffers": {
            "kv.cap":  { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "kind": "input", "fill": "state_capacity", "domain": { "capacity_of": "kv_cache" } },
            "gdn.cap": { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "kind": "input", "fill": "state_capacity", "domain": { "capacity_of": "gdn_state" } }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "use_all": {
              "params": ["in buffer<u64>@mailbox", "in buffer<u64>@mailbox", "inout state@elastic", "inout state@elastic", "inout state@vram", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": ["S", "T", 1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": {
              "init": true,
              "calls": [{ "op": "use_all", "args": [
                { "buf": "kv.cap" }, { "buf": "gdn.cap" },
                { "state": "kv_cache" }, { "state": "gdn_state" }, { "state": "static_st" }, { "state": "expert_cache" }
              ]}]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr = MemoryManager::allocate_on_gpu(
            test_gpu_index(),
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            Some(6 * 1024 * 1024),
        )
        .unwrap();

        let kv0 = *mgr.state("kv_cache").unwrap();
        let gdn0 = *mgr.state("gdn_state").unwrap();
        let ec0 = *mgr.state("expert_cache").unwrap();
        let st0 = *mgr.state("static_st").unwrap();

        // Elastic VMM states carrying `fill: "state_capacity"` must reserve VA > initial_bytes!
        assert_eq!(kv0.active_bytes, 2 * 1024 * 1024);
        assert!(kv0.reserved_bytes >= 6 * 1024 * 1024, "kv_cache VA must allow elastic growth: {kv0:?}");
        assert!(gdn0.reserved_bytes > gdn0.active_bytes, "gdn_state VA must allow elastic growth: {gdn0:?}");
        assert_eq!(ec0.active_bytes, 6 * 1024 * 1024);
        assert!(mgr.is_state_vmm("kv_cache"));
        assert!(!mgr.is_state_vmm("static_st"));

        // Write pattern into kv_cache [0..64 KiB), shrink expert_cache 6 MiB -> 2 MiB, grow kv_cache 2 MiB -> 6 MiB!
        let pat: Vec<u8> = (0..65536usize).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
        mgr.copy_to_state("kv_cache", &pat).unwrap();

        assert_eq!(mgr.set_state_active_bytes("expert_cache", 2 * 1024 * 1024).unwrap(), 2 * 1024 * 1024);
        assert_eq!(mgr.set_state_active_bytes("kv_cache", 6 * 1024 * 1024).unwrap(), 6 * 1024 * 1024);
        let kv1 = mgr.state("kv_cache").unwrap();
        assert_eq!(kv1.base_dev_ptr, kv0.base_dev_ptr, "kv_cache base_dev_ptr must remain invariant on grow");
        assert_eq!(kv1.active_bytes, 6 * 1024 * 1024);

        let mut got = vec![0u8; pat.len()];
        mgr.copy_from_state("kv_cache", &mut got).unwrap();
        assert_eq!(got, pat, "low kv_cache bytes must remain intact after grow");

        // Verify newly grown upper slice [4 MiB..4 MiB + 4096) is live and writable!
        let hi_pat = vec![0x9Du8; 4096];
        mgr.copy_state_slice_h2d("kv_cache", 4 * 1024 * 1024, &hi_pat).unwrap();
        let mut hi_got = vec![0u8; 4096];
        mgr.copy_state_slice_d2h("kv_cache", 4 * 1024 * 1024, &mut hi_got).unwrap();
        assert_eq!(hi_got, hi_pat);

        // Verify `query_vmm_active_bytes` excludes static states and matches live VMM pools.
        let vmm_map = mgr.query_vmm_active_bytes();
        assert_eq!(vmm_map.get("kv_cache").copied(), Some(6 * 1024 * 1024));
        assert_eq!(vmm_map.get("expert_cache").copied(), Some(2 * 1024 * 1024));
        assert!(!vmm_map.contains_key("static_st"));

        // `set_state_active_bytes` must forbid resizing `StateBacking::Static`.
        assert_eq!(mgr.set_state_active_bytes("static_st", st0.active_bytes).unwrap(), st0.active_bytes);
        assert!(
            mgr.set_state_active_bytes("static_st", 4096).is_err(),
            "shrinking StateBacking::Static must fail closed"
        );
    }

    #[test]
    fn byte_pool_auto_size_no_cliff_and_chunk_granularity() {
        // 1. Pure-CPU planner tests: min_bytes = 0 (below old 64 MiB cliff) auto-sizes to free VRAM,
        //    and 20 GiB pool with chunk_mib = 64 produces <= 320 VMM handles (not 10,240 2 MiB handles).
        let gran = 2 * 1024 * 1024u64;
        let chunk_64m = 64 * 1024 * 1024u64;
        let total_24g = 24 * 1024 * 1024 * 1024u64;
        let free_21g = 21 * 1024 * 1024 * 1024u64;
        let max_20g = 20 * 1024 * 1024 * 1024u64;

        let (res, init, chunk) =
            crate::manager::plan_byte_pool_vmm(0, max_20g, chunk_64m, gran, total_24g, free_21g, 1, 0, 0, None);
        assert_eq!(chunk, chunk_64m, "must use manifest chunk_mib = 64 MiB");
        assert_eq!(init, max_20g, "min_bytes = 0 must still auto-size up to max_bytes");
        assert_eq!(res, max_20g);
        assert!(init / chunk <= 320, "20 GiB pool must use <= 320 VMM handles, got {}", init / chunk);

        // Small explicit cap (< manifest_chunk) clamps step to gran so fine-grained shrink tests work.
        let (_, init_small, chunk_small) = crate::manager::plan_byte_pool_vmm(
            2 * 1024 * 1024,
            max_20g,
            chunk_64m,
            gran,
            total_24g,
            free_21g,
            1,
            0,
            0,
            Some(6 * 1024 * 1024),
        );
        assert_eq!(init_small, 6 * 1024 * 1024);
        assert_eq!(chunk_small, gran);

        // 2. Live GPU test: chunk_mib = 4, min_bytes = 0, explicit 8 MiB -> exactly 2 VMM handles (4 MiB each)!
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-byte-pool-chunk",
          "arenas": { "elastic": { "tier": "vram_vmm", "chunk_mib": 4, "min_mib": 4 } },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 0, "max_bytes": 16777216, "shrink_tail_first": true }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": { "params": ["inout state@elastic"], "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "programs": { "p": { "init": true, "calls": [{ "op": "k", "args": [{ "state": "expert_cache" }] }] } }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mgr = MemoryManager::allocate_on_gpu(
            test_gpu_index(),
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            Some(8 * 1024 * 1024),
        )
        .unwrap();
        assert_eq!(mgr.state("expert_cache").unwrap().active_bytes, 8 * 1024 * 1024);
        assert_eq!(mgr.state_vmm_chunk_bytes("expert_cache"), Some(4 * 1024 * 1024));
        assert_eq!(mgr.vmm_chunk_count("expert_cache"), Some(2), "8 MiB @ 4 MiB chunks = 2 handles");
    }

    #[test]
    fn kew_and_safetensors_vram_pipeline_2d_strided_and_temp_cleanup() {
        let dir = spill_test_dir("kew_safetensors_vram_pipe");
        let st_dir = dir.join("st");
        let kew_dir = dir.join("kew");
        let spill_dir = dir.join("spill");
        fs::create_dir_all(&st_dir).unwrap();
        fs::create_dir_all(&spill_dir).unwrap();

        // Two tensors: 1D contiguous (96 KiB) + 2D matrix [32, 64] sliced into strided [16, 32] columns!
        let w1d: Vec<u8> = (0..98_304usize).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
        let mut w2d = vec![0u8; 32 * 64];
        for r in 0..32usize {
            for c in 0..64usize {
                w2d[r * 64 + c] = ((r * 7 + c * 3 + 11) & 0xFF) as u8;
            }
        }
        let mut expected_slice = vec![0u8; 16 * 32];
        for r in 0..16usize {
            expected_slice[r * 32..(r + 1) * 32].copy_from_slice(&w2d[(r + 4) * 64 + 16..(r + 4) * 64 + 48]);
        }
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[("t1d", "U8", &[98_304], &w1d), ("t2d", "U8", &[32, 64], &w2d)],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-vram-pipeline",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": {
            "w.1d": { "arena": "vram", "dtype": "u8", "shape": [98304], "kind": "weight", "bind": ["t1d"] },
            "w.2d": {
              "arena": "vram", "dtype": "u8", "shape": [16, 32], "kind": "weight",
              "bind": [{ "tensor": "t2d", "rows": [4, 20], "cols": [16, 48] }]
            }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": { "params": ["in buffer<u8>@vram", "in buffer<u8>@vram"], "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "programs": { "p": { "init": true, "calls": [{ "op": "k", "args": [{ "buf": "w.1d" }, { "buf": "w.2d" }] }] } }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        // 1. Batched pinned async `.safetensors` VRAM load (including 2D strided tensor).
        let mut mgr_st =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &BTreeMap::new(), None).unwrap();
        let st_stats = mgr_st.load_weights(&verified, &st_dir).unwrap();
        assert_eq!(st_stats.format, "safetensors");
        assert_eq!(st_stats.buffers_loaded, 2);
        let mut got1d = vec![0u8; w1d.len()];
        let mut got2d = vec![0u8; expected_slice.len()];
        mgr_st.copy_from_buffer("w.1d", &mut got1d).unwrap();
        mgr_st.copy_from_buffer("w.2d", &mut got2d).unwrap();
        assert_eq!(got1d, w1d);
        assert_eq!(got2d, expected_slice);

        // 2. Pack multi-shard `.kew` (64 KiB max shard => 2 shards!) and load via batched `KewReader::load_many_into_vram`.
        let kidx = pack_kew(&verified, None, &st_dir, &kew_dir, 64 * 1024).unwrap();
        assert!(kidx.shards.len() >= 2, "expected multi-shard .kew, got {} shards", kidx.shards.len());
        let mut mgr_kew =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &BTreeMap::new(), None).unwrap();
        let kew_stats = mgr_kew.load_weights(&verified, &kew_dir).unwrap();
        assert_eq!(kew_stats.format, "kew");
        assert_eq!(kew_stats.buffers_loaded, 2);
        let mut kgot1d = vec![0u8; w1d.len()];
        let mut kgot2d = vec![0u8; expected_slice.len()];
        mgr_kew.copy_from_buffer("w.1d", &mut kgot1d).unwrap();
        mgr_kew.copy_from_buffer("w.2d", &mut kgot2d).unwrap();
        assert_eq!(kgot1d, w1d);
        assert_eq!(kgot2d, expected_slice);

        // 3. `materialize_nvme_backing` error cleanup: bad shard index leaves 0 leaked temp files.
        let st_idx = SafetensorsIndex::open(&st_dir).unwrap();
        let bad_dst = spill_dir.join("should_not_leak.nvme");
        let bad_op = CopyOp {
            shard_idx: 99,
            src_file_offset: 0,
            dst_offset: 0,
            rows: 1,
            row_bytes: 4096,
            src_pitch: 4096,
            dst_pitch: 4096,
        };
        let nvme_eng = NvmeDirectEngine::new(IoEngine::Auto, 16, 4096).unwrap();
        assert!(st_idx.materialize_nvme_backing(&[bad_op], 4096, &bad_dst, &nvme_eng, 4096).is_err());
        assert_eq!(fs::read_dir(&spill_dir).unwrap().count(), 0, "failed materialize must leave 0 temp files");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skip_source_buffers_and_reclaim_vram_for_byte_pools() {
        let dir = spill_test_dir("skip_source_reclaim");
        let st_dir = dir.join("st");
        let kew_post_dir = dir.join("kew_post");
        let kew_pre_dir = dir.join("kew_pre");
        fs::create_dir_all(&st_dir).unwrap();

        let src_bytes = vec![0x42u8; 4 * 1024 * 1024]; // 4 MiB source VRAM
        let derived_bytes: Vec<u8> = (0..4096usize).map(|i| ((i * 11 + 1) & 0xFF) as u8).collect();
        write_safetensors_file(&st_dir.join("model.safetensors"), &[("src_t", "U8", &[4 * 1024 * 1024], &src_bytes)]);

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-skip-source-reclaim",
          "arenas": {
            "vram":    { "tier": "vram_static" },
            "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 }
          },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 2097152, "max_bytes": 16777216, "shrink_tail_first": true }
          },
          "buffers": {
            "src.vram":  { "arena": "vram", "dtype": "u8", "shape": [4194304], "kind": "source", "bind": ["src_t"] },
            "w.derived": { "arena": "vram", "dtype": "u8", "shape": [4096],    "kind": "weight" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "der": { "params": ["in buffer<u8>@vram", "out buffer<u8>@vram"], "impl": { "launches": [{ "module": "m", "entry": "d", "grid": [1,1,1], "block": [32,1,1] }] } },
            "run": { "params": ["in buffer<u8>@vram", "inout state@elastic"], "impl": { "launches": [{ "module": "m", "entry": "r", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "programs": {
            "d": { "derive": true, "calls": [{ "op": "der", "args": [{ "buf": "src.vram" }, { "buf": "w.derived" }] }] },
            "p": { "init": true,   "calls": [{ "op": "run", "args": [{ "buf": "w.derived" }, { "state": "expert_cache" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        // 1. Pre-derive `.kew` pack -> peek returns false.
        let empty_ctx = kaze_edge_manifest::KewFingerprintContext::default();
        pack_kew(&verified, None, &st_dir, &kew_pre_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();
        assert!(!peek_kew_derive_completed(&verified, Some(&st_dir), None, None, &empty_ctx).unwrap());
        assert!(!peek_kew_derive_completed(&verified, Some(&kew_pre_dir), None, None, &empty_ctx).unwrap());

        // 2. Cold load -> simulate derive -> pack post-derive `.kew` -> release_source -> reclaim BytePool!
        let mut mgr = MemoryManager::allocate_on_gpu(
            gpu,
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            Some(2 * 1024 * 1024),
        )
        .unwrap();
        mgr.load_weights(&verified, &st_dir).unwrap();
        mgr.copy_to_buffer("w.derived", &derived_bytes).unwrap();
        pack_kew_from_memory(&verified, &mgr, &kew_post_dir, DEFAULT_MAX_SHARD_BYTES, PackMode::All, true, None)
            .unwrap();
        assert!(peek_kew_derive_completed(&verified, Some(&kew_post_dir), None, None, &empty_ctx).unwrap());

        let ec_base_before = mgr.state("expert_cache").unwrap().base_dev_ptr;
        let ec_reserved = mgr.state("expert_cache").unwrap().reserved_bytes;
        assert!(ec_reserved >= 6 * 1024 * 1024, "Pass B must reserve headroom for source VRAM reclaim");
        let freed = mgr.release_source_buffers().unwrap();
        assert_eq!(freed, 4 * 1024 * 1024);
        let _reclaimed = mgr.reclaim_free_vram_for_byte_pools().unwrap();
        assert_eq!(
            mgr.state("expert_cache").unwrap().base_dev_ptr,
            ec_base_before,
            "reclaim_free_vram_for_byte_pools must preserve base_dev_ptr"
        );

        // 3. Warm start with `skip_source_buffers: true` allocates 0 bytes for `src.vram`!
        let mut mgr_skip = MemoryManager::allocate_with_options(
            gpu,
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            Some(2 * 1024 * 1024),
            AllocateOptions {
                pin_mode: PinMode::PinAfterFill,
                skip_source_buffers: true,
                uma_unified_budget_bytes: None,
            },
        )
        .unwrap();
        assert!(mgr_skip.source_buffers_skipped());
        assert!(mgr_skip.buffer("src.vram").is_none());
        assert_eq!(mgr_skip.tier_bytes_breakdown().vram_static, 4096);

        // Must fail closed if fed `.safetensors` or pre-derive `.kew`!
        assert!(mgr_skip.load_weights(&verified, &st_dir).is_err());
        assert!(mgr_skip.load_weights(&verified, &kew_pre_dir).is_err());

        // Succeeds with post-derive `.kew` and restores bit-exact derived weights!
        let stats = mgr_skip.load_weights(&verified, &kew_post_dir).unwrap();
        assert!(stats.derive_already_completed);
        let mut got = vec![0u8; derived_bytes.len()];
        mgr_skip.copy_from_buffer("w.derived", &mut got).unwrap();
        assert_eq!(got, derived_bytes);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kew_integrity_atomic_repack_and_reload() {
        let dir = spill_test_dir("kew_integrity_repack");
        let st_v1 = dir.join("st_v1");
        let st_v2 = dir.join("st_v2");
        let st_misaligned = dir.join("st_misaligned");
        let kew_dir = dir.join("kew");
        let empty_kew = dir.join("empty_kew");
        fs::create_dir_all(&st_v1).unwrap();
        fs::create_dir_all(&st_v2).unwrap();
        fs::create_dir_all(&st_misaligned).unwrap();
        fs::create_dir_all(&empty_kew).unwrap();

        let w_vram_v1 = vec![0x11u8; 4096];
        let w_ro_v1: Vec<u8> = (0..8192usize).map(|i| ((i * 5 + 1) & 0xFF) as u8).collect();
        let w_ro_v2: Vec<u8> = (0..8192usize).map(|i| ((i * 7 + 99) & 0xFF) as u8).collect();
        let w_ro_v3: Vec<u8> = (0..8192usize).map(|i| ((i * 13 + 41) & 0xFF) as u8).collect();
        write_safetensors_file(
            &st_v1.join("model.safetensors"),
            &[("tv", "U8", &[4096], &w_vram_v1), ("tr", "U8", &[8192], &w_ro_v1)],
        );
        write_safetensors_file(
            &st_v2.join("model-v2.safetensors"),
            &[("tv", "U8", &[4096], &w_vram_v1), ("tr", "U8", &[8192], &w_ro_v2)],
        );
        // Misaligned tensor (`tr` offset +3) forces fallback from FileMmapReadOnly -> writable anon!
        write_safetensors_file(
            &st_misaligned.join("model.safetensors"),
            &[("tv", "U8", &[4096], &w_vram_v1), ("pad", "U8", &[3], &[1, 2, 3]), ("tr", "U8", &[8192], &w_ro_v3)],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-kew-integrity",
          "calib": { "SCALE_C": { "dtype": "u64", "default": 4, "min": 1, "max": 64 } },
          "arenas": {
            "vram":   { "tier": "vram_static" },
            "ram_ro": { "tier": "host_pinned", "numa": "any", "pin_strategy": "none", "respect_ram_budget": false }
          },
          "buffers": {
            "w.vram": { "arena": "vram",   "dtype": "u8", "shape": [4096], "kind": "weight", "bind": ["tv"] },
            "w.ro":   { "arena": "ram_ro", "dtype": "u8", "shape": [8192], "align": 64, "kind": "weight", "bind": ["tr"] }
          },
          "modules": {
            "m": { "target": "cubin",    "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
            "c": { "target": "cpu_cabi", "source": "c.so",    "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "der_v":  { "params": ["inout buffer<u8>@vram"], "impl": { "launches": [{ "module": "m", "entry": "d", "grid": [1,1,1], "block": [32,1,1] }] } },
            "use_v":  { "params": ["in buffer<u8>@vram"],    "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [{ "calib": "SCALE_C" },1,1], "block": [32,1,1] }] } },
            "use_ro": { "params": ["in buffer<u8>@ram_ro"],  "impl": { "launches": [{ "module": "c", "entry": "c", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] } }
          },
          "programs": {
            "d": { "derive": true, "calls": [{ "op": "der_v", "args": [{ "buf": "w.vram" }] }] },
            "p": { "init": true,   "calls": [{ "op": "use_v", "args": [{ "buf": "w.vram" }] }, { "op": "use_ro", "args": [{ "buf": "w.ro" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        // 1. Pack with explicit `resolved_calib` + `safetensors_sources_digest`; verify invalidation on mismatch!
        let mut calib_a = BTreeMap::new();
        calib_a.insert("SCALE_C".to_string(), ConstValue::Uint(8));
        let mut calib_b = BTreeMap::new();
        calib_b.insert("SCALE_C".to_string(), ConstValue::Uint(16));
        let digest_v1 = kaze_edge_manifest::safetensors_sources_digest(Some(&st_v1), None).unwrap();
        let digest_v2 = kaze_edge_manifest::safetensors_sources_digest(Some(&st_v2), None).unwrap();
        assert_ne!(digest_v1, digest_v2);

        let ctx_a_v1 = kaze_edge_manifest::KewFingerprintContext {
            resolved_calib: Some(&calib_a),
            source_digest: digest_v1.as_deref(),
        };
        let ctx_b_v1 = kaze_edge_manifest::KewFingerprintContext {
            resolved_calib: Some(&calib_b),
            source_digest: digest_v1.as_deref(),
        };
        let ctx_a_v2 = kaze_edge_manifest::KewFingerprintContext {
            resolved_calib: Some(&calib_a),
            source_digest: digest_v2.as_deref(),
        };

        pack_kew_selective_with_context(
            &verified,
            None,
            &st_v1,
            &[],
            &kew_dir,
            DEFAULT_MAX_SHARD_BYTES,
            PackMode::All,
            None,
            &ctx_a_v1,
        )
        .unwrap();

        let reader = KewReader::open(&kew_dir, IoEngine::Auto).unwrap();
        reader.validate_against_manifest_with_context(&m, None, &ctx_a_v1).unwrap();
        assert!(
            reader.validate_against_manifest_with_context(&m, None, &ctx_a_v2).is_err(),
            "changed safetensors source digest must invalidate .kew"
        );

        // Post-derive `.kew` must additionally bind `resolved_calib` so calib changes invalidate it!
        let post_kew_dir = dir.join("post_kew_calib");
        let mut mgr_post =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib_a, None).unwrap();
        mgr_post.load_weights(&verified, &st_v1).unwrap();
        pack_kew_from_memory_with_context(
            &verified,
            &mgr_post,
            &post_kew_dir,
            DEFAULT_MAX_SHARD_BYTES,
            PackMode::All,
            true,
            None,
            &ctx_a_v1,
        )
        .unwrap();
        let post_reader = KewReader::open(&post_kew_dir, IoEngine::Auto).unwrap();
        post_reader.validate_against_manifest_with_context(&m, None, &ctx_a_v1).unwrap();
        assert!(
            post_reader.validate_against_manifest_with_context(&m, None, &ctx_b_v1).is_err(),
            "changed resolved_calib must invalidate post-derive .kew"
        );

        // (load side): tampering `derive_completed: true` index to drop derive-written `w.vram` must fail closed!
        let partial_post_dir = dir.join("partial_post_load");
        fs::create_dir_all(&partial_post_dir).unwrap();
        let mut partial_idx = KewIndex::from_file(&post_kew_dir.join(KEW_INDEX_FILENAME)).unwrap();
        fs::copy(post_kew_dir.join(&partial_idx.shards[0].file), partial_post_dir.join(&partial_idx.shards[0].file))
            .unwrap();
        partial_idx.buffers.remove("w.vram");
        // Re-sign fingerprint to ensure the fail-closed check is on missing derive-written buffer, not just SHA mismatch.
        partial_idx.manifest_sha256 = Some(kaze_edge_manifest::kew_weights_fingerprint_with_context(
            &m,
            partial_idx.buffers.keys().map(String::as_str),
            true,
            &ctx_a_v1,
        ));
        fs::write(partial_post_dir.join(KEW_INDEX_FILENAME), serde_json::to_string_pretty(&partial_idx).unwrap())
            .unwrap();
        assert!(
            mgr_post
                .load_weights_hybrid_with_context(
                    &verified,
                    &st_v1,
                    &[],
                    Some(&partial_post_dir),
                    LoadOptions::default(),
                    Some(&ctx_a_v1),
                )
                .is_err(),
            "load_weights_hybrid must fail closed when derive_completed omits a derive-written buffer"
        );

        // Explicit `--kew-cache` missing `index.json` must fail closed (never silently fall back)!
        let mut mgr_empty =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib_a, None).unwrap();
        assert!(
            mgr_empty
                .load_weights_hybrid_with_context(
                    &verified,
                    &st_v1,
                    &[],
                    Some(&empty_kew),
                    LoadOptions::default(),
                    None
                )
                .is_err(),
            "explicit --kew-cache lacking index.json must fail closed"
        );

        // 2. Atomic repack over live `FileMmapReadOnly` reader -> ZERO SIGBUS, old bytes intact;
        //    and reloading misaligned `.safetensors` onto live `FileMmapReadOnly` succeeds without panic!
        let mut mgr_live =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &calib_a, None).unwrap();
        mgr_live
            .load_weights_hybrid_with_context(
                &verified,
                &st_v1,
                &[],
                Some(&kew_dir),
                LoadOptions::default(),
                Some(&ctx_a_v1),
            )
            .unwrap();
        assert_eq!(mgr_live.file_mmap_bytes(), 8192);

        // Repack in-place into SAME `kew_dir` with `st_v2` while `mgr_live` holds `FileMmapReadOnly`!
        pack_kew_selective_with_context(
            &verified,
            None,
            &st_v2,
            &[],
            &kew_dir,
            DEFAULT_MAX_SHARD_BYTES,
            PackMode::All,
            None,
            &ctx_a_v2,
        )
        .unwrap();
        let mut still_v1 = vec![0u8; 8192];
        mgr_live.copy_from_buffer("w.ro", &mut still_v1).unwrap();
        assert_eq!(still_v1, w_ro_v1, "atomic rename must preserve old unlinked inode with 0 SIGBUS");

        // Reload misaligned `.safetensors` directly onto `mgr_live` (currently holding `FileMmapReadOnly`).
        mgr_live.load_weights(&verified, &st_misaligned).unwrap();
        assert_eq!(mgr_live.file_mmap_bytes(), 0);
        let mut got_v3 = vec![0u8; 8192];
        mgr_live.copy_from_buffer("w.ro", &mut got_v3).unwrap();
        assert_eq!(got_v3, w_ro_v3, "reload onto FileMmapReadOnly must transition to writable anon cleanly");

        // 3. Partial post-derive pack omitting `w.vram` (derive-written) must fail closed!
        assert!(
            pack_kew_from_memory(
                &verified,
                &mgr_live,
                &dir.join("bad_partial_kew"),
                DEFAULT_MAX_SHARD_BYTES,
                PackMode::OnlyTier(ArenaTier::HostPinned),
                true,
                None,
            )
            .is_err(),
            "post-derive pack omitting derive-written VRAM weight must fail closed"
        );

        // 4. `KewReader` rejects path traversal, tampered dtype, misaligned offset, and truncated shard!
        let idx_path = kew_dir.join(KEW_INDEX_FILENAME);
        let orig_idx = KewIndex::from_file(&idx_path).unwrap();

        // 4a. Path traversal
        let mut bad_trav = orig_idx.clone();
        bad_trav.shards[0].file = "../escape.kew".into();
        let trav_dir = dir.join("bad_trav");
        fs::create_dir_all(&trav_dir).unwrap();
        fs::write(trav_dir.join(KEW_INDEX_FILENAME), serde_json::to_string_pretty(&bad_trav).unwrap()).unwrap();
        assert!(KewReader::open(&trav_dir, IoEngine::Auto).is_err(), "path traversal must fail closed");

        // 4b. Tampered dtype
        let dtype_dir = dir.join("bad_dtype");
        fs::create_dir_all(&dtype_dir).unwrap();
        fs::copy(kew_dir.join(&orig_idx.shards[0].file), dtype_dir.join(&orig_idx.shards[0].file)).unwrap();
        let mut bad_dtype = orig_idx.clone();
        bad_dtype.buffers.get_mut("w.vram").unwrap().dtype = kaze_edge_manifest::DType::Bf16;
        fs::write(dtype_dir.join(KEW_INDEX_FILENAME), serde_json::to_string_pretty(&bad_dtype).unwrap()).unwrap();
        let r_dtype = KewReader::open(&dtype_dir, IoEngine::Auto).unwrap();
        assert!(
            r_dtype.validate_against_manifest_with_context(&m, None, &ctx_a_v2).is_err(),
            "tampered entry.dtype must fail closed"
        );

        // 4c. Truncated shard (`fstat` check rejects at `KewReader::open`, AND tampered `total_bytes`
        //     matching the 128-byte file is caught by `entry.offset + entry.disk_bytes > shard_len`).
        let trunc_dir = dir.join("bad_trunc");
        fs::create_dir_all(&trunc_dir).unwrap();
        fs::write(trunc_dir.join(&orig_idx.shards[0].file), [0u8; 128]).unwrap();
        fs::write(trunc_dir.join(KEW_INDEX_FILENAME), serde_json::to_string_pretty(&orig_idx).unwrap()).unwrap();
        assert!(
            KewReader::open(&trunc_dir, IoEngine::Auto).is_err(),
            "truncated shard must fail closed at KewReader::open via fstat"
        );
        let mut trunc_idx = orig_idx.clone();
        trunc_idx.shards[0].total_bytes = 128;
        fs::write(trunc_dir.join(KEW_INDEX_FILENAME), serde_json::to_string_pretty(&trunc_idx).unwrap()).unwrap();
        let r_trunc = KewReader::open(&trunc_dir, IoEngine::Auto).unwrap();
        assert!(
            r_trunc.validate_against_manifest_with_context(&m, None, &ctx_a_v2).is_err(),
            "entry exceeding shard length must fail closed at validate"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn budget_priority_zero_buffer_and_alignment() {
        let dir = spill_test_dir("budget_priority_align");
        let st_dir = dir.join("st");
        let spill_dir = dir.join("spill");
        fs::create_dir_all(&st_dir).unwrap();
        fs::create_dir_all(&spill_dir).unwrap();

        let opt_w = vec![0x2Au8; 65_536];
        let mmap_w = vec![0x55u8; 65_536];
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[("opt", "U8", &[65_536], &opt_w), ("ro", "U8", &[65_536], &mmap_w)],
        );

        // Mandatory state backing (64 KiB) + optional overflowable weight (64 KiB) +
        // file-mmapable `pin_strategy: "none"` weight (64 KiB) on budgeted arena + mailbox (4 KiB).
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-budget-priority",
          "arenas": {
            "vmm":       { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "ram_pool":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "ram_none":  { "tier": "host_pinned", "numa": "any",       "pin_strategy": "none",           "respect_ram_budget": true },
            "ram_stage": { "tier": "host_pinned", "numa": "any",       "pin_strategy": "none",           "respect_ram_budget": false },
            "mailbox":   { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":    { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "states": {
            "kv": {
              "arena": "vmm", "kind": "paged_tokens",
              "bytes_per_token": 4096, "page_tokens": 16, "initial_pages": 1, "backing_pages": 1,
              "backing_arena": "ram_pool"
            }
          },
          "buffers": {
            "ram.aa_opt": { "arena": "ram_pool",  "dtype": "u8",  "shape": [65536], "kind": "weight", "bind": ["opt"], "overflow_arena": "ssd_ro" },
            "ram.ro":     { "arena": "ram_none",  "dtype": "u8",  "shape": [65536], "kind": "weight", "bind": ["ro"] },
            "ram.stg":    { "arena": "ram_stage", "dtype": "u8",  "shape": [65536], "align": 4096, "kind": "workspace" },
            "mb.req":     { "arena": "mailbox",   "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":    { "arena": "mailbox",   "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":     { "arena": "mailbox",   "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {
            "m": { "target": "cubin",    "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
            "c": { "target": "cpu_cabi", "source": "c.so",    "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "ring":    { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait":    { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "use_kv":  { "params": ["inout state@vmm"],         "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } },
            "use_cpu": { "params": ["in buffer<u8>@ram_none", "in buffer<u8>@ram_stage"], "impl": { "launches": [{ "module": "c", "entry": "c", "params": ["bytes<16>"], "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }] }] } }
          },
          "workers": {
            "nv": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["ram.aa_opt", "mb.ids"],
              "writes": ["ram.stg"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ram.aa_opt" }, { "buf": "mb.ids" }, { "buf": "ram.stg" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "p": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nv"],
              "calls": [
                { "op": "ring", "triggers_worker": "nv", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "use_kv", "args": [{ "state": "kv" }] },
                { "op": "use_cpu", "args": [{ "buf": "ram.ro" }, { "buf": "ram.stg" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        // Budget = mailbox (4096) + kv.backing (65536) = 69632 B.
        // MUST preserve 100% of kv.backing AND overflow `ram.aa_opt` to NVMe!
        // Deferred budget lets `ram.ro` load via FileMmapReadOnly without blowing the 69632 B budget!
        let tight = MemConfig { ram_budget_bytes: 4096 + 65_536, ..MemConfig::default() };
        let mut mgr = MemoryManager::allocate_on_gpu(gpu, &verified, tight, &BTreeMap::new(), None).unwrap();
        mgr.set_nvme_spill_dir(&spill_dir);
        assert_eq!(mgr.state("kv").unwrap().backing_bytes, 65_536, "mandatory KV backing must be preserved");
        assert!(mgr.is_overflowed("ram.aa_opt"), "optional weight must overflow first");
        mgr.load_weights(&verified, &st_dir).unwrap();

        let bd = mgr.tier_bytes_breakdown();
        // `kv` backing on `PinStrategy::PinAfterFill` starts lazily unpinned (0 physical RSS)
        // while still reserving its mandatory `--ram-budget` slot; pinning on first overflow
        // transitions `backing_dev_ptr` from `0` to live UVA and moves bytes into `host_pinned`.
        assert_eq!(mgr.state("kv").unwrap().backing_dev_ptr, 0, "PinAfterFill PagedTokens backing starts lazy");
        assert_eq!(bd.host_pinned, 0, "lazy unpinned host_backing must not count as pinned before overflow");
        assert_eq!(bd.host_file_mmap, 65_536, "FileMmapReadOnly tracked separately");
        assert_eq!(bd.host_unpinned_anon, 65_536 + 65_536, "unpinned workspace + lazy backing tracked separately");
        assert_eq!(bd.host_mapped, 4096);
        assert_eq!(mgr.ram_budget().used_bytes(), 65_536 + 4096, "HostMappedArena + mandatory backing charged");

        assert!(mgr.ensure_state_backing_pinned("kv").unwrap(), "first overflow pin must transition 0 -> live");
        assert!(!mgr.ensure_state_backing_pinned("kv").unwrap(), "second pin call must be idempotent no-op");
        assert_ne!(mgr.state("kv").unwrap().backing_dev_ptr, 0, "pinned host_backing must expose live dev_ptr");
        let bd_after = mgr.tier_bytes_breakdown();
        assert_eq!(bd_after.host_pinned, 65_536, "pinned host_backing included in host_pinned");
        assert_eq!(bd_after.host_file_mmap, 65_536, "FileMmapReadOnly tracked separately");
        assert_eq!(bd_after.host_unpinned_anon, 65_536, "only unpinned workspace remains unpinned");

        // Budget too small for mandatory KV backing must fail closed with RamBudgetExceeded!
        let too_small = MemConfig { ram_budget_bytes: 4096 + 32_768, ..MemConfig::default() };
        let err = MemoryManager::allocate_on_gpu(gpu, &verified, too_small, &BTreeMap::new(), None).err().unwrap();
        assert!(matches!(err, MemError::RamBudgetExceeded { .. }), "fail-closed expected, got {err}");

        // 64 MiB `PinStrategy::None` buffer `zero_buffer` keeps VmRSS delta < 1 MiB,
        // AND `align > page_size()` (8192 & 65536) is respected in `host_pinned` (both modes) and `host_mapped`!
        let align_json = r#"{
          "schema_version": "edge-1",
          "model": "test-zero-buffer-align",
          "arenas": {
            "ram_none": { "tier": "host_pinned", "numa": "any",       "pin_strategy": "none",           "respect_ram_budget": false },
            "ram_pin":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": false },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "buffers": {
            "ram.big_ws":  { "arena": "ram_none", "dtype": "u8",  "shape": [67108864], "kind": "workspace" },
            "ram.a64k":    { "arena": "ram_pin",  "dtype": "u8",  "shape": [4096], "align": 65536, "kind": "workspace" },
            "mb.a8k":      { "arena": "mailbox",  "dtype": "u64", "shape": [1],    "align": 8192,  "kind": "workspace" }
          },
          "modules": {
            "m": { "target": "cubin",    "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
            "c": { "target": "cpu_cabi", "source": "c.so",    "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "c_op": { "params": ["inout buffer<u8>@ram_none"], "impl": { "launches": [{ "module": "c", "entry": "c", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] } },
            "g_op": { "params": ["inout buffer<u8>@ram_pin", "inout buffer<u64>@mailbox"], "impl": { "launches": [{ "module": "m", "entry": "g", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "programs": {
            "p": { "init": true, "calls": [
              { "op": "c_op", "args": [{ "buf": "ram.big_ws" }] },
              { "op": "g_op", "args": [{ "buf": "ram.a64k" }, { "buf": "mb.a8k" }] }
            ]}
          }
        }"#;
        let ma = Manifest::from_json_str(align_json).unwrap();
        let va = verify(&ma, None).unwrap();
        for pin_mode in [PinMode::PinAfterFill, PinMode::NaiveHostAlloc] {
            let mut amgr =
                MemoryManager::allocate_with_pin_mode(gpu, &va, MemConfig::default(), &BTreeMap::new(), None, pin_mode)
                    .unwrap();
            let a64 = amgr.buffer("ram.a64k").unwrap();
            assert_eq!(a64.host_ptr.unwrap() as usize % 65536, 0, "host_pinned host_ptr align=65536");
            assert_eq!(a64.dev_ptr % 65536, 0, "host_pinned dev_ptr align=65536");
            let mb8 = amgr.buffer("mb.a8k").unwrap();
            assert_eq!(mb8.host_ptr.unwrap() as usize % 8192, 0, "host_mapped host_ptr align=8192");
            assert_eq!(mb8.dev_ptr % 8192, 0, "host_mapped dev_ptr align=8192");

            // `zero_buffer` on untouched 64 MiB `PinStrategy::None` buffer must not fault pages into RSS!
            let rss_before = read_proc_mem_status().rss_bytes;
            amgr.zero_buffer("ram.big_ws").unwrap();
            let rss_after = read_proc_mem_status().rss_bytes;
            assert!(
                rss_after.saturating_sub(rss_before) < 1024 * 1024,
                "zero_buffer on 64 MiB untouched PinStrategy::None spiked RSS by {} B",
                rss_after.saturating_sub(rss_before)
            );
            // Dirty first 4 KiB page, then zero_buffer -> must read back zeros!
            let big_ptr = amgr.buffer("ram.big_ws").unwrap().host_ptr.unwrap();
            // SAFETY: `big_ptr` owns 64 MiB writable anonymous host memory.
            unsafe { std::ptr::write_bytes(big_ptr, 0xCC, 4096) };
            amgr.zero_buffer("ram.big_ws").unwrap();
            // SAFETY: `big_ptr` remains mapped after MADV_DONTNEED and faults zero pages on read.
            let page0 = unsafe { std::slice::from_raw_parts(big_ptr, 4096) };
            assert!(page0.iter().all(|&b| b == 0), "zero_buffer must clear dirtied pages");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_scratch_reuse_validation_and_slice_spill() {
        let dir = spill_test_dir("nvme_scratch_slice_spill");
        let path = dir.join("tbl.bin");
        let data: Vec<u8> = (0..16_384usize).map(|i| ((i * 23 + 9) & 0xFF) as u8).collect();
        fs::write(&path, &data).unwrap();

        // 1. `NvmeBacking::open_existing` rejects truncated/misaligned descriptors fail-closed.
        assert!(NvmeBacking::open_existing(path.clone(), 128, 4096, 4096, 4096, false).is_err());
        assert!(NvmeBacking::open_existing(path.clone(), 0, 4096, 4000, 4096, false).is_err());
        assert!(NvmeBacking::open_existing(path.clone(), 0, 32_768, 32_768, 4096, false).is_err());

        // Mismatched engine.align (8192) > backing's 4096B base_offset/disk_bytes alignment fails closed.
        let backing_4k_odd = NvmeBacking::open_existing(path.clone(), 4096, 4096, 4096, 4096, false).unwrap();
        let eng_8k = NvmeDirectEngine::new(IoEngine::Pread, 16, 8192).unwrap();
        let mut tmp = vec![0u8; 64];
        // SAFETY: `tmp` holds 64 writable bytes.
        assert!(unsafe { eng_8k.gather_fixed(&backing_4k_odd, &[0], 64, tmp.as_mut_ptr(), None) }.is_err());

        // 2. Reusable `GatherScratch` reuses the exact same `AlignedBuf` allocation across calls!
        let backing_4k = NvmeBacking::open_existing(path.clone(), 0, 16_384, 16_384, 4096, false).unwrap();
        let engine = NvmeDirectEngine::new(IoEngine::Auto, 16, 4096).unwrap();
        let mut dst = vec![0u8; 2 * 128];
        // SAFETY: `dst` holds 256 writable bytes.
        unsafe { engine.gather_fixed(&backing_4k, &[64, 4096 + 64], 128, dst.as_mut_ptr(), None) }.unwrap();
        let ptr1 = engine.gather_scratch_stage_ptr().expect("scratch allocated on first gather");
        // SAFETY: `dst` holds 256 writable bytes.
        unsafe { engine.gather_fixed(&backing_4k, &[128, 8192 + 128], 128, dst.as_mut_ptr(), None) }.unwrap();
        let ptr2 = engine.gather_scratch_stage_ptr().expect("scratch retained on second gather");
        assert_eq!(ptr1, ptr2, "steady-state gather_fixed must reuse scratch AlignedBuf (0 allocs)");
        assert_eq!(&dst[0..128], &data[128..256]);
        assert_eq!(&dst[128..256], &data[8192 + 128..8192 + 256]);

        // 3. Per-session `spill_state_backing_slice_odirect` / `restore_state_backing_slice_odirect`
        //    never mutates sibling slices and leaves 0 `.spill.tmp` files!
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-slice-spill",
          "arenas": {
            "vmm":      { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }
          },
          "states": {
            "kv": {
              "arena": "vmm", "kind": "paged_tokens",
              "bytes_per_token": 1024, "page_tokens": 16, "initial_pages": 1, "backing_pages": 2,
              "backing_arena": "ram_pool"
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": { "k": { "params": ["inout state@vmm"], "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } } },
          "programs": { "p": { "init": true, "calls": [{ "op": "k", "args": [{ "state": "kv" }] }] } }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();
        let backing_ptr = mgr.state("kv").unwrap().backing_host_ptr.unwrap();
        let slice_a: Vec<u8> = (0..16_384usize).map(|i| ((i * 3 + 1) & 0xFF) as u8).collect();
        let slice_b: Vec<u8> = (0..16_384usize).map(|i| ((i * 11 + 77) & 0xFF) as u8).collect();
        // SAFETY: `backing_ptr` owns 32 KiB writable host backing memory.
        unsafe {
            std::ptr::copy_nonoverlapping(slice_a.as_ptr(), backing_ptr, 16_384);
            std::ptr::copy_nonoverlapping(slice_b.as_ptr(), backing_ptr.add(16_384), 16_384);
        }
        let spill_a = dir.join("sess_a.spill");
        mgr.spill_state_backing_slice_odirect("kv", 0, 16_384, &spill_a).unwrap();
        // Wipe slice A only, restore slice A, verify slice A restored AND slice B untouched!
        // SAFETY: `backing_ptr` owns `[0..16384)`.
        unsafe { std::ptr::write_bytes(backing_ptr, 0, 16_384) };
        mgr.restore_state_backing_slice_odirect("kv", 0, 16_384, &spill_a).unwrap();
        // SAFETY: `backing_ptr` owns `[0..32768)`.
        let got_all = unsafe { std::slice::from_raw_parts(backing_ptr, 32_768) };
        assert_eq!(&got_all[0..16_384], &slice_a[..]);
        assert_eq!(&got_all[16_384..32_768], &slice_b[..], "restoring slice A must never mutate slice B");

        // Verify truncated spill file fails closed on restore.
        let trunc_spill = dir.join("trunc.spill");
        fs::write(&trunc_spill, [0u8; 4096]).unwrap();
        assert!(mgr.restore_state_backing_slice_odirect("kv", 0, 16_384, &trunc_spill).is_err());

        // No `.spill.tmp` artifacts left behind.
        for ent in fs::read_dir(&dir).unwrap() {
            let name = ent.unwrap().file_name();
            assert!(!name.to_string_lossy().contains(".tmp"), "leaked temp spill file: {name:?}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn numa_sparse_topology_and_pcie_current_link() {
        // Cached topology pointer stability & sparse InterleaveMask from online node IDs.
        let t1 = cached_numa_topology();
        let t2 = cached_numa_topology();
        assert!(std::ptr::eq(t1, t2), "detect_numa_topology must be cached in OnceLock");
        assert_eq!(
            NumaBindTarget::from_policy_with_nodes(NumaPolicy::NumaTp, 0, [0u32, 2]),
            NumaBindTarget::InterleaveMask(0b101),
            "sparse [0, 2] must produce mask 0b101, not 0b011"
        );
        assert_eq!(
            NumaBindTarget::from_policy_with_nodes(NumaPolicy::NumaTp, 0, [2u32]),
            NumaBindTarget::Any,
            "single online node requires no interleave mask"
        );

        // Sparse NUMA distance table zips against online node IDs instead of dense 0..N.
        let dists = parse_numa_distances_for_online_nodes("20 10 30\n", &[0, 4, 9], 4);
        assert_eq!(dists, vec![(10, 4), (20, 0), (30, 9)]);

        // Propagate mbind errors for BOTH SingleNode and InterleaveMask on multi-node hosts.
        assert!(crate::arena::should_propagate_mbind_error(2, NumaBindTarget::InterleaveMask(0b101)));
        assert!(crate::arena::should_propagate_mbind_error(2, NumaBindTarget::SingleNode(0)));
        assert!(!crate::arena::should_propagate_mbind_error(1, NumaBindTarget::SingleNode(0)));
        assert!(!crate::arena::should_propagate_mbind_error(2, NumaBindTarget::Any));

        // `probe_pcie_link_in_dir` prefers negotiated `current_link_*` over `max_link_*`.
        let dir = spill_test_dir("pcie_current_link");
        fs::write(dir.join("max_link_speed"), "32.0 GT/s PCIe\n").unwrap();
        fs::write(dir.join("max_link_width"), "16\n").unwrap();
        fs::write(dir.join("current_link_speed"), "16.0 GT/s PCIe\n").unwrap();
        fs::write(dir.join("current_link_width"), "8\n").unwrap();
        let negotiated = probe_pcie_link_in_dir(&dir);
        assert_eq!(negotiated.gen, 4, "must report current_link_speed (Gen4), not max (Gen5)");
        assert_eq!(negotiated.width, 8, "must report current_link_width (x8), not max (x16)");

        // Fallback when `current_link_speed` is Unknown while `current_link_width` is still readable.
        fs::write(dir.join("current_link_speed"), "Unknown\n").unwrap();
        let partial_fb = probe_pcie_link_in_dir(&dir);
        assert_eq!(partial_fb.gen, 5);
        assert_eq!(partial_fb.width, 8);

        // Full fallback when `current_*` files are absent.
        let _ = fs::remove_file(dir.join("current_link_speed"));
        let _ = fs::remove_file(dir.join("current_link_width"));
        let max_fb = probe_pcie_link_in_dir(&dir);
        assert_eq!(max_fb.gen, 5);
        assert_eq!(max_fb.width, 16);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offset_d2h_and_state_slice_copy() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-offset-d2h-slice",
          "vars": { "S": { "max": 2, "role": "num_seqs" } },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "vmm":      { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }
          },
          "states": {
            "gdn": { "arena": "vmm", "kind": "per_seq", "bytes_per_seq": 4096 }
          },
          "buffers": {
            "logits.gpu": { "arena": "vram",     "dtype": "f32", "shape": [4, 64], "kind": "output" },
            "logits.ram": { "arena": "ram_pool", "dtype": "f32", "shape": [4, 64], "kind": "output" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["out buffer<f32>@vram", "out buffer<f32>@ram_pool", "inout state@vmm"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": ["S",1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [
              { "buf": "logits.gpu" }, { "buf": "logits.ram" }, { "state": "gdn" }
            ]}] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();

        // `copy_d2h_offset` reads exact last row from VRAM and host buffers, failing closed on OOB.
        let row_bytes = 64 * 4usize; // 256 B
        let mut all_rows = vec![0u8; 4 * row_bytes];
        for r in 0..4usize {
            for b in 0..row_bytes {
                all_rows[r * row_bytes + b] = ((r * 53 + b) & 0xFF) as u8;
            }
        }
        mgr.copy_to_buffer("logits.gpu", &all_rows).unwrap();
        mgr.copy_to_buffer("logits.ram", &all_rows).unwrap();

        for bname in ["logits.gpu", "logits.ram"] {
            let mut last_row = vec![0u8; row_bytes];
            mgr.copy_d2h_offset(bname, 3 * row_bytes, &mut last_row).unwrap();
            assert_eq!(last_row, &all_rows[3 * row_bytes..4 * row_bytes]);
            assert!(mgr.copy_d2h_offset(bname, 3 * row_bytes + 4, &mut last_row).is_err());
        }

        // `copy_state_slice_h2d` / `copy_state_slice_d2h` copies slot 1 without disturbing slots 0 & 2.
        let slot0 = vec![0x10u8; 4096];
        let slot1 = vec![0x21u8; 4096];
        let slot2 = vec![0x32u8; 4096];
        mgr.copy_state_slice_h2d("gdn", 0, &slot0).unwrap();
        mgr.copy_state_slice_h2d("gdn", 4096, &slot1).unwrap();
        mgr.copy_state_slice_h2d("gdn", 8192, &slot2).unwrap();

        let mut got0 = vec![0u8; 4096];
        let mut got1 = vec![0u8; 4096];
        let mut got2 = vec![0u8; 4096];
        mgr.copy_state_slice_d2h("gdn", 0, &mut got0).unwrap();
        mgr.copy_state_slice_d2h("gdn", 4096, &mut got1).unwrap();
        mgr.copy_state_slice_d2h("gdn", 8192, &mut got2).unwrap();
        assert_eq!(got0, slot0);
        assert_eq!(got1, slot1);
        assert_eq!(got2, slot2);

        // Overwrite slot 1 only and assert slots 0 & 2 are untouched!
        let slot1_new = vec![0x99u8; 4096];
        mgr.copy_state_slice_h2d("gdn", 4096, &slot1_new).unwrap();
        mgr.copy_state_slice_d2h("gdn", 0, &mut got0).unwrap();
        mgr.copy_state_slice_d2h("gdn", 4096, &mut got1).unwrap();
        mgr.copy_state_slice_d2h("gdn", 8192, &mut got2).unwrap();
        assert_eq!(got0, slot0);
        assert_eq!(got1, slot1_new);
        assert_eq!(got2, slot2);

        // OOB slice copy must fail closed!
        let active = mgr.state("gdn").unwrap().active_bytes;
        assert!(mgr.copy_state_slice_d2h("gdn", active - 2048, &mut got1).is_err());
        assert!(mgr.copy_state_slice_h2d("gdn", active - 2048, &slot1).is_err());
    }

    #[test]
    fn cpu_sub_byte_safetensors_fp4_i4_u4_validation_and_slicing() {
        let dir = spill_test_dir("sub_byte_st");

        // Packed 4-bit tensors (2 elements per byte):
        // - `w_fp4`: [4, 8] FP4_E2M1 -> 4 * 4 = 16 bytes
        // - `w_i4`:  [4, 8] I4       -> 4 * 4 = 16 bytes
        // - `w_u4`:  [8]    U4       -> 4 bytes (1D packed vector)
        // - `w_odd`: [4, 7] FP4_E2M1 -> odd inner dim (invalid!)
        // - `w_badlen`: [4, 8] I4 with 15 bytes instead of 16 (invalid!)
        let fp4_data: Vec<u8> = (0u8..16).map(|i| 0x10 + i).collect();
        let i4_data: Vec<u8> = (0u8..16).map(|i| 0x80 + i).collect();
        let u4_data: Vec<u8> = vec![0xA1, 0xB2, 0xC3, 0xD4];
        let odd_data: Vec<u8> = vec![0x55; 14];
        let badlen_data: Vec<u8> = vec![0x77; 15];

        write_safetensors_file(
            &dir.join("quant.safetensors"),
            &[
                ("w_fp4", "FP4_E2M1", &[4, 8], &fp4_data),
                ("w_fp4_b", "F4_E2M1", &[4, 8], &i4_data),
                ("w_i4", "I4", &[4, 8], &i4_data),
                ("w_u4", "UINT4", &[8], &u4_data),
                ("w_odd", "FP4_E2M1", &[4, 7], &odd_data),
                ("w_badlen", "INT4", &[4, 8], &badlen_data),
            ],
        );

        let idx = SafetensorsIndex::open(&dir).expect("open sub-byte safetensors");

        // 1. Whole-tensor FP4_E2M1, I4, and 1D U4 binds load exact packed bytes.
        let fp4_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "fp4e2m1", "shape": [4, 8], "kind": "weight", "bind": ["w_fp4"] }"#,
        )
        .unwrap();
        let fp4_copies = idx.plan_buffer_copies("b_fp4", &fp4_spec, 16).unwrap();
        let mut got_fp4 = vec![0u8; 16];
        idx.load_into_slice(&fp4_copies, &mut got_fp4, 2).unwrap();
        assert_eq!(got_fp4, fp4_data);

        let u4_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "u4", "shape": [8], "kind": "weight", "bind": [{ "tensor": "w_u4" }] }"#,
        )
        .unwrap();
        let u4_copies = idx.plan_buffer_copies("b_u4", &u4_spec, 4).unwrap();
        let mut got_u4 = vec![0u8; 4];
        idx.load_into_slice(&u4_copies, &mut got_u4, 1).unwrap();
        assert_eq!(got_u4, u4_data);

        // 2. Even-aligned 2D sub-byte column slice rows=[1,3), cols=[2,6) -> 2 rows x 2 bytes/row = 4 bytes!
        let slice_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "vram", "dtype": "fp4e2m1", "shape": [2, 4], "kind": "weight",
                "bind": [{ "tensor": "w_fp4", "rows": [1, 3], "cols": [2, 6] }]
            }"#,
        )
        .unwrap();
        let sc = idx.plan_buffer_copies("b_slice", &slice_spec, 4).unwrap();
        let mut got_slice = vec![0u8; 4];
        idx.load_into_slice(&sc, &mut got_slice, 2).unwrap();
        // Row 1 bytes [4..8] cols 2..6 -> bytes [5, 6]; Row 2 bytes [8..12] cols 2..6 -> bytes [9, 10]
        assert_eq!(got_slice, vec![fp4_data[5], fp4_data[6], fp4_data[9], fp4_data[10]]);

        // 3. Sub-byte row-block interleave (FP4_E2M1 + F4_E2M1 alias) -> 32 bytes.
        let inter_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "vram", "dtype": "fp4e2m1", "shape": [8, 8], "kind": "weight",
                "bind": [{ "tensor": "w_fp4", "interleave": { "with": "w_fp4_b", "rows": 2 } }]
            }"#,
        )
        .unwrap();
        let ic = idx.plan_buffer_copies("b_inter", &inter_spec, 32).unwrap();
        let mut got_inter = vec![0u8; 32];
        idx.load_into_slice(&ic, &mut got_inter, 2).unwrap();
        assert_eq!(&got_inter[0..8], &fp4_data[0..8]);
        assert_eq!(&got_inter[8..16], &i4_data[0..8]);
        assert_eq!(&got_inter[16..24], &fp4_data[8..16]);
        assert_eq!(&got_inter[24..32], &i4_data[8..16]);

        // 4. Reject odd column slice boundaries on packed 4-bit tensors.
        let odd_col_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "vram", "dtype": "fp4e2m1", "shape": [2, 4], "kind": "weight",
                "bind": [{ "tensor": "w_fp4", "rows": [0, 2], "cols": [1, 5] }]
            }"#,
        )
        .unwrap();
        let err_col = idx.plan_buffer_copies("b_odd_col", &odd_col_spec, 4).expect_err("odd col slice must fail");
        assert!(err_col.to_string().contains("aligned to 2"), "got: {err_col}");

        // 5. Reject odd inner tensor dimension (`[4, 7]`).
        let odd_dim_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "fp4e2m1", "shape": [4, 8], "kind": "weight", "bind": ["w_odd"] }"#,
        )
        .unwrap();
        let err_odd = idx.plan_buffer_copies("b_odd_dim", &odd_dim_spec, 14).expect_err("odd inner dim must fail");
        assert!(err_odd.to_string().contains("multiple of 2"), "got: {err_odd}");

        // 6. Reject wrong packed byte length (`15 != 16`).
        let badlen_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "i4", "shape": [4, 8], "kind": "weight", "bind": ["w_badlen"] }"#,
        )
        .unwrap();
        let err_bl = idx.plan_buffer_copies("b_badlen", &badlen_spec, 16).expect_err("wrong byte_len must fail");
        assert!(err_bl.to_string().contains("byte_len"), "got: {err_bl}");

        // 7. Reject mismatched dtypes (`u8` buffer cannot bypass and bind `FP4_E2M1` or `I4`,
        //    and `i4` cannot bind `u4` or `fp4e2m1`).
        let u8_bypass_spec: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "u8", "shape": [16], "kind": "weight", "bind": ["w_fp4"] }"#,
        )
        .unwrap();
        let err_u8 = idx.plan_buffer_copies("b_u8_bypass", &u8_bypass_spec, 16).expect_err("u8 bypass must fail");
        assert!(err_u8.to_string().contains("dtype mismatch"), "got: {err_u8}");

        let cross_4bit: kaze_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "i4", "shape": [4, 8], "kind": "weight", "bind": ["w_fp4"] }"#,
        )
        .unwrap();
        let err_x = idx.plan_buffer_copies("b_cross4", &cross_4bit, 16).expect_err("i4 vs fp4 must fail");
        assert!(err_x.to_string().contains("dtype mismatch"), "got: {err_x}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_declarative_elastic_paged_and_per_seq_va_reservation() {
        // Page size = 131072 * 16 = 2 MiB (exact VMM granularity):
        //   min_pages = 1 (2 MiB), initial_pages = 2 (4 MiB), max_pages = 8 (16 MiB).
        // PerSeq: bytes_per_seq = 1 MiB:
        //   initial_seqs = 1 (2 slots = 2 MiB), max_seqs = 7 (8 slots = 8 MiB).
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "declarative-vmm-test",
          "vars": {
            "S": { "max": 8, "role": "num_seqs" },
            "T": { "max": 64, "role": "total_tokens" }
          },
          "arenas": {
            "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 }
          },
          "states": {
            "kv": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 131072,
              "page_tokens": 16,
              "min_pages": 1,
              "initial_pages": 2,
              "max_pages": 8
            },
            "gdn": {
              "arena": "elastic",
              "kind": "per_seq",
              "bytes_per_seq": 1048576,
              "initial_seqs": 1,
              "max_seqs": 7
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["inout state@elastic", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": ["S", "T", 1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "state": "kv" }, { "state": "gdn" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();

        let kv0 = *mgr.state("kv").unwrap();
        assert_eq!(kv0.active_bytes, 4 * 1024 * 1024, "initial_pages=2 -> 4 MiB active");
        assert_eq!(kv0.reserved_bytes, 16 * 1024 * 1024, "max_pages=8 -> 16 MiB VA reserved");
        assert_eq!(mgr.state_min_bytes("kv"), Some(2 * 1024 * 1024), "min_pages=1 -> 2 MiB min_bytes");

        let gdn0 = *mgr.state("gdn").unwrap();
        assert_eq!(gdn0.active_bytes, 2 * 1024 * 1024, "initial_seqs=1 (+null slot 0) -> 2 MiB active");
        assert_eq!(gdn0.reserved_bytes, 8 * 1024 * 1024, "max_seqs=7 (+null slot 0) -> 8 MiB VA reserved");
        assert_eq!(mgr.state_min_bytes("gdn"), Some(2 * 1024 * 1024));
        assert_eq!(mgr.state_min_bytes("missing"), None);

        // Grow KV up to 12 MiB (6 pages) and PerSeq up to 6 MiB while preserving `base_dev_ptr`.
        let sentinel = vec![0x5Au8; 4096];
        mgr.copy_state_slice_h2d("kv", 0, &sentinel).unwrap();
        assert_eq!(mgr.set_state_active_bytes("kv", 12 * 1024 * 1024).unwrap(), 12 * 1024 * 1024);
        let kv1 = *mgr.state("kv").unwrap();
        assert_eq!(kv1.base_dev_ptr, kv0.base_dev_ptr, "kv base_dev_ptr must stay invariant on grow");
        assert_eq!(kv1.active_bytes, 12 * 1024 * 1024);
        let mut rb = vec![0u8; 4096];
        mgr.copy_state_slice_d2h("kv", 0, &mut rb).unwrap();
        assert_eq!(rb, sentinel);

        // Write into newly grown page 5 (offset 10 MiB) and read back.
        let page5_pat = vec![0xC3u8; 4096];
        mgr.copy_state_slice_h2d("kv", 10 * 1024 * 1024, &page5_pat).unwrap();
        mgr.copy_state_slice_d2h("kv", 10 * 1024 * 1024, &mut rb).unwrap();
        assert_eq!(rb, page5_pat);

        // Growing past reserved `max_pages` (18 MiB > 16 MiB) must fail closed!
        assert!(mgr.set_state_active_bytes("kv", 18 * 1024 * 1024).is_err());

        // Grow PerSeq to 6 MiB at invariant `base_dev_ptr` and reject > 8 MiB.
        assert_eq!(mgr.set_state_active_bytes("gdn", 6 * 1024 * 1024).unwrap(), 6 * 1024 * 1024);
        assert_eq!(mgr.state("gdn").unwrap().base_dev_ptr, gdn0.base_dev_ptr);
        assert!(mgr.set_state_active_bytes("gdn", 10 * 1024 * 1024).is_err());
    }

    #[test]
    fn gpu_reset_state_slot_and_discontiguous_page_transfers() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "slot-and-pages-test",
          "vars": { "S": { "max": 4, "role": "num_seqs" } },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "vmm":      { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }
          },
          "states": {
            "gdn": {
              "arena": "vram",
              "kind": "per_seq",
              "bytes_per_seq": 4096,
              "initial_seqs": 3,
              "max_seqs": 3,
              "backing_arena": "ram_pool"
            },
            "kv": {
              "arena": "vmm",
              "kind": "paged_tokens",
              "bytes_per_token": 256,
              "page_tokens": 16,
              "min_pages": 4,
              "initial_pages": 8,
              "max_pages": 16
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["inout state@vram", "inout state@vmm"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": ["S", 1, 1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "state": "gdn" }, { "state": "kv" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .unwrap();

        // 1. `reset_state_slot`: fill slots 1, 2, 3 on GPU and host backing, reset ONLY slot 2.
        let slot1: Vec<u8> = (0..4096usize).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
        let slot2: Vec<u8> = (0..4096usize).map(|i| ((i * 11 + 2) & 0xFF) as u8).collect();
        let slot3: Vec<u8> = (0..4096usize).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
        mgr.copy_state_slice_h2d("gdn", 4096, &slot1).unwrap();
        mgr.copy_state_slice_h2d("gdn", 8192, &slot2).unwrap();
        mgr.copy_state_slice_h2d("gdn", 12288, &slot3).unwrap();

        let bhp = mgr.state("gdn").unwrap().backing_host_ptr.expect("gdn host backing");
        // SAFETY: `gdn` host backing has 4 * 4096 = 16384 writable bytes owned by `mgr`.
        unsafe {
            std::ptr::copy_nonoverlapping(slot1.as_ptr(), bhp.add(4096), 4096);
            std::ptr::copy_nonoverlapping(slot2.as_ptr(), bhp.add(8192), 4096);
            std::ptr::copy_nonoverlapping(slot3.as_ptr(), bhp.add(12288), 4096);
        }

        mgr.reset_state_slot("gdn", 2).unwrap();

        let mut got1 = vec![0u8; 4096];
        let mut got2 = vec![0xEEu8; 4096];
        let mut got3 = vec![0u8; 4096];
        mgr.copy_state_slice_d2h("gdn", 4096, &mut got1).unwrap();
        mgr.copy_state_slice_d2h("gdn", 8192, &mut got2).unwrap();
        mgr.copy_state_slice_d2h("gdn", 12288, &mut got3).unwrap();
        assert_eq!(got1, slot1, "slot 1 GPU data must remain intact");
        assert!(got2.iter().all(|&b| b == 0), "slot 2 GPU data must be zeroed");
        assert_eq!(got3, slot3, "slot 3 GPU data must remain intact");

        // Host backing must also have slot 2 zeroed while slots 1 & 3 stay intact.
        // SAFETY: `bhp` owns 16384 live host backing bytes.
        let host_slice = unsafe { std::slice::from_raw_parts(bhp, 16384) };
        assert_eq!(&host_slice[4096..8192], &slot1[..], "slot 1 host backing intact");
        assert!(host_slice[8192..12288].iter().all(|&b| b == 0), "slot 2 host backing zeroed");
        assert_eq!(&host_slice[12288..16384], &slot3[..], "slot 3 host backing intact");

        // Fail closed on OOB slot and on non-PerSeq state.
        assert!(mgr.reset_state_slot("gdn", 4).is_err(), "OOB slot 4 must fail closed");
        assert!(mgr.reset_state_slot("kv", 0).is_err(), "reset_state_slot on PagedTokens must fail closed");

        // 2. `copy_state_pages_h2d` / `copy_state_pages_d2h` roundtrip on discontiguous pages `[3, 0, 2]`.
        // page_bytes = 256 * 16 = 4096 B.
        let p_a: Vec<u8> = (0..4096usize).map(|i| ((i * 5 + 11) & 0xFF) as u8).collect();
        let p_b: Vec<u8> = (0..4096usize).map(|i| ((i * 9 + 29) & 0xFF) as u8).collect();
        let p_c: Vec<u8> = (0..4096usize).map(|i| ((i * 17 + 43) & 0xFF) as u8).collect();
        let p_untouched = vec![0x7Eu8; 4096];
        // Pre-fill physical page 1 with sentinel to verify `[3, 0, 2]` never touches page 1.
        mgr.copy_state_slice_h2d("kv", 4096, &p_untouched).unwrap();

        let mut packed_in = Vec::with_capacity(3 * 4096);
        packed_in.extend_from_slice(&p_a);
        packed_in.extend_from_slice(&p_b);
        packed_in.extend_from_slice(&p_c);
        mgr.copy_state_pages_h2d("kv", &[3, 0, 2], &packed_in).unwrap();

        // Verify direct physical layout on GPU matches exact target page IDs!
        let mut phys = vec![0u8; 4096];
        mgr.copy_state_slice_d2h("kv", 3 * 4096, &mut phys).unwrap();
        assert_eq!(phys, p_a);
        mgr.copy_state_slice_d2h("kv", 0, &mut phys).unwrap();
        assert_eq!(phys, p_b);
        mgr.copy_state_slice_d2h("kv", 2 * 4096, &mut phys).unwrap();
        assert_eq!(phys, p_c);
        mgr.copy_state_slice_d2h("kv", 4096, &mut phys).unwrap();
        assert_eq!(phys, p_untouched, "untouched physical page 1 must stay intact");

        // Roundtrip readback via `copy_state_pages_d2h(&[3, 0, 2])` and coalesced contiguous `&[0, 1, 2, 3]`.
        let mut packed_out = vec![0u8; 3 * 4096];
        mgr.copy_state_pages_d2h("kv", &[3, 0, 2], &mut packed_out).unwrap();
        assert_eq!(packed_out, packed_in);

        let mut contig_out = vec![0u8; 4 * 4096];
        mgr.copy_state_pages_d2h("kv", &[0, 1, 2, 3], &mut contig_out).unwrap();
        assert_eq!(&contig_out[0..4096], &p_b[..]);
        assert_eq!(&contig_out[4096..8192], &p_untouched[..]);
        assert_eq!(&contig_out[8192..12288], &p_c[..]);
        assert_eq!(&contig_out[12288..16384], &p_a[..]);

        // Empty page list succeeds cleanly; OOB page ID, wrong length, and wrong state kind fail closed.
        mgr.copy_state_pages_d2h("kv", &[], &mut []).unwrap();
        mgr.copy_state_pages_h2d("kv", &[], &[]).unwrap();
        let active_pages = (mgr.state("kv").unwrap().active_bytes / 4096) as u32;
        assert!(mgr.copy_state_pages_d2h("kv", &[active_pages], &mut phys).is_err());
        assert!(mgr.copy_state_pages_h2d("kv", &[active_pages], &p_a).is_err());
        let mut bad_len = vec![0u8; 4095];
        assert!(mgr.copy_state_pages_d2h("kv", &[0], &mut bad_len).is_err());
        assert!(mgr.copy_state_pages_h2d("kv", &[0], &bad_len).is_err());
        assert!(mgr.copy_state_pages_d2h("gdn", &[0], &mut phys).is_err());
        assert!(mgr.copy_state_pages_h2d("gdn", &[0], &p_a).is_err());
    }

    #[test]
    fn gpu_uma_unified_budget_prevents_double_count_and_folds_vram_static() {
        let dir = spill_test_dir("uma_unified_and_fold");
        let st_dir = dir.join("st");
        let kew_dir = dir.join("kew");
        fs::create_dir_all(&st_dir).unwrap();

        // 4 MiB UMA-folded `vram_static` weight + 24 MiB unfaulted `Pin-After-Fill` host weight!
        let vram_w: Vec<u8> = (0..(4 * 1024 * 1024usize)).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
        let host_w: Vec<u8> = (0..(24 * 1024 * 1024usize)).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[("v.w", "U8", &[4 * 1024 * 1024], &vram_w), ("h.w", "U8", &[24 * 1024 * 1024], &host_w)],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "uma-test",
          "arenas": {
            "vram":     { "tier": "vram_static", "uma_fold": true },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "states": {
            "expert_cache": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 2097152,
              "max_bytes": 67108864,
              "shrink_tail_first": true
            }
          },
          "buffers": {
            "w.vram":   { "arena": "vram",     "dtype": "u8",  "shape": [4194304],  "kind": "weight", "bind": ["v.w"] },
            "w.host":   { "arena": "ram_pool", "dtype": "u8",  "shape": [25165824], "kind": "weight", "bind": ["h.w"] },
            "mb.ready": { "arena": "mailbox",  "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool", "out buffer<u64>@mailbox", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [
              { "buf": "w.vram" }, { "buf": "w.host" }, { "buf": "mb.ready" }, { "state": "expert_cache" }
            ]}] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        // 1. Unified UMA budget = 36 MiB:
        //    vram_static (4 MiB) + unfaulted Pin-After-Fill host_pinned (24 MiB) + host_mapped (4 KiB)
        //    = 28 MiB + 4 KiB => remaining unified budget = 8 MiB - 4 KiB => expert_cache capped at 6 MiB!
        //    (Without unified UMA accounting, Pass B would auto-size expert_cache to 64 MiB!)
        let uma_budget = 36 * 1024 * 1024u64;
        let uma_opts = AllocateOptions {
            pin_mode: PinMode::PinAfterFill,
            skip_source_buffers: false,
            uma_unified_budget_bytes: Some(uma_budget),
        };
        let mut mgr = MemoryManager::allocate_with_options(
            gpu,
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            None,
            uma_opts,
        )
        .expect("UMA allocate succeeds within 36 MiB unified budget");
        assert!(mgr.is_uma_mode());
        assert_eq!(mgr.uma_unified_budget_bytes(), Some(uma_budget));

        let ec_active = mgr.state("expert_cache").unwrap().active_bytes;
        assert_eq!(
            ec_active,
            6 * 1024 * 1024,
            "expert_cache must be capped at 6 MiB by unified UMA ledger (never double-counting 24 MiB unfaulted Pin-After-Fill RAM)"
        );
        assert!(
            mgr.uma_unified_used_bytes() <= uma_budget,
            "unified used {} must stay <= budget {uma_budget}",
            mgr.uma_unified_used_bytes()
        );
        // Growing expert_cache past the unified UMA budget must fail closed!
        assert!(matches!(
            mgr.set_state_active_bytes("expert_cache", 10 * 1024 * 1024),
            Err(MemError::RamBudgetExceeded { .. })
        ));

        // 2. UMA Arena Folding (`uma_fold: true` on `VramStatic`): exposes BOTH `host_ptr` and `dev_ptr`!
        let wv_addr = *mgr.buffer("w.vram").unwrap();
        assert!(wv_addr.host_ptr.is_some(), "UMA-folded VramStatic must expose host_ptr");
        assert_ne!(wv_addr.dev_ptr, 0, "UMA-folded VramStatic must expose CUdeviceptr");
        assert_eq!(mgr.buffer_device("w.vram"), Some(0));

        // Loading `.safetensors` writes directly into physical UMA pages with 0 H2D bounce copies!
        let stats = mgr.load_weights(&verified, &st_dir).unwrap();
        assert_eq!(stats.h2d_ms, 0, "UMA-folded weight load must perform 0 H2D bounce copies");
        assert_eq!(stats.vram_bytes_loaded, 4 * 1024 * 1024);

        // Verify GPU can D2D-read directly from the UMA-folded `dev_ptr` and see bit-exact weights!
        let probe_vram = VramBuffer::alloc(Arc::clone(mgr.cuda_ctx()), 4096).unwrap();
        let drv = mgr.cuda_ctx().driver();
        drv.check(
            // SAFETY: `probe_vram` and UMA-folded `wv_addr.dev_ptr` each cover >= 4096 valid device-accessible bytes.
            unsafe { (drv.cuMemcpyDtoD_v2)(probe_vram.dev_ptr(), wv_addr.dev_ptr, 4096) },
            "cuMemcpyDtoD_v2(uma_folded_to_vram)",
        )
        .unwrap();
        let mut gpu_got = vec![0u8; 4096];
        probe_vram.copy_to_host(0, &mut gpu_got).unwrap();
        assert_eq!(&gpu_got[..], &vram_w[..4096]);

        // Also verify `.kew` load into UMA-folded `VramStatic` succeeds with 0 H2D copies!
        pack_kew(&verified, None, &st_dir, &kew_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();
        let mut mgr_kew = MemoryManager::allocate_with_options(
            gpu,
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            None,
            uma_opts,
        )
        .unwrap();
        let kstats = mgr_kew.load_weights(&verified, &kew_dir).unwrap();
        assert_eq!(kstats.h2d_ms, 0);
        let mut host_got = vec![0u8; 4096];
        mgr_kew.copy_range_from_buffer("w.vram", 0, &mut host_got).unwrap();
        assert_eq!(&host_got[..], &vram_w[..4096]);

        // 3. Unified UMA budget too small to satisfy `expert_cache.min_bytes` fails closed!
        let too_tight = AllocateOptions {
            pin_mode: PinMode::PinAfterFill,
            skip_source_buffers: false,
            uma_unified_budget_bytes: Some(29 * 1024 * 1024), // 28 MiB + 4 KiB used, < 2 MiB min_bytes left
        };
        let err = MemoryManager::allocate_with_options(
            gpu,
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            None,
            too_tight,
        )
        .err()
        .expect("UMA budget unable to satisfy min_bytes must fail closed");
        assert!(matches!(err, MemError::RamBudgetExceeded { .. }), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_multi_gpu_device_validation_context_info_and_mem_available() {
        // 1. `parse_mem_available_bytes` + live `probe_mem_available_bytes`
        assert_eq!(
            parse_mem_available_bytes("MemTotal:       32768 kB\nMemAvailable:   12345 kB\n"),
            Some(12345 * 1024)
        );
        assert_eq!(parse_mem_available_bytes("MemTotal: 32768 kB\n"), None);
        let avail = probe_mem_available_bytes().expect("Linux /proc/meminfo must expose MemAvailable");
        assert!(avail > 0);

        // 2. CudaDriver / CudaContext device attributes, arch_sm, is_integrated, P2P queries & RAII guard
        let drv = CudaDriver::load().expect("load libcuda");
        let dev_count = drv.device_count().expect("query device count");
        assert!(dev_count >= 1);

        let ctx = CudaContext::new(test_gpu_index()).expect("open CUDA test device");
        let (cc_maj, cc_min) = ctx.compute_capability();
        assert!(cc_maj >= 5, "expected real compute capability major >= 5, got {cc_maj}.{cc_min}");
        assert_eq!(ctx.arch_sm(), format!("sm_{cc_maj}{cc_min}"));
        let _integrated: bool = ctx.is_integrated();
        ctx.set_current().unwrap();
        {
            let _guard = ctx.make_current_guard().unwrap();
        }
        // Self-device P2P: `enable_peer_access(ctx, ctx)` is idempotent Ok(true); invalid ordinal fails closed.
        assert!(drv.enable_peer_access(&ctx, &ctx).unwrap());
        assert!(drv.can_access_peer(ctx.device_ordinal(), dev_count + 16).is_err());

        // 3. Manifest requesting `device >= device_count` must fail closed with MemError!
        let bad_dev = dev_count;
        let bad_mgpu_json = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "mgpu-oob-test",
              "arenas": {{
                "vram0": {{ "tier": "vram_static", "device": 0 }},
                "vram_bad": {{ "tier": "vram_static", "device": {bad_dev} }}
              }},
              "buffers": {{
                "x0": {{ "arena": "vram0",    "dtype": "f32", "shape": [16], "kind": "input" }},
                "x1": {{ "arena": "vram_bad", "dtype": "f32", "shape": [16], "kind": "output" }}
              }},
              "modules": {{}},
              "ops": {{
                "xfer": {{
                  "params": ["in buffer<f32>@vram0", "out buffer<f32>@vram_bad", "u64"],
                  "impl": {{ "launches": [{{ "entry": "extern:peer_copy" }}] }}
                }}
              }},
              "programs": {{
                "p": {{ "init": true, "calls": [{{ "op": "xfer", "args": [{{ "buf": "x0" }}, {{ "buf": "x1" }}, {{ "u64": 64 }}] }}] }}
              }}
            }}"#
        );
        let m_bad = Manifest::from_json_str(&bad_mgpu_json).unwrap();
        let v_bad = verify(&m_bad, None).unwrap();
        let err =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &v_bad, MemConfig::default(), &BTreeMap::new(), None)
                .err()
                .expect("manifest requesting unavailable CUDA device must fail closed");
        assert!(err.to_string().contains("CUDA device"), "got: {err}");

        // 4. Valid single-GPU manifest exposes `device_context(0)`, `buffer_device`, `state_device`.
        let ok_json = r#"{
          "schema_version": "edge-1",
          "model": "device-accessor-test",
          "arenas": {
            "vram0": { "tier": "vram_static", "device": 0 },
            "vmm0":  { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2, "device": 0 },
            "ram":   { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }
          },
          "states": {
            "st0": { "arena": "vmm0", "kind": "per_seq", "bytes_per_seq": 4096 }
          },
          "buffers": {
            "b_gpu": { "arena": "vram0", "dtype": "f32", "shape": [16], "kind": "workspace" },
            "b_ram": { "arena": "ram",   "dtype": "f32", "shape": [16], "kind": "workspace" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["inout buffer<f32>@vram0", "in buffer<f32>@ram", "inout state@vmm0"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "buf": "b_gpu" }, { "buf": "b_ram" }, { "state": "st0" }] }] }
          }
        }"#;
        let m_ok = Manifest::from_json_str(ok_json).unwrap();
        let v_ok = verify(&m_ok, None).unwrap();
        let mgr = MemoryManager::allocate_on_gpu(test_gpu_index(), &v_ok, MemConfig::default(), &BTreeMap::new(), None)
            .unwrap();
        assert!(mgr.device_context(0).is_some());
        assert!(mgr.device_context(1).is_none());
        assert_eq!(mgr.buffer_device("b_gpu"), Some(0));
        assert_eq!(mgr.buffer_device("b_ram"), None);
        assert_eq!(mgr.state_device("st0"), Some(0));
        assert_eq!(mgr.state_device("missing"), None);

        // Exercise `peer_copy_async` on live device 0 allocations and fail-closed on missing device 1.
        let src_v = VramBuffer::alloc_zeroed(Arc::clone(mgr.cuda_ctx()), 256).unwrap();
        let dst_v = VramBuffer::alloc_zeroed(Arc::clone(mgr.cuda_ctx()), 256).unwrap();
        let pat: Vec<u8> = (0..256usize).map(|i| ((i * 37 + 5) & 0xFF) as u8).collect();
        src_v.copy_from_host(0, &pat).unwrap();
        // SAFETY: `src_v` and `dst_v` are valid 256-byte allocations on device 0; stream 0 is valid.
        unsafe {
            mgr.peer_copy_async(0, dst_v.dev_ptr(), 0, src_v.dev_ptr(), 256, std::ptr::null_mut()).unwrap();
            assert!(
                mgr.peer_copy_async(1, dst_v.dev_ptr(), 0, src_v.dev_ptr(), 256, std::ptr::null_mut()).is_err(),
                "peer_copy_async to unprovisioned device 1 must fail closed"
            );
        }
        mgr.cuda_ctx().synchronize().unwrap();
        let mut rb = vec![0u8; 256];
        dst_v.copy_to_host(0, &mut rb).unwrap();
        assert_eq!(rb, pat);
    }

    #[test]
    fn gpu_sub_byte_fp4_i4_u4_load_and_kew_roundtrip() {
        let dir = spill_test_dir("gpu_sub_byte_e2e");
        let st_dir = dir.join("st");
        let kew_dir = dir.join("kew");
        fs::create_dir_all(&st_dir).unwrap();

        // [16, 32] FP4_E2M1 -> 256B, [16, 32] I4 -> 256B, [64] U4 -> 32B
        let fp4_w: Vec<u8> = (0..256usize).map(|i| ((i * 19 + 3) & 0xFF) as u8).collect();
        let i4_w: Vec<u8> = (0..256usize).map(|i| ((i * 23 + 11) & 0xFF) as u8).collect();
        let u4_w: Vec<u8> = (0..32usize).map(|i| ((i * 7 + 5) & 0xFF) as u8).collect();
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[("w.fp4", "FP4_E2M1", &[16, 32], &fp4_w), ("w.i4", "I4", &[16, 32], &i4_w), ("w.u4", "U4", &[64], &u4_w)],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "sub-byte-gpu-test",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }
          },
          "buffers": {
            "b.fp4": { "arena": "vram",     "dtype": "fp4e2m1", "shape": [16, 32], "kind": "weight", "bind": ["w.fp4"] },
            "b.i4":  { "arena": "ram_pool", "dtype": "i4",      "shape": [16, 32], "kind": "weight", "bind": ["w.i4"] },
            "b.u4":  { "arena": "vram",     "dtype": "u4",      "shape": [64],     "kind": "weight", "bind": ["w.u4"] }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["in buffer<fp4e2m1>@vram", "in buffer<i4>@ram_pool", "in buffer<u4>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "buf": "b.fp4" }, { "buf": "b.i4" }, { "buf": "b.u4" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let gpu = test_gpu_index();

        let mut mgr =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &BTreeMap::new(), None).unwrap();
        assert_eq!(mgr.buffer("b.fp4").unwrap().bytes, 256);
        assert_eq!(mgr.buffer("b.i4").unwrap().bytes, 256);
        assert_eq!(mgr.buffer("b.u4").unwrap().bytes, 32);

        mgr.load_weights(&verified, &st_dir).unwrap();
        let mut got_fp4 = vec![0u8; 256];
        let mut got_i4 = vec![0u8; 256];
        let mut got_u4 = vec![0u8; 32];
        mgr.copy_from_buffer("b.fp4", &mut got_fp4).unwrap();
        mgr.copy_from_buffer("b.i4", &mut got_i4).unwrap();
        mgr.copy_from_buffer("b.u4", &mut got_u4).unwrap();
        assert_eq!(got_fp4, fp4_w);
        assert_eq!(got_i4, i4_w);
        assert_eq!(got_u4, u4_w);

        // Pack into `.kew`, verify artifacts, and reload bit-exact!
        pack_kew(&verified, None, &st_dir, &kew_dir, DEFAULT_MAX_SHARD_BYTES).unwrap();
        verify_artifacts(&verified, None, Some(&kew_dir)).unwrap();
        let mut mgr_kew =
            MemoryManager::allocate_on_gpu(gpu, &verified, MemConfig::default(), &BTreeMap::new(), None).unwrap();
        mgr_kew.load_weights(&verified, &kew_dir).unwrap();
        got_fp4.fill(0);
        got_i4.fill(0);
        got_u4.fill(0);
        mgr_kew.copy_from_buffer("b.fp4", &mut got_fp4).unwrap();
        mgr_kew.copy_from_buffer("b.i4", &mut got_i4).unwrap();
        mgr_kew.copy_from_buffer("b.u4", &mut got_u4).unwrap();
        assert_eq!(got_fp4, fp4_w);
        assert_eq!(got_i4, i4_w);
        assert_eq!(got_u4, u4_w);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_odirect_atomic_write_and_read_roundtrip_fallback_and_cleanup() {
        let dir = spill_test_dir("odirect_atomic");
        let tmpfs_dir = std::env::temp_dir().join(format!(
            "kaze-edge-odirect-tmpfs-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&tmpfs_dir);
        fs::create_dir_all(&tmpfs_dir).expect("create tmpfs test dir");

        let make_payload = |len: usize, seed: u8| -> Vec<u8> {
            (0..len).map(|i| ((i.wrapping_mul(31).wrapping_add(seed as usize) ^ (i >> 9)) & 0xFF) as u8).collect()
        };

        // 1. Roundtrip across unaligned lengths + multi-chunk > 16 MiB on primary test dir
        //    (including auto-creating missing nested parent directories).
        let nested_path = dir.join("nested").join("session.spill");
        for &(len, seed) in
            &[(0usize, 1u8), (13, 2), (4096, 3), (4097, 4), (5 * 1024 * 1024 + 17, 5), (17 * 1024 * 1024 + 31, 6)]
        {
            let payload = make_payload(len, seed);
            let written = write_bytes_odirect_atomic(&nested_path, &payload).expect("write_bytes_odirect_atomic");
            assert_eq!(written, len as u64, "written length mismatch for {len} B");
            assert_eq!(
                fs::metadata(&nested_path).expect("metadata").len(),
                len as u64,
                "on-disk file size must match exact unaligned length {len} B"
            );
            let got = read_bytes_odirect(&nested_path).expect("read_bytes_odirect");
            assert_eq!(got, payload, "O_DIRECT roundtrip mismatch for {len} B");
            let got_std = fs::read(&nested_path).expect("std::fs::read cross-check");
            assert_eq!(got_std, payload, "std::fs::read cross-check mismatch for {len} B");
        }

        // 2. Atomic overwrite shrinking from 5 MiB + 17 B -> 13 B -> 0 B -> 4097 B.
        let ov_path = dir.join("overwrite.spill");
        for &(len, seed) in &[(5 * 1024 * 1024 + 17, 11u8), (13, 12), (0, 13), (4097, 14)] {
            let payload = make_payload(len, seed);
            let written = write_bytes_odirect_atomic(&ov_path, &payload).expect("atomic overwrite");
            assert_eq!(written, len as u64);
            assert_eq!(fs::metadata(&ov_path).unwrap().len(), len as u64);
            assert_eq!(read_bytes_odirect(&ov_path).unwrap(), payload);
        }

        // 3. tmpfs directory roundtrip + deterministic EINVAL (22) & EOPNOTSUPP (95) fallback tests.
        let tmpfs_path = tmpfs_dir.join("tmpfs_session.spill");
        for &(len, seed) in &[(0usize, 21u8), (13, 22), (4097, 23), (5 * 1024 * 1024 + 17, 24)] {
            let payload = make_payload(len, seed);
            assert_eq!(write_bytes_odirect_atomic(&tmpfs_path, &payload).unwrap(), len as u64);
            assert_eq!(read_bytes_odirect(&tmpfs_path).unwrap(), payload);

            for sim_errno in [22i32, 95i32] {
                let fb_path = tmpfs_dir.join(format!("fallback_{sim_errno}_{len}.spill"));
                assert_eq!(
                    nvme::write_bytes_odirect_atomic_with_simulated_errno(&fb_path, &payload, sim_errno).unwrap(),
                    len as u64
                );
                assert_eq!(fs::metadata(&fb_path).unwrap().len(), len as u64);
                let got_fb = nvme::read_bytes_odirect_with_simulated_errno(&fb_path, sim_errno).unwrap();
                assert_eq!(got_fb, payload, "fallback errno {sim_errno} mismatch for {len} B");
                let got_direct = read_bytes_odirect(&fb_path).unwrap();
                assert_eq!(got_direct, payload);
            }
        }

        // 4. Error cleanup: rename failure onto an existing directory must leave 0 leaked `.tmp` files!
        let err_dir = dir.join("err_cleanup");
        let target_is_dir = err_dir.join("existing_dir.spill");
        fs::create_dir_all(&target_is_dir).expect("create target dir");
        let err = write_bytes_odirect_atomic(&target_is_dir, &make_payload(4097, 33))
            .expect_err("rename over directory must fail");
        assert!(matches!(err, MemError::Os { .. }), "unexpected err: {err}");
        let entries: Vec<String> =
            fs::read_dir(&err_dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(entries, vec!["existing_dir.spill".to_string()], "0 leaked .tmp files allowed, found: {entries:?}");

        // Non-fallback errno (EACCES = 13) must propagate rather than silently falling back, with 0 leaks.
        let eacces_path = err_dir.join("eacces.spill");
        assert!(nvme::write_bytes_odirect_atomic_with_simulated_errno(&eacces_path, b"abc", 13).is_err());
        assert!(nvme::read_bytes_odirect_with_simulated_errno(&eacces_path, 13).is_err());
        assert!(read_bytes_odirect(&err_dir.join("missing.spill")).is_err());
        let entries_after: Vec<String> =
            fs::read_dir(&err_dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(entries_after, vec!["existing_dir.spill".to_string()]);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&tmpfs_dir);
    }

    #[test]
    fn gpu_copy_state_d2d_pages_slices_host_backing_and_fail_closed() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "d2d-state-copy-test",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0 },
            "ram_back": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }
          },
          "states": {
            "kv": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 64,
              "page_tokens": 16,
              "min_pages": 0,
              "initial_pages": 8,
              "max_pages": 16,
              "backing_arena": "ram_back",
              "backing_pages": 16
            },
            "rec": {
              "arena": "vram",
              "kind": "per_seq",
              "bytes_per_seq": 4096,
              "initial_seqs": 4,
              "max_seqs": 4,
              "backing_arena": "ram_back"
            }
          },
          "buffers": {
            "dummy": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "output" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["inout state@elastic", "inout state@vram", "out buffer<u32>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "state": "kv" }, { "state": "rec" }, { "buf": "dummy" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .expect("allocate d2d state test");

        // 1. Seed `kv` pages 0..8 (1024 B/page) in both GPU VRAM and host backing.
        let page_bytes = 1024usize;
        let kv_region = *mgr.state("kv").expect("kv state");
        let mut kv_seed = vec![0u8; 8 * page_bytes];
        for p in 0..8usize {
            let val = (0x10 + p as u8) ^ 0xA0;
            kv_seed[p * page_bytes..(p + 1) * page_bytes].fill(val);
            kv_seed[p * page_bytes] = p as u8;
            kv_seed[(p + 1) * page_bytes - 1] = 0xF0 + p as u8;
        }
        mgr.copy_state_pages_h2d("kv", &[0, 1, 2, 3, 4, 5, 6, 7], &kv_seed).unwrap();
        assert!(kv_region.backing_bytes >= (8 * page_bytes) as u64);
        let kv_hptr = kv_region.backing_host_ptr.expect("kv host backing");
        // SAFETY: `kv_hptr` owns `kv_region.backing_bytes >= kv_seed.len()` writable host bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(kv_seed.as_ptr(), kv_hptr, kv_seed.len());
        }

        // Empty move & self-move are clean no-ops.
        mgr.copy_state_pages_d2d("kv", &[]).unwrap();
        mgr.copy_state_pages_d2d("kv", &[(3, 3)]).unwrap();

        // Sequential chain + non-contiguous moves: 5 -> 2, then 6 -> 5, plus 1 -> 7 and no-op (3, 3).
        mgr.copy_state_pages_d2d("kv", &[(5, 2), (6, 5), (1, 7), (3, 3)]).unwrap();

        let mut kv_after = vec![0u8; 8 * page_bytes];
        mgr.copy_state_pages_d2h("kv", &[0, 1, 2, 3, 4, 5, 6, 7], &mut kv_after).unwrap();
        fn slice_at(buf: &[u8], idx: usize, stride: usize) -> &[u8] {
            &buf[idx * stride..(idx + 1) * stride]
        }
        assert_eq!(slice_at(&kv_after, 0, page_bytes), slice_at(&kv_seed, 0, page_bytes), "untouched page 0");
        assert_eq!(slice_at(&kv_after, 1, page_bytes), slice_at(&kv_seed, 1, page_bytes), "source page 1");
        assert_eq!(slice_at(&kv_after, 2, page_bytes), slice_at(&kv_seed, 5, page_bytes), "page 5 -> 2");
        assert_eq!(slice_at(&kv_after, 3, page_bytes), slice_at(&kv_seed, 3, page_bytes), "self-moved page 3");
        assert_eq!(slice_at(&kv_after, 4, page_bytes), slice_at(&kv_seed, 4, page_bytes), "untouched page 4");
        assert_eq!(slice_at(&kv_after, 5, page_bytes), slice_at(&kv_seed, 6, page_bytes), "chained page 6 -> 5");
        assert_eq!(slice_at(&kv_after, 6, page_bytes), slice_at(&kv_seed, 6, page_bytes), "source page 6");
        assert_eq!(slice_at(&kv_after, 7, page_bytes), slice_at(&kv_seed, 1, page_bytes), "page 1 -> 7");

        // For `PagedTokens`, `host_backing` holds overflow pages `active_pages..active_pages + backing_pages`,
        // NOT a mirror of VRAM pages `0..active_pages` — VRAM-only D2D page copies MUST NOT corrupt it!
        // SAFETY: `kv_hptr` remains valid for `kv_seed.len()` readable bytes.
        let kv_backing_after = unsafe { std::slice::from_raw_parts(kv_hptr, kv_seed.len()) };
        assert_eq!(
            kv_backing_after,
            kv_seed.as_slice(),
            "VRAM-only PagedTokens D2D page copies MUST NOT overwrite DRAM overflow host_backing"
        );

        // 2. Seed `rec` slots 0..5 (4096 B/slot; `PerSeq` allocates `max_seqs + 1` = 5 slots)
        //    and test `copy_state_slices_d2d` slot compaction + touching adjacent slices.
        let slot_bytes = 4096usize;
        let rec_region = *mgr.state("rec").expect("rec state");
        let rec_slots = (rec_region.active_bytes as usize) / slot_bytes;
        assert!(rec_slots >= 5, "expected at least 5 per_seq slots (0..=4), got {rec_slots}");
        let mut rec_seed = vec![0u8; 5 * slot_bytes];
        for s in 0..5usize {
            rec_seed[s * slot_bytes..(s + 1) * slot_bytes].fill(0x30 + s as u8);
            rec_seed[s * slot_bytes + 7] = 0xC0 + s as u8;
        }
        mgr.copy_state_slice_h2d("rec", 0, &rec_seed).unwrap();
        let rec_hptr = rec_region.backing_host_ptr.expect("rec host backing");
        // SAFETY: `rec_hptr` owns `rec_region.backing_bytes >= rec_seed.len()` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(rec_seed.as_ptr(), rec_hptr, rec_seed.len());
        }

        // Move slot 4 -> slot 1, skip self-copy (slot 2 -> slot 2) and zero-len copy.
        mgr.copy_state_slices_d2d(
            "rec",
            &[
                ((4 * slot_bytes) as u64, slot_bytes as u64, slot_bytes as u64),
                ((2 * slot_bytes) as u64, (2 * slot_bytes) as u64, slot_bytes as u64),
                (0, slot_bytes as u64, 0),
            ],
        )
        .unwrap();

        let mut rec_after = vec![0u8; 5 * slot_bytes];
        mgr.copy_state_slice_d2h("rec", 0, &mut rec_after).unwrap();
        assert_eq!(slice_at(&rec_after, 0, slot_bytes), slice_at(&rec_seed, 0, slot_bytes), "untouched slot 0");
        assert_eq!(slice_at(&rec_after, 1, slot_bytes), slice_at(&rec_seed, 4, slot_bytes), "slot 4 -> 1");
        assert_eq!(slice_at(&rec_after, 2, slot_bytes), slice_at(&rec_seed, 2, slot_bytes), "untouched slot 2");
        assert_eq!(slice_at(&rec_after, 3, slot_bytes), slice_at(&rec_seed, 3, slot_bytes), "untouched slot 3");
        assert_eq!(slice_at(&rec_after, 4, slot_bytes), slice_at(&rec_seed, 4, slot_bytes), "source slot 4");

        // SAFETY: `rec_hptr` remains valid for `rec_seed.len()` readable bytes.
        let rec_backing_after = unsafe { std::slice::from_raw_parts(rec_hptr, rec_seed.len()) };
        assert_eq!(rec_backing_after, rec_after.as_slice(), "rec host backing must mirror D2D slice copies");

        // Adjacent touching non-overlapping slices `(0, 256, 256)` and `(256, 0, 256)` must succeed.
        mgr.copy_state_slices_d2d("rec", &[(0, 256, 256)]).unwrap();
        mgr.copy_state_slices_d2d("rec", &[(256, 0, 256)]).unwrap();

        // 3. Fail-closed checks: unknown state, wrong state kind, OOB, overflow, and intra-copy overlap
        //    (verifying NO partial GPU mutation happens when an invalid entry follows a valid entry).
        assert!(matches!(mgr.copy_state_slices_d2d("missing", &[(0, 64, 64)]), Err(MemError::InvalidArgument(_))));
        assert!(matches!(mgr.copy_state_pages_d2d("rec", &[(0, 1)]), Err(MemError::InvalidArgument(_))));

        let rec_active = rec_region.active_bytes;
        assert!(matches!(
            mgr.copy_state_slices_d2d("rec", &[(rec_active - 64, 0, 128)]),
            Err(MemError::InvalidArgument(_))
        ));
        assert!(matches!(
            mgr.copy_state_slices_d2d("rec", &[(0, rec_active - 64, 128)]),
            Err(MemError::InvalidArgument(_))
        ));
        assert!(matches!(mgr.copy_state_slices_d2d("rec", &[(u64::MAX, 0, 64)]), Err(MemError::InvalidArgument(_))));
        assert!(matches!(mgr.copy_state_slices_d2d("rec", &[(0, 128, 256)]), Err(MemError::InvalidArgument(_))));
        assert!(matches!(mgr.copy_state_slices_d2d("rec", &[(128, 0, 256)]), Err(MemError::InvalidArgument(_))));

        let kv_active_pages = (kv_region.active_bytes / page_bytes as u64) as u32;
        let kv_backing_pages = (kv_region.backing_bytes / page_bytes as u64) as u32;
        let kv_total_pages = kv_active_pages + kv_backing_pages;
        assert!(kv_backing_pages >= 8, "expected >= 8 DRAM backing pages, got {kv_backing_pages}");

        // 4. DRAM-backed overflow pages (`active_pages .. active_pages + backing_pages`):
        //    verify mixed VRAM + DRAM H2D, D2H, and D2D (VRAM->Host, Host->VRAM, Host->Host).
        let mixed_pids = [0u32, 3, kv_active_pages, kv_active_pages + 1, kv_active_pages + 5];
        let mut mixed_in = vec![0u8; mixed_pids.len() * page_bytes];
        for (idx, &pid) in mixed_pids.iter().enumerate() {
            mixed_in[idx * page_bytes..(idx + 1) * page_bytes].fill((0x50 + idx as u8) ^ 0x0F);
            mixed_in[idx * page_bytes] = (pid & 0xFF) as u8;
        }
        mgr.copy_state_pages_h2d("kv", &mixed_pids, &mixed_in).unwrap();
        let mut mixed_out = vec![0u8; mixed_in.len()];
        mgr.copy_state_pages_d2h("kv", &mixed_pids, &mut mixed_out).unwrap();
        assert_eq!(mixed_out, mixed_in, "mixed VRAM + DRAM backing H2D/D2H round-trip must match");

        // Mixed D2D + chained Host->VRAM followed by Host->Host overwriting the source host page
        // (verifies stream-0 sync drains pinned HtoD DMA before in-place host copy_within!).
        mgr.copy_state_pages_d2d(
            "kv",
            &[
                (0, kv_active_pages + 2),
                (kv_active_pages + 1, 4),
                (kv_active_pages + 5, kv_active_pages + 1),
                (kv_active_pages + 1, kv_active_pages + 3),
            ],
        )
        .unwrap();
        let check_pids = [kv_active_pages + 2, 4, kv_active_pages + 1, kv_active_pages + 3];
        let mut check_out = vec![0u8; check_pids.len() * page_bytes];
        mgr.copy_state_pages_d2h("kv", &check_pids, &mut check_out).unwrap();
        assert_eq!(slice_at(&check_out, 0, page_bytes), slice_at(&mixed_in, 0, page_bytes), "VRAM->Host copy");
        assert_eq!(slice_at(&check_out, 1, page_bytes), slice_at(&mixed_in, 3, page_bytes), "Host->VRAM copy");
        assert_eq!(slice_at(&check_out, 2, page_bytes), slice_at(&mixed_in, 4, page_bytes), "Host->Host overwrite");
        assert_eq!(slice_at(&check_out, 3, page_bytes), slice_at(&mixed_in, 4, page_bytes), "chained Host->Host copy");

        // OOB past `active_pages + backing_pages` MUST fail closed!
        assert!(matches!(mgr.copy_state_pages_d2d("kv", &[(kv_total_pages, 0)]), Err(MemError::InvalidArgument(_))));
        assert!(matches!(mgr.copy_state_pages_d2d("kv", &[(0, kv_total_pages)]), Err(MemError::InvalidArgument(_))));
        let mut oob_buf = vec![0u8; page_bytes];
        assert!(matches!(
            mgr.copy_state_pages_d2h("kv", &[kv_total_pages], &mut oob_buf),
            Err(MemError::InvalidArgument(_))
        ));
        assert!(matches!(
            mgr.copy_state_pages_h2d("kv", &[kv_total_pages], &oob_buf),
            Err(MemError::InvalidArgument(_))
        ));

        // Upfront validation: valid first copy + overlapping second copy must fail with ZERO mutation!
        let mut slot0_before = vec![0u8; 256];
        mgr.copy_state_slice_d2h("rec", 0, &mut slot0_before).unwrap();
        assert!(matches!(
            mgr.copy_state_slices_d2d("rec", &[(3 * slot_bytes as u64, 0, 256), (0, 128, 256)]),
            Err(MemError::InvalidArgument(_))
        ));
        let mut slot0_after = vec![0u8; 256];
        mgr.copy_state_slice_d2h("rec", 0, &mut slot0_after).unwrap();
        assert_eq!(slot0_after, slot0_before, "failed batch must not partially mutate GPU state");
    }

    #[test]
    fn gpu_parallel_touch_pages_zero_and_multiworker_pin_pool_preserve_integrity() {
        let ctx = Arc::new(CudaContext::new(test_gpu_index()).expect("cuda ctx"));
        // 1. Parallel `touch_pages_zero` (>= 16 MiB threshold) zeroes and pins cleanly.
        let mut big = HostPinnedRegion::alloc_pinned_zeroed(
            Arc::clone(&ctx),
            20 * 1024 * 1024,
            NumaPolicy::GpuLocal,
            ctx.numa_node(),
            None,
        )
        .expect("alloc 20 MiB pinned zeroed");
        assert!(big.is_pinned());
        assert!(big.dev_ptr().is_some_and(|p| p != 0));
        let slice = big.as_slice();
        assert_eq!(slice[0], 0);
        assert_eq!(slice[slice.len() / 2], 0);
        assert_eq!(slice[slice.len() - 1], 0);
        // Verify writable after parallel touch + pin.
        big.as_mut_slice()[12345] = 0x5A;
        assert_eq!(big.as_slice()[12345], 0x5A);

        // 2. Multi-buffer eager + Pin-After-Fill safetensors loading through multi-worker PinThreadGuard.
        let dir = spill_test_dir("multiworker_pin");
        let shard = dir.join("model.safetensors");
        let mut expected: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut tensors_storage: Vec<(String, Vec<u8>)> = Vec::new();
        for idx in 0..6u8 {
            let tname = format!("w_{idx}");
            let mut data = vec![0u8; 64 * 1024];
            for (j, b) in data.iter_mut().enumerate() {
                *b = idx.wrapping_mul(37).wrapping_add((j & 0xFF) as u8);
            }
            expected.insert(tname.clone(), data.clone());
            tensors_storage.push((tname, data));
        }
        let shape = [64 * 1024u64];
        let tensor_refs: Vec<(&str, &str, &[u64], &[u8])> =
            tensors_storage.iter().map(|(n, d)| (n.as_str(), "U8", &shape[..], d.as_slice())).collect();
        write_safetensors_file(&shard, &tensor_refs);

        let sha = "1".repeat(64);
        let manifest_json = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "multiworker-pin-test",
              "arenas": {{
                "vram": {{ "tier": "vram_static" }},
                "hp_paf": {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }},
                "hp_eager": {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }}
              }},
              "buffers": {{
                "w_0": {{ "arena": "hp_paf", "dtype": "u8", "shape": [65536], "kind": "weight", "bind": ["w_0"] }},
                "w_1": {{ "arena": "hp_paf", "dtype": "u8", "shape": [65536], "kind": "weight", "bind": ["w_1"] }},
                "w_2": {{ "arena": "hp_paf", "dtype": "u8", "shape": [65536], "kind": "weight", "bind": ["w_2"] }},
                "w_3": {{ "arena": "hp_paf", "dtype": "u8", "shape": [65536], "kind": "weight", "bind": ["w_3"] }},
                "w_4": {{ "arena": "hp_paf", "dtype": "u8", "shape": [65536], "kind": "weight", "bind": ["w_4"] }},
                "w_5": {{ "arena": "hp_paf", "dtype": "u8", "shape": [65536], "kind": "weight", "bind": ["w_5"] }},
                "ws_0": {{ "arena": "hp_eager", "dtype": "u8", "shape": [65536], "kind": "workspace" }},
                "ws_1": {{ "arena": "hp_eager", "dtype": "u8", "shape": [65536], "kind": "workspace" }},
                "ws_2": {{ "arena": "hp_eager", "dtype": "u8", "shape": [65536], "kind": "workspace" }},
                "out": {{ "arena": "vram", "dtype": "u32", "shape": [1], "kind": "output" }}
              }},
              "modules": {{ "m": {{ "target": "cubin", "source": "m.cubin", "sha256": "{sha}" }} }},
              "ops": {{
                "k": {{
                  "params": [
                    "in buffer<u8>@hp_paf", "in buffer<u8>@hp_paf", "in buffer<u8>@hp_paf",
                    "in buffer<u8>@hp_paf", "in buffer<u8>@hp_paf", "in buffer<u8>@hp_paf",
                    "inout buffer<u8>@hp_eager", "inout buffer<u8>@hp_eager", "inout buffer<u8>@hp_eager",
                    "out buffer<u32>@vram"
                  ],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "p": {{ "init": true, "calls": [{{ "op": "k", "args": [
                  {{ "buf": "w_0" }}, {{ "buf": "w_1" }}, {{ "buf": "w_2" }},
                  {{ "buf": "w_3" }}, {{ "buf": "w_4" }}, {{ "buf": "w_5" }},
                  {{ "buf": "ws_0" }}, {{ "buf": "ws_1" }}, {{ "buf": "ws_2" }},
                  {{ "buf": "out" }}
                ] }}] }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .expect("allocate multiworker pin test");
        for ws in ["ws_0", "ws_1", "ws_2"] {
            let addr = mgr.buffer(ws).expect("eager ws");
            assert_ne!(addr.dev_ptr, 0, "eager buffer `{ws}` must be pinned by worker pool");
        }
        let stats = mgr.load_weights(&verified, &dir).expect("load weights");
        assert_eq!(stats.buffers_loaded, 6);
        for (name, exp) in &expected {
            let addr = mgr.buffer(name).expect("weight addr");
            assert_ne!(addr.dev_ptr, 0, "weight `{name}` must be pinned by worker pool");
            let mut got = vec![0u8; exp.len()];
            mgr.copy_from_buffer(name, &mut got).unwrap();
            assert_eq!(&got, exp, "weight `{name}` bytes mismatch");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipelined_pinned_bounce_state_slice_and_pages_roundtrip_and_batched_vmm_grow() {
        // Exercises BOTH:
        // 1. Batched `VramVmmPool::grow_to` across multiple 2 MiB chunks (`2 MiB -> 10 MiB`), and
        // 2. Double-buffered `PinnedTransferBounce` D2H/H2D across non-aligned multi-chunk spans
        //    (`> 2 × 2 MiB` chunk size) for `copy_state_slice_{h2d,d2h}` and `copy_state_pages_{h2d,d2h}`.
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-pipelined-bounce",
          "arenas": {
            "vram":    { "tier": "vram_static" },
            "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 2 }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 131072,
              "page_tokens": 16,
              "min_pages": 1,
              "initial_pages": 1,
              "max_pages": 8
            },
            "rec_state": {
              "arena": "elastic",
              "kind": "per_seq",
              "bytes_per_seq": 6291456,
              "initial_seqs": 1,
              "max_seqs": 2
            }
          },
          "buffers": {
            "out": { "arena": "vram", "kind": "output", "dtype": "u32", "shape": [1] }
          },
          "modules": {
            "m": {
              "target": "cubin",
              "source": "m.cubin",
              "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
            }
          },
          "ops": {
            "k": {
              "params": ["out buffer<u32>@vram", "inout state@elastic", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": {
              "init": true,
              "calls": [{ "op": "k", "args": [{ "buf": "out" }, { "state": "kv_cache" }, { "state": "rec_state" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mut mgr =
            MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, MemConfig::default(), &BTreeMap::new(), None)
                .expect("allocate pipelined bounce test");

        // Grow `kv_cache` across 4 × 2 MiB chunks (`2 MiB -> 10 MiB` = 5 pages) and verify newly
        // mapped chunks are deterministically zeroed!
        let grown = mgr.set_state_active_bytes("kv_cache", 10 * 1024 * 1024).expect("grow kv_cache 2 -> 10 MiB");
        assert_eq!(grown, 10 * 1024 * 1024);
        let mut zero_check = vec![0xFFu8; 6 * 1024 * 1024];
        mgr.copy_state_pages_d2h("kv_cache", &[2, 3, 4], &mut zero_check).expect("d2h freshly grown pages");
        assert!(zero_check.iter().all(|&b| b == 0), "batched VMM grow_to must zero all newly mapped chunks");

        // Roundtrip non-chunk-aligned `5 MiB + 137 B` slice on `rec_state` (exercises 3 double-buffered
        // 2 MiB chunks + trailing remainder on BOTH H2D and D2H!).
        let slice_len = 5 * 1024 * 1024 + 137;
        let src_slice: Vec<u8> =
            (0usize..slice_len).map(|i| ((i.wrapping_mul(131) ^ (i >> 7) ^ 0x5A) & 0xFF) as u8).collect();
        mgr.copy_state_slice_h2d("rec_state", 6 * 1024 * 1024 + 64, &src_slice).expect("pipelined slice h2d");
        let mut dst_slice = vec![0u8; slice_len];
        mgr.copy_state_slice_d2h("rec_state", 6 * 1024 * 1024 + 64, &mut dst_slice).expect("pipelined slice d2h");
        assert_eq!(dst_slice, src_slice, "pipelined state slice H2D/D2H roundtrip mismatch");

        // Roundtrip mixed discontiguous + contiguous multi-chunk KV pages (`[0, 1, 2]` = 6 MiB run,
        // then `[4]` = 2 MiB run) through `copy_state_pages_{h2d,d2h}`.
        let pages = [0u32, 1, 2, 4];
        let total_page_bytes = pages.len() * 2 * 1024 * 1024;
        let src_pages: Vec<u8> =
            (0usize..total_page_bytes).map(|i| ((i.wrapping_mul(37) ^ (i >> 11) ^ 0xC3) & 0xFF) as u8).collect();
        mgr.copy_state_pages_h2d("kv_cache", &pages, &src_pages).expect("pipelined pages h2d");
        let mut dst_pages = vec![0u8; total_page_bytes];
        mgr.copy_state_pages_d2h("kv_cache", &pages, &mut dst_pages).expect("pipelined pages d2h");
        assert_eq!(dst_pages, src_pages, "pipelined state pages H2D/D2H roundtrip mismatch");
    }

    #[test]
    fn gpu_segmented_file_mmap_and_direct_odirect_multishard_and_unaligned_eof() {
        let dir = spill_test_dir("seg_mmap_odirect");
        let st_dir = dir.join("st");
        let spill_dir = dir.join("spill");
        fs::create_dir_all(&st_dir).unwrap();
        fs::create_dir_all(&spill_dir).unwrap();

        // Build 3 distinct `.safetensors` shard files with deliberately NON-4096-multiple file
        // sizes (5 tensors total across 3 shards) so we exercise:
        // - multi-shard `SegmentedFileMmap` (1 VMA per shard, 0 anonymous RSS),
        // - cross-shard / cross-segment row gathers,
        // - direct `O_DIRECT` (`SegmentedNvmeBacking`) on unaligned headers AND unaligned EOF tails
        //   across `io_uring`, Linux AIO, and `pread`!
        let s0_a: Vec<u8> = (0..2560usize).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
        let s0_b: Vec<u8> = (0..1792usize).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
        let s1_a: Vec<u8> = (0..3072usize).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let s1_b: Vec<u8> = (0..1280usize).map(|i| ((i * 17 + 9) & 0xFF) as u8).collect();
        let s2_a: Vec<u8> = (0..1536usize).map(|i| ((i * 19 + 15) & 0xFF) as u8).collect();
        let total_tbl_bytes = s0_a.len() + s0_b.len() + s1_a.len() + s1_b.len() + s2_a.len(); // 10,240 B = 40 rows * 256 B
        let mut full_tbl = Vec::with_capacity(total_tbl_bytes);
        full_tbl.extend_from_slice(&s0_a);
        full_tbl.extend_from_slice(&s0_b);
        full_tbl.extend_from_slice(&s1_a);
        full_tbl.extend_from_slice(&s1_b);
        full_tbl.extend_from_slice(&s2_a);

        // Non-gather multi-tensor weight (consumed by a program call -> MUST NOT use SegmentedFileMmap!)
        let prog_a: Vec<u8> = (0..1024usize).map(|i| ((i * 23 + 2) & 0xFF) as u8).collect();
        let prog_b: Vec<u8> = (0..1024usize).map(|i| ((i * 29 + 4) & 0xFF) as u8).collect();

        write_safetensors_file(
            &st_dir.join("model-00001-of-00003.safetensors"),
            &[("t0", "U8", &[s0_a.len() as u64], &s0_a), ("t1", "U8", &[s0_b.len() as u64], &s0_b)],
        );
        write_safetensors_file(
            &st_dir.join("model-00002-of-00003.safetensors"),
            &[
                ("t2", "U8", &[s1_a.len() as u64], &s1_a),
                ("t3", "U8", &[s1_b.len() as u64], &s1_b),
                ("pa", "U8", &[prog_a.len() as u64], &prog_a),
            ],
        );
        write_safetensors_file(
            &st_dir.join("model-00003-of-00003.safetensors"),
            &[("t4", "U8", &[s2_a.len() as u64], &s2_a), ("pb", "U8", &[prog_b.len() as u64], &prog_b)],
        );
        // Verify shard files genuinely have non-4096-multiple lengths (unaligned EOF tail test!).
        assert_ne!(fs::metadata(st_dir.join("model-00003-of-00003.safetensors")).unwrap().len() % 4096, 0);

        let make_manifest = |tbl_arena: &str, io_engine: &str| {
            let overflow_field = if tbl_arena == "ple_ram" { r#", "overflow_arena": "ssd_ro""# } else { "" };
            format!(
                r#"{{
              "schema_version": "edge-1",
              "model": "test-seg-gather",
              "arenas": {{
                "ple_ram":  {{ "tier": "host_pinned", "numa": "any", "pin_strategy": "none", "respect_ram_budget": true }},
                "ssd_ro":   {{ "tier": "nvme_direct", "io_engine": "{io_engine}", "align_bytes": 4096 }},
                "mailbox":  {{ "tier": "host_mapped", "numa": "gpu_local", "coherent": true }}
              }},
              "buffers": {{
                "w.gather_tbl": {{
                  "arena": "{tbl_arena}"{overflow_field}, "dtype": "u8", "shape": [{total_tbl_bytes}], "align": 4096,
                  "kind": "weight", "bind": ["t0", "t1", "t2", "t3", "t4"]
                }},
                "w.prog_multi": {{
                  "arena": "ple_ram", "dtype": "u8", "shape": [2048],
                  "kind": "weight", "bind": ["pa", "pb"]
                }},
                "ram.stg": {{ "arena": "ple_ram", "dtype": "u8", "shape": [4096], "align": 4096, "kind": "workspace" }},
                "mb.req":  {{ "arena": "mailbox", "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }},
                "mb.done": {{ "arena": "mailbox", "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }},
                "mb.ids":  {{ "arena": "mailbox", "dtype": "i64", "shape": [8], "align": 64, "kind": "input", "fill": "ngram_ids" }}
              }},
              "modules": {{
                "c": {{ "target": "cpu_cabi", "source": "c.so", "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }}
              }},
              "ops": {{
                "ring": {{ "params": ["out buffer<u32>@mailbox"], "impl": {{ "launches": [{{ "entry": "memop:write_u32", "args": [{{ "param": 0 }}, {{ "u32": 1 }}] }}] }} }},
                "wait": {{ "params": ["in buffer<u32>@mailbox"], "impl": {{ "launches": [{{ "entry": "memop:wait_u32_ge", "args": [{{ "param": 0 }}, {{ "u32": 1 }}] }}] }} }},
                "use_w": {{ "params": ["in buffer<u8>@ple_ram"], "impl": {{ "launches": [{{ "module": "c", "entry": "c", "params": ["bytes<8>"], "args": [{{ "pack": {{ "size": 8, "fields": [{{ "at": 0, "param": 0 }}] }} }}] }}] }} }}
              }},
              "workers": {{
                "nv": {{
                  "device": "nvme",
                  "watch":  {{ "buf": "mb.req", "mode": "monotonic_u32" }},
                  "reads":  ["w.gather_tbl", "mb.ids"],
                  "writes": ["ram.stg"],
                  "op":     "extern:nvme_gather_fixed",
                  "args":   [{{ "buf": "w.gather_tbl" }}, {{ "buf": "mb.ids" }}, {{ "buf": "ram.stg" }}, {{ "watch_value": true }}],
                  "signal": {{ "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }}
                }}
              }},
              "programs": {{
                "p": {{
                  "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                  "active_workers": ["nv"],
                  "calls": [
                    {{ "op": "ring", "triggers_worker": "nv", "bypass_signals": ["mb.done"], "args": [{{ "buf": "mb.req" }}] }},
                    {{ "op": "wait", "args": [{{ "buf": "mb.done" }}] }},
                    {{ "op": "use_w", "args": [{{ "buf": "w.prog_multi" }}] }}
                  ]
                }}
              }}
            }}"#
            )
        };

        let gpu = test_gpu_index();

        // Offsets covering: start of shard 0, straddling shard0->shard1 (4352), straddling
        // shard1->shard2 (8704), and very tail of shard 2 (unaligned EOF!).
        let test_offs: [u64; 5] = [0, 2432, 4224, 8576, (total_tbl_bytes - 256) as u64];

        // Case A: RAM `pin_strategy: "none"` -> `SegmentedFileMmap` (3 shards, 0 B anon RSS for table).
        {
            let m = Manifest::from_json_str(&make_manifest("ple_ram", "auto")).unwrap();
            let v = verify(&m, None).unwrap();
            let mut mgr =
                MemoryManager::allocate_on_gpu(gpu, &v, MemConfig::default(), &BTreeMap::new(), None).unwrap();
            mgr.load_weights(&v, &st_dir).unwrap();

            let seg = mgr.segmented_file_mmap("w.gather_tbl").expect("gather-only table must use SegmentedFileMmap");
            assert_eq!(seg.shard_count(), 3, "must map each unique shard file exactly once");
            assert!(mgr.buffer("w.gather_tbl").unwrap().host_ptr.is_none());
            // Non-gather multi-tensor weight MUST keep a contiguous `host_ptr` (NOT segmented!).
            assert!(mgr.segmented_file_mmap("w.prog_multi").is_none());
            assert!(mgr.buffer("w.prog_multi").unwrap().host_ptr.is_some());
            let bd = mgr.tier_bytes_breakdown();
            assert_eq!(bd.host_file_mmap, total_tbl_bytes as u64);

            let mut dst = vec![0u8; test_offs.len() * 256];
            // SAFETY: `dst` owns `test_offs.len() * 256` writable bytes.
            let gstats =
                unsafe { mgr.nvme_gather_fixed("w.gather_tbl", &test_offs, 256, dst.as_mut_ptr(), None) }.unwrap();
            assert_eq!(gstats.rows_requested, test_offs.len());
            assert_eq!(gstats.bytes_read_odirect, 0);
            for (i, &off) in test_offs.iter().enumerate() {
                let s = off as usize;
                assert_eq!(&dst[i * 256..(i + 1) * 256], &full_tbl[s..s + 256], "mmap mismatch at off={off}");
            }
            // Full cross-shard `copy_range_from_buffer` check + OOB fail-closed check.
            let mut all_back = vec![0u8; total_tbl_bytes];
            mgr.copy_range_from_buffer("w.gather_tbl", 0, &mut all_back).unwrap();
            assert_eq!(all_back, full_tbl);
            assert!(mgr.copy_range_from_buffer("w.gather_tbl", (total_tbl_bytes - 10) as u64, &mut [0u8; 16]).is_err());

            // Explicit tight `--ram-budget` on a `PinStrategy::None` weight WITH `overflow_arena`
            // MUST honor the budget by spilling to zero-copy `SegmentedNvmeBacking` (`O_DIRECT`,
            // 0 temp files, 0 Page Cache) rather than bypassing `--ram-budget`!
            // 12 KiB fits mandatory `mailbox (4 KiB) + ram.stg (4 KiB) + w.prog_multi (2 KiB)`
            // while forcing `w.gather_tbl` (`total_tbl_bytes` > 12 KiB) to overflow to `ssd_ro`.
            let tight_budget = MemConfig { ram_budget_bytes: 12_288, ..MemConfig::default() };
            let mut mgr_ov = MemoryManager::allocate_on_gpu(gpu, &v, tight_budget, &BTreeMap::new(), None).unwrap();
            mgr_ov.set_nvme_spill_dir(&spill_dir);
            assert!(mgr_ov.is_overflowed("w.gather_tbl"), "tight --ram-budget must overflow overflow_arena weight");
            mgr_ov.load_weights(&v, &st_dir).unwrap();
            assert!(
                mgr_ov.segmented_nvme_backing("w.gather_tbl").is_some(),
                "overflowed gather weight must use zero-copy SegmentedNvmeBacking"
            );
            assert_eq!(fs::read_dir(&spill_dir).unwrap().count(), 0, "0 temp files on budgeted overflow");
            let mut ov_dst = vec![0u8; test_offs.len() * 256];
            // SAFETY: `ov_dst` owns `test_offs.len() * 256` writable bytes.
            let ov_stats =
                unsafe { mgr_ov.nvme_gather_fixed("w.gather_tbl", &test_offs, 256, ov_dst.as_mut_ptr(), None) }
                    .unwrap();
            assert!(ov_stats.bytes_read_odirect > 0);
            for (i, &off) in test_offs.iter().enumerate() {
                let s = off as usize;
                assert_eq!(&ov_dst[i * 256..(i + 1) * 256], &full_tbl[s..s + 256]);
            }
        }

        // Case B: Direct `nvme_direct` (`SegmentedNvmeBacking`) across `io_uring`, `aio`, and `pread`
        // with 0 temp files created in `spill_dir` and unaligned EOF tail reads!
        for io_eng in ["io_uring", "aio", "pread"] {
            let m = Manifest::from_json_str(&make_manifest("ssd_ro", io_eng)).unwrap();
            let v = verify(&m, None).unwrap();
            let mut mgr = match MemoryManager::allocate_on_gpu(gpu, &v, MemConfig::default(), &BTreeMap::new(), None) {
                Ok(m) => m,
                Err(_) if io_eng != "pread" => continue, // skip io_uring/aio if kernel disables syscall
                Err(e) => panic!("allocate failed for {io_eng}: {e}"),
            };
            mgr.set_nvme_spill_dir(&spill_dir);
            mgr.load_weights(&v, &st_dir).unwrap();

            let seg = mgr
                .segmented_nvme_backing("w.gather_tbl")
                .expect("nvme_direct raw safetensors must use zero-copy SegmentedNvmeBacking");
            assert_eq!(seg.shard_count(), 3);
            assert_eq!(fs::read_dir(&spill_dir).unwrap().count(), 0, "0 temp files on {io_eng}");

            let mut dst = vec![0u8; test_offs.len() * 256];
            // SAFETY: `dst` owns `test_offs.len() * 256` writable bytes.
            let gstats =
                unsafe { mgr.nvme_gather_fixed("w.gather_tbl", &test_offs, 256, dst.as_mut_ptr(), None) }.unwrap();
            assert!(!gstats.cancelled);
            assert!(gstats.bytes_read_odirect > 0);
            for (i, &off) in test_offs.iter().enumerate() {
                let s = off as usize;
                assert_eq!(&dst[i * 256..(i + 1) * 256], &full_tbl[s..s + 256], "{io_eng} mismatch at off={off}");
            }
            let mut all_back = vec![0u8; total_tbl_bytes];
            mgr.copy_range_from_buffer("w.gather_tbl", 0, &mut all_back).unwrap();
            assert_eq!(all_back, full_tbl, "copy_range_from_buffer mismatch on {io_eng}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_staged_derive_deferred_weights_and_filtered_loading() {
        let dir = spill_test_dir("staged_derive_filter");
        let st_dir = dir.join("st");
        fs::create_dir_all(&st_dir).unwrap();

        let src_bytes: Vec<u8> = (0..4096usize).map(|i| ((i * 5 + 3) & 0xFF) as u8).collect();
        let used_bytes: Vec<u8> = (0..4096usize).map(|i| ((i * 9 + 7) & 0xFF) as u8).collect();
        let def_bytes: Vec<u8> = (0..8192usize).map(|i| ((i * 13 + 11) & 0xFF) as u8).collect();
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[
                ("src.w", "U8", &[4096], &src_bytes),
                ("used.w", "U8", &[4096], &used_bytes),
                ("def.w", "U8", &[8192], &def_bytes),
            ],
        );

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-staged-derive",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pin":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" },
            "ram_none": { "tier": "host_pinned", "numa": "any",       "pin_strategy": "none" }
          },
          "buffers": {
            "src.in":       { "arena": "ram_pin",  "dtype": "u8", "shape": [4096], "kind": "source", "bind": ["src.w"] },
            "w.derive_dep": { "arena": "ram_pin",  "dtype": "u8", "shape": [4096], "kind": "weight", "bind": ["used.w"] },
            "w.deferred":   { "arena": "ram_pin",  "dtype": "u8", "shape": [8192], "kind": "weight", "bind": ["def.w"] },
            "w.ro_mmap":    { "arena": "ram_none", "dtype": "u8", "shape": [4096], "kind": "weight", "bind": ["used.w"] },
            "w.derived":    { "arena": "vram",     "dtype": "u8", "shape": [4096], "kind": "weight" },
            "vram.out":     { "arena": "vram",     "dtype": "u8", "shape": [8192], "kind": "output" }
          },
          "modules": {
            "c": { "target": "cpu_cabi", "source": "c.so", "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "cp": {
              "params": ["in buffer<u8>@ram_pin", "out buffer<u8>@vram"],
              "impl": { "launches": [{ "entry": "extern:dma_gather_2d" }] }
            },
            "use_ro": {
              "params": ["in buffer<u8>@ram_none"],
              "impl": { "launches": [{ "module": "c", "entry": "c", "params": ["bytes<8>"], "args": [{ "pack": { "size": 8, "fields": [{ "at": 0, "param": 0 }] } }] }] }
            }
          },
          "programs": {
            "derive_weights": {
              "derive": true,
              "calls": [
                { "op": "cp", "args": [{ "buf": "src.in" }, { "buf": "w.derived" }] },
                { "op": "cp", "args": [{ "buf": "w.derive_dep" }, { "buf": "w.derived" }] }
              ]
            },
            "run_step": {
              "calls": [
                { "op": "cp", "args": [{ "buf": "w.deferred" }, { "buf": "vram.out" }] },
                { "op": "use_ro", "args": [{ "buf": "w.ro_mmap" }] }
              ]
            }
          }
        }"#;

        let m = Manifest::from_json_str(manifest_json).unwrap();
        let v = verify(&m, None).unwrap();
        let deferred = plan_staged_derive_deferred_weights(&m);
        assert_eq!(
            deferred,
            std::collections::BTreeSet::from(["w.deferred".to_string()]),
            "must defer ONLY independent PinAfterFill host weights"
        );

        let gpu = test_gpu_index();
        let mut mgr = MemoryManager::allocate_on_gpu(gpu, &v, MemConfig::default(), &BTreeMap::new(), None).unwrap();
        let load_opts = LoadOptions {
            pin_mode: PinMode::PinAfterFill,
            pre_evict_page_cache: false,
            num_threads: Some(2),
            manifest_sha256: None,
        };
        // Phase 1: exclude `w.deferred` -> `src.in` & `w.derive_dep` loaded + pinned; `w.deferred` stays unpinned!
        let ws1 = mgr
            .load_weights_hybrid_filtered(
                &v,
                &st_dir,
                &[],
                None,
                load_opts.clone(),
                None,
                WeightLoadFilter::Exclude(&deferred),
            )
            .unwrap();
        mgr.pin_host_pinned_excluding(&deferred).unwrap();
        assert_ne!(mgr.buffer("src.in").unwrap().dev_ptr, 0, "Phase 1 must load and pin Source");
        assert_ne!(mgr.buffer("w.derive_dep").unwrap().dev_ptr, 0, "Phase 1 must load derive dependency");
        assert_eq!(mgr.buffer("w.deferred").unwrap().dev_ptr, 0, "Phase 1 must keep deferred weight unpinned");
        assert_eq!(ws1.buffers_loaded, 3);

        // Release `Source` buffers BEFORE Phase 2 loads `w.deferred`!
        let freed = mgr.release_source_buffers().unwrap();
        assert_eq!(freed, 4096);
        assert!(mgr.buffer("src.in").is_none());

        // Phase 2: load ONLY `w.deferred` and pin!
        let ws2 = mgr
            .load_weights_hybrid_filtered(&v, &st_dir, &[], None, load_opts, None, WeightLoadFilter::Only(&deferred))
            .unwrap();
        mgr.pin_all_host_pinned().unwrap();
        assert_eq!(ws2.buffers_loaded, 1);
        assert_ne!(mgr.buffer("w.deferred").unwrap().dev_ptr, 0, "Phase 2 must load and pin deferred weight");
        let mut got = vec![0u8; 8192];
        mgr.copy_range_from_buffer("w.deferred", 0, &mut got).unwrap();
        assert_eq!(got, def_bytes);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_safetensors_coalesced_batch_scatter_reordered_duplicate_and_strided() {
        let dir = spill_test_dir("st_batch_scatter");
        let s0_path = dir.join("model-00001-of-00002.safetensors");
        let s1_path = dir.join("model-00002-of-00002.safetensors");

        // Shard 0 stores [down0, gate0, up0, down1, gate1, up1] contiguously on disk (32 KiB each),
        // mimicking MoE safetensors shards where destination binds reorder to [gate, up, down]!
        let mk = |tag: u8, len: usize| -> Vec<u8> {
            (0..len).map(|i| tag.wrapping_mul(31).wrapping_add((i & 0xFF) as u8)).collect()
        };
        let down0 = mk(1, 32_768);
        let gate0 = mk(2, 32_768);
        let up0 = mk(3, 32_768);
        let down1 = mk(4, 32_768);
        let gate1 = mk(5, 32_768);
        let up1 = mk(6, 32_768);
        let s1_a = mk(7, 16_384);
        let s1_b = mk(8, 16_384);
        let s1_2d = mk(9, 4 * 64); // 4 rows x 64 bytes

        let sh32 = [32_768u64];
        let sh16 = [16_384u64];
        let sh2d = [4u64, 64u64];
        write_safetensors_file(
            &s0_path,
            &[
                ("down0", "U8", &sh32, &down0),
                ("gate0", "U8", &sh32, &gate0),
                ("up0", "U8", &sh32, &up0),
                ("down1", "U8", &sh32, &down1),
                ("gate1", "U8", &sh32, &gate1),
                ("up1", "U8", &sh32, &up1),
            ],
        );
        write_safetensors_file(
            &s1_path,
            &[("s1_a", "U8", &sh16, &s1_a), ("s1_b", "U8", &sh16, &s1_b), ("s1_2d", "U8", &sh2d, &s1_2d)],
        );
        let index_json = r#"{
          "weight_map": {
            "down0": "model-00001-of-00002.safetensors",
            "gate0": "model-00001-of-00002.safetensors",
            "up0":   "model-00001-of-00002.safetensors",
            "down1": "model-00001-of-00002.safetensors",
            "gate1": "model-00001-of-00002.safetensors",
            "up1":   "model-00001-of-00002.safetensors",
            "s1_a":  "model-00002-of-00002.safetensors",
            "s1_b":  "model-00002-of-00002.safetensors",
            "s1_2d": "model-00002-of-00002.safetensors"
          }
        }"#;
        fs::write(dir.join("model.safetensors.index.json"), index_json).unwrap();

        let idx = SafetensorsIndex::open(&dir).unwrap();
        let meta = |name: &str| idx.get(name).unwrap();
        let mk_contig = |name: &str, dst_off: u64| -> CopyOp {
            let m = meta(name);
            CopyOp {
                shard_idx: m.shard_idx,
                src_file_offset: m.file_offset,
                dst_offset: dst_off,
                row_bytes: m.byte_len,
                rows: 1,
                src_pitch: m.byte_len,
                dst_pitch: m.byte_len,
            }
        };

        // Destination layout exercises all 4 paths simultaneously:
        // - Reordered disk-contiguous batch scatter: [gate0, up0, down0, gate1, up1, down1] (192 KiB)
        // - Adjacent `(src && dst)` zero-copy merged direct run: [s1_a, s1_b] (32 KiB)
        // - Duplicate source tensor bound to a second disjoint dst offset: [gate0 again] (32 KiB)
        // - 2D strided copy (`src_pitch = 64, dst_pitch = 128, rows = 4, row_bytes = 32`) (512 B)
        let m2d = meta("s1_2d");
        let strided_base = 256 * 1024u64;
        let copies = vec![
            mk_contig("gate0", 0),
            mk_contig("up0", 32_768),
            mk_contig("down0", 65_536),
            mk_contig("gate1", 98_304),
            mk_contig("up1", 131_072),
            mk_contig("down1", 163_840),
            mk_contig("s1_a", 196_608),
            mk_contig("s1_b", 212_992),
            mk_contig("gate0", 229_376),
            CopyOp {
                shard_idx: m2d.shard_idx,
                src_file_offset: m2d.file_offset,
                dst_offset: strided_base,
                row_bytes: 32,
                rows: 4,
                src_pitch: 64,
                dst_pitch: 128,
            },
        ];

        let mut dst = vec![0xEEu8; (strided_base as usize) + 512];
        idx.load_into_slice(&copies, &mut dst, 4).unwrap();

        assert_eq!(&dst[0..32_768], gate0.as_slice());
        assert_eq!(&dst[32_768..65_536], up0.as_slice());
        assert_eq!(&dst[65_536..98_304], down0.as_slice());
        assert_eq!(&dst[98_304..131_072], gate1.as_slice());
        assert_eq!(&dst[131_072..163_840], up1.as_slice());
        assert_eq!(&dst[163_840..196_608], down1.as_slice());
        assert_eq!(&dst[196_608..212_992], s1_a.as_slice());
        assert_eq!(&dst[212_992..229_376], s1_b.as_slice());
        assert_eq!(&dst[229_376..262_144], gate0.as_slice());
        for r in 0..4usize {
            let d0 = (strided_base as usize) + r * 128;
            let s0 = r * 64;
            assert_eq!(&dst[d0..d0 + 32], &s1_2d[s0..s0 + 32]);
            assert!(dst[d0 + 32..d0 + 128].iter().all(|&b| b == 0xEE));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_uma_folded_pin_after_fill_zeroes_once_and_uses_host_memcpy_fast_path() {
        let ctx = CudaContext::new(test_gpu_index()).expect("open test GPU");
        let buf = VramBuffer::alloc_uma_folded_zeroed(Arc::clone(&ctx), 256 * 1024, 4096).expect("alloc uma folded");
        assert!(buf.is_uma_folded());
        assert!(buf.host_ptr().is_some());
        assert_ne!(buf.dev_ptr(), 0);
        assert_eq!(buf.dev_ptr() % 4096, 0);

        // Freshly allocated UMA-folded buffer must already be zeroed in a single pass.
        let mut readback = vec![0xAAu8; 4096];
        buf.copy_to_host(0, &mut readback).unwrap();
        assert!(readback.iter().all(|&b| b == 0), "UMA-folded buffer must start zeroed");

        // `copy_from_host` must take the direct host memcpy fast path and roundtrip via `copy_to_host`.
        let pat: Vec<u8> = (0..4096usize).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        buf.copy_from_host(8192, &pat).unwrap();
        buf.copy_to_host(8192, &mut readback).unwrap();
        assert_eq!(readback, pat);
    }

    #[test]
    fn gpu_pass_a_uses_arena_chunk_mib_and_skips_zero_on_grow_for_byte_pools() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "vmm_chunk_and_zero_on_grow_test",
          "vars": {
            "S": { "max": 4, "role": "num_seqs" },
            "T": { "max": 64, "role": "total_tokens" }
          },
          "arenas": {
            "elastic": { "tier": "vram_vmm", "chunk_mib": 4, "min_mib": 4 }
          },
          "states": {
            "kv": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 131072,
              "page_tokens": 16,
              "min_pages": 1,
              "initial_pages": 2,
              "max_pages": 4
            },
            "expert_cache": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 4194304,
              "max_bytes": 8388608
            }
          },
          "buffers": {},
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "k": {
              "params": ["inout state@elastic", "inout state@elastic"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": ["S", "T", 1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "state": "kv" }, { "state": "expert_cache" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(manifest_json).unwrap();
        let verified = verify(&m, None).unwrap();
        let mgr = MemoryManager::allocate_on_gpu(
            test_gpu_index(),
            &verified,
            MemConfig::default(),
            &BTreeMap::new(),
            Some(4 * 1024 * 1024),
        )
        .unwrap();

        assert_eq!(mgr.state_vmm_chunk_bytes("kv"), Some(4 * 1024 * 1024), "Pass A must honor arena chunk_mib");
        assert_eq!(mgr.state_vmm_zero_on_grow("kv"), Some(true), "PagedTokens keeps deterministic zero_on_grow");
        assert_eq!(
            mgr.state_vmm_zero_on_grow("expert_cache"),
            Some(false),
            "BytePool caches skip cuMemsetD8_v2 + null-stream sync on grow"
        );
    }
}
