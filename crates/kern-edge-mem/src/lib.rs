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
    HostMappedArena, HostPinnedRegion, MappedRegion, PinMode, RamBudgetGuard, RamBudgetLedger, VramBuffer, VramVmmPool,
};
pub use cuda_driver::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUmodule, CUresult,
    CUstream, CudaContext, CudaDriver, CUDA_KERNEL_NODE_PARAMS, CUDA_MEMCPY2D, CUDA_SUCCESS,
};
pub use kew::{
    canonical_manifest_sha256, pack_kew, pack_kew_from_memory, pack_kew_selective, KewReader, PackMode,
    DEFAULT_MAX_SHARD_BYTES,
};
pub use manager::{BufferAddr, LoadOptions, MemoryManager, StateRegion, WeightLoadStats};
pub use numa::{
    advise_hugepage, detect_gpu_numa_node, detect_numa_topology, fadvise_dontneed, mbind_pages,
    numa_node_physical_cores, numa_nodes_by_distance, parse_byte_size, parse_cpulist, physical_cores_from_cpus,
    pin_current_thread_to_cpu, probe_cpu_isa, probe_host_ram, probe_pcie_link, query_page_numa_node, read_exact_at,
    read_proc_mem_status, DynLib, HostRamInfo, NumaBindTarget, NumaTopology, PcieLinkInfo, ProcMemStatus,
};
pub use nvme::{
    restore_aligned_buf, restore_region_odirect, spill_aligned_buf, spill_region_odirect, AlignedBuf, DirectFile,
    NvmeBacking, NvmeDirectEngine, NvmeGatherStats, SPILL_CHUNK_BYTES,
};
pub use safetensors::{CopyOp, SafetensorsIndex, TensorMeta};

use kern_edge_manifest::ArenaTier;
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
    use kern_edge_manifest::{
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
        std::env::var("KERN_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
    }

    fn spill_test_dir(tag: &str) -> PathBuf {
        let root = std::env::var_os("KERN_EDGE_SPILL_DIR")
            .map(PathBuf::from)
            .filter(|p| fs::create_dir_all(p).is_ok())
            .unwrap_or_else(|| std::env::temp_dir().join("kern-edge-spill-test"));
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
        let zero_inter_spec: kern_edge_manifest::BufferSpec = serde_json::from_str(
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
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 2097152, "shrink_tail_first": true }
          },
          "buffers": {
            "w_dense":     { "arena": "vram",     "dtype": "bf16",    "shape": [16, 16], "kind": "weight", "bind": ["dense.w"] },
            "ram.experts": { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [2, 512], "kind": "weight",
                             "bind": ["e0.gate", "e0.up", "e1.gate", "e1.up"], "overflow_arena": "ssd_ro" },
            "mb.ready":    { "arena": "mailbox",  "dtype": "u64",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":     { "arena": "mailbox",  "dtype": "u64",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd" }
          },
          "ops": {
            "noop": {
              "params": ["in buffer<bf16>@vram", "in buffer<fp8e4m3>@ram_pool", "inout state@elastic",
                         "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "init_p": {
              "init": true,
              "calls": [{ "op": "noop", "args": [
                { "buf": "w_dense" }, { "buf": "ram.experts" }, { "state": "expert_cache" },
                { "buf": "mb.ready" }, { "buf": "mb.done" }
              ]}]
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
        let expected_fp = kern_edge_manifest::kew_weights_fingerprint(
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

        // 3. Test `--ram-budget` overflow routing (budget = 512B < 1024B ram.experts WITH overflow_arena)
        let overflow_cfg = MemConfig { ram_budget_bytes: 512, ..MemConfig::default() };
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
        assert_eq!(mgr.state_vmm_chunk_bytes("kv_cache"), Some(gran));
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
        let Ok(ckpt_env) = std::env::var("KERN_EDGE_TEST_WEIGHTS") else {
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
        let slice_spec: kern_edge_manifest::BufferSpec = serde_json::from_str(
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
        let inter_spec: kern_edge_manifest::BufferSpec = serde_json::from_str(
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

        // 3. Raw `u8` container concatenating U8 (16B) + F32 (8B) = 24B
        let raw_spec: kern_edge_manifest::BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [24], "kind": "weight",
                "bind": ["a", "s"]
            }"#,
        )
        .unwrap();
        let rcopies = idx.plan_buffer_copies("raw_b", &raw_spec, 24).unwrap();
        let mut rout = vec![0u8; 24];
        idx.load_into_slice(&rcopies, &mut rout, 2).unwrap();
        assert_eq!(&rout[0..16], &a[..]);
        assert_eq!(&rout[16..24], &scale[..]);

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
                // Also verify auto-sizing when expert_cache_cap_bytes == None caps at StateSpec::BytePool::max_bytes = 128 MiB!
                let mut mgr =
                    MemoryManager::allocate_with_pin_mode(gpu, &verified, cfg, &calib, None, PinMode::PinAfterFill)
                        .unwrap();
                assert_eq!(mgr.state("expert_cache").unwrap().active_bytes, 128 * 1024 * 1024);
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
        let mpath = std::env::var("KERN_EDGE_TEST_MANIFEST")
            .expect("set KERN_EDGE_TEST_MANIFEST for ignored large-checkpoint benchmark");
        let wpath_str = std::env::var("KERN_EDGE_TEST_WEIGHTS")
            .expect("set KERN_EDGE_TEST_WEIGHTS for ignored large-checkpoint benchmark");
        let wpath = Path::new(&wpath_str);
        let mode =
            match std::env::var("KERN_EDGE_BENCH_PIN_MODE").unwrap_or_else(|_| "pin-after-fill".to_string()).as_str() {
                "naive-host-alloc" => PinMode::NaiveHostAlloc,
                _ => PinMode::PinAfterFill,
            };
        let numa_override: i32 = std::env::var("KERN_EDGE_BENCH_NUMA").ok().and_then(|s| s.parse().ok()).unwrap_or(-1);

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
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "ram.aa_lookup":  { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [512, 128], "kind": "weight",
                                "bind": ["tbl.w"], "overflow_arena": "ssd_ro" },
            "ram.zz_experts": { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [4096], "kind": "weight",
                                "bind": ["exp.w"] },
            "mb.ready":       { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "vram.out":       { "arena": "vram",     "dtype": "u8",  "shape": [16], "kind": "output" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "noop": {
              "params": ["in buffer<fp8e4m3>@ram_pool", "in buffer<fp8e4m3>@ram_pool", "out buffer<u32>@mailbox", "out buffer<u8>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "noop", "args": [
              { "buf": "ram.aa_lookup" }, { "buf": "ram.zz_experts" }, { "buf": "mb.ready" }, { "buf": "vram.out" }
            ]}] }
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

        // 1. Test raw `.safetensors` overflow materialization + sector-dedup `nvme_gather_fixed` + cancel
        let backing_file_path;
        {
            let mut mgr = MemoryManager::allocate_on_gpu(gpu, &verified, tight_cfg, &calib, None).unwrap();
            mgr.set_nvme_spill_dir(&spill_dir);
            assert!(!mgr.is_overflowed("ram.zz_experts"));
            assert!(mgr.is_overflowed("ram.aa_lookup"));
            assert_eq!(mgr.buffer("ram.aa_lookup").unwrap().tier, ArenaTier::NvmeDirect);

            let stats = mgr.load_weights(&verified, &st_dir).unwrap();
            assert_eq!(stats.nvme_overflow_buffers, 1);
            assert_eq!(stats.host_pinned_bytes, 4096);
            let backing = mgr.nvme_backing("ram.aa_lookup").expect("materialized NvmeBacking");
            assert!(backing.temp_owned);
            backing_file_path = backing.file_path.clone();
            assert!(backing_file_path.is_file());

            // Request 6 UNSORTED rows of 128B across 3 unique 4096B sectors.
            let row_ids = [511u64, 32, 31, 5, 1, 0];
            let byte_offs: Vec<u64> = row_ids.iter().map(|&r| r * 128).collect();
            let mut dst = vec![0u8; row_ids.len() * 128];
            // SAFETY: `dst` holds `row_ids.len() * 128` writable bytes.
            let gstats =
                unsafe { mgr.nvme_gather_fixed("ram.aa_lookup", &byte_offs, 128, dst.as_mut_ptr(), None) }.unwrap();
            assert!(!gstats.cancelled);
            assert_eq!(gstats.rows_requested, 6);
            assert_eq!(gstats.unique_sectors_read, 3, "must deduplicate sectors!");
            assert_eq!(gstats.bytes_read_odirect, 3 * 4096);
            for (i, &r) in row_ids.iter().enumerate() {
                let rs = (r as usize) * 128;
                assert_eq!(&dst[i * 128..(i + 1) * 128], &table_bytes[rs..rs + 128]);
            }

            // Cooperative cancellation test
            let cancel = std::sync::atomic::AtomicBool::new(true);
            // SAFETY: `dst` holds `row_ids.len() * 128` writable bytes.
            let cstats =
                unsafe { mgr.nvme_gather_fixed("ram.aa_lookup", &byte_offs, 128, dst.as_mut_ptr(), Some(&cancel)) }
                    .unwrap();
            assert!(cstats.cancelled);
            assert_eq!(cstats.bytes_read_odirect, 0);
        }
        // Temp materialized backing file must be auto-deleted on Drop!
        assert!(!backing_file_path.exists());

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
        let spec: kern_edge_manifest::BufferSpec = serde_json::from_str(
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
        assert!(os::DynLib::open_name("libnonexistent_kern_edge_xyz.so.99").is_err());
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
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "7777777777777777777777777777777777777777777777777777777777777777" }
          },
          "ops": {
            "op0": {
              "params": ["in buffer<u8>@ram_unpinned", "out buffer<u8>@ram_unpinned"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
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
        let src_nvme = vec![0x33u8; 4096];
        let keep_ram = vec![0x44u8; 4096];
        write_safetensors_file(
            &st_dir.join("model.safetensors"),
            &[
                ("sv", "U8", &[4096], &src_vram),
                ("sr", "U8", &[8192], &src_ram),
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
            "src.mb":   { "arena": "mb_src",   "dtype": "u8",  "shape": [64],   "align": 64, "kind": "source" },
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
        // Budget covers `src.ram` (8192) + `ram.stg` (4096) + `w.keep` (4096) = 16384 B
        let cfg = MemConfig { ram_budget_bytes: 16 * 1024, ..MemConfig::default() };
        let mut mgr = MemoryManager::allocate_on_gpu(test_gpu_index(), &verified, cfg, &BTreeMap::new(), None).unwrap();
        mgr.set_nvme_spill_dir(&spill_dir);
        mgr.load_weights(&verified, &st_dir).unwrap();

        let (vram_before, _, ram_before, mapped_before) = mgr.tier_bytes();
        assert_eq!(vram_before, 8192);
        assert_eq!(ram_before, 16384);
        assert!(mapped_before >= 8192);
        assert_eq!(mgr.ram_budget().used_bytes(), 16384);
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
        assert_eq!(mgr.ram_budget().used_bytes(), 8192, "RAM budget must be refunded on source release");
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
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "use_both": {
              "params": ["in buffer<u8>@ram_ro", "inout state@vmm"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "p": {
              "init": true,
              "calls": [{ "op": "use_both", "args": [{ "buf": "w.cold" }, { "state": "gdn" }] }]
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
}
