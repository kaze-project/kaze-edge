# Hardware & Runtime Lessons

Hardware, OS, CUDA driver, and concurrency pitfalls discovered during `kaze-edge` development and the permanent invariants enforced to prevent regressions. **Read this before modifying `kaze-edge-mem`, `kaze-edge-exec`, or `kaze-edge-pool`.**

---

## 1. CUDA Driver Stream MemOps (`_v2` vs v1)
- **Failure Mode**: On Linux hosts where `NVreg_EnableStreamMemOPs=0` (common default), the v1 `cuStreamWriteValue64` / `cuStreamWaitValue64` symbols fail with `CUDA_ERROR_NOT_SUPPORTED (801)`.
- **Invariant**: Always `dlopen` and call the **`_v2` symbols** (`cuStreamWriteValue64_v2`, `cuStreamWaitValue64_v2`, `cuStreamWriteValue32_v2`, `cuStreamWaitValue32_v2`) and **omit `CU_STREAM_WAIT_VALUE_FLUSH`** when `CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES == 0`. Always pass the mapped `CUdeviceptr` from `cuMemHostGetDevicePointer_v2` — never a bare `host_ptr` or `cuMemAllocManaged` pointer.

## 2. Dirty Monotonic Doorbells Across CUDA Graph Replays
- **Failure Mode**: Monotonic doorbell counters (e.g. `mb.seq` incrementing to `40` on step 0) remain at `40` on step 1's `cuGraphLaunch`, silently satisfying `memop:wait_u32_ge(1)` early and reading stale host memory.
- **Invariant**: Verifier Rule 5 requires `"reset_before_exec": 0` on every watched/signaled mailbox buffer, and `kaze-edge-exec` zeroes them on the host (`SeqCst` fence) before every execution.

## 3. CUDA Lazy Loading `pthread_rwlock` Deadlock
- **Failure Mode**: Calling CUDA driver APIs from a background `dma` worker concurrently with main-thread cuBLASLt lazy module initialization during initial graph capture can deadlock inside CUDA's internal `pthread_rwlock`.
- **Invariant**: Prewarm CUDA modules and cache cuBLASLt heuristics on the main thread **before** arming auxiliary workers or starting `cuStreamBeginCapture`.

## 4. `cpu_worker` Condvar Lost-Wakeup Race
- **Failure Mode**: Under rapid consecutive dispatches, a worker transitioning from hot spin (`spin_budget` expired) to `Condvar::wait` can miss an `arm()` notification issued between checking an atomic flag and locking the mutex.
- **Invariant**: Hold the state mutex while checking the predicate before `Condvar::wait`, and mutate + `notify_all()` under the same mutex.

## 5. Auxiliary Reactor Core Contention
- **Failure Mode**: Pinning `dma` or `nvme` reactor threads onto a physical CPU core shared with a `cpu_cabi` SIMD worker introduces heavy decode latency jitter.
- **Invariant**: `select_aux_reactor_core` assigns auxiliary DMA/NVMe reactor threads to a dedicated physical core excluded from the CPU compute worker pool.

## 6. Linux `ulimit -l` & `Pin-After-Fill` vs `cuMemHostAlloc`
- **Failure Mode**: Allocating 50+ GiB with `cuMemHostAlloc` faults and zero-fills every page (tens of seconds) immediately before disk reads overwrite them, while `mlock` fails under default `ulimit -l = 8 MiB`.
- **Invariant**: Use `Pin-After-Fill`: anonymous `mmap` + `SYS_mbind` (GPU-local NUMA node) → multi-threaded 8 MiB `pread` + `POSIX_FADV_DONTNEED` (or `O_DIRECT` on 4096B-aligned `.kew`) → `cuMemHostRegister_v2` (pins resident pages in <1 s and bypasses `ulimit -l`).

## 7. Zero-Double-Buffer `SpillCost` Restore
- **Failure Mode**: Reading a multi-gigabyte cold session from NVMe into a temporary buffer before copying into the pinned KV pool doubles peak host RAM and triggers OOM on 32–64 GB machines.
- **Invariant**: `restore_region_odirect` streams 16 MiB aligned chunks directly into the target pinned region (`hwm_delta_mib <= 0.2 MiB`).

## 8. NUMA Locality & PCIe Root Complex Affinity
- **Failure Mode**: On multi-socket or SNC-partitioned hosts, placing `host_pinned` weights and CPU workers on a remote NUMA node degrades both PCIe and DRAM throughput.
- **Invariant**: `kaze-edge calibrate` reads `/sys/bus/pci/devices/<bdf>/numa_node` and records `gpu_local_cores`; `host_pinned`, `host_mapped`, and CPU workers bind to the GPU-local NUMA node by default (`numa: "gpu_local"`).

## 9. `std::process::{exit, abort}` Skips Destructors
- **Invariant**: `clippy.toml` forbids `std::process::{exit, abort}` workspace-wide. In `kaze-edge serve`, `AppState` holds only pure-CPU `PromptFrontend` while `SchedulerActor` retains sole ownership of `Arc<dyn ServeBackend>` and is joined on `SIGINT`/`SIGTERM` before `ServeHandle::shutdown()` returns, guaranteeing deterministic `Drop` teardown of CUDA VMM mappings, resident worker threads, and temporary `O_DIRECT` spill files.

## 10. VMM State Floors & Single-Slot Recurrent Prefix Residency
- **Failure Mode**: Unmapping chunks from a fixed-layout state lacking `fill: "state_capacity"` or starting `ElasticVmmLedger` out of sync with live GPU Pass A allocations can cause illegal addresses or invert shrink-before-grow ordering; likewise, reusing a truncated or cross-session Radix prefix on a single-slot recurrent/GDN backend corrupts non-rewindable state.
- **Invariant (VMM)**: Initialize `ElasticVmmLedger` from live GPU Pass A mappings (`kv_initial_bytes`/`gdn_initial_bytes`), cap growth at reservation ceilings (`kv_max_bytes`/`gdn_max_bytes`), and pin `kv_min_bytes`/`gdn_min_bytes` to the initialized footprint whenever `fill: "state_capacity"` is absent.
- **Invariant (Prefix Reuse)**: Gate physical prefix reuse on `ServeBackend::reusable_prefix_len` and verify exact token-slice equality in `prefill_chunk` (`expected_prefix`). Single-slot backends permit exact live slot adoption, free longest-common-prefix KV rewind on pure-KV models, `RecurrentCheckpoint` rewind (tied to an unbroken `kv_generation`), or complete carry-only DRAM snapshot restoration — falling back cleanly to `reset_sequence_state(true)` + full prefill from position 0 on any mismatch.
