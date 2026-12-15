# Runtime & Five-Tier Memory

`kern-edge-mem` manages the five physical memory arenas, the single unified `dlopen` CUDA driver (`CudaDriver`/`CudaContext`), OS isolation probes, and weight loading; `kern-edge-exec` loads verified device/CPU modules, captures single-graph CUDA Graphs, drives resident async workers, and records per-step four-engine telemetry.

**Crate DAG boundary**: `kern-edge-manifest`, `kern-edge-pool`, `kern-edge-test`, and `kern-edge-serve` are 100% pure-CPU (`#![forbid(unsafe_code)]`, zero GPU or OS crate dependencies). Only `kern-edge-mem`, `kern-edge-exec`, and the binary wiring in `kern-edge-cli` interact with CUDA/OS layers.

---

## 1. Five-Tier Physical Arenas (`kern-edge-mem`)

| Tier | Allocation Mechanism | Accessors | Key Properties |
| :--- | :--- | :--- | :--- |
| `vram_static` | `cuMemAlloc_v2` | GPU | Fixed lifetime; dense weights and scratch |
| `vram_vmm` | `cuMemAddressReserve` + `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` | GPU | Invariant virtual base address; power-of-two `chunk_mib` aligned to device VMM granularity (e.g., 2–256 MiB) tail-shrink/grow without breaking CUDA Graphs |
| `host_pinned` | Anonymous `mmap` + `mbind` (NUMA) → `pread`/`O_DIRECT` → `cuMemHostRegister_v2` (or alignment-checked lazy read-only file `mmap` for `pin_strategy: "none"` contiguous non-`derive`-written weights / lazy `MADV_DONTNEED`-reset anonymous unpinned state backing) | GPU (UVA/DMA) + CPU | `Pin-After-Fill` avoids `cuMemHostAlloc` zero-fill latency; file-backed `mmap` avoids startup disk read and upfront RSS for cold tables (excluded from pinned RAM budget); pinned and anonymous unpinned allocations are tracked separately in `TierBytesBreakdown` and bounded by `--ram-budget` |
| `host_mapped` | Anonymous `mmap` + `mbind` (NUMA) + `cuMemHostRegister_v2(..., DEVICEMAP \| PORTABLE)` + `cuMemHostGetDevicePointer_v2` (fallback: `cuMemHostAlloc`) | GPU (`CUdeviceptr`) + CPU (`host_ptr`) | 64B cache-line isolated NUMA-local doorbells and activation bridges, charged against `--ram-budget` |
| `nvme_direct` | `O_DIRECT` file + `io_uring` (AIO / `pread` fallback) | `nvme` worker | LBA-sorted sector deduplication, fixed buffers, cooperative cancellation |

### Unified CUDA Driver & OS Isolation Seam
- **Unified CUDA Driver (`kern_edge_mem::cuda_driver`)**: `kern-edge-mem` owns the single `dlopen` `CudaDriver` / `CudaContext` table (using strict `_v2` driver symbols across memory, VMM, streams, events, MemOps, modules, kernels, and graphs) shared by both `kern-edge-mem` and `kern-edge-exec`.
- **OS Isolation Seam (`kern_edge_mem::os`)**: All Linux-specific syscalls, arch-gated constants (`x86_64` and `aarch64`, compile-error on unsupported Linux arches), `/proc`/`/sys` probes, and `DynLib` (`dlopen`/`dlsym`/`dlclose`) live in [`crates/kern-edge-mem/src/os/linux.rs`](../crates/kern-edge-mem/src/os/linux.rs) and are re-exported via `kern_edge_mem::os` for `kern-edge-mem`, `kern-edge-exec`, and `kern-edge-cli`. Future OS backends (such as Windows WDDM) plug in behind this seam without changing upper crates.
  - Isolated primitives: `SYS_mbind`, `SYS_move_pages`, `io_uring`, Linux AIO (`SYS_io_*`), `O_DIRECT`, `fadvise_dontneed`, `read_exact_at`, `DynLib`, CPU/NUMA topology & thread affinity, `probe_host_ram`, `probe_pcie_link`, `probe_cpu_isa`, and `/proc/self/status` (`VmRSS`/`VmHWM`).

---

## 2. Weight Loading & Optional `.kew` Local Cache

- **Distribution Format**: Always standard Hugging Face `.safetensors` (with prefixed overlay support such as `"draft::*"` for speculative heads). Checkpoints run directly without mandatory offline conversion.
- **Why `.kew` Exists**: Raw `.safetensors` tensor offsets are not 4096-byte aligned, which causes `O_DIRECT` (`EINVAL`) on runtime NVMe reads. `.kew` (`Kern-Edge Weights`) is an **optional, disposable local materialized cache** (4096B-aligned shards ≤ 8 GiB plus `index.json`).
- **Selective Packing & Hybrid Loading**:
  - `kern-edge pack --only-tier nvme_direct` materializes **only** `nvme_direct` (and `overflow_arena` targeting `nvme_direct`) buffers into `.kew`, avoiding duplicating an entire checkpoint on SSD.
  - `kern-edge pack --all` packs every bound weight buffer for maximum `O_DIRECT` cold-start speed.
  - At load time, `MemoryManager` resolves each buffer from `.kew` if present (zero-copy `O_DIRECT`) and transparently falls back to `.safetensors` for unpacked buffers.
- **Post-`derive` Caching & Integrity**: With `--run-derive` (mutually exclusive with `--only-tier`), `pack` executes `derive: true` programs once offline (respecting `--ram-budget`) and persists finalized `weight` buffers into `.kew` via atomic temp-file + `fsync` + `rename` writes (omitting transient `source` buffers and eliminating `SIGBUS` truncation hazards). `index.manifest_sha256` binds a deterministic weight/layout fingerprint together with resolved calibration constants, source `.safetensors` digests, and (when `derive_completed: true`) `derive` programs and module `.cubin`/`.so` hashes so compute-kernel optimizations can share `.kew` caches across `test span` and `bench --compare` without repacking. At load time, `KewReader` verifies `index.manifest_sha256`, `index.model`, `entry.logical_bytes`, `entry.dtype`, 4096B alignment, `fstat` shard length, and entry bounds fail-closed.

---

## 3. Single-Graph Execution Lifecycle (`kern-edge-exec`)

Every invocation of a `graph: true` program with `active_workers` follows a strict 5-step sequence:

1. **Reset**: Zero all `reset_before_exec` mailbox buffers on the host (`SeqCst` fence) so monotonic counters from the prior step never trip `memop:wait` on replay.
2. **Arm**: Wake required resident `cpu`/`dma`/`nvme` workers (skipped during `cuStreamBeginCapture` so capture records nodes without spinning workers).
3. **Stage Inputs & Dynamic Updates**: Populate `input` fills, refresh `state_capacity` and `offload_policy` (`frac_q16`, `promote_min_k`) scalar buffers, and — only when an opted-in `update_node` variable changes buckets — invoke `cuGraphExecKernelNodeSetParams_v2` on per-launch matched `update_on` `.cubin` nodes.
4. **Launch**: A single `cuGraphLaunch` executes the full model; GPU hardware front-end waits (`cuStreamWaitValue64_v2` on mapped `CUdeviceptr`) synchronize with resident workers at 0 SM occupancy.
5. **Quiesce**: Explicit `quiesce_req` + `idle_cv` barriers disarm `cpu`/`dma`/`nvme` workers cleanly before step teardown; workers park via condvar after `spin_budget` idle iterations so an idle local server consumes ~0% CPU.

---

## 4. Four-Engine Critical-Path Telemetry

Because edge decode overlaps **GPU SM ∥ PCIe DMA/UVA ∥ CPU SIMD ∥ NVMe I/O**, GPU-only kernel timing hides the real bottleneck. `Engine` records per-step `StepTelemetry` across all four engines:

- `step_wall_ms` (full `run_program` wall-clock duration), `gpu_stream_wall_ms` (GPU stream elapsed time across the graph via CUDA timing events, including in-graph waits), `gpu_wait_ms` (host-sync wait spans), and `gpu_active_ms` (`gpu_compute_ms`, estimated active GPU compute time excluding wait spans)
- `pcie_transfer_ms` (max span across parallel DMA workers), `pcie_transfer_sum_ms`, `pcie_bytes` (excluding `DtoD`), and `pcie_gbps` (measured via hardware CUDA timing events on `dma_stream` harvested during `quiesce()`, computed from unrounded floats before display rounding)
- `cpu_worker_ms`, `cpu_worker_sum_ms`, and `cpu_dispatches`
- `nvme_io_ms`, `nvme_io_sum_ms`, `nvme_unique_sectors`, `nvme_bytes`, and `nvme_gbps`
- `vram_vmm_mib` and `rss_hwm_mib`
