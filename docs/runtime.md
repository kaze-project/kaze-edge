# Runtime & Five-Tier Memory

`kaze-edge-mem` manages the five physical memory arenas (across single/multi-GPU and UMA hosts), the single unified `dlopen` CUDA driver (`CudaDriver`/`CudaContext`), OS isolation probes, and weight loading; `kaze-edge-exec` loads verified device/CPU modules, captures single-graph CUDA Graphs, coordinates multi-GPU peer copies and transient VMM states, drives resident async workers, and records per-step four-engine telemetry.

**Crate DAG boundary**: `kaze-edge-manifest`, `kaze-edge-pool`, `kaze-edge-test`, and `kaze-edge-serve` are 100% pure-CPU (`#![forbid(unsafe_code)]`, zero GPU or OS crate dependencies). `kaze-edge-runtime` orchestrates `kaze-edge-exec` and `kaze-edge-pool` with `#![forbid(unsafe_code)]`, `kaze-edge-trace` provides zero-privilege Parquet tracing, and `kaze-edge-cli` wires the binary CLI. Only `kaze-edge-mem` and `kaze-edge-exec` (plus optional `kaze-edge-trace --features cupti`) interact with CUDA/OS layers.

---

## 1. Five-Tier Physical Arenas (`kaze-edge-mem`)

| Tier | Allocation Mechanism | Accessors | Key Properties |
| :--- | :--- | :--- | :--- |
| `vram_static` | `cuMemAlloc_v2` (or unified host-mapped `VramBuffer::alloc_uma_folded` when `uma_fold: true` on UMA) | GPU (+ zero-copy CPU on UMA) | Fixed lifetime; dense weights and scratch; supports per-arena `device: u32` |
| `vram_vmm` | `cuMemAddressReserve` + `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` | GPU | Invariant virtual base address; declarative Pass A VA bounds (`PagedTokens::{min_pages, initial_pages, max_pages}`, `PerSeq::{initial_seqs, max_seqs}`); power-of-two `chunk_mib` aligned to device VMM granularity tail-shrink/grow without breaking CUDA Graphs; supports per-arena `device: u32` |
| `host_pinned` | Anonymous `mmap` + `mbind` (NUMA) → `pread`/`O_DIRECT` → `cuMemHostRegister_v2` (or alignment-checked lazy read-only file `mmap` for `pin_strategy: "none"` contiguous non-`derive`-written weights / lazy `MADV_DONTNEED`-reset anonymous unpinned state backing) | GPU (UVA/DMA) + CPU | `Pin-After-Fill` avoids `cuMemHostAlloc` zero-fill latency; file-backed `mmap` avoids startup disk read and upfront RSS for cold tables (excluded from pinned RAM budget); pinned and anonymous unpinned allocations are tracked separately in `TierBytesBreakdown` and bounded by `--ram-budget` |
| `host_mapped` | Anonymous `mmap` + `mbind` (NUMA) + `cuMemHostRegister_v2(..., DEVICEMAP \| PORTABLE)` + `cuMemHostGetDevicePointer_v2` (fallback: `cuMemHostAlloc`) | GPU (`CUdeviceptr`) + CPU (`host_ptr`) | 64B cache-line isolated NUMA-local doorbells and activation bridges, charged against `--ram-budget` |
| `nvme_direct` | `O_DIRECT` file + `io_uring` (AIO / `pread` fallback) | `nvme` worker | LBA-sorted sector deduplication, fixed buffers, cooperative cancellation |

### Declarative VMM VA Bounds & State I/O
- Pass A virtual address reservation sizes `vram_vmm` states strictly from resolved manifest geometry (`PagedTokens::{min_pages, initial_pages, max_pages}` and `PerSeq::{initial_seqs, max_seqs}` with slot 0 reserved null), eliminating guesswork in downstream pool/CLI configuration.
- `MemoryManager` exposes page- and slot-level state transfer primitives (`copy_state_pages_d2d`, `copy_state_slices_d2d`, `copy_state_pages_d2h`, `copy_state_pages_h2d`, `reset_state_slot`, `state_min_bytes`) so CoW page copies and fragmented VMM tail compaction execute directly on GPU via `cuMemcpyDtoDAsync_v2` (zero host bounce or PCIe traffic), while per-session NVMe `.spill` files stream through page-cache-bypassing `O_DIRECT` I/O (`write_bytes_odirect_atomic` / `read_bytes_odirect`, with `tmpfs` fallback).

### UMA Folding (`uma_fold: true`) & Unified OS `MemAvailable` Ledger
- On integrated / unified-memory devices (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`, probed into `GpuInfo::integrated`), `MemoryManager` activates unified UMA accounting against OS `MemAvailable` (`/proc/meminfo`, via `probe_mem_available_bytes`) intersected with any explicit `--ram-budget` / `AllocateOptions::uma_unified_budget_bytes`.
- During Pass B `BytePool` sizing, the unified ledger subtracts unfaulted `Pin-After-Fill` host-weight commitments so elastic VRAM pools never overcommit shared system memory.
- Arenas declaring `"uma_fold": true` allocate `VramStatic` buffers as zero-copy host-accessible unified memory (`VramBuffer::alloc_uma_folded`), allowing weight loading to stream directly into the folded buffer with zero H2D copy.

### Single-Process Multi-GPU (`DeviceExecState` & `extern:peer_copy`)
- Manifests referencing multiple `Arena::device` indices run inside **one** process (`MemoryManager::device_contexts`), mapping logical manifest `device` IDs through `AllocateOptions::gpu_ordinals` (`--gpu 0,1`) while sharing a single `host_pinned` weight pool and a single resident CPU worker pool (zero NCCL and zero multi-process DRAM duplication). Device indices exceeding `CudaDriver::device_count()` fail closed at allocation time.
- All CUDA allocation, copy, VMM, and drop paths preserve caller thread context via RAII `CudaContextGuard`.
- `MemoryManager` maintains a monotonic `layout_epoch` incremented on any VMM resize or backing-address mutation; `Engine` compares `last_layout_epoch` before graph replay and invalidates stale captured CUDA Graphs automatically, synchronizing all side lanes (`sync_all_lanes`) before shrinking any VMM pool.
- In `kaze-edge-exec`, `Engine` maintains per-device `DeviceExecState` (device context, streams, cuBLASLt handle, and `.cubin` modules loaded for each device's `ctx.arch_sm()` via `ModuleSpec::arch_sources`) with zero overhead on single-GPU manifests.
- `extern:peer_copy` transfers device buffers/states across distinct GPU ordinals using `cuMemcpyPeerAsync` (enabling `cuCtxEnablePeerAccess` when `cuDeviceCanAccessPeer` succeeds, or falling back cleanly through a host-staged copy) synchronized by cross-device CUDA events.

### Unified CUDA Driver & OS Isolation Seam
- **Unified CUDA Driver (`kaze_edge_mem::cuda_driver`)**: `kaze-edge-mem` owns the single `dlopen` `CudaDriver` / `CudaContext` table (using strict `_v2` driver symbols across memory, VMM, streams, events, MemOps, modules, kernels, graphs, and optional P2P symbols `cuDeviceCanAccessPeer`/`cuCtxEnablePeerAccess`/`cuMemcpyPeerAsync`) shared by both `kaze-edge-mem` and `kaze-edge-exec`.
- **OS Isolation Seam (`kaze_edge_mem::os`)**: All Linux-specific syscalls, arch-gated constants (`x86_64` and `aarch64`, compile-error on unsupported Linux arches), `/proc`/`/sys` probes, and `DynLib` (`dlopen`/`dlsym`/`dlclose`) live in [`crates/kaze-edge-mem/src/os/linux.rs`](../crates/kaze-edge-mem/src/os/linux.rs) and are re-exported via `kaze_edge_mem::os` for `kaze-edge-mem`, `kaze-edge-exec`, and `kaze-edge-cli`. Future OS backends (such as Windows WDDM) plug in behind this seam without changing upper crates.
  - Isolated primitives: `SYS_mbind`, `SYS_move_pages`, `io_uring`, Linux AIO (`SYS_io_*`), `O_DIRECT`, `fadvise_dontneed`, `read_exact_at`, `DynLib`, CPU/NUMA topology & thread affinity, `probe_host_ram`, `probe_mem_available_bytes` (`parse_mem_available_bytes`), `probe_pcie_link`, `probe_cpu_isa`, and `/proc/self/status` (`VmRSS`/`VmHWM`).

---

## 2. Weight Loading & Optional `.kew` Local Cache

- **Distribution Format**: Always standard Hugging Face `.safetensors` (with prefixed overlay support such as `"draft::*"` for speculative heads, and native validation of packed sub-byte 4-bit dtypes `fp4e2m1`/`i4`/`u4`). Checkpoints run directly without mandatory offline conversion.
- **Why `.kew` Exists**: Raw `.safetensors` tensor offsets are not 4096-byte aligned, which causes `O_DIRECT` (`EINVAL`) on runtime NVMe reads. `.kew` (`Kaze-Edge Weights`) is an **optional, disposable local materialized cache** (4096B-aligned shards ≤ 8 GiB plus `index.json`).
- **Selective Packing & Hybrid Loading**:
  - `kaze-edge pack --only-tier nvme_direct` materializes **only** `nvme_direct` (and `overflow_arena` targeting `nvme_direct`) buffers into `.kew`, avoiding duplicating an entire checkpoint on SSD.
  - `kaze-edge pack --all` packs every bound weight buffer for maximum `O_DIRECT` cold-start speed.
  - At load time, `MemoryManager` resolves each buffer from `.kew` if present (zero-copy `O_DIRECT`) and transparently falls back to `.safetensors` for unpacked buffers.
- **Post-`derive` Caching & Integrity**: With `--run-derive` (mutually exclusive with `--only-tier`), `pack` executes `derive: true` programs once offline (respecting `--ram-budget`) and persists finalized `weight` buffers into `.kew` via atomic temp-file + `fsync` + `rename` writes (omitting transient `source` buffers and eliminating `SIGBUS` truncation hazards). `index.manifest_sha256` binds a deterministic weight/layout fingerprint together with resolved calibration constants and (when `derive_completed: true`) `derive` programs and module `.cubin`/`.so` hashes (including `arch_sources`), while `index.source_digest` independently fingerprints the source `.safetensors` files — enabling standalone `.kew` caches to verify cleanly while allowing compute-kernel optimizations to share `.kew` caches across `test span` and `bench --compare` without repacking. At load time, `KewReader` verifies `index.manifest_sha256`, `index.source_digest` (when source weights are present), `index.model`, `entry.logical_bytes`, `entry.dtype`, 4096B alignment, `fstat` shard length, and entry bounds fail-closed.

---

## 3. Single-Graph Execution Lifecycle & Transient VMM (`kaze-edge-exec`)

Every invocation of a `graph: true` program with `active_workers` follows a strict 5-step sequence:

1. **Reset**: Zero all `reset_before_exec` mailbox buffers on the host (`SeqCst` fence) so monotonic counters from the prior step never trip `memop:wait` on replay.
2. **Arm**: Wake required resident `cpu`/`dma`/`nvme` workers (skipped during `cuStreamBeginCapture` so capture records nodes without spinning workers).
3. **Stage Inputs & Dynamic Updates**: Populate `input` fills, refresh `state_capacity` and `offload_policy` (`frac_q16`, `promote_min_k`) scalar buffers, and — only when an opted-in `update_node` variable changes buckets — invoke `cuGraphExecKernelNodeSetParams_v2` on per-launch matched `update_on` `.cubin` nodes.
4. **Launch**: A single `cuGraphLaunch` executes the full model; GPU hardware front-end waits (`cuStreamWaitValue64_v2` on mapped `CUdeviceptr`) synchronize with resident workers at 0 SM occupancy.
5. **Quiesce**: Explicit `quiesce_req` + `idle_cv` barriers disarm `cpu`/`dma`/`nvme` workers cleanly before step teardown; workers park via condvar after `spin_budget` idle iterations so an idle local server consumes ~0% CPU.

### Automatic RAII `transient_vmm_states` Borrow & Reclaim & Multimodal `MropePositions`
- When a program declares `transient_vmm_states` (for example, an `encode_vision` auxiliary program borrowing elastic `vram_vmm` scratch), `Engine::run_program_with_hook` automatically maps physical VMM chunks for each listed state before execution and wraps the run in a RAII `TransientVmmGuard`.
- On normal completion, runtime error, or panic unwind (in both eager and CUDA Graph modes), `TransientVmmGuard` unmaps every transient state back down to its `min_bytes` (`0`) and re-synchronizes `Fill::StateCapacity` buffers so zero transient VRAM leaks into subsequent decode steps.
- In `kaze-edge-runtime`, `EngineServeBackend` tracks explicit `MropePositions` (`FullPrompt` vs `VisionSpan`) across multi-turn vision/text requests (clearing stale vision coordinates at turn boundaries and reading `VISION_PATCH_SIZE` / `PATCH_SIZE` declaratively from `manifest.constants`).

---

## 4. Four-Engine Critical-Path Telemetry

Because edge decode overlaps **GPU SM ∥ PCIe DMA/UVA ∥ CPU SIMD ∥ NVMe I/O**, GPU-only kernel timing hides the real bottleneck. `Engine` records per-step `StepTelemetry` across all four engines:

- `step_wall_ms` (full `run_program` wall-clock duration), `gpu_stream_wall_ms` (GPU stream elapsed time across the graph via CUDA timing events, including in-graph waits), `gpu_wait_ms` (host-sync wait spans), and `gpu_active_ms` (`gpu_compute_ms`, estimated active GPU compute time excluding wait spans)
- `pcie_transfer_ms` (max span across parallel DMA workers), `pcie_transfer_sum_ms`, `pcie_bytes` (excluding `DtoD`), and `pcie_gbps` (measured via hardware CUDA timing events on `dma_stream` harvested during `quiesce()`, computed from unrounded floats before display rounding)
- `cpu_worker_ms`, `cpu_worker_sum_ms`, and `cpu_dispatches`
- `nvme_io_ms`, `nvme_io_sum_ms`, `nvme_unique_sectors`, `nvme_bytes`, and `nvme_gbps`
- `vram_vmm_mib` and `rss_hwm_mib`
