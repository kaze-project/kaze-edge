# Architecture & First Principles

`kern-edge` applies the verticalization thesis of [kern](https://github.com/pegainfer-project/kern) — decoupling a minimal, model-agnostic runtime from per-target model repositories — to **single-machine AI PCs and workstations** spanning `VRAM ⇄ DRAM ⇄ NVMe`, single-process multi-GPU pooling, and Linux UMA folding.

---

## 1. Ecological Niche

| Dimension | [kern](https://github.com/pegainfer-project/kern) (Datacenter) | `kern-edge` (Personal / Workstation) |
| :--- | :--- | :--- |
| **Hardware** | Multi-GPU NVLink / multi-node trays | Single-machine GPU(s) + host DRAM + NVMe, or single-node UMA ([roadmap.md](roadmap.md)) |
| **Memory Regime** | Full HBM residency + RDMA KV fabric | Weight offloading (`VRAM < weights`) and full-VRAM residency (`miss = 0`) under one memory model |
| **Workload** | High concurrency (`B = 32..256`), throughput per GPU-s | Single user, 2–6 Agent sessions/subagents (`B = 1..4`), low inter-token latency, long contexts (up to 1M) |
| **Delivery** | Datacenter hosting plugins | Single zero-Python Rust binary (`axum` + `tokenizers` + `minijinja`) with local VRAM/KV control plane |

---

## 2. Core Architectural Principles

### Five-Tier Physical Memory Hierarchy
1. **`vram_static`**: Fixed GPU VRAM holding dense weights, routers, shared experts, and scratch. On consumer GPUs, VRAM capacity directly governs MoE cache hit rate, making every gigabyte of VRAM higher-leverage than peak FLOPS.
2. **`vram_vmm`**: Elastic CUDA Virtual Memory Management (`cuMemAddressReserve` once so virtual `base` never moves; physical chunks map/unmap from the high-address tail via `cuMemMap`/`cuMemUnmap`). Allows `kv_vram`, recurrent state, `expert_cache`, and external desktop apps (`/v1/vram`) to share physical VRAM without invalidating captured CUDA Graphs.
3. **`host_pinned`**: NUMA-aware pinned host DRAM loaded via `Pin-After-Fill` (`mmap` → `pread`/`O_DIRECT` → `cuMemHostRegister_v2`) under a strict `--ram-budget`. On consumer PCs, PCIe DMA and CPU SIMD share the same memory controller ($B_{\text{PCIe}} + B_{\text{CPU}} \le B_{\text{DRAM}}$); on multi-socket hosts, NUMA locality (`gpu_local` vs `numa_tp`) governs both.
4. **`host_mapped`**: 64-byte cache-line isolated coherent shared memory (NUMA-bound anonymous `mmap` + `mbind` + `cuMemHostRegister_v2`, with `cuMemHostAlloc` fallback) exposing both `host_ptr` and `CUdeviceptr` for lock-free doorbells (`ready`/`done`/`seq`) and small activation bridges (~6–10 µs round-trip, 0 SM spin).
5. **`nvme_direct`**: 4096-byte aligned `O_DIRECT` NVMe storage (`io_uring` / Linux AIO / `pread` fallback) for large lookup tables, `SpillCost`-gated cold sessions, and low-RAM weight overflow.

On **UMA platforms** (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`), arenas declaring `uma_fold: true` fold onto host-accessible unified memory with zero H2D weight copies and unified OS `MemAvailable` pressure accounting. Single-process **multi-GPU** manifests assign `vram_static` and `vram_vmm` arenas by `device` ordinal and exchange activations via `extern:peer_copy` while sharing a single `host_pinned` weight pool and CPU worker pool.

### Single-Copy GPU-Native Host Weights
Host DRAM stores **one copy** of routed expert weights in GPU-native quantized layout (FP8, BF16, FP4, or regular-grid low-bit). Both PCIe UVA/DMA gathers and CPU SIMD (`cpu_cabi` `.so`) compute directly over the same physical memory, avoiding 2× DRAM duplication and repack latency.

### Single-Graph Heterogeneous Execution
Dynamic MoE offloading, hardware PCIe Copy Engine DMA, CPU SIMD compute, NVMe prefetch, and streaming KV run inside **one captured CUDA Graph per `(num_seqs, total_tokens)` bucket**:
- Zero `cuLaunchHostFunc` (eliminating multi-millisecond driver callback overhead) and zero GPU spin-wait kernels (preserving laptop power and thermal envelopes).
- In-graph hardware front-end waits (`cuStreamWaitValue64_v2` / `cuStreamWriteValue64_v2`, 0 SM occupancy) coordinate out-of-graph resident `cpu` / `dma` / `nvme` workers.
- Dynamic work sizes inside a fixed graph (variable `seq_lens`, variable `num_misses`) are handled preferentially by **Persistent Fixed-Grid kernels** reading counts from device memory, with optional `update_node` (`cuGraphExecKernelNodeSetParams_v2`) for non-persistent Split-K kernels.
- Offload topology (UVA gather vs hardware DMA, GPU LRU vs host planner, fixed-slot vs variable `BytePool`, `frac_q16` split, KV quantization) is a **compositional design space owned by model repositories**, never hard-wired into the runtime.

### Strict Phase Separation & Interactive Scheduling
- **No Mixed Batch**: Under MoE offloading, Decode touches ~3% of experts per layer (~15 ms in CUDA Graph), whereas Prefill touches ~100% of experts (paying a fixed full-layer PCIe streaming floor). Mixing decode tokens into a prefill chunk breaks CUDA Graph, disables lossless speculative decoding, and yields zero weight-read reuse.
- **Two-Speed Prefill**: Short uncached tails (`N <= 128`, common on multi-turn tool returns) take the sparse CPU+GPU hybrid path; long prompts stream in `2K–4K` PCIe-amortized chunks using dual-buffer streaming that preserves low-address hot experts.
- **Time-Sliced Interleaving & Anti-Avalanche Concurrency Gate**: Active decode steps interleave cleanly between prefill chunks to eliminate UI freezes. Under heavy offloading (`residency < 85%`), `ConcurrencyGate` favors single-session speculative decoding and shared-prefix subagents over unrelated concurrent requests to prevent expert-union thrashing; at full VRAM residency (`residency >= 95%`), it opens to full `max_seqs`.

### Single-User Multi-Session VRAM Lifecycle
Interactive Agent usage exhibits predictable idle patterns:
- `tool_calls` completion: pin KV and recurrent state in VRAM for a short TTL (default 20 s), demoting a DRAM snapshot once the TTL expires or VRAM pressure requires reclaim.
- `stop` completion or `/v1/kv/blur`: immediately demote session state to Host DRAM and reclaim `vram_vmm` chunks back to `expert_cache` (executed synchronously on the scheduler actor thread in v1).
- DRAM → NVMe persistence is gated by `SpillCost`: spill only when $T_{\text{recompute}}(\text{tokens}) > 1.25 \times (T_{\text{write}} + T_{\text{read}})$, using zero-double-buffer 16 MiB `O_DIRECT` I/O.
- Frontend hints (`/v1/kv/warm`) pre-stage a session back into VRAM before the user submits the next turn (executed synchronously on the scheduler actor thread in v1).
