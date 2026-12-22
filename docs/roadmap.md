# Scope & Roadmap

`kaze-edge` focuses strictly on **single-machine local inference** across consumer/workstation GPUs, unified-memory (UMA) SoCs, host DRAM, and NVMe storage, complementing the datacenter focus of [kaze](https://github.com/kaze-project/kaze).

---

## 1. Completed `edge-1` Capabilities

- **Target Hardware**:
  - Single-machine consumer and workstation GPUs (single-GPU and single-process multi-GPU via `Arena::device` + `extern:peer_copy`, including heterogeneous SM pairs via `ModuleSpec::arch_sources`) on Linux `x86_64` and `aarch64`.
  - Unified Memory Architecture (UMA) platforms on Linux CUDA (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`): zero-copy `uma_fold: true` arena allocation and unified OS `MemAvailable` pressure accounting.
- **Memory Regimes**:
  - **Weight offloading** (`VRAM < weights`): hybrid GPU + CPU SIMD + PCIe DMA/UVA + NVMe `O_DIRECT` execution inside a single CUDA Graph.
  - **Full-VRAM residency** (`miss = 0` special case): the same runtime executes with zero offload overhead, unlocks batched `B > 1` concurrency, and still uses DRAM/NVMe for large lookup tables, long-context KV, and cold session spilling.
  - **Unified memory (UMA)**: folds `vram_static` onto host-accessible unified memory with zero H2D weight copies and unified `MemAvailable` budgeting.
- **Core Capabilities**:
  - Frozen `edge-1` manifest contract ([manifest.md](manifest.md)) with native sub-byte 4-bit dtypes (`fp4e2m1`, `i4`, `u4`), declarative VMM VA bounds (`PagedTokens::{min_pages, max_pages}`, `PerSeq::{initial_seqs, max_seqs}`), per-architecture `arch_sources`, `transient_vmm_states`, and forward-extensible 112-byte C11/C++17 CPU ABI with NUMA callbacks ([cpu-abi.md](cpu-abi.md)).
  - Five-tier memory hierarchy with elastic CUDA VMM (`KV/GDN ⇄ ExpertCache`), `Pin-After-Fill` loading, `--ram-budget`, selective/post-`derive` `.kew` caching, and RAII `transient_vmm_states` borrow/reclaim.
  - Pure-CPU deterministic scheduler (`kaze-edge-pool`) with `PhysicalPageAllocator` (CoW prefix sharing + VMM shrink compaction), `SlotTable`, compressed Radix prefix tree (`PrefixKey::text` + `PrefixKey::media_patch`), anti-avalanche concurrency gating, two-speed prefill, true `B > 1` batched decode, per-session DRAM/NVMe serialization, and `SpillCost` NVMe spilling.
  - Zero-Python local Agent server (`kaze-edge serve`) supporting OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, multimodal image inputs + zero-leak `encode_vision` + 3D mRoPE, declarative `ChatConfig` delimiters & `xml_function`/`json_tag`/`json_array`/`auto` tool parsers, `/v1/kv/{warm,blur}`, `/v1/vram`, disconnect cancellation, and graceful shutdown.
  - Built-in verification (`verify --kernels` offline `.so` ABI checks with `arch_sources`), span replay, sub-byte-aware logits gating, reference-free invariants, and ABBA 4-engine critical-path benchmarking.

---

## 2. Planned Platform & Ecosystem Extensions

- **Model Repository Template & Agent Workflows**: Standard `kaze-edge-template` layout plus bring-up and two-tier optimization workflows (macro offload-topology search + micro kernel/fusion optimization driven by 4-engine telemetry) across FP8, W4A16/W4A8, FP4, VLM, multi-GPU, and UMA targets.
- **Windows WDDM Backend**: `crates/kaze-edge-mem/src/os/windows.rs` implementing `VirtualAlloc`, `ReadFile` with `FILE_FLAG_NO_BUFFERING`, and WDDM pinned-memory staging behind the existing `kaze_edge_mem::os` isolation seam.
- **Non-CUDA GPU Backends**: Add future `hsaco` (AMD ROCm / Strix Halo) and `metallib` (Apple Silicon) module targets to `ModuleTarget` once their driver backends are implemented, reusing the pure-CPU `manifest`, `pool`, `test`, and `serve` crates unchanged.

---

## 3. Non-Goals

These problems are intentionally out of scope for `kaze-edge` and belong to [kaze](https://github.com/kaze-project/kaze):

- Multi-node clusters, RDMA distributed KV fabrics, and prefill/decode disaggregation.
- High-concurrency datacenter serving (`B = 32..256`) and datacenter serving-engine hosting plugins.
- Python or PyTorch runtime dependencies inside `kaze-edge`.
- Model-specific constants, names, or control flow inside `crates/`.
