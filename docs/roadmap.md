# Scope & Roadmap

`kern-edge` focuses strictly on **single-machine local inference** across consumer/workstation GPUs, host DRAM, and NVMe storage, complementing the datacenter focus of [kern](https://github.com/pegainfer-project/kern).

---

## 1. Current Scope (v1)

- **Target Hardware**:
  - Single-machine, single-GPU consumer and workstation GPUs (RTX 30/40/50, laptop GPUs, RTX Pro 5000/6000) on Linux `x86_64` and `aarch64` (arch-gated OS syscalls and ARM64 CPU ISA probing are in place in `kern-edge-mem` and `kern-edge-exec`).
- **Memory Regimes**:
  - **Weight offloading** (`VRAM < weights`): hybrid GPU + CPU SIMD + PCIe DMA/UVA + NVMe `O_DIRECT` execution inside a single CUDA Graph.
  - **Full-VRAM residency** (`miss = 0` special case): the same runtime executes with zero offload overhead, unlocks full `max_seqs` concurrency, and still uses DRAM/NVMe for large lookup tables, long-context KV, and cold session spilling.
- **Core Capabilities**:
  - Frozen `edge-1` manifest contract ([manifest.md](manifest.md)) and C11/C++17 CPU ABI ([cpu-abi.md](cpu-abi.md)).
  - Five-tier memory hierarchy with elastic CUDA VMM (`KV/GDN ⇄ ExpertCache`), `Pin-After-Fill` loading, `--ram-budget`, and selective/post-`derive` `.kew` caching.
  - Pure-CPU deterministic scheduler (`kern-edge-pool`) with Radix prefix reuse, anti-avalanche concurrency gating, two-speed prefill, and `SpillCost` NVMe spilling.
  - Zero-Python local Agent server (`kern-edge serve`) supporting OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/kv/{warm,blur}`, `/v1/vram`, disconnect cancellation, and graceful shutdown.
  - Built-in verification, span replay, logits gating, reference-free invariants, and ABBA 4-engine critical-path benchmarking.

---

## 2. Ecosystem & Platform Extensions

- **Model Repository Template & Agent Skills**: Standard `kern-edge-template` layout plus bring-up and two-tier optimization workflows (macro offload-topology search + micro kernel/fusion optimization driven by 4-engine telemetry).
- **Unified Memory Architecture (UMA) Folding (Planned)**: Fold `vram_static`, `vram_vmm`, `host_pinned`, and `host_mapped` onto unified memory with OS `MemAvailable` pressure accounting on single-node UMA platforms (DGX Spark GB10; future Apple Silicon and AMD Strix Halo backends). Zero-copy UMA arena folding and `MemAvailable` accounting are not yet implemented in v1 `crates/`.
- **Additional Quantization & Hardware Targets**: W4A16/W4A8 and FP4 checkpoints on consumer GPUs, plus end-to-end UMA bring-up on DGX Spark GB10.
- **Windows WDDM Backend**: `crates/kern-edge-mem/src/os/windows.rs` implementing `VirtualAlloc`, `ReadFile` with `FILE_FLAG_NO_BUFFERING`, and WDDM pinned-memory staging behind the existing OS isolation seam.

---

## 3. Planned Architectural Extensions (v2)

1. **Single-Machine, Single-Process Multi-GPU VRAM Pooling**:
   - Optional `device: 0 | 1 | ...` placement on `vram_static` and `vram_vmm` arenas plus `extern:peer_copy` (or `host_mapped` bounce) for consumer 2×–4× PCIe GPUs (including heterogeneous pairs).
   - All GPUs run inside **one** process sharing a single `host_pinned` weight pool and a single CPU worker pool — zero NCCL and zero multi-process DRAM duplication.
2. **Zero-Leak Multimodal (VLM) Support**:
   - Generic media decoding in `kern-edge-serve` (JPEG/PNG/MP4 → raw pixel buffers).
   - Model-specific preprocessing packaged as a `cpu_cabi` `.so` and vision encoding expressed as an auxiliary `encode_vision` manifest program that temporarily borrows VRAM via CUDA VMM.
   - Prefix cache isolation via `PrefixKey::media_patch(mm_hash, patch_idx)` (already reserved in `kern-edge-pool`).

---

## 4. Non-Goals

These problems are intentionally out of scope for `kern-edge` and belong to [kern](https://github.com/pegainfer-project/kern):

- Multi-node clusters, RDMA distributed KV fabrics, and prefill/decode disaggregation.
- High-concurrency datacenter serving (`B = 32..256`) and datacenter serving-engine hosting plugins.
- Python or PyTorch runtime dependencies inside `kern-edge`.
- Model-specific constants, names, or control flow inside `crates/`.
