# kern-edge

**A pure-Rust, model-agnostic vertical inference runtime for single-machine AI PCs and workstations across the full local memory hierarchy (`VRAM ⇄ DRAM ⇄ NVMe`, single-process multi-GPU, and Linux UMA folding).**

`kern-edge` extends the verticalization philosophy of [kern](https://github.com/pegainfer-project/kern) to local interactive workloads: every `(model × hardware × quantization)` target ships as a verified `manifest.json`, SHA-256 pinned device/CPU kernels, and standard Hugging Face weights, running inside a single zero-Python Rust binary.

See [Scope & Roadmap](docs/roadmap.md) for supported hardware targets, planned extensions, and explicit non-goals.

---

## Core Design

1. **Model-Agnostic Runtime**: `kern-edge` contains no model definitions, layer counts, special token IDs, or architecture branches. Models live in dedicated repositories and target two frozen contracts:
   - [schema/manifest-edge-v1.schema.json](schema/manifest-edge-v1.schema.json) — declarative execution graph, memory arenas, and serving protocol (`edge-1`).
   - [include/kern_edge_cpu_abi.h](include/kern_edge_cpu_abi.h) — zero-allocation C11/C++17 ABI for CPU SIMD `.so` kernels.
2. **Five-Tier Physical Memory, Multi-GPU & UMA Folding**:
   - `vram_static` — fixed GPU VRAM for dense weights, routers, shared experts, and scratch (supports per-arena `device` placement and zero-copy `uma_fold` on integrated UMA devices).
   - `vram_vmm` — elastic CUDA VMM with declarative VA bounds and an invariant virtual base address so `KV/GDN`, `expert_cache`, and `transient_vmm_states` (e.g. `encode_vision`) trade physical pages between steps without recapturing CUDA Graphs.
   - `host_pinned` — single-copy GPU-native weights (including packed 4-bit `fp4e2m1`/`i4`/`u4`) in NUMA-bound pinned host RAM, loaded via `Pin-After-Fill` under a strict `--ram-budget` / unified OS `MemAvailable` ledger.
   - `host_mapped` — 64-byte cache-line isolated coherent mailboxes for lock-free GPU/CPU doorbells.
   - `nvme_direct` — 4096-byte aligned `O_DIRECT` NVMe storage (`io_uring` / Linux AIO) for large lookup tables, cold sessions, and low-RAM overflow.
3. **Single-Graph Heterogeneous Execution**: On single-GPU programs, dynamic MoE offloading, hardware PCIe Copy Engine DMA, CPU SIMD compute (`parallel_steal` / `parallel_for_numa`), NVMe prefetch, and streaming KV execute inside **one** captured CUDA Graph per batch bucket using hardware stream MemOps (`cuStreamWaitValue64_v2`, 0 SM occupancy, 0 `cuLaunchHostFunc`), with per-architecture `arch_sources` module selection; multi-GPU programs using cross-GPU `extern:peer_copy` execute eagerly across per-device streams synchronized with cross-stream CUDA events.
4. **Interactive Edge Scheduling & Multimodal Serving**: Strict phase separation (no mixed prefill/decode batches) alternating pure single-graph `B >= 1` batched `decode` / lossless `spec_decode` with two-speed `prefill`, backed by `PhysicalPageAllocator` (CoW prefix sharing + VMM shrink compaction), `SlotTable`, multimodal `encode_vision` + `PrefixKey::media_patch`, declarative `ChatConfig` tool/reasoning delimiters, an anti-expert-union-avalanche concurrency gate, and per-session DRAM/NVMe lifecycle policies (`tool_calls` TTL pinning, `stop` immediate DRAM demotion, `/v1/kv/warm`, `/v1/kv/blur`, `/v1/vram`).

---

## Workspace Layout

| Path | Role |
| :--- | :--- |
| [crates/kern-edge-manifest](crates/kern-edge-manifest) | Pure-CPU (`#![forbid(unsafe_code)]`) `edge-1` schema, `Verified` / `Protocol` typestates, 8 fail-closed static verifier rules (`verify()` Rules 1–7 + `verify_artifacts()` Rule 8), and `schemars` golden generator |
| [crates/kern-edge-mem](crates/kern-edge-mem) | Five-tier arenas, multi-GPU contexts & P2P, UMA folding & `MemAvailable` ledger, unified `dlopen` `CudaDriver`/`CudaContext`, CUDA VMM, arch-gated Linux OS syscalls + `/proc`/`/sys`/`DynLib` seam (`os/linux.rs`), NUMA `mbind`, `Pin-After-Fill`, `--ram-budget`, streaming `.safetensors` (incl. FP4/INT4) + selective/post-`derive` `.kew` cache, `O_DIRECT` NVMe |
| [crates/kern-edge-exec](crates/kern-edge-exec) | CUDA/cuBLASLt executor (`kern_edge_mem::CudaDriver` + `DynLib` `libcublasLt`), multi-GPU `DeviceExecState` + `extern:peer_copy`, per-arch `arch_sources` loader, RAII `transient_vmm_states`, single-graph CUDA Graph + `memop:*` `_v2` + optional `update_node`, 112-byte `KernCpuCtx` NUMA callbacks, resident CPU/DMA/NVMe worker reactors, 4-engine telemetry |
| [crates/kern-edge-pool](crates/kern-edge-pool) | Pure-CPU (`#![forbid(unsafe_code)]`) deterministic ledger: elastic VMM `KV ⇄ ExpertCache`, `PhysicalPageAllocator` (CoW + compaction) + `SlotTable`, Radix prefix tree (`PrefixKey::text` + `media_patch` + Union-Find eviction), concurrency gate, session lifecycle, `SpillCost` |
| [crates/kern-edge-test](crates/kern-edge-test) | Pure-CPU (`#![forbid(unsafe_code)]`) Static Span Diff, generic span-by-span replay harness, sub-byte FP4/INT4-aware e2e logits KL/regret gate, built-in reference-free invariants |
| [crates/kern-edge-serve](crates/kern-edge-serve) | Pure-CPU (`#![forbid(unsafe_code)]`) `axum` + `tokenizers` + `minijinja` local Agent server (OpenAI + Anthropic + multimodal VLM + `B > 1` batched decode + declarative tool/reasoning parsers + `/v1/kv/*` + `/v1/vram` + `/v1/pool/status`) |
| [crates/kern-edge-cli](crates/kern-edge-cli) | `kern-edge` binary (`#![forbid(unsafe_code)]`; `calibrate`, `pack`, `verify`, `dump`, `test`, `bench`, `run`, `serve`) + `kern-edge.toml` config resolution |
| [include/kern_edge_cpu_abi.h](include/kern_edge_cpu_abi.h) | Frozen C11/C++17 C-ABI header for `cpu_cabi` `.so` kernels |
| [schema/manifest-edge-v1.schema.json](schema/manifest-edge-v1.schema.json) | Auto-generated JSON Schema golden verified by workspace tests |
| [examples/minimal_offload](examples/minimal_offload/README.md) | Synthetic 2-layer MoE offload smoke fixture (runs without large checkpoints) |
| [docs/](docs/README.md) | Architecture, frozen contracts, subsystem specifications, hardware lessons, and roadmap |

---

## Quick Start

```bash
# Build pure Rust binary (dlopens libcuda / libcublasLt at runtime; no CUDA link dependency)
cargo build --release

# Optional: verify the build on the synthetic 2-layer MoE offload fixture (no weights required)
python3 examples/minimal_offload/build.py && python3 examples/minimal_offload/verify_minimal.py

# 1. Calibrate local hardware (GPU SM/VRAM, NUMA, concurrent PCIe/DRAM/CPU BW, NVMe O_DIRECT)
./target/release/kern-edge calibrate --gpu 0 --nvme-dir /path/to/nvme --out machine.toml

# 2. Fail-closed static verification (pure CPU, no GPU required)
./target/release/kern-edge verify model.json --machine machine.toml --kernels build/ --weights /path/to/hf_ckpt

# 3. Optional selective 4096B O_DIRECT weight cache (only NVMe-resident tensors)
./target/release/kern-edge pack --manifest model.json --weights /path/to/hf_ckpt \
  --only-tier nvme_direct --out /path/to/nvme/model.kew

# 4. Run / Test / Benchmark / Serve (shared paths can live in kern-edge.toml)
./target/release/kern-edge --target my-model run --chat --prompt "Explain CUDA VMM in 3 bullets." --steps 128
./target/release/kern-edge --target my-model test invariants
./target/release/kern-edge --target my-model bench --workload workload.toml --out bench.json
./target/release/kern-edge --target my-model serve --port 8000
```

## Documentation

- [Documentation Index](docs/README.md)
- [Architecture & First Principles](docs/architecture.md)
- [Scope & Roadmap](docs/roadmap.md)
- [Manifest (`edge-1`) & Verifier](docs/manifest.md)
- [CPU Kernel C-ABI](docs/cpu-abi.md)
- [Runtime & Five-Tier Memory](docs/runtime.md)
- [Elastic Pool & Edge Scheduler](docs/pool.md)
- [CLI, Testing & Benchmarking](docs/cli-and-testing.md)
- [Local Agent Serving (`kern-edge serve`)](docs/serve.md)
- [Hardware & Runtime Lessons](docs/lessons.md)

## License

Apache-2.0 — see [LICENSE](LICENSE).
