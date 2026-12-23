<p align="center">
  <img src="docs/assets/kaze-edge-logo-dark.svg#gh-dark-mode-only" width="250" alt="kaze-edge">
  <img src="docs/assets/kaze-edge-logo-light.svg#gh-light-mode-only" width="250" alt="kaze-edge">
</p>

<h3 align="center">Pure-Rust, model-agnostic vertical inference runtime across VRAM ⇄ DRAM ⇄ NVMe</h3>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/manifest.md">Manifest</a> ·
  <a href="docs/cpu-abi.md">CPU C-ABI</a> ·
  <a href="docs/runtime.md">Runtime</a> ·
  <a href="docs/serve.md">Serving</a> ·
  <a href="docs/roadmap.md">Roadmap</a> ·
  <a href="https://github.com/kaze-project/kaze">kaze</a>
</p>

---

**`kaze-edge`** is the single-machine counterpart to [kaze](https://github.com/kaze-project/kaze) for AI PCs and workstations. It runs discrete GPUs, single-process multi-GPU pools, Linux UMA hosts, NUMA host DRAM, and `O_DIRECT` NVMe storage inside a single zero-Python Rust binary.

Every `(model × hardware × quantization)` target lives in its own model repository as a verified `manifest.json` (`edge-1`), SHA-256 pinned device/CPU kernels (`.cubin` / `.so`), and standard Hugging Face `.safetensors` weights. `kaze-edge` itself contains **no model definitions, layer counts, special token IDs, or architecture branches**.

## Core Architecture

### 1. Two Frozen Contracts & Fail-Closed Verification

Every model repository integrates against two self-contained contracts verified statically before touching the GPU:

- **[`schema/manifest-edge-v1.schema.json`](schema/manifest-edge-v1.schema.json)** — Declarative `edge-1` execution graph, memory arenas, buffer layouts, dynamic variables, and serving protocol. Eight fail-closed static rules (`verify` + `verify_artifacts`) construct typed `Verified` and `Protocol` views consumed downstream.
- **[`include/kaze_edge_cpu_abi.h`](include/kaze_edge_cpu_abi.h)** — Frozen 112-byte C11/C++17 `KazeCpuCtx` ABI for zero-allocation CPU SIMD `.so` kernels (`parallel_for`, `parallel_steal`, `parallel_for_numa`, per-thread 64B-aligned scratch).

### 2. Five-Tier Physical Memory, Multi-GPU & UMA Folding

| Tier | Physical Backing | Primary Role |
| :--- | :--- | :--- |
| **`vram_static`** | Fixed GPU VRAM | Dense weights, routers, shared experts, and scratch (supports per-arena `device` placement and zero-copy `uma_fold` on integrated UMA hosts) |
| **`vram_vmm`** | Elastic CUDA VMM | Invariant virtual base with tail physical map/unmap so `KV/GDN`, `expert_cache`, and `transient_vmm_states` (e.g., `encode_vision`) share VRAM without recapturing CUDA Graphs |
| **`host_pinned`** | NUMA-bound pinned DRAM | Single-copy GPU-native weights (incl. packed 4-bit `fp4e2m1`/`i4`/`u4`) shared across GPUs and loaded via `Pin-After-Fill` under a hard `--ram-budget` / OS `MemAvailable` ledger |
| **`host_mapped`** | Coherent shared DRAM | 64-byte cache-line isolated mailboxes for lock-free GPU/CPU doorbells and small activation bridges |
| **`nvme_direct`** | 4096B-aligned `O_DIRECT` NVMe | `io_uring` / Linux AIO storage for large lookup tables, optional `.kew` (*Kaze-Edge Weights*) caches, `SpillCost`-gated cold sessions, and low-RAM overflow |

Weight offloading (`VRAM < weights`) and full-VRAM residency (`miss = 0`) execute under the same memory model.

### 3. Single-Graph Heterogeneous Execution

- **One CUDA Graph per batch bucket** on single-GPU programs: dynamic MoE offloading, PCIe Copy Engine DMA, CPU SIMD compute, NVMe prefetch, and streaming KV execute inside a single captured graph.
- **Hardware MemOp synchronization**: `cuStreamWaitValue64_v2` / `cuStreamWriteValue64_v2` coordinate out-of-graph resident `cpu` / `dma` / `nvme` workers with zero `cuLaunchHostFunc` callbacks and zero SM spin-wait.
- **Adaptive & multi-GPU execution**: supports optional `update_node` (`cuGraphExecKernelNodeSetParams_v2`), per-architecture `arch_sources` module selection, RAII `transient_vmm_states` borrow/reclaim, and eager cross-stream `extern:peer_copy` on multi-GPU manifests.

### 4. Interactive Serving, Scheduling & Regression Gating

- **Strict phase separation**: alternates single-graph `B >= 1` batched `decode` / lossless `spec_decode` with two-speed `prefill` (no mixed batches), avoiding interactive stalls during long prompts.
- **Deterministic KV & prefix pool**: `PhysicalPageAllocator` (CoW prefix sharing + VMM shrink compaction), `SlotTable`, compressed Radix prefix tree (`PrefixKey::text` + `PrefixKey::media_patch` for VLM), and an anti-expert-union-avalanche concurrency gate.
- **Local Agent server (`kaze-edge serve`)**: OpenAI `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages`, `/tokenize`, `/v1/models` (with `max_model_len`) over HTTP/SSE, declarative `ChatConfig` tool/reasoning parsers, session DRAM/NVMe lifecycle (`tool_calls` TTL, idle/blur demotion), and local control endpoints (`/v1/kv/warm`, `/v1/kv/blur`, `/v1/vram`, `/v1/pool/status`, `/stats`, `/kaze/trace/rotate`).
- **Built-in verification & profiling**: static span diff, span-by-span replay, sub-byte-aware logits KL/regret checks (`test logits`), reference-free invariants (`test invariants`), and palindromic ABBA `bench --compare` with 4-engine critical-path telemetry.

---

## Quick Start

> **Requirements:** Linux (`x86_64` or `aarch64`) and Rust 1.85+. `kaze-edge` loads `libcuda` and `libcublasLt` via `dlopen` at runtime — no build-time CUDA link dependency is required.

### Build & Synthetic Smoke Test (No Weights Required)

```bash
# Build the pure-Rust binary
cargo build --release

# Verify the full offload + CUDA Graph + compute-sanitizer loop on a synthetic 2-layer MoE fixture
# (requires an NVIDIA GPU, nvcc, gcc, and numpy)
python3 examples/minimal_offload/build.py && python3 examples/minimal_offload/verify_minimal.py
```

### Workspace Tests

```bash
# Hosted Linux CI without a CUDA driver. CUDA tests still compile and report as ignored.
cargo test --workspace --no-default-features -- --test-threads=1

# Full suite on a CUDA host with nvcc. cuda-tests is enabled by default in mem, exec and cli.
cargo test --workspace -- --test-threads=1
```

### Run Against a Model Repository

```bash
# 1. Calibrate local hardware (GPU SM/VRAM/UMA, P2P, NUMA, concurrent PCIe/DRAM/CPU & NVMe BW)
./target/release/kaze-edge calibrate --gpu 0 --nvme-dir /path/to/nvme --out machine.toml

# 2. Fail-closed static & artifact verification (pure CPU, no GPU required)
./target/release/kaze-edge verify model.json --machine machine.toml --kernels build/ --weights /path/to/hf_ckpt

# 3. Optional: pack 4096B-aligned O_DIRECT `.kew` shards for NVMe-resident tensors
./target/release/kaze-edge pack --manifest model.json --weights /path/to/hf_ckpt \
  --only-tier nvme_direct --out /path/to/nvme/model.kew

# 4. Run, test, benchmark, or serve (shared paths can live in kaze-edge.toml)
./target/release/kaze-edge --target my-model run --chat --prompt "Explain CUDA VMM in 3 bullets." --steps 128
./target/release/kaze-edge --target my-model test invariants
./target/release/kaze-edge --target my-model bench --workload workload.toml --out bench.json
./target/release/kaze-edge --target my-model serve --port 8000
```

---

## Workspace Layout

Pure-CPU core crates (`manifest`, `pool`, `test`, `serve`), `runtime`, and the `cli` frontend all enforce `#![forbid(unsafe_code)]`; hardware and OS execution stays isolated in `mem` and `exec` (and optional `trace --features cupti`).

| Path | Layer | Role |
| :--- | :--- | :--- |
| [`crates/kaze-edge-manifest`](crates/kaze-edge-manifest) | Pure CPU | `edge-1` schema, `Verified` / `Protocol` typestates, 8 fail-closed verifier rules, offline `.cubin` ABI parser, `.kew` index, `RuntimeContract` & `schemars` golden |
| [`crates/kaze-edge-mem`](crates/kaze-edge-mem) | CUDA / Linux OS | Five-tier arenas, multi-GPU P2P, UMA folding, unified `dlopen` CUDA driver, `os/linux.rs` seam, `Pin-After-Fill`, `.safetensors` & `.kew`, `O_DIRECT` NVMe |
| [`crates/kaze-edge-exec`](crates/kaze-edge-exec) | CUDA / C-ABI | CUDA/cuBLASLt executor, multi-GPU `extern:peer_copy`, `arch_sources`, transient VMM, single-graph MemOp `_v2` + `update_node`, `KazeCpuCtx` & async workers, 4-engine telemetry |
| [`crates/kaze-edge-pool`](crates/kaze-edge-pool) | Pure CPU | Deterministic elastic VMM ledger, CoW `PhysicalPageAllocator` + `SlotTable`, multimodal Radix prefix tree, concurrency gate, session lifecycle & `SpillCost` |
| [`crates/kaze-edge-test`](crates/kaze-edge-test) | Pure CPU | Static Span Diff, span-by-span replay harness, sub-byte-aware logits KL/regret gate, reference-free invariants |
| [`crates/kaze-edge-serve`](crates/kaze-edge-serve) | Pure CPU | `axum` + `tokenizers` + `minijinja` local Agent HTTP/SSE server (OpenAI + Anthropic + multimodal VLM + tool/reasoning parsers + `/v1/kv/*`, `/v1/vram`, `/stats`, `/kaze/trace/rotate`) |
| [`crates/kaze-edge-runtime`](crates/kaze-edge-runtime) | Orchestration | `EngineServeBackend`, engine loader, fill staging, batched `spec_decode`, `SnapshotCatalog`, VMM controller & CPU `sampler` |
| [`crates/kaze-edge-trace`](crates/kaze-edge-trace) | Online Trace | Lock-free SPSC `StepTraceRing`, quarter-hour rotated Apache Parquet writer/reader, monotonic `workload --trace` compiler |
| [`crates/kaze-edge-cli`](crates/kaze-edge-cli) | CLI Frontend | `kaze-edge` binary (`contract`, `verify`, `calibrate`, `pack`, `dump`, `test`, `bench`, `run`, `serve`, `workload`) & `kaze-edge.toml` config resolution |
| [`include/kaze_edge_cpu_abi.h`](include/kaze_edge_cpu_abi.h) | C11 / C++17 ABI | Frozen host CPU SIMD `.so` kernel contract |
| [`schema/manifest-edge-v1.schema.json`](schema/manifest-edge-v1.schema.json) | JSON Schema | Auto-generated `edge-1` manifest golden checked in workspace tests |
| [`examples/minimal_offload`](examples/minimal_offload/README.md) | Smoke Fixture | Synthetic 2-layer MoE offload + CUDA Graph + `compute-sanitizer` fixture |

---

## Documentation

| Document | Topic |
| :--- | :--- |
| [Documentation Index](docs/README.md) | Overview and reading order across all engineering contracts |
| [Architecture & First Principles](docs/architecture.md) | Ecological niche vs. `kaze`, memory hierarchy, single-graph execution, scheduling |
| [Control Plane Contract (v1)](docs/CONTRACT.md) | CI-verified 6-Verb CLI & JSON schemas (`kaze-edge contract --json`) |
| [Manifest (`edge-1`) & Verifier](docs/manifest.md) | Schema reference, `Verified → Protocol` typestates, Rules 1–8 |
| [CPU Kernel C-ABI](docs/cpu-abi.md) | `KazeCpuCtx` layout, `parallel_steal`, NUMA callbacks, build hygiene |
| [Runtime & Five-Tier Memory](docs/runtime.md) | Physical arenas, multi-GPU, UMA folding, VMM, `.kew` caching, 4-engine telemetry |
| [Elastic Pool & Edge Scheduler](docs/pool.md) | Elastic VMM accounting, CoW paging, Radix prefix tree, concurrency & spilling |
| [CLI, Testing & Benchmarking](docs/cli-and-testing.md) | 10 CLI subcommands, `kaze-edge.toml`, `test {span, logits, invariants}`, ABBA `bench`, [speculative trace replay](docs/cli-and-testing.md#replaying-speculative-traces) |
| [Local Agent Serving](docs/serve.md) | OpenAI/Anthropic APIs, multimodal VLM, tool/reasoning parsers, `/v1/kv/*` & `/v1/vram` |
| [Hardware & Runtime Lessons](docs/lessons.md) | CUDA Graph, VMM, NUMA, and concurrency invariants |
| [Scope & Roadmap](docs/roadmap.md) | Completed `edge-1` capabilities, planned extensions, explicit non-goals |

## License

Apache-2.0 — see [LICENSE](LICENSE).
