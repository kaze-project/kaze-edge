# kaze-edge

A model-agnostic, pure-Rust edge inference runtime across the single-machine memory hierarchy (`VRAM ⇄ DRAM ⇄ NVMe`, with single-process multi-GPU pooling and Linux UMA folding). A model ships as a manifest (`edge-1`), SHA-256 pinned device/CPU binaries (`.cubin` / `cpu_cabi` `.so`), and standard Hugging Face `.safetensors` weights (with an optional local `.kew` `O_DIRECT` cache). The runtime verifies the manifest fail-closed, projects a typed `Protocol`, and executes blindly.

**Iron Law: `kaze-edge` contains no model and never will.** Anything that knows a model's name, layer count, head dimension, special token ID, quantization layout, or offload topology belongs in a model repository (e.g., `kaze-edge-<model>`) or in `manifest.json` itself — never in `crates/`. If a change to `crates/` wants a model-specific branch or constant, the abstraction is wrong, not the model.

Only judgment lives in this file. Everything a machine can check (formatting, clippy lints, JSON Schema golden drift, C-ABI header compilation) belongs in CI / config files (`Cargo.toml` `[workspace.lints]`, `rustfmt.toml`, `clippy.toml`, `.clang-format`, `.clang-tidy`).

## Orientation

- `crates/kaze-edge-manifest` (`#![forbid(unsafe_code)]`) — Manifest `edge-1` Rust types (ground truth for `schema/manifest-edge-v1.schema.json` via `schemars`), closed `Expr` / `PackPlan` / layout arithmetic, 8 fail-closed static verifier rules (`verify()` Rules 1–7 producing `Verified`, plus `verify_artifacts(&Verified, ...)` Rule 8), serving contract projection (`Protocol::check(&Verified)` / `Protocol::check_with_machine`), `MachineConfig`, and `.kew` index types. Pure CPU.
- `crates/kaze-edge-mem` — Five physical arena tiers (`vram_static`, `vram_vmm`, `host_pinned`, `host_mapped`, `nvme_direct`), single-process multi-GPU contexts/P2P, Linux UMA folding (`uma_fold`) with unified OS `MemAvailable` ledger, the single unified `dlopen` `CudaDriver`/`CudaContext` (`_v2` APIs), arch-gated Linux OS syscalls + `/proc`/`/sys`/`DynLib` probes (`x86_64` + `aarch64`) isolated under `os/linux.rs` and re-exported via `kaze_edge_mem::os` (`mbind`, `move_pages`, `io_uring`, Linux AIO, `O_DIRECT`, `DynLib`, CPU/NUMA topology, host RAM/PCIe/ISA probes, `/proc/self/status`), `--ram-budget` hard ledger, `Pin-After-Fill` streaming `.safetensors` loader (including packed 4-bit `fp4e2m1`/`i4`/`u4`), and selective/post-`derive` `.kew` packer & hybrid reader.
- `crates/kaze-edge-exec` — Consumes `kaze_edge_mem::{CudaDriver, CudaContext}` and loads `libcublasLt` via `kaze_edge_mem::os::DynLib`, `.cubin` (`cuFuncGetParamInfo`) + per-arch `arch_sources` + 112-byte `KazeCpuCtx` `cpu_cabi` `.so` (`kaze_edge_cpu_abi.h`, including `parallel_for_numa`) loader, single-GPU CUDA Graph + `memop:*` `_v2` + optional `update_node` (`cuGraphExecKernelNodeSetParams_v2`), multi-GPU `DeviceExecState` + eager cross-stream `extern:peer_copy`, RAII `transient_vmm_states` borrow/reclaim, resident `cpu`/`dma`/`nvme` worker reactors, dynamic `offload_policy` (`frac_q16`) updates, multi-GPU/UMA hardware calibrator, and 4-engine critical-path telemetry.
- `crates/kaze-edge-pool` (`#![forbid(unsafe_code)]`) — Pure-CPU deterministic memory & scheduling ledger: chunk-aligned elastic VMM (`KV/GDN ⇄ ExpertCache` + `reserved_vram_bytes` + declarative VA bounds `min_pages`/`max_pages`/`initial_seqs`/`max_seqs`), `PhysicalPageAllocator` (CoW prefix sharing + VMM shrink compaction) & `SlotTable`, compressed Radix prefix tree (`PrefixKey::text` + `PrefixKey::media_patch` + Union-Find connected-component eviction), anti-expert-union-avalanche concurrency gate (with dense-model bypass), two-speed prefill + decode time-slicer (no mixed batch), session lifecycle (`tool_calls` TTL, `stop` immediate DRAM demotion, `SpillCost`), and dynamic `frac_q16` recommendation.
- `crates/kaze-edge-test` (`#![forbid(unsafe_code)]`) — Pure-CPU Static Span Diff, generic `ReplayTarget` span-by-span replay comparator, e2e logits KL / median-KL / tail-regret gate, and built-in reference-free invariants harness (zero GPU/OS crate dependencies).
- `crates/kaze-edge-serve` (`#![forbid(unsafe_code)]`) — Pure-CPU `axum` + `tokio` HTTP/SSE server (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/kv/warm`, `/v1/kv/blur`, `/v1/vram`, `/v1/pool/status`, `/v1/models`, `/stats`, `/kaze/trace/rotate`, `/health`), `B > 1` batched decode (`decode_batch`), multimodal `encode_vision` + `PrefixKey::media_patch`, `huggingface/tokenizers` + `minijinja` chat renderer (`history_tokens` boundary measurement) + declarative `tool_parser` / `reasoning_parser` driven by `manifest.chat`, async background DRAM/NVMe I/O offload, plus client-disconnect cancellation and graceful `SIGINT`/`SIGTERM` teardown (zero GPU/OS crate dependencies; drives execution via `ServeBackend`).
- `crates/kaze-edge-runtime` (`#![forbid(unsafe_code)]`) — Shared runtime orchestration layer implementing `EngineServeBackend` (`ServeBackend`), engine loading (`engine_load`), step fill staging (`fill_staging`), batched speculative decode (`spec_decode`), zero-double-buffer `SnapshotCatalog` (`snapshot_io`), VMM controller (`vmm_controller`), and `O(V)` CPU `sampler`.
- `crates/kaze-edge-trace` (`#![cfg_attr(not(feature = "cupti"), forbid(unsafe_code))]`) — Zero-privilege online serving trace ring (`StepTraceRing`), quarter-hour rotated pure-Rust Apache Parquet writer/reader, optional CUPTI probe (`--features cupti`), and monotonic trace-to-workload compiler (`compile_trace_to_workload`).
- `crates/kaze-edge-cli` (`#![forbid(unsafe_code)]`) — Thin `kaze-edge` binary split by 10 subcommands (`contract`, `verify`, `calibrate`, `pack`, `dump`, `test`, `bench`, `run`, `serve`, `workload`) and `kaze-edge.toml` config resolution.
- `include/kaze_edge_cpu_abi.h` — Frozen C11/C++17 C-ABI contract for `cpu_cabi` `.so` kernels.
- `schema/manifest-edge-v1.schema.json` — Generated JSON Schema golden checked by tests.
- `examples/minimal_offload/` — Synthetic 2-layer MoE offload fixture verifying doorbells, CUDA Graph, and CPU/GPU co-execution without large weights.
- `docs/` — Engineering contracts (`CONTRACT.md`, `architecture.md`, `manifest.md`, `cpu-abi.md`, `runtime.md`, `pool.md`, `cli-and-testing.md`, `serve.md`, `lessons.md`, `roadmap.md`). Read `docs/lessons.md` before changing CUDA Graph, VMM, NUMA, or worker sync code.

## Engineering Principles

- **Functional core, imperative shell.** Scheduling, VMM accounting, prefix trees, verification, test verdicts, and HTTP/SSE serving live in pure-CPU crates (`manifest`, `pool`, `test`, `serve`) with `#![forbid(unsafe_code)]` and deterministic unit/property tests. Hardware/OS crates (`mem`, `exec`), orchestration (`runtime`), online tracing (`trace`), and the CLI binary (`cli`) stay cleanly layered and execute plans decided by the pure core.
- **Parse, don't validate.** `verify()` constructs `Verified` (Rules 1–7; `verify_artifacts(&Verified, ...)` checks Rule 8); `Protocol::check(&Verified)` / `Protocol::check_with_machine` constructs `Protocol`. Downstream execution, CLI, and serving consume `Verified` and `Protocol` — never re-sniffing raw JSON strings or hardcoded buffer/program names.
- **Deterministic by construction.** `BTreeMap` / `BTreeSet` over `HashMap` / `HashSet` (enforced by `clippy.toml`). Same manifest, weights, and seed must produce identical outputs.
- **Clean resource teardown.** Never call `std::process::{exit, abort}` (enforced by `clippy.toml`); always return `ExitCode` from `main` so CUDA VMM mappings, resident worker threads, and `O_DIRECT` descriptors run `Drop` cleanly.
- **Every `unsafe` block states its invariant.** Workspace safety lints (`unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, `await_holding_lock`, `await_holding_refcell_ref`, `mem_forget`) are set to `"deny"` in `Cargo.toml`.
- **No compatibility shims.** When the manifest schema evolves, bump `schema_version`, regenerate `schema/manifest-edge-v*.schema.json`, and update examples cleanly.
- **Self-contained English everywhere.** Keep all code, comments, and docs in concise English with no internal milestone/phase jargon or references to untracked local notes.
- **Scratch & GPU lock hygiene (dev machines).** Place large `.kew` / NVMe `O_DIRECT` spill outputs on a dedicated NVMe scratch path (and clean them up after runs), and guard GPU tests with `flock` on shared hosts.

## Commits

- Use [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <summary>` or `<type>: <summary>` (types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`, `ci`).
- Single-line subject only: **no commit body**, **no trailers**, and **no `Co-Authored-By:`** lines.
- Keep the subject concise (imperative, lowercase, no trailing period, <= 72 chars).

Examples:

```text
feat(manifest): add edge-1 var roles and Protocol typestate
feat(mem): support selective tier .kew packing and hybrid loading
fix(serve): handle SIGINT and SIGTERM for clean resource teardown
refactor(cli): split subcommands and add kaze-edge.toml resolution
test(exec): verify multi-worker single-graph replay and node updates
docs(roadmap): document v1/v2 scope and non-goals
```

## Verification Gates

Before considering any change complete:
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace -- --test-threads=1` (includes JSON Schema golden check against `schema/manifest-edge-v1.schema.json` and `docs/CONTRACT.md` golden check; wrap under `flock` on shared GPU hosts)
4. C/C++ checks when touching `include/` or `examples/`:
   - `clang-format --dry-run --Werror include/kaze_edge_cpu_abi.h examples/minimal_offload/kernels/*`
   - `clang-tidy include/kaze_edge_cpu_abi.h examples/minimal_offload/kernels/minimal_cpu.c -- -std=c11 -Iinclude`
   - `clang-tidy include/kaze_edge_cpu_abi.h -- -std=c++17 -x c++ -Iinclude`
   - `gcc -std=c11 -Wall -Wextra -Werror -fsyntax-only include/kaze_edge_cpu_abi.h` and `g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -x c++ include/kaze_edge_cpu_abi.h`
5. GPU gates when touching `mem`, `exec`, `cli`, or `serve`: `examples/minimal_offload`, `kaze-edge test invariants`, `kaze-edge test logits`, and `compute-sanitizer --tool memcheck` (0 errors).
