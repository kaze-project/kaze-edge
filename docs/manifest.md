# Manifest Format (`edge-1`) & Fail-Closed Verifier

`manifest.json` (`"schema_version": "edge-1"`) is the **edge-1 manifest contract** between `kern-edge` and all model repositories. The Rust types in [`crates/kern-edge-manifest/src/types.rs`](../crates/kern-edge-manifest/src/types.rs) are the ground truth; [`schema/manifest-edge-v1.schema.json`](../schema/manifest-edge-v1.schema.json) is auto-generated via `schemars` and checked in tests.

All structs enforce `#[serde(deny_unknown_fields)]`. Static verification runs pure-CPU without a GPU and reports all diagnostics together.

---

## 1. Top-Level Structure

```json
{
  "schema_version": "edge-1",
  "model": "example-moe-fp8",
  "chat": { "tool_parser": "hermes", "reasoning_parser": "think_tags" },
  "moe": { "num_experts_per_layer": 256, "top_k": 8 },
  "constants": { ... },
  "calib": { ... },
  "arenas": { ... },
  "vars": { ... },
  "states": { ... },
  "buffers": { ... },
  "modules": { ... },
  "ops": { ... },
  "workers": { ... },
  "programs": { ... }
}
```

- **`chat`** (optional, opaque to executor): Closed declarative frontend parser enums (`tool_parser`: `"none" | "qwen3_coder" | "hermes" | "auto"`, `reasoning_parser`: `"none" | "think_tags" | "auto"`, optional `tool_call_end_token`). Unknown parser names fail closed at parse time.
- **`moe`** (optional): Mixture-of-Experts routing geometry (`num_experts_per_layer >= 1`, `1 <= top_k <= num_experts_per_layer`) used by `kern-edge-pool` concurrency gating. Omit for dense models so the scheduler bypasses MoE avalanche clamping.
- **`constants`** (optional): Build-time `UPPER_SNAKE_CASE` numeric constants expanded prior to validation.
- **`calib`** (optional): Load-time machine-calibrated constants bound from `machine.toml` (`[calib]` by name and `[calib_roles]` by typed `role`), baked into launch arguments and `PackPlan` at load time. Each entry declares `dtype`, `default`, `min`, `max`, and an optional unique `role` (`"offload_frac_q16" | "cpu_workers" | "kv_resident_pages" | "kv_backing_pages" | "prefill_cpu_threshold"`).
- **`MachineConfig` (`machine.toml`)**: Alongside `[calib]` / `[calib_roles]`, carries hardware capability bounds consumed during verification and loading:
  - `gpu.max_shared_mem_bytes`: Probed via `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`; takes precedence over SM fallback limits.
  - `host.isa`: Probed SIMD tier (`x86_64`: `avx2` / `avx_vnni` / `avx512` / `avx512_vnni` / `avx512_bf16` / `amx`; `aarch64`: `neon` / `bf16` / `i8mm` / `sve` / `sve2`; fallback `scalar`).

---

## 2. `arenas` (Five Physical Memory Tiers)

```json
"arenas": {
  "vram":     { "tier": "vram_static" },
  "elastic":  { "tier": "vram_vmm",    "chunk_mib": 256, "min_mib": 1024 },
  "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill",
                "wddm_fallback": "staging", "respect_ram_budget": true },
  "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
  "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
}
```

- **`vram_vmm.chunk_mib`**: Must be a non-zero power of two.

---

## 3. `vars` (Explicit Roles & Graph Modes)

Variables declare bounded per-step scalars (`1 <= v <= max`, strictly ascending `buckets` when provided) with an explicit serving `role` and CUDA Graph mode:

```json
"vars": {
  "tokens":  { "max": 8192,    "role": "total_tokens", "graph_mode": "bucket",  "buckets": [1, 2, 4, 8, 16] },
  "seqs":    { "max": 8,       "role": "num_seqs",     "graph_mode": "bucket",  "buckets": [1, 2, 4, 8] },
  "max_ctx": { "max": 1048576, "role": "max_context",  "graph_mode": "dynamic" }
}
```

- **`role`**:
  - `"total_tokens"`: Total query token rows in the call (`num_seqs × tokens_per_seq` for decode/speculative decode, or chunk size for prefill). At most one variable.
  - `"num_seqs"`: Number of concurrent sequences in the call. At most one variable.
  - `"max_context"`: Maximum history KV length across sequences in the call. At most one variable.
  - Omitted: Auxiliary scalar variable.
- **`graph_mode`**:
  - `"bucket"`: Capture one CUDA Graph per listed bucket value.
  - `"dynamic"`: Never keys graph capture; passed via device memory or scalar buffer (preferred for Persistent Fixed-Grid kernels).
  - `"update_node"`: Opt-in for non-persistent Split-K kernels whose grid scales with context length. When `buckets` is specified (e.g. `[2048, 8192, ..., 1048576]`), the runtime snaps the value up to the bucket ceiling and calls `cuGraphExecKernelNodeSetParams_v2` **only** on calls marked `"update_on": ["max_ctx"]` when the snapped bucket changes.

---

## 4. `states` & `buffers`

### States
- `paged_tokens`: Paged KV cache (`arena`, `bytes_per_token`, `page_tokens`, optional `initial_pages: Expr`, optional `backing_pages: Expr` requiring `backing_arena`, optional `backing_arena`, `spill_arena`, `spill_policy`).
- `per_seq`: Fixed per-sequence recurrent state (`arena`, `bytes_per_seq`, slot 0 permanently reserved as null, optional backing/spill/`anchor_tokens`).
- `byte_pool`: Elastic contiguous byte pool for MoE expert caching (`arena`, `min_bytes`, optional `max_bytes: Expr` upper bound for elastic VMM sizing & `ElasticVmmLedger`, `shrink_tail_first`, optional backing/spill fields).

### Buffers
- `kind`: `input` | `output` | `weight` | `source` (transient input to `derive: true` programs; released via `MemoryManager::release_source_buffers` after `derive` completes or when loading a post-`derive` `.kew` cache) | `workspace` | `carry` (persists across steps).
- `overflow_arena` (optional): Requires a `host_pinned` primary arena and an `nvme_direct` overflow arena for `--ram-budget` spillover.
- `preserve_on_reset` (optional `bool`, default `false`): Valid only on `kind: "carry"`. Keeps persistent cache metadata buffers (such as MoE LRU tables) intact during per-sequence resets when `preserve_expert_cache == true`.
- `bind`: Maps `weight`/`source` buffers directly to checkpoint tensors (supporting `rows`/`cols` slices, concatenation, `interleave`, and prefixed overlays such as `"draft::..."`). Container format (`.safetensors` vs local `.kew` cache) is resolved transparently by `kern-edge-mem`.
- `fill` (closed serving-protocol role set):
  - Inputs: `input_tokens`, `position` (strictly 1D `[total_tokens]` or 2D `[W, total_tokens]` where axis 0 is a static constant `W >= 1` and axis 1 matches `total_tokens` or a static count, e.g. 3D mRoPE), `valid`, `slot`, `seq_len`, `cu_seqlens`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `state_capacity` (paired with `domain.capacity_of`), `offload_policy` (dynamic `[frac_q16, promote_min_k]` refreshed on VMM resize), `ngram_ids`.
  - Carry: `cache_slot_owner` (`kind: "carry"`, allowed dtypes `i32` / `i64` / `u32`), identifying the persistent cache slot-owner table for eviction/preservation verification.
  - Outputs: `output_tokens`, `accepted_count`, `logits`.

---

## 5. `modules`, `ops`, `workers`, and `programs`

- **`modules`**: SHA-256 pinned binaries (`cubin` and `cpu_cabi` are implemented; `hsaco`/`metallib` are reserved for future GPU backends; unimplemented `tvm_ffi` modules and `TensorMap` pack sources are rejected fail-closed by `verify()`).
- **`ops`**: Typed signature with `@<arena_or_tier>` annotations and launch definitions (module launches, `memop:*`, and a closed set of 11 built-in `extern:*` operators: `extern:cublaslt_{bf16,fp8}_tn{,_acc,_f32,_f32_acc}`, `extern:dma_gather_batch`, `extern:dma_gather_2d`, `extern:nvme_gather_fixed`; unknown `extern:*` entries fail closed with `E01_UNKNOWN_EXTERN`), supporting unified `bytes<n>` + `pack` argument layouts across GPU and CPU kernels.
- **`workers`**: Out-of-graph resident async coprocessors (`cpu`, `dma`, `nvme`) triggered by 64B-isolated `host_mapped` doorbells (`watch` → `reads`/`writes` → `signal`). In v1, `"cancelable": true` is restricted to `nvme` workers.
- **`programs`**: Flat sequential call lists with explicit lifecycle and step geometry:
  - `"derive": true` — Run once during weight load; consumes `source` buffers and releases them afterward via `MemoryManager::release_source_buffers` (also released immediately when loading a post-`derive` `.kew` cache).
  - `"init": true` — Run once after load (RoPE tables, constant buffers, cache table setup). Individual calls inside `init: true` programs may set `"preserve_on_reset": true` to skip re-running during sequence resets when `preserve_expert_cache == true`.
  - `"step": { "max_seqs": N, "tokens_per_seq": "var" | 1 | K }` — Serving-callable forward step:
    - `tokens_per_seq: "var"` → variable-length chunk `prefill`
    - `tokens_per_seq: 1` → standard single-token `decode`
    - `tokens_per_seq: K` (`K > 1`) → fused single-graph speculative decode (`spec_decode`, e.g. `K = 8` for 1 anchor + 7 draft tokens)
  - `"role": "draft" | "encode_vision"` — Optional unique role on an auxiliary program (mutually exclusive with `derive`, `init`, and `step`).

---

## 6. Typestate Contract: `Verified -> Protocol`

```text
JSON ──parse──▶ Manifest ──verify()──▶ Verified ──Protocol::check_with_machine()──▶ Protocol
                                          │                                            │
                                          ▼                                            ▼
                                   Engine::init(Verified)                       CLI / Serve drivers
```

- **`verify()`** constructs `Verified` by enforcing **Rules 1–7** against the manifest and optional `machine.toml`. Downstream, **`compute_layout(&Verified, Option<&MachineConfig>)`** computes verified arena layouts, **`Engine::init(Verified)`** consumes `Verified` by value, and **`verify_artifacts(&Verified, ...)` / `verify_artifacts_with_options(&Verified, ...)`** enforces **Rule 8** against compiled binaries and weight storage:
  1. **Schema, bounds & launch invariants**:
     - Closed schema, valid references, non-overflowing bounds under `vars.max`/`calib.max`, acyclic `after` indices, strictly ascending `buckets`, and power-of-two `chunk_mib`.
     - Valid `moe`, `calib.role`, `program.role`, `preserve_on_reset`, and `fill` shapes (`Fill::NgramIds` validated against `total_tokens.max`), `overflow_arena` (`host_pinned` primary → `nvme_direct` overflow), and `cancelable: true` restricted to `nvme` workers in v1.
     - Explicit `bytes<N>` `params` on `pack` launches, packed args on `cpu_cabi` launches, 8-byte aligned in-bounds worker DMA/NVMe buffer offsets, and closed `extern:*` ops.
  2. **Arena access isolation**:
     - GPU ops never touch `nvme_direct`; `cpu_cabi` ops never touch `vram_*` or `nvme_direct`; worker device/op pairing, worker `args` vs `reads`/`writes`, and direct `extern:*` arena isolation are enforced.
     - `memop:*` requires a `Param` target buffer (synthesizing default `[Param(0), ...]` when `args` is omitted) on coherent `host_mapped` (`coherent: true`) or VRAM (`vram_static` / `vram_vmm`) with exact `u32`/`u64` width match, forbidding `host_pinned`, `nvme_direct`, and non-coherent `host_mapped`.
  3. **Mailbox isolation**: 64-byte cache-line isolation on all mailbox doorbells.
  4. **Lock-free doorbell liveness**: Every `memop:wait` has a strict predecessor triggering the producer worker with matching `bypass_signals`, and requires byte offset `0` on worker signal waits.
  5. **Graph replay safety**: `reset_before_exec: 0` is required on every watched/signaled mailbox flag.
  6. **Data-race freedom**: Cross-lane and worker vector-clock verification rules out unsynchronized read/write hazards.
  7. **CUDA Graph capture soundness**:
     - Forbids host-blocking ops and rejects `dynamic` vars in `grid`, `shared_mem`, `when`, or directly in kernel `args`.
     - Requires `GraphMode::Bucket` for `when.var` under `graph: true`, and requires `update_on` on `.cubin` `Launch::Module` calls for `update_node` vars (rejected on `Launch::Builtin`).
     - Multi-lane `graph: true` programs must join all side lanes back to lane 0 before program end.
  8. **Artifact integrity** (`verify_artifacts(&Verified, ...)` / `verify_artifacts_with_options(&Verified, ...)`):
     - Verifies module SHA-256 checksums, ELF magic, `.safetensors` + `draft::` overlays, and 4096B `nvme_direct` alignment.
     - Validates selective `.kew` caches (`model`, `manifest_sha256`, and `dtype` checks), rejecting `partial: true` `.kew` as sole `--weights`.
     - At module load time, verifies `.cubin` parameter layouts (`cuFuncGetParamInfo`) and `cpu_cabi` ABI versions (`kern_edge_cpu_abi_version()`) fail-closed.
- `Protocol::check(&Verified)` / `Protocol::check_with_machine(&Verified, Option<&MachineConfig>)` projects typed handles for all `step`, `init`, `derive`, and auxiliary (`draft`, `encode_vision`) programs, `moe`, `calibs_by_role`, `vars` roles, `fill` buffers (including shape-derived `ngram_width` and `has_device_sampling`), `preserved_carry_buffers`, and typed state names (`kv_state`/`paged_states`, `per_seq_state`/`per_seq_states`, `byte_pool_state`/`byte_pool_states`). Downstream crates never sniff buffer, calib, or program names.
