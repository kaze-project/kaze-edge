# Manifest Format (`edge-1`) & Fail-Closed Verifier

`manifest.json` (`"schema_version": "edge-1"`) is the **edge-1 manifest contract** between `kaze-edge` and all model repositories. The Rust types in [`crates/kaze-edge-manifest/src/types.rs`](../crates/kaze-edge-manifest/src/types.rs) are the ground truth; [`schema/manifest-edge-v1.schema.json`](../schema/manifest-edge-v1.schema.json) is auto-generated via `schemars` and checked in tests.

All structs enforce `#[serde(deny_unknown_fields)]`. Static verification runs pure-CPU without a GPU and reports all diagnostics together.

---

## 1. Top-Level Structure

```json
{
  "schema_version": "edge-1",
  "model": "example-moe-fp8",
  "chat": { "tool_parser": "json_tag", "reasoning_parser": "think_tags" },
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

- **`chat`** (optional, opaque to executor): Closed declarative frontend parser enums and wire-grammar delimiters:
  - `tool_parser`: `"none" | "xml_function" | "json_tag" | "json_array" | "auto"`.
  - `reasoning_parser`: `"none" | "think_tags" | "auto"`.
  - Optional declarative delimiter overrides (`reasoning_open`, `reasoning_close`, `tool_open`, `tool_close`) and `media_placeholder_token` (for multimodal prompt expansion). Unknown parser names fail closed at parse time; empty delimiter/token strings fail closed in Rule 1 (`E01_CHAT_CONFIG`).
- **`moe`** (optional): Mixture-of-Experts routing geometry (`num_experts_per_layer >= 1`, `1 <= top_k <= num_experts_per_layer`) used by `kaze-edge-pool` concurrency gating. Omit for dense models so the scheduler bypasses MoE avalanche clamping.
- **`constants`** (optional): Build-time `UPPER_SNAKE_CASE` numeric constants expanded prior to validation.
- **`calib`** (optional): Load-time machine-calibrated constants bound from `machine.toml` (`[calib]` by name and `[calib_roles]` by typed `role`), baked into launch arguments and `PackPlan` at load time. Each entry declares `dtype`, `default`, `min`, `max`, and an optional unique `role` (`"offload_frac_q16" | "cpu_workers" | "kv_resident_pages" | "kv_backing_pages" | "prefill_cpu_threshold"`).
- **`MachineConfig` (`machine.toml`)**: Alongside `[calib]` / `[calib_roles]`, carries hardware capability bounds consumed during verification, loading, and multi-GPU / UMA execution:
  - `gpu.index` (default `0`), `gpu.integrated` (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0` UMA flag), and `gpu.max_shared_mem_bytes` (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`; takes precedence over SM fallback limits).
  - `host.isa` & `host.cpu_features`: Primary probed SIMD tier (`x86_64`: `avx2` / `avx_vnni` / `avx512` / `avx512_vnni` / `avx512_bf16` / `amx`; `aarch64`: `neon` / `bf16` / `i8mm` / `sve` / `sve2`; fallback `scalar`) plus full `cpu_features` bitset vector of detected ISA features (used for `arch_sources` selection).
  - `host.available_ram_mib`: Live `/proc/meminfo` `MemAvailable` snapshot in MiB (used for unified UMA budgeting).
  - `gpus` (`[[gpus]]`, optional): Full multi-GPU inventory (`Vec<GpuInfo>`); when empty, `[gpu]` is the sole device.
  - `p2p_links` (`[[p2p_links]]`, optional): Directed pairwise GPU P2P capability and measured bandwidth (`src_device`, `dst_device`, `p2p_accessible`, `bandwidth_gbps`).

---

## 2. `arenas` (Five Physical Memory Tiers)

```json
"arenas": {
  "vram":     { "tier": "vram_static", "device": 0, "uma_fold": false },
  "elastic":  { "tier": "vram_vmm",    "chunk_mib": 256, "min_mib": 1024, "device": 0, "uma_fold": false },
  "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill",
                "respect_ram_budget": true, "uma_fold": false },
  "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true, "uma_fold": false },
  "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
}
```

- **`vram_vmm.chunk_mib`**: Must be a non-zero power of two.
- **`device`** (optional `u32`, default `0`): Valid on `vram_static` and `vram_vmm` to assign arenas across multiple local GPUs inside a single process.
- **`uma_fold`** (optional `bool`, default `false`): Valid on `vram_static`, `vram_vmm`, `host_pinned`, and `host_mapped`; opts the arena into zero-copy unified memory folding on UMA devices.

---

## 3. `vars` (Explicit Roles & Graph Modes)

Variables declare bounded per-step scalars (`1 <= v <= max`, strictly ascending `buckets` when provided) with an explicit serving `role` and CUDA Graph mode:

```json
"vars": {
  "tokens":   { "max": 8192,    "role": "total_tokens", "graph_mode": "bucket",  "buckets": [1, 2, 4, 8, 16] },
  "seqs":     { "max": 8,       "role": "num_seqs",     "graph_mode": "bucket",  "buckets": [1, 2, 4, 8] },
  "max_ctx":  { "max": 1048576, "role": "max_context",  "graph_mode": "dynamic" },
  "n_media":  { "max": 8,       "role": "num_media",    "graph_mode": "dynamic" },
  "m_tokens": { "max": 4096,    "role": "media_tokens", "graph_mode": "dynamic" }
}
```

- **`role`**:
  - `"total_tokens"`: Total query token rows in the call (`num_seqs × tokens_per_seq` for decode/speculative decode, or chunk size for prefill). At most one variable.
  - `"num_seqs"`: Number of concurrent sequences in the call. At most one variable.
  - `"max_context"`: Maximum history KV length across sequences in the call. At most one variable.
  - `"num_media"`: Number of media attachments encoded in the call (multimodal vision encoding). At most one variable.
  - `"media_tokens"`: Total visual patch tokens produced or consumed in the call. At most one variable.
  - Omitted: Auxiliary scalar variable.
- **`graph_mode`**:
  - `"bucket"`: Capture one CUDA Graph per listed bucket value.
  - `"dynamic"`: Never keys graph capture; passed via device memory or scalar buffer (preferred for Persistent Fixed-Grid kernels).
  - `"update_node"`: Opt-in for non-persistent Split-K kernels whose grid scales with context length. When `buckets` is specified (e.g. `[2048, 8192, ..., 1048576]`), the runtime snaps the value up to the bucket ceiling and calls `cuGraphExecKernelNodeSetParams_v2` **only** on calls marked `"update_on": ["max_ctx"]` when the snapped bucket changes.

---

## 4. `states` & `buffers`

### States
- All state kinds accept an optional `dtype` (`StateSpec::dtype`, e.g. `bf16`, `fp8e4m3`, `f32`) used by `test span` for float-aware state grading (falling back to exact byte equality when omitted).
- `paged_tokens`: Paged KV cache (`arena`, `bytes_per_token`, `page_tokens`, optional `dtype`, optional `min_pages: Expr`, `initial_pages: Expr`, `max_pages: Expr`, optional `backing_pages: Expr` requiring `backing_arena`, optional `backing_arena`, `spill_arena`, `spill_policy`). `min_pages`, `initial_pages`, and `max_pages` forbid dynamic vars and enforce `min_pages <= initial_pages <= max_pages` (evaluated via `IntervalEnv` bounds including `Expr::Window` `{min, max}` expressions) so VMM VA reservation and elastic shrink/grow bounds are fully declarative.
- `per_seq`: Fixed per-sequence recurrent state (`arena`, `bytes_per_seq`, optional `dtype`, optional `initial_seqs: Expr`, `max_seqs: Expr` with `1 <= initial_seqs <= max_seqs` and no dynamic vars; slot 0 permanently reserved as null, reserving `(max_seqs + 1) * bytes_per_seq` VA bytes, optional backing/spill/`anchor_tokens`).
- `byte_pool`: Elastic contiguous byte pool for MoE expert caching or transient vision scratch (`arena`, `min_bytes`, optional `dtype`, optional `max_bytes: Expr` upper bound for elastic VMM sizing & `ElasticVmmLedger`, `shrink_tail_first`, optional backing/spill fields).

### Data Types (`DType`)
- Standard byte-addressed types: `bf16`, `f16`, `f32`, `fp8e4m3`, `fp8e5m2`, `fp8e8m0`, `i8`, `u8`, `i32`, `u32`, `i64`, `u64`.
- Packed sub-byte 4-bit types (`DType::bits() == 4`, packing divisor `2`): `fp4e2m1` (OCP MXFP4 E2M1), `i4`, `u4` (low nibble = even element `2i`, high nibble = odd element `2i + 1`). Storage sizing uses `DType::bits()` / `checked_bytes_for_elems` / `checked_bytes_for_shape`, requiring an even innermost dimension and even column slices (validated natively in Rule 8 and `.safetensors` loading with no `u8` bypass).

### Buffers
- `kind`: `input` | `output` | `weight` | `source` (transient input to `derive: true` programs; released via `MemoryManager::release_source_buffers` after `derive` completes or when loading a post-`derive` `.kew` cache) | `workspace` | `carry` (persists across steps).
- `overflow_arena` (optional): Requires a `host_pinned` primary arena and an `nvme_direct` overflow arena for `--ram-budget` spillover.
- `preserve_on_reset` (optional `bool`, default `false`): Valid only on `kind: "carry"`. Keeps persistent cache metadata buffers (such as MoE LRU tables) intact during per-sequence resets when `preserve_expert_cache == true`.
- `bind`: Maps `weight`/`source` buffers directly to checkpoint tensors (supporting `rows`/`cols` slices, concatenation, `interleave`, and prefixed overlays such as `"draft::..."`). Container format (`.safetensors` vs local `.kew` cache) is resolved transparently by `kaze-edge-mem`.
- `fill` (closed serving-protocol role set):
  - Inputs: `input_tokens`, `position` (strictly 1D `[total_tokens]` or 2D `[W, total_tokens]` / `[total_tokens, W]` for multi-axis positional encodings such as 3D mRoPE), `valid`, `slot`, `seq_len`, `cu_seqlens`, `page_table`, `line_table`, `token_to_seq`, `media_pixels`, `media_grid`, `media_mask`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `state_capacity` (paired with `domain.capacity_of`), `offload_policy` (dynamic `[frac_q16, promote_min_k]` refreshed on VMM resize), `ngram_ids`.
  - Vision handoff: `media_embeds` (accepts `output`, `workspace`, `carry`, or `input` buffer kinds).
  - Carry: `cache_slot_owner` (`kind: "carry"`, allowed dtypes `i32` / `i64` / `u32`), identifying the persistent cache slot-owner table for eviction/preservation verification.
  - Outputs: `output_tokens`, `accepted_count`, `logits`.
  - Batched `B > 1` decode: sampling and output fills (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `output_tokens`, `accepted_count`) accept either `[1]` or `[>= max_seqs]` vectors.

---

## 5. `modules`, `ops`, `workers`, and `programs`

- **`modules`**: SHA-256 pinned binaries (`cubin` and `cpu_cabi`). Modules may declare optional `arch_sources` (`{ "<arch>": { "source": "...", "sha256": "..." } }`, keyed by SM architecture such as `"sm_89"` / `"sm_120"` or host CPU ISA such as `"avx512_vnni"` / `"neon"`), resolved via `ModuleSpec::resolve_for_arch(arch)` with fallback to primary `(source, sha256)` and verified in Rules 1 & 8.
- **`ops`**: Typed signature with `@<arena_or_tier>` annotations and launch definitions (module launches, `memop:*`, and a closed set of 12 built-in `extern:*` operators: `extern:cublaslt_{bf16,fp8}_tn{,_acc,_f32,_f32_acc}` — where accumulating `*_acc` variants require `inout` access on accumulator `C` — `extern:dma_gather_batch`, `extern:dma_gather_2d`, `extern:nvme_gather_fixed`, and `extern:peer_copy` (`[src_buf_or_state, dst_buf_or_state, bytes]` for cross-device `vram_* -> vram_*` copies); unknown `extern:*` entries fail closed with `E01_UNKNOWN_EXTERN`), supporting unified `bytes<n>` + `pack` argument layouts across GPU and CPU kernels.
- **`workers`**: Out-of-graph resident async coprocessors (`cpu`, `dma`, `nvme`) triggered by 64B-isolated `host_mapped` doorbells (`watch` → `reads`/`writes` → `signal`). `cpu` workers support optional `scratch_bytes: Expr` (static/calib only, `4096 <= scratch_bytes <= 64 MiB`) sizing per-thread `KazeCpuCtx::thread_scratch`. In `edge-1`, `"cancelable": true` is restricted to `nvme` workers.
- **`programs`**: Flat sequential call lists with explicit lifecycle, transient VMM borrowing, and step geometry:
  - `"derive": true` — Run once during weight load; consumes `source` buffers and releases them afterward via `MemoryManager::release_source_buffers` (also released immediately when loading a post-`derive` `.kew` cache).
  - `"init": true` — Run once after load (RoPE tables, constant buffers, cache table setup). Individual calls inside `init: true` programs may set `"preserve_on_reset": true` to skip re-running during sequence resets when `preserve_expert_cache == true`.
  - `"step": { "max_seqs": N, "tokens_per_seq": "var" | 1 | K }` — Serving-callable forward step:
    - `tokens_per_seq: "var"` → variable-length chunk `prefill`
    - `tokens_per_seq: 1` → standard single-token `decode` (supports `B = 1` or `B > 1` batched decode)
    - `tokens_per_seq: K` (`K > 1`) → fused single-graph speculative decode (`spec_decode`, e.g. `K = 8` for 1 anchor + 7 draft tokens)
  - `"role": "draft" | "encode_vision"` — Optional unique role on an auxiliary program (mutually exclusive with `derive`, `init`, and `step`).
  - `"transient_vmm_states": ["..."]` — Optional list of elastic `vram_vmm` states shrinkable to `0` bytes (`E01_TRANSIENT_VMM_STATE`) that the runtime borrows before launching the program (e.g. `encode_vision`) and reclaims to `min_bytes` (`0`) automatically via RAII upon completion or error.

---

## 6. Typestate Contract: `Verified -> Protocol`

```text
JSON ──parse──▶ Manifest ──verify()──▶ Verified ──Protocol::check_with_machine()──▶ Protocol
                                          │                                            │
                                          ▼                                            ▼
                                   Engine::init(Verified)                       CLI / Serve drivers
```

- **`verify()`** constructs `Verified` by enforcing **Rules 1–7** against the manifest and optional `machine.toml`. Downstream, **`compute_layout(&Verified, Option<&MachineConfig>)`** computes verified arena layouts (including `device` and `uma_fold`), **`Engine::init(Verified)`** consumes `Verified` by value, and **`verify_artifacts(&Verified, ...)` / `verify_artifacts_with_context(&Verified, ...)`** enforces **Rule 8** against compiled binaries and weight storage:
  1. **Schema, bounds & launch invariants**:
     - Closed schema, valid references, non-overflowing bounds under `vars.max`/`calib.max` (including sub-byte packed shapes, `PagedTokens::{min_pages, initial_pages, max_pages}`, and `PerSeq::{initial_seqs, max_seqs}`), acyclic `after` indices, strictly ascending `buckets`, and power-of-two `chunk_mib`.
     - Valid `chat` delimiters (`E01_CHAT_CONFIG`), `moe`, `calib.role`, `program.role`, `transient_vmm_states` (`E01_TRANSIENT_VMM_STATE`), `preserve_on_reset`, `fill` shapes (`Fill::NgramIds`, `[1]` or `[>= max_seqs]` sampling/output fills), `overflow_arena` (`host_pinned` primary → `nvme_direct` overflow), `WorkerSpec::scratch_bytes`, `ModuleSpec::arch_sources`, and `cancelable: true` restricted to `nvme` workers.
     - Explicit `bytes<N>` `params` on `pack` launches, packed args on `cpu_cabi` launches, 8-byte aligned in-bounds worker DMA/NVMe buffer offsets, and closed `extern:*` ops (including `extern:peer_copy`).
  2. **Arena & device access isolation**:
     - GPU ops never touch `nvme_direct`; `cpu_cabi` ops never touch `vram_*` or `nvme_direct`; worker device/op pairing, worker `args` vs `reads`/`writes`, and direct `extern:*` arena isolation are enforced.
     - Same-device VRAM isolation (`E02_DEVICE_MISMATCH`) is enforced across GPU `.cubin`, `extern:cublaslt_*`, and `extern:dma_*` calls/workers; cross-device VRAM transfers must use `extern:peer_copy`.
     - `memop:*` requires a `Param` target buffer (synthesizing default `[Param(0), ...]` when `args` is omitted) on coherent `host_mapped` (`coherent: true`) or VRAM (`vram_static` / `vram_vmm`) with exact `u32`/`u64` width match, forbidding `host_pinned`, `nvme_direct`, and non-coherent `host_mapped`.
  3. **Mailbox isolation**: 64-byte cache-line isolation on all mailbox doorbells.
  4. **Lock-free doorbell liveness**: Every `memop:wait` has a strict predecessor triggering the producer worker with matching `bypass_signals`, and requires byte offset `0` on worker signal waits.
  5. **Graph replay safety**: `reset_before_exec: 0` is required on every watched/signaled mailbox flag.
  6. **Data-race freedom**: Cross-lane, cross-device (`extern:peer_copy`), and worker vector-clock verification rules out unsynchronized read/write hazards.
  7. **CUDA Graph capture soundness**:
     - Forbids host-blocking ops and rejects `dynamic` vars in `grid`, `shared_mem`, `when`, or directly in kernel `args`.
     - Requires `GraphMode::Bucket` for `when.var` under `graph: true`, and requires `update_on` on `.cubin` `Launch::Module` calls for `update_node` vars (rejected on `Launch::Builtin`).
     - Multi-lane `graph: true` programs must join all side lanes back to lane 0 before program end.
  8. **Artifact integrity** (`verify_artifacts(&Verified, ...)` / `verify_artifacts_with_context(&Verified, ...)`):
     - Verifies primary and `arch_sources` module SHA-256 checksums, ELF magic, exact `.safetensors` dtype/sub-byte shapes + `draft::` overlays, and 4096B `nvme_direct` alignment.
     - Validates selective `.kew` caches (`model`, `manifest_sha256`, separate `source_digest`, and `dtype` checks fail-closed with no legacy digest fallback), rejecting `partial: true` `.kew` as sole `--weights`.
     - At module load time (and offline via `kaze-edge verify --kernels`), verifies `.cubin` parameter layouts (`cuFuncGetParamInfo` / ELF `.nv.info.<entry>` skipping `SHT_NOBITS`, checking ordinal & alignment) and `cpu_cabi` ABI versions (`kaze_edge_cpu_abi_version()`) on the `resolve_for_arch`-selected binary fail-closed.
- `Protocol::check(&Verified)` / `Protocol::check_with_machine(&Verified, Option<&MachineConfig>)` projects typed handles for all `step`, `init`, `derive`, and auxiliary (`draft`, `encode_vision`) programs, `devices`, `transient_vmm_states` / `program_transient_vmm_states`, `moe`, `calibs_by_role`, `vars` roles (`total_tokens`, `num_seqs`, `max_context`, `num_media`, `media_tokens`), `fill` buffers (including `logits_layout`, `ngram_width`, `has_device_sampling`, and `per_seq_sampling`), `preserved_carry_buffers`, and full resolved state geometry (`StateInfo::{dtype, device, uma_fold, min_pages_resolved, max_pages_resolved, initial_seqs_resolved, max_seqs_resolved, min_bytes_resolved, initial_bytes_resolved, max_reserved_bytes_resolved}`). Downstream crates never sniff buffer, calib, or program names.
