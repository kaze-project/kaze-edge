# Elastic Pool & Edge Scheduler (`kern-edge-pool`)

`kern-edge-pool` is 100% pure-CPU (`#![forbid(unsafe_code)]`) and deterministic (`BTreeMap`/`BTreeSet`). Every memory, cache, and scheduling decision returns an explicit plan that `kern-edge-exec` and `kern-edge-serve` carry out.

---

## 1. Unified Elastic VMM Ledger (`ElasticVmmLedger`)

- `kv_vram`, recurrent state (`gdn_rec`), and `expert_cache` share a single chunk-aligned physical VRAM budget inside the `vram_vmm` arena.
- **Protocol-Driven Config**: `VmmLedgerConfig::from_protocol(&Verified, &Protocol, total_vmm_bytes, vmm_granularity_bytes)` (and `from_protocol_with_machine(..., Option<&MachineConfig>, ...)` for calibrated `BytePool::max_bytes`) stores `Option<String>` state names from `Protocol`, emitting zero resize actions for absent states. It derives `expert_cache_max_bytes` from `StateSpec::BytePool::max_bytes` (`None`/unbounded when omitted, `Some(0)` when no `BytePool` state exists), capped via `align_down` to `chunk_bytes`.
- **Chunk Alignment**: Aligns `chunk_bytes = align_up(manifest_chunk.max(gran), gran)` across elastic arenas so ledger resize plans match GPU `VramVmmPool::chunk_bytes()`.
- **Startup Parity, Floors & Ceilings**: Synchronizes startup state with live GPU Pass A allocations via `kv_initial_bytes` / `gdn_initial_bytes`, pins fixed floors (`kv_min_bytes` / `gdn_min_bytes`) to the initialized footprint for states lacking `fill: "state_capacity"` (`0` for elastic `state_capacity` states), and bounds growth with reservation ceilings (`kv_max_bytes` / `gdn_max_bytes`).
- External desktop reservations (`POST /v1/vram`) are tracked directly as `reserved_vram_bytes` inside `ElasticVmmLedger` (`effective_total_bytes = total_aligned_bytes - reserved_vram_bytes`). Every shrink-before-grow plan enforces `kv_mapped + gdn_mapped + expert_mapped <= effective_total_bytes` and rolls back atomically on `PoolError::OutOfCapacity`.
- Each state retains a fixed virtual base address (`cuMemAddressReserve`).
- When a session needs more KV/recurrent VRAM (or an external desktop app calls `POST /v1/vram`), physical chunks unmap from the high-address tail of `expert_cache` (`shrink_tail_first: true`) while **low-address hot experts** stay intact with zero copies.
- When sessions demote to DRAM or external reservations release, chunks immediately return to `expert_cache`.
- **Dynamic `offload_policy` (`frac_q16`, `promote_min_k`) Recommendation**: Whenever VMM resizes `expert_cache`, `recommended_offload_policy` recomputes the live residency ratio $r$ and updates the `offload_policy` scalar passed into the CUDA Graph without recapturing:
  - `total_experts_bytes == 0` or `r < 0.55`: keeps calibrated `base_frac_q16` with `promote_min_k = 0`, balancing PCIe vs CPU bandwidth according to calibrated $p_{\text{ov}} / (p_{\text{ov}} + c_{\text{ov}})$.
  - `0.55 <= r < 0.95`: raises `frac_q16` to $\max(\text{base\_frac\_q16}, \lfloor r \cdot 65535 \rfloor)$ with `promote_min_k = 1` (`0.55 <= r < 0.75`) or `promote_min_k = 2` (`r >= 0.75`) to avoid high-residency hybrid crossover and small-miss CPU starvation.
  - `r >= 0.95`: shifts fully to GPU promotion (`frac_q16 = 65535`, `promote_min_k = 2`).

---

## 2. Compressed Radix Prefix Tree & Multimodal Seam (`RadixPrefixTree`)

- Keys are opaque `PrefixKey` values (`u64`):
  - **Text token**: `PrefixKey::text(token_id: u32)` (MSB `0`).
  - **Multimodal placeholder**: `PrefixKey::media_patch(mm_hash: u64, patch_idx: u32)` (MSB `1`), computed via deterministic 64-bit SplitMix64 mixing of `(mm_hash, patch_idx)` where `mm_hash` fingerprints `(raw_media_bytes || preprocess_params)` and `patch_idx` is the 0-based visual token offset. This prevents identical placeholder token IDs across different images from falsely hitting another image's KV cache without introducing VLM logic into `kern-edge-pool`.
- **Prefill Radix Integrity**: Prefill activates sessions via `activate_session_for_prefill` without inserting uncomputed tokens into the tree; tokens are committed incrementally per completed prefill chunk (`commit_session_tokens`), and `abort_prefill_session` rolls back uncommitted suffixes cleanly on client cancellation or backend error.
- **Semantic Anchor Checkpoints**: For recurrent models (GDN/KDA/Mamba), `kern-edge-pool` exposes `record_anchor` / `AnchorCheckpoint` primitives to anchor checkpoints at semantic boundaries (such as `history_end` measured by the Jinja chat renderer or tool/reasoning delimiters) and survive Radix edge splits intact; automatic delimiter anchor population in `kern-edge-serve` is not yet wired in v1.
- **Union-Find Connected-Component Eviction**: Eviction groups sessions by shared ancestor prefixes and computes exact `reclaimable_bytes > 0` per unpinned maximal component, preventing zero-byte evictions.

---

## 3. Edge Scheduling Policy (No Mixed Batch)

1. **Strict Phase Separation**: Every step is either a pure single-graph `decode` / `spec_decode` step or a `prefill` step — never mixed in one forward pass. Under MoE offloading, Prefill pays a full-layer PCIe streaming floor whereas Decode touches only a few percent of experts; mixing them breaks CUDA Graph, disables lossless speculative decoding, and yields zero weight-read reuse.
2. **Two-Speed Prefill**:
   - **Short uncached tail (`N <= prefill_hybrid_max_tokens`, default `128`)**: takes the sparse CPU+GPU hybrid path instead of streaming all experts over PCIe, cutting multi-turn and tool-return TTFT.
   - **Long uncached prompt (`N > 128`)**: runs in PCIe-amortized `2K–4K` chunks via 2-layer dual-buffer streaming that preserves **low-address hot experts** (consistent with `shrink_tail_first: true`).
3. **Decode-Preferred Time-Sliced Interleaving**:
   - With no active decode sessions, prefill chunks run back-to-back at max chunk size.
   - With active decode sessions, one prefill chunk interleaves with a decode time-slice so interactive streaming never freezes. Foreground requests outrank background subagent prefills.
4. **Anti-Expert-Union-Avalanche Concurrency Gate (`ConcurrencyGate`)**:
   - Constructed from `ConcurrencyGateConfig::from_protocol(&Protocol)`: reads `(num_experts_per_layer, top_k)` from `proto.moe` and `hard_max_batch` from `proto.decode.max_seqs` / `proto.num_seqs.max`.
   - **Dense-model bypass**: When `proto.moe` is `None`, `ConcurrencyGate::is_dense()` returns `true`, bypassing MoE avalanche and single-session speculative clamping to unlock `hard_max_batch` directly.
   - Under heavy MoE offloading ($r < 0.85$), caps concurrent unrelated decode requests (`b_max_offload`) to stay within the single-step working-set budget, preferring single-session lossless `spec_decode` (`T = 4..8`) and shared-prefix subagents.
   - At full VRAM residency ($r \ge 0.95$), opens cleanly to full `max_seqs`.

---

## 4. Session Lifecycle & `SpillCost`

- `tool_calls` completion → pin in VRAM for a configurable TTL (default 20 s), demoting a DRAM snapshot once the TTL expires or VRAM pressure requires reclaim.
- `stop` completion or `/v1/kv/blur` → immediate demotion to Host DRAM and VMM reclaim to `expert_cache` (executed synchronously on the scheduler actor thread in v1).
- `/v1/kv/warm` → pre-stage a cold session back into VRAM before the user submits the next message (executed synchronously on the scheduler actor thread in v1).
- `SpillCost` admission to NVMe (`O_DIRECT` 16 MiB chunks, zero double-buffering on restore):
  $$T_{\text{recompute}}(\text{tokens}) > 1.25 \times (T_{\text{disk\_write}} + T_{\text{disk\_read}})$$
