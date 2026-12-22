# Elastic Pool & Edge Scheduler (`kaze-edge-pool`)

`kaze-edge-pool` is 100% pure-CPU (`#![forbid(unsafe_code)]`) and deterministic (`BTreeMap`/`BTreeSet`). Every memory, page/slot binding, cache, and scheduling decision returns an explicit plan that `kaze-edge-exec` and `kaze-edge-serve` carry out.

---

## 1. Unified Elastic VMM Ledger (`ElasticVmmLedger`)

- `kv_vram`, recurrent state (`gdn_rec`), secondary elastic states, and `expert_cache` share a single chunk-aligned physical VRAM budget inside the `vram_vmm` arena.
- **Declarative Protocol-Driven Config**: `VmmLedgerConfig::from_protocol(&Verified, &Protocol, total_vmm_bytes, vmm_granularity_bytes)` (and `from_protocol_with_machine(..., Option<&MachineConfig>, ...)` for calibrated `BytePool::max_bytes`) consumes `StateInfo::{min_bytes_resolved, initial_bytes_resolved, max_reserved_bytes_resolved}` directly from `Protocol` for primary `PagedTokens`, `PerSeq`, `BytePool`, and secondary elastic `vram_vmm` states — zero name/capacity heuristics, emitting zero resize actions for absent states.
- **Chunk Alignment**: Aligns `chunk_bytes = align_up(manifest_chunk.max(gran), gran)` across elastic arenas so ledger resize plans match GPU `VramVmmPool::chunk_bytes()`.
- **Startup Parity, Floors & Ceilings**: Synchronizes startup state with live GPU Pass A allocations via `kv_initial_bytes` / `gdn_initial_bytes`, enforces declarative minimum physical byte floors (`kv_min_bytes` / `gdn_min_bytes`), and bounds growth with reservation ceilings (`kv_max_bytes` / `gdn_max_bytes` intersected with live VMM `reserved_bytes`).
- External desktop reservations (`POST /v1/vram`) and transient program VMM borrows (`borrowed_transient_bytes`) are tracked directly inside `ElasticVmmLedger` (`effective_total_bytes = total_aligned_bytes - reserved_vram_bytes - borrowed_transient_bytes`). Every shrink-before-grow plan enforces `kv_mapped + gdn_mapped + secondary_mapped + expert_mapped <= effective_total_bytes` and rolls back atomically on `PoolError::OutOfCapacity`.
- Each state retains a fixed virtual base address (`cuMemAddressReserve`).
- When a session needs more KV/recurrent VRAM (or an external desktop app calls `POST /v1/vram`), physical chunks unmap from the high-address tail of `expert_cache` (`shrink_tail_first: true`) while **low-address hot experts** stay intact with zero copies.
- When sessions demote to DRAM or external reservations release, chunks immediately return to `expert_cache`.
- **Dynamic `offload_policy` (`frac_q16`, `promote_min_k`) Recommendation**: Whenever VMM resizes `expert_cache`, `recommended_offload_policy` inspects `expert_residency_ratio() -> Option<f64>` (returning `None` when `BytePool::max_bytes` is omitted / unbounded, so unbounded pools keep calibrated `base_frac_q16` instead of falsely assuming `r = 1.0`) and updates the `offload_policy` scalar passed into the CUDA Graph without recapturing:
  - `None` or `r < 0.55`: keeps calibrated `base_frac_q16` with `promote_min_k = 0`, balancing PCIe vs CPU bandwidth according to calibrated $p_{\text{ov}} / (p_{\text{ov}} + c_{\text{ov}})$.
  - `0.55 <= r < 0.95`: inspects calibrated overlap share `ov_share` (from `calibrated_overlap_frac_q16`, falling back to `base_frac_q16 / 65536`). If `ov_share <= 0.25` (CPU-dominant host), preserves calibrated `base_frac_q16` with `promote_min_k = 0`; otherwise blends `frac_q16` upward toward $\max(\text{base\_frac\_q16}, \lfloor r \cdot 65536 \rfloor)$ by $\text{clamp}((\text{ov\_share} - 0.25) / 0.50, 0, 1)$ with `promote_min_k = 1` (`0.55 <= r < 0.75`) or `promote_min_k = 2` (`r >= 0.75`) to avoid high-residency hybrid crossover and small-miss CPU starvation.
  - `r >= 0.95`: shifts fully to GPU promotion (`frac_q16 = 65536`, `promote_min_k = 2`).

---

## 2. Physical Page Allocator (`PhysicalPageAllocator`) & Slot Table (`SlotTable`)

To support true multi-session `B > 1` residency, Copy-on-Write (CoW) prefix sharing, and fragmented elastic VMM shrinking without copying entire KV pools, `kaze-edge-pool` maintains deterministic physical bindings (`SessionPhysicalBinding { slot_id, page_table }`):

- **`PhysicalPageAllocator`** (0-based physical KV page IDs):
  - Atomic page allocation (`alloc_pages`) and refcounted sharing (`share_pages`) so `B > 1` concurrent active sessions share full prefix KV pages with zero duplication.
  - Copy-on-Write divergence (`cow_writable_page`): when a session writes into a shared tail page (`refcount > 1`), allocates a fresh physical page fail-closed (rolling back cleanly on exhaustion) and emits a causally ordered `PoolAction::CowCopyKvPages { moves }` action before the dependent session executes.
  - Elastic grow/shrink and tail compaction (`grow_capacity`, `shrink_capacity`, `plan_compaction_for_shrink`, `apply_compaction`): when shrinking `kv_vram` would unmap an in-use high-address page, `SessionPoolManager` emits a causally ordered `PoolAction::CompactKvPages { moves }` directly before `PoolAction::VmmResize(ShrinkState)` in the action stream so `SchedulerActor` compacts GPU pages before unmapping tail chunks.
- **`SlotTable`** (1-based recurrent slot IDs `1..=max_slots`, slot `0` permanently reserved null):
  - Allocates, tracks, and releases per-session recurrent line slots up to `LifecycleConfig::max_resident_slots` (derived from `per_seq.max_seqs_resolved`, `num_seqs.max`, and `decode.max_seqs`), preempting idle sessions cleanly when slots are exhausted.
  - Supports dynamic capacity resizing (`grow_capacity`, `shrink_capacity`) and tail compaction (`plan_compaction_for_shrink`), emitting a causally ordered `PoolAction::CompactRecurrentSlots { moves }` directly before `PoolAction::VmmResize(ShrinkState)`.

---

## 3. Compressed Radix Prefix Tree & Multimodal Prefix Keys (`RadixPrefixTree`)

- Keys are opaque `PrefixKey` values (`u64`):
  - **Text token**: `PrefixKey::text(token_id: u32)` (MSB `0`).
  - **Multimodal visual patch**: `PrefixKey::media_patch(mm_hash: u64, patch_idx: u32)` (MSB `1`), computed via deterministic 64-bit SplitMix64 mixing of `(mm_hash, patch_idx)` where `mm_hash` is the SHA-256 fingerprint of `(mime_type, raw_media_bytes)` and `patch_idx` is the 0-based visual token offset. Wired end-to-end by `kaze-edge-serve` and `kaze-edge-cli` so identical images hit the Radix prefix cache while distinct images isolate cleanly.
- **Prefill Radix Integrity**: Prefill activates sessions via `activate_session_for_prefill` (or `activate_session_keys_for_prefill_with_reusable`) without inserting uncomputed tokens into the tree; keys are committed incrementally per completed prefill chunk (`commit_session_tokens` / `commit_session_keys`), and `abort_prefill_session` rolls back uncommitted suffixes cleanly on client cancellation or backend error.
- **Semantic Anchor Checkpoints**: For recurrent models (GDN/KDA/Mamba), `kaze-edge-pool` exposes `record_anchor` / `AnchorCheckpoint` primitives to anchor checkpoints at semantic boundaries and survive Radix edge splits intact. In `kaze-edge-runtime` (`serve_backend.rs`), prefill automatically checkpoints both declarative `StateSpec::PerSeq::anchor_tokens` boundaries and configured open-reasoning suffixes (including BPE-merged and chunk-straddling variants) so stateless multi-turn clients achieve exact recurrent prefix reuse.
- **Union-Find Connected-Component Eviction**: Eviction groups sessions by shared ancestor prefixes and computes exact `reclaimable_bytes > 0` per unpinned maximal component, preventing zero-byte evictions.

---

## 4. Edge Scheduling Policy (No Mixed Batch)

1. **Strict Phase Separation**: Every step is either a pure single-graph `decode` / `spec_decode` step (at `B = 1` or batched `B > 1`) or a `prefill` step — never mixed in one forward pass. Under MoE offloading, Prefill pays a full-layer PCIe streaming floor whereas Decode touches only a few percent of experts; mixing them breaks CUDA Graph, disables lossless speculative decoding, and yields zero weight-read reuse.
2. **Two-Speed Prefill**:
   - **Short uncached tail (`N <= prefill_hybrid_max_tokens`, default `128`)**: takes the sparse CPU+GPU hybrid path instead of streaming all experts over PCIe, cutting multi-turn and tool-return TTFT.
   - **Long uncached prompt (`N > 128`)**: runs in PCIe-amortized `2K–4K` chunks via 2-layer dual-buffer streaming that preserves **low-address hot experts** (consistent with `shrink_tail_first: true`).
3. **Decode-Preferred Time-Sliced Interleaving**:
   - With no active decode sessions, prefill chunks run back-to-back at max chunk size.
   - With active decode sessions, one prefill chunk interleaves with a decode time-slice so interactive streaming never freezes. Foreground requests outrank background subagent prefills.
4. **Anti-Expert-Union-Avalanche Concurrency Gate (`ConcurrencyGate`)**:
   - Constructed from `ConcurrencyGateConfig::from_protocol(&Protocol)`: reads `(num_experts_per_layer, top_k)` from `proto.moe` and clamps `hard_max_batch` against `proto.decode.max_seqs`, `proto.num_seqs.max`, and `per_seq.max_seqs_resolved`.
   - **Dense-model bypass**: When `proto.moe` is `None`, `ConcurrencyGate::is_dense()` returns `true`, bypassing MoE avalanche and single-session speculative clamping to unlock batched `B > 1` decode up to `hard_max_batch` directly.
   - Under heavy MoE offloading ($r < 0.85$), caps concurrent unrelated decode requests (`b_max_offload`) to stay within the single-step working-set budget, preferring single-session lossless `spec_decode` (`T = 4..8`) and shared-prefix subagents.
   - At full VRAM residency ($r \ge 0.95$), opens cleanly to full `max_seqs`.

---

## 5. Session Lifecycle, Per-Session Serialization & `SpillCost`

- `tool_calls` completion → pin in VRAM for a configurable TTL (default 20 s), demoting a per-session DRAM snapshot once the TTL expires or VRAM pressure requires reclaim.
- `stop` completion or `/v1/kv/blur` → immediate demotion to Host DRAM (preserving pre-release `SessionPhysicalBinding` via `last_released_binding` / `take_released_binding` so backends with `supports_device_state_demote == true` serialize only that session's KV pages and recurrent slot while other resident slots continue decoding) and VMM reclaim to `expert_cache`. Backends reporting `supports_device_state_demote == false` transition cleanly to reclaimable `VramIdle`.
- `/v1/kv/warm` → pre-stage a cold session back into VRAM with a fresh slot and page binding before the user submits the next message, protected by a configurable warming TTL and preemptible by active requests.
- `SpillCost` admission to NVMe (`O_DIRECT` 16 MiB chunks, zero double-buffering on restore, respecting `SpillPolicy` thresholds and bounded NVMe/session LRU budgets):
  $$T_{\text{recompute}}(\text{tokens}) > 1.25 \times (T_{\text{disk\_write}} + T_{\text{disk\_read}})$$
