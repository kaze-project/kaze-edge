# `kaze-edge` Documentation

Engineering contracts, architectural design, hardware lessons, and scope roadmap for `kaze-edge` — the single-machine, tiered-memory counterpart to [kaze](https://github.com/kaze-project/kaze).

## Index

### Architecture & Direction
- [Architecture & First Principles](architecture.md) — Core design principles across memory hierarchy, single-graph execution, scheduling, and session lifecycle.
- [Scope & Roadmap](roadmap.md) — Completed `edge-1` capabilities, planned platform/ecosystem extensions, and explicit non-goals.
- [Hardware & Runtime Lessons](lessons.md) — Hardware, CUDA driver, NUMA, VMM, and concurrency pitfalls (read before modifying `kaze-edge-mem`, `kaze-edge-exec`, or `kaze-edge-pool`).

### Frozen Contracts
- [Manifest (`edge-1`) & Verifier](manifest.md) — Schema structure, `Verified -> Protocol` typestates, and the 8 fail-closed static rules.
- [CPU Kernel C-ABI](cpu-abi.md) — [`include/kaze_edge_cpu_abi.h`](../include/kaze_edge_cpu_abi.h), `parallel_steal`, per-thread scratch, and NUMA affinity.

### Subsystems
- [Runtime & Five-Tier Memory](runtime.md) — Physical arenas, multi-GPU `extern:peer_copy`, UMA folding, CUDA VMM & RAII `transient_vmm_states`, `Pin-After-Fill`, selective/post-`derive` `.kew` caching, single-graph execution + `memop:*` `_v2`, and 4-engine telemetry.
- [Elastic Pool & Edge Scheduler](pool.md) — VMM `KV/GDN ⇄ ExpertCache` ledger, `PhysicalPageAllocator` (CoW + compaction) & `SlotTable`, Radix prefix tree (`PrefixKey` + Union-Find eviction), phase-separated `B >= 1` scheduling, concurrency gate, and `SpillCost`.
- [CLI, Testing & Benchmarking](cli-and-testing.md) — 8 orthogonal CLI subcommands, `kaze-edge.toml`, `test {span, logits, invariants}`, and ABBA `bench --compare`.
- [Local Agent Serving (`kaze-edge serve`)](serve.md) — Lightweight `axum` + `tokenizers` + `minijinja` frontend, OpenAI & Anthropic protocols, tool/reasoning parsers, and `/v1/kv/*` + `/v1/vram` control plane.
