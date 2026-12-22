# CLI, Configuration (`kaze-edge.toml`), Testing & Benchmarking

---

## 1. Ten Orthogonal CLI Commands

`kaze-edge` exposes 10 non-overlapping subcommands. Global options `--config <path>` and `--target <name>` resolve defaults from the nearest `kaze-edge.toml`:

| Command | Purpose |
| :--- | :--- |
| `kaze-edge contract` | Print the machine-readable v1 runtime contract (`control_plane_version = 1`, `schema_version = "edge-1"`, `cpu_abi_version = 1`, `cpu_ctx_bytes = 112`, builtins, dtypes, fills, and hard constraints; supports `--json`). |
| `kaze-edge calibrate` | Probe primary and multi-GPU SM/VRAM/UMA (`integrated`), pairwise P2P links, NUMA topology, live `available_ram_mib`, concurrent PCIe/DRAM/CPU bandwidth, NVMe `O_DIRECT` BW, MemOp `_v2`, and VMM support → emit `machine.toml` (supports `--json`). |
| `kaze-edge pack` | Materialize local 4096B-aligned `.kew` cache from HF `.safetensors` (+ optional `--draft-weights` and repeatable `--weight-overlay <prefix>=<dir>`) with atomic temp-file + `fsync` + `rename` writes. Supports `--only-tier nvme_direct` (selective packing) or `--all`, plus `--run-derive` (mutually exclusive with `--only-tier`) with `--ram-budget` enforcement for post-`derive` layout caching, binding resolved calibration constants and `derive` module hashes into `index.manifest_sha256` and source `.safetensors` digests into `index.source_digest` (supports `--json`). |
| `kaze-edge verify [manifest]` | Pure-CPU fail-closed static check (`verify()` Rules 1–7 + `verify_artifacts_with_context()` Rule 8) and serving `Protocol` check (unless `--no-protocol`), summarizing `devices`, `logits_layout`, `per_seq_sampling`, `encode_vision`, and `transient_vmm_states`. Supports `--machine`, `--kernels`, `--check-abi` (verifying ELF64 `.cubin` `.nv.info.<entry>` and `cpu_cabi` `.so` ABI v1 across all `arch_sources` without a GPU), `--weights`, `--draft-weights`, `--weight-overlay <prefix>=<dir>`, `--kew-cache`, and `--json`. |
| `kaze-edge dump` | Surgical bring-up debugger: runs eager on exact token IDs (automatically priming via `--prefill-first` with optional `--decode-tokens` when dumping `decode`/`spec_decode` on multi-token prompts), exports `--after <label>:<buf>` mid-program boundary tensors (rejecting malformed `--after` arguments and disambiguating duplicate labels by call index), final `logits`, and per-step 4-engine worker telemetry traces (`--trace-workers`; supports `--json`). |
| `kaze-edge test <subcmd>` | Unified correctness & regression gate (`test span`, `test logits [record \| check]`, `test invariants`) with `--json` output (see below). |
| `kaze-edge bench` | Trajectory-realistic workload benchmark (strict `#[serde(deny_unknown_fields)]` `workload.toml`) with thermal-prewarmed `--compare <cand>` ABBA interleaving (`--screen-first`, `--screen-min-delta-pct`, `--fail-on-dropped`, `--watchdog-secs`, `--json`), automatic per-scenario elastic `vram_vmm` resizing (unless `--kv-resident` is pinned), and 4-engine critical-path JSON `StepTelemetry` (see below). |
| `kaze-edge run` | Interactive or scripted generation (`--prompt`, `--chat`, `--no-think`, `--speculative`, `--prompts-jsonl` + `--resume` for batch evaluations, `--cycle-update-node-vars` for Split-K `update_node` bucket cycling, `--json`) with automatic elastic `vram_vmm` resizing when `--kv-resident` is omitted. |
| `kaze-edge serve` | Launch the local multi-session Agent HTTP/SSE server (with optional zero-privilege online tracing via `--trace --trace-dir <dir> [--trace-port <p>] [--trace-spans] [--trace-gpu-kernels]`). |
| `kaze-edge workload` | Compile rotated `*.steps.parquet` serving traces (`--manifest <m> [--machine <m>] --trace <dir> --out <workloads/serve.toml> --json`) into a SHA-256 verified, monotonically sorted (`context * seqs` non-decreasing) `workload.toml`. |

### Testing Subcommands (`test`) & Telemetry (`bench`)

- **`test span`**: Runs Manifest A vs B static Span Diff (covering global declarations, `buffers`, `derive`/`init` programs, calls, `op.scratch`, `Call.after`, `preserve_on_reset`, `workers`/worker ops, and `State` read/write footprints; automatically expanding bidirectional `[trigger..wait]` worker envelopes and coalescing state-only differing spans forward to the earliest downstream state-reading consumer) plus sequential single-GPU capture/replay (`eng_a` → drop → `eng_b`), prefill-primed `decode` replay, exact integer buffer comparison, direct `State` capture via `copy_state_d2h`, explicit `inconclusive_reasons`, and self-replay noise floor.
- **`test logits [record | check]`**: Computes teacher-forced e2e logits KL (fail-closed `inf` on `NaN`/`+inf`/mismatched `-inf`), median KL, tail regret, and top-1/top-2 margin against a SHA-256 verified `recording.json` (verified on both reference and candidate sides) or external C-order `.npy` oracle directory. Supports `--questions`/`--prompts`, `--max-prompts`, `--rows`, `--capacity`, `--logits-buffer`, `--steps`/`--max-tokens`, `--seed`, `--kl`/`--kl-threshold` (gates `mean_kl`), `--max-kl` (optional per-step `max_kl` ceiling), `--median-kl`, `--max-regret-1`, and `--compare-all-tensors`.
- **`test invariants`**: Built-in reference-free invariants with explicit exit codes (`0` = Pass / NotApplicable, `1` = Fail, `2` = Skipped / inconclusive; never masked by passing CPU checks) and strict default tolerances (`cos >= 0.9999`, `kl <= 1e-4`). By default, runs the canonical `I1..I5` suite: `I1_chunk_invariance` (single-chunk == multi-chunk prefill crossing `>= 2 * page_tokens + 7` page boundaries), `I2_program_equivalence` (`prefill` == `decode` step equivalence), `I3_graph_equivalence` (multi-step/multi-bucket Eager == CUDA Graph replay), `I4_batch_isolation` (independent `B=2` sequences with distinct history tails and non-overlapping `Fill::PageTable` rows), and `I5_vmm_elasticity` (cache-preserving VMM shrink/grow invariance aligned to VMM `chunk_bytes`, reporting `NotApplicable` / exit `0` on dense models without `BytePool` or `< 1` shrinkable chunk unless `--check-vmm-resize` is forced). Extended checks are opt-in via `--check-lru-eviction`, `--check-spill-admissibility`, `--check-ram-budget-overflow`, `--check-spill-odirect`, or `--check-all` (the RAM-budget probe automatically sizes Pass 2 from Pass 1's mandatory `respect_ram_budget` host buffers and reports `NotApplicable` under `--check-all` when no `overflow_arena` exists).
- **`bench` (`--compare <cand>` & `StepTelemetry`)**: Executes `workload.toml` with fail-closed scenario-set and `(weight, context, seqs)` parity checks and strictly palindromic `A, B, B, A` blocks per `--abba-rounds` (default `1` → `A, B, B, A`) under `--compare <cand>` (or `--compare-target <name>` to resolve a `[targets.<name>]` profile from `kaze-edge.toml`, with optional CLI overrides `--compare-kernels`, `--compare-kew-cache`, `--compare-draft-weights`, `--compare-workload`, and `--no-prewarm`). Every pass runs symmetric thermal prewarming (or enforces at least 2 warmup iterations under `--no-prewarm`), cold prefill iterations reset sequence state cleanly, `context > prefill_rows` pre-populates the cached prefix before timing the tail chunk, latency reports exact percentile `p95_us` / `ref_p95_ms` / `cand_p95_ms` plus `spread_pct`/`cv_pct` variance diagnostics, each scenario reports live `vmm_kv_mib` / `vmm_expert_mib` / `offload_frac_q16`, ABBA reports side-isolated `ref_load_stats` / `cand_load_stats` (with per-side instantaneous `rss_mib`, `vram_static_mib`, and `total_ms`), and `spec_decode` executes the full `SpecDecodeStep` contract (`mean_accepted_tokens`, `verify_tok_s` vs `effective_tok_s`, requiring `--prompt`/`--tokens` unless `--synthetic-verify` is explicitly set). Every benchmark reports 4-engine critical-path JSON `StepTelemetry` from the median-latency iteration's paired snapshot with bandwidth computed from unrounded floats before display rounding:
  - `step_wall_ms` (full `run_program` wall-clock duration), `gpu_stream_wall_ms` (CUDA timing events across the GPU stream), `gpu_wait_ms` (host-sync wait time), and `gpu_active_ms` (`gpu_compute_ms`, estimated active GPU compute time excluding wait spans)
  - `pcie_transfer_ms` (max span across parallel DMA workers), `pcie_transfer_sum_ms`, `pcie_bytes` (excluding `DtoD`), and `pcie_gbps` (hardware CUDA events on `dma_stream` harvested at `quiesce()`)
  - `cpu_worker_ms`, `cpu_worker_sum_ms`, and `cpu_dispatches`
  - `nvme_io_ms`, `nvme_io_sum_ms`, `nvme_unique_sectors`, `nvme_bytes`, and `nvme_gbps`
  - `vram_vmm_mib` and `rss_hwm_mib`
- **Multi-GPU & Weight Overlays**: `--gpu` accepts either a single ordinal (`--gpu 0`) or a comma-separated list (`--gpu 0,1`) mapping logical manifest `Arena::device` indices to physical CUDA ordinals for `verify`, `workload`, `pack`, `dump`, `test`, `bench`, `run` and `serve`. Repeatable `--weight-overlay <prefix>=<dir>` binds additional named checkpoint directories alongside `--weights` and `--draft-weights`.
- **Unified `--json` output semantics**: Across all 10 commands (`contract`, `calibrate`, `pack`, `verify`, `dump`, `test`, `bench`, `run`, `workload`), passing `--json` emits compact single-line JSON for machine parsing (including structured `{"pass": false, ...}` error JSON on failure), while default output is pretty-printed for terminal readability. See [`docs/CONTRACT.md`](CONTRACT.md) for the exact v1 schemas.

---

### Replaying speculative traces

Online traces store step geometry and counters. Supply a representative JSON array of unsigned token IDs separately when a trace contains speculative rounds.

```bash
kaze-edge workload --manifest manifest.json --machine machine.toml --gpu 0 \
  --trace traces --spec-tokens prompt_ids.json --out workloads/serve.toml --json
```

Each speculative scenario needs a program of the declared width `K` and at least `max(context - K, 1)` real token IDs. The compiler writes the required slice to the resulting TOML, so use shareable fixtures. A missing or short fixture fails before replacing the output. For direct benchmarks, supply scenario `tokens` or `prompt`, or use `--tokens` or `--prompt`.

The benchmark replays the prefix before each measured round. Every sequence has stable pages and a separate sampling result. `seq_len` includes the seed at `base_pos`, while `max_context` covers the complete verification window. For counts `[4, 1]` with `B = 2` and `K = 4`, `mean_accepted_tokens` is 2.5 and `effective_tok_s` is five eighths of `verify_tok_s`. Synthetic runs without a prompt report raw verification throughput only. Use real prompts for optimization gates.

For heterogeneous GPUs, pass the same ordered `--gpu` list and calibrated machine inventory to each command. An op used on multiple devices must fit the shared memory limit of every selected dispatch target.

## 2. `kaze-edge.toml` (Local Workspace Binding)

`kaze-edge.toml` avoids repeating path flags across commands and enforces `#[serde(deny_unknown_fields)]` fail-closed on every configuration struct. Shared settings live at the top level (`gpu`, `machine`, `nvme_dir`, `ram_budget`, `default_target`, `kew_cache_dir` [alias `kew_cache`], `weights_dir` [alias `weights`], `tokenizer_dir` [alias `tokenizer`], `kernels_dir` [alias `kernels`]) or in an optional `[defaults]` table (same fields as `[targets.*]`, including `workload`), with `[targets.default]` selected automatically when `default_target` is omitted:

```toml
gpu = 0
machine = "machine.toml"
nvme_dir = "/path/to/nvme/kaze-edge-spill"

[targets.default]
manifest      = "manifests/model_uva.json"
reference     = "manifests/model_ref.json"
kernels       = "build"
weights       = "/path/to/model-weights"
draft_weights = "/path/to/draft-weights"
tokenizer     = "/path/to/model-weights"
kew_cache     = "/path/to/nvme/model-nvme.kew"
workload      = "workload.toml"
```

Select a named profile with `--target <name>`. Every CLI flag explicitly overrides `kaze-edge.toml`; without a config file, all commands work directly from CLI flags.

---

## 3. Two-Tier Optimization Workflow

`kaze-edge`'s testing and benchmarking commands support a two-tier iterative optimization loop:

- **Tier A (Macro Offload Topology)**: Compare offload strategies (UVA gather vs hardware DMA Copy Engine, GPU LRU vs host planner, KV quantization, speculative draft widths, `--ram-budget` policies) using `test logits` and `bench --compare` (ABBA + 4-engine critical-path telemetry).
- **Tier B (Micro Kernel & Fusion)**: Within a winning topology, optimize individual GPU `.cubin` or CPU `cpu_cabi` `.so` ops on the critical path using sub-second `test span` and `bench --compare`.
