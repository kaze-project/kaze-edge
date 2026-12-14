# CLI, Configuration (`kern-edge.toml`), Testing & Benchmarking

---

## 1. Eight Orthogonal CLI Commands

`kern-edge` exposes 8 non-overlapping subcommands. Global options `--config <path>` and `--target <name>` resolve defaults from the nearest `kern-edge.toml`:

| Command | Purpose |
| :--- | :--- |
| `kern-edge calibrate` | Probe GPU SM/VRAM, NUMA topology, concurrent PCIe/DRAM/CPU bandwidth, NVMe `O_DIRECT` BW, MemOp `_v2`, and VMM support → emit `machine.toml`. |
| `kern-edge pack` | Materialize local 4096B-aligned `.kew` cache from HF `.safetensors` (+ optional `--draft-weights`). Supports `--only-tier nvme_direct` (selective packing) or `--all`, plus `--run-derive` with `--ram-budget` enforcement for post-`derive` layout caching. |
| `kern-edge verify [manifest]` | Pure-CPU fail-closed static check (`verify()` Rules 1–7 + `verify_artifacts_with_options()` Rule 8) and serving `Protocol` check (unless `--no-protocol`). Supports `--machine`, `--kernels`, `--weights`, `--draft-weights`, `--kew-cache` (validating `manifest_sha256` and skipping raw `.safetensors` alignment errors for `.kew`-covered buffers), and `--json`. |
| `kern-edge dump` | Surgical bring-up debugger: runs eager on exact token IDs, exports `--after <label>:<buf>` mid-program boundary tensors (rejecting malformed `--after` arguments and disambiguating duplicate labels by call index), final `logits`, and worker mailbox traces. |
| `kern-edge test <subcmd>` | Unified correctness & regression gate (`test span`, `test logits [record \| check]`, `test invariants`) with `--json` output (see below). |
| `kern-edge bench` | Trajectory-realistic workload benchmark (`workload.toml`) with thermal-prewarmed `--compare <cand>` ABBA interleaving and 4-engine critical-path JSON `StepTelemetry` (see below). |
| `kern-edge run` | Interactive or scripted generation (`--prompt`, `--chat`, `--no-think`, `--speculative`, `--prompts-jsonl` + `--resume` for batch evaluations). |
| `kern-edge serve` | Launch the local multi-session Agent HTTP/SSE server. |

### Testing Subcommands (`test`) & Telemetry (`bench`)

- **`test span`**: Runs Manifest A vs B static Span Diff (covering calls, `Call.after`, `preserve_on_reset`, `workers`/worker ops, and `State` read/write footprints; automatically coalescing state-only differing spans forward to the earliest downstream state-reading consumer) plus sequential single-GPU capture/replay (`eng_a` → drop → `eng_b` to avoid single-GPU VRAM OOM) and self-replay noise floor.
- **`test logits [record | check]`**: Computes teacher-forced e2e logits KL (fail-closed `inf` on `NaN`/`+inf`/mismatched `-inf`), median KL, tail regret, and top-1/top-2 margin against a SHA-256 pinned baseline recording or external `.npy` oracle directory; `--compare-all-tensors` enforces cosine/KL thresholds, zero NaNs, and equal element counts.
- **`test invariants`**: Built-in reference-free invariants with explicit exit codes (`0` = Pass, `1` = Fail, `2` = Skipped / inconclusive; never masked by passing CPU checks): 2-launch Eager == CUDA Graph replay, single-chunk == multi-chunk prefill, forced LRU eviction invariance, VMM shrink/grow invariance, `--check-ram-budget-overflow` NVMe overflow invariance (automatically sizing the Pass 2 `--ram-budget` probe from Pass 1's mandatory `respect_ram_budget` host buffers so overflowable cold tables spill without starving mandatory resident RAM pools), and zero-double-buffer `SpillCost`.
- **`bench` (`--compare <cand>` & `StepTelemetry`)**: Executes `workload.toml` with thermal-prewarmed ABBA interleaving under `--compare <cand>` (or `--compare-target <name>` to resolve a `[targets.<name>]` profile from `kern-edge.toml`, including its `manifest`, `kernels`, `weights`, `draft_weights`, `kew_cache`, `ram_budget`, and `workload`, with optional CLI overrides `--compare-kernels`, `--compare-kew-cache`, `--compare-draft-weights`, `--compare-workload`, and `--no-prewarm`). Thermal prewarm runs in-place on pass 0's loaded engine (followed by sequence-state reset) to avoid a redundant full-model reload, and ABBA `scenarios[]` JSON includes full scenario geometry (`rows`, `total_rows`, `seqs`, `chunks`, `context`, `weight`). Every benchmark reports 4-engine critical-path JSON `StepTelemetry`:
  - `step_wall_ms` and `gpu_compute_ms` (GPU stream execution time across the graph via CUDA timing events)
  - `pcie_transfer_ms`, `pcie_bytes`, and `pcie_gbps` (hardware CUDA events on `dma_stream` harvested at `quiesce()`)
  - `cpu_worker_ms` and `cpu_dispatches`
  - `nvme_io_ms`, `nvme_unique_sectors`, `nvme_bytes`, and `nvme_gbps`
  - `vram_vmm_mib` and `rss_hwm_mib`
- **Unified `--json` output semantics**: Across `verify` and `test` (`span`, `logits check`, `invariants`), passing `--json` emits compact single-line JSON for machine parsing, while default output is pretty-printed for terminal readability.

---

## 2. `kern-edge.toml` (Local Workspace Binding)

`kern-edge.toml` avoids repeating path flags across commands and enforces `#[serde(deny_unknown_fields)]` fail-closed on every configuration struct. Shared settings live at the top level (`gpu`, `machine`, `nvme_dir`, `ram_budget`, `default_target`, `kew_cache_dir` [alias `kew_cache`], `weights_dir` [alias `weights`], `tokenizer_dir` [alias `tokenizer`], `kernels_dir` [alias `kernels`]) or in an optional `[defaults]` table (same fields as `[targets.*]`, including `workload`), with `[targets.default]` selected automatically when `default_target` is omitted:

```toml
gpu = 0
machine = "machine.toml"
nvme_dir = "/path/to/nvme/kern-edge-spill"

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

Select a named profile with `--target <name>`. Every CLI flag explicitly overrides `kern-edge.toml`; without a config file, all commands work directly from CLI flags.

---

## 3. Two-Tier Optimization Workflow

`kern-edge`'s testing and benchmarking commands support a two-tier iterative optimization loop:

- **Tier A (Macro Offload Topology)**: Compare offload strategies (UVA gather vs hardware DMA Copy Engine, GPU LRU vs host planner, KV quantization, speculative draft widths, `--ram-budget` policies) using `test logits` and `bench --compare` (ABBA + 4-engine critical-path telemetry).
- **Tier B (Micro Kernel & Fusion)**: Within a winning topology, optimize individual GPU `.cubin` or CPU `cpu_cabi` `.so` ops on the critical path using sub-second `test span` and `bench --compare`.
