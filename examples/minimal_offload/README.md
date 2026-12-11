# `minimal_offload` Synthetic 2-Layer Single-Graph Smoke Test

Exercises the full `kern-edge` heterogeneous execution loop on synthetic data in seconds without large checkpoints:

- 2 sequential layers inside a **single** CUDA Graph (`cuGraphLaunch == 1` per step);
- Multi-lane concurrency (`lane: 0` GPU publish + `memop:wait_u64_ge` + combine; `lane: 1` concurrent shared branch via `after` events);
- Lock-free 64B cache-line-isolated `host_mapped` doorbell (`mb.ready` / `mb.done`, `reset_before_exec: 0`) triggering a NUMA-pinned resident `cpu_cabi` worker (`parallel_steal` + 64B `thread_scratch`, reading `ctx->watch_value`);
- In-place `update_node` (`cuGraphExecKernelNodeSetParams_v2`) when `max_ctx` (`role: "max_context"`) switches buckets across replays (1 capture, 0 recaptures);
- Dynamic `fill: "state_capacity"` (`vram_vmm` elastic `expert_cache`).

## Prerequisites

- **Build**: `nvcc` (CUDA Toolkit), `gcc`, and `python3` (plus `nvidia-smi` for auto-detecting `--arch sm_XX`).
- **Verify**: `numpy`, `flock` (`util-linux`), and `compute-sanitizer` (CUDA Toolkit; omit with `--skip-sanitizer`).

## Build & Verify

`build.py` auto-detects the local GPU compute capability (or accepts `--arch sm_XX` / `--gpu <id>`) and writes the compiled `.cubin`, `.so`, and `manifest.json` into `build/` (gitignored):

```bash
cargo build --release --bin kern-edge
python3 examples/minimal_offload/build.py --gpu 0
python3 examples/minimal_offload/verify_minimal.py --gpu 0
```
