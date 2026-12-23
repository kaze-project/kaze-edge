# kaze-edge Control Plane Contract (v1)

Single-page machine-verified contract for `kaze-edge` (`schema_version: "edge-1"`, `control_plane_version: 1`). Generated and CI-verified against `RuntimeContract::current()`.

## Control Plane Verbs (v1)

| Verb | Command | Exit Codes |
|---|---|---|
| `contract` | `kaze-edge contract --json` | `0` |
| `calibrate` | `kaze-edge calibrate --gpu <g> --out <machine.toml> [--json]` | `0` ok, `1` error |
| `verify` | `kaze-edge verify <manifest> [--kernels <dir>] [--machine <m>] [--gpu <g>] [--check-abi] --json` | `0` pass, `1` fail |
| `test invariants` | `kaze-edge test invariants --manifest <m> --kernels <k> --gpu <g> [--machine <m>] --weights <w> [--draft-weights <d>] [--check-all] --json` | `0` pass, `1` fail, `2` skip |
| `test span` | `kaze-edge test span --ref <mA> --cand <mB> --kernels <kA> --cand-kernels <kB> --gpu <g> [--machine <m>] --weights <w> [--draft-weights <d>] --json` | `0` pass, `1` fail, `2` inconclusive |
| `test logits` | `kaze-edge test logits {record\|check} ... --json` | `0` pass, `1` fail |
| `bench` | `kaze-edge bench --manifest <mA> --kernels <kA> --compare <mB> --compare-kernels <kB> --workload <wl> --gpu <g> --abba-rounds <N> [--machine <m>] --weights <w> [--draft-weights <d>] [--screen-first --screen-min-delta-pct <f64>] [--fail-on-dropped] [--watchdog-secs <u64>] --json` | `0` ok, `1` error |
| `serve` / `workload` | `kaze-edge serve --trace --trace-dir <dir> [--trace-port <p>] [--trace-spans] [--trace-gpu-kernels]` / `kaze-edge workload --manifest <m> [--machine <m>] [--gpu <g>] [--spec-acceptance <mode>] [--mean-accept-length <n> \| --accept-length-probs <p1,...,pK>] [--acceptance-seed <u32>] [--spec-tokens <ids.json>] --trace <dir> --out <workloads/serve.toml> --json` | `0` ok, `1` error |

## JSON Schemas & ABI Notes

- **`verify --json`** (always valid JSON on both pass and fail):
  `{"pass": bool, "errors": [...], "warnings": [...], "abi_mismatches": [{"op": "...", "param_idx": 0, "manifest_bytes": 4, "binary_bytes": 8, "offset": 24}]}`
- **`cpu_cabi` ABI symbol check (`--check-abi`)**: compiled `.so` modules may export `uint32_t <entry>__abi_args_size(void)` so `verify --check-abi` cross-checks packed `args_pack` byte size before execution.
- **`test invariants --json`** (canonical IDs `I1_chunk_invariance`, `I2_program_equivalence`, `I3_graph_equivalence`, `I4_batch_isolation`, `I5_vmm_elasticity`; optional flags: `--check-chunk-prefill`, `--check-lru-eviction`, `--check-vmm-resize`, `--check-ram-budget-overflow`, `--check-spill-admissibility`, `--check-spill-odirect`, `--check-all`; status `"pass"|"not_applicable"|"fail"|"skip"`):
  `{"pass": bool, "invariants": [{"id": "I1_chunk_invariance", "status": "pass", ...}]}`
  Note: `hard_constraints.byte_pool_min_bytes` (`64 MiB`) is the production `I5` elasticity floor for real models; synthetic test manifests may declare smaller `min_bytes`.
- **`test span --json`**:
  `{"pass": bool, "verdict": "pass"|"fail"|"inconclusive", "spans": [...]}`
- **`test logits check --json`** (`--kl` gates `mean_kl`; optional `--max-kl` gates per-step `max_kl`):
  `{"pass": bool, "reason": "ok", "logits": {"mean_kl": f64, "median_kl": f64, "p99_kl": f64, "max_kl": f64, "flips": u64, "regret_gt_1": u64, "max_regret": f64, "noise_floor": f64}}`
- **`bench --compare --json`**:
  `{"mode": "abba_compare", "screen_rejected": bool, "consistent_pairs": bool, "delta_pct": f64, "ref": {"weighted": f64, "effective_context": u64, "effective_seqs": u64, "dropped": u64, "vram_static_mib": f64, "rss_mib": f64, "load_ms": f64}, "cand": {...}, "scenarios": [...], "passes": [...]}`
- Each `spec_decode` scenario reports `acceptance` and `verify_tok_s`. `forced` echoes `acceptance_seed` and the selected `mean_accept_length` or `accept_length_probs`. It reports `mean_forced_tokens` and `simulated_tok_s` for `timing_scope = "draft_verify"`. `natural` adds `mean_accepted_tokens` and `effective_tok_s`. `raw_verify` measures only verification. Comparisons prefix both sides' metrics with `ref_` and `cand_`.
- **`workload --trace --json`** (`[[scenarios]]` sorted in monotonically non-decreasing `context * seqs` order):
  `{"pass": true, "steps": u64, "buckets": u64, "dropped": u64, "fidelity_pct": f64, "worst_bucket": "...", "out": "workloads/serve.toml"}`
- **HTTP Serving (`kaze-edge serve`)**:
  - `GET /v1/models` & `GET /v1/models/{id}`: include `"max_model_len"` from manifest `max_context` (`null` when unbounded).
  - `POST /tokenize`: accepts vLLM (`{"model", "prompt", "add_special_tokens"}`) or llama.cpp (`{"content", "add_special"}`) and returns `{"tokens": [u32], "count": usize, "max_model_len": usize|null}`.

## Runtime Contract JSON (`kaze-edge contract --json`)

```json
{
  "runtime": "kaze-edge",
  "version": "0.1.0",
  "control_plane_version": 1,
  "schema_version": "edge-1",
  "cpu_abi_version": 1,
  "cpu_ctx_bytes": 112,
  "extern_builtins": [
    "extern:cublaslt_bf16_tn",
    "extern:cublaslt_bf16_tn_acc",
    "extern:cublaslt_bf16_tn_f32",
    "extern:cublaslt_bf16_tn_f32_acc",
    "extern:cublaslt_fp8_tn",
    "extern:cublaslt_fp8_tn_acc",
    "extern:cublaslt_fp8_tn_f32",
    "extern:cublaslt_fp8_tn_f32_acc",
    "extern:dma_gather_batch",
    "extern:dma_gather_2d",
    "extern:nvme_gather_fixed",
    "extern:peer_copy"
  ],
  "dtypes": [
    "bf16",
    "f16",
    "f32",
    "fp8e4m3",
    "fp8e5m2",
    "fp8e8m0",
    "fp4e2m1",
    "i4",
    "u4",
    "i8",
    "u8",
    "i32",
    "u32",
    "i64",
    "u64"
  ],
  "fills": [
    "input_tokens",
    "position",
    "valid",
    "slot",
    "seq_len",
    "cu_seqlens",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "seed",
    "output_tokens",
    "accepted_count",
    "logits",
    "state_capacity",
    "offload_policy",
    "ngram_ids",
    "cache_slot_owner",
    "page_table",
    "line_table",
    "token_to_seq",
    "media_pixels",
    "media_grid",
    "media_embeds",
    "media_mask"
  ],
  "hard_constraints": {
    "pack_default_width_bytes": 4,
    "byte_pool_min_bytes": 67108864,
    "mailbox_cache_line_bytes": 64,
    "nvme_direct_align_bytes": 4096,
    "kew_align_bytes": 4096,
    "default_buffer_align_bytes": 256
  }
}
```
