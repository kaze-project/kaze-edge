//! Machine-readable runtime contract (`kaze-edge contract --json`) and CI-verified
//! single-page `docs/CONTRACT.md` generator.

use serde::{Deserialize, Serialize};

use crate::kew::KEW_ALIGN_BYTES;
use crate::layout::{DEFAULT_BUFFER_ALIGN, MAILBOX_CACHE_LINE_BYTES, NVME_DIRECT_ALIGN_BYTES};
use crate::types::{DType, Fill, SCHEMA_VERSION};
use crate::verify::KNOWN_EXTERN_OPS;

/// Control-plane contract version anchored by `kaze-skills` (`kaze-kit`) and model repos.
pub const CONTROL_PLANE_VERSION: u32 = 1;

/// Frozen C-ABI version exposed by `include/kaze_edge_cpu_abi.h`.
pub const CPU_ABI_VERSION: u32 = 1;

/// Exact LP64 `sizeof(KazeCpuCtx)` in bytes (`include/kaze_edge_cpu_abi.h`).
pub const CPU_CTX_BYTES: u32 = 112;

/// Default field width in bytes when a `pack` field omits explicit `width`.
pub const PACK_DEFAULT_WIDTH_BYTES: u32 = 4;

/// Canonical minimum byte floor (64 MiB) for elastic `byte_pool` VMM caches.
pub const BYTE_POOL_MIN_BYTES: u64 = 64 * 1024 * 1024;

/// Hard runtime layout & ABI constraints exposed in `kaze-edge contract --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardConstraints {
    pub pack_default_width_bytes: u32,
    pub byte_pool_min_bytes: u64,
    pub mailbox_cache_line_bytes: u64,
    pub nvme_direct_align_bytes: u64,
    pub kew_align_bytes: u64,
    pub default_buffer_align_bytes: u64,
}

/// Machine-readable v1 runtime contract emitted by `kaze-edge contract --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeContract {
    pub runtime: String,
    pub version: String,
    pub control_plane_version: u32,
    pub schema_version: String,
    pub cpu_abi_version: u32,
    pub cpu_ctx_bytes: u32,
    pub extern_builtins: Vec<String>,
    pub dtypes: Vec<String>,
    pub fills: Vec<String>,
    pub hard_constraints: HardConstraints,
}

impl RuntimeContract {
    /// Constructs the canonical v1 runtime contract directly from compile-time constants and enums.
    pub fn current() -> Self {
        Self {
            runtime: "kaze-edge".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            control_plane_version: CONTROL_PLANE_VERSION,
            schema_version: SCHEMA_VERSION.to_string(),
            cpu_abi_version: CPU_ABI_VERSION,
            cpu_ctx_bytes: CPU_CTX_BYTES,
            extern_builtins: KNOWN_EXTERN_OPS.iter().map(|s| (*s).to_string()).collect(),
            dtypes: DType::ALL.iter().map(|d| d.as_str().to_string()).collect(),
            fills: Fill::ALL.iter().map(|f| f.as_str().to_string()).collect(),
            hard_constraints: HardConstraints {
                pack_default_width_bytes: PACK_DEFAULT_WIDTH_BYTES,
                byte_pool_min_bytes: BYTE_POOL_MIN_BYTES,
                mailbox_cache_line_bytes: MAILBOX_CACHE_LINE_BYTES,
                nvme_direct_align_bytes: NVME_DIRECT_ALIGN_BYTES,
                kew_align_bytes: KEW_ALIGN_BYTES,
                default_buffer_align_bytes: DEFAULT_BUFFER_ALIGN,
            },
        }
    }
}

/// Renders the CI-verified single-page `docs/CONTRACT.md` specification directly from
/// [`RuntimeContract::current`].
pub fn render_contract_markdown() -> String {
    let contract = RuntimeContract::current();
    let contract_json = serde_json::to_string_pretty(&contract).expect("RuntimeContract serializes");
    format!(
        r#"# kaze-edge Control Plane Contract (v{cpv})

Single-page machine-verified contract for `kaze-edge` (`schema_version: "{sv}"`, `control_plane_version: {cpv}`). Generated and CI-verified against `RuntimeContract::current()`.

## Control Plane Verbs (v{cpv})

| Verb | Command | Exit Codes |
|---|---|---|
| `contract` | `kaze-edge contract --json` | `0` |
| `calibrate` | `kaze-edge calibrate --gpu <g> --out <machine.toml> [--json]` | `0` ok, `1` error |
| `verify` | `kaze-edge verify <manifest> [--kernels <dir>] [--machine <m>] [--gpu <g>] [--check-abi] --json` | `0` pass, `1` fail |
| `test invariants` | `kaze-edge test invariants --manifest <m> --kernels <k> --gpu <g> [--machine <m>] --weights <w> [--draft-weights <d>] [--check-all] --json` | `0` pass, `1` fail, `2` skip |
| `test span` | `kaze-edge test span --ref <mA> --cand <mB> --kernels <kA> --cand-kernels <kB> --gpu <g> [--machine <m>] --weights <w> [--draft-weights <d>] --json` | `0` pass, `1` fail, `2` inconclusive |
| `test logits` | `kaze-edge test logits {{record\|check}} ... --json` | `0` pass, `1` fail |
| `bench` | `kaze-edge bench --manifest <mA> --kernels <kA> --compare <mB> --compare-kernels <kB> --workload <wl> --gpu <g> --abba-rounds <N> [--machine <m>] --weights <w> [--draft-weights <d>] [--screen-first --screen-min-delta-pct <f64>] [--fail-on-dropped] [--watchdog-secs <u64>] --json` | `0` ok, `1` error |
| `serve` / `workload` | `kaze-edge serve --trace --trace-dir <dir> [--trace-port <p>] [--trace-spans] [--trace-gpu-kernels]` / `kaze-edge workload --manifest <m> [--machine <m>] [--gpu <g>] [--spec-acceptance <mode>] [--mean-accept-length <n> \| --accept-length-probs <p1,...,pK>] [--acceptance-seed <u32>] [--spec-tokens <ids.json>] --trace <dir> --out <workloads/serve.toml> --json` | `0` ok, `1` error |

## JSON Schemas & ABI Notes

- **`verify --json`** (always valid JSON on both pass and fail):
  `{{"pass": bool, "errors": [...], "warnings": [...], "abi_mismatches": [{{"op": "...", "param_idx": 0, "manifest_bytes": 4, "binary_bytes": 8, "offset": 24}}]}}`
- **`cpu_cabi` ABI symbol check (`--check-abi`)**: compiled `.so` modules may export `uint32_t <entry>__abi_args_size(void)` so `verify --check-abi` cross-checks packed `args_pack` byte size before execution.
- **`test invariants --json`** (canonical IDs `I1_chunk_invariance`, `I2_program_equivalence`, `I3_graph_equivalence`, `I4_batch_isolation`, `I5_vmm_elasticity`; optional flags: `--check-chunk-prefill`, `--check-lru-eviction`, `--check-vmm-resize`, `--check-ram-budget-overflow`, `--check-spill-admissibility`, `--check-spill-odirect`, `--check-all`; status `"pass"|"not_applicable"|"fail"|"skip"`):
  `{{"pass": bool, "invariants": [{{"id": "I1_chunk_invariance", "status": "pass", ...}}]}}`
  Note: `hard_constraints.byte_pool_min_bytes` (`64 MiB`) is the production `I5` elasticity floor for real models; synthetic test manifests may declare smaller `min_bytes`.
- **`test span --json`**:
  `{{"pass": bool, "verdict": "pass"|"fail"|"inconclusive", "spans": [...]}}`
- **`test logits check --json`** (`--kl` gates `mean_kl`; optional `--max-kl` gates per-step `max_kl`):
  `{{"pass": bool, "reason": "ok", "logits": {{"mean_kl": f64, "median_kl": f64, "p99_kl": f64, "max_kl": f64, "flips": u64, "regret_gt_1": u64, "max_regret": f64, "noise_floor": f64}}}}`
- **`bench --compare --json`**:
  `{{"mode": "abba_compare", "screen_rejected": bool, "consistent_pairs": bool, "delta_pct": f64, "ref": {{"weighted": f64, "effective_context": u64, "effective_seqs": u64, "dropped": u64, "vram_static_mib": f64, "rss_mib": f64, "load_ms": f64}}, "cand": {{...}}, "scenarios": [...], "passes": [...]}}`
- Each `spec_decode` scenario reports `acceptance` and `verify_tok_s`. `forced` echoes `acceptance_seed` and the selected `mean_accept_length` or `accept_length_probs`. It reports `mean_forced_tokens` and `simulated_tok_s` for `timing_scope = "draft_verify"`. `natural` adds `mean_accepted_tokens` and `effective_tok_s`. `raw_verify` measures only verification. Comparisons prefix both sides' metrics with `ref_` and `cand_`.
- **`workload --trace --json`** (`[[scenarios]]` sorted in monotonically non-decreasing `context * seqs` order):
  `{{"pass": true, "steps": u64, "buckets": u64, "dropped": u64, "fidelity_pct": f64, "worst_bucket": "...", "out": "workloads/serve.toml"}}`
- **HTTP Serving (`kaze-edge serve`)**:
  - `GET /v1/models` & `GET /v1/models/{{id}}`: include `"max_model_len"` from manifest `max_context` (`null` when unbounded).
  - `POST /tokenize`: accepts vLLM (`{{"model", "prompt", "add_special_tokens"}}`) or llama.cpp (`{{"content", "add_special"}}`) and returns `{{"tokens": [u32], "count": usize, "max_model_len": usize|null}}`.

## Runtime Contract JSON (`kaze-edge contract --json`)

```json
{contract_json}
```
"#,
        cpv = CONTROL_PLANE_VERSION,
        sv = SCHEMA_VERSION,
        contract_json = contract_json,
    )
}
