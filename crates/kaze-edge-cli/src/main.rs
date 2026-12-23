//! `kaze-edge` CLI binary:
//! 10 model-agnostic subcommands (`contract`, `verify`, `calibrate`, `pack`, `dump`, `test`,
//! `bench`, `run`, `serve`, `workload`) with optional `kaze-edge.toml` workspace/target
//! resolution and clean `ExitCode` teardown.

#![forbid(unsafe_code)]

mod batch;
mod cmd_bench;
mod cmd_calibrate;
mod cmd_dump;
mod cmd_pack;
mod cmd_run;
mod cmd_serve;
mod cmd_test;
mod cmd_verify;
mod cmd_workload;
mod config;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use kaze_edge_manifest::{ReasoningParser, ToolParser};

use cmd_bench::BenchOpts;
use cmd_dump::DumpOpts;
use cmd_pack::{parse_arena_tier, PackOpts};
use cmd_run::RunOpts;
use cmd_serve::ServeOpts;
use cmd_test::{TestInvariantsOpts, TestLogitsCheckOpts, TestLogitsRecordOpts, TestSpanOpts};
use cmd_verify::VerifyOpts;
use cmd_workload::WorkloadOpts;
use config::{default_nvme_dir, CliPinMode, LoadedConfig, TargetConfig};
use kaze_edge_runtime::SamplingParams;

#[derive(Debug, Parser)]
#[command(name = "kaze-edge", version, about = "Pure-Rust single-machine edge inference runtime (VRAM ⇄ DRAM ⇄ NVMe)")]
struct Cli {
    /// Optional explicit path to `kaze-edge.toml` (auto-discovered upward from CWD by default).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Optional named target profile from `kaze-edge.toml` (`[targets.<name>]`).
    #[arg(long, global = true)]
    target: Option<String>,
    #[command(subcommand)]
    command: Command,
}

/// Shared artifact/config paths (`--machine`, `--kernels`, `--weights`, `--draft-weights`, `--weight-overlay`, `--kew-cache`).
#[derive(Debug, Clone, Default, Args)]
struct ArtifactPathsArgs {
    /// Optional path to machine.toml to validate or apply calibrated constants.
    #[arg(long)]
    machine: Option<PathBuf>,
    /// Directory containing compiled .cubin and cpu_cabi .so artifacts.
    #[arg(long)]
    kernels: Option<PathBuf>,
    /// Directory containing .kew or .safetensors weights.
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Optional draft model weights directory bound via `"draft::*"` prefix.
    #[arg(long)]
    draft_weights: Option<PathBuf>,
    /// Optional additional named weight overlay(s) `<prefix>=<dir>` (repeatable, e.g. `vision::=/path`).
    #[arg(long = "weight-overlay", value_parser = parse_weight_overlay_arg)]
    weight_overlays: Vec<(String, PathBuf)>,
    /// Optional selective/post-derive `.kew` cache directory layered over `--weights`.
    #[arg(long)]
    kew_cache: Option<PathBuf>,
}

/// Parses `<prefix>=<dir>` for repeatable `--weight-overlay`.
fn parse_weight_overlay_arg(raw: &str) -> Result<(String, PathBuf), String> {
    let Some((prefix, dir)) = raw.split_once('=') else {
        return Err(format!("invalid `--weight-overlay` `{raw}`: expected `<prefix>=<dir>`"));
    };
    let prefix = prefix.trim();
    let dir = dir.trim();
    if prefix.is_empty() || dir.is_empty() {
        return Err(format!("invalid `--weight-overlay` `{raw}`: prefix and directory must be non-empty"));
    }
    Ok((prefix.to_string(), PathBuf::from(dir)))
}

/// Validated list of distinct GPU ordinals parsed from `--gpu` (single `"0"` or comma-separated `"0,1"`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct GpuOrdinals(Vec<u32>);

/// Parses a single GPU ordinal (`"0"`) or comma-separated multi-GPU list (`"0,1"` or `"2,3"`),
/// validating every ordinal and rejecting empty or duplicate entries.
fn parse_gpu_ordinals_arg(raw: &str) -> Result<GpuOrdinals, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("invalid empty GPU ordinal in `{raw}`"));
        }
        let ord = trimmed.parse::<u32>().map_err(|_| format!("invalid GPU ordinal `{trimmed}` in `{raw}`"))?;
        if out.contains(&ord) {
            return Err(format!("duplicate GPU ordinal `{ord}` in `{raw}`"));
        }
        out.push(ord);
    }
    if out.is_empty() {
        return Err(format!("empty GPU specification `{raw}`"));
    }
    Ok(GpuOrdinals(out))
}

/// Shared artifact paths plus runtime hardware/budget flags (`--gpu`, `--ram-budget`, `--nvme-dir`).
#[derive(Debug, Clone, Default, Args)]
struct RuntimeBaseArgs {
    #[command(flatten)]
    artifacts: ArtifactPathsArgs,
    /// GPU ordinal(s): accepts single `"0"` or comma-separated multi-GPU mapping `"0,1"` / `"2,3"`.
    #[arg(long, value_parser = parse_gpu_ordinals_arg)]
    gpu: Option<GpuOrdinals>,
    #[arg(long)]
    ram_budget: Option<String>,
    #[arg(long)]
    nvme_dir: Option<PathBuf>,
}

/// Shared `--manifest` + runtime base flags used by `test` subcommands and [`CommonEngineArgs`].
#[derive(Debug, Clone, Default, Args)]
struct CommonPathsArgs {
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[command(flatten)]
    base: RuntimeBaseArgs,
}

/// Full shared engine loading flags used by `dump`, `bench`, `run`, and `serve`.
#[derive(Debug, Clone, Args)]
struct CommonEngineArgs {
    #[command(flatten)]
    paths: CommonPathsArgs,
    #[arg(long)]
    expert_cache_mib: Option<u64>,
    #[arg(long)]
    kv_resident: Option<u64>,
    #[arg(long)]
    kv_backing_pages: Option<u64>,
    /// Keep `expert_cache` resident in VRAM and spill excess KV pages to DRAM `backing_arena` before shrinking `expert_cache` (accepts optional `true`/`false` to override `kaze-edge.toml`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    preserve_expert_cache: Option<bool>,
    #[arg(long)]
    numa_node: Option<i32>,
    #[arg(long)]
    cpu_threads: Option<usize>,
    #[arg(long, value_enum, default_value_t = CliPinMode::PinAfterFill)]
    pin_mode: CliPinMode,
    #[arg(long, default_value_t = false)]
    pre_evict_cache: bool,
}

struct ResolvedArtifacts {
    machine: Option<PathBuf>,
    kernels: Option<PathBuf>,
    weights: Option<PathBuf>,
    draft_weights: Option<PathBuf>,
    weight_overlays: Vec<(String, PathBuf)>,
    kew_cache: Option<PathBuf>,
}

struct ResolvedRuntimeBase {
    artifacts: ResolvedArtifacts,
    gpu: u32,
    gpu_ordinals: Vec<u32>,
    ram_budget: Option<String>,
    nvme_dir: PathBuf,
}

struct ResolvedOptionalPaths {
    manifest: Option<PathBuf>,
    base: ResolvedRuntimeBase,
}

struct ResolvedRequiredPaths {
    manifest: PathBuf,
    kernels: PathBuf,
    weights: Option<PathBuf>,
    draft_weights: Option<PathBuf>,
    weight_overlays: Vec<(String, PathBuf)>,
    kew_cache: Option<PathBuf>,
    machine: Option<PathBuf>,
    gpu: u32,
    gpu_ordinals: Vec<u32>,
    ram_budget: Option<String>,
    nvme_dir: PathBuf,
}

struct ResolvedEngineArgs {
    paths: ResolvedRequiredPaths,
    expert_cache_mib: Option<u64>,
    kv_resident: Option<u64>,
    kv_backing_pages: Option<u64>,
    preserve_expert_cache: bool,
    numa_node: Option<i32>,
    cpu_threads: Option<usize>,
    pin_mode: CliPinMode,
    pre_evict_cache: bool,
}

impl ArtifactPathsArgs {
    fn resolve(self, cfg: &TargetConfig) -> ResolvedArtifacts {
        ResolvedArtifacts {
            machine: self.machine.or_else(|| cfg.machine.clone()),
            kernels: self.kernels.or_else(|| cfg.kernels.clone()),
            weights: self.weights.or_else(|| cfg.weights.clone()),
            draft_weights: self.draft_weights.or_else(|| cfg.draft_weights.clone()),
            weight_overlays: self.weight_overlays,
            kew_cache: self.kew_cache.or_else(|| cfg.kew_cache.clone()),
        }
    }
}

impl RuntimeBaseArgs {
    fn resolve(self, cfg: &TargetConfig) -> ResolvedRuntimeBase {
        let gpu_ordinals = self.gpu.map(|g| g.0).unwrap_or_else(|| vec![cfg.gpu.unwrap_or(0)]);
        let gpu = gpu_ordinals.first().copied().unwrap_or(0);
        ResolvedRuntimeBase {
            artifacts: self.artifacts.resolve(cfg),
            gpu,
            gpu_ordinals,
            ram_budget: self.ram_budget.or_else(|| cfg.ram_budget.clone()),
            nvme_dir: self.nvme_dir.or_else(|| cfg.nvme_dir.clone()).unwrap_or_else(default_nvme_dir),
        }
    }
}

impl CommonPathsArgs {
    fn resolve_optional(self, cfg: &TargetConfig) -> ResolvedOptionalPaths {
        ResolvedOptionalPaths { manifest: self.manifest.or_else(|| cfg.manifest.clone()), base: self.base.resolve(cfg) }
    }

    fn resolve_required(self, cfg: &TargetConfig) -> Result<ResolvedRequiredPaths, String> {
        let opt = self.resolve_optional(cfg);
        let manifest = require_path(opt.manifest, None, "--manifest")?;
        let kernels = require_path(opt.base.artifacts.kernels, None, "--kernels")?;
        Ok(ResolvedRequiredPaths {
            manifest,
            kernels,
            weights: opt.base.artifacts.weights,
            draft_weights: opt.base.artifacts.draft_weights,
            weight_overlays: opt.base.artifacts.weight_overlays,
            kew_cache: opt.base.artifacts.kew_cache,
            machine: opt.base.artifacts.machine,
            gpu: opt.base.gpu,
            gpu_ordinals: opt.base.gpu_ordinals,
            ram_budget: opt.base.ram_budget,
            nvme_dir: opt.base.nvme_dir,
        })
    }
}

impl CommonEngineArgs {
    fn resolve(self, cfg: &TargetConfig) -> Result<ResolvedEngineArgs, String> {
        Ok(ResolvedEngineArgs {
            paths: self.paths.resolve_required(cfg)?,
            expert_cache_mib: self.expert_cache_mib,
            kv_resident: self.kv_resident,
            kv_backing_pages: self.kv_backing_pages,
            preserve_expert_cache: self.preserve_expert_cache.or(cfg.preserve_expert_cache).unwrap_or(false),
            numa_node: self.numa_node,
            cpu_threads: self.cpu_threads,
            pin_mode: self.pin_mode,
            pre_evict_cache: self.pre_evict_cache,
        })
    }
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Print the machine-readable v1 runtime contract (`control_plane_version = 1`).
    Contract {
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run pure-CPU Fail-Closed static verification (Rules 1–8) and `Protocol` projection.
    Verify {
        /// Ordered physical GPU ordinals for logical arena devices. Verification remains CPU-only.
        #[arg(long, value_parser = parse_gpu_ordinals_arg)]
        gpu: Option<GpuOrdinals>,
        /// Path to manifest.json (`schema_version: "edge-1"`); optional if set in `kaze-edge.toml`.
        manifest: Option<PathBuf>,
        #[command(flatten)]
        artifacts: ArtifactPathsArgs,
        /// Strictly verify offline `.cubin` ELF `.nv.info.<entry>` and `cpu_cabi` `.so` ABI signatures (including all `arch_sources`).
        #[arg(long, default_value_t = false)]
        check_abi: bool,
        /// Skip fail-closed serving `Protocol` validation even on manifests declaring `step` programs.
        #[arg(long, default_value_t = false)]
        no_protocol: bool,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Probe local GPU, NUMA, DRAM, PCIe, P2P, UMA, and NVMe characteristics to generate machine.toml.
    Calibrate {
        #[arg(long, value_parser = parse_gpu_ordinals_arg)]
        gpu: Option<GpuOrdinals>,
        #[arg(long)]
        nvme_dir: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        /// Emit compact single-line JSON without human stderr summary.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Materialize 4096B-aligned `.kew` local cache shards from `.safetensors` (+ overlays / post-derive).
    Pack {
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional draft model weights directory bound via `"draft::*"` prefix.
        #[arg(long)]
        draft_weights: Option<PathBuf>,
        /// Optional additional named weight overlay(s) `<prefix>=<dir>` (repeatable).
        #[arg(long = "weight-overlay", value_parser = parse_weight_overlay_arg)]
        weight_overlays: Vec<(String, PathBuf)>,
        /// Output directory for `.kew` shards and `index.json`.
        #[arg(long)]
        out: PathBuf,
        /// Optional machine.toml to resolve calib-sized weight buffers before packing.
        #[arg(long)]
        machine: Option<PathBuf>,
        /// Pack ONLY buffers whose arena or overflow_arena matches this tier (e.g. `nvme_direct`).
        #[arg(long)]
        only_tier: Option<String>,
        /// Pack all bound weight/source buffers (default when `--only-tier` is omitted).
        #[arg(long, default_value_t = false)]
        all: bool,
        /// Execute `derive: true` programs on GPU and persist post-derive `weight` buffers (omitting `source`).
        #[arg(long, default_value_t = false)]
        run_derive: bool,
        /// Compiled kernel artifacts directory (required when `--run-derive` is set).
        #[arg(long)]
        kernels: Option<PathBuf>,
        #[arg(long, value_parser = parse_gpu_ordinals_arg)]
        gpu: Option<GpuOrdinals>,
        /// Optional host RAM budget enforced during `--run-derive` (e.g. `48G`).
        #[arg(long)]
        ram_budget: Option<String>,
        /// Spill directory for temporary allocations during `--run-derive`.
        #[arg(long)]
        nvme_dir: Option<PathBuf>,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Eager tensor & worker trace dumper for bringing up and debugging kernels.
    Dump {
        #[command(flatten)]
        engine: CommonEngineArgs,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        tokens: Option<String>,
        /// Optional CSV decode token IDs to feed after prefill priming (teacher-forced decode debugging).
        #[arg(long)]
        decode_tokens: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        program: Option<String>,
        /// Run `prefill` over `--tokens`/`--prompt` before stepping `decode`/`spec_decode` (defaults to `true` when `prefill` exists and `prompt.len() > 1` or `--decode-tokens` is provided).
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        prefill_first: Option<bool>,
        #[arg(long, default_value_t = 1)]
        steps: usize,
        /// `call_label:buffer_name` hook(s) to dump immediately after matching calls (repeatable or CSV).
        #[arg(long)]
        after: Vec<String>,
        /// Extra buffer name(s) to dump after each step (repeatable or CSV).
        #[arg(long)]
        buffers: Vec<String>,
        /// Output directory for `.bin` dumps and `metadata.json`.
        #[arg(long)]
        out: PathBuf,
        /// Include per-step 4-engine worker telemetry trace in JSON output.
        #[arg(long, default_value_t = false)]
        trace_workers: bool,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Structured verification suite (`span`, `logits`, `invariants`).
    Test {
        #[command(subcommand)]
        sub: TestCommand,
    },
    /// Benchmark a manifest against `workload.toml` (with 4-engine telemetry & optional ABBA `--compare`).
    Bench {
        #[command(flatten)]
        engine: CommonEngineArgs,
        #[arg(long)]
        workload: Option<PathBuf>,
        #[arg(long)]
        context_override: Option<u64>,
        #[arg(long, default_value_t = false)]
        test_spill_cost: bool,
        #[arg(long, default_value_t = 3)]
        warmup: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// Optional JSON output path (always printed to stdout as well).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional tokenizer directory for `--prompt` encoding in `spec_decode` benchmarks.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional CSV prompt token IDs used to prime `spec_decode` scenarios with real acceptance rates.
        #[arg(long)]
        tokens: Option<String>,
        /// Optional prompt text encoded via `--tokenizer` for realistic `spec_decode` acceptance benchmarking.
        #[arg(long)]
        prompt: Option<String>,
        /// Allow synthetic draft verification tokens when benchmarking `spec_decode` without `--prompt`/`--tokens`.
        #[arg(long, default_value_t = false)]
        synthetic_verify: bool,
        /// Optional candidate manifest for thermal-prewarmed ABBA paired speedup comparison.
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Optional named target in `kaze-edge.toml` (`[targets.<name>]`) providing candidate
        /// manifest, kernels, weights, draft weights, `.kew` cache, RAM budget, and workload for ABBA comparison.
        #[arg(long)]
        compare_target: Option<String>,
        /// Optional compiled kernels directory for `--compare` (defaults to `--compare-target` or `--kernels`).
        #[arg(long)]
        compare_kernels: Option<PathBuf>,
        /// Optional draft weights directory for `--compare` (defaults to `--compare-target` or `--draft-weights`).
        #[arg(long)]
        compare_draft_weights: Option<PathBuf>,
        /// Optional `.kew` cache directory for `--compare` (defaults to `--compare-target` or `--kew-cache`).
        #[arg(long)]
        compare_kew_cache: Option<PathBuf>,
        /// Optional workload TOML for `--compare` (defaults to `--compare-target` or `--workload`).
        #[arg(long)]
        compare_workload: Option<PathBuf>,
        /// Skip symmetric thermal prewarm before each pass during `--compare` (enforces minimum 2 warmup iters).
        #[arg(long, default_value_t = false)]
        no_prewarm: bool,
        /// Number of palindromic ABBA blocks when `--compare` is set (default 1 -> A,B,B,A; 2 -> A,B,B,A,A,B,B,A).
        #[arg(long, default_value_t = 1)]
        abba_rounds: usize,
        /// Run Round 1 half-pair [A0, B0] as a fast screen before completing ABBA (reuses [A0, B0] on pass).
        #[arg(long, default_value_t = false)]
        screen_first: bool,
        /// Minimum Round-1 delta_pct required to pass `--screen-first` (default 0.0).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        screen_min_delta_pct: f64,
        /// Fail closed if any scenario is skipped or silently clamped on `context` or `seqs`.
        #[arg(long, default_value_t = false)]
        fail_on_dropped: bool,
        /// Optional hard wall-clock timeout in seconds for the benchmark run.
        #[arg(long)]
        watchdog_secs: Option<u64>,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Execute a manifest against compiled kernels and weights.
    Run {
        #[command(flatten)]
        engine: CommonEngineArgs,
        /// Enable speculative decoding loop when the manifest defines a `spec_decode` program.
        #[arg(long, default_value_t = false)]
        speculative: bool,
        #[arg(long)]
        context_override: Option<u64>,
        #[arg(long)]
        context_sweep: Option<String>,
        #[arg(long, default_value_t = false)]
        test_spill_cost: bool,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        tokens: Option<String>,
        #[arg(long)]
        decode_tokens: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
        /// Render `--prompt` through the model's HuggingFace Jinja2 chat template.
        #[arg(long, default_value_t = false)]
        chat: bool,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = false)]
        no_think: bool,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = false)]
        ignore_eos: bool,
        #[arg(long, default_value_t = 12)]
        steps: usize,
        #[arg(long)]
        second_prompt: Option<String>,
        #[arg(long)]
        second_tokens: Option<String>,
        #[arg(long, default_value_t = 12)]
        second_steps: usize,
        #[arg(long)]
        dump_tensors: Option<PathBuf>,
        #[arg(long)]
        dump_buffers: Option<String>,
        #[arg(long)]
        dump_after_call: Option<String>,
        #[arg(long)]
        program: Option<String>,
        /// Explicitly cycle `graph_mode: "update_node"` vars across declared buckets in `--program` mode (stress/verification only).
        #[arg(long, default_value_t = false)]
        cycle_update_node_vars: bool,
        #[arg(long, default_value_t = false)]
        eager: bool,
        #[arg(long)]
        prompts_jsonl: Option<PathBuf>,
        #[arg(long)]
        out_jsonl: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        resume: bool,
        #[arg(long, default_value_t = false)]
        reset_expert_cache: bool,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Launch the lightweight `axum` + `tokio` OpenAI/Anthropic HTTP/SSE server.
    Serve {
        #[command(flatten)]
        engine: CommonEngineArgs,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Optional concurrency cap overriding the manifest's `Protocol` max batch size.
        #[arg(long)]
        max_concurrent_offload: Option<usize>,
        /// Optional host DRAM cache cap for cold KV/checkpoint snapshots (e.g. `4G`, `16G`, `32G`; defaults to `min(avail/2, 16G)` when `--ram-budget` is omitted).
        #[arg(long)]
        dram_cache_budget: Option<String>,
        /// Optional grace window in ms to retain completed (`Stop`) sessions warm in VRAM before DRAM demotion (default `10000`; `0` demotes immediately).
        #[arg(long)]
        stop_idle_grace_ms: Option<u64>,
        /// Optional override for `manifest.chat.tool_parser` (`none|xml_function|json_tag|json_array|auto`).
        #[arg(long)]
        tool_parser: Option<ToolParser>,
        /// Optional override for `manifest.chat.reasoning_parser` (`none|think_tags|auto`).
        #[arg(long)]
        reasoning_parser: Option<ReasoningParser>,
        /// Optional deterministic base RNG seed for unseeded (`seed: null`) requests.
        #[arg(long)]
        seed: Option<u64>,
        /// Enable always-on zero-privilege quarter-hour rotated Parquet step tracing (`steps.parquet`).
        #[arg(long, default_value_t = false)]
        trace: bool,
        /// Directory for rotated Parquet traces (`<dir>/date=YYYY-MM-DD/rank=0/HHMMSS.steps.parquet`).
        #[arg(long)]
        trace_dir: Option<PathBuf>,
        /// Optional dedicated HTTP control port for `POST /kaze/trace/rotate`.
        #[arg(long)]
        trace_port: Option<u16>,
        /// Record optional 4-engine auxiliary spans (`spans.parquet`: CPU C-ABI / PCIe DMA / NVMe O_DIRECT).
        #[arg(long, default_value_t = false)]
        trace_spans: bool,
        /// Opt-in GPU kernel activity tracing via feature-gated `dlopen("libcupti.so")`.
        #[arg(long, default_value_t = false)]
        trace_gpu_kernels: bool,
    },
    /// Compile rotated `steps.parquet` serving traces into a monotonically sorted `workload.toml`.
    Workload {
        /// Replay speculative rounds using forced (default), natural or raw_verify acceptance.
        #[arg(long)]
        spec_acceptance: Option<kaze_edge_trace::SpecAcceptance>,
        /// Override trace calibration with the total tokens emitted per sequence in each round.
        #[arg(long, conflicts_with = "accept_length_probs")]
        mean_accept_length: Option<f64>,
        /// Comma-separated probabilities of emitting 1 through K tokens per round.
        #[arg(long, value_delimiter = ',')]
        accept_length_probs: Option<Vec<f64>>,
        /// Deterministic seed for forced replay on both sides of a comparison.
        #[arg(long)]
        acceptance_seed: Option<u32>,
        /// Representative unsigned token ID array. Supplying this file selects natural acceptance.
        #[arg(long)]
        spec_tokens: Option<PathBuf>,
        /// Ordered physical GPU ordinals used to verify the manifest against machine.toml.
        #[arg(long, value_parser = parse_gpu_ordinals_arg)]
        gpu: Option<GpuOrdinals>,
        /// Path to `manifest.json` (used to verify `manifest_sha256` and program phases).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Optional path to `machine.toml` to resolve calib-dependent manifests.
        #[arg(long)]
        machine: Option<PathBuf>,
        /// Directory containing rotated `*.steps.parquet` trace files.
        #[arg(long)]
        trace: PathBuf,
        /// Output workload TOML path (e.g. `workloads/serve.toml`).
        #[arg(long)]
        out: PathBuf,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum TestCommand {
    /// Static Span Diff & span-by-span replay (`0 = PASS`, `1 = FAIL`, `2 = INCONCLUSIVE`).
    Span {
        #[arg(long = "ref")]
        reference: Option<PathBuf>,
        #[arg(long)]
        cand: PathBuf,
        #[arg(long)]
        cand_kernels: Option<PathBuf>,
        #[command(flatten)]
        base: RuntimeBaseArgs,
        #[arg(long)]
        program: Option<String>,
        #[arg(long)]
        tokens: Option<String>,
        #[arg(long, default_value_t = 1e-2)]
        rel_l2_tol: f64,
        #[arg(long, default_value_t = 0.999)]
        cos_tol: f64,
        #[arg(long, default_value_t = 4.0)]
        noise_multiplier: f64,
        #[arg(long, default_value_t = false)]
        static_only: bool,
        #[arg(long, default_value_t = false)]
        no_self_noise: bool,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Record or verify end-to-end logits distributions (`record` | `check`).
    Logits {
        #[command(subcommand)]
        sub: TestLogitsCommand,
    },
    /// Built-in reference-free mathematical invariants suite.
    Invariants {
        #[command(flatten)]
        paths: CommonPathsArgs,
        #[arg(long)]
        tokens: Option<String>,
        #[arg(long, default_value_t = kaze_edge_test::DEFAULT_INVARIANT_COS_TOL)]
        cos_tol: f64,
        #[arg(long, default_value_t = kaze_edge_test::DEFAULT_INVARIANT_KL_TOL)]
        kl_tol: f64,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        check_chunk_prefill: bool,
        /// Run optional forced LRU eviction diagnostic invariant (disabled by default to keep default output strictly canonical I1..I5).
        #[arg(long, num_args = 0..=1, default_missing_value = "true", default_value_t = false)]
        check_lru_eviction: bool,
        /// Verify VMM shrink/regrow invariance (omit for auto: `NotApplicable` / exit 0 on dense models without `BytePool`; pass `--check-vmm-resize` or `=true` to require it, `=false` to disable).
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        check_vmm_resize: Option<bool>,
        /// Verify logits invariance across `--ram-budget` NVMe weight overflow.
        #[arg(long, default_value_t = false)]
        check_ram_budget_overflow: bool,
        /// Run optional pure-CPU SpillCost admissibility diagnostic invariant.
        #[arg(long, default_value_t = false)]
        check_spill_admissibility: bool,
        #[arg(long, default_value_t = false)]
        check_spill_odirect: bool,
        /// Enable all optional diagnostic invariants in addition to canonical `I1..I5`.
        #[arg(long, default_value_t = false)]
        check_all: bool,
        #[arg(long, default_value_t = 64)]
        spill_mib: u64,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum TestLogitsCommand {
    /// Record teacher-forced or greedy logits into a SHA-256 pinned `LogitsRecording`.
    Record {
        #[command(flatten)]
        paths: CommonPathsArgs,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        tokens: Option<String>,
        #[arg(long)]
        decode_tokens: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
        /// Optional path to prompt/question suite (JSON array, JSONL, or line-delimited prompts).
        #[arg(long = "questions", alias = "prompts")]
        questions: Option<PathBuf>,
        /// Optional KV resident capacity override (pages) for recording.
        #[arg(long)]
        capacity: Option<u64>,
        /// Optional explicit logits buffer name overriding `fill: "logits"`.
        #[arg(long)]
        logits_buffer: Option<String>,
        #[arg(long, alias = "max-tokens", default_value_t = 8)]
        steps: usize,
        /// Optional deterministic sampling seed for teacher-forced recording.
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        out: PathBuf,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Verify candidate logits directory (or live manifest execution) against a reference directory.
    Check {
        /// Reference oracle / recording directory (accepts `.npy`, `.bin`, or `recording.json`).
        #[arg(long = "ref", alias = "ref-dir")]
        ref_dir: PathBuf,
        /// Optional pre-dumped candidate directory (omit to run `--manifest` live).
        #[arg(long)]
        cand_dir: Option<PathBuf>,
        #[command(flatten)]
        paths: CommonPathsArgs,
        #[arg(long)]
        tokens: Option<String>,
        #[arg(long)]
        decode_tokens: Option<String>,
        #[arg(long, alias = "max-tokens")]
        steps: Option<usize>,
        /// Optional deterministic sampling seed for live logits checks.
        #[arg(long)]
        seed: Option<u64>,
        /// Optional cap on number of prompts checked in a multi-prompt recording.
        #[arg(long)]
        max_prompts: Option<usize>,
        /// Optional cap on compared decode rows/steps per prompt.
        #[arg(long)]
        rows: Option<usize>,
        /// Optional KV resident capacity override (pages) for live check.
        #[arg(long)]
        capacity: Option<u64>,
        /// Optional explicit logits buffer name overriding `fill: "logits"`.
        #[arg(long)]
        logits_buffer: Option<String>,
        #[arg(long, default_value_t = 0.985)]
        cos_threshold: f64,
        /// Maximum allowed mean symmetric KL divergence (nats).
        #[arg(long = "kl", alias = "kl-threshold", default_value_t = 0.05)]
        kl_threshold: f64,
        /// Optional maximum allowed per-step symmetric KL divergence (nats).
        #[arg(long = "max-kl")]
        max_kl: Option<f64>,
        /// Optional maximum allowed median symmetric KL divergence (nats).
        #[arg(long)]
        median_kl: Option<f64>,
        /// Optional maximum allowed count of argmax flips with `top1_regret >= 1.0` nat.
        #[arg(long = "max-regret-1")]
        max_regret_1: Option<u32>,
        /// Compare all dumped tensors in `--ref/metadata.json` against `--cand-dir`.
        #[arg(long, default_value_t = false)]
        compare_all_tensors: bool,
        /// Emit compact single-line JSON (default output is pretty-printed JSON).
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn require_path(explicit: Option<PathBuf>, fallback: Option<PathBuf>, flag: &str) -> Result<PathBuf, String> {
    explicit
        .or(fallback)
        .ok_or_else(|| format!("missing required `{flag}` (pass it on the command line or set it in `kaze-edge.toml`)"))
}

impl Command {
    fn wants_json(&self) -> bool {
        match self {
            Command::Contract { json }
            | Command::Verify { json, .. }
            | Command::Calibrate { json, .. }
            | Command::Pack { json, .. }
            | Command::Dump { json, .. }
            | Command::Bench { json, .. }
            | Command::Run { json, .. }
            | Command::Workload { json, .. } => *json,
            Command::Test { sub } => match sub {
                TestCommand::Span { json, .. } | TestCommand::Invariants { json, .. } => *json,
                TestCommand::Logits { sub } => match sub {
                    TestLogitsCommand::Record { json, .. } | TestLogitsCommand::Check { json, .. } => *json,
                },
            },
            Command::Serve { .. } => false,
        }
    }
}

fn format_cli_error_json(is_verify: bool, msg: &str) -> String {
    if is_verify {
        serde_json::json!({
            "pass": false,
            "status": "error",
            "error": msg,
            "errors": [msg],
            "warnings": [],
            "abi_mismatches": [],
        })
        .to_string()
    } else {
        serde_json::json!({
            "pass": false,
            "status": "error",
            "error": msg,
            "errors": [msg],
        })
        .to_string()
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let wants_json = cli.command.wants_json();
    let is_verify = matches!(cli.command, Command::Verify { .. });
    match dispatch(cli) {
        Ok(code) => ExitCode::from(code as u8),
        Err(msg) => {
            if wants_json {
                println!("{}", format_cli_error_json(is_verify, &msg));
            }
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(cli: Cli) -> Result<i32, String> {
    let loaded_cfg = LoadedConfig::discover(cli.config.as_deref())?;
    let target_cfg = match loaded_cfg.as_ref() {
        Some(loaded) => loaded.resolve_target(cli.target.as_deref())?,
        None => {
            if cli.target.is_some() {
                return Err("`--target` specified but no `kaze-edge.toml` was found".to_string());
            }
            TargetConfig::default()
        }
    };

    match cli.command {
        Command::Contract { json } => {
            let contract = kaze_edge_manifest::RuntimeContract::current();
            println!("{}", kaze_edge_runtime::format_json_output(&contract, json)?);
            Ok(0)
        }
        Command::Verify { manifest, artifacts, gpu, check_abi, no_protocol, json } => {
            let gpu_ordinals = gpu.map(|g| g.0).unwrap_or_else(|| target_cfg.gpu.into_iter().collect());
            let manifest_path = require_path(manifest, target_cfg.manifest.clone(), "<manifest>")?;
            let resolved = artifacts.resolve(&target_cfg);
            cmd_verify::run(VerifyOpts {
                gpu_ordinals: &gpu_ordinals,
                manifest: &manifest_path,
                machine: resolved.machine.as_deref(),
                kernels: resolved.kernels.as_deref(),
                weights: resolved.weights.as_deref(),
                draft_weights: resolved.draft_weights.as_deref(),
                weight_overlays: &resolved.weight_overlays,
                kew_cache: resolved.kew_cache.as_deref(),
                check_abi,
                no_protocol,
                json,
            })
        }
        Command::Calibrate { gpu, nvme_dir, out, json } => {
            let nvme = nvme_dir.or(target_cfg.nvme_dir);
            let primary_gpu = gpu.and_then(|v| v.0.first().copied()).or(target_cfg.gpu).unwrap_or(0);
            cmd_calibrate::run(primary_gpu, nvme.as_deref(), &out, json)?;
            Ok(0)
        }
        Command::Pack {
            manifest,
            weights,
            draft_weights,
            weight_overlays,
            out,
            machine,
            only_tier,
            all,
            run_derive,
            kernels,
            gpu,
            ram_budget,
            nvme_dir,
            json,
        } => {
            if all && only_tier.is_some() {
                return Err("`--all` and `--only-tier` are mutually exclusive".to_string());
            }
            if run_derive && only_tier.is_some() {
                return Err(
                    "`--run-derive` cannot be combined with `--only-tier`: derived `weight` buffers span all tiers and must be packed as a complete post-derive cache"
                        .to_string(),
                );
            }
            let manifest_path = require_path(manifest, target_cfg.manifest, "--manifest")?;
            let weights_path = require_path(weights, target_cfg.weights, "--weights")?;
            let draft_weights = draft_weights.or(target_cfg.draft_weights);
            let machine = machine.or(target_cfg.machine);
            let kernels = kernels.or(target_cfg.kernels);
            let ram_budget = ram_budget.or(target_cfg.ram_budget);
            let nvme = nvme_dir.or(target_cfg.nvme_dir).unwrap_or_else(default_nvme_dir);
            let parsed_tier = only_tier.as_deref().map(parse_arena_tier).transpose()?;
            let gpu_ordinals = gpu.map(|g| g.0).unwrap_or_else(|| vec![target_cfg.gpu.unwrap_or(0)]);
            let primary_gpu = gpu_ordinals.first().copied().unwrap_or(0);
            cmd_pack::run(PackOpts {
                manifest: &manifest_path,
                weights: &weights_path,
                draft_weights: draft_weights.as_deref(),
                weight_overlays: &weight_overlays,
                out: &out,
                machine: machine.as_deref(),
                only_tier: parsed_tier,
                run_derive,
                kernels: kernels.as_deref(),
                gpu: primary_gpu,
                gpu_ordinals: &gpu_ordinals,
                ram_budget: ram_budget.as_deref(),
                nvme_dir: &nvme,
                json,
            })?;
            Ok(0)
        }
        Command::Dump {
            engine,
            tokenizer,
            tokens,
            decode_tokens,
            prompt,
            program,
            prefill_first,
            steps,
            after,
            buffers,
            out,
            trace_workers,
            json,
        } => {
            let eng = engine.resolve(&target_cfg)?;
            cmd_dump::run(DumpOpts {
                manifest: eng.paths.manifest,
                kernels: eng.paths.kernels,
                weights: eng.paths.weights,
                draft_weights: eng.paths.draft_weights,
                weight_overlays: eng.paths.weight_overlays,
                kew_cache: eng.paths.kew_cache,
                machine: eng.paths.machine,
                gpu: eng.paths.gpu,
                gpu_ordinals: eng.paths.gpu_ordinals,
                ram_budget: eng.paths.ram_budget,
                nvme_dir: eng.paths.nvme_dir,
                expert_cache_mib: eng.expert_cache_mib,
                kv_resident: eng.kv_resident,
                kv_backing_pages: eng.kv_backing_pages,
                numa_node: eng.numa_node,
                cpu_threads: eng.cpu_threads,
                pin_mode: eng.pin_mode,
                pre_evict_cache: eng.pre_evict_cache,
                tokenizer: tokenizer.or(target_cfg.tokenizer),
                tokens,
                decode_tokens,
                prompt,
                program,
                prefill_first,
                steps,
                after,
                buffers,
                out,
                trace_workers,
                json,
            })?;
            Ok(0)
        }
        Command::Test { sub } => dispatch_test(sub, &target_cfg),
        Command::Bench {
            engine,
            workload,
            context_override,
            test_spill_cost,
            warmup,
            iters,
            out,
            tokenizer,
            tokens,
            prompt,
            synthetic_verify,
            compare,
            compare_target,
            compare_kernels,
            compare_draft_weights,
            compare_kew_cache,
            compare_workload,
            no_prewarm,
            abba_rounds,
            screen_first,
            screen_min_delta_pct,
            fail_on_dropped,
            watchdog_secs,
            json,
        } => {
            let cli_weights = engine.paths.base.artifacts.weights.clone();
            let cli_ram_budget = engine.paths.base.ram_budget.clone();
            let eng = engine.resolve(&target_cfg)?;
            let compare_cfg = match compare_target.as_deref() {
                Some(ct) => {
                    let loaded = loaded_cfg
                        .as_ref()
                        .ok_or_else(|| "`--compare-target` specified but no `kaze-edge.toml` was found".to_string())?;
                    Some(loaded.resolve_target(Some(ct))?)
                }
                None => None,
            };
            let eff_compare = compare.or_else(|| compare_cfg.as_ref().and_then(|c| c.manifest.clone()));
            if let Some(ref ct) = compare_target {
                if eff_compare.is_none() {
                    return Err(format!(
                        "target `{ct}` in `kaze-edge.toml` does not define `manifest` for `--compare-target`"
                    ));
                }
            }
            if eff_compare.is_none()
                && (compare_kernels.is_some()
                    || compare_draft_weights.is_some()
                    || compare_kew_cache.is_some()
                    || compare_workload.is_some())
            {
                return Err(
                    "`--compare-kernels`, `--compare-draft-weights`, `--compare-kew-cache`, and `--compare-workload` require `--compare` or `--compare-target`"
                        .to_string(),
                );
            }
            let (
                eff_compare_kernels,
                eff_compare_weights,
                eff_compare_draft,
                eff_compare_kew,
                eff_compare_ram_budget,
                eff_compare_workload,
            ) = match &compare_cfg {
                Some(ccfg) => (
                    compare_kernels.or_else(|| ccfg.kernels.clone()),
                    cli_weights.or_else(|| ccfg.weights.clone()),
                    compare_draft_weights.or_else(|| ccfg.draft_weights.clone()),
                    compare_kew_cache.or_else(|| ccfg.kew_cache.clone()),
                    cli_ram_budget.or_else(|| ccfg.ram_budget.clone()),
                    compare_workload.or_else(|| workload.clone()).or_else(|| ccfg.workload.clone()),
                ),
                None => (
                    compare_kernels,
                    eng.paths.weights.clone(),
                    compare_draft_weights.or_else(|| eng.paths.draft_weights.clone()),
                    compare_kew_cache.or_else(|| eng.paths.kew_cache.clone()),
                    eng.paths.ram_budget.clone(),
                    compare_workload,
                ),
            };
            cmd_bench::run(BenchOpts {
                manifest: eng.paths.manifest,
                kernels: eng.paths.kernels,
                weights: eng.paths.weights,
                draft_weights: eng.paths.draft_weights,
                weight_overlays: eng.paths.weight_overlays,
                kew_cache: eng.paths.kew_cache,
                workload: require_path(workload, target_cfg.workload, "--workload")?,
                machine: eng.paths.machine,
                gpu: eng.paths.gpu,
                gpu_ordinals: eng.paths.gpu_ordinals,
                ram_budget: eng.paths.ram_budget,
                nvme_dir: eng.paths.nvme_dir,
                expert_cache_mib: eng.expert_cache_mib,
                kv_resident: eng.kv_resident,
                kv_backing_pages: eng.kv_backing_pages,
                preserve_expert_cache: eng.preserve_expert_cache,
                context_override,
                numa_node: eng.numa_node,
                cpu_threads: eng.cpu_threads,
                pin_mode: eng.pin_mode,
                pre_evict_cache: eng.pre_evict_cache,
                test_spill_cost,
                warmup,
                iters,
                out,
                tokenizer: tokenizer.or(target_cfg.tokenizer),
                tokens,
                prompt,
                synthetic_verify,
                compare: eff_compare,
                compare_kernels: eff_compare_kernels,
                compare_weights: eff_compare_weights,
                compare_draft_weights: eff_compare_draft,
                compare_kew_cache: eff_compare_kew,
                compare_ram_budget: eff_compare_ram_budget,
                compare_workload: eff_compare_workload,
                no_prewarm,
                abba_rounds,
                screen_first,
                screen_min_delta_pct,
                fail_on_dropped,
                watchdog_secs,
                json,
            })
        }
        Command::Run {
            engine,
            speculative,
            context_override,
            context_sweep,
            test_spill_cost,
            tokenizer,
            tokens,
            decode_tokens,
            prompt,
            chat,
            system,
            no_think,
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            ignore_eos,
            steps,
            second_prompt,
            second_tokens,
            second_steps,
            dump_tensors,
            dump_buffers,
            dump_after_call,
            program,
            cycle_update_node_vars,
            eager,
            prompts_jsonl,
            out_jsonl,
            resume,
            reset_expert_cache,
            json,
        } => {
            let eng = engine.resolve(&target_cfg)?;
            let sampling = SamplingParams::validated(
                temperature,
                top_k,
                top_p,
                min_p,
                seed,
                0.0,
                0.0,
                1.0,
                0,
                ignore_eos,
                false,
                0,
            )
            .map_err(|e| e.to_string())?;
            cmd_run::run(RunOpts {
                manifest: eng.paths.manifest,
                kernels: eng.paths.kernels,
                weights: eng.paths.weights,
                draft_weights: eng.paths.draft_weights,
                weight_overlays: eng.paths.weight_overlays,
                kew_cache: eng.paths.kew_cache,
                speculative,
                machine: eng.paths.machine,
                gpu: eng.paths.gpu,
                gpu_ordinals: eng.paths.gpu_ordinals,
                ram_budget: eng.paths.ram_budget,
                nvme_dir: eng.paths.nvme_dir,
                expert_cache_mib: eng.expert_cache_mib,
                kv_resident: eng.kv_resident,
                kv_backing_pages: eng.kv_backing_pages,
                preserve_expert_cache: eng.preserve_expert_cache,
                context_override,
                context_sweep,
                test_spill_cost,
                numa_node: eng.numa_node,
                cpu_threads: eng.cpu_threads,
                pin_mode: eng.pin_mode,
                pre_evict_cache: eng.pre_evict_cache,
                tokenizer: tokenizer.or(target_cfg.tokenizer),
                tokens,
                decode_tokens,
                prompt,
                chat,
                system,
                no_think,
                sampling,
                ignore_eos,
                steps,
                second_prompt,
                second_tokens,
                second_steps,
                dump_tensors,
                dump_buffers,
                dump_after_call,
                program,
                cycle_update_node_vars,
                eager,
                prompts_jsonl,
                out_jsonl,
                resume,
                reset_expert_cache,
                json,
            })?;
            Ok(0)
        }
        Command::Serve {
            engine,
            tokenizer,
            host,
            port,
            max_concurrent_offload,
            dram_cache_budget,
            stop_idle_grace_ms,
            tool_parser,
            reasoning_parser,
            seed,
            trace,
            trace_dir,
            trace_port,
            trace_spans,
            trace_gpu_kernels,
        } => {
            let eng = engine.resolve(&target_cfg)?;
            cmd_serve::run(ServeOpts {
                manifest: eng.paths.manifest,
                kernels: eng.paths.kernels,
                weights: eng.paths.weights,
                draft_weights: eng.paths.draft_weights,
                weight_overlays: eng.paths.weight_overlays,
                kew_cache: eng.paths.kew_cache,
                machine: eng.paths.machine,
                gpu: eng.paths.gpu,
                gpu_ordinals: eng.paths.gpu_ordinals,
                ram_budget: eng.paths.ram_budget,
                nvme_dir: eng.paths.nvme_dir,
                expert_cache_mib: eng.expert_cache_mib,
                kv_resident: eng.kv_resident,
                kv_backing_pages: eng.kv_backing_pages,
                numa_node: eng.numa_node,
                cpu_threads: eng.cpu_threads,
                pin_mode: eng.pin_mode,
                pre_evict_cache: eng.pre_evict_cache,
                tokenizer: tokenizer.or(target_cfg.tokenizer),
                host,
                port,
                max_concurrent_offload,
                dram_cache_budget,
                stop_idle_grace_ms,
                preserve_expert_cache: eng.preserve_expert_cache,
                tool_parser,
                reasoning_parser,
                seed,
                trace,
                trace_dir,
                trace_port,
                trace_spans,
                trace_gpu_kernels,
            })?;
            Ok(0)
        }
        Command::Workload {
            manifest,
            machine,
            trace,
            out,
            gpu,
            spec_tokens,
            spec_acceptance,
            mean_accept_length,
            accept_length_probs,
            acceptance_seed,
            json,
        } => {
            let manifest_path = require_path(manifest, target_cfg.manifest, "--manifest")?;
            let machine_path = machine.or(target_cfg.machine);
            let gpu_ordinals = gpu.map(|g| g.0).unwrap_or_else(|| target_cfg.gpu.into_iter().collect());
            cmd_workload::run(WorkloadOpts {
                gpu_ordinals: &gpu_ordinals,
                spec_tokens: spec_tokens.as_deref(),
                spec_acceptance,
                mean_accept_length,
                accept_length_probs: accept_length_probs.as_deref(),
                acceptance_seed,
                manifest: &manifest_path,
                machine: machine_path.as_deref(),
                trace: &trace,
                out: &out,
                json,
            })
        }
    }
}

fn dispatch_test(sub: TestCommand, target_cfg: &TargetConfig) -> Result<i32, String> {
    match sub {
        TestCommand::Span {
            reference,
            cand,
            cand_kernels,
            base,
            program,
            tokens,
            rel_l2_tol,
            cos_tol,
            noise_multiplier,
            static_only,
            no_self_noise,
            json,
        } => {
            let resolved = base.resolve(target_cfg);
            cmd_test::run_span(TestSpanOpts {
                reference: require_path(reference, target_cfg.reference.clone(), "--ref")?,
                cand,
                kernels: resolved.artifacts.kernels,
                cand_kernels,
                weights: resolved.artifacts.weights,
                draft_weights: resolved.artifacts.draft_weights,
                weight_overlays: resolved.artifacts.weight_overlays,
                kew_cache: resolved.artifacts.kew_cache,
                machine: resolved.artifacts.machine,
                gpu: resolved.gpu,
                gpu_ordinals: resolved.gpu_ordinals,
                ram_budget: resolved.ram_budget,
                nvme_dir: resolved.nvme_dir,
                program,
                tokens,
                rel_l2_tol,
                cos_tol,
                noise_multiplier,
                static_only,
                no_self_noise,
                json,
            })
        }
        TestCommand::Logits { sub } => match sub {
            TestLogitsCommand::Record {
                paths,
                tokenizer,
                tokens,
                decode_tokens,
                prompt,
                questions,
                capacity,
                logits_buffer,
                steps,
                seed,
                out,
                json,
            } => {
                let req = paths.resolve_required(target_cfg)?;
                cmd_test::run_logits_record(TestLogitsRecordOpts {
                    manifest: req.manifest,
                    kernels: req.kernels,
                    weights: req.weights,
                    draft_weights: req.draft_weights,
                    weight_overlays: req.weight_overlays,
                    kew_cache: req.kew_cache,
                    machine: req.machine,
                    gpu: req.gpu,
                    gpu_ordinals: req.gpu_ordinals,
                    ram_budget: req.ram_budget,
                    nvme_dir: req.nvme_dir,
                    tokenizer: tokenizer.or_else(|| target_cfg.tokenizer.clone()),
                    tokens,
                    decode_tokens,
                    prompt,
                    questions,
                    capacity,
                    logits_buffer,
                    steps,
                    seed,
                    out,
                    json,
                })
            }
            TestLogitsCommand::Check {
                ref_dir,
                cand_dir,
                paths,
                tokens,
                decode_tokens,
                steps,
                seed,
                max_prompts,
                rows,
                capacity,
                logits_buffer,
                cos_threshold,
                kl_threshold,
                max_kl,
                median_kl,
                max_regret_1,
                compare_all_tensors,
                json,
            } => {
                let opt = paths.resolve_optional(target_cfg);
                cmd_test::run_logits_check(TestLogitsCheckOpts {
                    ref_dir,
                    cand_dir,
                    manifest: opt.manifest,
                    kernels: opt.base.artifacts.kernels,
                    weights: opt.base.artifacts.weights,
                    draft_weights: opt.base.artifacts.draft_weights,
                    weight_overlays: opt.base.artifacts.weight_overlays,
                    kew_cache: opt.base.artifacts.kew_cache,
                    machine: opt.base.artifacts.machine,
                    gpu: opt.base.gpu,
                    gpu_ordinals: opt.base.gpu_ordinals,
                    ram_budget: opt.base.ram_budget,
                    nvme_dir: opt.base.nvme_dir,
                    tokens,
                    decode_tokens,
                    steps,
                    seed,
                    max_prompts,
                    rows,
                    capacity,
                    logits_buffer,
                    cos_threshold,
                    kl_threshold,
                    max_kl_threshold: max_kl,
                    median_kl_threshold: median_kl,
                    max_regret_1,
                    compare_all_tensors,
                    json,
                })
            }
        },
        TestCommand::Invariants {
            paths,
            tokens,
            cos_tol,
            kl_tol,
            check_chunk_prefill,
            check_lru_eviction,
            check_vmm_resize,
            check_ram_budget_overflow,
            check_spill_admissibility,
            check_spill_odirect,
            check_all,
            spill_mib,
            json,
        } => {
            let opt = paths.resolve_optional(target_cfg);
            cmd_test::run_invariants(TestInvariantsOpts {
                manifest: opt.manifest,
                kernels: opt.base.artifacts.kernels,
                weights: opt.base.artifacts.weights,
                draft_weights: opt.base.artifacts.draft_weights,
                weight_overlays: opt.base.artifacts.weight_overlays,
                kew_cache: opt.base.artifacts.kew_cache,
                machine: opt.base.artifacts.machine,
                gpu: opt.base.gpu,
                gpu_ordinals: opt.base.gpu_ordinals,
                ram_budget: opt.base.ram_budget,
                nvme_dir: opt.base.nvme_dir,
                tokens,
                cos_tol,
                kl_tol,
                check_chunk_prefill,
                check_lru_eviction: check_lru_eviction || check_all,
                check_vmm_resize,
                check_ram_budget_overflow: check_ram_budget_overflow || check_all,
                ram_budget_overflow_explicit: check_ram_budget_overflow,
                check_spill_admissibility: check_spill_admissibility || check_all,
                check_spill_odirect: check_spill_odirect || check_all,
                spill_mib,
                json,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WorkspaceConfig;
    use kaze_edge_runtime::format_json_output;
    use std::path::Path;

    #[test]
    fn cli_flags_override_kaze_edge_toml_target_defaults_and_top_level() {
        let toml_raw = r#"
default_target = "prod"
gpu = 0
ram_budget = "64G"
nvme_dir = "/cfg/spill"

[defaults]
kernels = "build"
machine = "machine.toml"
weights = "/cfg/weights"

[targets.prod]
gpu = 1
manifest = "manifests/prod.json"
kew_cache = "cache.kew"
ram_budget = "48G"
"#;
        let ws: WorkspaceConfig = toml::from_str(toml_raw).expect("parse toml");
        let loaded = LoadedConfig { base_dir: PathBuf::from("/repo"), config: ws };
        let target_cfg = loaded.resolve_target(None).expect("resolve default target");

        // 1. CLI inherits target defaults when flags are omitted.
        let cli_default = Cli::try_parse_from(["kaze-edge", "run", "--steps", "4"]).expect("parse run");
        let Command::Run { engine, steps, .. } = cli_default.command else {
            panic!("expected Run");
        };
        assert_eq!(steps, 4);
        let res_def = engine.resolve(&target_cfg).expect("resolve defaults");
        assert_eq!(res_def.paths.manifest, Path::new("/repo/manifests/prod.json"));
        assert_eq!(res_def.paths.kernels, Path::new("/repo/build"));
        assert_eq!(res_def.paths.weights.as_deref(), Some(Path::new("/cfg/weights")));
        assert_eq!(res_def.paths.kew_cache.as_deref(), Some(Path::new("/repo/cache.kew")));
        assert_eq!(res_def.paths.machine.as_deref(), Some(Path::new("/repo/machine.toml")));
        assert_eq!(res_def.paths.gpu, 1);
        assert_eq!(res_def.paths.ram_budget.as_deref(), Some("48G"));
        assert_eq!(res_def.paths.nvme_dir, Path::new("/cfg/spill"));

        // 2. Explicit CLI flags take highest precedence over `kaze-edge.toml`.
        let cli_override = Cli::try_parse_from([
            "kaze-edge",
            "--target",
            "prod",
            "serve",
            "--manifest",
            "/override/m.json",
            "--kernels",
            "/override/k",
            "--gpu",
            "3",
            "--ram-budget",
            "16G",
            "--port",
            "9090",
            "--dram-cache-budget",
            "8G",
            "--stop-idle-grace-ms",
            "5000",
            "--preserve-expert-cache",
            "--seed",
            "1337",
        ])
        .expect("parse serve override");
        assert_eq!(cli_override.target.as_deref(), Some("prod"));
        let Command::Serve { engine, port, dram_cache_budget, stop_idle_grace_ms, seed, .. } = cli_override.command
        else {
            panic!("expected Serve");
        };
        assert_eq!(port, 9090);
        assert_eq!(dram_cache_budget.as_deref(), Some("8G"));
        assert_eq!(stop_idle_grace_ms, Some(5000));
        assert_eq!(seed, Some(1337));
        let res_ov = engine.resolve(&target_cfg).expect("resolve overrides");
        assert!(res_ov.preserve_expert_cache);

        // Verify explicit `--preserve-expert-cache=false` overrides `kaze-edge.toml` `true`.
        let mut cfg_with_preserve = target_cfg.clone();
        cfg_with_preserve.preserve_expert_cache = Some(true);
        let cli_disable =
            Cli::try_parse_from(["kaze-edge", "serve", "--preserve-expert-cache=false"]).expect("parse false override");
        let Command::Serve { engine: eng_dis, .. } = cli_disable.command else { panic!("expected Serve") };
        let res_dis = eng_dis.resolve(&cfg_with_preserve).expect("resolve false override");
        assert!(!res_dis.preserve_expert_cache);
        assert_eq!(res_ov.paths.manifest, Path::new("/override/m.json"));
        assert_eq!(res_ov.paths.kernels, Path::new("/override/k"));
        assert_eq!(res_ov.paths.gpu, 3);
        assert_eq!(res_ov.paths.ram_budget.as_deref(), Some("16G"));
        // Unspecified fields still fall back to target config.
        assert_eq!(res_ov.paths.weights.as_deref(), Some(Path::new("/cfg/weights")));
    }

    #[test]
    fn unified_json_flag_parses_across_verify_and_test_subcommands_with_consistent_formatting() {
        let v = Cli::try_parse_from(["kaze-edge", "verify", "m.json", "--no-protocol", "--json"]).expect("verify");
        match v.command {
            Command::Verify { manifest, no_protocol, json, .. } => {
                assert_eq!(manifest.as_deref(), Some(Path::new("m.json")));
                assert!(no_protocol);
                assert!(json);
            }
            _ => panic!("expected Verify"),
        }

        let sp = Cli::try_parse_from(["kaze-edge", "test", "span", "--ref", "a.json", "--cand", "b.json", "--json"])
            .expect("test span");
        match sp.command {
            Command::Test { sub: TestCommand::Span { json, .. } } => assert!(json),
            _ => panic!("expected Test::Span"),
        }

        let lc = Cli::try_parse_from(["kaze-edge", "test", "logits", "check", "--ref-dir", "r", "--json"])
            .expect("test logits check");
        match lc.command {
            Command::Test { sub: TestCommand::Logits { sub: TestLogitsCommand::Check { json, .. } } } => {
                assert!(json)
            }
            _ => panic!("expected Test::Logits::Check"),
        }

        let inv = Cli::try_parse_from(["kaze-edge", "test", "invariants", "--json"]).expect("test invariants");
        match inv.command {
            Command::Test { sub: TestCommand::Invariants { json, .. } } => assert!(json),
            _ => panic!("expected Test::Invariants"),
        }

        let sample = serde_json::json!({"status": "ok", "count": 2});
        let compact = format_json_output(&sample, true).expect("compact json");
        let pretty = format_json_output(&sample, false).expect("pretty json");
        assert!(!compact.contains('\n'), "--json must produce compact single-line JSON");
        assert!(pretty.contains('\n'), "default output must be pretty-printed JSON");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&compact).unwrap(),
            serde_json::from_str::<serde_json::Value>(&pretty).unwrap()
        );
    }

    #[test]
    fn cli_new_flags_and_fail_closed_guards_parse_cleanly() {
        // 1. `test invariants`: tighter default tolerances + auto/explicit `--check-vmm-resize`.
        let inv_default = Cli::try_parse_from(["kaze-edge", "test", "invariants"]).expect("parse default invariants");
        match inv_default.command {
            Command::Test { sub: TestCommand::Invariants { cos_tol, kl_tol, check_vmm_resize, .. } } => {
                assert!((cos_tol - kaze_edge_test::DEFAULT_INVARIANT_COS_TOL).abs() < 1e-12);
                assert!((kl_tol - kaze_edge_test::DEFAULT_INVARIANT_KL_TOL).abs() < 1e-12);
                assert_eq!(check_vmm_resize, None);
            }
            _ => panic!("expected Test::Invariants"),
        }
        let inv_bare = Cli::try_parse_from(["kaze-edge", "test", "invariants", "--check-vmm-resize"])
            .expect("parse bare --check-vmm-resize");
        match inv_bare.command {
            Command::Test { sub: TestCommand::Invariants { check_vmm_resize, .. } } => {
                assert_eq!(check_vmm_resize, Some(true));
            }
            _ => panic!("expected Test::Invariants"),
        }
        let inv_false = Cli::try_parse_from(["kaze-edge", "test", "invariants", "--check-vmm-resize=false"])
            .expect("parse --check-vmm-resize=false");
        match inv_false.command {
            Command::Test { sub: TestCommand::Invariants { check_vmm_resize, .. } } => {
                assert_eq!(check_vmm_resize, Some(false));
            }
            _ => panic!("expected Test::Invariants"),
        }

        // 2. `pack --run-derive --only-tier` rejected fail-closed in `dispatch`.
        let pack_bad = Cli::try_parse_from([
            "kaze-edge",
            "pack",
            "--manifest",
            "m.json",
            "--weights",
            "w",
            "--out",
            "o",
            "--run-derive",
            "--only-tier",
            "nvme_direct",
        ])
        .expect("parse pack");
        let err = dispatch(pack_bad).expect_err("--run-derive + --only-tier must fail closed");
        assert!(err.contains("--run-derive") && err.contains("--only-tier"), "unexpected error: {err}");

        // 3. `dump --prefill-first` & `--decode-tokens`.
        let dump_cli = Cli::try_parse_from([
            "kaze-edge",
            "dump",
            "--out",
            "out",
            "--decode-tokens",
            "10,20",
            "--prefill-first=false",
        ])
        .expect("parse dump");
        match dump_cli.command {
            Command::Dump { decode_tokens, prefill_first, .. } => {
                assert_eq!(decode_tokens.as_deref(), Some("10,20"));
                assert_eq!(prefill_first, Some(false));
            }
            _ => panic!("expected Dump"),
        }

        // 4. `bench`: default 1 palindromic ABBA block + `--synthetic-verify` + `--tokens`.
        let bench_cli = Cli::try_parse_from(["kaze-edge", "bench", "--synthetic-verify", "--tokens", "1,2,3"])
            .expect("parse bench");
        match bench_cli.command {
            Command::Bench { abba_rounds, synthetic_verify, tokens, .. } => {
                assert_eq!(abba_rounds, 1);
                assert!(synthetic_verify);
                assert_eq!(tokens.as_deref(), Some("1,2,3"));
            }
            _ => panic!("expected Bench"),
        }

        // 5. `run --temperature NaN` rejected fail-closed via `SamplingParams::validated`.
        let run_nan =
            Cli::try_parse_from(["kaze-edge", "run", "--manifest", "m.json", "--kernels", "k", "--temperature", "NaN"])
                .expect("parse run NaN");
        let err = dispatch(run_nan).expect_err("NaN temperature must fail closed");
        assert!(err.contains("temperature"), "unexpected error: {err}");
    }

    #[test]
    fn serve_tool_parser_accepts_declarative_grammars_and_rejects_unknown_names() {
        for (raw, expected) in [
            ("none", ToolParser::None),
            ("xml_function", ToolParser::XmlFunction),
            ("json_tag", ToolParser::JsonTag),
            ("json_array", ToolParser::JsonArray),
            ("auto", ToolParser::Auto),
        ] {
            let parsed = Cli::try_parse_from(["kaze-edge", "serve", "--tool-parser", raw])
                .unwrap_or_else(|e| panic!("expected --tool-parser {raw} to parse: {e}"));
            match parsed.command {
                Command::Serve { tool_parser, .. } => assert_eq!(tool_parser, Some(expected)),
                _ => panic!("expected Serve"),
            }
        }

        // Legacy vendor-named or misspelled parser names must fail closed.
        for bad in ["vendor_v3_coder", "legacy_json_tag", "xml_functoin", "json_tags", ""] {
            let err = Cli::try_parse_from(["kaze-edge", "serve", "--tool-parser", bad])
                .expect_err("non-grammar --tool-parser must be rejected")
                .to_string();
            assert!(
                err.contains("none|xml_function|json_tag|json_array|auto"),
                "expected allowed grammar list in error for `{bad}`, got: {err}"
            );
        }

        // Verify `calibrate --json` flag parses cleanly.
        let cal = Cli::try_parse_from(["kaze-edge", "calibrate", "--out", "machine.toml", "--json"])
            .expect("parse calibrate --json");
        match cal.command {
            Command::Calibrate { out, json, .. } => {
                assert_eq!(out, Path::new("machine.toml"));
                assert!(json);
            }
            _ => panic!("expected Calibrate"),
        }

        // Verify v1 6-verb control plane flags (`contract`, `verify --check-abi`, `test logits`, `bench`).
        let ctr = Cli::try_parse_from(["kaze-edge", "contract", "--json"]).expect("parse contract");
        assert!(matches!(ctr.command, Command::Contract { json: true }));

        let vabi = Cli::try_parse_from(["kaze-edge", "verify", "m.json", "--kernels", "k", "--check-abi", "--json"])
            .expect("parse verify --check-abi");
        assert!(matches!(vabi.command, Command::Verify { check_abi: true, json: true, .. }));

        let lrec = Cli::try_parse_from([
            "kaze-edge",
            "test",
            "logits",
            "record",
            "--manifest",
            "m.json",
            "--kernels",
            "k",
            "--gpu",
            "0",
            "--out",
            "out_dir",
            "--questions",
            "q.jsonl",
            "--capacity",
            "64",
            "--logits-buffer",
            "lm_logits",
            "--json",
        ])
        .expect("parse test logits record");
        match lrec.command {
            Command::Test {
                sub:
                    TestCommand::Logits { sub: TestLogitsCommand::Record { questions, capacity, logits_buffer, json, .. } },
            } => {
                assert_eq!(questions.as_deref(), Some(Path::new("q.jsonl")));
                assert_eq!(capacity, Some(64));
                assert_eq!(logits_buffer.as_deref(), Some("lm_logits"));
                assert!(json);
            }
            _ => panic!("expected Test::Logits::Record"),
        }

        let lchk = Cli::try_parse_from([
            "kaze-edge",
            "test",
            "logits",
            "check",
            "--ref",
            "ref_dir",
            "--max-prompts",
            "4",
            "--kl",
            "0.03",
            "--median-kl",
            "0.01",
            "--max-regret-1",
            "2",
            "--rows",
            "8",
            "--capacity",
            "128",
            "--logits-buffer",
            "lm_logits",
            "--json",
        ])
        .expect("parse test logits check v1 flags");
        match lchk.command {
            Command::Test {
                sub:
                    TestCommand::Logits {
                        sub:
                            TestLogitsCommand::Check {
                                ref_dir,
                                max_prompts,
                                kl_threshold,
                                median_kl,
                                max_regret_1,
                                rows,
                                capacity,
                                logits_buffer,
                                json,
                                ..
                            },
                    },
            } => {
                assert_eq!(ref_dir, Path::new("ref_dir"));
                assert_eq!(max_prompts, Some(4));
                assert!((kl_threshold - 0.03).abs() < 1e-12);
                assert_eq!(median_kl, Some(0.01));
                assert_eq!(max_regret_1, Some(2));
                assert_eq!(rows, Some(8));
                assert_eq!(capacity, Some(128));
                assert_eq!(logits_buffer.as_deref(), Some("lm_logits"));
                assert!(json);
            }
            _ => panic!("expected Test::Logits::Check"),
        }

        let bench_v1 = Cli::try_parse_from([
            "kaze-edge",
            "bench",
            "--manifest",
            "a.json",
            "--kernels",
            "ka",
            "--compare",
            "b.json",
            "--compare-kernels",
            "kb",
            "--workload",
            "wl.toml",
            "--abba-rounds",
            "2",
            "--screen-first",
            "--screen-min-delta-pct",
            "-1.5",
            "--fail-on-dropped",
            "--watchdog-secs",
            "600",
            "--json",
        ])
        .expect("parse bench v1 flags");
        match bench_v1.command {
            Command::Bench {
                abba_rounds,
                screen_first,
                screen_min_delta_pct,
                fail_on_dropped,
                watchdog_secs,
                json,
                ..
            } => {
                assert_eq!(abba_rounds, 2);
                assert!(screen_first);
                assert!((screen_min_delta_pct + 1.5).abs() < 1e-12);
                assert!(fail_on_dropped);
                assert_eq!(watchdog_secs, Some(600));
                assert!(json);
            }
            _ => panic!("expected Bench"),
        }

        // Verify `serve --trace ...` and `workload --manifest ... --trace ... --out ... --json`.
        let srv_tr = Cli::try_parse_from([
            "kaze-edge",
            "serve",
            "--trace",
            "--trace-dir",
            "/tmp/traces",
            "--trace-port",
            "9100",
            "--trace-spans",
            "--trace-gpu-kernels",
        ])
        .expect("parse serve --trace");
        match srv_tr.command {
            Command::Serve { trace, trace_dir, trace_port, trace_spans, trace_gpu_kernels, .. } => {
                assert!(trace);
                assert_eq!(trace_dir.as_deref(), Some(Path::new("/tmp/traces")));
                assert_eq!(trace_port, Some(9100));
                assert!(trace_spans);
                assert!(trace_gpu_kernels);
            }
            _ => panic!("expected Serve"),
        }

        let wl = Cli::try_parse_from([
            "kaze-edge",
            "workload",
            "--spec-tokens",
            "ids.json",
            "--gpu",
            "1,0",
            "--manifest",
            "m.json",
            "--machine",
            "machine.toml",
            "--trace",
            "/tmp/traces",
            "--out",
            "workloads/serve.toml",
            "--json",
        ])
        .expect("parse workload --trace");
        match wl.command {
            Command::Workload { manifest, machine, trace, out, gpu, spec_tokens, json, .. } => {
                assert_eq!(manifest.as_deref(), Some(Path::new("m.json")));
                assert_eq!(machine.as_deref(), Some(Path::new("machine.toml")));
                assert_eq!(spec_tokens.as_deref(), Some(Path::new("ids.json")));
                assert_eq!(gpu.unwrap().0, [1, 0]);
                assert_eq!(trace, Path::new("/tmp/traces"));
                assert_eq!(out, Path::new("workloads/serve.toml"));
                assert!(json);
            }
            _ => panic!("expected Workload"),
        }

        // Verify comma-separated multi-GPU `--gpu 0,1`, `--prompts`, `--max-tokens`, `--seed`,
        // and `--json` error envelope formatting.
        let multi_gpu_bench = Cli::try_parse_from([
            "kaze-edge",
            "bench",
            "--manifest",
            "a.json",
            "--kernels",
            "ka",
            "--compare",
            "b.json",
            "--compare-kernels",
            "kb",
            "--workload",
            "wl.toml",
            "--gpu",
            "1,2",
            "--json",
        ])
        .expect("parse multi-gpu bench");
        assert!(multi_gpu_bench.command.wants_json());
        match multi_gpu_bench.command {
            Command::Bench { engine, .. } => assert_eq!(engine.paths.base.gpu, Some(GpuOrdinals(vec![1, 2]))),
            _ => panic!("expected Bench"),
        }
        assert!(
            Cli::try_parse_from(["kaze-edge", "bench", "--gpu", "1,1"]).is_err(),
            "duplicate GPU ordinal must fail"
        );
        assert!(Cli::try_parse_from(["kaze-edge", "calibrate", "--out", "m.toml", "--gpu", "0,1", "--json"]).is_ok());
        assert!(Cli::try_parse_from([
            "kaze-edge",
            "test",
            "logits",
            "record",
            "--manifest",
            "m.json",
            "--kernels",
            "k",
            "--prompts",
            "q.jsonl",
            "--max-tokens",
            "12",
            "--seed",
            "42",
            "--out",
            "anc",
            "--json",
        ])
        .is_ok());
        let err_json: serde_json::Value = serde_json::from_str(&format_cli_error_json(false, "boom")).unwrap();
        assert_eq!(err_json["pass"], serde_json::json!(false));
        assert_eq!(err_json["errors"][0], serde_json::json!("boom"));
        let verify_err_json: serde_json::Value = serde_json::from_str(&format_cli_error_json(true, "bad")).unwrap();
        assert_eq!(verify_err_json["pass"], serde_json::json!(false));
        assert_eq!(verify_err_json["warnings"], serde_json::json!([]));
        assert_eq!(verify_err_json["abi_mismatches"], serde_json::json!([]));
    }
}
