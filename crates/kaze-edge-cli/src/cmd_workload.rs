//! `kaze-edge workload`: compiles zero-privilege `steps.parquet` serving traces into a
//! monotonically sorted (`context * seqs` non-decreasing) `workload.toml` verified against
//! `--manifest`'s SHA-256.

use std::path::Path;

use kaze_edge_runtime::format_json_output;
use kaze_edge_trace::{compile_trace_to_workload_with_options, WorkloadCompileOptions};

pub struct WorkloadOpts<'a> {
    pub manifest: &'a Path,
    pub machine: Option<&'a Path>,
    pub gpu_ordinals: &'a [u32],
    pub spec_tokens: Option<&'a Path>,
    pub trace: &'a Path,
    pub out: &'a Path,
    pub json: bool,
}

pub fn run(opts: WorkloadOpts<'_>) -> Result<i32, String> {
    let tokens = opts
        .spec_tokens
        .map(|path| {
            let raw = std::fs::read(path).map_err(|e| format!("read --spec-tokens `{}`: {e}", path.display()))?;
            let ids = serde_json::from_slice::<Vec<u32>>(&raw)
                .map_err(|e| format!("--spec-tokens must be a JSON array of unsigned token IDs: {e}"))?;
            if ids.is_empty() {
                return Err("--spec-tokens must not be empty".to_string());
            }
            Ok(ids)
        })
        .transpose()?;
    let report = compile_trace_to_workload_with_options(
        opts.manifest,
        opts.trace,
        opts.out,
        WorkloadCompileOptions {
            machine_path: opts.machine,
            gpu_ordinals: opts.gpu_ordinals,
            spec_tokens: tokens.as_deref(),
        },
    )?;
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(if report.pass { 0 } else { 1 })
}
