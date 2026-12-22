//! `kaze-edge workload`: compiles zero-privilege `steps.parquet` serving traces into a
//! monotonically sorted (`context * seqs` non-decreasing) `workload.toml` verified against
//! `--manifest`'s SHA-256.

use std::path::Path;

use kaze_edge_runtime::format_json_output;
use kaze_edge_trace::compile_trace_to_workload_with_machine;

pub struct WorkloadOpts<'a> {
    pub manifest: &'a Path,
    pub machine: Option<&'a Path>,
    pub trace: &'a Path,
    pub out: &'a Path,
    pub json: bool,
}

pub fn run(opts: WorkloadOpts<'_>) -> Result<i32, String> {
    let report = compile_trace_to_workload_with_machine(opts.manifest, opts.machine, opts.trace, opts.out)?;
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(if report.pass { 0 } else { 1 })
}
