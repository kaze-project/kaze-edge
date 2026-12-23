//! Zero-privilege online serving tracer (`kaze-edge-trace`) & trace-to-workload compiler.
//!
//! Depended on ONLY by `kaze-edge-cli` so `kaze-edge-exec` and `kaze-edge-serve` stay lean.
//! - Lock-free bounded SPSC ring ([`StepTraceRing`] returning owned `(TraceProducer, TraceConsumer)`)
//!   of fixed-size `Copy` [`StepTraceRow`]s.
//! - Zero-dependency pure-Rust Apache Parquet v1 writer/reader ([`write_steps_parquet`],
//!   [`read_steps_parquet`], [`write_spans_parquet`], [`read_spans_parquet`]).
//! - Quarter-hour rotated background writer ([`OnlineTraceSession`]) with atomic `.parquet.part` rename.
//! - Monotonic trace-to-workload compiler ([`compile_trace_to_workload`]).

#![cfg_attr(not(feature = "cupti"), forbid(unsafe_code))]

pub mod acceptance;
pub mod cupti;
pub mod parquet;
pub mod ring;
pub mod workload;
pub mod writer;

pub use acceptance::{ForcedAcceptance, SpecAcceptance};
pub use cupti::{probe_cupti, CuptiProbeStatus};
pub use parquet::{
    read_spans_parquet, read_steps_parquet, write_spans_parquet, write_steps_parquet, SpanRecord, StepRecord,
    TraceFileMetadata,
};
pub use ring::{
    copy_str_truncated, StepTraceRing, StepTraceRow, TraceConsumer, TraceProducer, TraceRingStats, MAX_PROGRAM_LEN,
    MAX_SHAPE_LEN, MAX_VARS_LEN, STEP_ROW_BYTES,
};
pub use workload::{
    compile_trace_to_workload, compile_trace_to_workload_with_machine, compile_trace_to_workload_with_options,
    snap_kv_bucket, snap_kv_bucket_bounded, WorkloadCompileOptions, WorkloadCompileReport,
};
pub use writer::{
    format_rotated_parquet_path, utc_components_from_unix_secs, OnlineTraceSession, TraceWriterConfig,
    DEFAULT_ROTATION_INTERVAL_SECS, DEFAULT_TRACE_RING_CAPACITY,
};
