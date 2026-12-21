//! Background quarter-hour rotating Parquet trace writer (`<dir>/date=YYYY-MM-DD/rank=0/HHMMSS.steps.parquet`).
//!
//! Drains the bounded lock-free [`StepTraceRing`] off the decode hot path, aligns monotonic step
//! timestamps to `unix_ns` using a startup-calibrated `clock_offset_ns`, writes atomically via
//! `.parquet.part` rename, supports explicit `rotate_now()` (`POST /kaze/trace/rotate`), and
//! drains + flushes cleanly on `Drop`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cupti::{probe_cupti, CuptiProbeStatus};
use crate::parquet::{write_spans_parquet, write_steps_parquet, SpanRecord, StepRecord, TraceFileMetadata};
use crate::ring::{StepTraceRing, StepTraceRow};

/// Default lock-free SPSC ring capacity (4096 rows = 1 MiB flat allocation).
pub const DEFAULT_TRACE_RING_CAPACITY: usize = 4096;

/// Default quarter-hour rotation window (900 seconds = 15 minutes).
pub const DEFAULT_ROTATION_INTERVAL_SECS: u64 = 900;

/// Configuration for [`OnlineTraceSession`].
#[derive(Debug, Clone)]
pub struct TraceWriterConfig {
    pub trace_dir: PathBuf,
    pub model: String,
    pub manifest_sha256: String,
    pub version: String,
    pub rank: u32,
    pub record_spans: bool,
    pub gpu_kernels: bool,
    pub ring_capacity: usize,
    pub rotation_interval_secs: u64,
}

impl TraceWriterConfig {
    pub fn new(trace_dir: PathBuf, model: String, manifest_sha256: String) -> Self {
        Self {
            trace_dir,
            model,
            manifest_sha256,
            version: env!("CARGO_PKG_VERSION").to_string(),
            rank: 0,
            record_spans: false,
            gpu_kernels: false,
            ring_capacity: DEFAULT_TRACE_RING_CAPACITY,
            rotation_interval_secs: DEFAULT_ROTATION_INTERVAL_SECS,
        }
    }
}

enum WriterCommand {
    RotateNow(mpsc::Sender<Result<String, String>>),
    Shutdown,
}

/// Converts Unix epoch seconds (UTC) into `(year, month, day, hour, minute, second)` using
/// Howard Hinnant's civil-from-days algorithm (zero external date crates).
pub fn utc_components_from_unix_secs(unix_secs: i64) -> (i32, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let rem = unix_secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m as u32, d as u32, hour, minute, second)
}

/// Formats `<trace_dir>/date=YYYY-MM-DD/rank=<rank>/HHMMSS.<suffix>` (e.g. `steps.parquet`).
pub fn format_rotated_parquet_path(trace_dir: &Path, rank: u32, unix_secs: i64, suffix: &str) -> PathBuf {
    let (year, month, day, hour, min, sec) = utc_components_from_unix_secs(unix_secs);
    trace_dir
        .join(format!("date={year:04}-{month:02}-{day:02}"))
        .join(format!("rank={rank}"))
        .join(format!("{hour:02}{min:02}{sec:02}.{suffix}"))
}

fn unique_rotated_pair(trace_dir: &Path, rank: u32, unix_secs: i64) -> (PathBuf, PathBuf) {
    let base_steps = format_rotated_parquet_path(trace_dir, rank, unix_secs, "steps.parquet");
    if !base_steps.exists() {
        let base_spans = format_rotated_parquet_path(trace_dir, rank, unix_secs, "spans.parquet");
        return (base_steps, base_spans);
    }
    for bump in 1..10_000i64 {
        let cand_steps = format_rotated_parquet_path(trace_dir, rank, unix_secs, &format!("{bump}.steps.parquet"));
        if !cand_steps.exists() {
            let cand_spans = format_rotated_parquet_path(trace_dir, rank, unix_secs, &format!("{bump}.spans.parquet"));
            return (cand_steps, cand_spans);
        }
    }
    (base_steps, format_rotated_parquet_path(trace_dir, rank, unix_secs, "spans.parquet"))
}

fn now_unix_ns() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos().min(i64::MAX as u128) as i64)
}

/// Handle to the running zero-privilege online trace writer.
///
/// Producer calls `record_row` (wait-free, zero heap alloc) from the scheduler actor thread, while
/// HTTP `/kaze/trace/rotate` calls `rotate_now()`. Dropping `OnlineTraceSession` flushes all
/// remaining buffered rows atomically before joining the background thread.
pub struct OnlineTraceSession {
    ring: Arc<StepTraceRing>,
    seq_counter: AtomicI64,
    mono_origin: Instant,
    clock_offset_ns: i64,
    cmd_tx: mpsc::Sender<WriterCommand>,
    stopped: AtomicBool,
    cupti_status: Option<CuptiProbeStatus>,
    worker: std::sync::Mutex<Option<JoinHandle<()>>>,
}

impl OnlineTraceSession {
    /// Spawns the background rotating Parquet writer thread and calibrates `clock_offset_ns`.
    pub fn start(cfg: TraceWriterConfig) -> Result<Self, String> {
        std::fs::create_dir_all(&cfg.trace_dir)
            .map_err(|e| format!("create trace_dir `{}`: {e}", cfg.trace_dir.display()))?;

        let cupti_status = if cfg.gpu_kernels {
            let status = probe_cupti();
            if let CuptiProbeStatus::Unavailable(ref msg) = status {
                eprintln!("warning: --trace-gpu-kernels: {msg}");
            }
            Some(status)
        } else {
            None
        };

        let mono_origin = Instant::now();
        let clock_offset_ns = now_unix_ns();
        let ring = Arc::new(StepTraceRing::with_capacity(cfg.ring_capacity));
        let ring_worker = Arc::clone(&ring);
        let (cmd_tx, cmd_rx) = mpsc::channel::<WriterCommand>();

        let meta = TraceFileMetadata {
            model: cfg.model.clone(),
            manifest_sha256: cfg.manifest_sha256.clone(),
            version: cfg.version.clone(),
            clock_offset_ns,
            extra: Default::default(),
        };
        let trace_dir = cfg.trace_dir.clone();
        let rank = cfg.rank;
        let record_spans = cfg.record_spans;
        let rot_secs = cfg.rotation_interval_secs.max(1);

        let join = thread::Builder::new()
            .name("kaze-edge-trace".to_string())
            .spawn(move || {
                writer_loop(&ring_worker, &cmd_rx, &trace_dir, rank, record_spans, rot_secs, &meta);
            })
            .map_err(|e| format!("spawn kaze-edge-trace thread: {e}"))?;

        Ok(Self {
            ring,
            seq_counter: AtomicI64::new(0),
            mono_origin,
            clock_offset_ns,
            cmd_tx,
            stopped: AtomicBool::new(false),
            cupti_status,
            worker: std::sync::Mutex::new(Some(join)),
        })
    }

    pub fn clock_offset_ns(&self) -> i64 {
        self.clock_offset_ns
    }

    pub fn mono_now_ns(&self) -> i64 {
        self.mono_origin.elapsed().as_nanos().min(i64::MAX as u128) as i64
    }

    pub fn dropped_rows(&self) -> u64 {
        self.ring.dropped()
    }

    pub fn cupti_status(&self) -> Option<&CuptiProbeStatus> {
        self.cupti_status.as_ref()
    }

    /// Wait-free hot-path push of one step row. Automatically assigns monotonic `seq` and shifts
    /// relative monotonic timestamps to `unix_ns` via `clock_offset_ns` if `align_timestamps` is true.
    pub fn push_step(&self, mut row: StepTraceRow, align_timestamps: bool) -> bool {
        row.seq = self.seq_counter.fetch_add(1, Ordering::Relaxed);
        if align_timestamps {
            row.start_ns = self.clock_offset_ns.saturating_add(row.start_ns);
            row.end_ns = self.clock_offset_ns.saturating_add(row.end_ns);
        }
        self.ring.try_push(&row)
    }

    /// Synchronously drains buffered rows and atomically rotates out a `.steps.parquet` file
    /// (called by `POST /kaze/trace/rotate`).
    pub fn rotate_now(&self) -> Result<String, String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx.send(WriterCommand::RotateNow(tx)).map_err(|_| "trace writer thread is not running".to_string())?;
        rx.recv().map_err(|_| "trace writer dropped rotate reply".to_string())?
    }

    /// Signals shutdown, flushes all remaining rows, and joins the background writer thread.
    pub fn shutdown(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = self.cmd_tx.send(WriterCommand::Shutdown);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for OnlineTraceSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn row_to_step_record(r: &StepTraceRow) -> StepRecord {
    StepRecord {
        seq: r.seq,
        program: r.program_str().to_string(),
        shape: r.shape_str().to_string(),
        vars: r.vars_str().to_string(),
        kv: r.kv,
        graph: r.graph,
        start_ns: r.start_ns,
        end_ns: r.end_ns,
        accept_len: r.accept_len,
        vmm_kv_mib: r.vmm_kv_mib,
        vmm_expert_mib: r.vmm_expert_mib,
        expert_cache_hit_permille: r.expert_cache_hit_permille,
        pcie_h2d_bytes: r.pcie_h2d_bytes,
        nvme_read_bytes: r.nvme_read_bytes,
    }
}

fn push_spans_from_row(r: &StepTraceRow, out: &mut Vec<SpanRecord>) {
    if r.cpu_dispatches > 0 || r.cpu_worker_ms > 0.0 {
        let dur_ns = (f64::from(r.cpu_worker_ms.max(0.0)) * 1e6) as i64;
        out.push(SpanRecord {
            seq: r.seq,
            engine: "cpu".to_string(),
            name: r.program_str().to_string(),
            start_ns: r.start_ns,
            end_ns: r.start_ns.saturating_add(dur_ns),
            bytes: 0,
            count: i64::from(r.cpu_dispatches),
        });
    }
    if r.pcie_h2d_bytes > 0 || r.dma_ms > 0.0 {
        let dur_ns = (f64::from(r.dma_ms.max(0.0)) * 1e6) as i64;
        out.push(SpanRecord {
            seq: r.seq,
            engine: "dma".to_string(),
            name: r.program_str().to_string(),
            start_ns: r.start_ns,
            end_ns: r.start_ns.saturating_add(dur_ns),
            bytes: r.pcie_h2d_bytes,
            count: 1,
        });
    }
    if r.nvme_read_bytes > 0 || r.nvme_io_ms > 0.0 {
        let dur_ns = (f64::from(r.nvme_io_ms.max(0.0)) * 1e6) as i64;
        out.push(SpanRecord {
            seq: r.seq,
            engine: "nvme".to_string(),
            name: r.program_str().to_string(),
            start_ns: r.start_ns,
            end_ns: r.start_ns.saturating_add(dur_ns),
            bytes: r.nvme_read_bytes,
            count: i64::from(r.nvme_sectors),
        });
    }
}

fn drain_ring_into(ring: &StepTraceRing, steps: &mut Vec<StepRecord>, spans: &mut Vec<SpanRecord>, record_spans: bool) {
    while let Some(row) = ring.try_pop() {
        if record_spans {
            push_spans_from_row(&row, spans);
        }
        steps.push(row_to_step_record(&row));
    }
}

fn flush_buffers(
    trace_dir: &Path,
    rank: u32,
    record_spans: bool,
    meta: &TraceFileMetadata,
    steps: &mut Vec<StepRecord>,
    spans: &mut Vec<SpanRecord>,
    force_empty: bool,
) -> Result<Option<String>, String> {
    if steps.is_empty() && !force_empty {
        return Ok(None);
    }
    let unix_secs = now_unix_ns() / 1_000_000_000;
    let (steps_path, spans_path) = unique_rotated_pair(trace_dir, rank, unix_secs);
    write_steps_parquet(&steps_path, steps, meta)?;
    if record_spans && (!spans.is_empty() || force_empty) {
        write_spans_parquet(&spans_path, spans, meta)?;
    }
    steps.clear();
    spans.clear();
    Ok(Some(steps_path.display().to_string()))
}

fn writer_loop(
    ring: &StepTraceRing,
    cmd_rx: &mpsc::Receiver<WriterCommand>,
    trace_dir: &Path,
    rank: u32,
    record_spans: bool,
    rotation_interval_secs: u64,
    meta: &TraceFileMetadata,
) {
    let mut steps_buf: Vec<StepRecord> = Vec::with_capacity(1024);
    let mut spans_buf: Vec<SpanRecord> = Vec::new();
    let rot_i64 = rotation_interval_secs as i64;
    let mut current_bucket = (now_unix_ns() / 1_000_000_000) / rot_i64;

    loop {
        drain_ring_into(ring, &mut steps_buf, &mut spans_buf, record_spans);

        let now_bucket = (now_unix_ns() / 1_000_000_000) / rot_i64;
        if now_bucket != current_bucket {
            let _ = flush_buffers(trace_dir, rank, record_spans, meta, &mut steps_buf, &mut spans_buf, false);
            current_bucket = now_bucket;
        }

        match cmd_rx.recv_timeout(Duration::from_millis(25)) {
            Ok(WriterCommand::RotateNow(reply)) => {
                drain_ring_into(ring, &mut steps_buf, &mut spans_buf, record_spans);
                let res = flush_buffers(trace_dir, rank, record_spans, meta, &mut steps_buf, &mut spans_buf, true)
                    .map(|p| p.unwrap_or_default());
                let _ = reply.send(res);
                current_bucket = (now_unix_ns() / 1_000_000_000) / rot_i64;
            }
            Ok(WriterCommand::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                drain_ring_into(ring, &mut steps_buf, &mut spans_buf, record_spans);
                let _ = flush_buffers(trace_dir, rank, record_spans, meta, &mut steps_buf, &mut spans_buf, false);
                return;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}
