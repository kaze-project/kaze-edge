//! Background quarter-hour rotating Parquet trace writer (`<dir>/date=YYYY-MM-DD/rank=0/HHMMSS.steps.parquet`).
//!
//! Drains the bounded lock-free [`StepTraceRing`] off the decode hot path, aligns monotonic step
//! timestamps to `unix_ns` using a startup-calibrated `clock_offset_ns`, writes atomically via
//! `.parquet.part` rename, supports explicit `rotate_now()` (`POST /kaze/trace/rotate`), and
//! drains + flushes cleanly on `Drop`.

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cupti::{probe_cupti, CuptiProbeStatus};
use crate::parquet::{write_spans_parquet, write_steps_parquet, SpanRecord, StepRecord, TraceFileMetadata};
use crate::ring::{StepTraceRing, StepTraceRow, TraceConsumer, TraceProducer, TraceRingStats};

/// Default lock-free SPSC ring capacity (4096 rows = 1 MiB flat allocation).
pub const DEFAULT_TRACE_RING_CAPACITY: usize = 4096;

/// Default quarter-hour rotation window (900 seconds = 15 minutes).
pub const DEFAULT_ROTATION_INTERVAL_SECS: u64 = 900;

/// Maximum buffered step records retained in writer RAM before forcing an early flush/drop.
const MAX_BUFFERED_STEPS: usize = 65_536;
/// Maximum buffered span records retained in writer RAM before forcing an early flush/drop.
const MAX_BUFFERED_SPANS: usize = 262_144;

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

struct WriterWakeState {
    pending_data: bool,
    rotate_waiters: VecDeque<mpsc::Sender<Result<String, String>>>,
    shutdown: bool,
}

struct WriterWake {
    state: Mutex<WriterWakeState>,
    cvar: Condvar,
    data_notified: AtomicBool,
}

impl WriterWake {
    fn new() -> Self {
        Self {
            state: Mutex::new(WriterWakeState {
                pending_data: false,
                rotate_waiters: VecDeque::new(),
                shutdown: false,
            }),
            cvar: Condvar::new(),
            data_notified: AtomicBool::new(false),
        }
    }

    fn notify_data(&self) {
        if !self.data_notified.swap(true, Ordering::SeqCst) {
            if let Ok(mut guard) = self.state.lock() {
                guard.pending_data = true;
                self.cvar.notify_one();
            }
        }
    }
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

fn claim_unique_rotated_pair(trace_dir: &Path, rank: u32, unix_secs: i64) -> Result<(PathBuf, PathBuf), String> {
    let try_claim = |steps_path: &Path| -> Result<bool, String> {
        if let Some(parent) = steps_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("create trace dir `{}`: {e}", parent.display()))?;
            }
        }
        match OpenOptions::new().create_new(true).write(true).open(steps_path) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(format!("reserve `{}`: {e}", steps_path.display())),
        }
    };

    let base_steps = format_rotated_parquet_path(trace_dir, rank, unix_secs, "steps.parquet");
    if try_claim(&base_steps)? {
        let base_spans = format_rotated_parquet_path(trace_dir, rank, unix_secs, "spans.parquet");
        return Ok((base_steps, base_spans));
    }
    for bump in 1..10_000i64 {
        let cand_steps = format_rotated_parquet_path(trace_dir, rank, unix_secs, &format!("{bump}.steps.parquet"));
        if try_claim(&cand_steps)? {
            let cand_spans = format_rotated_parquet_path(trace_dir, rank, unix_secs, &format!("{bump}.spans.parquet"));
            return Ok((cand_steps, cand_spans));
        }
    }
    Err(format!("exhausted unique rotated trace filenames for unix_secs={unix_secs} under `{}`", trace_dir.display()))
}

fn now_unix_ns() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos().min(i64::MAX as u128) as i64)
}

/// Handle to the running zero-privilege online trace writer.
///
/// Producer calls `push_step` (zero heap alloc on the ring hot path, synchronized single-producer
/// ownership via [`TraceProducer`]), while HTTP `/kaze/trace/rotate` calls `rotate_now()`.
/// Dropping `OnlineTraceSession` wakes the background thread immediately via `Condvar` and
/// flushes all remaining buffered rows atomically before joining.
pub struct OnlineTraceSession {
    producer: Mutex<TraceProducer>,
    ring_stats: TraceRingStats,
    flush_errors: Arc<AtomicU64>,
    dropped_on_flush_error: Arc<AtomicU64>,
    seq_counter: AtomicI64,
    mono_origin: Instant,
    clock_offset_ns: i64,
    wake: Arc<WriterWake>,
    stopped: AtomicBool,
    cupti_status: Option<CuptiProbeStatus>,
    worker: Mutex<Option<JoinHandle<()>>>,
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
        let (producer, consumer) = StepTraceRing::with_capacity(cfg.ring_capacity);
        let ring_stats = producer.stats();
        let wake = Arc::new(WriterWake::new());
        let wake_worker = Arc::clone(&wake);
        let flush_errors = Arc::new(AtomicU64::new(0));
        let flush_errors_worker = Arc::clone(&flush_errors);
        let dropped_on_flush_error = Arc::new(AtomicU64::new(0));
        let dropped_on_flush_error_worker = Arc::clone(&dropped_on_flush_error);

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
                writer_loop(
                    consumer,
                    &wake_worker,
                    &trace_dir,
                    rank,
                    record_spans,
                    rot_secs,
                    &meta,
                    &flush_errors_worker,
                    &dropped_on_flush_error_worker,
                );
            })
            .map_err(|e| format!("spawn kaze-edge-trace thread: {e}"))?;

        Ok(Self {
            producer: Mutex::new(producer),
            ring_stats,
            flush_errors,
            dropped_on_flush_error,
            seq_counter: AtomicI64::new(0),
            mono_origin,
            clock_offset_ns,
            wake,
            stopped: AtomicBool::new(false),
            cupti_status,
            worker: Mutex::new(Some(join)),
        })
    }

    pub fn clock_offset_ns(&self) -> i64 {
        self.clock_offset_ns
    }

    pub fn mono_now_ns(&self) -> i64 {
        self.mono_origin.elapsed().as_nanos().min(i64::MAX as u128) as i64
    }

    pub fn dropped_rows(&self) -> u64 {
        self.ring_stats.dropped().saturating_add(self.dropped_on_flush_error.load(Ordering::Relaxed))
    }

    pub fn flush_errors(&self) -> u64 {
        self.flush_errors.load(Ordering::Relaxed)
    }

    pub fn cupti_status(&self) -> Option<&CuptiProbeStatus> {
        self.cupti_status.as_ref()
    }

    /// Hot-path push of one step row. Automatically assigns monotonic `seq`, shifts relative
    /// monotonic timestamps to `unix_ns` via `clock_offset_ns` if `align_timestamps` is true, and
    /// wakes the background writer immediately via `Condvar` when transitioning out of idle.
    pub fn push_step(&self, mut row: StepTraceRow, align_timestamps: bool) -> bool {
        row.seq = self.seq_counter.fetch_add(1, Ordering::Relaxed);
        if align_timestamps {
            row.start_ns = self.clock_offset_ns.saturating_add(row.start_ns);
            row.end_ns = self.clock_offset_ns.saturating_add(row.end_ns);
        }
        let pushed = match self.producer.lock() {
            Ok(mut prod) => prod.try_push(&row),
            Err(_) => false,
        };
        if pushed {
            self.wake.notify_data();
        }
        pushed
    }

    /// Synchronously drains buffered rows and atomically rotates out a `.steps.parquet` file
    /// (called by `POST /kaze/trace/rotate`).
    pub fn rotate_now(&self) -> Result<String, String> {
        if self.stopped.load(Ordering::Acquire) {
            return Err("trace writer thread is not running".to_string());
        }
        let (tx, rx) = mpsc::channel();
        {
            let mut guard = self.wake.state.lock().map_err(|_| "trace writer lock poisoned".to_string())?;
            if guard.shutdown {
                return Err("trace writer thread is not running".to_string());
            }
            guard.rotate_waiters.push_back(tx);
            self.wake.cvar.notify_one();
        }
        rx.recv().map_err(|_| "trace writer dropped rotate reply".to_string())?
    }

    /// Signals shutdown, wakes the background writer immediately, flushes all remaining rows, and
    /// joins the background writer thread.
    pub fn shutdown(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Ok(mut guard) = self.wake.state.lock() {
            guard.shutdown = true;
            self.wake.cvar.notify_one();
        }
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
        accepted_total: r.accepted_total,
        accept_lengths: r
            .accept_lengths
            .iter()
            .take_while(|&&v| v != 0)
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join(","),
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

fn drain_ring_into(
    consumer: &mut TraceConsumer,
    steps: &mut Vec<StepRecord>,
    spans: &mut Vec<SpanRecord>,
    record_spans: bool,
) {
    while let Some(row) = consumer.try_pop() {
        if record_spans {
            push_spans_from_row(&row, spans);
        }
        steps.push(row_to_step_record(&row));
        if steps.len() >= MAX_BUFFERED_STEPS || spans.len() >= MAX_BUFFERED_SPANS {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_buffers(
    trace_dir: &Path,
    rank: u32,
    record_spans: bool,
    meta: &TraceFileMetadata,
    steps: &mut Vec<StepRecord>,
    spans: &mut Vec<SpanRecord>,
    force_empty: bool,
    flush_errors: &AtomicU64,
    dropped_on_flush_error: &AtomicU64,
) -> Result<Option<String>, String> {
    if steps.is_empty() && !force_empty {
        return Ok(None);
    }
    let unix_secs = now_unix_ns() / 1_000_000_000;
    let res = (|| -> Result<String, String> {
        let (steps_path, spans_path) = claim_unique_rotated_pair(trace_dir, rank, unix_secs)?;
        if let Err(e) = write_steps_parquet(&steps_path, steps, meta) {
            let _ = std::fs::remove_file(&steps_path);
            return Err(e);
        }
        if record_spans && (!spans.is_empty() || force_empty) {
            write_spans_parquet(&spans_path, spans, meta)?;
        }
        Ok(steps_path.display().to_string())
    })();
    match res {
        Ok(path_str) => {
            steps.clear();
            spans.clear();
            Ok(Some(path_str))
        }
        Err(e) => {
            flush_errors.fetch_add(1, Ordering::Relaxed);
            let lost = steps.len() as u64;
            if lost > 0 {
                dropped_on_flush_error.fetch_add(lost, Ordering::Relaxed);
                steps.clear();
            }
            spans.clear();
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn writer_loop(
    mut consumer: TraceConsumer,
    wake: &WriterWake,
    trace_dir: &Path,
    rank: u32,
    record_spans: bool,
    rotation_interval_secs: u64,
    meta: &TraceFileMetadata,
    flush_errors: &AtomicU64,
    dropped_on_flush_error: &AtomicU64,
) {
    let mut steps_buf: Vec<StepRecord> = Vec::with_capacity(1024);
    let mut spans_buf: Vec<SpanRecord> = Vec::new();
    let rot_i64 = rotation_interval_secs as i64;
    let mut current_bucket = (now_unix_ns() / 1_000_000_000) / rot_i64;

    loop {
        wake.data_notified.store(false, Ordering::SeqCst);
        drain_ring_into(&mut consumer, &mut steps_buf, &mut spans_buf, record_spans);

        let now_secs = now_unix_ns() / 1_000_000_000;
        let now_bucket = now_secs / rot_i64;
        if now_bucket != current_bucket
            || steps_buf.len() >= MAX_BUFFERED_STEPS
            || spans_buf.len() >= MAX_BUFFERED_SPANS
        {
            let _ = flush_buffers(
                trace_dir,
                rank,
                record_spans,
                meta,
                &mut steps_buf,
                &mut spans_buf,
                false,
                flush_errors,
                dropped_on_flush_error,
            );
            current_bucket = now_bucket;
        }

        if !consumer.is_empty() {
            continue;
        }

        let (rotate_waiters, should_shutdown) = {
            let Ok(mut guard) = wake.state.lock() else {
                break;
            };
            if !guard.rotate_waiters.is_empty() || guard.shutdown {
                let waiters = std::mem::take(&mut guard.rotate_waiters);
                let shut = guard.shutdown;
                (waiters, shut)
            } else if guard.pending_data || wake.data_notified.load(Ordering::SeqCst) || !consumer.is_empty() {
                guard.pending_data = false;
                continue;
            } else if steps_buf.is_empty() && spans_buf.is_empty() {
                // Completely idle with zero buffered rows: park cleanly on Condvar (~0% CPU)
                // until data arrives, rotate_now() is requested, or shutdown() runs.
                match wake.cvar.wait(guard) {
                    Ok(mut g) => {
                        g.pending_data = false;
                    }
                    Err(_) => break,
                }
                continue;
            } else {
                let next_bucket_secs = (current_bucket.saturating_add(1)).saturating_mul(rot_i64);
                let secs_left = next_bucket_secs.saturating_sub(now_secs).max(1) as u64;
                match wake.cvar.wait_timeout(guard, Duration::from_secs(secs_left)) {
                    Ok((mut g, _)) => {
                        g.pending_data = false;
                    }
                    Err(_) => break,
                }
                continue;
            }
        };

        for reply in rotate_waiters {
            loop {
                drain_ring_into(&mut consumer, &mut steps_buf, &mut spans_buf, record_spans);
                if consumer.is_empty() {
                    break;
                }
                let _ = flush_buffers(
                    trace_dir,
                    rank,
                    record_spans,
                    meta,
                    &mut steps_buf,
                    &mut spans_buf,
                    false,
                    flush_errors,
                    dropped_on_flush_error,
                );
            }
            let res = flush_buffers(
                trace_dir,
                rank,
                record_spans,
                meta,
                &mut steps_buf,
                &mut spans_buf,
                true,
                flush_errors,
                dropped_on_flush_error,
            )
            .map(|p| p.unwrap_or_default());
            let _ = reply.send(res);
            current_bucket = (now_unix_ns() / 1_000_000_000) / rot_i64;
        }

        if should_shutdown {
            loop {
                drain_ring_into(&mut consumer, &mut steps_buf, &mut spans_buf, record_spans);
                let _ = flush_buffers(
                    trace_dir,
                    rank,
                    record_spans,
                    meta,
                    &mut steps_buf,
                    &mut spans_buf,
                    false,
                    flush_errors,
                    dropped_on_flush_error,
                );
                if consumer.is_empty() {
                    break;
                }
            }
            return;
        }
    }
}
