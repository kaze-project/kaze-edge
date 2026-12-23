//! Bounded lock-free SPSC ring buffer of fixed-size `Copy` [`StepTraceRow`]s.
//!
//! Zero heap allocation on producer hot path, zero mutexes, cache-line isolated `head`/`tail`
//! cursors, and drop-on-full semantics so tracing NEVER stalls decode. Implemented in 100% safe
//! Rust (`#![forbid(unsafe_code)]`) by packing each fixed-size 256-byte row into `[AtomicU64; 32]`
//! synchronized via Acquire/Release cursor transitions.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Fixed byte size of one serialized [`StepTraceRow`] inside the lock-free ring (`32 * 8 = 256 B`).
pub const STEP_ROW_WORDS: usize = 32;
pub const STEP_ROW_BYTES: usize = STEP_ROW_WORDS * 8;

/// Maximum UTF-8 byte length for inline `program` label (`[u8; 32]`).
pub const MAX_PROGRAM_LEN: usize = 32;
/// `rows=<u32>,seqs=<u32>` fits in 31 bytes.
pub const MAX_SHAPE_LEN: usize = 32;
/// Maximum UTF-8 byte length for inline `vars` label (`[u8; 88]`).
pub const MAX_VARS_LEN: usize = 88;

/// Fixed-size `Copy` step trace row passed over the lock-free SPSC ring (zero heap allocations).
///
/// Exact layout fits in 256 bytes:
/// - `program` (32 B) + `shape` (32 B) + acceptance (16 B) + `vars` (88 B) + lengths/flags (4 B) + `accept_len` (4 B) = 176 B
/// - `seq` (8 B) + `kv` (8 B) + `start_ns` (8 B) + `end_ns` (8 B) = 32 B
/// - `pcie_h2d_bytes` (8 B) + `nvme_read_bytes` (8 B) = 16 B
/// - `vmm_kv_mib` (4 B) + `vmm_expert_mib` (4 B) + `expert_cache_hit_permille` (4 B) = 12 B
/// - Span summary: `cpu_worker_ms` (4 B) + `cpu_dispatches` (4 B) + `dma_ms` (4 B) + `nvme_io_ms` (4 B) + `nvme_sectors` (4 B) = 20 B
///
/// Total = 176 + 32 + 16 + 12 + 20 = 256 bytes exact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTraceRow {
    pub seq: i64,
    pub program: [u8; MAX_PROGRAM_LEN],
    pub program_len: u8,
    pub shape: [u8; MAX_SHAPE_LEN],
    pub shape_len: u8,
    pub vars: [u8; MAX_VARS_LEN],
    pub vars_len: u8,
    pub graph: bool,
    pub kv: i64,
    pub start_ns: i64,
    pub end_ns: i64,
    pub accept_len: i32,
    pub accepted_total: i64,
    pub accept_lengths: [u8; 8],
    pub vmm_kv_mib: f32,
    pub vmm_expert_mib: f32,
    pub expert_cache_hit_permille: i32,
    pub pcie_h2d_bytes: i64,
    pub nvme_read_bytes: i64,
    /// Optional 4-engine span summaries for `--trace-spans`.
    pub cpu_worker_ms: f32,
    pub cpu_dispatches: u32,
    pub dma_ms: f32,
    pub nvme_io_ms: f32,
    pub nvme_sectors: u32,
}

impl Default for StepTraceRow {
    fn default() -> Self {
        Self {
            seq: 0,
            program: [0u8; MAX_PROGRAM_LEN],
            program_len: 0,
            shape: [0u8; MAX_SHAPE_LEN],
            shape_len: 0,
            vars: [0u8; MAX_VARS_LEN],
            vars_len: 0,
            graph: false,
            kv: 0,
            start_ns: 0,
            end_ns: 0,
            accept_len: 0,
            accepted_total: 0,
            accept_lengths: [0; 8],
            vmm_kv_mib: 0.0,
            vmm_expert_mib: 0.0,
            expert_cache_hit_permille: 0,
            pcie_h2d_bytes: 0,
            nvme_read_bytes: 0,
            cpu_worker_ms: 0.0,
            cpu_dispatches: 0,
            dma_ms: 0.0,
            nvme_io_ms: 0.0,
            nvme_sectors: 0,
        }
    }
}

/// Copies UTF-8 bytes from `src` into fixed buffer `dst`, truncating cleanly on a UTF-8 char boundary.
pub fn copy_str_truncated<const N: usize>(src: &str) -> ([u8; N], u8) {
    let mut buf = [0u8; N];
    let mut len = src.len().min(N);
    while len > 0 && !src.is_char_boundary(len) {
        len -= 1;
    }
    buf[..len].copy_from_slice(&src.as_bytes()[..len]);
    (buf, len as u8)
}

impl StepTraceRow {
    pub fn program_str(&self) -> &str {
        let n = usize::from(self.program_len).min(MAX_PROGRAM_LEN);
        std::str::from_utf8(&self.program[..n]).unwrap_or("")
    }

    pub fn shape_str(&self) -> &str {
        let n = usize::from(self.shape_len).min(MAX_SHAPE_LEN);
        std::str::from_utf8(&self.shape[..n]).unwrap_or("")
    }

    pub fn vars_str(&self) -> &str {
        let n = usize::from(self.vars_len).min(MAX_VARS_LEN);
        std::str::from_utf8(&self.vars[..n]).unwrap_or("")
    }

    fn encode_words(&self) -> [u64; STEP_ROW_WORDS] {
        let mut bytes = [0u8; STEP_ROW_BYTES];
        bytes[0..32].copy_from_slice(&self.program);
        bytes[32..64].copy_from_slice(&self.shape);
        bytes[64..72].copy_from_slice(&self.accepted_total.to_le_bytes());
        bytes[72..80].copy_from_slice(&self.accept_lengths);
        bytes[80..168].copy_from_slice(&self.vars);
        bytes[168] = self.program_len;
        bytes[169] = self.shape_len;
        bytes[170] = self.vars_len;
        bytes[171] = u8::from(self.graph);
        bytes[172..176].copy_from_slice(&self.accept_len.to_le_bytes());
        bytes[176..184].copy_from_slice(&self.seq.to_le_bytes());
        bytes[184..192].copy_from_slice(&self.kv.to_le_bytes());
        bytes[192..200].copy_from_slice(&self.start_ns.to_le_bytes());
        bytes[200..208].copy_from_slice(&self.end_ns.to_le_bytes());
        bytes[208..216].copy_from_slice(&self.pcie_h2d_bytes.to_le_bytes());
        bytes[216..224].copy_from_slice(&self.nvme_read_bytes.to_le_bytes());
        bytes[224..228].copy_from_slice(&self.vmm_kv_mib.to_le_bytes());
        bytes[228..232].copy_from_slice(&self.vmm_expert_mib.to_le_bytes());
        bytes[232..236].copy_from_slice(&self.expert_cache_hit_permille.to_le_bytes());
        bytes[236..240].copy_from_slice(&self.cpu_worker_ms.to_le_bytes());
        bytes[240..244].copy_from_slice(&self.cpu_dispatches.to_le_bytes());
        bytes[244..248].copy_from_slice(&self.dma_ms.to_le_bytes());
        bytes[248..252].copy_from_slice(&self.nvme_io_ms.to_le_bytes());
        bytes[252..256].copy_from_slice(&self.nvme_sectors.to_le_bytes());

        let mut words = [0u64; STEP_ROW_WORDS];
        for (w, chunk) in words.iter_mut().zip(bytes.chunks_exact(8)) {
            *w = u64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]);
        }
        words
    }

    fn decode_words(words: &[u64; STEP_ROW_WORDS]) -> Self {
        let mut bytes = [0u8; STEP_ROW_BYTES];
        for (i, &w) in words.iter().enumerate() {
            bytes[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        let mut program = [0u8; MAX_PROGRAM_LEN];
        program.copy_from_slice(&bytes[0..32]);
        let mut shape = [0u8; MAX_SHAPE_LEN];
        shape.copy_from_slice(&bytes[32..64]);
        let mut accept_lengths = [0u8; 8];
        accept_lengths.copy_from_slice(&bytes[72..80]);
        let mut vars = [0u8; MAX_VARS_LEN];
        vars.copy_from_slice(&bytes[80..168]);
        let i32_at = |o: usize| i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let f32_at = |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let i64_at = |o: usize| {
            i64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        };
        Self {
            program,
            shape,
            vars,
            program_len: bytes[168],
            shape_len: bytes[169],
            vars_len: bytes[170],
            graph: bytes[171] != 0,
            accept_len: i32_at(172),
            accepted_total: i64_at(64),
            accept_lengths,
            seq: i64_at(176),
            kv: i64_at(184),
            start_ns: i64_at(192),
            end_ns: i64_at(200),
            pcie_h2d_bytes: i64_at(208),
            nvme_read_bytes: i64_at(216),
            vmm_kv_mib: f32_at(224),
            vmm_expert_mib: f32_at(228),
            expert_cache_hit_permille: i32_at(232),
            cpu_worker_ms: f32_at(236),
            cpu_dispatches: u32_at(240),
            dma_ms: f32_at(244),
            nvme_io_ms: f32_at(248),
            nvme_sectors: u32_at(252),
        }
    }
}

#[repr(align(64))]
struct CachePaddedUsize(AtomicUsize);

#[repr(align(64))]
struct CachePaddedU64(AtomicU64);

struct RingSlot {
    words: [AtomicU64; STEP_ROW_WORDS],
}

impl RingSlot {
    fn new() -> Self {
        Self { words: std::array::from_fn(|_| AtomicU64::new(0)) }
    }
}

struct RingInner {
    head: CachePaddedUsize,
    tail: CachePaddedUsize,
    dropped: CachePaddedU64,
    mask: usize,
    cap: usize,
    slots: Box<[RingSlot]>,
}

impl RingInner {
    fn new(requested: usize) -> Self {
        let cap = requested.max(16).next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(RingSlot::new());
        }
        Self {
            head: CachePaddedUsize(AtomicUsize::new(0)),
            tail: CachePaddedUsize(AtomicUsize::new(0)),
            dropped: CachePaddedU64(AtomicU64::new(0)),
            mask: cap - 1,
            cap,
            slots: slots.into_boxed_slice(),
        }
    }

    fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    fn dropped(&self) -> u64 {
        self.dropped.0.load(Ordering::Relaxed)
    }
}

/// Read-only handle for lock-free observation of ring capacity and dropped-row count.
#[derive(Clone)]
pub struct TraceRingStats {
    inner: Arc<RingInner>,
}

impl TraceRingStats {
    pub fn capacity(&self) -> usize {
        self.inner.cap
    }

    pub fn dropped(&self) -> u64 {
        self.inner.dropped()
    }
}

/// Exclusive single-producer endpoint of a bounded lock-free SPSC [`StepTraceRing`].
///
/// Intentionally non-`Clone` and takes `&mut self` on [`Self::try_push`] so Rust's borrow checker
/// statically prevents concurrent multi-producer access from racing on the SPSC ring head.
pub struct TraceProducer {
    inner: Arc<RingInner>,
}

impl TraceProducer {
    pub fn capacity(&self) -> usize {
        self.inner.cap
    }

    pub fn dropped(&self) -> u64 {
        self.inner.dropped()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> TraceRingStats {
        TraceRingStats { inner: Arc::clone(&self.inner) }
    }

    /// Wait-free single-producer push. Returns `false` (and increments `dropped()`) if full.
    pub fn try_push(&mut self, row: &StepTraceRow) -> bool {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.inner.cap {
            self.inner.dropped.0.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let slot = &self.inner.slots[head & self.inner.mask];
        let words = row.encode_words();
        for (dst, &w) in slot.words.iter().zip(words.iter()) {
            dst.store(w, Ordering::Relaxed);
        }
        self.inner.head.0.store(head.wrapping_add(1), Ordering::Release);
        true
    }
}

/// Exclusive single-consumer endpoint of a bounded lock-free SPSC [`StepTraceRing`].
///
/// Intentionally non-`Clone` and takes `&mut self` on [`Self::try_pop`] so only one consumer
/// thread can pop from the ring at a time.
pub struct TraceConsumer {
    inner: Arc<RingInner>,
}

impl TraceConsumer {
    pub fn capacity(&self) -> usize {
        self.inner.cap
    }

    pub fn dropped(&self) -> u64 {
        self.inner.dropped()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> TraceRingStats {
        TraceRingStats { inner: Arc::clone(&self.inner) }
    }

    /// Wait-free single-consumer pop. Returns `None` if empty.
    pub fn try_pop(&mut self) -> Option<StepTraceRow> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let slot = &self.inner.slots[tail & self.inner.mask];
        let mut words = [0u64; STEP_ROW_WORDS];
        for (dst, src) in words.iter_mut().zip(slot.words.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        self.inner.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(StepTraceRow::decode_words(&words))
    }
}

/// Bounded lock-free SPSC ring factory returning owned `(TraceProducer, TraceConsumer)` halves.
pub struct StepTraceRing;

impl StepTraceRing {
    /// Creates a new SPSC ring with capacity rounded up to a power of two (minimum `16`) and
    /// splits it into exclusive owned `(TraceProducer, TraceConsumer)` endpoints.
    pub fn with_capacity(requested: usize) -> (TraceProducer, TraceConsumer) {
        let inner = Arc::new(RingInner::new(requested));
        (TraceProducer { inner: Arc::clone(&inner) }, TraceConsumer { inner })
    }
}
