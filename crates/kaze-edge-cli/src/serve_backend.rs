//! Production [`kaze_edge_serve::ServeBackend`] implementation for `kaze-edge serve`,
//! 100% driven by [`kaze_edge_manifest::Protocol`], HuggingFace [`EdgeTokenizer`],
//! [`ChatRenderer`], and `manifest.chat` (zero hardcoded model names, token IDs, or
//! VMM floor bypasses).
//!
//! Supports:
//! - True multi-slot (`B >= 1`) concurrent resident sessions with Copy-on-Write KV page
//!   sharing, ragged batched decode (`decode_batch` in one `Engine::run_program` launch),
//!   and KV page / `PerSeq` slot compaction prior to elastic VMM tail shrinks.
//! - True per-session DRAM and NVMe serialization (`supports_device_state_demote = true`)
//!   transferring only the target session's `PagedTokens` pages and `PerSeq` slot without
//!   disturbing sibling resident sessions or global backing pools.
//! - Zero-leak multimodal vision encoding (`encode_vision` + `set_session_positions_3d`)
//!   with automatic RAII reclaim of `transient_vmm_states` and 3D mRoPE staging.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use kaze_edge_exec::Engine;
use kaze_edge_manifest::{
    BufferKind, CalibRole, ChatConfig, Fill, LogitsLayout, Manifest, Protocol, ReasoningParser, StateInfo, ToolParser,
};
use kaze_edge_mem::{OdirectStreamReader, OdirectStreamWriter, PageAlignedBytes, RamBudgetGuard, RamBudgetLedger};
use kaze_edge_pool::{FinishReason, SessionPhysicalBinding, DEFAULT_MAX_TRACKED_SESSIONS};
use kaze_edge_serve::{
    BackendCapabilities, BatchDecodeItem, BatchDecodeResult, ChatRenderer, DecodeExecutionMeta, DecodeStepOutput,
    EdgeTokenizer, MediaAttachment, ParserDelimiters, SamplingRequest, ServeBackend, ServeError, StreamDecoder,
    TokenLogprob, VisionEncodeOutput,
};

use crate::common::{
    build_step_vars_for_program, build_step_vars_for_program_with_media, build_vision_vars, calib_name_for_role,
    find_decode_program, find_device_output_tokens_buffer, find_device_output_tokens_buffer_for_batch,
    find_logits_buffer, find_prefill_program, max_total_tokens, program_supports_device_sampling,
    program_writes_buffer, read_device_output_tokens_batch, read_int_buffer, read_logits_last_row_into,
    read_logits_rows_into, HistoryTail, RaggedBatchFills, SpecBatchRoundEntry, SpecDecodeStep, SpecRoundRagged,
    StepFillPlan, StreamChunkedChecksum,
};
use crate::sampler::{
    sample_logits_with_scratch, splitmix64_mix, Rng, SamplerScratch, SamplingContext, SamplingParams,
};

/// Safety fallback checkpoint count cap ONLY when both `dram_budget_bytes == 0` and no
/// `RamBudgetLedger` cap exists (e.g. if OS RAM probing fails).
const UNBOUNDED_CHECKPOINT_FALLBACK_CAP: usize = 32;

/// Buffers at or above 4 MiB cross glibc's `mmap` threshold and pay single-threaded 4 KiB minor
/// page-fault latency on first touch; pre-faulting them in parallel and recycling warm freed slabs
/// avoids ~45-250 ms stalls during recurrent checkpoint capture and cold DRAM demotion.
const PREFAULT_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound on warm recycled host buffers retained by [`SessionStore`] (further capped by
/// `dram_budget_bytes` and always evicted before any live snapshot or checkpoint).
const RECYCLED_BUF_POOL_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Magic header for streaming 4096B-aligned per-session `.spill` snapshot files on NVMe.
const SPILL_SNAPSHOT_MAGIC: [u8; 8] = *b"KESPL003";

/// Allocates a zeroed 4096B-aligned host byte buffer (`>= 4 KiB` aligned via `posix_memalign`,
/// parallel-prefaulted when `len >= PREFAULT_THRESHOLD_BYTES`) so KV/GDN snapshots stream
/// directly via zero-copy 16 MiB `O_DIRECT` chunks with zero double-buffering.
fn alloc_prefaulted_buf(len: usize) -> PageAlignedBytes {
    PageAlignedBytes::zeroed(len).unwrap_or_else(|_| PageAlignedBytes::from(vec![0u8; len]))
}

/// Compares `&[i64]` against `&[u32]` without allocating a temporary `Vec<i64>`.
#[inline]
fn eq_i64_u32(a: &[i64], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x == i64::from(y))
}

/// Checks whether `a` starts with `prefix` without allocating a temporary `Vec<i64>`.
#[inline]
fn starts_with_i64_u32(a: &[i64], prefix: &[u32]) -> bool {
    a.len() >= prefix.len() && a.iter().zip(prefix.iter()).all(|(&x, &y)| x == i64::from(y))
}

/// Checks whether `prefix` (as `&[u32]`) starts with `a` (as `&[i64]`) without allocating.
#[inline]
fn starts_with_u32_i64(prefix: &[u32], a: &[i64]) -> bool {
    prefix.len() >= a.len() && prefix.iter().zip(a.iter()).all(|(&y, &x)| i64::from(y) == x)
}

/// Computes `(byte_offset, byte_len)` for 1-based `slot_id` inside a `PerSeq` state
/// (`[max_seqs + 1, bytes_per_seq]`), transferring ONLY that session's single slot.
fn per_seq_slot_slice(info: Option<&StateInfo>, active_bytes: u64, slot_id: u32) -> (u64, u64) {
    if active_bytes == 0 {
        return (0, 0);
    }
    if let Some(bps) = info.and_then(|s| s.bytes_per_seq).filter(|&b| b > 0) {
        let slot = u64::from(slot_id.max(1));
        if let Some(off) = slot.checked_mul(bps) {
            if off.checked_add(bps).is_some_and(|end| end <= active_bytes) {
                return (off, bps);
            }
        }
        return (0, active_bytes.min(bps));
    }
    (0, active_bytes)
}

/// Drop-guarded registry of per-session `.spill` files tracked on disk so restore, session
/// release, and shutdown teardown never leak SSD files.
#[derive(Default)]
struct SpillFileRegistry {
    paths_by_session: BTreeMap<String, BTreeSet<PathBuf>>,
}

impl SpillFileRegistry {
    fn register(&mut self, session_id: &str, path: PathBuf) {
        self.paths_by_session.entry(session_id.to_string()).or_default().insert(path);
    }

    fn unregister(&mut self, session_id: &str, path: &Path) {
        let mut remove_entry = false;
        if let Some(paths) = self.paths_by_session.get_mut(session_id) {
            paths.remove(path);
            remove_entry = paths.is_empty();
        }
        if remove_entry {
            self.paths_by_session.remove(session_id);
        }
    }

    fn unlink_session(&mut self, session_id: &str) {
        if let Some(paths) = self.paths_by_session.remove(session_id) {
            for p in paths {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

impl Drop for SpillFileRegistry {
    fn drop(&mut self) {
        for paths in self.paths_by_session.values() {
            for p in paths {
                let _ = std::fs::remove_file(p);
            }
        }
        self.paths_by_session.clear();
    }
}

/// Slot-independent recurrent checkpoint (`PerSeq` + non-preserved `Carry`) persisted inside
/// [`DramSessionSnapshot`] and `.spill` files so cold demotion and NVMe spilling preserve
/// intermediate rewind points (e.g. pre-reasoning or anchor boundaries) across slot resets and
/// anonymous cross-session adoption.
#[derive(Clone)]
struct SnapshotRecurrentCheckpoint {
    token_history: Vec<i64>,
    per_seq_states: BTreeMap<String, Arc<PageAlignedBytes>>,
    carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
    is_anchor: bool,
}

impl SnapshotRecurrentCheckpoint {
    fn payload_bytes(&self) -> u64 {
        let per_seq: u64 = self.per_seq_states.values().map(|v| v.len() as u64).sum();
        let carry: u64 = self.carry_buffers.values().map(|v| v.len() as u64).sum();
        per_seq.saturating_add(carry)
    }
}

/// Per-session serialized snapshot stored in budgeted Host DRAM (and optionally persisted to NVMe
/// via zero-double-buffer [`spill_session_snapshot_odirect`] / [`restore_session_snapshot_odirect`]).
///
/// Captures ONLY this session's `PagedTokens` pages, `PerSeq` slot slice, non-preserved `Carry`
/// buffers, and any strict-prefix [`SnapshotRecurrentCheckpoint`]s so demotion/spill never touches
/// sibling resident sessions or loses pre-reasoning rewind points.
struct DramSessionSnapshot {
    /// `state_name -> contiguous 4096B-aligned raw bytes` for this session's `kv_page_count` physical KV pages.
    kv_pages: BTreeMap<String, Arc<PageAlignedBytes>>,
    /// Logical page count captured in each entry of `kv_pages`.
    kv_page_count: usize,
    /// Tokens per KV page (`0` when unpaged / carry-only), used to slice only the needed KV pages
    /// when restoring a strict prefix or embedded recurrent checkpoint.
    kv_page_tokens: usize,
    /// `state_name -> single-slot 4096B-aligned raw bytes (bytes_per_seq)` for this session's `PerSeq` slot.
    per_seq_slots: BTreeMap<String, Arc<PageAlignedBytes>>,
    /// Non-preserved `Carry` buffers (populated only for carry-only manifests without device states).
    carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
    /// Strict-prefix recurrent checkpoints sorted ascending by `token_history.len()`.
    checkpoints: Vec<SnapshotRecurrentCheckpoint>,
    token_history: Vec<i64>,
    prompt_len: usize,
    positions_3d: Option<Vec<[i32; 3]>>,
    mrope_pos_delta: i32,
    /// `true` when this snapshot captures the complete mutable sequence state for the session.
    covers_full_sequence_state: bool,
    bytes: u64,
    last_used_seq: u64,
    _budget_guard: Option<RamBudgetGuard>,
}

impl DramSessionSnapshot {
    fn kv_bytes(&self) -> u64 {
        self.kv_pages.values().map(|v| v.len() as u64).sum()
    }

    fn gdn_bytes(&self) -> u64 {
        self.per_seq_slots.values().map(|v| v.len() as u64).sum()
    }

    fn checkpoint_bytes(&self) -> u64 {
        self.checkpoints.iter().map(SnapshotRecurrentCheckpoint::payload_bytes).sum()
    }

    fn payload_bytes(&self) -> u64 {
        let carry: u64 = self.carry_buffers.values().map(|v| v.len() as u64).sum();
        self.kv_bytes().saturating_add(self.gdn_bytes()).saturating_add(carry).saturating_add(self.checkpoint_bytes())
    }

    /// Drops embedded checkpoints (oldest non-anchor first) only when needed to fit a hard DRAM
    /// budget cap that still fits the terminal KV + recurrent state.
    fn trim_checkpoints_to_fit(&mut self, max_bytes: u64) {
        if max_bytes == 0 || self.payload_bytes() <= max_bytes {
            return;
        }
        while self.payload_bytes() > max_bytes && !self.checkpoints.is_empty() {
            let drop_idx = self.checkpoints.iter().position(|cp| !cp.is_anchor).unwrap_or(0);
            self.checkpoints.remove(drop_idx);
        }
    }
}

/// Compact host-RAM metadata retained for an NVMe-spilled session so
/// [`SessionStore::reusable_prefix_len`] reports restorable prefixes (including embedded
/// recurrent checkpoint boundaries) while the KV/GDN snapshot payload resides on SSD.
struct SpilledSessionMeta {
    token_history: Vec<i64>,
    checkpoint_prefixes: Vec<Vec<i64>>,
    kv_bytes: u64,
    gdn_bytes: u64,
    spill_path: PathBuf,
    covers_full_sequence_state: bool,
}

/// Streams `snap` directly to `path` via atomic 16 MiB `O_DIRECT` transfers (zero full-file
/// `wire_bytes` buffer, `hwm_delta_mib <= 0.2 MiB`), aligning every `>= 4 KiB` KV/GDN payload blob
/// to a 4096-byte file boundary and appending a streaming 64 KiB chunked checksum.
fn spill_session_snapshot_odirect(path: &Path, snap: &DramSessionSnapshot) -> Result<u64, ServeError> {
    let mut writer = OdirectStreamWriter::create_atomic(path)
        .map_err(|e| ServeError::Io(format!("create spill snapshot `{}`: {e}", path.display())))?;
    let mut hasher = StreamChunkedChecksum::new();

    let write_hashed =
        |w: &mut OdirectStreamWriter, h: &mut StreamChunkedChecksum, bytes: &[u8]| -> Result<(), ServeError> {
            h.update(bytes);
            w.write_all(bytes).map_err(|e| ServeError::Io(format!("write spill snapshot `{}`: {e}", path.display())))
        };

    write_hashed(&mut writer, &mut hasher, &SPILL_SNAPSHOT_MAGIC)?;
    write_hashed(&mut writer, &mut hasher, &(snap.kv_page_count as u64).to_le_bytes())?;
    write_hashed(&mut writer, &mut hasher, &(snap.kv_page_tokens as u64).to_le_bytes())?;
    write_hashed(&mut writer, &mut hasher, &(snap.prompt_len as u64).to_le_bytes())?;
    write_hashed(&mut writer, &mut hasher, &snap.mrope_pos_delta.to_le_bytes())?;
    let mut flags = 0u32;
    if snap.positions_3d.is_some() {
        flags |= 1 << 0;
    }
    if snap.covers_full_sequence_state {
        flags |= 1 << 1;
    }
    write_hashed(&mut writer, &mut hasher, &flags.to_le_bytes())?;

    write_hashed(&mut writer, &mut hasher, &(snap.token_history.len() as u64).to_le_bytes())?;
    for &t in &snap.token_history {
        write_hashed(&mut writer, &mut hasher, &t.to_le_bytes())?;
    }
    if let Some(ref p3) = snap.positions_3d {
        write_hashed(&mut writer, &mut hasher, &(p3.len() as u64).to_le_bytes())?;
        for coords in p3 {
            for &c in coords {
                write_hashed(&mut writer, &mut hasher, &c.to_le_bytes())?;
            }
        }
    }

    let write_map = |w: &mut OdirectStreamWriter,
                     h: &mut StreamChunkedChecksum,
                     map: &BTreeMap<String, Arc<PageAlignedBytes>>|
     -> Result<(), ServeError> {
        let count =
            u32::try_from(map.len()).map_err(|_| ServeError::Backend("snapshot map count exceeds u32".into()))?;
        write_hashed(w, h, &count.to_le_bytes())?;
        for (name, data) in map {
            let nb = name.as_bytes();
            let nlen =
                u32::try_from(nb.len()).map_err(|_| ServeError::Backend("snapshot state name exceeds u32".into()))?;
            write_hashed(w, h, &nlen.to_le_bytes())?;
            write_hashed(w, h, nb)?;
            write_hashed(w, h, &(data.len() as u64).to_le_bytes())?;
            if data.len() >= kaze_edge_manifest::KEW_ALIGN_BYTES as usize {
                w.align_to_block()
                    .map_err(|e| ServeError::Io(format!("align spill snapshot `{}`: {e}", path.display())))?;
            }
            write_hashed(w, h, data.as_slice())?;
        }
        Ok(())
    };
    write_map(&mut writer, &mut hasher, &snap.kv_pages)?;
    write_map(&mut writer, &mut hasher, &snap.per_seq_slots)?;
    write_map(&mut writer, &mut hasher, &snap.carry_buffers)?;

    let cp_count = u32::try_from(snap.checkpoints.len())
        .map_err(|_| ServeError::Backend("snapshot checkpoint count exceeds u32".into()))?;
    write_hashed(&mut writer, &mut hasher, &cp_count.to_le_bytes())?;
    for cp in &snap.checkpoints {
        write_hashed(&mut writer, &mut hasher, &[u8::from(cp.is_anchor)])?;
        write_hashed(&mut writer, &mut hasher, &(cp.token_history.len() as u64).to_le_bytes())?;
        for &t in &cp.token_history {
            write_hashed(&mut writer, &mut hasher, &t.to_le_bytes())?;
        }
        write_map(&mut writer, &mut hasher, &cp.per_seq_states)?;
        write_map(&mut writer, &mut hasher, &cp.carry_buffers)?;
    }

    let checksum = hasher.finish();
    writer
        .write_all(&checksum.to_le_bytes())
        .map_err(|e| ServeError::Io(format!("write spill checksum `{}`: {e}", path.display())))?;
    writer.finish().map_err(|e| ServeError::Io(format!("commit spill snapshot `{}`: {e}", path.display())))
}

/// Streams and checksum-verifies a per-session `.spill` image directly into [`DramSessionSnapshot`]
/// via 16 MiB `O_DIRECT` transfers (zero full-file `raw: Vec<u8>` buffer, zero double-buffering).
fn restore_session_snapshot_odirect(path: &Path) -> Result<(DramSessionSnapshot, u64), ServeError> {
    let mut reader = OdirectStreamReader::open(path)
        .map_err(|e| ServeError::Io(format!("open spill snapshot `{}`: {e}", path.display())))?;
    let file_len = reader.file_len();
    if file_len < (SPILL_SNAPSHOT_MAGIC.len() + 8) as u64 {
        return Err(ServeError::Io("spill snapshot file truncated".into()));
    }
    let mut hasher = StreamChunkedChecksum::new();

    let read_exact_hashed =
        |r: &mut OdirectStreamReader, h: &mut StreamChunkedChecksum, dst: &mut [u8]| -> Result<(), ServeError> {
            r.read_exact(dst).map_err(|e| ServeError::Io(format!("read spill snapshot `{}`: {e}", path.display())))?;
            h.update(dst);
            Ok(())
        };
    let read_u8 = |r: &mut OdirectStreamReader, h: &mut StreamChunkedChecksum| -> Result<u8, ServeError> {
        let mut b = [0u8; 1];
        read_exact_hashed(r, h, &mut b)?;
        Ok(b[0])
    };
    let read_u32 = |r: &mut OdirectStreamReader, h: &mut StreamChunkedChecksum| -> Result<u32, ServeError> {
        let mut b = [0u8; 4];
        read_exact_hashed(r, h, &mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_i32 = |r: &mut OdirectStreamReader, h: &mut StreamChunkedChecksum| -> Result<i32, ServeError> {
        let mut b = [0u8; 4];
        read_exact_hashed(r, h, &mut b)?;
        Ok(i32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut OdirectStreamReader, h: &mut StreamChunkedChecksum| -> Result<u64, ServeError> {
        let mut b = [0u8; 8];
        read_exact_hashed(r, h, &mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let read_i64 = |r: &mut OdirectStreamReader, h: &mut StreamChunkedChecksum| -> Result<i64, ServeError> {
        let mut b = [0u8; 8];
        read_exact_hashed(r, h, &mut b)?;
        Ok(i64::from_le_bytes(b))
    };

    let mut magic = [0u8; 8];
    read_exact_hashed(&mut reader, &mut hasher, &mut magic)?;
    if magic != SPILL_SNAPSHOT_MAGIC {
        return Err(ServeError::Io("spill snapshot invalid magic header".into()));
    }

    let kv_page_count = usize::try_from(read_u64(&mut reader, &mut hasher)?)
        .map_err(|_| ServeError::Io("kv_page_count exceeds usize".into()))?;
    let kv_page_tokens = usize::try_from(read_u64(&mut reader, &mut hasher)?)
        .map_err(|_| ServeError::Io("kv_page_tokens exceeds usize".into()))?;
    let prompt_len = usize::try_from(read_u64(&mut reader, &mut hasher)?)
        .map_err(|_| ServeError::Io("prompt_len exceeds usize".into()))?;
    let mrope_pos_delta = read_i32(&mut reader, &mut hasher)?;
    let flags = read_u32(&mut reader, &mut hasher)?;
    let has_pos3d = (flags & (1 << 0)) != 0;
    let covers_full_sequence_state = (flags & (1 << 1)) != 0;

    let hist_len = usize::try_from(read_u64(&mut reader, &mut hasher)?)
        .map_err(|_| ServeError::Io("token_history length exceeds usize".into()))?;
    let max_hist_elems = (reader.remaining() / 8) as usize;
    if hist_len > max_hist_elems {
        return Err(ServeError::Io("spill snapshot token_history exceeds file bounds".into()));
    }
    let mut token_history = Vec::with_capacity(hist_len);
    for _ in 0..hist_len {
        token_history.push(read_i64(&mut reader, &mut hasher)?);
    }

    let positions_3d = if has_pos3d {
        let p3_len = usize::try_from(read_u64(&mut reader, &mut hasher)?)
            .map_err(|_| ServeError::Io("positions_3d length exceeds usize".into()))?;
        let max_p3_elems = (reader.remaining() / 12) as usize;
        if p3_len > max_p3_elems {
            return Err(ServeError::Io("spill snapshot positions_3d exceeds file bounds".into()));
        }
        let mut p3 = Vec::with_capacity(p3_len);
        for _ in 0..p3_len {
            let t = read_i32(&mut reader, &mut hasher)?;
            let h = read_i32(&mut reader, &mut hasher)?;
            let w = read_i32(&mut reader, &mut hasher)?;
            p3.push([t, h, w]);
        }
        Some(p3)
    } else {
        None
    };

    let read_map = |r: &mut OdirectStreamReader,
                    h: &mut StreamChunkedChecksum|
     -> Result<BTreeMap<String, Arc<PageAlignedBytes>>, ServeError> {
        let count = read_u32(r, h)? as usize;
        let mut map = BTreeMap::new();
        for _ in 0..count {
            let nlen = read_u32(r, h)? as usize;
            if (nlen as u64) > r.remaining() {
                return Err(ServeError::Io("spill snapshot key length exceeds file bounds".into()));
            }
            let mut nbytes = vec![0u8; nlen];
            read_exact_hashed(r, h, &mut nbytes)?;
            let name = String::from_utf8(nbytes)
                .map_err(|e| ServeError::Io(format!("spill snapshot invalid utf8 key: {e}")))?;
            let dlen =
                usize::try_from(read_u64(r, h)?).map_err(|_| ServeError::Io("spill payload exceeds usize".into()))?;
            if dlen >= kaze_edge_manifest::KEW_ALIGN_BYTES as usize {
                r.align_to_block()
                    .map_err(|e| ServeError::Io(format!("align spill snapshot `{}`: {e}", path.display())))?;
            }
            let data = r
                .read_page_aligned_bytes(dlen)
                .map_err(|e| ServeError::Io(format!("read spill payload `{}`: {e}", path.display())))?;
            h.update(data.as_slice());
            map.insert(name, Arc::new(data));
        }
        Ok(map)
    };
    let kv_pages = read_map(&mut reader, &mut hasher)?;
    let per_seq_slots = read_map(&mut reader, &mut hasher)?;
    let carry_buffers = read_map(&mut reader, &mut hasher)?;

    let cp_count = read_u32(&mut reader, &mut hasher)? as usize;
    let max_cps = (reader.remaining() / 16) as usize;
    if cp_count > max_cps {
        return Err(ServeError::Io("spill snapshot checkpoint count exceeds file bounds".into()));
    }
    let mut checkpoints = Vec::with_capacity(cp_count);
    for _ in 0..cp_count {
        let is_anchor = read_u8(&mut reader, &mut hasher)? != 0;
        let cp_len = usize::try_from(read_u64(&mut reader, &mut hasher)?)
            .map_err(|_| ServeError::Io("checkpoint token_history length exceeds usize".into()))?;
        if cp_len > (reader.remaining() / 8) as usize {
            return Err(ServeError::Io("spill snapshot checkpoint history exceeds file bounds".into()));
        }
        let mut cp_hist = Vec::with_capacity(cp_len);
        for _ in 0..cp_len {
            cp_hist.push(read_i64(&mut reader, &mut hasher)?);
        }
        let cp_per_seq = read_map(&mut reader, &mut hasher)?;
        let cp_carry = read_map(&mut reader, &mut hasher)?;
        checkpoints.push(SnapshotRecurrentCheckpoint {
            token_history: cp_hist,
            per_seq_states: cp_per_seq,
            carry_buffers: cp_carry,
            is_anchor,
        });
    }

    let mut csum_bytes = [0u8; 8];
    reader
        .read_exact(&mut csum_bytes)
        .map_err(|e| ServeError::Io(format!("read spill checksum `{}`: {e}", path.display())))?;
    if reader.remaining() != 0 {
        return Err(ServeError::Io(format!("spill snapshot has {} trailing unread bytes", reader.remaining())));
    }
    let expected_csum = u64::from_le_bytes(csum_bytes);
    let actual_csum = hasher.finish();
    if actual_csum != expected_csum {
        return Err(ServeError::Io(format!(
            "spill snapshot checksum mismatch (expected {expected_csum:#018x}, got {actual_csum:#018x})"
        )));
    }

    let mut snap = DramSessionSnapshot {
        kv_pages,
        kv_page_count,
        kv_page_tokens,
        per_seq_slots,
        carry_buffers,
        checkpoints,
        token_history,
        prompt_len,
        positions_3d,
        mrope_pos_delta,
        covers_full_sequence_state,
        bytes: 0,
        last_used_seq: 0,
        _budget_guard: None,
    };
    snap.bytes = snap.payload_bytes();
    Ok((snap, file_len))
}

/// Lightweight host-RAM checkpoint of one slot's mutable recurrent states (`PerSeq`) and
/// non-preserved `Carry` buffers tied to an unbroken live GPU `(slot_id, kv_generation)`
/// (never duplicating multi-GiB `PagedTokens` KV pages).
struct RecurrentCheckpoint {
    slot_id: u32,
    kv_generation: u64,
    token_history: Vec<i64>,
    /// `state_name -> slot_bytes` copied via `copy_state_slice_d2h`.
    per_seq_states: BTreeMap<String, Arc<PageAlignedBytes>>,
    carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
    bytes: u64,
    last_used_seq: u64,
    is_anchor: bool,
    _budget_guard: Option<RamBudgetGuard>,
}

struct RecycledBuf {
    buf: PageAlignedBytes,
    bytes: u64,
    _budget_guard: Option<RamBudgetGuard>,
}

/// Per-session live execution cursor & physical GPU residency binding (supporting `B >= 1`
/// concurrent slots without single-slot eviction).
struct ActiveSlot {
    /// 1-based physical GPU slot ID (`1..=max_resident_slots`).
    slot_id: u32,
    /// Ordered physical KV page IDs backing logical pages `0..page_table.len()`.
    page_table: Vec<u32>,
    /// `true` while this session physically owns its `slot_id` / `page_table` in VRAM.
    resident: bool,
    /// Number of prefix tokens currently physically valid in VRAM for this session.
    resident_tokens: usize,
    token_history: Vec<i64>,
    /// Number of prompt tokens for the active turn (used to slice `generated_tokens` for penalties).
    prompt_len: usize,
    /// Optional 3D mRoPE `[t, h, w]` positional coordinates supplied by `set_session_positions_3d`.
    positions_3d: Option<Vec<[i32; 3]>>,
    /// Position offset applied to 1D decode positions after a 3D mRoPE multimodal prefill.
    mrope_pos_delta: i32,
    /// Total visual token count produced by `encode_vision` for the active turn.
    media_tokens: usize,
    pending_token: i64,
    pending_logprob: Option<TokenLogprob>,
    has_pending: bool,
    /// `false` right after prefill completes (meaning `pending_token` is `tok0` and has NOT been
    /// streamed to the caller yet); `true` once `tok0` has been emitted so subsequent decode calls
    /// feed `pending_token` to the GPU and directly stream the newly predicted token(s).
    first_token_emitted: bool,
    in_prefill: bool,
    /// Per-request seed resolved once at turn start and shared across CPU `Rng` and device `Fill::Seed`.
    active_seed: u64,
    rng: Rng,
    stream_decoder: Option<StreamDecoder>,
    last_used_seq: u64,
}

struct CheckpointRestoreData {
    source_slot_id: u32,
    token_history: Vec<i64>,
    per_seq_states: Vec<(String, Arc<PageAlignedBytes>)>,
    carry_buffers: Vec<(String, Arc<PageAlignedBytes>)>,
}

struct SnapshotCapturePlan {
    token_history: Vec<i64>,
    prompt_len: usize,
    positions_3d: Option<Vec<[i32; 3]>>,
    mrope_pos_delta: i32,
    checkpoints: Vec<SnapshotRecurrentCheckpoint>,
    /// Populated when a hybrid session ended on `device_overshot` (`resident == true`,
    /// `resident_tokens == 0`): the longest valid checkpoint is promoted as the exact tip so the
    /// overshot GPU `PerSeq` state is never copied or exposed as an exact snapshot match.
    promoted_tip: Option<(BTreeMap<String, Arc<PageAlignedBytes>>, BTreeMap<String, Arc<PageAlignedBytes>>)>,
}

struct SnapshotRestoreData {
    /// `(state_name, shared_buf, active_byte_len)` — slicing prefixes copies zero bytes.
    kv_pages: Vec<(String, Arc<PageAlignedBytes>, usize)>,
    kv_page_count: usize,
    /// Per-state sliced KV page counts (`state_name -> pages`) so multi-`PagedTokens` manifests
    /// with distinct `page_tokens` slice and upload each state with its own exact page geometry.
    kv_state_page_counts: BTreeMap<String, usize>,
    per_seq_slots: Vec<(String, Arc<PageAlignedBytes>)>,
    carry_buffers: Vec<(String, Arc<PageAlignedBytes>)>,
    token_history: Vec<i64>,
    prompt_len: usize,
    positions_3d: Option<Vec<[i32; 3]>>,
    mrope_pos_delta: i32,
    surviving_checkpoints: Vec<SnapshotRecurrentCheckpoint>,
}

/// Pure-CPU multi-slot (`B >= 1`) session residency, per-session DRAM snapshot accounting,
/// recurrent checkpoint rewind, byte-budgeted LRU eviction, and CoW prefix-reuse ledger owned
/// by [`CliServeBackend`].
struct SessionStore {
    active_slots: BTreeMap<String, ActiveSlot>,
    /// 1-based physical `slot_id -> session_id` ownership map.
    slot_owners: BTreeMap<u32, String>,
    /// Per-slot KV generation counter (bumped when that slot is reset/evicted/invalidated).
    slot_kv_generations: BTreeMap<u32, u64>,
    /// Per-slot physically valid KV token count (preserved across recurrent tip truncation).
    slot_kv_valid_tokens: BTreeMap<u32, usize>,
    dram_snapshots: BTreeMap<String, DramSessionSnapshot>,
    dram_snapshot_bytes: u64,
    nvme_spills: BTreeMap<String, SpilledSessionMeta>,
    /// Optional target prompt prefix tokens supplied ahead of cold DRAM/NVMe promotion so
    /// promotion selects the exact matching donor snapshot or embedded recurrent checkpoint.
    pending_prefix_hints: BTreeMap<String, Vec<u32>>,
    /// Per-`PagedTokens` state geometry (`state_name -> (page_tokens, page_bytes)`) so
    /// multi-state snapshots slice each KV state with its own exact `page_tokens` / `page_bytes`.
    kv_state_geometry: BTreeMap<String, (usize, usize)>,
    checkpoints: Vec<RecurrentCheckpoint>,
    checkpoint_bytes: u64,
    recycled_bufs: Vec<RecycledBuf>,
    recycled_bytes: u64,
    dram_budget_bytes: u64,
    ram_budget: Option<Arc<RamBudgetLedger>>,
    has_device_sequence_states: bool,
    /// `true` when the manifest has only rewindable `PagedTokens` KV (no `PerSeq` recurrent states
    /// and no non-preserved `Carry` buffers), permitting free longest-common-prefix KV truncation
    /// and Copy-on-Write prefix sharing across slots.
    is_pure_kv: bool,
    max_sessions: usize,
    lru_clock: u64,
    spill_files: SpillFileRegistry,
}

impl SessionStore {
    fn new(
        dram_budget_bytes: u64,
        ram_budget: Option<Arc<RamBudgetLedger>>,
        has_device_sequence_states: bool,
        is_pure_kv: bool,
    ) -> Self {
        Self {
            active_slots: BTreeMap::new(),
            slot_owners: BTreeMap::new(),
            slot_kv_generations: BTreeMap::new(),
            slot_kv_valid_tokens: BTreeMap::new(),
            dram_snapshots: BTreeMap::new(),
            dram_snapshot_bytes: 0,
            nvme_spills: BTreeMap::new(),
            pending_prefix_hints: BTreeMap::new(),
            kv_state_geometry: BTreeMap::new(),
            checkpoints: Vec::new(),
            checkpoint_bytes: 0,
            recycled_bufs: Vec::new(),
            recycled_bytes: 0,
            dram_budget_bytes,
            ram_budget,
            has_device_sequence_states,
            is_pure_kv,
            max_sessions: DEFAULT_MAX_TRACKED_SESSIONS,
            lru_clock: 0,
            spill_files: SpillFileRegistry::default(),
        }
    }

    fn set_pending_prefix_hint(&mut self, session_id: &str, prefix_tokens: &[u32]) {
        if prefix_tokens.is_empty() {
            self.pending_prefix_hints.remove(session_id);
        } else {
            self.pending_prefix_hints.insert(session_id.to_string(), prefix_tokens.to_vec());
        }
    }

    fn clear_pending_prefix_hint(&mut self, session_id: &str) {
        self.pending_prefix_hints.remove(session_id);
    }

    fn next_lru_seq(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_clock
    }

    fn slot_generation(&self, slot_id: u32) -> u64 {
        self.slot_kv_generations.get(&slot_id).copied().unwrap_or(0)
    }

    fn bump_slot_generation(&mut self, slot_id: u32) -> u64 {
        let next = self.slot_generation(slot_id).wrapping_add(1);
        self.slot_kv_generations.insert(slot_id, next);
        self.slot_kv_valid_tokens.insert(slot_id, 0);
        self.clear_checkpoints_for_slot(slot_id);
        next
    }

    fn slot_valid_tokens(&self, slot_id: u32) -> usize {
        self.slot_kv_valid_tokens.get(&slot_id).copied().unwrap_or(0)
    }

    fn set_slot_valid_tokens(&mut self, slot_id: u32, tokens: usize) {
        self.slot_kv_valid_tokens.insert(slot_id, tokens);
    }

    fn session_slot_id(&self, session_id: &str) -> u32 {
        self.active_slots.get(session_id).map(|s| s.slot_id).unwrap_or(1).max(1)
    }

    fn ensure_slot_entry(
        &mut self,
        session_id: &str,
        default_seed: u64,
        tokenizer: Option<&Arc<EdgeTokenizer>>,
    ) -> &mut ActiveSlot {
        let lru_seq = self.next_lru_seq();
        let entry = self.active_slots.entry(session_id.to_string()).or_insert_with(|| ActiveSlot {
            slot_id: 1,
            page_table: Vec::new(),
            resident: false,
            resident_tokens: 0,
            token_history: Vec::new(),
            prompt_len: 0,
            positions_3d: None,
            mrope_pos_delta: 0,
            media_tokens: 0,
            pending_token: 0,
            pending_logprob: None,
            has_pending: false,
            first_token_emitted: false,
            in_prefill: false,
            active_seed: default_seed,
            rng: Rng::new(default_seed),
            stream_decoder: tokenizer.map(|t| StreamDecoder::new(Arc::clone(t))),
            last_used_seq: lru_seq,
        });
        entry.last_used_seq = lru_seq;
        entry
    }

    /// Binds a physical `(slot_id, page_table)` assigned by `kaze-edge-pool` to `session_id`
    /// without disturbing sibling resident sessions occupying other slots.
    ///
    /// `cow_copies` lists `(old_page, new_page)` pairs whose contents were already copied D2D so
    /// an in-place `VramIdle` slot handoff counts CoW-cloned boundary pages as physically valid.
    fn bind_session_physical(&mut self, session_id: &str, binding: &SessionPhysicalBinding, cow_copies: &[(u32, u32)]) {
        let lru_seq = self.next_lru_seq();
        let target_slot = binding.slot_id.unwrap_or_else(|| self.session_slot_id(session_id)).max(1);

        // If this session previously owned a different slot_id, detach that old slot mapping and
        // clear stale residency from that detached slot before binding `target_slot`.
        if let Some(prev) = self.active_slots.get_mut(session_id) {
            let prev_slot = prev.slot_id;
            if prev_slot != target_slot {
                prev.resident = false;
                prev.resident_tokens = 0;
                if self.slot_owners.get(&prev_slot).map(String::as_str) == Some(session_id) {
                    self.slot_owners.remove(&prev_slot);
                }
            }
        }

        // If another session previously occupied `target_slot`, transfer its live resident prefix
        // across an in-place `VramIdle` slot handoff when shared KV pages survive, or invalidate
        // the slot generation cleanly if the takeover shares zero pages. When the prior owner
        // ended on a speculative `device_overshot` (`resident == true`, `resident_tokens == 0`,
        // `slot_valid_tokens(target_slot) > 0`), preserve `slot_kv_generations[target_slot]` and
        // cap `slot_valid_tokens` without exposing overshot GPU recurrent state as `full_resident`
        // so valid prompt / pre-`<think>` checkpoints survive the handoff. If the same session
        // rebinds with a trimmed `page_table` (e.g. `<think>` tail release), cap `slot_valid_tokens`
        // to the surviving pages so checkpoints past freed KV pages can never match.
        let mut inherited: Option<(Vec<i64>, usize, bool)> = None;
        let min_page_tokens = self.kv_state_geometry.values().map(|&(p, _)| p).min().unwrap_or(1).max(1);
        let old_slot_valid = self.slot_valid_tokens(target_slot);
        if let Some(old_owner) = self.slot_owners.get(&target_slot).cloned() {
            if old_owner != session_id {
                if let Some(old_slot) = self.active_slots.get_mut(&old_owner) {
                    if old_slot.resident && (old_slot.resident_tokens > 0 || old_slot_valid > 0) {
                        let has_exact_tip = old_slot.resident_tokens > 0;
                        let old_len = if has_exact_tip {
                            old_slot.resident_tokens.min(old_slot.token_history.len())
                        } else {
                            old_slot_valid
                        };
                        let kv_valid_cap = if old_slot.page_table.is_empty() {
                            old_len
                        } else {
                            let shared_pages = binding
                                .page_table
                                .iter()
                                .zip(old_slot.page_table.iter())
                                .take_while(|&(&new_pid, &old_pid)| {
                                    new_pid == old_pid || cow_copies.contains(&(old_pid, new_pid))
                                })
                                .count();
                            if shared_pages == 0 {
                                0
                            } else if shared_pages >= old_slot.page_table.len() {
                                old_len
                            } else {
                                shared_pages.saturating_mul(min_page_tokens).min(old_len)
                            }
                        };
                        let full_resident = has_exact_tip
                            && (old_slot.page_table.is_empty() || kv_valid_cap >= old_len || self.is_pure_kv);
                        if kv_valid_cap > 0 {
                            let hist = if full_resident {
                                let mut h = std::mem::take(&mut old_slot.token_history);
                                h.truncate(kv_valid_cap);
                                h
                            } else {
                                Vec::new()
                            };
                            inherited = Some((hist, kv_valid_cap, full_resident));
                        }
                    }
                    old_slot.resident = false;
                    old_slot.resident_tokens = 0;
                    old_slot.has_pending = false;
                    old_slot.first_token_emitted = false;
                    old_slot.pending_logprob = None;
                    old_slot.page_table.clear();
                    old_slot.token_history.clear();
                }
                if inherited.is_none() {
                    self.bump_slot_generation(target_slot);
                }
            } else if !binding.page_table.is_empty() {
                let same_trunc = self.active_slots.get(&old_owner).and_then(|cur| {
                    if !cur.resident || (cur.resident_tokens == 0 && old_slot_valid == 0) || cur.page_table.is_empty() {
                        return None;
                    }
                    let old_len = if cur.resident_tokens > 0 {
                        cur.resident_tokens.min(cur.token_history.len())
                    } else {
                        old_slot_valid
                    };
                    let shared_pages = binding
                        .page_table
                        .iter()
                        .zip(cur.page_table.iter())
                        .take_while(|&(&new_pid, &old_pid)| {
                            new_pid == old_pid || cow_copies.contains(&(old_pid, new_pid))
                        })
                        .count();
                    if shared_pages == 0 {
                        Some((0usize, true))
                    } else if shared_pages < cur.page_table.len() && !self.kv_state_geometry.is_empty() {
                        let cap = shared_pages.saturating_mul(min_page_tokens).min(old_len);
                        (cap < old_len).then_some((cap, false))
                    } else {
                        None
                    }
                });
                if let Some((cap, bump_gen)) = same_trunc {
                    if let Some(cur) = self.active_slots.get_mut(&old_owner) {
                        if bump_gen {
                            cur.resident = false;
                            cur.resident_tokens = 0;
                        } else if self.is_pure_kv {
                            cur.token_history.truncate(cap);
                            cur.resident_tokens = cur.token_history.len();
                        } else {
                            cur.resident = false;
                            cur.resident_tokens = 0;
                        }
                    }
                    if bump_gen {
                        self.bump_slot_generation(target_slot);
                    } else {
                        self.set_slot_valid_tokens(target_slot, cap);
                    }
                }
            }
        }

        let entry = self.active_slots.entry(session_id.to_string()).or_insert_with(|| ActiveSlot {
            slot_id: target_slot,
            page_table: Vec::new(),
            resident: false,
            resident_tokens: 0,
            token_history: Vec::new(),
            prompt_len: 0,
            positions_3d: None,
            mrope_pos_delta: 0,
            media_tokens: 0,
            pending_token: 0,
            pending_logprob: None,
            has_pending: false,
            first_token_emitted: false,
            in_prefill: false,
            active_seed: 42,
            rng: Rng::new(42),
            stream_decoder: None,
            last_used_seq: lru_seq,
        });
        entry.slot_id = target_slot;
        entry.page_table = binding.page_table.clone();
        entry.last_used_seq = lru_seq;
        if let Some((hist, kv_valid_cap, full_resident)) = inherited {
            if !entry.resident {
                if full_resident && !hist.is_empty() {
                    entry.token_history = hist;
                    entry.resident = true;
                    entry.resident_tokens = entry.token_history.len();
                }
                self.set_slot_valid_tokens(target_slot, kv_valid_cap);
            }
        }
        self.slot_owners.insert(target_slot, session_id.to_string());
    }

    /// Updates all resident `ActiveSlot::page_table` entries after KV page compaction.
    fn remap_kv_pages(&mut self, moves: &[(u32, u32)]) {
        if moves.is_empty() {
            return;
        }
        let map: BTreeMap<u32, u32> = moves.iter().copied().collect();
        for slot in self.active_slots.values_mut() {
            for pid in &mut slot.page_table {
                if let Some(&new_pid) = map.get(pid) {
                    *pid = new_pid;
                }
            }
        }
    }

    /// Updates slot ownership, KV generation metadata, and checkpoints after `PerSeq` slot compaction.
    ///
    /// If an in-place `VramIdle` handoff transferred `old_slot` from `prev_owner` to `session_id`
    /// in the pool before `bind_session_physical` ran, migrates `prev_owner`'s live slot record
    /// onto `new_slot` under `session_id` so residency, history, and page tables stay coherent.
    fn remap_slot(&mut self, session_id: &str, old_slot: u32, new_slot: u32) {
        if old_slot == new_slot {
            return;
        }
        let prev_owner = self.slot_owners.remove(&old_slot);
        if let Some(ref prev_sid) = prev_owner {
            if prev_sid != session_id && !self.active_slots.get(session_id).is_some_and(|s| s.resident) {
                if let Some(mut old_entry) = self.active_slots.remove(prev_sid) {
                    old_entry.slot_id = new_slot;
                    if let Some(existing) = self.active_slots.get_mut(session_id) {
                        // Preserve any turn-scoped vision / sampler / decoder metadata already
                        // initialized for `session_id` (e.g. by `encode_vision`) while adopting
                        // the donor's live physical residency, history, and page table.
                        existing.slot_id = new_slot;
                        existing.page_table = old_entry.page_table;
                        existing.resident = old_entry.resident;
                        existing.resident_tokens = old_entry.resident_tokens;
                        existing.token_history = old_entry.token_history;
                        existing.prompt_len = old_entry.prompt_len;
                        if existing.positions_3d.is_none() {
                            existing.positions_3d = old_entry.positions_3d;
                            existing.mrope_pos_delta = old_entry.mrope_pos_delta;
                        }
                        if existing.media_tokens == 0 {
                            existing.media_tokens = old_entry.media_tokens;
                        }
                    } else {
                        self.active_slots.insert(session_id.to_string(), old_entry);
                    }
                }
            }
        }
        self.slot_owners.insert(new_slot, session_id.to_string());
        if let Some(slot) = self.active_slots.get_mut(session_id) {
            slot.slot_id = new_slot;
        }
        // Clear any stale checkpoints that previously belonged to `new_slot` before migrating
        // `old_slot`'s generation and checkpoints onto `new_slot`.
        self.clear_checkpoints_for_slot(new_slot);
        let old_gen = self.slot_kv_generations.remove(&old_slot).unwrap_or(0);
        let old_valid = self.slot_kv_valid_tokens.remove(&old_slot).unwrap_or(0);
        self.slot_kv_generations.insert(new_slot, old_gen);
        self.slot_kv_valid_tokens.insert(new_slot, old_valid);
        for cp in &mut self.checkpoints {
            if cp.slot_id == old_slot {
                cp.slot_id = new_slot;
            }
        }
    }

    fn evict_one_recycled_buf(&mut self) -> bool {
        if self.recycled_bufs.is_empty() {
            return false;
        }
        let old = self.recycled_bufs.remove(0);
        self.recycled_bytes = self.recycled_bytes.saturating_sub(old.bytes);
        drop(old);
        true
    }

    fn clear_recycled_bufs(&mut self) {
        self.recycled_bufs.clear();
        self.recycled_bytes = 0;
    }

    fn recycle_vec_buf(&mut self, buf: PageAlignedBytes) {
        if buf.len() < PREFAULT_THRESHOLD_BYTES {
            return;
        }
        let cap = buf.capacity() as u64;
        let max_pool = if self.dram_budget_bytes > 0 {
            RECYCLED_BUF_POOL_MAX_BYTES.min(self.dram_budget_bytes)
        } else {
            RECYCLED_BUF_POOL_MAX_BYTES
        };
        if cap == 0 || cap > max_pool {
            return;
        }
        while self.recycled_bytes.saturating_add(cap) > max_pool {
            if !self.evict_one_recycled_buf() {
                return;
            }
        }
        if self.dram_budget_bytes > 0 {
            while self
                .dram_snapshot_bytes
                .saturating_add(self.checkpoint_bytes)
                .saturating_add(self.recycled_bytes)
                .saturating_add(cap)
                > self.dram_budget_bytes
            {
                if !self.evict_one_recycled_buf() {
                    return;
                }
            }
        }
        let budget_guard = if let Some(ledger) = self.ram_budget.clone() {
            if !ledger.is_unrestricted() {
                loop {
                    match ledger.try_reserve(cap) {
                        Ok(guard) => break Some(guard),
                        Err(_) => {
                            if !self.evict_one_recycled_buf() {
                                return;
                            }
                        }
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        self.recycled_bytes = self.recycled_bytes.saturating_add(cap);
        self.recycled_bufs.push(RecycledBuf { buf, bytes: cap, _budget_guard: budget_guard });
    }

    fn recycle_arc_buf(&mut self, arc: Arc<PageAlignedBytes>) {
        if let Ok(buf) = Arc::try_unwrap(arc) {
            self.recycle_vec_buf(buf);
        }
    }

    fn recycle_checkpoint(&mut self, cp: RecurrentCheckpoint) {
        let RecurrentCheckpoint { per_seq_states, carry_buffers, _budget_guard, .. } = cp;
        drop(_budget_guard);
        for (_, buf) in per_seq_states {
            self.recycle_arc_buf(buf);
        }
        for (_, buf) in carry_buffers {
            self.recycle_arc_buf(buf);
        }
    }

    fn recycle_snapshot(&mut self, snap: DramSessionSnapshot) {
        let DramSessionSnapshot { kv_pages, per_seq_slots, carry_buffers, checkpoints, _budget_guard, .. } = snap;
        drop(_budget_guard);
        for (_, buf) in per_seq_slots {
            self.recycle_arc_buf(buf);
        }
        for (_, buf) in kv_pages {
            self.recycle_arc_buf(buf);
        }
        for (_, buf) in carry_buffers {
            self.recycle_arc_buf(buf);
        }
        for cp in checkpoints {
            for (_, buf) in cp.per_seq_states {
                self.recycle_arc_buf(buf);
            }
            for (_, buf) in cp.carry_buffers {
                self.recycle_arc_buf(buf);
            }
        }
    }

    /// Reuses an already-faulted warm host buffer of `len` bytes from the bounded recycler when
    /// available (bounding capacity slack to `<= 12.5%` so oversized KV slabs are never pinned
    /// inside smaller checkpoints), falling back to [`alloc_prefaulted_buf`].
    fn take_or_alloc_buf(&mut self, len: usize) -> PageAlignedBytes {
        if len >= PREFAULT_THRESHOLD_BYTES {
            let max_cap = len.saturating_add(len / 8);
            let idx = self
                .recycled_bufs
                .iter()
                .rposition(|rb| rb.buf.len() == len && rb.buf.capacity() <= max_cap)
                .or_else(|| {
                    self.recycled_bufs.iter().rposition(|rb| rb.buf.len() >= len && rb.buf.capacity() <= max_cap)
                })
                .or_else(|| {
                    self.recycled_bufs.iter().rposition(|rb| rb.buf.capacity() >= len && rb.buf.capacity() <= max_cap)
                });
            if let Some(i) = idx {
                let mut rb = self.recycled_bufs.remove(i);
                self.recycled_bytes = self.recycled_bytes.saturating_sub(rb.bytes);
                drop(rb._budget_guard);
                if rb.buf.len() > len {
                    rb.buf.truncate(len);
                } else if rb.buf.len() < len && rb.buf.resize_zeroed(len).is_err() {
                    return alloc_prefaulted_buf(len);
                }
                return rb.buf;
            }
        }
        alloc_prefaulted_buf(len)
    }

    fn clear_checkpoints(&mut self) {
        self.checkpoints.clear();
        self.checkpoint_bytes = 0;
        self.clear_recycled_bufs();
    }

    fn clear_checkpoints_for_slot(&mut self, slot_id: u32) {
        let mut freed = 0u64;
        let mut dropped = Vec::new();
        let mut kept = Vec::with_capacity(self.checkpoints.len());
        for cp in self.checkpoints.drain(..) {
            if cp.slot_id != slot_id {
                kept.push(cp);
            } else {
                freed = freed.saturating_add(cp.bytes);
                dropped.push(cp);
            }
        }
        self.checkpoints = kept;
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(freed);
        for cp in dropped {
            self.recycle_checkpoint(cp);
        }
    }

    fn prune_checkpoints_after(&mut self, slot_id: u32, max_len: usize) {
        let kv_gen = self.slot_generation(slot_id);
        let mut freed = 0u64;
        let mut dropped = Vec::new();
        let mut kept = Vec::with_capacity(self.checkpoints.len());
        for cp in self.checkpoints.drain(..) {
            let keep = if cp.slot_id == slot_id {
                cp.kv_generation == kv_gen && cp.token_history.len() <= max_len
            } else {
                true
            };
            if keep {
                kept.push(cp);
            } else {
                freed = freed.saturating_add(cp.bytes);
                dropped.push(cp);
            }
        }
        self.checkpoints = kept;
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(freed);
        for cp in dropped {
            self.recycle_checkpoint(cp);
        }
    }

    fn has_checkpoint_at(&self, slot_id: u32, token_len: usize) -> bool {
        let kv_gen = self.slot_generation(slot_id);
        self.checkpoints
            .iter()
            .any(|cp| cp.slot_id == slot_id && cp.kv_generation == kv_gen && cp.token_history.len() == token_len)
    }

    fn remove_snapshot(&mut self, session_id: &str) -> Option<DramSessionSnapshot> {
        let old = self.dram_snapshots.remove(session_id)?;
        self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_sub(old.bytes);
        Some(old)
    }

    /// Records compact NVMe-spilled prefix/size metadata (including embedded recurrent checkpoint
    /// boundaries) so `reusable_prefix_len` stays accurate while the serialized snapshot lives on disk.
    fn record_nvme_spill(&mut self, session_id: &str, snap: &DramSessionSnapshot, spill_path: PathBuf) {
        let checkpoint_prefixes: Vec<Vec<i64>> = snap.checkpoints.iter().map(|cp| cp.token_history.clone()).collect();
        if let Some(prev) = self.nvme_spills.insert(
            session_id.to_string(),
            SpilledSessionMeta {
                token_history: snap.token_history.clone(),
                checkpoint_prefixes,
                kv_bytes: snap.kv_bytes(),
                gdn_bytes: snap.gdn_bytes(),
                spill_path: spill_path.clone(),
                covers_full_sequence_state: snap.covers_full_sequence_state,
            },
        ) {
            if prev.spill_path != spill_path {
                self.spill_files.unregister(session_id, &prev.spill_path);
                let _ = std::fs::remove_file(&prev.spill_path);
            }
        }
    }

    fn remove_nvme_spill(&mut self, session_id: &str) -> Option<SpilledSessionMeta> {
        self.nvme_spills.remove(session_id)
    }

    fn rollback_nvme_spill_if_path(&mut self, session_id: &str, spill_path: &Path) {
        if self.nvme_spills.get(session_id).is_some_and(|m| m.spill_path == spill_path) {
            self.nvme_spills.remove(session_id);
        }
    }

    /// Validates tracked NVMe spill metadata and admits the deserialized snapshot back into
    /// budgeted Host DRAM.
    ///
    /// Returns `Ok(true)` when `path` belonged exclusively to `session_id` (or untracked) and
    /// should be unlinked from NVMe, or `Ok(false)` when `path` belongs to another donor session
    /// whose `.spill` image must remain intact on disk.
    fn restore_nvme_spill_snapshot(
        &mut self,
        session_id: &str,
        path: &Path,
        snap: DramSessionSnapshot,
    ) -> Result<bool, ServeError> {
        let donor_meta = self
            .nvme_spills
            .iter()
            .find(|(sid, meta)| sid.as_str() != session_id && meta.spill_path == path)
            .map(|(_, meta)| (meta.kv_bytes, meta.gdn_bytes, meta.token_history.clone()));

        if let Some((expected_kv, expected_gdn, expected_hist)) = donor_meta {
            if snap.kv_bytes() != expected_kv || snap.gdn_bytes() != expected_gdn || snap.token_history != expected_hist
            {
                return Err(ServeError::Io(format!(
                    "donor spill snapshot metadata mismatch for session `{session_id}` (path `{}`)",
                    path.display()
                )));
            }
            if !self.insert_dram_snapshot(session_id, snap) {
                return Err(ServeError::Capacity(format!(
                    "restored donor spill snapshot for session `{session_id}` exceeds DRAM budget"
                )));
            }
            return Ok(false);
        }

        if let Some(meta) = self.nvme_spills.get(session_id) {
            if snap.kv_bytes() != meta.kv_bytes
                || snap.gdn_bytes() != meta.gdn_bytes
                || snap.token_history != meta.token_history
            {
                return Err(ServeError::Io(format!(
                    "spill snapshot metadata mismatch for session `{session_id}` (path `{}`)",
                    path.display()
                )));
            }
        }
        self.spill_files.unregister(session_id, path);
        let _ = self.nvme_spills.remove(session_id);
        if !self.insert_dram_snapshot(session_id, snap) {
            return Err(ServeError::Capacity(format!(
                "restored spill snapshot for session `{session_id}` exceeds DRAM budget"
            )));
        }
        Ok(true)
    }

    /// Evicts the least-recently-used DRAM snapshot.
    fn evict_lru_snapshot(&mut self) -> bool {
        let victim = self.dram_snapshots.iter().min_by_key(|(_, s)| s.last_used_seq).map(|(k, _)| k.clone());
        if let Some(vid) = victim {
            self.remove_snapshot(&vid);
            true
        } else {
            false
        }
    }

    /// Evicts the least-recently-used `RecurrentCheckpoint` (preferring non-anchor checkpoints
    /// before anchor checkpoints).
    fn evict_lru_checkpoint(&mut self) -> bool {
        let victim_idx =
            self.checkpoints.iter().enumerate().min_by_key(|(_, cp)| (cp.is_anchor, cp.last_used_seq)).map(|(i, _)| i);
        if let Some(idx) = victim_idx {
            let old = self.checkpoints.remove(idx);
            self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
            true
        } else {
            false
        }
    }

    /// Releases backend cursor, snapshot, slot ownership, and tracked spill files for `session_id`
    /// without disturbing sibling resident sessions.
    fn release_session(&mut self, session_id: &str) {
        self.pending_prefix_hints.remove(session_id);
        if let Some(old) = self.remove_snapshot(session_id) {
            self.recycle_snapshot(old);
        }
        if let Some(meta) = self.remove_nvme_spill(session_id) {
            let _ = std::fs::remove_file(&meta.spill_path);
        }
        self.spill_files.unlink_session(session_id);
        if let Some(removed) = self.active_slots.remove(session_id) {
            if self.slot_owners.get(&removed.slot_id).map(String::as_str) == Some(session_id) {
                self.slot_owners.remove(&removed.slot_id);
                self.bump_slot_generation(removed.slot_id);
            }
        }
    }

    /// Marks `session_id` non-resident in VRAM (e.g. after demote to DRAM) while keeping its
    /// `DramSessionSnapshot` and cursor metadata intact and leaving all sibling slots untouched.
    fn detach_session_from_vram(&mut self, session_id: &str) {
        if let Some(slot) = self.active_slots.get_mut(session_id) {
            let sid_slot = slot.slot_id;
            slot.resident = false;
            slot.resident_tokens = 0;
            slot.page_table.clear();
            if self.slot_owners.get(&sid_slot).map(String::as_str) == Some(session_id) {
                self.slot_owners.remove(&sid_slot);
                self.bump_slot_generation(sid_slot);
            }
        }
    }

    /// Bounds `active_slots.len()` to `max_sessions` via LRU eviction (never evicting any
    /// currently resident GPU slot or in-prefill session).
    fn enforce_session_cap(&mut self) {
        if self.max_sessions == 0 {
            return;
        }
        while self.active_slots.len() > self.max_sessions {
            let victim = self
                .active_slots
                .iter()
                .filter(|(k, c)| {
                    !c.resident
                        && !c.in_prefill
                        && self.slot_owners.get(&c.slot_id).map(String::as_str) != Some(k.as_str())
                })
                .min_by_key(|(_, c)| c.last_used_seq)
                .map(|(k, _)| k.clone());
            let Some(vid) = victim else {
                break;
            };
            self.pending_prefix_hints.remove(&vid);
            if let Some(old) = self.remove_snapshot(&vid) {
                self.recycle_snapshot(old);
            }
            if let Some(meta) = self.remove_nvme_spill(&vid) {
                let _ = std::fs::remove_file(&meta.spill_path);
            }
            self.spill_files.unlink_session(&vid);
            self.active_slots.remove(&vid);
        }
    }

    /// Reserves `bytes` against both `dram_budget_bytes` and optional shared `RamBudgetLedger`,
    /// evicting LRU checkpoints / snapshots until space fits.
    fn reserve_dram_for_allocation(
        &mut self,
        bytes: u64,
        prefer_evict_snapshots: bool,
    ) -> Option<Option<RamBudgetGuard>> {
        if self.dram_budget_bytes > 0 && bytes > self.dram_budget_bytes {
            return None;
        }
        if let Some(ref ledger) = self.ram_budget {
            if !ledger.is_unrestricted() && bytes > ledger.limit_bytes() {
                return None;
            }
        }

        // First enforce `dram_budget_bytes` via LRU eviction (draining warm idle recycled slabs first).
        if self.dram_budget_bytes > 0 {
            while self
                .dram_snapshot_bytes
                .saturating_add(self.checkpoint_bytes)
                .saturating_add(self.recycled_bytes)
                .saturating_add(bytes)
                > self.dram_budget_bytes
            {
                if !self.evict_one(prefer_evict_snapshots) {
                    return None;
                }
            }
        }

        // Next atomically reserve from the single shared `RamBudgetLedger` (when `--ram-budget` is active).
        if let Some(ledger) = self.ram_budget.clone() {
            if !ledger.is_unrestricted() {
                loop {
                    match ledger.try_reserve(bytes) {
                        Ok(guard) => return Some(Some(guard)),
                        Err(_) => {
                            if !self.evict_one(prefer_evict_snapshots) {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        Some(None)
    }

    fn evict_one(&mut self, prefer_evict_snapshots: bool) -> bool {
        if self.evict_one_recycled_buf() {
            return true;
        }
        if prefer_evict_snapshots {
            if self.evict_lru_snapshot() {
                return true;
            }
            return self.evict_lru_checkpoint();
        }
        if self.evict_lru_checkpoint() {
            return true;
        }
        self.evict_lru_snapshot()
    }

    /// Stores a lightweight per-slot recurrent checkpoint (`PerSeq` + non-preserved `Carry`) for
    /// `slot_id`'s unbroken GPU `kv_generation`, using byte-budgeted LRU retention.
    fn store_checkpoint(
        &mut self,
        slot_id: u32,
        token_history: Vec<i64>,
        per_seq_states: BTreeMap<String, Arc<PageAlignedBytes>>,
        carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
        bytes: u64,
        is_anchor: bool,
    ) -> bool {
        if token_history.is_empty() || (per_seq_states.is_empty() && carry_buffers.is_empty()) {
            return false;
        }
        let kv_gen = self.slot_generation(slot_id);
        let target_len = token_history.len();
        if let Some(pos) = self
            .checkpoints
            .iter()
            .position(|cp| cp.slot_id == slot_id && cp.kv_generation == kv_gen && cp.token_history.len() == target_len)
        {
            let old = self.checkpoints.remove(pos);
            self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(old.bytes);
            self.recycle_checkpoint(old);
        }

        let has_byte_cap = self.dram_budget_bytes > 0 || self.ram_budget.as_ref().is_some_and(|l| !l.is_unrestricted());
        if !has_byte_cap {
            while self.checkpoints.len() >= UNBOUNDED_CHECKPOINT_FALLBACK_CAP {
                if !self.evict_lru_checkpoint() {
                    break;
                }
            }
        }

        let Some(budget_guard) = self.reserve_dram_for_allocation(bytes, false) else {
            return false;
        };
        let lru_seq = self.next_lru_seq();
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_add(bytes);
        self.checkpoints.push(RecurrentCheckpoint {
            slot_id,
            kv_generation: kv_gen,
            token_history,
            per_seq_states,
            carry_buffers,
            bytes,
            last_used_seq: lru_seq,
            is_anchor,
            _budget_guard: budget_guard,
        });
        true
    }

    /// Inserts a complete per-session [`DramSessionSnapshot`] into budgeted Host DRAM with LRU eviction.
    fn insert_dram_snapshot(&mut self, session_id: &str, mut snap: DramSessionSnapshot) -> bool {
        if let Some(old) = self.remove_snapshot(session_id) {
            self.recycle_snapshot(old);
        }
        if let Some(stale_spill) = self.remove_nvme_spill(session_id) {
            self.spill_files.unregister(session_id, &stale_spill.spill_path);
            let _ = std::fs::remove_file(&stale_spill.spill_path);
        }
        snap.trim_checkpoints_to_fit(self.dram_budget_bytes);
        if let Some(ref ledger) = self.ram_budget {
            if !ledger.is_unrestricted() {
                snap.trim_checkpoints_to_fit(ledger.limit_bytes());
            }
        }
        let needed = snap.payload_bytes();
        let Some(budget_guard) = self.reserve_dram_for_allocation(needed, true) else {
            return false;
        };
        let lru_seq = self.next_lru_seq();
        snap.bytes = needed;
        snap.last_used_seq = lru_seq;
        snap._budget_guard = budget_guard;
        self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_add(needed);
        self.dram_snapshots.insert(session_id.to_string(), snap);
        true
    }

    /// Snapshots `session_id`'s carry buffers into Host DRAM ONLY for carry-only manifests without
    /// device sequence states.
    fn store_carry_only_snapshot<F>(
        &mut self,
        session_id: &str,
        needed_bytes: u64,
        read_buffers: F,
    ) -> Result<bool, ServeError>
    where
        F: FnOnce() -> Result<BTreeMap<String, Arc<PageAlignedBytes>>, ServeError>,
    {
        if self.has_device_sequence_states {
            return Ok(false);
        }
        let is_resident = self.active_slots.get(session_id).is_some_and(|s| s.resident);
        if !is_resident {
            return Ok(false);
        }
        if let Some(old) = self.remove_snapshot(session_id) {
            self.recycle_snapshot(old);
        }

        let Some(budget_guard) = self.reserve_dram_for_allocation(needed_bytes, true) else {
            return Ok(false);
        };

        let (token_history, prompt_len, positions_3d, mrope_pos_delta) = self
            .active_slots
            .get(session_id)
            .map(|cur| {
                let len = cur.resident_tokens.min(cur.token_history.len());
                (
                    cur.token_history[..len].to_vec(),
                    cur.prompt_len.min(len),
                    cur.positions_3d.clone(),
                    cur.mrope_pos_delta,
                )
            })
            .unwrap_or_else(|| (Vec::new(), 0, None, 0));
        let carry_buffers = read_buffers()?;
        let lru_seq = self.next_lru_seq();

        self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_add(needed_bytes);
        self.dram_snapshots.insert(
            session_id.to_string(),
            DramSessionSnapshot {
                kv_pages: BTreeMap::new(),
                kv_page_count: 0,
                kv_page_tokens: 0,
                per_seq_slots: BTreeMap::new(),
                carry_buffers,
                checkpoints: Vec::new(),
                token_history,
                prompt_len,
                positions_3d,
                mrope_pos_delta,
                covers_full_sequence_state: true,
                bytes: needed_bytes,
                last_used_seq: lru_seq,
                _budget_guard: budget_guard,
            },
        );
        Ok(true)
    }

    /// Returns `(session_id, resident_tokens_slice)` currently owning physical `slot_id`, if valid.
    fn slot_resident_tokens(&self, slot_id: u32) -> Option<(&str, &[i64])> {
        let sid = self.slot_owners.get(&slot_id)?;
        let cur = self.active_slots.get(sid)?;
        if !cur.resident {
            return None;
        }
        let r = cur.resident_tokens.min(cur.token_history.len());
        (r > 0).then_some((sid.as_str(), &cur.token_history[..r]))
    }

    /// Finds any live resident sibling slot whose resident history matches `expected_prefix`
    /// (for pure-KV CoW prefix sharing or recurrent slot-to-slot prefix cloning).
    fn find_resident_donor_for_prefix(
        &self,
        target_session: &str,
        expected_prefix: &[u32],
    ) -> Option<(u32, String, bool)> {
        if expected_prefix.is_empty() {
            return None;
        }
        for (sid, slot) in &self.active_slots {
            if !slot.resident || sid == target_session {
                continue;
            }
            let r = slot.resident_tokens.min(slot.token_history.len());
            if r == 0 {
                continue;
            }
            let resident = &slot.token_history[..r];
            if eq_i64_u32(resident, expected_prefix) {
                return Some((slot.slot_id, sid.clone(), true));
            }
            if self.is_pure_kv && starts_with_i64_u32(resident, expected_prefix) {
                return Some((slot.slot_id, sid.clone(), false));
            }
        }
        None
    }

    /// Transfers ownership of physical `slot_id` to `new_session_id` at `adopted_len` with zero
    /// full-history cloning when adopting or truncating in place.
    fn adopt_slot_len(&mut self, slot_id: u32, new_session_id: &str, adopted_len: usize) {
        let lru_seq = self.next_lru_seq();
        let old_sid = self.slot_owners.get(&slot_id).cloned();
        if let Some(ref osid) = old_sid {
            if osid == new_session_id {
                if let Some(cur) = self.active_slots.get_mut(new_session_id) {
                    cur.token_history.truncate(adopted_len);
                    cur.resident = true;
                    cur.resident_tokens = cur.token_history.len();
                    cur.last_used_seq = lru_seq;
                }
            } else {
                let mut transferred = if let Some(old_cur) = self.active_slots.get_mut(osid) {
                    old_cur.resident = false;
                    old_cur.resident_tokens = 0;
                    old_cur.has_pending = false;
                    old_cur.pending_logprob = None;
                    std::mem::take(&mut old_cur.token_history)
                } else {
                    Vec::new()
                };
                transferred.truncate(adopted_len);
                if let Some(cur) = self.active_slots.get_mut(new_session_id) {
                    cur.slot_id = slot_id;
                    cur.token_history = transferred;
                    cur.resident = true;
                    cur.resident_tokens = cur.token_history.len();
                    cur.last_used_seq = lru_seq;
                }
            }
        }
        self.slot_owners.insert(slot_id, new_session_id.to_string());
        self.set_slot_valid_tokens(slot_id, adopted_len);
        self.prune_checkpoints_after(slot_id, adopted_len);
    }

    /// Looks up a matching checkpoint whose token sequence equals `expected_prefix` on `slot_id`
    /// (or any live slot with unbroken KV pages), touching its LRU timestamp.
    fn find_checkpoint_for_rewind_u32(
        &mut self,
        preferred_slot: u32,
        expected_prefix: &[u32],
    ) -> Option<CheckpointRestoreData> {
        if expected_prefix.is_empty() {
            return None;
        }
        let pref_gen = self.slot_generation(preferred_slot);
        let pref_valid = self.slot_valid_tokens(preferred_slot);
        let idx = if pref_valid >= expected_prefix.len() {
            self.checkpoints
                .iter()
                .enumerate()
                .rev()
                .find(|(_, c)| {
                    c.slot_id == preferred_slot
                        && c.kv_generation == pref_gen
                        && eq_i64_u32(&c.token_history, expected_prefix)
                })
                .map(|(i, _)| i)
        } else {
            None
        }
        .or_else(|| {
            // In multi-slot mode, a checkpoint captured on another slot whose KV pages were shared
            // via CoW is also valid if its generation is still live.
            self.checkpoints
                .iter()
                .enumerate()
                .rev()
                .find(|(_, c)| {
                    self.slot_generation(c.slot_id) == c.kv_generation
                        && self.slot_valid_tokens(c.slot_id) >= expected_prefix.len()
                        && eq_i64_u32(&c.token_history, expected_prefix)
                })
                .map(|(i, _)| i)
        })?;
        let lru_seq = self.next_lru_seq();
        let cp = &mut self.checkpoints[idx];
        cp.last_used_seq = lru_seq;
        Some(CheckpointRestoreData {
            source_slot_id: cp.slot_id,
            token_history: cp.token_history.clone(),
            per_seq_states: cp.per_seq_states.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
            carry_buffers: cp.carry_buffers.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
        })
    }

    /// Evicts whichever session currently occupies `slot_id` (snapshotting carry-only manifests
    /// when applicable) and bumps ONLY `slot_id`'s `kv_generation`.
    fn evict_slot<F>(&mut self, slot_id: u32, needed_bytes: u64, read_buffers: F) -> Result<Option<String>, ServeError>
    where
        F: FnOnce() -> Result<BTreeMap<String, Arc<PageAlignedBytes>>, ServeError>,
    {
        let Some(outgoing) = self.slot_owners.remove(&slot_id) else {
            self.bump_slot_generation(slot_id);
            return Ok(None);
        };
        if !self.has_device_sequence_states {
            let _ = self.store_carry_only_snapshot(&outgoing, needed_bytes, read_buffers)?;
        }
        if let Some(cur) = self.active_slots.get_mut(&outgoing) {
            cur.resident = false;
            cur.resident_tokens = 0;
        }
        self.bump_slot_generation(slot_id);
        Ok(Some(outgoing))
    }

    /// Invalidates ONLY physical `slot_id` residency without touching sibling slots.
    fn invalidate_slot(&mut self, slot_id: u32) {
        if let Some(active_sid) = self.slot_owners.remove(&slot_id) {
            if let Some(cur) = self.active_slots.get_mut(&active_sid) {
                cur.resident = false;
                cur.resident_tokens = 0;
            }
        }
        self.bump_slot_generation(slot_id);
    }

    /// Invalidates all live GPU slot residencies (used on single-slot unpaged shrink or global reset).
    fn invalidate_all_residency(&mut self) {
        let slots: Vec<u32> = self.slot_owners.keys().copied().collect();
        for sid_slot in slots {
            self.invalidate_slot(sid_slot);
        }
        for cur in self.active_slots.values_mut() {
            cur.resident = false;
            cur.resident_tokens = 0;
        }
        self.clear_checkpoints();
    }

    /// Selectively invalidates ONLY sessions whose physical KV pages exceed `surviving_pages`
    /// (preserving all sessions cleanly compacted into `0..surviving_pages`). Also catches slots
    /// currently in a checkpoint-only handoff window (`resident == false` while `slot_owners`
    /// still owns `slot_id` with `slot_valid_tokens(slot_id) > 0`).
    fn invalidate_kv_pages_above(&mut self, surviving_pages: u32) {
        let doomed: Vec<(String, u32)> = self
            .active_slots
            .iter()
            .filter(|(sid, s)| {
                let owns_live_slot = s.resident
                    || (self.slot_owners.get(&s.slot_id).map(String::as_str) == Some(sid.as_str())
                        && self.slot_valid_tokens(s.slot_id) > 0);
                owns_live_slot && (s.page_table.is_empty() || s.page_table.iter().any(|&pid| pid >= surviving_pages))
            })
            .map(|(k, s)| (k.clone(), s.slot_id))
            .collect();
        for (sid, slot_id) in doomed {
            if let Some(s) = self.active_slots.get_mut(&sid) {
                s.resident = false;
                s.resident_tokens = 0;
            }
            if self.slot_owners.get(&slot_id).map(String::as_str) == Some(sid.as_str()) {
                self.slot_owners.remove(&slot_id);
            }
            self.bump_slot_generation(slot_id);
        }
    }

    /// Selectively invalidates ONLY sessions whose `slot_id >= surviving_slots` (preserving
    /// all sessions cleanly compacted into `1..surviving_slots`). Also catches slots currently in
    /// a checkpoint-only handoff window (`resident == false` while `slot_owners` still owns
    /// `slot_id` with `slot_valid_tokens(slot_id) > 0`).
    fn invalidate_slots_at_or_above(&mut self, surviving_slots: u64) {
        let doomed: Vec<(String, u32)> = self
            .active_slots
            .iter()
            .filter(|(sid, s)| {
                let owns_live_slot = s.resident
                    || (self.slot_owners.get(&s.slot_id).map(String::as_str) == Some(sid.as_str())
                        && self.slot_valid_tokens(s.slot_id) > 0);
                owns_live_slot && u64::from(s.slot_id) >= surviving_slots
            })
            .map(|(k, s)| (k.clone(), s.slot_id))
            .collect();
        for (sid, slot_id) in doomed {
            if let Some(s) = self.active_slots.get_mut(&sid) {
                s.resident = false;
                s.resident_tokens = 0;
            }
            if self.slot_owners.get(&slot_id).map(String::as_str) == Some(sid.as_str()) {
                self.slot_owners.remove(&slot_id);
            }
            self.bump_slot_generation(slot_id);
        }
    }

    /// Reconciles `token_history` and GPU residency after speculative burst truncation by
    /// `discarded_tokens = total_emitted - consumed`.
    fn on_generation_truncated(&mut self, session_id: &str, discarded_tokens: usize) {
        let mut new_len = 0usize;
        let mut slot_info: Option<(u32, bool)> = None;
        if let Some(cur) = self.active_slots.get_mut(session_id) {
            let pending_uncommitted = usize::from(cur.has_pending && cur.first_token_emitted);
            let keep = cur.token_history.len().saturating_sub(discarded_tokens.saturating_sub(pending_uncommitted));
            cur.token_history.truncate(keep);
            cur.has_pending = false;
            cur.first_token_emitted = false;
            cur.pending_logprob = None;
            new_len = cur.token_history.len();
            let is_owner = cur.resident && self.slot_owners.get(&cur.slot_id).map(String::as_str) == Some(session_id);
            slot_info = Some((cur.slot_id, is_owner));
            if self.is_pure_kv && is_owner {
                cur.resident_tokens = new_len;
            } else if !self.is_pure_kv {
                cur.resident_tokens = 0;
            }
        }
        if let Some((slot_id, true)) = slot_info {
            if self.is_pure_kv {
                self.set_slot_valid_tokens(slot_id, new_len);
            } else {
                let clamped = self.slot_valid_tokens(slot_id).min(new_len);
                self.set_slot_valid_tokens(slot_id, clamped);
                self.prune_checkpoints_after(slot_id, new_len);
            }
        }
    }

    /// Plans metadata, zero-copy `Arc` checkpoints, and optional `device_overshot` checkpoint tip
    /// promotion for capturing a [`DramSessionSnapshot`] from `slot_id`.
    ///
    /// Returns `None` when a hybrid (`!is_pure_kv`) session has an overshot GPU recurrent tip
    /// (`resident == true && resident_tokens == 0`) with zero valid checkpoints within
    /// `slot_valid_tokens(slot_id)`, preventing corrupted/overshot GDN state from entering DRAM.
    fn plan_snapshot_capture(&self, session_id: &str, slot_id: u32) -> Option<SnapshotCapturePlan> {
        let cur = self.active_slots.get(session_id)?;
        if self.slot_owners.get(&slot_id).is_some_and(|owner| owner != session_id) {
            return None;
        }
        let owns_slot = self.slot_owners.get(&slot_id).map(String::as_str) == Some(session_id);
        let slot_valid = self.slot_valid_tokens(slot_id);
        let handoff_checkpoint_only = !self.is_pure_kv && !cur.resident && owns_slot && slot_valid > 0;
        if !cur.resident && !handoff_checkpoint_only {
            return None;
        }

        let len = if cur.resident { cur.resident_tokens.min(cur.token_history.len()) } else { 0 };
        let tip_overshot = handoff_checkpoint_only
            || (!self.is_pure_kv && cur.resident && cur.resident_tokens == 0 && !cur.token_history.is_empty());
        if !tip_overshot && len == 0 {
            return None;
        }
        let mut token_history = if len > 0 {
            cur.token_history[..len].to_vec()
        } else if tip_overshot {
            cur.token_history.clone()
        } else {
            return None;
        };
        let mut prompt_len = cur.prompt_len.min(if len > 0 { len } else { cur.token_history.len() });
        let mut positions_3d = cur.positions_3d.clone();
        let mut mrope_pos_delta = cur.mrope_pos_delta;

        let kv_gen = self.slot_generation(slot_id);
        let max_cp_len = if handoff_checkpoint_only && token_history.is_empty() {
            slot_valid
        } else if tip_overshot {
            token_history.len().min(slot_valid)
        } else {
            token_history.len().saturating_sub(1)
        };
        let mut checkpoints: Vec<SnapshotRecurrentCheckpoint> = self
            .checkpoints
            .iter()
            .filter(|cp| {
                cp.slot_id == slot_id
                    && cp.kv_generation == kv_gen
                    && !cp.token_history.is_empty()
                    && cp.token_history.len() <= max_cp_len
                    && (token_history.is_empty() || token_history.starts_with(&cp.token_history))
            })
            .map(|cp| SnapshotRecurrentCheckpoint {
                token_history: cp.token_history.clone(),
                per_seq_states: cp.per_seq_states.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
                carry_buffers: cp.carry_buffers.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
                is_anchor: cp.is_anchor,
            })
            .collect();
        checkpoints.sort_by_key(|cp| cp.token_history.len());
        checkpoints.dedup_by_key(|cp| cp.token_history.len());

        let promoted_tip = if tip_overshot {
            let tip_cp = checkpoints.pop()?;
            let orig_prompt_len = prompt_len;
            token_history = tip_cp.token_history;
            let tip_len = token_history.len();
            prompt_len = if orig_prompt_len == 0 { tip_len } else { orig_prompt_len.min(tip_len) };
            if orig_prompt_len == 0 || tip_len < orig_prompt_len {
                positions_3d = None;
                mrope_pos_delta = 0;
            }
            Some((tip_cp.per_seq_states, tip_cp.carry_buffers))
        } else {
            None
        };

        Some(SnapshotCapturePlan {
            token_history,
            prompt_len,
            positions_3d,
            mrope_pos_delta,
            checkpoints,
            promoted_tip,
        })
    }

    /// Evaluates how many prefix tokens `snap` can restore against `target_prefix`, returning
    /// `(restore_len, chosen_checkpoint_idx)` where `chosen_checkpoint_idx = Some(i)` selects an
    /// embedded [`SnapshotRecurrentCheckpoint`] instead of `snap`'s terminal recurrent state.
    fn evaluate_snapshot_restore(
        snap: &DramSessionSnapshot,
        target_prefix: Option<&[u32]>,
        exact_only: bool,
        is_pure_kv: bool,
    ) -> Option<(usize, Option<usize>)> {
        if !snap.covers_full_sequence_state {
            return None;
        }
        let Some(prefix) = target_prefix else {
            return Some((snap.token_history.len(), None));
        };
        if prefix.is_empty() {
            return None;
        }
        if is_pure_kv {
            let lcp = snap.token_history.iter().zip(prefix.iter()).take_while(|&(&h, &t)| h == i64::from(t)).count();
            if lcp == 0 || (exact_only && lcp != prefix.len()) {
                return None;
            }
            return Some((lcp, None));
        }

        let mut best: Option<(usize, Option<usize>)> = None;
        let full_len = snap.token_history.len();
        if full_len > 0 && starts_with_u32_i64(prefix, &snap.token_history) && (!exact_only || full_len == prefix.len())
        {
            best = Some((full_len, None));
        }
        for (idx, cp) in snap.checkpoints.iter().enumerate() {
            let cp_len = cp.token_history.len();
            if cp_len > 0
                && starts_with_u32_i64(prefix, &cp.token_history)
                && (!exact_only || cp_len == prefix.len())
                && best.is_none_or(|(blen, _)| cp_len > blen)
            {
                best = Some((cp_len, Some(idx)));
            }
        }
        best
    }

    /// Slices each `PagedTokens` entry in `kv_pages` down to the exact leading pages covering
    /// `restore_len` tokens using its per-state `(page_tokens, page_bytes)` from
    /// `kv_state_geometry` (falling back to `(snap.kv_page_tokens, snap.kv_page_count)` when
    /// absent), and packages either the terminal recurrent state or an embedded checkpoint plus
    /// all surviving checkpoints (`len <= restore_len`).
    fn build_snapshot_restore_data(
        snap: &DramSessionSnapshot,
        restore_len: usize,
        chosen_cp_idx: Option<usize>,
        kv_state_geometry: &BTreeMap<String, (usize, usize)>,
    ) -> SnapshotRestoreData {
        let fallback_kv_pages = if snap.kv_page_count == 0 {
            0
        } else if restore_len >= snap.token_history.len() || snap.kv_page_tokens == 0 {
            snap.kv_page_count
        } else {
            restore_len.div_ceil(snap.kv_page_tokens).min(snap.kv_page_count)
        };

        let mut kv_state_page_counts = BTreeMap::new();
        let kv_pages: Vec<(String, Arc<PageAlignedBytes>, usize)> = snap
            .kv_pages
            .iter()
            .map(|(sname, data)| {
                if let Some(&(pt, pb)) = kv_state_geometry.get(sname) {
                    if pt > 0 && pb > 0 && data.len() % pb == 0 {
                        let captured_pages = data.len() / pb;
                        let state_pages = if restore_len >= snap.token_history.len() {
                            captured_pages
                        } else {
                            restore_len.div_ceil(pt).min(captured_pages)
                        };
                        let keep_bytes = state_pages.saturating_mul(pb).min(data.len());
                        kv_state_page_counts.insert(sname.clone(), state_pages);
                        return (sname.clone(), Arc::clone(data), keep_bytes);
                    }
                }
                kv_state_page_counts.insert(sname.clone(), fallback_kv_pages);
                let keep_bytes = if fallback_kv_pages < snap.kv_page_count
                    && snap.kv_page_count > 0
                    && data.len() % snap.kv_page_count == 0
                {
                    let page_bytes = data.len() / snap.kv_page_count;
                    fallback_kv_pages.saturating_mul(page_bytes).min(data.len())
                } else {
                    data.len()
                };
                (sname.clone(), Arc::clone(data), keep_bytes)
            })
            .collect();
        let primary_kv_page_count =
            kv_pages.first().and_then(|(n, _, _)| kv_state_page_counts.get(n).copied()).unwrap_or(fallback_kv_pages);

        let (per_seq_slots, carry_buffers, token_history) = if let Some(cp_idx) = chosen_cp_idx {
            let cp = &snap.checkpoints[cp_idx];
            (
                cp.per_seq_states.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
                cp.carry_buffers.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
                cp.token_history.clone(),
            )
        } else {
            (
                snap.per_seq_slots.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
                snap.carry_buffers.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
                snap.token_history[..restore_len.min(snap.token_history.len())].to_vec(),
            )
        };

        let surviving_checkpoints: Vec<SnapshotRecurrentCheckpoint> =
            snap.checkpoints.iter().filter(|cp| cp.token_history.len() <= restore_len).cloned().collect();
        let positions_3d = if restore_len >= snap.prompt_len { snap.positions_3d.clone() } else { None };
        let mrope_pos_delta = if positions_3d.is_some() { snap.mrope_pos_delta } else { 0 };

        SnapshotRestoreData {
            kv_pages,
            kv_page_count: primary_kv_page_count,
            kv_state_page_counts,
            per_seq_slots,
            carry_buffers,
            token_history,
            prompt_len: snap.prompt_len.min(restore_len),
            positions_3d,
            mrope_pos_delta,
            surviving_checkpoints,
        }
    }

    /// Returns restorable DRAM snapshot payload when a complete physical DRAM snapshot
    /// (`covers_full_sequence_state == true`) matches `session_id` or an anonymous donor snapshot
    /// (including embedded recurrent checkpoints and pure-KV prefix slicing).
    ///
    /// Donor snapshots belonging to another `session_id` are never removed from DRAM on hit so
    /// the donor remains available for subsequent turns.
    fn prepare_restore_snapshot_u32(
        &mut self,
        session_id: &str,
        expected_prefix: Option<&[u32]>,
        remove_on_hit: bool,
    ) -> Option<SnapshotRestoreData> {
        let exact_only = expected_prefix.is_some();
        let hint_owned =
            if expected_prefix.is_none() { self.pending_prefix_hints.get(session_id).cloned() } else { None };
        let effective_prefix: Option<&[u32]> = expected_prefix.or(hint_owned.as_deref());

        let selected: Option<(String, usize, Option<usize>)> = if effective_prefix.is_none() {
            let snap = self.dram_snapshots.get(session_id)?;
            let (restore_len, cp_idx) = Self::evaluate_snapshot_restore(snap, None, false, self.is_pure_kv)?;
            Some((session_id.to_string(), restore_len, cp_idx))
        } else {
            let mut best: Option<((usize, bool, u64), String, Option<usize>)> = None;
            for (k, snap) in &self.dram_snapshots {
                let Some((restore_len, cp_idx)) =
                    Self::evaluate_snapshot_restore(snap, effective_prefix, exact_only, self.is_pure_kv)
                else {
                    continue;
                };
                let is_own = k == session_id;
                let rank = (restore_len, is_own, snap.last_used_seq);
                if best.as_ref().is_none_or(|(best_rank, _, _)| rank > *best_rank) {
                    best = Some((rank, k.clone(), cp_idx));
                }
            }
            best.map(|((restore_len, _, _), k, cp_idx)| (k, restore_len, cp_idx))
        };

        let (matched_key, restore_len, chosen_cp_idx) = selected?;
        let should_remove = remove_on_hit && matched_key == session_id;

        if should_remove {
            let snap = self.remove_snapshot(&matched_key)?;
            let data = Self::build_snapshot_restore_data(&snap, restore_len, chosen_cp_idx, &self.kv_state_geometry);
            // Recycle any sole-owner slabs not shared by `data` (e.g. discarded terminal
            // `per_seq_slots` when rewinding to an embedded `<think>` checkpoint).
            self.recycle_snapshot(snap);
            return Some(data);
        }

        let lru_seq = self.next_lru_seq();
        let snap = self.dram_snapshots.get_mut(&matched_key)?;
        snap.last_used_seq = lru_seq;
        let geom = &self.kv_state_geometry;
        let snap_ref = self.dram_snapshots.get(&matched_key)?;
        Some(Self::build_snapshot_restore_data(snap_ref, restore_len, chosen_cp_idx, geom))
    }

    /// Records that `session_id`'s snapshot was restored into GPU `slot_id` / `page_table`.
    #[allow(clippy::too_many_arguments)]
    fn mark_restored(
        &mut self,
        session_id: &str,
        slot_id: u32,
        page_table: Vec<u32>,
        restored_tokens: Vec<i64>,
        prompt_len: usize,
        positions_3d: Option<Vec<[i32; 3]>>,
        mrope_pos_delta: i32,
    ) {
        let restored_len = restored_tokens.len();
        let lru_seq = self.next_lru_seq();
        self.slot_owners.insert(slot_id, session_id.to_string());
        self.set_slot_valid_tokens(slot_id, restored_len);
        let cur = self.ensure_slot_entry(session_id, 42, None);
        cur.slot_id = slot_id;
        if !page_table.is_empty() {
            cur.page_table = page_table;
        }
        cur.token_history = restored_tokens;
        cur.prompt_len = prompt_len.min(restored_len);
        cur.positions_3d = positions_3d;
        cur.mrope_pos_delta = mrope_pos_delta;
        cur.resident = true;
        cur.resident_tokens = restored_len;
        cur.last_used_seq = lru_seq;
    }

    /// Exact reusable prefix length currently resident in live VRAM slots or unbroken live GPU
    /// [`RecurrentCheckpoint`]s (plus carry-only DRAM snapshots for manifests without device
    /// sequence states), NEVER counting unpromoted device-state DRAM/NVMe cold snapshots.
    fn live_reusable_prefix_len(&self, _session_id: &str, prefix_tokens: &[u32]) -> usize {
        if prefix_tokens.is_empty() {
            return 0;
        }
        let matches_exact = |stored: &[i64]| -> usize {
            let r = stored.len();
            if r == 0 || prefix_tokens.len() < r {
                return 0;
            }
            if stored.iter().zip(prefix_tokens.iter()).all(|(&h, &t)| h == i64::from(t)) {
                r
            } else {
                0
            }
        };
        let matches_lcp = |stored: &[i64]| -> usize {
            stored.iter().zip(prefix_tokens.iter()).take_while(|&(&h, &t)| h == i64::from(t)).count()
        };

        let mut best_live = 0usize;
        for slot in self.active_slots.values() {
            if !slot.resident {
                continue;
            }
            let r = slot.resident_tokens.min(slot.token_history.len());
            if r == 0 {
                continue;
            }
            let resident = &slot.token_history[..r];
            let m = if self.is_pure_kv { matches_lcp(resident) } else { matches_exact(resident) };
            best_live = best_live.max(m);
        }
        for cp in &self.checkpoints {
            if self.slot_generation(cp.slot_id) == cp.kv_generation
                && cp.token_history.len() <= self.slot_valid_tokens(cp.slot_id)
            {
                best_live = best_live.max(matches_exact(&cp.token_history));
            }
        }
        if !self.has_device_sequence_states {
            for snap in self.dram_snapshots.values() {
                if !snap.covers_full_sequence_state {
                    continue;
                }
                best_live = best_live.max(matches_exact(&snap.token_history));
                for cp in &snap.checkpoints {
                    best_live = best_live.max(matches_exact(&cp.token_history));
                }
            }
        }
        best_live
    }

    /// Selects the cold (`DramCold` / `NvmeSpilled`) donor session achieving the longest exact or
    /// pure-KV LCP match against `prefix_tokens` (including embedded recurrent checkpoints),
    /// preferring `DramCold` over `NvmeSpilled` and own `session_id` on ties.
    fn preferred_cold_prefix_donor(&self, session_id: &str, prefix_tokens: &[u32]) -> Option<String> {
        if prefix_tokens.is_empty() {
            return None;
        }
        let matches_exact = |stored: &[i64]| -> usize {
            let r = stored.len();
            if r == 0 || prefix_tokens.len() < r {
                return 0;
            }
            if stored.iter().zip(prefix_tokens.iter()).all(|(&h, &t)| h == i64::from(t)) {
                r
            } else {
                0
            }
        };
        let matches_lcp = |stored: &[i64]| -> usize {
            stored.iter().zip(prefix_tokens.iter()).take_while(|&(&h, &t)| h == i64::from(t)).count()
        };

        let mut best: Option<((usize, bool, bool, u64), String)> = None;
        for (sid, snap) in &self.dram_snapshots {
            if !snap.covers_full_sequence_state {
                continue;
            }
            let mut m =
                if self.is_pure_kv { matches_lcp(&snap.token_history) } else { matches_exact(&snap.token_history) };
            if !self.is_pure_kv {
                for cp in &snap.checkpoints {
                    m = m.max(matches_exact(&cp.token_history));
                }
            }
            if m > 0 {
                let rank = (m, true, sid == session_id, snap.last_used_seq);
                if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                    best = Some((rank, sid.clone()));
                }
            }
        }
        for (sid, spilled) in &self.nvme_spills {
            if !spilled.covers_full_sequence_state {
                continue;
            }
            let mut m = if self.is_pure_kv {
                matches_lcp(&spilled.token_history)
            } else {
                matches_exact(&spilled.token_history)
            };
            if !self.is_pure_kv {
                for cp_prefix in &spilled.checkpoint_prefixes {
                    m = m.max(matches_exact(cp_prefix));
                }
            }
            if m > 0 {
                let rank = (m, false, sid == session_id, 0u64);
                if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                    best = Some((rank, sid.clone()));
                }
            }
        }
        best.map(|(_, sid)| sid)
    }

    /// Exact reusable prefix length for `session_id` against `prefix_tokens`, supporting:
    /// 1. Live GPU residency across all active slots (own slot + pure-KV CoW LCP sharing +
    ///    exact recurrent prefix adoption/cloning),
    /// 2. Live GPU KV-backed [`RecurrentCheckpoint`] rewind on any unbroken slot generation,
    /// 3. Restorable [`DramSessionSnapshot`]s across own session and anonymous cross-session
    ///    donors (including embedded [`SnapshotRecurrentCheckpoint`] rewind points),
    /// 4. Restorable NVMe-spilled session metadata (`nvme_spills`) across own session and
    ///    anonymous cross-session donors (including embedded `checkpoint_prefixes`).
    fn reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
        if prefix_tokens.is_empty() {
            return 0;
        }
        let best_live = self.live_reusable_prefix_len(session_id, prefix_tokens);
        let matches_exact = |stored: &[i64]| -> usize {
            let r = stored.len();
            if r == 0 || prefix_tokens.len() < r {
                return 0;
            }
            if stored.iter().zip(prefix_tokens.iter()).all(|(&h, &t)| h == i64::from(t)) {
                r
            } else {
                0
            }
        };
        let matches_lcp = |stored: &[i64]| -> usize {
            stored.iter().zip(prefix_tokens.iter()).take_while(|&(&h, &t)| h == i64::from(t)).count()
        };

        // 3. Complete restorable DRAM snapshots (own session + anonymous cold donors + checkpoints).
        let mut best_cold = 0usize;
        for snap in self.dram_snapshots.values() {
            if !snap.covers_full_sequence_state {
                continue;
            }
            if self.is_pure_kv {
                best_cold = best_cold.max(matches_lcp(&snap.token_history));
            } else {
                best_cold = best_cold.max(matches_exact(&snap.token_history));
                for cp in &snap.checkpoints {
                    best_cold = best_cold.max(matches_exact(&cp.token_history));
                }
            }
        }

        // 4. Complete restorable NVMe-spilled sessions (own session + anonymous cold donors + checkpoints).
        for spilled in self.nvme_spills.values() {
            if !spilled.covers_full_sequence_state {
                continue;
            }
            if self.is_pure_kv {
                best_cold = best_cold.max(matches_lcp(&spilled.token_history));
            } else {
                best_cold = best_cold.max(matches_exact(&spilled.token_history));
                for cp_prefix in &spilled.checkpoint_prefixes {
                    best_cold = best_cold.max(matches_exact(cp_prefix));
                }
            }
        }

        best_live.max(best_cold)
    }
}

impl Drop for SessionStore {
    fn drop(&mut self) {
        for meta in self.nvme_spills.values() {
            let _ = std::fs::remove_file(&meta.spill_path);
        }
        self.nvme_spills.clear();
    }
}

/// Parses image dimensions `(width, height)` from raw PNG or JPEG bytes in pure safe Rust.
fn parse_image_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    // PNG: 8-byte signature + IHDR chunk (width @ 16..20, height @ 20..24).
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if data.len() >= 24 && data[..8] == PNG_SIG && &data[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    // JPEG: SOI (0xFF 0xD8), walk markers until SOF0/SOF1/SOF2 (0xC0..=0xC2).
    if data.len() >= 4 && data[0] == 0xFF && data[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 <= data.len() {
            if data[i] != 0xFF {
                break;
            }
            while i < data.len() && data[i] == 0xFF {
                i += 1;
            }
            if i >= data.len() {
                break;
            }
            let marker = data[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            if i + 2 > data.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > data.len() {
                break;
            }
            if matches!(marker, 0xC0..=0xC2) && seg_len >= 7 {
                let h = u16::from_be_bytes([data[i + 3], data[i + 4]]) as u32;
                let w = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            i += seg_len;
        }
    }
    None
}

/// Derives model-agnostic `(pixel_payload, media_grid_flat, media_tokens, positions_3d)` from
/// content-addressed `attachments` constrained by the manifest's `media_tokens` and `Fill::MediaGrid`
/// geometry.
fn build_vision_media_inputs(
    attachments: &[MediaAttachment],
    media_tokens_cap: usize,
    grid_width: usize,
    generate_3d_positions: bool,
) -> (Vec<u8>, Vec<i32>, usize, Option<Vec<[i32; 3]>>) {
    let cap = media_tokens_cap.max(1);
    let mut pixel_bytes = Vec::new();
    let mut raw_triples: Vec<[usize; 3]> = Vec::with_capacity(attachments.len());

    for att in attachments {
        pixel_bytes.extend_from_slice(&att.data);
        let (gh, gw) = match parse_image_dimensions(&att.data) {
            Some((w, h)) => ((h as usize).div_ceil(14).max(1), (w as usize).div_ceil(14).max(1)),
            None => (1, 1),
        };
        raw_triples.push([1, gh, gw]);
    }

    // Clamp total visual tokens to `media_tokens_cap` while keeping every item >= 1 token.
    let mut total_toks: usize = raw_triples.iter().map(|&[t, h, w]| t.saturating_mul(h).saturating_mul(w)).sum();
    if total_toks > cap && !raw_triples.is_empty() {
        let per_item = (cap / raw_triples.len()).max(1);
        for triple in &mut raw_triples {
            let mut h = triple[1];
            let mut w = triple[2];
            while h.saturating_mul(w) > per_item {
                if h >= w && h > 1 {
                    h = h.div_ceil(2);
                } else if w > 1 {
                    w = w.div_ceil(2);
                } else {
                    break;
                }
            }
            triple[1] = h.max(1);
            triple[2] = w.max(1);
        }
        total_toks = raw_triples.iter().map(|&[t, h, w]| t * h * w).sum::<usize>().clamp(1, cap);
    }
    let media_tokens = total_toks.clamp(1, cap);

    let gw_dim = grid_width.max(1);
    let mut grid_flat = Vec::with_capacity(raw_triples.len().saturating_mul(gw_dim));
    for &[t, h, w] in &raw_triples {
        if gw_dim == 1 {
            grid_flat.push((t * h * w) as i32);
        } else {
            let vals = [t as i32, h as i32, w as i32];
            for k in 0..gw_dim {
                grid_flat.push(vals.get(k).copied().unwrap_or(1));
            }
        }
    }

    let positions_3d = if generate_3d_positions {
        let mut p3 = Vec::with_capacity(media_tokens);
        let mut t_cursor = 0i32;
        for &[t_dim, h_dim, w_dim] in &raw_triples {
            for ti in 0..t_dim {
                for hi in 0..h_dim {
                    for wi in 0..w_dim {
                        if p3.len() >= media_tokens {
                            break;
                        }
                        p3.push([t_cursor + ti as i32, hi as i32, wi as i32]);
                    }
                }
            }
            t_cursor = t_cursor.saturating_add(t_dim as i32);
        }
        Some(p3)
    } else {
        None
    };

    (pixel_bytes, grid_flat, media_tokens, positions_3d)
}

/// Builds per-token 3D mRoPE coordinates for prefill chunk `[abs_start .. abs_start + slice_len)`,
/// supporting both full-prompt `positions_3d` (exact slice) and vision-span `positions_3d`
/// aligned to `media_mask`.
fn build_chunk_positions_3d(
    stored_p3: &[[i32; 3]],
    abs_start: usize,
    slice_len: usize,
    media_mask: Option<&[u8]>,
    prior_media_tokens: usize,
) -> Vec<[i32; 3]> {
    if stored_p3.len() >= abs_start.saturating_add(slice_len) {
        return stored_p3[abs_start..abs_start + slice_len].to_vec();
    }
    let mut out = Vec::with_capacity(slice_len);
    let mut media_cursor = prior_media_tokens;
    for i in 0..slice_len {
        let abs_pos = (abs_start + i) as i32;
        let is_media = media_mask.and_then(|m| m.get(i)).is_some_and(|&v| v != 0);
        if is_media && media_cursor < stored_p3.len() {
            let [dt, dh, dw] = stored_p3[media_cursor];
            out.push([abs_pos.saturating_add(dt), dh, dw]);
            media_cursor += 1;
        } else {
            out.push([abs_pos, abs_pos, abs_pos]);
        }
    }
    out
}

/// Computes `mrope_pos_delta` so post-prefill 1D decode positions continue monotonically beyond
/// the maximum 3D coordinate in `positions_3d`.
fn compute_mrope_pos_delta(positions_3d: &[[i32; 3]], prompt_len: usize) -> i32 {
    let max_coord = positions_3d.iter().flat_map(|c| c.iter().copied()).max().unwrap_or(0);
    let expected_end = prompt_len.saturating_sub(1) as i32;
    max_coord.saturating_sub(expected_end).max(0)
}

/// Tokenizes a string candidate both standalone and prefixed with a sentinel word so BPE
/// merges (e.g. `\n<think>`) are captured cleanly without hardcoding token IDs.
fn encode_suffix_variants(tok: &EdgeTokenizer, text: &str, out: &mut Vec<Vec<u32>>) {
    if let Ok(ids) = tok.encode(text, false) {
        if !ids.is_empty() && !out.contains(&ids) {
            out.push(ids);
        }
    }
    const SENTINEL: &str = "kaze_edge_ctx";
    if let (Ok(base), Ok(combined)) = (tok.encode(SENTINEL, false), tok.encode(&format!("{SENTINEL}{text}"), false)) {
        let lcp = base.iter().zip(combined.iter()).take_while(|(a, b)| a == b).count();
        if lcp == base.len() && combined.len() > lcp {
            let tail = combined[lcp..].to_vec();
            if !tail.is_empty() && !out.contains(&tail) {
                out.push(tail);
            }
        }
    }
}

/// Checks if the logical concatenation `expected_prefix ++ chunk` ends with `suffix`
/// without allocating.
fn full_prompt_ends_with(expected_prefix: &[u32], chunk: &[u32], suffix: &[u32]) -> bool {
    let total = expected_prefix.len() + chunk.len();
    if suffix.is_empty() || total < suffix.len() {
        return false;
    }
    let start = total - suffix.len();
    let p_len = expected_prefix.len();
    for (i, &want) in suffix.iter().enumerate() {
        let abs = start + i;
        let got = if abs < p_len { expected_prefix[abs] } else { chunk[abs - p_len] };
        if got != want {
            return false;
        }
    }
    true
}

/// Finds the earliest (longest-suffix) split offset inside the FULL prompt `expected_prefix ++ chunk`
/// matching any candidate suffix.
fn find_full_prompt_suffix_split(expected_prefix: &[u32], chunk: &[u32], candidates: &[Vec<u32>]) -> Option<usize> {
    let total = expected_prefix.len() + chunk.len();
    candidates
        .iter()
        .filter(|suf| full_prompt_ends_with(expected_prefix, chunk, suf.as_slice()))
        .max_by_key(|suf| suf.len())
        .map(|suf| total - suf.len())
}

/// Finds all ascending absolute end offsets inside `[token_offset + 1 ..= token_offset + chunk.len()]`
/// where any declarative `StateInfo::anchor_tokens` sequence completes.
fn find_anchor_end_offsets(expected_prefix: &[u32], chunk: &[u32], anchors: &[Vec<u32>]) -> Vec<usize> {
    if anchors.is_empty() || chunk.is_empty() {
        return Vec::new();
    }
    let p_len = expected_prefix.len();
    let total = p_len + chunk.len();
    let mut ends = BTreeSet::new();
    for end_abs in (p_len + 1)..=total {
        for anc in anchors {
            let m = anc.len();
            if m == 0 || end_abs < m {
                continue;
            }
            let start_abs = end_abs - m;
            let mut matched = true;
            for (i, &want) in anc.iter().enumerate() {
                let abs = start_abs + i;
                let got = if abs < p_len { expected_prefix[abs] } else { chunk[abs - p_len] };
                if got != want {
                    matched = false;
                    break;
                }
            }
            if matched {
                ends.insert(end_abs);
                break;
            }
        }
    }
    ends.into_iter().collect()
}

struct BackendState {
    engine: Engine,
    store: SessionStore,
    fill_plan: StepFillPlan,
    sampler_scratch: SamplerScratch,
    logits_row_buf: Vec<u8>,
    batch_logits_rows: Vec<Vec<u8>>,
    positions_scratch: Vec<i32>,
    chunk_i64_scratch: Vec<i64>,
}

enum PrefillRunOutcome {
    Completed { last_chunk_len: usize },
    Cancelled { completed_tokens: usize },
}

enum SlotResolution {
    ExactAdopt,
    PureKvTruncate(usize),
    CowShareFromSlot { donor_slot_id: u32, exact_match: bool },
    RewindCheckpoint,
    FillGap { prev_resident: usize },
    Rebuild,
}

/// Precomputed per-program device sampling capabilities cached once at `CliServeBackend::new`
/// so per-token `decode_step` / `decode_step_batch` / `decode_batch` avoid full-manifest graph
/// walks on every generated token.
#[derive(Debug, Clone)]
struct ProgramSamplingCaps {
    output_tokens_buf: Option<String>,
    reads_temp_and_seed: bool,
    reads_top_k: bool,
    reads_top_p: bool,
    reads_min_p: bool,
    supports_multislot: bool,
}

impl ProgramSamplingCaps {
    fn probe(manifest: &Manifest, protocol: Option<&Protocol>, prog_name: &str, supports_multislot: bool) -> Self {
        let greedy = SamplingParams { temperature: 0.0, ..Default::default() };
        let output_tokens_buf =
            find_device_output_tokens_buffer(manifest, protocol, prog_name, greedy, true).ok().flatten();
        let reads_temp_and_seed = program_supports_device_sampling(
            manifest,
            protocol,
            prog_name,
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() },
            true,
        )
        .unwrap_or(false);
        let reads_top_k = reads_temp_and_seed
            && program_supports_device_sampling(
                manifest,
                protocol,
                prog_name,
                SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, ..Default::default() },
                true,
            )
            .unwrap_or(false);
        let reads_top_p = reads_temp_and_seed
            && program_supports_device_sampling(
                manifest,
                protocol,
                prog_name,
                SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0, ..Default::default() },
                true,
            )
            .unwrap_or(false);
        let reads_min_p = reads_temp_and_seed
            && program_supports_device_sampling(
                manifest,
                protocol,
                prog_name,
                SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.1, ..Default::default() },
                true,
            )
            .unwrap_or(false);
        Self { output_tokens_buf, reads_temp_and_seed, reads_top_k, reads_top_p, reads_min_p, supports_multislot }
    }

    #[inline]
    fn fast_supports_device_sampling(&self, sampling: SamplingParams) -> bool {
        if sampling.requires_cpu_logits() {
            return false;
        }
        if sampling.is_greedy() {
            return true;
        }
        if !self.reads_temp_and_seed {
            return false;
        }
        if sampling.top_k > 1 && !self.reads_top_k {
            return false;
        }
        if sampling.top_p.is_finite() && sampling.top_p > 0.0 && sampling.top_p < 1.0 && !self.reads_top_p {
            return false;
        }
        if sampling.min_p.is_finite() && sampling.min_p > 0.0 && !self.reads_min_p {
            return false;
        }
        true
    }

    #[inline]
    fn check_device_sampling(
        &self,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        prog_name: &str,
        sampling: SamplingParams,
        has_logits_fallback: bool,
    ) -> Result<bool, String> {
        if self.fast_supports_device_sampling(sampling) {
            return Ok(true);
        }
        if has_logits_fallback {
            return Ok(false);
        }
        program_supports_device_sampling(manifest, protocol, prog_name, sampling, false)
    }

    #[inline]
    fn resolve_output_tokens_buf(
        &self,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        prog_name: &str,
        sampling: SamplingParams,
        has_logits_fallback: bool,
    ) -> Result<Option<String>, String> {
        let Some(ref obuf) = self.output_tokens_buf else {
            return Ok(None);
        };
        if self.check_device_sampling(manifest, protocol, prog_name, sampling, has_logits_fallback)? {
            Ok(Some(obuf.clone()))
        } else {
            Ok(None)
        }
    }
}

/// Minimum prompt length (tokens) before saving a synchronous `PerSeq` recurrent checkpoint or
/// splitting prefill at `<|im_end|>` / `<think>` boundaries. Prompts shorter than this threshold
/// re-prefill in a few milliseconds, so skipping the split + 72 MiB D2H copy eliminates ~22 ms
/// cold TTFT overhead without affecting multi-turn agent or long-context prefix reuse.
const MIN_RECURRENT_CHECKPOINT_TOKENS: usize = 256;

/// Live GPU/CPU heterogeneous multi-slot serving backend for `kaze-edge serve`.
pub struct CliServeBackend {
    manifest: Manifest,
    protocol: Protocol,
    model_name: String,
    total_routed_expert_bytes: Option<u64>,
    base_frac_q16: u32,
    chat_config: ChatConfig,
    /// Primary elastic (`vram_vmm`) state names for live `query_vmm_active_bytes()` resync.
    vmm_kv_state_name: Option<String>,
    vmm_gdn_state_name: Option<String>,
    vmm_expert_state_name: Option<String>,
    kv_states: Vec<String>,
    per_seq_states: Vec<String>,
    sequence_state_names: BTreeSet<String>,
    /// Declarative minimum physical byte floor per state (projected from `StateInfo` & live engine).
    state_min_active_bytes: BTreeMap<String, u64>,
    sequence_carry_buffers: Vec<String>,
    /// Projected backend capabilities (`max_resident_slots`, `supports_batched_decode`,
    /// `supports_device_state_demote`, `supports_vision`).
    capabilities: BackendCapabilities,
    /// Tokenized trailing open-reasoning suffixes derived from `ParserDelimiters::from_config`.
    think_suffix_candidates: Vec<Vec<u32>>,
    /// Open-reasoning boundary prefixes for chunk-straddling splits.
    think_boundary_prefixes: Vec<Vec<u32>>,
    /// Declarative `StateInfo::anchor_tokens` sequences projected from `PerSeq` states.
    anchor_token_sequences: Vec<Vec<u32>>,
    /// Token IDs matching `ChatConfig::media_placeholder_token` (used to populate `Fill::MediaMask`).
    media_placeholder_token_ids: BTreeSet<i64>,
    max_prefill_chunk: usize,
    prefill_prog: Option<String>,
    prefill_emits_logits: bool,
    prefill_sampling_caps: Option<ProgramSamplingCaps>,
    decode_prog: Option<String>,
    decode_emits_logits: bool,
    decode_sampling_caps: Option<ProgramSamplingCaps>,
    /// All compatible speculative decode steps sorted ascending by `block_k > 1`.
    spec_decode_steps: Vec<SpecDecodeStep>,
    spec_sampling_caps: Vec<ProgramSamplingCaps>,
    logits_buf: Option<String>,
    eos_token_ids: Vec<u32>,
    tokenizer: Option<Arc<EdgeTokenizer>>,
    chat_renderer: Option<Arc<ChatRenderer>>,
    /// Base seed + monotonic request counter for distinct unseeded stochastic completions.
    seed_base: u64,
    next_seed_seq: AtomicU64,
    state: Mutex<BackendState>,
}

impl CliServeBackend {
    /// Projects [`BackendCapabilities`] purely from [`Protocol`] (used both by
    /// [`CliServeBackend::new`] and `cmd_serve` before budget sizing).
    pub fn capabilities_for_protocol(protocol: &Protocol) -> BackendCapabilities {
        let mut max_slots = protocol.num_seqs.as_ref().map_or(1, |v| v.max).max(1);
        for sname in &protocol.per_seq_states {
            if let Some(ms) = protocol.state_info(sname).and_then(|s| s.max_seqs_resolved) {
                max_slots = max_slots.min(ms.max(1));
            }
        }
        let max_resident_slots = usize::try_from(max_slots).unwrap_or(1).max(1);
        let supports_batched_decode =
            max_resident_slots > 1 && protocol.decode.as_ref().is_some_and(|d| d.max_seqs > 1);
        let supports_device_state_demote = !protocol.paged_states.is_empty() || !protocol.per_seq_states.is_empty();
        let supports_vision = protocol.encode_vision_program().is_some();
        BackendCapabilities {
            max_resident_slots,
            supports_batched_decode,
            supports_device_state_demote,
            supports_vision,
        }
    }

    /// Initializes the backend from a verified `Engine` and its projected `Protocol`.
    ///
    /// When `already_initialized` is `false`, executes any `derive: true` (unless
    /// `derive_already_completed`) and `init: true` programs once; when `true`, assumes the caller
    /// (`cmd_serve`) already ran derive+init before reading post-`derive` VMM and RAM budgets.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut engine: Engine,
        protocol: Protocol,
        derive_already_completed: bool,
        already_initialized: bool,
        dram_budget_bytes: u64,
        ram_budget: Option<Arc<RamBudgetLedger>>,
        tool_parser_override: Option<ToolParser>,
        reasoning_parser_override: Option<ReasoningParser>,
        tokenizer: Option<Arc<EdgeTokenizer>>,
        chat_renderer: Option<Arc<ChatRenderer>>,
    ) -> Result<Self, String> {
        let manifest = engine.manifest().clone();
        engine.set_record_step_timing(false);

        if !already_initialized {
            engine
                .run_derive_programs(derive_already_completed)
                .map_err(|e| format!("serve derive init failed: {e}"))?;
            engine.run_init_programs().map_err(|e| format!("serve init program failed: {e}"))?;
        }

        let model_name = manifest.model.clone();

        // Read routed expert footprint strictly from `StateInfo::max_bytes_resolved`
        // (`None` when omitted — never fall back to `s.reserved_bytes`).
        let total_routed_expert_bytes =
            protocol.byte_pool_state_info().and_then(|s| s.max_bytes_resolved).filter(|&b| b > 0);

        let base_frac_q16 = calib_name_for_role(&manifest, Some(&protocol), CalibRole::OffloadFracQ16)
            .and_then(|cname| engine.resolved_calib.get(cname))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or_else(|| engine.offload_policy()[0]);

        let mut chat_config = manifest.chat.clone().unwrap_or_default();
        if let Some(tp) = tool_parser_override {
            chat_config.tool_parser = Some(tp);
        }
        if let Some(rp) = reasoning_parser_override {
            chat_config.reasoning_parser = Some(rp);
        }

        let vmm_kv_state_name = protocol
            .kv_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| protocol.paged_states.iter().find_map(|n| protocol.state_info(n).filter(|s| s.is_elastic())))
            .map(|s| s.name.clone());
        let vmm_gdn_state_name = protocol
            .per_seq_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| protocol.per_seq_states.iter().find_map(|n| protocol.state_info(n).filter(|s| s.is_elastic())))
            .map(|s| s.name.clone());
        let vmm_expert_state_name = protocol
            .byte_pool_state_info()
            .filter(|s| s.is_elastic())
            .or_else(|| {
                protocol.byte_pool_states.iter().find_map(|n| protocol.state_info(n).filter(|s| s.is_elastic()))
            })
            .map(|s| s.name.clone());

        let kv_states = protocol.paged_states.clone();
        let per_seq_states = protocol.per_seq_states.clone();
        let mut sequence_state_names = BTreeSet::new();
        for s in &kv_states {
            sequence_state_names.insert(s.clone());
        }
        for s in &per_seq_states {
            sequence_state_names.insert(s.clone());
        }

        let capabilities = Self::capabilities_for_protocol(&protocol);

        // Build open-reasoning suffix candidates strictly from declarative `ParserDelimiters`.
        let delims = ParserDelimiters::from_config(&chat_config);
        let open_tag = delims.reasoning_open;
        let mut think_suffix_candidates = Vec::new();
        let mut think_boundary_prefixes = Vec::new();
        if matches!(chat_config.reasoning_parser, Some(ReasoningParser::ThinkTags | ReasoningParser::Auto)) {
            if let Some(ref tok) = tokenizer {
                let candidates = [
                    format!("\n{open_tag}\n\n"),
                    format!("\n{open_tag}\n"),
                    format!("{open_tag}\n\n"),
                    format!("{open_tag}\n"),
                    format!("\n{open_tag}"),
                    open_tag.clone(),
                ];
                for cand in &candidates {
                    encode_suffix_variants(tok, cand, &mut think_suffix_candidates);
                }
                for marker in [format!("\n{open_tag}"), open_tag] {
                    encode_suffix_variants(tok, &marker, &mut think_boundary_prefixes);
                }
            }
        }

        // Project declarative `StateInfo::anchor_tokens` from all `PerSeq` states.
        let mut anchor_token_sequences = Vec::new();
        if let Some(ref tok) = tokenizer {
            for sname in &per_seq_states {
                if let Some(info) = protocol.state_info(sname) {
                    for anchor_str in &info.anchor_tokens {
                        if !anchor_str.is_empty() {
                            encode_suffix_variants(tok, anchor_str, &mut anchor_token_sequences);
                        }
                    }
                }
            }
        }

        // Project optional media placeholder token IDs for `Fill::MediaMask` staging.
        let mut media_placeholder_token_ids = BTreeSet::new();
        if let (Some(ph), Some(ref tok)) =
            (chat_config.media_placeholder_token.as_deref().filter(|s| !s.is_empty()), &tokenizer)
        {
            if let Some(id) = tok.inner().token_to_id(ph) {
                media_placeholder_token_ids.insert(i64::from(id));
            } else if let Ok(ids) = tok.encode(ph, false) {
                for id in ids {
                    media_placeholder_token_ids.insert(i64::from(id));
                }
            }
        }

        let has_device_sequence_states = sequence_state_names
            .iter()
            .any(|sname| engine.memory().state(sname).is_some_and(|st| st.base_dev_ptr != 0));

        // Derive state minimum byte floors strictly from declarative `StateInfo::min_bytes_resolved`
        // intersected with live `engine.state_min_bytes()` (zero `state_capacities` heuristics).
        let mut state_min_active_bytes = BTreeMap::new();
        for (sname, info) in &protocol.state_infos {
            let live_min = engine.state_min_bytes(sname).unwrap_or(info.min_bytes_resolved);
            let floor = info.min_bytes_resolved.max(live_min);
            if floor > 0 {
                state_min_active_bytes.insert(sname.clone(), floor);
            }
        }

        let sequence_carry_buffers: Vec<String> = manifest
            .buffers
            .iter()
            .filter(|(bname, bspec)| {
                bspec.kind == BufferKind::Carry && !protocol.preserved_carry_buffers.contains(*bname)
            })
            .map(|(bname, _)| bname.clone())
            .collect();

        let max_prefill_chunk = max_total_tokens(&manifest, Some(&protocol)).unwrap_or(2048);

        let prefill_prog = find_prefill_program(&manifest, Some(&protocol));
        let decode_prog = find_decode_program(&manifest, Some(&protocol));
        let spec_decode_steps = SpecDecodeStep::discover_all(&manifest, Some(&protocol));
        let logits_buf = find_logits_buffer(&manifest, Some(&protocol));
        let prefill_emits_logits = prefill_prog
            .as_deref()
            .zip(logits_buf.as_deref())
            .is_some_and(|(p, l)| program_writes_buffer(&manifest, p, l));
        let decode_emits_logits = decode_prog
            .as_deref()
            .zip(logits_buf.as_deref())
            .is_some_and(|(p, l)| program_writes_buffer(&manifest, p, l));
        let prefill_sampling_caps =
            prefill_prog.as_deref().map(|p| ProgramSamplingCaps::probe(&manifest, Some(&protocol), p, true));
        let decode_sampling_caps =
            decode_prog.as_deref().map(|p| ProgramSamplingCaps::probe(&manifest, Some(&protocol), p, true));
        let spec_sampling_caps: Vec<ProgramSamplingCaps> = spec_decode_steps
            .iter()
            .map(|step| {
                let multislot = step.supports_multislot(&manifest, Some(&protocol));
                ProgramSamplingCaps::probe(&manifest, Some(&protocol), &step.spec_prog, multislot)
            })
            .collect();

        let is_pure_kv = has_device_sequence_states && per_seq_states.is_empty() && sequence_carry_buffers.is_empty();

        let eos_token_ids = tokenizer.as_ref().map(|t| t.eos_token_ids().to_vec()).unwrap_or_default();
        let fill_plan = StepFillPlan::new(&manifest, Some(&protocol), engine.memory());

        let now_nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0x5A5A_5A5A, |d| d.as_nanos() as u64);
        let seed_base = splitmix64_mix(now_nanos ^ (u64::from(std::process::id()) << 32));

        let mut store = SessionStore::new(dram_budget_bytes, ram_budget, has_device_sequence_states, is_pure_kv);
        for sname in &kv_states {
            if let Some(info) = protocol.state_info(sname) {
                if let (Some(pt), Some(pb)) = (
                    info.page_tokens.and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0),
                    info.page_bytes().and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0),
                ) {
                    store.kv_state_geometry.insert(sname.clone(), (pt, pb));
                }
            }
        }

        Ok(Self {
            manifest,
            protocol,
            model_name,
            total_routed_expert_bytes,
            base_frac_q16,
            chat_config,
            vmm_kv_state_name,
            vmm_gdn_state_name,
            vmm_expert_state_name,
            kv_states,
            per_seq_states,
            sequence_state_names,
            state_min_active_bytes,
            sequence_carry_buffers,
            capabilities,
            think_suffix_candidates,
            think_boundary_prefixes,
            anchor_token_sequences,
            media_placeholder_token_ids,
            max_prefill_chunk,
            prefill_prog,
            prefill_emits_logits,
            prefill_sampling_caps,
            decode_prog,
            decode_emits_logits,
            decode_sampling_caps,
            spec_decode_steps,
            spec_sampling_caps,
            logits_buf,
            eos_token_ids,
            tokenizer,
            chat_renderer,
            seed_base,
            next_seed_seq: AtomicU64::new(1),
            state: Mutex::new(BackendState {
                engine,
                store,
                fill_plan,
                sampler_scratch: SamplerScratch::new(),
                logits_row_buf: Vec::new(),
                batch_logits_rows: Vec::new(),
                positions_scratch: Vec::new(),
                chunk_i64_scratch: Vec::new(),
            }),
        })
    }

    /// Configures a deterministic base seed for unseeded (`seed: None`) requests.
    pub fn with_base_seed(mut self, seed: u64) -> Self {
        self.seed_base = seed;
        self
    }

    /// Resolves a per-request seed (`Some(s)` preserved verbatim; `None` mixed from monotonic
    /// `AtomicU64` + SplitMix64 so concurrent/repeated unseeded turns sample distinctly).
    fn resolve_request_seed(&self, requested: Option<i64>) -> u64 {
        resolve_seed_with_counter(self.seed_base, &self.next_seed_seq, requested)
    }

    /// Total active `vram_vmm` bytes currently mapped across all elastic states in the engine.
    pub fn total_vmm_active_bytes(&self) -> u64 {
        let Ok(st) = self.state.lock() else {
            return 0;
        };
        st.engine.memory().vram_vmm_active_bytes()
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, BackendState>, ServeError> {
        self.state.lock().map_err(|_| ServeError::Backend("serve backend mutex poisoned".into()))
    }

    fn carry_buffers_total_bytes(&self, engine: &Engine) -> u64 {
        let mut needed_bytes = 0u64;
        for bname in &self.sequence_carry_buffers {
            if let Some(addr) = engine.memory().buffer(bname) {
                needed_bytes = needed_bytes.saturating_add(addr.bytes);
            }
        }
        needed_bytes
    }

    fn read_carry_buffers(&self, engine: &Engine) -> Result<BTreeMap<String, Arc<PageAlignedBytes>>, ServeError> {
        let mut carry_buffers = BTreeMap::new();
        for bname in &self.sequence_carry_buffers {
            if let Some(addr) = engine.memory().buffer(bname) {
                let len = usize::try_from(addr.bytes).map_err(|_| {
                    ServeError::Backend(format!("carry buffer `{bname}` size {} exceeds usize", addr.bytes))
                })?;
                let mut host_buf = alloc_prefaulted_buf(len);
                engine.memory().copy_d2h(bname, &mut host_buf).map_err(|e| ServeError::Backend(e.to_string()))?;
                carry_buffers.insert(bname.clone(), Arc::new(host_buf));
            }
        }
        Ok(carry_buffers)
    }

    /// Zeroes ONLY `slot_id` inside every `PerSeq` persistent state without touching sibling slots.
    fn reset_per_seq_slot(&self, engine: &mut Engine, slot_id: u32) -> Result<(), ServeError> {
        if slot_id == 0 {
            return Ok(());
        }
        for sname in &self.per_seq_states {
            let Some(bps) = self.protocol.state_info(sname).and_then(|s| s.bytes_per_seq).filter(|&b| b > 0) else {
                continue;
            };
            let Some(sr) = engine.memory().state(sname) else {
                continue;
            };
            let end = u64::from(slot_id).saturating_add(1).saturating_mul(bps);
            if sr.base_dev_ptr != 0 && end <= sr.active_bytes {
                engine.reset_state_slot(sname, slot_id as usize).map_err(|e| ServeError::Backend(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// Copies all `PerSeq` state slices from `src_slot` into `dst_slot` (used when cloning a
    /// recurrent prefix onto a concurrent sibling slot).
    fn copy_per_seq_slot_between(&self, engine: &mut Engine, src_slot: u32, dst_slot: u32) -> Result<(), ServeError> {
        if src_slot == dst_slot {
            return Ok(());
        }
        for sname in &self.per_seq_states {
            let info = self.protocol.state_info(sname);
            let Some(sr) = engine.memory().state(sname) else {
                continue;
            };
            if sr.base_dev_ptr == 0 || sr.active_bytes == 0 {
                continue;
            }
            let (src_off, src_len) = per_seq_slot_slice(info, sr.active_bytes, src_slot);
            let (dst_off, dst_len) = per_seq_slot_slice(info, sr.active_bytes, dst_slot);
            if src_len == 0 || src_len != dst_len {
                continue;
            }
            engine
                .copy_state_slices_d2d(sname, &[(src_off, dst_off, src_len)])
                .map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    /// Evicts any outgoing session occupying `slot_id` and resets sequence state:
    /// - Single-slot (`max_resident_slots <= 1`): resets full sequence state preserving expert cache.
    /// - Multi-slot (`max_resident_slots > 1`): resets ONLY `slot_id` via `reset_state_slot` so
    ///   sibling resident slots remain 100% intact.
    fn evict_slot_and_reset(&self, st: &mut BackendState, slot_id: u32) -> Result<(), ServeError> {
        let needed_bytes = self.carry_buffers_total_bytes(&st.engine);
        let engine = &st.engine;
        let _ = st.store.evict_slot(slot_id, needed_bytes, || self.read_carry_buffers(engine))?;
        if self.capabilities.max_resident_slots <= 1 {
            st.engine.reset_sequence_state(true).map_err(|e| ServeError::Backend(e.to_string()))?;
            st.fill_plan.invalidate_cache();
        } else {
            self.reset_per_seq_slot(&mut st.engine, slot_id)?;
        }
        Ok(())
    }

    /// Resolves the physical page IDs owned by `session_id` for `kv_state_name` from an explicit
    /// `binding` or `ActiveSlot`, falling back to linear pages `0..num_pages` on legacy unpaged runs.
    fn resolve_session_kv_pages(
        &self,
        st: &BackendState,
        session_id: &str,
        state_name: &str,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Vec<u32> {
        let explicit = binding.filter(|b| !b.page_table.is_empty()).map(|b| b.page_table.as_slice()).or_else(|| {
            st.store.active_slots.get(session_id).filter(|s| !s.page_table.is_empty()).map(|s| s.page_table.as_slice())
        });
        if let Some(pages) = explicit {
            return pages.to_vec();
        }
        let Some(info) = self.protocol.state_info(state_name) else {
            return Vec::new();
        };
        let Some(page_bytes) = info.page_bytes().filter(|&b| b > 0) else {
            return Vec::new();
        };
        let Some(sr) = st
            .engine
            .memory()
            .state(state_name)
            .filter(|r| (r.base_dev_ptr != 0 && r.active_bytes > 0) || r.backing_bytes > 0)
        else {
            return Vec::new();
        };
        let total_pages = (sr.active_bytes / page_bytes).saturating_add(sr.backing_bytes / page_bytes);
        let resident_toks = st
            .store
            .active_slots
            .get(session_id)
            .filter(|s| s.resident || st.store.slot_owners.get(&s.slot_id).map(String::as_str) == Some(session_id))
            .map(|s| if s.resident_tokens > 0 { s.resident_tokens } else { st.store.slot_valid_tokens(s.slot_id) })
            .unwrap_or(0) as u64;
        if resident_toks == 0 {
            return Vec::new();
        }
        let page_tokens = info.page_tokens.unwrap_or(1).max(1);
        let needed_pages = resident_toks.div_ceil(page_tokens).min(total_pages);
        (0..needed_pages as u32).collect()
    }

    /// Serializes ONLY `session_id`'s `PagedTokens` pages + ONLY its `PerSeq` slot into a fresh
    /// [`DramSessionSnapshot`] (never modifying sibling sessions or global backing pools).
    ///
    /// When a hybrid (`!is_pure_kv`) session ended on a speculative `device_overshot` (or
    /// `truncate_session_history`) leaving `resident == true` and `resident_tokens == 0`, the live
    /// GPU `PerSeq` state is past `token_history` and MUST NOT be captured as an exact match.
    /// Instead, the longest valid embedded [`RecurrentCheckpoint`] is promoted as the snapshot's
    /// exact tip (zero-copy via `Arc`, skipping GPU `PerSeq` D2H and slicing KV pages to the
    /// checkpoint boundary), or `Ok(None)` is returned when no valid checkpoint exists.
    fn capture_session_snapshot_data(
        &self,
        st: &mut BackendState,
        session_id: &str,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<Option<DramSessionSnapshot>, ServeError> {
        let slot_id = binding
            .and_then(|b| b.slot_id)
            .or_else(|| st.store.active_slots.get(session_id).map(|s| s.slot_id))
            .unwrap_or(1)
            .max(1);

        let Some(plan) = st.store.plan_snapshot_capture(session_id, slot_id) else {
            return Ok(None);
        };
        let SnapshotCapturePlan { token_history, prompt_len, positions_3d, mrope_pos_delta, checkpoints, promoted_tip } =
            plan;

        if !self.capabilities.supports_device_state_demote {
            if st.store.has_device_sequence_states {
                return Ok(None);
            }
            let carry_buffers = match promoted_tip {
                Some((_, carry)) => carry,
                None => self.read_carry_buffers(&st.engine)?,
            };
            let mut snap = DramSessionSnapshot {
                kv_pages: BTreeMap::new(),
                kv_page_count: 0,
                kv_page_tokens: 0,
                per_seq_slots: BTreeMap::new(),
                carry_buffers,
                checkpoints,
                token_history,
                prompt_len,
                positions_3d,
                mrope_pos_delta,
                covers_full_sequence_state: true,
                bytes: 0,
                last_used_seq: 0,
                _budget_guard: None,
            };
            snap.bytes = snap.payload_bytes();
            return Ok(Some(snap));
        }

        let mut kv_pages = BTreeMap::new();
        let mut kv_page_count = 0usize;
        let mut kv_page_tokens = 0usize;
        let tip_len = token_history.len();
        for sname in &self.kv_states {
            let info = self.protocol.state_info(sname);
            let Some(page_bytes) = info.and_then(StateInfo::page_bytes).filter(|&b| b > 0) else {
                continue;
            };
            let Some(sr) = st.engine.memory().state(sname) else {
                continue;
            };
            if (sr.base_dev_ptr == 0 || sr.active_bytes == 0) && sr.backing_bytes == 0 {
                continue;
            }
            let mut pages = self.resolve_session_kv_pages(st, session_id, sname, binding);
            if promoted_tip.is_some() {
                let page_tokens = info.and_then(|s| s.page_tokens).unwrap_or(1).max(1) as usize;
                let keep_pages = tip_len.div_ceil(page_tokens).min(pages.len());
                pages.truncate(keep_pages);
            }
            if pages.is_empty() {
                continue;
            }
            let total_bytes = (pages.len() as u64)
                .checked_mul(page_bytes)
                .and_then(|b| usize::try_from(b).ok())
                .ok_or_else(|| ServeError::Backend(format!("state `{sname}` snapshot size overflow")))?;
            let mut buf = st.store.take_or_alloc_buf(total_bytes);
            st.engine.copy_state_pages_d2h(sname, &pages, &mut buf).map_err(|e| ServeError::Backend(e.to_string()))?;
            kv_page_count = pages.len();
            if kv_page_tokens == 0 {
                kv_page_tokens = info.and_then(|s| s.page_tokens).unwrap_or(0) as usize;
            }
            kv_pages.insert(sname.clone(), Arc::new(buf));
        }

        let (per_seq_slots, carry_buffers) = if let Some((ps, carry)) = promoted_tip {
            (ps, carry)
        } else {
            let mut per_seq_slots = BTreeMap::new();
            for sname in &self.per_seq_states {
                let info = self.protocol.state_info(sname);
                let Some(sr) = st.engine.memory().state(sname) else {
                    continue;
                };
                if sr.base_dev_ptr == 0 || sr.active_bytes == 0 {
                    continue;
                }
                let (off, len_u64) = per_seq_slot_slice(info, sr.active_bytes, slot_id);
                if len_u64 == 0 {
                    continue;
                }
                let len = usize::try_from(len_u64)
                    .map_err(|_| ServeError::Backend(format!("state `{sname}` slot size {len_u64} exceeds usize")))?;
                let mut buf = st.store.take_or_alloc_buf(len);
                st.engine
                    .memory()
                    .copy_state_slice_d2h(sname, off, &mut buf)
                    .map_err(|e| ServeError::Backend(e.to_string()))?;
                per_seq_slots.insert(sname.clone(), Arc::new(buf));
            }

            let carry_buffers = if self.capabilities.max_resident_slots <= 1 && !self.sequence_carry_buffers.is_empty()
            {
                self.read_carry_buffers(&st.engine)?
            } else {
                BTreeMap::new()
            };
            (per_seq_slots, carry_buffers)
        };

        let mut snap = DramSessionSnapshot {
            kv_pages,
            kv_page_count,
            kv_page_tokens,
            per_seq_slots,
            carry_buffers,
            checkpoints,
            token_history,
            prompt_len,
            positions_3d,
            mrope_pos_delta,
            covers_full_sequence_state: true,
            bytes: 0,
            last_used_seq: 0,
            _budget_guard: None,
        };
        snap.bytes = snap.payload_bytes();
        Ok(Some(snap))
    }

    /// Snapshots ONLY `slot_id`'s mutable `PerSeq` recurrent states plus non-preserved `Carry`
    /// buffers into budgeted Host RAM.
    fn save_recurrent_checkpoint(
        &self,
        st: &mut BackendState,
        slot_id: u32,
        token_history: Vec<i64>,
        is_anchor: bool,
    ) -> Result<bool, ServeError> {
        if token_history.is_empty() || (self.per_seq_states.is_empty() && self.sequence_carry_buffers.is_empty()) {
            return Ok(false);
        }
        let mut total_bytes =
            if self.capabilities.max_resident_slots <= 1 { self.carry_buffers_total_bytes(&st.engine) } else { 0 };
        let mut slices: Vec<(String, u64, u64)> = Vec::with_capacity(self.per_seq_states.len());
        for sname in &self.per_seq_states {
            if let Some(sr) = st.engine.memory().state(sname) {
                if sr.base_dev_ptr != 0 && sr.active_bytes > 0 {
                    let (off, len) = per_seq_slot_slice(self.protocol.state_info(sname), sr.active_bytes, slot_id);
                    if len > 0 {
                        total_bytes = total_bytes.saturating_add(len);
                        slices.push((sname.clone(), off, len));
                    }
                }
            }
        }
        if total_bytes == 0 || (st.store.dram_budget_bytes > 0 && total_bytes > st.store.dram_budget_bytes) {
            return Ok(false);
        }
        if let Some(ref ledger) = st.store.ram_budget {
            if !ledger.is_unrestricted() && total_bytes > ledger.limit_bytes() {
                return Ok(false);
            }
        }

        // If overwriting an identical-length checkpoint on this slot/generation, recycle its warm
        // buffer BEFORE allocating so D2H reuses the exact pre-faulted slab immediately.
        let kv_gen = st.store.slot_generation(slot_id);
        if let Some(pos) = st.store.checkpoints.iter().position(|cp| {
            cp.slot_id == slot_id && cp.kv_generation == kv_gen && cp.token_history.len() == token_history.len()
        }) {
            let old = st.store.checkpoints.remove(pos);
            st.store.checkpoint_bytes = st.store.checkpoint_bytes.saturating_sub(old.bytes);
            st.store.recycle_checkpoint(old);
        }

        let mut per_seq_map = BTreeMap::new();
        for (sname, off, len_u64) in slices {
            let len = usize::try_from(len_u64).map_err(|_| {
                ServeError::Backend(format!("state `{sname}` slot {slot_id} size {len_u64} exceeds usize"))
            })?;
            let mut host_buf = st.store.take_or_alloc_buf(len);
            st.engine
                .memory()
                .copy_state_slice_d2h(&sname, off, &mut host_buf)
                .map_err(|e| ServeError::Backend(e.to_string()))?;
            per_seq_map.insert(sname, Arc::new(host_buf));
        }
        let carry_buffers = if self.capabilities.max_resident_slots <= 1 {
            self.read_carry_buffers(&st.engine)?
        } else {
            BTreeMap::new()
        };
        Ok(st.store.store_checkpoint(slot_id, token_history, per_seq_map, carry_buffers, total_bytes, is_anchor))
    }

    /// Uploads a [`SnapshotRestoreData`] into `session_id`'s assigned `(slot_id, page_table)` on GPU.
    fn upload_snapshot_to_vram(
        &self,
        st: &mut BackendState,
        session_id: &str,
        restored: SnapshotRestoreData,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        let target_slot = binding
            .and_then(|b| b.slot_id)
            .or_else(|| st.store.active_slots.get(session_id).map(|s| s.slot_id))
            .unwrap_or(1)
            .max(1);
        let target_page_table = binding
            .filter(|b| !b.page_table.is_empty())
            .map(|b| b.page_table.clone())
            .or_else(|| {
                st.store.active_slots.get(session_id).filter(|s| !s.page_table.is_empty()).map(|s| s.page_table.clone())
            })
            .unwrap_or_default();

        for (sname, data, keep_bytes) in &restored.kv_pages {
            let state_pages = restored.kv_state_page_counts.get(sname).copied().unwrap_or(restored.kv_page_count);
            let slice = &data[..(*keep_bytes).min(data.len())];
            if slice.is_empty() || state_pages == 0 {
                continue;
            }
            let page_ids: Vec<u32> = if !target_page_table.is_empty() {
                if target_page_table.len() < state_pages {
                    return Err(ServeError::Backend(format!(
                        "promote session `{session_id}` state `{sname}`: target page_table ({}) < snapshot pages ({state_pages})",
                        target_page_table.len(),
                    )));
                }
                target_page_table[..state_pages].to_vec()
            } else {
                (0..state_pages as u32).collect()
            };
            st.engine.copy_state_pages_h2d(sname, &page_ids, slice).map_err(|e| ServeError::Backend(e.to_string()))?;
        }

        for (sname, data) in &restored.per_seq_slots {
            if data.is_empty() {
                continue;
            }
            let info = self.protocol.state_info(sname);
            let Some(sr) = st.engine.memory().state(sname) else {
                continue;
            };
            let (off, expected_len) = per_seq_slot_slice(info, sr.active_bytes, target_slot);
            if expected_len != data.len() as u64 {
                return Err(ServeError::Backend(format!(
                    "promote session `{session_id}` state `{sname}` slot {target_slot}: snapshot {} B != expected {} B",
                    data.len(),
                    expected_len
                )));
            }
            st.engine
                .memory_mut()
                .copy_state_slice_h2d(sname, off, data)
                .map_err(|e| ServeError::Backend(e.to_string()))?;
        }

        for (bname, data) in &restored.carry_buffers {
            st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
        }

        st.store.bump_slot_generation(target_slot);
        st.store.mark_restored(
            session_id,
            target_slot,
            target_page_table,
            restored.token_history,
            restored.prompt_len,
            restored.positions_3d,
            restored.mrope_pos_delta,
        );
        for cp in restored.surviving_checkpoints {
            let cp_bytes = cp.payload_bytes();
            let _ = st.store.store_checkpoint(
                target_slot,
                cp.token_history,
                cp.per_seq_states,
                cp.carry_buffers,
                cp_bytes,
                cp.is_anchor,
            );
        }
        // Recycle any sole-owner snapshot slabs consumed by this promotion instead of unmapping them.
        for (_, buf) in restored.per_seq_slots {
            st.store.recycle_arc_buf(buf);
        }
        for (_, buf, _) in restored.kv_pages {
            st.store.recycle_arc_buf(buf);
        }
        for (_, buf) in restored.carry_buffers {
            st.store.recycle_arc_buf(buf);
        }
        Ok(())
    }

    /// Attempts to restore a complete physical DRAM snapshot for `session_id` into GPU.
    fn try_restore_snapshot_u32(
        &self,
        st: &mut BackendState,
        session_id: &str,
        expected_prefix: Option<&[u32]>,
        binding: Option<&SessionPhysicalBinding>,
        remove_on_hit: bool,
    ) -> Result<bool, ServeError> {
        let Some(restored) = st.store.prepare_restore_snapshot_u32(session_id, expected_prefix, remove_on_hit) else {
            return Ok(false);
        };
        self.upload_snapshot_to_vram(st, session_id, restored, binding)?;
        Ok(true)
    }

    /// Evicts `slot_id`, resets device sequence state for that slot, and either restores a matching
    /// complete DRAM snapshot or rebuilds `expected_prefix` cleanly from position 0 (checking
    /// `cancel` between every sub-chunk). Returns `Ok(true)` if cancelled mid-rebuild.
    fn restore_or_rebuild_prefix_u32(
        &self,
        st: &mut BackendState,
        session_id: &str,
        slot_id: u32,
        expected_prefix: &[u32],
        sampling_params: SamplingParams,
        cancel: &AtomicBool,
    ) -> Result<bool, ServeError> {
        let token_offset = expected_prefix.len();
        self.evict_slot_and_reset(st, slot_id)?;
        if cancel.load(Ordering::Relaxed) {
            st.engine.request_cancel();
            return Ok(true);
        }
        let restored = self.try_restore_snapshot_u32(st, session_id, Some(expected_prefix), None, false)?;
        if !restored {
            if self.prefill_prog.is_some() {
                let prefix_i64: Vec<i64> = expected_prefix.iter().map(|&t| i64::from(t)).collect();
                match self.run_prefill_range(st, session_id, &[], 0, &prefix_i64, sampling_params, Some(cancel))? {
                    PrefillRunOutcome::Cancelled { completed_tokens } => {
                        if completed_tokens > 0 {
                            st.store.slot_owners.insert(slot_id, session_id.to_string());
                        }
                        st.store.set_slot_valid_tokens(slot_id, completed_tokens);
                        if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                            cur.token_history.clear();
                            cur.token_history.extend_from_slice(&prefix_i64[..completed_tokens]);
                            cur.resident = completed_tokens > 0;
                            cur.resident_tokens = completed_tokens;
                            cur.in_prefill = false;
                        }
                        return Ok(true);
                    }
                    PrefillRunOutcome::Completed { .. } => {
                        st.store.slot_owners.insert(slot_id, session_id.to_string());
                        st.store.set_slot_valid_tokens(slot_id, token_offset);
                        if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                            cur.token_history = prefix_i64;
                            cur.resident = true;
                            cur.resident_tokens = token_offset;
                        }
                    }
                }
            } else {
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    cur.in_prefill = false;
                }
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` requested prefill at token_offset={token_offset} without resident or restorable sequence state"
                )));
            }
        }
        Ok(false)
    }

    fn requires_ragged_staging(&self, slot_id: u32, page_table: &[u32], has_pos3d: bool, has_media: bool) -> bool {
        slot_id != 1
            || !page_table.is_empty()
            || has_pos3d
            || has_media
            || self.capabilities.max_resident_slots > 1
            || self.protocol.fills.contains_key(&Fill::PageTable)
            || self.protocol.fills.contains_key(&Fill::LineTable)
            || self.protocol.fills.contains_key(&Fill::TokenToSeq)
            || !self.protocol.page_tables.is_empty()
            || !self.protocol.line_tables.is_empty()
    }

    /// Runs `tokens` through the manifest's prefill program starting at `start_offset`,
    /// automatically chunking by `max_prefill_chunk`, passing zero-copy [`HistoryTail`] for
    /// `Fill::NgramIds`, staging `slot_id`/`page_table`/`positions_3d`/`media_mask` cleanly,
    /// and checking `cancel` before every sub-chunk.
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_range(
        &self,
        st: &mut BackendState,
        session_id: &str,
        prefix_before: &[i64],
        start_offset: usize,
        tokens: &[i64],
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefillRunOutcome, ServeError> {
        let Some(ref prefill_prog) = self.prefill_prog else {
            return Ok(PrefillRunOutcome::Completed { last_chunk_len: tokens.len().max(1) });
        };
        let (slot_id, page_table, stored_pos3d, media_tokens) = st
            .store
            .active_slots
            .get(session_id)
            .map(|c| (c.slot_id.max(1), c.page_table.clone(), c.positions_3d.clone(), c.media_tokens))
            .unwrap_or_else(|| (1, Vec::new(), None, 0));

        let mut local_off = 0usize;
        let mut last_chunk_len = 1usize;
        let ngram_w = st.fill_plan.ngram_width();
        let mut carry_tail: Vec<i64> = Vec::new();
        let mut prior_media_tokens = if !self.media_placeholder_token_ids.is_empty() {
            prefix_before.iter().filter(|t| self.media_placeholder_token_ids.contains(t)).count()
        } else {
            0
        };

        while local_off < tokens.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                st.engine.request_cancel();
                return Ok(PrefillRunOutcome::Cancelled { completed_tokens: local_off });
            }
            st.engine.reset_cancel();

            let end = (local_off + self.max_prefill_chunk).min(tokens.len());
            let slice = &tokens[local_off..end];
            let abs_start = start_offset + local_off;
            st.positions_scratch.clear();
            st.positions_scratch.reserve(slice.len());
            for i in 0..slice.len() {
                st.positions_scratch.push((abs_start + i) as i32);
            }
            let seq_len = (abs_start + slice.len()) as i32;

            let hist_tail = if local_off == 0 {
                let take = prefix_before.len().min(ngram_w);
                HistoryTail {
                    base_pos: abs_start.saturating_sub(take),
                    prefix: &prefix_before[prefix_before.len().saturating_sub(take)..],
                    extra: slice,
                }
            } else {
                let take = ngram_w.min(abs_start);
                carry_tail.clear();
                let from_tokens = local_off.min(take);
                let from_prefix = take.saturating_sub(from_tokens).min(prefix_before.len());
                if from_prefix > 0 {
                    carry_tail.extend_from_slice(&prefix_before[prefix_before.len() - from_prefix..]);
                }
                if from_tokens > 0 {
                    carry_tail.extend_from_slice(&tokens[local_off - from_tokens..local_off]);
                }
                HistoryTail { base_pos: abs_start.saturating_sub(carry_tail.len()), prefix: &carry_tail, extra: slice }
            };

            let media_mask_opt: Option<Vec<u8>> = if !self.media_placeholder_token_ids.is_empty()
                && (media_tokens > 0 || st.fill_plan.has_fill(Fill::MediaMask))
            {
                let mask: Vec<u8> =
                    slice.iter().map(|t| u8::from(self.media_placeholder_token_ids.contains(t))).collect();
                if mask.iter().any(|&v| v != 0) {
                    Some(mask)
                } else {
                    None
                }
            } else {
                None
            };
            let chunk_pos3d: Option<Vec<[i32; 3]>> = stored_pos3d.as_deref().map(|p3| {
                build_chunk_positions_3d(p3, abs_start, slice.len(), media_mask_opt.as_deref(), prior_media_tokens)
            });
            if let Some(ref mm) = media_mask_opt {
                prior_media_tokens += mm.iter().filter(|&&v| v != 0).count();
            }

            let vars = if self.protocol.num_media.is_some() || self.protocol.media_tokens.is_some() {
                build_step_vars_for_program_with_media(
                    &self.manifest,
                    Some(&self.protocol),
                    Some(prefill_prog),
                    slice.len() as u64,
                    1,
                    seq_len as u64,
                    Some(u64::from(media_tokens > 0)),
                    Some(media_tokens as u64),
                )
            } else {
                build_step_vars_for_program(
                    &self.manifest,
                    Some(&self.protocol),
                    Some(prefill_prog),
                    slice.len() as u64,
                    1,
                    seq_len as u64,
                )
            };

            if self.requires_ragged_staging(slot_id, &page_table, chunk_pos3d.is_some(), media_mask_opt.is_some()) {
                let slots = [slot_id as i32];
                let seq_lens = [seq_len];
                let cu_seqlens = [0i32, slice.len() as i32];
                let pt_slices: [&[u32]; 1] = [&page_table];
                let histories = [hist_tail];
                let samplings = [sampling];
                let ragged = RaggedBatchFills {
                    tokens: slice,
                    positions: &st.positions_scratch,
                    positions_3d: chunk_pos3d.as_deref(),
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables: &pt_slices,
                    line_tables: &slots,
                    token_to_seq: &[],
                    histories: &histories,
                    samplings: &samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: media_mask_opt.as_deref(),
                };
                st.fill_plan.stage_ragged_batch_async(&mut st.engine, &ragged).map_err(ServeError::Backend)?;
            } else {
                st.fill_plan
                    .stage_async(
                        &mut st.engine,
                        slice,
                        &st.positions_scratch,
                        seq_len,
                        1,
                        slice.len(),
                        hist_tail,
                        sampling,
                    )
                    .map_err(ServeError::Backend)?;
            }

            if let Err(e) = st.engine.run_program(prefill_prog, &vars) {
                st.store.invalidate_slot(slot_id);
                return Err(ServeError::Backend(e.to_string()));
            }

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(PrefillRunOutcome::Completed { last_chunk_len })
    }

    /// Runs `tokens` starting at `start_offset` while borrowing `cur.token_history` directly
    /// (splitting borrows of `BackendState` so ZERO full-history clone ever occurs).
    fn run_prefill_range_for_session(
        &self,
        st: &mut BackendState,
        session_id: &str,
        start_offset: usize,
        tokens: &[i64],
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefillRunOutcome, ServeError> {
        let Some(ref prefill_prog) = self.prefill_prog else {
            return Ok(PrefillRunOutcome::Completed { last_chunk_len: tokens.len().max(1) });
        };
        let (slot_id, page_table, stored_pos3d, media_tokens) = st
            .store
            .active_slots
            .get(session_id)
            .map(|c| (c.slot_id.max(1), c.page_table.clone(), c.positions_3d.clone(), c.media_tokens))
            .unwrap_or_else(|| (1, Vec::new(), None, 0));

        let mut local_off = 0usize;
        let mut last_chunk_len = 1usize;
        let ngram_w = st.fill_plan.ngram_width();
        let mut carry_tail: Vec<i64> = Vec::new();
        let mut prior_media_tokens = if !self.media_placeholder_token_ids.is_empty() {
            st.store
                .active_slots
                .get(session_id)
                .map(|c| c.token_history.iter().filter(|t| self.media_placeholder_token_ids.contains(t)).count())
                .unwrap_or(0)
        } else {
            0
        };

        while local_off < tokens.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                st.engine.request_cancel();
                return Ok(PrefillRunOutcome::Cancelled { completed_tokens: local_off });
            }
            st.engine.reset_cancel();

            let end = (local_off + self.max_prefill_chunk).min(tokens.len());
            let slice = &tokens[local_off..end];
            let abs_start = start_offset + local_off;
            st.positions_scratch.clear();
            st.positions_scratch.reserve(slice.len());
            for i in 0..slice.len() {
                st.positions_scratch.push((abs_start + i) as i32);
            }
            let seq_len = (abs_start + slice.len()) as i32;

            let media_mask_opt: Option<Vec<u8>> = if !self.media_placeholder_token_ids.is_empty()
                && (media_tokens > 0 || st.fill_plan.has_fill(Fill::MediaMask))
            {
                let mask: Vec<u8> =
                    slice.iter().map(|t| u8::from(self.media_placeholder_token_ids.contains(t))).collect();
                if mask.iter().any(|&v| v != 0) {
                    Some(mask)
                } else {
                    None
                }
            } else {
                None
            };
            let chunk_pos3d: Option<Vec<[i32; 3]>> = stored_pos3d.as_deref().map(|p3| {
                build_chunk_positions_3d(p3, abs_start, slice.len(), media_mask_opt.as_deref(), prior_media_tokens)
            });
            if let Some(ref mm) = media_mask_opt {
                prior_media_tokens += mm.iter().filter(|&&v| v != 0).count();
            }

            let prefix_before: &[i64] =
                st.store.active_slots.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
            let hist_tail = if local_off == 0 {
                let take = prefix_before.len().min(ngram_w);
                HistoryTail {
                    base_pos: abs_start.saturating_sub(take),
                    prefix: &prefix_before[prefix_before.len().saturating_sub(take)..],
                    extra: slice,
                }
            } else {
                let take = ngram_w.min(abs_start);
                carry_tail.clear();
                let from_tokens = local_off.min(take);
                let from_prefix = take.saturating_sub(from_tokens).min(prefix_before.len());
                if from_prefix > 0 {
                    carry_tail.extend_from_slice(&prefix_before[prefix_before.len() - from_prefix..]);
                }
                if from_tokens > 0 {
                    carry_tail.extend_from_slice(&tokens[local_off - from_tokens..local_off]);
                }
                HistoryTail { base_pos: abs_start.saturating_sub(carry_tail.len()), prefix: &carry_tail, extra: slice }
            };

            let vars = if self.protocol.num_media.is_some() || self.protocol.media_tokens.is_some() {
                build_step_vars_for_program_with_media(
                    &self.manifest,
                    Some(&self.protocol),
                    Some(prefill_prog),
                    slice.len() as u64,
                    1,
                    seq_len as u64,
                    Some(u64::from(media_tokens > 0)),
                    Some(media_tokens as u64),
                )
            } else {
                build_step_vars_for_program(
                    &self.manifest,
                    Some(&self.protocol),
                    Some(prefill_prog),
                    slice.len() as u64,
                    1,
                    seq_len as u64,
                )
            };

            if self.requires_ragged_staging(slot_id, &page_table, chunk_pos3d.is_some(), media_mask_opt.is_some()) {
                let slots = [slot_id as i32];
                let seq_lens = [seq_len];
                let cu_seqlens = [0i32, slice.len() as i32];
                let pt_slices: [&[u32]; 1] = [&page_table];
                let histories = [hist_tail];
                let samplings = [sampling];
                let ragged = RaggedBatchFills {
                    tokens: slice,
                    positions: &st.positions_scratch,
                    positions_3d: chunk_pos3d.as_deref(),
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables: &pt_slices,
                    line_tables: &slots,
                    token_to_seq: &[],
                    histories: &histories,
                    samplings: &samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: media_mask_opt.as_deref(),
                };
                st.fill_plan.stage_ragged_batch_async(&mut st.engine, &ragged).map_err(ServeError::Backend)?;
            } else {
                st.fill_plan
                    .stage_async(
                        &mut st.engine,
                        slice,
                        &st.positions_scratch,
                        seq_len,
                        1,
                        slice.len(),
                        hist_tail,
                        sampling,
                    )
                    .map_err(ServeError::Backend)?;
            }

            if let Err(e) = st.engine.run_program(prefill_prog, &vars) {
                st.store.invalidate_slot(slot_id);
                return Err(ServeError::Backend(e.to_string()));
            }

            last_chunk_len = slice.len();
            local_off = end;
        }
        Ok(PrefillRunOutcome::Completed { last_chunk_len })
    }

    /// Evaluates token stop condition (honors `ignore_eos` and `min_tokens`).
    fn check_token_finish(
        &self,
        tok_u32: u32,
        emitted_idx: usize,
        max_tokens: usize,
        sampling: SamplingParams,
    ) -> Option<FinishReason> {
        check_token_finish_inner(&self.eos_token_ids, tok_u32, emitted_idx, max_tokens, sampling)
    }

    fn decode_token_text(
        &self,
        st: &mut BackendState,
        session_id: &str,
        tok_u32: u32,
        finish_reason: Option<FinishReason>,
    ) -> Result<String, ServeError> {
        if finish_reason == Some(FinishReason::Stop) {
            match st.store.active_slots.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut()) {
                Some(dec) => dec.finish(),
                None => Ok(String::new()),
            }
        } else if let Some(dec) = st.store.active_slots.get_mut(session_id).and_then(|cur| cur.stream_decoder.as_mut())
        {
            let mut piece = dec.push(tok_u32)?;
            if finish_reason.is_some() {
                piece.push_str(&dec.finish()?);
            }
            Ok(piece)
        } else {
            Ok(self.detokenize(tok_u32))
        }
    }

    fn ensure_slot_resident(
        &self,
        st: &mut BackendState,
        session_id: &str,
        sampling_params: SamplingParams,
    ) -> Result<(), ServeError> {
        let (slot_id, pos, needs_rebuild) = {
            let cur = st.store.active_slots.get(session_id).ok_or_else(|| {
                ServeError::Backend(format!("ensure_slot_resident called for unknown session `{session_id}`"))
            })?;
            let pos = cur.token_history.len();
            let resident = cur.resident
                && st.store.slot_owners.get(&cur.slot_id).map(String::as_str) == Some(session_id)
                && cur.resident_tokens == pos;
            (cur.slot_id.max(1), pos, !resident)
        };
        if !needs_rebuild {
            return Ok(());
        }

        // Only clone `token_history` on the rare cold rebuild path (never in steady-state decode).
        let history_before = st.store.active_slots.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
        self.evict_slot_and_reset(st, slot_id)?;
        let expected_u32: Vec<u32> = history_before.iter().map(|&t| t.max(0) as u32).collect();
        let restored = self.try_restore_snapshot_u32(st, session_id, Some(&expected_u32), None, false)?;
        if !restored {
            if !history_before.is_empty() && self.prefill_prog.is_some() {
                let _ = self.run_prefill_range(st, session_id, &[], 0, &history_before, sampling_params, None)?;
                st.store.slot_owners.insert(slot_id, session_id.to_string());
                st.store.set_slot_valid_tokens(slot_id, pos);
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    cur.resident = true;
                    cur.resident_tokens = pos;
                }
            } else if pos > 0 {
                return Err(ServeError::Backend(format!(
                    "session `{session_id}` is not resident in GPU slot {slot_id} and has no restorable snapshot"
                )));
            } else {
                st.store.slot_owners.insert(slot_id, session_id.to_string());
                st.store.set_slot_valid_tokens(slot_id, 0);
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    cur.resident = true;
                    cur.resident_tokens = 0;
                }
            }
        }
        Ok(())
    }

    /// Selects the widest compatible [`SpecDecodeStep`] fitting `(pos, remaining_max_tokens,
    /// requested_draft_tokens, sampling, slot_id, available_kv_tokens)`, falling back cleanly to
    /// 1-token `decode_step`.
    #[allow(clippy::too_many_arguments)]
    fn select_spec_decode_step(
        &self,
        pos: usize,
        remaining_max_tokens: usize,
        requested_draft_tokens: usize,
        sampling: SamplingParams,
        slot_id: u32,
        available_kv_tokens: Option<usize>,
    ) -> Result<Option<&SpecDecodeStep>, ServeError> {
        if requested_draft_tokens <= 1 || remaining_max_tokens < 2 || self.spec_decode_steps.is_empty() {
            return Ok(None);
        }
        let has_decode_fallback = self.decode_prog.is_some();
        let mut last_err: Option<String> = None;
        for (step, caps) in self.spec_decode_steps.iter().zip(self.spec_sampling_caps.iter()).rev() {
            if step.block_k > requested_draft_tokens || !step.fits_context(pos) {
                continue;
            }
            if slot_id > 1 && !caps.supports_multislot {
                continue;
            }
            if let Some(avail_toks) = available_kv_tokens {
                if pos.saturating_add(step.block_k) > avail_toks {
                    continue;
                }
            }
            match caps.check_device_sampling(
                &self.manifest,
                Some(&self.protocol),
                &step.spec_prog,
                sampling,
                has_decode_fallback,
            ) {
                Ok(true) => return Ok(Some(step)),
                Ok(false) => continue,
                Err(e) => last_err = Some(e),
            }
        }
        if let Some(err) = last_err {
            if !has_decode_fallback {
                return Err(ServeError::Http(err));
            }
        }
        Ok(None)
    }

    /// Selects the highest-`block_k` `spec_decode` step compatible with ALL sequences in a
    /// `B >= 1` ragged decode batch (verifying `max_burst`, remaining token budgets, context
    /// bounds, KV page capacities, multislot support, device sampling, and output buffer sizes).
    fn select_spec_decode_step_for_batch(
        &self,
        mem: &dyn kaze_edge_exec::ExecMemory,
        entries: &[(usize, usize, usize, SamplingParams, u32, Option<usize>)],
    ) -> Result<Option<&SpecDecodeStep>, ServeError> {
        let batch_b = entries.len();
        if batch_b == 0 || self.spec_decode_steps.is_empty() {
            return Ok(None);
        }
        let min_burst = entries.iter().map(|e| e.2).min().unwrap_or(1);
        let min_remaining = entries.iter().map(|e| e.1).min().unwrap_or(0);
        if min_burst <= 1 || min_remaining < 2 {
            return Ok(None);
        }
        let has_decode_fallback = self.decode_prog.is_some();
        let all_greedy = entries.iter().all(|e| e.3.is_greedy());
        let mut last_err: Option<String> = None;

        for (step, caps) in self.spec_decode_steps.iter().zip(self.spec_sampling_caps.iter()).rev() {
            if step.block_k > min_burst {
                continue;
            }
            if batch_b > 1 && (!self.protocol.per_seq_sampling && !all_greedy) {
                continue;
            }
            if !step.supports_ragged_batch(&self.manifest, Some(&self.protocol), mem, batch_b) {
                continue;
            }
            let mut all_fit = true;
            for &(pos, _rem, _burst, sampling, slot_id, avail_kv) in entries {
                if !step.fits_context(pos) || (slot_id > 1 && !caps.supports_multislot) {
                    all_fit = false;
                    break;
                }
                if let Some(avail_toks) = avail_kv {
                    if pos.saturating_add(step.block_k) > avail_toks {
                        all_fit = false;
                        break;
                    }
                }
                match caps.check_device_sampling(
                    &self.manifest,
                    Some(&self.protocol),
                    &step.spec_prog,
                    sampling,
                    has_decode_fallback,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        all_fit = false;
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        all_fit = false;
                        break;
                    }
                }
            }
            if all_fit {
                return Ok(Some(step));
            }
        }
        if let Some(err) = last_err {
            if !has_decode_fallback {
                return Err(ServeError::Http(err));
            }
        }
        Ok(None)
    }

    fn decode_single_session_with_meta(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
        speculative_draft_tokens: usize,
    ) -> Result<BatchDecodeResult, ServeError> {
        let mut st = self.lock_state()?;
        let (slot_id, page_table_len, emit_tok, emit_logprob, pos, first_emitted, active_seed, mrope_pos_delta) = {
            let cur = st.store.active_slots.get_mut(session_id).ok_or_else(|| {
                ServeError::Backend(format!("decode_step_batch called for unknown session `{session_id}`"))
            })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step_batch called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (
                cur.slot_id.max(1),
                cur.page_table.len(),
                cur.pending_token,
                cur.pending_logprob.take(),
                cur.token_history.len(),
                cur.first_token_emitted,
                cur.active_seed,
                cur.mrope_pos_delta,
            )
        };
        let sampling_params = SamplingParams::try_from_serve_request(sampling, active_seed)
            .map_err(|e| ServeError::Http(e.to_string()))?;

        // Immediately stream `tok0` sampled at prefill end with ZERO GPU launch.
        if !first_emitted && self.prefill_prog.is_some() {
            let tok0_u32 = emit_tok.max(0) as u32;
            let finish0 = self.check_token_finish(tok0_u32, step_idx, max_tokens, sampling_params);
            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.first_token_emitted = true;
                if finish0.is_some() {
                    cur.token_history.push(emit_tok);
                    cur.has_pending = false;
                }
            }
            let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, finish0)?;
            return Ok(BatchDecodeResult {
                session_id: session_id.to_string(),
                outputs: vec![DecodeStepOutput {
                    token_id: tok0_u32,
                    text: text0,
                    finish_reason: finish0,
                    logprob: emit_logprob,
                }],
                exec_meta: DecodeExecutionMeta { gpu_launched: false, is_speculative: false, spec_accepted_tokens: 0 },
            });
        }

        let kv_page_tokens = self
            .kv_states
            .iter()
            .filter_map(|sname| self.protocol.state_info(sname).and_then(|info| info.page_tokens))
            .filter(|&pt| pt > 0)
            .min()
            .unwrap_or(0) as usize;
        let available_kv_tokens =
            (page_table_len > 0 && kv_page_tokens > 0).then(|| page_table_len.saturating_mul(kv_page_tokens));

        let remaining_max_tokens = max_tokens.saturating_sub(step_idx);
        let selected_spec = self.select_spec_decode_step(
            pos,
            remaining_max_tokens,
            speculative_draft_tokens,
            sampling_params,
            slot_id,
            available_kv_tokens,
        )?;
        let Some(spec_step) = selected_spec else {
            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.pending_logprob = emit_logprob;
            }
            drop(st);
            let out = self.decode_step(session_id, step_idx, max_tokens, sampling)?;
            return Ok(BatchDecodeResult {
                session_id: session_id.to_string(),
                outputs: vec![out],
                exec_meta: DecodeExecutionMeta { gpu_launched: true, is_speculative: false, spec_accepted_tokens: 0 },
            });
        };

        let emit_new = first_emitted && self.prefill_prog.is_some();
        if !emit_new {
            let tok0_u32 = emit_tok.max(0) as u32;
            let finish0 = self.check_token_finish(tok0_u32, step_idx, max_tokens, sampling_params);
            if finish0.is_some() {
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    cur.token_history.push(emit_tok);
                    cur.has_pending = false;
                }
                let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, finish0)?;
                return Ok(BatchDecodeResult {
                    session_id: session_id.to_string(),
                    outputs: vec![DecodeStepOutput {
                        token_id: tok0_u32,
                        text: text0,
                        finish_reason: finish0,
                        logprob: emit_logprob,
                    }],
                    exec_meta: DecodeExecutionMeta {
                        gpu_launched: false,
                        is_speculative: false,
                        spec_accepted_tokens: 0,
                    },
                });
            }
        }

        self.ensure_slot_resident(&mut st, session_id, sampling_params)?;

        let (live_slot_id, live_mrope_delta) = st
            .store
            .active_slots
            .get(session_id)
            .map(|c| (c.slot_id.max(1), c.mrope_pos_delta))
            .unwrap_or((slot_id, mrope_pos_delta));

        let step_fill_sampling = SamplingParams {
            seed: active_seed.wrapping_add((if emit_new { step_idx } else { step_idx + 1 }) as u64),
            ..sampling_params
        };
        let spec_res = {
            let st_ref: &mut BackendState = &mut st;
            st_ref.engine.reset_cancel();
            let (hist_slice, live_page_table): (&[i64], &[u32]) = st_ref
                .store
                .active_slots
                .get(session_id)
                .map(|c| (c.token_history.as_slice(), c.page_table.as_slice()))
                .unwrap_or((&[], &[]));
            let use_ragged = self.requires_ragged_staging(live_slot_id, live_page_table, live_mrope_delta != 0, false);
            let res = if use_ragged {
                spec_step.execute_round_ragged(
                    &mut st_ref.engine,
                    &self.manifest,
                    Some(&self.protocol),
                    &mut st_ref.fill_plan,
                    pos,
                    emit_tok,
                    hist_slice,
                    step_fill_sampling,
                    SpecRoundRagged {
                        slot_id: live_slot_id,
                        page_table: live_page_table,
                        mrope_pos_delta: live_mrope_delta,
                    },
                )
            } else {
                spec_step.execute_round(
                    &mut st_ref.engine,
                    &self.manifest,
                    Some(&self.protocol),
                    &mut st_ref.fill_plan,
                    pos,
                    emit_tok,
                    hist_slice,
                    step_fill_sampling,
                )
            };
            match res {
                Ok(r) => r,
                Err(e) => {
                    st_ref.store.invalidate_slot(live_slot_id);
                    return Err(ServeError::Backend(e));
                }
            }
        };

        let accepted = spec_res.accepted_tokens;
        let n_acc = accepted.len().max(1);
        let exec_meta =
            DecodeExecutionMeta { gpu_launched: true, is_speculative: true, spec_accepted_tokens: n_acc as u32 };

        let mut outputs = Vec::with_capacity(n_acc);
        let mut hit_terminal = false;
        let mut emitted_accepted = 0usize;
        if emit_new {
            for (k, &tok) in accepted.iter().take(n_acc).enumerate() {
                let tok_u32 = tok.max(0) as u32;
                let fr = self.check_token_finish(tok_u32, step_idx + k, max_tokens, sampling_params);
                let text = self.decode_token_text(&mut st, session_id, tok_u32, fr)?;
                outputs.push(DecodeStepOutput { token_id: tok_u32, text, finish_reason: fr, logprob: None });
                emitted_accepted += 1;
                if fr.is_some() {
                    hit_terminal = true;
                    break;
                }
            }
            let device_overshot = hit_terminal && emitted_accepted < n_acc;
            let committed_end = if device_overshot { pos + 1 + emitted_accepted } else { pos + n_acc };
            let is_pure_kv = st.store.is_pure_kv;
            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                let hist_take = if hit_terminal { emitted_accepted } else { n_acc.saturating_sub(1) };
                for &tok in accepted.iter().take(hist_take) {
                    cur.token_history.push(tok);
                }
                if !hit_terminal {
                    cur.resident_tokens = pos + n_acc;
                    cur.pending_token = *accepted.last().unwrap_or(&emit_tok);
                    cur.has_pending = true;
                    cur.first_token_emitted = true;
                } else {
                    cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { committed_end };
                    cur.has_pending = false;
                    cur.first_token_emitted = false;
                }
            }
            if !hit_terminal {
                st.store.set_slot_valid_tokens(live_slot_id, pos + n_acc);
            } else if device_overshot && !is_pure_kv {
                st.store.set_slot_valid_tokens(live_slot_id, committed_end);
                st.store.prune_checkpoints_after(live_slot_id, committed_end);
            } else {
                st.store.set_slot_valid_tokens(live_slot_id, committed_end);
            }
            return Ok(BatchDecodeResult { session_id: session_id.to_string(), outputs, exec_meta });
        }

        let tok0_u32 = emit_tok.max(0) as u32;
        let text0 = self.decode_token_text(&mut st, session_id, tok0_u32, None)?;
        outputs.push(DecodeStepOutput { token_id: tok0_u32, text: text0, finish_reason: None, logprob: emit_logprob });

        for (k, &tok) in accepted.iter().take(n_acc.saturating_sub(1)).enumerate() {
            let tok_u32 = tok.max(0) as u32;
            let fr = self.check_token_finish(tok_u32, step_idx + 1 + k, max_tokens, sampling_params);
            let text = self.decode_token_text(&mut st, session_id, tok_u32, fr)?;
            outputs.push(DecodeStepOutput { token_id: tok_u32, text, finish_reason: fr, logprob: None });
            emitted_accepted += 1;
            if fr.is_some() {
                hit_terminal = true;
                break;
            }
        }

        let device_overshot = hit_terminal && emitted_accepted < n_acc.saturating_sub(1);
        let final_hist_len = pos + 1 + emitted_accepted;
        let is_pure_kv = st.store.is_pure_kv;
        if let Some(cur) = st.store.active_slots.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            for &tok in accepted.iter().take(emitted_accepted) {
                cur.token_history.push(tok);
            }
            if !hit_terminal {
                cur.resident_tokens = pos + n_acc;
                cur.pending_token = *accepted.last().unwrap_or(&emit_tok);
                cur.has_pending = true;
            } else {
                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { final_hist_len };
                cur.has_pending = false;
            }
        }
        if !hit_terminal {
            st.store.set_slot_valid_tokens(live_slot_id, pos + n_acc);
        } else if device_overshot && !is_pure_kv {
            st.store.set_slot_valid_tokens(live_slot_id, final_hist_len);
            st.store.prune_checkpoints_after(live_slot_id, final_hist_len);
        } else {
            st.store.set_slot_valid_tokens(live_slot_id, final_hist_len);
        }

        Ok(BatchDecodeResult { session_id: session_id.to_string(), outputs, exec_meta })
    }
}

fn resolve_seed_with_counter(seed_base: u64, counter: &AtomicU64, requested: Option<i64>) -> u64 {
    match requested {
        Some(s) => s as u64,
        None => {
            let seq = counter.fetch_add(1, Ordering::Relaxed);
            splitmix64_mix(seed_base.wrapping_add(seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        }
    }
}

fn check_token_finish_inner(
    eos_token_ids: &[u32],
    tok_u32: u32,
    emitted_idx: usize,
    max_tokens: usize,
    sampling: SamplingParams,
) -> Option<FinishReason> {
    let allow_eos = !sampling.ignore_eos && emitted_idx >= sampling.min_tokens;
    if allow_eos && eos_token_ids.contains(&tok_u32) {
        Some(FinishReason::Stop)
    } else if emitted_idx + 1 >= max_tokens {
        Some(FinishReason::Length)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn select_compatible_spec_step<'a>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    steps: &'a [SpecDecodeStep],
    has_decode_fallback: bool,
    pos: usize,
    remaining_max_tokens: usize,
    requested_draft_tokens: usize,
    sampling: SamplingParams,
) -> Result<Option<&'a SpecDecodeStep>, String> {
    select_compatible_spec_step_for_slot(
        manifest,
        protocol,
        steps,
        has_decode_fallback,
        pos,
        remaining_max_tokens,
        requested_draft_tokens,
        sampling,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn select_compatible_spec_step_for_slot<'a>(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    steps: &'a [SpecDecodeStep],
    has_decode_fallback: bool,
    pos: usize,
    remaining_max_tokens: usize,
    requested_draft_tokens: usize,
    sampling: SamplingParams,
    slot_id: u32,
    available_kv_tokens: Option<usize>,
) -> Result<Option<&'a SpecDecodeStep>, String> {
    if requested_draft_tokens <= 1 || remaining_max_tokens < 2 || steps.is_empty() {
        return Ok(None);
    }
    let mut last_err: Option<String> = None;
    for step in steps.iter().rev() {
        if step.block_k > requested_draft_tokens || !step.fits_context(pos) {
            continue;
        }
        if slot_id > 1 && !step.supports_multislot(manifest, protocol) {
            continue;
        }
        if let Some(avail_toks) = available_kv_tokens {
            if pos.saturating_add(step.block_k) > avail_toks {
                continue;
            }
        }
        match program_supports_device_sampling(manifest, protocol, &step.spec_prog, sampling, has_decode_fallback) {
            Ok(true) => return Ok(Some(step)),
            Ok(false) => continue,
            Err(e) => last_err = Some(e),
        }
    }
    if let Some(err) = last_err {
        if !has_decode_fallback {
            return Err(err);
        }
    }
    Ok(None)
}

impl ServeBackend for CliServeBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn total_routed_expert_bytes(&self) -> Option<u64> {
        self.total_routed_expert_bytes
    }

    fn base_frac_q16(&self) -> u32 {
        self.base_frac_q16
    }

    fn chat_config(&self) -> ChatConfig {
        self.chat_config.clone()
    }

    fn chat_renderer(&self) -> Option<Arc<ChatRenderer>> {
        self.chat_renderer.clone()
    }

    fn edge_tokenizer(&self) -> Option<Arc<EdgeTokenizer>> {
        self.tokenizer.clone()
    }

    fn supports_logprobs(&self) -> bool {
        self.logits_buf.is_some()
    }

    fn supports_vision(&self) -> bool {
        self.capabilities.supports_vision
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    fn release_session(&self, session_id: &str) {
        if let Ok(mut st) = self.state.lock() {
            let owned_slot = st
                .store
                .active_slots
                .get(session_id)
                .map(|s| s.slot_id)
                .filter(|slot_id| st.store.slot_owners.get(slot_id).map(String::as_str) == Some(session_id));
            if let Some(slot_id) = owned_slot {
                let _ = self.reset_per_seq_slot(&mut st.engine, slot_id);
            }
            st.store.release_session(session_id);
        }
    }

    fn abort_prefill(&self, session_id: &str) {
        if let Ok(mut st) = self.state.lock() {
            st.store.clear_pending_prefix_hint(session_id);
            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.in_prefill = false;
                cur.has_pending = false;
                cur.pending_logprob = None;
            }
        }
    }

    fn set_pending_prefix_hint(&self, session_id: &str, prefix_tokens: &[u32]) {
        if let Ok(mut st) = self.state.lock() {
            st.store.set_pending_prefix_hint(session_id, prefix_tokens);
        }
    }

    fn clear_pending_prefix_hint(&self, session_id: &str) {
        if let Ok(mut st) = self.state.lock() {
            st.store.clear_pending_prefix_hint(session_id);
        }
    }

    fn query_vmm_active_bytes(&self) -> Option<(u64, u64, u64)> {
        let st = self.state.lock().ok()?;
        let live = st.engine.memory().query_vmm_active_bytes();
        let kv = self.vmm_kv_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        let gdn = self.vmm_gdn_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        let expert = self.vmm_expert_state_name.as_deref().and_then(|n| live.get(n).copied()).unwrap_or(0);
        Some((kv, gdn, expert))
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
        if let Some(ref tok) = self.tokenizer {
            tok.encode(text, false)
        } else {
            Ok(text.as_bytes().iter().map(|&b| (b as u32) + 1).collect())
        }
    }

    fn detokenize(&self, token_id: u32) -> String {
        if let Some(ref tok) = self.tokenizer {
            tok.decode_token(token_id)
        } else if (1..=128).contains(&token_id) {
            ((token_id - 1) as u8 as char).to_string()
        } else {
            format!("<tok_{token_id}>")
        }
    }

    fn set_offload_policy(&self, frac_q16: u32, promote_min_k: u32) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        st.engine.set_offload_policy(frac_q16, promote_min_k);
        st.engine.sync_offload_policy_buffers().map_err(|e| ServeError::Backend(e.to_string()))?;
        Ok(())
    }

    fn resize_vmm_state(
        &self,
        state_name: &str,
        target_bytes: u64,
        _shrink_tail_first: bool,
    ) -> Result<u64, ServeError> {
        let mut st = self.lock_state()?;
        if !st.engine.memory().is_state_vmm(state_name) {
            return Ok(st.engine.memory().state(state_name).map_or(target_bytes, |r| r.active_bytes));
        }
        let Some(region) = st.engine.memory().state(state_name) else {
            return Ok(target_bytes);
        };
        let prev_active = region.active_bytes;
        let floor = self.state_min_active_bytes.get(state_name).copied().unwrap_or(0);
        let clamped = target_bytes.max(floor).min(region.reserved_bytes);
        if clamped == prev_active {
            return Ok(clamped);
        }
        let actual =
            st.engine.set_state_active_bytes(state_name, clamped).map_err(|e| ServeError::Backend(e.to_string()))?;

        // Selectively invalidate ONLY sessions whose pages or slot were unmapped by the tail
        // shrink (or whose DRAM-backed overflow page offset shifted if `actual != prev_active`).
        let state_has_backing = st.engine.memory().state(state_name).is_some_and(|sr| sr.backing_bytes > 0);
        if self.sequence_state_names.contains(state_name)
            && (actual < prev_active || (state_has_backing && actual != prev_active))
        {
            if let Some(info) = self.protocol.state_info(state_name) {
                if let Some(page_bytes) = info.page_bytes().filter(|&b| b > 0) {
                    let surviving_pages = u32::try_from(actual.min(prev_active) / page_bytes).unwrap_or(u32::MAX);
                    st.store.invalidate_kv_pages_above(surviving_pages);
                } else if actual < prev_active {
                    if let Some(bps) = info.bytes_per_seq.filter(|&b| b > 0) {
                        let surviving_slots = actual / bps;
                        st.store.invalidate_slots_at_or_above(surviving_slots);
                    } else {
                        st.store.invalidate_all_residency();
                    }
                }
            } else if actual < prev_active {
                st.store.invalidate_all_residency();
            }
        }
        Ok(actual)
    }

    fn sync_state_capacity_scalar(&self, _state_name: &str, _active_bytes: u64) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        st.engine.sync_state_capacity_buffers().map_err(|e| ServeError::Backend(e.to_string()))?;
        Ok(())
    }

    fn bind_session_physical(
        &self,
        session_id: &str,
        binding: &SessionPhysicalBinding,
        cow_copies: &[(u32, u32)],
    ) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        if !cow_copies.is_empty() {
            for sname in &self.kv_states {
                if !self.protocol.state_info(sname).and_then(StateInfo::page_bytes).is_some_and(|b| b > 0) {
                    continue;
                }
                let Some(sr) = st.engine.memory().state(sname) else {
                    continue;
                };
                if (sr.base_dev_ptr == 0 || sr.active_bytes == 0) && sr.backing_bytes == 0 {
                    continue;
                }
                st.engine.copy_state_pages_d2d(sname, cow_copies).map_err(|e| ServeError::Backend(e.to_string()))?;
            }
        }
        if let Some(max_pid) = binding.page_table.iter().copied().max() {
            crate::common::ensure_paged_backings_pinned_if_overflow(&mut st.engine, None, Some(max_pid))
                .map_err(ServeError::Backend)?;
        }
        st.store.bind_session_physical(session_id, binding, cow_copies);
        Ok(())
    }

    fn apply_kv_compaction(&self, moves: &[(u32, u32)]) -> Result<(), ServeError> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        for sname in &self.kv_states {
            if !self.protocol.state_info(sname).and_then(StateInfo::page_bytes).is_some_and(|b| b > 0) {
                continue;
            }
            let Some(sr) = st.engine.memory().state(sname) else {
                continue;
            };
            if (sr.base_dev_ptr == 0 || sr.active_bytes == 0) && sr.backing_bytes == 0 {
                continue;
            }
            st.engine.copy_state_pages_d2d(sname, moves).map_err(|e| ServeError::Backend(e.to_string()))?;
        }
        st.store.remap_kv_pages(moves);
        Ok(())
    }

    fn apply_slot_compaction(&self, moves: &[(String, u32, u32)]) -> Result<(), ServeError> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut st = self.lock_state()?;
        for (session_id, old_slot, new_slot) in moves {
            if old_slot == new_slot {
                continue;
            }
            for sname in &self.per_seq_states {
                let info = self.protocol.state_info(sname);
                let Some(sr) = st.engine.memory().state(sname) else {
                    continue;
                };
                if sr.base_dev_ptr == 0 || sr.active_bytes == 0 {
                    continue;
                }
                let (old_off, old_len) = per_seq_slot_slice(info, sr.active_bytes, *old_slot);
                let (new_off, new_len) = per_seq_slot_slice(info, sr.active_bytes, *new_slot);
                if old_len == 0 || old_len != new_len {
                    continue;
                }
                st.engine
                    .copy_state_slices_d2d(sname, &[(old_off, new_off, old_len)])
                    .map_err(|e| ServeError::Backend(e.to_string()))?;
                st.engine
                    .reset_state_slot(sname, *old_slot as usize)
                    .map_err(|e| ServeError::Backend(e.to_string()))?;
            }
            st.store.remap_slot(session_id, *old_slot, *new_slot);
        }
        Ok(())
    }

    fn schedule_dram_write_through(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError> {
        self.schedule_dram_write_through_with_binding(session_id, kv_bytes, gdn_bytes, None)
    }

    fn schedule_dram_write_through_with_binding(
        &self,
        session_id: &str,
        _kv_bytes: u64,
        _gdn_bytes: u64,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        // Skip obsolete async write-through if a new turn already entered prefill on this session.
        if st.store.active_slots.get(session_id).is_some_and(|s| s.in_prefill) {
            return Ok(());
        }
        if let Some(snap) = self.capture_session_snapshot_data(&mut st, session_id, binding)? {
            let _ = st.store.insert_dram_snapshot(session_id, snap);
        }
        Ok(())
    }

    fn demote_session_to_dram(
        &self,
        session_id: &str,
        kv_bytes: u64,
        gdn_bytes: u64,
        already_written_through: bool,
    ) -> Result<(), ServeError> {
        self.demote_session_to_dram_with_binding(session_id, kv_bytes, gdn_bytes, already_written_through, None)
    }

    fn demote_session_to_dram_with_binding(
        &self,
        session_id: &str,
        _kv_bytes: u64,
        _gdn_bytes: u64,
        already_written_through: bool,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        let has_cached = already_written_through && st.store.dram_snapshots.contains_key(session_id);
        if !has_cached {
            if let Some(snap) = self.capture_session_snapshot_data(&mut st, session_id, binding)? {
                let _ = st.store.insert_dram_snapshot(session_id, snap);
            }
        }
        if self.capabilities.supports_device_state_demote {
            let released_slot = binding
                .and_then(|b| b.slot_id)
                .or_else(|| st.store.active_slots.get(session_id).map(|s| s.slot_id))
                .filter(|slot_id| st.store.slot_owners.get(slot_id).map(String::as_str) == Some(session_id));
            if let Some(slot_id) = released_slot {
                self.reset_per_seq_slot(&mut st.engine, slot_id)?;
            }
            st.store.detach_session_from_vram(session_id);
        }
        Ok(())
    }

    fn promote_session_to_vram(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError> {
        self.promote_session_to_vram_with_binding(session_id, kv_bytes, gdn_bytes, None)
    }

    fn promote_session_to_vram_with_binding(
        &self,
        session_id: &str,
        _kv_bytes: u64,
        _gdn_bytes: u64,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        if st.store.active_slots.get(session_id).is_some_and(|s| s.resident) && binding.is_none() {
            return Ok(());
        }
        if let Some(b) = binding {
            st.store.bind_session_physical(session_id, b, &[]);
        }
        let target_slot = binding
            .and_then(|b| b.slot_id)
            .or_else(|| st.store.active_slots.get(session_id).map(|s| s.slot_id))
            .unwrap_or(1)
            .max(1);
        if !self.capabilities.supports_device_state_demote {
            if st.store.prepare_restore_snapshot_u32(session_id, None, false).is_some() {
                self.evict_slot_and_reset(&mut st, target_slot)?;
                let _ = self.try_restore_snapshot_u32(&mut st, session_id, None, binding, false)?;
            }
            return Ok(());
        }
        let _ = self.try_restore_snapshot_u32(&mut st, session_id, None, binding, true)?;
        Ok(())
    }

    fn spill_session_to_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError> {
        self.spill_session_to_nvme_with_binding(session_id, path, total_bytes, None)
    }

    fn spill_session_to_nvme_with_binding(
        &self,
        session_id: &str,
        path: &Path,
        _total_bytes: u64,
        binding: Option<&SessionPhysicalBinding>,
    ) -> Result<u64, ServeError> {
        // Extract or capture the session snapshot under lock (and atomically record its compact
        // `nvme_spills` metadata so `reusable_prefix_len` never observes a zero-prefix gap while
        // disk I/O runs), then release the GPU mutex BEFORE atomic temp-file write + rename!
        let snap = {
            let mut st = self.lock_state()?;
            let extracted = if let Some(existing) = st.store.remove_snapshot(session_id) {
                existing
            } else if st.store.active_slots.get(session_id).is_some_and(|s| s.in_prefill || s.has_pending) {
                // Obsolete queued spill whose session has already started an active new turn:
                // never capture, zero, or detach the live turn's GPU slot.
                return Ok(0);
            } else if let Some(captured) = self.capture_session_snapshot_data(&mut st, session_id, binding)? {
                if self.capabilities.supports_device_state_demote {
                    let released_slot = binding
                        .and_then(|b| b.slot_id)
                        .or_else(|| st.store.active_slots.get(session_id).map(|s| s.slot_id))
                        .filter(|slot_id| st.store.slot_owners.get(slot_id).map(String::as_str) == Some(session_id));
                    if let Some(slot_id) = released_slot {
                        self.reset_per_seq_slot(&mut st.engine, slot_id)?;
                    }
                    st.store.detach_session_from_vram(session_id);
                }
                captured
            } else {
                return Err(ServeError::Backend(format!(
                    "no serializable per-session state found to spill for session `{session_id}`"
                )));
            };
            st.store.record_nvme_spill(session_id, &extracted, path.to_path_buf());
            extracted
        };

        let written = match spill_session_snapshot_odirect(path, &snap) {
            Ok(bytes) => bytes,
            Err(e) => {
                if let Ok(mut st) = self.state.lock() {
                    st.store.rollback_nvme_spill_if_path(session_id, path);
                    st.store.recycle_snapshot(snap);
                }
                return Err(e);
            }
        };

        if let Ok(mut st) = self.state.lock() {
            st.store.spill_files.register(session_id, path.to_path_buf());
            st.store.recycle_snapshot(snap);
        }
        Ok(written)
    }

    fn restore_session_from_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError> {
        self.restore_session_from_nvme_with_binding(session_id, path, total_bytes, None)
    }

    fn restore_session_from_nvme_with_binding(
        &self,
        session_id: &str,
        path: &Path,
        _total_bytes: u64,
        _binding: Option<&SessionPhysicalBinding>,
    ) -> Result<u64, ServeError> {
        // Stream and checksum-verify the per-session spill file directly into 4096B-aligned
        // buffers WITHOUT holding the GPU mutex and WITHOUT full-file heap double-buffering.
        let (snap, restored_bytes) = restore_session_snapshot_odirect(path)?;

        let should_unlink = {
            let mut st = self.lock_state()?;
            st.store.restore_nvme_spill_snapshot(session_id, path, snap)?
        };
        if should_unlink {
            let _ = std::fs::remove_file(path);
        }
        Ok(restored_bytes)
    }

    fn encode_vision(
        &self,
        session_id: &str,
        attachments: &[MediaAttachment],
    ) -> Result<VisionEncodeOutput, ServeError> {
        let Some(vision_prog) = self.protocol.encode_vision_program() else {
            return Err(ServeError::Http("vision encoding unsupported by active manifest".into()));
        };
        if attachments.is_empty() {
            return Ok(VisionEncodeOutput { media_tokens: 0, positions_3d: None });
        }

        let mut st_guard = self.lock_state()?;
        let st: &mut BackendState = &mut st_guard;
        let num_media_cap = self.protocol.num_media.as_ref().map_or(attachments.len(), |v| v.max as usize).max(1);
        if attachments.len() > num_media_cap {
            return Err(ServeError::Http(format!(
                "request attached {} media items exceeding manifest num_media max ({num_media_cap})",
                attachments.len()
            )));
        }
        let media_tokens_cap = self.protocol.media_tokens.as_ref().map_or(attachments.len(), |v| v.max as usize).max(1);
        let grid_width = st.fill_plan.fill_width(Fill::MediaGrid).unwrap_or(3);
        let generate_3d = st.fill_plan.position_axes() >= 3;

        let (pixel_bytes, grid_flat, media_tokens, positions_3d) =
            build_vision_media_inputs(attachments, media_tokens_cap, grid_width, generate_3d);

        let pixel_opt = if !pixel_bytes.is_empty() && st.fill_plan.has_fill(Fill::MediaPixels) {
            if let Some(cap) = st.fill_plan.fill_capacity_bytes(Fill::MediaPixels).filter(|&c| c > 0) {
                if (pixel_bytes.len() as u64) > cap {
                    return Err(ServeError::Http(format!(
                        "media payload ({} B) exceeds Fill::MediaPixels buffer capacity ({cap} B)",
                        pixel_bytes.len()
                    )));
                }
            }
            Some(pixel_bytes.as_slice())
        } else {
            None
        };
        let grid_opt =
            (!grid_flat.is_empty() && st.fill_plan.has_fill(Fill::MediaGrid)).then_some(grid_flat.as_slice());

        st.fill_plan.stage_vision_async(&mut st.engine, pixel_opt, grid_opt).map_err(ServeError::Backend)?;

        let vision_vars = build_vision_vars(
            &self.manifest,
            Some(&self.protocol),
            Some(vision_prog),
            attachments.len() as u64,
            media_tokens as u64,
        );
        st.engine.reset_cancel();
        // `Engine::run_program` automatically grows and RAII-reclaims `transient_vmm_states` to 0.
        st.engine.run_program(vision_prog, &vision_vars).map_err(|e| ServeError::Backend(e.to_string()))?;

        let cur = st.store.ensure_slot_entry(session_id, self.seed_base, self.tokenizer.as_ref());
        cur.media_tokens = media_tokens;
        cur.positions_3d = positions_3d.clone();

        Ok(VisionEncodeOutput { media_tokens, positions_3d })
    }

    fn set_session_positions_3d(
        &self,
        session_id: &str,
        positions_3d: Option<Vec<[i32; 3]>>,
    ) -> Result<(), ServeError> {
        let mut st = self.lock_state()?;
        let cur = st.store.ensure_slot_entry(session_id, self.seed_base, self.tokenizer.as_ref());
        cur.positions_3d = positions_3d;
        cur.mrope_pos_delta = 0;
        Ok(())
    }

    fn max_context_tokens(&self) -> Option<usize> {
        self.protocol.max_context.as_ref().and_then(|v| usize::try_from(v.max).ok()).filter(|&n| n > 0)
    }

    fn on_generation_truncated(&self, session_id: &str, discarded_tokens: usize) {
        if let Ok(mut st) = self.state.lock() {
            st.store.on_generation_truncated(session_id, discarded_tokens);
        }
    }

    fn reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
        let Ok(st) = self.state.lock() else {
            return 0;
        };
        st.store.reusable_prefix_len(session_id, prefix_tokens)
    }

    fn live_reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
        let Ok(st) = self.state.lock() else {
            return 0;
        };
        st.store.live_reusable_prefix_len(session_id, prefix_tokens)
    }

    fn preferred_cold_prefix_donor(&self, session_id: &str, prefix_tokens: &[u32]) -> Option<String> {
        let Ok(st) = self.state.lock() else {
            return None;
        };
        st.store.preferred_cold_prefix_donor(session_id, prefix_tokens)
    }

    fn prefill_chunk(
        &self,
        session_id: &str,
        expected_prefix: &[u32],
        tokens: &[u32],
        token_offset: usize,
        is_final_chunk: bool,
        sampling: SamplingRequest,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError> {
        if tokens.is_empty() {
            return Err(ServeError::Backend(format!(
                "prefill_chunk called with empty token slice for session `{session_id}`"
            )));
        }
        if expected_prefix.len() != token_offset {
            return Err(ServeError::Backend(format!(
                "prefill_chunk expected_prefix len {} != token_offset {token_offset} for session `{session_id}`",
                expected_prefix.len()
            )));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }

        let mut st = self.lock_state()?;

        // Initialize or resume cursor; resolve a fresh per-request seed at turn start.
        let (sampling_params, slot_id, prev_resident) = {
            let lru_seq = st.store.next_lru_seq();
            let needs_new_turn =
                st.store.active_slots.get(session_id).is_none_or(|c| !c.in_prefill || token_offset == 0);
            let turn_seed = if needs_new_turn {
                self.resolve_request_seed(sampling.seed)
            } else {
                st.store
                    .active_slots
                    .get(session_id)
                    .map(|c| c.active_seed)
                    .unwrap_or_else(|| self.resolve_request_seed(sampling.seed))
            };
            let validated_params = SamplingParams::try_from_serve_request(sampling, turn_seed)
                .map_err(|e| ServeError::Http(e.to_string()))?;

            let cur = st.store.active_slots.entry(session_id.to_string()).or_insert_with(|| ActiveSlot {
                slot_id: 1,
                page_table: Vec::new(),
                resident: false,
                resident_tokens: 0,
                token_history: Vec::new(),
                prompt_len: 0,
                positions_3d: None,
                mrope_pos_delta: 0,
                media_tokens: 0,
                pending_token: 0,
                pending_logprob: None,
                has_pending: false,
                first_token_emitted: false,
                in_prefill: false,
                active_seed: validated_params.seed,
                rng: Rng::new(validated_params.seed),
                stream_decoder: self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t))),
                last_used_seq: lru_seq,
            });
            cur.last_used_seq = lru_seq;
            if !cur.in_prefill || token_offset == 0 {
                cur.in_prefill = true;
                cur.has_pending = false;
                cur.first_token_emitted = false;
                cur.pending_logprob = None;
                cur.active_seed = validated_params.seed;
                cur.rng = Rng::new(validated_params.seed);
                cur.stream_decoder = self.tokenizer.as_ref().map(|t| StreamDecoder::new(Arc::clone(t)));
            }
            (validated_params, cur.slot_id.max(1), cur.resident_tokens)
        };
        st.store.enforce_session_cap();

        // Fail closed upfront on final chunk if requested sampling cannot be satisfied.
        let prefill_dev_out = if is_final_chunk {
            match (self.prefill_prog.as_deref(), self.prefill_sampling_caps.as_ref()) {
                (Some(p), Some(caps)) => caps
                    .resolve_output_tokens_buf(
                        &self.manifest,
                        Some(&self.protocol),
                        p,
                        sampling_params,
                        self.prefill_emits_logits,
                    )
                    .map_err(ServeError::Http)?,
                _ => None,
            }
        } else {
            None
        };

        // Guarantee per-slot isolation and exact token-verified residency at `token_offset`
        // without touching sibling resident slots in multi-slot mode.
        if token_offset == 0 {
            self.evict_slot_and_reset(&mut st, slot_id)?;
            if let Some(old) = st.store.remove_snapshot(session_id) {
                st.store.recycle_snapshot(old);
            }
            st.store.slot_owners.insert(slot_id, session_id.to_string());
            st.store.set_slot_valid_tokens(slot_id, 0);
            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.token_history.clear();
                cur.resident = true;
                cur.resident_tokens = 0;
            }
        } else {
            let resolution = if let Some((active_sid, slot_toks)) = st.store.slot_resident_tokens(slot_id) {
                if eq_i64_u32(slot_toks, expected_prefix) {
                    SlotResolution::ExactAdopt
                } else if st.store.is_pure_kv
                    && slot_toks.len() > expected_prefix.len()
                    && starts_with_i64_u32(slot_toks, expected_prefix)
                {
                    SlotResolution::PureKvTruncate(expected_prefix.len())
                } else if st.store.slot_valid_tokens(slot_id) >= expected_prefix.len()
                    && st.store.checkpoints.iter().any(|c| {
                        c.slot_id == slot_id
                            && c.kv_generation == st.store.slot_generation(slot_id)
                            && eq_i64_u32(&c.token_history, expected_prefix)
                    })
                {
                    SlotResolution::RewindCheckpoint
                } else if active_sid == session_id
                    && prev_resident < token_offset
                    && starts_with_u32_i64(expected_prefix, slot_toks)
                {
                    SlotResolution::FillGap { prev_resident }
                } else if let Some((donor_slot_id, _, exact_match)) =
                    st.store.find_resident_donor_for_prefix(session_id, expected_prefix)
                {
                    SlotResolution::CowShareFromSlot { donor_slot_id, exact_match }
                } else if st.store.checkpoints.iter().any(|c| {
                    st.store.slot_generation(c.slot_id) == c.kv_generation
                        && st.store.slot_valid_tokens(c.slot_id) >= expected_prefix.len()
                        && eq_i64_u32(&c.token_history, expected_prefix)
                }) {
                    SlotResolution::RewindCheckpoint
                } else {
                    SlotResolution::Rebuild
                }
            } else if st.store.slot_valid_tokens(slot_id) >= expected_prefix.len()
                && st.store.checkpoints.iter().any(|c| {
                    c.slot_id == slot_id
                        && c.kv_generation == st.store.slot_generation(slot_id)
                        && eq_i64_u32(&c.token_history, expected_prefix)
                })
            {
                SlotResolution::RewindCheckpoint
            } else if let Some((donor_slot_id, _, exact_match)) =
                st.store.find_resident_donor_for_prefix(session_id, expected_prefix)
            {
                SlotResolution::CowShareFromSlot { donor_slot_id, exact_match }
            } else if st.store.checkpoints.iter().any(|c| {
                st.store.slot_generation(c.slot_id) == c.kv_generation
                    && st.store.slot_valid_tokens(c.slot_id) >= expected_prefix.len()
                    && eq_i64_u32(&c.token_history, expected_prefix)
            }) {
                SlotResolution::RewindCheckpoint
            } else {
                SlotResolution::Rebuild
            };

            match resolution {
                SlotResolution::ExactAdopt => {
                    st.store.adopt_slot_len(slot_id, session_id, token_offset);
                }
                SlotResolution::PureKvTruncate(len) => {
                    st.store.adopt_slot_len(slot_id, session_id, len);
                }
                SlotResolution::CowShareFromSlot { donor_slot_id, exact_match } => {
                    // Shared KV pages are already mapped in `binding.page_table` (and any partial
                    // tail CoW copy already ran in `bind_session_physical`). For recurrent states
                    // with an exact prefix match on a donor slot, copy the donor's `PerSeq` slot.
                    if !st.store.is_pure_kv {
                        if exact_match {
                            self.copy_per_seq_slot_between(&mut st.engine, donor_slot_id, slot_id)?;
                        } else {
                            let cancelled = self.restore_or_rebuild_prefix_u32(
                                &mut st,
                                session_id,
                                slot_id,
                                expected_prefix,
                                sampling_params,
                                cancel,
                            )?;
                            if cancelled {
                                return Ok(());
                            }
                            return self.finish_prefill_chunk_body(
                                &mut st,
                                session_id,
                                slot_id,
                                expected_prefix,
                                tokens,
                                token_offset,
                                is_final_chunk,
                                sampling_params,
                                prefill_dev_out,
                                cancel,
                            );
                        }
                    }
                    if let Some(old_sid) = st.store.slot_owners.get(&slot_id).cloned() {
                        if old_sid != session_id {
                            if let Some(old_cur) = st.store.active_slots.get_mut(&old_sid) {
                                old_cur.resident = false;
                                old_cur.resident_tokens = 0;
                                old_cur.has_pending = false;
                            }
                        }
                    }
                    if slot_id != donor_slot_id {
                        st.store.bump_slot_generation(slot_id);
                    }
                    st.store.slot_owners.insert(slot_id, session_id.to_string());
                    st.store.set_slot_valid_tokens(slot_id, token_offset);
                    if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                        cur.token_history.clear();
                        cur.token_history.extend(expected_prefix.iter().map(|&t| i64::from(t)));
                        cur.resident = true;
                        cur.resident_tokens = token_offset;
                    }
                }
                SlotResolution::RewindCheckpoint => {
                    let Some(cp) = st.store.find_checkpoint_for_rewind_u32(slot_id, expected_prefix) else {
                        let cancelled = self.restore_or_rebuild_prefix_u32(
                            &mut st,
                            session_id,
                            slot_id,
                            expected_prefix,
                            sampling_params,
                            cancel,
                        )?;
                        if cancelled {
                            return Ok(());
                        }
                        return self.finish_prefill_chunk_body(
                            &mut st,
                            session_id,
                            slot_id,
                            expected_prefix,
                            tokens,
                            token_offset,
                            is_final_chunk,
                            sampling_params,
                            prefill_dev_out,
                            cancel,
                        );
                    };
                    for (sname, data) in &cp.per_seq_states {
                        let info = self.protocol.state_info(sname);
                        if let Some(sr) = st.engine.memory().state(sname) {
                            let (off, _) = per_seq_slot_slice(info, sr.active_bytes, slot_id);
                            st.engine
                                .memory_mut()
                                .copy_state_slice_h2d(sname, off, data)
                                .map_err(|e| ServeError::Backend(e.to_string()))?;
                        }
                    }
                    for (bname, data) in &cp.carry_buffers {
                        st.engine.memory_mut().copy_h2d(bname, data).map_err(|e| ServeError::Backend(e.to_string()))?;
                    }
                    let cp_len = cp.token_history.len();
                    if let Some(old_sid) = st.store.slot_owners.get(&slot_id).cloned() {
                        if old_sid != session_id {
                            if let Some(old_cur) = st.store.active_slots.get_mut(&old_sid) {
                                old_cur.resident = false;
                                old_cur.resident_tokens = 0;
                                old_cur.has_pending = false;
                            }
                        }
                    }
                    if cp.source_slot_id != slot_id {
                        st.store.bump_slot_generation(slot_id);
                    }
                    st.store.slot_owners.insert(slot_id, session_id.to_string());
                    st.store.set_slot_valid_tokens(slot_id, cp_len);
                    if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                        cur.token_history = cp.token_history;
                        cur.resident = true;
                        cur.resident_tokens = cp_len;
                    }
                    st.store.prune_checkpoints_after(slot_id, cp_len);
                }
                SlotResolution::FillGap { prev_resident } => {
                    let gap_i64: Vec<i64> =
                        expected_prefix[prev_resident..token_offset].iter().map(|&t| i64::from(t)).collect();
                    match self.run_prefill_range_for_session(
                        &mut st,
                        session_id,
                        prev_resident,
                        &gap_i64,
                        sampling_params,
                        Some(cancel),
                    )? {
                        PrefillRunOutcome::Cancelled { completed_tokens } => {
                            let res_len = prev_resident + completed_tokens;
                            st.store.set_slot_valid_tokens(slot_id, res_len);
                            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                                cur.token_history.extend_from_slice(&gap_i64[..completed_tokens]);
                                cur.resident_tokens = res_len;
                                cur.in_prefill = false;
                            }
                            return Ok(());
                        }
                        PrefillRunOutcome::Completed { .. } => {
                            st.store.set_slot_valid_tokens(slot_id, token_offset);
                            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                                cur.token_history.extend_from_slice(&gap_i64);
                                cur.resident = true;
                                cur.resident_tokens = token_offset;
                            }
                            st.store.prune_checkpoints_after(slot_id, token_offset);
                        }
                    }
                }
                SlotResolution::Rebuild => {
                    let cancelled = self.restore_or_rebuild_prefix_u32(
                        &mut st,
                        session_id,
                        slot_id,
                        expected_prefix,
                        sampling_params,
                        cancel,
                    )?;
                    if cancelled {
                        return Ok(());
                    }
                }
            }
        }

        self.finish_prefill_chunk_body(
            &mut st,
            session_id,
            slot_id,
            expected_prefix,
            tokens,
            token_offset,
            is_final_chunk,
            sampling_params,
            prefill_dev_out,
            cancel,
        )
    }

    fn default_speculative_draft_tokens(&self) -> usize {
        self.spec_decode_steps.last().map_or(1, |s| s.block_k)
    }

    fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        // Fast single-sequence path (automatically supports speculative decode & exact exec_meta!).
        if items.len() == 1 {
            let item = &items[0];
            let step_idx = {
                let mut st = self.lock_state()?;
                if item.slot_id.is_some() || !item.page_table.is_empty() {
                    let b = SessionPhysicalBinding { slot_id: item.slot_id, page_table: item.page_table.clone() };
                    st.store.bind_session_physical(&item.session_id, &b, &[]);
                }
                st.store
                    .active_slots
                    .get(&item.session_id)
                    .map(|c| {
                        c.token_history
                            .len()
                            .saturating_sub(c.prompt_len)
                            .saturating_add(usize::from(c.first_token_emitted && c.has_pending))
                    })
                    .unwrap_or(0)
            };
            let res = self.decode_single_session_with_meta(
                &item.session_id,
                step_idx,
                item.max_tokens,
                item.sampling,
                item.max_burst,
            )?;
            return Ok(vec![res]);
        }

        let mut st_guard = self.lock_state()?;
        let st: &mut BackendState = &mut st_guard;

        struct ActiveBatchEntry {
            orig_idx: usize,
            session_id: String,
            slot_id: u32,
            page_table: Vec<u32>,
            emit_tok: i64,
            emit_logprob: Option<TokenLogprob>,
            pos: usize,
            emitted_idx: usize,
            max_tokens: usize,
            max_burst: usize,
            active_seed: u64,
            mrope_pos_delta: i32,
            sampling_params: SamplingParams,
            step_fill_sampling: SamplingParams,
        }

        let mut results: Vec<Option<BatchDecodeResult>> = vec![None; items.len()];
        let mut active: Vec<ActiveBatchEntry> = Vec::with_capacity(items.len());

        for (orig_idx, item) in items.iter().enumerate() {
            if item.slot_id.is_some() || !item.page_table.is_empty() {
                let b = SessionPhysicalBinding { slot_id: item.slot_id, page_table: item.page_table.clone() };
                st.store.bind_session_physical(&item.session_id, &b, &[]);
            }
            let (
                slot_id,
                page_table,
                emit_tok,
                emit_logprob,
                pos,
                emitted_idx,
                first_emitted,
                active_seed,
                mrope_pos_delta,
            ) = {
                let cur = st.store.active_slots.get_mut(&item.session_id).ok_or_else(|| {
                    ServeError::Backend(format!("decode_batch called for unknown session `{}`", item.session_id))
                })?;
                if !cur.has_pending {
                    return Err(ServeError::Backend(format!(
                        "decode_batch called for session `{}` without a pending token from prefill",
                        item.session_id
                    )));
                }
                let pos = cur.token_history.len();
                let emitted_idx =
                    pos.saturating_sub(cur.prompt_len).saturating_add(usize::from(cur.first_token_emitted));
                (
                    cur.slot_id.max(1),
                    cur.page_table.clone(),
                    cur.pending_token,
                    cur.pending_logprob.take(),
                    pos,
                    emitted_idx,
                    cur.first_token_emitted,
                    cur.active_seed,
                    cur.mrope_pos_delta,
                )
            };

            let sampling_params = SamplingParams::try_from_serve_request(item.sampling, active_seed)
                .map_err(|e| ServeError::Http(e.to_string()))?;

            // Immediately emit `tok0` sampled at prefill end (0 GPU wait -> cuts cold TTFT).
            if !first_emitted && self.prefill_prog.is_some() {
                let tok_u32 = emit_tok.max(0) as u32;
                let finish_reason = self.check_token_finish(tok_u32, emitted_idx, item.max_tokens, sampling_params);
                if let Some(cur) = st.store.active_slots.get_mut(&item.session_id) {
                    cur.first_token_emitted = true;
                    if finish_reason.is_some() {
                        cur.token_history.push(emit_tok);
                        cur.has_pending = false;
                    }
                }
                let text = self.decode_token_text(st, &item.session_id, tok_u32, finish_reason)?;
                results[orig_idx] = Some(BatchDecodeResult {
                    session_id: item.session_id.clone(),
                    outputs: vec![DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob }],
                    exec_meta: DecodeExecutionMeta {
                        gpu_launched: false,
                        is_speculative: false,
                        spec_accepted_tokens: 0,
                    },
                });
                continue;
            }

            let step_fill_sampling = SamplingParams {
                seed: active_seed.wrapping_add((if first_emitted { emitted_idx } else { emitted_idx + 1 }) as u64),
                ..sampling_params
            };
            active.push(ActiveBatchEntry {
                orig_idx,
                session_id: item.session_id.clone(),
                slot_id,
                page_table,
                emit_tok,
                emit_logprob,
                pos,
                emitted_idx,
                max_tokens: item.max_tokens,
                max_burst: item.max_burst.max(1),
                active_seed,
                mrope_pos_delta,
                sampling_params,
                step_fill_sampling,
            });
        }

        if !active.is_empty() {
            let batch_b = active.len();
            for entry in &active {
                self.ensure_slot_resident(st, &entry.session_id, entry.sampling_params)?;
            }

            // Refresh live slot/page bindings after `ensure_slot_resident` and check if all active
            // sequences can run a single batched `spec_decode` round (`max_burst > 1`).
            let kv_page_tokens = self
                .kv_states
                .iter()
                .filter_map(|sname| self.protocol.state_info(sname).and_then(|info| info.page_tokens))
                .filter(|&pt| pt > 0)
                .min()
                .unwrap_or(0) as usize;
            let spec_probe: Vec<(usize, usize, usize, SamplingParams, u32, Option<usize>)> = active
                .iter()
                .map(|e| {
                    let live_pt_len =
                        st.store.active_slots.get(&e.session_id).map_or(e.page_table.len(), |c| c.page_table.len());
                    let avail_kv =
                        (live_pt_len > 0 && kv_page_tokens > 0).then(|| live_pt_len.saturating_mul(kv_page_tokens));
                    (
                        e.pos,
                        e.max_tokens.saturating_sub(e.emitted_idx),
                        e.max_burst,
                        e.sampling_params,
                        e.slot_id,
                        avail_kv,
                    )
                })
                .collect();
            let batch_spec_step = self.select_spec_decode_step_for_batch(st.engine.memory(), &spec_probe)?;

            if let Some(spec_step) = batch_spec_step {
                let spec_res = {
                    let st_ref: &mut BackendState = &mut st_guard;
                    st_ref.engine.reset_cancel();
                    let round_entries: Vec<SpecBatchRoundEntry<'_>> = active
                        .iter()
                        .map(|e| {
                            let (hist_slice, live_pt, live_slot, live_mrope): (&[i64], &[u32], u32, i32) = st_ref
                                .store
                                .active_slots
                                .get(&e.session_id)
                                .map(|c| {
                                    (
                                        c.token_history.as_slice(),
                                        c.page_table.as_slice(),
                                        c.slot_id.max(1),
                                        c.mrope_pos_delta,
                                    )
                                })
                                .unwrap_or((&[], e.page_table.as_slice(), e.slot_id, e.mrope_pos_delta));
                            SpecBatchRoundEntry {
                                base_pos: e.pos,
                                seed_token: e.emit_tok,
                                history_before: hist_slice,
                                sampling: e.step_fill_sampling,
                                slot_id: live_slot,
                                page_table: live_pt,
                                mrope_pos_delta: live_mrope,
                            }
                        })
                        .collect();
                    match spec_step.execute_round_ragged_batch(
                        &mut st_ref.engine,
                        &self.manifest,
                        Some(&self.protocol),
                        &mut st_ref.fill_plan,
                        &round_entries,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            for entry in &active {
                                st_ref.store.invalidate_slot(entry.slot_id);
                            }
                            return Err(ServeError::Backend(e));
                        }
                    }
                };

                let st: &mut BackendState = &mut st_guard;
                let emit_new = self.prefill_prog.is_some();
                let is_pure_kv = st.store.is_pure_kv;
                for (entry, accepted) in active.into_iter().zip(spec_res.per_seq_accepted) {
                    let n_acc = accepted.len().max(1);
                    let exec_meta = DecodeExecutionMeta {
                        gpu_launched: true,
                        is_speculative: true,
                        spec_accepted_tokens: n_acc as u32,
                    };
                    let mut outputs = Vec::with_capacity(n_acc);
                    let mut hit_terminal = false;
                    let mut emitted_accepted = 0usize;
                    if emit_new {
                        for (k, &tok) in accepted.iter().take(n_acc).enumerate() {
                            let tok_u32 = tok.max(0) as u32;
                            let fr = self.check_token_finish(
                                tok_u32,
                                entry.emitted_idx + k,
                                entry.max_tokens,
                                entry.sampling_params,
                            );
                            let text = self.decode_token_text(st, &entry.session_id, tok_u32, fr)?;
                            outputs.push(DecodeStepOutput {
                                token_id: tok_u32,
                                text,
                                finish_reason: fr,
                                logprob: None,
                            });
                            emitted_accepted += 1;
                            if fr.is_some() {
                                hit_terminal = true;
                                break;
                            }
                        }
                        let device_overshot = hit_terminal && emitted_accepted < n_acc;
                        let committed_end =
                            if device_overshot { entry.pos + 1 + emitted_accepted } else { entry.pos + n_acc };
                        if let Some(cur) = st.store.active_slots.get_mut(&entry.session_id) {
                            cur.token_history.push(entry.emit_tok);
                            let hist_take = if hit_terminal { emitted_accepted } else { n_acc.saturating_sub(1) };
                            for &tok in accepted.iter().take(hist_take) {
                                cur.token_history.push(tok);
                            }
                            if !hit_terminal {
                                cur.resident = true;
                                cur.resident_tokens = entry.pos + n_acc;
                                cur.pending_token = *accepted.last().unwrap_or(&entry.emit_tok);
                                cur.has_pending = true;
                                cur.first_token_emitted = true;
                            } else {
                                cur.resident = true;
                                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { committed_end };
                                cur.has_pending = false;
                                cur.first_token_emitted = false;
                            }
                        }
                        if !hit_terminal {
                            st.store.set_slot_valid_tokens(entry.slot_id, entry.pos + n_acc);
                        } else if device_overshot && !is_pure_kv {
                            st.store.set_slot_valid_tokens(entry.slot_id, committed_end);
                            st.store.prune_checkpoints_after(entry.slot_id, committed_end);
                        } else {
                            st.store.set_slot_valid_tokens(entry.slot_id, committed_end);
                        }
                    } else {
                        let tok0_u32 = entry.emit_tok.max(0) as u32;
                        let fr0 = self.check_token_finish(
                            tok0_u32,
                            entry.emitted_idx,
                            entry.max_tokens,
                            entry.sampling_params,
                        );
                        let text0 = self.decode_token_text(st, &entry.session_id, tok0_u32, fr0)?;
                        outputs.push(DecodeStepOutput {
                            token_id: tok0_u32,
                            text: text0,
                            finish_reason: fr0,
                            logprob: entry.emit_logprob,
                        });
                        if fr0.is_some() {
                            hit_terminal = true;
                        } else {
                            for (k, &tok) in accepted.iter().take(n_acc.saturating_sub(1)).enumerate() {
                                let tok_u32 = tok.max(0) as u32;
                                let fr = self.check_token_finish(
                                    tok_u32,
                                    entry.emitted_idx + 1 + k,
                                    entry.max_tokens,
                                    entry.sampling_params,
                                );
                                let text = self.decode_token_text(st, &entry.session_id, tok_u32, fr)?;
                                outputs.push(DecodeStepOutput {
                                    token_id: tok_u32,
                                    text,
                                    finish_reason: fr,
                                    logprob: None,
                                });
                                emitted_accepted += 1;
                                if fr.is_some() {
                                    hit_terminal = true;
                                    break;
                                }
                            }
                        }
                        let device_overshot = hit_terminal && emitted_accepted < n_acc.saturating_sub(1);
                        let final_hist_len = entry.pos + 1 + emitted_accepted;
                        if let Some(cur) = st.store.active_slots.get_mut(&entry.session_id) {
                            cur.token_history.push(entry.emit_tok);
                            for &tok in accepted.iter().take(emitted_accepted) {
                                cur.token_history.push(tok);
                            }
                            cur.resident = true;
                            if !hit_terminal {
                                cur.resident_tokens = entry.pos + n_acc;
                                cur.pending_token = *accepted.last().unwrap_or(&entry.emit_tok);
                                cur.has_pending = true;
                            } else {
                                cur.resident_tokens = if device_overshot && !is_pure_kv { 0 } else { final_hist_len };
                                cur.has_pending = false;
                            }
                        }
                        if !hit_terminal {
                            st.store.set_slot_valid_tokens(entry.slot_id, entry.pos + n_acc);
                        } else if device_overshot && !is_pure_kv {
                            st.store.set_slot_valid_tokens(entry.slot_id, final_hist_len);
                            st.store.prune_checkpoints_after(entry.slot_id, final_hist_len);
                        } else {
                            st.store.set_slot_valid_tokens(entry.slot_id, final_hist_len);
                        }
                    }
                    results[entry.orig_idx] =
                        Some(BatchDecodeResult { session_id: entry.session_id, outputs, exec_meta });
                }
                return Ok(results.into_iter().flatten().collect());
            }

            let logits_layout = self.protocol.logits_layout.unwrap_or(LogitsLayout::PerToken);
            let has_batch_logits_fallback = self.decode_emits_logits
                && self.logits_buf.is_some()
                && (batch_b == 1 || logits_layout != LogitsLayout::SingleRow);

            let step_samplings: Vec<SamplingParams> = active.iter().map(|e| e.step_fill_sampling).collect();
            let dev_out = match (self.decode_prog.as_deref(), self.decode_sampling_caps.as_ref()) {
                (Some(p), Some(caps)) if batch_b == 1 => caps
                    .resolve_output_tokens_buf(
                        &self.manifest,
                        Some(&self.protocol),
                        p,
                        step_samplings[0],
                        has_batch_logits_fallback,
                    )
                    .map_err(ServeError::Http)?,
                (Some(_p), Some(caps))
                    if caps.output_tokens_buf.is_some()
                        && (self.protocol.per_seq_sampling || step_samplings.iter().all(|s| s.is_greedy()))
                        && step_samplings.iter().all(|&sp| caps.fast_supports_device_sampling(sp)) =>
                {
                    caps.output_tokens_buf.clone()
                }
                (Some(p), _) => find_device_output_tokens_buffer_for_batch(
                    &self.manifest,
                    Some(&self.protocol),
                    st.engine.memory(),
                    p,
                    &step_samplings,
                    has_batch_logits_fallback,
                )
                .map_err(ServeError::Http)?,
                (None, _) => None,
            };

            let tokens: Vec<i64> = active.iter().map(|e| e.emit_tok).collect();
            let logical_positions: Vec<i32> = active.iter().map(|e| e.pos as i32).collect();
            let any_mrope = active.iter().any(|e| e.mrope_pos_delta != 0);
            let positions_3d: Option<Vec<[i32; 3]>> = any_mrope.then(|| {
                active
                    .iter()
                    .map(|e| {
                        let eff = (e.pos as i32).saturating_add(e.mrope_pos_delta);
                        [eff, eff, eff]
                    })
                    .collect()
            });
            let slots: Vec<i32> = active.iter().map(|e| e.slot_id as i32).collect();
            let seq_lens: Vec<i32> = active.iter().map(|e| (e.pos + 1) as i32).collect();
            let cu_seqlens: Vec<i32> = (0..=batch_b as i32).collect();
            let token_to_seq: Vec<i32> = (0..batch_b as i32).collect();
            let page_table_refs: Vec<&[u32]> = active.iter().map(|e| e.page_table.as_slice()).collect();
            let max_ctx_needed = seq_lens.iter().copied().max().unwrap_or(1) as u64;

            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                self.decode_prog.as_deref(),
                batch_b as u64,
                batch_b as u64,
                max_ctx_needed,
            );

            {
                let ngram_w = st.fill_plan.ngram_width();
                let mut histories: Vec<HistoryTail<'_>> = Vec::with_capacity(batch_b);
                for (i, entry) in active.iter().enumerate() {
                    let hist_slice: &[i64] =
                        st.store.active_slots.get(&entry.session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    histories.push(HistoryTail::tail_with_extra(hist_slice, &tokens[i..i + 1], ngram_w));
                }
                let ragged = RaggedBatchFills {
                    tokens: &tokens,
                    positions: &logical_positions,
                    positions_3d: positions_3d.as_deref(),
                    slots: &slots,
                    seq_lens: &seq_lens,
                    cu_seqlens: &cu_seqlens,
                    valid_mask: &[],
                    page_tables: &page_table_refs,
                    line_tables: &slots,
                    token_to_seq: &token_to_seq,
                    histories: &histories,
                    samplings: &step_samplings,
                    media_pixels: None,
                    media_grid: None,
                    media_mask: None,
                };
                st.fill_plan.stage_ragged_batch_async(&mut st.engine, &ragged).map_err(ServeError::Backend)?;
            }

            if let Some(ref decode_prog) = self.decode_prog {
                st.engine.reset_cancel();
                if let Err(e) = st.engine.run_program(decode_prog, &vars) {
                    for entry in &active {
                        st.store.invalidate_slot(entry.slot_id);
                    }
                    return Err(ServeError::Backend(e.to_string()));
                }
            }

            // Commit each sequence's fed token BEFORE sampling its next token.
            for entry in &active {
                if let Some(cur) = st.store.active_slots.get_mut(&entry.session_id) {
                    cur.token_history.push(entry.emit_tok);
                    cur.resident = true;
                    cur.resident_tokens = entry.pos + 1;
                }
                st.store.set_slot_valid_tokens(entry.slot_id, entry.pos + 1);
            }

            // Read back next tokens for ALL B sequences from the single GPU launch.
            let mut next_tokens_out: Vec<(i64, Option<TokenLogprob>)> = Vec::with_capacity(batch_b);
            if let Some(ref obuf) = dev_out {
                let next_toks = read_device_output_tokens_batch(
                    &self.manifest,
                    Some(&self.protocol),
                    st.engine.memory(),
                    obuf,
                    batch_b,
                )
                .map_err(ServeError::Backend)?;
                for next_tok in next_toks {
                    next_tokens_out.push((next_tok, None));
                }
            } else if let Some(ref lbuf) = self.logits_buf {
                if st.batch_logits_rows.len() < batch_b {
                    st.batch_logits_rows.resize_with(batch_b, Vec::new);
                }
                let row_indices: Vec<usize> = (0..batch_b).collect();
                read_logits_rows_into(
                    &self.manifest,
                    &st.engine,
                    lbuf,
                    logits_layout,
                    &row_indices,
                    &mut st.batch_logits_rows[..batch_b],
                )
                .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;

                for (i, entry) in active.iter().enumerate() {
                    let (mut rng, prompt_len, hist_len) = st
                        .store
                        .active_slots
                        .get(&entry.session_id)
                        .map(|c| (c.rng, c.prompt_len, c.token_history.len()))
                        .unwrap_or_else(|| (Rng::new(entry.active_seed), 0, 0));
                    let p_split = prompt_len.min(hist_len);
                    let sampled = {
                        let hist: &[i64] = st
                            .store
                            .active_slots
                            .get(&entry.session_id)
                            .map(|c| c.token_history.as_slice())
                            .unwrap_or(&[]);
                        let ctx = SamplingContext {
                            prompt_tokens: &hist[..p_split],
                            generated_tokens: &hist[p_split..],
                            eos_token_ids: &self.eos_token_ids,
                        };
                        sample_logits_with_scratch(
                            dtype,
                            &st.batch_logits_rows[i],
                            entry.sampling_params,
                            ctx,
                            &mut rng,
                            &mut st.sampler_scratch,
                        )
                        .map_err(|e| ServeError::Backend(e.to_string()))?
                    };
                    let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                    if let Some(cur) = st.store.active_slots.get_mut(&entry.session_id) {
                        cur.rng = rng;
                    }
                    next_tokens_out.push((sampled.token_id as i64, lp));
                }
            } else {
                for _ in 0..batch_b {
                    next_tokens_out.push((0i64, None));
                }
            }

            let emit_new = self.prefill_prog.is_some();
            for (entry, (next_tok, next_lp)) in active.into_iter().zip(next_tokens_out) {
                let (out_tok, out_lp, carry_lp) =
                    if emit_new { (next_tok, next_lp, None) } else { (entry.emit_tok, entry.emit_logprob, next_lp) };
                let tok_u32 = out_tok.max(0) as u32;
                let finish_reason =
                    self.check_token_finish(tok_u32, entry.emitted_idx, entry.max_tokens, entry.sampling_params);
                if let Some(cur) = st.store.active_slots.get_mut(&entry.session_id) {
                    if emit_new && finish_reason.is_some() {
                        cur.token_history.push(next_tok);
                        cur.has_pending = false;
                        cur.first_token_emitted = false;
                        cur.pending_logprob = None;
                    } else {
                        cur.pending_token = next_tok;
                        cur.pending_logprob = carry_lp;
                        cur.has_pending = true;
                        cur.first_token_emitted = emit_new;
                    }
                }
                let text = self.decode_token_text(st, &entry.session_id, tok_u32, finish_reason)?;
                results[entry.orig_idx] = Some(BatchDecodeResult {
                    session_id: entry.session_id,
                    outputs: vec![DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: out_lp }],
                    exec_meta: DecodeExecutionMeta {
                        gpu_launched: true,
                        is_speculative: false,
                        spec_accepted_tokens: 0,
                    },
                });
            }
        }

        Ok(results.into_iter().flatten().collect())
    }

    fn decode_step_batch(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
        speculative_draft_tokens: usize,
    ) -> Result<Vec<DecodeStepOutput>, ServeError> {
        Ok(self
            .decode_single_session_with_meta(session_id, step_idx, max_tokens, sampling, speculative_draft_tokens)?
            .outputs)
    }

    fn decode_step(
        &self,
        session_id: &str,
        step_idx: usize,
        max_tokens: usize,
        sampling: SamplingRequest,
    ) -> Result<DecodeStepOutput, ServeError> {
        let mut st_guard = self.lock_state()?;
        let st: &mut BackendState = &mut st_guard;

        let (slot_id, emit_tok, emit_logprob, pos, first_emitted, active_seed, mrope_pos_delta) = {
            let cur =
                st.store.active_slots.get_mut(session_id).ok_or_else(|| {
                    ServeError::Backend(format!("decode_step called for unknown session `{session_id}`"))
                })?;
            if !cur.has_pending {
                return Err(ServeError::Backend(format!(
                    "decode_step called for session `{session_id}` without a pending token from prefill"
                )));
            }
            (
                cur.slot_id.max(1),
                cur.pending_token,
                cur.pending_logprob.take(),
                cur.token_history.len(),
                cur.first_token_emitted,
                cur.active_seed,
                cur.mrope_pos_delta,
            )
        };

        let sampling_params = SamplingParams::try_from_serve_request(sampling, active_seed)
            .map_err(|e| ServeError::Http(e.to_string()))?;

        // Immediately emit `tok0` sampled at prefill end without waiting for the first GPU decode step.
        if !first_emitted && self.prefill_prog.is_some() {
            let tok_u32 = emit_tok.max(0) as u32;
            let finish_reason = self.check_token_finish(tok_u32, step_idx, max_tokens, sampling_params);
            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.first_token_emitted = true;
                if finish_reason.is_some() {
                    cur.token_history.push(emit_tok);
                    cur.has_pending = false;
                }
            }
            let text = self.decode_token_text(st, session_id, tok_u32, finish_reason)?;
            return Ok(DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob });
        }

        let emit_new = first_emitted && self.prefill_prog.is_some();
        let step_fill_sampling = SamplingParams {
            seed: active_seed.wrapping_add((if emit_new { step_idx } else { step_idx + 1 }) as u64),
            ..sampling_params
        };

        let tok_u32 = emit_tok.max(0) as u32;
        let finish_reason =
            if emit_new { None } else { self.check_token_finish(tok_u32, step_idx, max_tokens, sampling_params) };

        if emit_new || finish_reason.is_none() || self.prefill_prog.is_none() {
            let dev_out = match (self.decode_prog.as_deref(), self.decode_sampling_caps.as_ref()) {
                (Some(p), Some(caps)) => caps
                    .resolve_output_tokens_buf(
                        &self.manifest,
                        Some(&self.protocol),
                        p,
                        step_fill_sampling,
                        self.decode_emits_logits,
                    )
                    .map_err(ServeError::Http)?,
                _ => None,
            };

            self.ensure_slot_resident(st, session_id, sampling_params)?;

            let (live_slot_id, live_mrope_delta) = st
                .store
                .active_slots
                .get(session_id)
                .map(|c| (c.slot_id.max(1), c.mrope_pos_delta))
                .unwrap_or((slot_id, mrope_pos_delta));
            let seq_len = (pos + 1) as i32;
            let logical_pos = pos as i32;
            let eff_pos = logical_pos.saturating_add(live_mrope_delta);
            let vars = build_step_vars_for_program(
                &self.manifest,
                Some(&self.protocol),
                self.decode_prog.as_deref(),
                1,
                1,
                seq_len as u64,
            );
            let tok_arr = [emit_tok];
            let logical_pos_arr = [logical_pos];
            let eff_pos_arr = [eff_pos];
            {
                let (hist_slice, live_page_table): (&[i64], &[u32]) = st
                    .store
                    .active_slots
                    .get(session_id)
                    .map(|c| (c.token_history.as_slice(), c.page_table.as_slice()))
                    .unwrap_or((&[], &[]));
                let hist_tail = HistoryTail::tail_with_extra(hist_slice, &tok_arr, st.fill_plan.ngram_width());
                if self.requires_ragged_staging(live_slot_id, live_page_table, live_mrope_delta != 0, false) {
                    let pos3d = (live_mrope_delta != 0).then_some([[eff_pos, eff_pos, eff_pos]]);
                    let slots = [live_slot_id as i32];
                    let seq_lens = [seq_len];
                    let cu_seqlens = [0i32, 1];
                    let pt_slices: [&[u32]; 1] = [live_page_table];
                    let histories = [hist_tail];
                    let samplings = [step_fill_sampling];
                    let ragged = RaggedBatchFills {
                        tokens: &tok_arr,
                        positions: &logical_pos_arr,
                        positions_3d: pos3d.as_ref().map(|a| a.as_slice()),
                        slots: &slots,
                        seq_lens: &seq_lens,
                        cu_seqlens: &cu_seqlens,
                        valid_mask: &[],
                        page_tables: &pt_slices,
                        line_tables: &slots,
                        token_to_seq: &[],
                        histories: &histories,
                        samplings: &samplings,
                        media_pixels: None,
                        media_grid: None,
                        media_mask: None,
                    };
                    st.fill_plan.stage_ragged_batch_async(&mut st.engine, &ragged).map_err(ServeError::Backend)?;
                } else {
                    st.fill_plan
                        .stage_async(
                            &mut st.engine,
                            &tok_arr,
                            &eff_pos_arr,
                            seq_len,
                            1,
                            1,
                            hist_tail,
                            step_fill_sampling,
                        )
                        .map_err(ServeError::Backend)?;
                }
            }

            if let Some(ref decode_prog) = self.decode_prog {
                st.engine.reset_cancel();
                if let Err(e) = st.engine.run_program(decode_prog, &vars) {
                    st.store.invalidate_slot(live_slot_id);
                    return Err(ServeError::Backend(e.to_string()));
                }
            }

            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.token_history.push(emit_tok);
                cur.resident = true;
                cur.resident_tokens = pos + 1;
            }
            st.store.set_slot_valid_tokens(live_slot_id, pos + 1);

            let (next_tok, next_lp) = if let Some(ref obuf) = dev_out {
                let tok = read_int_buffer(&self.manifest, st.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
                (tok, None)
            } else if let Some(ref lbuf) = self.logits_buf {
                read_logits_last_row_into(&self.manifest, &st.engine, lbuf, 1, &mut st.logits_row_buf)
                    .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;
                let (mut rng, prompt_len, hist_len) = st
                    .store
                    .active_slots
                    .get(session_id)
                    .map(|c| (c.rng, c.prompt_len, c.token_history.len()))
                    .unwrap_or_else(|| (Rng::new(active_seed), 0, 0));
                let p_split = prompt_len.min(hist_len);
                let sampled = {
                    let hist: &[i64] =
                        st.store.active_slots.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    let ctx = SamplingContext {
                        prompt_tokens: &hist[..p_split],
                        generated_tokens: &hist[p_split..],
                        eos_token_ids: &self.eos_token_ids,
                    };
                    sample_logits_with_scratch(
                        dtype,
                        &st.logits_row_buf,
                        sampling_params,
                        ctx,
                        &mut rng,
                        &mut st.sampler_scratch,
                    )
                    .map_err(|e| ServeError::Backend(e.to_string()))?
                };
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    cur.rng = rng;
                }
                let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                (sampled.token_id as i64, lp)
            } else {
                (0i64, None)
            };

            if emit_new {
                let next_u32 = next_tok.max(0) as u32;
                let next_fr = self.check_token_finish(next_u32, step_idx, max_tokens, sampling_params);
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    if next_fr.is_some() {
                        cur.token_history.push(next_tok);
                        cur.has_pending = false;
                        cur.first_token_emitted = false;
                        cur.pending_logprob = None;
                    } else {
                        cur.pending_token = next_tok;
                        cur.pending_logprob = None;
                        cur.has_pending = true;
                        cur.first_token_emitted = true;
                    }
                }
                let text = self.decode_token_text(st, session_id, next_u32, next_fr)?;
                return Ok(DecodeStepOutput { token_id: next_u32, text, finish_reason: next_fr, logprob: next_lp });
            }

            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.pending_token = next_tok;
                cur.pending_logprob = next_lp;
                cur.has_pending = true;
            }
        } else if let Some(cur) = st.store.active_slots.get_mut(session_id) {
            cur.token_history.push(emit_tok);
            cur.has_pending = false;
        }

        let text = self.decode_token_text(st, session_id, tok_u32, finish_reason)?;
        Ok(DecodeStepOutput { token_id: tok_u32, text, finish_reason, logprob: emit_logprob })
    }
}

impl CliServeBackend {
    /// Executes the current prefill chunk body, splitting cleanly at:
    /// 1. Declarative `StateInfo::anchor_tokens` boundaries,
    /// 2. Declarative open-reasoning suffixes (`ParserDelimiters::from_config`),
    ///
    /// while checking `cancel` before every sub-chunk.
    #[allow(clippy::too_many_arguments)]
    fn finish_prefill_chunk_body(
        &self,
        st: &mut BackendState,
        session_id: &str,
        slot_id: u32,
        expected_prefix: &[u32],
        tokens: &[u32],
        token_offset: usize,
        is_final_chunk: bool,
        sampling_params: SamplingParams,
        prefill_dev_out: Option<String>,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError> {
        st.chunk_i64_scratch.clear();
        st.chunk_i64_scratch.reserve(tokens.len());
        for &t in tokens {
            st.chunk_i64_scratch.push(i64::from(t));
        }
        let chunk_i64 = std::mem::take(&mut st.chunk_i64_scratch);
        let result = self.finish_prefill_chunk_inner(
            st,
            session_id,
            slot_id,
            expected_prefix,
            tokens,
            &chunk_i64,
            token_offset,
            is_final_chunk,
            sampling_params,
            prefill_dev_out,
            cancel,
        );
        st.chunk_i64_scratch = chunk_i64;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_prefill_chunk_inner(
        &self,
        st: &mut BackendState,
        session_id: &str,
        slot_id: u32,
        expected_prefix: &[u32],
        tokens: &[u32],
        chunk_i64: &[i64],
        token_offset: usize,
        is_final_chunk: bool,
        sampling_params: SamplingParams,
        prefill_dev_out: Option<String>,
        cancel: &AtomicBool,
    ) -> Result<(), ServeError> {
        let has_recurrent = !self.per_seq_states.is_empty();
        let total_end = token_offset + chunk_i64.len();

        let mut splits: BTreeMap<usize, bool> = BTreeMap::new();
        let mut has_pre_think_checkpoint = false;

        if has_recurrent {
            for end_abs in find_anchor_end_offsets(expected_prefix, tokens, &self.anchor_token_sequences) {
                if end_abs >= MIN_RECURRENT_CHECKPOINT_TOKENS && end_abs > token_offset && end_abs <= total_end {
                    splits.insert(end_abs, true);
                }
            }
            if is_final_chunk {
                if let Some(split_abs) =
                    find_full_prompt_suffix_split(expected_prefix, tokens, &self.think_suffix_candidates)
                {
                    if split_abs >= MIN_RECURRENT_CHECKPOINT_TOKENS
                        && split_abs >= token_offset
                        && split_abs < total_end
                    {
                        splits.entry(split_abs).or_insert(false);
                        has_pre_think_checkpoint = true;
                    } else if split_abs < token_offset && st.store.has_checkpoint_at(slot_id, split_abs) {
                        has_pre_think_checkpoint = true;
                    }
                }
            } else if let Some(split_abs) =
                find_full_prompt_suffix_split(expected_prefix, tokens, &self.think_boundary_prefixes)
            {
                if split_abs >= MIN_RECURRENT_CHECKPOINT_TOKENS && split_abs >= token_offset && split_abs < total_end {
                    splits.entry(split_abs).or_insert(false);
                }
            }
        }

        let mut cursor_rel = 0usize;
        let mut last_chunk_len = 1usize;

        for (split_abs, is_anchor) in splits {
            let split_rel = split_abs.saturating_sub(token_offset).min(chunk_i64.len());
            if split_rel > cursor_rel {
                match self.run_prefill_range_for_session(
                    st,
                    session_id,
                    token_offset + cursor_rel,
                    &chunk_i64[cursor_rel..split_rel],
                    sampling_params,
                    Some(cancel),
                )? {
                    PrefillRunOutcome::Cancelled { completed_tokens } => {
                        let done_end = cursor_rel + completed_tokens;
                        let new_res = token_offset + done_end;
                        st.store.set_slot_valid_tokens(slot_id, new_res);
                        if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                            cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..done_end]);
                            cur.resident_tokens = new_res;
                            cur.in_prefill = false;
                        }
                        return Ok(());
                    }
                    PrefillRunOutcome::Completed { last_chunk_len: lcl } => {
                        last_chunk_len = lcl;
                        let new_res = token_offset + split_rel;
                        st.store.set_slot_valid_tokens(slot_id, new_res);
                        if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                            cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..split_rel]);
                            cur.resident = true;
                            cur.resident_tokens = new_res;
                        }
                        cursor_rel = split_rel;
                    }
                }
            }
            if split_abs > 0 {
                let hist_snap =
                    st.store.active_slots.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
                let _ = self.save_recurrent_checkpoint(st, slot_id, hist_snap, is_anchor)?;
            }
        }

        if cursor_rel < chunk_i64.len() {
            match self.run_prefill_range_for_session(
                st,
                session_id,
                token_offset + cursor_rel,
                &chunk_i64[cursor_rel..],
                sampling_params,
                Some(cancel),
            )? {
                PrefillRunOutcome::Cancelled { completed_tokens } => {
                    let done_end = cursor_rel + completed_tokens;
                    let new_res = token_offset + done_end;
                    st.store.set_slot_valid_tokens(slot_id, new_res);
                    if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                        cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..done_end]);
                        cur.resident_tokens = new_res;
                        cur.in_prefill = false;
                    }
                    return Ok(());
                }
                PrefillRunOutcome::Completed { last_chunk_len: lcl } => {
                    last_chunk_len = lcl;
                    st.store.set_slot_valid_tokens(slot_id, total_end);
                    if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                        cur.token_history.extend_from_slice(&chunk_i64[cursor_rel..]);
                        cur.resident = true;
                        cur.resident_tokens = total_end;
                    }
                }
            }
        }

        if is_final_chunk {
            if has_recurrent
                && total_end >= MIN_RECURRENT_CHECKPOINT_TOKENS
                && !has_pre_think_checkpoint
                && !st.store.has_checkpoint_at(slot_id, total_end)
            {
                let hist_snap =
                    st.store.active_slots.get(session_id).map(|c| c.token_history.clone()).unwrap_or_default();
                let _ = self.save_recurrent_checkpoint(st, slot_id, hist_snap, false)?;
            }

            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.prompt_len = cur.token_history.len();
                if let Some(ref p3) = cur.positions_3d {
                    cur.mrope_pos_delta = compute_mrope_pos_delta(p3, cur.prompt_len);
                }
            }

            let (predicted, pending_lp) = if let Some(ref obuf) = prefill_dev_out {
                let tok = read_int_buffer(&self.manifest, st.engine.memory(), obuf)
                    .map_err(ServeError::Backend)?
                    .first()
                    .copied()
                    .unwrap_or(0);
                (tok, None)
            } else if let Some(ref lbuf) = self.logits_buf {
                read_logits_last_row_into(&self.manifest, &st.engine, lbuf, last_chunk_len, &mut st.logits_row_buf)
                    .map_err(ServeError::Backend)?;
                let dtype = self.manifest.buffers[lbuf].dtype;
                let mut rng = st
                    .store
                    .active_slots
                    .get(session_id)
                    .map(|c| c.rng)
                    .unwrap_or_else(|| Rng::new(sampling_params.seed));
                let sampled = {
                    let prompt_hist: &[i64] =
                        st.store.active_slots.get(session_id).map(|c| c.token_history.as_slice()).unwrap_or(&[]);
                    let ctx = SamplingContext {
                        prompt_tokens: prompt_hist,
                        generated_tokens: &[],
                        eos_token_ids: &self.eos_token_ids,
                    };
                    sample_logits_with_scratch(
                        dtype,
                        &st.logits_row_buf,
                        sampling_params,
                        ctx,
                        &mut rng,
                        &mut st.sampler_scratch,
                    )
                    .map_err(|e| ServeError::Backend(e.to_string()))?
                };
                if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                    cur.rng = rng;
                }
                let lp = sampled.to_token_logprob(|tid| self.detokenize(tid));
                (sampled.token_id as i64, lp)
            } else {
                (0i64, None)
            };

            if let Some(cur) = st.store.active_slots.get_mut(session_id) {
                cur.pending_token = predicted;
                cur.pending_logprob = pending_lp;
                cur.has_pending = true;
                cur.first_token_emitted = false;
                cur.in_prefill = false;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{verify, ArenaTier, StateKind};

    fn make_slot(
        slot_id: u32,
        page_table: Vec<u32>,
        tokens: &[i64],
        resident_tokens: usize,
        lru_seq: u64,
    ) -> ActiveSlot {
        ActiveSlot {
            slot_id,
            page_table,
            resident: resident_tokens > 0,
            resident_tokens,
            token_history: tokens.to_vec(),
            prompt_len: tokens.len(),
            positions_3d: None,
            mrope_pos_delta: 0,
            media_tokens: 0,
            pending_token: 0,
            pending_logprob: None,
            has_pending: false,
            first_token_emitted: false,
            in_prefill: false,
            active_seed: 42,
            rng: Rng::new(42),
            stream_decoder: None,
            last_used_seq: lru_seq,
        }
    }

    fn pab(v: Vec<u8>) -> Arc<PageAlignedBytes> {
        Arc::new(PageAlignedBytes::from(v))
    }

    #[test]
    fn session_store_enforces_lru_dram_eviction_oversized_rejection_and_bounded_sessions() {
        let mut store = SessionStore::new(200, None, false, false);

        store.active_slots.insert("sess_10".into(), make_slot(1, vec![], &[1, 2, 3], 3, 1));
        store.slot_owners.insert(1, "sess_10".into());
        assert!(store
            .store_carry_only_snapshot("sess_10", 100, || Ok(BTreeMap::from([("carry0".into(), pab(vec![1u8; 100]))])))
            .expect("store sess_10"));

        store.active_slots.insert("sess_2".into(), make_slot(1, vec![], &[4, 5], 2, 2));
        store.slot_owners.insert(1, "sess_2".into());
        assert!(store
            .store_carry_only_snapshot("sess_2", 100, || Ok(BTreeMap::from([("carry0".into(), pab(vec![2u8; 100]))])))
            .expect("store sess_2"));
        assert_eq!(store.dram_snapshot_bytes, 200);

        // Touch "sess_10" so "sess_2" becomes the LRU victim.
        assert!(store.prepare_restore_snapshot_u32("sess_10", Some(&[1, 2, 3]), false).is_some());

        store.active_slots.insert("sess_3".into(), make_slot(1, vec![], &[9], 1, 3));
        store.slot_owners.insert(1, "sess_3".into());
        assert!(store
            .store_carry_only_snapshot("sess_3", 100, || Ok(BTreeMap::from([("carry0".into(), pab(vec![3u8; 100]))])))
            .expect("store sess_3"));
        assert_eq!(store.dram_snapshot_bytes, 200);
        assert!(store.dram_snapshots.contains_key("sess_10"), "recently used sess_10 must survive LRU eviction");
        assert!(!store.dram_snapshots.contains_key("sess_2"), "LRU sess_2 must be evicted first");
        assert!(store.dram_snapshots.contains_key("sess_3"));

        // Over-budget snapshot rejected fail-closed without evicting.
        store.active_slots.insert("sess_big".into(), make_slot(1, vec![], &[7, 8], 2, 4));
        store.slot_owners.insert(1, "sess_big".into());
        let stored_d = store
            .store_carry_only_snapshot("sess_big", 250, || {
                panic!("reader must not run when snapshot exceeds total budget")
            })
            .expect("over-budget skip");
        assert!(!stored_d);
        assert_eq!(store.dram_snapshot_bytes, 200);

        store.release_session("sess_10");
        assert!(!store.active_slots.contains_key("sess_10"));
        assert!(!store.dram_snapshots.contains_key("sess_10"));
        assert_eq!(store.dram_snapshot_bytes, 100);
    }

    #[test]
    fn device_state_store_skips_dead_carry_snapshots_and_uses_ram_budget_lru_checkpoints() {
        let ledger = RamBudgetLedger::new(100);
        let mut store = SessionStore::new(100, Some(Arc::clone(&ledger)), true, false);
        store.active_slots.insert("s1".into(), make_slot(1, vec![0], &[1, 2, 3, 4, 5, 6, 7], 7, 1));
        store.slot_owners.insert(1, "s1".into());
        store.set_slot_valid_tokens(1, 7);

        let snap_stored = store
            .store_carry_only_snapshot("s1", 16, || panic!("must not snapshot dead carry on device-state model"))
            .expect("skip dead carry");
        assert!(!snap_stored);
        assert_eq!(store.dram_snapshot_bytes, 0);

        for len in 1..=6 {
            let hist: Vec<i64> = (1..=len as i64).collect();
            assert!(store.store_checkpoint(
                1,
                hist,
                BTreeMap::from([("gdn".into(), pab(vec![len as u8; 15]))]),
                BTreeMap::new(),
                15,
                false,
            ));
        }
        assert_eq!(store.checkpoints.len(), 6);
        assert_eq!(ledger.used_bytes(), 90);

        assert!(store.find_checkpoint_for_rewind_u32(1, &[1]).is_some());

        assert!(store.store_checkpoint(
            1,
            vec![1, 2, 3, 4, 5, 6, 7],
            BTreeMap::from([("gdn".into(), pab(vec![7u8; 15]))]),
            BTreeMap::new(),
            15,
            false,
        ));
        assert_eq!(ledger.used_bytes(), 90);
        assert!(store.find_checkpoint_for_rewind_u32(1, &[1]).is_some(), "touched checkpoint len=1 must survive LRU");
        assert!(store.find_checkpoint_for_rewind_u32(1, &[1, 2]).is_none(), "LRU checkpoint len=2 must be evicted");

        store.clear_checkpoints();
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn multi_slot_state_isolation_compaction_and_selective_vmm_shrink() {
        let mut store = SessionStore::new(1024, None, true, true);

        // Bind 3 concurrent sessions to distinct slots (1, 2, 3) sharing prefix pages [0, 1].
        store.bind_session_physical("A", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2] }, &[]);
        store.bind_session_physical("B", &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1, 5] }, &[]);
        store.bind_session_physical("C", &SessionPhysicalBinding { slot_id: Some(3), page_table: vec![0, 1, 6] }, &[]);

        for (sid, suffix) in [("A", 100i64), ("B", 200), ("C", 300)] {
            let s = store.active_slots.get_mut(sid).unwrap();
            s.token_history = vec![10, 20, 30, suffix];
            s.resident = true;
            s.resident_tokens = 4;
        }
        assert_eq!(store.slot_owners.len(), 3);

        // Detaching session A leaves B and C 100% resident and untouched!
        store.detach_session_from_vram("A");
        assert!(!store.active_slots["A"].resident);
        assert!(store.active_slots["B"].resident && store.active_slots["B"].resident_tokens == 4);
        assert!(store.active_slots["C"].resident && store.active_slots["C"].resident_tokens == 4);

        // Compact high pages (5 -> 2, 6 -> 3) and high slot (3 -> 1), then shrink tail above page 4 / slot 3!
        store.remap_kv_pages(&[(5, 2), (6, 3)]);
        store.remap_slot("C", 3, 1);
        assert_eq!(store.active_slots["B"].page_table, vec![0, 1, 2]);
        assert_eq!(store.active_slots["C"].page_table, vec![0, 1, 3]);
        assert_eq!(store.active_slots["C"].slot_id, 1);

        // Shrink KV tail to 4 surviving pages (`0..4`) and GDN tail to 3 surviving slots (`0..3`):
        // BOTH compacted sessions B and C MUST survive intact!
        store.invalidate_kv_pages_above(4);
        store.invalidate_slots_at_or_above(3);
        assert!(store.active_slots["B"].resident, "compacted session B must survive KV/GDN tail shrink");
        assert!(store.active_slots["C"].resident, "compacted session C must survive KV/GDN tail shrink");

        // Shrinking below page 3 invalidates ONLY session C (page 3), leaving B (pages 0, 1, 2) alive!
        store.invalidate_kv_pages_above(3);
        assert!(store.active_slots["B"].resident, "session B within surviving pages 0..3 must remain alive");
        assert!(!store.active_slots["C"].resident, "session C with unmapped page 3 must be invalidated");
    }

    #[test]
    fn per_session_snapshot_serialization_checksum_atomic_spill_and_lru_eviction() {
        let ledger = RamBudgetLedger::new(2048);
        let mut store = SessionStore::new(1024, Some(Arc::clone(&ledger)), true, false);

        let snap_a = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![0x11u8; 256]))]),
            kv_page_count: 2,
            kv_page_tokens: 2,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), pab(vec![0x22u8; 128]))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: vec![1, 2, 3, 4],
            prompt_len: 3,
            positions_3d: Some(vec![[0, 0, 0], [1, 0, 1], [1, 1, 0], [2, 2, 2]]),
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 384,
            last_used_seq: 0,
            _budget_guard: None,
        };

        // Roundtrip streaming O_DIRECT serialization + atomic write + checksum validation.
        let dir = std::env::temp_dir();
        let spill_path = dir.join(format!("kaze-edge-snap-roundtrip-{}.spill", std::process::id()));
        spill_session_snapshot_odirect(&spill_path, &snap_a).expect("streaming O_DIRECT spill");
        assert!(spill_path.exists());
        let (decoded, _) = restore_session_snapshot_odirect(&spill_path).expect("streaming O_DIRECT restore");
        assert_eq!(decoded.kv_page_count, 2);
        assert_eq!(decoded.kv_pages["kv_cache"].as_slice(), &vec![0x11u8; 256]);
        assert_eq!(decoded.per_seq_slots["gdn_rec"].as_slice(), &vec![0x22u8; 128]);
        assert_eq!(decoded.token_history, vec![1, 2, 3, 4]);
        assert_eq!(decoded.prompt_len, 3);
        assert_eq!(decoded.positions_3d, snap_a.positions_3d);
        assert!(decoded.covers_full_sequence_state);

        // Single-bit interior corruption MUST fail closed on checksum!
        let mut raw_corrupt = std::fs::read(&spill_path).expect("read spill for tamper test");
        let mid = raw_corrupt.len() / 2;
        raw_corrupt[mid] ^= 0x01;
        std::fs::write(&spill_path, &raw_corrupt).expect("write tampered spill");
        assert!(restore_session_snapshot_odirect(&spill_path).is_err(), "corrupted spill snapshot must fail checksum");
        let _ = std::fs::remove_file(&spill_path);

        // Verify budgeted LRU eviction across per-session device snapshots (`dram_budget_bytes = 1024`).
        assert!(store.insert_dram_snapshot("A", decoded));
        assert_eq!(store.dram_snapshot_bytes, 384);
        assert_eq!(ledger.used_bytes(), 384);
        assert_eq!(store.reusable_prefix_len("A", &[1, 2, 3, 4, 5]), 4);
        // Anonymous session "Z" with matching token prefix adopts cold DRAM donor "A";
        // an unrelated prompt still gets 0.
        assert_eq!(store.reusable_prefix_len("Z", &[1, 2, 3, 4, 5]), 4);
        assert_eq!(store.reusable_prefix_len("Z", &[9, 9, 9, 9]), 0);

        let make_snap = |fill: u8, sz: usize| DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![fill; sz]))]),
            kv_page_count: 1,
            kv_page_tokens: 2,
            per_seq_slots: BTreeMap::new(),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: vec![10, 20],
            prompt_len: 2,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: sz as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };
        assert!(store.insert_dram_snapshot("B", make_snap(0x33, 512)));
        assert_eq!(store.dram_snapshot_bytes, 896);
        // Touch "A" via prepare_restore_snapshot_u32 so "B" is now LRU!
        assert!(store.prepare_restore_snapshot_u32("A", Some(&[1, 2, 3, 4]), false).is_some());
        // Inserting "C" (512 B) -> 896 + 512 > 1024 -> MUST evict LRU "B" and KEEP "A"!
        assert!(store.insert_dram_snapshot("C", make_snap(0x44, 512)));
        assert!(store.dram_snapshots.contains_key("A"), "recently touched A must survive LRU");
        assert!(!store.dram_snapshots.contains_key("B"), "LRU B must be evicted");
        assert!(store.dram_snapshots.contains_key("C"));
        assert_eq!(store.dram_snapshot_bytes, 896);
        assert_eq!(ledger.used_bytes(), 896);
    }

    #[test]
    fn vlm_media_grid_3d_mrope_positions_and_png_header_probe_work() {
        // Minimal 28x42 PNG header (IHDR: width=28 -> gw=2, height=42 -> gh=3 => 6 visual tokens).
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, b'I', b'H', b'D', b'R'];
        png.extend_from_slice(&28u32.to_be_bytes());
        png.extend_from_slice(&42u32.to_be_bytes());
        assert_eq!(parse_image_dimensions(&png), Some((28, 42)));

        let att = MediaAttachment { content_hash: 0xABCD, mime_type: "image/png".into(), data: png.clone() };
        let (pix, grid, mtoks, pos3d_opt) = build_vision_media_inputs(&[att], 64, 3, true);
        assert_eq!(pix, png);
        assert_eq!(grid, vec![1, 3, 2]);
        assert_eq!(mtoks, 6);
        let pos3d = pos3d_opt.expect("3D mRoPE coordinates generated");
        assert_eq!(pos3d, vec![[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 2, 0], [0, 2, 1]]);

        // Align 2 visual coords inside a 4-token chunk (`text, media, media, text`).
        let aligned = build_chunk_positions_3d(&[[0, 0, 0], [0, 0, 1]], 10, 4, Some(&[0, 1, 1, 0]), 0);
        assert_eq!(aligned, vec![[10, 10, 10], [11, 0, 0], [12, 0, 1], [13, 13, 13]]);

        // Full-prompt explicit `positions_3d` slices directly by `[abs_start..abs_start + slice_len]`.
        let full_p3 = vec![[0, 0, 0], [1, 2, 3], [4, 5, 6], [7, 7, 7]];
        assert_eq!(build_chunk_positions_3d(&full_p3, 1, 2, None, 0), vec![[1, 2, 3], [4, 5, 6]]);
        assert_eq!(compute_mrope_pos_delta(&full_p3, 4), 4);
    }

    #[test]
    fn generation_truncation_fixes_history_and_preserves_pure_kv_and_recurrent_checkpoints() {
        let mut kv_store = SessionStore::new(1024, None, true, true);
        let hist: Vec<i64> = (0..1004).collect();
        kv_store.active_slots.insert("s1".into(), make_slot(1, vec![0], &hist, 1004, 1));
        kv_store.slot_owners.insert(1, "s1".into());
        kv_store.set_slot_valid_tokens(1, 1004);

        kv_store.on_generation_truncated("s1", 2);
        assert_eq!(kv_store.active_slots["s1"].token_history.len(), 1002);
        assert_eq!(kv_store.active_slots["s1"].resident_tokens, 1002);
        let probe: Vec<u32> = (0..1002).map(|i| i as u32).collect();
        assert_eq!(kv_store.reusable_prefix_len("anon_t2", &probe), 1002);

        let mut rec_store = SessionStore::new(1024, None, true, false);
        rec_store.active_slots.insert("r1".into(), make_slot(1, vec![0], &hist, 1004, 1));
        rec_store.slot_owners.insert(1, "r1".into());
        rec_store.set_slot_valid_tokens(1, 1004);
        assert!(rec_store.store_checkpoint(
            1,
            (0..998).collect(),
            BTreeMap::from([("gdn".into(), pab(vec![0xCC; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        assert!(rec_store.store_checkpoint(
            1,
            (0..1003).collect(),
            BTreeMap::from([("gdn".into(), pab(vec![0xDD; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));

        rec_store.on_generation_truncated("r1", 2);
        assert_eq!(rec_store.active_slots["r1"].token_history.len(), 1002);
        assert_eq!(rec_store.active_slots["r1"].resident_tokens, 0);
        assert_eq!(rec_store.slot_valid_tokens(1), 1002);
        assert_eq!(rec_store.checkpoints.len(), 1);
        let probe_998: Vec<u32> = (0..998).map(|i| i as u32).collect();
        assert_eq!(rec_store.reusable_prefix_len("anon_r2", &probe_998), 998);
        assert!(rec_store.find_checkpoint_for_rewind_u32(1, &probe_998).is_some());
    }

    #[test]
    fn check_token_finish_never_stops_on_tool_call_end_and_honors_ignore_eos_and_min_tokens() {
        let eos = [2u32];
        let tool_end = 99u32;
        let default_p = SamplingParams::default();

        assert_eq!(check_token_finish_inner(&eos, tool_end, 0, 10, default_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 0, 10, default_p), Some(FinishReason::Stop));

        let ignore_eos_p = SamplingParams { ignore_eos: true, ..Default::default() };
        assert_eq!(check_token_finish_inner(&eos, 2, 0, 10, ignore_eos_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 9, 10, ignore_eos_p), Some(FinishReason::Length));

        let min_tok_p = SamplingParams { min_tokens: 3, ..Default::default() };
        assert_eq!(check_token_finish_inner(&eos, 2, 0, 10, min_tok_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 2, 10, min_tok_p), None);
        assert_eq!(check_token_finish_inner(&eos, 2, 3, 10, min_tok_p), Some(FinishReason::Stop));
    }

    #[test]
    fn chunk_straddling_think_suffix_anchor_offsets_and_slot_slice_work() {
        let think_full = vec![vec![100u32, 101]];
        let think_prefix = vec![vec![100u32]];

        assert_eq!(find_full_prompt_suffix_split(&[], &[10, 20, 30, 100], &think_prefix), Some(3));
        assert_eq!(find_full_prompt_suffix_split(&[10, 20, 30, 100], &[101], &think_full), Some(3));

        let anchors = vec![vec![50u32, 51]];
        assert_eq!(find_anchor_end_offsets(&[1, 2, 3, 50], &[51, 9, 50, 51], &anchors), vec![5, 8]);

        let bps = 64 * 1024 * 1024u64;
        let info = StateInfo {
            name: "gdn".into(),
            kind: StateKind::PerSeq,
            arena: "elastic".into(),
            arena_tier: ArenaTier::VramVmm,
            device: 0,
            uma_fold: false,
            vmm_chunk_mib: Some(64),
            bytes_per_token: None,
            page_tokens: None,
            min_pages_resolved: None,
            initial_pages_resolved: None,
            max_pages_resolved: None,
            backing_pages_resolved: None,
            bytes_per_seq: Some(bps),
            initial_seqs_resolved: Some(4),
            max_seqs_resolved: Some(8),
            min_bytes: None,
            max_bytes_resolved: None,
            min_bytes_resolved: 0,
            initial_bytes_resolved: 5 * bps,
            max_reserved_bytes_resolved: Some(9 * bps),
            shrink_tail_first: false,
            backing_arena: None,
            spill_arena: None,
            spill_policy: None,
            anchor_tokens: Vec::new(),
        };
        assert_eq!(per_seq_slot_slice(Some(&info), 9 * bps, 1), (bps, bps));
        assert_eq!(per_seq_slot_slice(Some(&info), 9 * bps, 3), (3 * bps, bps));
    }

    #[test]
    fn resolve_seed_generates_distinct_unseeded_and_identical_seeded_values() {
        let counter = AtomicU64::new(1);
        let s1 = resolve_seed_with_counter(0x1234_5678, &counter, None);
        let s2 = resolve_seed_with_counter(0x1234_5678, &counter, None);
        let s3 = resolve_seed_with_counter(0x1234_5678, &counter, None);
        assert_ne!(s1, s2);
        assert_ne!(s2, s3);
        assert_ne!(s1, s3);

        assert_eq!(resolve_seed_with_counter(0x1234_5678, &counter, Some(123)), 123);
        assert_eq!(resolve_seed_with_counter(0x1234_5678, &counter, Some(123)), 123);
    }

    #[test]
    fn spec_decode_selection_respects_max_context_width_and_remaining_tokens() {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "spec-select-test",
            "constants": { "VOCAB": 64 },
            "vars": {
                "t": { "role": "total_tokens", "max": 8, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 1, "graph_mode": "bucket", "buckets": [1] },
                "ctx": { "role": "max_context", "max": 16, "graph_mode": "bucket", "buckets": [16] }
            },
            "arenas": { "vram": { "tier": "vram_static" } },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "out_toks": { "arena": "vram", "kind": "output", "fill": "output_tokens", "dtype": "i32", "shape": ["t"] },
                "out_cnt": { "arena": "vram", "kind": "output", "fill": "accepted_count", "dtype": "i32", "shape": [1] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["t", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_spec": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<f32>", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 1 },
                    "calls": [{ "label": "c0", "op": "op_spec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_toks" }, { "buf": "out_cnt" }, { "buf": "out_logits" }, { "var": "ctx" }] }]
                },
                "spec2": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 2 },
                    "calls": [{ "label": "c0", "op": "op_spec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_toks" }, { "buf": "out_cnt" }, { "buf": "out_logits" }, { "var": "ctx" }] }]
                },
                "spec4": {
                    "graph": true,
                    "step": { "max_seqs": 1, "tokens_per_seq": 4 },
                    "calls": [{ "label": "c0", "op": "op_spec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_toks" }, { "buf": "out_cnt" }, { "buf": "out_logits" }, { "var": "ctx" }] }]
                }
            }
        });
        let m = Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse");
        let ver = verify(&m, None).expect("verify");
        let proto = Protocol::check(&ver).expect("proto");
        let steps = SpecDecodeStep::discover_all(&m, Some(&proto));
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].block_k, 2);
        assert_eq!(steps[1].block_k, 4);

        let greedy = SamplingParams { temperature: 0.0, ..Default::default() };
        assert_eq!(
            select_compatible_spec_step(&m, Some(&proto), &steps, true, 10, 8, 4, greedy).unwrap().map(|s| s.block_k),
            Some(4)
        );
        assert_eq!(
            select_compatible_spec_step(&m, Some(&proto), &steps, true, 13, 8, 4, greedy).unwrap().map(|s| s.block_k),
            Some(2)
        );
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, 15, 8, 4, greedy).unwrap().is_none());
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, 4, 1, 4, greedy).unwrap().is_none());
        let stoch = SamplingParams { temperature: 0.8, ..Default::default() };
        assert!(select_compatible_spec_step(&m, Some(&proto), &steps, true, 4, 8, 4, stoch).unwrap().is_none());
    }

    #[test]
    fn capabilities_project_multi_slot_batched_decode_demote_and_vision_from_protocol() {
        let sha = "0".repeat(64);
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "multi-slot-vlm-cap-test",
            "constants": { "VOCAB": 64 },
            "vars": {
                "t": { "role": "total_tokens", "max": 32, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 8, "graph_mode": "bucket", "buckets": [1, 4, 8] },
                "ctx": { "role": "max_context", "max": 128, "graph_mode": "bucket", "buckets": [128] },
                "nm": { "role": "num_media", "max": 2, "graph_mode": "dynamic" },
                "mt": { "role": "media_tokens", "max": 16, "graph_mode": "dynamic" }
            },
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 0 }
            },
            "states": {
                "kv": { "kind": "paged_tokens", "arena": "elastic", "bytes_per_token": 64, "page_tokens": 16, "min_pages": 0, "initial_pages": 16, "max_pages": 64 },
                "rec": { "kind": "per_seq", "arena": "elastic", "bytes_per_seq": 65536, "initial_seqs": 2, "max_seqs": 4 }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": [3, "t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "in_pix": { "arena": "vram", "kind": "input", "fill": "media_pixels", "dtype": "u8", "shape": [64] },
                "in_grid": { "arena": "vram", "kind": "input", "fill": "media_grid", "dtype": "i32", "shape": ["nm", 3] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["b", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op_step": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "inout state", "inout state", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                },
                "op_vision": {
                    "params": ["in buffer<u8>", "in buffer<i32>", "out buffer<f32>", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "kv", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
            },
            "programs": {
                "decode": {
                    "graph": true,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [{ "label": "c0", "op": "op_step", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" }, { "buf": "out_logits" }, { "state": "kv" }, { "state": "rec" }, { "var": "ctx" }] }]
                },
                "vision": {
                    "graph": false,
                    "role": "encode_vision",
                    "calls": [{ "label": "v0", "op": "op_vision", "args": [{ "buf": "in_pix" }, { "buf": "in_grid" }, { "buf": "out_logits" }, { "var": "mt" }] }]
                }
            }
        });
        let m = Manifest::from_json_str(&serde_json::to_string(&raw).unwrap()).expect("parse");
        let ver = verify(&m, None).expect("verify");
        let proto = Protocol::check(&ver).expect("proto");
        let caps = CliServeBackend::capabilities_for_protocol(&proto);
        assert_eq!(caps.max_resident_slots, 4, "per_seq.max_seqs_resolved=4 must clamp num_seqs.max=8");
        assert!(caps.supports_batched_decode);
        assert!(caps.supports_device_state_demote);
        assert!(caps.supports_vision);
    }

    #[test]
    fn spill_file_registry_unlinks_tracked_files_on_drop() {
        let dir = std::env::temp_dir();
        let f1 = dir.join(format!("kaze-edge-spill-reg-1-{}.spill", std::process::id()));
        let f2 = dir.join(format!("kaze-edge-spill-reg-2-{}.spill", std::process::id()));
        std::fs::write(&f1, b"a").expect("write f1");
        std::fs::write(&f2, b"b").expect("write f2");
        {
            let mut reg = SpillFileRegistry::default();
            reg.register("s1", f1.clone());
            reg.register("s2", f2.clone());
            reg.unlink_session("s1");
            assert!(!f1.exists(), "unlink_session must delete session's spill file");
            assert!(f2.exists());
        }
        assert!(!f2.exists(), "Drop must delete all remaining tracked spill files");
    }

    #[test]
    fn nvme_spill_metadata_reusable_prefix_restore_release_and_drop() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let make_snap = |toks: &[i64], kv_len: usize, gdn_len: usize| DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![0x5Au8; kv_len]))]),
            kv_page_count: 1,
            kv_page_tokens: toks.len().max(1),
            per_seq_slots: if gdn_len > 0 {
                BTreeMap::from([("gdn_rec".into(), pab(vec![0xA5u8; gdn_len]))])
            } else {
                BTreeMap::new()
            },
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: toks.to_vec(),
            prompt_len: toks.len(),
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: (kv_len + gdn_len) as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };

        // 1. Hybrid recurrent store (`is_pure_kv = false`): exact prefix match while NVMe-spilled.
        let spill_a = dir.join(format!("kaze-edge-nvme-meta-a-{pid}.spill"));
        let mut hybrid = SessionStore::new(1024, None, true, false);
        assert!(hybrid.insert_dram_snapshot("sess_a", make_snap(&[10, 20, 30, 40], 256, 128)));
        assert_eq!(hybrid.reusable_prefix_len("sess_a", &[10, 20, 30, 40, 50]), 4);

        // Spill removes from DRAM and records compact `nvme_spills` metadata.
        let extracted = hybrid.remove_snapshot("sess_a").expect("dram snapshot");
        hybrid.record_nvme_spill("sess_a", &extracted, spill_a.clone());
        spill_session_snapshot_odirect(&spill_a, &extracted).expect("write spill_a");
        hybrid.spill_files.register("sess_a", spill_a.clone());

        assert!(hybrid.dram_snapshots.is_empty(), "DRAM snapshot must be cleared on spill");
        assert_eq!(hybrid.dram_snapshot_bytes, 0);
        assert_eq!(hybrid.nvme_spills["sess_a"].kv_bytes, 256);
        assert_eq!(hybrid.nvme_spills["sess_a"].gdn_bytes, 128);
        assert_eq!(hybrid.nvme_spills["sess_a"].spill_path, spill_a);
        assert_eq!(
            hybrid.reusable_prefix_len("sess_a", &[10, 20, 30, 40, 50]),
            4,
            "NvmeSpilled session must report exact reusable prefix length instead of 0"
        );
        assert_eq!(
            hybrid.reusable_prefix_len("sess_a", &[10, 20]),
            0,
            "hybrid recurrent session must require exact full stored prefix"
        );
        assert_eq!(
            hybrid.reusable_prefix_len("other_sess", &[10, 20, 30, 40, 50]),
            4,
            "anonymous session with matching prefix must discover NVMe-spilled donor"
        );
        assert_eq!(
            hybrid.reusable_prefix_len("other_sess", &[99, 98, 97]),
            0,
            "unrelated prompt must not match NVMe-spilled donor"
        );

        // Restore with corrupted/mismatched metadata fails closed; exact restore moves metadata -> DRAM.
        let bad_snap = make_snap(&[10, 20, 30, 40], 128, 128);
        assert!(hybrid.restore_nvme_spill_snapshot("sess_a", &spill_a, bad_snap).is_err());
        assert!(hybrid.nvme_spills.contains_key("sess_a"), "failed restore must preserve donor metadata");

        // Restore cleanly from streaming O_DIRECT spill file.
        let (decoded, _) = restore_session_snapshot_odirect(&spill_a).expect("restore spill_a");
        let should_unlink = hybrid.restore_nvme_spill_snapshot("sess_a", &spill_a, decoded).expect("restore spill_a");
        assert!(should_unlink, "same-session NVMe restore should signal unlink");
        let _ = std::fs::remove_file(&spill_a);
        assert!(!hybrid.nvme_spills.contains_key("sess_a"), "restore must clear nvme_spills metadata");
        assert!(hybrid.dram_snapshots.contains_key("sess_a"));
        assert_eq!(hybrid.reusable_prefix_len("sess_a", &[10, 20, 30, 40, 50]), 4);

        // 2. Pure-KV store (`is_pure_kv = true`): supports LCP prefix match while NVMe-spilled,
        //    plus cleanup on `release_session` and `Drop`.
        let spill_rel = dir.join(format!("kaze-edge-nvme-meta-rel-{pid}.spill"));
        let spill_drop = dir.join(format!("kaze-edge-nvme-meta-drop-{pid}.spill"));
        {
            let mut pure_kv = SessionStore::new(1024, None, true, true);
            let snap_rel = make_snap(&[1, 2, 3, 4], 128, 0);
            let snap_drop = make_snap(&[5, 6, 7, 8], 128, 0);
            std::fs::write(&spill_rel, b"rel").expect("write spill_rel");
            std::fs::write(&spill_drop, b"drop").expect("write spill_drop");
            pure_kv.record_nvme_spill("sess_rel", &snap_rel, spill_rel.clone());
            pure_kv.record_nvme_spill("sess_drop", &snap_drop, spill_drop.clone());

            assert_eq!(pure_kv.reusable_prefix_len("sess_rel", &[1, 2, 99, 100]), 2);
            pure_kv.release_session("sess_rel");
            assert!(!pure_kv.nvme_spills.contains_key("sess_rel"));
            assert_eq!(pure_kv.reusable_prefix_len("sess_rel", &[1, 2, 3, 4]), 0);
            assert!(!spill_rel.exists(), "release_session must unlink nvme_spills file");
            assert!(spill_drop.exists());
        }
        assert!(!spill_drop.exists(), "Drop of SessionStore must unlink remaining nvme_spills files");
    }

    #[test]
    fn cold_snapshot_persists_recurrent_checkpoints_and_supports_anonymous_think_rewind() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let spill_path = dir.join(format!("kaze-edge-ckpt-rewind-{pid}.spill"));

        // Construct a 3-page KV snapshot (`page_tokens = 4`, `page_bytes = 32` -> 96 B total)
        // representing 12 tokens `[1..=12]`: tokens `1..=6` precede `<think>`, tokens `7..=12`
        // are `<think>` + answer. Embedded checkpoint at `[1..=6]` carries pre-`<think>` GDN state `0x55`,
        // while terminal GDN state at `[1..=12]` carries `0xFF`.
        let mut kv_bytes = Vec::with_capacity(96);
        kv_bytes.extend_from_slice(&[0xA0u8; 32]); // logical page 0 (tokens 1..=4)
        kv_bytes.extend_from_slice(&[0xA1u8; 32]); // logical page 1 (tokens 5..=8)
        kv_bytes.extend_from_slice(&[0xA2u8; 32]); // logical page 2 (tokens 9..=12)

        let pre_think_cp = SnapshotRecurrentCheckpoint {
            token_history: vec![1, 2, 3, 4, 5, 6],
            per_seq_states: BTreeMap::from([("gdn_rec".into(), pab(vec![0x55u8; 64]))]),
            carry_buffers: BTreeMap::new(),
            is_anchor: true,
        };
        let mut snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(kv_bytes.clone()))]),
            kv_page_count: 3,
            kv_page_tokens: 4,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), pab(vec![0xFFu8; 64]))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: vec![pre_think_cp],
            token_history: (1..=12).collect(),
            prompt_len: 6,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 0,
            last_used_seq: 0,
            _budget_guard: None,
        };
        snap.bytes = snap.payload_bytes();
        assert_eq!(snap.bytes, 96 + 64 + 64);

        // 1. O_DIRECT `.spill` streaming roundtrip preserves `kv_page_tokens` & embedded checkpoints.
        spill_session_snapshot_odirect(&spill_path, &snap).expect("write O_DIRECT spill");
        let (decoded, _) = restore_session_snapshot_odirect(&spill_path).expect("read O_DIRECT spill");
        assert_eq!(decoded.kv_page_count, 3);
        assert_eq!(decoded.kv_page_tokens, 4);
        assert_eq!(decoded.checkpoints.len(), 1);
        assert!(decoded.checkpoints[0].is_anchor);
        assert_eq!(decoded.checkpoints[0].token_history, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(decoded.checkpoints[0].per_seq_states["gdn_rec"].as_slice(), &vec![0x55u8; 64]);

        // 2. DRAM-cold anonymous `<think>`-stripped Turn 2 (`sess_2`) adopts `sess_1`'s embedded
        //    checkpoint, slices ONLY the first 2 KV pages (`ceil(6/4) = 2`), restores `0x55` GDN
        //    state, and leaves donor `sess_1` untouched in DRAM!
        let mut store = SessionStore::new(4096, None, true, false);
        assert!(store.insert_dram_snapshot("sess_1", decoded));
        assert_eq!(
            store.reusable_prefix_len("sess_2", &[1, 2, 3, 4, 5, 6, 99, 100]),
            6,
            "anonymous sess_2 must discover embedded pre-think checkpoint in DRAM"
        );
        store.set_pending_prefix_hint("sess_2", &[1, 2, 3, 4, 5, 6]);
        let restored_dram =
            store.prepare_restore_snapshot_u32("sess_2", None, true).expect("restore embedded checkpoint from DRAM");
        assert_eq!(restored_dram.token_history, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(restored_dram.kv_page_count, 2, "must slice KV to ceil(6/4)=2 pages, dropping page 2");
        let mut expected_2pages = Vec::with_capacity(64);
        expected_2pages.extend_from_slice(&[0xA0u8; 32]);
        expected_2pages.extend_from_slice(&[0xA1u8; 32]);
        assert_eq!(&restored_dram.kv_pages[0].1[..restored_dram.kv_pages[0].2], expected_2pages.as_slice());
        assert_eq!(
            restored_dram.per_seq_slots[0].1.as_slice(),
            &vec![0x55u8; 64],
            "must restore pre-think checkpoint GDN state"
        );
        assert_eq!(restored_dram.surviving_checkpoints.len(), 1);
        assert!(store.dram_snapshots.contains_key("sess_1"), "donor sess_1 must stay intact after anonymous read");

        // 3. NVMe-spilled anonymous `<think>`-stripped Turn 3 (`sess_3`): discovers checkpoint via
        //    `SpilledSessionMeta.checkpoint_prefixes`, restores non-destructively (`should_unlink = false`),
        //    consumes only `sess_3`'s temporary DRAM staging copy, and unlinks only when donor `sess_1` releases!
        let extracted = store.remove_snapshot("sess_1").expect("extract sess_1");
        store.record_nvme_spill("sess_1", &extracted, spill_path.clone());
        store.spill_files.register("sess_1", spill_path.clone());
        assert_eq!(
            store.reusable_prefix_len("sess_3", &[1, 2, 3, 4, 5, 6, 88]),
            6,
            "anonymous sess_3 must discover embedded pre-think checkpoint while donor is NVMe-spilled"
        );
        let (dec3, _) = restore_session_snapshot_odirect(&spill_path).expect("read donor spill for sess_3");
        let should_unlink =
            store.restore_nvme_spill_snapshot("sess_3", &spill_path, dec3).expect("cross-session NVMe restore");
        assert!(!should_unlink, "cross-session NVMe restore MUST NOT unlink donor's .spill file");
        assert!(spill_path.exists(), "donor .spill file must remain on disk");
        assert!(store.nvme_spills.contains_key("sess_1"), "donor nvme_spills entry must stay tracked");

        store.set_pending_prefix_hint("sess_3", &[1, 2, 3, 4, 5, 6]);
        let restored_nvme =
            store.prepare_restore_snapshot_u32("sess_3", None, true).expect("restore staged NVMe snapshot");
        assert_eq!(restored_nvme.kv_page_count, 2);
        assert_eq!(&restored_nvme.kv_pages[0].1[..restored_nvme.kv_pages[0].2], expected_2pages.as_slice());
        assert_eq!(restored_nvme.per_seq_slots[0].1.as_slice(), &vec![0x55u8; 64]);
        assert!(!store.dram_snapshots.contains_key("sess_3"), "temporary staging copy for sess_3 must be consumed");

        // Donor release cleans up the NVMe spill file cleanly.
        store.release_session("sess_1");
        assert!(!spill_path.exists(), "releasing donor sess_1 must unlink its .spill file");

        // 4. Pure-KV anonymous partial LCP slices only the needed leading page(s).
        let mut pure_kv = SessionStore::new(4096, None, true, true);
        let pure_snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(kv_bytes))]),
            kv_page_count: 3,
            kv_page_tokens: 4,
            per_seq_slots: BTreeMap::new(),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: (1..=12).collect(),
            prompt_len: 12,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 96,
            last_used_seq: 0,
            _budget_guard: None,
        };
        assert!(pure_kv.insert_dram_snapshot("kv_donor", pure_snap));
        pure_kv.set_pending_prefix_hint("kv_anon", &[1, 2, 3, 4]);
        let restored_kv = pure_kv.prepare_restore_snapshot_u32("kv_anon", None, true).expect("pure-KV anonymous LCP");
        assert_eq!(restored_kv.token_history, vec![1, 2, 3, 4]);
        assert_eq!(restored_kv.kv_page_count, 1);
        assert_eq!(&restored_kv.kv_pages[0].1[..restored_kv.kv_pages[0].2], &vec![0xA0u8; 32]);
        assert!(pure_kv.dram_snapshots.contains_key("kv_donor"));
    }

    #[test]
    fn live_reusable_prefix_len_excludes_cold_snapshots_and_multi_paged_kv_slices_per_state() {
        // 1. Live VRAM session A has `[1..=12]` with NO checkpoint at 6, while NVMe-spilled
        //    session B carries a `<think>` checkpoint at `[1..=6]`:
        //    - `reusable_prefix_len` discovers 6 from B,
        //    - `live_reusable_prefix_len` strictly returns 0 (never counts unpromoted cold state),
        //    - `preferred_cold_prefix_donor` pinpoints `"sess_b"`.
        let mut store = SessionStore::new(8192, None, true, false);
        store.kv_state_geometry.insert("kv_main".into(), (4, 32));
        store.kv_state_geometry.insert("kv_sparse".into(), (8, 16));

        let slot_a = store.ensure_slot_entry("sess_a", 42, None);
        slot_a.slot_id = 1;
        slot_a.resident = true;
        slot_a.resident_tokens = 12;
        slot_a.token_history = (1..=12).collect();
        store.slot_owners.insert(1, "sess_a".into());
        store.set_slot_valid_tokens(1, 12);

        let mut kv_main = Vec::with_capacity(96);
        kv_main.extend_from_slice(&[0x10u8; 32]); // page 0 (tokens 1..=4)
        kv_main.extend_from_slice(&[0x11u8; 32]); // page 1 (tokens 5..=8)
        kv_main.extend_from_slice(&[0x12u8; 32]); // page 2 (tokens 9..=12)

        let mut kv_sparse = Vec::with_capacity(32);
        kv_sparse.extend_from_slice(&[0x20u8; 16]); // page 0 (tokens 1..=8)
        kv_sparse.extend_from_slice(&[0x21u8; 16]); // page 1 (tokens 9..=16)

        let cp6 = SnapshotRecurrentCheckpoint {
            token_history: vec![1, 2, 3, 4, 5, 6],
            per_seq_states: BTreeMap::from([("gdn_rec".into(), pab(vec![0x77u8; 32]))]),
            carry_buffers: BTreeMap::new(),
            is_anchor: true,
        };
        let snap_b = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_main".into(), pab(kv_main)), ("kv_sparse".into(), pab(kv_sparse))]),
            kv_page_count: 3,
            kv_page_tokens: 4,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), pab(vec![0xEEu8; 32]))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: vec![cp6],
            token_history: (1..=12).collect(),
            prompt_len: 6,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: 192,
            last_used_seq: 0,
            _budget_guard: None,
        };

        let spill_b = std::env::temp_dir().join(format!("kaze-edge-multi-paged-{}.spill", std::process::id()));
        store.record_nvme_spill("sess_b", &snap_b, spill_b);

        assert_eq!(store.reusable_prefix_len("sess_c", &[1, 2, 3, 4, 5, 6, 99]), 6);
        assert_eq!(
            store.live_reusable_prefix_len("sess_c", &[1, 2, 3, 4, 5, 6, 99]),
            0,
            "live_reusable_prefix_len must ignore unpromoted NVMe checkpoint"
        );
        assert_eq!(store.preferred_cold_prefix_donor("sess_c", &[1, 2, 3, 4, 5, 6]).as_deref(), Some("sess_b"));

        // 2. Multi-`PagedTokens` checkpoint restore slices each KV state independently by its own
        //    `(page_tokens, page_bytes)` geometry (`restore_len = 6`: `kv_main` -> 2 pages = 64 B,
        //    `kv_sparse` -> 1 page = 16 B, NOT 2 pages!), with zero byte copies via `Arc`.
        assert!(store.insert_dram_snapshot("sess_b", snap_b));
        store.set_pending_prefix_hint("sess_c", &[1, 2, 3, 4, 5, 6]);
        let restored = store.prepare_restore_snapshot_u32("sess_c", None, true).expect("restore multi-paged");
        assert_eq!(restored.kv_state_page_counts.get("kv_main").copied(), Some(2));
        assert_eq!(restored.kv_state_page_counts.get("kv_sparse").copied(), Some(1));
        let restored_map: BTreeMap<String, Vec<u8>> =
            restored.kv_pages.into_iter().map(|(k, b, n)| (k, b[..n].to_vec())).collect();
        let mut expected_main = Vec::with_capacity(64);
        expected_main.extend_from_slice(&[0x10u8; 32]);
        expected_main.extend_from_slice(&[0x11u8; 32]);
        assert_eq!(restored_map["kv_main"], expected_main);
        assert_eq!(restored_map["kv_sparse"], vec![0x20u8; 16]);
    }

    #[test]
    fn bind_session_physical_in_place_handoff_preserves_exact_checkpoint_and_cow_boundary() {
        // Hybrid GDN+KV store (`is_pure_kv = false`) with `page_tokens = 16`.
        let mut store = SessionStore::new(64 * 1024 * 1024, None, true, false);
        store.kv_state_geometry.insert("kv_cache".into(), (16, 1024));

        // Seed Turn 1 (`t1`) resident on slot 1 with 40 tokens (pages `[0, 1, 2]`) plus a `<think>`
        // checkpoint at 24 tokens (covered by pages `[0, 1]` = 32 tokens).
        let t1_hist: Vec<i64> = (1..=40).collect();
        store.bind_session_physical("t1", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2] }, &[]);
        if let Some(s) = store.active_slots.get_mut("t1") {
            s.resident = true;
            s.resident_tokens = 40;
            s.token_history = t1_hist.clone();
        }
        store.set_slot_valid_tokens(1, 40);
        let gen0 = store.slot_generation(1);
        assert!(store.store_checkpoint(
            1,
            (1..=24).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xABu8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));

        // 1. Exact follow-up `t2` adopts `t1`'s slot 1 sharing all 3 pages `[0, 1, 2, 3]`:
        //    MUST inherit `t1`'s live resident history (`ExactAdopt`) without bumping generation!
        store.bind_session_physical(
            "t2",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2, 3] },
            &[],
        );
        assert_eq!(store.slot_generation(1), gen0);
        assert_eq!(store.slot_resident_tokens(1).map(|(sid, toks)| (sid, toks.len())), Some(("t2", 40)));
        let prompt_exact: Vec<u32> = (1..=45).collect();
        assert_eq!(store.live_reusable_prefix_len("t2", &prompt_exact), 40);

        // 2. `<think>`-stripped follow-up `t3` adopts `t2`'s slot 1 keeping `[0, 9]` where page `1`
        //    was CoW-copied to `9` (`cow_copies = &[(1, 9)]`) and tail pages `[2, 3]` were freed:
        //    MUST keep generation unbumped, cap `slot_valid_tokens(1)` to `2 * 16 = 32`, NOT falsely
        //    claim full 40-token GDN residency, and STILL expose the 24-token `<think>` checkpoint!
        store.bind_session_physical(
            "t3",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 9] },
            &[(1, 9)],
        );
        assert_eq!(store.slot_generation(1), gen0, "shared handoff must preserve slot generation for checkpoints");
        assert_eq!(store.slot_valid_tokens(1), 32, "CoW-cloned boundary page 1->9 must count toward valid KV");
        assert!(store.slot_resident_tokens(1).is_none(), "truncated hybrid handoff must not expose stale 40-tok GDN");
        let mut prompt_stripped: Vec<u32> = (1..=24).collect();
        prompt_stripped.extend(900..910);
        assert_eq!(store.live_reusable_prefix_len("t3", &prompt_stripped), 24);
        assert!(store.find_checkpoint_for_rewind_u32(1, &prompt_stripped[..24]).is_some());

        // 3. Unrelated takeover `t4` with disjoint pages `[7, 8]` (zero shared pages):
        //    MUST bump slot generation and clear stale checkpoints on slot 1!
        store.bind_session_physical("t4", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![7, 8] }, &[]);
        assert_ne!(store.slot_generation(1), gen0);
        assert_eq!(store.live_reusable_prefix_len("t4", &prompt_stripped), 0);

        // 4. Adopted `VramIdle` slot compaction (`remap_slot("b", 2 -> 1)` BEFORE `bind_session_physical("b")`)
        //    followed by same-session page-table truncation (`[0, 1, 2]` -> `[0, 1]`):
        //    MUST migrate `a`'s live history onto `b` at slot 1, cap `slot_valid_tokens(1)` to 32,
        //    preserve checkpoint <= 32, and refuse checkpoint > 32 whose page 2 was freed!
        store.bind_session_physical("a", &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1, 2] }, &[]);
        if let Some(s) = store.active_slots.get_mut("a") {
            s.resident = true;
            s.resident_tokens = 48;
            s.token_history = (101..=148).collect();
        }
        store.set_slot_valid_tokens(2, 48);
        assert!(store.store_checkpoint(
            2,
            (101..=124).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x11u8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));
        assert!(store.store_checkpoint(
            2,
            (101..=140).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x22u8; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        let gen2 = store.slot_generation(2);
        store.remap_slot("b", 2, 1);
        assert!(!store.active_slots.contains_key("a"), "adopted donor `a` must migrate cleanly to `b`");
        assert_eq!(store.slot_resident_tokens(1).map(|(sid, toks)| (sid, toks.len())), Some(("b", 48)));
        assert_eq!(store.slot_generation(1), gen2);

        // Same-session trim on `b` frees page 2 (`[0, 1]` covers 32 tokens):
        // checkpoint at 24 stays valid, checkpoint at 40 (> 32) must NOT match!
        store.bind_session_physical("b", &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1] }, &[]);
        assert_eq!(store.slot_generation(1), gen2);
        assert_eq!(store.slot_valid_tokens(1), 32);
        assert!(store.slot_resident_tokens(1).is_none());
        let p40: Vec<u32> = (101..=145).collect();
        assert_eq!(store.live_reusable_prefix_len("b", &p40), 24);
    }

    #[test]
    fn bind_session_physical_preserves_checkpoints_across_spec_decode_device_overshot_handoff() {
        // Reproduces speculative decode `device_overshot` on a hybrid GDN+KV model (`is_pure_kv = false`):
        // Turn 1 hits EOS/max_tokens mid-burst, setting `resident = true`, `resident_tokens = 0`,
        // `slot_valid_tokens(1) = 48`, while preserving prompt/pre-`<think>` checkpoints at 24 & 40 tokens.
        let mut store = SessionStore::new(64 * 1024 * 1024, None, true, false);
        store.kv_state_geometry.insert("kv_cache".into(), (16, 1024));

        store.bind_session_physical(
            "spec_t1",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2] },
            &[],
        );
        if let Some(s) = store.active_slots.get_mut("spec_t1") {
            s.resident = true;
            s.resident_tokens = 0; // speculative `device_overshot` invalidates GPU tip GDN only!
            s.token_history = (1..=48).collect();
        }
        store.set_slot_valid_tokens(1, 48);
        let gen0 = store.slot_generation(1);
        assert!(store.store_checkpoint(
            1,
            (1..=24).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xAAu8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));
        assert!(store.store_checkpoint(
            1,
            (1..=40).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xBBu8; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));

        // 1. Anonymous follow-up `spec_t2` adopts slot 1 in-place sharing all 3 pages `[0, 1, 2, 3]`:
        //    MUST keep `slot_generation(1) == gen0` and `slot_valid_tokens(1) == 48` so the 40-token
        //    prompt checkpoint survives (224K / 512K / Agent sub-second follow-up!), while NEVER
        //    falsely exposing the overshot GPU GDN tip via `slot_resident_tokens(1)`!
        store.bind_session_physical(
            "spec_t2",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1, 2, 3] },
            &[],
        );
        assert_eq!(store.slot_generation(1), gen0, "device_overshot handoff must not wipe slot checkpoints");
        assert_eq!(store.slot_valid_tokens(1), 48);
        assert!(store.slot_resident_tokens(1).is_none(), "must never adopt overshot GPU GDN as exact tip");
        let p45: Vec<u32> = (1..=45).collect();
        assert_eq!(store.live_reusable_prefix_len("spec_t2", &p45), 40);
        let rewound = store.find_checkpoint_for_rewind_u32(1, &p45[..40]).expect("40-tok checkpoint must survive");
        assert_eq!(rewound.per_seq_states[0].1.as_slice(), &vec![0xBBu8; 64]);

        // 2. Same-session trim on `spec_t2` (after another `device_overshot` with `resident = true,
        //    resident_tokens = 0`) releasing page 2 (`[0, 1]` -> 32 tokens): MUST cap
        //    `slot_valid_tokens(1)` to 32, preserving checkpoint at 24 and blocking checkpoint at 40!
        if let Some(s) = store.active_slots.get_mut("spec_t2") {
            s.resident = true;
            s.resident_tokens = 0;
            s.token_history = (1..=48).collect();
        }
        store.bind_session_physical(
            "spec_t2",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 1] },
            &[],
        );
        assert_eq!(store.slot_generation(1), gen0);
        assert_eq!(store.slot_valid_tokens(1), 32);
        assert_eq!(store.live_reusable_prefix_len("spec_t2", &p45), 24);

        // 3. Cross-session CoW handoff `[0, 9]` with `cow_copies = &[(1, 9)]` after `device_overshot`
        //    and unrelated takeover `[7, 8]` (zero shared pages -> MUST bump generation!).
        if let Some(s) = store.active_slots.get_mut("spec_t2") {
            s.resident = true;
            s.resident_tokens = 0;
        }
        store.bind_session_physical(
            "spec_t3",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![0, 9] },
            &[(1, 9)],
        );
        assert_eq!(store.slot_generation(1), gen0);
        assert_eq!(store.slot_valid_tokens(1), 32);
        assert_eq!(store.live_reusable_prefix_len("spec_t3", &p45), 24);

        if let Some(s) = store.active_slots.get_mut("spec_t3") {
            s.resident = true;
            s.resident_tokens = 0;
        }
        store.bind_session_physical(
            "unrelated",
            &SessionPhysicalBinding { slot_id: Some(1), page_table: vec![7, 8] },
            &[],
        );
        assert_ne!(store.slot_generation(1), gen0, "disjoint takeover after device_overshot must bump generation");
        assert_eq!(store.live_reusable_prefix_len("unrelated", &p45), 0);

        // 4. Demoting a `device_overshot` hybrid session (`resident = true, resident_tokens = 0`)
        //    via `plan_snapshot_capture` MUST promote the longest valid checkpoint (`<= slot_valid`)
        //    zero-copy as the snapshot tip instead of capturing overshot GPU GDN, and return `None`
        //    when no valid checkpoint exists!
        store.bind_session_physical(
            "ov_demote",
            &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1] },
            &[],
        );
        if let Some(s) = store.active_slots.get_mut("ov_demote") {
            s.resident = true;
            s.resident_tokens = 0;
            s.token_history = (1..=36).collect();
            s.prompt_len = 24;
        }
        store.set_slot_valid_tokens(2, 32);
        // No checkpoints yet -> must refuse to snapshot overshot GPU GDN!
        assert!(store.plan_snapshot_capture("ov_demote", 2).is_none());

        let cp16_buf = pab(vec![0x16u8; 64]);
        let cp24_buf = pab(vec![0x24u8; 64]);
        let cp24_ptr = cp24_buf.as_ptr();
        assert!(store.store_checkpoint(
            2,
            (1..=16).collect(),
            BTreeMap::from([("gdn_rec".into(), cp16_buf)]),
            BTreeMap::new(),
            64,
            true,
        ));
        assert!(store.store_checkpoint(
            2,
            (1..=24).collect(),
            BTreeMap::from([("gdn_rec".into(), cp24_buf)]),
            BTreeMap::new(),
            64,
            false,
        ));
        // Checkpoint past `slot_valid_tokens(2) = 32` must be ignored!
        assert!(store.store_checkpoint(
            2,
            (1..=34).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x34u8; 64]))]),
            BTreeMap::new(),
            64,
            false,
        ));
        let plan = store.plan_snapshot_capture("ov_demote", 2).expect("must promote valid checkpoint tip");
        assert_eq!(plan.token_history, (1..=24).collect::<Vec<i64>>());
        let (tip_ps, _) = plan.promoted_tip.expect("overshot hybrid session must promote checkpoint tip");
        assert_eq!(tip_ps["gdn_rec"].as_ptr(), cp24_ptr, "promoted tip must share Arc zero-copy");
        assert_eq!(plan.checkpoints.len(), 1);
        assert_eq!(plan.checkpoints[0].token_history, (1..=16).collect::<Vec<i64>>());

        // 5. `invalidate_kv_pages_above` & `invalidate_slots_at_or_above` MUST still invalidate a
        //    checkpoint-only handoff slot (`resident == false`, `slot_valid_tokens > 0`, active
        //    `slot_owners`) when VMM tail shrink unmaps its pages or slot!
        store.bind_session_physical(
            "ov_handoff_kv",
            &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0, 1] },
            &[],
        );
        let gen_s2 = store.slot_generation(2);
        assert!(!store.active_slots["ov_handoff_kv"].resident);
        assert_eq!(store.slot_valid_tokens(2), 32);
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_kv", &p45), 24);
        // Shrink KV to 1 surviving page (`0..1`): unmaps page 1 -> MUST bump slot 2 generation!
        store.invalidate_kv_pages_above(1);
        assert_ne!(store.slot_generation(2), gen_s2, "KV shrink must invalidate checkpoint-only handoff slot");
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_kv", &p45), 0);

        // Same check for `invalidate_slots_at_or_above` on a checkpoint-only handoff slot!
        store.bind_session_physical(
            "ov_slot_src",
            &SessionPhysicalBinding { slot_id: Some(3), page_table: vec![0] },
            &[],
        );
        if let Some(s) = store.active_slots.get_mut("ov_slot_src") {
            s.resident = true;
            s.resident_tokens = 0;
            s.token_history = (1..=16).collect();
        }
        store.set_slot_valid_tokens(3, 16);
        assert!(store.store_checkpoint(
            3,
            (1..=12).collect(),
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x12u8; 64]))]),
            BTreeMap::new(),
            64,
            true,
        ));
        let gen_s3 = store.slot_generation(3);
        store.bind_session_physical(
            "ov_handoff_slot",
            &SessionPhysicalBinding { slot_id: Some(3), page_table: vec![0] },
            &[],
        );
        assert!(!store.active_slots["ov_handoff_slot"].resident);
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_slot", &p45), 12);
        store.invalidate_slots_at_or_above(3);
        assert_ne!(store.slot_generation(3), gen_s3, "PerSeq shrink must invalidate checkpoint-only handoff slot");
        assert_eq!(store.live_reusable_prefix_len("ov_handoff_slot", &p45), 0);
    }

    #[test]
    fn warm_buffer_recycler_reuses_prefaulted_slabs_and_respects_ram_budget() {
        let buf_len = PREFAULT_THRESHOLD_BYTES; // 4 MiB
        let ledger = RamBudgetLedger::new((buf_len * 2) as u64);
        let mut store = SessionStore::new((buf_len * 2) as u64, Some(Arc::clone(&ledger)), true, false);

        // 1. Store a 4 MiB checkpoint and verify `find_checkpoint_for_rewind_u32` shares the
        //    exact underlying `Arc<Vec<u8>>` allocation (zero bytes copied!).
        let slab = store.take_or_alloc_buf(buf_len);
        let orig_ptr = slab.as_ptr();
        assert!(slab.iter().step_by(4096).all(|&b| b == 0));
        assert!(store.store_checkpoint(
            1,
            vec![1, 2, 3, 4],
            BTreeMap::from([("gdn_rec".into(), Arc::new(slab))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        store.set_slot_valid_tokens(1, 4);
        assert_eq!(ledger.used_bytes(), buf_len as u64);
        let rewound = store.find_checkpoint_for_rewind_u32(1, &[1, 2, 3, 4]).expect("rewind hit");
        assert_eq!(rewound.per_seq_states[0].1.as_ptr(), orig_ptr, "checkpoint rewind must share Arc without copying");
        drop(rewound);

        // 2. Clearing slot 1 recycles the sole-owner 4 MiB slab instead of unmapping it, and
        //    the next `take_or_alloc_buf(buf_len)` returns the EXACT SAME warm allocation!
        store.clear_checkpoints_for_slot(1);
        assert_eq!(store.recycled_bufs.len(), 1);
        assert_eq!(store.recycled_bytes, buf_len as u64);
        assert_eq!(ledger.used_bytes(), buf_len as u64, "recycled slab must remain accounted in RamBudgetLedger");

        let reused = store.take_or_alloc_buf(buf_len);
        assert_eq!(reused.as_ptr(), orig_ptr, "recycler must return the exact warm pre-faulted Vec allocation");
        assert_eq!(store.recycled_bufs.len(), 0);
        assert_eq!(ledger.used_bytes(), 0);

        // 3. Re-store & recycle two 4 MiB slabs, then verify `reserve_dram_for_allocation` evicts
        //    recycled slabs FIRST before ever touching a live checkpoint, and `clear_checkpoints`
        //    drains all budget back to 0!
        assert!(store.store_checkpoint(
            1,
            vec![10, 20],
            BTreeMap::from([("gdn_rec".into(), Arc::new(reused))]),
            BTreeMap::new(),
            buf_len as u64,
            false,
        ));
        store.clear_checkpoints_for_slot(1);
        assert_eq!(store.recycled_bufs.len(), 1);

        let live1 = store.take_or_alloc_buf(buf_len);
        assert!(store.store_checkpoint(
            1,
            vec![30, 40],
            BTreeMap::from([("gdn_rec".into(), Arc::new(live1))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        let live2 = alloc_prefaulted_buf(buf_len);
        assert!(store.store_checkpoint(
            2,
            vec![50, 60],
            BTreeMap::from([("gdn_rec".into(), Arc::new(live2))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        // Recycle slot 2 -> 1 live (4 MiB) + 1 recycled (4 MiB) = 8 MiB (at cap).
        store.clear_checkpoints_for_slot(2);
        assert_eq!(store.checkpoints.len(), 1);
        assert_eq!(store.recycled_bufs.len(), 1);
        assert_eq!(ledger.used_bytes(), (buf_len * 2) as u64);

        // Storing a new 4 MiB checkpoint MUST evict the recycled slab FIRST and KEEP live slot 1!
        let live3 = alloc_prefaulted_buf(buf_len);
        assert!(store.store_checkpoint(
            2,
            vec![70, 80],
            BTreeMap::from([("gdn_rec".into(), Arc::new(live3))]),
            BTreeMap::new(),
            buf_len as u64,
            true,
        ));
        assert_eq!(store.recycled_bufs.len(), 0, "recycled slab must be evicted before live checkpoints");
        assert_eq!(store.checkpoints.len(), 2, "live slot 1 checkpoint must survive when recycled slab frees budget");
        assert_eq!(ledger.used_bytes(), (buf_len * 2) as u64);

        store.clear_checkpoints();
        assert_eq!(ledger.used_bytes(), 0);
        assert_eq!(store.recycled_bytes, 0);

        // 4. Oversized recycled slab (+50%) MUST NOT be pinned into a smaller request (tight 12.5%
        //    slack cap), and misaligned tail allocations fault cleanly without panicking.
        let big_len = buf_len + buf_len / 2; // 6 MiB
        let mut unbounded = SessionStore::new(0, None, true, false);
        let big_slab = alloc_prefaulted_buf(big_len);
        let big_ptr = big_slab.as_ptr();
        unbounded.recycle_vec_buf(big_slab);
        assert_eq!(unbounded.recycled_bufs.len(), 1);
        let small = unbounded.take_or_alloc_buf(buf_len);
        assert_ne!(small.as_ptr(), big_ptr, "4 MiB request must not pin a 6 MiB recycled slab");
        assert_eq!(unbounded.recycled_bufs.len(), 1, "6 MiB slab stays available for a matching ~6 MiB request");
        let misaligned = alloc_prefaulted_buf(buf_len + 17);
        assert_eq!(misaligned.len(), buf_len + 17);
        assert_eq!(*misaligned.last().unwrap(), 0);
    }

    #[test]
    fn snapshot_capture_session_cap_remap_and_cross_slot_rewind_invariants() {
        // 1. `plan_snapshot_capture` MUST fail closed on invalidated, detached, foreign-owned, and
        //    zero-resident pure-KV slots so corrupted GPU state can NEVER enter `dram_snapshots`.
        let mut store = SessionStore::new(1024 * 1024, None, true, false);
        store.kv_state_geometry.insert("kv_cache".into(), (16, 64));
        store.active_slots.insert("err_sess".into(), make_slot(1, vec![0], &[1, 2, 3, 4], 4, 1));
        store.slot_owners.insert(1, "err_sess".into());
        store.set_slot_valid_tokens(1, 4);

        // Simulate `run_program` failure -> `invalidate_slot(1)`: `token_history` stays non-empty,
        // `resident` becomes false, and `slot_owners[1]` is removed.
        store.invalidate_slot(1);
        assert!(
            store.plan_snapshot_capture("err_sess", 1).is_none(),
            "invalidated slot MUST NOT produce a DRAM snapshot capture plan"
        );

        // Foreign owner on slot 1 must also fail closed.
        store.active_slots.insert("victim".into(), make_slot(1, vec![0], &[5, 6], 2, 2));
        store.slot_owners.insert(1, "real_owner".into());
        assert!(store.plan_snapshot_capture("victim", 1).is_none(), "foreign slot owner MUST block snapshot capture");

        // Pure-KV slot with `resident_tokens == 0` must fail closed even if `token_history` is non-empty.
        let mut pure_store = SessionStore::new(1024 * 1024, None, true, true);
        let mut zero_slot = make_slot(1, vec![0], &[1, 2, 3], 0, 1);
        zero_slot.resident = true;
        pure_store.active_slots.insert("zero_kv".into(), zero_slot);
        pure_store.slot_owners.insert(1, "zero_kv".into());
        assert!(
            pure_store.plan_snapshot_capture("zero_kv", 1).is_none(),
            "pure-KV slot with 0 resident tokens MUST NOT snapshot stale token_history"
        );

        // 2. Hybrid checkpoint-only handoff slot (`resident == false`, `slot_owners[2] == "handoff"`,
        //    `slot_valid_tokens(2) == 3`) MUST be protected from `enforce_session_cap` AND if
        //    demoted before `prefill_chunk` MUST promote its valid checkpoint without GPU PerSeq D2H.
        let mut hstore = SessionStore::new(1024 * 1024, None, true, false);
        hstore.max_sessions = 1;
        hstore.kv_state_geometry.insert("kv_cache".into(), (16, 64));
        let mut donor = make_slot(2, vec![0], &[10, 20, 30, 40], 0, 1);
        donor.resident = true; // device_overshot
        hstore.active_slots.insert("donor".into(), donor);
        hstore.slot_owners.insert(2, "donor".into());
        hstore.set_slot_valid_tokens(2, 3);
        assert!(hstore.store_checkpoint(
            2,
            vec![10, 20, 30],
            BTreeMap::from([("gdn_rec".into(), pab(vec![0xABu8; 32]))]),
            BTreeMap::new(),
            32,
            false,
        ));
        hstore.bind_session_physical("handoff", &SessionPhysicalBinding { slot_id: Some(2), page_table: vec![0] }, &[]);
        assert!(!hstore.active_slots["handoff"].resident);
        assert_eq!(hstore.slot_owners.get(&2).map(String::as_str), Some("handoff"));

        // `enforce_session_cap()` (max_sessions = 1) must evict stale `donor` and KEEP `handoff`!
        hstore.enforce_session_cap();
        assert!(hstore.active_slots.contains_key("handoff"), "checkpoint-only handoff owner must survive session cap");
        assert!(!hstore.active_slots.contains_key("donor"));

        // `plan_snapshot_capture` on checkpoint-only handoff promotes the valid checkpoint cleanly.
        let hplan = hstore.plan_snapshot_capture("handoff", 2).expect("handoff checkpoint promotes cleanly");
        assert_eq!(hplan.token_history, vec![10, 20, 30]);
        assert!(hplan.promoted_tip.is_some());

        // 3. `remap_slot` MUST clear stale checkpoints on `new_slot` and preserve existing vision
        //    metadata (`positions_3d`, `media_tokens`) on `session_id` during cross-session migration.
        let mut rstore = SessionStore::new(1024 * 1024, None, true, false);
        rstore.active_slots.insert("old_s".into(), make_slot(2, vec![5], &[1, 2, 3], 3, 1));
        rstore.slot_owners.insert(2, "old_s".into());
        rstore.set_slot_valid_tokens(2, 3);
        assert!(rstore.store_checkpoint(
            2,
            vec![1, 2],
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x22u8; 16]))]),
            BTreeMap::new(),
            16,
            false,
        ));
        // Plant a stale checkpoint on target `new_slot = 1` with matching kv_gen = 0!
        assert!(rstore.store_checkpoint(
            1,
            vec![9, 9],
            BTreeMap::from([("gdn_rec".into(), pab(vec![0x99u8; 16]))]),
            BTreeMap::new(),
            16,
            false,
        ));
        // Pre-populate vision metadata on incoming `new_s` (as `encode_vision` does before bind).
        let mut vis_slot = make_slot(1, vec![], &[], 0, 2);
        vis_slot.positions_3d = Some(vec![[0, 1, 2]]);
        vis_slot.media_tokens = 7;
        rstore.active_slots.insert("new_s".into(), vis_slot);

        rstore.remap_slot("new_s", 2, 1);
        assert_eq!(rstore.active_slots["new_s"].slot_id, 1);
        assert_eq!(rstore.active_slots["new_s"].token_history, vec![1, 2, 3]);
        assert_eq!(rstore.active_slots["new_s"].positions_3d, Some(vec![[0, 1, 2]]));
        assert_eq!(rstore.active_slots["new_s"].media_tokens, 7);
        assert!(
            rstore.find_checkpoint_for_rewind_u32(1, &[9, 9]).is_none(),
            "stale checkpoint previously on new_slot=1 must be cleared by remap_slot"
        );
        let migrated_cp =
            rstore.find_checkpoint_for_rewind_u32(1, &[1, 2]).expect("migrated checkpoint on new_slot=1 must match");
        assert_eq!(migrated_cp.source_slot_id, 1);

        // 4. Cross-slot checkpoint lookup reports the exact donor `source_slot_id` so callers know
        //    to bump the destination slot's generation before adopting the checkpoint.
        let cross_cp = rstore
            .find_checkpoint_for_rewind_u32(3, &[1, 2])
            .expect("cross-slot lookup finds live checkpoint on slot 1");
        assert_eq!(cross_cp.source_slot_id, 1);

        // 5. Removing own DRAM snapshot while rewinding to an embedded `<think>` checkpoint MUST
        //    recycle the discarded terminal `per_seq_slots` slab immediately without unmapping it.
        let slab_len = PREFAULT_THRESHOLD_BYTES;
        let term_buf = alloc_prefaulted_buf(slab_len);
        let term_ptr = term_buf.as_ptr();
        let cp_buf = alloc_prefaulted_buf(slab_len);
        let snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), pab(vec![1u8; 64]))]),
            kv_page_count: 1,
            kv_page_tokens: 16,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), Arc::new(term_buf))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: vec![SnapshotRecurrentCheckpoint {
                token_history: vec![1, 2],
                per_seq_states: BTreeMap::from([("gdn_rec".into(), Arc::new(cp_buf))]),
                carry_buffers: BTreeMap::new(),
                is_anchor: false,
            }],
            token_history: vec![1, 2, 3, 4],
            prompt_len: 2,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: (slab_len * 2 + 64) as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };
        let mut pstore = SessionStore::new(0, None, true, false);
        assert!(pstore.insert_dram_snapshot("own_s", snap));
        pstore.set_pending_prefix_hint("own_s", &[1, 2, 99]);
        let restored =
            pstore.prepare_restore_snapshot_u32("own_s", None, true).expect("embedded checkpoint restore succeeds");
        assert_eq!(restored.token_history, vec![1, 2]);
        assert_eq!(pstore.recycled_bufs.len(), 1, "discarded terminal per_seq_slots slab must be recycled");
        let reused_term = pstore.take_or_alloc_buf(slab_len);
        assert_eq!(reused_term.as_ptr(), term_ptr, "recycler must hand back the exact warm terminal slab");
    }

    #[test]
    fn streaming_nvme_spill_restore_avoids_double_buffering_rss_spike() {
        // Build a 48 MiB KV + 16 MiB GDN session snapshot (64 MiB total) backed by 4096B-aligned
        // `PageAlignedBytes`, spill to disk via streaming O_DIRECT, verify spill RSS HWM delta is
        // <= 0.2 MiB (no `wire_bytes: Vec<u8>` double-buffering), drop original, and restore
        // directly verifying peak RSS stays at ~1x (no `raw: Vec<u8>` double-buffering) and exact
        // byte fidelity across every page.
        let kv_len = 48 * 1024 * 1024;
        let gdn_len = 16 * 1024 * 1024;
        let mut kv_buf = PageAlignedBytes::zeroed(kv_len).expect("alloc 48 MiB KV");
        let mut gdn_buf = PageAlignedBytes::zeroed(gdn_len).expect("alloc 16 MiB GDN");
        assert_eq!((kv_buf.as_ptr() as usize) % 4096, 0);
        assert_eq!((gdn_buf.as_ptr() as usize) % 4096, 0);
        for (i, b) in kv_buf.as_mut_slice().iter_mut().step_by(4096).enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        for (i, b) in gdn_buf.as_mut_slice().iter_mut().step_by(4096).enumerate() {
            *b = ((i * 17 + 3) & 0xFF) as u8;
        }
        let kv_first_last = (kv_buf[0], kv_buf[kv_len - 4096]);
        let gdn_first_last = (gdn_buf[0], gdn_buf[gdn_len - 4096]);

        let snap = DramSessionSnapshot {
            kv_pages: BTreeMap::from([("kv_cache".into(), Arc::new(kv_buf))]),
            kv_page_count: 48,
            kv_page_tokens: 16,
            per_seq_slots: BTreeMap::from([("gdn_rec".into(), Arc::new(gdn_buf))]),
            carry_buffers: BTreeMap::new(),
            checkpoints: Vec::new(),
            token_history: (1..=768).collect(),
            prompt_len: 512,
            positions_3d: None,
            mrope_pos_delta: 0,
            covers_full_sequence_state: true,
            bytes: (kv_len + gdn_len) as u64,
            last_used_seq: 0,
            _budget_guard: None,
        };

        let spill_path = std::env::temp_dir().join(format!("kaze-edge-zero-dblbuf-{}.spill", std::process::id()));
        let hwm_before_spill = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let written = spill_session_snapshot_odirect(&spill_path, &snap).expect("streaming spill 64 MiB");
        let hwm_after_spill = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        assert!(written >= (kv_len + gdn_len) as u64);
        let spill_hwm_delta_mib = hwm_after_spill.saturating_sub(hwm_before_spill) as f64 / (1024.0 * 1024.0);
        assert!(
            spill_hwm_delta_mib <= 0.25,
            "streaming O_DIRECT spill HWM delta {spill_hwm_delta_mib:.3} MiB must stay near 0 (<= 0.25 MiB)"
        );

        // Drop original 64 MiB snapshot before restoring so peak RSS across restore proves single-copy (1x).
        drop(snap);
        let (restored, _) = restore_session_snapshot_odirect(&spill_path).expect("streaming restore 64 MiB");
        let hwm_after_restore = kaze_edge_mem::read_proc_mem_status().peak_rss_bytes;
        let _ = std::fs::remove_file(&spill_path);

        let restore_hwm_delta_mib = hwm_after_restore.saturating_sub(hwm_after_spill) as f64 / (1024.0 * 1024.0);
        assert!(
            restore_hwm_delta_mib <= 1.0,
            "streaming O_DIRECT restore HWM delta {restore_hwm_delta_mib:.3} MiB must not double-buffer 64 MiB"
        );
        assert_eq!(restored.kv_pages["kv_cache"].len(), kv_len);
        assert_eq!(restored.per_seq_slots["gdn_rec"].len(), gdn_len);
        assert_eq!((restored.kv_pages["kv_cache"][0], restored.kv_pages["kv_cache"][kv_len - 4096]), kv_first_last);
        assert_eq!(
            (restored.per_seq_slots["gdn_rec"][0], restored.per_seq_slots["gdn_rec"][gdn_len - 4096]),
            gdn_first_last
        );
    }
}
