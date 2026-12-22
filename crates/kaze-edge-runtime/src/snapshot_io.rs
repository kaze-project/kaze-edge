//! Pure-CPU session snapshot catalog (`SnapshotCatalog`), warm `PageAlignedBytes` slab recycler,
//! recurrent checkpoint rewind bookkeeping, multimodal vision input derivation, and zero-double-buffer
//! streaming `O_DIRECT` NVMe spill/restore (`KESPL003`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kaze_edge_manifest::StateInfo;
use kaze_edge_mem::{OdirectStreamReader, OdirectStreamWriter, PageAlignedBytes, RamBudgetGuard, RamBudgetLedger};
use kaze_edge_pool::{PrefixKey, SessionPhysicalBinding, DEFAULT_MAX_TRACKED_SESSIONS};
use kaze_edge_serve::{EdgeTokenizer, MediaAttachment, ServeError, StreamDecoder, TokenLogprob};

use crate::engine_load::StreamChunkedChecksum;
use crate::sampler::Rng;

/// Safety fallback checkpoint count cap ONLY when both `dram_budget_bytes == 0` and no
/// `RamBudgetLedger` cap exists (e.g. if OS RAM probing fails).
pub(crate) const UNBOUNDED_CHECKPOINT_FALLBACK_CAP: usize = 32;

/// Buffers at or above 4 MiB cross glibc's `mmap` threshold and pay single-threaded 4 KiB minor
/// page-fault latency on first touch; pre-faulting them in parallel and recycling warm freed slabs
/// avoids ~45-250 ms stalls during recurrent checkpoint capture and cold DRAM demotion.
pub(crate) const PREFAULT_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound on warm recycled host buffers retained by [`SnapshotCatalog`] (further capped by
/// `dram_budget_bytes` and always evicted before any live snapshot or checkpoint).
pub(crate) const RECYCLED_BUF_POOL_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Magic header for streaming 4096B-aligned per-session `.spill` snapshot files on NVMe.
pub(crate) const SPILL_SNAPSHOT_MAGIC: [u8; 8] = *b"KESPL003";

/// Allocates a zeroed 4096B-aligned host byte buffer (`>= 4 KiB` aligned via `posix_memalign`,
/// parallel-prefaulted when `len >= PREFAULT_THRESHOLD_BYTES`) so KV/GDN snapshots stream
/// directly via zero-copy 16 MiB `O_DIRECT` chunks with zero double-buffering.
pub(crate) fn alloc_prefaulted_buf(len: usize) -> PageAlignedBytes {
    PageAlignedBytes::zeroed(len).unwrap_or_else(|_| PageAlignedBytes::from(vec![0u8; len]))
}

/// Compares `&[i64]` against `&[u32]` without allocating a temporary `Vec<i64>`.
#[inline]
pub(crate) fn eq_i64_u32(a: &[i64], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x == i64::from(y))
}

/// Checks whether `a` starts with `prefix` without allocating a temporary `Vec<i64>`.
#[inline]
pub(crate) fn starts_with_i64_u32(a: &[i64], prefix: &[u32]) -> bool {
    a.len() >= prefix.len() && a.iter().zip(prefix.iter()).all(|(&x, &y)| x == i64::from(y))
}

/// Checks whether `prefix` (as `&[u32]`) starts with `a` (as `&[i64]`) without allocating.
#[inline]
pub(crate) fn starts_with_u32_i64(prefix: &[u32], a: &[i64]) -> bool {
    prefix.len() >= a.len() && prefix.iter().zip(a.iter()).all(|(&y, &x)| i64::from(y) == x)
}

/// Computes `(byte_offset, byte_len)` for 1-based `slot_id` inside a `PerSeq` state
/// (`[max_seqs + 1, bytes_per_seq]`), transferring ONLY that session's single slot.
pub(crate) fn per_seq_slot_slice(info: Option<&StateInfo>, active_bytes: u64, slot_id: u32) -> (u64, u64) {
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
pub(crate) struct SpillFileRegistry {
    pub(crate) paths_by_session: BTreeMap<String, BTreeSet<PathBuf>>,
}

impl SpillFileRegistry {
    pub(crate) fn register(&mut self, session_id: &str, path: PathBuf) {
        self.paths_by_session.entry(session_id.to_string()).or_default().insert(path);
    }

    pub(crate) fn unregister(&mut self, session_id: &str, path: &Path) {
        let mut remove_entry = false;
        if let Some(paths) = self.paths_by_session.get_mut(session_id) {
            paths.remove(path);
            remove_entry = paths.is_empty();
        }
        if remove_entry {
            self.paths_by_session.remove(session_id);
        }
    }

    pub(crate) fn unlink_session(&mut self, session_id: &str) {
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
pub(crate) struct SnapshotRecurrentCheckpoint {
    pub(crate) token_history: Vec<i64>,
    pub(crate) per_seq_states: BTreeMap<String, Arc<PageAlignedBytes>>,
    pub(crate) carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
    pub(crate) is_anchor: bool,
}

impl SnapshotRecurrentCheckpoint {
    pub(crate) fn payload_bytes(&self) -> u64 {
        let per_seq: u64 = self.per_seq_states.values().map(|v| v.len() as u64).sum();
        let carry: u64 = self.carry_buffers.values().map(|v| v.len() as u64).sum();
        per_seq.saturating_add(carry)
    }
}

/// Explicit 3D mRoPE positional coordinate mode, distinguishing full-prompt coordinates
/// supplied by `SetPositions3d` from vision-span relative coordinates produced by `encode_vision`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MropePositions {
    /// Explicit per-token `[t, h, w]` coordinates covering the full prompt (`[0..prompt_len)`).
    FullPrompt(Vec<[i32; 3]>),
    /// Per-vision-token relative `[dt, h, w]` coordinates applied strictly to `media_mask != 0`
    /// tokens. The maximum includes cached media spans even when prefill only executes the tail.
    VisionSpan { coords: Vec<[i32; 3]>, max_applied_coord: i32 },
}

/// Per-session serialized snapshot stored in budgeted Host DRAM (and optionally persisted to NVMe
/// via zero-double-buffer [`spill_session_snapshot_odirect`] / [`restore_session_snapshot_odirect`]).
///
/// Captures ONLY this session's `PagedTokens` pages, `PerSeq` slot slice, non-preserved `Carry`
/// buffers, and any strict-prefix [`SnapshotRecurrentCheckpoint`]s so demotion/spill never touches
/// sibling resident sessions or loses pre-reasoning rewind points.
pub(crate) struct DramSessionSnapshot {
    /// `state_name -> contiguous 4096B-aligned raw bytes` for this session's `kv_page_count` physical KV pages.
    pub(crate) kv_pages: BTreeMap<String, Arc<PageAlignedBytes>>,
    /// Logical page count captured in each entry of `kv_pages`.
    pub(crate) kv_page_count: usize,
    /// Tokens per KV page (`0` when unpaged / carry-only), used to slice only the needed KV pages
    /// when restoring a strict prefix or embedded recurrent checkpoint.
    pub(crate) kv_page_tokens: usize,
    /// `state_name -> single-slot 4096B-aligned raw bytes (bytes_per_seq)` for this session's `PerSeq` slot.
    pub(crate) per_seq_slots: BTreeMap<String, Arc<PageAlignedBytes>>,
    /// Non-preserved `Carry` buffers (populated only for carry-only manifests without device states).
    pub(crate) carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
    /// Strict-prefix recurrent checkpoints sorted ascending by `token_history.len()`.
    pub(crate) checkpoints: Vec<SnapshotRecurrentCheckpoint>,
    pub(crate) token_history: Vec<i64>,
    pub(crate) prompt_len: usize,
    pub(crate) positions_3d: Option<MropePositions>,
    pub(crate) mrope_pos_delta: i32,
    /// `true` when this snapshot captures the complete mutable sequence state for the session.
    pub(crate) covers_full_sequence_state: bool,
    pub(crate) bytes: u64,
    pub(crate) last_used_seq: u64,
    pub(crate) _budget_guard: Option<RamBudgetGuard>,
}

impl DramSessionSnapshot {
    pub(crate) fn kv_bytes(&self) -> u64 {
        self.kv_pages.values().map(|v| v.len() as u64).sum()
    }

    pub(crate) fn gdn_bytes(&self) -> u64 {
        self.per_seq_slots.values().map(|v| v.len() as u64).sum()
    }

    pub(crate) fn checkpoint_bytes(&self) -> u64 {
        self.checkpoints.iter().map(SnapshotRecurrentCheckpoint::payload_bytes).sum()
    }

    pub(crate) fn payload_bytes(&self) -> u64 {
        let carry: u64 = self.carry_buffers.values().map(|v| v.len() as u64).sum();
        self.kv_bytes().saturating_add(self.gdn_bytes()).saturating_add(carry).saturating_add(self.checkpoint_bytes())
    }

    /// Drops embedded checkpoints (oldest non-anchor first) only when needed to fit a hard DRAM
    /// budget cap that still fits the terminal KV + recurrent state.
    pub(crate) fn trim_checkpoints_to_fit(&mut self, max_bytes: u64) {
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
/// [`SnapshotCatalog::reusable_prefix_len`] reports restorable prefixes (including embedded
/// recurrent checkpoint boundaries) while the KV/GDN snapshot payload resides on SSD.
pub(crate) struct SpilledSessionMeta {
    pub(crate) token_history: Vec<i64>,
    pub(crate) checkpoint_prefixes: Vec<Vec<i64>>,
    pub(crate) kv_bytes: u64,
    pub(crate) gdn_bytes: u64,
    pub(crate) spill_path: PathBuf,
    pub(crate) covers_full_sequence_state: bool,
}

/// Streams `snap` directly to `path` via atomic 16 MiB `O_DIRECT` transfers (zero full-file
/// `wire_bytes` buffer, `hwm_delta_mib <= 0.2 MiB`), aligning every `>= 4 KiB` KV/GDN payload blob
/// to a 4096-byte file boundary and appending a streaming 64 KiB chunked checksum.
pub(crate) fn spill_session_snapshot_odirect(path: &Path, snap: &DramSessionSnapshot) -> Result<u64, ServeError> {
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
    if let Some(ref p3) = snap.positions_3d {
        flags |= 1 << 0;
        if matches!(p3, MropePositions::VisionSpan { .. }) {
            flags |= 1 << 2;
        }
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
        match p3 {
            MropePositions::FullPrompt(coords) => {
                write_hashed(&mut writer, &mut hasher, &(coords.len() as u64).to_le_bytes())?;
                for c3 in coords {
                    for &c in c3 {
                        write_hashed(&mut writer, &mut hasher, &c.to_le_bytes())?;
                    }
                }
            }
            MropePositions::VisionSpan { coords, max_applied_coord } => {
                write_hashed(&mut writer, &mut hasher, &(coords.len() as u64).to_le_bytes())?;
                write_hashed(&mut writer, &mut hasher, &max_applied_coord.to_le_bytes())?;
                for c3 in coords {
                    for &c in c3 {
                        write_hashed(&mut writer, &mut hasher, &c.to_le_bytes())?;
                    }
                }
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
pub(crate) fn restore_session_snapshot_odirect(path: &Path) -> Result<(DramSessionSnapshot, u64), ServeError> {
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
    let pos3d_is_vision_span = (flags & (1 << 2)) != 0;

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
        let max_applied_coord = if pos3d_is_vision_span { read_i32(&mut reader, &mut hasher)? } else { 0 };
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
        Some(if pos3d_is_vision_span {
            MropePositions::VisionSpan { coords: p3, max_applied_coord }
        } else {
            MropePositions::FullPrompt(p3)
        })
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
pub(crate) struct RecurrentCheckpoint {
    pub(crate) slot_id: u32,
    pub(crate) kv_generation: u64,
    pub(crate) token_history: Vec<i64>,
    /// `state_name -> slot_bytes` copied via `copy_state_slice_d2h`.
    pub(crate) per_seq_states: BTreeMap<String, Arc<PageAlignedBytes>>,
    pub(crate) carry_buffers: BTreeMap<String, Arc<PageAlignedBytes>>,
    pub(crate) bytes: u64,
    pub(crate) last_used_seq: u64,
    pub(crate) is_anchor: bool,
    pub(crate) _budget_guard: Option<RamBudgetGuard>,
}

pub(crate) struct RecycledBuf {
    pub(crate) buf: PageAlignedBytes,
    pub(crate) bytes: u64,
    pub(crate) _budget_guard: Option<RamBudgetGuard>,
}

/// Per-session live execution cursor & physical GPU residency binding (supporting `B >= 1`
/// concurrent slots without single-slot eviction).
pub(crate) struct ActiveSlot {
    /// 1-based physical GPU slot ID (`1..=max_resident_slots`).
    pub(crate) slot_id: u32,
    /// Ordered physical KV page IDs backing logical pages `0..page_table.len()`.
    pub(crate) page_table: Vec<u32>,
    /// `true` while this session physically owns its `slot_id` / `page_table` in VRAM.
    pub(crate) resident: bool,
    /// Number of prefix tokens currently physically valid in VRAM for this session.
    pub(crate) resident_tokens: usize,
    pub(crate) token_history: Vec<i64>,
    /// Number of prompt tokens for the active turn (used to slice `generated_tokens` for penalties).
    pub(crate) prompt_len: usize,
    /// Optional 3D mRoPE `[t, h, w]` positional coordinates supplied by `SetPositions3d` or `encode_vision`.
    pub(crate) positions_3d: Option<MropePositions>,
    /// Position offset applied to 1D decode positions after a 3D mRoPE multimodal prefill.
    pub(crate) mrope_pos_delta: i32,
    /// Only the active request owns raw media. Never serialize it into a cold snapshot.
    pub(crate) vision: Option<Arc<PreparedVision>>,
    /// Fresh metadata applies to the next turn, including a prefill starting at a cache hit.
    pub(crate) vision_fresh_for_next_prefill: bool,
    pub(crate) pending_token: i64,
    pub(crate) pending_logprob: Option<TokenLogprob>,
    pub(crate) has_pending: bool,
    /// `false` right after prefill completes (meaning `pending_token` is `tok0` and has NOT been
    /// streamed to the caller yet); `true` once `tok0` has been emitted so subsequent decode calls
    /// feed `pending_token` to the GPU and directly stream the newly predicted token(s).
    pub(crate) first_token_emitted: bool,
    pub(crate) in_prefill: bool,
    /// Per-request seed resolved once at turn start and shared across CPU `Rng` and device `Fill::Seed`.
    pub(crate) active_seed: u64,
    pub(crate) rng: Rng,
    pub(crate) stream_decoder: Option<StreamDecoder>,
    pub(crate) last_used_seq: u64,
}

impl ActiveSlot {
    /// Begin a turn in its own coordinate frame. A nonzero cache hit can skip the
    /// first prompt chunk, so physical token offset alone cannot identify a new turn.
    pub(crate) fn begin_prefill(&mut self, seed: u64, tokenizer: Option<&Arc<EdgeTokenizer>>) {
        self.in_prefill = true;
        self.has_pending = false;
        self.first_token_emitted = false;
        self.pending_logprob = None;
        self.active_seed = seed;
        self.rng = Rng::new(seed);
        self.stream_decoder = tokenizer.map(|t| StreamDecoder::new(Arc::clone(t)));
        self.mrope_pos_delta = 0;
        if !std::mem::take(&mut self.vision_fresh_for_next_prefill) {
            self.positions_3d = None;
            self.vision = None;
        }
    }

    pub(crate) fn prefill_position_delta(&self, start_offset: usize) -> i32 {
        if start_offset > 0 && self.vision.is_none() {
            self.mrope_pos_delta
        } else {
            0
        }
    }
}

pub(crate) struct CheckpointRestoreData {
    pub(crate) source_slot_id: u32,
    pub(crate) token_history: Vec<i64>,
    pub(crate) per_seq_states: Vec<(String, Arc<PageAlignedBytes>)>,
    pub(crate) carry_buffers: Vec<(String, Arc<PageAlignedBytes>)>,
}

/// Capture and restore must apply the same token boundary independently to each paged state.
/// A zero page size means the snapshot has no page geometry for this state.
pub(crate) fn snapshot_kv_page_count(tokens: usize, page_tokens: usize, available: usize) -> usize {
    if page_tokens == 0 {
        available
    } else {
        tokens.div_ceil(page_tokens).min(available)
    }
}

pub(crate) struct SnapshotCapturePlan {
    pub(crate) token_history: Vec<i64>,
    pub(crate) prompt_len: usize,
    pub(crate) positions_3d: Option<MropePositions>,
    pub(crate) mrope_pos_delta: i32,
    pub(crate) checkpoints: Vec<SnapshotRecurrentCheckpoint>,
    /// Populated when a hybrid session ended on `device_overshot` (`resident == true`,
    /// `resident_tokens == 0`): the longest valid checkpoint is promoted as the exact tip so the
    /// overshot GPU `PerSeq` state is never copied or exposed as an exact snapshot match.
    pub(crate) promoted_tip: Option<(BTreeMap<String, Arc<PageAlignedBytes>>, BTreeMap<String, Arc<PageAlignedBytes>>)>,
}

pub(crate) struct SnapshotRestoreData {
    /// `(state_name, shared_buf, active_byte_len)` — slicing prefixes copies zero bytes.
    pub(crate) kv_pages: Vec<(String, Arc<PageAlignedBytes>, usize)>,
    pub(crate) kv_page_count: usize,
    /// Per-state sliced KV page counts (`state_name -> pages`) so multi-`PagedTokens` manifests
    /// with distinct `page_tokens` slice and upload each state with its own exact page geometry.
    pub(crate) kv_state_page_counts: BTreeMap<String, usize>,
    pub(crate) per_seq_slots: Vec<(String, Arc<PageAlignedBytes>)>,
    pub(crate) carry_buffers: Vec<(String, Arc<PageAlignedBytes>)>,
    pub(crate) token_history: Vec<i64>,
    pub(crate) prompt_len: usize,
    pub(crate) positions_3d: Option<MropePositions>,
    pub(crate) mrope_pos_delta: i32,
    pub(crate) surviving_checkpoints: Vec<SnapshotRecurrentCheckpoint>,
    /// `true` when the restored snapshot belonged to the requesting `session_id` (not a donor),
    /// enabling deferred DRAM removal only AFTER GPU H2D upload succeeds.
    pub(crate) matched_own_snapshot: bool,
}

/// Pure-CPU multi-slot (`B >= 1`) session residency, per-session DRAM snapshot accounting,
/// recurrent checkpoint rewind, byte-budgeted LRU eviction, and CoW prefix-reuse ledger owned
/// by [`CliServeBackend`].
pub(crate) struct MarkRestoredParams {
    pub(crate) slot_id: u32,
    pub(crate) page_table: Vec<u32>,
    pub(crate) restored_tokens: Vec<i64>,
    pub(crate) prompt_len: usize,
    pub(crate) positions_3d: Option<MropePositions>,
    pub(crate) mrope_pos_delta: i32,
}

pub(crate) struct SnapshotCatalog {
    pub(crate) active_slots: BTreeMap<String, ActiveSlot>,
    /// 1-based physical `slot_id -> session_id` ownership map.
    pub(crate) slot_owners: BTreeMap<u32, String>,
    /// Per-slot KV generation counter (bumped when that slot is reset/evicted/invalidated).
    pub(crate) slot_kv_generations: BTreeMap<u32, u64>,
    /// Per-slot physically valid KV token count (preserved across recurrent tip truncation).
    pub(crate) slot_kv_valid_tokens: BTreeMap<u32, usize>,
    pub(crate) dram_snapshots: BTreeMap<String, DramSessionSnapshot>,
    pub(crate) dram_snapshot_bytes: u64,
    pub(crate) nvme_spills: BTreeMap<String, SpilledSessionMeta>,
    /// Optional target prompt prefix tokens supplied ahead of cold DRAM/NVMe promotion so
    /// promotion selects the exact matching donor snapshot or embedded recurrent checkpoint.
    pub(crate) pending_prefix_hints: BTreeMap<String, Vec<u32>>,
    /// Per-`PagedTokens` state geometry (`state_name -> (page_tokens, page_bytes)`) so
    /// multi-state snapshots slice each KV state with its own exact `page_tokens` / `page_bytes`.
    pub(crate) kv_state_geometry: BTreeMap<String, (usize, usize)>,
    pub(crate) checkpoints: Vec<RecurrentCheckpoint>,
    pub(crate) checkpoint_bytes: u64,
    pub(crate) recycled_bufs: Vec<RecycledBuf>,
    pub(crate) recycled_bytes: u64,
    pub(crate) dram_budget_bytes: u64,
    /// When `true`, `kaze-edge-pool::SessionPoolManager` is the single source of truth for cold
    /// DRAM session budgets; `SnapshotCatalog` never silently evicts pool-owned `dram_snapshots`
    /// against a competing local budget.
    pub(crate) pool_manages_dram: bool,
    pub(crate) ram_budget: Option<Arc<RamBudgetLedger>>,
    pub(crate) has_device_sequence_states: bool,
    /// `true` when the manifest has only rewindable `PagedTokens` KV (no `PerSeq` recurrent states
    /// and no non-preserved `Carry` buffers), permitting free longest-common-prefix KV truncation
    /// and Copy-on-Write prefix sharing across slots.
    pub(crate) is_pure_kv: bool,
    pub(crate) max_sessions: usize,
    pub(crate) lru_clock: u64,
    pub(crate) spill_files: SpillFileRegistry,
}

impl SnapshotCatalog {
    pub(crate) fn new(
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
            pool_manages_dram: false,
            ram_budget,
            has_device_sequence_states,
            is_pure_kv,
            max_sessions: DEFAULT_MAX_TRACKED_SESSIONS,
            lru_clock: 0,
            spill_files: SpillFileRegistry::default(),
        }
    }

    pub(crate) fn with_pool_managed_dram(mut self, enabled: bool) -> Self {
        self.pool_manages_dram = enabled;
        self
    }

    pub(crate) fn set_pending_prefix_hint(&mut self, session_id: &str, prefix_tokens: &[u32]) {
        if prefix_tokens.is_empty() {
            self.pending_prefix_hints.remove(session_id);
        } else {
            self.pending_prefix_hints.insert(session_id.to_string(), prefix_tokens.to_vec());
        }
    }

    pub(crate) fn clear_pending_prefix_hint(&mut self, session_id: &str) {
        self.pending_prefix_hints.remove(session_id);
    }

    pub(crate) fn next_lru_seq(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_clock
    }

    pub(crate) fn slot_generation(&self, slot_id: u32) -> u64 {
        self.slot_kv_generations.get(&slot_id).copied().unwrap_or(0)
    }

    pub(crate) fn bump_slot_generation(&mut self, slot_id: u32) -> u64 {
        let next = self.slot_generation(slot_id).wrapping_add(1);
        self.slot_kv_generations.insert(slot_id, next);
        self.slot_kv_valid_tokens.insert(slot_id, 0);
        self.clear_checkpoints_for_slot(slot_id);
        next
    }

    pub(crate) fn slot_valid_tokens(&self, slot_id: u32) -> usize {
        self.slot_kv_valid_tokens.get(&slot_id).copied().unwrap_or(0)
    }

    pub(crate) fn set_slot_valid_tokens(&mut self, slot_id: u32, tokens: usize) {
        self.slot_kv_valid_tokens.insert(slot_id, tokens);
    }

    pub(crate) fn session_slot_id(&self, session_id: &str) -> u32 {
        self.active_slots.get(session_id).map(|s| s.slot_id).unwrap_or(1).max(1)
    }

    pub(crate) fn ensure_slot_entry(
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
            vision: None,
            vision_fresh_for_next_prefill: false,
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
    pub(crate) fn bind_session_physical(
        &mut self,
        session_id: &str,
        binding: &SessionPhysicalBinding,
        cow_copies: &[(u32, u32)],
    ) {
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

        let entry = self.ensure_slot_entry(session_id, 42, None);
        entry.slot_id = target_slot;
        entry.page_table = binding.page_table.clone();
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
    pub(crate) fn remap_kv_pages(&mut self, moves: &[(u32, u32)]) {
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
    pub(crate) fn remap_slot(&mut self, session_id: &str, old_slot: u32, new_slot: u32) {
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
                        if !existing.in_prefill && existing.vision.is_none() && existing.positions_3d.is_none() {
                            existing.positions_3d = old_entry.positions_3d;
                            existing.mrope_pos_delta = old_entry.mrope_pos_delta;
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

    pub(crate) fn evict_one_recycled_buf(&mut self) -> bool {
        if self.recycled_bufs.is_empty() {
            return false;
        }
        let old = self.recycled_bufs.remove(0);
        self.recycled_bytes = self.recycled_bytes.saturating_sub(old.bytes);
        drop(old);
        true
    }

    pub(crate) fn clear_recycled_bufs(&mut self) {
        self.recycled_bufs.clear();
        self.recycled_bytes = 0;
    }

    pub(crate) fn recycle_vec_buf(&mut self, buf: PageAlignedBytes) {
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

    pub(crate) fn recycle_arc_buf(&mut self, arc: Arc<PageAlignedBytes>) {
        if let Ok(buf) = Arc::try_unwrap(arc) {
            self.recycle_vec_buf(buf);
        }
    }

    pub(crate) fn recycle_checkpoint(&mut self, cp: RecurrentCheckpoint) {
        let RecurrentCheckpoint { per_seq_states, carry_buffers, _budget_guard, .. } = cp;
        drop(_budget_guard);
        for (_, buf) in per_seq_states {
            self.recycle_arc_buf(buf);
        }
        for (_, buf) in carry_buffers {
            self.recycle_arc_buf(buf);
        }
    }

    pub(crate) fn recycle_snapshot(&mut self, snap: DramSessionSnapshot) {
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
    pub(crate) fn take_or_alloc_buf(&mut self, len: usize) -> PageAlignedBytes {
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

    pub(crate) fn clear_checkpoints(&mut self) {
        self.checkpoints.clear();
        self.checkpoint_bytes = 0;
        self.clear_recycled_bufs();
    }

    pub(crate) fn clear_checkpoints_for_slot(&mut self, slot_id: u32) {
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

    pub(crate) fn prune_checkpoints_after(&mut self, slot_id: u32, max_len: usize) {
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

    pub(crate) fn has_checkpoint_at(&self, slot_id: u32, token_len: usize) -> bool {
        let kv_gen = self.slot_generation(slot_id);
        self.checkpoints
            .iter()
            .any(|cp| cp.slot_id == slot_id && cp.kv_generation == kv_gen && cp.token_history.len() == token_len)
    }

    pub(crate) fn remove_snapshot(&mut self, session_id: &str) -> Option<DramSessionSnapshot> {
        let old = self.dram_snapshots.remove(session_id)?;
        self.dram_snapshot_bytes = self.dram_snapshot_bytes.saturating_sub(old.bytes);
        Some(old)
    }

    /// Records compact NVMe-spilled prefix/size metadata (including embedded recurrent checkpoint
    /// boundaries) so `reusable_prefix_len` stays accurate while the serialized snapshot lives on disk.
    pub(crate) fn record_nvme_spill(&mut self, session_id: &str, snap: &DramSessionSnapshot, spill_path: PathBuf) {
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

    pub(crate) fn remove_nvme_spill(&mut self, session_id: &str) -> Option<SpilledSessionMeta> {
        self.nvme_spills.remove(session_id)
    }

    pub(crate) fn rollback_nvme_spill_if_path(&mut self, session_id: &str, spill_path: &Path) {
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
    pub(crate) fn restore_nvme_spill_snapshot(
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
        // Reserve DRAM capacity BEFORE removing/unregistering the `.spill` metadata so a DRAM
        // capacity rejection never leaks or orphans the on-disk `.spill` file.
        if !self.insert_dram_snapshot_inner(session_id, snap, false) {
            return Err(ServeError::Capacity(format!(
                "restored spill snapshot for session `{session_id}` exceeds DRAM budget"
            )));
        }
        self.spill_files.unregister(session_id, path);
        let _ = self.nvme_spills.remove(session_id);
        Ok(true)
    }

    /// Evicts the least-recently-used DRAM snapshot.
    pub(crate) fn evict_lru_snapshot(&mut self) -> bool {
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
    pub(crate) fn evict_lru_checkpoint(&mut self) -> bool {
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
    pub(crate) fn release_session(&mut self, session_id: &str) {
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
    pub(crate) fn detach_session_from_vram(&mut self, session_id: &str) {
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
    pub(crate) fn enforce_session_cap(&mut self) {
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

    /// Reserves `bytes` against `dram_budget_bytes` and optional shared `RamBudgetLedger`.
    ///
    /// When `self.pool_manages_dram == true`, `SessionPoolManager` is the single source of truth
    /// for cold DRAM session (`dram_snapshots`) budgets:
    /// - For pool-owned snapshots (`prefer_evict_snapshots == true`), we drain idle recycled slabs
    ///   and auxiliary checkpoints first and NEVER silently evict another pool-tracked `DramCold`
    ///   snapshot against a competing budget (only enforcing hard OS `RamBudgetLedger`).
    /// - For auxiliary checkpoints (`prefer_evict_snapshots == false`), we evict recycled slabs
    ///   and older checkpoints without evicting pool-owned `dram_snapshots`.
    pub(crate) fn reserve_dram_for_allocation(
        &mut self,
        bytes: u64,
        prefer_evict_snapshots: bool,
    ) -> Option<Option<RamBudgetGuard>> {
        if let Some(ref ledger) = self.ram_budget {
            if !ledger.is_unrestricted() && bytes > ledger.limit_bytes() {
                return None;
            }
        }

        if self.pool_manages_dram {
            // Drain warm idle recycled slabs & auxiliary checkpoints if total DRAM exceeds budget,
            // never silently evicting pool-owned `dram_snapshots`.
            if self.dram_budget_bytes > 0 {
                while self
                    .dram_snapshot_bytes
                    .saturating_add(self.checkpoint_bytes)
                    .saturating_add(self.recycled_bytes)
                    .saturating_add(bytes)
                    > self.dram_budget_bytes
                {
                    if self.evict_one_recycled_buf() || self.evict_lru_checkpoint() {
                        continue;
                    }
                    // For auxiliary checkpoints, respect the budget ceiling strictly; for pool-owned
                    // snapshots, defer eviction authority to `SessionPoolManager` unless hard OS
                    // `RamBudgetLedger` rejects below.
                    if !prefer_evict_snapshots {
                        return None;
                    }
                    break;
                }
            }
        } else {
            if self.dram_budget_bytes > 0 && bytes > self.dram_budget_bytes {
                return None;
            }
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
        }

        // Atomically reserve from the single shared `RamBudgetLedger` (when `--ram-budget` is active).
        if let Some(ledger) = self.ram_budget.clone() {
            if !ledger.is_unrestricted() {
                loop {
                    match ledger.try_reserve(bytes) {
                        Ok(guard) => return Some(Some(guard)),
                        Err(_) => {
                            let freed = if self.pool_manages_dram {
                                self.evict_one_recycled_buf() || self.evict_lru_checkpoint()
                            } else {
                                self.evict_one(prefer_evict_snapshots)
                            };
                            if !freed {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        Some(None)
    }

    pub(crate) fn evict_one(&mut self, prefer_evict_snapshots: bool) -> bool {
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
    pub(crate) fn store_checkpoint(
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
    pub(crate) fn insert_dram_snapshot(&mut self, session_id: &str, snap: DramSessionSnapshot) -> bool {
        self.insert_dram_snapshot_inner(session_id, snap, true)
    }

    fn insert_dram_snapshot_inner(
        &mut self,
        session_id: &str,
        mut snap: DramSessionSnapshot,
        unlink_stale_spill: bool,
    ) -> bool {
        if let Some(old) = self.remove_snapshot(session_id) {
            self.recycle_snapshot(old);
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
        if unlink_stale_spill {
            if let Some(stale_spill) = self.remove_nvme_spill(session_id) {
                self.spill_files.unregister(session_id, &stale_spill.spill_path);
                let _ = std::fs::remove_file(&stale_spill.spill_path);
            }
        }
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
    pub(crate) fn store_carry_only_snapshot<F>(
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
    pub(crate) fn slot_resident_tokens(&self, slot_id: u32) -> Option<(&str, &[i64])> {
        let sid = self.slot_owners.get(&slot_id)?;
        let cur = self.active_slots.get(sid)?;
        if !cur.resident {
            return None;
        }
        let r = cur.resident_tokens.min(cur.token_history.len());
        (r > 0).then_some((sid.as_str(), &cur.token_history[..r]))
    }

    /// The pool may have committed a sampled token whose KV has not been computed yet.
    /// Verify the actual donor, including checkpoint-only slots after speculative rollback.
    pub(crate) fn live_kv_covers(&self, session_id: &str, prefix: &[u32]) -> bool {
        let Some(slot) = self.active_slots.get(session_id) else {
            return false;
        };
        if self.slot_owners.get(&slot.slot_id).map(String::as_str) != Some(session_id)
            || self.slot_valid_tokens(slot.slot_id) < prefix.len()
        {
            return false;
        }
        if slot.resident
            && (self.is_pure_kv || slot.resident_tokens == prefix.len())
            && slot.resident_tokens >= prefix.len()
            && starts_with_i64_u32(&slot.token_history, prefix)
        {
            return true;
        }
        self.checkpoints.iter().any(|cp| {
            cp.slot_id == slot.slot_id
                && cp.kv_generation == self.slot_generation(slot.slot_id)
                && eq_i64_u32(&cp.token_history, prefix)
        })
    }

    /// Finds any live resident sibling slot whose resident history matches `expected_prefix`
    /// (for pure-KV CoW prefix sharing or recurrent slot-to-slot prefix cloning).
    pub(crate) fn find_resident_donor_for_prefix(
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
    pub(crate) fn adopt_slot_len(&mut self, slot_id: u32, new_session_id: &str, adopted_len: usize) {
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
    pub(crate) fn find_checkpoint_for_rewind_u32(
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
    pub(crate) fn evict_slot<F>(
        &mut self,
        slot_id: u32,
        needed_bytes: u64,
        read_buffers: F,
    ) -> Result<Option<String>, ServeError>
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
    pub(crate) fn invalidate_slot(&mut self, slot_id: u32) {
        if let Some(active_sid) = self.slot_owners.remove(&slot_id) {
            if let Some(cur) = self.active_slots.get_mut(&active_sid) {
                cur.resident = false;
                cur.resident_tokens = 0;
            }
        }
        self.bump_slot_generation(slot_id);
    }

    /// Invalidates all live GPU slot residencies (used on single-slot unpaged shrink or global reset).
    pub(crate) fn invalidate_all_residency(&mut self) {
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
    pub(crate) fn invalidate_kv_pages_above(&mut self, surviving_pages: u32) {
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
    pub(crate) fn invalidate_slots_at_or_above(&mut self, surviving_slots: u64) {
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
    pub(crate) fn on_generation_truncated(&mut self, session_id: &str, discarded_tokens: usize) {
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
    pub(crate) fn plan_snapshot_capture(&self, session_id: &str, slot_id: u32) -> Option<SnapshotCapturePlan> {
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
    pub(crate) fn evaluate_snapshot_restore(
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
    pub(crate) fn build_snapshot_restore_data(
        snap: &DramSessionSnapshot,
        restore_len: usize,
        chosen_cp_idx: Option<usize>,
        kv_state_geometry: &BTreeMap<String, (usize, usize)>,
    ) -> SnapshotRestoreData {
        let fallback_kv_pages = snapshot_kv_page_count(restore_len, snap.kv_page_tokens, snap.kv_page_count);

        let mut kv_state_page_counts = BTreeMap::new();
        let kv_pages: Vec<(String, Arc<PageAlignedBytes>, usize)> = snap
            .kv_pages
            .iter()
            .map(|(sname, data)| {
                if let Some(&(pt, pb)) = kv_state_geometry.get(sname) {
                    if pt > 0 && pb > 0 && data.len() % pb == 0 {
                        let captured_pages = data.len() / pb;
                        // Older snapshots can include reserved decode pages even at full restore.
                        let state_pages = snapshot_kv_page_count(restore_len, pt, captured_pages);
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
            matched_own_snapshot: false,
        }
    }

    /// Returns restorable DRAM snapshot payload when a complete physical DRAM snapshot
    /// (`covers_full_sequence_state == true`) matches `session_id` or an anonymous donor snapshot
    /// (including embedded recurrent checkpoints and pure-KV prefix slicing).
    ///
    /// Donor snapshots belonging to another `session_id` are never removed from DRAM on hit so
    /// the donor remains available for subsequent turns.
    pub(crate) fn prepare_restore_snapshot_u32(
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
        let is_own = matched_key == session_id;
        let should_remove = remove_on_hit && is_own;

        if should_remove {
            let snap = self.remove_snapshot(&matched_key)?;
            let mut data =
                Self::build_snapshot_restore_data(&snap, restore_len, chosen_cp_idx, &self.kv_state_geometry);
            data.matched_own_snapshot = is_own;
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
        let mut data = Self::build_snapshot_restore_data(snap_ref, restore_len, chosen_cp_idx, geom);
        data.matched_own_snapshot = is_own;
        Some(data)
    }

    /// Records that `session_id`'s snapshot was restored into GPU `slot_id` / `page_table`.
    pub(crate) fn mark_restored(&mut self, session_id: &str, params: MarkRestoredParams) {
        let MarkRestoredParams { slot_id, page_table, restored_tokens, prompt_len, positions_3d, mrope_pos_delta } =
            params;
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
        // A new prompt supplies its own absolute coordinate frame, including its cached prefix.
        // Only a resume of the captured sequence can inherit that sequence's decode offset.
        if !cur.in_prefill && !cur.vision_fresh_for_next_prefill && cur.vision.is_none() {
            cur.positions_3d = positions_3d;
            cur.mrope_pos_delta = mrope_pos_delta;
        }
        cur.resident = true;
        cur.resident_tokens = restored_len;
        cur.last_used_seq = lru_seq;
    }

    /// Exact reusable prefix length currently resident in live VRAM slots or unbroken live GPU
    /// [`RecurrentCheckpoint`]s (plus carry-only DRAM snapshots for manifests without device
    /// sequence states), NEVER counting unpromoted device-state DRAM/NVMe cold snapshots.
    pub(crate) fn live_reusable_prefix_len(&self, _session_id: &str, prefix_tokens: &[u32]) -> usize {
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
    pub(crate) fn preferred_cold_prefix_donor(&self, session_id: &str, prefix_tokens: &[u32]) -> Option<String> {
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
    pub(crate) fn reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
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

    /// Computes overall reusable prefix length, live-VRAM-only reusable length, and optional cold
    /// donor session ID in a single read-locked pass.
    pub(crate) fn query_prefix_reuse(
        &self,
        session_id: &str,
        prefix_tokens: &[u32],
    ) -> kaze_edge_serve::PrefixReuseInfo {
        let reusable_len = self.reusable_prefix_len(session_id, prefix_tokens);
        let live_reusable_len = self.live_reusable_prefix_len(session_id, prefix_tokens);
        let cold_donor = if live_reusable_len < reusable_len {
            self.preferred_cold_prefix_donor(session_id, prefix_tokens)
        } else {
            None
        };
        kaze_edge_serve::PrefixReuseInfo { reusable_len, live_reusable_len, cold_donor }
    }
}

impl Drop for SnapshotCatalog {
    fn drop(&mut self) {
        for meta in self.nvme_spills.values() {
            let _ = std::fs::remove_file(&meta.spill_path);
        }
        self.nvme_spills.clear();
    }
}

/// Parses image dimensions `(width, height)` from raw PNG or JPEG bytes in pure safe Rust.
pub(crate) fn parse_image_dimensions(data: &[u8]) -> Option<(u32, u32)> {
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

/// One complete, content-addressed placeholder sequence and its encoder input/output ranges.
struct VisionItem {
    prompt: std::ops::Range<usize>,
    pixels: std::ops::Range<usize>,
    patches: std::ops::Range<usize>,
}

pub(crate) struct PreparedVision {
    items: Vec<VisionItem>,
    pixels: Vec<u8>,
    grid: Vec<i32>,
    grid_width: usize,
}

pub(crate) struct VisionChunk<'a> {
    pub(crate) pixels: &'a [u8],
    pub(crate) grid: &'a [i32],
    pub(crate) mask: Vec<u8>,
    pub(crate) num_media: usize,
    pub(crate) encoded_rows: usize,
    pub(crate) consumed: std::ops::Range<usize>,
    pub(crate) prior_markers: usize,
}

impl PreparedVision {
    pub(crate) fn media_tokens(&self) -> usize {
        self.items.last().map_or(0, |item| item.patches.end)
    }

    /// The complete prompt determines the decode offset independently of the cache hit length.
    pub(crate) fn vision_positions(&self, coords: Vec<[i32; 3]>) -> MropePositions {
        let markers = self.items.iter().flat_map(|item| item.prompt.clone());
        let max_applied_coord = markers
            .zip(&coords)
            .map(|(pos, &[dt, h, w])| (pos as i32).saturating_add(dt).max(h).max(w))
            .max()
            .unwrap_or(0);
        MropePositions::VisionSpan { coords, max_applied_coord }
    }

    /// A marker can represent an entire image or a single patch. Only dense, one-marker-per-
    /// patch runs have a row offset inside the embedding. Other markers consume a whole image.
    pub(crate) fn chunk(&self, range: std::ops::Range<usize>) -> Option<VisionChunk<'_>> {
        let start = self.items.partition_point(|it| it.prompt.end <= range.start);
        let end = self.items.partition_point(|it| it.prompt.start < range.end);
        if start >= end || range.is_empty() {
            return None;
        }
        let first = &self.items[start];
        let last = &self.items[end - 1];
        let mut mask = vec![0u8; range.len()];
        for item in &self.items[start..end] {
            mask[item.prompt.start.saturating_sub(range.start)..item.prompt.end.min(range.end) - range.start].fill(1);
        }
        let skipped = range.start.saturating_sub(first.prompt.start);
        let prior_markers = self.items[..start].iter().map(|it| it.prompt.len()).sum::<usize>() + skipped;
        let encoded_rows = last.patches.end - first.patches.start;
        let skip_rows = if first.prompt.len() == first.patches.len() { skipped } else { 0 };
        let tail = if last.prompt.len() == last.patches.len() { last.prompt.end.saturating_sub(range.end) } else { 0 };
        Some(VisionChunk {
            pixels: &self.pixels[first.pixels.start..last.pixels.end],
            grid: &self.grid[start * self.grid_width..end * self.grid_width],
            num_media: end - start,
            mask,
            prior_markers,
            encoded_rows,
            consumed: skip_rows..encoded_rows - tail,
        })
    }
}

pub(crate) struct VisionInputs {
    pub(crate) plan: PreparedVision,
    pub(crate) positions: Option<Vec<[i32; 3]>>,
}

/// Derive exact spans from complete prefix keys, independent of prefill chunk boundaries.
pub(crate) fn build_vision_media_inputs(
    attachments: &[MediaAttachment],
    keys: &[PrefixKey],
    media_tokens_cap: usize,
    grid_width: usize,
    patch_size: usize,
    generate_3d_positions: bool,
) -> Result<VisionInputs, ServeError> {
    if attachments.is_empty() || attachments.len() > media_tokens_cap {
        return Err(ServeError::Http("expected at least one visual patch per attachment".into()));
    }
    let mut cursor = 0;
    let mut spans = Vec::with_capacity(attachments.len());
    for att in attachments {
        while keys.get(cursor).is_some_and(|key| !key.is_media()) {
            cursor += 1;
        }
        let start = cursor;
        while keys.get(cursor) == Some(&PrefixKey::media_patch(att.content_hash, (cursor - start) as u32)) {
            cursor += 1;
        }
        if cursor == start {
            return Err(ServeError::Http("missing or ambiguous complete media placeholder for attachment".into()));
        }
        spans.push(start..cursor);
    }
    if keys[cursor..].iter().any(|key| key.is_media()) {
        return Err(ServeError::Http("media placeholders do not match attachment count".into()));
    }
    let cap = media_tokens_cap.max(1);
    let ps = patch_size.max(1);
    let mut pixel_bytes = Vec::new();
    let mut raw_triples: Vec<[usize; 3]> = Vec::with_capacity(attachments.len());

    for att in attachments {
        pixel_bytes.extend_from_slice(&att.data);
        let (gh, gw) = match parse_image_dimensions(&att.data) {
            Some((w, h)) => ((h as usize).div_ceil(ps).max(1), (w as usize).div_ceil(ps).max(1)),
            None => (1, 1),
        };
        raw_triples.push([1, gh, gw]);
    }

    // Clamp total visual tokens to `media_tokens_cap` while keeping every item >= 1 token.
    let mut total_toks: usize =
        raw_triples.iter().map(|&[t, h, w]| t.saturating_mul(h).saturating_mul(w)).fold(0, usize::saturating_add);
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

    let mut positions = generate_3d_positions.then(Vec::new);
    let mut items = Vec::with_capacity(attachments.len());
    let mut byte_start = 0;
    let mut patch_start = 0;
    for (i, prompt) in spans.into_iter().enumerate() {
        let [t, h, w] = raw_triples[i];
        let n = t * h * w;
        if let Some(coords) = positions.as_mut() {
            // Index each image independently even when its placeholder width differs from
            // its encoder row count. Never consume coordinates belonging to the next image.
            coords.extend((0..prompt.len()).map(|j| {
                let patch = j.min(n - 1);
                [i as i32, (patch / w) as i32, (patch % w) as i32]
            }));
        }
        let byte_end = byte_start + attachments[i].data.len();
        items.push(VisionItem { prompt, pixels: byte_start..byte_end, patches: patch_start..patch_start + n });
        byte_start = byte_end;
        patch_start += n;
    }
    debug_assert_eq!(patch_start, media_tokens);
    Ok(VisionInputs {
        plan: PreparedVision { items, pixels: pixel_bytes, grid: grid_flat, grid_width: gw_dim },
        positions,
    })
}

/// Builds per-token 3D mRoPE coordinates for prefill chunk `[abs_start .. abs_start + slice_len)`,
/// dispatching explicitly on [`MropePositions`] (full-prompt exact slice vs vision-span coordinates
/// aligned to `media_mask`) without fragile length heuristics.
pub(crate) fn build_chunk_positions_3d(
    stored_p3: &MropePositions,
    abs_start: usize,
    slice_len: usize,
    media_mask: Option<&[u8]>,
    prior_media_tokens: usize,
    pos_delta: i32,
) -> Vec<[i32; 3]> {
    match stored_p3 {
        MropePositions::FullPrompt(coords) => {
            let mut out = Vec::with_capacity(slice_len);
            for i in 0..slice_len {
                let abs = abs_start + i;
                if let Some(&c) = coords.get(abs) {
                    out.push(c);
                } else {
                    let p = (abs as i32).saturating_add(pos_delta);
                    out.push([p, p, p]);
                }
            }
            out
        }
        MropePositions::VisionSpan { coords, .. } => {
            let mut out = Vec::with_capacity(slice_len);
            let mut media_cursor = prior_media_tokens;
            for i in 0..slice_len {
                let abs_pos = ((abs_start + i) as i32).saturating_add(pos_delta);
                let is_media = media_mask.and_then(|m| m.get(i)).is_some_and(|&v| v != 0);
                if is_media && media_cursor < coords.len() {
                    let [dt, dh, dw] = coords[media_cursor];
                    out.push([abs_pos.saturating_add(dt), dh, dw]);
                    media_cursor += 1;
                } else {
                    out.push([abs_pos, abs_pos, abs_pos]);
                }
            }
            out
        }
    }
}

/// Computes `mrope_pos_delta` so post-prefill 1D decode positions continue monotonically beyond
/// the maximum applied 3D coordinate across the prompt.
pub(crate) fn compute_mrope_pos_delta(positions_3d: &MropePositions, prompt_len: usize) -> i32 {
    let max_coord = match positions_3d {
        MropePositions::FullPrompt(coords) => coords.iter().flat_map(|c| c.iter().copied()).max().unwrap_or(0),
        MropePositions::VisionSpan { max_applied_coord, .. } => *max_applied_coord,
    };
    let expected_end = prompt_len.saturating_sub(1) as i32;
    max_coord.saturating_sub(expected_end).max(0)
}

/// Tokenizes a string candidate both standalone and prefixed with a sentinel word so BPE
/// merges (e.g. `\n<think>`) are captured cleanly without hardcoding token IDs.
pub(crate) fn encode_suffix_variants(tok: &EdgeTokenizer, text: &str, out: &mut Vec<Vec<u32>>) {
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
pub(crate) fn full_prompt_ends_with(expected_prefix: &[u32], chunk: &[u32], suffix: &[u32]) -> bool {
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
pub(crate) fn find_full_prompt_suffix_split(
    expected_prefix: &[u32],
    chunk: &[u32],
    candidates: &[Vec<u32>],
) -> Option<usize> {
    let total = expected_prefix.len() + chunk.len();
    candidates
        .iter()
        .filter(|suf| full_prompt_ends_with(expected_prefix, chunk, suf.as_slice()))
        .max_by_key(|suf| suf.len())
        .map(|suf| total - suf.len())
}

/// Finds all ascending absolute end offsets inside `[token_offset + 1 ..= token_offset + chunk.len()]`
/// where any declarative `StateInfo::anchor_tokens` sequence completes.
pub(crate) fn find_anchor_end_offsets(expected_prefix: &[u32], chunk: &[u32], anchors: &[Vec<u32>]) -> Vec<usize> {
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
