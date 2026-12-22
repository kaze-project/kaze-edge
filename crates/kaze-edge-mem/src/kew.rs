//! `.kew` (Kaze-Edge Weights) 4096B-aligned local cache packer and zero-copy `O_DIRECT` reader.
//!
//! `.kew` is an optional machine-local 4096B-aligned cache (NEVER a model distribution format).
//! It supports:
//! - Full packing (`PackMode::All`),
//! - Selective tier packing (`PackMode::OnlyTier(ArenaTier::NvmeDirect)`) — materializing only
//!   buffers placed in or overflowing into `nvme_direct` (`partial: true`) so laptops do not
//!   duplicate an entire safetensors checkpoint on SSD, and
//! - Post-`derive` packing ([`pack_kew_from_memory`], `derive_completed: true`) — persisting
//!   finalized post-`derive` weight layouts while omitting transient `source` buffers.
//!
//! Packing stages every shard and `index.json` into temporary sibling files, calls `fsync`, and
//! atomically renames them into place so repacking over an active `--kew-cache` never causes
//! `SIGBUS` in live `mmap` readers.

use crate::arena::{HostPinnedRegion, VramBuffer};
use crate::cuda_driver::CudaContext;
use crate::manager::MemoryManager;
use crate::nvme::{
    fsync_parent_dir, is_odirect_unsupported, retain_in_flight_dma_buf, unique_temp_sibling, AlignedBuf, DirectFile,
    NvmeBacking, NvmeDirectEngine, TempFileGuard,
};
use crate::os::{fadvise_dontneed, read_exact_at};
use crate::safetensors::{clip_copies_to_window, AsyncH2dPipeline, SafetensorsIndex};
use crate::MemError;
pub use kaze_edge_manifest::canonical_manifest_sha256;
use kaze_edge_manifest::{
    align_up, compute_layout, derive_written_buffers, kew_fingerprint_matches_with_context,
    kew_weights_fingerprint_with_context, safetensors_sources_digest_with_overlays, validate_relative_artifact_path,
    ArenaTier, BufferKind, BufferSpec, ConstValue, DType, IoEngine, KewBufferEntry, KewFingerprintContext, KewIndex,
    KewShardMeta, MachineConfig, Manifest, Verified, KEW_ALIGN_BYTES, KEW_FORMAT_VERSION, KEW_INDEX_FILENAME,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Default maximum shard size (`8 GiB`).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const KEW_PACK_STREAM_WINDOW_BYTES: usize = 64 * 1024 * 1024; // 64 MiB bounded RAM for large packs
const KEW_VRAM_HALF_STAGE_BYTES: u64 = 16 * 1024 * 1024; // 2 x 16 MiB = 32 MiB double-buffered pinned slab

/// Controls which weight buffers are materialized into a `.kew` cache directory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PackMode {
    /// Materialize every eligible weight/source buffer into `.kew` (`partial: false`).
    #[default]
    All,
    /// Materialize only buffers residing in (or configured with `overflow_arena` in) `tier`
    /// (`partial: true`). Most commonly `PackMode::OnlyTier(ArenaTier::NvmeDirect)`.
    OnlyTier(ArenaTier),
}

impl PackMode {
    pub fn is_partial(self) -> bool {
        matches!(self, Self::OnlyTier(_))
    }

    /// Returns `true` if `bspec` should be included under this `PackMode`.
    pub fn selects_buffer(self, manifest: &Manifest, bspec: &BufferSpec) -> bool {
        match self {
            Self::All => true,
            Self::OnlyTier(target) => {
                let primary_match = manifest.arenas.get(&bspec.arena).is_some_and(|a| a.tier() == target);
                let overflow_match = bspec
                    .overflow_arena
                    .as_deref()
                    .and_then(|aname| manifest.arenas.get(aname))
                    .is_some_and(|a| a.tier() == target);
                primary_match || overflow_match
            }
        }
    }
}

enum ShardWriter {
    Direct { file: DirectFile },
    Buffered { file: File },
}

impl ShardWriter {
    fn create(path: &Path) -> Result<Self, MemError> {
        // Prefer O_DIRECT (zero dirty Linux page-cache buildup on large multi-shard packs),
        // seamlessly falling back to buffered File on filesystems without O_DIRECT (e.g. tmpfs).
        match DirectFile::create_readwrite(path) {
            Ok(file) => Ok(Self::Direct { file }),
            Err(e) if is_odirect_unsupported(&e) => {
                let file = File::create(path).map_err(|err| MemError::Os { op: "create(kew_shard)", source: err })?;
                Ok(Self::Buffered { file })
            }
            Err(e) => Err(e),
        }
    }

    fn write_aligned(
        &mut self,
        engine: &NvmeDirectEngine,
        file_offset: u64,
        buf: &AlignedBuf,
        len: usize,
    ) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        debug_assert!(len <= buf.len());
        match self {
            Self::Direct { file } => {
                // SAFETY: `buf` is 4096B-aligned with length >= `len`, and callers only pass
                // 4096B-aligned `file_offset` and `len`.
                let res = unsafe { engine.write_raw_aligned(file, file_offset, buf.as_ptr(), len) };
                if res.is_err() && engine.is_poisoned() {
                    buf.mark_dma_poisoned();
                }
                res
            }
            Self::Buffered { file } => {
                // Defer `sync_data()` to `finish()`, dropping clean cache asynchronously.
                file.write_all(&buf.as_slice()[..len])
                    .map_err(|e| MemError::Os { op: "write_all(kew_shard)", source: e })?;
                fadvise_dontneed(file, file_offset, len as u64);
                Ok(())
            }
        }
    }

    fn finish(self) -> Result<(), MemError> {
        match self {
            Self::Direct { file } => file.sync_all(),
            Self::Buffered { mut file } => {
                file.flush().map_err(|e| MemError::Os { op: "flush(kew_shard)", source: e })?;
                file.sync_data().map_err(|e| MemError::Os { op: "sync_data(kew_shard)", source: e })?;
                if let Ok(meta) = file.metadata() {
                    fadvise_dontneed(&file, 0, meta.len());
                }
                Ok(())
            }
        }
    }
}

/// Shared multi-shard 4096B-aligned `.kew` writer and `index.json` emitter used by both
/// [`pack_kew_selective`] and [`pack_kew_from_memory`].
///
/// Stages all shards and `index.json` into temporary sibling files guarded by RAII unlink guards,
/// calls `fsync`, and atomically renames them into place in [`Self::finish`].
struct KewShardWriter {
    out_dir: PathBuf,
    max_shard_bytes: u64,
    engine: NvmeDirectEngine,
    shards: Vec<KewShardMeta>,
    staged_shards: Vec<(PathBuf, PathBuf, TempFileGuard)>,
    buffers: BTreeMap<String, KewBufferEntry>,
    cur_shard_idx: Option<usize>,
    cur_writer: Option<ShardWriter>,
    cur_offset: u64,
}

impl KewShardWriter {
    fn new(out_dir: &Path, max_shard_bytes: u64) -> Result<Self, MemError> {
        fs::create_dir_all(out_dir).map_err(|e| MemError::Os { op: "create_dir_all(kew_out)", source: e })?;
        let engine = NvmeDirectEngine::new(IoEngine::Auto, 32, KEW_ALIGN_BYTES)?;
        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            max_shard_bytes: max_shard_bytes.max(KEW_ALIGN_BYTES),
            engine,
            shards: Vec::new(),
            staged_shards: Vec::new(),
            buffers: BTreeMap::new(),
            cur_shard_idx: None,
            cur_writer: None,
            cur_offset: 0,
        })
    }

    fn is_engine_poisoned(&self) -> bool {
        self.engine.is_poisoned()
    }

    fn alloc_stage(logical_sizes: impl Iterator<Item = u64>) -> Result<AlignedBuf, MemError> {
        let max_needed_disk: usize = logical_sizes
            .filter_map(|sz| align_up(sz, KEW_ALIGN_BYTES))
            .map(|d| d.min(KEW_PACK_STREAM_WINDOW_BYTES as u64) as usize)
            .max()
            .unwrap_or(KEW_ALIGN_BYTES as usize)
            .max(KEW_ALIGN_BYTES as usize);
        AlignedBuf::new(max_needed_disk, KEW_ALIGN_BYTES as usize)
    }

    fn open_next_shard(&mut self) -> Result<(), MemError> {
        if let (Some(idx), Some(w)) = (self.cur_shard_idx.take(), self.cur_writer.take()) {
            w.finish()?;
            self.shards[idx].total_bytes = self.cur_offset;
        }
        let idx = self.shards.len();
        let fname = format!("shard_{idx:04}.kew");
        let final_path = self.out_dir.join(&fname);
        let tmp_path = unique_temp_sibling(&final_path, "kew.tmp");
        let guard = TempFileGuard::new(tmp_path.clone());
        let writer = ShardWriter::create(&tmp_path)?;
        self.shards.push(KewShardMeta { file: fname, total_bytes: 0 });
        self.staged_shards.push((tmp_path, final_path, guard));
        self.cur_shard_idx = Some(idx);
        self.cur_writer = Some(writer);
        self.cur_offset = 0;
        Ok(())
    }

    fn write_buffer(
        &mut self,
        bname: &str,
        dtype: DType,
        logical_bytes: u64,
        stage: &mut AlignedBuf,
        mut fill_window: impl FnMut(u64, &mut AlignedBuf, usize, usize, bool) -> Result<(), MemError>,
    ) -> Result<(), MemError> {
        let disk_bytes = align_up(logical_bytes, KEW_ALIGN_BYTES)
            .ok_or_else(|| MemError::Weights(format!("buffer `{bname}` disk_bytes overflow")))?;

        let need_new = self.cur_writer.is_none()
            || (self.cur_offset > 0 && self.cur_offset.saturating_add(disk_bytes) > self.max_shard_bytes);
        if need_new {
            self.open_next_shard()?;
        }

        let writer = self.cur_writer.as_mut().expect("shard opened");
        let win_cap = stage.len();
        let single_window = disk_bytes <= win_cap as u64;
        let mut win_start = 0u64;
        while win_start < disk_bytes {
            let win_len = (disk_bytes - win_start).min(win_cap as u64) as usize;
            let logical_rem = logical_bytes.saturating_sub(win_start).min(win_len as u64) as usize;
            // Zero ONLY the alignment padding tail `[logical_rem..win_len]` instead of full 64 MiB.
            if logical_rem < win_len {
                stage.as_mut_slice()[logical_rem..win_len].fill(0);
            }
            fill_window(win_start, stage, logical_rem, win_len, single_window)?;
            writer.write_aligned(&self.engine, self.cur_offset + win_start, stage, win_len)?;
            win_start += win_len as u64;
        }

        let shard = self.cur_shard_idx.expect("shard idx");
        self.buffers.insert(
            bname.to_string(),
            KewBufferEntry { shard, offset: self.cur_offset, logical_bytes, disk_bytes, dtype, sha256: None },
        );
        self.cur_offset += disk_bytes;
        Ok(())
    }

    fn finish(
        mut self,
        manifest: &Manifest,
        partial: bool,
        derive_completed: bool,
        kew_ctx: &KewFingerprintContext<'_>,
    ) -> Result<KewIndex, MemError> {
        if let (Some(idx), Some(w)) = (self.cur_shard_idx.take(), self.cur_writer.take()) {
            w.finish()?;
            self.shards[idx].total_bytes = self.cur_offset;
        }

        let resolved_sha256 = Some(kew_weights_fingerprint_with_context(
            manifest,
            self.buffers.keys().map(String::as_str),
            derive_completed,
            kew_ctx,
        ));
        let index = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: manifest.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial,
            derive_completed,
            manifest_sha256: resolved_sha256,
            source_digest: kew_ctx.source_digest.map(str::to_string),
            shards: self.shards,
            buffers: self.buffers,
        };
        let index_json =
            index.to_json_pretty().map_err(|e| MemError::Weights(format!("failed to serialize .kew index: {e}")))?;

        // Stage `index.json` into a temp file + `fsync` before renaming shards & index atomically.
        let final_index_path = self.out_dir.join(KEW_INDEX_FILENAME);
        let tmp_index_path = unique_temp_sibling(&final_index_path, "index.tmp");
        let mut idx_guard = TempFileGuard::new(tmp_index_path.clone());
        {
            let mut f =
                File::create(&tmp_index_path).map_err(|e| MemError::Os { op: "create(kew_index_tmp)", source: e })?;
            f.write_all(index_json.as_bytes()).map_err(|e| MemError::Os { op: "write(kew_index_tmp)", source: e })?;
            f.sync_all().map_err(|e| MemError::Os { op: "fsync(kew_index_tmp)", source: e })?;
        }

        // Atomically rename every staged shard into place (old inodes stay intact for live mmap readers!).
        for (tmp_path, final_path, mut guard) in self.staged_shards.drain(..) {
            fs::rename(&tmp_path, &final_path).map_err(|e| MemError::Os { op: "rename(kew_shard)", source: e })?;
            guard.disarm();
        }

        fs::rename(&tmp_index_path, &final_index_path)
            .map_err(|e| MemError::Os { op: "rename(kew_index)", source: e })?;
        idx_guard.disarm();

        // Remove stale extra `shard_XXXX.kew` files left over from a previous larger pack.
        let live_names: BTreeSet<&str> = index.shards.iter().map(|s| s.file.as_str()).collect();
        if let Ok(entries) = fs::read_dir(&self.out_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if let Some(s) = name.to_str() {
                    if s.starts_with("shard_") && s.ends_with(".kew") && !live_names.contains(s) {
                        let _ = fs::remove_file(entry.path());
                    }
                }
            }
        }
        fsync_parent_dir(&final_index_path);

        Ok(index)
    }
}

/// Offline-packs all bound weight/source buffers in `verified` from `weights_dir` (`.safetensors`)
/// into 4096B-aligned `.kew` shards + `index.json` inside `out_dir`.
pub fn pack_kew(
    verified: &Verified,
    machine: Option<&MachineConfig>,
    weights_dir: &Path,
    out_dir: &Path,
    max_shard_bytes: u64,
) -> Result<KewIndex, MemError> {
    pack_kew_selective(verified, machine, weights_dir, &[], out_dir, max_shard_bytes, PackMode::All)
}

/// Offline-packs selected bound weight/source buffers from `.safetensors` (+ optional overlays)
/// into 4096B-aligned `.kew` shards + `index.json` using bounded <= 64 MiB staging RAM.
///
/// Automatically records [`kew_weights_fingerprint_with_context`] using `machine`'s resolved
/// calibration values.
#[allow(clippy::too_many_arguments)]
pub fn pack_kew_selective(
    verified: &Verified,
    machine: Option<&MachineConfig>,
    weights_dir: &Path,
    overlays: &[(&str, &Path)],
    out_dir: &Path,
    max_shard_bytes: u64,
    mode: PackMode,
) -> Result<KewIndex, MemError> {
    let manifest = verified.manifest();
    let resolved_calib: Option<BTreeMap<String, ConstValue>> = match machine {
        Some(cfg) => Some(cfg.resolve_calib(&manifest.calib).map_err(|e| MemError::Weights(e.to_string()))?),
        None => None,
    };
    let mut draft_dir: Option<&Path> = None;
    let mut named_overlays: Vec<(String, PathBuf)> = Vec::new();
    for &(prefix, dir) in overlays {
        if prefix == "draft::" && draft_dir.is_none() {
            draft_dir = Some(dir);
        } else {
            named_overlays.push((prefix.to_string(), dir.to_path_buf()));
        }
    }
    let source_digest = safetensors_sources_digest_with_overlays(Some(weights_dir), draft_dir, &named_overlays)
        .map_err(MemError::Weights)?;
    let kew_ctx =
        KewFingerprintContext { resolved_calib: resolved_calib.as_ref(), source_digest: source_digest.as_deref() };
    pack_kew_selective_with_context(verified, machine, weights_dir, overlays, out_dir, max_shard_bytes, mode, &kew_ctx)
}

/// Offline-packs selected bound weight/source buffers from `.safetensors` (+ optional overlays)
/// into 4096B-aligned `.kew` shards + `index.json` binding an explicit [`KewFingerprintContext`]
/// (resolved calibration and optional `.safetensors` source header/size digest).
#[allow(clippy::too_many_arguments)]
pub fn pack_kew_selective_with_context(
    verified: &Verified,
    machine: Option<&MachineConfig>,
    weights_dir: &Path,
    overlays: &[(&str, &Path)],
    out_dir: &Path,
    max_shard_bytes: u64,
    mode: PackMode,
    kew_ctx: &KewFingerprintContext<'_>,
) -> Result<KewIndex, MemError> {
    let manifest = verified.manifest();
    let layout = compute_layout(verified, machine)
        .map_err(|e| MemError::Weights(format!("failed to compute layout for pack: {e}")))?;
    let st = SafetensorsIndex::open_with_overlays(weights_dir, overlays)?;
    let mut writer = KewShardWriter::new(out_dir, max_shard_bytes)?;

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let selected: Vec<(&String, &BufferSpec)> = manifest
        .buffers
        .iter()
        .filter(|(_, bspec)| {
            matches!(bspec.kind, BufferKind::Weight | BufferKind::Source)
                && !bspec.bind.is_empty()
                && mode.selects_buffer(manifest, bspec)
        })
        .collect();

    let mut stage = KewShardWriter::alloc_stage(
        selected.iter().filter_map(|(bname, _)| layout.buffers.get(*bname)).map(|bl| bl.bytes),
    )?;

    for (bname, bspec) in selected {
        let logical_bytes = layout.buffers[bname].bytes;
        let copies = st.plan_buffer_copies(bname, bspec, logical_bytes)?;
        if let Err(e) = writer.write_buffer(
            bname,
            bspec.dtype,
            logical_bytes,
            &mut stage,
            |win_start, stg, logical_rem, win_len, single_window| {
                let win = &mut stg.as_mut_slice()[..win_len];
                if single_window {
                    st.load_into_slice(&copies, &mut win[..logical_rem], threads)
                } else {
                    let win_end = win_start + win_len as u64;
                    let clipped = clip_copies_to_window(&copies, win_start, win_end);
                    if !clipped.is_empty() {
                        st.load_into_slice(&clipped, win, threads)?;
                    }
                    Ok(())
                }
            },
        ) {
            if writer.is_engine_poisoned() || stage.is_dma_poisoned() {
                retain_in_flight_dma_buf(stage);
            }
            return Err(e);
        }
    }

    writer.finish(manifest, mode.is_partial(), false, kew_ctx)
}

/// Persists finalized weight buffers from a live [`MemoryManager`] (typically immediately after
/// running all `derive: true` programs) into 4096B-aligned `.kew` shards + `index.json`.
///
/// When `derive_completed == true`, all `BufferKind::Weight` buffers matching `mode` are written
/// (including derived weights whose `bind` is empty) while transient `BufferKind::Source` buffers
/// are intentionally omitted so future cold starts can skip `derive` completely.
/// Fails closed if `derive_completed == true` with a partial `mode` that omits any `derive`-written
/// buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_kew_from_memory(
    verified: &Verified,
    mem: &MemoryManager,
    out_dir: &Path,
    max_shard_bytes: u64,
    mode: PackMode,
    derive_completed: bool,
) -> Result<KewIndex, MemError> {
    let kew_ctx = KewFingerprintContext { resolved_calib: Some(mem.resolved_calib()), source_digest: None };
    pack_kew_from_memory_with_context(verified, mem, out_dir, max_shard_bytes, mode, derive_completed, &kew_ctx)
}

/// Like [`pack_kew_from_memory`], binding an explicit [`KewFingerprintContext`] (e.g. including
/// `safetensors_sources_digest` alongside `mem.resolved_calib()`).
#[allow(clippy::too_many_arguments)]
pub fn pack_kew_from_memory_with_context(
    verified: &Verified,
    mem: &MemoryManager,
    out_dir: &Path,
    max_shard_bytes: u64,
    mode: PackMode,
    derive_completed: bool,
    kew_ctx: &KewFingerprintContext<'_>,
) -> Result<KewIndex, MemError> {
    let manifest = verified.manifest();

    let selected: Vec<(&String, &BufferSpec)> = manifest
        .buffers
        .iter()
        .filter(|(_, bspec)| {
            let kind_ok = if derive_completed {
                bspec.kind == BufferKind::Weight
            } else {
                matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) && !bspec.bind.is_empty()
            };
            kind_ok && mode.selects_buffer(manifest, bspec)
        })
        .collect();

    // Fail closed when `derive_completed == true` would omit any `derive`-written buffer
    // (otherwise runtime skips `derive` and reads raw pre-derive `.safetensors` or fails load).
    if derive_completed {
        let selected_names: BTreeSet<&str> = selected.iter().map(|(n, _)| n.as_str()).collect();
        for dw in derive_written_buffers(manifest) {
            if manifest.buffers.get(&dw).is_some_and(|b| b.kind == BufferKind::Weight)
                && !selected_names.contains(dw.as_str())
            {
                return Err(MemError::Weights(format!(
                    "cannot pack partial post-derive `.kew` omitting derive-written weight buffer `{dw}` (use `PackMode::All` with `--run-derive`)"
                )));
            }
        }
    }

    let mut writer = KewShardWriter::new(out_dir, max_shard_bytes)?;
    let mut stage =
        KewShardWriter::alloc_stage(selected.iter().filter_map(|(bname, _)| mem.buffer(bname)).map(|addr| addr.bytes))?;

    for (bname, bspec) in selected {
        let addr = mem
            .buffer(bname)
            .ok_or_else(|| MemError::Weights(format!("buffer `{bname}` not allocated in MemoryManager")))?;
        let logical_bytes = addr.bytes;
        if let Err(e) = writer.write_buffer(
            bname,
            bspec.dtype,
            logical_bytes,
            &mut stage,
            |win_start, stg, logical_rem, win_len, _| {
                if logical_rem > 0 {
                    // Reuses `stg` directly for `nvme_direct` backings (0 extra 64 MiB `AlignedBuf`
                    // allocations per window).
                    mem.read_buffer_window_into_aligned(bname, win_start, stg, logical_rem, win_len)?;
                }
                Ok(())
            },
        ) {
            if writer.is_engine_poisoned() || stage.is_dma_poisoned() {
                retain_in_flight_dma_buf(stage);
            }
            return Err(e);
        }
    }

    let effective_ctx = KewFingerprintContext {
        resolved_calib: kew_ctx.resolved_calib.or(Some(mem.resolved_calib())),
        source_digest: kew_ctx.source_digest,
    };
    writer.finish(manifest, mode.is_partial(), derive_completed, &effective_ctx)
}

/// One buffer transfer descriptor for [`KewReader::load_many_into_vram`].
pub struct KewVramLoadItem<'a> {
    pub buf_name: &'a str,
    pub vram_buf: &'a mut VramBuffer,
    pub vram_base_offset: u64,
    pub expected_bytes: u64,
    pub expected_dtype: Option<DType>,
}

enum KewShardReader {
    Direct { file: DirectFile, len: u64 },
    Buffered { file: File, len: u64 },
}

impl KewShardReader {
    fn open(path: &Path) -> Result<Self, MemError> {
        match DirectFile::open_readonly(path) {
            Ok(file) => {
                let len = file.file_len()?;
                Ok(Self::Direct { file, len })
            }
            Err(e) if is_odirect_unsupported(&e) => {
                // Filesystem (e.g. tmpfs) does not support O_DIRECT: match `ShardWriter::Buffered`.
                let file =
                    File::open(path).map_err(|err| MemError::Os { op: "open(kew_shard_buffered)", source: err })?;
                let len =
                    file.metadata().map_err(|err| MemError::Os { op: "fstat(kew_shard_buffered)", source: err })?.len();
                Ok(Self::Buffered { file, len })
            }
            Err(e) => Err(e),
        }
    }

    fn len(&self) -> u64 {
        match self {
            Self::Direct { len, .. } | Self::Buffered { len, .. } => *len,
        }
    }

    /// Reads `len` aligned bytes starting at `file_offset` into `dst`.
    ///
    /// # Safety
    /// `[dst, dst + len)` must be valid writable memory aligned to `engine.align_bytes()`.
    unsafe fn read_aligned(
        &self,
        engine: &NvmeDirectEngine,
        file_offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        match self {
            Self::Direct { file, .. } => {
                // SAFETY: Caller guarantees `[dst, dst + len)` is valid writable aligned memory.
                unsafe { engine.read_raw_aligned(file, file_offset, dst, len) }
            }
            Self::Buffered { file, .. } => {
                // SAFETY: Caller guarantees `[dst, dst + len)` is valid writable memory.
                let slice = unsafe { std::slice::from_raw_parts_mut(dst, len) };
                read_exact_at(file, slice, file_offset)
                    .map_err(|e| MemError::Os { op: "pread(kew_shard_buffered)", source: e })?;
                fadvise_dontneed(file, file_offset, len as u64);
                Ok(())
            }
        }
    }

    /// Submits a batch of aligned reads (`(file_offset, dst_ptr, len)`) using multi-SQE `io_uring`/AIO
    /// on `Direct` shards or `pread` + `fadvise_dontneed` on `Buffered` shards.
    ///
    /// # Safety
    /// Every `(dst_ptr, len)` must be valid, writable, disjoint, and aligned to `engine.align_bytes()`.
    unsafe fn read_batch(&self, engine: &NvmeDirectEngine, reqs: &[(u64, *mut u8, usize)]) -> Result<(), MemError> {
        if reqs.is_empty() {
            return Ok(());
        }
        match self {
            Self::Direct { file, .. } => {
                // SAFETY: Caller upholds buffer validity, disjointness, and alignment.
                unsafe { engine.read_batch(file, reqs) }
            }
            Self::Buffered { file, .. } => {
                for &(foff, dst, len) in reqs {
                    if len == 0 {
                        continue;
                    }
                    // SAFETY: Caller guarantees `[dst, dst + len)` is valid writable disjoint memory.
                    let slice = unsafe { std::slice::from_raw_parts_mut(dst, len) };
                    read_exact_at(file, slice, foff)
                        .map_err(|e| MemError::Os { op: "pread(kew_shard_batch)", source: e })?;
                    fadvise_dontneed(file, foff, len as u64);
                }
                Ok(())
            }
        }
    }
}

/// Zero-copy `O_DIRECT` reader over a packed `.kew` directory (with transparent `tmpfs`
/// buffered read fallback matching `ShardWriter::Buffered`).
pub struct KewReader {
    kew_dir: PathBuf,
    index: KewIndex,
    shards: Vec<KewShardReader>,
    engine: NvmeDirectEngine,
}

impl KewReader {
    pub fn open(kew_dir: &Path, io_engine: IoEngine) -> Result<Self, MemError> {
        let idx_path = kew_dir.join(KEW_INDEX_FILENAME);
        let index = KewIndex::from_file(&idx_path).map_err(MemError::Weights)?;
        if index.align_bytes < KEW_ALIGN_BYTES
            || !index.align_bytes.is_power_of_two()
            || index.align_bytes % KEW_ALIGN_BYTES != 0
        {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: index.align_bytes });
        }
        let engine = NvmeDirectEngine::new(io_engine, 64, index.align_bytes)?;
        let mut shards = Vec::with_capacity(index.shards.len());
        for (si, s) in index.shards.iter().enumerate() {
            // Reject absolute paths and `..` path traversal in shard filenames.
            validate_relative_artifact_path(&s.file)
                .map_err(|msg| MemError::Weights(format!(".kew shard[{si}] path `{}` rejected: {msg}", s.file)))?;
            let spath = kew_dir.join(&s.file);
            let reader = KewShardReader::open(&spath)?;
            // Verify actual `fstat` shard length covers indexed `total_bytes`.
            if reader.len() < s.total_bytes {
                return Err(MemError::Weights(format!(
                    ".kew shard `{}` length ({} B) is smaller than indexed total_bytes ({} B)",
                    spath.display(),
                    reader.len(),
                    s.total_bytes
                )));
            }
            shards.push(reader);
        }
        Ok(Self { kew_dir: kew_dir.to_path_buf(), index, shards, engine })
    }

    /// Validates that this `.kew` cache belongs to `manifest` (using default calibration and no
    /// source `.safetensors` digest). Prefer [`Self::validate_against_manifest_with_context`]
    /// when resolved calibration values or `.safetensors` source digests are available.
    pub fn validate_against_manifest(&self, manifest: &Manifest) -> Result<(), MemError> {
        self.validate_against_manifest_with_context(manifest, &KewFingerprintContext::default())
    }

    /// Validates that this `.kew` cache belongs to `manifest` under `kew_ctx`:
    /// - `index.model == manifest.model`,
    /// - `index.manifest_sha256` matches under [`kew_fingerprint_matches_with_context`],
    /// - every indexed buffer matching `manifest.buffers` satisfies `entry.dtype == bspec.dtype`,
    ///   alignment (`offset % align == 0 && disk_bytes % align == 0 && disk_bytes >= logical_bytes`),
    ///   valid shard index, and `offset + disk_bytes <= shard_fstat_len`, and
    /// - when `index.derive_completed == true`, every `derive`-written weight buffer is present.
    pub fn validate_against_manifest_with_context(
        &self,
        manifest: &Manifest,
        kew_ctx: &KewFingerprintContext<'_>,
    ) -> Result<(), MemError> {
        if self.index.model != manifest.model {
            return Err(MemError::Weights(format!(
                ".kew model `{}` does not match manifest model `{}`",
                self.index.model, manifest.model
            )));
        }
        kew_fingerprint_matches_with_context(&self.index, manifest, kew_ctx)
            .map_err(|msg| MemError::Weights(format!("{} (kew dir `{}`)", msg, self.kew_dir.display())))?;

        for (bname, entry) in &self.index.buffers {
            let expected_dtype = manifest.buffers.get(bname).map(|b| b.dtype);
            let _ = self.validate_entry_struct(bname, entry, Some(entry.logical_bytes), expected_dtype)?;
        }

        if self.index.derive_completed {
            for dw in derive_written_buffers(manifest) {
                if manifest.buffers.get(&dw).is_some_and(|b| b.kind == BufferKind::Weight)
                    && !self.index.buffers.contains_key(&dw)
                {
                    return Err(MemError::Weights(format!(
                        "post-derive `.kew` cache `{}` is missing derive-written weight buffer `{dw}`",
                        self.kew_dir.display()
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn index(&self) -> &KewIndex {
        &self.index
    }

    pub fn engine(&self) -> &NvmeDirectEngine {
        &self.engine
    }

    pub fn contains_buffer(&self, buf_name: &str) -> bool {
        self.index.buffers.contains_key(buf_name)
    }

    fn validate_entry_struct<'a>(
        &'a self,
        buf_name: &str,
        entry: &'a KewBufferEntry,
        expected_bytes: Option<u64>,
        expected_dtype: Option<DType>,
    ) -> Result<(&'a KewBufferEntry, &'a KewShardReader), MemError> {
        if let Some(exp_b) = expected_bytes {
            if entry.logical_bytes != exp_b {
                return Err(MemError::Weights(format!(
                    ".kew buffer `{buf_name}` logical_bytes ({}) != expected buffer size ({exp_b})",
                    entry.logical_bytes
                )));
            }
        }
        if let Some(exp_dt) = expected_dtype {
            if entry.dtype != exp_dt {
                return Err(MemError::Weights(format!(
                    ".kew buffer `{buf_name}` dtype ({}) != manifest dtype ({exp_dt})",
                    entry.dtype
                )));
            }
        }
        let align = self.index.align_bytes;
        if entry.offset % align != 0 || entry.disk_bytes % align != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
        }
        if entry.disk_bytes < entry.logical_bytes {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` disk_bytes ({}) < logical_bytes ({})",
                entry.disk_bytes, entry.logical_bytes
            )));
        }
        let end = entry
            .offset
            .checked_add(entry.disk_bytes)
            .ok_or_else(|| MemError::Weights(format!(".kew buffer `{buf_name}` offset + disk_bytes overflow")))?;
        let shard = self
            .shards
            .get(entry.shard)
            .ok_or_else(|| MemError::Weights(format!(".kew shard {} out of bounds", entry.shard)))?;
        if end > shard.len() {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` span [{}, {end}) exceeds shard {} length ({} B)",
                entry.offset,
                entry.shard,
                shard.len()
            )));
        }
        Ok((entry, shard))
    }

    fn validated_entry(
        &self,
        buf_name: &str,
        expected_bytes: u64,
        expected_dtype: Option<DType>,
    ) -> Result<(&KewBufferEntry, &KewShardReader), MemError> {
        let entry = self
            .index
            .buffers
            .get(buf_name)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` missing from .kew index")))?;
        self.validate_entry_struct(buf_name, entry, Some(expected_bytes), expected_dtype)
    }

    /// Opens a zero-copy `O_DIRECT` [`NvmeBacking`] pointing directly at the packed `.kew`
    /// shard span for `buf_name` (0 B disk copy, 0 B host RAM), verifying `logical_bytes == expected_bytes`.
    pub fn open_buffer_nvme_backing(&self, buf_name: &str, expected_bytes: u64) -> Result<NvmeBacking, MemError> {
        self.open_buffer_nvme_backing_typed(buf_name, expected_bytes, None)
    }

    /// Like [`Self::open_buffer_nvme_backing`], also enforcing `entry.dtype == expected_dtype`.
    pub fn open_buffer_nvme_backing_typed(
        &self,
        buf_name: &str,
        expected_bytes: u64,
        expected_dtype: Option<DType>,
    ) -> Result<NvmeBacking, MemError> {
        let (entry, _) = self.validated_entry(buf_name, expected_bytes, expected_dtype)?;
        let shard_meta = self
            .index
            .shards
            .get(entry.shard)
            .ok_or_else(|| MemError::Weights(format!(".kew shard {} out of bounds", entry.shard)))?;
        NvmeBacking::open_existing(
            self.kew_dir.join(&shard_meta.file),
            entry.offset,
            entry.logical_bytes,
            entry.disk_bytes,
            self.index.align_bytes,
            false,
        )
    }

    /// Replaces an unpinned `pin_strategy: "none"` [`HostPinnedRegion`] with a lazy read-only
    /// file-backed `mmap` directly over the 4096B-aligned `.kew` shard (zero startup disk read).
    /// Fails closed if `entry.offset` does not satisfy `req_align` (or `req_align > page_size()`).
    /// Returns the effective pointer alignment on success.
    pub fn mmap_buffer_readonly(
        &self,
        buf_name: &str,
        req_align: u64,
        region: &mut HostPinnedRegion,
    ) -> Result<u64, MemError> {
        self.mmap_buffer_readonly_typed(buf_name, req_align, None, region)
    }

    /// Like [`Self::mmap_buffer_readonly`], also enforcing `entry.dtype == expected_dtype`.
    pub fn mmap_buffer_readonly_typed(
        &self,
        buf_name: &str,
        req_align: u64,
        expected_dtype: Option<DType>,
        region: &mut HostPinnedRegion,
    ) -> Result<u64, MemError> {
        let (entry, _) = self.validated_entry(buf_name, region.logical_bytes() as u64, expected_dtype)?;
        let ps = crate::numa::page_size() as u64;
        let req = req_align.max(1);
        if req > ps || entry.offset % req != 0 {
            return Err(MemError::InvalidArgument(format!(
                ".kew buffer `{buf_name}` offset {} does not satisfy alignment {req} (page_size={ps})",
                entry.offset
            )));
        }
        let shard_meta = self
            .index
            .shards
            .get(entry.shard)
            .ok_or_else(|| MemError::Weights(format!(".kew shard {} out of bounds", entry.shard)))?;
        let file = File::open(self.kew_dir.join(&shard_meta.file))
            .map_err(|e| MemError::Weights(format!("open .kew shard `{}`: {e}", shard_meta.file)))?;
        region.replace_with_file_mmap_readonly(&file, entry.offset)?;
        let actual_align = if entry.offset == 0 { ps } else { (entry.offset & entry.offset.wrapping_neg()).min(ps) };
        Ok(actual_align)
    }

    /// True zero-copy `O_DIRECT` load directly into a writable page-aligned [`HostPinnedRegion`]
    /// WITHOUT calling `region.pin()` (designed for pipelined background `PinThreadGuard`).
    /// Returns the disk read duration in nanoseconds.
    pub fn load_buffer_into_pinned_no_pin(
        &self,
        buf_name: &str,
        expected_dtype: Option<DType>,
        region: &mut HostPinnedRegion,
    ) -> Result<u128, MemError> {
        if region.is_readonly() {
            return Err(MemError::InvalidArgument(format!(
                "cannot O_DIRECT-load .kew buffer `{buf_name}` into a read-only file-mmapped region"
            )));
        }
        let (entry, shard) = self.validated_entry(buf_name, region.logical_bytes() as u64, expected_dtype)?;
        if entry.disk_bytes > region.mapped_len() as u64 {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` disk_bytes ({}) exceeds HostPinnedRegion mapped_len ({})",
                entry.disk_bytes,
                region.mapped_len()
            )));
        }
        let tr = Instant::now();
        // SAFETY: `region.host_ptr()` is page-aligned (`>= 4096B`), writable, and we verified
        // `entry.disk_bytes <= region.mapped_len()` and `entry.offset + entry.disk_bytes <= shard.len()`.
        unsafe {
            shard.read_aligned(&self.engine, entry.offset, region.host_ptr(), entry.disk_bytes as usize)?;
        }
        Ok(tr.elapsed().as_nanos())
    }

    /// True zero-copy `O_DIRECT` load directly into a page-aligned UMA-folded [`VramBuffer`]
    /// (bypassing both staging copies and H2D transfers!), falling back to staged slice copy only
    /// if the destination pointer or mapped length does not satisfy `index.align_bytes`.
    /// Returns the disk read duration in nanoseconds.
    pub fn load_buffer_into_uma_vram_no_pin(
        &self,
        buf_name: &str,
        expected_dtype: Option<DType>,
        vram_buf: &mut VramBuffer,
    ) -> Result<u128, MemError> {
        let logical_bytes = vram_buf.bytes();
        let mapped_len = vram_buf.mapped_len();
        let Some(hp) = vram_buf.host_ptr_mut() else {
            return Err(MemError::InvalidArgument(format!("buffer `{buf_name}` is not a UMA-folded VramBuffer")));
        };
        let (entry, shard) = self.validated_entry(buf_name, logical_bytes, expected_dtype)?;
        let align = self.index.align_bytes.max(KEW_ALIGN_BYTES);
        if (hp as u64) % align == 0 && entry.disk_bytes <= mapped_len as u64 {
            let tr = Instant::now();
            // SAFETY: `hp` is `align`-aligned (`>= 4096 B`), exclusively owned via `&mut VramBuffer`,
            // and `entry.disk_bytes <= mapped_len` and `entry.offset + entry.disk_bytes <= shard.len()`.
            unsafe {
                shard.read_aligned(&self.engine, entry.offset, hp, entry.disk_bytes as usize)?;
            }
            return Ok(tr.elapsed().as_nanos());
        }
        // Fallback if `.kew` alignment exceeds `mapped_len` (e.g. custom >4 KiB align).
        // SAFETY: `&mut VramBuffer` grants exclusive writable access to `[hp, +logical_bytes)`.
        let slice = unsafe { std::slice::from_raw_parts_mut(hp, logical_bytes as usize) };
        self.load_buffer_into_slice(buf_name, expected_dtype, slice)
    }

    /// Loads a `.kew` buffer into an arbitrary writable host byte slice (e.g. a `host_mapped`
    /// `Source` or `Weight` buffer). Returns disk read time in nanoseconds.
    pub fn load_buffer_into_slice(
        &self,
        buf_name: &str,
        expected_dtype: Option<DType>,
        dst: &mut [u8],
    ) -> Result<u128, MemError> {
        let (entry, shard) = self.validated_entry(buf_name, dst.len() as u64, expected_dtype)?;
        if entry.disk_bytes == 0 {
            return Ok(0);
        }
        let stage_cap_u64 = align_up(KEW_VRAM_HALF_STAGE_BYTES, self.index.align_bytes)
            .ok_or_else(|| MemError::Weights("kew slice stage alignment overflow".into()))?;
        let stage_u64 = entry.disk_bytes.min(stage_cap_u64).max(self.index.align_bytes);
        let stage_cap =
            usize::try_from(stage_u64).map_err(|_| MemError::Weights("kew slice stage exceeds usize".into()))?;
        let align_usize = usize::try_from(self.index.align_bytes)
            .map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: self.index.align_bytes })?;
        let mut stage = AlignedBuf::new(stage_cap, align_usize)?;
        let tr = Instant::now();
        let mut done = 0u64;
        while done < entry.disk_bytes {
            let disk_take = (entry.disk_bytes - done).min(stage_u64) as usize;
            let file_off = entry
                .offset
                .checked_add(done)
                .ok_or_else(|| MemError::Weights(format!(".kew buffer `{buf_name}` read offset overflow")))?;
            // SAFETY: `stage` is aligned to `self.index.align_bytes` with `stage.len() >= disk_take`.
            if let Err(e) = unsafe { shard.read_aligned(&self.engine, file_off, stage.as_mut_ptr(), disk_take) } {
                if self.engine.is_poisoned() {
                    retain_in_flight_dma_buf(stage);
                }
                return Err(e);
            }
            let logical_rem = entry.logical_bytes.saturating_sub(done).min(disk_take as u64) as usize;
            if logical_rem > 0 {
                let d_off = done as usize;
                dst[d_off..d_off + logical_rem].copy_from_slice(&stage.as_slice()[..logical_rem]);
            }
            done += disk_take as u64;
        }
        Ok(tr.elapsed().as_nanos())
    }

    /// True zero-copy `O_DIRECT` + Pin-After-Fill load directly into a page-aligned
    /// [`HostPinnedRegion`], followed by `cuMemHostRegister_v2` (if not already pinned).
    pub fn load_buffer_into_pinned(&self, buf_name: &str, region: &mut HostPinnedRegion) -> Result<u64, MemError> {
        self.load_buffer_into_pinned_timed(buf_name, region).map(|(dp, _, _)| dp)
    }

    /// Like [`load_buffer_into_pinned`], also returning `(dev_ptr, read_ms, pin_ms)`.
    pub fn load_buffer_into_pinned_timed(
        &self,
        buf_name: &str,
        region: &mut HostPinnedRegion,
    ) -> Result<(u64, u64, u64), MemError> {
        let read_ns = self.load_buffer_into_pinned_no_pin(buf_name, None, region)?;
        let read_ms = (read_ns / 1_000_000) as u64;
        if let Some(dp) = region.dev_ptr() {
            Ok((dp, read_ms, 0))
        } else if !region.allows_pin() {
            Ok((0, read_ms, 0))
        } else {
            let (dev_ptr, pin_ms) = region.pin_timed()?;
            Ok((dev_ptr, read_ms, pin_ms))
        }
    }

    /// Loads a batch of `.kew` buffers into GPU [`VramBuffer`]s using a reusable 32 MiB
    /// (`2 x 16 MiB`) NUMA-local double-buffered pinned staging slab, coalesced multi-SQE
    /// `O_DIRECT` shard reads, and asynchronous `cuMemcpyHtoDAsync_v2`.
    ///
    /// Eliminates per-buffer 16 MiB `AlignedBuf` zero-fill churn and pageable bounce copies.
    /// Returns `(read_ms, h2d_ms)` with disk I/O cleanly separated from H2D copy time.
    pub fn load_many_into_vram(
        &self,
        items: &mut [KewVramLoadItem<'_>],
        ctx: &Arc<CudaContext>,
        gpu_numa_node: i32,
    ) -> Result<(u64, u64), MemError> {
        if items.is_empty() {
            return Ok((0, 0));
        }
        let align = self.index.align_bytes;
        let align_usize =
            usize::try_from(align).map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align })?;

        // Validate every item upfront and sort indices by `(shard, offset)` for LBA locality.
        let mut resolved: Vec<(usize, usize, u64, u64, u64)> = Vec::with_capacity(items.len());
        let mut total_disk_bytes = 0u64;
        for (item_idx, item) in items.iter().enumerate() {
            let (entry, _) = self.validated_entry(item.buf_name, item.expected_bytes, item.expected_dtype)?;
            if item.vram_base_offset.checked_add(item.expected_bytes).is_none_or(|end| end > item.vram_buf.bytes()) {
                return Err(MemError::Weights(format!(
                    ".kew buffer `{}` [{}, +{}) exceeds VramBuffer size ({})",
                    item.buf_name,
                    item.vram_base_offset,
                    item.expected_bytes,
                    item.vram_buf.bytes()
                )));
            }
            total_disk_bytes = total_disk_bytes.saturating_add(entry.disk_bytes);
            resolved.push((item_idx, entry.shard, entry.offset, entry.disk_bytes, entry.logical_bytes));
        }
        resolved.sort_by_key(|&(_, shard, offset, _, _)| (shard, offset));

        let half_stage_u64 = align_up(KEW_VRAM_HALF_STAGE_BYTES, align)
            .ok_or_else(|| MemError::Weights("kew VRAM stage alignment overflow".into()))?;
        let slot_u64 = total_disk_bytes.clamp(align, half_stage_u64);
        let slot_u64 =
            align_up(slot_u64, align).ok_or_else(|| MemError::Weights("kew VRAM slot alignment overflow".into()))?;
        let slot_bytes =
            usize::try_from(slot_u64).map_err(|_| MemError::Weights("kew VRAM slot exceeds usize".into()))?;

        let mut pipe = AsyncH2dPipeline::new(Arc::clone(ctx), slot_bytes, align_usize, gpu_numa_node)?;
        let slot_cap = pipe.slot_bytes();

        let mut total_read_ns: u128 = 0;
        let mut total_h2d_ns: u128 = 0;

        // Pending small-buffer batch belonging to a single shard (`batch_shard`).
        let mut batch_shard: Option<usize> = None;
        let mut batch_reads: Vec<(u64, usize, usize)> = Vec::new(); // (file_off, slab_off, disk_bytes)
        let mut batch_transfers: Vec<(usize, u64, usize, usize)> = Vec::new();
        let mut batch_cursor: usize = 0;

        let flush_batch = |items: &mut [KewVramLoadItem<'_>],
                           batch_shard: &mut Option<usize>,
                           batch_reads: &mut Vec<(u64, usize, usize)>,
                           batch_transfers: &mut Vec<(usize, u64, usize, usize)>,
                           batch_cursor: &mut usize,
                           pipe: &mut AsyncH2dPipeline,
                           total_read_ns: &mut u128,
                           total_h2d_ns: &mut u128|
         -> Result<(), MemError> {
            let Some(si) = batch_shard.take() else {
                return Ok(());
            };
            if batch_reads.is_empty() {
                batch_transfers.clear();
                *batch_cursor = 0;
                return Ok(());
            }
            let shard = &self.shards[si];
            let slab_base = pipe.acquire_slot(total_h2d_ns)?.host_ptr();

            // Coalesce adjacent `(file_off, slab_off)` spans into fewer multi-SQE `O_DIRECT` reads.
            let mut reqs: Vec<(u64, *mut u8, usize)> = Vec::with_capacity(batch_reads.len());
            for &(foff, soff, dlen) in batch_reads.iter() {
                if let Some(last) = reqs.last_mut() {
                    let prev_end_file = last.0.saturating_add(last.2 as u64);
                    // SAFETY: `last.1.add(last.2)` stays within `slab`'s allocated extent.
                    let prev_end_ptr = unsafe { last.1.add(last.2) };
                    // SAFETY: `soff <= *batch_cursor <= slot_cap <= slab.mapped_len()`.
                    let cur_ptr = unsafe { slab_base.add(soff) };
                    if prev_end_file == foff && prev_end_ptr == cur_ptr {
                        last.2 += dlen;
                        continue;
                    }
                }
                // SAFETY: `soff + dlen <= *batch_cursor <= slot_cap <= slab.mapped_len()`.
                reqs.push((foff, unsafe { slab_base.add(soff) }, dlen));
            }

            let t_read = Instant::now();
            // SAFETY: Every request points to a disjoint aligned slice inside `slab` with valid shard bounds.
            if let Err(e) = unsafe { shard.read_batch(&self.engine, &reqs) } {
                if self.engine.is_poisoned() {
                    pipe.retain_current_slab_on_poison();
                }
                return Err(e);
            }
            *total_read_ns += t_read.elapsed().as_nanos();

            pipe.submit_slot_with(total_h2d_ns, |slice, stream| {
                for &(item_idx, voff, soff, slen) in batch_transfers.iter() {
                    if slen == 0 {
                        continue;
                    }
                    // SAFETY: `stream` is live and active slab stays pinned until its event completes.
                    unsafe {
                        items[item_idx].vram_buf.copy_from_host_async(voff, &slice[soff..soff + slen], stream)?;
                    }
                }
                Ok(())
            })?;

            batch_reads.clear();
            batch_transfers.clear();
            *batch_cursor = 0;
            Ok(())
        };

        for (item_idx, entry_shard, entry_offset, entry_disk_bytes, entry_logical_bytes) in resolved {
            let disk_usize_opt = usize::try_from(entry_disk_bytes).ok();
            if disk_usize_opt.is_some_and(|d| d <= slot_cap) {
                let dlen = disk_usize_opt.expect("checked");
                let shard_changed = batch_shard.is_some_and(|s| s != entry_shard);
                let overflows_slot = batch_cursor.checked_add(dlen).is_none_or(|n| n > slot_cap);
                if shard_changed || overflows_slot {
                    flush_batch(
                        items,
                        &mut batch_shard,
                        &mut batch_reads,
                        &mut batch_transfers,
                        &mut batch_cursor,
                        &mut pipe,
                        &mut total_read_ns,
                        &mut total_h2d_ns,
                    )?;
                }
                batch_shard = Some(entry_shard);
                let soff = batch_cursor;
                batch_reads.push((entry_offset, soff, dlen));
                let item = &items[item_idx];
                if item.expected_bytes > 0 {
                    batch_transfers.push((item_idx, item.vram_base_offset, soff, item.expected_bytes as usize));
                }
                batch_cursor += dlen;
            } else {
                // Large buffer (> slot_cap): flush pending small batch, then stream double-buffered.
                flush_batch(
                    items,
                    &mut batch_shard,
                    &mut batch_reads,
                    &mut batch_transfers,
                    &mut batch_cursor,
                    &mut pipe,
                    &mut total_read_ns,
                    &mut total_h2d_ns,
                )?;
                let shard = &self.shards[entry_shard];
                let item = &mut items[item_idx];
                let mut done = 0u64;
                while done < entry_disk_bytes {
                    let disk_take = (entry_disk_bytes - done).min(slot_cap as u64) as usize;
                    let file_off = entry_offset.checked_add(done).ok_or_else(|| {
                        MemError::Weights(format!(".kew buffer `{}` read offset overflow", item.buf_name))
                    })?;
                    let slab_ptr = pipe.acquire_slot(&mut total_h2d_ns)?.host_ptr();
                    let t_read = Instant::now();
                    // SAFETY: `slab_ptr` is aligned to `align` with length `>= disk_take`.
                    if let Err(e) = unsafe { shard.read_aligned(&self.engine, file_off, slab_ptr, disk_take) } {
                        if self.engine.is_poisoned() {
                            pipe.retain_current_slab_on_poison();
                        }
                        return Err(e);
                    }
                    total_read_ns += t_read.elapsed().as_nanos();

                    let logical_rem = entry_logical_bytes.saturating_sub(done).min(disk_take as u64) as usize;
                    if logical_rem > 0 {
                        let dst_vram = item.vram_base_offset.checked_add(done).ok_or_else(|| {
                            MemError::Weights(format!(".kew buffer `{}` VRAM offset overflow", item.buf_name))
                        })?;
                        pipe.submit_slot_transfers(
                            &mut [(item.vram_buf, dst_vram, 0, logical_rem)],
                            &mut total_h2d_ns,
                        )?;
                    }
                    done += disk_take as u64;
                }
            }
        }

        flush_batch(
            items,
            &mut batch_shard,
            &mut batch_reads,
            &mut batch_transfers,
            &mut batch_cursor,
            &mut pipe,
            &mut total_read_ns,
            &mut total_h2d_ns,
        )?;
        pipe.finish(&mut total_h2d_ns)?;

        Ok(((total_read_ns / 1_000_000) as u64, (total_h2d_ns / 1_000_000) as u64))
    }

    /// Loads a single `.kew` buffer into GPU [`VramBuffer`] using a bounded aligned staging buffer
    /// (sized to `min(entry.disk_bytes, 16 MiB)` instead of unconditionally 16 MiB), verifying
    /// `entry.logical_bytes == expected_bytes`.
    ///
    /// Prefer [`Self::load_many_into_vram`] when loading multiple buffers to eliminate per-buffer
    /// staging allocations and overlap disk reads with pinned async H2D.
    pub fn load_buffer_into_vram(
        &self,
        buf_name: &str,
        vram_buf: &mut VramBuffer,
        vram_base_offset: u64,
        expected_bytes: u64,
    ) -> Result<(), MemError> {
        let (entry, shard) = self.validated_entry(buf_name, expected_bytes, None)?;
        if vram_base_offset.checked_add(expected_bytes).is_none_or(|end| end > vram_buf.bytes()) {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` [{vram_base_offset}, +{expected_bytes}) exceeds VramBuffer size ({})",
                vram_buf.bytes()
            )));
        }
        if entry.disk_bytes == 0 {
            return Ok(());
        }

        let stage_cap_u64 = align_up(KEW_VRAM_HALF_STAGE_BYTES, self.index.align_bytes)
            .ok_or_else(|| MemError::Weights("kew VRAM stage alignment overflow".into()))?;
        let stage_u64 = entry.disk_bytes.min(stage_cap_u64).max(self.index.align_bytes);
        let stage_bytes =
            usize::try_from(stage_u64).map_err(|_| MemError::Weights("kew VRAM stage exceeds usize".into()))?;
        let align_usize = usize::try_from(self.index.align_bytes)
            .map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: self.index.align_bytes })?;
        let mut stage = AlignedBuf::new(stage_bytes, align_usize)?;
        let mut done = 0u64;
        while done < entry.disk_bytes {
            let disk_take = (entry.disk_bytes - done).min(stage_u64) as usize;
            let file_off = entry
                .offset
                .checked_add(done)
                .ok_or_else(|| MemError::Weights(format!(".kew buffer `{buf_name}` read offset overflow")))?;
            // SAFETY: `stage` is aligned to `self.index.align_bytes` with `stage.len() >= disk_take`.
            if let Err(e) = unsafe { shard.read_aligned(&self.engine, file_off, stage.as_mut_ptr(), disk_take) } {
                if self.engine.is_poisoned() {
                    retain_in_flight_dma_buf(stage);
                }
                return Err(e);
            }
            let logical_rem = entry.logical_bytes.saturating_sub(done).min(disk_take as u64) as usize;
            if logical_rem > 0 {
                let dst_vram = vram_base_offset
                    .checked_add(done)
                    .ok_or_else(|| MemError::Weights(format!(".kew buffer `{buf_name}` VRAM offset overflow")))?;
                vram_buf.copy_from_host(dst_vram, &stage.as_slice()[..logical_rem])?;
            }
            done += disk_take as u64;
        }
        Ok(())
    }

    /// Direct 4096B-aligned random range read for `nvme_direct` buffers (e.g. N-gram / spill).
    pub fn read_nvme_range(&self, buf_name: &str, rel_offset: u64, dst: &mut AlignedBuf) -> Result<(), MemError> {
        let entry = self
            .index
            .buffers
            .get(buf_name)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` missing from .kew index")))?;
        let (entry, shard) = self.validate_entry_struct(buf_name, entry, None, None)?;
        if rel_offset % self.index.align_bytes != 0 || (dst.len() as u64) % self.index.align_bytes != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: self.index.align_bytes });
        }
        if rel_offset.checked_add(dst.len() as u64).is_none_or(|end| end > entry.disk_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "nvme read [{rel_offset}, +{}) exceeds `{buf_name}` disk_bytes ({})",
                dst.len(),
                entry.disk_bytes
            )));
        }
        let file_off = entry
            .offset
            .checked_add(rel_offset)
            .ok_or_else(|| MemError::InvalidArgument("nvme read file offset overflow".into()))?;
        // SAFETY: `dst` is an owned `AlignedBuf` aligned to >= `align_bytes` with length `dst.len()`.
        let res = unsafe { shard.read_aligned(&self.engine, file_off, dst.as_mut_ptr(), dst.len()) };
        if res.is_err() && self.engine.is_poisoned() {
            dst.mark_dma_poisoned();
        }
        res
    }
}
