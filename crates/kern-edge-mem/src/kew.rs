//! `.kew` (Kern-Edge Weights) 4096B-aligned local cache packer and zero-copy `O_DIRECT` reader.
//!
//! `.kew` is an optional machine-local 4096B-aligned cache (NEVER a model distribution format).
//! It supports:
//! - Full packing (`PackMode::All`),
//! - Selective tier packing (`PackMode::OnlyTier(ArenaTier::NvmeDirect)`) — materializing only
//!   buffers placed in or overflowing into `nvme_direct` (`partial: true`) so laptops do not
//!   duplicate an entire safetensors checkpoint on SSD, and
//! - Post-`derive` packing ([`pack_kew_from_memory`], `derive_completed: true`) — persisting
//!   finalized post-`derive` weight layouts while omitting transient `source` buffers.

use crate::arena::{HostPinnedRegion, VramBuffer};
use crate::manager::MemoryManager;
use crate::nvme::{AlignedBuf, DirectFile, NvmeBacking, NvmeDirectEngine};
use crate::os::fadvise_dontneed;
use crate::safetensors::{clip_copies_to_window, SafetensorsIndex};
use crate::MemError;
pub use kern_edge_manifest::canonical_manifest_sha256;
use kern_edge_manifest::{
    align_up, compute_layout, kew_fingerprint_matches, kew_weights_fingerprint, ArenaTier, BufferKind, BufferSpec,
    DType, IoEngine, KewBufferEntry, KewIndex, KewShardMeta, MachineConfig, Manifest, Verified, KEW_ALIGN_BYTES,
    KEW_FORMAT_VERSION, KEW_INDEX_FILENAME,
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Default maximum shard size (`8 GiB`).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const KEW_PACK_STREAM_WINDOW_BYTES: usize = 64 * 1024 * 1024; // 64 MiB bounded RAM for large packs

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
        if let Ok(file) = DirectFile::create_readwrite(path) {
            return Ok(Self::Direct { file });
        }
        let file = File::create(path).map_err(|e| MemError::Os { op: "create(kew_shard)", source: e })?;
        Ok(Self::Buffered { file })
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
                unsafe { engine.write_raw_aligned(file, file_offset, buf.as_ptr(), len) }
            }
            Self::Buffered { file } => {
                file.write_all(&buf.as_slice()[..len])
                    .map_err(|e| MemError::Os { op: "write_all(kew_shard)", source: e })?;
                let _ = file.sync_data();
                fadvise_dontneed(file, file_offset, len as u64);
                Ok(())
            }
        }
    }

    fn finish(self) -> Result<(), MemError> {
        match self {
            Self::Direct { .. } => Ok(()),
            Self::Buffered { mut file } => file.flush().map_err(|e| MemError::Os { op: "flush(kew_shard)", source: e }),
        }
    }
}

/// Shared multi-shard 4096B-aligned `.kew` writer and `index.json` emitter used by both
/// [`pack_kew_selective`] and [`pack_kew_from_memory`].
struct KewShardWriter {
    out_dir: PathBuf,
    max_shard_bytes: u64,
    engine: NvmeDirectEngine,
    shards: Vec<KewShardMeta>,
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
            buffers: BTreeMap::new(),
            cur_shard_idx: None,
            cur_writer: None,
            cur_offset: 0,
        })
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
        let writer = ShardWriter::create(&self.out_dir.join(&fname))?;
        self.shards.push(KewShardMeta { file: fname, total_bytes: 0 });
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
        mut fill_window: impl FnMut(u64, &mut [u8], bool) -> Result<(), MemError>,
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
            stage.as_mut_slice()[..win_len].fill(0);
            fill_window(win_start, &mut stage.as_mut_slice()[..win_len], single_window)?;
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
        manifest_sha256: Option<String>,
    ) -> Result<KewIndex, MemError> {
        if let (Some(idx), Some(w)) = (self.cur_shard_idx.take(), self.cur_writer.take()) {
            w.finish()?;
            self.shards[idx].total_bytes = self.cur_offset;
        }

        let resolved_sha256 = Some(manifest_sha256.unwrap_or_else(|| {
            kew_weights_fingerprint(manifest, self.buffers.keys().map(String::as_str), derive_completed)
        }));
        let index = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: manifest.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial,
            derive_completed,
            manifest_sha256: resolved_sha256,
            shards: self.shards,
            buffers: self.buffers,
        };
        let index_json =
            index.to_json_pretty().map_err(|e| MemError::Weights(format!("failed to serialize .kew index: {e}")))?;
        fs::write(self.out_dir.join(KEW_INDEX_FILENAME), index_json)
            .map_err(|e| MemError::Os { op: "write(kew_index)", source: e })?;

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
    pack_kew_selective(verified, machine, weights_dir, &[], out_dir, max_shard_bytes, PackMode::All, None)
}

/// Offline-packs selected bound weight/source buffers from `.safetensors` (+ optional overlays)
/// into 4096B-aligned `.kew` shards + `index.json` using bounded <= 64 MiB staging RAM.
///
/// When `manifest_sha256` is `None`, automatically records [`kew_weights_fingerprint`].
#[allow(clippy::too_many_arguments)]
pub fn pack_kew_selective(
    verified: &Verified,
    machine: Option<&MachineConfig>,
    weights_dir: &Path,
    overlays: &[(&str, &Path)],
    out_dir: &Path,
    max_shard_bytes: u64,
    mode: PackMode,
    manifest_sha256: Option<String>,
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
        writer.write_buffer(bname, bspec.dtype, logical_bytes, &mut stage, |win_start, win, single_window| {
            if single_window {
                st.load_into_slice(&copies, &mut win[..logical_bytes as usize], threads)
            } else {
                let win_end = win_start + win.len() as u64;
                let clipped = clip_copies_to_window(&copies, win_start, win_end);
                if !clipped.is_empty() {
                    st.load_into_slice(&clipped, win, threads)?;
                }
                Ok(())
            }
        })?;
    }

    writer.finish(manifest, mode.is_partial(), false, manifest_sha256)
}

/// Persists finalized weight buffers from a live [`MemoryManager`] (typically immediately after
/// running all `derive: true` programs) into 4096B-aligned `.kew` shards + `index.json`.
///
/// When `derive_completed == true`, all `BufferKind::Weight` buffers matching `mode` are written
/// (including derived weights whose `bind` is empty) while transient `BufferKind::Source` buffers
/// are intentionally omitted so future cold starts can skip `derive` completely.
///
/// When `manifest_sha256` is `None`, automatically records [`kew_weights_fingerprint`].
#[allow(clippy::too_many_arguments)]
pub fn pack_kew_from_memory(
    verified: &Verified,
    mem: &MemoryManager,
    out_dir: &Path,
    max_shard_bytes: u64,
    mode: PackMode,
    derive_completed: bool,
    manifest_sha256: Option<String>,
) -> Result<KewIndex, MemError> {
    let manifest = verified.manifest();
    let mut writer = KewShardWriter::new(out_dir, max_shard_bytes)?;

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

    let mut stage =
        KewShardWriter::alloc_stage(selected.iter().filter_map(|(bname, _)| mem.buffer(bname)).map(|addr| addr.bytes))?;

    for (bname, bspec) in selected {
        let addr = mem
            .buffer(bname)
            .ok_or_else(|| MemError::Weights(format!("buffer `{bname}` not allocated in MemoryManager")))?;
        let logical_bytes = addr.bytes;
        writer.write_buffer(bname, bspec.dtype, logical_bytes, &mut stage, |win_start, win, _| {
            let logical_rem = logical_bytes.saturating_sub(win_start).min(win.len() as u64) as usize;
            if logical_rem > 0 {
                mem.copy_range_from_buffer(bname, win_start, &mut win[..logical_rem])?;
            }
            Ok(())
        })?;
    }

    writer.finish(manifest, mode.is_partial(), derive_completed, manifest_sha256)
}

/// Zero-copy `O_DIRECT` reader over a packed `.kew` directory.
pub struct KewReader {
    kew_dir: PathBuf,
    index: KewIndex,
    shards: Vec<DirectFile>,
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
        for s in &index.shards {
            shards.push(DirectFile::open_readonly(&kew_dir.join(&s.file))?);
        }
        Ok(Self { kew_dir: kew_dir.to_path_buf(), index, shards, engine })
    }

    /// Validates that this `.kew` cache belongs to `manifest`:
    /// - `index.model == manifest.model`, and
    /// - `index.manifest_sha256` is present and matches `manifest`'s weight/derive fingerprint
    ///   ([`kew_weights_fingerprint`]), [`canonical_manifest_sha256`], or `expected_manifest_sha256`.
    ///
    /// Must be called before honoring `index.derive_completed` or loading any shard data.
    pub fn validate_against_manifest(
        &self,
        manifest: &Manifest,
        expected_manifest_sha256: Option<&str>,
    ) -> Result<(), MemError> {
        if self.index.model != manifest.model {
            return Err(MemError::Weights(format!(
                ".kew model `{}` does not match manifest model `{}`",
                self.index.model, manifest.model
            )));
        }
        kew_fingerprint_matches(&self.index, manifest, expected_manifest_sha256)
            .map_err(|msg| MemError::Weights(format!("{} (kew dir `{}`)", msg, self.kew_dir.display())))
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

    fn validated_entry(&self, buf_name: &str, expected_bytes: u64) -> Result<&KewBufferEntry, MemError> {
        let entry = self
            .index
            .buffers
            .get(buf_name)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` missing from .kew index")))?;
        if entry.logical_bytes != expected_bytes {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` logical_bytes ({}) != expected buffer size ({expected_bytes})",
                entry.logical_bytes
            )));
        }
        if entry.disk_bytes < entry.logical_bytes {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` disk_bytes ({}) < logical_bytes ({})",
                entry.disk_bytes, entry.logical_bytes
            )));
        }
        entry
            .offset
            .checked_add(entry.disk_bytes)
            .ok_or_else(|| MemError::Weights(format!(".kew buffer `{buf_name}` offset + disk_bytes overflow")))?;
        Ok(entry)
    }

    /// Opens a zero-copy `O_DIRECT` [`NvmeBacking`] pointing directly at the packed `.kew`
    /// shard span for `buf_name` (0 B disk copy, 0 B host RAM), verifying `logical_bytes == expected_bytes`.
    pub fn open_buffer_nvme_backing(&self, buf_name: &str, expected_bytes: u64) -> Result<NvmeBacking, MemError> {
        let entry = self.validated_entry(buf_name, expected_bytes)?;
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
        let entry = self.validated_entry(buf_name, region.logical_bytes() as u64)?;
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
        let file = std::fs::File::open(self.kew_dir.join(&shard_meta.file))
            .map_err(|e| MemError::Weights(format!("open .kew shard `{}`: {e}", shard_meta.file)))?;
        region.replace_with_file_mmap_readonly(&file, entry.offset)?;
        let actual_align = if entry.offset == 0 { ps } else { (entry.offset & entry.offset.wrapping_neg()).min(ps) };
        Ok(actual_align)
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
        if region.is_readonly() {
            return Err(MemError::InvalidArgument(format!(
                "cannot O_DIRECT-load .kew buffer `{buf_name}` into a read-only file-mmapped region"
            )));
        }
        let entry = self.validated_entry(buf_name, region.logical_bytes() as u64)?;
        if entry.disk_bytes > region.mapped_len() as u64 {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` disk_bytes ({}) exceeds HostPinnedRegion mapped_len ({})",
                entry.disk_bytes,
                region.mapped_len()
            )));
        }
        let shard = self
            .shards
            .get(entry.shard)
            .ok_or_else(|| MemError::Weights(format!(".kew shard {} out of bounds", entry.shard)))?;
        let tr = Instant::now();
        // SAFETY: `region.host_ptr()` is page-aligned (`>= 4096B`) and we verified
        // `entry.disk_bytes <= region.mapped_len()`, while `entry.offset` and
        // `entry.disk_bytes` are aligned to `self.index.align_bytes`.
        unsafe {
            self.engine.read_raw_aligned(shard, entry.offset, region.host_ptr(), entry.disk_bytes as usize)?;
        }
        let read_ms = tr.elapsed().as_millis() as u64;
        if let Some(dp) = region.dev_ptr() {
            Ok((dp, read_ms, 0))
        } else if !region.allows_pin() {
            Ok((0, read_ms, 0))
        } else {
            let (dev_ptr, pin_ms) = region.pin_timed()?;
            Ok((dev_ptr, read_ms, pin_ms))
        }
    }

    /// Loads a `.kew` buffer into GPU [`VramBuffer`] using a 16 MiB aligned `O_DIRECT` buffer,
    /// verifying `entry.logical_bytes == expected_bytes`.
    pub fn load_buffer_into_vram(
        &self,
        buf_name: &str,
        vram_buf: &VramBuffer,
        vram_base_offset: u64,
        expected_bytes: u64,
    ) -> Result<(), MemError> {
        let entry = self.validated_entry(buf_name, expected_bytes)?;
        if vram_base_offset.checked_add(expected_bytes).is_none_or(|end| end > vram_buf.bytes()) {
            return Err(MemError::Weights(format!(
                ".kew buffer `{buf_name}` [{vram_base_offset}, +{expected_bytes}) exceeds VramBuffer size ({})",
                vram_buf.bytes()
            )));
        }
        let shard = self
            .shards
            .get(entry.shard)
            .ok_or_else(|| MemError::Weights(format!(".kew shard {} out of bounds", entry.shard)))?;

        const BASE_STAGE_BYTES: u64 = 16 * 1024 * 1024;
        let stage_u64 = align_up(BASE_STAGE_BYTES, self.index.align_bytes)
            .ok_or_else(|| MemError::Weights("kew VRAM stage alignment overflow".into()))?;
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
            unsafe {
                self.engine.read_raw_aligned(shard, file_off, stage.as_mut_ptr(), disk_take)?;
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
        if rel_offset.checked_add(dst.len() as u64).is_none_or(|end| end > entry.disk_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "nvme read [{rel_offset}, +{}) exceeds `{buf_name}` disk_bytes ({})",
                dst.len(),
                entry.disk_bytes
            )));
        }
        let shard = self
            .shards
            .get(entry.shard)
            .ok_or_else(|| MemError::Weights(format!(".kew shard {} out of bounds", entry.shard)))?;
        let file_off = entry
            .offset
            .checked_add(rel_offset)
            .ok_or_else(|| MemError::InvalidArgument("nvme read file offset overflow".into()))?;
        self.engine.read_at(shard, file_off, dst)
    }
}
