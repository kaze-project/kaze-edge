//! Fast multi-threaded HuggingFace `.safetensors` loader with `POSIX_FADV_DONTNEED`,
//! flexible `bind` assembly (single tensor, multi-tensor/multi-shard concatenation,
//! 2D row/col slices, and block-row interleaving), Pin-After-Fill `host_pinned` loading,
//! and direct chunked H2D loading into `vram_static`.

use crate::arena::{HostPinnedRegion, VramBuffer};
use crate::cuda_driver::{CUevent, CUstream, CudaContext, CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING};
use crate::nvme::{AlignedBuf, DirectFile, NvmeBacking, NvmeDirectEngine, TempFileGuard};
use crate::os::{fadvise_dontneed, read_exact_at};
use crate::MemError;
use kaze_edge_manifest::{
    align_up, BindEntry, BindSegment, BufferSpec, DType, NumaPolicy, KEW_ALIGN_BYTES, MAX_SAFETENSORS_HEADER_BYTES,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const PREAD_CHUNK_BYTES: usize = 8 * 1024 * 1024; // 8 MiB per work unit + fadvise
const H2D_STAGE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB total double-buffered pinned H2D staging (2 x 16 MiB)
const MAX_OVERLAP_CLUSTER_ROWS: usize = 1_048_576;

/// Retains pinned staging slabs that still had unconfirmed in-flight `io_uring` DMA after a
/// catastrophic ring error so `cuMemHostUnregister` / `munmap` is never called while kernel NVMe
/// DMA may still target them (matching `nvme::retain_in_flight_dma_buf`, zero `mem::forget`).
static LEAKED_IN_FLIGHT_PINNED_SLABS: Mutex<Vec<HostPinnedRegion>> = Mutex::new(Vec::new());

/// Reusable double-buffered pinned host staging pipeline (`2 x slot_bytes`) driving asynchronous
/// `cuMemcpyHtoDAsync_v2` transfers on a dedicated `CU_STREAM_NON_BLOCKING` copy stream.
///
/// Synchronizes the copy stream in [`Drop`] before unmapping/unregistering pinned slabs so early
/// errors or unwinds never cause GPU DMA use-after-free.
pub(crate) struct AsyncH2dPipeline {
    ctx: Arc<CudaContext>,
    stream: CUstream,
    events: [CUevent; 2],
    slabs: [Option<HostPinnedRegion>; 2],
    in_flight: [bool; 2],
    cur_slot: usize,
    slot_bytes: usize,
}

impl AsyncH2dPipeline {
    pub(crate) fn new(
        ctx: Arc<CudaContext>,
        slot_bytes: usize,
        align: usize,
        gpu_numa_node: i32,
    ) -> Result<Self, MemError> {
        let slot_bytes = slot_bytes.max(align.max(4096));
        let _guard = ctx.make_current_guard()?;
        let drv = ctx.driver();

        let mut stream: CUstream = std::ptr::null_mut();
        drv.check(
            // SAFETY: Context is bound above and `&mut stream` is valid writable storage.
            unsafe { (drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(h2d_pipeline)",
        )?;

        let mut events: [CUevent; 2] = [std::ptr::null_mut(); 2];
        for (idx, ev) in events.iter_mut().enumerate() {
            if let Err(e) = drv.check(
                // SAFETY: Context is bound above and `ev` is valid writable storage.
                unsafe { (drv.cuEventCreate)(ev, CU_EVENT_DISABLE_TIMING) },
                "cuEventCreate(h2d_pipeline)",
            ) {
                for prev in &events[..idx] {
                    if !prev.is_null() {
                        // SAFETY: Destroys previously created event on partial init error.
                        unsafe {
                            let _ = (drv.cuEventDestroy_v2)(*prev);
                        }
                    }
                }
                // SAFETY: Destroys stream on partial init error.
                unsafe {
                    let _ = (drv.cuStreamDestroy_v2)(stream);
                }
                return Err(e);
            }
        }

        let slab0 = match HostPinnedRegion::alloc_pinned_zeroed_aligned(
            Arc::clone(&ctx),
            slot_bytes,
            align,
            NumaPolicy::GpuLocal,
            gpu_numa_node,
            None,
        ) {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Cleans up CUDA stream and events on slab allocation error.
                unsafe {
                    for ev in events {
                        let _ = (drv.cuEventDestroy_v2)(ev);
                    }
                    let _ = (drv.cuStreamDestroy_v2)(stream);
                }
                return Err(e);
            }
        };
        let slab1 = match HostPinnedRegion::alloc_pinned_zeroed_aligned(
            Arc::clone(&ctx),
            slot_bytes,
            align,
            NumaPolicy::GpuLocal,
            gpu_numa_node,
            None,
        ) {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Cleans up CUDA stream and events on slab allocation error.
                unsafe {
                    for ev in events {
                        let _ = (drv.cuEventDestroy_v2)(ev);
                    }
                    let _ = (drv.cuStreamDestroy_v2)(stream);
                }
                return Err(e);
            }
        };

        Ok(Self {
            ctx,
            stream,
            events,
            slabs: [Some(slab0), Some(slab1)],
            in_flight: [false, false],
            cur_slot: 0,
            slot_bytes,
        })
    }

    pub(crate) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Retains the current staging slab safely in process-global storage after a catastrophic
    /// `io_uring` error so host DMA cannot write into freed pinned memory if the caller keeps
    /// the reader alive.
    pub(crate) fn retain_current_slab_on_poison(&mut self) {
        if let Some(slab) = self.slabs[self.cur_slot].take() {
            let mut guard = LEAKED_IN_FLIGHT_PINNED_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(slab);
        }
    }

    /// Waits for any prior async H2D using the current slab slot to finish, returning mutable
    /// access to that slab for the next disk read.
    pub(crate) fn acquire_slot(&mut self, h2d_ns: &mut u128) -> Result<&mut HostPinnedRegion, MemError> {
        let slot = self.cur_slot;
        if self.in_flight[slot] {
            let _guard = self.ctx.make_current_guard()?;
            let drv = self.ctx.driver();
            let t0 = Instant::now();
            drv.check(
                // SAFETY: `self.events[slot]` was recorded on `self.stream` and remains live.
                unsafe { (drv.cuEventSynchronize)(self.events[slot]) },
                "cuEventSynchronize(h2d_pipeline)",
            )?;
            *h2d_ns += t0.elapsed().as_nanos();
            self.in_flight[slot] = false;
        }
        self.slabs[slot]
            .as_mut()
            .ok_or_else(|| MemError::InvalidArgument("h2d pipeline slab was retained after fatal I/O error".into()))
    }

    /// Runs `enqueue(slab_slice, copy_stream)` on the current pinned staging slot, records the
    /// slot completion event, and flips to the opposite slab slot.
    pub(crate) fn submit_slot_with<F>(&mut self, h2d_ns: &mut u128, enqueue: F) -> Result<(), MemError>
    where
        F: FnOnce(&[u8], CUstream) -> Result<(), MemError>,
    {
        let slot = self.cur_slot;
        let t0 = Instant::now();
        {
            let slab = self.slabs[slot].as_ref().ok_or_else(|| {
                MemError::InvalidArgument("h2d pipeline slab was retained after fatal I/O error".into())
            })?;
            enqueue(slab.as_slice(), self.stream)?;
        }
        let _guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        drv.check(
            // SAFETY: `self.events[slot]` and `self.stream` are live CUDA handles on this context.
            unsafe { (drv.cuEventRecord)(self.events[slot], self.stream) },
            "cuEventRecord(h2d_pipeline)",
        )?;
        *h2d_ns += t0.elapsed().as_nanos();
        self.in_flight[slot] = true;
        self.cur_slot ^= 1;
        Ok(())
    }

    /// Enqueues one or more asynchronous H2D copies from the current slab slot onto the copy
    /// stream, records the slot's completion event, and flips to the opposite slab slot.
    pub(crate) fn submit_slot_transfers(
        &mut self,
        transfers: &mut [(&mut VramBuffer, u64, usize, usize)],
        h2d_ns: &mut u128,
    ) -> Result<(), MemError> {
        if transfers.is_empty() {
            return Ok(());
        }
        self.submit_slot_with(h2d_ns, |slice, stream| {
            for (vbuf, voff, soff, slen) in transfers.iter_mut() {
                if *slen == 0 {
                    continue;
                }
                // SAFETY: `stream` is a live `CUstream` and the active slab stays pinned
                // and untouched until its completion event finishes (also synchronized in `Drop`).
                unsafe {
                    vbuf.copy_from_host_async(*voff, &slice[*soff..*soff + *slen], stream)?;
                }
            }
            Ok(())
        })
    }

    /// Synchronizes all outstanding async H2D copies before returning to callers.
    pub(crate) fn finish(&mut self, h2d_ns: &mut u128) -> Result<(), MemError> {
        if self.in_flight[0] || self.in_flight[1] {
            let _guard = self.ctx.make_current_guard()?;
            let drv = self.ctx.driver();
            let t0 = Instant::now();
            drv.check(
                // SAFETY: `self.stream` is a live `CUstream` owned by `self`.
                unsafe { (drv.cuStreamSynchronize)(self.stream) },
                "cuStreamSynchronize(h2d_pipeline)",
            )?;
            *h2d_ns += t0.elapsed().as_nanos();
            self.in_flight = [false, false];
        }
        Ok(())
    }
}

impl Drop for AsyncH2dPipeline {
    fn drop(&mut self) {
        let _guard = self.ctx.make_current_guard().ok();
        let drv = self.ctx.driver();
        // Always drain `self.stream` BEFORE `self.slabs` drop and unregister/unmap host memory.
        if !self.stream.is_null() {
            // SAFETY: `self.stream` is owned by `self`; synchronizing drains in-flight H2D reads.
            unsafe {
                let _ = (drv.cuStreamSynchronize)(self.stream);
            }
        }
        for ev in self.events {
            if !ev.is_null() {
                // SAFETY: Destroys each owned `CUevent` once on drop.
                unsafe {
                    let _ = (drv.cuEventDestroy_v2)(ev);
                }
            }
        }
        if !self.stream.is_null() {
            // SAFETY: Stream was synchronized above and is destroyed once on drop.
            unsafe {
                let _ = (drv.cuStreamDestroy_v2)(self.stream);
            }
        }
    }
}

/// Metadata for a single tensor discovered in a `.safetensors` shard header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Absolute byte offset inside the shard file (`8 + header_len + data_offsets[0]`).
    pub file_offset: u64,
    /// Exact byte length of the tensor data (`data_offsets[1] - data_offsets[0]`).
    pub byte_len: u64,
}

/// One 1D or strided 2D copy operation assembling part of a manifest buffer from a shard file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyOp {
    pub shard_idx: usize,
    pub src_file_offset: u64,
    pub dst_offset: u64,
    pub row_bytes: u64,
    pub rows: u64,
    pub src_pitch: u64,
    pub dst_pitch: u64,
}

impl CopyOp {
    pub fn total_bytes(&self) -> u64 {
        self.row_bytes.saturating_mul(self.rows)
    }

    pub fn checked_total_bytes(&self) -> Option<u64> {
        self.row_bytes.checked_mul(self.rows)
    }

    pub fn is_contiguous(&self) -> bool {
        self.rows == 1 || (self.src_pitch == self.row_bytes && self.dst_pitch == self.row_bytes)
    }
}

/// Header-only index over a single `.safetensors` file or a sharded HF checkpoint directory.
/// Zero tensor payloads are read into RAM on [`SafetensorsIndex::open`].
pub struct SafetensorsIndex {
    shard_paths: Vec<PathBuf>,
    shard_files: Vec<File>,
    tensors: BTreeMap<String, TensorMeta>,
}

impl SafetensorsIndex {
    /// Opens a single `.safetensors` file or a checkpoint directory (using
    /// `model.safetensors.index.json` if present, otherwise all `*.safetensors` sorted).
    pub fn open(path: &Path) -> Result<Self, MemError> {
        Self::open_with_overlays(path, &[])
    }

    /// Opens a primary checkpoint alongside zero or more prefixed overlay checkpoints
    /// (e.g. `overlays = &[("draft::", draft_dir)]`), indexing overlay tensors under
    /// `format!("{prefix}{tensor_name}")` with zero name collisions and zero file copies.
    pub fn open_with_overlays(primary_path: &Path, overlays: &[(&str, &Path)]) -> Result<Self, MemError> {
        let mut idx = Self { shard_paths: Vec::new(), shard_files: Vec::new(), tensors: BTreeMap::new() };
        idx.append_checkpoint("", primary_path)?;
        for &(prefix, opath) in overlays {
            idx.append_checkpoint(prefix, opath)?;
        }
        Ok(idx)
    }

    /// Opens ONLY prefixed overlay checkpoints (used when the primary checkpoint is a
    /// pre-packed `.kew` directory and `draft::*` weights are overlaid from raw `.safetensors`).
    pub fn open_overlays_only(overlays: &[(&str, &Path)]) -> Result<Self, MemError> {
        let mut idx = Self { shard_paths: Vec::new(), shard_files: Vec::new(), tensors: BTreeMap::new() };
        for &(prefix, opath) in overlays {
            idx.append_checkpoint(prefix, opath)?;
        }
        Ok(idx)
    }

    /// Returns the open file handle for shard `shard_idx` (used for zero-copy read-only `mmap`).
    pub fn shard_file(&self, shard_idx: usize) -> Option<&File> {
        self.shard_files.get(shard_idx)
    }

    fn append_checkpoint(&mut self, prefix: &str, path: &Path) -> Result<(), MemError> {
        let discovered = discover_shards(path)?;
        for spath in discovered {
            let shard_idx = self.shard_paths.len();
            let file = File::open(&spath)
                .map_err(|e| MemError::Weights(format!("failed to open `{}`: {e}", spath.display())))?;
            let file_len = file
                .metadata()
                .map_err(|e| MemError::Weights(format!("failed to stat `{}`: {e}", spath.display())))?
                .len();

            let mut hdr_len_buf = [0u8; 8];
            read_exact_at(&file, &mut hdr_len_buf, 0).map_err(|e| {
                MemError::Weights(format!("failed to read header length of `{}`: {e}", spath.display()))
            })?;
            let hdr_len = u64::from_le_bytes(hdr_len_buf);
            if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES || hdr_len > file_len.saturating_sub(8) {
                return Err(MemError::Weights(format!(
                    "`{}` header length {hdr_len} invalid (file_len={file_len}, cap={MAX_SAFETENSORS_HEADER_BYTES})",
                    spath.display()
                )));
            }
            let hdr_len_usize = usize::try_from(hdr_len).map_err(|_| {
                MemError::Weights(format!("`{}` header length {hdr_len} exceeds usize", spath.display()))
            })?;
            let mut hdr_bytes = vec![0u8; hdr_len_usize];
            read_exact_at(&file, &mut hdr_bytes, 8)
                .map_err(|e| MemError::Weights(format!("failed to read header of `{}`: {e}", spath.display())))?;
            let data_start = 8u64
                .checked_add(hdr_len)
                .ok_or_else(|| MemError::Weights(format!("`{}` header data_start overflow", spath.display())))?;

            let entries: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)
                .map_err(|e| MemError::Weights(format!("invalid JSON header in `{}`: {e}", spath.display())))?;

            for (raw_name, val) in entries {
                if raw_name == "__metadata__" {
                    continue;
                }
                let dt_str = val
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| MemError::Weights(format!("tensor `{raw_name}` missing `dtype`")))?;
                let Some(dtype) = DType::from_safetensors_str(dt_str) else {
                    // Skip tensors with unsupported exotic dtypes unless actually bound.
                    continue;
                };
                let shape: Vec<u64> = val
                    .get("shape")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .ok_or_else(|| MemError::Weights(format!("tensor `{raw_name}` missing/invalid `shape`")))?;
                let offsets: [u64; 2] = val
                    .get("data_offsets")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .ok_or_else(|| MemError::Weights(format!("tensor `{raw_name}` missing/invalid `data_offsets`")))?;
                if offsets[0] > offsets[1] || data_start.checked_add(offsets[1]).is_none_or(|end| end > file_len) {
                    return Err(MemError::Weights(format!(
                        "tensor `{raw_name}` data_offsets {:?} out of bounds for `{}`",
                        offsets,
                        spath.display()
                    )));
                }
                let file_offset = data_start.checked_add(offsets[0]).ok_or_else(|| {
                    MemError::Weights(format!("tensor `{raw_name}` file offset overflow in `{}`", spath.display()))
                })?;
                let full_name = if prefix.is_empty() { raw_name } else { format!("{prefix}{raw_name}") };
                let meta = TensorMeta { shard_idx, dtype, shape, file_offset, byte_len: offsets[1] - offsets[0] };
                if self.tensors.insert(full_name.clone(), meta).is_some() {
                    return Err(MemError::Weights(format!("duplicate tensor `{full_name}` across shards/overlays")));
                }
            }
            self.shard_paths.push(spath);
            self.shard_files.push(file);
        }
        Ok(())
    }

    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn shard_path(&self, idx: usize) -> Option<&Path> {
        self.shard_paths.get(idx).map(PathBuf::as_path)
    }

    /// Evicts all opened `.safetensors` shards from the OS page cache via
    /// `posix_fadvise(POSIX_FADV_DONTNEED)` for reproducible cold-start benchmarks.
    pub fn evict_all_from_page_cache(&self) {
        for file in &self.shard_files {
            if let Ok(meta) = file.metadata() {
                fadvise_dontneed(file, 0, meta.len());
            }
        }
    }

    /// Plans exact byte copy operations assembling `buf_spec` (`buf_bytes` total) from its
    /// `bind` entries.
    ///
    /// Every bound tensor (including `u8` and packed sub-byte `fp4e2m1`/`i4`/`u4` dtypes) must
    /// strictly match `buf_spec.dtype`, satisfy packed shape/column alignment invariants, and match
    /// its exact packed byte length.
    pub fn plan_buffer_copies(
        &self,
        buf_name: &str,
        buf_spec: &BufferSpec,
        buf_bytes: u64,
    ) -> Result<Vec<CopyOp>, MemError> {
        let mut copies = Vec::with_capacity(buf_spec.bind.len());
        let mut dst_cursor = 0u64;

        for (bi, entry) in buf_spec.bind.iter().enumerate() {
            match entry {
                BindEntry::Tensor(tname) => {
                    let meta = self.lookup_checked(buf_name, bi, tname, buf_spec.dtype)?;
                    copies.push(CopyOp {
                        shard_idx: meta.shard_idx,
                        src_file_offset: meta.file_offset,
                        dst_offset: dst_cursor,
                        row_bytes: meta.byte_len,
                        rows: 1,
                        src_pitch: meta.byte_len,
                        dst_pitch: meta.byte_len,
                    });
                    dst_cursor = dst_cursor
                        .checked_add(meta.byte_len)
                        .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind size overflow")))?;
                }
                BindEntry::Segment(seg) => {
                    dst_cursor = self.plan_segment(buf_name, bi, seg, buf_spec.dtype, dst_cursor, &mut copies)?;
                }
            }
        }

        if dst_cursor != buf_bytes {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bound total ({dst_cursor} B) != declared buffer bytes ({buf_bytes} B)"
            )));
        }

        Ok(copies)
    }

    fn lookup_checked(
        &self,
        buf_name: &str,
        bind_idx: usize,
        tensor_name: &str,
        buf_dtype: DType,
    ) -> Result<&TensorMeta, MemError> {
        let meta = self.tensors.get(tensor_name).ok_or_else(|| {
            MemError::Weights(format!("buffer `{buf_name}` bind[{bind_idx}]: tensor `{tensor_name}` not found"))
        })?;
        if meta.dtype != buf_dtype {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bind[{bind_idx}] (`{tensor_name}`): dtype mismatch (tensor={}, buffer={buf_dtype})",
                meta.dtype
            )));
        }
        let expected_bytes = meta.dtype.checked_bytes_for_shape(&meta.shape).map_err(|msg| {
            MemError::Weights(format!("buffer `{buf_name}` bind[{bind_idx}] (`{tensor_name}`): {msg}"))
        })?;
        if expected_bytes != meta.byte_len {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bind[{bind_idx}] (`{tensor_name}`): byte_len {} does not match shape {:?} x {} ({expected_bytes} B)",
                meta.byte_len, meta.shape, meta.dtype
            )));
        }
        Ok(meta)
    }

    fn plan_segment(
        &self,
        buf_name: &str,
        bi: usize,
        seg: &BindSegment,
        buf_dtype: DType,
        dst_cursor: u64,
        out: &mut Vec<CopyOp>,
    ) -> Result<u64, MemError> {
        let meta = self.lookup_checked(buf_name, bi, &seg.tensor, buf_dtype)?;
        if seg.rows.is_none() && seg.cols.is_none() && seg.interleave.is_none() {
            let next_cursor = dst_cursor.checked_add(meta.byte_len).ok_or_else(|| {
                MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: destination cursor overflow"))
            })?;
            out.push(CopyOp {
                shard_idx: meta.shard_idx,
                src_file_offset: meta.file_offset,
                dst_offset: dst_cursor,
                row_bytes: meta.byte_len,
                rows: 1,
                src_pitch: meta.byte_len,
                dst_pitch: meta.byte_len,
            });
            return Ok(next_cursor);
        }

        let div = meta.dtype.packing_divisor();

        // 1D sub-byte segment slicing (`shape == [n]` with `cols == None` and `div > 1`):
        // aligns 1:1 with `kaze-edge-manifest` `verify/artifacts.rs`, requiring element-level
        // `[r0, r1)` (and optional `interleave.rows`) to be aligned to `packing_divisor()`.
        if meta.shape.len() == 1 && seg.cols.is_none() && div > 1 {
            let total_elems = meta.shape[0];
            if total_elems % div != 0 {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}] (`{}`): 1D sub-byte tensor ({}) length {total_elems} must be a multiple of {div} for segment slicing",
                    seg.tensor, meta.dtype
                )));
            }
            let [r0, r1] = seg.rows.unwrap_or([0, total_elems]);
            if r0 >= r1 || r1 > total_elems {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}] (`{}`): 1D slice rows=[{r0},{r1}) out of bounds for [{total_elems}]",
                    seg.tensor
                )));
            }
            if r0 % div != 0 || r1 % div != 0 {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}] (`{}`): 1D sub-byte segment ({}) slice [{r0}, {r1}) must be aligned to {div} elements",
                    seg.tensor, meta.dtype
                )));
            }
            let r0_byte_off = meta
                .dtype
                .checked_bytes_for_elems(r0)
                .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: 1D row offset overflow")))?;
            let start_off = meta.file_offset.checked_add(r0_byte_off).ok_or_else(|| {
                MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: 1D start offset overflow"))
            })?;
            let sel_elems = r1 - r0;

            if let Some(inter) = &seg.interleave {
                let meta2 = self.lookup_checked(buf_name, bi, &inter.with, buf_dtype)?;
                if meta2.shape != meta.shape || meta2.dtype != meta.dtype {
                    return Err(MemError::Weights(format!(
                        "buffer `{buf_name}` bind[{bi}]: interleave tensor `{}` shape/dtype mismatch with `{}`",
                        inter.with, seg.tensor
                    )));
                }
                let block_rows = inter.rows;
                if block_rows == 0 {
                    return Err(MemError::Weights(format!(
                        "buffer `{buf_name}` bind[{bi}]: interleave rows must be > 0"
                    )));
                }
                if block_rows % div != 0 {
                    return Err(MemError::Weights(format!(
                        "buffer `{buf_name}` bind[{bi}] (`{}`): 1D sub-byte interleave rows {block_rows} must be a multiple of {div}",
                        seg.tensor
                    )));
                }
                if sel_elems % block_rows != 0 {
                    return Err(MemError::Weights(format!(
                        "buffer `{buf_name}` bind[{bi}]: selected elements {sel_elems} not divisible by interleave rows {block_rows}"
                    )));
                }
                let start_off2 = meta2.file_offset.checked_add(r0_byte_off).ok_or_else(|| {
                    MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave offset overflow"))
                })?;
                let num_blocks = sel_elems / block_rows;
                let block_bytes = meta.dtype.checked_bytes_for_elems(block_rows).ok_or_else(|| {
                    MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: 1D interleave block_bytes overflow"))
                })?;
                let mut cur = dst_cursor;
                for blk in 0..num_blocks {
                    let blk_off = blk.checked_mul(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave block offset overflow"))
                    })?;
                    let src1 = start_off.checked_add(blk_off).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave src1 offset overflow"))
                    })?;
                    let src2 = start_off2.checked_add(blk_off).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave src2 offset overflow"))
                    })?;
                    out.push(CopyOp {
                        shard_idx: meta.shard_idx,
                        src_file_offset: src1,
                        dst_offset: cur,
                        row_bytes: block_bytes,
                        rows: 1,
                        src_pitch: block_bytes,
                        dst_pitch: block_bytes,
                    });
                    cur = cur.checked_add(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave dst offset overflow"))
                    })?;
                    out.push(CopyOp {
                        shard_idx: meta2.shard_idx,
                        src_file_offset: src2,
                        dst_offset: cur,
                        row_bytes: block_bytes,
                        rows: 1,
                        src_pitch: block_bytes,
                        dst_pitch: block_bytes,
                    });
                    cur = cur.checked_add(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave dst offset overflow"))
                    })?;
                }
                return Ok(cur);
            }

            let total_bytes = meta
                .dtype
                .checked_bytes_for_elems(sel_elems)
                .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: 1D slice size overflow")))?;
            let next_cursor = dst_cursor.checked_add(total_bytes).ok_or_else(|| {
                MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: destination cursor overflow"))
            })?;
            out.push(CopyOp {
                shard_idx: meta.shard_idx,
                src_file_offset: start_off,
                dst_offset: dst_cursor,
                row_bytes: total_bytes,
                rows: 1,
                src_pitch: total_bytes,
                dst_pitch: total_bytes,
            });
            return Ok(next_cursor);
        }

        let (total_rows, total_cols) = shape_as_matrix(&meta.shape)?;

        let [r0, r1] = seg.rows.unwrap_or([0, total_rows]);
        let [c0, c1] = seg.cols.unwrap_or([0, total_cols]);
        if r0 >= r1 || r1 > total_rows || c0 >= c1 || c1 > total_cols {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bind[{bi}] (`{}`): slice rows=[{r0},{r1}) cols=[{c0},{c1}) out of bounds for [{total_rows}, {total_cols}]",
                seg.tensor
            )));
        }

        if div > 1 {
            if total_cols % div != 0 {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}] (`{}`): sub-byte tensor ({}) row width {total_cols} must be a multiple of {div} for segment slicing",
                    seg.tensor, meta.dtype
                )));
            }
            if c0 % div != 0 || c1 % div != 0 {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}] (`{}`): sub-byte segment ({}) column slice [{c0}, {c1}) must be aligned to {div} elements",
                    seg.tensor, meta.dtype
                )));
            }
        }

        let sel_rows = r1 - r0;
        let sel_cols = c1 - c0;
        let src_pitch = meta
            .dtype
            .checked_bytes_for_elems(total_cols)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: src_pitch overflow")))?;
        let row_bytes = meta
            .dtype
            .checked_bytes_for_elems(sel_cols)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: row_bytes overflow")))?;
        let row_byte_off = r0
            .checked_mul(src_pitch)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: row offset overflow")))?;
        let col_byte_off = meta
            .dtype
            .checked_bytes_for_elems(c0)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: col offset overflow")))?;
        let start_off = meta
            .file_offset
            .checked_add(row_byte_off)
            .and_then(|v| v.checked_add(col_byte_off))
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: start offset overflow")))?;

        if let Some(inter) = &seg.interleave {
            let meta2 = self.lookup_checked(buf_name, bi, &inter.with, buf_dtype)?;
            if meta2.shape != meta.shape || meta2.dtype != meta.dtype {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}]: interleave tensor `{}` shape/dtype mismatch with `{}`",
                    inter.with, seg.tensor
                )));
            }
            let block_rows = inter.rows;
            if block_rows == 0 {
                return Err(MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave rows must be > 0")));
            }
            if sel_rows % block_rows != 0 {
                return Err(MemError::Weights(format!(
                    "buffer `{buf_name}` bind[{bi}]: selected rows {sel_rows} not divisible by interleave rows {block_rows}"
                )));
            }
            let start_off2 =
                meta2.file_offset.checked_add(row_byte_off).and_then(|v| v.checked_add(col_byte_off)).ok_or_else(
                    || MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave offset overflow")),
                )?;
            let num_blocks = sel_rows / block_rows;
            let block_bytes = block_rows
                .checked_mul(row_bytes)
                .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: block_bytes overflow")))?;
            let block_src_stride = block_rows
                .checked_mul(src_pitch)
                .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: block stride overflow")))?;
            let mut cur = dst_cursor;
            for blk in 0..num_blocks {
                let row_off = blk.checked_mul(block_src_stride).ok_or_else(|| {
                    MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave block offset overflow"))
                })?;
                let src1 = start_off.checked_add(row_off).ok_or_else(|| {
                    MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave src1 offset overflow"))
                })?;
                let src2 = start_off2.checked_add(row_off).ok_or_else(|| {
                    MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave src2 offset overflow"))
                })?;
                if c0 == 0 && c1 == total_cols {
                    out.push(CopyOp {
                        shard_idx: meta.shard_idx,
                        src_file_offset: src1,
                        dst_offset: cur,
                        row_bytes: block_bytes,
                        rows: 1,
                        src_pitch: block_bytes,
                        dst_pitch: block_bytes,
                    });
                    cur = cur.checked_add(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave dst offset overflow"))
                    })?;
                    out.push(CopyOp {
                        shard_idx: meta2.shard_idx,
                        src_file_offset: src2,
                        dst_offset: cur,
                        row_bytes: block_bytes,
                        rows: 1,
                        src_pitch: block_bytes,
                        dst_pitch: block_bytes,
                    });
                    cur = cur.checked_add(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave dst offset overflow"))
                    })?;
                } else {
                    out.push(CopyOp {
                        shard_idx: meta.shard_idx,
                        src_file_offset: src1,
                        dst_offset: cur,
                        row_bytes,
                        rows: block_rows,
                        src_pitch,
                        dst_pitch: row_bytes,
                    });
                    cur = cur.checked_add(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave dst offset overflow"))
                    })?;
                    out.push(CopyOp {
                        shard_idx: meta2.shard_idx,
                        src_file_offset: src2,
                        dst_offset: cur,
                        row_bytes,
                        rows: block_rows,
                        src_pitch,
                        dst_pitch: row_bytes,
                    });
                    cur = cur.checked_add(block_bytes).ok_or_else(|| {
                        MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: interleave dst offset overflow"))
                    })?;
                }
            }
            return Ok(cur);
        }

        // Standard contiguous or strided 2D slice
        let total_bytes = sel_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: slice size overflow")))?;
        let next_cursor = dst_cursor
            .checked_add(total_bytes)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: destination cursor overflow")))?;
        if c0 == 0 && c1 == total_cols {
            out.push(CopyOp {
                shard_idx: meta.shard_idx,
                src_file_offset: start_off,
                dst_offset: dst_cursor,
                row_bytes: total_bytes,
                rows: 1,
                src_pitch: total_bytes,
                dst_pitch: total_bytes,
            });
            Ok(next_cursor)
        } else {
            out.push(CopyOp {
                shard_idx: meta.shard_idx,
                src_file_offset: start_off,
                dst_offset: dst_cursor,
                row_bytes,
                rows: sel_rows,
                src_pitch,
                dst_pitch: row_bytes,
            });
            Ok(next_cursor)
        }
    }

    /// Executes `copies` into host slice `dst` using multi-threaded `pread` +
    /// `posix_fadvise(POSIX_FADV_DONTNEED)` so page cache stays clean.
    ///
    /// Fails closed if any `CopyOp` references an out-of-bounds `shard_idx`, overflows
    /// arithmetic, writes past `dst`, or overlaps another `CopyOp`'s destination byte range.
    pub fn load_into_slice(&self, copies: &[CopyOp], dst: &mut [u8], num_threads: usize) -> Result<(), MemError> {
        if copies.is_empty() {
            return Ok(());
        }

        // Split large contiguous copies into 8 MiB work units for balanced parallel I/O,
        // validating shard indices and checked arithmetic upfront.
        let mut work: Vec<CopyOp> = Vec::with_capacity(copies.len());
        for (ci, op) in copies.iter().enumerate() {
            if op.shard_idx >= self.shard_files.len() {
                return Err(MemError::Weights(format!(
                    "copy[{ci}] shard_idx {} out of bounds (index has {} shards)",
                    op.shard_idx,
                    self.shard_files.len()
                )));
            }
            if op.rows == 0 || op.row_bytes == 0 {
                continue;
            }
            if op.is_contiguous() {
                let total_u64 = op
                    .checked_total_bytes()
                    .ok_or_else(|| MemError::Weights(format!("copy[{ci}] total_bytes overflow")))?;
                let total = usize::try_from(total_u64)
                    .map_err(|_| MemError::Weights(format!("copy[{ci}] total_bytes exceeds usize")))?;
                op.src_file_offset
                    .checked_add(total_u64)
                    .ok_or_else(|| MemError::Weights(format!("copy[{ci}] src_file_offset overflow")))?;
                op.dst_offset
                    .checked_add(total_u64)
                    .ok_or_else(|| MemError::Weights(format!("copy[{ci}] dst_offset overflow")))?;
                let mut off = 0usize;
                while off < total {
                    let take = (total - off).min(PREAD_CHUNK_BYTES);
                    work.push(CopyOp {
                        shard_idx: op.shard_idx,
                        src_file_offset: op.src_file_offset + off as u64,
                        dst_offset: op.dst_offset + off as u64,
                        row_bytes: take as u64,
                        rows: 1,
                        src_pitch: take as u64,
                        dst_pitch: take as u64,
                    });
                    off += take;
                }
            } else {
                work.push(op.clone());
            }
        }

        if work.is_empty() {
            return Ok(());
        }

        // Validate bounds, arithmetic, and strict destination disjointness before spawning threads.
        validate_disjoint_work(&work, dst.len() as u64)?;

        // Separate contiguous ops from 2D strided ops, sort contiguous ops by physical disk
        // location `(shard_idx, src_file_offset)`, merge adjacent `(src && dst)` runs into
        // zero-copy direct reads, and batch remaining disk-contiguous reordered small tensors
        // into <= 8 MiB sequential `pread` + in-memory scatter + single `fadvise(DONTNEED)`
        // (eliminating tens of thousands of tiny random `pread`/`fadvise` syscalls on MoE shards).
        let mut raw_contig: Vec<CopyOp> = Vec::with_capacity(work.len());
        let mut strided_ops: Vec<CopyOp> = Vec::new();
        for op in work {
            if op.is_contiguous() {
                raw_contig.push(op);
            } else {
                strided_ops.push(op);
            }
        }
        raw_contig.sort_unstable_by_key(|op| (op.shard_idx, op.src_file_offset, op.dst_offset));

        // Pass 1: coalesce ops that are contiguous in BOTH source file and destination buffer.
        let mut contig: Vec<CopyOp> = Vec::with_capacity(raw_contig.len());
        for op in raw_contig {
            let op_len = op.total_bytes();
            if let Some(last) = contig.last_mut() {
                let last_len = last.total_bytes();
                let merged_len = last_len.saturating_add(op_len);
                if last.shard_idx == op.shard_idx
                    && last.src_file_offset.checked_add(last_len) == Some(op.src_file_offset)
                    && last.dst_offset.checked_add(last_len) == Some(op.dst_offset)
                    && merged_len <= PREAD_CHUNK_BYTES as u64
                {
                    last.row_bytes = merged_len;
                    last.rows = 1;
                    last.src_pitch = merged_len;
                    last.dst_pitch = merged_len;
                    continue;
                }
            }
            contig.push(op);
        }

        // Pass 2: group disk-contiguous reordered runs into <= 8 MiB sequential read batches.
        enum WorkUnit {
            DirectContig(usize),
            CoalescedBatch { shard_idx: usize, start_off: u64, span_len: usize, op_begin: usize, op_end: usize },
            DirectStrided(usize),
        }

        let mut units: Vec<WorkUnit> = Vec::with_capacity(contig.len() + strided_ops.len());
        let mut ci = 0usize;
        while ci < contig.len() {
            let shard_idx = contig[ci].shard_idx;
            let start_off = contig[ci].src_file_offset;
            let mut end_off = start_off + contig[ci].total_bytes();
            let mut cj = ci + 1;
            while cj < contig.len() {
                let next = &contig[cj];
                let next_len = next.total_bytes();
                if next.shard_idx == shard_idx
                    && next.src_file_offset == end_off
                    && end_off.saturating_sub(start_off).saturating_add(next_len) <= PREAD_CHUNK_BYTES as u64
                {
                    end_off += next_len;
                    cj += 1;
                } else {
                    break;
                }
            }
            if cj - ci == 1 {
                units.push(WorkUnit::DirectContig(ci));
            } else {
                units.push(WorkUnit::CoalescedBatch {
                    shard_idx,
                    start_off,
                    span_len: (end_off - start_off) as usize,
                    op_begin: ci,
                    op_end: cj,
                });
            }
            ci = cj;
        }
        for si in 0..strided_ops.len() {
            units.push(WorkUnit::DirectStrided(si));
        }

        let threads = num_threads.clamp(1, 32).min(units.len().max(1));
        let dst_addr = dst.as_mut_ptr() as usize;
        let shard_files = &self.shard_files;

        let exec_unit = |unit: &WorkUnit, batch_buf: &mut Vec<u8>| -> Result<(), MemError> {
            match *unit {
                WorkUnit::DirectContig(op_idx) => {
                    let w = &contig[op_idx];
                    exec_copy_to_raw(&shard_files[w.shard_idx], w, dst_addr)
                }
                WorkUnit::DirectStrided(op_idx) => {
                    let w = &strided_ops[op_idx];
                    exec_copy_to_raw(&shard_files[w.shard_idx], w, dst_addr)
                }
                WorkUnit::CoalescedBatch { shard_idx, start_off, span_len, op_begin, op_end } => {
                    if batch_buf.len() < span_len {
                        batch_buf.resize(span_len, 0);
                    }
                    let file = &shard_files[shard_idx];
                    read_exact_at(file, &mut batch_buf[..span_len], start_off)
                        .map_err(|e| MemError::Weights(format!("safetensors batch pread failed: {e}")))?;
                    for w in &contig[op_begin..op_end] {
                        let src_rel = (w.src_file_offset - start_off) as usize;
                        let len = w.total_bytes() as usize;
                        // SAFETY: `validate_disjoint_work` verified every destination slice
                        // `[w.dst_offset, +len)` is in bounds and pairwise disjoint across all
                        // workers, and `batch_buf` is thread-local with `src_rel + len <= span_len`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                batch_buf.as_ptr().add(src_rel),
                                (dst_addr + w.dst_offset as usize) as *mut u8,
                                len,
                            );
                        }
                    }
                    fadvise_dontneed(file, start_off, span_len as u64);
                    Ok(())
                }
            }
        };

        if threads == 1 {
            let mut batch_buf: Vec<u8> = Vec::new();
            for unit in &units {
                exec_unit(unit, &mut batch_buf)?;
            }
            return Ok(());
        }

        let next_idx = AtomicUsize::new(0);
        let has_err = AtomicBool::new(false);
        let first_err: Mutex<Option<MemError>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut batch_buf: Vec<u8> = Vec::new();
                    while !has_err.load(Ordering::Relaxed) {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= units.len() {
                            break;
                        }
                        if let Err(e) = exec_unit(&units[idx], &mut batch_buf) {
                            has_err.store(true, Ordering::Relaxed);
                            let mut err_guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if err_guard.is_none() {
                                *err_guard = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    /// **Pin-After-Fill** loader: fills an unpinned NUMA-`mbind`ed [`HostPinnedRegion`] via
    /// multi-threaded `pread` + `POSIX_FADV_DONTNEED`, then registers with CUDA via
    /// `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)` and returns its UVA `CUdeviceptr`!
    pub fn load_host_pinned_pin_after_fill(
        &self,
        copies: &[CopyOp],
        region: &mut HostPinnedRegion,
        num_threads: usize,
    ) -> Result<u64, MemError> {
        self.load_into_slice(copies, region.as_mut_slice(), num_threads)?;
        region.pin()
    }

    /// Loads a batch of VRAM weight buffers using a reusable 32 MiB (`2 x 16 MiB`) NUMA-local
    /// double-buffered pinned staging slab + parallel multi-threaded `pread` (`POSIX_FADV_DONTNEED`)
    /// + asynchronous `cuMemcpyHtoDAsync_v2` on a dedicated copy stream.
    ///
    /// Returns `(read_ms, h2d_ms)` with disk I/O cleanly separated from H2D copy time.
    pub fn load_many_into_vram(
        &self,
        items: &mut [(Vec<CopyOp>, &mut VramBuffer, u64)],
        ctx: &Arc<CudaContext>,
        gpu_numa_node: i32,
        num_threads: usize,
    ) -> Result<(u64, u64), MemError> {
        if items.is_empty() {
            return Ok((0, 0));
        }

        // Precompute exact destination extents for every item and fail closed on any OOB `vram_base_off`.
        let mut item_extents: Vec<(u64, u64, u64)> = Vec::with_capacity(items.len()); // (min_dst, max_end, total_written)
        let mut total_copy_bytes: usize = 0;
        for (copies, vbuf, vram_base_off) in items.iter() {
            let mut min_dst = u64::MAX;
            let mut max_end = 0u64;
            let mut total_written = 0u64;
            for op in copies {
                if op.rows == 0 || op.row_bytes == 0 {
                    continue;
                }
                if op.rows > 1 && op.dst_pitch < op.row_bytes {
                    return Err(MemError::Weights(format!(
                        "VRAM copy has dst_pitch ({}) < row_bytes ({}) for {} rows",
                        op.dst_pitch, op.row_bytes, op.rows
                    )));
                }
                let span = (op.rows - 1)
                    .checked_mul(op.dst_pitch)
                    .and_then(|v| v.checked_add(op.row_bytes))
                    .ok_or_else(|| MemError::Weights("VRAM copy destination span overflow".into()))?;
                let end = op
                    .dst_offset
                    .checked_add(span)
                    .ok_or_else(|| MemError::Weights("VRAM copy destination end overflow".into()))?;
                let bytes = op
                    .checked_total_bytes()
                    .ok_or_else(|| MemError::Weights("VRAM copy total_bytes overflow".into()))?;
                min_dst = min_dst.min(op.dst_offset);
                max_end = max_end.max(end);
                total_written = total_written
                    .checked_add(bytes)
                    .ok_or_else(|| MemError::Weights("VRAM copy item total_bytes overflow".into()))?;
            }
            if max_end > 0 {
                let vram_end = vram_base_off
                    .checked_add(max_end)
                    .ok_or_else(|| MemError::Weights("VRAM base offset + copy extent overflow".into()))?;
                if vram_end > vbuf.bytes() {
                    return Err(MemError::Weights(format!(
                        "VRAM copy [{vram_base_off}, {vram_end}) exceeds VramBuffer size ({} B)",
                        vbuf.bytes()
                    )));
                }
                total_copy_bytes = total_copy_bytes.saturating_add(usize::try_from(max_end).unwrap_or(usize::MAX));
            }
            item_extents.push((min_dst, max_end, total_written));
        }
        if total_copy_bytes == 0 {
            return Ok((0, 0));
        }

        let half_cap = H2D_STAGE_BYTES / 2; // 16 MiB per slab -> 32 MiB total double-buffer
        let slot_len = total_copy_bytes.clamp(4096, half_cap);
        let mut pipe = AsyncH2dPipeline::new(Arc::clone(ctx), slot_len, 4096, gpu_numa_node)?;
        let slot_cap = pipe.slot_bytes();

        let mut total_read_ns: u128 = 0;
        let mut total_h2d_ns: u128 = 0;

        // Partition into small dense sub-extents (<= slot_cap, starting at dst_offset 0 with no
        // internal gaps) batched together in parallel into one slab, and larger or sparse items
        // streamed double-buffered per CopyOp (always honoring `vram_base_off`!).
        let mut batch_copies: Vec<CopyOp> = Vec::new();
        let mut batch_transfers: Vec<(usize, u64, usize, usize)> = Vec::new();
        let mut batch_cursor: usize = 0;

        let flush_batch = |items: &mut [(Vec<CopyOp>, &mut VramBuffer, u64)],
                           batch_copies: &mut Vec<CopyOp>,
                           batch_transfers: &mut Vec<(usize, u64, usize, usize)>,
                           batch_cursor: &mut usize,
                           pipe: &mut AsyncH2dPipeline,
                           total_read_ns: &mut u128,
                           total_h2d_ns: &mut u128|
         -> Result<(), MemError> {
            if batch_transfers.is_empty() {
                return Ok(());
            }
            let slab = pipe.acquire_slot(total_h2d_ns)?;
            let t_read = Instant::now();
            self.load_into_slice(batch_copies, &mut slab.as_mut_slice()[..*batch_cursor], num_threads)?;
            *total_read_ns += t_read.elapsed().as_nanos();

            pipe.submit_slot_with(total_h2d_ns, |slice, stream| {
                for &(item_idx, voff, soff, slen) in batch_transfers.iter() {
                    if slen == 0 {
                        continue;
                    }
                    // SAFETY: `stream` is live and active slab stays pinned until its event completes.
                    unsafe {
                        items[item_idx].1.copy_from_host_async(voff, &slice[soff..soff + slen], stream)?;
                    }
                }
                Ok(())
            })?;

            batch_copies.clear();
            batch_transfers.clear();
            *batch_cursor = 0;
            Ok(())
        };

        for item_idx in 0..items.len() {
            let (min_dst, max_end, total_written) = item_extents[item_idx];
            if max_end == 0 {
                continue;
            }
            let extent_usize_opt = usize::try_from(max_end).ok();
            let can_batch =
                min_dst == 0 && total_written == max_end && extent_usize_opt.is_some_and(|ext| ext <= slot_cap);
            if can_batch {
                let extent = extent_usize_opt.expect("checked");
                if batch_cursor.checked_add(extent).is_none_or(|n| n > slot_cap) {
                    flush_batch(
                        items,
                        &mut batch_copies,
                        &mut batch_transfers,
                        &mut batch_cursor,
                        &mut pipe,
                        &mut total_read_ns,
                        &mut total_h2d_ns,
                    )?;
                }
                let soff = batch_cursor;
                let (copies, _, vram_base_off) = &items[item_idx];
                for op in copies {
                    if op.rows == 0 || op.row_bytes == 0 {
                        continue;
                    }
                    let mut shifted = op.clone();
                    shifted.dst_offset = shifted
                        .dst_offset
                        .checked_add(soff as u64)
                        .ok_or_else(|| MemError::Weights("VRAM batch dst_offset overflow".into()))?;
                    batch_copies.push(shifted);
                }
                batch_transfers.push((item_idx, *vram_base_off, soff, extent));
                batch_cursor += extent;
            } else {
                // Flush pending small batch first, then stream this large/sparse item double-buffered.
                flush_batch(
                    items,
                    &mut batch_copies,
                    &mut batch_transfers,
                    &mut batch_cursor,
                    &mut pipe,
                    &mut total_read_ns,
                    &mut total_h2d_ns,
                )?;
                let (copies, vbuf, vram_base_off) = &mut items[item_idx];
                let vram_base_off = *vram_base_off;
                for op in copies.iter() {
                    if op.rows == 0 || op.row_bytes == 0 {
                        continue;
                    }
                    if op.is_contiguous() {
                        let total_u64 = op
                            .checked_total_bytes()
                            .ok_or_else(|| MemError::Weights("VRAM stream op total_bytes overflow".into()))?;
                        let total = usize::try_from(total_u64)
                            .map_err(|_| MemError::Weights("VRAM stream op total_bytes exceeds usize".into()))?;
                        let mut off = 0usize;
                        while off < total {
                            let take = (total - off).min(slot_cap);
                            let src_off = op
                                .src_file_offset
                                .checked_add(off as u64)
                                .ok_or_else(|| MemError::Weights("VRAM stream src offset overflow".into()))?;
                            let dst_vram = vram_base_off
                                .checked_add(op.dst_offset)
                                .and_then(|v| v.checked_add(off as u64))
                                .ok_or_else(|| MemError::Weights("VRAM stream dst offset overflow".into()))?;
                            let sub = CopyOp {
                                shard_idx: op.shard_idx,
                                src_file_offset: src_off,
                                dst_offset: 0,
                                row_bytes: take as u64,
                                rows: 1,
                                src_pitch: take as u64,
                                dst_pitch: take as u64,
                            };
                            let slab = pipe.acquire_slot(&mut total_h2d_ns)?;
                            let t_read = Instant::now();
                            self.load_into_slice(
                                std::slice::from_ref(&sub),
                                &mut slab.as_mut_slice()[..take],
                                num_threads,
                            )?;
                            total_read_ns += t_read.elapsed().as_nanos();

                            pipe.submit_slot_transfers(&mut [(vbuf, dst_vram, 0, take)], &mut total_h2d_ns)?;
                            off += take;
                        }
                    } else {
                        // Strided 2D copy: chunk rows into the double-buffered pinned slab so
                        // `pread` and async H2D overlap with zero per-row sync round-trips and
                        // cleanly separated `read_ns` vs `h2d_ns`.
                        let file = self.shard_files.get(op.shard_idx).ok_or_else(|| {
                            MemError::Weights(format!(
                                "VRAM 2D copy shard_idx {} out of bounds (index has {} shards)",
                                op.shard_idx,
                                self.shard_files.len()
                            ))
                        })?;
                        let rb = usize::try_from(op.row_bytes)
                            .map_err(|_| MemError::Weights("VRAM 2D row_bytes exceeds usize".into()))?;
                        if rb <= slot_cap {
                            let max_rows_per_chunk = (slot_cap / rb).max(1) as u64;
                            let packed_dst = op.dst_pitch == op.row_bytes;
                            let mut row_transfers: Vec<(u64, usize, usize)> = Vec::new();
                            let mut r = 0u64;
                            while r < op.rows {
                                let chunk_rows = (op.rows - r).min(max_rows_per_chunk);
                                let chunk_bytes = (chunk_rows as usize) * rb;
                                let slab = pipe.acquire_slot(&mut total_h2d_ns)?;
                                let slab_slice = slab.as_mut_slice();
                                let t_read = Instant::now();
                                for dr in 0..chunk_rows {
                                    let row_idx = r + dr;
                                    let src_off = row_idx
                                        .checked_mul(op.src_pitch)
                                        .and_then(|v| op.src_file_offset.checked_add(v))
                                        .ok_or_else(|| MemError::Weights("VRAM 2D src offset overflow".into()))?;
                                    let soff = (dr as usize) * rb;
                                    read_exact_at(file, &mut slab_slice[soff..soff + rb], src_off)
                                        .map_err(|e| MemError::Weights(format!("pread 2D row: {e}")))?;
                                }
                                total_read_ns += t_read.elapsed().as_nanos();

                                if packed_dst {
                                    let dst_vram = r
                                        .checked_mul(op.dst_pitch)
                                        .and_then(|v| op.dst_offset.checked_add(v))
                                        .and_then(|v| vram_base_off.checked_add(v))
                                        .ok_or_else(|| MemError::Weights("VRAM 2D dst offset overflow".into()))?;
                                    pipe.submit_slot_transfers(
                                        &mut [(vbuf, dst_vram, 0, chunk_bytes)],
                                        &mut total_h2d_ns,
                                    )?;
                                } else {
                                    row_transfers.clear();
                                    for dr in 0..chunk_rows {
                                        let row_idx = r + dr;
                                        let dst_vram = row_idx
                                            .checked_mul(op.dst_pitch)
                                            .and_then(|v| op.dst_offset.checked_add(v))
                                            .and_then(|v| vram_base_off.checked_add(v))
                                            .ok_or_else(|| MemError::Weights("VRAM 2D dst offset overflow".into()))?;
                                        row_transfers.push((dst_vram, (dr as usize) * rb, rb));
                                    }
                                    pipe.submit_slot_with(&mut total_h2d_ns, |slice, stream| {
                                        for &(dst_vram, soff, slen) in &row_transfers {
                                            // SAFETY: `stream` is live and active slab stays pinned until event completion.
                                            unsafe {
                                                vbuf.copy_from_host_async(dst_vram, &slice[soff..soff + slen], stream)?;
                                            }
                                        }
                                        Ok(())
                                    })?;
                                }
                                r += chunk_rows;
                            }
                        } else {
                            // Single row wider than `slot_cap`: stream row in `slot_cap` pieces.
                            for r in 0..op.rows {
                                let row_src_base = r
                                    .checked_mul(op.src_pitch)
                                    .and_then(|v| op.src_file_offset.checked_add(v))
                                    .ok_or_else(|| MemError::Weights("VRAM 2D src offset overflow".into()))?;
                                let row_dst_base = r
                                    .checked_mul(op.dst_pitch)
                                    .and_then(|v| op.dst_offset.checked_add(v))
                                    .and_then(|v| vram_base_off.checked_add(v))
                                    .ok_or_else(|| MemError::Weights("VRAM 2D dst offset overflow".into()))?;
                                let mut off = 0usize;
                                while off < rb {
                                    let take = (rb - off).min(slot_cap);
                                    let slab = pipe.acquire_slot(&mut total_h2d_ns)?;
                                    let t_read = Instant::now();
                                    read_exact_at(file, &mut slab.as_mut_slice()[..take], row_src_base + off as u64)
                                        .map_err(|e| MemError::Weights(format!("pread 2D row chunk: {e}")))?;
                                    total_read_ns += t_read.elapsed().as_nanos();
                                    pipe.submit_slot_transfers(
                                        &mut [(vbuf, row_dst_base + off as u64, 0, take)],
                                        &mut total_h2d_ns,
                                    )?;
                                    off += take;
                                }
                            }
                        }
                        if let Some(span) = op.rows.checked_mul(op.src_pitch) {
                            fadvise_dontneed(file, op.src_file_offset, span);
                        }
                    }
                }
            }
        }

        flush_batch(
            items,
            &mut batch_copies,
            &mut batch_transfers,
            &mut batch_cursor,
            &mut pipe,
            &mut total_read_ns,
            &mut total_h2d_ns,
        )?;
        pipe.finish(&mut total_h2d_ns)?;

        Ok(((total_read_ns / 1_000_000) as u64, (total_h2d_ns / 1_000_000) as u64))
    }

    /// Streams `copies` into a 4096B-aligned `O_DIRECT` [`NvmeBacking`] file at `out_path`
    /// using a bounded 8 MiB aligned buffer (`pread` + `POSIX_FADV_DONTNEED` -> `O_DIRECT` write)
    /// so materializing large overflowed tables adds <= 8 MiB peak RSS.
    ///
    /// Guards `out_path` with an RAII unlink guard so mid-write errors never leak temp files,
    /// and zeroes only the alignment padding tail `[logical_rem..win_disk_len]`.
    pub fn materialize_nvme_backing(
        &self,
        copies: &[CopyOp],
        logical_bytes: u64,
        out_path: &Path,
        engine: &NvmeDirectEngine,
        num_threads: usize,
    ) -> Result<NvmeBacking, MemError> {
        const WINDOW_BYTES: u64 = 8 * 1024 * 1024; // 8 MiB bounded streaming window
        let align = engine.align_bytes().max(KEW_ALIGN_BYTES);
        let window_aligned = align_up(WINDOW_BYTES, align)
            .ok_or_else(|| MemError::Weights("nvme backing window alignment overflow".into()))?;
        let disk_bytes = align_up(logical_bytes.max(1), align)
            .ok_or_else(|| MemError::Weights("nvme backing disk_bytes overflow".into()))?;

        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| MemError::Os { op: "create_dir_all(nvme_spill)", source: e })?;
        }

        let mut unlink_guard = TempFileGuard::new(out_path.to_path_buf());
        {
            let wf = DirectFile::create_readwrite(out_path)?;
            let win_cap = usize::try_from(disk_bytes.min(window_aligned))
                .map_err(|_| MemError::Weights("nvme backing window exceeds usize".into()))?;
            let align_usize =
                usize::try_from(align).map_err(|_| MemError::Weights("nvme backing align exceeds usize".into()))?;
            let mut stage = AlignedBuf::new(win_cap, align_usize)?;

            let mut win_start = 0u64;
            while win_start < disk_bytes {
                let win_disk_len = (disk_bytes - win_start).min(win_cap as u64) as usize;
                let win_end = win_start + win_disk_len as u64;
                let logical_rem = logical_bytes.saturating_sub(win_start).min(win_disk_len as u64) as usize;

                let clipped = clip_copies_to_window(copies, win_start, win_end);
                let clipped_total: u64 = clipped.iter().map(CopyOp::total_bytes).sum();
                if clipped_total == logical_rem as u64 {
                    if logical_rem < win_disk_len {
                        stage.as_mut_slice()[logical_rem..win_disk_len].fill(0);
                    }
                } else {
                    stage.as_mut_slice()[..win_disk_len].fill(0);
                }

                if !clipped.is_empty() {
                    self.load_into_slice(&clipped, &mut stage.as_mut_slice()[..win_disk_len], num_threads)?;
                }

                // SAFETY: `stage` is `align`-aligned with length >= `win_disk_len`, and both
                // `win_start` and `win_disk_len` are multiples of `align`.
                if let Err(e) = unsafe { engine.write_raw_aligned(&wf, win_start, stage.as_ptr(), win_disk_len) } {
                    if engine.is_poisoned() {
                        crate::nvme::retain_in_flight_dma_buf(stage);
                    }
                    return Err(e);
                }
                win_start = win_end;
            }
            wf.sync_all()?;
        }

        let backing = NvmeBacking::open_existing(out_path.to_path_buf(), 0, logical_bytes, disk_bytes, align, true)?;
        // `NvmeBacking` (`temp_owned: true`) now owns deletion on drop.
        unlink_guard.disarm();
        Ok(backing)
    }
}

/// Validates that `copies` are contiguous, disjoint, and cover `[0, logical_bytes)` without gaps
/// or overlaps, returning sorted coalesced `(dst_start, dst_end, shard_idx, src_file_offset)` runs.
///
/// Adjacent copies pointing to contiguous file offsets within the same shard are merged into a
/// single run to minimize segment-table size for both [`crate::SegmentedFileMmap`] and
/// [`crate::SegmentedNvmeBacking`].
pub(crate) fn coalesce_contiguous_copies(copies: &[CopyOp], logical_bytes: u64) -> Option<Vec<(u64, u64, usize, u64)>> {
    if logical_bytes == 0 || copies.is_empty() {
        return None;
    }
    let mut sorted: Vec<(u64, u64, usize, u64)> = Vec::with_capacity(copies.len());
    for op in copies {
        if !op.is_contiguous() {
            return None;
        }
        let len = op.checked_total_bytes()?;
        if len == 0 {
            continue;
        }
        let dst_end = op.dst_offset.checked_add(len)?;
        op.src_file_offset.checked_add(len)?;
        sorted.push((op.dst_offset, dst_end, op.shard_idx, op.src_file_offset));
    }
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_unstable_by_key(|&(dst_start, dst_end, _, _)| (dst_start, dst_end));

    let mut cursor = 0u64;
    for &(dst_start, dst_end, _, _) in &sorted {
        if dst_start != cursor {
            return None;
        }
        cursor = dst_end;
    }
    if cursor != logical_bytes {
        return None;
    }

    let mut coalesced: Vec<(u64, u64, usize, u64)> = Vec::with_capacity(sorted.len());
    for (dst_start, dst_end, shard_idx, src_off) in sorted {
        if let Some(last) = coalesced.last_mut() {
            let last_len = last.1 - last.0;
            if last.2 == shard_idx && last.1 == dst_start && last.3.checked_add(last_len) == Some(src_off) {
                last.1 = dst_end;
                continue;
            }
        }
        coalesced.push((dst_start, dst_end, shard_idx, src_off));
    }
    Some(coalesced)
}

/// Validates that every work item stays within `[0, dst_len)` without integer overflow AND
/// that all destination byte ranges written across work items are pairwise disjoint (so parallel
/// worker threads never construct aliasing `&mut [u8]` slices).
fn validate_disjoint_work(work: &[CopyOp], dst_len: u64) -> Result<(), MemError> {
    let mut spans: Vec<(u64, u64, usize)> = Vec::with_capacity(work.len());
    for (idx, w) in work.iter().enumerate() {
        if w.rows == 0 || w.row_bytes == 0 {
            continue;
        }
        if w.rows > 1 && w.dst_pitch < w.row_bytes {
            return Err(MemError::Weights(format!(
                "copy work[{idx}] has dst_pitch ({}) < row_bytes ({}) for {} rows",
                w.dst_pitch, w.row_bytes, w.rows
            )));
        }
        let span = (w.rows - 1)
            .checked_mul(w.dst_pitch)
            .and_then(|v| v.checked_add(w.row_bytes))
            .ok_or_else(|| MemError::Weights("destination offset overflow".into()))?;
        let end =
            w.dst_offset.checked_add(span).ok_or_else(|| MemError::Weights("destination offset overflow".into()))?;
        if end > dst_len {
            return Err(MemError::Weights(format!(
                "copy destination [{}, {end}) exceeds target slice ({dst_len} B)",
                w.dst_offset
            )));
        }
        // Validate source file offset span arithmetic as well.
        let src_span = (w.rows - 1)
            .checked_mul(w.src_pitch)
            .and_then(|v| v.checked_add(w.row_bytes))
            .ok_or_else(|| MemError::Weights("source offset overflow".into()))?;
        w.src_file_offset
            .checked_add(src_span)
            .ok_or_else(|| MemError::Weights("source file offset overflow".into()))?;
        w.rows.checked_mul(w.src_pitch).ok_or_else(|| MemError::Weights("source extent overflow".into()))?;

        spans.push((w.dst_offset, end, idx));
    }

    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));

    let mut i = 0usize;
    while i < spans.len() {
        let cluster_start = i;
        let mut cluster_end = spans[i].1;
        while i + 1 < spans.len() && spans[i + 1].0 < cluster_end {
            i += 1;
            cluster_end = cluster_end.max(spans[i].1);
        }
        if i > cluster_start {
            let cluster = &spans[cluster_start..=i];
            let all_dense = cluster.iter().all(|&(_, _, wi)| {
                let w = &work[wi];
                w.rows == 1 || w.dst_pitch == w.row_bytes
            });
            if all_dense {
                return Err(MemError::Weights(format!(
                    "overlapping copy destinations: [{}, {}) and [{}, {})",
                    cluster[0].0, cluster[0].1, cluster[1].0, cluster[1].1
                )));
            }

            let mut total_intervals = 0usize;
            for &(_, _, wi) in cluster {
                let w = &work[wi];
                let count = if w.rows == 1 || w.dst_pitch == w.row_bytes {
                    1usize
                } else {
                    usize::try_from(w.rows).unwrap_or(usize::MAX)
                };
                total_intervals = total_intervals.saturating_add(count);
                if total_intervals > MAX_OVERLAP_CLUSTER_ROWS {
                    return Err(MemError::Weights(
                        "overlapping strided copy destination bounding boxes exceed verification limit".into(),
                    ));
                }
            }

            let mut row_intervals: Vec<(u64, u64)> = Vec::with_capacity(total_intervals);
            for &(_, _, wi) in cluster {
                let w = &work[wi];
                if w.rows == 1 || w.dst_pitch == w.row_bytes {
                    let len = w
                        .checked_total_bytes()
                        .ok_or_else(|| MemError::Weights("destination length overflow".into()))?;
                    row_intervals.push((w.dst_offset, w.dst_offset + len));
                } else {
                    for r in 0..w.rows {
                        let rs = w.dst_offset + r * w.dst_pitch;
                        row_intervals.push((rs, rs + w.row_bytes));
                    }
                }
            }
            row_intervals.sort_unstable();
            for pair in row_intervals.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return Err(MemError::Weights(format!(
                        "overlapping copy destinations: [{}, {}) and [{}, {})",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    )));
                }
            }
        }
        i += 1;
    }

    Ok(())
}

fn exec_copy_to_raw(file: &File, op: &CopyOp, dst_base: usize) -> Result<(), MemError> {
    if op.is_contiguous() {
        let len = op.total_bytes() as usize;
        // SAFETY: `validate_disjoint_work` verified `[dst_offset, dst_offset + len) <= dst.len()`
        // and pairwise disjointness across all parallel work items rooted at `dst_base`.
        let slice = unsafe { std::slice::from_raw_parts_mut((dst_base + op.dst_offset as usize) as *mut u8, len) };
        read_exact_at(file, slice, op.src_file_offset)
            .map_err(|e| MemError::Weights(format!("safetensors pread failed: {e}")))?;
        fadvise_dontneed(file, op.src_file_offset, len as u64);
    } else {
        let rb = op.row_bytes as usize;
        for r in 0..op.rows {
            let src_off = op.src_file_offset + r * op.src_pitch;
            let dst_off = op.dst_offset + r * op.dst_pitch;
            // SAFETY: `validate_disjoint_work` verified every 2D destination row lies in bounds
            // and is pairwise disjoint across all parallel work items rooted at `dst_base`.
            let slice = unsafe { std::slice::from_raw_parts_mut((dst_base + dst_off as usize) as *mut u8, rb) };
            read_exact_at(file, slice, src_off)
                .map_err(|e| MemError::Weights(format!("safetensors 2D pread failed: {e}")))?;
        }
        fadvise_dontneed(file, op.src_file_offset, op.rows * op.src_pitch);
    }
    Ok(())
}

/// Clips a list of [`CopyOp`]s to the destination byte window `[win_start, win_end)`,
/// rebasing `dst_offset` relative to `win_start`. Supports both contiguous and strided 2D ops.
pub(crate) fn clip_copies_to_window(copies: &[CopyOp], win_start: u64, win_end: u64) -> Vec<CopyOp> {
    let mut out = Vec::new();
    for op in copies {
        if op.rows == 0 || op.row_bytes == 0 {
            continue;
        }
        if op.is_contiguous() {
            let Some(total) = op.checked_total_bytes() else {
                continue;
            };
            let op_start = op.dst_offset;
            let op_end = op_start.saturating_add(total);
            let lo = op_start.max(win_start);
            let hi = op_end.min(win_end);
            if lo < hi {
                let skip = lo - op_start;
                let len = hi - lo;
                out.push(CopyOp {
                    shard_idx: op.shard_idx,
                    src_file_offset: op.src_file_offset.saturating_add(skip),
                    dst_offset: lo - win_start,
                    row_bytes: len,
                    rows: 1,
                    src_pitch: len,
                    dst_pitch: len,
                });
            }
        } else {
            // Strided 2D op: check each row against the window.
            for r in 0..op.rows {
                let Some(row_dst_start) = r.checked_mul(op.dst_pitch).and_then(|v| op.dst_offset.checked_add(v)) else {
                    break;
                };
                let row_dst_end = row_dst_start.saturating_add(op.row_bytes);
                let lo = row_dst_start.max(win_start);
                let hi = row_dst_end.min(win_end);
                if lo < hi {
                    let skip = lo - row_dst_start;
                    let len = hi - lo;
                    let src_off =
                        r.saturating_mul(op.src_pitch).saturating_add(op.src_file_offset).saturating_add(skip);
                    out.push(CopyOp {
                        shard_idx: op.shard_idx,
                        src_file_offset: src_off,
                        dst_offset: lo - win_start,
                        row_bytes: len,
                        rows: 1,
                        src_pitch: len,
                        dst_pitch: len,
                    });
                }
            }
        }
    }
    out
}

fn shape_as_matrix(shape: &[u64]) -> Result<(u64, u64), MemError> {
    match shape {
        [] => Ok((1, 1)),
        [n] => Ok((*n, 1)),
        [r, rest @ ..] => {
            let cols = rest
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| MemError::Weights(format!("tensor shape {shape:?} overflows u64")))?;
            Ok((*r, cols))
        }
    }
}

fn discover_shards(path: &Path) -> Result<Vec<PathBuf>, MemError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(MemError::Weights(format!("weights path `{}` does not exist", path.display())));
    }

    // Prefer `model.safetensors.index.json` if present (exact shard list for HF checkpoints).
    let index_json = path.join("model.safetensors.index.json");
    if index_json.is_file() {
        let text = std::fs::read_to_string(&index_json)
            .map_err(|e| MemError::Weights(format!("failed to read `{}`: {e}", index_json.display())))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| MemError::Weights(format!("failed to parse `{}`: {e}", index_json.display())))?;
        if let Some(map) = val.get("weight_map").and_then(|v| v.as_object()) {
            let mut unique: BTreeSet<String> = BTreeSet::new();
            for v in map.values() {
                if let Some(fname) = v.as_str() {
                    unique.insert(fname.to_string());
                }
            }
            if !unique.is_empty() {
                return Ok(unique.into_iter().map(|f| path.join(f)).collect());
            }
        }
    }

    let mut files: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|e| MemError::Weights(format!("failed to read `{}`: {e}", path.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    if files.is_empty() {
        return Err(MemError::Weights(format!("no `.safetensors` files found in `{}`", path.display())));
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod safetensors_unit_tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicU64;

    static ST_UNIT_SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_st(path: &Path, tensors: &[(&str, &str, &[u64], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut cur = 0usize;
        for &(name, dtype, shape, data) in tensors {
            let end = cur + data.len();
            header.insert(
                name.to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [cur, end] }),
            );
            cur = end;
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for &(_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn clip_copies_to_window_handles_strided_2d_and_multi_op_boundaries() {
        let seq = ST_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kaze_edge_st_clip_unit_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mat: Vec<u8> = (0u8..80).collect();
        let vec_b: Vec<u8> = (100u8..137).collect();
        write_st(&dir.join("s.safetensors"), &[("mat", "U8", &[8, 10], &mat), ("vec_b", "U8", &[37], &vec_b)]);
        let st = SafetensorsIndex::open(&dir).unwrap();

        let spec: BufferSpec = serde_json::from_str(
            r#"{
                "arena": "ram_pool", "dtype": "u8", "shape": [73], "kind": "weight",
                "bind": [{ "tensor": "mat", "rows": [1, 7], "cols": [2, 8] }, "vec_b"]
            }"#,
        )
        .unwrap();
        let copies = st.plan_buffer_copies("mixed", &spec, 73).unwrap();
        let mut expected = vec![0u8; 73];
        st.load_into_slice(&copies, &mut expected, 2).unwrap();

        let mut streamed = vec![0u8; 73];
        let mut win_start = 0u64;
        while win_start < 73 {
            let win_end = (win_start + 11).min(73);
            let clipped = clip_copies_to_window(&copies, win_start, win_end);
            if !clipped.is_empty() {
                st.load_into_slice(&clipped, &mut streamed[win_start as usize..win_end as usize], 2).unwrap();
            }
            win_start = win_end;
        }
        assert_eq!(streamed, expected);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sub_byte_1d_segment_slicing_aligns_with_verify_rules() {
        let seq = ST_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kaze_edge_st_1d_subbyte_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1D U4 tensor of 16 elements = 8 packed bytes.
        let raw: Vec<u8> = vec![0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
        write_st(&dir.join("s.safetensors"), &[("v_u4", "U4", &[16], &raw)]);
        let st = SafetensorsIndex::open(&dir).unwrap();

        // Aligned 1D sub-byte slice [4, 12) -> 8 elements = 4 bytes = raw[2..6].
        let ok_spec: BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "u4", "shape": [8], "kind": "weight",
                 "bind": [{ "tensor": "v_u4", "rows": [4, 12] }] }"#,
        )
        .unwrap();
        let copies = st.plan_buffer_copies("b_ok", &ok_spec, 4).unwrap();
        let mut out = vec![0u8; 4];
        st.load_into_slice(&copies, &mut out, 1).unwrap();
        assert_eq!(out, &raw[2..6]);

        // Unaligned 1D sub-byte slice [3, 11) MUST fail closed.
        let bad_spec: BufferSpec = serde_json::from_str(
            r#"{ "arena": "vram", "dtype": "u4", "shape": [8], "kind": "weight",
                 "bind": [{ "tensor": "v_u4", "rows": [3, 11] }] }"#,
        )
        .unwrap();
        assert!(st.plan_buffer_copies("b_bad", &bad_spec, 4).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn gpu_load_many_into_vram_honors_nonzero_vram_base_off() {
        let gpu = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = CudaContext::new(gpu).expect("open CUDA test device");
        let seq = ST_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kaze_edge_st_vram_off_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1: Vec<u8> = (0..4096usize).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
        let p2: Vec<u8> = (0..4096usize).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        write_st(&dir.join("s.safetensors"), &[("t1", "U8", &[4096], &p1), ("t2", "U8", &[4096], &p2)]);
        let st = SafetensorsIndex::open(&dir).unwrap();
        let mk_copy = |name: &str| {
            let m = st.get(name).unwrap();
            vec![CopyOp {
                shard_idx: m.shard_idx,
                src_file_offset: m.file_offset,
                dst_offset: 0,
                row_bytes: m.byte_len,
                rows: 1,
                src_pitch: m.byte_len,
                dst_pitch: m.byte_len,
            }]
        };
        let mut vb1 = VramBuffer::alloc_zeroed(Arc::clone(&ctx), 8192).unwrap();
        let mut vb2 = VramBuffer::alloc_zeroed(Arc::clone(&ctx), 8192).unwrap();
        let mut items = vec![(mk_copy("t1"), &mut vb1, 4096u64), (mk_copy("t2"), &mut vb2, 2048u64)];
        st.load_many_into_vram(&mut items, &ctx, ctx.numa_node(), 2).expect("nonzero vram_base_off must succeed");
        drop(items);

        let mut got1 = vec![0u8; 8192];
        let mut got2 = vec![0u8; 8192];
        vb1.copy_to_host(0, &mut got1).unwrap();
        vb2.copy_to_host(0, &mut got2).unwrap();
        assert!(got1[..4096].iter().all(|&b| b == 0));
        assert_eq!(&got1[4096..8192], p1.as_slice());
        assert!(got2[..2048].iter().all(|&b| b == 0));
        assert_eq!(&got2[2048..6144], p2.as_slice());
        assert!(got2[6144..8192].iter().all(|&b| b == 0));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
