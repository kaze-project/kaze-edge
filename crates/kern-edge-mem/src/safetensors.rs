//! Fast multi-threaded HuggingFace `.safetensors` loader with `POSIX_FADV_DONTNEED`,
//! flexible `bind` assembly (single tensor, multi-tensor/multi-shard concatenation,
//! 2D row/col slices, and block-row interleaving), Pin-After-Fill `host_pinned` loading,
//! and direct chunked H2D loading into `vram_static`.

use crate::arena::{HostPinnedRegion, VramBuffer};
use crate::cuda_driver::CudaContext;
use crate::nvme::{AlignedBuf, DirectFile, NvmeBacking, NvmeDirectEngine};
use crate::os::{fadvise_dontneed, read_exact_at};
use crate::MemError;
use kern_edge_manifest::{align_up, BindEntry, BindSegment, BufferSpec, DType, NumaPolicy, KEW_ALIGN_BYTES};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const PREAD_CHUNK_BYTES: usize = 8 * 1024 * 1024; // 8 MiB per work unit + fadvise
const H2D_STAGE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB reusable pinned H2D staging slab
const MAX_OVERLAP_CLUSTER_ROWS: usize = 1_048_576;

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
            if hdr_len > file_len.saturating_sub(8) {
                return Err(MemError::Weights(format!(
                    "`{}` header length {hdr_len} exceeds file size {file_len}",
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
                let Some(dtype) = parse_safetensors_dtype(dt_str) else {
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
    /// - If `buf_spec.dtype == DType::U8`, the buffer acts as a raw-byte container accepting
    ///   tensors of any dtype concatenated end-to-end.
    /// - For any other buffer dtype (`Bf16`, `F32`, `Fp8E4m3`, `I64`, ...), every bound tensor
    ///   must strictly match `buf_spec.dtype`.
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
        // `u8` buffer acts as a raw-byte container; all other dtypes require exact match.
        if buf_dtype != DType::U8 && meta.dtype != buf_dtype {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bind[{bind_idx}] (`{tensor_name}`): dtype mismatch (tensor={}, buffer={buf_dtype})",
                meta.dtype
            )));
        }
        let expected_elems = meta.shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
        if expected_elems.and_then(|e| e.checked_mul(meta.dtype.bytes())) != Some(meta.byte_len) {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bind[{bind_idx}] (`{tensor_name}`): byte_len {} does not match shape {:?} x {}",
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
        let (total_rows, total_cols) = shape_as_matrix(&meta.shape)?;
        let elem_bytes = meta.dtype.bytes();

        let [r0, r1] = seg.rows.unwrap_or([0, total_rows]);
        let [c0, c1] = seg.cols.unwrap_or([0, total_cols]);
        if r0 >= r1 || r1 > total_rows || c0 >= c1 || c1 > total_cols {
            return Err(MemError::Weights(format!(
                "buffer `{buf_name}` bind[{bi}] (`{}`): slice rows=[{r0},{r1}) cols=[{c0},{c1}) out of bounds for [{total_rows}, {total_cols}]",
                seg.tensor
            )));
        }

        let sel_rows = r1 - r0;
        let sel_cols = c1 - c0;
        let src_pitch = total_cols
            .checked_mul(elem_bytes)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: src_pitch overflow")))?;
        let row_bytes = sel_cols
            .checked_mul(elem_bytes)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: row_bytes overflow")))?;
        let row_byte_off = r0
            .checked_mul(src_pitch)
            .ok_or_else(|| MemError::Weights(format!("buffer `{buf_name}` bind[{bi}]: row offset overflow")))?;
        let col_byte_off = c0
            .checked_mul(elem_bytes)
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

        let threads = num_threads.clamp(1, 32).min(work.len());
        let dst_addr = dst.as_mut_ptr() as usize;
        let next_idx = AtomicUsize::new(0);
        let first_err: Mutex<Option<MemError>> = Mutex::new(None);
        let shard_files = &self.shard_files;

        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    while first_err.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= work.len() {
                            break;
                        }
                        let w = &work[idx];
                        let file = &shard_files[w.shard_idx];
                        if let Err(e) = exec_copy_to_raw(file, w, dst_addr) {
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

    /// Loads a batch of VRAM weight buffers using ONE reusable 32 MiB NUMA-local pinned
    /// staging slab + parallel multi-threaded `pread` (`POSIX_FADV_DONTNEED`) + pinned H2D
    /// (`cuMemcpyHtoD_v2`).
    ///
    /// Returns `(read_ms, h2d_ms)` for structured telemetry.
    pub fn load_many_into_vram(
        &self,
        items: &[(Vec<CopyOp>, &VramBuffer, u64)],
        ctx: &Arc<CudaContext>,
        gpu_numa_node: i32,
        num_threads: usize,
    ) -> Result<(u64, u64), MemError> {
        if items.is_empty() {
            return Ok((0, 0));
        }
        let max_buf = items.iter().map(|(_, vb, _)| vb.bytes() as usize).max().unwrap_or(0);
        let stage_len = max_buf.clamp(4096, H2D_STAGE_BYTES);
        let mut stage = HostPinnedRegion::alloc_pinned_zeroed(
            Arc::clone(ctx),
            stage_len,
            NumaPolicy::GpuLocal,
            gpu_numa_node,
            None,
        )?;

        let mut total_read_ns: u128 = 0;
        let mut total_h2d_ns: u128 = 0;

        // Partition into small buffers (<= stage_len) that can be batched together in parallel,
        // and large buffers (> stage_len, e.g. large embedding or output projection tables)
        // streamed in 32 MiB chunks.
        let mut batch_copies: Vec<CopyOp> = Vec::new();
        let mut batch_transfers: Vec<(&VramBuffer, u64, usize, usize)> = Vec::new();
        let mut batch_cursor: usize = 0;

        let flush_batch = |batch_copies: &mut Vec<CopyOp>,
                           batch_transfers: &mut Vec<(&VramBuffer, u64, usize, usize)>,
                           batch_cursor: &mut usize,
                           stage: &mut HostPinnedRegion,
                           total_read_ns: &mut u128,
                           total_h2d_ns: &mut u128|
         -> Result<(), MemError> {
            if batch_transfers.is_empty() {
                return Ok(());
            }
            let t_read = Instant::now();
            self.load_into_slice(batch_copies, &mut stage.as_mut_slice()[..*batch_cursor], num_threads)?;
            *total_read_ns += t_read.elapsed().as_nanos();

            let t_h2d = Instant::now();
            let stage_slice = stage.as_slice();
            for &(vbuf, voff, soff, slen) in batch_transfers.iter() {
                vbuf.copy_from_host(voff, &stage_slice[soff..soff + slen])?;
            }
            *total_h2d_ns += t_h2d.elapsed().as_nanos();

            batch_copies.clear();
            batch_transfers.clear();
            *batch_cursor = 0;
            Ok(())
        };

        for (copies, vbuf, vram_base_off) in items {
            let bbytes = usize::try_from(vbuf.bytes())
                .map_err(|_| MemError::Weights("VRAM buffer size exceeds usize".into()))?;
            if bbytes <= stage_len {
                if batch_cursor.checked_add(bbytes).is_none_or(|n| n > stage_len) {
                    flush_batch(
                        &mut batch_copies,
                        &mut batch_transfers,
                        &mut batch_cursor,
                        &mut stage,
                        &mut total_read_ns,
                        &mut total_h2d_ns,
                    )?;
                }
                let soff = batch_cursor;
                for op in copies {
                    let mut shifted = op.clone();
                    shifted.dst_offset = shifted
                        .dst_offset
                        .checked_add(soff as u64)
                        .ok_or_else(|| MemError::Weights("VRAM batch dst_offset overflow".into()))?;
                    batch_copies.push(shifted);
                }
                batch_transfers.push((vbuf, *vram_base_off, soff, bbytes));
                batch_cursor += bbytes;
            } else {
                // Flush pending small batch first, then stream this large buffer in stage_len chunks.
                flush_batch(
                    &mut batch_copies,
                    &mut batch_transfers,
                    &mut batch_cursor,
                    &mut stage,
                    &mut total_read_ns,
                    &mut total_h2d_ns,
                )?;
                for op in copies {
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
                            let take = (total - off).min(stage_len);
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
                            let t_read = Instant::now();
                            self.load_into_slice(
                                std::slice::from_ref(&sub),
                                &mut stage.as_mut_slice()[..take],
                                num_threads,
                            )?;
                            total_read_ns += t_read.elapsed().as_nanos();

                            let t_h2d = Instant::now();
                            vbuf.copy_from_host(dst_vram, &stage.as_slice()[..take])?;
                            total_h2d_ns += t_h2d.elapsed().as_nanos();
                            off += take;
                        }
                    } else {
                        // Strided 2D copy fallback for large non-contiguous tensors.
                        let t_read = Instant::now();
                        let file = self.shard_files.get(op.shard_idx).ok_or_else(|| {
                            MemError::Weights(format!(
                                "VRAM 2D copy shard_idx {} out of bounds (index has {} shards)",
                                op.shard_idx,
                                self.shard_files.len()
                            ))
                        })?;
                        let rb = usize::try_from(op.row_bytes)
                            .map_err(|_| MemError::Weights("VRAM 2D row_bytes exceeds usize".into()))?;
                        let mut row_buf = vec![0u8; rb];
                        for r in 0..op.rows {
                            let src_off = r
                                .checked_mul(op.src_pitch)
                                .and_then(|v| op.src_file_offset.checked_add(v))
                                .ok_or_else(|| MemError::Weights("VRAM 2D src offset overflow".into()))?;
                            let dst_vram = r
                                .checked_mul(op.dst_pitch)
                                .and_then(|v| op.dst_offset.checked_add(v))
                                .and_then(|v| vram_base_off.checked_add(v))
                                .ok_or_else(|| MemError::Weights("VRAM 2D dst offset overflow".into()))?;
                            read_exact_at(file, &mut row_buf, src_off)
                                .map_err(|e| MemError::Weights(format!("pread 2D row: {e}")))?;
                            let t_h2d = Instant::now();
                            vbuf.copy_from_host(dst_vram, &row_buf)?;
                            total_h2d_ns += t_h2d.elapsed().as_nanos();
                        }
                        if let Some(span) = op.rows.checked_mul(op.src_pitch) {
                            fadvise_dontneed(file, op.src_file_offset, span);
                        }
                        total_read_ns += t_read.elapsed().as_nanos();
                    }
                }
            }
        }

        flush_batch(
            &mut batch_copies,
            &mut batch_transfers,
            &mut batch_cursor,
            &mut stage,
            &mut total_read_ns,
            &mut total_h2d_ns,
        )?;

        Ok(((total_read_ns / 1_000_000) as u64, (total_h2d_ns / 1_000_000) as u64))
    }

    /// Streams `copies` into a 4096B-aligned `O_DIRECT` [`NvmeBacking`] file at `out_path`
    /// using a bounded 8 MiB aligned buffer (`pread` + `POSIX_FADV_DONTNEED` -> `O_DIRECT` write)
    /// so materializing large overflowed tables adds <= 8 MiB peak RSS.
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
                stage.as_mut_slice()[..win_disk_len].fill(0);

                let clipped = clip_copies_to_window(copies, win_start, win_end);
                if !clipped.is_empty() {
                    self.load_into_slice(&clipped, &mut stage.as_mut_slice()[..win_disk_len], num_threads)?;
                }

                // SAFETY: `stage` is `align`-aligned with length >= `win_disk_len`, and both
                // `win_start` and `win_disk_len` are multiples of `align`.
                unsafe {
                    engine.write_raw_aligned(&wf, win_start, stage.as_ptr(), win_disk_len)?;
                }
                win_start = win_end;
            }
        }

        NvmeBacking::open_existing(out_path.to_path_buf(), 0, logical_bytes, disk_bytes, align, true)
    }

    /// Loads `copies` directly into a GPU [`VramBuffer`] using a bounded host staging buffer.
    pub fn load_into_vram(
        &self,
        copies: &[CopyOp],
        vram_buf: &VramBuffer,
        vram_base_offset: u64,
        _num_threads: usize,
    ) -> Result<(), MemError> {
        let mut stage = vec![0u8; H2D_STAGE_BYTES.min(16 * 1024 * 1024)];
        for (ci, op) in copies.iter().enumerate() {
            let file = self.shard_files.get(op.shard_idx).ok_or_else(|| {
                MemError::Weights(format!(
                    "copy[{ci}] shard_idx {} out of bounds (index has {} shards)",
                    op.shard_idx,
                    self.shard_files.len()
                ))
            })?;
            if op.rows == 0 || op.row_bytes == 0 {
                continue;
            }
            if op.is_contiguous() {
                let total_u64 = op
                    .checked_total_bytes()
                    .ok_or_else(|| MemError::Weights(format!("copy[{ci}] total_bytes overflow")))?;
                let total = usize::try_from(total_u64)
                    .map_err(|_| MemError::Weights(format!("copy[{ci}] total_bytes exceeds usize")))?;
                let mut off = 0usize;
                while off < total {
                    let take = (total - off).min(stage.len());
                    let src_off = op
                        .src_file_offset
                        .checked_add(off as u64)
                        .ok_or_else(|| MemError::Weights(format!("copy[{ci}] src offset overflow")))?;
                    let dst_off = vram_base_offset
                        .checked_add(op.dst_offset)
                        .and_then(|v| v.checked_add(off as u64))
                        .ok_or_else(|| MemError::Weights(format!("copy[{ci}] dst offset overflow")))?;
                    read_exact_at(file, &mut stage[..take], src_off)
                        .map_err(|e| MemError::Weights(format!("pread into VRAM stage: {e}")))?;
                    fadvise_dontneed(file, src_off, take as u64);
                    vram_buf.copy_from_host(dst_off, &stage[..take])?;
                    off += take;
                }
            } else {
                // Row-strided 2D copy into VRAM
                let rb = usize::try_from(op.row_bytes)
                    .map_err(|_| MemError::Weights(format!("copy[{ci}] row_bytes exceeds usize")))?;
                if rb > stage.len() {
                    stage.resize(rb, 0);
                }
                for r in 0..op.rows {
                    let src_off = r
                        .checked_mul(op.src_pitch)
                        .and_then(|v| op.src_file_offset.checked_add(v))
                        .ok_or_else(|| MemError::Weights(format!("copy[{ci}] 2D src offset overflow")))?;
                    let dst_off = r
                        .checked_mul(op.dst_pitch)
                        .and_then(|v| op.dst_offset.checked_add(v))
                        .and_then(|v| vram_base_offset.checked_add(v))
                        .ok_or_else(|| MemError::Weights(format!("copy[{ci}] 2D dst offset overflow")))?;
                    read_exact_at(file, &mut stage[..rb], src_off)
                        .map_err(|e| MemError::Weights(format!("pread 2D row: {e}")))?;
                    vram_buf.copy_from_host(dst_off, &stage[..rb])?;
                }
                if let Some(span) = op.rows.checked_mul(op.src_pitch) {
                    fadvise_dontneed(file, op.src_file_offset, span);
                }
            }
        }
        Ok(())
    }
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

fn parse_safetensors_dtype(name: &str) -> Option<DType> {
    Some(match name {
        "BF16" => DType::Bf16,
        "F16" => DType::F16,
        "F32" => DType::F32,
        "F8_E4M3" => DType::Fp8E4m3,
        "F8_E5M2" => DType::Fp8E5m2,
        "F8_E8M0" => DType::Fp8E8m0,
        "I8" => DType::I8,
        "U8" => DType::U8,
        "I32" => DType::I32,
        "U32" => DType::U32,
        "I64" => DType::I64,
        "U64" => DType::U64,
        _ => return None,
    })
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
