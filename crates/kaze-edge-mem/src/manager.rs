//! High-level unified [`MemoryManager`] provisioning all 5 physical arena tiers,
//! persistent [`StateRegion`]s (CUDA VMM `vram_vmm` with smart auto-sizing + backing host pools),
//! `--ram-budget` overflow routing, `PinMode` (`PinAfterFill` vs `NaiveHostAlloc`),
//! `reset_mailboxes()`, and pipelined multi-threaded `.kew`/`.safetensors` weight loading.

use crate::arena::{
    HostMappedArena, HostPinnedRegion, MappedRegion, PinMode, RamBudgetLedger, SegmentedFileMmap, VramBuffer,
    VramVmmPool,
};
use crate::cuda_driver::{
    CUdeviceptr, CUevent, CUstream, CudaContext, CudaDriver, CU_EVENT_DISABLE_TIMING, CU_MEMHOSTALLOC_PORTABLE,
};
use crate::kew::{KewReader, KewVramLoadItem};
use crate::numa::{page_size, probe_mem_available_bytes, read_proc_mem_status};
use crate::nvme::{
    restore_region_odirect, spill_region_odirect, AlignedBuf, NvmeBacking, NvmeDirectEngine, NvmeGatherStats,
    SegmentedNvmeBacking,
};
use crate::safetensors::{CopyOp, SafetensorsIndex};
use crate::{MemConfig, MemError};
use kaze_edge_manifest::{
    align_up, buffer_allocation_order_key, compute_layout_with_calib, derive_written_buffers,
    kew_fingerprint_matches_with_context, Arena, ArenaTier, BufferKind, BufferSpec, CalibRole, CallArg, ConstValue,
    EvalEnv, Fill, IoEngine, KewFingerprintContext, KewIndex, Manifest, PinStrategy, StateSpec, VarRole, Verified,
    WorkerArg, WorkerDevice, KEW_ALIGN_BYTES, KEW_INDEX_FILENAME, MAILBOX_CACHE_LINE_BYTES,
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::time::Instant;

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn default_nvme_spill_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KAZE_EDGE_SPILL_DIR") {
        let p = PathBuf::from(dir);
        if std::fs::create_dir_all(&p).is_ok() {
            return p;
        }
    }
    let fallback = std::env::temp_dir().join("kaze-edge-spill");
    let _ = std::fs::create_dir_all(&fallback);
    fallback
}

const AUTO_VRAM_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB headroom for cuBLASLt + CUDA Graph + driver
const MIN_VRAM_SAFETY_BYTES: u64 = 256 * 1024 * 1024;
const PINNED_TRANSFER_BOUNCE_THRESHOLD: usize = 64 * 1024;
const PINNED_TRANSFER_BOUNCE_CHUNK: usize = 2 * 1024 * 1024;

/// Reusable double-buffered pinned host staging pair (`2 × 2 MiB`) accelerating large state
/// D2H/H2D transfers (`DemoteToDram`, `PromoteFromDram`, recurrent checkpoints) without per-call
/// driver pageable-memory pinning or single-threaded kernel page-fault stalls inside `nvidia.ko`.
struct PinnedTransferBounce {
    ctx: Arc<CudaContext>,
    bufs: [*mut u8; 2],
    events: [CUevent; 2],
}

// SAFETY: `PinnedTransferBounce` exclusively owns its pinned host buffers and CUDA events and is
// only accessed behind `MemoryManager::transfer_bounces`'s `Mutex` with the owning `CudaContext`
// bound on the calling thread.
unsafe impl Send for PinnedTransferBounce {}

impl PinnedTransferBounce {
    fn new(ctx: Arc<CudaContext>) -> Result<Self, MemError> {
        let _guard = ctx.make_current_guard()?;
        let drv = ctx.driver();
        let mut bufs: [*mut u8; 2] = [std::ptr::null_mut(); 2];
        for slot in 0..2 {
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc =
                // SAFETY: Context is bound above and `raw` receives a portable pinned allocation.
                unsafe { (drv.cuMemHostAlloc)(&mut raw, PINNED_TRANSFER_BOUNCE_CHUNK, CU_MEMHOSTALLOC_PORTABLE) };
            if let Err(e) = drv.check(rc, "cuMemHostAlloc(state_transfer_bounce)") {
                for &prev in bufs.iter().take(slot) {
                    if !prev.is_null() {
                        // SAFETY: Releases pinned buffer allocated earlier in this loop.
                        unsafe {
                            let _ = (drv.cuMemFreeHost)(prev.cast());
                        }
                    }
                }
                return Err(e);
            }
            bufs[slot] = raw.cast::<u8>();
        }

        let mut events: [CUevent; 2] = [std::ptr::null_mut(); 2];
        for slot in 0..2 {
            let mut ev: CUevent = std::ptr::null_mut();
            let rc =
                // SAFETY: Context is bound above and `ev` receives a fresh CUDA event handle.
                unsafe { (drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING) };
            if let Err(e) = drv.check(rc, "cuEventCreate(state_transfer_bounce)") {
                for &prev_ev in events.iter().take(slot) {
                    if !prev_ev.is_null() {
                        // SAFETY: Destroys event created earlier in this loop.
                        unsafe {
                            let _ = (drv.cuEventDestroy_v2)(prev_ev);
                        }
                    }
                }
                for &p in &bufs {
                    if !p.is_null() {
                        // SAFETY: Releases pinned host buffers allocated above on failure.
                        unsafe {
                            let _ = (drv.cuMemFreeHost)(p.cast());
                        }
                    }
                }
                return Err(e);
            }
            events[slot] = ev;
        }

        Ok(Self { ctx, bufs, events })
    }

    /// Pipelined double-buffered D2H transfer from `[dev_addr, +dst.len())` into `dst`.
    /// Caller MUST have bound `self.ctx` on the current thread and validated `[dev_addr, +dst.len())`.
    fn copy_d2h(&mut self, dev_addr: CUdeviceptr, dst: &mut [u8]) -> Result<(), MemError> {
        if dst.is_empty() {
            return Ok(());
        }
        let drv = self.ctx.driver();
        let chunk = PINNED_TRANSFER_BOUNCE_CHUNK;
        let num_chunks = dst.len().div_ceil(chunk);

        let len0 = dst.len().min(chunk);
        drv.check(
            // SAFETY: Context is bound, `[dev_addr, +len0)` is validated readable device memory, and
            // `self.bufs[0]` is a valid pinned host buffer of `PINNED_TRANSFER_BOUNCE_CHUNK` bytes.
            unsafe { (drv.cuMemcpyDtoHAsync_v2)(self.bufs[0].cast(), dev_addr, len0, std::ptr::null_mut()) },
            "cuMemcpyDtoHAsync_v2(state_bounce)",
        )?;
        if let Err(e) = drv.check(
            // SAFETY: Context is bound and `self.events[0]` is a live CUDA event on this context.
            unsafe { (drv.cuEventRecord)(self.events[0], std::ptr::null_mut()) },
            "cuEventRecord(state_bounce_d2h)",
        ) {
            // SAFETY: Drain in-flight async D2H before releasing `&mut self`.
            unsafe {
                let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
            }
            return Err(e);
        }

        for i in 0..num_chunks {
            let cur = i & 1;
            let cur_off = i * chunk;
            let cur_len = (dst.len() - cur_off).min(chunk);

            if i + 1 < num_chunks {
                let next = (i + 1) & 1;
                let next_off = (i + 1) * chunk;
                let next_len = (dst.len() - next_off).min(chunk);
                let launch_res = drv
                    .check(
                        // SAFETY: Context is bound, `[dev_addr + next_off, +next_len)` is in bounds,
                        // and `self.bufs[next]` is idle because previous `next` chunk finished before this step.
                        unsafe {
                            (drv.cuMemcpyDtoHAsync_v2)(
                                self.bufs[next].cast(),
                                dev_addr + next_off as u64,
                                next_len,
                                std::ptr::null_mut(),
                            )
                        },
                        "cuMemcpyDtoHAsync_v2(state_bounce)",
                    )
                    .and_then(|()| {
                        drv.check(
                            // SAFETY: Context is bound and `self.events[next]` is a live CUDA event.
                            unsafe { (drv.cuEventRecord)(self.events[next], std::ptr::null_mut()) },
                            "cuEventRecord(state_bounce_d2h)",
                        )
                    });
                if let Err(e) = launch_res {
                    // SAFETY: Drain any in-flight async D2H on legacy stream 0 before returning.
                    unsafe {
                        let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
                    }
                    return Err(e);
                }
            }

            if let Err(e) = drv.check(
                // SAFETY: Context is bound and `self.events[cur]` was recorded after `cur`'s D2H.
                unsafe { (drv.cuEventSynchronize)(self.events[cur]) },
                "cuEventSynchronize(state_bounce_d2h)",
            ) {
                // SAFETY: Drain legacy stream 0 so the next chunk's async D2H completes before returning.
                unsafe {
                    let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
                }
                return Err(e);
            }
            // SAFETY: `self.events[cur]` synchronized above, so `self.bufs[cur][..cur_len]` holds
            // completed D2H bytes and is exclusively owned by `&mut self`.
            let src_chunk = unsafe { std::slice::from_raw_parts(self.bufs[cur], cur_len) };
            dst[cur_off..cur_off + cur_len].copy_from_slice(src_chunk);
        }
        Ok(())
    }

    /// Pipelined double-buffered H2D transfer from `src` into `[dev_addr, +src.len())`, finishing
    /// with a legacy stream-0 sync so all writes are visible to non-blocking compute streams.
    /// Caller MUST have bound `self.ctx` on the current thread and validated `[dev_addr, +src.len())`.
    fn copy_h2d(&mut self, dev_addr: CUdeviceptr, src: &[u8]) -> Result<(), MemError> {
        if src.is_empty() {
            return Ok(());
        }
        let drv = self.ctx.driver();
        let chunk = PINNED_TRANSFER_BOUNCE_CHUNK;
        let num_chunks = src.len().div_ceil(chunk);

        for i in 0..num_chunks {
            let cur = i & 1;
            if i >= 2 {
                if let Err(e) = drv.check(
                    // SAFETY: Context is bound and `self.events[cur]` was recorded after the previous
                    // H2D reading `self.bufs[cur]`.
                    unsafe { (drv.cuEventSynchronize)(self.events[cur]) },
                    "cuEventSynchronize(state_bounce_h2d)",
                ) {
                    // SAFETY: Drain legacy stream 0 before returning so `self.bufs` remain idle.
                    unsafe {
                        let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
                    }
                    return Err(e);
                }
            }
            let cur_off = i * chunk;
            let cur_len = (src.len() - cur_off).min(chunk);
            // SAFETY: `self.bufs[cur]` is idle (`i < 2` or `events[cur]` synced above) and has
            // capacity `PINNED_TRANSFER_BOUNCE_CHUNK >= cur_len`.
            let dst_chunk = unsafe { std::slice::from_raw_parts_mut(self.bufs[cur], cur_len) };
            dst_chunk.copy_from_slice(&src[cur_off..cur_off + cur_len]);

            let launch_res = drv
                .check(
                    // SAFETY: Context is bound, `[dev_addr + cur_off, +cur_len)` is validated
                    // writable device memory, and `self.bufs[cur][..cur_len]` is valid pinned memory.
                    unsafe {
                        (drv.cuMemcpyHtoDAsync_v2)(
                            dev_addr + cur_off as u64,
                            self.bufs[cur].cast(),
                            cur_len,
                            std::ptr::null_mut(),
                        )
                    },
                    "cuMemcpyHtoDAsync_v2(state_bounce)",
                )
                .and_then(|()| {
                    drv.check(
                        // SAFETY: Context is bound and `self.events[cur]` is a live CUDA event.
                        unsafe { (drv.cuEventRecord)(self.events[cur], std::ptr::null_mut()) },
                        "cuEventRecord(state_bounce_h2d)",
                    )
                });
            if let Err(e) = launch_res {
                // SAFETY: Drain legacy stream 0 before returning so `self.bufs` remain idle.
                unsafe {
                    let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
                }
                return Err(e);
            }
        }

        // Synchronize legacy stream 0 so all H2D copies finish before `self.bufs` are reused or
        // non-blocking compute streams read the destination device memory.
        drv.check(
            // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(state_bounce_h2d)",
        )
    }
}

impl Drop for PinnedTransferBounce {
    fn drop(&mut self) {
        let _guard = self.ctx.make_current_guard();
        let drv = self.ctx.driver();
        for &ev in &self.events {
            if !ev.is_null() {
                // SAFETY: `ev` was created by `cuEventCreate` on `self.ctx` and is destroyed once.
                unsafe {
                    let _ = (drv.cuEventDestroy_v2)(ev);
                }
            }
        }
        for &p in &self.bufs {
            if !p.is_null() {
                // SAFETY: `p` was allocated by `cuMemHostAlloc` and is freed once on drop.
                unsafe {
                    let _ = (drv.cuMemFreeHost)(p.cast());
                }
            }
        }
    }
}

fn required_mmap_align(bspec: &BufferSpec) -> u64 {
    let elem = bspec.dtype.byte_width_if_whole().unwrap_or(1).max(1);
    bspec.align.unwrap_or(elem).max(elem)
}

fn effective_mmap_align(file_offset: u64) -> u64 {
    let ps = page_size() as u64;
    if file_offset == 0 {
        ps
    } else {
        (file_offset & file_offset.wrapping_neg()).min(ps)
    }
}

/// Filter selecting which bound buffers are loaded by [`MemoryManager::load_weights_hybrid_filtered`].
#[derive(Debug, Clone, Copy)]
pub enum WeightLoadFilter<'a> {
    /// Load all bound `Weight` and `Source` buffers (default).
    All,
    /// Load every bound buffer EXCEPT those named in the set (Phase 1 of staged derive loading).
    Exclude(&'a BTreeSet<String>),
    /// Load ONLY the bound buffers named in the set (Phase 2 of staged derive loading).
    Only(&'a BTreeSet<String>),
}

impl WeightLoadFilter<'_> {
    #[inline]
    pub fn includes(&self, name: &str) -> bool {
        match self {
            WeightLoadFilter::All => true,
            WeightLoadFilter::Exclude(excluded) => !excluded.contains(name),
            WeightLoadFilter::Only(included) => included.contains(name),
        }
    }
}

/// Statically identifies `PinStrategy::PinAfterFill` `host_pinned` `BufferKind::Weight` buffers
/// that can be safely deferred until AFTER `derive: true` programs finish and
/// [`MemoryManager::release_source_buffers`] frees `BufferKind::Source` allocations.
///
/// Deferring independent large host weights avoids overlapping transient `Source` buffers with
/// resident host weights in peak host RSS (`VmHWM`). Returns an empty set whenever:
/// - the manifest has no `derive: true` program,
/// - the manifest has no `host_pinned` `BufferKind::Source` buffer to reclaim, or
/// - any `derive: true` program writes to a resident worker's `watch.buf` doorbell.
pub fn plan_staged_derive_deferred_weights(manifest: &Manifest) -> BTreeSet<String> {
    let has_derive = manifest.programs.values().any(|p| p.derive);
    if !has_derive {
        return BTreeSet::new();
    }
    let has_host_source = manifest.buffers.values().any(|bspec| {
        bspec.kind == BufferKind::Source && matches!(manifest.arenas.get(&bspec.arena), Some(Arena::HostPinned { .. }))
    });
    if !has_host_source {
        return BTreeSet::new();
    }

    let mut derive_touched: BTreeSet<&str> = BTreeSet::new();
    for prog in manifest.programs.values().filter(|p| p.derive) {
        for call in &prog.calls {
            for arg in &call.args {
                if let CallArg::Buf { buf, .. } = arg {
                    derive_touched.insert(buf.as_str());
                }
            }
        }
    }
    // Fail safe to standard single-phase loading if any `derive` program interacts with a resident worker.
    if manifest.programs.values().any(|p| p.derive && !p.active_workers.is_empty()) {
        return BTreeSet::new();
    }
    for wspec in manifest.workers.values() {
        if derive_touched.contains(wspec.watch.buf.as_str()) {
            return BTreeSet::new();
        }
    }

    let mut deferred = BTreeSet::new();
    for (bname, bspec) in &manifest.buffers {
        if bspec.kind != BufferKind::Weight || bspec.bind.is_empty() || derive_touched.contains(bname.as_str()) {
            continue;
        }
        if matches!(
            manifest.arenas.get(&bspec.arena),
            Some(Arena::HostPinned { pin_strategy: PinStrategy::PinAfterFill, .. })
        ) {
            deferred.insert(bname.clone());
        }
    }
    deferred
}

/// Returns the set of bound read-only `BufferKind::Weight` buffers accessed EXCLUSIVELY as
/// `args[0]` (`src`) of `workers(device="nvme", op="extern:nvme_gather_fixed")`.
///
/// Such buffers never expose a contiguous raw pointer to any GPU program or CPU/DMA worker, so
/// multi-tensor / multi-shard tables can be backed directly by zero-copy [`SegmentedFileMmap`]
/// (in `pin_strategy: "none"` RAM mode) or zero-copy [`SegmentedNvmeBacking`] (in `nvme_direct`
/// / `--ram-budget` overflow mode) without anonymous RSS allocation or startup temp-file copies.
pub(crate) fn gather_only_weight_buffers(manifest: &Manifest, derive_written: &BTreeSet<String>) -> BTreeSet<String> {
    let mut forbidden: BTreeSet<&str> = BTreeSet::new();
    for prog in manifest.programs.values() {
        for call in &prog.calls {
            for arg in &call.args {
                if let CallArg::Buf { buf, .. } = arg {
                    forbidden.insert(buf.as_str());
                }
            }
        }
    }
    let mut gather_src_candidates: BTreeSet<&str> = BTreeSet::new();
    for wspec in manifest.workers.values() {
        forbidden.insert(wspec.watch.buf.as_str());
        forbidden.insert(wspec.signal.buf.as_str());
        for w in &wspec.writes {
            forbidden.insert(w.as_str());
        }
        let is_nvme_gather = wspec.device == WorkerDevice::Nvme && wspec.op == "extern:nvme_gather_fixed";
        if !is_nvme_gather {
            for r in &wspec.reads {
                forbidden.insert(r.as_str());
            }
            for arg in &wspec.args {
                if let WorkerArg::Call(CallArg::Buf { buf, .. }) = arg {
                    forbidden.insert(buf.as_str());
                }
            }
        } else {
            let mut src_name: Option<&str> = None;
            for (idx, arg) in wspec.args.iter().enumerate() {
                if let WorkerArg::Call(CallArg::Buf { buf, .. }) = arg {
                    if idx == 0 {
                        src_name = Some(buf.as_str());
                        gather_src_candidates.insert(buf.as_str());
                    } else {
                        forbidden.insert(buf.as_str());
                    }
                }
            }
            for r in &wspec.reads {
                if Some(r.as_str()) != src_name {
                    forbidden.insert(r.as_str());
                }
            }
        }
    }
    let mut out = BTreeSet::new();
    for bname in gather_src_candidates {
        if forbidden.contains(bname) || derive_written.contains(bname) {
            continue;
        }
        if let Some(bspec) = manifest.buffers.get(bname) {
            if bspec.kind == BufferKind::Weight && !bspec.bind.is_empty() {
                out.insert(bname.to_string());
            }
        }
    }
    out
}

fn is_file_mmap_eligible(
    bname: &str,
    bspec: &BufferSpec,
    allow_pin: bool,
    derive_written: &BTreeSet<String>,
    gather_only: &BTreeSet<String>,
) -> bool {
    !allow_pin
        && bspec.kind == BufferKind::Weight
        && !derive_written.contains(bname)
        && (required_mmap_align(bspec) <= page_size() as u64 || gather_only.contains(bname))
}

#[inline]
fn align_down(value: u64, align: u64) -> u64 {
    if align == 0 || !align.is_power_of_two() {
        return value;
    }
    value & !(align - 1)
}

/// Computes `(reserve_bytes, initial_bytes, vmm_chunk)` for a `BytePool` state in Pass B
/// (extracted for deterministic pure-CPU unit testing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_byte_pool_vmm(
    min_bytes: u64,
    upper_bytes: u64,
    manifest_chunk: u64,
    gran: u64,
    total_vram_aligned: u64,
    free_vram: u64,
    num_byte_pools: u64,
    pass_a_vmm_active_bytes: u64,
    source_vram_bytes: u64,
    expert_cache_cap_bytes: Option<u64>,
) -> (u64, u64, u64) {
    let gran = gran.max(1);
    let manifest_chunk = align_up(manifest_chunk.max(gran), gran).unwrap_or(gran);
    let aligned_min = align_up(min_bytes, gran).unwrap_or(min_bytes);
    let va_cap = upper_bytes.min(total_vram_aligned);
    let elastic_headroom = pass_a_vmm_active_bytes.saturating_add(source_vram_bytes);

    if let Some(cap) = expert_cache_cap_bytes {
        let aligned_cap = align_up(cap.max(gran), gran).unwrap_or(cap);
        let vmm_chunk = if aligned_cap >= manifest_chunk { manifest_chunk } else { gran };
        let res = aligned_cap.saturating_add(elastic_headroom).min(va_cap).max(aligned_cap).max(aligned_min);
        (res, aligned_cap, vmm_chunk)
    } else {
        // Always auto-size from remaining free GPU VRAM minus safe headroom when no explicit
        // cap is given (removing the 64 MiB `min_bytes` threshold cliff), bounded by `upper_bytes`.
        let per_pool_free = free_vram / num_byte_pools.max(1);
        let safe_max = align_down(per_pool_free.saturating_sub(MIN_VRAM_SAFETY_BYTES), gran);
        let target_avail = align_down(per_pool_free.saturating_sub(AUTO_VRAM_HEADROOM_BYTES), gran);
        let mut init = target_avail.min(upper_bytes);
        if init < min_bytes && safe_max >= min_bytes {
            init = aligned_min;
        } else if init > safe_max {
            init = safe_max;
        }
        let init = init.max(gran);
        let vmm_chunk = if init >= manifest_chunk { manifest_chunk } else { gran };
        // Align auto-sized `init` down to `vmm_chunk` when not pinned to an explicit `upper_bytes`
        // or `min_bytes`, preventing trailing sub-chunk fragmentation and aligning with `ElasticVmmLedger`.
        let init = if init >= vmm_chunk && init != upper_bytes && init != aligned_min {
            align_down(init, vmm_chunk).max(vmm_chunk)
        } else {
            init
        };
        let res = init.saturating_add(elastic_headroom).min(va_cap).max(init).max(aligned_min);
        (res, init, vmm_chunk)
    }
}

/// Peeks `primary_dir` (and optional `kew_cache`) for a `.kew/index.json` whose
/// `derive_completed == true`, whose model and fingerprint match `verified` under `kew_ctx`, and
/// that contains every `derive`-written weight buffer.
///
/// Returns `Ok(true)` only when it is safe to pass `AllocateOptions { skip_source_buffers: true }`
/// before allocating arenas; [`MemoryManager::load_weights_hybrid`] still re-validates fail-closed.
pub fn peek_kew_derive_completed(
    verified: &Verified,
    primary_dir: Option<&Path>,
    kew_cache: Option<&Path>,
    kew_ctx: &KewFingerprintContext<'_>,
) -> Result<bool, MemError> {
    let candidate_dir = match primary_dir {
        Some(p) if p.join(KEW_INDEX_FILENAME).is_file() => Some(p),
        _ => kew_cache.filter(|p| p.join(KEW_INDEX_FILENAME).is_file()),
    };
    let Some(kew_dir) = candidate_dir else {
        return Ok(false);
    };
    let Ok(idx) = KewIndex::from_file(&kew_dir.join(KEW_INDEX_FILENAME)) else {
        return Ok(false);
    };
    if !idx.derive_completed {
        return Ok(false);
    }
    let manifest = verified.manifest();
    if idx.model != manifest.model {
        return Ok(false);
    }
    if kew_fingerprint_matches_with_context(&idx, manifest, kew_ctx).is_err() {
        return Ok(false);
    }
    for dw in derive_written_buffers(manifest) {
        if manifest.buffers.get(&dw).is_some_and(|b| b.kind == BufferKind::Weight) && !idx.buffers.contains_key(&dw) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Resolved runtime addresses and metadata for a single manifest buffer.
///
/// - `vram_static`: `host_ptr = None`, `dev_ptr = CUdeviceptr`
/// - `host_pinned`: `host_ptr = Some(*mut u8)`, `dev_ptr = CUdeviceptr` (populated once pinned)
/// - `host_mapped`: `host_ptr = Some(*mut u8)`, `dev_ptr = CUdeviceptr` (64B isolated mailbox)
/// - `nvme_direct` (or `--ram-budget` overflow): `host_ptr = None`, `dev_ptr = 0`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferAddr {
    pub host_ptr: Option<*mut u8>,
    pub dev_ptr: u64,
    pub bytes: u64,
    pub tier: ArenaTier,
    pub align: u64,
    pub reset_before_exec: Option<u64>,
}

// SAFETY: `BufferAddr` holds raw host/device pointers owned by `MemoryManager`; callers
// synchronize cross-thread mutations via manifest memory/fence contracts.
unsafe impl Send for BufferAddr {}
// SAFETY: Shared read access to address metadata does not mutate pointed-to allocations.
unsafe impl Sync for BufferAddr {}

impl BufferAddr {
    /// Returns this buffer as a [`MappedRegion`] if it exposes both `host_ptr` and `dev_ptr`.
    pub fn as_mapped(&self) -> Option<MappedRegion> {
        let hp = self.host_ptr?;
        if self.dev_ptr == 0 {
            return None;
        }
        Some(MappedRegion { host_ptr: hp as usize, dev_ptr: self.dev_ptr, bytes: self.bytes as usize })
    }
}

/// Resolved runtime addresses and live elastic capacity for a persistent manifest state
/// (`paged_tokens`, `per_seq`, `byte_pool`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateRegion {
    pub base_dev_ptr: u64,
    pub reserved_bytes: u64,
    pub active_bytes: u64,
    pub backing_host_ptr: Option<*mut u8>,
    pub backing_dev_ptr: u64,
    /// Exact logical byte length of the allocated `host_backing` pool (`0` if no host backing).
    /// Remains constant across elastic VMM `grow_to`/`shrink_tail_to` resizes so callers never
    /// read or zero past the host backing allocation.
    pub backing_bytes: u64,
}

// SAFETY: `StateRegion` carries opaque GPU VA and host backing pointers owned by `MemoryManager`.
unsafe impl Send for StateRegion {}
// SAFETY: Sharing immutable `StateRegion` metadata across threads is safe.
unsafe impl Sync for StateRegion {}

/// Extended allocation options for [`MemoryManager::allocate_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AllocateOptions {
    pub pin_mode: PinMode,
    /// When `true`, skips allocating all `BufferKind::Source` buffers (for post-`derive` `.kew`
    /// caches detected via [`peek_kew_derive_completed`] so dead `Source` buffers neither cause
    /// phantom OOMs nor strand `BytePool` VRAM).
    pub skip_source_buffers: bool,
    /// Optional explicit unified memory budget (in bytes) for UMA mode.
    ///
    /// When `None` and the primary GPU is integrated (`CudaContext::is_integrated()`), auto-derived
    /// from `probe_mem_available_bytes().saturating_sub(headroom)`. Setting `Some(bytes)` activates
    /// unified UMA ledger accounting and `uma_fold` arena folding deterministically even on discrete GPUs.
    pub uma_unified_budget_bytes: Option<u64>,
    /// Optional logical-to-physical CUDA device ordinal mapping.
    ///
    /// When empty (default), single-GPU manifests map logical device `0 -> gpu_index` and
    /// multi-GPU manifests use identity mapping (`dev -> dev`). When non-empty, logical
    /// `Arena::device` `i` maps to physical CUDA device `gpu_ordinals[i]`, failing closed if
    /// `i >= gpu_ordinals.len()` or `gpu_ordinals[i] >= device_count`.
    pub gpu_ordinals: Vec<u32>,
}

/// Typed physical memory accounting breakdown across GPU and host backing categories.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierBytesBreakdown {
    /// Static GPU VRAM allocations (`vram_static` buffers + `StateBacking::Static` states).
    pub vram_static: u64,
    /// Physically mapped elastic CUDA VMM bytes (`StateBacking::Vmm` states only).
    pub vram_vmm: u64,
    /// CUDA-pinned host memory (`cuMemHostRegister_v2`/`cuMemHostAlloc`, including pinned `OwnedState.host_backing`).
    pub host_pinned: u64,
    /// Writable anonymous unpinned host memory (including deferred `PinAfterFill` buffers prior to
    /// pinning, `PinStrategy::None` anonymous buffers, and unpinned `OwnedState.host_backing`).
    pub host_unpinned_anon: u64,
    /// Read-only file-backed `mmap(PROT_READ)` weight mappings (kernel page-cache reclaimable).
    pub host_file_mmap: u64,
    /// Coherent 64B-isolated `host_mapped` mailbox arenas.
    pub host_mapped: u64,
}

impl TierBytesBreakdown {
    /// Total non-file-backed host allocations (`host_pinned + host_unpinned_anon + host_mapped`).
    pub fn total_host_anon_bytes(&self) -> u64 {
        self.host_pinned.saturating_add(self.host_unpinned_anon).saturating_add(self.host_mapped)
    }
}

/// Options controlling weight loading (`PinMode`, page-cache pre-eviction, thread count).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadOptions {
    pub pin_mode: PinMode,
    /// If `true`, evicts all `.safetensors` shards from OS page cache via
    /// `POSIX_FADV_DONTNEED` right before timing the cold load.
    pub pre_evict_page_cache: bool,
    /// Override worker I/O thread count (`None` = auto up to 16).
    pub num_threads: Option<usize>,
}

/// Structured telemetry returned by [`MemoryManager::load_weights`] /
/// [`MemoryManager::load_weights_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightLoadStats {
    pub format: &'static str,
    pub pin_mode: PinMode,
    pub buffers_loaded: usize,
    pub read_ms: u64,
    pub pin_ms: u64,
    pub h2d_ms: u64,
    pub total_ms: u64,
    pub vram_static_bytes: u64,
    pub vram_vmm_bytes: u64,
    pub host_pinned_bytes: u64,
    pub host_mapped_bytes: u64,
    pub vram_bytes_loaded: u64,
    pub host_pinned_bytes_loaded: u64,
    pub nvme_overflow_buffers: usize,
    /// Number of buffers satisfied directly from a `.kew` cache (`0` for pure `.safetensors`).
    pub kew_buffers_loaded: usize,
    /// `true` when loaded from a post-`derive` `.kew` cache so callers may skip `derive: true` programs.
    pub derive_already_completed: bool,
    pub rss_bytes: u64,
    pub peak_rss_bytes: u64,
}

enum StateBacking {
    Vmm(VramVmmPool),
    Static(VramBuffer),
}

#[derive(Debug, Clone, Copy)]
struct BytePoolMeta {
    upper_bytes: u64,
    explicit_cap_bytes: Option<u64>,
    is_transient: bool,
}

#[derive(Debug, Clone, Copy)]
enum StateGeometry {
    PagedTokens { page_bytes: u64 },
    PerSeq { bytes_per_seq: u64 },
    BytePool,
}

/// Cloneable lock-free handle for zero-double-buffer `O_DIRECT` spill/restore of a state's
/// `host_pinned` backing pool, allowing callers (e.g. `SharedExec`) to drop global `MemoryManager`
/// locks before performing blocking disk I/O while keeping the backing mapping safely pinned.
#[derive(Clone)]
pub struct StateBackingOdirectHandle {
    engine: Arc<NvmeDirectEngine>,
    backing: Arc<RwLock<HostPinnedRegion>>,
    cap_bytes: u64,
}

impl StateBackingOdirectHandle {
    /// Total logical byte capacity of the underlying `host_pinned` state backing pool.
    pub fn cap_bytes(&self) -> u64 {
        self.cap_bytes
    }

    /// Zero-double-buffer `O_DIRECT` spill of `[byte_offset, byte_offset + logical_bytes)` to `path`.
    pub fn spill_slice(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, MemError> {
        if byte_offset.checked_add(logical_bytes).is_none_or(|e| e > self.cap_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "spill slice [{byte_offset}, +{logical_bytes}) exceeds state `{state_name}` backing ({} B)",
                self.cap_bytes
            )));
        }
        let hreg = self.backing.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Bounds check above verifies `[byte_offset, +logical_bytes) <= cap_bytes`, and
        // holding the read guard prevents concurrent mutation or drop of `hreg`.
        unsafe { spill_region_odirect(&self.engine, path, hreg.host_ptr().add(byte_offset as usize), logical_bytes) }
    }

    /// Zero-double-buffer `O_DIRECT` restore from `path` directly into `[byte_offset, +logical_bytes)`.
    pub fn restore_slice(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, MemError> {
        if byte_offset.checked_add(logical_bytes).is_none_or(|e| e > self.cap_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "restore slice [{byte_offset}, +{logical_bytes}) exceeds state `{state_name}` backing ({} B)",
                self.cap_bytes
            )));
        }
        let hreg = self.backing.write().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Bounds check above verifies `[byte_offset, +logical_bytes) <= cap_bytes`, and
        // holding the write guard grants exclusive mutable access to `hreg`'s host memory.
        unsafe { restore_region_odirect(&self.engine, path, hreg.host_ptr().add(byte_offset as usize), logical_bytes) }
    }
}

struct OwnedState {
    region: StateRegion,
    device: u32,
    min_bytes: u64,
    geometry: StateGeometry,
    primary: StateBacking,
    host_backing: Option<Arc<RwLock<HostPinnedRegion>>>,
    /// Lock-free cached metadata for `host_backing` so accounting queries (`tier_bytes_breakdown`,
    /// `uma_unified_used_bytes`) never block behind concurrent `O_DIRECT` `host_backing.write()`.
    host_backing_logical_bytes: u64,
    host_backing_readonly: bool,
    host_backing_pinned: AtomicBool,
    byte_pool_meta: Option<BytePoolMeta>,
}

struct AllocatedBuffers {
    vram_buffers: BTreeMap<String, VramBuffer>,
    buffer_devices: BTreeMap<String, u32>,
    host_pinned_buffers: BTreeMap<String, HostPinnedRegion>,
    host_mapped_arenas: BTreeMap<String, HostMappedArena>,
    host_mapped_buffer_arenas: BTreeMap<String, String>,
    nvme_engines: BTreeMap<String, Arc<NvmeDirectEngine>>,
    nvme_buffer_arenas: BTreeMap<String, String>,
    buffers: BTreeMap<String, BufferAddr>,
    source_buffers: BTreeSet<String>,
    overflowed_buffers: BTreeSet<String>,
    deferred_budget_buffers: BTreeSet<String>,
    deferred_overflow_arenas: BTreeMap<String, String>,
    alloc_pin_ms: u64,
}

/// Computes total physical + reserved-unfaulted unified memory bytes across all tiers during provisioning.
fn allocated_uma_used_bytes(allocated: &AllocatedBuffers, states: &BTreeMap<String, OwnedState>) -> u64 {
    let mut total = 0u64;
    for vbuf in allocated.vram_buffers.values() {
        total = total.saturating_add(vbuf.bytes());
    }
    for (bname, hreg) in &allocated.host_pinned_buffers {
        if !hreg.is_readonly() && !allocated.deferred_budget_buffers.contains(bname) {
            total = total.saturating_add(hreg.logical_bytes() as u64);
        }
    }
    for arena in allocated.host_mapped_arenas.values() {
        total = total.saturating_add(arena.capacity_bytes() as u64);
    }
    for os in states.values() {
        total = total.saturating_add(os.region.active_bytes);
        if os.host_backing.is_some() && !os.host_backing_readonly {
            total = total.saturating_add(os.host_backing_logical_bytes);
        }
    }
    total
}

/// Computes reserved-but-unfaulted anonymous `host_pinned` bytes (such as `Pin-After-Fill` buffers
/// prior to weight loading) that `cuMemGetInfo_v2` cannot yet observe on UMA systems.
fn allocated_unfaulted_host_pinned_bytes(allocated: &AllocatedBuffers, states: &BTreeMap<String, OwnedState>) -> u64 {
    let mut total = 0u64;
    for (bname, hreg) in &allocated.host_pinned_buffers {
        if !hreg.is_pinned() && !hreg.is_readonly() && !allocated.deferred_budget_buffers.contains(bname) {
            total = total.saturating_add(hreg.logical_bytes() as u64);
        }
    }
    for os in states.values() {
        if os.host_backing.is_some() && !os.host_backing_pinned.load(Ordering::Acquire) && !os.host_backing_readonly {
            total = total.saturating_add(os.host_backing_logical_bytes);
        }
    }
    total
}

fn check_uma_budget(uma_unified_budget: Option<u64>, used: u64, requested: u64) -> Result<(), MemError> {
    if let Some(cap) = uma_unified_budget {
        if used.checked_add(requested).is_none_or(|next| next > cap) {
            return Err(MemError::RamBudgetExceeded {
                requested_bytes: requested,
                remaining_bytes: cap.saturating_sub(used),
            });
        }
    }
    Ok(())
}

/// Maximum concurrent CUDA host registration workers used by [`PinThreadGuard`].
const MAX_PIN_WORKERS: usize = 4;

/// Threshold separating large `host_pinned` buffers (read individually across all I/O threads so
/// background pinning begins immediately) from small buffers (batched across one parallel scope).
const SMALL_HOST_BUFFER_BATCH_THRESHOLD: u64 = 16 * 1024 * 1024;

type PinThreadOutput = (Vec<(String, u64, u64)>, Option<MemError>);

/// RAII join guard for the background `Pin-After-Fill` CUDA registration worker pool.
///
/// Guarantees that even on panic unwind inside `.safetensors`, `.kew`, or eager host/VRAM loading,
/// `pin_tx` is dropped, every worker thread is joined, and every region already registered via
/// `cuMemHostRegister_v2` is marked via `mark_externally_pinned` BEFORE `MemoryManager`
/// (and `host_pinned_buffers`) can ever drop and `munmap`.
struct PinThreadGuard<'a> {
    host_pinned_buffers: &'a mut BTreeMap<String, HostPinnedRegion>,
    buffers: &'a mut BTreeMap<String, BufferAddr>,
    pin_tx: Option<mpsc::Sender<(String, usize, usize)>>,
    abort_flag: Arc<AtomicBool>,
    pin_threads: Vec<std::thread::JoinHandle<PinThreadOutput>>,
}

impl<'a> PinThreadGuard<'a> {
    fn spawn(
        host_pinned_buffers: &'a mut BTreeMap<String, HostPinnedRegion>,
        buffers: &'a mut BTreeMap<String, BufferAddr>,
        ctx: &Arc<CudaContext>,
        num_workers: usize,
    ) -> Self {
        let abort_flag = Arc::new(AtomicBool::new(false));
        let workers = num_workers.min(MAX_PIN_WORKERS);
        if workers == 0 {
            return Self { host_pinned_buffers, buffers, pin_tx: None, abort_flag, pin_threads: Vec::new() };
        }
        let (pin_tx, pin_rx) = mpsc::channel::<(String, usize, usize)>();
        let shared_rx = Arc::new(Mutex::new(pin_rx));
        let mut pin_threads = Vec::with_capacity(workers);
        // Always return all buffers registered so far alongside any error so callers mark every
        // successful `cuMemHostRegister_v2` before `MemoryManager::drop` unmaps regions.
        for _ in 0..workers {
            let pin_ctx = Arc::clone(ctx);
            let rx_clone = Arc::clone(&shared_rx);
            let abort_clone = Arc::clone(&abort_flag);
            pin_threads.push(std::thread::spawn(move || -> PinThreadOutput {
                let mut results = Vec::new();
                loop {
                    if abort_clone.load(Ordering::Relaxed) {
                        break;
                    }
                    let next_item = {
                        let Ok(guard) = rx_clone.lock() else {
                            break;
                        };
                        guard.recv().ok()
                    };
                    let Some((name, ptr_addr, mapped_len)) = next_item else {
                        break;
                    };
                    if abort_clone.load(Ordering::Relaxed) {
                        break;
                    }
                    let tp = Instant::now();
                    match HostPinnedRegion::register_raw_range(&pin_ctx, ptr_addr as *mut u8, mapped_len) {
                        Ok(dev_ptr) => {
                            let elapsed = tp.elapsed().as_millis() as u64;
                            results.push((name, dev_ptr, elapsed));
                        }
                        Err(e) => {
                            abort_clone.store(true, Ordering::Relaxed);
                            return (results, Some(e));
                        }
                    }
                }
                (results, None)
            }));
        }
        Self { host_pinned_buffers, buffers, pin_tx: Some(pin_tx), abort_flag, pin_threads }
    }

    fn send(&self, item: (String, usize, usize)) -> bool {
        if self.abort_flag.load(Ordering::Relaxed) {
            return false;
        }
        self.pin_tx.as_ref().is_some_and(|tx| tx.send(item).is_ok())
    }

    fn close_channel(&mut self) {
        drop(self.pin_tx.take());
    }

    fn finish_inner(&mut self) -> (u64, Option<MemError>) {
        drop(self.pin_tx.take());
        let handles = std::mem::take(&mut self.pin_threads);
        if handles.is_empty() {
            return (0, None);
        }
        let mut pin_ms = 0u64;
        let mut first_err: Option<MemError> = None;
        for handle in handles {
            let (pin_results, worker_err) = match handle.join() {
                Ok(pair) => pair,
                Err(_) => (Vec::new(), Some(MemError::Weights("background CUDA pin thread panicked".into()))),
            };
            let mut worker_ms = 0u64;
            for (name, dev_ptr, ms) in pin_results {
                worker_ms = worker_ms.saturating_add(ms);
                if let Some(hreg) = self.host_pinned_buffers.get_mut(&name) {
                    hreg.mark_externally_pinned(dev_ptr);
                }
                if let Some(addr) = self.buffers.get_mut(&name) {
                    addr.dev_ptr = dev_ptr;
                }
            }
            pin_ms = pin_ms.max(worker_ms);
            if first_err.is_none() && worker_err.is_some() {
                first_err = worker_err;
            }
        }
        (pin_ms, first_err)
    }

    fn finish(mut self) -> (u64, Option<MemError>) {
        self.finish_inner()
    }
}

impl Drop for PinThreadGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finish_inner();
    }
}

/// Cloneable lock-free handle to an NVMe/file-backed gather source, allowing concurrent callers
/// (such as `SharedExec::nvme_gather_fixed`) to drop their `RwLock` BEFORE executing blocking
/// `O_DIRECT` I/O.
#[derive(Clone)]
pub enum NvmeGatherHandle {
    Direct { engine: Arc<NvmeDirectEngine>, backing: Arc<NvmeBacking> },
    SegmentedDirect { engine: Arc<NvmeDirectEngine>, backing: Arc<SegmentedNvmeBacking> },
    SegmentedMmap { mmap: Arc<SegmentedFileMmap> },
}

impl NvmeGatherHandle {
    /// Executes `extern:nvme_gather_fixed` directly against the cloned handle without holding
    /// any `MemoryManager` lock.
    ///
    /// # Safety
    /// `[dst_host_ptr, dst_host_ptr + byte_offsets.len() * row_bytes)` must be valid writable memory.
    pub unsafe fn gather_fixed(
        &self,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, MemError> {
        match self {
            Self::Direct { engine, backing } => {
                // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` bytes.
                unsafe { engine.gather_fixed(backing, byte_offsets, row_bytes, dst_host_ptr, cancel) }
            }
            Self::SegmentedDirect { engine, backing } => {
                // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` bytes.
                unsafe { engine.gather_fixed_segmented(backing, byte_offsets, row_bytes, dst_host_ptr, cancel) }
            }
            Self::SegmentedMmap { mmap } => {
                // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` bytes.
                unsafe { mmap.gather_fixed(byte_offsets, row_bytes, dst_host_ptr, cancel) }
            }
        }
    }
}

/// RAII guard guaranteeing legacy stream 0 (`null`) is synchronized even on early `?` error
/// or panic unwind during multi-op D2D/H2D state copies, preventing use-after-free or torn
/// GPU copies while a caller's context guard is still active.
struct Stream0SyncGuard<'a> {
    drv: &'a CudaDriver,
    pending: bool,
}

impl<'a> Stream0SyncGuard<'a> {
    fn new(drv: &'a CudaDriver) -> Self {
        Self { drv, pending: false }
    }

    fn mark_pending(&mut self) {
        self.pending = true;
    }

    fn clear_pending(&mut self) {
        self.pending = false;
    }

    fn sync_now(&mut self, op: &'static str) -> Result<(), MemError> {
        if !self.pending {
            return Ok(());
        }
        self.pending = false;
        // SAFETY: Caller's CUDA context is bound and `null_mut()` denotes legacy stream 0.
        self.drv.check(unsafe { (self.drv.cuStreamSynchronize)(std::ptr::null_mut()) }, op)
    }
}

impl Drop for Stream0SyncGuard<'_> {
    fn drop(&mut self) {
        if self.pending {
            // SAFETY: Declared after `_ctx_guard`, so the owning CUDA context is still bound on
            // this thread while draining legacy stream 0 on early error / unwind.
            unsafe {
                let _ = (self.drv.cuStreamSynchronize)(std::ptr::null_mut());
            }
            self.pending = false;
        }
    }
}

/// Complete five-tier physical memory manager for a verified `kaze-edge` manifest.
pub struct MemoryManager {
    mem_config: MemConfig,
    pin_mode: PinMode,
    vmm_granularity_bytes: u64,
    /// Cumulative pinning/allocation time paid during allocation
    /// (e.g. `cuMemHostAlloc` cost in `PinMode::NaiveHostAlloc`).
    alloc_pin_ms: u64,
    /// Monotonic counter bumped on every pointer- or mapping-changing mutation (lazy pinning,
    /// source release, read-only file mmap transitions, overflow reallocation) so execution
    /// engines reliably invalidate captured CUDA Graphs when pointers change.
    layout_epoch: AtomicU64,
    resolved_calib: BTreeMap<String, ConstValue>,
    source_buffers_skipped: bool,
    uma_active: bool,
    uma_unified_budget: Option<u64>,
    budget: Arc<RamBudgetLedger>,

    // Arena backing ownership: Rust drops struct fields in top-to-bottom declaration order,
    // so every GPU/host/NVMe allocation drops BEFORE `device_contexts` and `ctx` (and each CUDA
    // allocation also holds its own `Arc<CudaContext>` keeping its primary context alive until teardown).
    vram_buffers: BTreeMap<String, VramBuffer>,
    buffer_devices: BTreeMap<String, u32>,
    host_pinned_buffers: BTreeMap<String, HostPinnedRegion>,
    segmented_file_mmaps: BTreeMap<String, Arc<SegmentedFileMmap>>,
    host_mapped_arenas: BTreeMap<String, HostMappedArena>,
    host_mapped_buffer_arenas: BTreeMap<String, String>,
    nvme_engines: BTreeMap<String, Arc<NvmeDirectEngine>>,
    default_nvme_engine: Arc<NvmeDirectEngine>,
    nvme_spill_dir: PathBuf,
    nvme_backings: BTreeMap<String, Arc<NvmeBacking>>,
    segmented_nvme_backings: BTreeMap<String, Arc<SegmentedNvmeBacking>>,
    nvme_buffer_arenas: BTreeMap<String, String>,
    states: BTreeMap<String, OwnedState>,

    // Flat address tables queried by `kaze-edge-exec`
    buffers: BTreeMap<String, BufferAddr>,
    source_buffers: BTreeSet<String>,
    state_regions: BTreeMap<String, StateRegion>,
    overflowed_buffers: BTreeSet<String>,
    deferred_budget_buffers: BTreeSet<String>,
    deferred_overflow_arenas: BTreeMap<String, String>,

    transfer_bounces: Mutex<BTreeMap<u32, Option<PinnedTransferBounce>>>,
    device_contexts: BTreeMap<u32, Arc<CudaContext>>,
    ctx: Arc<CudaContext>,
}

// SAFETY: `MemoryManager` exclusively owns its CUDA allocations, pinned slabs, and file
// descriptors; transferring ownership across threads is safe when CUDA context binding is respected.
unsafe impl Send for MemoryManager {}
// SAFETY: Shared references (`&self`) only perform read-only host/device queries, atomic mailbox
// resets, and mutex-serialized NVMe reads; all host-mutating operations require `&mut self`.
unsafe impl Sync for MemoryManager {}

impl MemoryManager {
    /// Provisions all 5 arena tiers, buffers, and states declared in `verified` on GPU 0
    /// using [`PinMode::PinAfterFill`].
    pub fn allocate(
        verified: &Verified,
        mem_config: MemConfig,
        resolved_calib: &BTreeMap<String, ConstValue>,
        expert_cache_cap_bytes: Option<u64>,
    ) -> Result<Self, MemError> {
        Self::allocate_with_options(
            0,
            verified,
            mem_config,
            resolved_calib,
            expert_cache_cap_bytes,
            AllocateOptions::default(),
        )
    }

    /// Provisions all 5 arena tiers, buffers, and states declared in `verified` on `gpu_index`
    /// using [`PinMode::PinAfterFill`].
    pub fn allocate_on_gpu(
        gpu_index: i32,
        verified: &Verified,
        mem_config: MemConfig,
        resolved_calib: &BTreeMap<String, ConstValue>,
        expert_cache_cap_bytes: Option<u64>,
    ) -> Result<Self, MemError> {
        Self::allocate_with_options(
            gpu_index,
            verified,
            mem_config,
            resolved_calib,
            expert_cache_cap_bytes,
            AllocateOptions::default(),
        )
    }

    /// Provisions all 5 arena tiers, buffers, and states declared in `verified` on `gpu_index`
    /// with explicit [`PinMode`] (`PinAfterFill` vs `NaiveHostAlloc`).
    pub fn allocate_with_pin_mode(
        gpu_index: i32,
        verified: &Verified,
        mem_config: MemConfig,
        resolved_calib: &BTreeMap<String, ConstValue>,
        expert_cache_cap_bytes: Option<u64>,
        pin_mode: PinMode,
    ) -> Result<Self, MemError> {
        Self::allocate_with_options(
            gpu_index,
            verified,
            mem_config,
            resolved_calib,
            expert_cache_cap_bytes,
            AllocateOptions { pin_mode, ..AllocateOptions::default() },
        )
    }

    /// Provisions all 5 arena tiers, buffers, and states declared in `verified` on `gpu_index`
    /// with explicit [`AllocateOptions`] (including `skip_source_buffers` for post-`derive` `.kew`
    /// caches).
    ///
    /// Provisioning order guarantees `--ram-budget` and VRAM priorities:
    /// 1. `host_mapped` arenas (charged to `RamBudgetLedger`) and `nvme_direct` engines.
    /// 2. Mandatory non-overflowable buffers (`vram_static`, `host_mapped`, `nvme_direct`, and
    ///    non-overflowable `host_pinned`, deferring budget charge on `FileMmapReadOnly`-eligible
    ///    `PinStrategy::None` weights).
    /// 3. Pass A states (`per_seq` and `paged_tokens`) including mandatory host `backing_arena`s
    ///    (failing closed if `--ram-budget` cannot fit mandatory state backing) and elastic
    ///    VMM VA reservations.
    /// 4. Optional `overflow_arena` `host_pinned` weight buffers (cleanly overflowing to
    ///    `nvme_direct` when `--ram-budget` is tight without starving mandatory KV backings).
    /// 5. Pass B `byte_pool` (`expert_cache`) states auto-sized from remaining free VRAM minus
    ///    headroom with manifest `chunk_mib` granularity.
    pub fn allocate_with_options(
        gpu_index: i32,
        verified: &Verified,
        mem_config: MemConfig,
        resolved_calib: &BTreeMap<String, ConstValue>,
        expert_cache_cap_bytes: Option<u64>,
        alloc_opts: AllocateOptions,
    ) -> Result<Self, MemError> {
        let manifest = verified.manifest();
        let mut requested_devices: BTreeSet<u32> = manifest.arenas.values().filter_map(Arena::device).collect();
        // Validate logical slots before probing physical devices, even on hosts without a driver.
        if !alloc_opts.gpu_ordinals.is_empty() {
            requested_devices.insert(0);
            if let Some(&ldev) = requested_devices.iter().find(|&&d| d as usize >= alloc_opts.gpu_ordinals.len()) {
                return Err(MemError::InvalidArgument(format!(
                    "manifest arena requests logical CUDA device {ldev}, but `gpu_ordinals` has length {}",
                    alloc_opts.gpu_ordinals.len()
                )));
            }
        }

        let driver = CudaDriver::load()?;
        let device_count = driver.device_count()?;
        let (ctx, device_contexts) = if !alloc_opts.gpu_ordinals.is_empty() {
            // Explicit logical-to-physical mapping: logical `Arena::device` `i` -> `gpu_ordinals[i]`.
            for &ldev in &requested_devices {
                let phys = alloc_opts.gpu_ordinals[ldev as usize];
                if phys >= device_count {
                    return Err(MemError::InvalidArgument(format!(
                        "gpu_ordinals[{ldev}] maps to physical CUDA device {phys}, but only {device_count} CUDA device(s) available"
                    )));
                }
            }
            let primary_phys = alloc_opts.gpu_ordinals[0];
            let primary_ctx = CudaContext::new(primary_phys as i32)?;
            let mut phys_cache: BTreeMap<u32, Arc<CudaContext>> = BTreeMap::new();
            phys_cache.insert(primary_phys, Arc::clone(&primary_ctx));

            let mut dev_ctxs: BTreeMap<u32, Arc<CudaContext>> = BTreeMap::new();
            for &ldev in &requested_devices {
                let phys = alloc_opts.gpu_ordinals[ldev as usize];
                let dctx = match phys_cache.entry(phys) {
                    std::collections::btree_map::Entry::Occupied(e) => Arc::clone(e.get()),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let sec = Arc::new(CudaContext::retain(phys)?);
                        e.insert(Arc::clone(&sec));
                        sec
                    }
                };
                dev_ctxs.insert(ldev, dctx);
            }
            primary_ctx.set_current()?;
            // Best-effort bidirectional P2P enablement across distinct physical GPU pairs.
            let phys_ids: Vec<u32> = phys_cache.keys().copied().collect();
            for &src_p in &phys_ids {
                for &dst_p in &phys_ids {
                    if src_p != dst_p {
                        if let (Some(src_c), Some(dst_c)) = (phys_cache.get(&src_p), phys_cache.get(&dst_p)) {
                            let _ = driver.enable_peer_access(src_c, dst_c);
                        }
                    }
                }
            }
            (primary_ctx, dev_ctxs)
        } else {
            let primary_ordinal = u32::try_from(gpu_index)
                .map_err(|_| MemError::InvalidArgument(format!("negative CUDA device index {gpu_index}")))?;
            if primary_ordinal >= device_count {
                return Err(MemError::InvalidArgument(format!(
                    "requested CUDA device {primary_ordinal}, but only {device_count} CUDA device(s) available"
                )));
            }
            let is_multi_gpu_manifest = requested_devices.iter().any(|&d| d > 0);
            if is_multi_gpu_manifest {
                for &d in &requested_devices {
                    if d >= device_count {
                        return Err(MemError::InvalidArgument(format!(
                            "manifest arena requests CUDA device {d}, but only {device_count} CUDA device(s) available"
                        )));
                    }
                }
            }
            let primary_ctx = CudaContext::new(gpu_index)?;
            let mut dev_ctxs: BTreeMap<u32, Arc<CudaContext>> = BTreeMap::new();
            if !is_multi_gpu_manifest {
                // Single-GPU manifest: logical device 0 binds to the caller-selected `gpu_index`.
                dev_ctxs.insert(0, Arc::clone(&primary_ctx));
            } else {
                dev_ctxs.insert(primary_ordinal, Arc::clone(&primary_ctx));
                for &d in &requested_devices {
                    if let std::collections::btree_map::Entry::Vacant(e) = dev_ctxs.entry(d) {
                        let sec = Arc::new(CudaContext::retain(d)?);
                        e.insert(sec);
                    }
                }
                // Restore primary context on the calling thread after retaining secondary contexts.
                primary_ctx.set_current()?;
                // Best-effort bidirectional P2P enablement across distinct GPU pairs.
                let dev_ids: Vec<u32> = dev_ctxs.keys().copied().collect();
                for &src_d in &dev_ids {
                    for &dst_d in &dev_ids {
                        if src_d != dst_d {
                            if let (Some(src_c), Some(dst_c)) = (dev_ctxs.get(&src_d), dev_ctxs.get(&dst_d)) {
                                let _ = driver.enable_peer_access(src_c, dst_c);
                            }
                        }
                    }
                }
            }
            (primary_ctx, dev_ctxs)
        };

        let gpu_numa_node = if mem_config.gpu_numa_node >= 0 { mem_config.gpu_numa_node } else { ctx.numa_node() };
        let effective_cfg = MemConfig { ram_budget_bytes: mem_config.ram_budget_bytes, gpu_numa_node };
        let budget = RamBudgetLedger::new(effective_cfg.ram_budget_bytes);

        let uma_active = ctx.is_integrated() || alloc_opts.uma_unified_budget_bytes.is_some();
        let uma_unified_budget: Option<u64> = if let Some(explicit) = alloc_opts.uma_unified_budget_bytes {
            Some(explicit)
        } else if ctx.is_integrated() {
            probe_mem_available_bytes().map(|avail| avail.saturating_sub(AUTO_VRAM_HEADROOM_BYTES))
        } else {
            None
        };

        let vars_max: BTreeMap<String, u64> = manifest.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
        let mut effective_calib: BTreeMap<String, ConstValue> =
            manifest.calib.iter().map(|(k, spec)| (k.clone(), spec.default)).collect();
        for (k, v) in resolved_calib {
            effective_calib.insert(k.clone(), *v);
        }
        let eval_env = EvalEnv { constants: &manifest.constants, vars: &vars_max, calib: &effective_calib };
        let layout = compute_layout_with_calib(verified, &vars_max, &effective_calib)
            .map_err(|e| MemError::InvalidArgument(e.to_string()))?;
        let derive_written = derive_written_buffers(manifest);
        let gather_only = gather_only_weight_buffers(manifest, &derive_written);

        // Sort buffers in canonical `buffer_allocation_order_key` order,
        // optionally omitting `BufferKind::Source` when loading from a verified post-`derive` `.kew`.
        let mut ordered_bufs: Vec<(&String, &kaze_edge_manifest::BufferLayout)> = layout
            .buffers
            .iter()
            .filter(|(bname, _)| {
                !(alloc_opts.skip_source_buffers && manifest.buffers[*bname].kind == BufferKind::Source)
            })
            .collect();
        ordered_bufs.sort_by_key(|(bname, bl)| {
            buffer_allocation_order_key(manifest, &bl.arena, bl.overflow_arena.as_deref(), bl.bytes, bname.as_str())
        });

        let (mandatory_bufs, overflowable_bufs): (Vec<_>, Vec<_>) = ordered_bufs.into_iter().partition(|(_, bl)| {
            !(matches!(
                manifest.arenas.get(&bl.arena),
                Some(Arena::HostPinned { respect_ram_budget, .. })
                    if *respect_ram_budget || uma_unified_budget.is_some()
            ) && bl.overflow_arena.is_some())
        });

        // Step 1 + 2: Pre-create `host_mapped` arenas & `nvme_direct` engines, then allocate all
        // mandatory (non-overflowable) buffers.
        let mut allocated = Self::init_arenas_and_allocate_mandatory(
            &ctx,
            &device_contexts,
            manifest,
            &mandatory_bufs,
            &overflowable_bufs,
            &derive_written,
            &gather_only,
            gpu_numa_node,
            &budget,
            uma_unified_budget,
            alloc_opts.pin_mode,
        )?;

        // Query per-device VMM granularity and total aligned VRAM across all active devices.
        let mut device_vmm_info: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
        for (&dev_id, dev_ctx) in &device_contexts {
            let d_gran = VramVmmPool::query_granularity(dev_ctx).unwrap_or(2 * 1024 * 1024);
            let d_total = dev_ctx.total_mem().unwrap_or(0);
            let d_total_aligned = if d_total > 0 { align_down(d_total, d_gran).max(d_gran) } else { u64::MAX };
            device_vmm_info.insert(dev_id, (d_gran, d_total_aligned));
        }
        let primary_vmm_gran =
            device_vmm_info.get(&0).or_else(|| device_vmm_info.values().next()).map_or(2 * 1024 * 1024, |&(g, _)| g);

        // Step 3: Provision Pass A states (`per_seq` and `paged_tokens`) BEFORE overflowable
        // weight buffers so mandatory KV/GDN host `backing_arena`s never starve.
        let (mut states, mut state_regions, byte_pool_states) = Self::provision_states_pass_a(
            &ctx,
            &device_contexts,
            &device_vmm_info,
            manifest,
            &eval_env,
            &effective_calib,
            gpu_numa_node,
            &budget,
            uma_unified_budget,
            alloc_opts.pin_mode,
            &allocated,
        )?;

        // Step 4: Allocate optional `overflow_arena` host_pinned buffers (overflowing to NVMe
        // cleanly when `--ram-budget` or unified UMA budget is tight after mandatory buffers + states).
        Self::allocate_buffer_slice(
            &ctx,
            &device_contexts,
            manifest,
            &overflowable_bufs,
            &derive_written,
            &gather_only,
            gpu_numa_node,
            &budget,
            uma_unified_budget,
            &states,
            alloc_opts.pin_mode,
            &mut allocated,
        )?;

        // Step 5: Provision Pass B `byte_pool` states (`expert_cache`), auto-sizing from remaining
        // free VRAM (adjusted for unfaulted host RAM & unified UMA budget when UMA mode is active).
        Self::provision_states_pass_b(
            &ctx,
            &device_contexts,
            &device_vmm_info,
            manifest,
            &byte_pool_states,
            &eval_env,
            gpu_numa_node,
            &budget,
            uma_active,
            uma_unified_budget,
            expert_cache_cap_bytes,
            &allocated,
            &mut states,
            &mut state_regions,
        )?;

        let default_nvme_engine = Arc::new(NvmeDirectEngine::new(IoEngine::Auto, 64, KEW_ALIGN_BYTES)?);
        let nvme_spill_dir = default_nvme_spill_dir();

        Ok(Self {
            mem_config: effective_cfg,
            pin_mode: alloc_opts.pin_mode,
            vmm_granularity_bytes: primary_vmm_gran,
            alloc_pin_ms: allocated.alloc_pin_ms,
            layout_epoch: AtomicU64::new(0),
            resolved_calib: effective_calib,
            source_buffers_skipped: alloc_opts.skip_source_buffers,
            uma_active,
            uma_unified_budget,
            budget,
            vram_buffers: allocated.vram_buffers,
            buffer_devices: allocated.buffer_devices,
            host_pinned_buffers: allocated.host_pinned_buffers,
            segmented_file_mmaps: BTreeMap::new(),
            host_mapped_arenas: allocated.host_mapped_arenas,
            host_mapped_buffer_arenas: allocated.host_mapped_buffer_arenas,
            nvme_engines: allocated.nvme_engines,
            default_nvme_engine,
            nvme_spill_dir,
            nvme_backings: BTreeMap::new(),
            segmented_nvme_backings: BTreeMap::new(),
            nvme_buffer_arenas: allocated.nvme_buffer_arenas,
            states,
            buffers: allocated.buffers,
            source_buffers: allocated.source_buffers,
            state_regions,
            overflowed_buffers: allocated.overflowed_buffers,
            deferred_budget_buffers: allocated.deferred_budget_buffers,
            deferred_overflow_arenas: allocated.deferred_overflow_arenas,
            transfer_bounces: Mutex::new(BTreeMap::new()),
            device_contexts,
            ctx,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn init_arenas_and_allocate_mandatory(
        ctx: &Arc<CudaContext>,
        device_contexts: &BTreeMap<u32, Arc<CudaContext>>,
        manifest: &Manifest,
        mandatory_bufs: &[(&String, &kaze_edge_manifest::BufferLayout)],
        overflowable_bufs: &[(&String, &kaze_edge_manifest::BufferLayout)],
        derive_written: &BTreeSet<String>,
        gather_only: &BTreeSet<String>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        uma_unified_budget: Option<u64>,
        pin_mode: PinMode,
    ) -> Result<AllocatedBuffers, MemError> {
        let mut allocated = AllocatedBuffers {
            vram_buffers: BTreeMap::new(),
            buffer_devices: BTreeMap::new(),
            host_pinned_buffers: BTreeMap::new(),
            host_mapped_arenas: BTreeMap::new(),
            host_mapped_buffer_arenas: BTreeMap::new(),
            nvme_engines: BTreeMap::new(),
            nvme_buffer_arenas: BTreeMap::new(),
            buffers: BTreeMap::new(),
            source_buffers: BTreeSet::new(),
            overflowed_buffers: BTreeSet::new(),
            deferred_budget_buffers: BTreeSet::new(),
            deferred_overflow_arenas: BTreeMap::new(),
            alloc_pin_ms: 0,
        };
        let empty_states = BTreeMap::new();

        // Size `host_mapped` slabs strictly in exact allocation order, tracking maximum requested
        // alignment per arena so `HostMappedArena::new_with_budget` aligns `host_base`/`dev_base`
        // even when `align > page_size()`.
        let mut host_mapped_caps: BTreeMap<String, usize> = BTreeMap::new();
        let mut host_mapped_max_align: BTreeMap<String, usize> = BTreeMap::new();
        let mut host_mapped_has_bufs: BTreeSet<String> = BTreeSet::new();
        for &(_bname, bl) in mandatory_bufs.iter().chain(overflowable_bufs.iter()) {
            if matches!(manifest.arenas.get(&bl.arena), Some(Arena::HostMapped { .. })) {
                host_mapped_has_bufs.insert(bl.arena.clone());
                let cursor = host_mapped_caps.entry(bl.arena.clone()).or_insert(0usize);
                let eff_align = bl.align.max(MAILBOX_CACHE_LINE_BYTES);
                let eff_align_usize = usize::try_from(eff_align)
                    .map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::HostMapped, align: eff_align })?;
                let max_al = host_mapped_max_align.entry(bl.arena.clone()).or_insert(MAILBOX_CACHE_LINE_BYTES as usize);
                *max_al = (*max_al).max(eff_align_usize);
                let off = align_up(*cursor as u64, eff_align)
                    .ok_or_else(|| MemError::InvalidArgument("host_mapped capacity align overflow".into()))?;
                let padded_end = align_up(
                    off.checked_add(bl.bytes.max(1))
                        .ok_or_else(|| MemError::InvalidArgument("host_mapped capacity size overflow".into()))?,
                    MAILBOX_CACHE_LINE_BYTES,
                )
                .ok_or_else(|| MemError::InvalidArgument("host_mapped capacity pad overflow".into()))?;
                *cursor = usize::try_from(padded_end)
                    .map_err(|_| MemError::InvalidArgument("host_mapped capacity exceeds usize".into()))?;
            }
        }

        // Pre-create `host_mapped` arenas (charging `RamBudgetLedger` and UMA unified budget)
        // and `nvme_direct` engines.
        for (aname, arena) in &manifest.arenas {
            match arena {
                Arena::HostMapped { numa, .. } => {
                    // When `skip_source_buffers` leaves a source-only `host_mapped` arena empty,
                    // avoid allocating a dead 4 KiB slab for it.
                    let had_any_in_manifest = manifest.buffers.values().any(|b| b.arena == *aname);
                    if had_any_in_manifest && !host_mapped_has_bufs.contains(aname) {
                        continue;
                    }
                    let max_align = host_mapped_max_align.get(aname).copied().unwrap_or(page_size());
                    let base_cap = host_mapped_caps.get(aname).copied().unwrap_or(0).max(page_size());
                    let cap = if max_align > page_size() {
                        base_cap
                            .checked_add(max_align - page_size())
                            .ok_or_else(|| MemError::InvalidArgument("host_mapped aligned capacity overflow".into()))?
                    } else {
                        base_cap
                    };
                    let aligned_cap = crate::numa::page_align_up(cap.max(page_size()))
                        .ok_or_else(|| MemError::InvalidArgument("host_mapped capacity overflow".into()))?;
                    check_uma_budget(
                        uma_unified_budget,
                        allocated_uma_used_bytes(&allocated, &empty_states),
                        aligned_cap as u64,
                    )?;
                    let mapped = HostMappedArena::new_with_budget(
                        Arc::clone(ctx),
                        cap,
                        max_align,
                        *numa,
                        gpu_numa_node,
                        Some(budget),
                    )?;
                    allocated.host_mapped_arenas.insert(aname.clone(), mapped);
                }
                Arena::NvmeDirect { io_engine, align_bytes } => {
                    let eng = NvmeDirectEngine::new(*io_engine, 64, *align_bytes)?;
                    allocated.nvme_engines.insert(aname.clone(), Arc::new(eng));
                }
                _ => {}
            }
        }

        Self::allocate_buffer_slice(
            ctx,
            device_contexts,
            manifest,
            mandatory_bufs,
            derive_written,
            gather_only,
            gpu_numa_node,
            budget,
            uma_unified_budget,
            &empty_states,
            pin_mode,
            &mut allocated,
        )?;

        Ok(allocated)
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_buffer_slice(
        ctx: &Arc<CudaContext>,
        device_contexts: &BTreeMap<u32, Arc<CudaContext>>,
        manifest: &Manifest,
        slice: &[(&String, &kaze_edge_manifest::BufferLayout)],
        derive_written: &BTreeSet<String>,
        gather_only: &BTreeSet<String>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        uma_unified_budget: Option<u64>,
        states: &BTreeMap<String, OwnedState>,
        pin_mode: PinMode,
        allocated: &mut AllocatedBuffers,
    ) -> Result<(), MemError> {
        let mut pending_eager_pins: Vec<(String, usize, usize)> = Vec::new();
        for &(bname, bl) in slice {
            let bspec = &manifest.buffers[bname];
            if bspec.kind == BufferKind::Source {
                allocated.source_buffers.insert(bname.clone());
            }
            let arena = &manifest.arenas[&bl.arena];
            match arena {
                Arena::VramStatic { device, uma_fold } => {
                    check_uma_budget(uma_unified_budget, allocated_uma_used_bytes(allocated, states), bl.bytes)?;
                    let dev_ctx = device_contexts.get(device).ok_or_else(|| {
                        MemError::InvalidArgument(format!(
                            "buffer `{bname}` references unavailable CUDA device {device}"
                        ))
                    })?;
                    let fold = *uma_fold && (dev_ctx.is_integrated() || uma_unified_budget.is_some());
                    let eff_numa = if dev_ctx.device_ordinal() == ctx.device_ordinal() {
                        gpu_numa_node
                    } else {
                        dev_ctx.numa_node()
                    };
                    let defer_uma_pin = fold
                        && pin_mode == PinMode::PinAfterFill
                        && matches!(bspec.kind, BufferKind::Weight | BufferKind::Source)
                        && !bspec.bind.is_empty();
                    let mut vbuf = if defer_uma_pin {
                        VramBuffer::alloc_uma_folded_unpinned_with_numa(
                            Arc::clone(dev_ctx),
                            bl.bytes,
                            bl.align,
                            eff_numa,
                        )?
                    } else if fold {
                        VramBuffer::alloc_uma_folded_zeroed_with_numa(
                            Arc::clone(dev_ctx),
                            bl.bytes,
                            bl.align,
                            eff_numa,
                        )?
                    } else {
                        VramBuffer::alloc_zeroed(Arc::clone(dev_ctx), bl.bytes)?
                    };
                    let host_ptr = vbuf.host_ptr_mut();
                    let dev_ptr = vbuf.dev_ptr();
                    allocated.vram_buffers.insert(bname.clone(), vbuf);
                    allocated.buffer_devices.insert(bname.clone(), *device);
                    allocated.buffers.insert(
                        bname.clone(),
                        BufferAddr {
                            host_ptr,
                            dev_ptr,
                            bytes: bl.bytes,
                            tier: bl.tier,
                            align: bl.align,
                            reset_before_exec: bl.reset_before_exec,
                        },
                    );
                }
                Arena::VramVmm { device, .. } => {
                    check_uma_budget(uma_unified_budget, allocated_uma_used_bytes(allocated, states), bl.bytes)?;
                    let dev_ctx = device_contexts.get(device).ok_or_else(|| {
                        MemError::InvalidArgument(format!(
                            "buffer `{bname}` references unavailable CUDA device {device}"
                        ))
                    })?;
                    let vbuf = VramBuffer::alloc_zeroed(Arc::clone(dev_ctx), bl.bytes)?;
                    let dev_ptr = vbuf.dev_ptr();
                    allocated.vram_buffers.insert(bname.clone(), vbuf);
                    allocated.buffer_devices.insert(bname.clone(), *device);
                    allocated.buffers.insert(
                        bname.clone(),
                        BufferAddr {
                            host_ptr: None,
                            dev_ptr,
                            bytes: bl.bytes,
                            tier: bl.tier,
                            align: bl.align,
                            reset_before_exec: bl.reset_before_exec,
                        },
                    );
                }
                Arena::HostPinned { numa, pin_strategy, respect_ram_budget, .. } => {
                    let allow_pin = *pin_strategy != PinStrategy::None;
                    // Defer `--ram-budget` charge for zero-copy read-only `FileMmapReadOnly` weights
                    // that have NO `overflow_arena` (so tight budgets never OOM read-only mappings).
                    // When a weight explicitly declares `overflow_arena` on a budgeted arena AND an
                    // explicit `--ram-budget` (or tight UMA cap) cannot fit it, honor the user's
                    // budget by routing it straight to zero-copy `O_DIRECT` (`SegmentedNvmeBacking`)!
                    let defer_budget_for_mmap = *respect_ram_budget
                        && bl.overflow_arena.is_none()
                        && is_file_mmap_eligible(bname, bspec, allow_pin, derive_written, gather_only);

                    if !defer_budget_for_mmap {
                        let enforce_ram = *respect_ram_budget && !budget.is_unrestricted();
                        let ram_fits = !enforce_ram || budget.would_fit(bl.bytes);
                        let uma_used = allocated_uma_used_bytes(allocated, states);
                        let uma_fits = check_uma_budget(uma_unified_budget, uma_used, bl.bytes).is_ok();
                        if !ram_fits || !uma_fits {
                            if let Some(ref ov_arena) = bl.overflow_arena {
                                allocated.overflowed_buffers.insert(bname.clone());
                                allocated.nvme_buffer_arenas.insert(bname.clone(), ov_arena.clone());
                                allocated.buffers.insert(
                                    bname.clone(),
                                    BufferAddr {
                                        host_ptr: None,
                                        dev_ptr: 0,
                                        bytes: bl.bytes,
                                        tier: ArenaTier::NvmeDirect,
                                        align: bl.align.max(KEW_ALIGN_BYTES),
                                        reset_before_exec: bl.reset_before_exec,
                                    },
                                );
                                continue;
                            }
                            if !ram_fits {
                                return Err(MemError::RamBudgetExceeded {
                                    requested_bytes: bl.bytes,
                                    remaining_bytes: budget.remaining_bytes(),
                                });
                            }
                            check_uma_budget(uma_unified_budget, uma_used, bl.bytes)?;
                        }
                    }

                    let budget_opt = if *respect_ram_budget && !defer_budget_for_mmap { Some(budget) } else { None };
                    let bl_bytes_usize = usize::try_from(bl.bytes).map_err(|_| {
                        MemError::InvalidArgument(format!("buffer `{bname}` size {} exceeds usize", bl.bytes))
                    })?;
                    let req_align_usize = usize::try_from(bl.align.max(1))
                        .map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::HostPinned, align: bl.align })?;

                    let (region, dev_ptr) = if pin_mode == PinMode::NaiveHostAlloc && allow_pin {
                        let (reg, ms) = HostPinnedRegion::alloc_naive_host_alloc_aligned(
                            Arc::clone(ctx),
                            bl_bytes_usize,
                            req_align_usize,
                            *numa,
                            gpu_numa_node,
                            budget_opt,
                        )?;
                        allocated.alloc_pin_ms = allocated.alloc_pin_ms.saturating_add(ms);
                        let dp = reg.dev_ptr().unwrap_or(0);
                        (reg, dp)
                    } else {
                        let mut reg = HostPinnedRegion::alloc_unpinned_aligned(
                            Arc::clone(ctx),
                            bl_bytes_usize,
                            req_align_usize,
                            *numa,
                            gpu_numa_node,
                            budget_opt,
                        )?;
                        reg.set_allow_pin(allow_pin);
                        // Defer pinning ONLY for bound weight/source buffers under PinAfterFill;
                        // all workspaces/carries/inputs or Eager buffers are touched & pinned now!
                        let defer_pin = *pin_strategy == PinStrategy::PinAfterFill
                            && matches!(bspec.kind, BufferKind::Weight | BufferKind::Source)
                            && !bspec.bind.is_empty();
                        if !defer_pin && allow_pin {
                            reg.touch_pages_zero();
                            pending_eager_pins.push((bname.clone(), reg.host_ptr() as usize, reg.mapped_len()));
                        }
                        // Leave `PinStrategy::None` anonymous mappings lazy zero-on-first-touch
                        // so large cold tables are neither zero-faulted into RSS before
                        // `FileMmapReadOnly` replaces them nor eagerly materialized when untouched.
                        (reg, 0)
                    };

                    if defer_budget_for_mmap {
                        allocated.deferred_budget_buffers.insert(bname.clone());
                        if let Some(ref ov_arena) = bl.overflow_arena {
                            allocated.deferred_overflow_arenas.insert(bname.clone(), ov_arena.clone());
                        }
                    }

                    let host_ptr = region.host_ptr();
                    allocated.host_pinned_buffers.insert(bname.clone(), region);
                    allocated.buffers.insert(
                        bname.clone(),
                        BufferAddr {
                            host_ptr: Some(host_ptr),
                            dev_ptr,
                            bytes: bl.bytes,
                            tier: ArenaTier::HostPinned,
                            align: bl.align,
                            reset_before_exec: bl.reset_before_exec,
                        },
                    );
                }
                Arena::HostMapped { .. } => {
                    let mapped_arena =
                        allocated.host_mapped_arenas.get_mut(&bl.arena).expect("host_mapped arena created above");
                    let bl_bytes_usize = usize::try_from(bl.bytes).map_err(|_| {
                        MemError::InvalidArgument(format!("buffer `{bname}` size {} exceeds usize", bl.bytes))
                    })?;
                    let reg = mapped_arena.alloc_isolated(
                        bl_bytes_usize,
                        bl.align.max(MAILBOX_CACHE_LINE_BYTES),
                        bl.reset_before_exec,
                    )?;
                    allocated.host_mapped_buffer_arenas.insert(bname.clone(), bl.arena.clone());
                    allocated.buffers.insert(
                        bname.clone(),
                        BufferAddr {
                            host_ptr: Some(reg.as_mut_ptr()),
                            dev_ptr: reg.dev_ptr,
                            bytes: bl.bytes,
                            tier: ArenaTier::HostMapped,
                            align: bl.align.max(MAILBOX_CACHE_LINE_BYTES),
                            reset_before_exec: bl.reset_before_exec,
                        },
                    );
                }
                Arena::NvmeDirect { .. } => {
                    allocated.nvme_buffer_arenas.insert(bname.clone(), bl.arena.clone());
                    allocated.buffers.insert(
                        bname.clone(),
                        BufferAddr {
                            host_ptr: None,
                            dev_ptr: 0,
                            bytes: bl.bytes,
                            tier: ArenaTier::NvmeDirect,
                            align: bl.align.max(KEW_ALIGN_BYTES),
                            reset_before_exec: bl.reset_before_exec,
                        },
                    );
                }
            }
        }
        if pending_eager_pins.len() == 1 {
            let (bname, _, _) = pending_eager_pins.pop().expect("len == 1");
            if let Some(hreg) = allocated.host_pinned_buffers.get_mut(&bname) {
                let (dp, ms) = hreg.pin_timed()?;
                allocated.alloc_pin_ms = allocated.alloc_pin_ms.saturating_add(ms);
                if let Some(addr) = allocated.buffers.get_mut(&bname) {
                    addr.dev_ptr = dp;
                }
            }
        } else if !pending_eager_pins.is_empty() {
            // Sort largest-first and register eager `host_pinned` buffers concurrently across workers.
            pending_eager_pins.sort_by_key(|item| Reverse(item.2));
            let t_epin = Instant::now();
            let pin_guard = PinThreadGuard::spawn(
                &mut allocated.host_pinned_buffers,
                &mut allocated.buffers,
                ctx,
                pending_eager_pins.len(),
            );
            let mut send_failed = false;
            for item in pending_eager_pins {
                if !pin_guard.send(item) {
                    send_failed = true;
                    break;
                }
            }
            let (_, pin_err) = pin_guard.finish();
            allocated.alloc_pin_ms = allocated.alloc_pin_ms.saturating_add(t_epin.elapsed().as_millis() as u64);
            if let Some(err) = pin_err {
                return Err(err);
            }
            if send_failed {
                return Err(MemError::Weights("eager CUDA pin worker terminated early".into()));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn provision_states_pass_a<'a>(
        primary_ctx: &Arc<CudaContext>,
        device_contexts: &BTreeMap<u32, Arc<CudaContext>>,
        device_vmm_info: &BTreeMap<u32, (u64, u64)>,
        manifest: &'a Manifest,
        eval_env: &EvalEnv<'_>,
        effective_calib: &BTreeMap<String, ConstValue>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        uma_unified_budget: Option<u64>,
        pin_mode: PinMode,
        allocated: &AllocatedBuffers,
    ) -> Result<(BTreeMap<String, OwnedState>, BTreeMap<String, StateRegion>, Vec<(&'a String, &'a StateSpec)>), MemError>
    {
        let max_seqs = manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map_or(1, |v| v.max);
        let max_tokens = manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map_or(512, |v| v.max);
        let max_context = manifest.vars.values().find(|v| v.role == Some(VarRole::MaxContext)).map(|v| v.max);
        let role_kv_resident_pages = manifest
            .calib
            .iter()
            .find(|(_, spec)| spec.role == Some(CalibRole::KvResidentPages))
            .and_then(|(k, _)| effective_calib.get(k).copied().and_then(ConstValue::as_u64));
        let role_kv_backing_pages = manifest
            .calib
            .iter()
            .find(|(_, spec)| spec.role == Some(CalibRole::KvBackingPages))
            .and_then(|(k, _)| effective_calib.get(k).copied().and_then(ConstValue::as_u64));
        let transient_states: BTreeSet<&str> =
            manifest.programs.values().flat_map(|p| p.transient_vmm_states.iter().map(String::as_str)).collect();

        let mut states = BTreeMap::new();
        let mut state_regions = BTreeMap::new();
        let mut byte_pool_states: Vec<(&String, &StateSpec)> = Vec::new();

        for (sname, st) in &manifest.states {
            if matches!(st, StateSpec::BytePool { .. }) {
                byte_pool_states.push((sname, st));
                continue;
            }
            let arena = manifest.arenas.get(st.arena()).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{sname}` references unknown arena `{}`", st.arena()))
            })?;
            // Fail closed on non-VRAM state arenas instead of silently allocating VRAM.
            let Some(state_device) = arena.device() else {
                return Err(MemError::InvalidArgument(format!(
                    "state `{sname}` must reside in a VRAM arena (`vram_static` or `vram_vmm`), got `{}`",
                    arena.tier()
                )));
            };
            let dev_ctx = device_contexts.get(&state_device).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{sname}` references unavailable CUDA device {state_device}"))
            })?;
            let (gran, total_vram_aligned) = device_vmm_info[&state_device];
            let has_state_capacity_fill = manifest.buffers.values().any(|bspec| {
                bspec.fill == Some(Fill::StateCapacity)
                    && bspec.domain.as_ref().and_then(|d| d.capacity_of.as_deref()) == Some(sname.as_str())
            });
            let is_transient = transient_states.contains(sname.as_str());
            let is_vmm = matches!(arena, Arena::VramVmm { .. });
            let manifest_vmm_chunk = match arena {
                Arena::VramVmm { chunk_mib, .. } => {
                    let req = chunk_mib.saturating_mul(1024 * 1024);
                    align_up(req.max(gran), gran).unwrap_or(gran)
                }
                _ => gran,
            };

            let (reserve_bytes, initial_bytes, min_bytes, vmm_chunk, backing_target_bytes, geometry) = match st {
                StateSpec::PerSeq { bytes_per_seq, initial_seqs, max_seqs: spec_max_seqs, .. } => {
                    let init_seqs_val = match initial_seqs {
                        Some(expr) => Some(expr.eval(eval_env).map_err(|e| {
                            MemError::InvalidArgument(format!("state `{sname}` initial_seqs eval failed: {e}"))
                        })?),
                        None => None,
                    };
                    let max_seqs_val = match spec_max_seqs {
                        Some(expr) => Some(expr.eval(eval_env).map_err(|e| {
                            MemError::InvalidArgument(format!("state `{sname}` max_seqs eval failed: {e}"))
                        })?),
                        None => None,
                    };
                    if let (Some(lo), Some(hi)) = (init_seqs_val, max_seqs_val) {
                        if lo > hi {
                            return Err(MemError::InvalidArgument(format!(
                                "state `{sname}` initial_seqs ({lo}) exceeds max_seqs ({hi})"
                            )));
                        }
                    }
                    let effective_initial_seqs =
                        init_seqs_val.unwrap_or_else(|| max_seqs_val.map_or(max_seqs, |ms| max_seqs.min(ms)));
                    let need = if init_seqs_val.is_none() && is_transient && is_vmm {
                        0
                    } else {
                        let slots = effective_initial_seqs.checked_add(1).ok_or_else(|| {
                            MemError::InvalidArgument(format!("state `{sname}` initial_seqs + 1 overflow"))
                        })?;
                        bytes_per_seq
                            .checked_mul(slots)
                            .ok_or_else(|| MemError::InvalidArgument(format!("state `{sname}` byte size overflow")))?
                    };
                    let min_b = if is_vmm && (has_state_capacity_fill || is_transient) { 0 } else { need };
                    let reserve = if is_vmm {
                        if let Some(ms) = max_seqs_val {
                            let max_slots = ms.checked_add(1).ok_or_else(|| {
                                MemError::InvalidArgument(format!("state `{sname}` max_seqs + 1 overflow"))
                            })?;
                            let max_va = bytes_per_seq.checked_mul(max_slots).ok_or_else(|| {
                                MemError::InvalidArgument(format!("state `{sname}` max_seqs byte size overflow"))
                            })?;
                            need.max(max_va.min(total_vram_aligned))
                        } else if has_state_capacity_fill || is_transient {
                            need.max(total_vram_aligned)
                        } else {
                            need
                        }
                    } else {
                        need
                    };
                    (
                        reserve,
                        need,
                        min_b,
                        manifest_vmm_chunk,
                        None,
                        StateGeometry::PerSeq { bytes_per_seq: *bytes_per_seq },
                    )
                }
                StateSpec::PagedTokens {
                    bytes_per_token,
                    page_tokens,
                    min_pages,
                    initial_pages,
                    max_pages,
                    backing_pages,
                    ..
                } => {
                    let bytes_per_page = bytes_per_token
                        .checked_mul(*page_tokens)
                        .ok_or_else(|| MemError::InvalidArgument(format!("state `{sname}` bytes_per_page overflow")))?;
                    let min_pages_val = match min_pages {
                        Some(expr) => Some(expr.eval(eval_env).map_err(|e| {
                            MemError::InvalidArgument(format!("state `{sname}` min_pages eval failed: {e}"))
                        })?),
                        None => None,
                    };
                    let init_pages_expr = match initial_pages {
                        Some(expr) => Some(expr.eval(eval_env).map_err(|e| {
                            MemError::InvalidArgument(format!("state `{sname}` initial_pages eval failed: {e}"))
                        })?),
                        None => None,
                    };
                    let max_pages_val = match max_pages {
                        Some(expr) => Some(expr.eval(eval_env).map_err(|e| {
                            MemError::InvalidArgument(format!("state `{sname}` max_pages eval failed: {e}"))
                        })?),
                        None => None,
                    };
                    if let (Some(lo), Some(hi)) = (min_pages_val, max_pages_val) {
                        if lo > hi {
                            return Err(MemError::InvalidArgument(format!(
                                "state `{sname}` min_pages ({lo}) exceeds max_pages ({hi})"
                            )));
                        }
                    }

                    let pages = if let Some(p) = init_pages_expr {
                        if let Some(lo) = min_pages_val {
                            if p < lo {
                                return Err(MemError::InvalidArgument(format!(
                                    "state `{sname}` initial_pages ({p}) < min_pages ({lo})"
                                )));
                            }
                        }
                        if let Some(hi) = max_pages_val {
                            if p > hi {
                                return Err(MemError::InvalidArgument(format!(
                                    "state `{sname}` initial_pages ({p}) > max_pages ({hi})"
                                )));
                            }
                        }
                        if is_vmm {
                            p
                        } else {
                            p.max(1)
                        }
                    } else if is_vmm && (is_transient || min_pages_val == Some(0)) {
                        0
                    } else if let Some(p) = role_kv_resident_pages {
                        let mut clamped = p.max(1);
                        if let Some(lo) = min_pages_val {
                            clamped = clamped.max(lo);
                        }
                        if let Some(hi) = max_pages_val {
                            clamped = clamped.min(hi);
                        }
                        clamped
                    } else if let Some(p) = min_pages_val {
                        if is_vmm {
                            p
                        } else {
                            p.max(1)
                        }
                    } else {
                        let target_toks = max_tokens.max(4096).saturating_add(512).saturating_mul(max_seqs.min(4));
                        let mut fallback = target_toks.div_ceil((*page_tokens).max(1)).max(1024);
                        if let Some(hi) = max_pages_val {
                            fallback = fallback.min(hi);
                        }
                        fallback
                    };

                    let need = bytes_per_page.checked_mul(pages).ok_or_else(|| {
                        MemError::InvalidArgument(format!("state `{sname}` initial byte size overflow"))
                    })?;
                    let min_b = if let Some(mp) = min_pages_val {
                        bytes_per_page.checked_mul(mp).ok_or_else(|| {
                            MemError::InvalidArgument(format!("state `{sname}` min_pages byte size overflow"))
                        })?
                    } else if is_vmm && (has_state_capacity_fill || is_transient) {
                        0
                    } else {
                        need
                    };

                    let back_bytes = if let Some(expr) = backing_pages {
                        let bp = expr
                            .eval(eval_env)
                            .map_err(|e| {
                                MemError::InvalidArgument(format!("state `{sname}` backing_pages eval failed: {e}"))
                            })?
                            .max(1);
                        Some(bytes_per_page.checked_mul(bp).ok_or_else(|| {
                            MemError::InvalidArgument(format!("state `{sname}` backing byte size overflow"))
                        })?)
                    } else if let Some(bp) = role_kv_backing_pages {
                        Some(bytes_per_page.checked_mul(bp.max(1)).ok_or_else(|| {
                            MemError::InvalidArgument(format!("state `{sname}` backing byte size overflow"))
                        })?)
                    } else {
                        None
                    };

                    // Reserve elastic GPU VA (0 physical VRAM cost) up to declarative `max_pages * page_bytes`
                    // (capped at `total_vram_aligned`), preserving existing `max_context`/`state_capacity`
                    // fallback whenever `max_pages` is omitted.
                    let reserve = if is_vmm {
                        if let Some(mp) = max_pages_val {
                            let max_va = bytes_per_page.checked_mul(mp).ok_or_else(|| {
                                MemError::InvalidArgument(format!("state `{sname}` max_pages byte size overflow"))
                            })?;
                            need.max(max_va.min(total_vram_aligned))
                        } else {
                            let mc_bytes = max_context
                                .map(|mc| {
                                    let mc_pages = mc.div_ceil((*page_tokens).max(1)).saturating_mul(max_seqs.max(1));
                                    bytes_per_page.saturating_mul(mc_pages)
                                })
                                .unwrap_or(0);
                            let elastic_ceiling = if has_state_capacity_fill || is_transient {
                                total_vram_aligned
                            } else {
                                mc_bytes.max(back_bytes.unwrap_or(0))
                            };
                            need.max(elastic_ceiling.min(total_vram_aligned))
                        }
                    } else {
                        need
                    };
                    (
                        reserve,
                        need,
                        min_b,
                        manifest_vmm_chunk,
                        back_bytes,
                        StateGeometry::PagedTokens { page_bytes: bytes_per_page },
                    )
                }
                StateSpec::BytePool { .. } => unreachable!(),
            };

            let planned_vram = if is_vmm {
                if initial_bytes == 0 {
                    0
                } else {
                    align_up(initial_bytes, gran).unwrap_or(initial_bytes)
                }
            } else {
                initial_bytes
            };
            let planned_backing =
                if st.backing_arena().is_some() { backing_target_bytes.unwrap_or(planned_vram) } else { 0 };
            check_uma_budget(
                uma_unified_budget,
                allocated_uma_used_bytes(allocated, &states),
                planned_vram.saturating_add(planned_backing),
            )?;

            let eff_numa = if dev_ctx.device_ordinal() == primary_ctx.device_ordinal() {
                gpu_numa_node
            } else {
                dev_ctx.numa_node()
            };
            let uma_fold_active = dev_ctx.is_integrated() || uma_unified_budget.is_some();
            let owned = Self::provision_one_state(
                dev_ctx,
                state_device,
                manifest,
                sname,
                st,
                arena,
                reserve_bytes,
                initial_bytes,
                min_bytes,
                vmm_chunk,
                backing_target_bytes,
                geometry,
                None,
                eff_numa,
                budget,
                uma_fold_active,
                pin_mode,
                !is_transient,
            )?;
            state_regions.insert(sname.clone(), owned.region);
            states.insert(sname.clone(), owned);
        }

        Ok((states, state_regions, byte_pool_states))
    }

    #[allow(clippy::too_many_arguments)]
    fn provision_states_pass_b(
        primary_ctx: &Arc<CudaContext>,
        device_contexts: &BTreeMap<u32, Arc<CudaContext>>,
        device_vmm_info: &BTreeMap<u32, (u64, u64)>,
        manifest: &Manifest,
        byte_pool_states: &[(&String, &StateSpec)],
        eval_env: &EvalEnv<'_>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        uma_active: bool,
        uma_unified_budget: Option<u64>,
        expert_cache_cap_bytes: Option<u64>,
        allocated: &AllocatedBuffers,
        states: &mut BTreeMap<String, OwnedState>,
        state_regions: &mut BTreeMap<String, StateRegion>,
    ) -> Result<(), MemError> {
        let transient_states: BTreeSet<&str> =
            manifest.programs.values().flat_map(|p| p.transient_vmm_states.iter().map(String::as_str)).collect();

        // Count remaining non-transient Pass B pools per device so multi-GPU manifests size each
        // GPU independently and transient `BytePool`s (e.g. `vision_scratch`) NEVER steal half of
        // free VRAM from `expert_cache` at startup.
        let mut pools_remaining_by_dev: BTreeMap<u32, u64> = BTreeMap::new();
        for &(sname, st) in byte_pool_states {
            let arena = manifest.arenas.get(st.arena());
            let is_transient_vmm =
                transient_states.contains(sname.as_str()) && matches!(arena, Some(Arena::VramVmm { .. }));
            if is_transient_vmm {
                continue;
            }
            if let Some(dev) = arena.and_then(Arena::device) {
                *pools_remaining_by_dev.entry(dev).or_insert(0) += 1;
            }
        }
        // Snapshot Pass A active VMM bytes per device before Pass B adds BytePools.
        let mut pass_a_vmm_by_dev: BTreeMap<u32, u64> = BTreeMap::new();
        for os in states.values() {
            if matches!(os.primary, StateBacking::Vmm(_)) {
                let entry = pass_a_vmm_by_dev.entry(os.device).or_insert(0);
                *entry = entry.saturating_add(os.region.active_bytes);
            }
        }
        let mut source_vram_by_dev: BTreeMap<u32, u64> = BTreeMap::new();
        for sname in &allocated.source_buffers {
            if let Some(vbuf) = allocated.vram_buffers.get(sname) {
                let dev = allocated.buffer_devices.get(sname).copied().unwrap_or(0);
                let entry = source_vram_by_dev.entry(dev).or_insert(0);
                *entry = entry.saturating_add(vbuf.bytes());
            }
        }

        for &(sname, st) in byte_pool_states {
            let StateSpec::BytePool { min_bytes, max_bytes, .. } = st else { unreachable!() };
            let arena = manifest.arenas.get(st.arena()).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{sname}` references unknown arena `{}`", st.arena()))
            })?;
            // Fail closed on non-VRAM `BytePool` arenas.
            let Some(state_device) = arena.device() else {
                return Err(MemError::InvalidArgument(format!(
                    "state `{sname}` must reside in a VRAM arena (`vram_static` or `vram_vmm`), got `{}`",
                    arena.tier()
                )));
            };
            let dev_ctx = device_contexts.get(&state_device).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{sname}` references unavailable CUDA device {state_device}"))
            })?;
            let (gran, total_vram_aligned) = device_vmm_info[&state_device];
            let manifest_chunk = match arena {
                Arena::VramVmm { chunk_mib, .. } => (*chunk_mib).saturating_mul(1024 * 1024).max(gran),
                _ => gran,
            };

            let upper = match max_bytes {
                Some(expr) => {
                    let raw = expr.eval(eval_env).map_err(|e| {
                        MemError::InvalidArgument(format!("state `{sname}` max_bytes eval failed: {e}"))
                    })?;
                    align_up(raw, gran).unwrap_or(u64::MAX)
                }
                None => u64::MAX,
            };

            let dev_pools_rem = pools_remaining_by_dev.get(&state_device).copied().unwrap_or(1).max(1);
            let pass_a_vmm_active_bytes = pass_a_vmm_by_dev.get(&state_device).copied().unwrap_or(0);
            let source_vram_bytes = source_vram_by_dev.get(&state_device).copied().unwrap_or(0);

            let dev_uma_active = uma_active || dev_ctx.is_integrated();
            let unfaulted_host =
                if dev_uma_active { allocated_unfaulted_host_pinned_bytes(allocated, states) } else { 0 };
            let raw_free_vram = if expert_cache_cap_bytes.is_none() {
                dev_ctx.mem_info().map(|(free, _)| free).unwrap_or(0)
            } else {
                0
            };
            // On UMA, subtract reserved-but-unfaulted `Pin-After-Fill` allocations from
            // `cuMemGetInfo_v2` so `expert_cache` never double-allocates the same physical RAM!
            let free_vram = raw_free_vram.saturating_sub(unfaulted_host);

            let backing_mult = if st.backing_arena().is_some() { 2u64 } else { 1u64 };
            let unified_used = allocated_uma_used_bytes(allocated, states);
            let aligned_min = align_up(*min_bytes, gran).unwrap_or(*min_bytes);

            let is_transient = transient_states.contains(sname.as_str());
            let is_vmm = matches!(arena, Arena::VramVmm { .. });
            let is_transient_vmm = is_transient && is_vmm;

            let (reserve_bytes, initial_bytes, vmm_chunk, effective_min_bytes) = if is_transient_vmm {
                // Skip eager mapping for transient `vram_vmm` `BytePool`s: reserve VA up to
                // `upper.min(total_vram_aligned)` with 0 physical bytes mapped at startup so
                // `expert_cache` receives 100% of available free VRAM.
                let va_cap = upper.min(total_vram_aligned).max(gran);
                let chunk = if va_cap >= manifest_chunk { manifest_chunk } else { gran };
                (va_cap, 0u64, chunk, 0u64)
            } else if let Some(uma_cap) = uma_unified_budget {
                let unified_remaining = uma_cap.saturating_sub(unified_used);
                if let Some(cap) = expert_cache_cap_bytes {
                    let aligned_cap = align_up(cap.max(gran), gran).unwrap_or(cap);
                    check_uma_budget(uma_unified_budget, unified_used, aligned_cap.saturating_mul(backing_mult))?;
                    let (r, i, c) = plan_byte_pool_vmm(
                        *min_bytes,
                        upper,
                        manifest_chunk,
                        gran,
                        total_vram_aligned,
                        free_vram,
                        dev_pools_rem,
                        pass_a_vmm_active_bytes,
                        source_vram_bytes,
                        Some(cap),
                    );
                    (r, i, c, *min_bytes)
                } else {
                    let per_pool_budget =
                        align_down(unified_remaining / dev_pools_rem.saturating_mul(backing_mult), gran);
                    if *min_bytes > 0 && per_pool_budget < aligned_min {
                        return Err(MemError::RamBudgetExceeded {
                            requested_bytes: aligned_min.saturating_mul(backing_mult),
                            remaining_bytes: unified_remaining,
                        });
                    }
                    if per_pool_budget < gran {
                        // `min_bytes == 0` and remaining unified budget is below one VMM chunk:
                        // reserve full VA ceiling with 0 initial physical bytes.
                        let va_cap = upper.min(total_vram_aligned);
                        let res = va_cap.max(gran);
                        (res, 0, gran, *min_bytes)
                    } else {
                        let capped_upper = upper.min(per_pool_budget);
                        let (_, init, chunk) = plan_byte_pool_vmm(
                            *min_bytes,
                            capped_upper,
                            manifest_chunk,
                            gran,
                            total_vram_aligned,
                            free_vram,
                            dev_pools_rem,
                            pass_a_vmm_active_bytes,
                            source_vram_bytes,
                            None,
                        );
                        let va_cap = upper.min(total_vram_aligned);
                        let elastic_headroom = pass_a_vmm_active_bytes.saturating_add(source_vram_bytes);
                        let res = init.saturating_add(elastic_headroom).min(va_cap).max(init).max(aligned_min);
                        (res, init, chunk, *min_bytes)
                    }
                }
            } else {
                let (r, i, c) = plan_byte_pool_vmm(
                    *min_bytes,
                    upper,
                    manifest_chunk,
                    gran,
                    total_vram_aligned,
                    free_vram,
                    dev_pools_rem,
                    pass_a_vmm_active_bytes,
                    source_vram_bytes,
                    expert_cache_cap_bytes,
                );
                (r, i, c, *min_bytes)
            };

            let eff_numa = if dev_ctx.device_ordinal() == primary_ctx.device_ordinal() {
                gpu_numa_node
            } else {
                dev_ctx.numa_node()
            };
            let uma_fold_active = dev_ctx.is_integrated() || uma_unified_budget.is_some();
            let owned = Self::provision_one_state(
                dev_ctx,
                state_device,
                manifest,
                sname,
                st,
                arena,
                reserve_bytes,
                initial_bytes,
                effective_min_bytes,
                vmm_chunk,
                None,
                StateGeometry::BytePool,
                Some(BytePoolMeta {
                    upper_bytes: upper,
                    explicit_cap_bytes: expert_cache_cap_bytes,
                    is_transient: is_transient_vmm,
                }),
                eff_numa,
                budget,
                uma_fold_active,
                PinMode::PinAfterFill,
                false,
            )?;
            state_regions.insert(sname.clone(), owned.region);
            states.insert(sname.clone(), owned);
            if !is_transient_vmm {
                if let Some(cnt) = pools_remaining_by_dev.get_mut(&state_device) {
                    *cnt = cnt.saturating_sub(1);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn provision_one_state(
        ctx: &Arc<CudaContext>,
        device: u32,
        manifest: &Manifest,
        sname: &str,
        st: &StateSpec,
        arena: &Arena,
        reserve_bytes: u64,
        initial_bytes: u64,
        min_bytes: u64,
        vmm_chunk: u64,
        backing_target_bytes: Option<u64>,
        geometry: StateGeometry,
        byte_pool_meta: Option<BytePoolMeta>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        uma_fold_active: bool,
        pin_mode: PinMode,
        zero_on_grow: bool,
    ) -> Result<OwnedState, MemError> {
        let (primary, base_dev_ptr, reserved_bytes, active_bytes) = match arena {
            Arena::VramVmm { .. } => {
                let pool = VramVmmPool::new_with_zero_on_grow(
                    Arc::clone(ctx),
                    reserve_bytes,
                    initial_bytes,
                    vmm_chunk,
                    zero_on_grow,
                )?;
                let base = pool.base_ptr();
                let res = pool.reserved_bytes();
                let act = pool.active_bytes();
                (StateBacking::Vmm(pool), base, res, act)
            }
            Arena::VramStatic { uma_fold, .. } => {
                let vbuf = if uma_fold_active && *uma_fold {
                    VramBuffer::alloc_uma_folded_zeroed_with_numa(
                        Arc::clone(ctx),
                        initial_bytes,
                        page_size() as u64,
                        gpu_numa_node,
                    )?
                } else {
                    VramBuffer::alloc_zeroed(Arc::clone(ctx), initial_bytes)?
                };
                let base = vbuf.dev_ptr();
                let bytes = vbuf.bytes();
                (StateBacking::Static(vbuf), base, bytes, bytes)
            }
            other => {
                return Err(MemError::InvalidArgument(format!(
                    "state `{sname}` requires a VRAM arena (`vram_static` or `vram_vmm`), got `{}`",
                    other.tier()
                )));
            }
        };

        let backing_req_bytes = backing_target_bytes.unwrap_or(active_bytes);
        let (host_backing, backing_host_ptr, backing_dev_ptr, backing_bytes, backing_readonly, backing_pinned) =
            if let Some(ba_name) = st.backing_arena() {
                match manifest.arenas.get(ba_name) {
                    Some(Arena::HostPinned { numa, pin_strategy, respect_ram_budget, .. }) => {
                        // Fail closed via `budget.try_reserve` if `--ram-budget` cannot fit
                        // mandatory state `backing_arena` (never silently drop to `(None, None, 0, 0)`).
                        let b_opt = if *respect_ram_budget { Some(budget) } else { None };
                        let req_usize = usize::try_from(backing_req_bytes).map_err(|_| {
                            MemError::InvalidArgument(format!(
                                "state `{sname}` host backing size {backing_req_bytes} exceeds usize"
                            ))
                        })?;
                        let defer_paged_backing_pin = matches!(st, StateSpec::PagedTokens { .. })
                            && *pin_strategy == PinStrategy::PinAfterFill
                            && pin_mode == PinMode::PinAfterFill
                            && active_bytes > 0;
                        let hreg = if *pin_strategy == PinStrategy::None {
                            // Lazy zero-on-first-touch anonymous mapping without upfront page-faulting
                            // or `cuMemHostRegister` when the backing arena opts out of GPU pinning.
                            let mut r = HostPinnedRegion::alloc_unpinned(
                                Arc::clone(ctx),
                                req_usize,
                                *numa,
                                gpu_numa_node,
                                b_opt,
                            )?;
                            r.set_allow_pin(false);
                            r
                        } else if defer_paged_backing_pin {
                            // Lazy `PinAfterFill` for `PagedTokens` overflow backing: reserve virtual
                            // address space & `--ram-budget` now (0 B physical RSS, 0 ms startup pin),
                            // then touch + `cuMemHostRegister_v2` on first actual overflow via
                            // `ensure_state_backing_pinned()`.
                            HostPinnedRegion::alloc_unpinned(Arc::clone(ctx), req_usize, *numa, gpu_numa_node, b_opt)?
                        } else {
                            HostPinnedRegion::alloc_pinned_zeroed(
                                Arc::clone(ctx),
                                req_usize,
                                *numa,
                                gpu_numa_node,
                                b_opt,
                            )?
                        };
                        let hp = hreg.host_ptr();
                        let dp = hreg.dev_ptr().unwrap_or(0);
                        let bb = hreg.logical_bytes() as u64;
                        let ro = hreg.is_readonly();
                        let pinned = hreg.is_pinned();
                        (Some(Arc::new(RwLock::new(hreg))), Some(hp), dp, bb, ro, pinned)
                    }
                    Some(other) => {
                        return Err(MemError::InvalidArgument(format!(
                            "state `{sname}` backing_arena `{ba_name}` must be `host_pinned`, got `{}`",
                            other.tier()
                        )));
                    }
                    None => {
                        return Err(MemError::InvalidArgument(format!(
                            "state `{sname}` references unknown backing_arena `{ba_name}`"
                        )));
                    }
                }
            } else {
                (None, None, 0, 0, false, false)
            };

        let region = StateRegion {
            base_dev_ptr,
            reserved_bytes,
            active_bytes,
            backing_host_ptr,
            backing_dev_ptr,
            backing_bytes,
        };
        Ok(OwnedState {
            region,
            device,
            min_bytes,
            geometry,
            primary,
            host_backing,
            host_backing_logical_bytes: backing_bytes,
            host_backing_readonly: backing_readonly,
            host_backing_pinned: AtomicBool::new(backing_pinned),
            byte_pool_meta,
        })
    }

    pub fn cuda_ctx(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Returns the retained [`CudaContext`] for logical GPU `device`, if provisioned.
    pub fn device_context(&self, device: u32) -> Option<&Arc<CudaContext>> {
        self.device_contexts.get(&device)
    }

    /// Returns all retained GPU device contexts keyed by logical device index.
    pub fn device_contexts(&self) -> &BTreeMap<u32, Arc<CudaContext>> {
        &self.device_contexts
    }

    fn device_context_or_err(&self, device: u32) -> Result<&Arc<CudaContext>, MemError> {
        self.device_contexts
            .get(&device)
            .ok_or_else(|| MemError::InvalidArgument(format!("CUDA device {device} is not provisioned")))
    }

    /// Returns the GPU device index owning VRAM buffer `name` (`None` for host/NVMe or unknown buffers).
    pub fn buffer_device(&self, name: &str) -> Option<u32> {
        self.buffer_devices.get(name).copied()
    }

    /// Returns the GPU device index owning persistent state `name` (`None` if unknown).
    pub fn state_device(&self, name: &str) -> Option<u32> {
        self.states.get(name).map(|os| os.device)
    }

    /// Returns the resolved minimum physical byte floor for persistent state `name` (`None` if unknown).
    pub fn state_min_bytes(&self, name: &str) -> Option<u64> {
        self.states.get(name).map(|os| os.min_bytes)
    }

    /// Returns `true` when unified-memory (UMA) accounting/folding mode is active.
    pub fn is_uma_mode(&self) -> bool {
        self.uma_active
    }

    /// Returns the active unified UMA memory budget in bytes (`None` in discrete-GPU mode).
    pub fn uma_unified_budget_bytes(&self) -> Option<u64> {
        self.uma_unified_budget
    }

    /// Returns total live unified memory bytes (`vram_static + vram_vmm + host_pinned + host_unpinned_anon + host_mapped`),
    /// excluding deferred read-only file-mmap candidates not yet reconciled into anonymous RAM.
    pub fn uma_unified_used_bytes(&self) -> u64 {
        let mut total = 0u64;
        for vbuf in self.vram_buffers.values() {
            total = total.saturating_add(vbuf.bytes());
        }
        for os in self.states.values() {
            total = total.saturating_add(os.region.active_bytes);
            if os.host_backing.is_some() && !os.host_backing_readonly {
                total = total.saturating_add(os.host_backing_logical_bytes);
            }
        }
        for (bname, hreg) in &self.host_pinned_buffers {
            let excluded_deferred = self.deferred_budget_buffers.contains(bname) && !hreg.has_budget_guard();
            if !hreg.is_readonly() && !excluded_deferred {
                total = total.saturating_add(hreg.logical_bytes() as u64);
            }
        }
        for arena in self.host_mapped_arenas.values() {
            total = total.saturating_add(arena.capacity_bytes() as u64);
        }
        total
    }

    fn current_unfaulted_host_pinned_bytes(&self) -> u64 {
        let mut total = 0u64;
        for (bname, hreg) in &self.host_pinned_buffers {
            let excluded_deferred = self.deferred_budget_buffers.contains(bname) && !hreg.has_budget_guard();
            if !hreg.is_pinned() && !hreg.is_readonly() && !excluded_deferred {
                total = total.saturating_add(hreg.logical_bytes() as u64);
            }
        }
        for os in self.states.values() {
            if os.host_backing.is_some() && !os.host_backing_pinned.load(Ordering::Acquire) && !os.host_backing_readonly
            {
                total = total.saturating_add(os.host_backing_logical_bytes);
            }
        }
        total
    }

    /// Issues an asynchronous cross-GPU peer copy of `bytes` from `(src_device, src_ptr)` to
    /// `(dst_device, dst_ptr)` on `stream` (backing `extern:peer_copy`).
    ///
    /// # Safety
    /// `src_ptr` and `dst_ptr` must be valid device allocations for `bytes` on `src_device` and
    /// `dst_device` respectively, and `stream` must be a valid `CUstream` (or null).
    pub unsafe fn peer_copy_async(
        &self,
        dst_device: u32,
        dst_ptr: CUdeviceptr,
        src_device: u32,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), MemError> {
        let dst_ctx = self.device_context_or_err(dst_device)?;
        let src_ctx = self.device_context_or_err(src_device)?;
        // SAFETY: Caller upholds all `CudaDriver::memcpy_peer_async` invariants.
        unsafe { self.ctx.driver().memcpy_peer_async(dst_ptr, dst_ctx, src_ptr, src_ctx, bytes, stream) }
    }

    pub fn mem_config(&self) -> MemConfig {
        self.mem_config
    }

    pub fn pin_mode(&self) -> PinMode {
        self.pin_mode
    }

    /// Resolved calibration values applied during allocation (used to bind `.kew` fingerprints).
    pub fn resolved_calib(&self) -> &BTreeMap<String, ConstValue> {
        &self.resolved_calib
    }

    /// Returns `true` when `BufferKind::Source` allocations were skipped upfront.
    pub fn source_buffers_skipped(&self) -> bool {
        self.source_buffers_skipped
    }

    /// Returns the live CUDA device minimum VMM allocation granularity in bytes (e.g. 2 MiB).
    pub fn vmm_granularity_bytes(&self) -> u64 {
        self.vmm_granularity_bytes
    }

    /// Returns the actual VMM physical chunk step in bytes for a `vram_vmm`-backed state,
    /// or `None` if `state_name` does not exist or is statically allocated.
    pub fn state_vmm_chunk_bytes(&self, state_name: &str) -> Option<u64> {
        match &self.states.get(state_name)?.primary {
            StateBacking::Vmm(pool) => Some(pool.chunk_bytes()),
            StateBacking::Static(_) => None,
        }
    }

    /// Returns the number of live physical VMM chunk handles mapped for `state_name`,
    /// or `None` if `state_name` is missing or statically allocated.
    pub fn vmm_chunk_count(&self, state_name: &str) -> Option<usize> {
        match &self.states.get(state_name)?.primary {
            StateBacking::Vmm(pool) => Some(pool.chunk_count()),
            StateBacking::Static(_) => None,
        }
    }

    /// Returns `true` when `state_name` is backed by elastic `vram_vmm` (`StateBacking::Vmm`).
    pub fn is_state_vmm(&self, state_name: &str) -> bool {
        self.states.get(state_name).is_some_and(|os| matches!(os.primary, StateBacking::Vmm(_)))
    }

    /// Snapshots live `active_bytes` across every elastic `vram_vmm` state (for VMM ledger resync).
    pub fn query_vmm_active_bytes(&self) -> BTreeMap<String, u64> {
        self.states
            .iter()
            .filter_map(|(name, os)| match &os.primary {
                StateBacking::Vmm(pool) => Some((name.clone(), pool.active_bytes())),
                StateBacking::Static(_) => None,
            })
            .collect()
    }

    pub fn ram_budget(&self) -> &Arc<RamBudgetLedger> {
        &self.budget
    }

    pub fn buffer(&self, name: &str) -> Option<&BufferAddr> {
        self.buffers.get(name)
    }

    pub fn buffers(&self) -> &BTreeMap<String, BufferAddr> {
        &self.buffers
    }

    pub fn state(&self, name: &str) -> Option<&StateRegion> {
        self.state_regions.get(name)
    }

    pub fn states(&self) -> &BTreeMap<String, StateRegion> {
        &self.state_regions
    }

    pub fn is_overflowed(&self, buf_name: &str) -> bool {
        self.overflowed_buffers.contains(buf_name)
    }

    pub fn nvme_engine(&self, arena_name: &str) -> Option<&NvmeDirectEngine> {
        self.nvme_engines.get(arena_name).map(Arc::as_ref)
    }

    pub fn default_nvme_engine(&self) -> &NvmeDirectEngine {
        &self.default_nvme_engine
    }

    /// Sets the directory used to materialize 4096B-aligned `O_DIRECT` backing files
    /// when raw `.safetensors` buffers overflow `--ram-budget` to `nvme_direct`.
    pub fn set_nvme_spill_dir(&mut self, dir: impl Into<PathBuf>) {
        self.nvme_spill_dir = dir.into();
    }

    pub fn nvme_spill_dir(&self) -> &Path {
        &self.nvme_spill_dir
    }

    /// Returns the active 4096B-aligned `O_DIRECT` [`NvmeBacking`] for an `nvme_direct`
    /// or `--ram-budget`-overflowed buffer, if materialized/opened as a single file.
    pub fn nvme_backing(&self, buf_name: &str) -> Option<&NvmeBacking> {
        self.nvme_backings.get(buf_name).map(Arc::as_ref)
    }

    /// Returns the active zero-copy multi-shard `O_DIRECT` [`SegmentedNvmeBacking`] for an
    /// `nvme_direct` or `--ram-budget`-overflowed `.safetensors` weight buffer, if active.
    pub fn segmented_nvme_backing(&self, buf_name: &str) -> Option<&SegmentedNvmeBacking> {
        self.segmented_nvme_backings.get(buf_name).map(Arc::as_ref)
    }

    /// Returns the active zero-copy multi-segment read-only file mapping [`SegmentedFileMmap`]
    /// for a gather-only `PinStrategy::None` weight buffer, if active.
    pub fn segmented_file_mmap(&self, buf_name: &str) -> Option<&SegmentedFileMmap> {
        self.segmented_file_mmaps.get(buf_name).map(Arc::as_ref)
    }

    /// Clones a lightweight lock-free [`NvmeGatherHandle`] for `buf_name` if it is backed by
    /// `O_DIRECT` NVMe or a read-only file mapping, allowing concurrent workers to release any
    /// `MemoryManager` lock before performing blocking disk I/O.
    pub fn nvme_gather_handle(&self, buf_name: &str) -> Option<NvmeGatherHandle> {
        if let Some(backing) = self.nvme_backings.get(buf_name) {
            let engine = self
                .nvme_buffer_arenas
                .get(buf_name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            return Some(NvmeGatherHandle::Direct { engine: Arc::clone(engine), backing: Arc::clone(backing) });
        }
        if let Some(backing) = self.segmented_nvme_backings.get(buf_name) {
            let engine = self
                .nvme_buffer_arenas
                .get(buf_name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            return Some(NvmeGatherHandle::SegmentedDirect {
                engine: Arc::clone(engine),
                backing: Arc::clone(backing),
            });
        }
        if let Some(mmap) = self.segmented_file_mmaps.get(buf_name) {
            return Some(NvmeGatherHandle::SegmentedMmap { mmap: Arc::clone(mmap) });
        }
        None
    }

    /// Returns whether a `vram_vmm` state zeroes newly mapped physical chunks on grow.
    pub fn state_vmm_zero_on_grow(&self, state_name: &str) -> Option<bool> {
        match &self.states.get(state_name)?.primary {
            StateBacking::Vmm(pool) => Some(pool.zero_on_grow()),
            StateBacking::Static(_) => None,
        }
    }

    /// Executes `extern:nvme_gather_fixed` for `workers(device="nvme")`.
    ///
    /// - If `buf_name` is backed on NVMe (single-file [`NvmeBacking`] or direct zero-copy
    ///   [`SegmentedNvmeBacking`] over `.safetensors` shards), performs batched 4096B
    ///   sector-deduplicated `io_uring`/AIO `O_DIRECT` reads directly into `dst_host_ptr`
    ///   with cooperative `cancel` support.
    /// - If `buf_name` is backed by a multi-segment read-only file mapping ([`SegmentedFileMmap`])
    ///   or remained resident in `host_pinned` RAM, serves the gather directly via host `memcpy`
    ///   with the exact same interface!
    ///
    /// # Safety
    /// `[dst_host_ptr, dst_host_ptr + byte_offsets.len() * row_bytes)` must be valid writable memory.
    pub unsafe fn nvme_gather_fixed(
        &self,
        buf_name: &str,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, MemError> {
        if let Some(backing) = self.nvme_backings.get(buf_name) {
            let engine = self
                .nvme_buffer_arenas
                .get(buf_name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` bytes.
            return unsafe { engine.gather_fixed(backing, byte_offsets, row_bytes, dst_host_ptr, cancel) };
        }
        if let Some(seg_backing) = self.segmented_nvme_backings.get(buf_name) {
            let engine = self
                .nvme_buffer_arenas
                .get(buf_name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` bytes.
            return unsafe {
                engine.gather_fixed_segmented(seg_backing, byte_offsets, row_bytes, dst_host_ptr, cancel)
            };
        }
        if let Some(seg_mmap) = self.segmented_file_mmaps.get(buf_name) {
            // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` bytes.
            return unsafe { seg_mmap.gather_fixed(byte_offsets, row_bytes, dst_host_ptr, cancel) };
        }

        // Transparent RAM fast-path when buffer did not overflow `--ram-budget`.
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: true,
            });
        }
        byte_offsets.len().checked_mul(row_bytes).ok_or_else(|| {
            MemError::InvalidArgument("nvme_gather_fixed(ram) destination byte extent overflow".into())
        })?;
        let addr = self
            .buffers
            .get(buf_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown buffer `{buf_name}`")))?;
        let src_base = addr.host_ptr.ok_or_else(|| {
            MemError::InvalidArgument(format!(
                "buffer `{buf_name}` has neither NvmeBacking nor host_ptr (call load_weights first)"
            ))
        })?;
        let row_u64 = row_bytes as u64;
        for (i, &off) in byte_offsets.iter().enumerate() {
            if off.checked_add(row_u64).is_none_or(|e| e > addr.bytes) {
                return Err(MemError::InvalidArgument(format!(
                    "nvme_gather_fixed(ram) req[{i}] [{off}, +{row_u64}) exceeds `{buf_name}` ({} B)",
                    addr.bytes
                )));
            }
            let dst_off = i
                .checked_mul(row_bytes)
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed(ram) dst offset overflow".into()))?;
            let src_off = usize::try_from(off)
                .map_err(|_| MemError::InvalidArgument("nvme_gather_fixed(ram) src offset exceeds usize".into()))?;
            // SAFETY: Bounds check above verifies `[off, off + row_bytes) <= addr.bytes`, and
            // caller guarantees `dst_host_ptr` is non-overlapping with `byte_offsets.len() * row_bytes` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src_base.add(src_off), dst_host_ptr.add(dst_off), row_bytes);
            }
        }
        Ok(NvmeGatherStats {
            rows_requested: byte_offsets.len(),
            unique_sectors_read: 0,
            bytes_read_odirect: 0,
            cancelled: false,
        })
    }

    /// Clones a lock-free [`StateBackingOdirectHandle`] for `state_name`'s `host_pinned` backing
    /// pool so callers (such as `SharedExec`) can release outer `MemoryManager` locks before
    /// performing blocking `O_DIRECT` spill I/O.
    pub fn state_backing_odirect_handle(&self, state_name: &str) -> Result<StateBackingOdirectHandle, MemError> {
        let owned = self
            .states
            .get(state_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
        let backing = owned.host_backing.as_ref().ok_or_else(|| {
            MemError::InvalidArgument(format!("state `{state_name}` has no host_pinned backing pool allocated"))
        })?;
        Ok(StateBackingOdirectHandle {
            engine: Arc::clone(&self.default_nvme_engine),
            backing: Arc::clone(backing),
            cap_bytes: owned.region.backing_bytes,
        })
    }

    /// Prepares a lock-free [`StateBackingOdirectHandle`] for `O_DIRECT` restore, validating
    /// `[byte_offset, byte_offset + logical_bytes) <= cap_bytes` BEFORE lazily pinning
    /// `state_name`'s `host_backing` so out-of-bounds calls never trigger eager multi-GiB RSS faults.
    pub fn prepare_state_backing_restore_handle(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
    ) -> Result<StateBackingOdirectHandle, MemError> {
        let handle = self.state_backing_odirect_handle(state_name)?;
        if byte_offset.checked_add(logical_bytes).is_none_or(|end| end > handle.cap_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "restore slice [{byte_offset}, +{logical_bytes}) exceeds state `{state_name}` backing ({} B)",
                handle.cap_bytes
            )));
        }
        if logical_bytes > 0 {
            let _ = self.ensure_state_backing_pinned(state_name)?;
        }
        Ok(handle)
    }

    /// Zero-double-buffer `O_DIRECT` spill of a state's entire `host_pinned` backing pool
    /// (`backing_bytes`) to `path` in 16 MiB chunks. Returns aligned `disk_bytes` written.
    pub fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, MemError> {
        let handle = self.state_backing_odirect_handle(state_name)?;
        handle.spill_slice(state_name, 0, handle.cap_bytes(), path)
    }

    /// Zero-double-buffer `O_DIRECT` spill of a per-session byte slice
    /// `[byte_offset, byte_offset + logical_bytes)` inside a state's `host_pinned` backing pool.
    pub fn spill_state_backing_slice_odirect(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, MemError> {
        let handle = self.state_backing_odirect_handle(state_name)?;
        handle.spill_slice(state_name, byte_offset, logical_bytes, path)
    }

    /// Zero-double-buffer `O_DIRECT` restore from `path` directly into a state's entire
    /// `host_pinned` backing pool (`backing_bytes`) in 16 MiB chunks (zero temporary heap copy,
    /// zero double-RSS spike!).
    pub fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, MemError> {
        let backing_bytes = self
            .states
            .get(state_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?
            .region
            .backing_bytes;
        self.restore_state_backing_slice_odirect(state_name, 0, backing_bytes, path)
    }

    /// Zero-double-buffer `O_DIRECT` restore from `path` directly into a per-session byte slice
    /// `[byte_offset, byte_offset + logical_bytes)` inside a state's `host_pinned` backing pool.
    pub fn restore_state_backing_slice_odirect(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, MemError> {
        let handle = self.prepare_state_backing_restore_handle(state_name, byte_offset, logical_bytes)?;
        handle.restore_slice(state_name, byte_offset, logical_bytes, path)
    }

    /// Typed physical memory breakdown across GPU static/VMM and host pinned/unpinned/mmap/mapped
    /// categories, splitting `StateBacking::Static` vs `Vmm` and including `OwnedState.host_backing`.
    pub fn tier_bytes_breakdown(&self) -> TierBytesBreakdown {
        let mut out = TierBytesBreakdown::default();
        for vbuf in self.vram_buffers.values() {
            out.vram_static = out.vram_static.saturating_add(vbuf.bytes());
        }
        for os in self.states.values() {
            match &os.primary {
                StateBacking::Static(vbuf) => {
                    out.vram_static = out.vram_static.saturating_add(vbuf.bytes());
                }
                StateBacking::Vmm(pool) => {
                    out.vram_vmm = out.vram_vmm.saturating_add(pool.active_bytes());
                }
            }
            if os.host_backing.is_some() {
                let bytes = os.host_backing_logical_bytes;
                if os.host_backing_readonly {
                    out.host_file_mmap = out.host_file_mmap.saturating_add(bytes);
                } else if os.host_backing_pinned.load(Ordering::Acquire) {
                    out.host_pinned = out.host_pinned.saturating_add(bytes);
                } else {
                    out.host_unpinned_anon = out.host_unpinned_anon.saturating_add(bytes);
                }
            }
        }
        for reg in self.host_pinned_buffers.values() {
            let bytes = reg.logical_bytes() as u64;
            if reg.is_readonly() {
                out.host_file_mmap = out.host_file_mmap.saturating_add(bytes);
            } else if reg.is_pinned() {
                out.host_pinned = out.host_pinned.saturating_add(bytes);
            } else {
                out.host_unpinned_anon = out.host_unpinned_anon.saturating_add(bytes);
            }
        }
        for seg in self.segmented_file_mmaps.values() {
            out.host_file_mmap = out.host_file_mmap.saturating_add(seg.logical_bytes());
        }
        for arena in self.host_mapped_arenas.values() {
            out.host_mapped = out.host_mapped.saturating_add(arena.capacity_bytes() as u64);
        }
        out
    }

    /// Total bytes currently allocated across `(vram_static, vram_vmm, host_pinned, host_mapped)`.
    ///
    /// - `vram_static` includes both `vram_static` buffers and `StateBacking::Static` states.
    /// - `vram_vmm` includes ONLY physically mapped `StateBacking::Vmm` states.
    /// - `host_pinned` includes CUDA-pinned buffers AND pinned `OwnedState.host_backing`
    ///   (excluding `FileMmapReadOnly` and unpinned anonymous buffers, inspectable via
    ///   [`Self::tier_bytes_breakdown`] and [`Self::file_mmap_bytes`]).
    pub fn tier_bytes(&self) -> (u64, u64, u64, u64) {
        let b = self.tier_bytes_breakdown();
        (b.vram_static, b.vram_vmm, b.host_pinned, b.host_mapped)
    }

    /// Total logical bytes currently backed by read-only file-mmapped weight regions.
    pub fn file_mmap_bytes(&self) -> u64 {
        self.tier_bytes_breakdown().host_file_mmap
    }

    /// Monotonic layout epoch bumped on every pointer- or mapping-changing mutation (lazy pinning,
    /// source release, file-mmap transitions, overflow reallocation). Execution engines compare
    /// this value before graph replay so stale device/host pointers are never dereferenced.
    pub fn layout_epoch(&self) -> u64 {
        self.layout_epoch.load(Ordering::Acquire)
    }

    /// Returns `true` when unified memory (UMA) accounting and `uma_fold` folding are active.
    pub fn is_uma_active(&self) -> bool {
        self.uma_active
    }

    #[inline]
    fn bump_layout_epoch(&self) {
        self.layout_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Dynamically resizes a `vram_vmm` state's physically mapped bytes while keeping
    /// `base_dev_ptr` invariant! Returns the updated live `active_bytes` (for `fill: "state_capacity"`).
    ///
    /// Fails closed on `StateBacking::Static` whenever `target_bytes != vbuf.bytes()`.
    pub fn set_state_active_bytes(&mut self, name: &str, target_bytes: u64) -> Result<u64, MemError> {
        let uma_budget = self.uma_unified_budget;
        let current_uma_used = uma_budget.map(|_| self.uma_unified_used_bytes()).unwrap_or(0);
        let (res, need_backing_pin) = {
            let owned = self
                .states
                .get_mut(name)
                .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
            match &mut owned.primary {
                StateBacking::Vmm(pool) => {
                    if let Some(cap) = uma_budget {
                        let aligned_target = align_up(target_bytes, pool.granularity())
                            .ok_or_else(|| MemError::InvalidArgument("VMM grow_to target overflow".into()))?;
                        if aligned_target > pool.active_bytes() {
                            let delta = aligned_target - pool.active_bytes();
                            check_uma_budget(Some(cap), current_uma_used, delta)?;
                        }
                    }
                    let res = pool.resize_to(target_bytes);
                    let live = pool.active_bytes();
                    owned.region.active_bytes = live;
                    let need_pin = live == 0 && owned.region.backing_bytes > 0 && owned.region.backing_dev_ptr == 0;
                    if let Some(sr) = self.state_regions.get_mut(name) {
                        sr.active_bytes = live;
                    }
                    (res, need_pin)
                }
                StateBacking::Static(vbuf) => {
                    if target_bytes != vbuf.bytes() {
                        return Err(MemError::InvalidArgument(format!(
                            "static state `{name}` cannot resize from {} B to {target_bytes} B (requires `vram_vmm` arena)",
                            vbuf.bytes()
                        )));
                    }
                    (Ok(vbuf.bytes()), false)
                }
            }
        };
        if need_backing_pin {
            // Primary VRAM shrunk to 0: materialize lazy host backing pin immediately so
            // GPU kernels accessing page 0.. in host backing observe a live `backing_dev_ptr`.
            let _ = self.ensure_state_backing_pinned(name)?;
        }
        res
    }

    /// Zeroes buffer `name` without eagerly faulting unpinned (`pin_strategy: "none"`) anonymous
    /// host pages into physical RSS (`HostPinnedRegion::reset_zero` uses `madvise(MADV_DONTNEED)`).
    /// Fails closed on read-only file-mmapped or `nvme_direct` buffers.
    pub fn zero_buffer(&mut self, name: &str) -> Result<(), MemError> {
        let addr =
            *self.buffers.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown buffer `{name}`")))?;
        if let Some(hreg) = self.host_pinned_buffers.get_mut(name) {
            return hreg.reset_zero();
        }
        if let Some(vbuf) = self.vram_buffers.get_mut(name) {
            return vbuf.zero_mut();
        }
        if let Some(hp) = addr.host_ptr {
            if !hp.is_null() && addr.bytes > 0 {
                let len = usize::try_from(addr.bytes)
                    .map_err(|_| MemError::InvalidArgument(format!("buffer `{name}` zero len exceeds usize")))?;
                // SAFETY: `&mut self` grants exclusive writable access to `host_mapped` `[hp, +len)`.
                unsafe {
                    std::ptr::write_bytes(hp, 0, len);
                }
            }
            return Ok(());
        }
        Err(MemError::InvalidArgument(format!("cannot zero buffer `{name}` on read-only tier `{}`", addr.tier)))
    }

    /// Zeroes a persistent state's optional host `backing_arena` without faulting unpinned
    /// (`pin_strategy: "none"` or lazy `PinAfterFill`) pages into physical RSS
    /// (`madvise(MADV_DONTNEED)` for unpinned anonymous mappings; in-place zeroing for CUDA-pinned backings).
    pub fn zero_state_backing(&mut self, name: &str) -> Result<(), MemError> {
        let owned =
            self.states.get_mut(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        if let Some(ref hreg_lock) = owned.host_backing {
            hreg_lock.write().unwrap_or_else(|e| e.into_inner()).reset_zero()?;
        }
        Ok(())
    }

    /// Lazily touches and pins a persistent state's `PinStrategy::PinAfterFill` `host_backing`
    /// on first actual overflow (updating `backing_dev_ptr` in `states` and `state_regions`).
    ///
    /// Returns `Ok(true)` when `backing_dev_ptr` transitioned from `0` to a live CUDA device
    /// pointer (callers with captured CUDA Graphs MUST invalidate cached graphs), or `Ok(false)`
    /// if the state has no backing, is already pinned, or opts out of pinning (`PinStrategy::None`).
    pub fn ensure_state_backing_pinned(&mut self, name: &str) -> Result<bool, MemError> {
        let owned =
            self.states.get_mut(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        let Some(ref hreg_lock) = owned.host_backing else {
            return Ok(false);
        };
        let mut hreg = hreg_lock.write().unwrap_or_else(|e| e.into_inner());
        if !hreg.allows_pin() || hreg.is_pinned() {
            return Ok(false);
        }
        hreg.touch_pages_zero();
        let dp = hreg.pin()?;
        let is_pinned = hreg.is_pinned();
        drop(hreg);
        owned.host_backing_pinned.store(is_pinned, Ordering::Release);
        owned.region.backing_dev_ptr = dp;
        if let Some(sr) = self.state_regions.get_mut(name) {
            sr.backing_dev_ptr = dp;
        }
        if dp != 0 {
            self.bump_layout_epoch();
        }
        Ok(dp != 0)
    }

    /// Step 1 of the 5-step CUDA Graph execution lifecycle: resets ALL `reset_before_exec`
    /// mailbox signal buffers on Host with `SeqCst` memory ordering before every launch/replay.
    pub fn reset_mailboxes(&self) {
        for arena in self.host_mapped_arenas.values() {
            arena.reset_before_exec_all();
        }
    }

    /// Ensures any deferred `PinAfterFill` `host_pinned` buffers whose arena allows pinning
    /// (`pin_strategy != "none"`) are pinned and have valid `dev_ptr`.
    pub fn pin_all_host_pinned(&mut self) -> Result<(), MemError> {
        let empty = BTreeSet::new();
        self.pin_host_pinned_excluding(&empty)
    }

    /// Like [`Self::pin_all_host_pinned`], skipping buffers named in `excluded` (used during
    /// Phase 1 of staged `Source -> derive -> release` loading so deferred host weights stay
    /// unfaulted at 0 B RSS until Phase 2). Also pins any lazily unpinned `UmaFolded` VRAM buffers.
    pub fn pin_host_pinned_excluding(&mut self, excluded: &BTreeSet<String>) -> Result<(), MemError> {
        let mut any_changed = false;
        let res = (|| -> Result<(), MemError> {
            for (name, reg) in &mut self.host_pinned_buffers {
                if excluded.contains(name) {
                    continue;
                }
                if reg.allows_pin() && !reg.is_pinned() {
                    reg.touch_pages_zero();
                    let dp = reg.pin()?;
                    if let Some(addr) = self.buffers.get_mut(name) {
                        addr.dev_ptr = dp;
                    }
                    any_changed = true;
                }
            }
            for (name, vbuf) in &mut self.vram_buffers {
                if excluded.contains(name) {
                    continue;
                }
                if vbuf.is_uma_folded() && !vbuf.is_pinned() {
                    let (dp, _) = vbuf.pin_zeroed()?;
                    if let Some(addr) = self.buffers.get_mut(name) {
                        addr.dev_ptr = dp;
                    }
                    any_changed = true;
                }
            }
            Ok(())
        })();
        if any_changed {
            self.bump_layout_epoch();
        }
        res
    }

    /// Releases all `BufferKind::Source` allocations across all tiers (`vram_static`,
    /// `host_pinned`, `host_mapped`, `nvme_direct`) once `derive: true` programs finish
    /// (or when loading from a post-`derive` `.kew` cache).
    ///
    /// Automatically refunds any released `host_pinned` and source-only `host_mapped`
    /// reservations in [`RamBudgetLedger`] and removes released entries from [`Self::buffers`].
    /// Call [`Self::reclaim_free_vram_for_byte_pools`] afterward to grow auto-sized `BytePool`s
    /// into any freed `Source` VRAM. Idempotent if called again.
    pub fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        if self.source_buffers.is_empty() {
            return Ok(0);
        }
        let needs_gpu_sync = self.source_buffers.iter().any(|name| {
            self.vram_buffers.contains_key(name)
                || self.host_pinned_buffers.contains_key(name)
                || self.host_mapped_buffer_arenas.contains_key(name)
        });
        if needs_gpu_sync {
            for dev_ctx in self.device_contexts.values() {
                dev_ctx.synchronize()?;
            }
        }

        let to_release = std::mem::take(&mut self.source_buffers);
        let mut freed_bytes = 0u64;
        let mut touched_mapped_arenas: BTreeSet<String> = BTreeSet::new();

        for bname in to_release {
            let removed_addr = self.buffers.remove(&bname);
            self.buffer_devices.remove(&bname);
            if let Some(vbuf) = self.vram_buffers.remove(&bname) {
                freed_bytes = freed_bytes.saturating_add(vbuf.bytes());
            }
            if let Some(hreg) = self.host_pinned_buffers.remove(&bname) {
                // Dropping `hreg` unregisters CUDA pinning, unmaps pages, and drops `RamBudgetGuard`.
                freed_bytes = freed_bytes.saturating_add(hreg.logical_bytes() as u64);
            }
            if let Some(aname) = self.host_mapped_buffer_arenas.remove(&bname) {
                if let (Some(addr), Some(arena)) = (removed_addr, self.host_mapped_arenas.get_mut(&aname)) {
                    if let Some(hp) = addr.host_ptr {
                        arena.remove_reset_at(hp as usize);
                    }
                }
                touched_mapped_arenas.insert(aname);
            }
            if let Some(backing) = self.nvme_backings.remove(&bname) {
                if backing.temp_owned {
                    freed_bytes = freed_bytes.saturating_add(backing.disk_bytes);
                }
            }
            self.segmented_nvme_backings.remove(&bname);
            self.segmented_file_mmaps.remove(&bname);
            self.nvme_buffer_arenas.remove(&bname);
            self.overflowed_buffers.remove(&bname);
            self.deferred_budget_buffers.remove(&bname);
            self.deferred_overflow_arenas.remove(&bname);
        }

        let mut released_any = false;
        for aname in touched_mapped_arenas {
            let still_in_use = self.host_mapped_buffer_arenas.values().any(|a| a == &aname);
            if !still_in_use {
                if let Some(arena) = self.host_mapped_arenas.remove(&aname) {
                    // Dropping `arena` releases CUDA registration, unmaps pages, and drops `RamBudgetGuard`.
                    freed_bytes = freed_bytes.saturating_add(arena.capacity_bytes() as u64);
                    released_any = true;
                }
            }
        }

        if freed_bytes > 0 || released_any {
            self.bump_layout_epoch();
        }
        Ok(freed_bytes)
    }

    /// Grows auto-sized `vram_vmm` `BytePool` states into GPU VRAM freed after
    /// [`Self::release_source_buffers`] (keeping `base_dev_ptr` invariant and respecting
    /// `AUTO_VRAM_HEADROOM_BYTES` and declared `max_bytes`).
    ///
    /// Returns the total newly mapped physical VRAM bytes across all grown `BytePool`s.
    pub fn reclaim_free_vram_for_byte_pools(&mut self) -> Result<u64, MemError> {
        let mut auto_pools_by_dev: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        for (name, os) in &self.states {
            let Some(meta) = os.byte_pool_meta else {
                continue;
            };
            if meta.explicit_cap_bytes.is_some() || meta.is_transient {
                continue;
            }
            if let StateBacking::Vmm(pool) = &os.primary {
                if pool.active_bytes() < pool.reserved_bytes().min(meta.upper_bytes) {
                    auto_pools_by_dev.entry(os.device).or_default().push(name.clone());
                }
            }
        }
        if auto_pools_by_dev.is_empty() {
            return Ok(0);
        }

        let mut total_grown = 0u64;
        for (dev_id, auto_pools) in auto_pools_by_dev {
            let Some(dev_ctx) = self.device_contexts.get(&dev_id).cloned() else {
                continue;
            };
            let (raw_free_vram, _total_vram) = dev_ctx.mem_info()?;
            let unfaulted_host =
                if self.uma_active || dev_ctx.is_integrated() { self.current_unfaulted_host_pinned_bytes() } else { 0 };
            let free_vram = raw_free_vram.saturating_sub(unfaulted_host);
            let gran = VramVmmPool::query_granularity(&dev_ctx).unwrap_or(self.vmm_granularity_bytes).max(1);
            let mut avail = align_down(free_vram.saturating_sub(AUTO_VRAM_HEADROOM_BYTES), gran);
            if let Some(uma_cap) = self.uma_unified_budget {
                let uma_rem = align_down(uma_cap.saturating_sub(self.uma_unified_used_bytes()), gran);
                avail = avail.min(uma_rem);
            }
            if avail == 0 {
                continue;
            }

            let per_pool_add = avail / (auto_pools.len() as u64);
            for name in auto_pools {
                let Some(owned) = self.states.get_mut(&name) else {
                    continue;
                };
                let Some(meta) = owned.byte_pool_meta else {
                    continue;
                };
                let StateBacking::Vmm(pool) = &mut owned.primary else {
                    continue;
                };
                let cur = pool.active_bytes();
                let ceiling = pool.reserved_bytes().min(meta.upper_bytes);
                if cur >= ceiling {
                    continue;
                }
                let chunk = pool.chunk_bytes().max(gran);
                let desired = cur.saturating_add(per_pool_add).min(ceiling);
                let target = if desired == ceiling { desired } else { align_down(desired, chunk).max(cur) };
                if target <= cur {
                    continue;
                }
                let new_active = pool.grow_to(target)?;
                owned.region.active_bytes = new_active;
                if let Some(sr) = self.state_regions.get_mut(&name) {
                    sr.active_bytes = new_active;
                }
                total_grown = total_grown.saturating_add(new_active.saturating_sub(cur));
            }
        }

        Ok(total_grown)
    }

    /// Reconciles a `host_pinned` buffer prior to writing anonymous bytes (deferred budget
    /// accounting and `FileMmapReadOnly` reload).
    ///
    /// Returns `Ok(true)` if the buffer is ready for writable anonymous host loading, or
    /// `Ok(false)` if `--ram-budget` was exceeded and the buffer cleanly overflowed to its
    /// configured `overflow_arena` (`NvmeDirect`).
    fn reconcile_host_pinned_for_write(&mut self, bname: &str) -> Result<bool, MemError> {
        let needs_budget = self.deferred_budget_buffers.contains(bname);
        let already_guarded = self.host_pinned_buffers.get(bname).is_some_and(HostPinnedRegion::has_budget_guard);
        let buf_bytes = self
            .buffers
            .get(bname)
            .map(|a| a.bytes)
            .ok_or_else(|| MemError::Weights(format!("unallocated buffer `{bname}`")))?;

        let guard = if needs_budget && !already_guarded {
            let uma_used = self.uma_unified_used_bytes();
            let uma_check = check_uma_budget(self.uma_unified_budget, uma_used, buf_bytes);
            let res = uma_check.and_then(|()| self.budget.try_reserve(buf_bytes));
            match res {
                Ok(g) => Some(g),
                Err(MemError::RamBudgetExceeded { requested_bytes, remaining_bytes }) => {
                    if let Some(ov_arena) = self.deferred_overflow_arenas.remove(bname) {
                        self.deferred_budget_buffers.remove(bname);
                        self.host_pinned_buffers.remove(bname);
                        self.overflowed_buffers.insert(bname.to_string());
                        self.nvme_buffer_arenas.insert(bname.to_string(), ov_arena);
                        if let Some(addr) = self.buffers.get_mut(bname) {
                            addr.host_ptr = None;
                            addr.dev_ptr = 0;
                            addr.tier = ArenaTier::NvmeDirect;
                            addr.align = addr.align.max(KEW_ALIGN_BYTES);
                        }
                        self.bump_layout_epoch();
                        return Ok(false);
                    }
                    return Err(MemError::RamBudgetExceeded { requested_bytes, remaining_bytes });
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        let hreg = self
            .host_pinned_buffers
            .get_mut(bname)
            .ok_or_else(|| MemError::Weights(format!("missing host_pinned region `{bname}`")))?;
        let was_ro = hreg.is_readonly();
        if was_ro {
            // Budget guard was already reserved above if needed; pass `None` here and attach below.
            hreg.ensure_writable_anon(None)?;
        }
        if let Some(g) = guard {
            hreg.attach_budget_guard(g);
        }
        if was_ro {
            if let Some(addr) = self.buffers.get_mut(bname) {
                addr.host_ptr = Some(hreg.host_ptr());
                addr.dev_ptr = hreg.dev_ptr().unwrap_or(0);
                addr.align = hreg.align() as u64;
            }
            self.bump_layout_epoch();
        }
        Ok(true)
    }

    /// Loads all bound `weight` / `source` buffers using default [`LoadOptions`].
    pub fn load_weights(&mut self, verified: &Verified, weights_dir: &Path) -> Result<WeightLoadStats, MemError> {
        let opts = LoadOptions { pin_mode: self.pin_mode, pre_evict_page_cache: false, num_threads: None };
        self.load_weights_with_options(verified, weights_dir, opts)
    }

    /// Loads all bound `weight` / `source` buffers from `weights_dir` (auto-detecting `.kew`
    /// 4096B-aligned container vs HuggingFace `.safetensors`), pipelining multi-threaded
    /// `pread` + `POSIX_FADV_DONTNEED` with background `cuMemHostRegister_v2` Pin-After-Fill
    /// and reusable double-buffered pinned-staging H2D for `vram_static`!
    pub fn load_weights_with_options(
        &mut self,
        verified: &Verified,
        weights_dir: &Path,
        opts: LoadOptions,
    ) -> Result<WeightLoadStats, MemError> {
        self.load_weights_with_overlays(verified, weights_dir, &[], opts)
    }

    /// Loads all bound `weight` / `source` buffers from `primary_dir` plus zero or more
    /// prefixed `.safetensors` overlay checkpoints (e.g. `&[("draft::", draft_dir)]`).
    pub fn load_weights_with_overlays(
        &mut self,
        verified: &Verified,
        primary_dir: &Path,
        overlays: &[(&str, &Path)],
        opts: LoadOptions,
    ) -> Result<WeightLoadStats, MemError> {
        self.load_weights_hybrid(verified, primary_dir, overlays, None, opts)
    }

    /// Unified hybrid weight loader supporting:
    /// - Full or post-`derive` `.kew` primary directory (+ optional `.safetensors` overlays),
    /// - Selective `.kew` cache (`kew_cache: Some(dir)`) overlaid with HuggingFace `.safetensors`
    ///   `primary_dir` (+ optional overlays): fails closed if explicit `kew_cache` lacks `index.json`,
    /// - Pure HuggingFace `.safetensors` (+ optional overlays).
    pub fn load_weights_hybrid(
        &mut self,
        verified: &Verified,
        primary_dir: &Path,
        overlays: &[(&str, &Path)],
        kew_cache: Option<&Path>,
        opts: LoadOptions,
    ) -> Result<WeightLoadStats, MemError> {
        self.load_weights_hybrid_with_context(verified, primary_dir, overlays, kew_cache, opts, None)
    }

    /// Like [`Self::load_weights_hybrid`], accepting an optional explicit [`KewFingerprintContext`]
    /// (e.g. binding `safetensors_sources_digest` alongside `self.resolved_calib()`).
    pub fn load_weights_hybrid_with_context(
        &mut self,
        verified: &Verified,
        primary_dir: &Path,
        overlays: &[(&str, &Path)],
        kew_cache: Option<&Path>,
        opts: LoadOptions,
        kew_ctx: Option<&KewFingerprintContext<'_>>,
    ) -> Result<WeightLoadStats, MemError> {
        self.load_weights_hybrid_filtered(
            verified,
            primary_dir,
            overlays,
            kew_cache,
            opts,
            kew_ctx,
            WeightLoadFilter::All,
        )
    }

    /// Like [`Self::load_weights_hybrid_with_context`], filtering which bound buffers are loaded
    /// via [`WeightLoadFilter`] (enabling two-phase `Source -> derive -> release -> deferred host weights`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_weights_hybrid_filtered(
        &mut self,
        verified: &Verified,
        primary_dir: &Path,
        overlays: &[(&str, &Path)],
        kew_cache: Option<&Path>,
        opts: LoadOptions,
        kew_ctx: Option<&KewFingerprintContext<'_>>,
        filter: WeightLoadFilter<'_>,
    ) -> Result<WeightLoadStats, MemError> {
        let manifest = verified.manifest();
        let threads = opts
            .num_threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()).min(16))
            .clamp(1, 32);

        let primary_is_kew = primary_dir.join(KEW_INDEX_FILENAME).is_file();
        // Fail closed when an explicit `--kew-cache` directory lacks `index.json` instead
        // of silently ignoring it and falling back to `.safetensors`.
        let kew_dir_opt: Option<&Path> = if primary_is_kew {
            Some(primary_dir)
        } else if let Some(kdir) = kew_cache {
            if !kdir.join(KEW_INDEX_FILENAME).is_file() {
                return Err(MemError::Weights(format!(
                    "explicit `--kew-cache` directory `{}` does not contain `{KEW_INDEX_FILENAME}`",
                    kdir.display()
                )));
            }
            Some(kdir)
        } else {
            None
        };

        let derive_written = derive_written_buffers(manifest);

        let mut buffers_loaded = 0usize;
        let mut kew_buffers_loaded = 0usize;
        let mut vram_bytes_loaded = 0u64;
        let mut host_pinned_bytes_loaded = 0u64;
        let mut nvme_overflow_buffers = 0usize;
        let mut read_ms: u64 = 0;
        let phase_alloc_pin_ms: u64 = if matches!(filter, WeightLoadFilter::Only(_)) { 0 } else { self.alloc_pin_ms };
        let mut pin_ms: u64 = phase_alloc_pin_ms;
        let mut h2d_ms: u64 = 0;
        let mut derive_already_completed = false;

        let t0;
        if let Some(kew_dir) = kew_dir_opt {
            t0 = Instant::now();
            let reader = KewReader::open(kew_dir, IoEngine::Auto)?;
            let effective_ctx = KewFingerprintContext {
                resolved_calib: kew_ctx.and_then(|c| c.resolved_calib).or(Some(&self.resolved_calib)),
                source_digest: kew_ctx.and_then(|c| c.source_digest),
            };
            // Fail closed on model, manifest/calib/source fingerprint, dtype, shard bounds, or
            // missing `derive`-written buffers BEFORE honoring `derive_completed`.
            reader.validate_against_manifest_with_context(manifest, &effective_ctx)?;
            derive_already_completed = reader.index().derive_completed;
            if self.source_buffers_skipped && !derive_already_completed {
                return Err(MemError::Weights(
                    "MemoryManager allocated with `skip_source_buffers = true`, which requires a verified post-derive `.kew` cache (`derive_completed = true`)".into(),
                ));
            }

            let mut st_fallback_bufs: Vec<String> = Vec::new();
            let mut kew_nvme_work: Vec<(String, u64, kaze_edge_manifest::DType)> = Vec::new();
            let mut kew_host_work: Vec<(String, u64, kaze_edge_manifest::DType)> = Vec::new();
            let mut kew_mapped_work: Vec<(String, u64, kaze_edge_manifest::DType)> = Vec::new();
            let mut kew_vram_work: Vec<(String, u64, kaze_edge_manifest::DType)> = Vec::new();

            for (bname, bspec) in &manifest.buffers {
                if !matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
                    continue;
                }
                if !filter.includes(bname) {
                    continue;
                }
                let needed =
                    if derive_already_completed { bspec.kind == BufferKind::Weight } else { !bspec.bind.is_empty() };
                if !needed {
                    continue;
                }

                if !reader.contains_buffer(bname) {
                    // Never fall back to raw pre-derive `.safetensors` for a `derive`-written
                    // buffer when `derive_completed == true`.
                    if derive_already_completed && derive_written.contains(bname) {
                        return Err(MemError::Weights(format!(
                            "post-derive `.kew` cache `{}` is missing derive-written buffer `{bname}`",
                            kew_dir.display()
                        )));
                    }
                    // Fallback to safetensors if primary is safetensors (selective `--kew-cache`)
                    // OR overlays are provided (e.g. `draft::*` on top of base `.kew`).
                    if (!primary_is_kew || !overlays.is_empty()) && !bspec.bind.is_empty() {
                        st_fallback_bufs.push(bname.clone());
                        continue;
                    }
                    return Err(MemError::Weights(format!(
                        "buffer `{bname}` missing from .kew index `{}`",
                        kew_dir.display()
                    )));
                }

                let addr = self
                    .buffers
                    .get(bname)
                    .copied()
                    .ok_or_else(|| MemError::Weights(format!("unallocated buffer `{bname}`")))?;

                if self.overflowed_buffers.contains(bname) || addr.tier == ArenaTier::NvmeDirect {
                    kew_nvme_work.push((bname.clone(), addr.bytes, bspec.dtype));
                } else if self.vram_buffers.contains_key(bname) {
                    kew_vram_work.push((bname.clone(), addr.bytes, bspec.dtype));
                } else if self.host_pinned_buffers.contains_key(bname) || self.segmented_file_mmaps.contains_key(bname)
                {
                    kew_host_work.push((bname.clone(), addr.bytes, bspec.dtype));
                } else if addr.tier == ArenaTier::HostMapped && addr.host_ptr.is_some() {
                    kew_mapped_work.push((bname.clone(), addr.bytes, bspec.dtype));
                }
            }

            // 1. Native/overflowed `nvme_direct` zero-copy `.kew` shard backings.
            for (bname, expected_bytes, dtype) in kew_nvme_work {
                self.segmented_nvme_backings.remove(&bname);
                let backing = reader.open_buffer_nvme_backing_typed(&bname, expected_bytes, Some(dtype))?;
                self.nvme_backings.insert(bname.clone(), Arc::new(backing));
                if self.overflowed_buffers.contains(&bname) {
                    nvme_overflow_buffers += 1;
                }
                kew_buffers_loaded += 1;
                buffers_loaded += 1;
            }

            // 2. Host `.kew` loads: sort largest-first, try read-only file `mmap` for
            //    eligible `PinStrategy::None` weights, then pipeline eager reads through
            //    `PinThreadGuard` so CUDA registration overlaps with subsequent disk/VRAM I/O!
            kew_host_work.sort_by_key(|item| Reverse(item.1));
            let mut eager_kew_host: Vec<(String, u64, kaze_edge_manifest::DType)> =
                Vec::with_capacity(kew_host_work.len());
            for (bname, expected_bytes, dtype) in kew_host_work {
                let bspec = &manifest.buffers[&bname];
                if self.segmented_file_mmaps.remove(&bname).is_some() && !self.host_pinned_buffers.contains_key(&bname)
                {
                    let (numa, respect_ram_budget) = match manifest.arenas.get(&bspec.arena) {
                        Some(Arena::HostPinned { numa, respect_ram_budget, .. }) => (*numa, *respect_ram_budget),
                        _ => (kaze_edge_manifest::NumaPolicy::Any, false),
                    };
                    let b_usize = usize::try_from(expected_bytes).map_err(|_| {
                        MemError::InvalidArgument(format!("buffer `{bname}` size {expected_bytes} exceeds usize"))
                    })?;
                    let align_usize = usize::try_from(bspec.align.unwrap_or(1).max(1)).map_err(|_| {
                        MemError::InvalidAlignment { tier: ArenaTier::HostPinned, align: bspec.align.unwrap_or(1) }
                    })?;
                    let mut reg = HostPinnedRegion::alloc_unpinned_aligned(
                        Arc::clone(&self.ctx),
                        b_usize,
                        align_usize,
                        numa,
                        self.mem_config.gpu_numa_node,
                        None,
                    )?;
                    reg.set_allow_pin(false);
                    if respect_ram_budget {
                        self.deferred_budget_buffers.insert(bname.clone());
                        if let Some(ref ov) = bspec.overflow_arena {
                            self.deferred_overflow_arenas.insert(bname.clone(), ov.clone());
                        }
                    }
                    if let Some(addr) = self.buffers.get_mut(&bname) {
                        addr.host_ptr = Some(reg.host_ptr());
                        addr.dev_ptr = 0;
                    }
                    self.host_pinned_buffers.insert(bname.clone(), reg);
                    self.bump_layout_epoch();
                }
                let req_align = required_mmap_align(bspec);
                let eligible_mmap = bspec.kind == BufferKind::Weight
                    && (derive_already_completed || !derive_written.contains(&bname))
                    && self.host_pinned_buffers.get(&bname).is_some_and(|r| !r.allows_pin() && !r.is_pinned());
                if eligible_mmap {
                    if let Some(hreg) = self.host_pinned_buffers.get_mut(&bname) {
                        if let Ok(actual_align) =
                            reader.mmap_buffer_readonly_typed(&bname, req_align, Some(dtype), hreg)
                        {
                            if let Some(addr) = self.buffers.get_mut(&bname) {
                                addr.host_ptr = Some(hreg.host_ptr());
                                addr.dev_ptr = 0;
                                addr.align = actual_align;
                            }
                            self.bump_layout_epoch();
                            host_pinned_bytes_loaded += expected_bytes;
                            kew_buffers_loaded += 1;
                            buffers_loaded += 1;
                            continue;
                        }
                    }
                }
                // Reconcile deferred `--ram-budget` / `FileMmapReadOnly` reload before anonymous read.
                if !self.reconcile_host_pinned_for_write(&bname)? {
                    let backing = reader.open_buffer_nvme_backing_typed(&bname, expected_bytes, Some(dtype))?;
                    self.nvme_backings.insert(bname, Arc::new(backing));
                    nvme_overflow_buffers += 1;
                    kew_buffers_loaded += 1;
                    buffers_loaded += 1;
                    continue;
                }
                eager_kew_host.push((bname, expected_bytes, dtype));
            }

            let pending_kew_pins = eager_kew_host
                .iter()
                .filter(|(bname, _, _)| {
                    self.host_pinned_buffers.get(bname).is_some_and(|r| r.allows_pin() && !r.is_pinned())
                })
                .count();
            let mut pin_guard =
                PinThreadGuard::spawn(&mut self.host_pinned_buffers, &mut self.buffers, &self.ctx, pending_kew_pins);

            let mut kew_host_read_ns: u128 = 0;
            let mut main_err: Option<MemError> = None;
            let mut pin_send_failed = false;

            for (bname, expected_bytes, dtype) in eager_kew_host {
                let pin_req = {
                    let hreg = pin_guard.host_pinned_buffers.get_mut(&bname).expect("host_pinned buffer present");
                    match reader.load_buffer_into_pinned_no_pin(&bname, Some(dtype), hreg) {
                        Ok(r_ns) => {
                            kew_host_read_ns += r_ns;
                        }
                        Err(e) => {
                            main_err = Some(e);
                            break;
                        }
                    }
                    (hreg.allows_pin() && !hreg.is_pinned())
                        .then(|| (bname.clone(), hreg.host_ptr() as usize, hreg.mapped_len()))
                };
                if let Some(req) = pin_req {
                    if !pin_guard.send(req) {
                        pin_send_failed = true;
                        break;
                    }
                }
                host_pinned_bytes_loaded += expected_bytes;
                kew_buffers_loaded += 1;
                buffers_loaded += 1;
            }
            // Close pin channel before `.kew` VRAM loads so host pinning overlaps with VRAM I/O!
            pin_guard.close_channel();

            // 3. Bound `host_mapped` buffers (if any).
            if main_err.is_none() && !pin_send_failed {
                for (bname, expected_bytes, dtype) in kew_mapped_work {
                    if let Some(hp) = pin_guard.buffers.get(&bname).and_then(|a| a.host_ptr) {
                        // SAFETY: `hp` owns `expected_bytes` writable `host_mapped` bytes and `&mut self`
                        // guarantees exclusive access during weight loading.
                        let slice = unsafe { std::slice::from_raw_parts_mut(hp, expected_bytes as usize) };
                        match reader.load_buffer_into_slice(&bname, Some(dtype), slice) {
                            Ok(r_ns) => {
                                kew_host_read_ns += r_ns;
                                kew_buffers_loaded += 1;
                                buffers_loaded += 1;
                            }
                            Err(e) => {
                                main_err = Some(e);
                                break;
                            }
                        }
                    }
                }
            }

            // 4. Batched double-buffered pinned async H2D for `.kew` `vram_static` buffers
            //    (reading via direct zero-copy `O_DIRECT` into UMA-folded `VramBuffer`s with lazy
            //    `Pin-After-Fill`, and batching discrete VRAM buffers per GPU device context!).
            let mut uma_pin_ms = 0u64;
            let mut uma_pinned_any = false;
            let (kew_vram_read_ms, kew_vram_h2d_ms) =
                if main_err.is_none() && !pin_send_failed && !kew_vram_work.is_empty() {
                    let mut discrete_map: BTreeMap<String, (u64, kaze_edge_manifest::DType)> = BTreeMap::new();
                    for (bname, expected_bytes, dtype) in &kew_vram_work {
                        let is_uma = self.vram_buffers[bname].is_uma_folded();
                        if is_uma {
                            let vbuf = self.vram_buffers.get_mut(bname).expect("vram_buffer present");
                            match reader.load_buffer_into_uma_vram_no_pin(bname, Some(*dtype), vbuf) {
                                Ok(r_ns) => {
                                    kew_host_read_ns += r_ns;
                                    if !vbuf.is_pinned() {
                                        match vbuf.pin_after_fill() {
                                            Ok((dp, pms)) => {
                                                uma_pin_ms = uma_pin_ms.saturating_add(pms);
                                                uma_pinned_any = true;
                                                if let Some(addr) = pin_guard.buffers.get_mut(bname) {
                                                    addr.dev_ptr = dp;
                                                }
                                            }
                                            Err(e) => {
                                                main_err = Some(e);
                                                break;
                                            }
                                        }
                                    }
                                    vram_bytes_loaded += vbuf.bytes();
                                    kew_buffers_loaded += 1;
                                    buffers_loaded += 1;
                                }
                                Err(e) => {
                                    main_err = Some(e);
                                    break;
                                }
                            }
                        } else {
                            discrete_map.insert(bname.clone(), (*expected_bytes, *dtype));
                        }
                    }
                    let mut total_r = 0u64;
                    let mut total_h = 0u64;
                    if main_err.is_none() && !discrete_map.is_empty() {
                        let mut vram_by_dev: BTreeMap<u32, Vec<KewVramLoadItem<'_>>> = BTreeMap::new();
                        for (bname, vbuf) in &mut self.vram_buffers {
                            if let Some((expected_bytes, dtype)) = discrete_map.remove(bname) {
                                let dev_id = self.buffer_devices.get(bname).copied().unwrap_or(0);
                                vram_bytes_loaded += vbuf.bytes();
                                kew_buffers_loaded += 1;
                                buffers_loaded += 1;
                                vram_by_dev.entry(dev_id).or_default().push(KewVramLoadItem {
                                    buf_name: bname.as_str(),
                                    vram_buf: vbuf,
                                    vram_base_offset: 0,
                                    expected_bytes,
                                    expected_dtype: Some(dtype),
                                });
                            }
                        }
                        for (dev_id, mut dev_items) in vram_by_dev {
                            let dev_ctx = self.device_contexts.get(&dev_id).unwrap_or(&self.ctx);
                            let eff_numa = if dev_ctx.device_ordinal() == self.ctx.device_ordinal() {
                                self.mem_config.gpu_numa_node
                            } else {
                                dev_ctx.numa_node()
                            };
                            match reader.load_many_into_vram(&mut dev_items, dev_ctx, eff_numa) {
                                Ok((r, h)) => {
                                    total_r = total_r.saturating_add(r);
                                    total_h = total_h.saturating_add(h);
                                }
                                Err(e) => {
                                    main_err = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    (total_r, total_h)
                } else {
                    (0, 0)
                };

            let (kew_pin_ms, pin_err) = pin_guard.finish();
            if pending_kew_pins > 0 || uma_pinned_any {
                self.bump_layout_epoch();
            }
            if let Some(err) = main_err.or(pin_err) {
                return Err(err);
            }
            if pin_send_failed {
                return Err(MemError::Weights("background CUDA pin thread terminated early".into()));
            }
            read_ms = read_ms.saturating_add((kew_host_read_ns / 1_000_000) as u64).saturating_add(kew_vram_read_ms);
            pin_ms = pin_ms.saturating_add(kew_pin_ms).saturating_add(uma_pin_ms);
            h2d_ms = h2d_ms.saturating_add(kew_vram_h2d_ms);

            if !st_fallback_bufs.is_empty() {
                let st = if primary_is_kew {
                    SafetensorsIndex::open_overlays_only(overlays)?
                } else {
                    SafetensorsIndex::open_with_overlays(primary_dir, overlays)?
                };
                if opts.pre_evict_page_cache {
                    st.evict_all_from_page_cache();
                }
                let (st_r, st_p, st_h, st_vb, st_hb, st_ov, st_cnt) =
                    self.load_selected_from_safetensors(manifest, &derive_written, &st, &st_fallback_bufs, threads)?;
                read_ms = read_ms.saturating_add(st_r);
                pin_ms = pin_ms.saturating_add(st_p);
                h2d_ms = h2d_ms.saturating_add(st_h);
                vram_bytes_loaded = vram_bytes_loaded.saturating_add(st_vb);
                host_pinned_bytes_loaded = host_pinned_bytes_loaded.saturating_add(st_hb);
                nvme_overflow_buffers += st_ov;
                buffers_loaded += st_cnt;
            }
        } else {
            if self.source_buffers_skipped {
                return Err(MemError::Weights(
                    "MemoryManager allocated with `skip_source_buffers = true`, which requires a verified post-derive `.kew` cache (`derive_completed = true`)".into(),
                ));
            }
            let st = SafetensorsIndex::open_with_overlays(primary_dir, overlays)?;
            if opts.pre_evict_page_cache {
                st.evict_all_from_page_cache();
            }
            // Start cold-load timer AFTER header discovery & optional page-cache pre-eviction.
            t0 = Instant::now();

            let all_bound: Vec<String> = manifest
                .buffers
                .iter()
                .filter(|(bname, bspec)| {
                    matches!(bspec.kind, BufferKind::Weight | BufferKind::Source)
                        && !bspec.bind.is_empty()
                        && filter.includes(bname)
                })
                .map(|(bname, _)| bname.clone())
                .collect();
            let (st_r, st_p, st_h, st_vb, st_hb, st_ov, st_cnt) =
                self.load_selected_from_safetensors(manifest, &derive_written, &st, &all_bound, threads)?;
            read_ms = st_r;
            pin_ms = pin_ms.saturating_add(st_p);
            h2d_ms = st_h;
            vram_bytes_loaded = st_vb;
            host_pinned_bytes_loaded = st_hb;
            nvme_overflow_buffers = st_ov;
            buffers_loaded = st_cnt;
        }

        if derive_already_completed {
            let freed = self.release_source_buffers()?;
            if freed > 0 {
                let _ = self.reclaim_free_vram_for_byte_pools()?;
            }
        }

        let load_wall_ms = t0.elapsed().as_millis() as u64;
        let total_ms = phase_alloc_pin_ms.saturating_add(load_wall_ms);
        let (vram_static_bytes, vram_vmm_bytes, host_pinned_bytes, host_mapped_bytes) = self.tier_bytes();
        let proc_mem = read_proc_mem_status();

        let format = if kew_buffers_loaded == 0 {
            "safetensors"
        } else if kew_buffers_loaded == buffers_loaded {
            if derive_already_completed {
                "kew_derived"
            } else {
                "kew"
            }
        } else {
            "hybrid_kew_safetensors"
        };

        Ok(WeightLoadStats {
            format,
            pin_mode: self.pin_mode,
            buffers_loaded,
            read_ms,
            pin_ms,
            h2d_ms,
            total_ms,
            vram_static_bytes,
            vram_vmm_bytes,
            host_pinned_bytes,
            host_mapped_bytes,
            vram_bytes_loaded,
            host_pinned_bytes_loaded,
            nvme_overflow_buffers,
            kew_buffers_loaded,
            derive_already_completed,
            rss_bytes: proc_mem.rss_bytes,
            peak_rss_bytes: proc_mem.peak_rss_bytes,
        })
    }

    /// Pipelined `.safetensors` loader for an explicit list of buffer names (used by both
    /// pure `.safetensors` and hybrid `.kew` + `.safetensors` fallback paths).
    fn load_selected_from_safetensors(
        &mut self,
        manifest: &Manifest,
        derive_written: &BTreeSet<String>,
        st: &SafetensorsIndex,
        buf_names: &[String],
        threads: usize,
    ) -> Result<(u64, u64, u64, u64, u64, usize, usize), MemError> {
        let gather_only = gather_only_weight_buffers(manifest, derive_written);
        let mut host_work: Vec<(String, u64, Vec<CopyOp>)> = Vec::new();
        let mut mapped_work: Vec<(String, u64, Vec<CopyOp>)> = Vec::new();
        let mut vram_names: Vec<(String, Vec<CopyOp>)> = Vec::new();
        let mut nvme_work: Vec<(String, u64, Vec<CopyOp>, bool)> = Vec::new();

        let mut vram_bytes_loaded = 0u64;
        let mut host_pinned_bytes_loaded = 0u64;
        let mut nvme_overflow_buffers = 0usize;
        let mut buffers_loaded = 0usize;

        for bname in buf_names {
            let bspec = &manifest.buffers[bname];
            let addr = self
                .buffers
                .get(bname)
                .copied()
                .ok_or_else(|| MemError::Weights(format!("unallocated buffer `{bname}`")))?;
            let copies = st.plan_buffer_copies(bname, bspec, addr.bytes)?;
            let is_overflow = self.overflowed_buffers.contains(bname);
            let is_nvme_tier = addr.tier == ArenaTier::NvmeDirect;

            if is_overflow || is_nvme_tier {
                nvme_work.push((bname.clone(), addr.bytes, copies, is_overflow));
            } else if self.host_pinned_buffers.contains_key(bname) || self.segmented_file_mmaps.contains_key(bname) {
                host_work.push((bname.clone(), addr.bytes, copies));
            } else if self.vram_buffers.contains_key(bname) {
                vram_names.push((bname.clone(), copies));
            } else if addr.tier == ArenaTier::HostMapped && addr.host_ptr.is_some() {
                mapped_work.push((bname.clone(), addr.bytes, copies));
            }
        }

        // Sort host_pinned buffers largest-first so background `cuMemHostRegister_v2` overlaps
        // with NVMe reads of subsequent buffers and VRAM uploads.
        host_work.sort_by_key(|item| Reverse(item.1));

        // Zero-copy read-only file `mmap` fast paths for unpinned (`pin_strategy: "none"`)
        // read-only `BufferKind::Weight` buffers:
        // 1. Single contiguous aligned shard slice (`copies.len() == 1`, any consumer).
        // 2. Multi-segment `SegmentedFileMmap` for `extern:nvme_gather_fixed`-only tables
        //    (maps each referenced `.safetensors` shard once, 0 B anonymous RSS, 0 startup reads).
        let os_page_size = page_size() as u64;
        let mut eager_host_work: Vec<(String, u64, Vec<CopyOp>)> = Vec::with_capacity(host_work.len());
        for (bname, buf_bytes, copies) in host_work {
            let bspec = &manifest.buffers[&bname];
            let req_align = required_mmap_align(bspec);
            let is_unpinned_none = self.segmented_file_mmaps.contains_key(&bname)
                || self.host_pinned_buffers.get(&bname).is_some_and(|r| !r.allows_pin() && !r.is_pinned());
            let can_single_mmap = bspec.kind == BufferKind::Weight
                && !derive_written.contains(&bname)
                && is_unpinned_none
                && copies.len() == 1
                && copies[0].is_contiguous()
                && copies[0].dst_offset == 0
                && copies[0].total_bytes() == buf_bytes
                && req_align <= os_page_size
                && copies[0].src_file_offset % req_align == 0;
            if can_single_mmap {
                if let Some(shard_file) = st.shard_file(copies[0].shard_idx) {
                    if let Some(hreg) = self.host_pinned_buffers.get_mut(&bname) {
                        if hreg.replace_with_file_mmap_readonly(shard_file, copies[0].src_file_offset).is_ok() {
                            self.segmented_file_mmaps.remove(&bname);
                            if let Some(addr) = self.buffers.get_mut(&bname) {
                                addr.host_ptr = Some(hreg.host_ptr());
                                addr.dev_ptr = 0;
                                addr.align = effective_mmap_align(copies[0].src_file_offset);
                            }
                            self.bump_layout_epoch();
                            host_pinned_bytes_loaded += buf_bytes;
                            buffers_loaded += 1;
                            continue;
                        }
                    }
                }
            }
            let can_segmented_mmap = bspec.kind == BufferKind::Weight
                && !derive_written.contains(&bname)
                && is_unpinned_none
                && gather_only.contains(&bname);
            if can_segmented_mmap {
                if let Some(seg_mmap) = SegmentedFileMmap::from_safetensors_copies(st, &copies, buf_bytes)? {
                    // Release untouched placeholder VA reservation & any deferred budget tracking.
                    self.host_pinned_buffers.remove(&bname);
                    self.deferred_budget_buffers.remove(&bname);
                    self.deferred_overflow_arenas.remove(&bname);
                    self.segmented_file_mmaps.insert(bname.clone(), Arc::new(seg_mmap));
                    if let Some(addr) = self.buffers.get_mut(&bname) {
                        addr.host_ptr = None;
                        addr.dev_ptr = 0;
                    }
                    self.bump_layout_epoch();
                    host_pinned_bytes_loaded += buf_bytes;
                    buffers_loaded += 1;
                    continue;
                }
            }
            if self.segmented_file_mmaps.remove(&bname).is_some() && !self.host_pinned_buffers.contains_key(&bname) {
                // Reload fallback: recreate an unpinned writable region matching the declared arena.
                let (numa, respect_ram_budget) = match manifest.arenas.get(&bspec.arena) {
                    Some(Arena::HostPinned { numa, respect_ram_budget, .. }) => (*numa, *respect_ram_budget),
                    _ => (kaze_edge_manifest::NumaPolicy::Any, false),
                };
                let b_usize = usize::try_from(buf_bytes).map_err(|_| {
                    MemError::InvalidArgument(format!("buffer `{bname}` size {buf_bytes} exceeds usize"))
                })?;
                let align_usize = usize::try_from(bspec.align.unwrap_or(1).max(1)).map_err(|_| {
                    MemError::InvalidAlignment { tier: ArenaTier::HostPinned, align: bspec.align.unwrap_or(1) }
                })?;
                let mut reg = HostPinnedRegion::alloc_unpinned_aligned(
                    Arc::clone(&self.ctx),
                    b_usize,
                    align_usize,
                    numa,
                    self.mem_config.gpu_numa_node,
                    None,
                )?;
                reg.set_allow_pin(false);
                if respect_ram_budget {
                    self.deferred_budget_buffers.insert(bname.clone());
                    if let Some(ref ov) = bspec.overflow_arena {
                        self.deferred_overflow_arenas.insert(bname.clone(), ov.clone());
                    }
                }
                if let Some(addr) = self.buffers.get_mut(&bname) {
                    addr.host_ptr = Some(reg.host_ptr());
                    addr.dev_ptr = 0;
                }
                self.bump_layout_epoch();
                self.host_pinned_buffers.insert(bname.clone(), reg);
            }
            // Reconcile deferred `--ram-budget` and transition any prior `FileMmapReadOnly`
            // region back to writable anonymous memory.
            if !self.reconcile_host_pinned_for_write(&bname)? {
                nvme_work.push((bname, buf_bytes, copies, true));
                continue;
            }
            eager_host_work.push((bname, buf_bytes, copies));
        }

        // For `nvme_direct` / `--ram-budget`-overflowed `BufferKind::Weight` buffers, prefer
        // zero-copy `O_DIRECT` straight from the original `.safetensors` shards (`SegmentedNvmeBacking`,
        // zero startup disk copy and zero temp file bloat), falling back cleanly to 8 MiB streaming
        // temp materialization for `Source` buffers, strided 2D bindings, or `tmpfs` sources.
        let mut nvme_mat_ns: u128 = 0;
        for (bname, buf_bytes, copies, is_overflow) in nvme_work {
            let bspec = &manifest.buffers[&bname];
            let engine = self
                .nvme_buffer_arenas
                .get(&bname)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            let direct_ok = if bspec.kind == BufferKind::Weight && !derive_written.contains(&bname) {
                SegmentedNvmeBacking::from_safetensors_copies(
                    st,
                    &copies,
                    buf_bytes,
                    engine.align_bytes().max(KEW_ALIGN_BYTES),
                )?
            } else {
                None
            };
            if let Some(seg_backing) = direct_ok {
                self.nvme_backings.remove(&bname);
                self.segmented_nvme_backings.insert(bname, Arc::new(seg_backing));
                if is_overflow {
                    nvme_overflow_buffers += 1;
                }
                buffers_loaded += 1;
                continue;
            }

            let seq = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let safe_name: String = bname.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            let backing_path =
                self.nvme_spill_dir.join(format!("kaze_edge_nvme_{}_{}_{}.bin", std::process::id(), safe_name, seq));
            let tm = Instant::now();
            let backing = st.materialize_nvme_backing(&copies, buf_bytes, &backing_path, engine, threads)?;
            nvme_mat_ns += tm.elapsed().as_nanos();
            self.segmented_nvme_backings.remove(&bname);
            self.nvme_backings.insert(bname, Arc::new(backing));
            if is_overflow {
                nvme_overflow_buffers += 1;
            }
            buffers_loaded += 1;
        }

        let host_work = eager_host_work;
        let pending_st_pins = host_work
            .iter()
            .filter(|(bname, _, _)| {
                self.host_pinned_buffers.get(bname).is_some_and(|r| r.allows_pin() && !r.is_pinned())
            })
            .count();
        let mut pin_guard =
            PinThreadGuard::spawn(&mut self.host_pinned_buffers, &mut self.buffers, &self.ctx, pending_st_pins);

        let mut main_err: Option<MemError> = None;
        let mut pin_send_failed = false;
        let mut host_read_ns: u128 = 0;

        // Partition largest-first `host_work` into large buffers (`>= 16 MiB`, read with all
        // I/O threads and immediately queued for parallel CUDA pinning) and smaller buffers
        // (`< 16 MiB`, read concurrently across a single thread scope without per-buffer spawn).
        let split_at = host_work.partition_point(|(_, b, _)| *b >= SMALL_HOST_BUFFER_BATCH_THRESHOLD);
        let mut host_work_iter = host_work.into_iter();
        let large_host: Vec<_> = host_work_iter.by_ref().take(split_at).collect();
        let small_host: Vec<_> = host_work_iter.collect();

        for (bname, buf_bytes, copies) in large_host {
            let pin_req = {
                let hreg = pin_guard.host_pinned_buffers.get_mut(&bname).expect("host_pinned buffer present");
                let tr = Instant::now();
                let dst = match hreg.try_as_mut_slice() {
                    Ok(s) => s,
                    Err(e) => {
                        main_err = Some(e);
                        break;
                    }
                };
                if let Err(e) = st.load_into_slice(&copies, dst, threads) {
                    main_err = Some(e);
                    break;
                }
                host_read_ns += tr.elapsed().as_nanos();
                (hreg.allows_pin() && !hreg.is_pinned())
                    .then(|| (bname.clone(), hreg.host_ptr() as usize, hreg.mapped_len()))
            };

            if let Some(req) = pin_req {
                if !pin_guard.send(req) {
                    pin_send_failed = true;
                    break;
                }
            }
            host_pinned_bytes_loaded += buf_bytes;
            buffers_loaded += 1;
        }

        if main_err.is_none() && !pin_send_failed && !small_host.is_empty() {
            if small_host.len() == 1 || threads <= 1 {
                for (bname, buf_bytes, copies) in small_host {
                    let pin_req = {
                        let hreg = pin_guard.host_pinned_buffers.get_mut(&bname).expect("host_pinned buffer present");
                        let tr = Instant::now();
                        let dst = match hreg.try_as_mut_slice() {
                            Ok(s) => s,
                            Err(e) => {
                                main_err = Some(e);
                                break;
                            }
                        };
                        if let Err(e) = st.load_into_slice(&copies, dst, threads) {
                            main_err = Some(e);
                            break;
                        }
                        host_read_ns += tr.elapsed().as_nanos();
                        (hreg.allows_pin() && !hreg.is_pinned())
                            .then(|| (bname.clone(), hreg.host_ptr() as usize, hreg.mapped_len()))
                    };
                    if let Some(req) = pin_req {
                        if !pin_guard.send(req) {
                            pin_send_failed = true;
                            break;
                        }
                    }
                    host_pinned_bytes_loaded += buf_bytes;
                    buffers_loaded += 1;
                }
            } else {
                // Validate writability upfront and prepare disjoint raw destinations for one parallel scope.
                let mut tasks: Vec<(String, u64, usize, usize, usize, bool, Vec<CopyOp>)> =
                    Vec::with_capacity(small_host.len());
                for (bname, buf_bytes, copies) in small_host {
                    let hreg = pin_guard.host_pinned_buffers.get_mut(&bname).expect("host_pinned buffer present");
                    if let Err(e) = hreg.try_as_mut_slice() {
                        main_err = Some(e);
                        break;
                    }
                    let need_pin = hreg.allows_pin() && !hreg.is_pinned();
                    tasks.push((
                        bname,
                        buf_bytes,
                        hreg.host_ptr() as usize,
                        hreg.logical_bytes(),
                        hreg.mapped_len(),
                        need_pin,
                        copies,
                    ));
                }
                if main_err.is_none() {
                    // Sort small buffers by physical disk location `(shard_idx, src_file_offset)` so
                    // parallel reader threads stream sequentially across each shard in LBA order.
                    tasks.sort_unstable_by_key(|(_, _, _, _, _, _, copies)| {
                        copies.iter().map(|c| (c.shard_idx, c.src_file_offset)).min().unwrap_or((usize::MAX, u64::MAX))
                    });
                    let tr_batch = Instant::now();
                    let next_task = AtomicUsize::new(0);
                    let batch_abort = AtomicBool::new(false);
                    let batch_send_fail = AtomicBool::new(false);
                    let batch_err: Mutex<Option<MemError>> = Mutex::new(None);
                    let pin_tx_ref = pin_guard.pin_tx.as_ref();
                    let pin_abort_ref = &pin_guard.abort_flag;
                    let scope_workers = threads.min(tasks.len());
                    let tasks_ref = &tasks;

                    std::thread::scope(|scope| {
                        for _ in 0..scope_workers {
                            scope.spawn(|| {
                                while !batch_abort.load(Ordering::Relaxed) && !pin_abort_ref.load(Ordering::Relaxed) {
                                    let idx = next_task.fetch_add(1, Ordering::Relaxed);
                                    if idx >= tasks_ref.len() {
                                        break;
                                    }
                                    let (bname, _, ptr_addr, logical_len, mapped_len, need_pin, copies) =
                                        &tasks_ref[idx];
                                    // SAFETY: Each `tasks_ref[idx]` targets a distinct `HostPinnedRegion`
                                    // entry validated writable above, exclusively owned for the scope.
                                    let dst =
                                        unsafe { std::slice::from_raw_parts_mut(*ptr_addr as *mut u8, *logical_len) };
                                    if let Err(e) = st.load_into_slice(copies, dst, 1) {
                                        batch_abort.store(true, Ordering::Relaxed);
                                        let mut g = batch_err.lock().unwrap_or_else(|e| e.into_inner());
                                        if g.is_none() {
                                            *g = Some(e);
                                        }
                                        break;
                                    }
                                    if *need_pin {
                                        let sent = !pin_abort_ref.load(Ordering::Relaxed)
                                            && pin_tx_ref.is_some_and(|tx| {
                                                tx.send((bname.clone(), *ptr_addr, *mapped_len)).is_ok()
                                            });
                                        if !sent {
                                            batch_send_fail.store(true, Ordering::Relaxed);
                                            batch_abort.store(true, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                }
                            });
                        }
                    });
                    host_read_ns += tr_batch.elapsed().as_nanos();
                    main_err = batch_err.into_inner().unwrap_or_else(|e| e.into_inner());
                    pin_send_failed = batch_send_fail.load(Ordering::Relaxed) || pin_abort_ref.load(Ordering::Relaxed);
                    if main_err.is_none() && !pin_send_failed {
                        for (_, buf_bytes, _, _, _, _, _) in &tasks {
                            host_pinned_bytes_loaded += *buf_bytes;
                            buffers_loaded += 1;
                        }
                    }
                }
            }
        }
        // ALWAYS close the pin channel before VRAM upload so pin workers finish draining concurrently.
        pin_guard.close_channel();

        // Bound `host_mapped` buffers (if any).
        if main_err.is_none() && !pin_send_failed {
            for (bname, buf_bytes, copies) in mapped_work {
                if let Some(hp) = pin_guard.buffers.get(&bname).and_then(|a| a.host_ptr) {
                    // SAFETY: `hp` owns `buf_bytes` writable `host_mapped` bytes and `&mut self`
                    // guarantees exclusive access during weight loading.
                    let slice = unsafe { std::slice::from_raw_parts_mut(hp, buf_bytes as usize) };
                    let tr = Instant::now();
                    if let Err(e) = st.load_into_slice(&copies, slice, threads) {
                        main_err = Some(e);
                        break;
                    }
                    host_read_ns += tr.elapsed().as_nanos();
                    buffers_loaded += 1;
                }
            }
        }

        let mut uma_pin_ms = 0u64;
        let mut uma_pinned_any = false;
        let (vram_read_ms, vram_h2d_ms) = if main_err.is_none() && !pin_send_failed && !vram_names.is_empty() {
            let mut discrete_map: BTreeMap<String, Vec<CopyOp>> = BTreeMap::new();
            for (name, copies) in vram_names {
                if self.vram_buffers[&name].is_uma_folded() {
                    let vb = self.vram_buffers.get_mut(&name).expect("vram_buffer present");
                    let vb_bytes = vb.bytes();
                    let hp = vb.host_ptr_mut().expect("UMA-folded VramBuffer has host_ptr_mut");
                    // Zero-copy UMA-folded `VramStatic` load: read directly into unified physical
                    // pages via `pread` with 0 H2D bounce copies, then lazily pin if unpinned!
                    // SAFETY: UMA-folded `VramBuffer` owns `vb_bytes` writable host bytes, and
                    // `&mut VramBuffer` guarantees exclusive access during weight loading.
                    let slice = unsafe { std::slice::from_raw_parts_mut(hp, vb_bytes as usize) };
                    let tr = Instant::now();
                    if let Err(e) = st.load_into_slice(&copies, slice, threads) {
                        main_err = Some(e);
                        break;
                    }
                    host_read_ns += tr.elapsed().as_nanos();
                    if !vb.is_pinned() {
                        match vb.pin_after_fill() {
                            Ok((dp, pms)) => {
                                uma_pin_ms = uma_pin_ms.saturating_add(pms);
                                uma_pinned_any = true;
                                if let Some(addr) = pin_guard.buffers.get_mut(&name) {
                                    addr.dev_ptr = dp;
                                }
                            }
                            Err(e) => {
                                main_err = Some(e);
                                break;
                            }
                        }
                    }
                    vram_bytes_loaded += vb_bytes;
                    buffers_loaded += 1;
                } else {
                    discrete_map.insert(name, copies);
                }
            }
            let mut total_r = 0u64;
            let mut total_h = 0u64;
            if main_err.is_none() && !discrete_map.is_empty() {
                let mut vram_by_dev: BTreeMap<u32, Vec<(Vec<CopyOp>, &mut VramBuffer, u64)>> = BTreeMap::new();
                for (name, vb) in &mut self.vram_buffers {
                    if let Some(copies) = discrete_map.remove(name) {
                        let dev_id = self.buffer_devices.get(name).copied().unwrap_or(0);
                        vram_bytes_loaded += vb.bytes();
                        buffers_loaded += 1;
                        vram_by_dev.entry(dev_id).or_default().push((copies, vb, 0u64));
                    }
                }
                for (dev_id, mut dev_items) in vram_by_dev {
                    let dev_ctx = self.device_contexts.get(&dev_id).unwrap_or(&self.ctx);
                    let eff_numa = if dev_ctx.device_ordinal() == self.ctx.device_ordinal() {
                        self.mem_config.gpu_numa_node
                    } else {
                        dev_ctx.numa_node()
                    };
                    match st.load_many_into_vram(&mut dev_items, dev_ctx, eff_numa, threads) {
                        Ok((r, h)) => {
                            total_r = total_r.saturating_add(r);
                            total_h = total_h.saturating_add(h);
                        }
                        Err(e) => {
                            main_err = Some(e);
                            break;
                        }
                    }
                }
            }
            (total_r, total_h)
        } else {
            (0, 0)
        };

        // Join `pin_thread` and record every completed CUDA host registration BEFORE returning
        // any error (`PinThreadGuard::drop` also enforces this invariant on panic unwind).
        let (pin_ms, pin_err) = pin_guard.finish();
        if pending_st_pins > 0 || uma_pinned_any {
            self.bump_layout_epoch();
        }
        let pin_ms = pin_ms.saturating_add(uma_pin_ms);

        if let Some(err) = main_err.or(pin_err) {
            return Err(err);
        }
        if pin_send_failed {
            return Err(MemError::Weights("background CUDA pin thread terminated early".into()));
        }

        let read_ms = ((host_read_ns + nvme_mat_ns) / 1_000_000) as u64 + vram_read_ms;
        Ok((
            read_ms,
            pin_ms,
            vram_h2d_ms,
            vram_bytes_loaded,
            host_pinned_bytes_loaded,
            nvme_overflow_buffers,
            buffers_loaded,
        ))
    }

    /// Writes `src` into buffer `name` (handles `vram_static`, `host_pinned`, and `host_mapped`).
    pub fn copy_to_buffer(&mut self, name: &str, src: &[u8]) -> Result<(), MemError> {
        let addr =
            *self.buffers.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown buffer `{name}`")))?;
        if (src.len() as u64) > addr.bytes {
            return Err(MemError::InvalidArgument(format!(
                "write of {} B exceeds buffer `{name}` size {} B",
                src.len(),
                addr.bytes
            )));
        }
        // Check `vram_buffers` BEFORE `addr.host_ptr` so `UmaFolded` `VramStatic` buffers always
        // run `VramBuffer::copy_from_host` (enforcing legacy stream-0 sync against in-flight GPU work).
        if let Some(vbuf) = self.vram_buffers.get_mut(name) {
            vbuf.copy_from_host(0, src)
        } else if let Some(hp) = addr.host_ptr {
            let needs_deferred_budget = self.deferred_budget_buffers.contains(name)
                && self.host_pinned_buffers.get(name).is_some_and(|h| !h.has_budget_guard());
            if needs_deferred_budget {
                check_uma_budget(self.uma_unified_budget, self.uma_unified_used_bytes(), addr.bytes)?;
            }
            if let Some(hreg) = self.host_pinned_buffers.get_mut(name) {
                if hreg.is_readonly() {
                    return Err(MemError::InvalidArgument(format!(
                        "buffer `{name}` is backed by a read-only file mmap and cannot be written"
                    )));
                }
                if needs_deferred_budget {
                    let guard = self.budget.try_reserve(addr.bytes)?;
                    hreg.attach_budget_guard(guard);
                }
            }
            // SAFETY: `&mut self` grants exclusive host access, bounds check above ensures
            // `src.len() <= addr.bytes`, and `hp` is a valid non-overlapping writable host allocation owned by `self`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), hp, src.len());
            }
            Ok(())
        } else {
            Err(MemError::InvalidArgument(format!(
                "buffer `{name}` is on `{}` and cannot be written directly from host slice",
                addr.tier
            )))
        }
    }

    /// Reads buffer `name` into `dst` (handles `vram_static`, `host_pinned`, `host_mapped`, and `nvme_direct`).
    pub fn copy_from_buffer(&self, name: &str, dst: &mut [u8]) -> Result<(), MemError> {
        self.copy_range_from_buffer(name, 0, dst)
    }

    /// Bounds-checked offset D2H/host read of `[byte_offset, byte_offset + out.len())` from
    /// buffer `name` (eliminates full-matrix `[rows, VOCAB]` prefill logits transfers).
    pub fn copy_d2h_offset(&self, name: &str, byte_offset: usize, out: &mut [u8]) -> Result<(), MemError> {
        self.copy_range_from_buffer(name, byte_offset as u64, out)
    }

    /// Internal zero-extra-alloc helper for `pack_kew_from_memory`: reads a window
    /// `[offset, offset + logical_len)` directly into a reusable 4096B-aligned `AlignedBuf`
    /// (`stage`), bypassing temporary 64 MiB `AlignedBuf` allocation for `nvme_direct` backings.
    pub(crate) fn read_buffer_window_into_aligned(
        &self,
        name: &str,
        offset: u64,
        stage: &mut AlignedBuf,
        logical_len: usize,
        disk_len: usize,
    ) -> Result<(), MemError> {
        if logical_len == 0 {
            return Ok(());
        }
        if let Some(backing) = self.nvme_backings.get(name) {
            let engine = self
                .nvme_buffer_arenas
                .get(name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            let align = engine.align_bytes().max(backing.align_bytes).max(KEW_ALIGN_BYTES);
            if backing.base_offset % align == 0
                && backing.disk_bytes % align == 0
                && offset % align == 0
                && (disk_len as u64) % align == 0
                && (stage.align() as u64) >= align
                && disk_len <= stage.len()
                && offset.checked_add(disk_len as u64).is_some_and(|e| e <= backing.disk_bytes)
            {
                let file_off = backing
                    .base_offset
                    .checked_add(offset)
                    .ok_or_else(|| MemError::InvalidArgument("nvme pack window file offset overflow".into()))?;
                // SAFETY: `stage` is `align`-aligned with `disk_len <= stage.len()`, and `file_off`
                // and `disk_len` are multiples of `align` within `backing.disk_bytes`.
                let read_res =
                    unsafe { engine.read_raw_aligned(backing.file(), file_off, stage.as_mut_ptr(), disk_len) };
                if let Err(e) = read_res {
                    if engine.is_poisoned() {
                        stage.mark_dma_poisoned();
                    }
                    return Err(e);
                }
                if logical_len < disk_len {
                    stage.as_mut_slice()[logical_len..disk_len].fill(0);
                }
                return Ok(());
            }
        }
        self.copy_range_from_buffer(name, offset, &mut stage.as_mut_slice()[..logical_len])
    }

    /// Reads byte range `[offset, offset + dst.len())` from buffer `name` into `dst`
    /// across all tiers (`vram_static`, `host_pinned`, `host_mapped`, and `nvme_direct`).
    pub fn copy_range_from_buffer(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let addr =
            self.buffers.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown buffer `{name}`")))?;
        if offset.checked_add(dst.len() as u64).is_none_or(|end| end > addr.bytes) {
            return Err(MemError::InvalidArgument(format!(
                "read [{offset}, +{}) exceeds buffer `{name}` size {} B",
                dst.len(),
                addr.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // Check `vram_buffers` BEFORE `addr.host_ptr` so `UmaFolded` `VramStatic` buffers always
        // run `VramBuffer::copy_to_host` (enforcing legacy stream-0 sync before host reads).
        if let Some(vbuf) = self.vram_buffers.get(name) {
            vbuf.copy_to_host(offset, dst)
        } else if let Some(hp) = addr.host_ptr {
            // SAFETY: Bounds check above verifies `[offset, offset + dst.len()) <= addr.bytes`,
            // and `hp` is owned by `self` and does not overlap `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(hp.add(offset as usize), dst.as_mut_ptr(), dst.len());
            }
            Ok(())
        } else if let Some(seg_mmap) = self.segmented_file_mmaps.get(name) {
            seg_mmap.copy_range(offset, dst)
        } else if let Some(backing) = self.nvme_backings.get(name) {
            let engine = self
                .nvme_buffer_arenas
                .get(name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            // Respect `engine.align_bytes()` and verify backing alignment fail-closed.
            let align = engine.align_bytes().max(backing.align_bytes).max(KEW_ALIGN_BYTES);
            if backing.base_offset % align != 0 || backing.disk_bytes % align != 0 {
                return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
            }
            let aligned_start = align_down(offset, align);
            let head_skip = (offset - aligned_start) as usize;
            let total_needed_u64 = align_up((head_skip + dst.len()) as u64, align)
                .ok_or_else(|| MemError::InvalidArgument("nvme range align overflow".into()))?;
            if aligned_start.checked_add(total_needed_u64).is_none_or(|e| e > backing.disk_bytes) {
                return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
            }
            let total_needed = usize::try_from(total_needed_u64)
                .map_err(|_| MemError::InvalidArgument("nvme range length exceeds usize".into()))?;
            let file_off = backing
                .base_offset
                .checked_add(aligned_start)
                .ok_or_else(|| MemError::InvalidArgument("nvme range file offset overflow".into()))?;
            let mut tmp = AlignedBuf::new(total_needed, align as usize)?;
            if let Err(e) = engine.read_at(backing.file(), file_off, &mut tmp) {
                if engine.is_poisoned() {
                    crate::nvme::retain_in_flight_dma_buf(tmp);
                }
                return Err(e);
            }
            dst.copy_from_slice(&tmp.as_slice()[head_skip..head_skip + dst.len()]);
            Ok(())
        } else if let Some(seg_backing) = self.segmented_nvme_backings.get(name) {
            let engine = self
                .nvme_buffer_arenas
                .get(name)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            engine.read_range_segmented(seg_backing, offset, dst)
        } else {
            Err(MemError::InvalidArgument(format!(
                "buffer `{name}` is on `{}` with no readable host/VRAM/NVMe backing",
                addr.tier
            )))
        }
    }

    /// Copies `dst.len()` bytes from the start of persistent state `name`'s mapped device region
    /// into host slice `dst` (must satisfy `dst.len() <= active_bytes`).
    pub fn copy_from_state(&self, name: &str, dst: &mut [u8]) -> Result<(), MemError> {
        self.copy_state_slice_d2h(name, 0, dst)
    }

    /// Copies `[dev_addr, +dst.len())` to host `dst`, routing discrete-GPU transfers
    /// `>= PINNED_TRANSFER_BOUNCE_THRESHOLD` through a lazy per-device double-buffered pinned
    /// bounce slab (falling back cleanly to direct `cuMemcpyDtoH_v2` on UMA or allocation failure).
    /// Caller MUST have bound `dev_ctx` on the current thread and validated `[dev_addr, +dst.len())`.
    fn copy_dev_to_host_fast(
        &self,
        device: u32,
        dev_ctx: &Arc<CudaContext>,
        dev_addr: CUdeviceptr,
        dst: &mut [u8],
        label: &'static str,
    ) -> Result<(), MemError> {
        if dst.is_empty() {
            return Ok(());
        }
        if !self.uma_active && !dev_ctx.is_integrated() && dst.len() >= PINNED_TRANSFER_BOUNCE_THRESHOLD {
            if let Ok(mut guard) = self.transfer_bounces.lock() {
                let slot = guard.entry(device).or_insert_with(|| PinnedTransferBounce::new(Arc::clone(dev_ctx)).ok());
                if let Some(bounce) = slot.as_mut() {
                    return bounce.copy_d2h(dev_addr, dst);
                }
            }
        }
        let drv = dev_ctx.driver();
        // SAFETY: Context is bound, `[dev_addr, +dst.len())` was validated inside mapped device
        // memory by the caller, and `dst` is valid writable host memory.
        drv.check(unsafe { (drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), dev_addr, dst.len()) }, label)
    }

    /// Copies `src` to `[dev_addr, +src.len())`, routing discrete-GPU transfers
    /// `>= PINNED_TRANSFER_BOUNCE_THRESHOLD` through a lazy per-device double-buffered pinned
    /// bounce slab. Returns `Ok(true)` if legacy stream 0 was already synchronized, or `Ok(false)`
    /// if a direct `cuMemcpyHtoD_v2` ran and the caller should synchronize legacy stream 0.
    fn copy_host_to_dev_fast(
        &self,
        device: u32,
        dev_ctx: &Arc<CudaContext>,
        dev_addr: CUdeviceptr,
        src: &[u8],
        label: &'static str,
    ) -> Result<bool, MemError> {
        if src.is_empty() {
            return Ok(true);
        }
        if !self.uma_active && !dev_ctx.is_integrated() && src.len() >= PINNED_TRANSFER_BOUNCE_THRESHOLD {
            if let Ok(mut guard) = self.transfer_bounces.lock() {
                let slot = guard.entry(device).or_insert_with(|| PinnedTransferBounce::new(Arc::clone(dev_ctx)).ok());
                if let Some(bounce) = slot.as_mut() {
                    bounce.copy_h2d(dev_addr, src)?;
                    return Ok(true);
                }
            }
        }
        let drv = dev_ctx.driver();
        // SAFETY: Context is bound, `[dev_addr, +src.len())` was validated inside mapped device
        // memory by the caller, and `src` is valid readable host memory.
        drv.check(unsafe { (drv.cuMemcpyHtoD_v2)(dev_addr, src.as_ptr().cast(), src.len()) }, label)?;
        Ok(false)
    }

    /// Bounds-checked slice D2H copy of `[byte_offset, byte_offset + dst.len())` from persistent
    /// state `name`'s mapped device region (for single-slot `PerSeq` checkpoints).
    pub fn copy_state_slice_d2h(&self, name: &str, byte_offset: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let owned =
            self.states.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        let st = &owned.region;
        if byte_offset.checked_add(dst.len() as u64).is_none_or(|end| end > st.active_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "state slice read [{byte_offset}, +{}) exceeds state `{name}` active_bytes {} B",
                dst.len(),
                st.active_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        if st.base_dev_ptr == 0 {
            return Err(MemError::InvalidArgument(format!("state `{name}` has no mapped device allocation")));
        }
        let dev_addr = st
            .base_dev_ptr
            .checked_add(byte_offset)
            .ok_or_else(|| MemError::InvalidArgument(format!("state `{name}` device pointer offset overflow")))?;
        let dev_ctx = self.device_context_or_err(owned.device)?;
        let _guard = dev_ctx.make_current_guard()?;
        self.copy_dev_to_host_fast(owned.device, dev_ctx, dev_addr, dst, "cuMemcpyDtoH_v2(state_slice)")
    }

    /// Copies `src` into the start of persistent state `name`'s mapped device region
    /// (must satisfy `src.len() <= active_bytes`).
    pub fn copy_to_state(&mut self, name: &str, src: &[u8]) -> Result<(), MemError> {
        self.copy_state_slice_h2d(name, 0, src)
    }

    /// Bounds-checked slice H2D copy of `src` into `[byte_offset, byte_offset + src.len())` of
    /// persistent state `name`'s mapped device region (for single-slot `PerSeq` checkpoint restore).
    pub fn copy_state_slice_h2d(&mut self, name: &str, byte_offset: u64, src: &[u8]) -> Result<(), MemError> {
        let owned =
            self.states.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        let st = owned.region;
        let state_device = owned.device;
        if byte_offset.checked_add(src.len() as u64).is_none_or(|end| end > st.active_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "state slice write [{byte_offset}, +{}) exceeds state `{name}` active_bytes {} B",
                src.len(),
                st.active_bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        if st.base_dev_ptr == 0 {
            return Err(MemError::InvalidArgument(format!("state `{name}` has no mapped device allocation")));
        }
        let dev_addr = st
            .base_dev_ptr
            .checked_add(byte_offset)
            .ok_or_else(|| MemError::InvalidArgument(format!("state `{name}` device pointer offset overflow")))?;
        let dev_ctx = self.device_context_or_err(state_device)?;
        let _guard = dev_ctx.make_current_guard()?;
        let synced =
            self.copy_host_to_dev_fast(state_device, dev_ctx, dev_addr, src, "cuMemcpyHtoD_v2(state_slice)")?;
        if !synced {
            let drv = dev_ctx.driver();
            // Synchronize legacy stream 0 so non-blocking compute streams observe completed H2D writes.
            drv.check(
                // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
                unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                "cuStreamSynchronize(state_slice_h2d)",
            )?;
        }
        Ok(())
    }

    /// Zeroes ONLY slot `slot` (`[slot * bytes_per_seq .. (slot + 1) * bytes_per_seq)`) of a
    /// `PerSeq` state on GPU (`cuMemsetD8_v2` + legacy stream-0 sync on that state's device
    /// context) and in its optional host backing pool, without disturbing any sibling slot.
    pub fn reset_state_slot(&mut self, state_name: &str, slot: usize) -> Result<(), MemError> {
        let (state_device, base_dev_ptr, active_bytes, bytes_per_seq) = {
            let owned = self
                .states
                .get(state_name)
                .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
            let StateGeometry::PerSeq { bytes_per_seq } = owned.geometry else {
                return Err(MemError::InvalidArgument(format!(
                    "reset_state_slot requires a `per_seq` state, got `{state_name}`"
                )));
            };
            (owned.device, owned.region.base_dev_ptr, owned.region.active_bytes, bytes_per_seq)
        };
        if bytes_per_seq == 0 {
            return Ok(());
        }
        let slot_u64 = slot as u64;
        let start = slot_u64.checked_mul(bytes_per_seq).ok_or_else(|| {
            MemError::InvalidArgument(format!("state `{state_name}` slot {slot} byte offset overflow"))
        })?;
        let end = start
            .checked_add(bytes_per_seq)
            .ok_or_else(|| MemError::InvalidArgument(format!("state `{state_name}` slot {slot} byte end overflow")))?;
        if end > active_bytes {
            return Err(MemError::InvalidArgument(format!(
                "state `{state_name}` slot {slot} [{start}, {end}) exceeds active_bytes ({active_bytes} B)"
            )));
        }
        if base_dev_ptr == 0 {
            return Err(MemError::InvalidArgument(format!("state `{state_name}` has no mapped device allocation")));
        }
        let dev_addr = base_dev_ptr.checked_add(start).ok_or_else(|| {
            MemError::InvalidArgument(format!("state `{state_name}` slot {slot} device pointer overflow"))
        })?;
        let len_usize = usize::try_from(bytes_per_seq).map_err(|_| {
            MemError::InvalidArgument(format!("state `{state_name}` bytes_per_seq ({bytes_per_seq}) exceeds usize"))
        })?;

        let dev_ctx = self.device_context_or_err(state_device)?;
        let _guard = dev_ctx.make_current_guard()?;
        let drv = dev_ctx.driver();
        drv.check(
            // SAFETY: Context is bound, `&mut self` grants exclusive device write access, and
            // `[dev_addr, +len_usize)` lies strictly within mapped `[0, active_bytes)`.
            unsafe { (drv.cuMemsetD8_v2)(dev_addr, 0, len_usize) },
            "cuMemsetD8_v2(reset_state_slot)",
        )?;
        drv.check(
            // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(reset_state_slot)",
        )?;

        if let Some(owned) = self.states.get_mut(state_name) {
            if let Some(ref hreg_lock) = owned.host_backing {
                let mut hreg = hreg_lock.write().unwrap_or_else(|e| e.into_inner());
                let cap = hreg.logical_bytes() as u64;
                if start < cap {
                    let start_usize = usize::try_from(start).map_err(|_| {
                        MemError::InvalidArgument(format!("state `{state_name}` slot {slot} host offset exceeds usize"))
                    })?;
                    let end_usize = usize::try_from(end.min(cap)).map_err(|_| {
                        MemError::InvalidArgument(format!("state `{state_name}` slot {slot} host end exceeds usize"))
                    })?;
                    let slice = hreg.try_as_mut_slice()?;
                    slice[start_usize..end_usize].fill(0);
                }
            }
        }
        Ok(())
    }

    /// Copies a session's discontiguous physical pages `page_ids` from a `PagedTokens` state's
    /// mapped VRAM region (`0..active_pages`) and optional DRAM `host_backing` overflow region
    /// (`active_pages..active_pages + backing_pages`) into contiguous host slice `out`.
    pub fn copy_state_pages_d2h(&self, state_name: &str, page_ids: &[u32], out: &mut [u8]) -> Result<(), MemError> {
        let owned = self
            .states
            .get(state_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
        let StateGeometry::PagedTokens { page_bytes } = owned.geometry else {
            return Err(MemError::InvalidArgument(format!(
                "copy_state_pages_d2h requires a `paged_tokens` state, got `{state_name}`"
            )));
        };
        if page_bytes == 0 {
            return Err(MemError::InvalidArgument(format!("state `{state_name}` has zero page_bytes")));
        }
        let expected_len = (page_ids.len() as u64)
            .checked_mul(page_bytes)
            .ok_or_else(|| MemError::InvalidArgument(format!("state `{state_name}` page transfer length overflow")))?;
        if out.len() as u64 != expected_len {
            return Err(MemError::InvalidArgument(format!(
                "state `{state_name}` copy_state_pages_d2h buffer len ({} B) != {} pages * {page_bytes} B ({expected_len} B)",
                out.len(),
                page_ids.len()
            )));
        }
        if page_ids.is_empty() {
            return Ok(());
        }
        let st = &owned.region;
        let active_pages = if st.base_dev_ptr != 0 { st.active_bytes / page_bytes } else { 0 };
        let backing_guard = owned.host_backing.as_ref().map(|lk| lk.read().unwrap_or_else(|e| e.into_inner()));
        let backing_slice = backing_guard.as_deref().map(HostPinnedRegion::as_slice);
        let backing_bytes = backing_slice.map_or(0u64, |s| s.len() as u64);
        let backing_pages = backing_bytes / page_bytes;
        let total_pages = active_pages.saturating_add(backing_pages);
        if total_pages == 0 {
            return Err(MemError::InvalidArgument(format!("state `{state_name}` has no mapped device allocation")));
        }

        let mut needs_vram = false;
        for (idx, &pid) in page_ids.iter().enumerate() {
            let pid_u64 = pid as u64;
            if pid_u64 < active_pages {
                let off = pid_u64.checked_mul(page_bytes).ok_or_else(|| {
                    MemError::InvalidArgument(format!("state `{state_name}` page_ids[{idx}]={pid} offset overflow"))
                })?;
                let end = off.checked_add(page_bytes).ok_or_else(|| {
                    MemError::InvalidArgument(format!("state `{state_name}` page_ids[{idx}]={pid} end overflow"))
                })?;
                if end > st.active_bytes {
                    return Err(MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} out of bounds (active_pages={active_pages}, active_bytes={} B, page_bytes={page_bytes} B)",
                        st.active_bytes
                    )));
                }
                st.base_dev_ptr.checked_add(off).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} device pointer overflow"
                    ))
                })?;
                needs_vram = true;
            } else {
                let host_idx = pid_u64 - active_pages;
                let host_end = host_idx.checked_add(1).and_then(|n| n.checked_mul(page_bytes)).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} backing offset overflow"
                    ))
                })?;
                if backing_slice.is_none() || host_end > backing_bytes {
                    return Err(MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} out of bounds (active_pages={active_pages}, backing_pages={backing_pages}, page_bytes={page_bytes} B)"
                    )));
                }
            }
        }

        let page_bytes_usize = usize::try_from(page_bytes)
            .map_err(|_| MemError::InvalidArgument(format!("state `{state_name}` page_bytes exceeds usize")))?;
        let vram_ctx = if needs_vram {
            let dev_ctx = self.device_context_or_err(owned.device)?;
            let guard = dev_ctx.make_current_guard()?;
            Some((dev_ctx, guard))
        } else {
            None
        };

        let mut i = 0usize;
        while i < page_ids.len() {
            let start_pid = page_ids[i] as u64;
            let in_vram = start_pid < active_pages;
            let mut run = 1usize;
            while i + run < page_ids.len() {
                let next_pid = page_ids[i + run] as u64;
                if next_pid == start_pid + run as u64 && (next_pid < active_pages) == in_vram {
                    run += 1;
                } else {
                    break;
                }
            }
            let dst_off = i * page_bytes_usize;
            let run_bytes = run * page_bytes_usize;
            if in_vram {
                let (dev_ctx, _) = vram_ctx.as_ref().expect("VRAM context bound");
                let dev_addr = st.base_dev_ptr + start_pid * page_bytes;
                self.copy_dev_to_host_fast(
                    owned.device,
                    dev_ctx,
                    dev_addr,
                    &mut out[dst_off..dst_off + run_bytes],
                    "cuMemcpyDtoH_v2(state_pages)",
                )?;
            } else {
                let hslice = backing_slice.expect("validated host_backing present");
                let src_off = ((start_pid - active_pages) as usize) * page_bytes_usize;
                out[dst_off..dst_off + run_bytes].copy_from_slice(&hslice[src_off..src_off + run_bytes]);
            }
            i += run;
        }
        Ok(())
    }

    /// Copies contiguous host slice `data` into a session's discontiguous physical pages
    /// `page_ids` across a `PagedTokens` state's mapped VRAM region (`0..active_pages`) and
    /// optional DRAM `host_backing` overflow region (`active_pages..active_pages + backing_pages`).
    pub fn copy_state_pages_h2d(&mut self, state_name: &str, page_ids: &[u32], data: &[u8]) -> Result<(), MemError> {
        let (state_device, st, page_bytes, backing_bytes) = {
            let owned = self
                .states
                .get(state_name)
                .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
            let StateGeometry::PagedTokens { page_bytes } = owned.geometry else {
                return Err(MemError::InvalidArgument(format!(
                    "copy_state_pages_h2d requires a `paged_tokens` state, got `{state_name}`"
                )));
            };
            if page_bytes == 0 {
                return Err(MemError::InvalidArgument(format!("state `{state_name}` has zero page_bytes")));
            }
            let backing_bytes = owned
                .host_backing
                .as_ref()
                .map_or(0u64, |lk| lk.read().unwrap_or_else(|e| e.into_inner()).logical_bytes() as u64);
            (owned.device, owned.region, page_bytes, backing_bytes)
        };
        let expected_len = (page_ids.len() as u64)
            .checked_mul(page_bytes)
            .ok_or_else(|| MemError::InvalidArgument(format!("state `{state_name}` page transfer length overflow")))?;
        if data.len() as u64 != expected_len {
            return Err(MemError::InvalidArgument(format!(
                "state `{state_name}` copy_state_pages_h2d buffer len ({} B) != {} pages * {page_bytes} B ({expected_len} B)",
                data.len(),
                page_ids.len()
            )));
        }
        if page_ids.is_empty() {
            return Ok(());
        }
        let active_pages = if st.base_dev_ptr != 0 { st.active_bytes / page_bytes } else { 0 };
        let backing_pages = backing_bytes / page_bytes;
        let total_pages = active_pages.saturating_add(backing_pages);
        if total_pages == 0 {
            return Err(MemError::InvalidArgument(format!("state `{state_name}` has no mapped device allocation")));
        }

        let mut needs_vram = false;
        let mut needs_host = false;
        for (idx, &pid) in page_ids.iter().enumerate() {
            let pid_u64 = pid as u64;
            if pid_u64 < active_pages {
                let off = pid_u64.checked_mul(page_bytes).ok_or_else(|| {
                    MemError::InvalidArgument(format!("state `{state_name}` page_ids[{idx}]={pid} offset overflow"))
                })?;
                let end = off.checked_add(page_bytes).ok_or_else(|| {
                    MemError::InvalidArgument(format!("state `{state_name}` page_ids[{idx}]={pid} end overflow"))
                })?;
                if end > st.active_bytes {
                    return Err(MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} out of bounds (active_pages={active_pages}, active_bytes={} B, page_bytes={page_bytes} B)",
                        st.active_bytes
                    )));
                }
                st.base_dev_ptr.checked_add(off).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} device pointer overflow"
                    ))
                })?;
                needs_vram = true;
            } else {
                let host_idx = pid_u64 - active_pages;
                let host_end = host_idx.checked_add(1).and_then(|n| n.checked_mul(page_bytes)).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} backing offset overflow"
                    ))
                })?;
                if backing_pages == 0 || host_end > backing_bytes {
                    return Err(MemError::InvalidArgument(format!(
                        "state `{state_name}` page_ids[{idx}]={pid} out of bounds (active_pages={active_pages}, backing_pages={backing_pages}, page_bytes={page_bytes} B)"
                    )));
                }
                needs_host = true;
            }
        }

        let page_bytes_usize = usize::try_from(page_bytes)
            .map_err(|_| MemError::InvalidArgument(format!("state `{state_name}` page_bytes exceeds usize")))?;

        if needs_host {
            let _ = self.ensure_state_backing_pinned(state_name)?;
            let owned = self.states.get_mut(state_name).expect("state validated above");
            let mut hreg = owned
                .host_backing
                .as_ref()
                .expect("backing validated above")
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let hslice = hreg.try_as_mut_slice()?;
            let mut i = 0usize;
            while i < page_ids.len() {
                let start_pid = page_ids[i] as u64;
                if start_pid < active_pages {
                    i += 1;
                    continue;
                }
                let mut run = 1usize;
                while i + run < page_ids.len() && page_ids[i + run] as u64 == start_pid + run as u64 {
                    run += 1;
                }
                let src_off = i * page_bytes_usize;
                let dst_off = ((start_pid - active_pages) as usize) * page_bytes_usize;
                let run_bytes = run * page_bytes_usize;
                hslice[dst_off..dst_off + run_bytes].copy_from_slice(&data[src_off..src_off + run_bytes]);
                i += run;
            }
        }

        if needs_vram {
            let dev_ctx = self.device_context_or_err(state_device)?;
            let _guard = dev_ctx.make_current_guard()?;
            let mut needs_stream_sync = false;

            let mut i = 0usize;
            while i < page_ids.len() {
                let start_pid = page_ids[i] as u64;
                if start_pid >= active_pages {
                    i += 1;
                    continue;
                }
                let mut run = 1usize;
                while i + run < page_ids.len() {
                    let next_pid = page_ids[i + run] as u64;
                    if next_pid == start_pid + run as u64 && next_pid < active_pages {
                        run += 1;
                    } else {
                        break;
                    }
                }
                let dev_addr = st.base_dev_ptr + start_pid * page_bytes;
                let src_off = i * page_bytes_usize;
                let run_bytes = run * page_bytes_usize;
                let synced = self.copy_host_to_dev_fast(
                    state_device,
                    dev_ctx,
                    dev_addr,
                    &data[src_off..src_off + run_bytes],
                    "cuMemcpyHtoD_v2(state_pages)",
                )?;
                needs_stream_sync |= !synced;
                i += run;
            }
            if needs_stream_sync {
                let drv = dev_ctx.driver();
                // Synchronize legacy stream 0 once after all direct page transfers so non-blocking
                // compute streams observe every completed page write.
                drv.check(
                    // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
                    unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                    "cuStreamSynchronize(state_pages_h2d)",
                )?;
            }
        }
        Ok(())
    }

    /// Copies one or more `(src_offset, dst_offset, len_bytes)` byte slices inside persistent state
    /// `state_name`'s mapped device region directly on GPU via `cuMemcpyDtoDAsync_v2` (zero host
    /// bounce allocations and zero PCIe transfers), followed by a single legacy stream-0
    /// synchronization so non-blocking compute streams observe every copy cleanly.
    ///
    /// Entries with `len_bytes == 0 || src_offset == dst_offset` are skipped. Every active entry is
    /// validated upfront against `active_bytes` with checked arithmetic and intra-copy overlap
    /// (`src < dst + len && dst < src + len`) fails closed before any GPU or host copy runs.
    /// When a non-`PagedTokens` state (e.g. `PerSeq`) also has a writable `host_backing` covering
    /// both ranges, mirrors the copy in host backing so it remains coherent. For `PagedTokens`,
    /// `host_backing` stores overflow pages `active_pages..active_pages + backing_pages` (not a
    /// mirror of VRAM `0..active_pages`), so VRAM slice copies NEVER mutate `host_backing`.
    pub fn copy_state_slices_d2d(&mut self, state_name: &str, copies: &[(u64, u64, u64)]) -> Result<(), MemError> {
        let (state_device, sr) = {
            let owned = self
                .states
                .get(state_name)
                .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
            (owned.device, owned.region)
        };
        if copies.is_empty() {
            return Ok(());
        }

        // Validate every active entry upfront before mutating GPU or host backing state.
        let mut active_count = 0usize;
        for (idx, &(src_off, dst_off, len)) in copies.iter().enumerate() {
            if len == 0 || src_off == dst_off {
                continue;
            }
            let src_end = src_off.checked_add(len).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{state_name}` d2d copy[{idx}] src offset overflow"))
            })?;
            let dst_end = dst_off.checked_add(len).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{state_name}` d2d copy[{idx}] dst offset overflow"))
            })?;
            if src_end > sr.active_bytes || dst_end > sr.active_bytes {
                return Err(MemError::InvalidArgument(format!(
                    "state `{state_name}` d2d copy[{idx}] ([{src_off}, {src_end}) -> [{dst_off}, {dst_end})) exceeds active_bytes ({} B)",
                    sr.active_bytes
                )));
            }
            if src_off < dst_end && dst_off < src_end {
                return Err(MemError::InvalidArgument(format!(
                    "state `{state_name}` d2d copy[{idx}] has overlapping src [{src_off}, {src_end}) and dst [{dst_off}, {dst_end})"
                )));
            }
            usize::try_from(len).map_err(|_| {
                MemError::InvalidArgument(format!("state `{state_name}` d2d copy[{idx}] len ({len}) exceeds usize"))
            })?;
            if sr.base_dev_ptr != 0 {
                sr.base_dev_ptr.checked_add(src_end).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` d2d copy[{idx}] src device pointer overflow"
                    ))
                })?;
                sr.base_dev_ptr.checked_add(dst_end).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` d2d copy[{idx}] dst device pointer overflow"
                    ))
                })?;
            }
            active_count += 1;
        }
        if active_count == 0 {
            return Ok(());
        }

        if sr.base_dev_ptr != 0 {
            let dev_ctx = self.device_context_or_err(state_device)?;
            let _guard = dev_ctx.make_current_guard()?;
            let drv = dev_ctx.driver();
            // Declared AFTER `_guard` so `Stream0SyncGuard::drop` drains stream 0 while `dev_ctx`
            // is still current even on early `?` error or panic unwind.
            let mut sync_guard = Stream0SyncGuard::new(drv);
            for &(src_off, dst_off, len) in copies {
                if len == 0 || src_off == dst_off {
                    continue;
                }
                let src_ptr = sr.base_dev_ptr + src_off;
                let dst_ptr = sr.base_dev_ptr + dst_off;
                let len_usize = len as usize;
                drv.check(
                    // SAFETY: Context is bound, `&mut self` grants exclusive device write access,
                    // `[src_ptr, +len_usize)` and `[dst_ptr, +len_usize)` were validated strictly
                    // within mapped `[0, sr.active_bytes)` and non-overlapping, and `null_mut()`
                    // denotes the legacy default stream.
                    unsafe { (drv.cuMemcpyDtoDAsync_v2)(dst_ptr, src_ptr, len_usize, std::ptr::null_mut()) },
                    "cuMemcpyDtoDAsync_v2(state_slices)",
                )?;
                sync_guard.mark_pending();
            }
            // Synchronize legacy stream 0 once so `CU_STREAM_NON_BLOCKING` execution streams
            // observe every completed D2D copy cleanly.
            sync_guard.sync_now("cuStreamSynchronize(state_slices_d2d)")?;
        }

        if let Some(owned) = self.states.get_mut(state_name) {
            // `PagedTokens` `host_backing` stores overflow pages (`active_pages..`), NOT a mirror
            // of VRAM `[0..active_bytes)` — mirroring VRAM copies there would corrupt live overflow pages.
            if !matches!(owned.geometry, StateGeometry::PagedTokens { .. }) {
                if let Some(ref hreg_lock) = owned.host_backing {
                    let mut hreg = hreg_lock.write().unwrap_or_else(|e| e.into_inner());
                    let cap = hreg.logical_bytes() as u64;
                    let has_covered = copies.iter().any(|&(src_off, dst_off, len)| {
                        len > 0 && src_off != dst_off && src_off + len <= cap && dst_off + len <= cap
                    });
                    if has_covered {
                        let slice = hreg.try_as_mut_slice()?;
                        for &(src_off, dst_off, len) in copies {
                            if len == 0 || src_off == dst_off {
                                continue;
                            }
                            let src_end = src_off + len;
                            let dst_end = dst_off + len;
                            if src_end <= cap && dst_end <= cap {
                                slice.copy_within(src_off as usize..src_end as usize, dst_off as usize);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Copies one or more `(src_page, dst_page)` physical pages inside a `PagedTokens` state across
    /// VRAM (`0..active_pages`) and optional DRAM `host_backing` (`active_pages..active_pages + backing_pages`),
    /// using direct GPU D2D when all pages are in VRAM and handling VRAM<->Host / Host<->Host
    /// transparently whenever overflow pages are involved.
    pub fn copy_state_pages_d2d(&mut self, state_name: &str, page_moves: &[(u32, u32)]) -> Result<(), MemError> {
        let (state_device, sr, page_bytes, backing_bytes) = {
            let owned = self
                .states
                .get(state_name)
                .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
            let StateGeometry::PagedTokens { page_bytes } = owned.geometry else {
                return Err(MemError::InvalidArgument(format!(
                    "copy_state_pages_d2d requires a `paged_tokens` state, got `{state_name}`"
                )));
            };
            if page_bytes == 0 {
                return Err(MemError::InvalidArgument(format!("state `{state_name}` has zero page_bytes")));
            }
            let backing_bytes = owned
                .host_backing
                .as_ref()
                .map_or(0u64, |lk| lk.read().unwrap_or_else(|e| e.into_inner()).logical_bytes() as u64);
            (owned.device, owned.region, page_bytes, backing_bytes)
        };
        if page_moves.is_empty() {
            return Ok(());
        }
        let active_pages = if sr.base_dev_ptr != 0 { sr.active_bytes / page_bytes } else { 0 };
        let backing_pages = backing_bytes / page_bytes;
        let total_pages = active_pages.saturating_add(backing_pages);

        let mut uses_overflow = false;
        let mut active_moves = 0usize;
        for (idx, &(src_page, dst_page)) in page_moves.iter().enumerate() {
            if src_page == dst_page {
                continue;
            }
            if u64::from(src_page) >= total_pages || u64::from(dst_page) >= total_pages {
                return Err(MemError::InvalidArgument(format!(
                    "state `{state_name}` page_moves[{idx}] ({src_page} -> {dst_page}) out of bounds (active_pages={active_pages}, backing_pages={backing_pages})"
                )));
            }
            if u64::from(src_page) >= active_pages || u64::from(dst_page) >= active_pages {
                uses_overflow = true;
            }
            active_moves += 1;
        }
        if active_moves == 0 {
            return Ok(());
        }

        if !uses_overflow {
            let mut copies = Vec::with_capacity(active_moves);
            for (idx, &(src_page, dst_page)) in page_moves.iter().enumerate() {
                if src_page == dst_page {
                    continue;
                }
                let src_off = u64::from(src_page).checked_mul(page_bytes).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` page_moves[{idx}] src_page={src_page} offset overflow"
                    ))
                })?;
                let dst_off = u64::from(dst_page).checked_mul(page_bytes).ok_or_else(|| {
                    MemError::InvalidArgument(format!(
                        "state `{state_name}` page_moves[{idx}] dst_page={dst_page} offset overflow"
                    ))
                })?;
                copies.push((src_off, dst_off, page_bytes));
            }
            return self.copy_state_slices_d2d(state_name, &copies);
        }

        let _ = self.ensure_state_backing_pinned(state_name)?;
        let page_bytes_usize = usize::try_from(page_bytes)
            .map_err(|_| MemError::InvalidArgument(format!("state `{state_name}` page_bytes exceeds usize")))?;
        let needs_gpu =
            page_moves.iter().any(|&(s, d)| s != d && (u64::from(s) < active_pages || u64::from(d) < active_pages));

        // Extract context clone before taking `&mut self.states` for host backing slice access.
        let dev_ctx_opt = if needs_gpu { Some(Arc::clone(self.device_context_or_err(state_device)?)) } else { None };
        let _ctx_guard = match dev_ctx_opt.as_ref() {
            Some(ctx) => Some(ctx.make_current_guard()?),
            None => None,
        };
        // Declared AFTER `_ctx_guard` so `Stream0SyncGuard::drop` drains stream 0 while the
        // owning CUDA context is still current even on early `?` error or panic unwind.
        let mut sync_guard = dev_ctx_opt.as_ref().map(|ctx| Stream0SyncGuard::new(ctx.driver()));
        let owned = self.states.get_mut(state_name).expect("state validated above");
        let mut hreg = owned
            .host_backing
            .as_ref()
            .expect("overflow backing validated above")
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let hslice = hreg.try_as_mut_slice()?;

        for &(src_page, dst_page) in page_moves {
            if src_page == dst_page {
                continue;
            }
            let src_u64 = u64::from(src_page);
            let dst_u64 = u64::from(dst_page);
            match (src_u64 < active_pages, dst_u64 < active_pages) {
                (true, true) => {
                    let drv = dev_ctx_opt.as_ref().expect("gpu ctx").driver();
                    let src_ptr = sr.base_dev_ptr + src_u64 * page_bytes;
                    let dst_ptr = sr.base_dev_ptr + dst_u64 * page_bytes;
                    drv.check(
                        // SAFETY: Context is bound, both pages are disjoint and validated in `[0, sr.active_bytes)`.
                        unsafe { (drv.cuMemcpyDtoDAsync_v2)(dst_ptr, src_ptr, page_bytes_usize, std::ptr::null_mut()) },
                        "cuMemcpyDtoDAsync_v2(state_pages_mixed)",
                    )?;
                    if let Some(ref mut sg) = sync_guard {
                        sg.mark_pending();
                    }
                }
                (false, false) => {
                    // Drain any prior pinned-host `cuMemcpyHtoD_v2` DMA read on stream 0 before
                    // CPU `copy_within` mutates `host_backing` in place.
                    if let Some(ref mut sg) = sync_guard {
                        sg.sync_now("cuStreamSynchronize(state_pages_mixed_pre_host)")?;
                    }
                    let src_off = ((src_u64 - active_pages) as usize) * page_bytes_usize;
                    let dst_off = ((dst_u64 - active_pages) as usize) * page_bytes_usize;
                    hslice.copy_within(src_off..src_off + page_bytes_usize, dst_off);
                }
                (true, false) => {
                    let drv = dev_ctx_opt.as_ref().expect("gpu ctx").driver();
                    let src_ptr = sr.base_dev_ptr + src_u64 * page_bytes;
                    let dst_off = ((dst_u64 - active_pages) as usize) * page_bytes_usize;
                    drv.check(
                        // SAFETY: Context is bound, `src_ptr` is validated in `[0, sr.active_bytes)`,
                        // and `hslice[dst_off..+page_bytes_usize]` is exclusively borrowed & in bounds.
                        unsafe {
                            (drv.cuMemcpyDtoH_v2)(
                                hslice[dst_off..dst_off + page_bytes_usize].as_mut_ptr().cast(),
                                src_ptr,
                                page_bytes_usize,
                            )
                        },
                        "cuMemcpyDtoH_v2(state_pages_mixed)",
                    )?;
                    if let Some(ref mut sg) = sync_guard {
                        sg.clear_pending();
                    }
                }
                (false, true) => {
                    let drv = dev_ctx_opt.as_ref().expect("gpu ctx").driver();
                    let src_off = ((src_u64 - active_pages) as usize) * page_bytes_usize;
                    let dst_ptr = sr.base_dev_ptr + dst_u64 * page_bytes;
                    drv.check(
                        // SAFETY: Context is bound, `dst_ptr` is validated in `[0, sr.active_bytes)`,
                        // and `hslice[src_off..+page_bytes_usize]` is in bounds.
                        unsafe {
                            (drv.cuMemcpyHtoD_v2)(
                                dst_ptr,
                                hslice[src_off..src_off + page_bytes_usize].as_ptr().cast(),
                                page_bytes_usize,
                            )
                        },
                        "cuMemcpyHtoD_v2(state_pages_mixed)",
                    )?;
                    if let Some(ref mut sg) = sync_guard {
                        sg.mark_pending();
                    }
                }
            }
        }
        if let Some(ref mut sg) = sync_guard {
            sg.sync_now("cuStreamSynchronize(state_pages_mixed)")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::NumaPolicy;

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn gpu_pin_thread_guard_joins_and_marks_pinned_on_panic_unwind() {
        let gpu = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = CudaContext::new(gpu).expect("open CUDA test device");
        let mut reg =
            HostPinnedRegion::alloc_unpinned(Arc::clone(&ctx), 65536, NumaPolicy::GpuLocal, ctx.numa_node(), None)
                .unwrap();
        reg.touch_pages_zero();
        let ptr_addr = reg.host_ptr() as usize;
        let mapped_len = reg.mapped_len();

        let mut host_pinned_buffers = BTreeMap::new();
        host_pinned_buffers.insert("w".to_string(), reg);
        let mut buffers = BTreeMap::new();
        buffers.insert(
            "w".to_string(),
            BufferAddr {
                host_ptr: Some(ptr_addr as *mut u8),
                dev_ptr: 0,
                bytes: 65536,
                tier: ArenaTier::HostPinned,
                align: 64,
                reset_before_exec: None,
            },
        );

        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard = PinThreadGuard::spawn(&mut host_pinned_buffers, &mut buffers, &ctx, 1);
            assert!(guard.send(("w".to_string(), ptr_addr, mapped_len)));
            panic!("simulated load panic during Pin-After-Fill");
        }));
        assert!(unwind.is_err(), "expected panic to unwind through PinThreadGuard");

        // `PinThreadGuard::drop` must have closed `pin_tx`, joined `pin_thread`, and marked `w` pinned!
        assert!(host_pinned_buffers["w"].is_pinned(), "registered region must be marked pinned on unwind");
        assert_ne!(buffers["w"].dev_ptr, 0, "BufferAddr dev_ptr must be updated on unwind");
    }

    #[test]
    fn cpu_plan_byte_pool_vmm_no_cliff_and_chunk_granularity() {
        let gran = 2 * 1024 * 1024u64;
        let chunk_64m = 64 * 1024 * 1024u64;
        let total_24g = 24 * 1024 * 1024 * 1024u64;
        let free_21g = 21 * 1024 * 1024 * 1024u64;
        let max_20g = 20 * 1024 * 1024 * 1024u64;

        let (res, init, chunk) = plan_byte_pool_vmm(0, max_20g, chunk_64m, gran, total_24g, free_21g, 1, 0, 0, None);
        assert_eq!(chunk, chunk_64m, "must use manifest chunk_mib = 64 MiB");
        assert_eq!(init, max_20g, "min_bytes = 0 must still auto-size up to max_bytes");
        assert_eq!(res, max_20g);
        assert!(init / chunk <= 320, "20 GiB pool must use <= 320 VMM handles, got {}", init / chunk);

        let (_, init_small, chunk_small) = plan_byte_pool_vmm(
            2 * 1024 * 1024,
            max_20g,
            chunk_64m,
            gran,
            total_24g,
            free_21g,
            1,
            0,
            0,
            Some(6 * 1024 * 1024),
        );
        assert_eq!(init_small, 6 * 1024 * 1024);
        assert_eq!(chunk_small, gran);
    }

    #[test]
    fn gpu_ordinals_mapping_out_of_range_fails_closed() {
        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "ordinals-test",
          "arenas": {
            "v0": { "tier": "vram_static", "device": 0 },
            "v1": { "tier": "vram_static", "device": 1 }
          },
          "buffers": {
            "a": { "arena": "v0", "dtype": "u8", "shape": [64], "kind": "workspace" },
            "b": { "arena": "v1", "dtype": "u8", "shape": [64], "kind": "workspace" }
          },
          "modules": {},
          "ops": {
            "k": { "params": ["in buffer<u8>@v0", "out buffer<u8>@v1", "u64"], "impl": { "launches": [{ "entry": "extern:peer_copy" }] } }
          },
          "programs": {
            "p": { "init": true, "calls": [{ "op": "k", "args": [{ "buf": "a" }, { "buf": "b" }, { "u64": 64 }] }] }
          }
        }"#;
        let m = kaze_edge_manifest::Manifest::from_json_str(manifest_json).unwrap();
        let v = kaze_edge_manifest::verify(&m, None).unwrap();
        // Providing only 1 ordinal when manifest references logical device 1 must fail closed!
        let err = MemoryManager::allocate_with_options(
            0,
            &v,
            MemConfig::default(),
            &BTreeMap::new(),
            None,
            AllocateOptions { gpu_ordinals: vec![0], ..AllocateOptions::default() },
        )
        .err()
        .expect("logical device 1 beyond gpu_ordinals.len()==1 must fail closed");
        assert!(
            matches!(&err, MemError::InvalidArgument(msg) if msg.contains("logical CUDA device 1") && msg.contains("gpu_ordinals")),
            "got: {err}"
        );
    }
}
