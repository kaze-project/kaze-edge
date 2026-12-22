//! Memory bridge between `kaze-edge-exec` and `kaze-edge-mem`.
//!
//! Defines the `ExecMemory` trait and generic `SharedExec<T>` adapter (aliased as
//! `SharedMemoryManager` and `SharedExecMemory`) bridging `kaze-edge-mem::MemoryManager`
//! into `Engine` and resident DMA/NVMe workers, plus thin NUMA anonymous-page helpers
//! delegating all OS syscalls to `kaze-edge-mem::os`.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

use kaze_edge_manifest::ArenaTier;
use kaze_edge_mem::cuda_driver::{CUdevice, CUdeviceptr, CUstream, CudaContext, CudaDriver};
use kaze_edge_mem::{os, MemError, MemoryManager, NvmeGatherHandle, StateBackingOdirectHandle};
pub use kaze_edge_mem::{BufferAddr, NvmeGatherStats, StateRegion, TierBytesBreakdown};

use crate::ExecError;

/// Abstract memory backend consumed by `Engine` and resident DMA/NVMe workers.
pub trait ExecMemory: Send + Sync {
    fn buffer(&self, name: &str) -> Option<BufferAddr>;
    fn state(&self, name: &str) -> Option<StateRegion>;
    fn set_state_active_bytes(&mut self, name: &str, active_bytes: u64) -> Result<u64, ExecError>;
    fn reset_mailboxes(&self);
    fn copy_h2d(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError>;
    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError>;
    fn buffer_names(&self) -> Vec<String>;

    /// Enqueues an asynchronous H2D copy onto `stream` for device buffers (avoiding legacy stream 0
    /// sync barriers on hot-path fills) or performs a direct host write for host-resident buffers.
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream on the bound context, and for device-resident buffers
    /// the backing storage of `data` must remain alive and unmodified until `stream` completes.
    unsafe fn copy_h2d_async(&mut self, buf_name: &str, data: &[u8], _stream: CUstream) -> Result<(), ExecError> {
        self.copy_h2d(buf_name, data)
    }

    /// Bounds-checked offset read of `[byte_offset, byte_offset + out.len())` from buffer `buf_name`.
    fn copy_d2h_offset(&self, buf_name: &str, byte_offset: usize, out: &mut [u8]) -> Result<(), ExecError> {
        if byte_offset == 0 {
            self.copy_d2h(buf_name, out)
        } else {
            Err(ExecError::Unsupported(format!("copy_d2h_offset unsupported for `{buf_name}`")))
        }
    }

    /// Zeroes buffer `buf_name` without eagerly faulting unpinned (`pin_strategy: "none"`) host pages
    /// into physical RSS (`madvise(MADV_DONTNEED)` when backed by `MemoryManager`).
    fn zero_buffer(&mut self, buf_name: &str) -> Result<(), ExecError> {
        let Some(addr) = self.buffer(buf_name) else {
            return Err(ExecError::InvalidArg(format!("unknown buffer `{buf_name}`")));
        };
        if addr.bytes == 0 {
            return Ok(());
        }
        if let Some(hptr) = addr.host_ptr {
            if !hptr.is_null() {
                let len = usize::try_from(addr.bytes).map_err(|_| {
                    ExecError::InvalidArg(format!("buffer `{buf_name}` zero length {} exceeds usize", addr.bytes))
                })?;
                // SAFETY: `hptr` owns `len` writable host bytes and `&mut self` grants exclusive access.
                unsafe {
                    std::ptr::write_bytes(hptr, 0, len);
                }
                return Ok(());
            }
        }
        Err(ExecError::Unsupported(format!("zero_buffer unsupported for device-only buffer `{buf_name}`")))
    }

    /// Copies `out.len()` bytes from persistent state `state_name`'s mapped device region into `out`.
    fn copy_state_d2h(&self, state_name: &str, _out: &mut [u8]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_d2h unsupported for `{state_name}`")))
    }

    /// Copies `data` into persistent state `state_name`'s mapped device region.
    fn copy_state_h2d(&mut self, state_name: &str, _data: &[u8]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_h2d unsupported for `{state_name}`")))
    }

    /// Copies `out.len()` bytes starting at `byte_offset` from persistent state `state_name` into `out`.
    fn copy_state_slice_d2h(&self, state_name: &str, byte_offset: u64, out: &mut [u8]) -> Result<(), ExecError> {
        if byte_offset == 0 {
            self.copy_state_d2h(state_name, out)
        } else {
            Err(ExecError::Unsupported(format!("copy_state_slice_d2h unsupported for `{state_name}`")))
        }
    }

    /// Copies `data` starting at `byte_offset` into persistent state `state_name`.
    fn copy_state_slice_h2d(&mut self, state_name: &str, byte_offset: u64, data: &[u8]) -> Result<(), ExecError> {
        if byte_offset == 0 {
            self.copy_state_h2d(state_name, data)
        } else {
            Err(ExecError::Unsupported(format!("copy_state_slice_h2d unsupported for `{state_name}`")))
        }
    }

    /// Zeroes a single sequence `slot` (`[slot * bytes_per_seq, (slot + 1) * bytes_per_seq)`)
    /// inside a `PerSeq` persistent state (and its host backing if present).
    fn reset_state_slot(&mut self, state_name: &str, _slot: usize) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("reset_state_slot unsupported for `{state_name}`")))
    }

    /// Copies discontiguous physical pages `page_ids` from a `PagedTokens` state into `out`.
    fn copy_state_pages_d2h(&self, state_name: &str, _page_ids: &[u32], _out: &mut [u8]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_pages_d2h unsupported for `{state_name}`")))
    }

    /// Copies contiguous host slice `data` into discontiguous physical pages `page_ids` of a
    /// `PagedTokens` state.
    fn copy_state_pages_h2d(&mut self, state_name: &str, _page_ids: &[u32], _data: &[u8]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_pages_h2d unsupported for `{state_name}`")))
    }

    /// Copies `(src_offset, dst_offset, len_bytes)` byte slices inside persistent state
    /// `state_name` directly on GPU via `cuMemcpyDtoDAsync_v2` (and mirrors writable host backing
    /// when covered).
    fn copy_state_slices_d2d(&mut self, state_name: &str, _copies: &[(u64, u64, u64)]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_slices_d2d unsupported for `{state_name}`")))
    }

    /// Copies `(src_page, dst_page)` physical pages inside a `PagedTokens` state directly on GPU
    /// via `cuMemcpyDtoDAsync_v2`.
    fn copy_state_pages_d2d(&mut self, state_name: &str, _page_moves: &[(u32, u32)]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_pages_d2d unsupported for `{state_name}`")))
    }

    /// Returns the resolved minimum physical byte floor for persistent state `state_name`.
    fn state_min_bytes(&self, state_name: &str) -> Option<u64> {
        let _ = state_name;
        None
    }

    /// Returns the logical GPU device index owning VRAM buffer `name` (`None` for host/NVMe or unknown).
    fn buffer_device(&self, name: &str) -> Option<u32> {
        let _ = name;
        None
    }

    /// Returns the logical GPU device index owning persistent state `name` (`None` if unknown).
    fn state_device(&self, name: &str) -> Option<u32> {
        let _ = name;
        None
    }

    /// Returns the retained [`CudaContext`] for logical GPU `device`, if provisioned.
    fn device_context(&self, device: u32) -> Option<Arc<CudaContext>> {
        let _ = device;
        None
    }

    /// Returns all retained GPU device contexts keyed by logical device index.
    fn device_contexts(&self) -> BTreeMap<u32, Arc<CudaContext>> {
        BTreeMap::new()
    }

    /// Issues an asynchronous cross-GPU peer copy of `bytes` from `(src_dev, src_ptr)` to
    /// `(dst_dev, dst_ptr)` on `stream` (backing `extern:peer_copy`).
    ///
    /// # Safety
    /// `src_ptr` and `dst_ptr` must be valid device allocations for `bytes` on `src_dev` and
    /// `dst_dev` respectively, and `stream` must be a valid `CUstream` (or null).
    unsafe fn peer_copy_async(
        &self,
        dst_dev: u32,
        dst_ptr: CUdeviceptr,
        src_dev: u32,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), ExecError> {
        let _ = (dst_dev, dst_ptr, src_dev, src_ptr, bytes, stream);
        Err(ExecError::Unsupported("peer_copy_async requires kaze-edge-mem::MemoryManager".into()))
    }

    /// Resets persistent state `state_name`'s optional host `backing_arena` to zeros without
    /// faulting unpinned (`pin_strategy: "none"` or lazy `PinAfterFill`) pages into physical RSS.
    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        if let Some(st) = self.state(state_name) {
            if let Some(hptr) = st.backing_host_ptr {
                if !hptr.is_null() && st.backing_bytes > 0 {
                    let host_len = usize::try_from(st.backing_bytes).map_err(|_| {
                        ExecError::InvalidArg(format!(
                            "state `{state_name}` backing zero length {} exceeds usize",
                            st.backing_bytes
                        ))
                    })?;
                    // SAFETY: `hptr` owns `st.backing_bytes` writable host bytes and `&mut self`
                    // guarantees exclusive access after GPU synchronization.
                    unsafe {
                        std::ptr::write_bytes(hptr, 0, host_len);
                    }
                }
            }
        }
        Ok(())
    }

    /// Lazily touches and CUDA-pins persistent state `state_name`'s `PinStrategy::PinAfterFill`
    /// host `backing_arena` on first overflow. Returns `Ok(true)` if `backing_dev_ptr` transitioned
    /// from `0` to a live CUDA device pointer.
    fn ensure_state_backing_pinned(&mut self, state_name: &str) -> Result<bool, ExecError> {
        let _ = state_name;
        Ok(false)
    }

    /// Monotonic layout epoch bumped on pointer- or mapping-changing mutations (lazy pinning,
    /// source-buffer release, file-mmap transitions) so `Engine` invalidates stale CUDA Graphs.
    fn layout_epoch(&self) -> u64 {
        0
    }

    /// Returns `true` when unified UMA memory mode is active on the primary device or ledger.
    fn is_uma_active(&self) -> bool {
        false
    }

    /// Total physically mapped bytes across elastic `vram_vmm` states (for telemetry).
    fn vram_vmm_active_bytes(&self) -> u64 {
        0
    }

    /// Live CUDA device minimum VMM allocation granularity in bytes (e.g. 2 MiB), or `0` if unavailable.
    fn vmm_granularity_bytes(&self) -> u64 {
        0
    }

    /// Actual VMM physical chunk step in bytes for a `vram_vmm`-backed state,
    /// or `None` if `state_name` does not exist or is statically allocated.
    fn state_vmm_chunk_bytes(&self, state_name: &str) -> Option<u64> {
        let _ = state_name;
        None
    }

    /// Returns `true` if `state_name` is backed by elastic CUDA VMM (`vram_vmm`).
    fn is_state_vmm(&self, state_name: &str) -> bool {
        let _ = state_name;
        false
    }

    /// Returns a map of live physically mapped bytes for every `vram_vmm`-backed state.
    fn query_vmm_active_bytes(&self) -> BTreeMap<String, u64> {
        BTreeMap::new()
    }

    /// Returns a detailed per-tier physical memory breakdown across VRAM and host arenas.
    fn tier_bytes_breakdown(&self) -> TierBytesBreakdown {
        TierBytesBreakdown::default()
    }

    /// Frees all `BufferKind::Source` allocations once `derive` programs complete,
    /// returning the total freed bytes.
    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        Ok(0)
    }

    /// Grows auto-sized `vram_vmm` `BytePool` states into GPU VRAM freed after `release_source_buffers`.
    fn reclaim_free_vram_for_byte_pools(&mut self) -> Result<u64, MemError> {
        Ok(0)
    }

    /// Downcasts to `&mut MemoryManager` when backed by `kaze_edge_mem::MemoryManager`
    /// (used internally by two-phase staged derive weight loading).
    fn as_memory_manager_mut(&mut self) -> Option<&mut MemoryManager> {
        None
    }

    /// Clones a lightweight lock-free NVMe gather handle when backed by `MemoryManager`, allowing
    /// concurrent readers (`SharedExec::nvme_gather_fixed`) to drop their `RwLock` before blocking
    /// `O_DIRECT` disk I/O.
    fn nvme_gather_handle(&self, _buf_name: &str) -> Option<NvmeGatherHandle> {
        None
    }

    /// Executes `extern:nvme_gather_fixed` (`O_DIRECT` + `io_uring`/AIO when backed on NVMe,
    /// or transparent host `memcpy` fast-path when resident in `host_pinned` RAM).
    ///
    /// # Safety
    /// `[dst_host_ptr, dst_host_ptr + byte_offsets.len() * row_bytes)` must be valid writable memory.
    unsafe fn nvme_gather_fixed(
        &self,
        buf_name: &str,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, ExecError>;

    /// Zero-double-buffer `O_DIRECT` spill of a state's `host_pinned` backing pool to `path`.
    fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        let _ = (state_name, path);
        Err(ExecError::Unsupported("spill_state_backing_odirect requires kaze-edge-mem::MemoryManager".into()))
    }

    /// Zero-double-buffer `O_DIRECT` restore of a state's `host_pinned` backing pool from `path`.
    fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        let _ = (state_name, path);
        Err(ExecError::Unsupported("restore_state_backing_odirect requires kaze-edge-mem::MemoryManager".into()))
    }

    /// Zero-double-buffer `O_DIRECT` spill of a byte slice inside a state's `host_pinned` backing pool.
    fn spill_state_backing_slice_odirect(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        let _ = (state_name, byte_offset, logical_bytes, path);
        Err(ExecError::Unsupported("spill_state_backing_slice_odirect requires kaze-edge-mem::MemoryManager".into()))
    }

    /// Zero-double-buffer `O_DIRECT` restore of a byte slice inside a state's `host_pinned` backing pool.
    /// Clones a lock-free [`StateBackingOdirectHandle`] for `state_name`'s `host_pinned` backing
    /// pool so wrappers (e.g. `SharedExec`) can drop global locks before blocking `O_DIRECT` spill.
    fn state_backing_odirect_handle(&self, state_name: &str) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        let _ = state_name;
        None
    }

    /// Prepares a lock-free [`StateBackingOdirectHandle`] for `O_DIRECT` restore (pinning lazy
    /// backing upfront when `logical_bytes > 0`) so wrappers can drop global locks before disk I/O.
    fn prepare_state_backing_restore_handle(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
    ) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        let _ = (state_name, byte_offset, logical_bytes);
        None
    }

    fn restore_state_backing_slice_odirect(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        let _ = (state_name, byte_offset, logical_bytes, path);
        Err(ExecError::Unsupported("restore_state_backing_slice_odirect requires kaze-edge-mem::MemoryManager".into()))
    }
}

impl<T: ExecMemory + ?Sized> ExecMemory for Box<T> {
    fn buffer(&self, name: &str) -> Option<BufferAddr> {
        (**self).buffer(name)
    }

    fn state(&self, name: &str) -> Option<StateRegion> {
        (**self).state(name)
    }

    fn set_state_active_bytes(&mut self, name: &str, active_bytes: u64) -> Result<u64, ExecError> {
        (**self).set_state_active_bytes(name, active_bytes)
    }

    fn reset_mailboxes(&self) {
        (**self).reset_mailboxes()
    }

    fn copy_h2d(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError> {
        (**self).copy_h2d(buf_name, data)
    }

    unsafe fn copy_h2d_async(&mut self, buf_name: &str, data: &[u8], stream: CUstream) -> Result<(), ExecError> {
        // SAFETY: Caller upholds `ExecMemory::copy_h2d_async` safety invariants.
        unsafe { (**self).copy_h2d_async(buf_name, data, stream) }
    }

    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_d2h(buf_name, out)
    }

    fn copy_d2h_offset(&self, buf_name: &str, byte_offset: usize, out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_d2h_offset(buf_name, byte_offset, out)
    }

    fn zero_buffer(&mut self, buf_name: &str) -> Result<(), ExecError> {
        (**self).zero_buffer(buf_name)
    }

    fn copy_state_d2h(&self, state_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_state_d2h(state_name, out)
    }

    fn copy_state_h2d(&mut self, state_name: &str, data: &[u8]) -> Result<(), ExecError> {
        (**self).copy_state_h2d(state_name, data)
    }

    fn copy_state_slice_d2h(&self, state_name: &str, byte_offset: u64, out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_state_slice_d2h(state_name, byte_offset, out)
    }

    fn copy_state_slice_h2d(&mut self, state_name: &str, byte_offset: u64, data: &[u8]) -> Result<(), ExecError> {
        (**self).copy_state_slice_h2d(state_name, byte_offset, data)
    }

    fn reset_state_slot(&mut self, state_name: &str, slot: usize) -> Result<(), ExecError> {
        (**self).reset_state_slot(state_name, slot)
    }

    fn copy_state_pages_d2h(&self, state_name: &str, page_ids: &[u32], out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_state_pages_d2h(state_name, page_ids, out)
    }

    fn copy_state_pages_h2d(&mut self, state_name: &str, page_ids: &[u32], data: &[u8]) -> Result<(), ExecError> {
        (**self).copy_state_pages_h2d(state_name, page_ids, data)
    }

    fn copy_state_slices_d2d(&mut self, state_name: &str, copies: &[(u64, u64, u64)]) -> Result<(), ExecError> {
        (**self).copy_state_slices_d2d(state_name, copies)
    }

    fn copy_state_pages_d2d(&mut self, state_name: &str, page_moves: &[(u32, u32)]) -> Result<(), ExecError> {
        (**self).copy_state_pages_d2d(state_name, page_moves)
    }

    fn state_min_bytes(&self, state_name: &str) -> Option<u64> {
        (**self).state_min_bytes(state_name)
    }

    fn buffer_device(&self, name: &str) -> Option<u32> {
        (**self).buffer_device(name)
    }

    fn state_device(&self, name: &str) -> Option<u32> {
        (**self).state_device(name)
    }

    fn device_context(&self, device: u32) -> Option<Arc<CudaContext>> {
        (**self).device_context(device)
    }

    fn device_contexts(&self) -> BTreeMap<u32, Arc<CudaContext>> {
        (**self).device_contexts()
    }

    unsafe fn peer_copy_async(
        &self,
        dst_dev: u32,
        dst_ptr: CUdeviceptr,
        src_dev: u32,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), ExecError> {
        // SAFETY: Caller upholds `ExecMemory::peer_copy_async` safety invariants.
        unsafe { (**self).peer_copy_async(dst_dev, dst_ptr, src_dev, src_ptr, bytes, stream) }
    }

    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        (**self).zero_state_backing(state_name)
    }

    fn ensure_state_backing_pinned(&mut self, state_name: &str) -> Result<bool, ExecError> {
        (**self).ensure_state_backing_pinned(state_name)
    }

    fn buffer_names(&self) -> Vec<String> {
        (**self).buffer_names()
    }

    fn layout_epoch(&self) -> u64 {
        (**self).layout_epoch()
    }

    fn is_uma_active(&self) -> bool {
        (**self).is_uma_active()
    }

    fn vram_vmm_active_bytes(&self) -> u64 {
        (**self).vram_vmm_active_bytes()
    }

    fn vmm_granularity_bytes(&self) -> u64 {
        (**self).vmm_granularity_bytes()
    }

    fn state_vmm_chunk_bytes(&self, state_name: &str) -> Option<u64> {
        (**self).state_vmm_chunk_bytes(state_name)
    }

    fn is_state_vmm(&self, state_name: &str) -> bool {
        (**self).is_state_vmm(state_name)
    }

    fn query_vmm_active_bytes(&self) -> BTreeMap<String, u64> {
        (**self).query_vmm_active_bytes()
    }

    fn tier_bytes_breakdown(&self) -> TierBytesBreakdown {
        (**self).tier_bytes_breakdown()
    }

    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        (**self).release_source_buffers()
    }

    fn reclaim_free_vram_for_byte_pools(&mut self) -> Result<u64, MemError> {
        (**self).reclaim_free_vram_for_byte_pools()
    }

    fn as_memory_manager_mut(&mut self) -> Option<&mut MemoryManager> {
        (**self).as_memory_manager_mut()
    }

    fn nvme_gather_handle(&self, buf_name: &str) -> Option<NvmeGatherHandle> {
        (**self).nvme_gather_handle(buf_name)
    }

    unsafe fn nvme_gather_fixed(
        &self,
        buf_name: &str,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, ExecError> {
        // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` writable bytes.
        unsafe { (**self).nvme_gather_fixed(buf_name, byte_offsets, row_bytes, dst_host_ptr, cancel) }
    }

    fn state_backing_odirect_handle(&self, state_name: &str) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        (**self).state_backing_odirect_handle(state_name)
    }

    fn prepare_state_backing_restore_handle(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
    ) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        (**self).prepare_state_backing_restore_handle(state_name, byte_offset, logical_bytes)
    }

    fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        (**self).spill_state_backing_odirect(state_name, path)
    }

    fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        (**self).restore_state_backing_odirect(state_name, path)
    }

    fn spill_state_backing_slice_odirect(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        (**self).spill_state_backing_slice_odirect(state_name, byte_offset, logical_bytes, path)
    }

    fn restore_state_backing_slice_odirect(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        (**self).restore_state_backing_slice_odirect(state_name, byte_offset, logical_bytes, path)
    }
}

/// Thread-safe shared wrapper around any [`ExecMemory`] backend (`MemoryManager` or
/// `Box<dyn ExecMemory>`), enabling concurrent read access from resident DMA/NVMe workers
/// and post-`derive` inspection without `unsafe` in downstream crates.
pub struct SharedExec<T: ExecMemory + ?Sized>(pub Arc<RwLock<T>>);

impl<T: ExecMemory> SharedExec<T> {
    pub fn new(inner: T) -> Self {
        Self(Arc::new(RwLock::new(inner)))
    }
}

impl<T: ExecMemory + ?Sized> Clone for SharedExec<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

/// Shared wrapper around [`MemoryManager`] (used by `kaze-edge pack --run-derive`).
pub type SharedMemoryManager = SharedExec<MemoryManager>;

/// Shared wrapper around `Box<dyn ExecMemory>` (used internally by `Engine` and DMA/NVMe workers).
pub type SharedExecMemory = SharedExec<Box<dyn ExecMemory>>;

impl SharedExecMemory {
    /// Runs `f` with exclusive access to the underlying [`MemoryManager`] (used during
    /// two-phase staged derive loading before resident workers are spawned).
    pub(crate) fn with_memory_manager_mut<R, F>(&self, f: F) -> Result<R, ExecError>
    where
        F: FnOnce(&mut MemoryManager) -> Result<R, ExecError>,
    {
        let mut guard = self.0.write().expect("SharedExec lock poisoned");
        let mgr = guard.as_memory_manager_mut().ok_or_else(|| {
            ExecError::Unsupported("staged post-derive loader requires kaze-edge-mem::MemoryManager".into())
        })?;
        f(mgr)
    }
}

impl<T: ExecMemory + ?Sized> ExecMemory for SharedExec<T> {
    fn buffer(&self, name: &str) -> Option<BufferAddr> {
        self.0.read().expect("SharedExec lock poisoned").buffer(name)
    }

    fn state(&self, name: &str) -> Option<StateRegion> {
        self.0.read().expect("SharedExec lock poisoned").state(name)
    }

    fn set_state_active_bytes(&mut self, name: &str, active_bytes: u64) -> Result<u64, ExecError> {
        self.0.write().expect("SharedExec lock poisoned").set_state_active_bytes(name, active_bytes)
    }

    fn reset_mailboxes(&self) {
        self.0.read().expect("SharedExec lock poisoned").reset_mailboxes();
    }

    fn copy_h2d(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_h2d(buf_name, data)
    }

    unsafe fn copy_h2d_async(&mut self, buf_name: &str, data: &[u8], stream: CUstream) -> Result<(), ExecError> {
        // SAFETY: Caller upholds `ExecMemory::copy_h2d_async` safety invariants.
        unsafe { self.0.write().expect("SharedExec lock poisoned").copy_h2d_async(buf_name, data, stream) }
    }

    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_d2h(buf_name, out)
    }

    fn copy_d2h_offset(&self, buf_name: &str, byte_offset: usize, out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_d2h_offset(buf_name, byte_offset, out)
    }

    fn zero_buffer(&mut self, buf_name: &str) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").zero_buffer(buf_name)
    }

    fn copy_state_d2h(&self, state_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_state_d2h(state_name, out)
    }

    fn copy_state_h2d(&mut self, state_name: &str, data: &[u8]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_state_h2d(state_name, data)
    }

    fn copy_state_slice_d2h(&self, state_name: &str, byte_offset: u64, out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_state_slice_d2h(state_name, byte_offset, out)
    }

    fn copy_state_slice_h2d(&mut self, state_name: &str, byte_offset: u64, data: &[u8]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_state_slice_h2d(state_name, byte_offset, data)
    }

    fn reset_state_slot(&mut self, state_name: &str, slot: usize) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").reset_state_slot(state_name, slot)
    }

    fn copy_state_pages_d2h(&self, state_name: &str, page_ids: &[u32], out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_state_pages_d2h(state_name, page_ids, out)
    }

    fn copy_state_pages_h2d(&mut self, state_name: &str, page_ids: &[u32], data: &[u8]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_state_pages_h2d(state_name, page_ids, data)
    }

    fn copy_state_slices_d2d(&mut self, state_name: &str, copies: &[(u64, u64, u64)]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_state_slices_d2d(state_name, copies)
    }

    fn copy_state_pages_d2d(&mut self, state_name: &str, page_moves: &[(u32, u32)]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_state_pages_d2d(state_name, page_moves)
    }

    fn state_min_bytes(&self, state_name: &str) -> Option<u64> {
        self.0.read().expect("SharedExec lock poisoned").state_min_bytes(state_name)
    }

    fn buffer_device(&self, name: &str) -> Option<u32> {
        self.0.read().expect("SharedExec lock poisoned").buffer_device(name)
    }

    fn state_device(&self, name: &str) -> Option<u32> {
        self.0.read().expect("SharedExec lock poisoned").state_device(name)
    }

    fn device_context(&self, device: u32) -> Option<Arc<CudaContext>> {
        self.0.read().expect("SharedExec lock poisoned").device_context(device)
    }

    fn device_contexts(&self) -> BTreeMap<u32, Arc<CudaContext>> {
        self.0.read().expect("SharedExec lock poisoned").device_contexts()
    }

    unsafe fn peer_copy_async(
        &self,
        dst_dev: u32,
        dst_ptr: CUdeviceptr,
        src_dev: u32,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), ExecError> {
        let guard = self.0.read().expect("SharedExec lock poisoned");
        // SAFETY: Caller upholds `ExecMemory::peer_copy_async` safety invariants.
        unsafe { guard.peer_copy_async(dst_dev, dst_ptr, src_dev, src_ptr, bytes, stream) }
    }

    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").zero_state_backing(state_name)
    }

    fn ensure_state_backing_pinned(&mut self, state_name: &str) -> Result<bool, ExecError> {
        self.0.write().expect("SharedExec lock poisoned").ensure_state_backing_pinned(state_name)
    }

    fn buffer_names(&self) -> Vec<String> {
        self.0.read().expect("SharedExec lock poisoned").buffer_names()
    }

    fn layout_epoch(&self) -> u64 {
        self.0.read().expect("SharedExec lock poisoned").layout_epoch()
    }

    fn is_uma_active(&self) -> bool {
        self.0.read().expect("SharedExec lock poisoned").is_uma_active()
    }

    fn vram_vmm_active_bytes(&self) -> u64 {
        self.0.read().expect("SharedExec lock poisoned").vram_vmm_active_bytes()
    }

    fn vmm_granularity_bytes(&self) -> u64 {
        self.0.read().expect("SharedExec lock poisoned").vmm_granularity_bytes()
    }

    fn state_vmm_chunk_bytes(&self, state_name: &str) -> Option<u64> {
        self.0.read().expect("SharedExec lock poisoned").state_vmm_chunk_bytes(state_name)
    }

    fn is_state_vmm(&self, state_name: &str) -> bool {
        self.0.read().expect("SharedExec lock poisoned").is_state_vmm(state_name)
    }

    fn query_vmm_active_bytes(&self) -> BTreeMap<String, u64> {
        self.0.read().expect("SharedExec lock poisoned").query_vmm_active_bytes()
    }

    fn tier_bytes_breakdown(&self) -> TierBytesBreakdown {
        self.0.read().expect("SharedExec lock poisoned").tier_bytes_breakdown()
    }

    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        self.0.write().expect("SharedExec lock poisoned").release_source_buffers()
    }

    fn reclaim_free_vram_for_byte_pools(&mut self) -> Result<u64, MemError> {
        self.0.write().expect("SharedExec lock poisoned").reclaim_free_vram_for_byte_pools()
    }

    fn nvme_gather_handle(&self, buf_name: &str) -> Option<NvmeGatherHandle> {
        self.0.read().expect("SharedExec lock poisoned").nvme_gather_handle(buf_name)
    }

    unsafe fn nvme_gather_fixed(
        &self,
        buf_name: &str,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, ExecError> {
        // Clone the lock-free NVMe/file gather handle under a brief read lock and drop the
        // `RwLockReadGuard` BEFORE executing blocking `O_DIRECT` I/O so concurrent VMM/state
        // mutations on `SharedExec` are never stalled behind disk latency.
        let handle = {
            let guard = self.0.read().expect("SharedExec lock poisoned");
            guard.nvme_gather_handle(buf_name)
        };
        if let Some(h) = handle {
            // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` writable bytes.
            return Ok(unsafe { h.gather_fixed(byte_offsets, row_bytes, dst_host_ptr, cancel)? });
        }
        let guard = self.0.read().expect("SharedExec lock poisoned");
        // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` writable bytes.
        unsafe { guard.nvme_gather_fixed(buf_name, byte_offsets, row_bytes, dst_host_ptr, cancel) }
    }

    fn state_backing_odirect_handle(&self, state_name: &str) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        self.0.read().expect("SharedExec lock poisoned").state_backing_odirect_handle(state_name)
    }

    fn prepare_state_backing_restore_handle(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
    ) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        self.0.write().expect("SharedExec lock poisoned").prepare_state_backing_restore_handle(
            state_name,
            byte_offset,
            logical_bytes,
        )
    }

    fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        // Clone the lock-free backing handle under a brief read lock and drop `SharedExec`'s
        // `RwLock` BEFORE blocking `O_DIRECT` disk I/O so concurrent VMM/state ops never stall.
        let handle = {
            let guard = self.0.read().expect("SharedExec lock poisoned");
            guard.state_backing_odirect_handle(state_name)
        };
        if let Some(res) = handle {
            let h = res?;
            return Ok(h.spill_slice(state_name, 0, h.cap_bytes(), path)?);
        }
        self.0.read().expect("SharedExec lock poisoned").spill_state_backing_odirect(state_name, path)
    }

    fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        // Prepare + pin under a brief write lock, then drop `SharedExec`'s `RwLock` BEFORE
        // blocking `O_DIRECT` disk I/O so concurrent readers/workers are never stalled.
        let handle = {
            let mut guard = self.0.write().expect("SharedExec lock poisoned");
            let cap = guard.state(state_name).map_or(0, |s| s.backing_bytes);
            guard.prepare_state_backing_restore_handle(state_name, 0, cap)
        };
        if let Some(res) = handle {
            let h = res?;
            return Ok(h.restore_slice(state_name, 0, h.cap_bytes(), path)?);
        }
        self.0.write().expect("SharedExec lock poisoned").restore_state_backing_odirect(state_name, path)
    }

    fn spill_state_backing_slice_odirect(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        let handle = {
            let guard = self.0.read().expect("SharedExec lock poisoned");
            guard.state_backing_odirect_handle(state_name)
        };
        if let Some(res) = handle {
            let h = res?;
            return Ok(h.spill_slice(state_name, byte_offset, logical_bytes, path)?);
        }
        self.0.read().expect("SharedExec lock poisoned").spill_state_backing_slice_odirect(
            state_name,
            byte_offset,
            logical_bytes,
            path,
        )
    }

    fn restore_state_backing_slice_odirect(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        let handle = {
            let mut guard = self.0.write().expect("SharedExec lock poisoned");
            guard.prepare_state_backing_restore_handle(state_name, byte_offset, logical_bytes)
        };
        if let Some(res) = handle {
            let h = res?;
            return Ok(h.restore_slice(state_name, byte_offset, logical_bytes, path)?);
        }
        self.0.write().expect("SharedExec lock poisoned").restore_state_backing_slice_odirect(
            state_name,
            byte_offset,
            logical_bytes,
            path,
        )
    }
}

impl ExecMemory for MemoryManager {
    fn buffer(&self, name: &str) -> Option<BufferAddr> {
        MemoryManager::buffer(self, name).copied()
    }

    fn state(&self, name: &str) -> Option<StateRegion> {
        MemoryManager::state(self, name).copied()
    }

    fn set_state_active_bytes(&mut self, name: &str, active_bytes: u64) -> Result<u64, ExecError> {
        Ok(MemoryManager::set_state_active_bytes(self, name, active_bytes)?)
    }

    fn reset_mailboxes(&self) {
        MemoryManager::reset_mailboxes(self);
    }

    fn copy_h2d(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_to_buffer(self, buf_name, data)?)
    }

    unsafe fn copy_h2d_async(&mut self, buf_name: &str, data: &[u8], stream: CUstream) -> Result<(), ExecError> {
        let addr = *MemoryManager::buffer(self, buf_name)
            .ok_or_else(|| ExecError::InvalidArg(format!("unknown buffer `{buf_name}`")))?;
        if (data.len() as u64) > addr.bytes {
            return Err(ExecError::InvalidArg(format!(
                "async write of {} B exceeds buffer `{buf_name}` size {} B",
                data.len(),
                addr.bytes
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        if (addr.host_ptr.is_some() && addr.tier != ArenaTier::VramStatic) || stream.is_null() {
            return Ok(MemoryManager::copy_to_buffer(self, buf_name, data)?);
        }
        if addr.dev_ptr == 0 {
            return Err(ExecError::InvalidArg(format!(
                "buffer `{buf_name}` on `{}` has no device pointer for async H2D copy",
                addr.tier
            )));
        }
        let dev = MemoryManager::buffer_device(self, buf_name).unwrap_or(0);
        let _ctx_guard = match MemoryManager::device_context(self, dev) {
            Some(ctx) => Some(ctx.make_current_guard()?),
            None => None,
        };
        let drv = CudaDriver::global()?;
        // SAFETY: Bounds check above verifies `data.len() <= addr.bytes` for live VRAM allocation
        // `addr.dev_ptr`, the buffer's owning CUDA context is bound via `_ctx_guard`, and caller
        // provides a valid CUDA `stream` on that context.
        let rc =
            unsafe { (drv.cuMemcpyHtoDAsync_v2)(addr.dev_ptr, data.as_ptr() as *const c_void, data.len(), stream) };
        drv.check(rc, "cuMemcpyHtoDAsync_v2(ExecMemory::copy_h2d_async)")?;
        Ok(())
    }

    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_from_buffer(self, buf_name, out)?)
    }

    fn copy_d2h_offset(&self, buf_name: &str, byte_offset: usize, out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_d2h_offset(self, buf_name, byte_offset, out)?)
    }

    fn zero_buffer(&mut self, buf_name: &str) -> Result<(), ExecError> {
        Ok(MemoryManager::zero_buffer(self, buf_name)?)
    }

    fn copy_state_d2h(&self, state_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_from_state(self, state_name, out)?)
    }

    fn copy_state_h2d(&mut self, state_name: &str, data: &[u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_to_state(self, state_name, data)?)
    }

    fn copy_state_slice_d2h(&self, state_name: &str, byte_offset: u64, out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_state_slice_d2h(self, state_name, byte_offset, out)?)
    }

    fn copy_state_slice_h2d(&mut self, state_name: &str, byte_offset: u64, data: &[u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_state_slice_h2d(self, state_name, byte_offset, data)?)
    }

    fn reset_state_slot(&mut self, state_name: &str, slot: usize) -> Result<(), ExecError> {
        Ok(MemoryManager::reset_state_slot(self, state_name, slot)?)
    }

    fn copy_state_pages_d2h(&self, state_name: &str, page_ids: &[u32], out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_state_pages_d2h(self, state_name, page_ids, out)?)
    }

    fn copy_state_pages_h2d(&mut self, state_name: &str, page_ids: &[u32], data: &[u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_state_pages_h2d(self, state_name, page_ids, data)?)
    }

    fn copy_state_slices_d2d(&mut self, state_name: &str, copies: &[(u64, u64, u64)]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_state_slices_d2d(self, state_name, copies)?)
    }

    fn copy_state_pages_d2d(&mut self, state_name: &str, page_moves: &[(u32, u32)]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_state_pages_d2d(self, state_name, page_moves)?)
    }

    fn state_min_bytes(&self, state_name: &str) -> Option<u64> {
        MemoryManager::state_min_bytes(self, state_name)
    }

    fn buffer_device(&self, name: &str) -> Option<u32> {
        MemoryManager::buffer_device(self, name)
    }

    fn state_device(&self, name: &str) -> Option<u32> {
        MemoryManager::state_device(self, name)
    }

    fn device_context(&self, device: u32) -> Option<Arc<CudaContext>> {
        MemoryManager::device_context(self, device).cloned()
    }

    fn device_contexts(&self) -> BTreeMap<u32, Arc<CudaContext>> {
        MemoryManager::device_contexts(self).clone()
    }

    unsafe fn peer_copy_async(
        &self,
        dst_dev: u32,
        dst_ptr: CUdeviceptr,
        src_dev: u32,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), ExecError> {
        // SAFETY: Caller upholds `MemoryManager::peer_copy_async` safety invariants.
        unsafe {
            MemoryManager::peer_copy_async(self, dst_dev, dst_ptr, src_dev, src_ptr, bytes, stream)?;
        }
        Ok(())
    }

    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        Ok(MemoryManager::zero_state_backing(self, state_name)?)
    }

    fn ensure_state_backing_pinned(&mut self, state_name: &str) -> Result<bool, ExecError> {
        Ok(MemoryManager::ensure_state_backing_pinned(self, state_name)?)
    }

    fn buffer_names(&self) -> Vec<String> {
        MemoryManager::buffers(self).keys().cloned().collect()
    }

    fn layout_epoch(&self) -> u64 {
        MemoryManager::layout_epoch(self)
    }

    fn is_uma_active(&self) -> bool {
        MemoryManager::is_uma_active(self)
    }

    fn vram_vmm_active_bytes(&self) -> u64 {
        MemoryManager::tier_bytes(self).1
    }

    fn vmm_granularity_bytes(&self) -> u64 {
        MemoryManager::vmm_granularity_bytes(self)
    }

    fn state_vmm_chunk_bytes(&self, state_name: &str) -> Option<u64> {
        MemoryManager::state_vmm_chunk_bytes(self, state_name)
    }

    fn is_state_vmm(&self, state_name: &str) -> bool {
        MemoryManager::is_state_vmm(self, state_name)
    }

    fn query_vmm_active_bytes(&self) -> BTreeMap<String, u64> {
        MemoryManager::query_vmm_active_bytes(self)
    }

    fn tier_bytes_breakdown(&self) -> TierBytesBreakdown {
        MemoryManager::tier_bytes_breakdown(self)
    }

    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        MemoryManager::release_source_buffers(self)
    }

    fn reclaim_free_vram_for_byte_pools(&mut self) -> Result<u64, MemError> {
        MemoryManager::reclaim_free_vram_for_byte_pools(self)
    }

    fn as_memory_manager_mut(&mut self) -> Option<&mut MemoryManager> {
        Some(self)
    }

    fn nvme_gather_handle(&self, buf_name: &str) -> Option<NvmeGatherHandle> {
        MemoryManager::nvme_gather_handle(self, buf_name)
    }

    unsafe fn nvme_gather_fixed(
        &self,
        buf_name: &str,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, ExecError> {
        // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` writable bytes.
        Ok(unsafe { MemoryManager::nvme_gather_fixed(self, buf_name, byte_offsets, row_bytes, dst_host_ptr, cancel)? })
    }

    fn state_backing_odirect_handle(&self, state_name: &str) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        Some(MemoryManager::state_backing_odirect_handle(self, state_name).map_err(Into::into))
    }

    fn prepare_state_backing_restore_handle(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
    ) -> Option<Result<StateBackingOdirectHandle, ExecError>> {
        Some(
            MemoryManager::prepare_state_backing_restore_handle(self, state_name, byte_offset, logical_bytes)
                .map_err(Into::into),
        )
    }

    fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        Ok(MemoryManager::spill_state_backing_odirect(self, state_name, path)?)
    }

    fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        Ok(MemoryManager::restore_state_backing_odirect(self, state_name, path)?)
    }

    fn spill_state_backing_slice_odirect(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        Ok(MemoryManager::spill_state_backing_slice_odirect(self, state_name, byte_offset, logical_bytes, path)?)
    }

    fn restore_state_backing_slice_odirect(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        Ok(MemoryManager::restore_state_backing_slice_odirect(self, state_name, byte_offset, logical_bytes, path)?)
    }
}

/// Allocates anonymous OS-page-aligned pages optionally `mbind`-ed to `numa_node` WITHOUT
/// touching pages on the calling thread, so multi-NUMA worker threads can perform
/// true parallel first-touch placement onto their local NUMA nodes.
pub fn alloc_numa_anon_pages_untouched(bytes: usize, numa_node: Option<u32>) -> Result<*mut u8, ExecError> {
    let (ptr, mapped_len) = os::mmap_anonymous(bytes)?;
    if let Some(node) = numa_node {
        if node < 64 {
            // SAFETY: `[ptr, +mapped_len)` is a fresh OS-page-aligned anonymous mapping.
            let _ = unsafe { os::mbind_pages(ptr, mapped_len, os::NumaBindTarget::SingleNode(node)) };
        }
    }
    Ok(ptr)
}

/// Allocates anonymous OS-page-aligned pages optionally `mbind`-ed to `numa_node` (never calls `mlock`)
/// and zero-faults them so NUMA placement is materialized before `cuMemHostRegister_v2`.
/// Delegates all OS syscalls to `kaze_edge_mem::os`.
pub fn alloc_numa_anon_pages(bytes: usize, numa_node: Option<u32>) -> Result<*mut u8, ExecError> {
    let ptr = alloc_numa_anon_pages_untouched(bytes, numa_node)?;
    let mapped_len = os::page_align_up(bytes)
        .ok_or_else(|| ExecError::InvalidArg(format!("alloc_numa_anon_pages size {bytes} overflows page alignment")))?;
    // Touch pages so NUMA mbind placement is materialized before cuMemHostRegister_v2.
    // SAFETY: `[ptr, +mapped_len)` is writable memory freshly mapped above.
    unsafe {
        std::ptr::write_bytes(ptr, 0, mapped_len);
    }
    Ok(ptr)
}

/// Releases an anonymous mapping created by [`alloc_numa_anon_pages`].
///
/// # Safety
/// `ptr` and `bytes` must match a prior [`alloc_numa_anon_pages`] call and not be accessed afterward.
pub unsafe fn free_numa_anon_pages(ptr: *mut u8, bytes: usize) {
    if let Some(mapped_len) = os::page_align_up(bytes) {
        // SAFETY: Caller guarantees `(ptr, mapped_len)` is a live mapping from `alloc_numa_anon_pages`.
        unsafe {
            os::munmap_region(ptr, mapped_len);
        }
    }
}

/// Detects the PCIe Root Complex NUMA node of GPU `dev` via `kaze_edge_mem::os`.
pub fn detect_gpu_numa_node(drv: &CudaDriver, dev: CUdevice) -> Option<u32> {
    let bdf = drv.device_pci_bus_id(dev).ok()?;
    if bdf.is_empty() {
        return None;
    }
    let parsed = os::detect_gpu_numa_node(&bdf);
    (parsed >= 0).then_some(parsed as u32)
}
