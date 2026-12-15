//! Memory bridge between `kern-edge-exec` and `kern-edge-mem`.
//!
//! Defines the `ExecMemory` trait and generic `SharedExec<T>` adapter (aliased as
//! `SharedMemoryManager` and `SharedExecMemory`) bridging `kern-edge-mem::MemoryManager`
//! into `Engine` and resident DMA/NVMe workers, plus thin NUMA anonymous-page helpers
//! delegating all OS syscalls to `kern-edge-mem::os`.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

use kern_edge_mem::cuda_driver::{CUdevice, CudaDriver};
use kern_edge_mem::{os, MemError, MemoryManager};
pub use kern_edge_mem::{BufferAddr, NvmeGatherStats, StateRegion};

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

    /// Copies `out.len()` bytes from persistent state `state_name`'s mapped device region into `out`.
    fn copy_state_d2h(&self, state_name: &str, _out: &mut [u8]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_d2h unsupported for `{state_name}`")))
    }

    /// Copies `data` into persistent state `state_name`'s mapped device region.
    fn copy_state_h2d(&mut self, state_name: &str, _data: &[u8]) -> Result<(), ExecError> {
        Err(ExecError::Unsupported(format!("copy_state_h2d unsupported for `{state_name}`")))
    }

    /// Resets persistent state `state_name`'s optional host `backing_arena` to zeros without
    /// faulting unpinned (`pin_strategy: "none"`) pages into physical RSS.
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

    /// Frees all `BufferKind::Source` allocations once `derive` programs complete,
    /// returning the total freed bytes.
    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        Ok(0)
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
        Err(ExecError::Unsupported("spill_state_backing_odirect requires kern-edge-mem::MemoryManager".into()))
    }

    /// Zero-double-buffer `O_DIRECT` restore of a state's `host_pinned` backing pool from `path`.
    fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        let _ = (state_name, path);
        Err(ExecError::Unsupported("restore_state_backing_odirect requires kern-edge-mem::MemoryManager".into()))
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
        Err(ExecError::Unsupported("spill_state_backing_slice_odirect requires kern-edge-mem::MemoryManager".into()))
    }

    /// Zero-double-buffer `O_DIRECT` restore of a byte slice inside a state's `host_pinned` backing pool.
    fn restore_state_backing_slice_odirect(
        &mut self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
        let _ = (state_name, byte_offset, logical_bytes, path);
        Err(ExecError::Unsupported("restore_state_backing_slice_odirect requires kern-edge-mem::MemoryManager".into()))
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

    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_d2h(buf_name, out)
    }

    fn copy_state_d2h(&self, state_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        (**self).copy_state_d2h(state_name, out)
    }

    fn copy_state_h2d(&mut self, state_name: &str, data: &[u8]) -> Result<(), ExecError> {
        (**self).copy_state_h2d(state_name, data)
    }

    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        (**self).zero_state_backing(state_name)
    }

    fn buffer_names(&self) -> Vec<String> {
        (**self).buffer_names()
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

    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        (**self).release_source_buffers()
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

/// Shared wrapper around [`MemoryManager`] (used by `kern-edge pack --run-derive`).
pub type SharedMemoryManager = SharedExec<MemoryManager>;

/// Shared wrapper around `Box<dyn ExecMemory>` (used internally by `Engine` and DMA/NVMe workers).
pub type SharedExecMemory = SharedExec<Box<dyn ExecMemory>>;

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

    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_d2h(buf_name, out)
    }

    fn copy_state_d2h(&self, state_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        self.0.read().expect("SharedExec lock poisoned").copy_state_d2h(state_name, out)
    }

    fn copy_state_h2d(&mut self, state_name: &str, data: &[u8]) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").copy_state_h2d(state_name, data)
    }

    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        self.0.write().expect("SharedExec lock poisoned").zero_state_backing(state_name)
    }

    fn buffer_names(&self) -> Vec<String> {
        self.0.read().expect("SharedExec lock poisoned").buffer_names()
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

    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        self.0.write().expect("SharedExec lock poisoned").release_source_buffers()
    }

    unsafe fn nvme_gather_fixed(
        &self,
        buf_name: &str,
        byte_offsets: &[u64],
        row_bytes: usize,
        dst_host_ptr: *mut u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<NvmeGatherStats, ExecError> {
        let guard = self.0.read().expect("SharedExec lock poisoned");
        // SAFETY: Caller guarantees `dst_host_ptr` has room for `byte_offsets.len() * row_bytes` writable bytes.
        unsafe { guard.nvme_gather_fixed(buf_name, byte_offsets, row_bytes, dst_host_ptr, cancel) }
    }

    fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        self.0.read().expect("SharedExec lock poisoned").spill_state_backing_odirect(state_name, path)
    }

    fn restore_state_backing_odirect(&mut self, state_name: &str, path: &Path) -> Result<u64, ExecError> {
        self.0.write().expect("SharedExec lock poisoned").restore_state_backing_odirect(state_name, path)
    }

    fn spill_state_backing_slice_odirect(
        &self,
        state_name: &str,
        byte_offset: u64,
        logical_bytes: u64,
        path: &Path,
    ) -> Result<u64, ExecError> {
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

    fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_from_buffer(self, buf_name, out)?)
    }

    fn copy_state_d2h(&self, state_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_from_state(self, state_name, out)?)
    }

    fn copy_state_h2d(&mut self, state_name: &str, data: &[u8]) -> Result<(), ExecError> {
        Ok(MemoryManager::copy_to_state(self, state_name, data)?)
    }

    fn zero_state_backing(&mut self, state_name: &str) -> Result<(), ExecError> {
        Ok(MemoryManager::zero_state_backing(self, state_name)?)
    }

    fn buffer_names(&self) -> Vec<String> {
        MemoryManager::buffers(self).keys().cloned().collect()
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

    fn release_source_buffers(&mut self) -> Result<u64, MemError> {
        MemoryManager::release_source_buffers(self)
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

/// Allocates anonymous OS-page-aligned pages optionally `mbind`-ed to `numa_node` (never calls `mlock`).
/// Delegates all OS syscalls to `kern_edge_mem::os`.
pub fn alloc_numa_anon_pages(bytes: usize, numa_node: Option<u32>) -> Result<*mut u8, ExecError> {
    let (ptr, mapped_len) = os::mmap_anonymous(bytes)?;
    if let Some(node) = numa_node {
        if node < 64 {
            // SAFETY: `[ptr, +mapped_len)` is a fresh OS-page-aligned anonymous mapping.
            let _ = unsafe { os::mbind_pages(ptr, mapped_len, os::NumaBindTarget::SingleNode(node)) };
        }
    }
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

/// Detects the PCIe Root Complex NUMA node of GPU `dev` via `kern_edge_mem::os`.
pub fn detect_gpu_numa_node(drv: &CudaDriver, dev: CUdevice) -> Option<u32> {
    let bdf = drv.device_pci_bus_id(dev).ok()?;
    if bdf.is_empty() {
        return None;
    }
    let parsed = os::detect_gpu_numa_node(&bdf);
    (parsed >= 0).then_some(parsed as u32)
}
