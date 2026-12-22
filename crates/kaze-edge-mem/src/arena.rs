//! Five-tier physical memory allocators, `--ram-budget` ledger, CUDA VMM (`vram_vmm`),
//! NUMA-aware `Pin-After-Fill` (`host_pinned`), and 64B cache-line isolated `host_mapped`
//! mailbox arenas.

use crate::cuda_driver::{
    CUdeviceptr, CUmemAccessDesc, CUmemAllocationProp, CUmemGenericAllocationHandle, CUmemLocation, CUstream,
    CudaContext, CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_PORTABLE, CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOCATION_TYPE_PINNED,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM, CU_MEM_HANDLE_TYPE_NONE, CU_MEM_LOCATION_TYPE_DEVICE,
};
use crate::numa::{
    advise_hugepage, advise_random, cached_numa_topology, mbind_pages, mmap_anonymous, mmap_file_readonly,
    munmap_region, page_align_up, page_size, NumaBindTarget,
};
use crate::nvme::NvmeGatherStats;
use crate::safetensors::{coalesce_contiguous_copies, CopyOp, SafetensorsIndex};
use crate::MemError;
use kaze_edge_manifest::{align_up, ArenaTier, NumaPolicy, MAILBOX_CACHE_LINE_BYTES};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Serializes CUDA VMM unmap/release teardown against driver-internal heap races.
static VMM_TEARDOWN_LOCK: Mutex<()> = Mutex::new(());

/// Returns `true` when a `SYS_mbind` failure must be propagated fail-closed (explicit NUMA
/// placement on a multi-node host, covering both `SingleNode` and `InterleaveMask`).
#[inline]
pub(crate) fn should_propagate_mbind_error(num_nodes: u32, target: NumaBindTarget) -> bool {
    num_nodes > 1 && matches!(target, NumaBindTarget::SingleNode(_) | NumaBindTarget::InterleaveMask(_))
}

/// Allocates an anonymous `MAP_PRIVATE | MAP_ANONYMOUS` mapping whose base address is strictly
/// aligned to `align` (supporting `align > page_size()` via over-map + page-aligned head/tail
/// `munmap` trimming so `[ptr, ptr + mapped_len)` is exact).
fn mmap_anonymous_aligned(logical_bytes: usize, align: usize, tier: ArenaTier) -> Result<(*mut u8, usize), MemError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(MemError::InvalidAlignment { tier, align: align as u64 });
    }
    let ps = page_size();
    let aligned_len = page_align_up(logical_bytes)
        .ok_or_else(|| MemError::InvalidArgument(format!("mmap length {logical_bytes} overflows page alignment")))?;
    if align <= ps {
        return mmap_anonymous(aligned_len);
    }
    let extra = align - ps;
    let over_len = aligned_len
        .checked_add(extra)
        .ok_or_else(|| MemError::InvalidArgument(format!("aligned mmap length ({aligned_len} + {extra}) overflow")))?;
    let (raw_base, total_mapped) = mmap_anonymous(over_len)?;
    let raw_addr = raw_base as usize;
    let aligned_addr_u64 = match align_up(raw_addr as u64, align as u64) {
        Some(v) => v,
        None => {
            // SAFETY: Releases the fresh mapping on arithmetic overflow.
            unsafe { munmap_region(raw_base, total_mapped) };
            return Err(MemError::InvalidArgument("aligned mmap base address overflow".into()));
        }
    };
    let aligned_addr = aligned_addr_u64 as usize;
    let lead = aligned_addr - raw_addr;
    let end_used = lead + aligned_len;
    debug_assert!(lead % ps == 0 && end_used <= total_mapped && (total_mapped - end_used) % ps == 0);
    if lead > 0 {
        // SAFETY: `[raw_base, raw_base + lead)` is a page-aligned unused prefix of the fresh mapping.
        unsafe { munmap_region(raw_base, lead) };
    }
    let tail = total_mapped - end_used;
    if tail > 0 {
        // SAFETY: `[raw_base + end_used, raw_base + total_mapped)` is a page-aligned unused suffix.
        unsafe { munmap_region(raw_base.add(end_used), tail) };
    }
    Ok((aligned_addr as *mut u8, aligned_len))
}

/// Shared RAII primitive for an aligned, optionally NUMA-`mbind`ed anonymous mapping that can
/// be lazily or eagerly pinned with CUDA (`cuMemHostRegister_v2(DEVICEMAP | PORTABLE)` +
/// `cuMemHostGetDevicePointer_v2`) and cleanly unregistered before `munmap` on drop.
///
/// Used by both [`VramBacking::UmaFolded`] and [`HostMappedArena`] so NUMA placement,
/// `mbind_pages` error propagation, CUDA host registration, and teardown share one single path.
struct PinnedHostMapping {
    ctx: Arc<CudaContext>,
    host_ptr: *mut u8,
    mapped_len: usize,
    dev_ptr: u64,
    pinned: bool,
}

impl PinnedHostMapping {
    fn alloc_unpinned(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        req_align: usize,
        tier: ArenaTier,
        numa_policy: NumaPolicy,
        numa_node: i32,
        hugepage: bool,
    ) -> Result<Self, MemError> {
        let (host_ptr, mapped_len) = mmap_anonymous_aligned(logical_bytes, req_align, tier)?;
        if hugepage {
            // SAFETY: `(host_ptr, mapped_len)` is a fresh page-aligned anonymous mapping.
            unsafe { advise_hugepage(host_ptr, mapped_len) };
        }
        let topo = cached_numa_topology();
        let eff_node = if numa_node >= 0 { numa_node } else { ctx.numa_node() };
        let target = NumaBindTarget::from_policy_and_topology(numa_policy, eff_node, topo);
        // SAFETY: `(host_ptr, mapped_len)` is a fresh page-aligned anonymous mapping prior to first touch.
        if let Err(e) = unsafe { mbind_pages(host_ptr, mapped_len, target) } {
            if should_propagate_mbind_error(topo.num_nodes, target) {
                // SAFETY: Unmaps the fresh unregistered mapping on fatal NUMA bind failure.
                unsafe { munmap_region(host_ptr, mapped_len) };
                return Err(e);
            }
        }
        Ok(Self { ctx, host_ptr, mapped_len, dev_ptr: 0, pinned: false })
    }

    fn touch_pages(&mut self, fresh_zero: bool) {
        if self.mapped_len > 0 {
            // SAFETY: `&mut self` grants exclusive writable access to `[self.host_ptr, +self.mapped_len)`.
            unsafe { touch_pages_range(self.host_ptr, self.mapped_len, fresh_zero) };
        }
    }

    fn pin_aligned(&mut self, req_align: u64, tier: ArenaTier) -> Result<(u64, u64), MemError> {
        if self.pinned {
            return Ok((self.dev_ptr, 0));
        }
        let t0 = Instant::now();
        let dev_ptr = HostPinnedRegion::register_raw_range(&self.ctx, self.host_ptr, self.mapped_len)?;
        let req = req_align.max(1);
        if dev_ptr % req != 0 {
            let _guard = self.ctx.make_current_guard().ok();
            // SAFETY: Rolls back the host registration when device pointer fails requested alignment.
            unsafe {
                let _ = (self.ctx.driver().cuMemHostUnregister)(self.host_ptr.cast::<c_void>());
            }
            return Err(MemError::InvalidAlignment { tier, align: req });
        }
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        self.dev_ptr = dev_ptr;
        self.pinned = true;
        Ok((dev_ptr, elapsed_ms))
    }

    #[inline]
    fn host_ptr(&self) -> *const u8 {
        self.host_ptr
    }

    #[inline]
    fn host_ptr_mut(&mut self) -> *mut u8 {
        self.host_ptr
    }

    #[inline]
    fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    #[inline]
    fn is_pinned(&self) -> bool {
        self.pinned
    }
}

impl Drop for PinnedHostMapping {
    fn drop(&mut self) {
        if self.host_ptr.is_null() || self.mapped_len == 0 {
            return;
        }
        if self.pinned {
            let _guard = self.ctx.make_current_guard().ok();
            // SAFETY: `self.host_ptr` was registered via `cuMemHostRegister_v2`; unregister strictly before `munmap`.
            unsafe {
                let _ = (self.ctx.driver().cuMemHostUnregister)(self.host_ptr.cast::<c_void>());
            }
        }
        // SAFETY: `self.host_ptr..+self.mapped_len` was allocated by `mmap_anonymous_aligned`.
        unsafe {
            munmap_region(self.host_ptr, self.mapped_len);
        }
    }
}

// ---------------------------------------------------------------------------
// `--ram-budget` Accounting Ledger
// ---------------------------------------------------------------------------

/// Hard-cap accounting ledger for `host_pinned` (`respect_ram_budget: true`) allocations.
///
/// `limit_bytes == 0` means unrestricted.
#[derive(Debug)]
pub struct RamBudgetLedger {
    limit_bytes: u64,
    used_bytes: AtomicU64,
}

/// RAII reservation guard automatically refunding bytes to [`RamBudgetLedger`] on drop.
#[derive(Debug)]
pub struct RamBudgetGuard {
    ledger: Arc<RamBudgetLedger>,
    bytes: u64,
}

impl Drop for RamBudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.ledger.release(self.bytes);
        }
    }
}

impl RamBudgetLedger {
    pub fn new(limit_bytes: u64) -> Arc<Self> {
        Arc::new(Self { limit_bytes, used_bytes: AtomicU64::new(0) })
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub fn is_unrestricted(&self) -> bool {
        self.limit_bytes == 0
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    pub fn remaining_bytes(&self) -> u64 {
        if self.limit_bytes == 0 {
            u64::MAX
        } else {
            self.limit_bytes.saturating_sub(self.used_bytes())
        }
    }

    pub fn would_fit(&self, bytes: u64) -> bool {
        if self.limit_bytes == 0 {
            return true;
        }
        self.used_bytes().checked_add(bytes).is_some_and(|n| n <= self.limit_bytes)
    }

    /// Atomically reserves `bytes` against the `--ram-budget` cap, or fails closed with
    /// [`MemError::RamBudgetExceeded`].
    pub fn try_reserve(self: &Arc<Self>, bytes: u64) -> Result<RamBudgetGuard, MemError> {
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes).ok_or(MemError::RamBudgetExceeded {
                requested_bytes: bytes,
                remaining_bytes: self.remaining_bytes(),
            })?;
            if self.limit_bytes > 0 && next > self.limit_bytes {
                return Err(MemError::RamBudgetExceeded {
                    requested_bytes: bytes,
                    remaining_bytes: self.limit_bytes.saturating_sub(cur),
                });
            }
            match self.used_bytes.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Ok(RamBudgetGuard { ledger: Arc::clone(self), bytes });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, bytes: u64) {
        self.used_bytes.fetch_sub(bytes, Ordering::AcqRel);
    }
}

// ---------------------------------------------------------------------------
// Tier 1: `vram_static`
// ---------------------------------------------------------------------------

enum VramBacking {
    /// Standard discrete device VRAM allocation (`cuMemAlloc_v2` / `cuMemFree_v2`).
    Device,
    /// Zero-copy UMA-folded unified allocation backed by [`PinnedHostMapping`] (`mmap` +
    /// optional NUMA `mbind` + lazy or eager `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)`),
    /// exposing both `host_ptr` and `dev_ptr` so weight loads write directly into physical
    /// pages with zero H2D bounce copies.
    UmaFolded(PinnedHostMapping),
}

/// Standalone GPU static VRAM allocation (`cuMemAlloc_v2`, or UMA-folded unified
/// [`PinnedHostMapping`]), freed on drop.
pub struct VramBuffer {
    ctx: Arc<CudaContext>,
    backing: VramBacking,
    dev_ptr: CUdeviceptr,
    bytes: u64,
    align: u64,
}

// SAFETY: `VramBuffer` owns a unique GPU device (or UMA-folded mapped) allocation; CUDA Driver API calls are thread-safe.
unsafe impl Send for VramBuffer {}
// SAFETY: Shared references only allow immutable device/host reads (`copy_to_host`, `host_ptr() -> Option<*const u8>`);
// all mutating operations (`copy_from_host`, `copy_from_host_async`, `zero`, `zero_mut`, `host_ptr_mut`, `pin_after_fill`)
// strictly require `&mut self`.
unsafe impl Sync for VramBuffer {}

impl VramBuffer {
    pub fn alloc(ctx: Arc<CudaContext>, bytes: u64) -> Result<Self, MemError> {
        let _guard = ctx.make_current_guard()?;
        let alloc_bytes = bytes.max(1) as usize;
        let mut dev_ptr: CUdeviceptr = 0;
        let drv = ctx.driver();
        drv.check(
            // SAFETY: Context is bound above and `&mut dev_ptr` is valid writable storage.
            unsafe { (drv.cuMemAlloc_v2)(&mut dev_ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(Self { ctx, backing: VramBacking::Device, dev_ptr, bytes, align: 256 })
    }

    pub fn alloc_zeroed(ctx: Arc<CudaContext>, bytes: u64) -> Result<Self, MemError> {
        let mut buf = Self::alloc(ctx, bytes)?;
        buf.zero()?;
        Ok(buf)
    }

    /// Allocates an unpinned, NUMA-bound UMA-folded unified buffer (Step 1 of `Pin-After-Fill`
    /// on UMA hosts). Callers write weights directly into [`Self::host_ptr_mut`] (first-touching
    /// physical pages once on the bound NUMA node) and then call [`Self::pin_after_fill`] to
    /// register with CUDA and obtain a live `dev_ptr`.
    pub fn alloc_uma_folded_unpinned_with_numa(
        ctx: Arc<CudaContext>,
        bytes: u64,
        align: u64,
        numa_node: i32,
    ) -> Result<Self, MemError> {
        let req_align = align.max(1);
        if !req_align.is_power_of_two() {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::VramStatic, align: req_align });
        }
        let base_bytes = usize::try_from(bytes.max(1))
            .map_err(|_| MemError::InvalidArgument(format!("UMA-folded size {bytes} exceeds usize")))?;
        let align_usize = usize::try_from(req_align)
            .map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::VramStatic, align: req_align })?;
        let mapping = PinnedHostMapping::alloc_unpinned(
            Arc::clone(&ctx),
            base_bytes,
            align_usize,
            ArenaTier::VramStatic,
            NumaPolicy::GpuLocal,
            numa_node,
            true,
        )?;
        Ok(Self { ctx, backing: VramBacking::UmaFolded(mapping), dev_ptr: 0, bytes, align: req_align })
    }

    /// Allocates zero-copy UMA-folded device-mapped host memory via Pin-After-Fill (`mmap` +
    /// optional NUMA `mbind` + single-fault parallel first-touch +
    /// `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)` + `cuMemHostGetDevicePointer_v2`), exposing
    /// both `host_ptr` and `dev_ptr` aligned to `align` with a single zeroing pass.
    pub fn alloc_uma_folded(ctx: Arc<CudaContext>, bytes: u64, align: u64) -> Result<Self, MemError> {
        let numa_node = ctx.numa_node();
        Self::alloc_uma_folded_with_numa(ctx, bytes, align, numa_node)
    }

    /// Allocates zero-copy UMA-folded device-mapped host memory with explicit NUMA `mbind`
    /// placement (propagating `mbind` failures consistently on multi-node hosts) before parallel
    /// first-touch and eager CUDA registration.
    pub fn alloc_uma_folded_with_numa(
        ctx: Arc<CudaContext>,
        bytes: u64,
        align: u64,
        numa_node: i32,
    ) -> Result<Self, MemError> {
        let mut buf = Self::alloc_uma_folded_unpinned_with_numa(ctx, bytes, align, numa_node)?;
        if let VramBacking::UmaFolded(ref mut mapping) = buf.backing {
            // Fresh zero anonymous pages: single-fault zero-write without RMW.
            mapping.touch_pages(true);
        }
        let _ = buf.pin_after_fill()?;
        Ok(buf)
    }

    /// Allocates zero-copy UMA-folded memory zeroed in a single parallel first-touch pass (0 H2D traffic).
    pub fn alloc_uma_folded_zeroed(ctx: Arc<CudaContext>, bytes: u64, align: u64) -> Result<Self, MemError> {
        Self::alloc_uma_folded(ctx, bytes, align)
    }

    /// Allocates zero-copy UMA-folded memory zeroed in a single pass with explicit NUMA placement.
    pub fn alloc_uma_folded_zeroed_with_numa(
        ctx: Arc<CudaContext>,
        bytes: u64,
        align: u64,
        numa_node: i32,
    ) -> Result<Self, MemError> {
        Self::alloc_uma_folded_with_numa(ctx, bytes, align, numa_node)
    }

    /// Pins a lazily allocated UMA-folded buffer after its pages have been filled (idempotent on
    /// discrete `Device` or already-pinned `UmaFolded` buffers), returning `(dev_ptr, pin_ms)`.
    pub fn pin_after_fill(&mut self) -> Result<(u64, u64), MemError> {
        match &mut self.backing {
            VramBacking::Device => Ok((self.dev_ptr, 0)),
            VramBacking::UmaFolded(mapping) => {
                let (dp, ms) = mapping.pin_aligned(self.align, ArenaTier::VramStatic)?;
                self.dev_ptr = dp;
                Ok((dp, ms))
            }
        }
    }

    /// Faults any untouched pages (preserving already-written bytes) and pins a lazily allocated
    /// UMA-folded buffer, returning `(dev_ptr, pin_ms)`.
    pub fn pin_zeroed(&mut self) -> Result<(u64, u64), MemError> {
        if let VramBacking::UmaFolded(ref mut mapping) = self.backing {
            if !mapping.is_pinned() {
                mapping.touch_pages(false);
            }
        }
        self.pin_after_fill()
    }

    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    /// Returns a read-only host pointer when this buffer is UMA-folded (`None` for discrete VRAM).
    pub fn host_ptr(&self) -> Option<*const u8> {
        match &self.backing {
            VramBacking::Device => None,
            VramBacking::UmaFolded(mapping) => Some(mapping.host_ptr()),
        }
    }

    /// Returns a writable host pointer when this buffer is UMA-folded (`&mut self` enforces
    /// exclusive access and eliminates interior-mutability races under `Sync`).
    pub fn host_ptr_mut(&mut self) -> Option<*mut u8> {
        match &mut self.backing {
            VramBacking::Device => None,
            VramBacking::UmaFolded(mapping) => Some(mapping.host_ptr_mut()),
        }
    }

    pub fn is_uma_folded(&self) -> bool {
        matches!(self.backing, VramBacking::UmaFolded(_))
    }

    pub fn is_pinned(&self) -> bool {
        match &self.backing {
            VramBacking::Device => true,
            VramBacking::UmaFolded(mapping) => mapping.is_pinned(),
        }
    }

    pub fn mapped_len(&self) -> usize {
        match &self.backing {
            VramBacking::Device => 0,
            VramBacking::UmaFolded(mapping) => mapping.mapped_len(),
        }
    }

    pub fn align(&self) -> u64 {
        self.align
    }

    pub fn device_ordinal(&self) -> u32 {
        self.ctx.device_ordinal()
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Zeroes this buffer exclusively (`&mut self`):
    /// - Discrete VRAM: `cuMemsetD8_v2` + legacy stream-0 sync.
    /// - Pinned UMA-folded: legacy stream-0 sync + direct host `write_bytes`.
    /// - Unpinned UMA-folded: `madvise(MADV_DONTNEED)` (or host `write_bytes` fallback).
    pub fn zero(&mut self) -> Result<(), MemError> {
        match &mut self.backing {
            VramBacking::Device => {
                let _guard = self.ctx.make_current_guard()?;
                let drv = self.ctx.driver();
                drv.check(
                    // SAFETY: `self.dev_ptr` owns `self.bytes.max(1)` bytes of device-accessible memory.
                    unsafe { (drv.cuMemsetD8_v2)(self.dev_ptr, 0, self.bytes.max(1) as usize) },
                    "cuMemsetD8_v2",
                )?;
                // `cuMemsetD8_v2` executes asynchronously on legacy stream 0, which has no implicit
                // ordering with `CU_STREAM_NON_BLOCKING` compute/DMA streams. Synchronize stream 0
                // before returning so subsequent non-blocking launches never race with zero-init.
                drv.check(
                    // SAFETY: Context is bound above and `null_mut()` denotes the legacy default stream.
                    unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                    "cuStreamSynchronize(vram_zero)",
                )
            }
            VramBacking::UmaFolded(mapping) => {
                if !mapping.is_pinned() {
                    // SAFETY: Unpinned anonymous mapping exclusively owned by `self`.
                    if unsafe { crate::numa::advise_dontneed(mapping.host_ptr_mut(), mapping.mapped_len()) }.is_err()
                        && self.bytes > 0
                    {
                        let len = usize::try_from(self.bytes)
                            .map_err(|_| MemError::InvalidArgument("UMA-folded zero len exceeds usize".into()))?;
                        // SAFETY: `&mut self` grants exclusive writable access to `[host_ptr, +len)`.
                        unsafe {
                            std::ptr::write_bytes(mapping.host_ptr_mut(), 0, len);
                        }
                    }
                    return Ok(());
                }
                if self.bytes > 0 {
                    let len = usize::try_from(self.bytes)
                        .map_err(|_| MemError::InvalidArgument("UMA-folded zero len exceeds usize".into()))?;
                    let _guard = self.ctx.make_current_guard()?;
                    let drv = self.ctx.driver();
                    drv.check(
                        // SAFETY: Context is bound above and `null_mut()` denotes legacy stream 0.
                        unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                        "cuStreamSynchronize(uma_zero)",
                    )?;
                    // SAFETY: `&mut self` grants exclusive writable access to `[host_ptr, +len)`
                    // and legacy stream 0 has been drained above.
                    unsafe {
                        std::ptr::write_bytes(mapping.host_ptr_mut(), 0, len);
                    }
                }
                Ok(())
            }
        }
    }

    /// Alias of [`Self::zero`] for explicit exclusive zeroing across discrete and UMA-folded buffers.
    pub fn zero_mut(&mut self) -> Result<(), MemError> {
        self.zero()
    }

    pub fn copy_from_host(&mut self, offset: u64, src: &[u8]) -> Result<(), MemError> {
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or_else(|| MemError::InvalidArgument("H2D offset overflow".into()))?;
        if end > self.bytes {
            return Err(MemError::InvalidArgument(format!(
                "H2D copy [{offset}, {end}) exceeds buffer size {}",
                self.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        if let VramBacking::UmaFolded(ref mut mapping) = self.backing {
            if mapping.is_pinned() {
                let _guard = self.ctx.make_current_guard()?;
                let drv = self.ctx.driver();
                drv.check(
                    // SAFETY: Context is bound above and `null_mut()` denotes legacy stream 0.
                    unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                    "cuStreamSynchronize(uma_h2d)",
                )?;
            }
            // SAFETY: Bounds check above verifies `[offset, end) <= self.bytes`, `&mut self`
            // guarantees exclusive mutable access to `mapping.host_ptr_mut()`, and any pinned GPU
            // stream-0 work was drained above.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), mapping.host_ptr_mut().add(offset as usize), src.len());
            }
            return Ok(());
        }
        let _guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        drv.check(
            // SAFETY: Bounds check above verifies `[offset, end) <= self.bytes`, and `src` is readable.
            unsafe { (drv.cuMemcpyHtoD_v2)(self.dev_ptr + offset, src.as_ptr().cast::<c_void>(), src.len()) },
            "cuMemcpyHtoD_v2",
        )?;
        // `cuMemcpyHtoD_v2` from pageable host memory may return after copying to a staging buffer
        // while DMA on legacy stream 0 is still in flight; synchronize stream 0 so non-blocking
        // compute streams (`CU_STREAM_NON_BLOCKING`) observe completed device writes.
        drv.check(
            // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(h2d)",
        )
    }

    pub fn copy_to_host(&self, offset: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| MemError::InvalidArgument("D2H offset overflow".into()))?;
        if end > self.bytes {
            return Err(MemError::InvalidArgument(format!(
                "D2H copy [{offset}, {end}) exceeds buffer size {}",
                self.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        if let VramBacking::UmaFolded(ref mapping) = self.backing {
            if mapping.is_pinned() {
                let _guard = self.ctx.make_current_guard()?;
                let drv = self.ctx.driver();
                drv.check(
                    // SAFETY: Context is bound above and `null_mut()` denotes legacy stream 0.
                    unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                    "cuStreamSynchronize(uma_d2h)",
                )?;
            }
            // SAFETY: Bounds check above verifies `[offset, end) <= self.bytes`, legacy stream 0 is
            // drained when pinned, and `mapping.host_ptr()` is a live host mapping disjoint from `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(mapping.host_ptr().add(offset as usize), dst.as_mut_ptr(), dst.len());
            }
            return Ok(());
        }
        let _guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        drv.check(
            // SAFETY: Bounds check above verifies `[offset, end) <= self.bytes`, and `dst` is writable.
            unsafe { (drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast::<c_void>(), self.dev_ptr + offset, dst.len()) },
            "cuMemcpyDtoH_v2",
        )
    }

    /// Asynchronous host-to-device copy on `stream`.
    ///
    /// For `UmaFolded` buffers, non-null streams enqueue `cuMemcpyHtoDAsync_v2` so the write stays
    /// strictly ordered behind prior GPU kernels on `stream` (never racing active device reads).
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` (or null) and `src` must remain valid until `stream` completes.
    pub unsafe fn copy_from_host_async(&mut self, offset: u64, src: &[u8], stream: CUstream) -> Result<(), MemError> {
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or_else(|| MemError::InvalidArgument("H2D async offset overflow".into()))?;
        if end > self.bytes {
            return Err(MemError::InvalidArgument(format!(
                "H2D async copy [{offset}, {end}) exceeds buffer size {}",
                self.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        if let VramBacking::UmaFolded(ref mut mapping) = self.backing {
            if stream.is_null() {
                if mapping.is_pinned() {
                    let _guard = self.ctx.make_current_guard()?;
                    let drv = self.ctx.driver();
                    drv.check(
                        // SAFETY: Context is bound above and `null_mut()` denotes legacy stream 0.
                        unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                        "cuStreamSynchronize(uma_h2d_async_null)",
                    )?;
                }
                // SAFETY: Bounds check above verifies `[offset, end) <= self.bytes`, `&mut self`
                // grants exclusive writable access to `mapping.host_ptr_mut()`, and any pinned
                // stream-0 work was drained above.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), mapping.host_ptr_mut().add(offset as usize), src.len());
                }
                return Ok(());
            }
            if !mapping.is_pinned() || self.dev_ptr == 0 {
                return Err(MemError::InvalidArgument(
                    "copy_from_host_async on non-null stream requires pinned UMA-folded VramBuffer (call pin_after_fill first)".into(),
                ));
            }
        }
        let _guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        drv.check(
            // SAFETY: Bounds check verifies device destination range; caller guarantees `stream`
            // is valid and `src` outlives the asynchronous copy.
            unsafe {
                (drv.cuMemcpyHtoDAsync_v2)(self.dev_ptr + offset, src.as_ptr().cast::<c_void>(), src.len(), stream)
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }
}

impl Drop for VramBuffer {
    fn drop(&mut self) {
        if let VramBacking::Device = self.backing {
            if self.dev_ptr != 0 {
                let _guard = self.ctx.make_current_guard().ok();
                // SAFETY: `self.dev_ptr` was allocated by `cuMemAlloc_v2` and is freed once on drop.
                unsafe {
                    let _ = (self.ctx.driver().cuMemFree_v2)(self.dev_ptr);
                }
            }
        }
        // `VramBacking::UmaFolded(PinnedHostMapping)` unregisters and unmaps automatically in its `Drop`.
    }
}

// ---------------------------------------------------------------------------
// Tier 2: `vram_vmm` (CUDA VMM with invariant virtual `base_ptr`)
// ---------------------------------------------------------------------------

struct VmmChunk {
    offset: u64,
    size: u64,
    handle: CUmemGenericAllocationHandle,
}

/// Elastic CUDA VMM pool (`cuMemAddressReserve` + `cuMemCreate`/`cuMemMap`/`cuMemUnmap`).
///
/// Guarantees `base_ptr` NEVER changes across [`grow_to`] and [`shrink_tail_to`],
/// keeping captured CUDA Graph pointers permanently valid while exposing live
/// [`active_bytes`] for `fill: "state_capacity"`.
pub struct VramVmmPool {
    ctx: Arc<CudaContext>,
    base_ptr: CUdeviceptr,
    reserved_bytes: u64,
    granularity: u64,
    chunk_bytes: u64,
    active_bytes: u64,
    zero_on_grow: bool,
    chunks: Vec<VmmChunk>,
}

// SAFETY: `VramVmmPool` owns its CUDA VA reservation and physical handles; mutations require `&mut self`.
unsafe impl Send for VramVmmPool {}
// SAFETY: Shared references only inspect immutable/integer metadata.
unsafe impl Sync for VramVmmPool {}

impl VramVmmPool {
    fn alloc_prop(device: i32) -> CUmemAllocationProp {
        CUmemAllocationProp {
            type_: CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: CU_MEM_HANDLE_TYPE_NONE,
            location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: device },
            win32HandleMetaData: std::ptr::null_mut(),
            ..Default::default()
        }
    }

    /// Queries the device's minimum VMM allocation granularity (typically 2 MiB on CUDA GPUs).
    pub fn query_granularity(ctx: &CudaContext) -> Result<u64, MemError> {
        let prop = Self::alloc_prop(ctx.device());
        let mut gran: usize = 0;
        let drv = ctx.driver();
        drv.check(
            // SAFETY: `&mut gran` and `&prop` are valid pointers with matching CUDA ABI layout.
            unsafe { (drv.cuMemGetAllocationGranularity)(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) },
            "cuMemGetAllocationGranularity",
        )?;
        Ok((gran as u64).max(1))
    }

    /// Reserves `reserve_bytes` of contiguous GPU virtual address space (rounded up to device
    /// granularity) with per-handle allocation granularity `chunk_bytes` and initially maps
    /// `initial_mapped_bytes` with deterministic zero-on-grow enabled.
    pub fn new(
        ctx: Arc<CudaContext>,
        reserve_bytes: u64,
        initial_mapped_bytes: u64,
        chunk_bytes: u64,
    ) -> Result<Self, MemError> {
        Self::new_with_zero_on_grow(ctx, reserve_bytes, initial_mapped_bytes, chunk_bytes, true)
    }

    /// Reserves `reserve_bytes` of contiguous GPU virtual address space and maps
    /// `initial_mapped_bytes`, optionally skipping `cuMemsetD8_v2` + legacy-stream-0 sync on grow
    /// when `zero_on_grow == false` (suitable for `BytePool` caches and transient scratch).
    pub fn new_with_zero_on_grow(
        ctx: Arc<CudaContext>,
        reserve_bytes: u64,
        initial_mapped_bytes: u64,
        chunk_bytes: u64,
        zero_on_grow: bool,
    ) -> Result<Self, MemError> {
        let _guard = ctx.make_current_guard()?;
        let gran = Self::query_granularity(&ctx)?;
        let reserved_bytes = align_up(reserve_bytes.max(gran), gran)
            .ok_or_else(|| MemError::InvalidArgument("VMM reserve_bytes overflow".into()))?;
        let chunk_bytes = align_up(chunk_bytes.max(gran), gran)
            .ok_or_else(|| MemError::InvalidArgument("VMM chunk_bytes overflow".into()))?
            .min(reserved_bytes)
            .max(gran);

        let mut base_ptr: CUdeviceptr = 0;
        let drv = ctx.driver();
        drv.check(
            // SAFETY: Context is bound above; `reserved_bytes` and `gran` are granularity-aligned.
            unsafe { (drv.cuMemAddressReserve)(&mut base_ptr, reserved_bytes as usize, gran as usize, 0, 0) },
            "cuMemAddressReserve",
        )?;

        let mut pool = Self {
            ctx,
            base_ptr,
            reserved_bytes,
            granularity: gran,
            chunk_bytes,
            active_bytes: 0,
            zero_on_grow,
            chunks: Vec::new(),
        };

        if initial_mapped_bytes > 0 {
            if let Err(e) = pool.grow_to(initial_mapped_bytes.min(reserved_bytes)) {
                drop(pool);
                return Err(e);
            }
        }
        Ok(pool)
    }

    /// Whether newly mapped VMM chunks are deterministically zeroed on grow.
    pub fn zero_on_grow(&self) -> bool {
        self.zero_on_grow
    }

    /// Invariant virtual base pointer (NEVER changes across grow/shrink).
    pub fn base_ptr(&self) -> u64 {
        self.base_ptr
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Live physically mapped byte count (fed into `fill: "state_capacity"`).
    pub fn active_bytes(&self) -> u64 {
        self.active_bytes
    }

    pub fn granularity(&self) -> u64 {
        self.granularity
    }

    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    /// Number of currently mapped physical VMM chunks (handles).
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn device_ordinal(&self) -> u32 {
        self.ctx.device_ordinal()
    }

    /// Maps additional physical chunks at the tail until `active_bytes >= target_bytes`.
    /// Returns the new `active_bytes`.
    pub fn grow_to(&mut self, target_bytes: u64) -> Result<u64, MemError> {
        let aligned_target = align_up(target_bytes, self.granularity)
            .ok_or_else(|| MemError::InvalidArgument("VMM grow_to target overflow".into()))?;
        if aligned_target > self.reserved_bytes {
            return Err(MemError::InvalidArgument(format!(
                "VMM grow_to({aligned_target}) exceeds reserved_bytes ({})",
                self.reserved_bytes
            )));
        }
        if aligned_target <= self.active_bytes {
            return Ok(self.active_bytes);
        }

        let _guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        let prop = Self::alloc_prop(self.ctx.device());
        let access = CUmemAccessDesc {
            location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: self.ctx.device() },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };

        let orig_active = self.active_bytes;
        while self.active_bytes < aligned_target {
            let rem = aligned_target - self.active_bytes;
            let step = rem.min(self.chunk_bytes);
            let step = align_up(step, self.granularity).unwrap_or(self.chunk_bytes);
            let offset = self.active_bytes;

            let mut handle: CUmemGenericAllocationHandle = 0;
            if let Err(e) = drv.check(
                // SAFETY: Context is bound and `step` is aligned to device VMM granularity.
                unsafe { (drv.cuMemCreate)(&mut handle, step as usize, &prop, 0) },
                "cuMemCreate",
            ) {
                self.rollback_chunks_to(orig_active);
                return Err(e);
            }

            if let Err(e) = drv.check(
                // SAFETY: `[offset, offset + step)` lies inside the unmapped reserved VA range.
                unsafe { (drv.cuMemMap)(self.base_ptr + offset, step as usize, 0, handle, 0) },
                "cuMemMap",
            ) {
                // SAFETY: Releases the physical handle created above on map failure.
                unsafe {
                    let _ = (drv.cuMemRelease)(handle);
                }
                self.rollback_chunks_to(orig_active);
                return Err(e);
            }

            self.chunks.push(VmmChunk { offset, size: step, handle });
            self.active_bytes += step;
        }

        if self.active_bytes > orig_active {
            let grown_bytes = usize::try_from(self.active_bytes - orig_active).map_err(|_| {
                self.rollback_chunks_to(orig_active);
                MemError::InvalidArgument("VMM grow span exceeds usize".into())
            })?;
            // Batch read/write access grant and deterministic zero-fill once across the entire
            // contiguous newly mapped span `[orig_active, self.active_bytes)` instead of repeating
            // per 2 MiB chunk.
            if let Err(e) = drv.check(
                // SAFETY: `[self.base_ptr + orig_active, +grown_bytes)` was just mapped contiguously
                // above; `&access` has length 1.
                unsafe { (drv.cuMemSetAccess)(self.base_ptr + orig_active, grown_bytes, &access, 1) },
                "cuMemSetAccess",
            ) {
                self.rollback_chunks_to(orig_active);
                return Err(e);
            }

            if self.zero_on_grow {
                if let Err(e) = drv.check(
                    // SAFETY: Range is mapped with read/write access on the current device.
                    unsafe { (drv.cuMemsetD8_v2)(self.base_ptr + orig_active, 0, grown_bytes) },
                    "cuMemsetD8_v2(vmm_grow)",
                ) {
                    self.rollback_chunks_to(orig_active);
                    return Err(e);
                }

                // Synchronize legacy stream 0 so the batched `cuMemsetD8_v2` zero-fill completes before
                // any `CU_STREAM_NON_BLOCKING` compute/DMA stream touches the newly mapped chunks.
                if let Err(e) = drv.check(
                    // SAFETY: Context is bound above and `null_mut()` denotes the legacy default stream.
                    unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
                    "cuStreamSynchronize(vmm_grow)",
                ) {
                    self.rollback_chunks_to(orig_active);
                    return Err(e);
                }
            }
        }

        Ok(self.active_bytes)
    }

    /// Best-effort infallible rollback of every newly mapped tail chunk with `offset >= orig_active`.
    ///
    /// Never aborts mid-rollback if an individual `cuStreamSynchronize`, `cuMemUnmap`, or
    /// `cuMemRelease` returns an error so physical handles are never leaked and `self.chunks` /
    /// `self.active_bytes` stay consistent with the virtual address space.
    fn rollback_chunks_to(&mut self, orig_active: u64) {
        if self.active_bytes <= orig_active {
            return;
        }
        let _guard = self.ctx.make_current_guard().ok();
        let drv = self.ctx.driver();
        // SAFETY: Best-effort drain of legacy stream 0 before unmapping rolled-back chunks.
        unsafe {
            let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
        }
        let _serial = VMM_TEARDOWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(top) = self.chunks.last() {
            if top.offset >= orig_active {
                let chunk = self.chunks.pop().expect("checked last");
                // SAFETY: `chunk` was mapped and created by `self`; unmap and release unconditionally.
                unsafe {
                    let _ = (drv.cuMemUnmap)(self.base_ptr + chunk.offset, chunk.size as usize);
                    let _ = (drv.cuMemRelease)(chunk.handle);
                }
            } else {
                break;
            }
        }
        self.active_bytes = self.chunks.last().map_or(0, |c| c.offset.saturating_add(c.size));
    }

    /// Unmaps high-address tail chunks down to `<= target_bytes` (rounded up to chunk boundaries),
    /// preserving all low-address data and keeping `base_ptr` invariant!
    pub fn shrink_tail_to(&mut self, target_bytes: u64) -> Result<u64, MemError> {
        if target_bytes >= self.active_bytes {
            return Ok(self.active_bytes);
        }
        let _guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        // Drain any asynchronous legacy-stream-0 work (e.g. `cuMemsetD8_v2` during `grow_to`
        // rollback) strictly prior to unmapping and releasing physical VMM handles.
        drv.check(
            // SAFETY: Context is bound above and `null_mut()` denotes the legacy default stream.
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(vmm_shrink)",
        )?;
        let _serial = VMM_TEARDOWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        while let Some(top) = self.chunks.last() {
            if top.offset >= target_bytes {
                let chunk = self.chunks.pop().expect("checked last");
                if let Err(e) = drv.check(
                    // SAFETY: `chunk` describes an actively mapped VMM range inside `self.base_ptr`.
                    unsafe { (drv.cuMemUnmap)(self.base_ptr + chunk.offset, chunk.size as usize) },
                    "cuMemUnmap",
                ) {
                    self.chunks.push(chunk);
                    return Err(e);
                }
                // VA range is now unmapped; update active_bytes before cuMemRelease so state stays consistent.
                self.active_bytes -= chunk.size;
                drv.check(
                    // SAFETY: `chunk.handle` was unmapped above and is owned exclusively by `self`.
                    unsafe { (drv.cuMemRelease)(chunk.handle) },
                    "cuMemRelease",
                )?;
            } else {
                break;
            }
        }
        Ok(self.active_bytes)
    }

    /// Resizes active physical mappings to `target_bytes` (growing or tail-shrinking as needed).
    pub fn resize_to(&mut self, target_bytes: u64) -> Result<u64, MemError> {
        if target_bytes > self.active_bytes {
            self.grow_to(target_bytes)
        } else {
            self.shrink_tail_to(target_bytes)
        }
    }
}

impl Drop for VramVmmPool {
    fn drop(&mut self) {
        let _serial = VMM_TEARDOWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = self.ctx.make_current_guard().ok();
        let drv = self.ctx.driver();
        if !self.chunks.is_empty() {
            // SAFETY: Drain any pending legacy-stream-0 work (e.g. `cuMemsetD8_v2`) before unmap.
            unsafe {
                let _ = (drv.cuStreamSynchronize)(std::ptr::null_mut());
            }
        }
        for chunk in self.chunks.drain(..).rev() {
            // SAFETY: Each chunk in `self.chunks` was mapped and created by `self` and is torn down once.
            unsafe {
                let _ = (drv.cuMemUnmap)(self.base_ptr + chunk.offset, chunk.size as usize);
                let _ = (drv.cuMemRelease)(chunk.handle);
            }
        }
        if self.base_ptr != 0 {
            // SAFETY: All mapped chunks were unmapped above; frees the original VA reservation.
            unsafe {
                let _ = (drv.cuMemAddressFree)(self.base_ptr, self.reserved_bytes as usize);
            }
        }
    }
}

/// Faults all mapped pages so the Linux kernel allocates physical frames across the range.
///
/// - `fresh_zero == true`: caller guarantees the range is a freshly `mmap`'d zero anonymous
///   mapping; writes `0` via a single `write_volatile` per page (half the page faults of RMW).
/// - `fresh_zero == false`: preserves any previously written non-zero bytes in the mapping via
///   volatile read-modify-write (required when lazily pinning partially populated `host_backing`).
///
/// Uses multi-threaded page faulting for mappings `>= 16 MiB` to cut multi-GiB startup latency.
///
/// # Safety
/// Caller must hold exclusive writable access to `[base, base + mapped_len)`.
unsafe fn touch_pages_range(base: *mut u8, mapped_len: usize, fresh_zero: bool) {
    if mapped_len == 0 {
        return;
    }
    const PARALLEL_TOUCH_THRESHOLD: usize = 16 * 1024 * 1024;
    let ps = crate::numa::page_size().max(4096);
    let base_addr = base as usize;

    if mapped_len < PARALLEL_TOUCH_THRESHOLD {
        let mut off = 0usize;
        while off < mapped_len {
            // SAFETY: Caller grants exclusive writable access to `[base, +mapped_len)`.
            unsafe {
                let p = base.add(off);
                if fresh_zero {
                    std::ptr::write_volatile(p, 0);
                } else {
                    let v = std::ptr::read_volatile(p);
                    std::ptr::write_volatile(p, v);
                }
            }
            off += ps;
        }
        return;
    }

    let max_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let total_pages = mapped_len.div_ceil(ps);
    let num_threads = max_threads.min(total_pages.div_ceil(256).max(1));
    let pages_per_thread = total_pages.div_ceil(num_threads);

    std::thread::scope(|scope| {
        for t in 0..num_threads {
            let start_page = t * pages_per_thread;
            let end_page = (start_page + pages_per_thread).min(total_pages);
            if start_page >= end_page {
                continue;
            }
            let start_off = start_page.saturating_mul(ps);
            let end_off = end_page.saturating_mul(ps).min(mapped_len);
            scope.spawn(move || {
                let ptr = base_addr as *mut u8;
                let mut off = start_off;
                while off < end_off {
                    // SAFETY: `[start_off, end_off)` is a thread-disjoint subrange strictly inside
                    // `[0, mapped_len)` of the caller's exclusively owned writable mapping.
                    unsafe {
                        let p = ptr.add(off);
                        if fresh_zero {
                            std::ptr::write_volatile(p, 0);
                        } else {
                            let v = std::ptr::read_volatile(p);
                            std::ptr::write_volatile(p, v);
                        }
                    }
                    off += ps;
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Tier 3: `host_pinned` (NUMA `mbind` + Pin-After-Fill `cuMemHostRegister_v2`)
// ---------------------------------------------------------------------------

/// Strategy used to allocate and pin `host_pinned` (`ram_pool`) buffers.
///
/// - [`PinMode::PinAfterFill`] (default): `mmap` + `MADV_HUGEPAGE` + `SYS_mbind` -> parallel
///   disk read -> pipelined `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)`. Bypasses
///   `cuMemHostAlloc` single-threaded zero-fill tax and guarantees NUMA residency.
/// - [`PinMode::NaiveHostAlloc`]: baseline `cuMemHostAlloc(DEVICEMAP | PORTABLE)` upfront
///   before reading from disk (useful for cold-start A/B benchmarking).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PinMode {
    #[default]
    PinAfterFill,
    NaiveHostAlloc,
}

impl std::fmt::Display for PinMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PinMode::PinAfterFill => "pin-after-fill",
            PinMode::NaiveHostAlloc => "naive-host-alloc",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostPinnedBacking {
    /// Anonymous `mmap` + `mbind` (+ `MADV_HUGEPAGE`), optionally registered via `cuMemHostRegister_v2`.
    Mmap,
    /// Read-only file-backed `mmap(PROT_READ, MAP_PRIVATE)` for unpinned cold weights (`pin_strategy: "none"`).
    FileMmapReadOnly,
    /// Allocated directly by NVIDIA driver via `cuMemHostAlloc` (freed via `cuMemFreeHost`).
    NaiveCudaHostAlloc,
}

/// NUMA-placed host memory region supporting **Pin-After-Fill** (and optional baseline `NaiveHostAlloc`):
/// 1. `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `madvise(MADV_HUGEPAGE)` (for `>= 2 MiB`)
/// 2. `mbind(MPOL_BIND / MPOL_INTERLEAVE)` via `SYS_mbind` (NEVER calls POSIX `mlock`!)
/// 3. Caller fills pages directly (first-touch lands on bound NUMA node!)
/// 4. [`pin`] calls `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)` + `cuMemHostGetDevicePointer_v2`!
pub struct HostPinnedRegion {
    ctx: Arc<CudaContext>,
    backing: HostPinnedBacking,
    /// Exact base pointer returned by `mmap` or `cuMemHostAlloc` (may differ from `host_ptr`
    /// by a sub-page delta for file `mmap` or an over-allocation alignment offset).
    mmap_base: *mut u8,
    host_ptr: *mut u8,
    mapped_len: usize,
    logical_bytes: usize,
    align: usize,
    dev_ptr: u64,
    pinned: bool,
    allow_pin: bool,
    numa_policy: NumaPolicy,
    numa_node: i32,
    _budget_guard: Option<RamBudgetGuard>,
}

// SAFETY: `HostPinnedRegion` exclusively owns its anonymous/CUDA-pinned host slab.
unsafe impl Send for HostPinnedRegion {}
// SAFETY: Shared references only allow immutable slice/pointer reads; mutations require `&mut self`.
unsafe impl Sync for HostPinnedRegion {}

impl HostPinnedRegion {
    /// Allocates an unpinned, NUMA-policy-bound anonymous mapping (Step 1 of Pin-After-Fill).
    /// Checks and reserves from `budget` if `Some`.
    pub fn alloc_unpinned(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<Self, MemError> {
        Self::alloc_unpinned_aligned(ctx, logical_bytes, page_size(), numa_policy, gpu_numa_node, budget)
    }

    /// Allocates an unpinned, NUMA-policy-bound anonymous mapping whose `host_ptr` is strictly
    /// aligned to `align` (supporting `align > page_size()` via over-map and page-aligned trim).
    pub fn alloc_unpinned_aligned(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        align: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<Self, MemError> {
        let req_align = align.max(1);
        if !req_align.is_power_of_two() {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostPinned, align: req_align as u64 });
        }
        let budget_guard = match budget {
            Some(ledger) => Some(ledger.try_reserve(logical_bytes as u64)?),
            None => None,
        };

        let (host_ptr, mapped_len) = mmap_anonymous_aligned(logical_bytes, req_align, ArenaTier::HostPinned)?;
        // SAFETY: `(host_ptr, mapped_len)` is a fresh page-aligned anonymous mapping.
        unsafe { advise_hugepage(host_ptr, mapped_len) };

        let topo = cached_numa_topology();
        let effective_gpu_node = if gpu_numa_node >= 0 { gpu_numa_node } else { ctx.numa_node() };
        let target = NumaBindTarget::from_policy_and_topology(numa_policy, effective_gpu_node, topo);
        // SAFETY: `(host_ptr, mapped_len)` is a valid page-aligned anonymous mapping.
        if let Err(e) = unsafe { mbind_pages(host_ptr, mapped_len, target) } {
            if should_propagate_mbind_error(topo.num_nodes, target) {
                // SAFETY: Unmaps the fresh mapping on fatal NUMA bind failure before returning.
                unsafe { munmap_region(host_ptr, mapped_len) };
                return Err(e);
            }
        }

        Ok(Self {
            ctx,
            backing: HostPinnedBacking::Mmap,
            mmap_base: host_ptr,
            host_ptr,
            mapped_len,
            logical_bytes,
            align: req_align,
            dev_ptr: 0,
            pinned: false,
            allow_pin: true,
            numa_policy,
            numa_node: effective_gpu_node,
            _budget_guard: budget_guard,
        })
    }

    /// Baseline naive allocator using `cuMemHostAlloc(DEVICEMAP | PORTABLE)` upfront.
    /// Returns `(region, alloc_ms)` for `Pin-After-Fill` vs `cuMemHostAlloc` benchmarking.
    pub fn alloc_naive_host_alloc(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<(Self, u64), MemError> {
        Self::alloc_naive_host_alloc_aligned(ctx, logical_bytes, page_size(), numa_policy, gpu_numa_node, budget)
    }

    /// Baseline naive allocator using `cuMemHostAlloc(DEVICEMAP | PORTABLE)` upfront with strict
    /// `align` alignment on both `host_ptr` and `dev_ptr` (supporting `align > page_size()`).
    pub fn alloc_naive_host_alloc_aligned(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        align: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<(Self, u64), MemError> {
        let req_align = align.max(1);
        if !req_align.is_power_of_two() {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostPinned, align: req_align as u64 });
        }
        let budget_guard = match budget {
            Some(ledger) => Some(ledger.try_reserve(logical_bytes as u64)?),
            None => None,
        };
        let _guard = ctx.make_current_guard()?;
        let drv = ctx.driver();
        let ps = page_size();
        let base_alloc_len = align_up(logical_bytes.max(ps) as u64, ps as u64)
            .ok_or_else(|| MemError::InvalidArgument("naive host alloc size overflow".into()))?
            as usize;
        let alloc_len = if req_align > ps {
            base_alloc_len
                .checked_add(req_align)
                .ok_or_else(|| MemError::InvalidArgument("naive host aligned alloc size overflow".into()))?
        } else {
            base_alloc_len
        };
        let t0 = Instant::now();
        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        drv.check(
            // SAFETY: Context is bound above and `&mut raw_ptr` is valid writable storage.
            unsafe {
                (drv.cuMemHostAlloc)(&mut raw_ptr, alloc_len, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)
            },
            "cuMemHostAlloc(naive)",
        )?;
        let mut raw_dev_ptr: CUdeviceptr = 0;
        if let Err(e) = drv.check(
            // SAFETY: `raw_ptr` was just allocated with `CU_MEMHOSTALLOC_DEVICEMAP`.
            unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut raw_dev_ptr, raw_ptr, 0) },
            "cuMemHostGetDevicePointer_v2(naive)",
        ) {
            // SAFETY: Releases the allocation above on failure.
            unsafe {
                let _ = (drv.cuMemFreeHost)(raw_ptr);
            }
            return Err(e);
        }
        let raw_addr = raw_ptr as usize;
        let aligned_addr = match align_up(raw_addr as u64, req_align as u64) {
            Some(v) => v as usize,
            None => {
                // SAFETY: Releases the allocation above on overflow.
                unsafe {
                    let _ = (drv.cuMemFreeHost)(raw_ptr);
                }
                return Err(MemError::InvalidArgument("naive host aligned ptr overflow".into()));
            }
        };
        let delta = aligned_addr - raw_addr;
        let dev_ptr = raw_dev_ptr + delta as u64;
        if dev_ptr % (req_align as u64) != 0 {
            // SAFETY: Releases the allocation above if device pointer cannot satisfy `req_align`.
            unsafe {
                let _ = (drv.cuMemFreeHost)(raw_ptr);
            }
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostPinned, align: req_align as u64 });
        }
        let alloc_ms = t0.elapsed().as_millis() as u64;
        let effective_gpu_node = if gpu_numa_node >= 0 { gpu_numa_node } else { ctx.numa_node() };
        Ok((
            Self {
                ctx,
                backing: HostPinnedBacking::NaiveCudaHostAlloc,
                mmap_base: raw_ptr.cast::<u8>(),
                host_ptr: aligned_addr as *mut u8,
                mapped_len: base_alloc_len,
                logical_bytes,
                align: req_align,
                dev_ptr,
                pinned: true,
                allow_pin: true,
                numa_policy,
                numa_node: effective_gpu_node,
                _budget_guard: budget_guard,
            },
            alloc_ms,
        ))
    }

    /// Allocates, touches/zeros on the bound NUMA node, and immediately pins (`PinStrategy::Eager`).
    pub fn alloc_pinned_zeroed(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<Self, MemError> {
        Self::alloc_pinned_zeroed_aligned(ctx, logical_bytes, page_size(), numa_policy, gpu_numa_node, budget)
    }

    /// Allocates with strict `align` alignment, touches/zeros on the bound NUMA node, and pins.
    pub fn alloc_pinned_zeroed_aligned(
        ctx: Arc<CudaContext>,
        logical_bytes: usize,
        align: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<Self, MemError> {
        let mut reg = Self::alloc_unpinned_aligned(ctx, logical_bytes, align, numa_policy, gpu_numa_node, budget)?;
        // Freshly mmap'd anonymous region: safe to single-fault zero-write without RMW.
        if reg.backing == HostPinnedBacking::Mmap && reg.mapped_len > 0 {
            // SAFETY: `reg` exclusively owns the freshly mmap'd anonymous range.
            unsafe { touch_pages_range(reg.host_ptr, reg.mapped_len, true) };
        }
        reg.pin()?;
        Ok(reg)
    }

    /// Faults all mapped pages (preserving any bytes already written) so the Linux kernel
    /// allocates physical frames on the `mbind`ed NUMA node before pinning.
    ///
    /// Uses multi-threaded page faulting for mappings `>= 16 MiB` to cut multi-GiB eager
    /// backing / workspace startup faulting latency by ~8-10x.
    pub fn touch_pages_zero(&mut self) {
        if self.backing != HostPinnedBacking::Mmap || self.mapped_len == 0 {
            return;
        }
        // SAFETY: `&mut self` grants exclusive writable access to `[self.host_ptr, +self.mapped_len)`.
        unsafe { touch_pages_range(self.host_ptr, self.mapped_len, false) };
    }

    /// Replaces an untouched, unpinned mapping (`pin_strategy: "none"`) with a lazy read-only
    /// file-backed `mmap(PROT_READ, MAP_PRIVATE)` covering `[file_offset, +logical_bytes)`.
    /// Releases any anonymous RAM budget guard because read-only OS page-cache mappings are
    /// kernel-reclaimable.
    pub fn replace_with_file_mmap_readonly(&mut self, file: &std::fs::File, file_offset: u64) -> Result<(), MemError> {
        if self.pinned
            || self.allow_pin
            || !matches!(self.backing, HostPinnedBacking::Mmap | HostPinnedBacking::FileMmapReadOnly)
        {
            return Err(MemError::InvalidArgument(
                "file-backed read-only mmap requires an unpinned `pin_strategy: \"none\"` region".into(),
            ));
        }
        let (new_base, new_data_ptr, new_mapped_len) = mmap_file_readonly(file, file_offset, self.logical_bytes)?;
        // SAFETY: `self.mmap_base` is a live unpinned mapping exclusively owned by `self`.
        unsafe {
            munmap_region(self.mmap_base, self.mapped_len);
        }
        self.backing = HostPinnedBacking::FileMmapReadOnly;
        self.mmap_base = new_base;
        self.host_ptr = new_data_ptr;
        self.mapped_len = new_mapped_len;
        self._budget_guard = None;
        Ok(())
    }

    /// Resets the region to zeros without eagerly faulting unpinned anonymous pages into RSS.
    ///
    /// For unpinned anonymous `MAP_PRIVATE` mappings (`pin_strategy: "none"`), uses
    /// `madvise(MADV_DONTNEED)` so dirtied pages are reclaimed in O(1) and future reads fault
    /// zero pages on demand. For CUDA-pinned allocations, zeroes in-place via `write_bytes`.
    pub fn reset_zero(&mut self) -> Result<(), MemError> {
        match self.backing {
            HostPinnedBacking::FileMmapReadOnly => {
                Err(MemError::InvalidArgument("cannot zero a read-only file-mmapped HostPinnedRegion".into()))
            }
            HostPinnedBacking::Mmap if !self.pinned => {
                // SAFETY: `self.mmap_base..+self.mapped_len` is an exclusively owned, unpinned
                // anonymous `MAP_PRIVATE` mapping.
                if unsafe { crate::numa::advise_dontneed(self.mmap_base, self.mapped_len) }.is_err()
                    && self.logical_bytes > 0
                {
                    // SAFETY: Fallback writes zeros within `[self.host_ptr, +self.logical_bytes)`.
                    unsafe {
                        std::ptr::write_bytes(self.host_ptr, 0, self.logical_bytes);
                    }
                }
                Ok(())
            }
            HostPinnedBacking::Mmap | HostPinnedBacking::NaiveCudaHostAlloc => {
                if self.logical_bytes > 0 {
                    // SAFETY: `&mut self` grants exclusive writable access to `[self.host_ptr, +self.logical_bytes)`.
                    unsafe {
                        std::ptr::write_bytes(self.host_ptr, 0, self.logical_bytes);
                    }
                }
                Ok(())
            }
        }
    }

    /// Returns `true` when this region is backed by a read-only file mapping (`PROT_READ`).
    pub fn is_readonly(&self) -> bool {
        self.backing == HostPinnedBacking::FileMmapReadOnly
    }

    /// Pins the already-filled mapping via `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)` and
    /// resolves its UVA `CUdeviceptr` via `cuMemHostGetDevicePointer_v2`.
    /// Idempotent if already pinned.
    pub fn pin(&mut self) -> Result<u64, MemError> {
        self.pin_timed().map(|(dp, _)| dp)
    }

    /// Like [`pin`], also returning the elapsed registration time in milliseconds.
    /// Returns `(0, 0)` without registering if pinning is disallowed (`PinStrategy::None`),
    /// and fails closed if called on a read-only file-backed mapping.
    pub fn pin_timed(&mut self) -> Result<(u64, u64), MemError> {
        if self.backing == HostPinnedBacking::FileMmapReadOnly {
            return Err(MemError::InvalidArgument("cannot CUDA-pin a read-only file-mmapped HostPinnedRegion".into()));
        }
        if self.pinned || !self.allow_pin {
            return Ok((self.dev_ptr, 0));
        }
        let t0 = Instant::now();
        let dev_ptr = Self::register_raw_range(&self.ctx, self.host_ptr, self.mapped_len)?;
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        self.dev_ptr = dev_ptr;
        self.pinned = true;
        Ok((dev_ptr, elapsed_ms))
    }

    /// Registers a raw page-aligned host range with CUDA (`cuMemHostRegister_v2` +
    /// `cuMemHostGetDevicePointer_v2`), usable from a background pinning thread.
    pub(crate) fn register_raw_range(ctx: &CudaContext, host_ptr: *mut u8, mapped_len: usize) -> Result<u64, MemError> {
        let _guard = ctx.make_current_guard()?;
        let drv = ctx.driver();
        drv.check(
            // SAFETY: Callers pass a live page-aligned `mmap` region owned by `HostPinnedRegion`.
            unsafe {
                (drv.cuMemHostRegister_v2)(
                    host_ptr.cast::<c_void>(),
                    mapped_len,
                    CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE,
                )
            },
            "cuMemHostRegister_v2",
        )?;

        let mut dev_ptr: CUdeviceptr = 0;
        if let Err(e) = drv.check(
            // SAFETY: `host_ptr` was just registered with `CU_MEMHOSTREGISTER_DEVICEMAP`.
            unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut dev_ptr, host_ptr.cast::<c_void>(), 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            // SAFETY: Rolls back the host registration above on failure.
            unsafe {
                let _ = (drv.cuMemHostUnregister)(host_ptr.cast::<c_void>());
            }
            return Err(e);
        }
        Ok(dev_ptr)
    }

    /// Marks this region as already registered by [`Self::register_raw_range`] on a helper thread.
    pub(crate) fn mark_externally_pinned(&mut self, dev_ptr: u64) {
        self.dev_ptr = dev_ptr;
        self.pinned = true;
    }

    /// Configures whether post-allocation CUDA host pinning is permitted (false for `PinStrategy::None`
    /// or read-only file-backed mappings).
    pub fn set_allow_pin(&mut self, allow_pin: bool) {
        self.allow_pin = allow_pin && self.backing != HostPinnedBacking::FileMmapReadOnly;
    }

    /// Returns `true` if CUDA host pinning is permitted for this region (`pin_strategy != "none"`).
    pub fn allows_pin(&self) -> bool {
        self.allow_pin
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr
    }

    pub fn dev_ptr(&self) -> Option<u64> {
        self.pinned.then_some(self.dev_ptr)
    }

    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    pub fn align(&self) -> usize {
        self.align
    }

    pub fn numa_policy(&self) -> NumaPolicy {
        self.numa_policy
    }

    pub fn numa_node(&self) -> i32 {
        self.numa_node
    }

    pub fn has_budget_guard(&self) -> bool {
        self._budget_guard.is_some()
    }

    pub fn attach_budget_guard(&mut self, guard: RamBudgetGuard) {
        self._budget_guard = Some(guard);
    }

    /// Transitions a read-only file-mmapped region back to a writable anonymous NUMA-bound
    /// mapping (preserving `logical_bytes`, `align`, `numa_policy`, and `allow_pin`), reserving
    /// `logical_bytes` from `budget` if provided and not yet guarded. No-op if already writable
    /// (except attaching a deferred budget guard when `budget` is `Some` and unguarded).
    pub fn ensure_writable_anon(&mut self, budget: Option<&Arc<RamBudgetLedger>>) -> Result<(), MemError> {
        if self.backing != HostPinnedBacking::FileMmapReadOnly {
            if self._budget_guard.is_none() {
                if let Some(ledger) = budget {
                    self._budget_guard = Some(ledger.try_reserve(self.logical_bytes as u64)?);
                }
            }
            return Ok(());
        }
        let budget_guard = match budget {
            Some(ledger) => Some(ledger.try_reserve(self.logical_bytes as u64)?),
            None => None,
        };
        let (new_ptr, new_mapped_len) = mmap_anonymous_aligned(self.logical_bytes, self.align, ArenaTier::HostPinned)?;
        // SAFETY: `(new_ptr, new_mapped_len)` is a fresh page-aligned anonymous mapping.
        unsafe { advise_hugepage(new_ptr, new_mapped_len) };

        let topo = cached_numa_topology();
        let target = NumaBindTarget::from_policy_and_topology(self.numa_policy, self.numa_node, topo);
        // SAFETY: `(new_ptr, new_mapped_len)` is a valid page-aligned anonymous mapping.
        if let Err(e) = unsafe { mbind_pages(new_ptr, new_mapped_len, target) } {
            if should_propagate_mbind_error(topo.num_nodes, target) {
                // SAFETY: Unmaps the fresh mapping on fatal NUMA bind failure before returning.
                unsafe { munmap_region(new_ptr, new_mapped_len) };
                return Err(e);
            }
        }

        // SAFETY: `self.mmap_base..+self.mapped_len` is an exclusively owned `FileMmapReadOnly` mapping.
        unsafe {
            munmap_region(self.mmap_base, self.mapped_len);
        }
        self.backing = HostPinnedBacking::Mmap;
        self.mmap_base = new_ptr;
        self.host_ptr = new_ptr;
        self.mapped_len = new_mapped_len;
        self.dev_ptr = 0;
        self.pinned = false;
        self._budget_guard = budget_guard;
        Ok(())
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self` owns `[self.host_ptr, +self.logical_bytes)` with `logical_bytes <= mapped_len`.
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.logical_bytes) }
    }

    /// Fallible mutable slice accessor failing closed on `FileMmapReadOnly` without panicking.
    pub fn try_as_mut_slice(&mut self) -> Result<&mut [u8], MemError> {
        if self.backing == HostPinnedBacking::FileMmapReadOnly {
            return Err(MemError::InvalidArgument(
                "cannot take mutable slice of read-only file-mmapped HostPinnedRegion".into(),
            ));
        }
        // SAFETY: `&mut self` grants exclusive writable access to `[self.host_ptr, +self.logical_bytes)`.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.logical_bytes) })
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        assert!(
            self.backing != HostPinnedBacking::FileMmapReadOnly,
            "cannot take mutable slice of read-only file-mmapped HostPinnedRegion"
        );
        // SAFETY: `&mut self` grants exclusive writable access to `[self.host_ptr, +self.logical_bytes)`.
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.logical_bytes) }
    }
}

impl Drop for HostPinnedRegion {
    fn drop(&mut self) {
        match self.backing {
            HostPinnedBacking::Mmap => {
                if self.pinned {
                    let _guard = self.ctx.make_current_guard().ok();
                    // SAFETY: Unregisters the region registered via `cuMemHostRegister_v2` before unmap.
                    unsafe {
                        let _ = (self.ctx.driver().cuMemHostUnregister)(self.host_ptr.cast::<c_void>());
                    }
                }
                // SAFETY: Releases the `mmap_anonymous` mapping once on drop after unregistering.
                unsafe {
                    munmap_region(self.mmap_base, self.mapped_len);
                }
            }
            HostPinnedBacking::FileMmapReadOnly => {
                // SAFETY: Releases the read-only file `mmap` mapping once on drop.
                unsafe {
                    munmap_region(self.mmap_base, self.mapped_len);
                }
            }
            HostPinnedBacking::NaiveCudaHostAlloc => {
                let _guard = self.ctx.make_current_guard().ok();
                // SAFETY: Releases the original `cuMemHostAlloc` base pointer (`mmap_base`) once on drop.
                unsafe {
                    let _ = (self.ctx.driver().cuMemFreeHost)(self.mmap_base.cast::<c_void>());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tier 4: `host_mapped` (64B Cache-Line Isolated Coherent Mailbox)
// ---------------------------------------------------------------------------

/// Handle representing a 64B-aligned coherent `host_mapped` allocation exposing both
/// CPU (`host_ptr`) and GPU (`dev_ptr` from `cuMemHostGetDevicePointer_v2`) addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedRegion {
    pub host_ptr: usize,
    pub dev_ptr: u64,
    pub bytes: usize,
}

impl MappedRegion {
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.host_ptr as *mut u8
    }

    /// Reads the first `u64` with `Acquire` ordering (for doorbell polling).
    ///
    /// # Safety
    /// Region must be valid and at least 8 bytes wide and 8-byte aligned.
    #[inline]
    pub unsafe fn load_u64_acquire(&self) -> u64 {
        // SAFETY: Caller guarantees `self.host_ptr` points to a valid 8-byte-aligned atomic `u64`.
        unsafe { (*(self.host_ptr as *const AtomicU64)).load(Ordering::Acquire) }
    }

    /// Writes the first `u64` with `Release` ordering (for worker completion signal).
    ///
    /// # Safety
    /// Region must be valid and at least 8 bytes wide and 8-byte aligned.
    #[inline]
    pub unsafe fn store_u64_release(&self, val: u64) {
        // SAFETY: Caller guarantees `self.host_ptr` points to a valid 8-byte-aligned atomic `u64`.
        unsafe { (*(self.host_ptr as *const AtomicU64)).store(val, Ordering::Release) }
    }

    /// Writes the first `u64` with `SeqCst` ordering (for `reset_before_exec`).
    ///
    /// # Safety
    /// Region must be valid and at least 8 bytes wide and 8-byte aligned.
    #[inline]
    pub unsafe fn store_u64_seqcst(&self, val: u64) {
        // SAFETY: Caller guarantees `self.host_ptr` points to a valid 8-byte-aligned atomic `u64`.
        unsafe { (*(self.host_ptr as *const AtomicU64)).store(val, Ordering::SeqCst) }
    }

    /// Reads the first `u32` with `Acquire` ordering.
    ///
    /// # Safety
    /// Region must be valid and at least 4 bytes wide and 4-byte aligned.
    #[inline]
    pub unsafe fn load_u32_acquire(&self) -> u32 {
        // SAFETY: Caller guarantees `self.host_ptr` points to a valid 4-byte-aligned atomic `u32`.
        unsafe { (*(self.host_ptr as *const AtomicU32)).load(Ordering::Acquire) }
    }

    /// Writes the first `u32` with `Release` ordering.
    ///
    /// # Safety
    /// Region must be valid and at least 4 bytes wide and 4-byte aligned.
    #[inline]
    pub unsafe fn store_u32_release(&self, val: u32) {
        // SAFETY: Caller guarantees `self.host_ptr` points to a valid 4-byte-aligned atomic `u32`.
        unsafe { (*(self.host_ptr as *const AtomicU32)).store(val, Ordering::Release) }
    }

    /// Writes the first `u32` with `SeqCst` ordering (for `reset_before_exec`).
    ///
    /// # Safety
    /// Region must be valid and at least 4 bytes wide and 4-byte aligned.
    #[inline]
    pub unsafe fn store_u32_seqcst(&self, val: u32) {
        // SAFETY: Caller guarantees `self.host_ptr` points to a valid 4-byte-aligned atomic `u32`.
        unsafe { (*(self.host_ptr as *const AtomicU32)).store(val, Ordering::SeqCst) }
    }
}

enum MappedBacking {
    MmapRegistered(#[allow(dead_code)] PinnedHostMapping),
    CudaHostAlloc { raw_ptr: *mut u8 },
}

struct ResetEntry {
    region: MappedRegion,
    value: u64,
}

/// Coherent 64B-cache-line-isolated `host_mapped` arena placed on GPU-local NUMA node `G`.
pub struct HostMappedArena {
    ctx: Arc<CudaContext>,
    backing: MappedBacking,
    host_base: usize,
    dev_base: u64,
    capacity_bytes: usize,
    cursor: usize,
    resets: Vec<ResetEntry>,
    _budget_guard: Option<RamBudgetGuard>,
}

// SAFETY: `HostMappedArena` exclusively owns its coherent mapped slab; bump allocation needs `&mut self`.
unsafe impl Send for HostMappedArena {}
// SAFETY: Shared references only run atomic `reset_before_exec_all` before execution starts.
unsafe impl Sync for HostMappedArena {}

impl HostMappedArena {
    pub fn new(
        ctx: Arc<CudaContext>,
        capacity_bytes: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
    ) -> Result<Self, MemError> {
        Self::new_with_budget(ctx, capacity_bytes, page_size(), numa_policy, gpu_numa_node, None)
    }

    /// Allocates a coherent `host_mapped` arena whose base is aligned to `max_align` (supporting
    /// `max_align > page_size()`), enforcing NUMA binding on multi-node hosts and charging
    /// `capacity_bytes` against `budget` when `Some`.
    pub fn new_with_budget(
        ctx: Arc<CudaContext>,
        capacity_bytes: usize,
        max_align: usize,
        numa_policy: NumaPolicy,
        gpu_numa_node: i32,
        budget: Option<&Arc<RamBudgetLedger>>,
    ) -> Result<Self, MemError> {
        let req_align = max_align.max(MAILBOX_CACHE_LINE_BYTES as usize);
        if !req_align.is_power_of_two() {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, align: req_align as u64 });
        }
        let _guard = ctx.make_current_guard()?;
        let cap = page_align_up(capacity_bytes.max(page_size()))
            .ok_or_else(|| MemError::InvalidArgument("host_mapped capacity overflow".into()))?;
        let budget_guard = match budget {
            Some(ledger) => Some(ledger.try_reserve(cap as u64)?),
            None => None,
        };
        let topo = cached_numa_topology();
        let eff_node = if gpu_numa_node >= 0 { gpu_numa_node } else { ctx.numa_node() };
        let target = NumaBindTarget::from_policy_and_topology(numa_policy, eff_node, topo);
        let strict_numa = should_propagate_mbind_error(topo.num_nodes, target);

        // Primary path: aligned mmap + mbind(target) + touch + cuMemHostRegister_v2 (guarantees NUMA locality!).
        let (backing, host_base, dev_base, actual_cap) = match PinnedHostMapping::alloc_unpinned(
            Arc::clone(&ctx),
            cap,
            req_align,
            ArenaTier::HostMapped,
            numa_policy,
            eff_node,
            false,
        ) {
            Ok(mut mapping) => {
                // Zero-fill entire newly mapped anonymous region to fault pages on the bound node.
                // SAFETY: `mapping` exclusively owns `[host_ptr, +mapped_len)`.
                unsafe {
                    std::ptr::write_bytes(mapping.host_ptr_mut(), 0, mapping.mapped_len());
                }
                match mapping.pin_aligned(req_align as u64, ArenaTier::HostMapped) {
                    Ok((dev_ptr, _)) => {
                        let hbase = mapping.host_ptr() as usize;
                        let mlen = mapping.mapped_len();
                        (MappedBacking::MmapRegistered(mapping), hbase, dev_ptr, mlen)
                    }
                    Err(e) => {
                        drop(mapping);
                        if strict_numa {
                            // Do NOT silently fall back to NUMA-unaware `cuMemHostAlloc` on multi-node hosts.
                            return Err(e);
                        }
                        Self::alloc_via_cuda_host_alloc(&ctx, cap, req_align)?
                    }
                }
            }
            Err(e) => {
                if strict_numa {
                    return Err(e);
                }
                Self::alloc_via_cuda_host_alloc(&ctx, cap, req_align)?
            }
        };

        Ok(Self {
            ctx,
            backing,
            host_base,
            dev_base,
            capacity_bytes: actual_cap,
            cursor: 0,
            resets: Vec::new(),
            _budget_guard: budget_guard,
        })
    }

    fn alloc_via_cuda_host_alloc(
        ctx: &CudaContext,
        cap: usize,
        req_align: usize,
    ) -> Result<(MappedBacking, usize, u64, usize), MemError> {
        let drv = ctx.driver();
        let ps = page_size();
        let alloc_len = if req_align > ps {
            cap.checked_add(req_align)
                .ok_or_else(|| MemError::InvalidArgument("host_mapped fallback aligned size overflow".into()))?
        } else {
            cap
        };
        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        drv.check(
            // SAFETY: Context is bound and `&mut raw_ptr` is valid writable storage.
            unsafe {
                (drv.cuMemHostAlloc)(&mut raw_ptr, alloc_len, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)
            },
            "cuMemHostAlloc",
        )?;
        // SAFETY: `raw_ptr` points to `alloc_len` writable bytes just allocated by `cuMemHostAlloc`.
        unsafe {
            std::ptr::write_bytes(raw_ptr.cast::<u8>(), 0, alloc_len);
        }
        let mut raw_dev_ptr: CUdeviceptr = 0;
        if let Err(e) = drv.check(
            // SAFETY: `raw_ptr` was allocated with `CU_MEMHOSTALLOC_DEVICEMAP`.
            unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut raw_dev_ptr, raw_ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            // SAFETY: Frees `raw_ptr` on error before returning.
            unsafe {
                let _ = (drv.cuMemFreeHost)(raw_ptr);
            }
            return Err(e);
        }
        let raw_addr = raw_ptr as usize;
        let aligned_addr = match align_up(raw_addr as u64, req_align as u64) {
            Some(v) => v as usize,
            None => {
                // SAFETY: Frees `raw_ptr` on alignment arithmetic overflow.
                unsafe {
                    let _ = (drv.cuMemFreeHost)(raw_ptr);
                }
                return Err(MemError::InvalidArgument("host_mapped aligned pointer overflow".into()));
            }
        };
        let delta = aligned_addr - raw_addr;
        let dev_ptr = raw_dev_ptr + delta as u64;
        if dev_ptr % (req_align as u64) != 0 {
            // SAFETY: Frees `raw_ptr` when device pointer fails requested alignment.
            unsafe {
                let _ = (drv.cuMemFreeHost)(raw_ptr);
            }
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, align: req_align as u64 });
        }
        Ok((MappedBacking::CudaHostAlloc { raw_ptr: raw_ptr.cast::<u8>() }, aligned_addr, dev_ptr, cap))
    }

    pub fn host_base(&self) -> usize {
        self.host_base
    }

    pub fn dev_base(&self) -> u64 {
        self.dev_base
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Allocates a sub-region strictly aligned on BOTH absolute `host_ptr` and `dev_ptr` to
    /// `max(align, 64)` bytes and padded on the tail to a 64-byte cache-line boundary so adjacent
    /// allocations NEVER share a cache line. Fails closed if simultaneous host+device alignment is
    /// unsatisfiable or exhausts slab capacity.
    pub fn alloc_isolated(
        &mut self,
        bytes: usize,
        align: u64,
        reset_before_exec: Option<u64>,
    ) -> Result<MappedRegion, MemError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, align });
        }
        let eff_align = align.max(MAILBOX_CACHE_LINE_BYTES);
        // For a single relative offset `off` to satisfy `(host_base + off) % eff_align == 0` AND
        // `(dev_base + off) % eff_align == 0`, both bases must be congruent modulo `eff_align`.
        if (self.host_base as u64) % eff_align != self.dev_base % eff_align {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, align: eff_align });
        }
        let abs_cursor = (self.host_base as u64)
            .checked_add(self.cursor as u64)
            .ok_or_else(|| MemError::InvalidArgument("host_mapped cursor overflow".into()))?;
        let aligned_host = align_up(abs_cursor, eff_align)
            .ok_or_else(|| MemError::InvalidArgument("host_mapped offset overflow".into()))?;
        let off = usize::try_from(aligned_host - self.host_base as u64)
            .map_err(|_| MemError::InvalidArgument("host_mapped offset exceeds usize".into()))?;
        let padded_end = align_up(
            (off as u64)
                .checked_add(bytes.max(1) as u64)
                .ok_or_else(|| MemError::InvalidArgument("host_mapped size overflow".into()))?,
            MAILBOX_CACHE_LINE_BYTES,
        )
        .ok_or_else(|| MemError::InvalidArgument("host_mapped pad overflow".into()))? as usize;

        if padded_end > self.capacity_bytes {
            return Err(MemError::InvalidArgument(format!(
                "host_mapped arena exhausted: need {padded_end} B > capacity {} B",
                self.capacity_bytes
            )));
        }

        let host_ptr = self.host_base + off;
        let dev_ptr = self.dev_base + off as u64;
        if (host_ptr as u64) % eff_align != 0 || dev_ptr % eff_align != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::HostMapped, align: eff_align });
        }

        self.cursor = padded_end;
        let region = MappedRegion { host_ptr, dev_ptr, bytes };
        if let Some(val) = reset_before_exec {
            self.resets.push(ResetEntry { region, value: val });
        }
        Ok(region)
    }

    /// Registers a sub-region inside `self`'s owned mapped slab for `reset_before_exec`.
    ///
    /// Fails closed if `[region.host_ptr, region.host_ptr + region.bytes)` does not lie within
    /// `self`'s mapped slab or lacks the alignment required for atomic `SeqCst` resets.
    pub fn register_reset(&mut self, region: MappedRegion, value: u64) -> Result<(), MemError> {
        let slab_start = self.host_base;
        let slab_end = slab_start
            .checked_add(self.capacity_bytes)
            .ok_or_else(|| MemError::InvalidArgument("host_mapped slab range overflow".into()))?;
        let reg_end = region
            .host_ptr
            .checked_add(region.bytes)
            .ok_or_else(|| MemError::InvalidArgument("register_reset region range overflow".into()))?;
        if region.host_ptr < slab_start || reg_end > slab_end {
            return Err(MemError::InvalidArgument(format!(
                "register_reset region [{:#x}, {:#x}) lies outside HostMappedArena slab [{:#x}, {:#x})",
                region.host_ptr, reg_end, slab_start, slab_end
            )));
        }
        if region.bytes == 4 && region.host_ptr % std::mem::align_of::<AtomicU32>() != 0 {
            return Err(MemError::InvalidAlignment {
                tier: ArenaTier::HostMapped,
                align: std::mem::align_of::<AtomicU32>() as u64,
            });
        }
        if region.bytes >= 8 && region.host_ptr % std::mem::align_of::<AtomicU64>() != 0 {
            return Err(MemError::InvalidAlignment {
                tier: ArenaTier::HostMapped,
                align: std::mem::align_of::<AtomicU64>() as u64,
            });
        }
        self.resets.push(ResetEntry { region, value });
        Ok(())
    }

    /// Removes any registered `reset_before_exec` entry starting at `host_ptr`.
    pub(crate) fn remove_reset_at(&mut self, host_ptr: usize) {
        self.resets.retain(|e| e.region.host_ptr != host_ptr);
    }

    /// Step 1 of the 5-step CUDA Graph lifecycle: resets every registered `reset_before_exec`
    /// mailbox signal buffer on the Host using strictly atomic stores followed by a `SeqCst`
    /// fence before graph launch/replay so `&self` under `Sync` is data-race-free.
    pub fn reset_before_exec_all(&self) {
        for entry in &self.resets {
            // SAFETY: Every `ResetEntry` was created by `alloc_isolated` (64B-aligned) or validated
            // by `register_reset` to lie within `self`'s live mapped slab with 4B alignment for
            // `bytes == 4` and 8B alignment for `bytes >= 8` (hence `host_ptr + 8` is also 8B-aligned).
            // All writes use atomic stores (`AtomicU32`/`AtomicU64`/`AtomicU8`) ordered before the
            // trailing `SeqCst` fence, ensuring strict race freedom under `unsafe impl Sync`.
            unsafe {
                if entry.region.bytes == 4 {
                    entry.region.store_u32_seqcst(entry.value as u32);
                } else if entry.region.bytes >= 8 {
                    entry.region.store_u64_seqcst(entry.value);
                    if entry.region.bytes > 8 && entry.value == 0 {
                        let tail_start = entry.region.host_ptr + 8;
                        let tail_len = entry.region.bytes - 8;
                        let qwords = tail_len / 8;
                        let qptr = tail_start as *const AtomicU64;
                        for i in 0..qwords {
                            (*qptr.add(i)).store(0, Ordering::Relaxed);
                        }
                        let rem_start = tail_start + qwords * 8;
                        let rem_len = tail_len % 8;
                        let bptr = rem_start as *const AtomicU8;
                        for i in 0..rem_len {
                            (*bptr.add(i)).store(0, Ordering::Relaxed);
                        }
                    }
                } else if entry.region.bytes > 0 {
                    let byte = entry.value as u8;
                    let bptr = entry.region.host_ptr as *const AtomicU8;
                    for i in 0..entry.region.bytes {
                        (*bptr.add(i)).store(byte, Ordering::Relaxed);
                    }
                }
            }
        }
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

impl Drop for HostMappedArena {
    fn drop(&mut self) {
        if let MappedBacking::CudaHostAlloc { raw_ptr } = self.backing {
            let _guard = self.ctx.make_current_guard().ok();
            let drv = self.ctx.driver();
            // SAFETY: Frees the original `cuMemHostAlloc` base pointer (`raw_ptr`) once on drop.
            unsafe {
                let _ = (drv.cuMemFreeHost)(raw_ptr.cast::<c_void>());
            }
        }
        // `MappedBacking::MmapRegistered(PinnedHostMapping)` unregisters and unmaps automatically on drop.
    }
}

// ---------------------------------------------------------------------------
// Multi-Segment Zero-Copy Read-Only File Mmap (`extern:nvme_gather_fixed`)
// ---------------------------------------------------------------------------

struct MappedFileShard {
    mmap_base: *mut u8,
    data_ptr: *const u8,
    mapped_len: usize,
    base_file_offset: u64,
    data_len: u64,
}

impl Drop for MappedFileShard {
    fn drop(&mut self) {
        if !self.mmap_base.is_null() && self.mapped_len > 0 {
            // SAFETY: `self.mmap_base` and `self.mapped_len` were returned by `mmap_file_readonly`
            // and are owned exclusively by this `MappedFileShard`.
            unsafe {
                munmap_region(self.mmap_base, self.mapped_len);
            }
        }
    }
}

struct FileMmapSegment {
    dst_start: u64,
    dst_end: u64,
    ptr: *const u8,
}

/// Zero-copy read-only multi-segment file `mmap` backing for `BufferKind::Weight` tables
/// accessed exclusively via indexed gather (`extern:nvme_gather_fixed`) and `copy_range_from_buffer`.
///
/// Maps each distinct `.safetensors` shard file at most once (`PROT_READ | MAP_PRIVATE`) and
/// serves arbitrary gathers with O(log S) binary search, zero anonymous RSS, and zero startup read I/O.
pub struct SegmentedFileMmap {
    _shards: Vec<MappedFileShard>,
    segments: Vec<FileMmapSegment>,
    logical_bytes: u64,
}

// SAFETY: All `MappedFileShard` regions are immutable `PROT_READ | MAP_PRIVATE` file mappings
// kept alive for the lifetime of `SegmentedFileMmap`, and `segments` pointers strictly address
// bytes inside `_shards`.
unsafe impl Send for SegmentedFileMmap {}
// SAFETY: Concurrent readers only perform read-only `copy_nonoverlapping` from immutable
// `PROT_READ` mappings owned by `_shards`.
unsafe impl Sync for SegmentedFileMmap {}

impl SegmentedFileMmap {
    /// Builds a zero-copy [`SegmentedFileMmap`] when `copies` are contiguous, disjoint, and cover
    /// `[0, logical_bytes)` completely. Returns `Ok(None)` if `copies` contains strided 2D copies,
    /// gaps, or overlaps so the caller falls back cleanly to eager anonymous loading.
    pub fn from_safetensors_copies(
        st: &SafetensorsIndex,
        copies: &[CopyOp],
        logical_bytes: u64,
    ) -> Result<Option<Self>, MemError> {
        let Some(coalesced) = coalesce_contiguous_copies(copies, logical_bytes) else {
            return Ok(None);
        };

        // Compute minimal `[min_src, max_src_end)` span per unique referenced shard file (1 VMA/shard).
        let mut shard_spans: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
        for &(dst_start, dst_end, shard_idx, src_off) in &coalesced {
            let seg_len = dst_end - dst_start;
            let src_end = src_off + seg_len;
            shard_spans
                .entry(shard_idx)
                .and_modify(|span| {
                    span.0 = span.0.min(src_off);
                    span.1 = span.1.max(src_end);
                })
                .or_insert((src_off, src_end));
        }

        let mut shards: Vec<MappedFileShard> = Vec::with_capacity(shard_spans.len());
        let mut shard_to_local: BTreeMap<usize, usize> = BTreeMap::new();
        for (shard_idx, (min_off, max_end)) in shard_spans {
            let Some(file) = st.shard_file(shard_idx) else {
                return Ok(None);
            };
            let span_bytes_u64 = max_end - min_off;
            let Ok(span_bytes) = usize::try_from(span_bytes_u64) else {
                return Ok(None);
            };
            let (mmap_base, data_ptr, mapped_len) = match mmap_file_readonly(file, min_off, span_bytes) {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            // Disable sequential kernel readahead (128-256 KiB/fault) on random-access indexed
            // gather tables so sparse token lookups do not bloat `RssFile` with cold neighbor rows.
            // SAFETY: `(mmap_base, mapped_len)` was just returned by `mmap_file_readonly`.
            unsafe {
                advise_random(mmap_base, mapped_len);
            }
            let local_idx = shards.len();
            shards.push(MappedFileShard {
                mmap_base,
                data_ptr: data_ptr as *const u8,
                mapped_len,
                base_file_offset: min_off,
                data_len: span_bytes_u64,
            });
            shard_to_local.insert(shard_idx, local_idx);
        }

        let mut segments: Vec<FileMmapSegment> = Vec::with_capacity(coalesced.len());
        for (dst_start, dst_end, shard_idx, src_off) in coalesced {
            let seg_len = dst_end - dst_start;
            let local_idx = shard_to_local[&shard_idx];
            let shard = &shards[local_idx];
            let rel_off = src_off - shard.base_file_offset;
            if rel_off.checked_add(seg_len).is_none_or(|e| e > shard.data_len) {
                return Ok(None);
            }
            let Ok(rel_usize) = usize::try_from(rel_off) else {
                return Ok(None);
            };
            // SAFETY: Bounds check above proves `[rel_off, rel_off + seg_len) <= shard.data_len`,
            // which lies strictly inside `shard.data_ptr`'s read-only file mapping.
            let ptr = unsafe { shard.data_ptr.add(rel_usize) };
            segments.push(FileMmapSegment { dst_start, dst_end, ptr });
        }

        Ok(Some(Self { _shards: shards, segments, logical_bytes }))
    }

    pub fn logical_bytes(&self) -> u64 {
        self.logical_bytes
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub fn shard_count(&self) -> usize {
        self._shards.len()
    }

    /// Copies `[offset, offset + dst.len())` into `dst`, seamlessly spanning segment boundaries.
    pub fn copy_range(&self, offset: u64, dst: &mut [u8]) -> Result<(), MemError> {
        if offset.checked_add(dst.len() as u64).is_none_or(|end| end > self.logical_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "segmented mmap read [{offset}, +{}) exceeds logical_bytes ({})",
                dst.len(),
                self.logical_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst.as_mut_ptr()` owns `dst.len()` writable bytes disjoint from read-only shards,
        // and `[offset, offset + dst.len()) <= self.logical_bytes` was verified above.
        unsafe {
            self.copy_range_raw(offset, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    /// Serves `extern:nvme_gather_fixed` directly out of read-only file-backed page-cache mappings
    /// with O(log S) lookup and cooperative `cancel` support.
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
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: true,
            });
        }
        byte_offsets.len().checked_mul(row_bytes).ok_or_else(|| {
            MemError::InvalidArgument("nvme_gather_fixed(mmap) destination byte extent overflow".into())
        })?;
        let row_u64 = row_bytes as u64;
        for (i, &off) in byte_offsets.iter().enumerate() {
            if off.checked_add(row_u64).is_none_or(|e| e > self.logical_bytes) {
                return Err(MemError::InvalidArgument(format!(
                    "nvme_gather_fixed(mmap) req[{i}] [{off}, +{row_u64}) exceeds logical_bytes ({})",
                    self.logical_bytes
                )));
            }
        }
        if row_bytes == 0 || byte_offsets.is_empty() {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: false,
            });
        }
        for (i, &off) in byte_offsets.iter().enumerate() {
            if (i & 63) == 0 && cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Ok(NvmeGatherStats {
                    rows_requested: byte_offsets.len(),
                    unique_sectors_read: 0,
                    bytes_read_odirect: 0,
                    cancelled: true,
                });
            }
            let dst_off = i * row_bytes;
            // SAFETY: `[off, off + row_bytes) <= self.logical_bytes` and `dst_off + row_bytes <=
            // byte_offsets.len() * row_bytes` were validated above.
            unsafe {
                self.copy_range_raw(off, dst_host_ptr.add(dst_off), row_bytes);
            }
        }
        Ok(NvmeGatherStats {
            rows_requested: byte_offsets.len(),
            unique_sectors_read: 0,
            bytes_read_odirect: 0,
            cancelled: false,
        })
    }

    /// Copies `len` bytes from logical `offset` into `dst`.
    ///
    /// # Safety
    /// Caller must ensure `offset + len <= self.logical_bytes` and `[dst, dst + len)` is writable
    /// and does not overlap any read-only mapped shard.
    unsafe fn copy_range_raw(&self, offset: u64, dst: *mut u8, len: usize) {
        let mut seg_idx = self.segments.partition_point(|s| s.dst_end <= offset);
        let mut cursor = offset;
        let mut copied = 0usize;
        while copied < len {
            let seg = &self.segments[seg_idx];
            let in_seg = (cursor - seg.dst_start) as usize;
            let avail = (seg.dst_end - cursor) as usize;
            let take = (len - copied).min(avail);
            // SAFETY: `seg.ptr` covers `[seg.dst_start, seg.dst_end)` inside a live read-only
            // mapping, `in_seg + take <= seg.dst_end - seg.dst_start`, and `dst` is writable.
            unsafe {
                std::ptr::copy_nonoverlapping(seg.ptr.add(in_seg), dst.add(copied), take);
            }
            cursor += take as u64;
            copied += take;
            seg_idx += 1;
        }
    }
}

#[cfg(test)]
mod arena_unit_tests {
    use super::*;

    #[test]
    fn mbind_error_propagation_policy_covers_multi_node_targets() {
        assert!(should_propagate_mbind_error(2, NumaBindTarget::InterleaveMask(0b101)));
        assert!(should_propagate_mbind_error(2, NumaBindTarget::SingleNode(0)));
        assert!(!should_propagate_mbind_error(1, NumaBindTarget::SingleNode(0)));
        assert!(!should_propagate_mbind_error(2, NumaBindTarget::Any));
    }
}
