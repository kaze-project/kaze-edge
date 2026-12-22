//! Tier 5: `nvme_direct` (`O_DIRECT` 4096B-aligned file I/O with raw Linux `io_uring`,
//! `SYS_io_setup` Linux AIO fallback, and `pread`/`pwrite` fallback — zero external crates).

use crate::os::{
    close_fd, fadvise_dontneed, fd_file_len, free_raw, fsync_fd, ftruncate_fd, io_destroy_raw, io_getevents_raw,
    io_setup_raw, io_submit_raw, io_uring_enter_raw, io_uring_setup_raw, mmap_raw, munmap_raw, open_file,
    posix_memalign_raw, pread_fd, pwrite_fd, MAP_FAILED, MAP_POPULATE, MAP_SHARED, O_CREAT, O_DIRECT, O_RDONLY, O_RDWR,
    O_TRUNC, PROT_READ, PROT_WRITE,
};
use crate::safetensors::{coalesce_contiguous_copies, CopyOp, SafetensorsIndex};
use crate::MemError;
use kaze_edge_manifest::{align_up, ArenaTier, IoEngine, KEW_ALIGN_BYTES};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::fs::File;
use std::io::Write;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

// Arch-independent Linux io_uring / AIO protocol constants.
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_ENTER_GETEVENTS: c_uint = 1;
const IORING_OFF_SQ_RING: i64 = 0x0;
const IORING_OFF_CQ_RING: i64 = 0x800_0000;
const IORING_OFF_SQES: i64 = 0x1000_0000;

const IOCB_CMD_PREAD: u16 = 0;
const IOCB_CMD_PWRITE: u16 = 1;

const EAGAIN: i32 = 11;
const EBUSY: i32 = 16;
const EINVAL: i32 = 22;
const EOPNOTSUPP: i32 = 95;

const MAX_EAGAIN_RETRIES: u32 = 128;
const FATAL_CQ_DRAIN_ITERS: u32 = 500;
const RAW_IO_BASE_CHUNK_BYTES: u64 = 8 * 1024 * 1024;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Retains temporary `AlignedBuf`s that still had unconfirmed in-flight `io_uring` DMA after a
/// catastrophic ring error so `free()` is never called while kernel NVMe DMA may still write.
static LEAKED_IN_FLIGHT_DMA_BUFS: std::sync::Mutex<Vec<AlignedBuf>> = std::sync::Mutex::new(Vec::new());

/// Retains an [`AlignedBuf`] whose in-flight `io_uring` DMA could not be confirmed completed
/// after a fatal ring error so `free()` is never called while kernel NVMe DMA may still touch it.
pub fn retain_in_flight_dma_buf(buf: AlignedBuf) {
    buf.mark_dma_poisoned();
    let mut guard = LEAKED_IN_FLIGHT_DMA_BUFS.lock().unwrap_or_else(|e| e.into_inner());
    guard.push(buf);
}

#[inline]
fn expected_io_len(file_off: u64, req_len: usize, file_len_opt: Option<u64>) -> usize {
    match file_len_opt {
        Some(flen) => usize::try_from(flen.saturating_sub(file_off)).unwrap_or(usize::MAX).min(req_len),
        None => req_len,
    }
}

/// Returns `true` when an OS `std::io::Error` indicates that `O_DIRECT` is unsupported on the
/// target filesystem (e.g. `tmpfs`, `overlayfs`, virtual filesystems returning `EINVAL` or
/// `EOPNOTSUPP`).
#[inline]
pub(crate) fn is_odirect_unsupported_io(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(EINVAL | EOPNOTSUPP))
}

#[inline]
pub(crate) fn is_odirect_unsupported(err: &MemError) -> bool {
    matches!(err, MemError::Os { source, .. } if is_odirect_unsupported_io(source))
}

/// RAII temporary-file guard that unlinks `path` on drop unless explicitly disarmed.
pub(crate) struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    pub(crate) fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub(crate) fn unique_temp_sibling(target: &Path, tag: &str) -> PathBuf {
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = target.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let tmp_name = format!(".{fname}.{tag}.{}.{seq}", std::process::id());
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

pub(crate) fn fsync_parent_dir(path: &Path) {
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
        if let Ok(f) = File::open(dir) {
            let _ = f.sync_all();
        }
    }
}

/// 4096-byte aligned host buffer required for Linux `O_DIRECT` transfers.
#[derive(Debug)]
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    align: usize,
    dma_poisoned: AtomicBool,
}

// SAFETY: `AlignedBuf` exclusively owns its `posix_memalign` allocation.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only allow immutable slice reads and atomic poison-state access;
// payload mutations require `&mut self`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize, align: usize) -> Result<Self, MemError> {
        let align = align.max(KEW_ALIGN_BYTES as usize);
        if !align.is_power_of_two() || align < KEW_ALIGN_BYTES as usize {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: align as u64 });
        }
        if len == 0 || len % align != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: align as u64 });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `align` is a power of two >= 4096 (>= `sizeof(void*)`) and `&mut raw` is valid.
        let rc = unsafe { posix_memalign_raw(&mut raw, align, len) };
        if rc != 0 || raw.is_null() {
            return Err(MemError::Os { op: "posix_memalign(4096)", source: std::io::Error::from_raw_os_error(rc) });
        }
        // SAFETY: `posix_memalign` succeeded and allocated `len` writable bytes at `raw`.
        unsafe {
            std::ptr::write_bytes(raw.cast::<u8>(), 0, len);
        }
        Ok(Self { ptr: raw.cast::<u8>(), len, align, dma_poisoned: AtomicBool::new(false) })
    }

    /// Alias of [`AlignedBuf::new`] (which always zero-initializes the buffer).
    pub fn new_zeroed(len: usize, align: usize) -> Result<Self, MemError> {
        Self::new(len, align)
    }

    /// Marks this buffer as potentially still targeted by unconfirmed in-flight kernel DMA
    /// (e.g. after a fatal `io_uring` ring error), causing [`Drop`] to intentionally leak the
    /// raw allocation rather than calling `free()` and triggering a UAF.
    pub fn mark_dma_poisoned(&self) {
        self.dma_poisoned.store(true, Ordering::Release);
    }

    /// Returns `true` if this buffer was marked poisoned by an unconfirmed in-flight DMA error.
    pub fn is_dma_poisoned(&self) -> bool {
        self.dma_poisoned.load(Ordering::Acquire)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn align(&self) -> usize {
        self.align
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self` exclusively owns `[self.ptr, +self.len)` initialized in `new`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive mutable access to `[self.ptr, +self.len)`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && !self.dma_poisoned.load(Ordering::Acquire) {
            // SAFETY: `self.ptr` came from `posix_memalign` and is freed once on drop
            // when no unconfirmed kernel DMA can still target it.
            unsafe { free_raw(self.ptr.cast::<c_void>()) };
        }
    }
}

/// 4096B-aligned host byte buffer for payloads `>= 4 KiB` (enabling zero-copy 16 MiB `O_DIRECT`
/// transfers in [`OdirectStreamWriter`] / [`OdirectStreamReader`]), backed by a compact `Vec<u8>`
/// for sub-page payloads (`< 4 KiB`) so tiny buffers never waste a 4 KiB page.
#[derive(Debug)]
pub struct PageAlignedBytes {
    storage: PageAlignedStorage,
    len: usize,
}

#[derive(Debug)]
enum PageAlignedStorage {
    Small(Vec<u8>),
    Aligned(AlignedBuf),
}

const PAGE_ALIGN_PREFAULT_THRESHOLD: usize = 4 * 1024 * 1024;

/// RAII wrapper around a freshly `posix_memalign`-allocated, uninitialized buffer.
///
/// Guarantees zero leaks on early error/panic AND prevents constructing `&mut [u8]` over
/// uninitialized memory before every byte is explicitly written.
struct UninitAlignedAlloc {
    ptr: *mut u8,
    len: usize,
    align: usize,
}

impl UninitAlignedAlloc {
    fn new(len: usize, align: usize, op: &'static str) -> Result<Self, MemError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `align` is a power of two >= 4096 (>= `sizeof(void*)`) and `&mut raw` is valid.
        let rc = unsafe { posix_memalign_raw(&mut raw, align, len) };
        if rc != 0 || raw.is_null() {
            return Err(MemError::Os { op, source: std::io::Error::from_raw_os_error(rc) });
        }
        Ok(Self { ptr: raw.cast::<u8>(), len, align })
    }

    fn as_uninit_slice_mut(&mut self, len: usize) -> &mut [MaybeUninit<u8>] {
        debug_assert!(len <= self.len);
        // SAFETY: `self.ptr` is an exclusively owned allocation of `self.len` bytes; constructing
        // `&mut [MaybeUninit<u8>]` does not require the bytes to be initialized.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<MaybeUninit<u8>>(), len) }
    }

    /// Converts this allocation into an initialized [`AlignedBuf`].
    ///
    /// # Safety
    /// Every byte in `[0..self.len)` MUST have been initialized before calling this method.
    unsafe fn assume_init(mut self) -> AlignedBuf {
        let ptr = self.ptr;
        let len = self.len;
        let align = self.align;
        self.ptr = std::ptr::null_mut();
        AlignedBuf { ptr, len, align, dma_poisoned: AtomicBool::new(false) }
    }
}

impl Drop for UninitAlignedAlloc {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `posix_memalign` and was not transferred via `assume_init`.
            unsafe { free_raw(self.ptr.cast::<c_void>()) };
        }
    }
}

impl PageAlignedBytes {
    /// Allocates `len` zero-initialized bytes, 4096B-aligned whenever `len >= 4096`.
    /// Parallelizes first-touch writable page faults for large slabs (`>= 4 MiB`).
    pub fn zeroed(len: usize) -> Result<Self, MemError> {
        let align = KEW_ALIGN_BYTES as usize;
        if len < align {
            return Ok(Self { storage: PageAlignedStorage::Small(vec![0u8; len]), len });
        }
        let alloc_len = align_up(len as u64, KEW_ALIGN_BYTES)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("PageAlignedBytes size overflow".into()))?;
        let mut alloc = UninitAlignedAlloc::new(alloc_len, align, "posix_memalign(PageAlignedBytes)")?;
        let uninit_slice = alloc.as_uninit_slice_mut(alloc_len);
        if alloc_len >= PAGE_ALIGN_PREFAULT_THRESHOLD {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(16)
                .min(alloc_len / (1024 * 1024));
            if threads > 1 {
                let chunk_len = ((alloc_len / threads) & !(align - 1)).max(align);
                std::thread::scope(|scope| {
                    for chunk in uninit_slice.chunks_mut(chunk_len) {
                        scope.spawn(move || {
                            // SAFETY: `chunk` exclusively owns `chunk.len()` writable bytes.
                            unsafe {
                                std::ptr::write_bytes(chunk.as_mut_ptr().cast::<u8>(), 0, chunk.len());
                            }
                        });
                    }
                });
            } else {
                // SAFETY: `uninit_slice` exclusively owns `alloc_len` writable bytes.
                unsafe {
                    std::ptr::write_bytes(uninit_slice.as_mut_ptr().cast::<u8>(), 0, alloc_len);
                }
            }
        } else {
            // SAFETY: `uninit_slice` exclusively owns `alloc_len` writable bytes.
            unsafe {
                std::ptr::write_bytes(uninit_slice.as_mut_ptr().cast::<u8>(), 0, alloc_len);
            }
        }
        // SAFETY: Every byte in `[0..alloc_len)` was zero-initialized above.
        let abuf = unsafe { alloc.assume_init() };
        Ok(Self { storage: PageAlignedStorage::Aligned(abuf), len })
    }

    /// Allocates a [`PageAlignedBytes`] copy of `src`.
    pub fn from_slice(src: &[u8]) -> Result<Self, MemError> {
        let mut out = Self::zeroed(src.len())?;
        out.as_mut_slice().copy_from_slice(src);
        Ok(out)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        match &self.storage {
            PageAlignedStorage::Small(v) => v.capacity(),
            PageAlignedStorage::Aligned(b) => b.len(),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.storage {
            PageAlignedStorage::Small(v) => &v[..self.len],
            PageAlignedStorage::Aligned(b) => &b.as_slice()[..self.len],
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.storage {
            PageAlignedStorage::Small(v) => &mut v[..self.len],
            PageAlignedStorage::Aligned(b) => &mut b.as_mut_slice()[..self.len],
        }
    }

    /// Shrinks the logical length in place without freeing the underlying allocation.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
            if let PageAlignedStorage::Small(v) = &mut self.storage {
                v.truncate(new_len);
            }
        }
    }

    /// Resizes the logical length, reusing existing capacity when `new_len <= self.capacity()`.
    pub fn resize_zeroed(&mut self, new_len: usize) -> Result<(), MemError> {
        if new_len <= self.len {
            self.truncate(new_len);
            return Ok(());
        }
        match &mut self.storage {
            PageAlignedStorage::Small(v) if new_len < KEW_ALIGN_BYTES as usize => {
                v.resize(new_len, 0);
                self.len = new_len;
                Ok(())
            }
            PageAlignedStorage::Aligned(b) if new_len <= b.len() => {
                b.as_mut_slice()[self.len..new_len].fill(0);
                self.len = new_len;
                Ok(())
            }
            _ => {
                let mut fresh = Self::zeroed(new_len)?;
                fresh.as_mut_slice()[..self.len].copy_from_slice(self.as_slice());
                *self = fresh;
                Ok(())
            }
        }
    }
}

impl Clone for PageAlignedBytes {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
            .unwrap_or_else(|_| Self { storage: PageAlignedStorage::Small(self.as_slice().to_vec()), len: self.len })
    }
}

impl PartialEq for PageAlignedBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for PageAlignedBytes {}

impl std::ops::Deref for PageAlignedBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for PageAlignedBytes {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for PageAlignedBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Vec<u8>> for PageAlignedBytes {
    fn from(v: Vec<u8>) -> Self {
        if v.len() < KEW_ALIGN_BYTES as usize {
            let len = v.len();
            Self { storage: PageAlignedStorage::Small(v), len }
        } else {
            Self::from_slice(&v).unwrap_or_else(|_| {
                let len = v.len();
                Self { storage: PageAlignedStorage::Small(v), len }
            })
        }
    }
}

/// File descriptor opened with `O_DIRECT` for page-cache-bypassing NVMe I/O.
pub struct DirectFile {
    fd: c_int,
    path: String,
}

impl DirectFile {
    pub fn open_readonly(path: &Path) -> Result<Self, MemError> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| MemError::InvalidArgument(format!("invalid path `{}`", path.display())))?;
        // SAFETY: `cpath` is a valid NUL-terminated path string.
        let fd = unsafe { open_file(cpath.as_ptr(), O_RDONLY | O_DIRECT, 0o600 as c_uint) };
        if fd < 0 {
            return Err(MemError::Os { op: "open(O_RDONLY|O_DIRECT)", source: std::io::Error::last_os_error() });
        }
        Ok(Self { fd, path: path.display().to_string() })
    }

    pub fn create_readwrite(path: &Path) -> Result<Self, MemError> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| MemError::InvalidArgument(format!("invalid path `{}`", path.display())))?;
        // SAFETY: `cpath` is a valid NUL-terminated path string and mode `0o600` is passed for `O_CREAT`.
        let fd = unsafe { open_file(cpath.as_ptr(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0o600 as c_uint) };
        if fd < 0 {
            return Err(MemError::Os {
                op: "open(O_CREAT|O_RDWR|O_TRUNC|O_DIRECT)",
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(Self { fd, path: path.display().to_string() })
    }

    pub fn raw_fd(&self) -> c_int {
        self.fd
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Returns the exact file byte length via `fstat` on the open descriptor.
    pub fn file_len(&self) -> Result<u64, MemError> {
        // SAFETY: `self.fd` is a valid open descriptor owned by `self`.
        unsafe { fd_file_len(self.fd) }
    }

    /// Truncates or extends the file to `size` bytes via `ftruncate(2)`.
    pub fn set_len(&self, size: u64) -> Result<(), MemError> {
        let len_i64 = i64::try_from(size)
            .map_err(|_| MemError::InvalidArgument(format!("DirectFile::set_len size {size} exceeds i64")))?;
        loop {
            // SAFETY: `self.fd` is a valid open writable descriptor owned by `self`.
            let rc = unsafe { ftruncate_fd(self.fd, len_i64) };
            if rc == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(MemError::Os { op: "ftruncate(DirectFile)", source: err });
        }
    }

    /// Flushes data and metadata to disk via `fsync(2)`.
    pub fn sync_all(&self) -> Result<(), MemError> {
        // SAFETY: `self.fd` is a valid open descriptor owned by `self`.
        let rc = unsafe { fsync_fd(self.fd) };
        if rc != 0 {
            return Err(MemError::Os { op: "fsync(DirectFile)", source: std::io::Error::last_os_error() });
        }
        Ok(())
    }
}

impl Drop for DirectFile {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: `self.fd` is an exclusively owned file descriptor opened by `DirectFile`.
            unsafe {
                let _ = close_fd(self.fd);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Raw Linux `io_uring` (LP64 ABI on x86_64 and aarch64)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
struct IoSqRingOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    ring_flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoCqRingOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqRingOffsets,
    cq_off: IoCqRingOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: i32,
    user_data: u64,
    pad: [u64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

struct IoUringBackend {
    ring_fd: c_int,
    sq_ring_ptr: *mut u8,
    sq_ring_sz: usize,
    cq_ring_ptr: *mut u8,
    cq_ring_sz: usize,
    sqes_ptr: *mut IoUringSqe,
    sqes_sz: usize,
    sq_off: IoSqRingOffsets,
    cq_off: IoCqRingOffsets,
    sq_entries: u32,
    poisoned: bool,
}

// SAFETY: `IoUringBackend` is protected by a `Mutex` inside `NvmeDirectEngine` and never
// shared concurrently across threads.
unsafe impl Send for IoUringBackend {}

impl IoUringBackend {
    fn new(queue_depth: u32) -> Result<Self, std::io::Error> {
        let mut params = IoUringParams::default();
        // SAFETY: `&mut params` points to a zero-initialized `IoUringParams` matching the Linux ABI.
        let fd = unsafe {
            io_uring_setup_raw(
                queue_depth.clamp(4, 256) as c_uint,
                (&mut params as *mut IoUringParams).cast::<c_void>(),
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let ring_fd = fd as c_int;

        let sq_ring_sz = params.sq_off.array as usize + params.sq_entries as usize * 4;
        let cq_ring_sz = params.cq_off.cqes as usize + params.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
        let sqes_sz = params.sq_entries as usize * std::mem::size_of::<IoUringSqe>();

        // SAFETY: Maps the SQ ring of the freshly created `io_uring` fd per kernel-returned sizes.
        let sq_ring = unsafe {
            mmap_raw(
                std::ptr::null_mut(),
                sq_ring_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ring == MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // SAFETY: Closes `ring_fd` on setup error.
            unsafe { close_fd(ring_fd) };
            return Err(err);
        }

        // SAFETY: Maps the CQ ring of the freshly created `io_uring` fd per kernel-returned sizes.
        let cq_ring = unsafe {
            mmap_raw(
                std::ptr::null_mut(),
                cq_ring_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_CQ_RING,
            )
        };
        if cq_ring == MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // SAFETY: Cleans up the SQ ring mapping and `ring_fd` on setup error.
            unsafe {
                munmap_raw(sq_ring, sq_ring_sz);
                close_fd(ring_fd);
            }
            return Err(err);
        }

        // SAFETY: Maps the SQE array of the freshly created `io_uring` fd per kernel-returned sizes.
        let sqes = unsafe {
            mmap_raw(
                std::ptr::null_mut(),
                sqes_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            )
        };
        if sqes == MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // SAFETY: Cleans up both ring mappings and `ring_fd` on setup error.
            unsafe {
                munmap_raw(cq_ring, cq_ring_sz);
                munmap_raw(sq_ring, sq_ring_sz);
                close_fd(ring_fd);
            }
            return Err(err);
        }

        Ok(Self {
            ring_fd,
            sq_ring_ptr: sq_ring.cast::<u8>(),
            sq_ring_sz,
            cq_ring_ptr: cq_ring.cast::<u8>(),
            cq_ring_sz,
            sqes_ptr: sqes.cast::<IoUringSqe>(),
            sqes_sz,
            sq_off: params.sq_off,
            cq_off: params.cq_off,
            sq_entries: params.sq_entries,
            poisoned: false,
        })
    }

    /// Drains all currently posted CQEs from userspace shared memory without entering the kernel.
    /// Returns `(reaped_count, first_cqe_err)`.
    ///
    /// # Safety
    /// Ring pointers must be valid and mapped for `&self`.
    unsafe fn drain_ready_cqes(
        &self,
        cq_head_ptr: *const AtomicU32,
        cq_tail_ptr: *const AtomicU32,
        cq_mask: u32,
        cqes: *const IoUringCqe,
        chunk: &[(u64, u64, usize)],
        file_len_opt: Option<u64>,
        first_err: &mut Option<MemError>,
    ) -> usize {
        // SAFETY: Caller guarantees CQ ring pointers and `cq_mask` are valid.
        unsafe {
            let mut head = (*cq_head_ptr).load(Ordering::Relaxed);
            let cq_tail = (*cq_tail_ptr).load(Ordering::Acquire);
            let mut reaped = 0usize;
            while head != cq_tail {
                let cqe = *cqes.add((head & cq_mask) as usize);
                head = head.wrapping_add(1);
                reaped += 1;
                if first_err.is_none() {
                    if cqe.res < 0 {
                        *first_err = Some(MemError::Os {
                            op: "io_uring cqe",
                            source: std::io::Error::from_raw_os_error(-cqe.res),
                        });
                    } else if let Some(&(file_off, _, req_len)) = chunk.get(cqe.user_data as usize) {
                        let expected = expected_io_len(file_off, req_len, file_len_opt);
                        if (cqe.res as usize) != expected {
                            *first_err = Some(MemError::InvalidArgument(format!(
                                "io_uring short I/O: expected {expected} B, got {} B",
                                cqe.res
                            )));
                        }
                    } else {
                        *first_err = Some(MemError::InvalidArgument(format!(
                            "io_uring cqe user_data {} out of bounds",
                            cqe.user_data
                        )));
                    }
                }
            }
            if reaped > 0 {
                (*cq_head_ptr).store(head, Ordering::Release);
            }
            reaped
        }
    }

    /// Submits a batch of `IORING_OP_READ` / `IORING_OP_WRITE` requests and reaps every submitted
    /// completion before returning (preventing UAF on caller buffers and stale CQEs).
    ///
    /// Retries transient `EAGAIN`/`EBUSY` regardless of `submitted_total` after draining ready
    /// CQEs. On fatal ring failure while completions remain in flight, executes a bounded
    /// userspace CQ-ring spin/backoff and poisons the backend if `completed < submitted_total`
    /// so callers never hang and never reuse a corrupted ring or free an in-flight temporary buffer.
    ///
    /// # Safety
    /// Every `(file_offset, mem_addr, len)` in `ops` must reference valid 4096B-aligned memory
    /// appropriate for `opcode` (`READ` = writable, `WRITE` = readable) and a valid `fd`.
    unsafe fn submit_and_wait(
        &mut self,
        fd: c_int,
        opcode: u8,
        ops: &[(u64, u64, usize)], // (file_offset, mem_addr, len)
        file_len_opt: Option<u64>,
    ) -> Result<(), MemError> {
        if self.poisoned {
            return Err(MemError::InvalidArgument(
                "io_uring backend is poisoned after fatal ring error with in-flight DMA".into(),
            ));
        }
        // Validate all lengths upfront before modifying ring state.
        for &(_, _, len) in ops {
            u32::try_from(len).map_err(|_| MemError::InvalidArgument("io_uring op len exceeds u32".into()))?;
        }

        // SAFETY: Ring pointers and offsets were returned by `SYS_io_uring_setup` and remain
        // mapped for `&mut self`'s lifetime; caller guarantees all I/O buffers in `ops` are valid.
        unsafe {
            let sq_tail_ptr = self.sq_ring_ptr.add(self.sq_off.tail as usize) as *const AtomicU32;
            let sq_mask = *(self.sq_ring_ptr.add(self.sq_off.ring_mask as usize) as *const u32);
            let sq_array = self.sq_ring_ptr.add(self.sq_off.array as usize) as *mut u32;

            let cq_head_ptr = self.cq_ring_ptr.add(self.cq_off.head as usize) as *const AtomicU32;
            let cq_tail_ptr = self.cq_ring_ptr.add(self.cq_off.tail as usize) as *const AtomicU32;
            let cq_mask = *(self.cq_ring_ptr.add(self.cq_off.ring_mask as usize) as *const u32);
            let cqes = self.cq_ring_ptr.add(self.cq_off.cqes as usize) as *const IoUringCqe;

            let max_batch = self.sq_entries as usize;
            for chunk in ops.chunks(max_batch) {
                let start_tail = (*sq_tail_ptr).load(Ordering::Relaxed);
                let mut tail = start_tail;
                for (i, &(file_off, addr, len)) in chunk.iter().enumerate() {
                    let idx = tail & sq_mask;
                    let sqe = self.sqes_ptr.add(idx as usize);
                    *sqe = IoUringSqe {
                        opcode,
                        flags: 0,
                        ioprio: 0,
                        fd,
                        off: file_off,
                        addr,
                        len: len as u32,
                        rw_flags: 0,
                        user_data: i as u64,
                        pad: [0; 3],
                    };
                    *sq_array.add(idx as usize) = idx;
                    tail = tail.wrapping_add(1);
                }
                (*sq_tail_ptr).store(tail, Ordering::Release);

                let total = chunk.len();
                let mut submitted_total = 0usize;
                let mut completed = 0usize;
                let mut submit_stopped = false;
                let mut eagain_retries = 0u32;
                let mut first_err: Option<MemError> = None;

                // Loop until all SQEs are submitted (or submission stops on error) AND every
                // submitted SQE's CQE has been reaped.
                while (!submit_stopped && submitted_total < total) || completed < submitted_total {
                    let submit_now = if submit_stopped { 0 } else { (total - submitted_total) as c_uint };
                    let target_complete = if submit_stopped { submitted_total } else { total };
                    let min_complete = target_complete.saturating_sub(completed) as c_uint;

                    let rc = io_uring_enter_raw(self.ring_fd, submit_now, min_complete, IORING_ENTER_GETEVENTS);
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        let raw_errno = err.raw_os_error();
                        // Retry transient EAGAIN/EBUSY regardless of `submitted_total` after draining
                        // any ready completions (bounded backoff avoids infinite spin on broken rings).
                        if matches!(raw_errno, Some(EAGAIN | EBUSY)) {
                            let reaped = self.drain_ready_cqes(
                                cq_head_ptr,
                                cq_tail_ptr,
                                cq_mask,
                                cqes,
                                chunk,
                                file_len_opt,
                                &mut first_err,
                            );
                            completed += reaped;
                            if reaped > 0 {
                                eagain_retries = 0;
                                if first_err.is_some() && !submit_stopped && submitted_total < total {
                                    submit_stopped = true;
                                    (*sq_tail_ptr)
                                        .store(start_tail.wrapping_add(submitted_total as u32), Ordering::Release);
                                }
                                continue;
                            }
                            if eagain_retries < MAX_EAGAIN_RETRIES {
                                eagain_retries += 1;
                                if eagain_retries <= 8 {
                                    std::thread::yield_now();
                                } else {
                                    std::thread::sleep(Duration::from_micros(50));
                                }
                                continue;
                            }
                        }

                        if first_err.is_none() {
                            first_err = Some(MemError::Os { op: "io_uring_enter", source: err });
                        }
                        if submit_now > 0 {
                            // Stop submitting further SQEs and roll back unconsumed SQ tail entries
                            // (safe because SQPOLL is not enabled), then keep reaping `submitted_total`.
                            submit_stopped = true;
                            (*sq_tail_ptr).store(start_tail.wrapping_add(submitted_total as u32), Ordering::Release);
                        } else {
                            // Fatal error while draining completions: perform a bounded userspace
                            // CQ-ring spin/backoff rather than hanging forever or immediately returning
                            // while DMA is in flight. If completions still do not arrive, poison the
                            // backend so callers retain temporary DMA buffers safely and never reuse
                            // the broken ring.
                            for iter in 0..FATAL_CQ_DRAIN_ITERS {
                                let reaped = self.drain_ready_cqes(
                                    cq_head_ptr,
                                    cq_tail_ptr,
                                    cq_mask,
                                    cqes,
                                    chunk,
                                    file_len_opt,
                                    &mut first_err,
                                );
                                completed += reaped;
                                if completed >= submitted_total {
                                    break;
                                }
                                if iter < 16 {
                                    std::hint::spin_loop();
                                } else {
                                    std::thread::sleep(Duration::from_micros(100));
                                }
                            }
                            if completed < submitted_total {
                                self.poisoned = true;
                            }
                            break;
                        }
                    } else if submit_now > 0 {
                        let just_submitted = rc as usize;
                        if just_submitted == 0 {
                            let reaped = self.drain_ready_cqes(
                                cq_head_ptr,
                                cq_tail_ptr,
                                cq_mask,
                                cqes,
                                chunk,
                                file_len_opt,
                                &mut first_err,
                            );
                            completed += reaped;
                            if reaped > 0 {
                                eagain_retries = 0;
                            } else if eagain_retries < MAX_EAGAIN_RETRIES {
                                eagain_retries += 1;
                                std::thread::yield_now();
                                continue;
                            } else {
                                if first_err.is_none() {
                                    first_err = Some(MemError::InvalidArgument(
                                        "io_uring_enter submitted 0 SQEs repeatedly with no completions".into(),
                                    ));
                                }
                                submit_stopped = true;
                                (*sq_tail_ptr)
                                    .store(start_tail.wrapping_add(submitted_total as u32), Ordering::Release);
                                if completed >= submitted_total {
                                    break;
                                }
                            }
                        } else {
                            submitted_total += just_submitted.min(total - submitted_total);
                            eagain_retries = 0;
                        }
                    }

                    // Always drain all ready CQEs and latch only the first error.
                    let reaped = self.drain_ready_cqes(
                        cq_head_ptr,
                        cq_tail_ptr,
                        cq_mask,
                        cqes,
                        chunk,
                        file_len_opt,
                        &mut first_err,
                    );
                    completed += reaped;
                    if reaped > 0 {
                        eagain_retries = 0;
                    } else if rc >= 0 && submit_now == 0 && completed < submitted_total {
                        // Guard against zero-progress infinite loop when `io_uring_enter(0, min, GETEVENTS)`
                        // returns `>= 0` without delivering any CQE.
                        if eagain_retries < MAX_EAGAIN_RETRIES {
                            eagain_retries += 1;
                            if eagain_retries <= 8 {
                                std::thread::yield_now();
                            } else {
                                std::thread::sleep(Duration::from_micros(50));
                            }
                            continue;
                        }
                        if first_err.is_none() {
                            first_err = Some(MemError::Os {
                                op: "io_uring_enter(zero_progress)",
                                source: std::io::Error::new(
                                    std::io::ErrorKind::TimedOut,
                                    "io_uring_enter returned without submitting or reaping any completions",
                                ),
                            });
                        }
                        for iter in 0..FATAL_CQ_DRAIN_ITERS {
                            let drained = self.drain_ready_cqes(
                                cq_head_ptr,
                                cq_tail_ptr,
                                cq_mask,
                                cqes,
                                chunk,
                                file_len_opt,
                                &mut first_err,
                            );
                            completed += drained;
                            if completed >= submitted_total {
                                break;
                            }
                            if iter < 16 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::sleep(Duration::from_micros(100));
                            }
                        }
                        if completed < submitted_total {
                            self.poisoned = true;
                        }
                        break;
                    }

                    // If a CQE failed while unsubmitted SQEs remain, stop submitting the rest
                    // and roll back unconsumed SQ entries while continuing to reap in-flight ops.
                    if first_err.is_some() && !submit_stopped && submitted_total < total {
                        submit_stopped = true;
                        (*sq_tail_ptr).store(start_tail.wrapping_add(submitted_total as u32), Ordering::Release);
                    }
                }

                if let Some(err) = first_err {
                    return Err(err);
                }
            }
            Ok(())
        }
    }
}

impl Drop for IoUringBackend {
    fn drop(&mut self) {
        // SAFETY: Unmaps the three `io_uring` regions and closes `ring_fd` once on drop.
        unsafe {
            let _ = munmap_raw(self.sqes_ptr.cast::<c_void>(), self.sqes_sz);
            let _ = munmap_raw(self.cq_ring_ptr.cast::<c_void>(), self.cq_ring_sz);
            let _ = munmap_raw(self.sq_ring_ptr.cast::<c_void>(), self.sq_ring_sz);
            let _ = close_fd(self.ring_fd);
        }
    }
}

// ---------------------------------------------------------------------------
// Raw Linux AIO fallback (`SYS_io_setup` / `SYS_io_submit` / `SYS_io_getevents`)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinuxIocb {
    aio_data: u64,
    aio_key: u32,
    aio_rw_flags: i32,
    aio_lio_opcode: u16,
    aio_reqprio: i16,
    aio_fildes: u32,
    aio_buf: u64,
    aio_nbytes: u64,
    aio_offset: i64,
    aio_reserved2: u64,
    aio_flags: u32,
    aio_resfd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinuxIoEvent {
    data: u64,
    obj: u64,
    res: i64,
    res2: i64,
}

struct LinuxAioBackend {
    ctx_id: c_ulong,
    max_events: usize,
    queue_depth: u32,
    poisoned: bool,
}

impl LinuxAioBackend {
    fn new(queue_depth: u32) -> Result<Self, std::io::Error> {
        let mut ctx_id: c_ulong = 0;
        let depth = queue_depth.clamp(4, 256);
        // SAFETY: `&mut ctx_id` is valid zeroed writable storage for `SYS_io_setup`.
        let rc = unsafe { io_setup_raw(depth as c_uint, &mut ctx_id as *mut c_ulong) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { ctx_id, max_events: depth as usize, queue_depth: depth, poisoned: false })
    }

    /// Synchronously drains and destroys `self.ctx_id` via `SYS_io_destroy` (Linux guarantees
    /// all in-flight AIO DMA finishes before `io_destroy` returns), then attempts to re-create
    /// a clean context (marking `self.poisoned = true` if re-init fails).
    fn destroy_and_reinit(&mut self) {
        if !self.poisoned && self.ctx_id != 0 {
            // SAFETY: `self.ctx_id` is owned by `self`; `SYS_io_destroy` waits synchronously
            // for every in-flight AIO request on this context to complete before returning.
            unsafe {
                let _ = io_destroy_raw(self.ctx_id);
            }
        }
        self.ctx_id = 0;
        self.poisoned = true;
        let mut new_ctx: c_ulong = 0;
        // SAFETY: `&mut new_ctx` is zero-initialized writable storage for `SYS_io_setup`.
        if unsafe { io_setup_raw(self.queue_depth as c_uint, &mut new_ctx as *mut c_ulong) } == 0 {
            self.ctx_id = new_ctx;
            self.poisoned = false;
        }
    }

    /// Submits a batch of Linux AIO requests and ALWAYS reaps (or synchronously `io_destroy`s)
    /// every submitted completion before returning or dropping caller buffers.
    ///
    /// # Safety
    /// Every `(file_off, addr, len)` in `ops` must reference valid 4096B-aligned memory for `opcode`.
    unsafe fn submit_and_wait(
        &mut self,
        fd: c_int,
        opcode: u16,
        ops: &[(u64, u64, usize)],
        file_len_opt: Option<u64>,
    ) -> Result<(), MemError> {
        if self.poisoned {
            self.destroy_and_reinit();
            if self.poisoned {
                return Err(MemError::InvalidArgument(
                    "linux aio backend is poisoned and context re-initialization failed".into(),
                ));
            }
        }
        for &(file_off, _, _) in ops {
            i64::try_from(file_off)
                .map_err(|_| MemError::InvalidArgument("linux aio file_offset exceeds i64".into()))?;
        }

        for chunk in ops.chunks(self.max_events) {
            let mut iocbs: Vec<LinuxIocb> = chunk
                .iter()
                .enumerate()
                .map(|(i, &(file_off, addr, len))| LinuxIocb {
                    aio_data: i as u64,
                    aio_lio_opcode: opcode,
                    aio_fildes: fd as u32,
                    aio_buf: addr,
                    aio_nbytes: len as u64,
                    aio_offset: file_off as i64,
                    ..Default::default()
                })
                .collect();
            let mut ptrs: Vec<*mut c_void> = iocbs.iter_mut().map(|c| (c as *mut LinuxIocb).cast::<c_void>()).collect();
            let mut events = vec![LinuxIoEvent::default(); ptrs.len()];

            let mut submitted_total = 0usize;
            let mut done = 0usize;
            let mut submit_stopped = false;
            let mut eagain_retries = 0u32;
            let mut first_err: Option<MemError> = None;

            while (!submit_stopped && submitted_total < ptrs.len()) || done < submitted_total {
                let mut need_reap_for_eagain = false;
                if !submit_stopped && submitted_total < ptrs.len() {
                    let remaining = ptrs.len() - submitted_total;
                    // SAFETY: `&mut ptrs[submitted_total..]` points into live `iocbs` and caller
                    // guarantees all referenced I/O buffers remain valid until reaped or destroyed below.
                    let rc = unsafe {
                        io_submit_raw(self.ctx_id, remaining as c_long, ptrs.as_mut_ptr().add(submitted_total))
                    };
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        if matches!(err.raw_os_error(), Some(EAGAIN | EBUSY)) {
                            if done < submitted_total {
                                need_reap_for_eagain = true;
                            } else if eagain_retries < MAX_EAGAIN_RETRIES {
                                eagain_retries += 1;
                                if eagain_retries <= 8 {
                                    std::thread::yield_now();
                                } else {
                                    std::thread::sleep(Duration::from_micros(50));
                                }
                                continue;
                            } else {
                                if first_err.is_none() {
                                    first_err = Some(MemError::Os { op: "SYS_io_submit", source: err });
                                }
                                submit_stopped = true;
                            }
                        } else {
                            if first_err.is_none() {
                                first_err = Some(MemError::Os { op: "SYS_io_submit", source: err });
                            }
                            submit_stopped = true;
                        }
                    } else if rc == 0 {
                        if first_err.is_none() {
                            first_err = Some(MemError::InvalidArgument("SYS_io_submit returned 0".into()));
                        }
                        submit_stopped = true;
                    } else {
                        submitted_total += (rc as usize).min(remaining);
                        eagain_retries = 0;
                    }
                }

                if done < submitted_total && (submit_stopped || submitted_total == ptrs.len() || need_reap_for_eagain) {
                    let in_flight = submitted_total - done;
                    let min_nr = if need_reap_for_eagain { 1 } else { in_flight };
                    // SAFETY: `events` has length `ptrs.len() >= submitted_total`; `[done..submitted_total)` is writable.
                    let got = unsafe {
                        io_getevents_raw(
                            self.ctx_id,
                            min_nr as c_long,
                            in_flight as c_long,
                            events.as_mut_ptr().add(done).cast::<c_void>(),
                            std::ptr::null(),
                        )
                    };
                    if got < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        if matches!(err.raw_os_error(), Some(EAGAIN | EBUSY)) && eagain_retries < MAX_EAGAIN_RETRIES {
                            eagain_retries += 1;
                            if eagain_retries <= 8 {
                                std::thread::yield_now();
                            } else {
                                std::thread::sleep(Duration::from_micros(50));
                            }
                            continue;
                        }
                        if first_err.is_none() {
                            first_err = Some(MemError::Os { op: "SYS_io_getevents", source: err });
                        }
                        // Fatal error while AIO requests remain in flight: call `io_destroy`
                        // synchronously BEFORE returning so kernel DMA finishes prior to freeing buffers.
                        self.destroy_and_reinit();
                        return Err(first_err.expect("latched above"));
                    }
                    if got == 0 {
                        if first_err.is_none() {
                            first_err = Some(MemError::InvalidArgument(
                                "SYS_io_getevents returned 0 before draining all ops".into(),
                            ));
                        }
                        self.destroy_and_reinit();
                        return Err(first_err.expect("latched above"));
                    }
                    done += (got as usize).min(in_flight);
                    eagain_retries = 0;
                }
            }

            for ev in &events[..done] {
                if first_err.is_none() {
                    if ev.res < 0 {
                        first_err = Some(MemError::Os {
                            op: "linux aio event",
                            source: std::io::Error::from_raw_os_error((-ev.res) as i32),
                        });
                    } else if let Some(&(file_off, _, req_len)) = chunk.get(ev.data as usize) {
                        let expected = expected_io_len(file_off, req_len, file_len_opt);
                        if (ev.res as usize) != expected {
                            first_err = Some(MemError::InvalidArgument(format!(
                                "linux aio short I/O: expected {expected} B, got {} B",
                                ev.res
                            )));
                        }
                    } else {
                        first_err =
                            Some(MemError::InvalidArgument(format!("linux aio event data {} out of bounds", ev.data)));
                    }
                }
            }

            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(())
    }
}

impl Drop for LinuxAioBackend {
    fn drop(&mut self) {
        if !self.poisoned && self.ctx_id != 0 {
            // SAFETY: Destroys the live AIO context created by `SYS_io_setup` once on drop.
            unsafe {
                let _ = io_destroy_raw(self.ctx_id);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public `NvmeDirectEngine`
// ---------------------------------------------------------------------------

enum EngineImpl {
    IoUring(IoUringBackend),
    Aio(LinuxAioBackend),
    Pread,
}

struct EngineState {
    backend: EngineImpl,
    ops_scratch: Vec<(u64, u64, usize)>,
}

/// Reusable high-water-mark scratch buffers for [`NvmeDirectEngine::gather_fixed`] eliminating
/// steady-state heap allocations and per-dispatch `AlignedBuf` zero-fill churn.
#[derive(Default)]
struct GatherScratch {
    stage: Option<AlignedBuf>,
    sectors: Vec<u64>,
    reqs: Vec<(u64, usize, usize)>,
    fast_seen: Vec<(u64, usize)>,
    dup_copies: Vec<(usize, usize)>,
    seg_pieces: Vec<(usize, u64, usize, usize)>,
    seg_sectors: Vec<(usize, u64)>,
}

/// High-throughput 4096B-aligned `O_DIRECT` NVMe I/O engine with automatic
/// `io_uring` -> `SYS_io_setup` Linux AIO -> `pread`/`pwrite` fallback.
pub struct NvmeDirectEngine {
    align_bytes: u64,
    active_kind: IoEngine,
    inner: std::sync::Mutex<EngineState>,
    gather_scratch: std::sync::Mutex<GatherScratch>,
}

impl NvmeDirectEngine {
    pub fn new(pref: IoEngine, queue_depth: u32, align_bytes: u64) -> Result<Self, MemError> {
        let align_bytes = align_bytes.max(KEW_ALIGN_BYTES);
        if !align_bytes.is_power_of_two() || align_bytes % KEW_ALIGN_BYTES != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: align_bytes });
        }

        let (active_kind, backend) = match pref {
            IoEngine::IoUring => {
                let ring =
                    IoUringBackend::new(queue_depth).map_err(|source| MemError::Os { op: "io_uring_setup", source })?;
                (IoEngine::IoUring, EngineImpl::IoUring(ring))
            }
            IoEngine::Aio => {
                let aio =
                    LinuxAioBackend::new(queue_depth).map_err(|source| MemError::Os { op: "SYS_io_setup", source })?;
                (IoEngine::Aio, EngineImpl::Aio(aio))
            }
            IoEngine::Pread => (IoEngine::Pread, EngineImpl::Pread),
            IoEngine::Auto => {
                if let Ok(ring) = IoUringBackend::new(queue_depth) {
                    (IoEngine::IoUring, EngineImpl::IoUring(ring))
                } else if let Ok(aio) = LinuxAioBackend::new(queue_depth) {
                    (IoEngine::Aio, EngineImpl::Aio(aio))
                } else {
                    (IoEngine::Pread, EngineImpl::Pread)
                }
            }
        };

        Ok(Self {
            align_bytes,
            active_kind,
            inner: std::sync::Mutex::new(EngineState { backend, ops_scratch: Vec::new() }),
            gather_scratch: std::sync::Mutex::new(GatherScratch::default()),
        })
    }

    pub fn active_engine(&self) -> IoEngine {
        self.active_kind
    }

    pub fn align_bytes(&self) -> u64 {
        self.align_bytes
    }

    /// Returns `true` if the underlying async I/O ring was poisoned after an unrecoverable
    /// error with in-flight kernel DMA.
    pub fn is_poisoned(&self) -> bool {
        let Ok(guard) = self.inner.lock() else {
            return true;
        };
        match &guard.backend {
            EngineImpl::IoUring(r) => r.poisoned,
            EngineImpl::Aio(a) => a.poisoned,
            EngineImpl::Pread => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn gather_scratch_stage_ptr(&self) -> Option<usize> {
        self.gather_scratch.lock().ok().and_then(|g| g.stage.as_ref().map(|b| b.as_ptr() as usize))
    }

    fn aligned_io_chunk_bytes(&self) -> Result<usize, MemError> {
        let aligned = align_up(RAW_IO_BASE_CHUNK_BYTES, self.align_bytes)
            .ok_or_else(|| MemError::InvalidArgument("O_DIRECT chunk size overflow".into()))?;
        usize::try_from(aligned).map_err(|_| MemError::InvalidArgument("O_DIRECT chunk size exceeds usize".into()))
    }

    fn check_alignment(&self, file_offset: u64, addr: usize, len: usize) -> Result<(), MemError> {
        let al = self.align_bytes;
        if file_offset % al != 0 || (addr as u64) % al != 0 || (len as u64) % al != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: al });
        }
        Ok(())
    }

    /// Reads 4096B-aligned bytes directly from `file` into `dst` (bypassing Linux Page Cache).
    pub fn read_at(&self, file: &DirectFile, file_offset: u64, dst: &mut AlignedBuf) -> Result<(), MemError> {
        // SAFETY: `dst` is an owned `AlignedBuf` aligned to >= 4096B with length `dst.len()`.
        let res = unsafe { self.read_raw_aligned(file, file_offset, dst.as_mut_ptr(), dst.len()) };
        if res.is_err() && self.is_poisoned() {
            dst.mark_dma_poisoned();
        }
        res
    }

    /// Writes 4096B-aligned bytes directly from `src` into `file` (bypassing Linux Page Cache).
    pub fn write_at(&self, file: &DirectFile, file_offset: u64, src: &AlignedBuf) -> Result<(), MemError> {
        // SAFETY: `src` is an owned `AlignedBuf` aligned to >= 4096B with length `src.len()`.
        let res = unsafe { self.write_raw_aligned(file, file_offset, src.as_ptr(), src.len()) };
        if res.is_err() && self.is_poisoned() {
            src.mark_dma_poisoned();
        }
        res
    }

    /// Zero-copy `O_DIRECT` read directly into any 4096B-aligned memory pointer
    /// (e.g. a page-aligned `HostPinnedRegion` before `cuMemHostRegister_v2`).
    ///
    /// # Safety
    /// `[dst, dst + len)` must be valid writable memory aligned to `self.align_bytes()`.
    pub unsafe fn read_raw_aligned(
        &self,
        file: &DirectFile,
        file_offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        self.check_alignment(file_offset, dst as usize, len)?;
        // SAFETY: Alignment verified above and caller guarantees `[dst, dst + len)` is writable.
        unsafe { self.read_batch_addrs(file, &[(file_offset, dst as usize, len)]) }
    }

    /// Zero-copy `O_DIRECT` write from any 4096B-aligned memory pointer.
    ///
    /// # Safety
    /// `[src, src + len)` must be valid readable memory aligned to `self.align_bytes()`.
    pub unsafe fn write_raw_aligned(
        &self,
        file: &DirectFile,
        file_offset: u64,
        src: *const u8,
        len: usize,
    ) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        self.check_alignment(file_offset, src as usize, len)?;
        // SAFETY: Alignment verified above and caller guarantees `[src, src + len)` is readable.
        unsafe { self.exec_chunked_addrs(file.raw_fd(), true, &[(file_offset, src as usize, len)], None) }
    }

    /// Submits a batch of 4096B-aligned `O_DIRECT` reads (`(file_offset, dst_ptr, len)`).
    ///
    /// # Safety
    /// Every `(dst_ptr, len)` buffer must be valid, writable, non-overlapping, and 4096B-aligned.
    pub unsafe fn read_batch(&self, file: &DirectFile, reqs: &[(u64, *mut u8, usize)]) -> Result<(), MemError> {
        let chunk = self.aligned_io_chunk_bytes()?;
        let mut guard =
            self.inner.lock().map_err(|_| MemError::InvalidArgument("nvme engine mutex poisoned".into()))?;
        let EngineState { backend, ops_scratch } = &mut *guard;
        ops_scratch.clear();
        for &(foff, ptr, len) in reqs {
            if len == 0 {
                continue;
            }
            self.check_alignment(foff, ptr as usize, len)?;
            let mut off = 0usize;
            while off < len {
                let take = (len - off).min(chunk);
                let cur_file_off = foff
                    .checked_add(off as u64)
                    .ok_or_else(|| MemError::InvalidArgument("O_DIRECT batch file offset overflow".into()))?;
                // SAFETY: `off < len` stays within caller's `[ptr, ptr + len)` buffer.
                let chunk_ptr = unsafe { ptr.add(off) } as u64;
                ops_scratch.push((cur_file_off, chunk_ptr, take));
                off += take;
            }
        }
        if ops_scratch.is_empty() {
            return Ok(());
        }
        // SAFETY: Alignment verified above and caller guarantees all buffers are valid & disjoint.
        unsafe { Self::exec_backend(backend, file.raw_fd(), false, ops_scratch, None) }
    }

    /// Submits a batch of 4096B-aligned `O_DIRECT` writes (`(file_offset, src_ptr, len)`).
    ///
    /// # Safety
    /// Every `(src_ptr, len)` buffer must be valid, readable, and 4096B-aligned for the
    /// duration of the transfer.
    pub unsafe fn write_batch(&self, file: &DirectFile, reqs: &[(u64, *const u8, usize)]) -> Result<(), MemError> {
        let chunk = self.aligned_io_chunk_bytes()?;
        let mut guard =
            self.inner.lock().map_err(|_| MemError::InvalidArgument("nvme engine mutex poisoned".into()))?;
        let EngineState { backend, ops_scratch } = &mut *guard;
        ops_scratch.clear();
        for &(foff, ptr, len) in reqs {
            if len == 0 {
                continue;
            }
            self.check_alignment(foff, ptr as usize, len)?;
            let mut off = 0usize;
            while off < len {
                let take = (len - off).min(chunk);
                let cur_file_off = foff
                    .checked_add(off as u64)
                    .ok_or_else(|| MemError::InvalidArgument("O_DIRECT write batch file offset overflow".into()))?;
                // SAFETY: `off < len` stays within caller's `[ptr, ptr + len)` buffer.
                let chunk_ptr = unsafe { ptr.add(off) } as u64;
                ops_scratch.push((cur_file_off, chunk_ptr, take));
                off += take;
            }
        }
        if ops_scratch.is_empty() {
            return Ok(());
        }
        // SAFETY: Alignment verified above and caller guarantees all buffers are valid & readable.
        unsafe { Self::exec_backend(backend, file.raw_fd(), true, ops_scratch, None) }
    }

    /// Internal zero-allocation batch read helper accepting integer addresses (avoids allocating
    /// temporary `Vec`s in `gather_fixed`).
    ///
    /// # Safety
    /// Every `(addr, len)` in `reqs` must point to valid, writable, disjoint, `align_bytes`-aligned memory.
    unsafe fn read_batch_addrs(&self, file: &DirectFile, reqs: &[(u64, usize, usize)]) -> Result<(), MemError> {
        // SAFETY: Caller upholds buffer validity and alignment invariants for read operations.
        unsafe { self.exec_chunked_addrs(file.raw_fd(), false, reqs, None) }
    }

    /// Like [`Self::read_batch_addrs`], clamping expected read length on the final EOF-straddling
    /// sector when reading unpadded files (e.g. raw `.safetensors` shards) of length `file_len`.
    ///
    /// # Safety
    /// Every `(addr, len)` in `reqs` must point to valid, writable, disjoint, `align_bytes`-aligned memory.
    unsafe fn read_batch_addrs_bounded(
        &self,
        file: &DirectFile,
        file_len: u64,
        reqs: &[(u64, usize, usize)],
    ) -> Result<(), MemError> {
        // SAFETY: Caller upholds buffer validity and alignment invariants for read operations.
        unsafe { self.exec_chunked_addrs(file.raw_fd(), false, reqs, Some(file_len)) }
    }

    unsafe fn exec_chunked_addrs(
        &self,
        fd: c_int,
        is_write: bool,
        reqs: &[(u64, usize, usize)],
        file_len_opt: Option<u64>,
    ) -> Result<(), MemError> {
        let chunk = self.aligned_io_chunk_bytes()?;
        let mut guard =
            self.inner.lock().map_err(|_| MemError::InvalidArgument("nvme engine mutex poisoned".into()))?;
        let EngineState { backend, ops_scratch } = &mut *guard;
        ops_scratch.clear();
        for &(foff, addr, len) in reqs {
            if len == 0 {
                continue;
            }
            self.check_alignment(foff, addr, len)?;
            let mut off = 0usize;
            while off < len {
                let take = (len - off).min(chunk);
                let cur_file_off = foff
                    .checked_add(off as u64)
                    .ok_or_else(|| MemError::InvalidArgument("O_DIRECT batch file offset overflow".into()))?;
                if let Some(flen) = file_len_opt {
                    if cur_file_off >= flen {
                        return Err(MemError::InvalidArgument(format!(
                            "O_DIRECT read offset {cur_file_off} reaches or exceeds file length {flen}"
                        )));
                    }
                }
                let chunk_addr = addr
                    .checked_add(off)
                    .ok_or_else(|| MemError::InvalidArgument("O_DIRECT buffer address overflow".into()))?
                    as u64;
                ops_scratch.push((cur_file_off, chunk_addr, take));
                off += take;
            }
        }
        if ops_scratch.is_empty() {
            return Ok(());
        }
        // SAFETY: Alignment verified above and caller guarantees all buffers match `is_write` and are valid.
        unsafe { Self::exec_backend(backend, fd, is_write, ops_scratch, if is_write { None } else { file_len_opt }) }
    }

    unsafe fn exec_backend(
        backend: &mut EngineImpl,
        fd: c_int,
        is_write: bool,
        ops: &[(u64, u64, usize)],
        file_len_opt: Option<u64>,
    ) -> Result<(), MemError> {
        match backend {
            EngineImpl::IoUring(ring) => {
                let opcode = if is_write { IORING_OP_WRITE } else { IORING_OP_READ };
                // SAFETY: Caller guarantees `fd` and all `ops` buffers match `is_write` and alignment.
                unsafe { ring.submit_and_wait(fd, opcode, ops, file_len_opt) }
            }
            EngineImpl::Aio(aio) => {
                let opcode = if is_write { IOCB_CMD_PWRITE } else { IOCB_CMD_PREAD };
                // SAFETY: Caller guarantees `fd` and all `ops` buffers match `is_write` and alignment.
                unsafe { aio.submit_and_wait(fd, opcode, ops, file_len_opt) }
            }
            EngineImpl::Pread => {
                for &(file_off, addr, len) in ops {
                    let off_i64 = i64::try_from(file_off)
                        .map_err(|_| MemError::InvalidArgument("O_DIRECT pread/pwrite offset exceeds i64".into()))?;
                    let rc = loop {
                        // SAFETY: Caller guarantees `[addr, addr + len)` is valid for `pread`/`pwrite`.
                        let r = unsafe {
                            if is_write {
                                pwrite_fd(fd, addr as *const c_void, len, off_i64)
                            } else {
                                pread_fd(fd, addr as *mut c_void, len, off_i64)
                            }
                        };
                        if r < 0 {
                            let err = std::io::Error::last_os_error();
                            if err.kind() == std::io::ErrorKind::Interrupted {
                                continue;
                            }
                            return Err(MemError::Os {
                                op: if is_write { "pwrite(O_DIRECT)" } else { "pread(O_DIRECT)" },
                                source: err,
                            });
                        }
                        break r;
                    };
                    let expected = expected_io_len(file_off, len, file_len_opt);
                    if (rc as usize) != expected {
                        return Err(MemError::InvalidArgument(format!(
                            "short O_DIRECT I/O: expected {expected} B, got {rc} B"
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    /// Gathers `byte_offsets.len()` rows of `row_bytes` each from an [`NvmeBacking`] into
    /// `dst_host_ptr` using 4096B-aligned `O_DIRECT` (`io_uring` / AIO / `pread`).
    ///
    /// - Reuses high-water-mark internal scratch storage for zero steady-state allocations and
    ///   zero per-dispatch `AlignedBuf` zero-fills.
    /// - Deduplicates overlapping NVMe sectors so each unique sector is read once.
    /// - Fast-paths direct zero-copy `read_batch` into `dst_host_ptr` when every row and
    ///   destination address is already `align`-aligned.
    /// - Cooperatively checks `cancel` before planning and before I/O submission (for
    ///   speculative `worker.cancelable: true` NVMe prefetch).
    ///
    /// # Safety
    /// `[dst_host_ptr, dst_host_ptr + byte_offsets.len() * row_bytes)` must be valid writable memory.
    pub unsafe fn gather_fixed(
        &self,
        backing: &NvmeBacking,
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
        if byte_offsets.is_empty() || row_bytes == 0 {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: false,
            });
        }

        // Validate total destination byte extent before any pointer arithmetic.
        byte_offsets
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed destination byte extent overflow".into()))?;

        let align = self.align_bytes.max(backing.align_bytes).max(KEW_ALIGN_BYTES);
        // Fail closed if engine alignment exceeds backing's base_offset/disk_bytes alignment
        // (prevents aligning `first_sec` below `base_offset` or reading past `disk_bytes`).
        if !align.is_power_of_two() || backing.base_offset % align != 0 || backing.disk_bytes % align != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
        }
        let align_usize =
            usize::try_from(align).map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align })?;
        let row_u64 = row_bytes as u64;
        let backing_disk_end = backing
            .base_offset
            .checked_add(backing.disk_bytes)
            .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed backing extent overflow".into()))?;

        // Validate every requested row falls within logical_bytes and file offsets do not overflow.
        for (i, &rel_off) in byte_offsets.iter().enumerate() {
            let end = rel_off
                .checked_add(row_u64)
                .ok_or_else(|| MemError::InvalidArgument(format!("nvme_gather_fixed offset[{i}] overflow")))?;
            if end > backing.logical_bytes {
                return Err(MemError::InvalidArgument(format!(
                    "nvme_gather_fixed req[{i}] [{rel_off}, {end}) exceeds logical_bytes ({})",
                    backing.logical_bytes
                )));
            }
            backing
                .base_offset
                .checked_add(end)
                .ok_or_else(|| MemError::InvalidArgument(format!("nvme_gather_fixed file offset[{i}] overflow")))?;
        }

        let mut scratch = self
            .gather_scratch
            .lock()
            .map_err(|_| MemError::InvalidArgument("nvme gather scratch mutex poisoned".into()))?;

        // Fast zero-copy path: `align`-aligned rows directly into `align`-aligned dst.
        if row_u64 % align == 0 && (dst_host_ptr as u64) % align == 0 && byte_offsets.iter().all(|&o| o % align == 0) {
            scratch.fast_seen.clear();
            scratch.reqs.clear();
            scratch.dup_copies.clear();
            for (i, &rel_off) in byte_offsets.iter().enumerate() {
                scratch.fast_seen.push((rel_off, i));
            }
            // Sort by `(rel_off, first_req_idx)` in-place so duplicates cluster with 0 heap allocs.
            scratch.fast_seen.sort_unstable();
            let mut idx = 0usize;
            while idx < scratch.fast_seen.len() {
                let (rel_off, first_i) = scratch.fast_seen[idx];
                let dst_off = first_i
                    .checked_mul(row_bytes)
                    .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed dst offset overflow".into()))?;
                let abs_off = backing
                    .base_offset
                    .checked_add(rel_off)
                    .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed file offset overflow".into()))?;
                // SAFETY: `dst_off < byte_offsets.len() * row_bytes` stays within caller's `dst_host_ptr`.
                let dst_slot = unsafe { dst_host_ptr.add(dst_off) } as usize;
                scratch.reqs.push((abs_off, dst_slot, row_bytes));
                idx += 1;
                while idx < scratch.fast_seen.len() && scratch.fast_seen[idx].0 == rel_off {
                    let dup_i = scratch.fast_seen[idx].1;
                    scratch.dup_copies.push((first_i, dup_i));
                    idx += 1;
                }
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Ok(NvmeGatherStats {
                    rows_requested: byte_offsets.len(),
                    unique_sectors_read: 0,
                    bytes_read_odirect: 0,
                    cancelled: true,
                });
            }
            // SAFETY: Every destination slot in `scratch.reqs` is distinct, `align`-aligned, and in bounds.
            unsafe { self.read_batch_addrs(backing.file(), &scratch.reqs)? };
            for &(src_i, dst_i) in &scratch.dup_copies {
                let src_off = src_i
                    .checked_mul(row_bytes)
                    .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed dup src offset overflow".into()))?;
                let dst_off = dst_i
                    .checked_mul(row_bytes)
                    .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed dup dst offset overflow".into()))?;
                // SAFETY: `src_i != dst_i` so row slices inside `dst_host_ptr` are non-overlapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(dst_host_ptr.add(src_off), dst_host_ptr.add(dst_off), row_bytes);
                }
            }
            let bytes_read = (scratch.reqs.len() as u64).saturating_mul(row_u64);
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: (bytes_read / align) as usize,
                bytes_read_odirect: bytes_read,
                cancelled: false,
            });
        }

        // General sector-deduplicated O_DIRECT path (handles sub-sector rows as well as rows
        // straddling sector boundaries) using reusable `Vec`s + high-water-mark `AlignedBuf`.
        scratch.sectors.clear();
        for &rel_off in byte_offsets {
            let abs_start = backing
                .base_offset
                .checked_add(rel_off)
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed file start overflow".into()))?;
            let abs_end = abs_start
                .checked_add(row_u64)
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed file end overflow".into()))?;
            let first_sec = (abs_start / align) * align;
            let last_sec = ((abs_end - 1) / align) * align;
            if first_sec < backing.base_offset || last_sec.checked_add(align).is_none_or(|end| end > backing_disk_end) {
                return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
            }
            let mut sec = first_sec;
            while sec <= last_sec {
                scratch.sectors.push(sec);
                match sec.checked_add(align) {
                    Some(next) => sec = next,
                    None => break,
                }
            }
        }
        // Sort + dedup in ascending LBA order so contiguous sectors coalesce into fewer SQEs.
        scratch.sectors.sort_unstable();
        scratch.sectors.dedup();
        let unique_sector_count = scratch.sectors.len();

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: true,
            });
        }

        let total_stage_bytes = unique_sector_count
            .checked_mul(align_usize)
            .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed staging buffer size overflow".into()))?;

        // Grow reusable high-water-mark AlignedBuf ONLY when needed (0 allocs & 0 memsets in steady state).
        let needs_realloc =
            scratch.stage.as_ref().is_none_or(|b| b.len() < total_stage_bytes || b.align() < align_usize);
        if needs_realloc {
            let prev_len = scratch.stage.as_ref().map_or(0, AlignedBuf::len);
            let target_len = align_up(total_stage_bytes.max(prev_len) as u64, align)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed staging size overflow".into()))?;
            scratch.stage = Some(AlignedBuf::new(target_len, align_usize)?);
        }
        let stage_ptr = scratch.stage.as_mut().expect("stage ensured above").as_mut_ptr();

        // Coalesce contiguous runs of unique sectors (up to max(1 MiB, align)) into fewer SQEs.
        let max_coalesce = align_usize.max(1024 * 1024);
        scratch.reqs.clear();
        let mut i = 0usize;
        while i < unique_sector_count {
            let run_start_sec = scratch.sectors[i];
            let run_start_slot = i;
            let mut run_len = align_usize;
            while i + 1 < unique_sector_count
                && scratch.sectors[i].checked_add(align) == Some(scratch.sectors[i + 1])
                && run_len < max_coalesce
            {
                let Some(next_run_len) = run_len.checked_add(align_usize) else {
                    break;
                };
                i += 1;
                run_len = next_run_len;
            }
            let stage_off = run_start_slot
                .checked_mul(align_usize)
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed stage offset overflow".into()))?;
            // SAFETY: `stage_off + run_len <= total_stage_bytes <= stage.len()`.
            let dst_stage = unsafe { stage_ptr.add(stage_off) } as usize;
            scratch.reqs.push((run_start_sec, dst_stage, run_len));
            i += 1;
        }

        // SAFETY: All coalesced runs map to disjoint, `align`-aligned slices of `scratch.stage`.
        if let Err(e) = unsafe { self.read_batch_addrs(backing.file(), &scratch.reqs) } {
            // If fatal ring error left kernel DMA in flight, retain `stage` safely
            // without calling `free()` while DMA may still target it.
            if self.is_poisoned() {
                if let Some(in_flight_buf) = scratch.stage.take() {
                    retain_in_flight_dma_buf(in_flight_buf);
                }
            }
            return Err(e);
        }

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: unique_sector_count,
                bytes_read_odirect: total_stage_bytes as u64,
                cancelled: true,
            });
        }

        // Scatter exact row bytes out of deduplicated sectors into dst_host_ptr.
        for (req_idx, &rel_off) in byte_offsets.iter().enumerate() {
            let dst_off = req_idx
                .checked_mul(row_bytes)
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed scatter dst offset overflow".into()))?;
            // SAFETY: `dst_off < byte_offsets.len() * row_bytes` stays within caller's `dst_host_ptr`.
            let dst_row = unsafe { dst_host_ptr.add(dst_off) };
            let mut abs_cur = backing
                .base_offset
                .checked_add(rel_off)
                .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed scatter file offset overflow".into()))?;
            let mut copied = 0usize;
            while copied < row_bytes {
                let sec = (abs_cur / align) * align;
                let in_sec = (abs_cur - sec) as usize;
                let take = (align_usize - in_sec).min(row_bytes - copied);
                let slot = scratch.sectors.binary_search(&sec).map_err(|_| {
                    MemError::InvalidArgument(format!("nvme_gather_fixed missing deduplicated sector {sec}"))
                })?;
                let src_off = slot
                    .checked_mul(align_usize)
                    .and_then(|base| base.checked_add(in_sec))
                    .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed stage read offset overflow".into()))?;
                // SAFETY: `scratch.stage` is privately owned (disjoint from `dst_host_ptr`), and
                // `[src_off, +take)` stays within `stage` while `[copied, +take)` stays within `dst_row`.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage_ptr.add(src_off), dst_row.add(copied), take);
                }
                abs_cur += take as u64;
                copied += take;
            }
        }

        Ok(NvmeGatherStats {
            rows_requested: byte_offsets.len(),
            unique_sectors_read: unique_sector_count,
            bytes_read_odirect: total_stage_bytes as u64,
            cancelled: false,
        })
    }

    /// Gathers `byte_offsets.len()` rows of `row_bytes` each directly from a zero-copy multi-shard
    /// [`SegmentedNvmeBacking`] (e.g. raw `.safetensors` shards) using sector-deduplicated `O_DIRECT`
    /// `io_uring`/AIO/`pread`, with zero startup temp-file materialization and zero steady-state allocs.
    ///
    /// # Safety
    /// `[dst_host_ptr, dst_host_ptr + byte_offsets.len() * row_bytes)` must be valid writable memory.
    pub unsafe fn gather_fixed_segmented(
        &self,
        backing: &SegmentedNvmeBacking,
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
        if byte_offsets.is_empty() || row_bytes == 0 {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: false,
            });
        }

        byte_offsets.len().checked_mul(row_bytes).ok_or_else(|| {
            MemError::InvalidArgument("nvme_gather_fixed(segmented) destination byte extent overflow".into())
        })?;

        let align = self.align_bytes.max(backing.align_bytes).max(KEW_ALIGN_BYTES);
        if !align.is_power_of_two() || align % KEW_ALIGN_BYTES != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
        }
        let align_usize =
            usize::try_from(align).map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align })?;
        let row_u64 = row_bytes as u64;

        for (i, &rel_off) in byte_offsets.iter().enumerate() {
            let end = rel_off.checked_add(row_u64).ok_or_else(|| {
                MemError::InvalidArgument(format!("nvme_gather_fixed(segmented) offset[{i}] overflow"))
            })?;
            if end > backing.logical_bytes {
                return Err(MemError::InvalidArgument(format!(
                    "nvme_gather_fixed(segmented) req[{i}] [{rel_off}, {end}) exceeds logical_bytes ({})",
                    backing.logical_bytes
                )));
            }
        }

        let mut scratch = self
            .gather_scratch
            .lock()
            .map_err(|_| MemError::InvalidArgument("nvme gather scratch mutex poisoned".into()))?;
        scratch.seg_pieces.clear();
        scratch.seg_sectors.clear();

        // Decompose each row into contiguous `(local_shard_idx, abs_file_off, piece_len, dst_off)`
        // pieces (1 piece per row in the common intra-segment case) and collect unique sectors.
        for (req_idx, &rel_off) in byte_offsets.iter().enumerate() {
            let dst_row_off = req_idx * row_bytes;
            let mut seg_idx = backing.segments.partition_point(|s| s.dst_end <= rel_off);
            let mut cursor = rel_off;
            let mut copied = 0usize;
            while copied < row_bytes {
                let seg = &backing.segments[seg_idx];
                let in_seg = cursor - seg.dst_start;
                let avail = (seg.dst_end - cursor) as usize;
                let take = (row_bytes - copied).min(avail);
                let abs_start = seg.src_file_offset.checked_add(in_seg).ok_or_else(|| {
                    MemError::InvalidArgument("nvme_gather_fixed(segmented) file offset overflow".into())
                })?;
                let abs_end = abs_start.checked_add(take as u64).ok_or_else(|| {
                    MemError::InvalidArgument("nvme_gather_fixed(segmented) file end overflow".into())
                })?;
                scratch.seg_pieces.push((seg.shard_idx, abs_start, take, dst_row_off + copied));
                let first_sec = (abs_start / align) * align;
                let last_sec = ((abs_end - 1) / align) * align;
                let mut sec = first_sec;
                while sec <= last_sec {
                    scratch.seg_sectors.push((seg.shard_idx, sec));
                    match sec.checked_add(align) {
                        Some(next) => sec = next,
                        None => break,
                    }
                }
                cursor += take as u64;
                copied += take;
                seg_idx += 1;
            }
        }

        // Sort + deduplicate `(shard_idx, sector_off)` in ascending LBA order per shard.
        scratch.seg_sectors.sort_unstable();
        scratch.seg_sectors.dedup();
        let unique_sector_count = scratch.seg_sectors.len();

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: true,
            });
        }

        let total_stage_bytes = unique_sector_count.checked_mul(align_usize).ok_or_else(|| {
            MemError::InvalidArgument("nvme_gather_fixed(segmented) staging buffer size overflow".into())
        })?;
        let needs_realloc =
            scratch.stage.as_ref().is_none_or(|b| b.len() < total_stage_bytes || b.align() < align_usize);
        if needs_realloc {
            let prev_len = scratch.stage.as_ref().map_or(0, AlignedBuf::len);
            let target_len = align_up(total_stage_bytes.max(prev_len) as u64, align)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    MemError::InvalidArgument("nvme_gather_fixed(segmented) staging size overflow".into())
                })?;
            scratch.stage = Some(AlignedBuf::new(target_len, align_usize)?);
        }
        let stage_ptr = scratch.stage.as_mut().expect("stage ensured above").as_mut_ptr();

        // Issue coalesced `O_DIRECT` batches per shard (up to max(1 MiB, align) per SQE).
        let max_coalesce = align_usize.max(1024 * 1024);
        let mut idx = 0usize;
        let mut sectors_read_so_far = 0usize;
        while idx < unique_sector_count {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Ok(NvmeGatherStats {
                    rows_requested: byte_offsets.len(),
                    unique_sectors_read: sectors_read_so_far,
                    bytes_read_odirect: (sectors_read_so_far as u64).saturating_mul(align),
                    cancelled: true,
                });
            }
            let shard_idx = scratch.seg_sectors[idx].0;
            let (shard_file, shard_len) = &backing.shards[shard_idx];
            let shard_start_idx = idx;
            scratch.reqs.clear();
            while idx < unique_sector_count && scratch.seg_sectors[idx].0 == shard_idx {
                let run_start_sec = scratch.seg_sectors[idx].1;
                let run_start_slot = idx;
                let mut run_len = align_usize;
                while idx + 1 < unique_sector_count
                    && scratch.seg_sectors[idx + 1].0 == shard_idx
                    && scratch.seg_sectors[idx].1.checked_add(align) == Some(scratch.seg_sectors[idx + 1].1)
                    && run_len < max_coalesce
                {
                    let Some(next_run_len) = run_len.checked_add(align_usize) else {
                        break;
                    };
                    idx += 1;
                    run_len = next_run_len;
                }
                let stage_off = run_start_slot.checked_mul(align_usize).ok_or_else(|| {
                    MemError::InvalidArgument("nvme_gather_fixed(segmented) stage offset overflow".into())
                })?;
                // SAFETY: `stage_off + run_len <= total_stage_bytes <= stage.len()`.
                let dst_stage = unsafe { stage_ptr.add(stage_off) } as usize;
                scratch.reqs.push((run_start_sec, dst_stage, run_len));
                idx += 1;
            }
            // SAFETY: Coalesced runs target disjoint, `align`-aligned slices of `scratch.stage`.
            if let Err(e) = unsafe { self.read_batch_addrs_bounded(shard_file, *shard_len, &scratch.reqs) } {
                if self.is_poisoned() {
                    if let Some(in_flight_buf) = scratch.stage.take() {
                        retain_in_flight_dma_buf(in_flight_buf);
                    }
                }
                return Err(e);
            }
            sectors_read_so_far += idx - shard_start_idx;
        }

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: unique_sector_count,
                bytes_read_odirect: total_stage_bytes as u64,
                cancelled: true,
            });
        }

        // Scatter exact piece bytes out of deduplicated sectors into `dst_host_ptr`.
        for &(shard_idx, abs_start, piece_len, dst_off) in &scratch.seg_pieces {
            // SAFETY: `dst_off + piece_len <= byte_offsets.len() * row_bytes` stays in caller's `dst_host_ptr`.
            let dst_piece = unsafe { dst_host_ptr.add(dst_off) };
            let mut abs_cur = abs_start;
            let mut copied = 0usize;
            while copied < piece_len {
                let sec = (abs_cur / align) * align;
                let in_sec = (abs_cur - sec) as usize;
                let take = (align_usize - in_sec).min(piece_len - copied);
                let slot = scratch.seg_sectors.binary_search(&(shard_idx, sec)).map_err(|_| {
                    MemError::InvalidArgument(format!(
                        "nvme_gather_fixed(segmented) missing deduplicated sector ({shard_idx}, {sec})"
                    ))
                })?;
                let src_off = slot.checked_mul(align_usize).and_then(|b| b.checked_add(in_sec)).ok_or_else(|| {
                    MemError::InvalidArgument("nvme_gather_fixed(segmented) stage read offset overflow".into())
                })?;
                // SAFETY: `scratch.stage` is privately owned (disjoint from `dst_host_ptr`), and
                // `[src_off, +take)` lies in `stage` while `[copied, +take)` lies in `dst_piece`.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage_ptr.add(src_off), dst_piece.add(copied), take);
                }
                abs_cur += take as u64;
                copied += take;
            }
        }

        Ok(NvmeGatherStats {
            rows_requested: byte_offsets.len(),
            unique_sectors_read: unique_sector_count,
            bytes_read_odirect: total_stage_bytes as u64,
            cancelled: false,
        })
    }

    /// Reads byte range `[offset, offset + dst.len())` from a [`SegmentedNvmeBacking`] via
    /// sector-aligned `O_DIRECT` (used by `copy_range_from_buffer` for `pack`, `dump`, and `test`).
    pub fn read_range_segmented(
        &self,
        backing: &SegmentedNvmeBacking,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), MemError> {
        if offset.checked_add(dst.len() as u64).is_none_or(|e| e > backing.logical_bytes) {
            return Err(MemError::InvalidArgument(format!(
                "segmented nvme read [{offset}, +{}) exceeds logical_bytes ({})",
                dst.len(),
                backing.logical_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let align = self.align_bytes.max(backing.align_bytes).max(KEW_ALIGN_BYTES);
        let align_usize =
            usize::try_from(align).map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align })?;
        // Bound temporary O_DIRECT staging to <= ~16 MiB (avoiding RSS spikes and Linux MAX_RW_COUNT).
        let max_io_bytes = align_up(SPILL_CHUNK_BYTES as u64, align)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("segmented nvme chunk size overflow".into()))?
            .max(align_usize.saturating_mul(2));
        let mut stage: Option<AlignedBuf> = None;
        let mut seg_idx = backing.segments.partition_point(|s| s.dst_end <= offset);
        let mut cursor = offset;
        let mut written = 0usize;
        while written < dst.len() {
            let seg = &backing.segments[seg_idx];
            let in_seg = cursor - seg.dst_start;
            let avail = (seg.dst_end - cursor) as usize;
            let seg_take = (dst.len() - written).min(avail);
            let (shard_file, shard_len) = &backing.shards[seg.shard_idx];
            let mut seg_done = 0usize;
            while seg_done < seg_take {
                let abs_start = seg
                    .src_file_offset
                    .checked_add(in_seg + seg_done as u64)
                    .ok_or_else(|| MemError::InvalidArgument("segmented nvme range offset overflow".into()))?;
                let aligned_start = (abs_start / align) * align;
                let head_skip = (abs_start - aligned_start) as usize;
                let max_payload = max_io_bytes.saturating_sub(head_skip).max(1);
                let take = (seg_take - seg_done).min(max_payload);
                let total_needed_u64 = align_up((head_skip + take) as u64, align)
                    .ok_or_else(|| MemError::InvalidArgument("segmented nvme range align overflow".into()))?;
                let total_needed = usize::try_from(total_needed_u64)
                    .map_err(|_| MemError::InvalidArgument("segmented nvme range length exceeds usize".into()))?;
                if stage.as_ref().is_none_or(|b| b.len() < total_needed || b.align() < align_usize) {
                    stage = Some(AlignedBuf::new(total_needed, align_usize)?);
                }
                let buf = stage.as_mut().expect("stage allocated above");
                // SAFETY: `buf` is `align`-aligned with `>= total_needed` writable bytes.
                if let Err(e) = unsafe {
                    self.read_batch_addrs_bounded(
                        shard_file,
                        *shard_len,
                        &[(aligned_start, buf.as_mut_ptr() as usize, total_needed)],
                    )
                } {
                    if self.is_poisoned() {
                        if let Some(in_flight) = stage.take() {
                            retain_in_flight_dma_buf(in_flight);
                        }
                    }
                    return Err(e);
                }
                dst[written..written + take].copy_from_slice(&buf.as_slice()[head_skip..head_skip + take]);
                cursor += take as u64;
                written += take;
                seg_done += take;
            }
            seg_idx += 1;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// `NvmeBacking` & Zero-Double-Buffer NVMe Persistence
// ---------------------------------------------------------------------------

/// 4096B-aligned `O_DIRECT` backing file handle for an `nvme_direct` (or `--ram-budget`
/// overflowed) buffer. If `temp_owned` is `true`, deletes the materialized backing file on drop.
pub struct NvmeBacking {
    pub file_path: PathBuf,
    pub base_offset: u64,
    pub logical_bytes: u64,
    pub disk_bytes: u64,
    pub align_bytes: u64,
    pub temp_owned: bool,
    file: DirectFile,
}

impl NvmeBacking {
    /// Opens an existing 4096B-aligned span (e.g. a `.kew` shard) as a read-only `NvmeBacking`,
    /// verifying alignment and `fstat` file length bounds fail-closed.
    pub fn open_existing(
        file_path: PathBuf,
        base_offset: u64,
        logical_bytes: u64,
        disk_bytes: u64,
        align_bytes: u64,
        temp_owned: bool,
    ) -> Result<Self, MemError> {
        let align = align_bytes.max(KEW_ALIGN_BYTES);
        if !align.is_power_of_two()
            || align % KEW_ALIGN_BYTES != 0
            || base_offset % align != 0
            || disk_bytes % align != 0
            || disk_bytes < logical_bytes
        {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
        }
        let end = base_offset
            .checked_add(disk_bytes)
            .ok_or_else(|| MemError::InvalidArgument("NvmeBacking base_offset + disk_bytes overflow".into()))?;
        let file = match DirectFile::open_readonly(&file_path) {
            Ok(f) => f,
            Err(e) if is_odirect_unsupported(&e) => {
                return Err(MemError::InvalidArgument(format!(
                    "O_DIRECT open failed (EINVAL/EOPNOTSUPP) for `{}` (filesystem such as tmpfs does not support O_DIRECT; point KAZE_EDGE_SPILL_DIR / --nvme-dir to an ext4/xfs/NVMe filesystem)",
                    file_path.display()
                )));
            }
            Err(e) => return Err(e),
        };
        let file_len = file.file_len()?;
        if end > file_len {
            return Err(MemError::InvalidArgument(format!(
                "NvmeBacking span [{base_offset}, {end}) exceeds actual file length {file_len} for `{}`",
                file_path.display()
            )));
        }
        Ok(Self { file_path, base_offset, logical_bytes, disk_bytes, align_bytes: align, temp_owned, file })
    }

    pub fn file(&self) -> &DirectFile {
        &self.file
    }
}

impl Drop for NvmeBacking {
    fn drop(&mut self) {
        if self.temp_owned {
            let _ = std::fs::remove_file(&self.file_path);
        }
    }
}

/// One contiguous logical span inside a [`SegmentedNvmeBacking`] mapped directly into an
/// original read-only `.safetensors` shard file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeShardSegment {
    pub dst_start: u64,
    pub dst_end: u64,
    pub shard_idx: usize,
    pub src_file_offset: u64,
}

/// Zero-copy direct `O_DIRECT` backing spanning one or more original `.safetensors` shard files
/// (eliminates startup temp-file materialization copies for `nvme_direct` / `--ram-budget`
/// overflowed `Weight` tables).
pub struct SegmentedNvmeBacking {
    shards: Vec<(DirectFile, u64)>,
    segments: Vec<NvmeShardSegment>,
    pub logical_bytes: u64,
    pub align_bytes: u64,
}

impl SegmentedNvmeBacking {
    /// Opens original `.safetensors` shard files with `O_RDONLY | O_DIRECT` when `copies` are
    /// contiguous, disjoint, and cover `[0, logical_bytes)` completely.
    ///
    /// Returns `Ok(None)` when `copies` contains strided 2D ops/gaps or when the source
    /// filesystem rejects `O_DIRECT` (e.g. `tmpfs`), allowing callers to fall back transparently
    /// to materialized temp backing in `nvme_spill_dir`.
    pub fn from_safetensors_copies(
        st: &SafetensorsIndex,
        copies: &[CopyOp],
        logical_bytes: u64,
        align_bytes: u64,
    ) -> Result<Option<Self>, MemError> {
        let align = align_bytes.max(KEW_ALIGN_BYTES);
        if !align.is_power_of_two() || align % KEW_ALIGN_BYTES != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
        }
        let Some(coalesced) = coalesce_contiguous_copies(copies, logical_bytes) else {
            return Ok(None);
        };

        let mut shard_to_local: BTreeMap<usize, usize> = BTreeMap::new();
        let mut shards: Vec<(DirectFile, u64)> = Vec::new();
        for &(_, _, shard_idx, _) in &coalesced {
            if shard_to_local.contains_key(&shard_idx) {
                continue;
            }
            let Some(path) = st.shard_path(shard_idx) else {
                return Ok(None);
            };
            let df = match DirectFile::open_readonly(path) {
                Ok(f) => f,
                Err(e) if is_odirect_unsupported(&e) => return Ok(None),
                Err(e) => return Err(e),
            };
            let flen = df.file_len()?;
            let local_idx = shards.len();
            shards.push((df, flen));
            shard_to_local.insert(shard_idx, local_idx);
        }

        let mut segments: Vec<NvmeShardSegment> = Vec::with_capacity(coalesced.len());
        for (dst_start, dst_end, shard_idx, src_off) in coalesced {
            let local_idx = shard_to_local[&shard_idx];
            let flen = shards[local_idx].1;
            let seg_len = dst_end - dst_start;
            if src_off.checked_add(seg_len).is_none_or(|e| e > flen) {
                return Err(MemError::InvalidArgument(format!(
                    "SegmentedNvmeBacking span [{src_off}, +{seg_len}) exceeds shard file length {flen}"
                )));
            }
            segments.push(NvmeShardSegment { dst_start, dst_end, shard_idx: local_idx, src_file_offset: src_off });
        }

        Ok(Some(Self { shards, segments, logical_bytes, align_bytes: align }))
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }
}

/// Statistics returned by [`NvmeDirectEngine::gather_fixed`] and [`crate::MemoryManager::nvme_gather_fixed`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvmeGatherStats {
    pub rows_requested: usize,
    pub unique_sectors_read: usize,
    pub bytes_read_odirect: u64,
    pub cancelled: bool,
}

/// Chunk size (16 MiB) for zero-double-buffer `O_DIRECT` KV/GDN spill and restore.
pub const SPILL_CHUNK_BYTES: usize = 16 * 1024 * 1024;

fn spill_chunk_layout(engine: &NvmeDirectEngine) -> Result<(u64, usize, u64, usize), MemError> {
    let align = engine.align_bytes().max(KEW_ALIGN_BYTES);
    let align_usize =
        usize::try_from(align).map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align })?;
    let chunk_u64 = align_up(SPILL_CHUNK_BYTES as u64, align)
        .ok_or_else(|| MemError::InvalidArgument("spill chunk alignment overflow".into()))?;
    let chunk_bytes =
        usize::try_from(chunk_u64).map_err(|_| MemError::InvalidArgument("spill chunk size exceeds usize".into()))?;
    Ok((align, align_usize, chunk_u64, chunk_bytes))
}

/// Spills `[src_ptr, src_ptr + logical_bytes)` to `path` via `O_DIRECT` chunks aligned to
/// `engine.align_bytes()`, staging into an RAII-guarded temporary sibling file, calling `fsync`,
/// and atomically renaming onto `path` (0 leaked partial `.spill` files on error).
///
/// Falls back cleanly to bounded `fadvise(POSIX_FADV_DONTNEED)` buffered streaming when the
/// target filesystem rejects `O_DIRECT` with `EINVAL` (e.g. Linux `tmpfs`).
///
/// When `src_ptr` is aligned to `engine.align_bytes()` (e.g. any `HostPinnedRegion` `mmap`),
/// the aligned prefix is written **zero-copy** directly from `src_ptr` with ZERO intermediate
/// heap allocation! Returns the aligned `disk_bytes` written.
///
/// # Safety
/// `[src_ptr, src_ptr + logical_bytes)` must be valid readable memory.
pub unsafe fn spill_region_odirect(
    engine: &NvmeDirectEngine,
    path: &Path,
    src_ptr: *const u8,
    logical_bytes: u64,
) -> Result<u64, MemError> {
    let (align, align_usize, chunk_u64, chunk_bytes) = spill_chunk_layout(engine)?;
    let tmp_path = unique_temp_sibling(path, "spill.tmp");
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let disk_bytes = if logical_bytes == 0 {
        0
    } else {
        align_up(logical_bytes, align).ok_or_else(|| MemError::InvalidArgument("spill disk_bytes overflow".into()))?
    };

    match DirectFile::create_readwrite(&tmp_path) {
        Ok(file) => {
            if logical_bytes > 0 {
                if (src_ptr as u64) % align == 0 {
                    let aligned_prefix = (logical_bytes / align) * align;
                    let mut off = 0u64;
                    while off < aligned_prefix {
                        let take = (aligned_prefix - off).min(chunk_u64) as usize;
                        // SAFETY: `src_ptr` is `align`-aligned and `[off, off + take) <= logical_bytes`.
                        unsafe {
                            engine.write_raw_aligned(&file, off, src_ptr.add(off as usize), take)?;
                        }
                        off += take as u64;
                    }
                    let rem = (logical_bytes - aligned_prefix) as usize;
                    if rem > 0 {
                        let mut tail = AlignedBuf::new(align_usize, align_usize)?;
                        // SAFETY: `[aligned_prefix, aligned_prefix + rem) == logical_bytes`, disjoint from `tail`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(src_ptr.add(aligned_prefix as usize), tail.as_mut_ptr(), rem);
                        }
                        if let Err(e) = engine.write_at(&file, aligned_prefix, &tail) {
                            if engine.is_poisoned() {
                                retain_in_flight_dma_buf(tail);
                            }
                            return Err(e);
                        }
                    }
                } else {
                    // Fallback for unaligned caller pointer: bounded aligned reusable AlignedBuf.
                    let buf_len = disk_bytes.min(chunk_bytes as u64) as usize;
                    let mut stage = AlignedBuf::new(buf_len, align_usize)?;
                    let mut off = 0u64;
                    while off < disk_bytes {
                        let disk_take = (disk_bytes - off).min(buf_len as u64) as usize;
                        let copy_take = logical_bytes.saturating_sub(off).min(disk_take as u64) as usize;
                        if copy_take > 0 {
                            // SAFETY: `[off, off + copy_take) <= logical_bytes` and `stage` is privately owned.
                            unsafe {
                                std::ptr::copy_nonoverlapping(src_ptr.add(off as usize), stage.as_mut_ptr(), copy_take);
                            }
                        }
                        if copy_take < disk_take {
                            stage.as_mut_slice()[copy_take..disk_take].fill(0);
                        }
                        // SAFETY: `stage` is `align`-aligned with length >= `disk_take`.
                        if let Err(e) = unsafe { engine.write_raw_aligned(&file, off, stage.as_ptr(), disk_take) } {
                            if engine.is_poisoned() {
                                retain_in_flight_dma_buf(stage);
                            }
                            return Err(e);
                        }
                        off += disk_take as u64;
                    }
                }
            }
            file.sync_all()?;
            drop(file);
        }
        Err(e) if is_odirect_unsupported(&e) => {
            // Filesystem (e.g. Linux tmpfs) does not support O_DIRECT: stream in bounded chunks
            // directly from `src_ptr` with `POSIX_FADV_DONTNEED` + `sync_data()`.
            let mut file =
                File::create(&tmp_path).map_err(|source| MemError::Os { op: "create(spill_buffered)", source })?;
            let mut off = 0u64;
            while off < logical_bytes {
                let take = (logical_bytes - off).min(chunk_u64) as usize;
                // SAFETY: Caller guarantees `[src_ptr, src_ptr + logical_bytes)` is valid readable memory.
                let chunk_slice = unsafe { std::slice::from_raw_parts(src_ptr.add(off as usize), take) };
                file.write_all(chunk_slice).map_err(|source| MemError::Os { op: "write(spill_buffered)", source })?;
                fadvise_dontneed(&file, off, take as u64);
                off += take as u64;
            }
            let pad = (disk_bytes - logical_bytes) as usize;
            if pad > 0 {
                let zeros = vec![0u8; pad];
                file.write_all(&zeros).map_err(|source| MemError::Os { op: "write_pad(spill_buffered)", source })?;
            }
            file.sync_data().map_err(|source| MemError::Os { op: "sync_data(spill_buffered)", source })?;
            drop(file);
        }
        Err(e) => return Err(e),
    }

    std::fs::rename(&tmp_path, path).map_err(|source| MemError::Os { op: "rename(spill)", source })?;
    tmp_guard.disarm();
    fsync_parent_dir(path);
    Ok(disk_bytes)
}

/// Restores `[dst_ptr, dst_ptr + logical_bytes)` from `path` via `O_DIRECT` chunks aligned to
/// `engine.align_bytes()` (falling back cleanly to bounded `fadvise` buffered reads on `tmpfs`
/// `EINVAL`).
///
/// When `dst_ptr` is aligned to `engine.align_bytes()` (e.g. a target `HostPinnedRegion`),
/// reads directly into `dst_ptr` **zero-copy** with **ZERO temporary heap buffer** —
/// eliminating double-RSS spikes during session restore!
///
/// # Safety
/// `[dst_ptr, dst_ptr + logical_bytes)` must be valid writable memory.
pub unsafe fn restore_region_odirect(
    engine: &NvmeDirectEngine,
    path: &Path,
    dst_ptr: *mut u8,
    logical_bytes: u64,
) -> Result<u64, MemError> {
    let (align, align_usize, chunk_u64, chunk_bytes) = spill_chunk_layout(engine)?;
    let disk_bytes = if logical_bytes == 0 {
        0
    } else {
        align_up(logical_bytes, align).ok_or_else(|| MemError::InvalidArgument("restore disk_bytes overflow".into()))?
    };

    match DirectFile::open_readonly(path) {
        Ok(file) => {
            if logical_bytes == 0 {
                return Ok(0);
            }
            let file_len = file.file_len()?;
            if file_len < disk_bytes {
                return Err(MemError::InvalidArgument(format!(
                    "spill file `{}` length {file_len} B < required aligned restore size {disk_bytes} B",
                    path.display()
                )));
            }

            if (dst_ptr as u64) % align == 0 {
                let aligned_prefix = (logical_bytes / align) * align;
                let mut off = 0u64;
                while off < aligned_prefix {
                    let take = (aligned_prefix - off).min(chunk_u64) as usize;
                    // SAFETY: `dst_ptr` is `align`-aligned and `[off, off + take) <= logical_bytes`.
                    unsafe {
                        engine.read_raw_aligned(&file, off, dst_ptr.add(off as usize), take)?;
                    }
                    off += take as u64;
                }
                let rem = (logical_bytes - aligned_prefix) as usize;
                if rem > 0 {
                    let mut tail = AlignedBuf::new(align_usize, align_usize)?;
                    if let Err(e) = engine.read_at(&file, aligned_prefix, &mut tail) {
                        if engine.is_poisoned() {
                            retain_in_flight_dma_buf(tail);
                        }
                        return Err(e);
                    }
                    // SAFETY: `[aligned_prefix, aligned_prefix + rem) == logical_bytes`, disjoint from `tail`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(tail.as_ptr(), dst_ptr.add(aligned_prefix as usize), rem);
                    }
                }
                return Ok(disk_bytes);
            }

            // Fallback for unaligned caller pointer: bounded aligned reusable AlignedBuf.
            let buf_len = disk_bytes.min(chunk_bytes as u64) as usize;
            let mut stage = AlignedBuf::new(buf_len, align_usize)?;
            let mut off = 0u64;
            while off < disk_bytes {
                let disk_take = (disk_bytes - off).min(buf_len as u64) as usize;
                // SAFETY: `stage` is `align`-aligned with length >= `disk_take`.
                if let Err(e) = unsafe { engine.read_raw_aligned(&file, off, stage.as_mut_ptr(), disk_take) } {
                    if engine.is_poisoned() {
                        retain_in_flight_dma_buf(stage);
                    }
                    return Err(e);
                }
                let copy_take = logical_bytes.saturating_sub(off).min(disk_take as u64) as usize;
                if copy_take > 0 {
                    // SAFETY: `[off, off + copy_take) <= logical_bytes` and `stage` is freshly allocated.
                    unsafe {
                        std::ptr::copy_nonoverlapping(stage.as_ptr(), dst_ptr.add(off as usize), copy_take);
                    }
                }
                off += disk_take as u64;
            }
            Ok(disk_bytes)
        }
        Err(e) if is_odirect_unsupported(&e) => {
            // Bounded buffered restore fallback on filesystems without O_DIRECT (e.g. tmpfs).
            let file = File::open(path).map_err(|source| MemError::Os { op: "open(restore_buffered)", source })?;
            if logical_bytes == 0 {
                return Ok(0);
            }
            let file_len =
                file.metadata().map_err(|source| MemError::Os { op: "fstat(restore_buffered)", source })?.len();
            if file_len < logical_bytes {
                return Err(MemError::InvalidArgument(format!(
                    "spill file `{}` length {file_len} B < required restore size {logical_bytes} B",
                    path.display()
                )));
            }
            let mut off = 0u64;
            while off < logical_bytes {
                let take = (logical_bytes - off).min(chunk_u64) as usize;
                // SAFETY: Caller guarantees `[dst_ptr, dst_ptr + logical_bytes)` is valid writable memory;
                // raw `pread` writes directly without constructing `&mut [u8]` over potentially uninit bytes.
                unsafe {
                    pread_exact_raw(file.as_raw_fd(), dst_ptr.add(off as usize), take, off, "pread(restore_buffered)")?;
                }
                fadvise_dontneed(&file, off, take as u64);
                off += take as u64;
            }
            Ok(disk_bytes)
        }
        Err(e) => Err(e),
    }
}

/// Safe wrapper over [`spill_region_odirect`] for a 4096B-aligned [`AlignedBuf`].
pub fn spill_aligned_buf(engine: &NvmeDirectEngine, path: &Path, buf: &AlignedBuf) -> Result<u64, MemError> {
    // SAFETY: `buf.as_ptr()` is valid and readable for `buf.len()` bytes.
    let res = unsafe { spill_region_odirect(engine, path, buf.as_ptr(), buf.len() as u64) };
    if res.is_err() && engine.is_poisoned() {
        buf.mark_dma_poisoned();
    }
    res
}

/// Safe wrapper over [`restore_region_odirect`] for a 4096B-aligned [`AlignedBuf`].
pub fn restore_aligned_buf(engine: &NvmeDirectEngine, path: &Path, buf: &mut AlignedBuf) -> Result<u64, MemError> {
    // SAFETY: `buf.as_mut_ptr()` is valid and writable for `buf.len()` bytes.
    let res = unsafe { restore_region_odirect(engine, path, buf.as_mut_ptr(), buf.len() as u64) };
    if res.is_err() && engine.is_poisoned() {
        buf.mark_dma_poisoned();
    }
    res
}

fn pwrite_all_odirect(file: &DirectFile, file_offset: u64, src: *const u8, len: usize) -> Result<(), MemError> {
    let mut written = 0usize;
    while written < len {
        let cur_off = file_offset
            .checked_add(written as u64)
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("O_DIRECT pwrite offset overflow".into()))?;
        let rem = len - written;
        // SAFETY: Caller guarantees `[src, src + len)` is valid readable 4096B-aligned memory
        // and `written < len` stays strictly within bounds.
        let rc = unsafe { pwrite_fd(file.raw_fd(), src.add(written).cast::<c_void>(), rem, cur_off) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(MemError::Os { op: "pwrite(write_bytes_odirect_atomic)", source: err });
        }
        if rc == 0 {
            return Err(MemError::InvalidArgument(format!(
                "short O_DIRECT pwrite to `{}`: wrote 0 B with {rem} B remaining",
                file.path()
            )));
        }
        written += rc as usize;
    }
    Ok(())
}

fn write_bytes_odirect_temp(tmp_path: &Path, data: &[u8]) -> Result<(), MemError> {
    let file = DirectFile::create_readwrite(tmp_path)?;
    if !data.is_empty() {
        let align_u64 = KEW_ALIGN_BYTES;
        let align = align_u64 as usize;
        let total_len = data.len();
        let aligned_total = align_up(total_len as u64, align_u64)
            .ok_or_else(|| MemError::InvalidArgument("O_DIRECT atomic write aligned size overflow".into()))?;
        let buf_len = aligned_total.min(SPILL_CHUNK_BYTES as u64) as usize;
        let mut stage = AlignedBuf::new(buf_len, align)?;

        let mut off = 0usize;
        while off < total_len {
            let chunk_len = (total_len - off).min(buf_len);
            let disk_len = align_up(chunk_len as u64, align_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| MemError::InvalidArgument("O_DIRECT atomic write chunk alignment overflow".into()))?;
            let slice = stage.as_mut_slice();
            slice[..chunk_len].copy_from_slice(&data[off..off + chunk_len]);
            if chunk_len < disk_len {
                // Zero only the < 4 KiB alignment padding tail of the final chunk.
                slice[chunk_len..disk_len].fill(0);
            }
            pwrite_all_odirect(&file, off as u64, stage.as_ptr(), disk_len)?;
            off += chunk_len;
        }
        if aligned_total != total_len as u64 {
            file.set_len(total_len as u64)?;
        }
    }
    file.sync_all()?;
    drop(file);
    Ok(())
}

fn write_bytes_buffered_temp(tmp_path: &Path, data: &[u8]) -> Result<(), MemError> {
    let mut file =
        File::create(tmp_path).map_err(|source| MemError::Os { op: "create(write_bytes_buffered)", source })?;
    let mut off = 0usize;
    while off < data.len() {
        let take = (data.len() - off).min(SPILL_CHUNK_BYTES);
        file.write_all(&data[off..off + take])
            .map_err(|source| MemError::Os { op: "write(write_bytes_buffered)", source })?;
        fadvise_dontneed(&file, off as u64, take as u64);
        off += take;
    }
    file.sync_all().map_err(|source| MemError::Os { op: "sync_all(write_bytes_buffered)", source })?;
    Ok(())
}

fn write_bytes_odirect_atomic_impl(
    path: &Path,
    data: &[u8],
    simulated_odirect_errno: Option<i32>,
) -> Result<u64, MemError> {
    if path.as_os_str().is_empty() {
        return Err(MemError::InvalidArgument("write_bytes_odirect_atomic requires a non-empty path".into()));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|source| MemError::Os { op: "create_dir_all(write_bytes_odirect_atomic)", source })?;
    }
    let tmp_path = unique_temp_sibling(path, "spill.tmp");
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let odirect_res = match simulated_odirect_errno {
        Some(errno) => {
            Err(MemError::Os { op: "open(simulated_odirect)", source: std::io::Error::from_raw_os_error(errno) })
        }
        None => write_bytes_odirect_temp(&tmp_path, data),
    };
    match odirect_res {
        Ok(()) => {}
        Err(e) if is_odirect_unsupported(&e) => {
            write_bytes_buffered_temp(&tmp_path, data)?;
        }
        Err(e) => return Err(e),
    }

    std::fs::rename(&tmp_path, path)
        .map_err(|source| MemError::Os { op: "rename(write_bytes_odirect_atomic)", source })?;
    tmp_guard.disarm();
    fsync_parent_dir(path);
    Ok(data.len() as u64)
}

/// Atomically writes `data` to `path` via 4096B-aligned `O_DIRECT` I/O (zero Linux Page Cache
/// pollution) using a single reusable `<= 16 MiB` [`AlignedBuf`], trimming the `< 4 KiB` tail via
/// `ftruncate`, calling `fsync`, and atomically renaming an RAII-guarded sibling `.tmp` file onto
/// `path`.
///
/// If the target filesystem rejects `O_DIRECT` open/write with `EINVAL` or `EOPNOTSUPP` (e.g.
/// `tmpfs`), seamlessly falls back to a buffered atomic temp write + `sync_all()` + `rename()`.
pub fn write_bytes_odirect_atomic(path: &Path, data: &[u8]) -> Result<u64, MemError> {
    write_bytes_odirect_atomic_impl(path, data, None)
}

fn read_bytes_odirect_inner(path: &Path) -> Result<Vec<u8>, MemError> {
    let file = DirectFile::open_readonly(path)?;
    let file_len = file.file_len()?;
    if file_len == 0 {
        return Ok(Vec::new());
    }
    let file_len_usize = usize::try_from(file_len)
        .map_err(|_| MemError::InvalidArgument(format!("file `{}` length {file_len} exceeds usize", path.display())))?;
    let align_u64 = KEW_ALIGN_BYTES;
    let align = align_u64 as usize;
    let aligned_total = align_up(file_len, align_u64)
        .ok_or_else(|| MemError::InvalidArgument("O_DIRECT read aligned size overflow".into()))?;
    let buf_len = aligned_total.min(SPILL_CHUNK_BYTES as u64) as usize;
    let mut stage = AlignedBuf::new(buf_len, align)?;
    let mut out = Vec::with_capacity(file_len_usize);

    let mut off = 0u64;
    while off < file_len {
        if off % align_u64 != 0 {
            return Err(MemError::Os {
                op: "pread(unaligned_partial_odirect)",
                source: std::io::Error::from_raw_os_error(EINVAL),
            });
        }
        let rem = file_len - off;
        let req_len = align_up(rem.min(buf_len as u64), align_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("O_DIRECT read chunk alignment overflow".into()))?;
        let off_i64 =
            i64::try_from(off).map_err(|_| MemError::InvalidArgument("O_DIRECT pread offset exceeds i64".into()))?;
        let got = loop {
            // SAFETY: `file` is a valid open `O_DIRECT` fd, `stage` is a 4096B-aligned writable
            // `AlignedBuf` with `stage.len() >= req_len`, and `off_i64` & `req_len` are 4096B-aligned.
            let rc = unsafe { pread_fd(file.raw_fd(), stage.as_mut_ptr().cast::<c_void>(), req_len, off_i64) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(MemError::Os { op: "pread(read_bytes_odirect)", source: err });
            }
            break rc as usize;
        };
        if got == 0 {
            return Err(MemError::InvalidArgument(format!(
                "unexpected EOF reading `{}` at offset {off}/{file_len}",
                path.display()
            )));
        }
        let take = got.min(rem as usize);
        out.extend_from_slice(&stage.as_slice()[..take]);
        off += take as u64;
    }
    Ok(out)
}

fn read_bytes_odirect_impl(path: &Path, simulated_odirect_errno: Option<i32>) -> Result<Vec<u8>, MemError> {
    let odirect_res = match simulated_odirect_errno {
        Some(errno) => {
            Err(MemError::Os { op: "open(simulated_odirect)", source: std::io::Error::from_raw_os_error(errno) })
        }
        None => read_bytes_odirect_inner(path),
    };
    match odirect_res {
        Ok(bytes) => Ok(bytes),
        Err(e) if is_odirect_unsupported(&e) => {
            std::fs::read(path).map_err(|source| MemError::Os { op: "read(read_bytes_odirect_fallback)", source })
        }
        Err(e) => Err(e),
    }
}

/// Reads the entire contents of `path` via 4096B-aligned `O_DIRECT` chunks (zero Linux Page Cache
/// pollution) using a single reusable `<= 16 MiB` [`AlignedBuf`].
///
/// If the filesystem rejects `O_DIRECT` open/read with `EINVAL` or `EOPNOTSUPP` (e.g. `tmpfs`),
/// seamlessly falls back to `std::fs::read(path)`.
pub fn read_bytes_odirect(path: &Path) -> Result<Vec<u8>, MemError> {
    read_bytes_odirect_impl(path, None)
}

/// Small reusable staging buffer size (`64 KiB = 0.0625 MiB`) used by [`OdirectStreamWriter`]
/// and [`OdirectStreamReader`] for unaligned metadata/headers/tails, keeping peak RSS overhead
/// well below `0.2 MiB` while 4096B-aligned payloads transfer zero-copy in up to `16 MiB` chunks.
const STREAM_STAGE_BYTES: usize = 64 * 1024;

/// Reads exactly `len` bytes from buffered fd `fd` at `file_offset` directly into raw pointer
/// `dst` (safe even when `dst` points to uninitialized memory).
///
/// # Safety
/// `[dst, dst + len)` must be valid writable memory.
unsafe fn pread_exact_raw(
    fd: c_int,
    dst: *mut u8,
    len: usize,
    file_offset: u64,
    op: &'static str,
) -> Result<(), MemError> {
    let mut done = 0usize;
    while done < len {
        let cur_off = file_offset
            .checked_add(done as u64)
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("buffered pread offset overflow".into()))?;
        // SAFETY: Caller guarantees `[dst, dst + len)` is writable and `done < len`.
        let rc = unsafe { pread_fd(fd, dst.add(done).cast::<c_void>(), len - done, cur_off) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(MemError::Os { op, source: err });
        }
        if rc == 0 {
            return Err(MemError::Os {
                op,
                source: std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("unexpected EOF at offset {}: got {done}/{len} B", file_offset),
                ),
            });
        }
        done += rc as usize;
    }
    Ok(())
}

/// Issues 4096B-aligned `O_DIRECT` `pread` calls covering `aligned_len` bytes while requiring at
/// least `expected_bytes` (`<= aligned_len`) logical bytes before EOF.
///
/// When reading the final unpadded block of a file (e.g. `expected_bytes = 5000`,
/// `aligned_len = 8192`), stops cleanly once `total >= expected_bytes` and zero-fills
/// `dst[total..aligned_len]` instead of issuing a second unaligned `pread` (`EINVAL`).
/// Returns `UnexpectedEof` if EOF is reached with `total < expected_bytes`.
///
/// # Safety
/// `[dst, dst + aligned_len)` must be valid writable 4096B-aligned memory.
unsafe fn pread_all_odirect(
    file: &DirectFile,
    file_offset: u64,
    dst: *mut u8,
    aligned_len: usize,
    expected_bytes: usize,
) -> Result<usize, MemError> {
    debug_assert!(expected_bytes <= aligned_len);
    let align = KEW_ALIGN_BYTES as usize;
    let mut total = 0usize;
    while total < expected_bytes {
        let cur_off = file_offset
            .checked_add(total as u64)
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("O_DIRECT pread offset overflow".into()))?;
        let rem = aligned_len - total;
        // SAFETY: Caller guarantees `[dst, dst + aligned_len)` is writable 4096B-aligned memory
        // and `cur_off` / `rem` are 4096B-aligned whenever `total` is aligned.
        let rc = unsafe { pread_fd(file.raw_fd(), dst.add(total).cast::<c_void>(), rem, cur_off) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(MemError::Os { op: "pread(OdirectStreamReader)", source: err });
        }
        if rc == 0 {
            break;
        }
        total += rc as usize;
        // On Linux `O_DIRECT`, a short non-aligned read count only occurs at EOF; do not issue
        // a follow-up unaligned `pread` (which would fail with `EINVAL`).
        if total < expected_bytes && (total % align) != 0 {
            break;
        }
    }
    if total < expected_bytes {
        return Err(MemError::Os {
            op: "pread(OdirectStreamReader)",
            source: std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "short O_DIRECT read on `{}` at offset {file_offset}: got {total}/{expected_bytes} B",
                    file.path()
                ),
            ),
        });
    }
    if total < aligned_len {
        // SAFETY: `total < aligned_len` and `[dst, dst + aligned_len)` is writable memory.
        unsafe {
            std::ptr::write_bytes(dst.add(total), 0, aligned_len - total);
        }
    }
    Ok(total)
}

enum StreamWriterBackend {
    Direct { file: DirectFile, stage: AlignedBuf, stage_used: usize, disk_off: u64 },
    Buffered { file: File },
}

/// Zero-double-buffer atomic streaming `O_DIRECT` file writer (Lesson #7).
///
/// - Writes 4096B-aligned payload buffers at 4096B-aligned file offsets directly via up to
///   16 MiB (`SPILL_CHUNK_BYTES`) `O_DIRECT` transfers with zero staging copies and zero full-file
///   heap buffering (`hwm_delta_mib <= 0.2 MiB`).
/// - Buffers small headers/unaligned tails in a single reusable 64 KiB `AlignedBuf`.
/// - Falls back seamlessly to `POSIX_FADV_DONTNEED` buffered writes on `tmpfs` (`EINVAL`/`EOPNOTSUPP`).
/// - Atomically `fsync`s and `rename`s an RAII-guarded sibling `.tmp` file onto `target_path`.
pub struct OdirectStreamWriter {
    target_path: PathBuf,
    tmp_path: PathBuf,
    tmp_guard: TempFileGuard,
    backend: StreamWriterBackend,
    logical_len: u64,
}

impl OdirectStreamWriter {
    pub fn create_atomic(path: &Path) -> Result<Self, MemError> {
        if path.as_os_str().is_empty() {
            return Err(MemError::InvalidArgument("OdirectStreamWriter requires a non-empty path".into()));
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|source| MemError::Os { op: "create_dir_all(OdirectStreamWriter)", source })?;
        }
        let tmp_path = unique_temp_sibling(path, "spill.tmp");
        let tmp_guard = TempFileGuard::new(tmp_path.clone());
        let backend = match DirectFile::create_readwrite(&tmp_path) {
            Ok(file) => {
                let stage = AlignedBuf::new(STREAM_STAGE_BYTES, KEW_ALIGN_BYTES as usize)?;
                StreamWriterBackend::Direct { file, stage, stage_used: 0, disk_off: 0 }
            }
            Err(e) if is_odirect_unsupported(&e) => {
                let file = File::create(&tmp_path)
                    .map_err(|source| MemError::Os { op: "create(OdirectStreamWriter::buffered)", source })?;
                StreamWriterBackend::Buffered { file }
            }
            Err(e) => return Err(e),
        };
        Ok(Self { target_path: path.to_path_buf(), tmp_path, tmp_guard, backend, logical_len: 0 })
    }

    pub fn logical_len(&self) -> u64 {
        self.logical_len
    }

    pub fn write_all(&mut self, mut data: &[u8]) -> Result<(), MemError> {
        if data.is_empty() {
            return Ok(());
        }
        let align = KEW_ALIGN_BYTES as usize;
        match &mut self.backend {
            StreamWriterBackend::Direct { file, stage, stage_used, disk_off } => {
                // Zero-copy 16 MiB direct fast path when file offset & source buffer are 4096B-aligned.
                if *stage_used == 0
                    && (*disk_off % KEW_ALIGN_BYTES == 0)
                    && (data.as_ptr() as usize) % align == 0
                    && data.len() >= align
                {
                    let direct_len = data.len() & !(align - 1);
                    let mut off = 0usize;
                    while off < direct_len {
                        let take = (direct_len - off).min(SPILL_CHUNK_BYTES);
                        // SAFETY: `data[off..off + take]` is valid readable 4096B-aligned memory.
                        pwrite_all_odirect(file, *disk_off, unsafe { data.as_ptr().add(off) }, take)?;
                        *disk_off = disk_off.saturating_add(take as u64);
                        self.logical_len = self.logical_len.saturating_add(take as u64);
                        off += take;
                    }
                    data = &data[direct_len..];
                    if data.is_empty() {
                        return Ok(());
                    }
                }
                while !data.is_empty() {
                    let cap = stage.len() - *stage_used;
                    let take = data.len().min(cap);
                    stage.as_mut_slice()[*stage_used..*stage_used + take].copy_from_slice(&data[..take]);
                    *stage_used += take;
                    self.logical_len = self.logical_len.saturating_add(take as u64);
                    data = &data[take..];
                    if *stage_used == stage.len() {
                        pwrite_all_odirect(file, *disk_off, stage.as_ptr(), stage.len())?;
                        *disk_off = disk_off.saturating_add(stage.len() as u64);
                        *stage_used = 0;
                    }
                }
            }
            StreamWriterBackend::Buffered { file } => {
                let mut off = 0usize;
                while off < data.len() {
                    let take = (data.len() - off).min(SPILL_CHUNK_BYTES);
                    file.write_all(&data[off..off + take])
                        .map_err(|source| MemError::Os { op: "write(OdirectStreamWriter::buffered)", source })?;
                    fadvise_dontneed(file, self.logical_len, take as u64);
                    self.logical_len = self.logical_len.saturating_add(take as u64);
                    off += take;
                }
            }
        }
        Ok(())
    }

    /// Pads zeros to the next 4096-byte boundary and flushes the staging buffer so the next
    /// 4096B-aligned payload write hits the zero-copy 16 MiB `O_DIRECT` fast path.
    pub fn align_to_block(&mut self) -> Result<(), MemError> {
        let align = KEW_ALIGN_BYTES as usize;
        let rem = (self.logical_len % KEW_ALIGN_BYTES) as usize;
        let pad = if rem == 0 { 0 } else { align - rem };
        if pad > 0 {
            let zeros = [0u8; 4096];
            self.write_all(&zeros[..pad])?;
        }
        if let StreamWriterBackend::Direct { file, stage, stage_used, disk_off } = &mut self.backend {
            if *stage_used > 0 {
                debug_assert_eq!(*stage_used % align, 0);
                pwrite_all_odirect(file, *disk_off, stage.as_ptr(), *stage_used)?;
                *disk_off = disk_off.saturating_add(*stage_used as u64);
                *stage_used = 0;
            }
        }
        Ok(())
    }

    /// Flushes remaining bytes, truncates `< 4 KiB` alignment tail, `fsync`s, and atomically
    /// renames the temp file onto the target path. Returns exact `logical_len` written.
    pub fn finish(mut self) -> Result<u64, MemError> {
        match self.backend {
            StreamWriterBackend::Direct { file, mut stage, stage_used, disk_off } => {
                if stage_used > 0 {
                    let disk_len =
                        align_up(stage_used as u64, KEW_ALIGN_BYTES).and_then(|v| usize::try_from(v).ok()).ok_or_else(
                            || MemError::InvalidArgument("OdirectStreamWriter tail align overflow".into()),
                        )?;
                    stage.as_mut_slice()[stage_used..disk_len].fill(0);
                    pwrite_all_odirect(&file, disk_off, stage.as_ptr(), disk_len)?;
                }
                if self.logical_len % KEW_ALIGN_BYTES != 0 {
                    file.set_len(self.logical_len)?;
                }
                file.sync_all()?;
                drop(file);
            }
            StreamWriterBackend::Buffered { file } => {
                file.sync_all().map_err(|source| MemError::Os { op: "sync_all(OdirectStreamWriter)", source })?;
                drop(file);
            }
        }
        std::fs::rename(&self.tmp_path, &self.target_path)
            .map_err(|source| MemError::Os { op: "rename(OdirectStreamWriter)", source })?;
        self.tmp_guard.disarm();
        fsync_parent_dir(&self.target_path);
        Ok(self.logical_len)
    }
}

enum StreamReaderBackend {
    Direct { file: DirectFile, stage: AlignedBuf, stage_pos: usize, stage_valid: usize, disk_off: u64 },
    Buffered { file: File },
}

/// Zero-double-buffer streaming `O_DIRECT` file reader (Lesson #7).
///
/// Streams 4096B-aligned payloads directly into destination buffers via up to 16 MiB `O_DIRECT`
/// `pread` chunks (zero full-file heap copy, `hwm_delta_mib <= 0.2 MiB`), using only a single
/// reusable 64 KiB `AlignedBuf` for headers and unaligned tails.
pub struct OdirectStreamReader {
    path: PathBuf,
    backend: StreamReaderBackend,
    file_len: u64,
    logical_pos: u64,
}

impl OdirectStreamReader {
    pub fn open(path: &Path) -> Result<Self, MemError> {
        match DirectFile::open_readonly(path) {
            Ok(file) => {
                let file_len = file.file_len()?;
                let stage = AlignedBuf::new(STREAM_STAGE_BYTES, KEW_ALIGN_BYTES as usize)?;
                Ok(Self {
                    path: path.to_path_buf(),
                    backend: StreamReaderBackend::Direct { file, stage, stage_pos: 0, stage_valid: 0, disk_off: 0 },
                    file_len,
                    logical_pos: 0,
                })
            }
            Err(e) if is_odirect_unsupported(&e) => {
                let file = File::open(path)
                    .map_err(|source| MemError::Os { op: "open(OdirectStreamReader::buffered)", source })?;
                let file_len = file
                    .metadata()
                    .map_err(|source| MemError::Os { op: "fstat(OdirectStreamReader::buffered)", source })?
                    .len();
                Ok(Self {
                    path: path.to_path_buf(),
                    backend: StreamReaderBackend::Buffered { file },
                    file_len,
                    logical_pos: 0,
                })
            }
            Err(e) => Err(e),
        }
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn logical_pos(&self) -> u64 {
        self.logical_pos
    }

    pub fn remaining(&self) -> u64 {
        self.file_len.saturating_sub(self.logical_pos)
    }

    pub fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), MemError> {
        // SAFETY: Every `&mut [u8]` has identical layout to `&mut [MaybeUninit<u8>]`, and
        // `read_exact_uninit` only writes initialized bytes into `dst` (never uninitialized bytes).
        let uninit = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), dst.len()) };
        self.read_exact_uninit(uninit)
    }

    /// Reads exactly `dst.len()` bytes into potentially uninitialized memory without ever
    /// constructing `&mut [u8]` over uninitialized bytes.
    fn read_exact_uninit(&mut self, mut dst: &mut [MaybeUninit<u8>]) -> Result<(), MemError> {
        if dst.is_empty() {
            return Ok(());
        }
        if (dst.len() as u64) > self.remaining() {
            return Err(MemError::InvalidArgument(format!(
                "unexpected EOF reading `{}` at offset {}/{} (requested {} B)",
                self.path.display(),
                self.logical_pos,
                self.file_len,
                dst.len()
            )));
        }
        let align = KEW_ALIGN_BYTES as usize;
        match &mut self.backend {
            StreamReaderBackend::Direct { file, stage, stage_pos, stage_valid, disk_off } => {
                while !dst.is_empty() {
                    if *stage_pos < *stage_valid {
                        let avail = *stage_valid - *stage_pos;
                        let take = dst.len().min(avail);
                        // SAFETY: `stage[*stage_pos..+take]` is initialized and disjoint from `dst[..take]`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                stage.as_ptr().add(*stage_pos),
                                dst.as_mut_ptr().cast::<u8>(),
                                take,
                            );
                        }
                        *stage_pos += take;
                        self.logical_pos = self.logical_pos.saturating_add(take as u64);
                        dst = &mut dst[take..];
                        continue;
                    }
                    // Stage empty: use zero-copy 16 MiB direct pread when aligned!
                    let avail_aligned = ((self.file_len - self.logical_pos) & !(KEW_ALIGN_BYTES - 1)) as usize;
                    let direct_len = (dst.len() & !(align - 1)).min(avail_aligned);
                    if direct_len >= align
                        && (*disk_off % KEW_ALIGN_BYTES == 0)
                        && (dst.as_mut_ptr() as usize) % align == 0
                    {
                        let mut off = 0usize;
                        while off < direct_len {
                            let take = (direct_len - off).min(SPILL_CHUNK_BYTES);
                            // SAFETY: `dst[off..off + take]` is valid writable 4096B-aligned memory.
                            let _ = unsafe {
                                pread_all_odirect(file, *disk_off, dst.as_mut_ptr().cast::<u8>().add(off), take, take)?
                            };
                            *disk_off = disk_off.saturating_add(take as u64);
                            self.logical_pos = self.logical_pos.saturating_add(take as u64);
                            off += take;
                        }
                        dst = &mut dst[direct_len..];
                        continue;
                    }
                    // Refill the 64 KiB staging buffer via 4096B-aligned O_DIRECT pread.
                    let rem_file = self.file_len.saturating_sub(*disk_off);
                    if rem_file == 0 {
                        return Err(MemError::InvalidArgument(format!(
                            "unexpected EOF reading `{}` at offset {}/{}",
                            self.path.display(),
                            self.logical_pos,
                            self.file_len
                        )));
                    }
                    let expected_bytes = rem_file.min(stage.len() as u64) as usize;
                    let req_len = align_up(expected_bytes as u64, KEW_ALIGN_BYTES)
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| MemError::InvalidArgument("OdirectStreamReader stage align overflow".into()))?;
                    // SAFETY: `stage` is a 4096B-aligned writable `AlignedBuf` with `stage.len() >= req_len`.
                    let got =
                        unsafe { pread_all_odirect(file, *disk_off, stage.as_mut_ptr(), req_len, expected_bytes)? };
                    let valid = got.min(expected_bytes);
                    *stage_pos = 0;
                    *stage_valid = valid;
                    *disk_off = disk_off.saturating_add(valid as u64);
                }
            }
            StreamReaderBackend::Buffered { file } => {
                let mut off = 0usize;
                while off < dst.len() {
                    let take = (dst.len() - off).min(SPILL_CHUNK_BYTES);
                    // SAFETY: `dst[off..off + take]` is valid writable memory; `pread_exact_raw`
                    // writes directly without forming `&mut [u8]` over uninitialized bytes.
                    unsafe {
                        pread_exact_raw(
                            file.as_raw_fd(),
                            dst.as_mut_ptr().cast::<u8>().add(off),
                            take,
                            self.logical_pos,
                            "pread(OdirectStreamReader::buffered)",
                        )?;
                    }
                    fadvise_dontneed(file, self.logical_pos, take as u64);
                    self.logical_pos = self.logical_pos.saturating_add(take as u64);
                    off += take;
                }
            }
        }
        Ok(())
    }

    /// Allocates a single [`PageAlignedBytes`] of `len` bytes and streams directly into it via
    /// zero-copy 16 MiB `O_DIRECT` chunks (zero temporary heap copy, zero pre-zeroing pass,
    /// and strictly sound with respect to uninitialized memory).
    pub fn read_page_aligned_bytes(&mut self, len: usize) -> Result<PageAlignedBytes, MemError> {
        if (len as u64) > self.remaining() {
            return Err(MemError::InvalidArgument(format!(
                "unexpected EOF reading `{}` payload ({len} B > remaining {} B)",
                self.path.display(),
                self.remaining()
            )));
        }
        let align = KEW_ALIGN_BYTES as usize;
        if len < align {
            let mut small = vec![0u8; len];
            self.read_exact(&mut small)?;
            return Ok(PageAlignedBytes { storage: PageAlignedStorage::Small(small), len });
        }
        let alloc_len = align_up(len as u64, KEW_ALIGN_BYTES)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| MemError::InvalidArgument("PageAlignedBytes size overflow".into()))?;
        let mut alloc = UninitAlignedAlloc::new(alloc_len, align, "posix_memalign(read_page_aligned_bytes)")?;
        self.read_exact_uninit(alloc.as_uninit_slice_mut(len))?;
        if len < alloc_len {
            // SAFETY: `[len, alloc_len)` is within the newly allocated `alloc_len`-byte buffer.
            unsafe {
                std::ptr::write_bytes(alloc.ptr.add(len), 0, alloc_len - len);
            }
        }
        // SAFETY: `[0..len)` was completely initialized by `read_exact_uninit` and `[len..alloc_len)` was zeroed.
        let abuf = unsafe { alloc.assume_init() };
        Ok(PageAlignedBytes { storage: PageAlignedStorage::Aligned(abuf), len })
    }

    /// Skips `< 4 KiB` zero-padding bytes up to the next 4096-byte boundary.
    pub fn align_to_block(&mut self) -> Result<(), MemError> {
        let rem = (self.logical_pos % KEW_ALIGN_BYTES) as usize;
        if rem == 0 {
            return Ok(());
        }
        let pad = (KEW_ALIGN_BYTES as usize) - rem;
        let mut sink = [0u8; 4096];
        self.read_exact(&mut sink[..pad])
    }
}

#[cfg(test)]
pub(crate) fn write_bytes_odirect_atomic_with_simulated_errno(
    path: &Path,
    data: &[u8],
    errno: i32,
) -> Result<u64, MemError> {
    write_bytes_odirect_atomic_impl(path, data, Some(errno))
}

#[cfg(test)]
pub(crate) fn read_bytes_odirect_with_simulated_errno(path: &Path, errno: i32) -> Result<Vec<u8>, MemError> {
    read_bytes_odirect_impl(path, Some(errno))
}

#[cfg(test)]
mod stream_unit_tests {
    use super::*;

    fn test_temp_dir(tag: &str) -> PathBuf {
        let root = std::env::var_os("KAZE_EDGE_SPILL_DIR")
            .map(PathBuf::from)
            .filter(|p| std::fs::create_dir_all(p).is_ok())
            .unwrap_or_else(|| std::env::temp_dir().join("kaze-edge-nvme-unit"));
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = root.join(format!("{tag}_{}_{}", std::process::id(), seq));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir nvme unit test dir");
        dir
    }

    #[test]
    fn odirect_stream_writer_and_reader_handle_unaligned_and_aligned_payloads() {
        let dir = test_temp_dir("stream_roundtrip");
        let path = dir.join("stream.bin");

        let hdr: Vec<u8> = (0..13usize).map(|i| (i as u8).wrapping_mul(7).wrapping_add(3)).collect();
        let mid = PageAlignedBytes::from_slice(
            &(0..(64 * 1024 + 513usize)).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect::<Vec<u8>>(),
        )
        .expect("alloc mid PageAlignedBytes");
        let tail: Vec<u8> = (0..5000usize).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();

        let mut writer = OdirectStreamWriter::create_atomic(&path).expect("create stream writer");
        writer.write_all(&hdr).expect("write hdr");
        writer.align_to_block().expect("align after hdr");
        assert_eq!(writer.logical_len(), 4096);
        writer.write_all(mid.as_slice()).expect("write mid");
        writer.align_to_block().expect("align after mid");
        writer.write_all(&tail).expect("write unaligned tail");
        let total = writer.finish().expect("finish stream writer");
        assert_eq!(total, std::fs::metadata(&path).expect("stat").len());
        assert_ne!(total % 4096, 0, "file must end at unaligned length to exercise short-EOF O_DIRECT path");

        // Read back via `read_exact` and `read_page_aligned_bytes`.
        let mut reader = OdirectStreamReader::open(&path).expect("open stream reader");
        assert_eq!(reader.file_len(), total);
        let mut got_hdr = vec![0u8; hdr.len()];
        reader.read_exact(&mut got_hdr).expect("read hdr");
        assert_eq!(got_hdr, hdr);
        reader.align_to_block().expect("align reader after hdr");
        let got_mid = reader.read_page_aligned_bytes(mid.len()).expect("read mid PageAlignedBytes");
        assert_eq!(got_mid.as_slice(), mid.as_slice());
        reader.align_to_block().expect("align reader after mid");
        let got_tail = reader.read_page_aligned_bytes(tail.len()).expect("read unaligned tail PageAlignedBytes");
        assert_eq!(got_tail.as_slice(), tail.as_slice());
        assert_eq!(reader.remaining(), 0);

        // Reading past EOF fails closed.
        let mut extra = [0u8; 1];
        assert!(reader.read_exact(&mut extra).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pread_all_odirect_zero_fills_short_eof_and_rejects_truncated_expected_bytes() {
        let dir = test_temp_dir("pread_short_eof");
        let path = dir.join("unpadded.bin");
        let payload: Vec<u8> = (0..5000usize).map(|i| ((i * 17 + 1) & 0xFF) as u8).collect();
        std::fs::write(&path, &payload).expect("write unpadded file");

        if let Ok(df) = DirectFile::open_readonly(&path) {
            let mut buf = AlignedBuf::new(8192, 4096).expect("alloc 8 KiB aligned buf");
            buf.as_mut_slice().fill(0xEE);

            // Reading 5000 expected logical bytes into an 8192B aligned buffer succeeds and zero-fills [5000..8192).
            // SAFETY: `buf` is a 4096B-aligned 8192B writable buffer.
            let got =
                unsafe { pread_all_odirect(&df, 0, buf.as_mut_ptr(), 8192, 5000) }.expect("short-EOF padded read");
            assert_eq!(got, 5000);
            assert_eq!(&buf.as_slice()[..5000], payload.as_slice());
            assert!(buf.as_slice()[5000..8192].iter().all(|&b| b == 0), "tail past EOF must be zero-filled");

            // Requesting more logical bytes than exist MUST return UnexpectedEof (not EINVAL).
            // SAFETY: `buf` is a 4096B-aligned 8192B writable buffer.
            let err = unsafe { pread_all_odirect(&df, 0, buf.as_mut_ptr(), 8192, 6000) }
                .expect_err("truncated read must return UnexpectedEof");
            assert!(
                matches!(err, MemError::Os { ref source, .. } if source.kind() == std::io::ErrorKind::UnexpectedEof),
                "expected UnexpectedEof, got {err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn odirect_atomic_fallback_handles_einval_eopnotsupp_and_propagates_eacces() {
        let dir = test_temp_dir("odirect_sim_errno");
        let make_payload = |len: usize, seed: u8| -> Vec<u8> {
            (0..len).map(|i| ((i.wrapping_mul(31).wrapping_add(seed as usize) ^ (i >> 9)) & 0xFF) as u8).collect()
        };
        for &(len, seed) in &[(0usize, 21u8), (13, 22), (4097, 23), (5 * 1024 * 1024 + 17, 24)] {
            let payload = make_payload(len, seed);
            for sim_errno in [EINVAL, EOPNOTSUPP] {
                let fb_path = dir.join(format!("fallback_{sim_errno}_{len}.spill"));
                assert_eq!(
                    write_bytes_odirect_atomic_with_simulated_errno(&fb_path, &payload, sim_errno).unwrap(),
                    len as u64
                );
                assert_eq!(std::fs::metadata(&fb_path).unwrap().len(), len as u64);
                let got_fb = read_bytes_odirect_with_simulated_errno(&fb_path, sim_errno).unwrap();
                assert_eq!(got_fb, payload, "fallback errno {sim_errno} mismatch for {len} B");
                let got_direct = read_bytes_odirect(&fb_path).unwrap();
                assert_eq!(got_direct, payload);
            }
        }
        // Non-fallback errno (EACCES = 13) must propagate rather than silently falling back.
        let eacces_path = dir.join("eacces.spill");
        assert!(write_bytes_odirect_atomic_with_simulated_errno(&eacces_path, b"abc", 13).is_err());
        assert!(read_bytes_odirect_with_simulated_errno(&eacces_path, 13).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gather_scratch_reuses_stage_allocation_across_calls() {
        let dir = test_temp_dir("gather_scratch_reuse");
        let path = dir.join("tbl.bin");
        let data: Vec<u8> = (0..16_384usize).map(|i| ((i * 23 + 9) & 0xFF) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        if let Ok(backing) = NvmeBacking::open_existing(path, 0, 16_384, 16_384, 4096, false) {
            let engine = NvmeDirectEngine::new(IoEngine::Auto, 16, 4096).unwrap();
            let mut dst = vec![0u8; 2 * 128];
            // SAFETY: `dst` holds 256 writable bytes.
            unsafe { engine.gather_fixed(&backing, &[64, 4096 + 64], 128, dst.as_mut_ptr(), None) }.unwrap();
            let ptr1 = engine.gather_scratch_stage_ptr().expect("scratch allocated on first gather");
            // SAFETY: `dst` holds 256 writable bytes.
            unsafe { engine.gather_fixed(&backing, &[128, 8192 + 128], 128, dst.as_mut_ptr(), None) }.unwrap();
            let ptr2 = engine.gather_scratch_stage_ptr().expect("scratch retained on second gather");
            assert_eq!(ptr1, ptr2, "steady-state gather_fixed must reuse scratch AlignedBuf (0 allocs)");
            assert_eq!(&dst[0..128], &data[128..256]);
            assert_eq!(&dst[128..256], &data[8192 + 128..8192 + 256]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
