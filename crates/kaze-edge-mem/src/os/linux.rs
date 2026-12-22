//! Linux syscall backend: anonymous `mmap`/`munmap`, THP `madvise`, `posix_fadvise`,
//! `SYS_mbind`, `SYS_move_pages`, `io_uring`, Linux AIO, `O_DIRECT` file I/O, CPU affinity,
//! dynamic shared library loading (`DynLib`), sysfs NUMA/PCIe discovery, and `/proc` probes.
//!
//! Zero `libnuma` link dependency and NEVER calls POSIX `mlock()` (which fails under
//! restricted `ulimit -l`).

use crate::MemError;
use kaze_edge_manifest::NumaPolicy;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CStr, CString};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::Path;
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
mod arch {
    use std::ffi::{c_int, c_long};

    // Linux x86_64 syscall numbers
    pub const SYS_IO_SETUP: c_long = 206;
    pub const SYS_IO_DESTROY: c_long = 207;
    pub const SYS_IO_GETEVENTS: c_long = 208;
    pub const SYS_IO_SUBMIT: c_long = 209;
    pub const SYS_MBIND: c_long = 237;
    pub const SYS_MOVE_PAGES: c_long = 279;
    pub const SYS_IO_URING_SETUP: c_long = 425;
    pub const SYS_IO_URING_ENTER: c_long = 426;

    // Linux x86_64 fcntl / mmap / madvise / fadvise / sysconf constants
    pub const O_RDONLY: c_int = 0x0;
    pub const O_RDWR: c_int = 0x2;
    pub const O_CREAT: c_int = 0x40;
    pub const O_TRUNC: c_int = 0x200;
    pub const O_DIRECT: c_int = 0x4000;

    pub const PROT_READ: c_int = 0x1;
    pub const PROT_WRITE: c_int = 0x2;
    pub const MAP_SHARED: c_int = 0x01;
    pub const MAP_PRIVATE: c_int = 0x02;
    pub const MAP_ANONYMOUS: c_int = 0x20;
    pub const MAP_POPULATE: c_int = 0x8000;
    pub const MADV_RANDOM: c_int = 1;
    pub const MADV_DONTNEED: c_int = 4;
    pub const MADV_HUGEPAGE: c_int = 14;
    pub const POSIX_FADV_DONTNEED: c_int = 4;
    pub const _SC_PAGESIZE: c_int = 30;
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use std::ffi::{c_int, c_long};

    // Linux aarch64 (asm-generic) syscall numbers
    pub const SYS_IO_SETUP: c_long = 0;
    pub const SYS_IO_DESTROY: c_long = 1;
    pub const SYS_IO_SUBMIT: c_long = 2;
    pub const SYS_IO_GETEVENTS: c_long = 4;
    pub const SYS_MBIND: c_long = 235;
    pub const SYS_MOVE_PAGES: c_long = 239;
    pub const SYS_IO_URING_SETUP: c_long = 425;
    pub const SYS_IO_URING_ENTER: c_long = 426;

    // Linux aarch64 fcntl / mmap / madvise / fadvise / sysconf constants
    pub const O_RDONLY: c_int = 0x0;
    pub const O_RDWR: c_int = 0x2;
    pub const O_CREAT: c_int = 0x40;
    pub const O_TRUNC: c_int = 0x200;
    pub const O_DIRECT: c_int = 0x10000;

    pub const PROT_READ: c_int = 0x1;
    pub const PROT_WRITE: c_int = 0x2;
    pub const MAP_SHARED: c_int = 0x01;
    pub const MAP_PRIVATE: c_int = 0x02;
    pub const MAP_ANONYMOUS: c_int = 0x20;
    pub const MAP_POPULATE: c_int = 0x8000;
    pub const MADV_RANDOM: c_int = 1;
    pub const MADV_DONTNEED: c_int = 4;
    pub const MADV_HUGEPAGE: c_int = 14;
    pub const POSIX_FADV_DONTNEED: c_int = 4;
    pub const _SC_PAGESIZE: c_int = 30;
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("kaze-edge-mem Linux OS backend currently supports x86_64 and aarch64");

pub use arch::*;

/// Sentinel returned by `mmap` on error.
pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

// Memory policy constants (<linux/mempolicy.h>), typed as `c_ulong` to match LP64 `syscall(2)` ABI.
pub const MPOL_DEFAULT: c_ulong = 0;
pub const MPOL_BIND: c_ulong = 2;
pub const MPOL_INTERLEAVE: c_ulong = 3;
pub const MPOL_MF_STRICT: c_ulong = 1 << 0;
pub const MPOL_MF_MOVE: c_ulong = 1 << 1;

// Dynamic loader flags (<dlfcn.h>)
const RTLD_LOCAL: c_int = 0x00000;
const RTLD_NOW: c_int = 0x00002;

/// `maxnode` passed to `SYS_mbind` for a 64-bit `c_ulong` nodemask covering nodes `0..=63`.
/// Linux `mbind(2)` interprets `maxnode` as `1 + highest_node_id`, so `65` is required to include node 63.
const MBIND_MAXNODE_64BIT: usize = 65;

#[repr(C)]
struct CpuSet {
    bits: [u64; 16], // 1024 CPUs (matches glibc LP64 `cpu_set_t`)
}

unsafe extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn dup(oldfd: c_int) -> c_int;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn pwrite(fd: c_int, buf: *const c_void, count: usize, offset: i64) -> isize;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    fn fsync(fd: c_int) -> c_int;
    fn unlink(path: *const c_char) -> c_int;
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
    fn free(ptr: *mut c_void);
    fn mmap(addr: *mut c_void, length: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn syscall(num: c_long, ...) -> c_long;
    fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const CpuSet) -> c_int;
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Thin wrapper around POSIX `open(2)`.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string.
pub unsafe fn open_file(path: *const c_char, oflag: c_int, mode: c_uint) -> c_int {
    // SAFETY: Caller guarantees `path` is a valid NUL-terminated C string.
    unsafe { open(path, oflag, mode) }
}

/// Thin wrapper around POSIX `close(2)`.
///
/// # Safety
/// `fd` must be a valid open file descriptor owned by the caller and not closed again afterward.
pub unsafe fn close_fd(fd: c_int) -> c_int {
    // SAFETY: Caller guarantees exclusive ownership of live `fd`.
    unsafe { close(fd) }
}

/// Thin wrapper around POSIX `pread(2)`.
///
/// # Safety
/// `[buf, buf + count)` must be valid writable memory.
pub unsafe fn pread_fd(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize {
    // SAFETY: Caller guarantees `buf` points to `count` writable bytes.
    unsafe { pread(fd, buf, count, offset) }
}

/// Thin wrapper around POSIX `pwrite(2)`.
///
/// # Safety
/// `[buf, buf + count)` must be valid readable memory.
pub unsafe fn pwrite_fd(fd: c_int, buf: *const c_void, count: usize, offset: i64) -> isize {
    // SAFETY: Caller guarantees `buf` points to `count` readable bytes.
    unsafe { pwrite(fd, buf, count, offset) }
}

/// Thin wrapper around POSIX `ftruncate(2)`.
///
/// # Safety
/// `fd` must be a valid open writable file descriptor.
pub unsafe fn ftruncate_fd(fd: c_int, length: i64) -> c_int {
    // SAFETY: Caller guarantees `fd` is a valid open writable descriptor.
    unsafe { ftruncate(fd, length) }
}

/// Thin wrapper around POSIX `fsync(2)`.
///
/// # Safety
/// `fd` must be a valid open file descriptor.
pub unsafe fn fsync_fd(fd: c_int) -> c_int {
    // SAFETY: Caller guarantees `fd` is a valid open descriptor.
    unsafe { fsync(fd) }
}

/// Queries the exact byte length of an open file descriptor via `fstat` (zero path TOCTOU and
/// zero architecture-dependent `struct stat` layout assumptions).
///
/// # Safety
/// `fd` must be a valid open file descriptor.
pub unsafe fn fd_file_len(fd: c_int) -> Result<u64, MemError> {
    // SAFETY: Caller guarantees `fd` is a valid open descriptor; `dup` returns a fresh
    // descriptor referring to the same open file description without closing `fd`.
    let dup_fd = unsafe { dup(fd) };
    if dup_fd < 0 {
        return Err(MemError::Os { op: "dup(fd_file_len)", source: io::Error::last_os_error() });
    }
    // SAFETY: `dup_fd` is a newly created exclusively owned descriptor closed when `file` drops.
    let file = unsafe { File::from_raw_fd(dup_fd) };
    let meta = file.metadata().map_err(|source| MemError::Os { op: "fstat(fd_file_len)", source })?;
    Ok(meta.len())
}

/// Thin wrapper around POSIX `unlink(2)`.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string.
pub unsafe fn unlink_path(path: *const c_char) -> c_int {
    // SAFETY: Caller guarantees `path` is a valid NUL-terminated C string.
    unsafe { unlink(path) }
}

/// Thin wrapper around POSIX `posix_memalign(3)`.
///
/// # Safety
/// `memptr` must be valid writable storage and `alignment` must be a power-of-two multiple of `size_of::<*mut c_void>()`.
pub unsafe fn posix_memalign_raw(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int {
    // SAFETY: Caller guarantees valid `memptr` and alignment precondition.
    unsafe { posix_memalign(memptr, alignment, size) }
}

/// Thin wrapper around C `free(3)`.
///
/// # Safety
/// `ptr` must be null or a live allocation returned by `malloc`/`posix_memalign` and not used afterward.
pub unsafe fn free_raw(ptr: *mut c_void) {
    // SAFETY: Caller guarantees `ptr` came from the C allocator and is freed at most once.
    unsafe { free(ptr) }
}

/// Thin wrapper around POSIX `mmap(2)`.
///
/// # Safety
/// Caller must pass valid `mmap` parameters and manage the resulting mapping lifetime.
pub unsafe fn mmap_raw(
    addr: *mut c_void,
    length: usize,
    prot: c_int,
    flags: c_int,
    fd: c_int,
    offset: i64,
) -> *mut c_void {
    // SAFETY: Caller upholds all Linux `mmap(2)` invariants.
    unsafe { mmap(addr, length, prot, flags, fd, offset) }
}

/// Thin wrapper around POSIX `munmap(2)`.
///
/// # Safety
/// `[addr, addr + length)` must be a live mapping no longer referenced by any thread.
pub unsafe fn munmap_raw(addr: *mut c_void, length: usize) -> c_int {
    // SAFETY: Caller guarantees `[addr, addr + length)` is a live mapping safe to unmap.
    unsafe { munmap(addr, length) }
}

/// Raw Linux `io_uring_setup(2)` syscall wrapper.
///
/// # Safety
/// `params` must point to a valid zero-initialized `io_uring_params` structure.
pub unsafe fn io_uring_setup_raw(entries: c_uint, params: *mut c_void) -> c_long {
    // SAFETY: Caller guarantees `params` matches the Linux `io_uring_params` ABI; integer args
    // are widened to `c_ulong` for variadic `syscall(2)` LP64 ABI hygiene.
    unsafe { syscall(SYS_IO_URING_SETUP, entries as c_ulong, params) }
}

/// Raw Linux `io_uring_enter(2)` syscall wrapper.
///
/// # Safety
/// `ring_fd` must be a live `io_uring` fd and any submitted SQEs must reference valid I/O buffers.
pub unsafe fn io_uring_enter_raw(ring_fd: c_int, to_submit: c_uint, min_complete: c_uint, flags: c_uint) -> c_long {
    // SAFETY: Caller guarantees `ring_fd` and queued SQEs are valid; `sig = null, sigsz = 0`,
    // with all integer variadic arguments widened to `c_ulong`/`usize`.
    unsafe {
        syscall(
            SYS_IO_URING_ENTER,
            ring_fd as c_ulong,
            to_submit as c_ulong,
            min_complete as c_ulong,
            flags as c_ulong,
            std::ptr::null::<c_void>(),
            0usize,
        )
    }
}

/// Raw Linux `io_setup(2)` syscall wrapper.
///
/// # Safety
/// `ctx_id` must point to zero-initialized writable `aio_context_t` storage.
pub unsafe fn io_setup_raw(nr_events: c_uint, ctx_id: *mut c_ulong) -> c_long {
    // SAFETY: Caller guarantees `ctx_id` points to valid zeroed storage.
    unsafe { syscall(SYS_IO_SETUP, nr_events as c_ulong, ctx_id) }
}

/// Raw Linux `io_destroy(2)` syscall wrapper.
///
/// # Safety
/// `ctx_id` must be a live Linux AIO context created by `io_setup_raw` and not used afterward.
pub unsafe fn io_destroy_raw(ctx_id: c_ulong) -> c_long {
    // SAFETY: Caller guarantees `ctx_id` is owned and destroyed once.
    unsafe { syscall(SYS_IO_DESTROY, ctx_id) }
}

/// Raw Linux `io_submit(2)` syscall wrapper.
///
/// # Safety
/// `iocbpp` must point to `nr` valid pointers to live `iocb` structures whose buffers outlive completion.
pub unsafe fn io_submit_raw(ctx_id: c_ulong, nr: c_long, iocbpp: *mut *mut c_void) -> c_long {
    // SAFETY: Caller guarantees `ctx_id`, `iocbpp`, and all referenced I/O buffers are valid.
    unsafe { syscall(SYS_IO_SUBMIT, ctx_id, nr, iocbpp) }
}

/// Raw Linux `io_getevents(2)` syscall wrapper.
///
/// # Safety
/// `events` must point to writable storage for at least `nr` `io_event` entries.
pub unsafe fn io_getevents_raw(
    ctx_id: c_ulong,
    min_nr: c_long,
    nr: c_long,
    events: *mut c_void,
    timeout: *const c_void,
) -> c_long {
    // SAFETY: Caller guarantees `ctx_id` is live and `events` holds at least `nr` entries.
    unsafe { syscall(SYS_IO_GETEVENTS, ctx_id, min_nr, nr, events, timeout) }
}

/// Pins the calling thread to a single logical CPU core via `sched_setaffinity(2)` (best-effort).
pub fn pin_current_thread_to_cpu(cpu_id: u32) -> bool {
    if (cpu_id as usize) >= 1024 {
        return false;
    }
    let mut set = CpuSet { bits: [0u64; 16] };
    set.bits[(cpu_id as usize) / 64] |= 1u64 << ((cpu_id as usize) % 64);
    // SAFETY: `pid = 0` targets the calling thread and `&set` matches `sizeof(CpuSet)`.
    unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) == 0 }
}

/// Returns the OS page size in bytes (typically 4096 on x86_64, 4096 or 65536 on aarch64).
pub fn page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query with no pointer arguments.
    let ps = unsafe { sysconf(_SC_PAGESIZE) };
    if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096
    }
}

/// Rounds `len` up to the next OS page boundary (at least 1 page), returning `None` on overflow.
pub fn page_align_up(len: usize) -> Option<usize> {
    let ps = page_size();
    let n = len.max(1);
    n.checked_add(ps - 1).map(|v| v & !(ps - 1))
}

/// Allocates anonymous private read/write pages via `mmap(MAP_PRIVATE | MAP_ANONYMOUS)`.
/// Does NOT fault or lock pages (suitable for NUMA `mbind` + Pin-After-Fill).
pub fn mmap_anonymous(len: usize) -> Result<(*mut u8, usize), MemError> {
    let mapped_len = page_align_up(len)
        .ok_or_else(|| MemError::InvalidArgument(format!("mmap length {len} overflows page alignment")))?;
    // SAFETY: `mmap` with `MAP_PRIVATE | MAP_ANONYMOUS`, `addr = null`, `fd = -1`, `offset = 0`,
    // and nonzero page-aligned `mapped_len` returns either a fresh mapping or `MAP_FAILED`.
    let ptr =
        unsafe { mmap(std::ptr::null_mut(), mapped_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
    if ptr == MAP_FAILED || ptr.is_null() {
        return Err(MemError::Os { op: "mmap(MAP_PRIVATE|MAP_ANONYMOUS)", source: std::io::Error::last_os_error() });
    }
    Ok((ptr.cast::<u8>(), mapped_len))
}

/// Releases an anonymous or file-backed `mmap` region.
///
/// # Safety
/// `ptr` and `mapped_len` must come from a prior [`mmap_anonymous`] or [`mmap_file_readonly`] call
/// and not be used afterward.
pub unsafe fn munmap_region(ptr: *mut u8, mapped_len: usize) {
    if !ptr.is_null() && mapped_len > 0 {
        // SAFETY: Caller guarantees `(ptr, mapped_len)` is a live mapping that is no longer
        // aliased or accessed.
        unsafe {
            let _ = munmap(ptr.cast::<c_void>(), mapped_len);
        }
    }
}

/// Maps `[file_offset, file_offset + byte_len)` of `file` read-only via `mmap(PROT_READ, MAP_PRIVATE)`.
///
/// Verifies file length upfront to prevent `SIGBUS` reads past EOF and aligns `file_offset` down
/// to the OS page size. Returns `(mmap_base, data_ptr, mapped_len)` where `mmap_base` and
/// `mapped_len` must be passed to [`munmap_region`] on drop.
pub fn mmap_file_readonly(
    file: &std::fs::File,
    file_offset: u64,
    byte_len: usize,
) -> Result<(*mut u8, *mut u8, usize), MemError> {
    use std::os::unix::io::AsRawFd;

    let file_len = file.metadata().map_err(|source| MemError::Os { op: "fstat(mmap_file_readonly)", source })?.len();
    let end = file_offset
        .checked_add(byte_len as u64)
        .ok_or_else(|| MemError::InvalidArgument("mmap file range overflows u64".into()))?;
    if end > file_len {
        return Err(MemError::InvalidArgument(format!(
            "mmap range [{file_offset}, {end}) exceeds file size {file_len}"
        )));
    }
    let ps = page_size() as u64;
    let aligned_off = file_offset & !(ps - 1);
    let delta = (file_offset - aligned_off) as usize;
    let total = delta
        .checked_add(byte_len)
        .ok_or_else(|| MemError::InvalidArgument("mmap length + page delta overflows usize".into()))?;
    let mapped_len = page_align_up(total)
        .ok_or_else(|| MemError::InvalidArgument(format!("mmap length {total} overflows page alignment")))?;
    let off_i64 = i64::try_from(aligned_off)
        .map_err(|_| MemError::InvalidArgument(format!("mmap offset {aligned_off} exceeds i64")))?;

    // SAFETY: `file` is a valid readable descriptor, `aligned_off` is page-aligned, `mapped_len > 0`
    // and `[file_offset, end)` is within file size. Returns either a valid read-only mapping or `MAP_FAILED`.
    let ptr = unsafe { mmap(std::ptr::null_mut(), mapped_len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), off_i64) };
    if ptr == MAP_FAILED || ptr.is_null() {
        return Err(MemError::Os { op: "mmap(PROT_READ|MAP_PRIVATE)", source: std::io::Error::last_os_error() });
    }
    let base = ptr.cast::<u8>();
    // SAFETY: `delta + byte_len <= mapped_len`, so `base.add(delta)` lies inside the mapping.
    let data_ptr = unsafe { base.add(delta) };
    Ok((base, data_ptr, mapped_len))
}

/// Advises the kernel that `[ptr, ptr + len)` will be accessed in random order, disabling
/// speculative sequential readahead that would bloat page-cache `RssFile` on indexed gather tables.
///
/// # Safety
/// `[ptr, ptr + len)` must be a valid page-aligned mapping.
pub unsafe fn advise_random(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: Caller guarantees `[ptr, ptr + len)` is a valid page-aligned mapping;
        // `MADV_RANDOM` is a pure advisory readahead hint that never invalidates memory.
        unsafe {
            let _ = madvise(ptr.cast::<c_void>(), len, MADV_RANDOM);
        }
    }
}

/// Advises the kernel to back `[ptr, ptr + len)` with 2 MiB Transparent Huge Pages (best-effort).
///
/// # Safety
/// `[ptr, ptr + len)` must be a valid page-aligned anonymous mapping.
pub unsafe fn advise_hugepage(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len >= 2 * 1024 * 1024 {
        // SAFETY: Caller guarantees `[ptr, ptr + len)` is a valid page-aligned anonymous mapping;
        // `MADV_HUGEPAGE` is an advisory hint that does not invalidate memory contents.
        unsafe {
            let _ = madvise(ptr.cast::<c_void>(), len, MADV_HUGEPAGE);
        }
    }
}

/// Discards physical pages backing `[ptr, ptr + len)` via `madvise(MADV_DONTNEED)` so subsequent
/// reads fault in fresh zero pages in O(1) without touching or pinning physical RSS.
///
/// # Safety
/// `[ptr, ptr + len)` must be a valid page-aligned, unpinned anonymous `MAP_PRIVATE` mapping
/// exclusively owned by the caller (no concurrent readers/writers or CUDA host registrations).
pub unsafe fn advise_dontneed(ptr: *mut u8, len: usize) -> Result<(), MemError> {
    if ptr.is_null() || len == 0 {
        return Ok(());
    }
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is an exclusively owned unpinned anonymous
    // private mapping; `MADV_DONTNEED` resets its contents to zero-fill-on-demand without unmapping.
    let rc = unsafe { madvise(ptr.cast::<c_void>(), len, MADV_DONTNEED) };
    if rc != 0 {
        return Err(MemError::Os { op: "madvise(MADV_DONTNEED)", source: io::Error::last_os_error() });
    }
    Ok(())
}

/// Advises the kernel to drop page-cache pages for `[offset, offset + len)` on `file`.
pub fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    let Ok(off) = i64::try_from(offset) else {
        return;
    };
    let Ok(length) = i64::try_from(len) else {
        return;
    };
    // SAFETY: `file.as_raw_fd()` is a live open descriptor owned by `file`, and `posix_fadvise`
    // is a kernel advisory hint with no memory-safety preconditions.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), off, length, POSIX_FADV_DONTNEED);
    }
}

/// Reads exactly `buf.len()` bytes from `file` starting at `offset` without mutating the file cursor.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    file.read_exact_at(buf, offset)
}

/// Returns the last thread-local `dlerror()` message after a failing `dlopen`/`dlsym` call.
fn last_dlerror_string() -> String {
    // SAFETY: `dlerror()` returns either null or a valid thread-local NUL-terminated C string.
    let err = unsafe { dlerror() };
    if err.is_null() {
        "unknown dynamic loader error".to_string()
    } else {
        // SAFETY: Non-null `dlerror()` pointer remains valid until the next `dl*` call on this thread.
        unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
    }
}

/// RAII handle to a dynamically loaded shared library (`dlopen`/`dlsym`/`dlclose`).
pub struct DynLib {
    handle: *mut c_void,
}

// SAFETY: `dlopen` handles are process-wide and thread-safe to pass across threads.
unsafe impl Send for DynLib {}
// SAFETY: Concurrent `dlsym` lookups on an immutable live `dlopen` handle are thread-safe on Linux.
unsafe impl Sync for DynLib {}

impl DynLib {
    /// Opens a shared library at `path` with `RTLD_NOW | RTLD_LOCAL`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|e| format!("invalid library path `{}`: {e}", path.display()))?;
        Self::open_cstr(&cpath, &path.display().to_string())
    }

    /// Opens a shared library by soname or path string (e.g. `"libcuda.so.1"`) with `RTLD_NOW | RTLD_LOCAL`.
    pub fn open_name(name: &str) -> Result<Self, String> {
        let cname = CString::new(name).map_err(|e| format!("invalid library name `{name}`: {e}"))?;
        Self::open_cstr(&cname, name)
    }

    /// Opens the first loadable shared library from `candidates`.
    pub fn open_first(candidates: &[&str]) -> Result<Self, String> {
        let mut last_err = String::from("no library candidates provided");
        for &cand in candidates {
            match Self::open_name(cand) {
                Ok(lib) => return Ok(lib),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn open_cstr(cstr: &CStr, label: &str) -> Result<Self, String> {
        // SAFETY: Clears any prior thread-local error before invoking `dlopen` on NUL-terminated `cstr`.
        let handle = unsafe {
            let _ = dlerror();
            dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_LOCAL)
        };
        if handle.is_null() {
            return Err(format!("dlopen({label}) failed: {}", last_dlerror_string()));
        }
        Ok(Self { handle })
    }

    /// Resolves a required symbol address from this library.
    pub fn symbol_raw(&self, name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|e| format!("invalid symbol name `{name}`: {e}"))?;
        // SAFETY: `self.handle` is a live `dlopen` handle and `cname` is NUL-terminated.
        let ptr = unsafe {
            let _ = dlerror();
            dlsym(self.handle, cname.as_ptr())
        };
        if ptr.is_null() {
            return Err(format!("dlsym({name}) failed: {}", last_dlerror_string()));
        }
        Ok(ptr)
    }

    /// Resolves an optional symbol address from this library, returning `None` if absent.
    pub fn symbol_raw_opt(&self, name: &str) -> Option<*mut c_void> {
        let cname = CString::new(name).ok()?;
        // SAFETY: `self.handle` is a live `dlopen` handle and `cname` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle, cname.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(ptr)
        }
    }

    /// Resolves a required symbol and reinterprets it as C function pointer `T`.
    ///
    /// # Safety
    /// `T` must be a pointer-sized C function pointer type whose signature matches `name`.
    pub unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
        if std::mem::size_of::<T>() != std::mem::size_of::<*mut c_void>() {
            return Err(format!("symbol `{name}` target type size mismatch"));
        }
        let ptr = self.symbol_raw(name)?;
        // SAFETY: Size check above verified `T` is pointer-sized and caller guarantees ABI match.
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }

    /// Resolves an optional symbol and reinterprets it as C function pointer `T`.
    ///
    /// # Safety
    /// `T` must be a pointer-sized C function pointer type whose signature matches `name`.
    pub unsafe fn symbol_opt<T: Copy>(&self, name: &str) -> Option<T> {
        if std::mem::size_of::<T>() != std::mem::size_of::<*mut c_void>() {
            return None;
        }
        let ptr = self.symbol_raw_opt(name)?;
        // SAFETY: Size check above verified `T` is pointer-sized and caller guarantees ABI match.
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was opened by `dlopen` and is closed once on drop.
            unsafe {
                let _ = dlclose(self.handle);
            }
        }
    }
}

/// NUMA bind target for `mbind_pages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumaBindTarget {
    /// No explicit restriction (`MPOL_DEFAULT`).
    Any,
    /// Strict bind to a single NUMA node (`MPOL_BIND` with `1 << node`).
    SingleNode(u32),
    /// Bind/interleave across a bitmask of NUMA nodes (e.g. `numa_tp` across all nodes).
    InterleaveMask(u64),
}

impl NumaBindTarget {
    /// Resolves a manifest [`NumaPolicy`] given the GPU-local NUMA node `G` and total node count.
    ///
    /// Prefer [`Self::from_policy_and_topology`] so sparse online NUMA node IDs (e.g. `[0, 2]`)
    /// produce an exact bitmask without targeting offline node IDs.
    pub fn from_policy(policy: NumaPolicy, gpu_numa_node: i32, num_numa_nodes: u32) -> Self {
        let n = num_numa_nodes.clamp(1, 64);
        Self::from_policy_with_nodes(policy, gpu_numa_node, 0..n)
    }

    /// Resolves a manifest [`NumaPolicy`] using the actual online node IDs in `topo`
    /// (handling sparse NUMA topologies such as `[0, 2]` or `[0, 4, 9]` cleanly).
    pub fn from_policy_and_topology(policy: NumaPolicy, gpu_numa_node: i32, topo: &NumaTopology) -> Self {
        Self::from_policy_with_nodes(policy, gpu_numa_node, topo.node_cpus.keys().copied())
    }

    /// Resolves a manifest [`NumaPolicy`] using an explicit sequence of online NUMA node IDs.
    pub fn from_policy_with_nodes(
        policy: NumaPolicy,
        gpu_numa_node: i32,
        online_nodes: impl IntoIterator<Item = u32>,
    ) -> Self {
        match policy {
            NumaPolicy::Any => NumaBindTarget::Any,
            NumaPolicy::GpuLocal => {
                if gpu_numa_node >= 0 && (gpu_numa_node as u32) < 64 {
                    NumaBindTarget::SingleNode(gpu_numa_node as u32)
                } else {
                    NumaBindTarget::Any
                }
            }
            NumaPolicy::NumaTp => {
                let mut mask = 0u64;
                for nid in online_nodes {
                    if nid < 64 {
                        mask |= 1u64 << nid;
                    }
                }
                if mask.count_ones() <= 1 {
                    NumaBindTarget::Any
                } else {
                    NumaBindTarget::InterleaveMask(mask)
                }
            }
        }
    }
}

/// Applies NUMA memory policy via raw `SYS_mbind` (zero `libnuma` link dependency).
///
/// # Safety
/// `[ptr, ptr + len)` must be a valid page-aligned memory mapping.
pub unsafe fn mbind_pages(ptr: *mut u8, len: usize, target: NumaBindTarget) -> Result<(), MemError> {
    if len == 0 {
        return Ok(());
    }
    match target {
        NumaBindTarget::Any => {
            // SAFETY: Caller guarantees `[ptr, ptr + len)` is a valid page-aligned mapping;
            // `MPOL_DEFAULT` ignores `nodemask` when null/0; all integer args widened to `c_ulong`/`usize`.
            let rc = unsafe {
                syscall(
                    SYS_MBIND,
                    ptr as *mut c_void,
                    len,
                    MPOL_DEFAULT,
                    std::ptr::null::<c_ulong>(),
                    0usize,
                    0 as c_ulong,
                )
            };
            if rc != 0 {
                return Err(MemError::Os { op: "mbind(MPOL_DEFAULT)", source: std::io::Error::last_os_error() });
            }
            Ok(())
        }
        NumaBindTarget::SingleNode(node) => {
            if node >= 64 {
                return Err(MemError::InvalidArgument(format!("NUMA node {node} exceeds 64-bit nodemask")));
            }
            let mask: c_ulong = 1u64 << node;
            // SAFETY: Caller guarantees `[ptr, ptr + len)` is valid; `&mask` points to a valid
            // 64-bit `c_ulong` nodemask matching `maxnode = 65` (nodes 0..=63).
            let rc = unsafe {
                syscall(
                    SYS_MBIND,
                    ptr as *mut c_void,
                    len,
                    MPOL_BIND,
                    &mask as *const c_ulong,
                    MBIND_MAXNODE_64BIT,
                    MPOL_MF_STRICT | MPOL_MF_MOVE,
                )
            };
            if rc != 0 {
                return Err(MemError::Os { op: "mbind(MPOL_BIND)", source: std::io::Error::last_os_error() });
            }
            Ok(())
        }
        NumaBindTarget::InterleaveMask(mask) => {
            if mask == 0 {
                return Err(MemError::InvalidArgument("mbind(MPOL_INTERLEAVE) requires a non-zero nodemask".into()));
            }
            let raw_mask: c_ulong = mask;
            // SAFETY: Caller guarantees `[ptr, ptr + len)` is valid; `&raw_mask` points to a
            // valid non-zero 64-bit `c_ulong` nodemask matching `maxnode = 65` (nodes 0..=63).
            let rc = unsafe {
                syscall(
                    SYS_MBIND,
                    ptr as *mut c_void,
                    len,
                    MPOL_INTERLEAVE,
                    &raw_mask as *const c_ulong,
                    MBIND_MAXNODE_64BIT,
                    MPOL_MF_MOVE,
                )
            };
            if rc != 0 {
                return Err(MemError::Os { op: "mbind(MPOL_INTERLEAVE)", source: std::io::Error::last_os_error() });
            }
            Ok(())
        }
    }
}

/// Queries the actual physical NUMA node currently backing the page at `ptr`
/// via `SYS_move_pages` (page must already be faulted/touched).
///
/// # Safety
/// `ptr` must point to a valid mapped address in the current process.
pub unsafe fn query_page_numa_node(ptr: *const u8) -> Result<i32, MemError> {
    let mut pages = [ptr as *mut c_void];
    let mut status = [-1i32];
    // SAFETY: `pages` and `status` each have length 1 matching `count = 1`; `nodes = null`
    // queries current physical residency without moving pages; integer args widened to `c_ulong`/`usize`.
    let rc = unsafe {
        syscall(
            SYS_MOVE_PAGES,
            0 as c_ulong,
            1usize,
            pages.as_mut_ptr(),
            std::ptr::null::<c_int>(),
            status.as_mut_ptr(),
            0 as c_ulong,
        )
    };
    if rc != 0 {
        return Err(MemError::Os { op: "move_pages(query)", source: std::io::Error::last_os_error() });
    }
    if status[0] < 0 {
        return Err(MemError::Os { op: "move_pages(status)", source: std::io::Error::from_raw_os_error(-status[0]) });
    }
    Ok(status[0])
}

/// Reads `/sys/bus/pci/devices/<bdf>/numa_node` for a PCIe device (e.g. `"0000:b1:00.0"`).
/// Returns `-1` on non-NUMA systems or if sysfs is unavailable.
pub fn detect_gpu_numa_node(pci_bus_id: &str) -> i32 {
    let normalized = pci_bus_id.trim().to_ascii_lowercase();
    let path = format!("/sys/bus/pci/devices/{normalized}/numa_node");
    std::fs::read_to_string(path).ok().and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(-1)
}

/// Detected host NUMA topology (parsed from `/sys/devices/system/node`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumaTopology {
    pub num_nodes: u32,
    pub node_cpus: BTreeMap<u32, Vec<u32>>,
    pub node_physical_cores: BTreeMap<u32, Vec<u32>>,
}

/// Parses Linux sysfs CPU/node list strings such as `"0-5,24-29"` into sorted unique integers.
pub fn parse_cpulist(spec: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                for v in lo..=hi {
                    out.push(v);
                }
            }
        } else if let Ok(v) = p.parse::<u32>() {
            out.push(v);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Filters a CPU list down to one logical CPU per physical core (lowest SMT sibling ID).
pub fn physical_cores_from_cpus(cpus: &[u32]) -> Vec<u32> {
    let mut seen_primary = BTreeSet::new();
    let mut out = Vec::new();
    for &cpu in cpus {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let primary =
            std::fs::read_to_string(&sib_path).ok().and_then(|s| parse_cpulist(&s).into_iter().next()).unwrap_or(cpu);
        if seen_primary.insert(primary) {
            out.push(primary);
        }
    }
    out.sort_unstable();
    out
}

/// Reads physical CPU cores belonging to a specific NUMA node from Linux sysfs.
pub fn numa_node_physical_cores(node: u32) -> Vec<u32> {
    let path = format!("/sys/devices/system/node/node{node}/cpulist");
    match std::fs::read_to_string(&path) {
        Ok(s) => physical_cores_from_cpus(&parse_cpulist(&s)),
        Err(_) => Vec::new(),
    }
}

/// Parses ACPI/SLIT NUMA distance text emitted by Linux `for_each_online_node` against the
/// sorted list of `online_nodes` (handling sparse NUMA node IDs such as `[0, 4, 9]`).
pub fn parse_numa_distances_for_online_nodes(
    distance_text: &str,
    online_nodes: &[u32],
    from_node: u32,
) -> Vec<(u32, u32)> {
    let mut pairs: Vec<(u32, u32)> = if online_nodes.is_empty() {
        distance_text
            .split_whitespace()
            .enumerate()
            .filter_map(|(idx, tok)| tok.parse::<u32>().ok().map(|d| (d, idx as u32)))
            .collect()
    } else {
        online_nodes
            .iter()
            .copied()
            .zip(distance_text.split_whitespace())
            .filter_map(|(nid, tok)| tok.parse::<u32>().ok().map(|d| (d, nid)))
            .collect()
    };
    if pairs.is_empty() {
        return vec![(10, from_node)];
    }
    pairs.sort_unstable();
    pairs
}

/// Reads ACPI/SLIT NUMA distances from `from_node` to all online NUMA nodes (`(distance, node_id)` sorted).
pub fn numa_nodes_by_distance(from_node: u32) -> Vec<(u32, u32)> {
    let path = format!("/sys/devices/system/node/node{from_node}/distance");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return vec![(10, from_node)];
    };
    let online_nodes: Vec<u32> = cached_numa_topology().node_cpus.keys().copied().collect();
    parse_numa_distances_for_online_nodes(&text, &online_nodes, from_node)
}

static NUMA_TOPOLOGY_CACHE: OnceLock<NumaTopology> = OnceLock::new();

fn detect_numa_topology_uncached() -> NumaTopology {
    let online_path = Path::new("/sys/devices/system/node/online");
    let nodes = std::fs::read_to_string(online_path).map(|s| parse_cpulist(&s)).unwrap_or_else(|_| vec![0]);

    let mut node_cpus = BTreeMap::new();
    let mut node_physical_cores = BTreeMap::new();

    for &node in &nodes {
        let cpulist_path = format!("/sys/devices/system/node/node{node}/cpulist");
        let cpus = std::fs::read_to_string(cpulist_path).map(|s| parse_cpulist(&s)).unwrap_or_default();
        let phys = physical_cores_from_cpus(&cpus);
        node_cpus.insert(node, cpus);
        node_physical_cores.insert(node, phys);
    }

    NumaTopology { num_nodes: nodes.len().max(1) as u32, node_cpus, node_physical_cores }
}

/// Returns a process-wide cached reference to the detected host NUMA topology
/// (avoids repeated `/sys/devices/system/{node,cpu}` directory storms on per-buffer allocations).
pub fn cached_numa_topology() -> &'static NumaTopology {
    NUMA_TOPOLOGY_CACHE.get_or_init(detect_numa_topology_uncached)
}

/// Detects host NUMA nodes and per-node logical + physical CPU core IDs (cached once per process).
pub fn detect_numa_topology() -> NumaTopology {
    cached_numa_topology().clone()
}

/// Process resident memory telemetry read from Linux `/proc/self/status`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcMemStatus {
    /// Current resident set size (`VmRSS`) in bytes.
    pub rss_bytes: u64,
    /// Peak resident set size (`VmHWM`) in bytes.
    pub peak_rss_bytes: u64,
}

/// Parses `VmRSS` and `VmHWM` (in bytes) from Linux `/proc/self/status`.
pub fn read_proc_mem_status() -> ProcMemStatus {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return ProcMemStatus::default();
    };
    let mut rss_bytes = 0u64;
    let mut peak_rss_bytes = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                rss_bytes = kb.saturating_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                peak_rss_bytes = kb.saturating_mul(1024);
            }
        }
    }
    ProcMemStatus { rss_bytes, peak_rss_bytes }
}

/// Host physical RAM totals read from Linux `/proc/meminfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostRamInfo {
    /// Total physical RAM (`MemTotal`) in bytes.
    pub total_bytes: u64,
    /// Currently available RAM (`MemAvailable`, falling back to `MemTotal` when absent) in bytes.
    pub available_bytes: u64,
}

/// Parses `MemTotal` and `MemAvailable` (in bytes) from Linux `/proc/meminfo` contents.
pub fn parse_proc_meminfo(raw: &str) -> Option<HostRamInfo> {
    let mut total: Option<u64> = None;
    let mut avail: Option<u64> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                total = kib.checked_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                avail = kib.checked_mul(1024);
            }
        }
    }
    match (total, avail) {
        (Some(t), Some(a)) => Some(HostRamInfo { total_bytes: t, available_bytes: a }),
        (Some(t), None) => Some(HostRamInfo { total_bytes: t, available_bytes: t }),
        (None, Some(a)) => Some(HostRamInfo { total_bytes: a, available_bytes: a }),
        (None, None) => None,
    }
}

/// Parses `MemAvailable:` (in bytes) from Linux `/proc/meminfo` contents.
pub fn parse_mem_available_bytes(raw: &str) -> Option<u64> {
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                return kib.checked_mul(1024);
            }
        }
    }
    None
}

/// Probes host available physical RAM (`MemAvailable:`) in bytes from Linux `/proc/meminfo`.
pub fn probe_mem_available_bytes() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available_bytes(&raw)
}

/// Probes host total and available physical RAM in bytes from `/proc/meminfo`.
pub fn probe_host_ram() -> Option<HostRamInfo> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&raw)
}

/// PCIe link generation and lane width discovered from Linux sysfs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PcieLinkInfo {
    /// PCIe generation (`1..=6`, or `0` on UMA / unknown link).
    pub gen: u32,
    /// PCIe lane count (`1..=16`, or `0` on UMA / unknown link).
    pub width: u32,
}

/// Parses a Linux sysfs PCIe link speed string (e.g. `"16.0 GT/s PCIe"`) into PCIe generation (`1..=6`),
/// returning `0` if unrecognized/unknown.
pub fn parse_pcie_link_speed_gen(speed: &str) -> u32 {
    if speed.contains("64.0") {
        6
    } else if speed.contains("32.0") {
        5
    } else if speed.contains("16.0") {
        4
    } else if speed.contains("8.0") {
        3
    } else if speed.contains("5.0") {
        2
    } else if speed.contains("2.5") {
        1
    } else {
        0
    }
}

/// Probes PCIe negotiated link generation and lane width from a sysfs device directory,
/// preferring `current_link_{speed,width}` and falling back to `max_link_{speed,width}` only
/// when `current_*` is unreadable or unknown.
pub fn probe_pcie_link_in_dir(dev_dir: &Path) -> PcieLinkInfo {
    let cur_gen = std::fs::read_to_string(dev_dir.join("current_link_speed"))
        .ok()
        .map(|s| parse_pcie_link_speed_gen(&s))
        .unwrap_or(0);
    let gen = if cur_gen > 0 {
        cur_gen
    } else {
        std::fs::read_to_string(dev_dir.join("max_link_speed")).ok().map(|s| parse_pcie_link_speed_gen(&s)).unwrap_or(0)
    };

    let cur_width = std::fs::read_to_string(dev_dir.join("current_link_width"))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let width = if cur_width > 0 {
        cur_width
    } else {
        std::fs::read_to_string(dev_dir.join("max_link_width"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0)
    };
    PcieLinkInfo { gen, width }
}

/// Probes negotiated PCIe link generation and lane width from `/sys/bus/pci/devices/<bdf>/current_link_{speed,width}`
/// (falling back to `max_link_{speed,width}` only if `current_*` is unreadable/unknown).
/// Returns `PcieLinkInfo { gen: 0, width: 0 }` on empty/UMA BDF or missing sysfs attributes.
pub fn probe_pcie_link(bdf: &str) -> PcieLinkInfo {
    let normalized = bdf.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return PcieLinkInfo::default();
    }
    probe_pcie_link_in_dir(Path::new(&format!("/sys/bus/pci/devices/{normalized}")))
}

/// Probes the highest supported host CPU SIMD ISA tier from Linux `/proc/cpuinfo`.
pub fn probe_cpu_isa() -> String {
    let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") else {
        return "scalar".to_string();
    };
    probe_cpu_isa_from_cpuinfo(&cpuinfo)
}

/// Probes the sorted, deduplicated intersection of host CPU feature flags across all cores
/// from Linux `/proc/cpuinfo` (`flags` on `x86_64`, `Features` on `aarch64`).
/// Returns an empty `Vec` on unsupported architectures or when `/proc/cpuinfo` is unreadable.
pub fn probe_cpu_features() -> Vec<String> {
    let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") else {
        return Vec::new();
    };
    probe_cpu_features_from_cpuinfo(&cpuinfo)
}

/// Parses the sorted, deduplicated intersection of CPU feature tokens from raw `/proc/cpuinfo`.
pub fn probe_cpu_features_from_cpuinfo(cpuinfo: &str) -> Vec<String> {
    #[cfg(target_arch = "x86_64")]
    {
        intersect_cpuinfo_features(cpuinfo, "flags").into_iter().collect()
    }
    #[cfg(target_arch = "aarch64")]
    {
        intersect_cpuinfo_features(cpuinfo, "features").into_iter().collect()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = cpuinfo;
        Vec::new()
    }
}

/// Parses the intersection of CPU feature tokens (case-insensitively normalized to lowercase)
/// across every matching `prefix` line (`flags` on `x86_64`, `features` on `aarch64`) in
/// `/proc/cpuinfo` so hybrid P+E / big.LITTLE hosts never advertise an instruction set missing
/// from any core.
fn intersect_cpuinfo_features(cpuinfo: &str, prefix_lower: &str) -> std::collections::BTreeSet<String> {
    let mut common: Option<std::collections::BTreeSet<String>> = None;
    for line in cpuinfo.lines() {
        let trimmed = line.trim_start();
        let Some((lhs, rhs)) = trimmed.split_once(':') else {
            continue;
        };
        if !lhs.trim().eq_ignore_ascii_case(prefix_lower) {
            continue;
        }
        let toks: std::collections::BTreeSet<String> = rhs.split_whitespace().map(|t| t.to_ascii_lowercase()).collect();
        common = Some(match common {
            None => toks,
            Some(prev) => prev.intersection(&toks).cloned().collect(),
        });
    }
    common.unwrap_or_default()
}

/// Maps intersected `/proc/cpuinfo` `flags` on `x86_64` to the highest matching CPU ISA tier.
/// Matches `kaze-edge-template/kernels.toml` required feature subsets 1:1 to prevent `SIGILL`.
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) fn probe_cpu_isa_from_cpuinfo_x86_64(cpuinfo: &str) -> String {
    let feats = intersect_cpuinfo_features(cpuinfo, "flags");
    let has_all = |req: &[&str]| req.iter().all(|f| feats.contains(*f));
    let avx2_base = has_all(&["avx2", "fma", "f16c"]);
    let avx512_base = has_all(&["avx512f", "avx512bw", "avx512vl", "avx512dq", "fma", "f16c"]);
    if avx512_base && has_all(&["avx512_vnni", "avx512_bf16", "amx_tile", "amx_bf16", "amx_int8"]) {
        "amx".to_string()
    } else if avx512_base && has_all(&["avx512_vnni", "avx512_bf16"]) {
        "avx512_bf16".to_string()
    } else if avx512_base && has_all(&["avx512_vnni"]) {
        "avx512_vnni".to_string()
    } else if avx512_base {
        "avx512".to_string()
    } else if avx2_base && has_all(&["avx_vnni"]) {
        "avx_vnni".to_string()
    } else if avx2_base {
        "avx2".to_string()
    } else {
        "scalar".to_string()
    }
}

/// Maps intersected `/proc/cpuinfo` `Features` on `aarch64` to the highest matching CPU ISA tier.
/// Matches `kaze-edge-template/kernels.toml` required feature subsets 1:1 to prevent `SIGILL`.
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) fn probe_cpu_isa_from_cpuinfo_aarch64(cpuinfo: &str) -> String {
    let feats = intersect_cpuinfo_features(cpuinfo, "features");
    let has_all = |req: &[&str]| req.iter().all(|f| feats.contains(*f));
    if has_all(&["sve2", "bf16", "i8mm"]) {
        "sve2".to_string()
    } else if has_all(&["sve"]) {
        "sve".to_string()
    } else if has_all(&["i8mm", "bf16"]) {
        "i8mm".to_string()
    } else if has_all(&["bf16"]) {
        "bf16".to_string()
    } else if has_all(&["asimddp"]) {
        "dotprod".to_string()
    } else if feats.contains("asimd") || feats.contains("neon") {
        "neon".to_string()
    } else {
        "scalar".to_string()
    }
}

/// Parses the highest supported host CPU SIMD ISA tier from raw `/proc/cpuinfo` text.
#[cfg(target_arch = "x86_64")]
pub fn probe_cpu_isa_from_cpuinfo(cpuinfo: &str) -> String {
    probe_cpu_isa_from_cpuinfo_x86_64(cpuinfo)
}

/// Parses the highest supported host CPU SIMD ISA tier from raw `/proc/cpuinfo` text.
#[cfg(target_arch = "aarch64")]
pub fn probe_cpu_isa_from_cpuinfo(cpuinfo: &str) -> String {
    probe_cpu_isa_from_cpuinfo_aarch64(cpuinfo)
}

/// Parses the highest supported host CPU SIMD ISA tier from raw `/proc/cpuinfo` text.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn probe_cpu_isa_from_cpuinfo(_cpuinfo: &str) -> String {
    "scalar".to_string()
}

#[cfg(test)]
mod cpu_isa_tests {
    use super::*;

    #[test]
    fn x86_hybrid_intersects_and_requires_full_subsets() {
        let hybrid = "\
processor\t: 0
flags\t\t: fpu avx2 fma f16c avx512f avx512bw avx512vl avx512dq avx512_vnni avx512_bf16
processor\t: 1
flags\t\t: fpu avx2 fma f16c avx_vnni
";
        assert_eq!(probe_cpu_isa_from_cpuinfo_x86_64(hybrid), "avx2");

        // Missing `fma` / `f16c` must fall back to scalar (never emit SIGILL-prone avx2).
        assert_eq!(probe_cpu_isa_from_cpuinfo_x86_64("flags : fpu avx2 avx_vnni\n"), "scalar");
        // Missing `avx512dq` must fall back from avx512_bf16 to avx2.
        assert_eq!(
            probe_cpu_isa_from_cpuinfo_x86_64(
                "flags : avx2 fma f16c avx512f avx512bw avx512vl avx512_vnni avx512_bf16\n"
            ),
            "avx2"
        );
        // Full `avx512_bf16` without `amx_int8` stays at `avx512_bf16`, never `amx`.
        assert_eq!(
            probe_cpu_isa_from_cpuinfo_x86_64(
                "flags : avx2 fma f16c avx512f avx512bw avx512vl avx512dq avx512_vnni avx512_bf16 amx_tile amx_bf16\n"
            ),
            "avx512_bf16"
        );
        // Full `amx` subset.
        assert_eq!(
            probe_cpu_isa_from_cpuinfo_x86_64(
                "flags : avx2 fma f16c avx512f avx512bw avx512vl avx512dq avx512_vnni avx512_bf16 amx_tile amx_bf16 amx_int8\n"
            ),
            "amx"
        );
        assert_eq!(probe_cpu_isa_from_cpuinfo_x86_64("flags : avx2 fma f16c avx_vnni\n"), "avx_vnni");
    }

    #[test]
    fn aarch64_hybrid_intersects_and_requires_full_subsets() {
        let full_sve2 = "\
processor\t: 0
Features\t: fp asimd asimddp bf16 i8mm sve sve2
processor\t: 1
Features\t: fp asimd asimddp bf16 i8mm sve sve2
";
        assert_eq!(probe_cpu_isa_from_cpuinfo_aarch64(full_sve2), "sve2");

        // `sve2` without `bf16`/`i8mm` falls back to `sve` (not `sve2`).
        assert_eq!(probe_cpu_isa_from_cpuinfo_aarch64("Features : fp asimd sve sve2\n"), "sve");
        // `i8mm` without `bf16` falls back to `dotprod` / `neon`.
        assert_eq!(probe_cpu_isa_from_cpuinfo_aarch64("Features : fp asimd asimddp i8mm\n"), "dotprod");
        assert_eq!(probe_cpu_isa_from_cpuinfo_aarch64("Features : fp asimd bf16 i8mm\n"), "i8mm");

        let hybrid_dotprod = "\
processor\t: 0
Features\t: fp asimd asimddp bf16 i8mm
processor\t: 1
Features\t: fp asimd asimddp
";
        assert_eq!(probe_cpu_isa_from_cpuinfo_aarch64(hybrid_dotprod), "dotprod");
    }

    #[test]
    fn cpu_features_are_sorted_deduplicated_and_intersected() {
        let text = "\
processor : 0
flags : z_flag AVX2 fma fma a_flag
processor : 1
flags : fma avx2 a_flag extra
";
        let feats: Vec<String> = intersect_cpuinfo_features(text, "flags").into_iter().collect();
        assert_eq!(feats, vec!["a_flag", "avx2", "fma"]);
    }
}
