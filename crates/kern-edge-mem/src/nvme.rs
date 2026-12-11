//! Tier 5: `nvme_direct` (`O_DIRECT` 4096B-aligned file I/O with raw Linux `io_uring`,
//! `SYS_io_setup` Linux AIO fallback, and `pread`/`pwrite` fallback — zero external crates).

use crate::os::{
    close_fd, free_raw, io_destroy_raw, io_getevents_raw, io_setup_raw, io_submit_raw, io_uring_enter_raw,
    io_uring_setup_raw, mmap_raw, munmap_raw, open_file, posix_memalign_raw, pread_fd, pwrite_fd, MAP_FAILED,
    MAP_POPULATE, MAP_SHARED, O_CREAT, O_DIRECT, O_RDONLY, O_RDWR, O_TRUNC, PROT_READ, PROT_WRITE,
};
use crate::MemError;
use kern_edge_manifest::{align_up, ArenaTier, IoEngine, KEW_ALIGN_BYTES};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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

const RAW_IO_BASE_CHUNK_BYTES: u64 = 8 * 1024 * 1024;

/// 4096-byte aligned host buffer required for Linux `O_DIRECT` transfers.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuf` exclusively owns its `posix_memalign` allocation.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only allow immutable slice reads; mutations require `&mut self`.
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
        Ok(Self { ptr: raw.cast::<u8>(), len, align })
    }

    /// Alias of [`AlignedBuf::new`] (which always zero-initializes the buffer).
    pub fn new_zeroed(len: usize, align: usize) -> Result<Self, MemError> {
        Self::new(len, align)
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
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `posix_memalign` and is freed once on drop.
            unsafe { free_raw(self.ptr.cast::<c_void>()) };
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
        })
    }

    /// Submits a batch of `IORING_OP_READ` / `IORING_OP_WRITE` requests and ALWAYS reaps every
    /// submitted completion before returning (preventing UAF on caller buffers and stale CQEs).
    ///
    /// # Safety
    /// Every `(file_offset, mem_addr, len)` in `ops` must reference valid 4096B-aligned memory
    /// appropriate for `opcode` (`READ` = writable, `WRITE` = readable) and a valid `fd`.
    unsafe fn submit_and_wait(
        &mut self,
        fd: c_int,
        opcode: u8,
        ops: &[(u64, u64, usize)], // (file_offset, mem_addr, len)
    ) -> Result<(), MemError> {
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
                        // If CQ ring is temporarily busy/full while ops are in flight, drain ready
                        // completions first before retrying submission or waiting.
                        if matches!(raw_errno, Some(EAGAIN | EBUSY)) && completed < submitted_total {
                            // Fall through to CQE drain below without latching an error yet.
                        } else {
                            if first_err.is_none() {
                                first_err = Some(MemError::Os { op: "io_uring_enter", source: err });
                            }
                            if submit_now > 0 {
                                // Stop submitting further SQEs and roll back unconsumed SQ tail entries
                                // (safe because SQPOLL is not enabled), then keep reaping `submitted_total`.
                                submit_stopped = true;
                                (*sq_tail_ptr)
                                    .store(start_tail.wrapping_add(submitted_total as u32), Ordering::Release);
                            } else {
                                // Fatal error while draining completions: consume any ready CQEs and exit.
                                let mut head = (*cq_head_ptr).load(Ordering::Relaxed);
                                let cq_tail = (*cq_tail_ptr).load(Ordering::Acquire);
                                while head != cq_tail {
                                    let _ = *cqes.add((head & cq_mask) as usize);
                                    head = head.wrapping_add(1);
                                }
                                (*cq_head_ptr).store(head, Ordering::Release);
                                break;
                            }
                        }
                    } else if submit_now > 0 {
                        let just_submitted = rc as usize;
                        if just_submitted == 0 {
                            let head = (*cq_head_ptr).load(Ordering::Relaxed);
                            let cq_tail = (*cq_tail_ptr).load(Ordering::Acquire);
                            if head == cq_tail && completed == submitted_total {
                                if first_err.is_none() {
                                    first_err = Some(MemError::InvalidArgument(
                                        "io_uring_enter submitted 0 SQEs with no completions pending".into(),
                                    ));
                                }
                                (*sq_tail_ptr)
                                    .store(start_tail.wrapping_add(submitted_total as u32), Ordering::Release);
                                break;
                            }
                        } else {
                            submitted_total += just_submitted.min(total - submitted_total);
                        }
                    }

                    // Always drain all ready CQEs and latch only the first error.
                    let mut head = (*cq_head_ptr).load(Ordering::Relaxed);
                    let cq_tail = (*cq_tail_ptr).load(Ordering::Acquire);
                    while head != cq_tail {
                        let cqe = *cqes.add((head & cq_mask) as usize);
                        head = head.wrapping_add(1);
                        completed += 1;
                        if first_err.is_none() {
                            if cqe.res < 0 {
                                first_err = Some(MemError::Os {
                                    op: "io_uring cqe",
                                    source: std::io::Error::from_raw_os_error(-cqe.res),
                                });
                            } else if let Some(&(_, _, expected)) = chunk.get(cqe.user_data as usize) {
                                if (cqe.res as usize) != expected {
                                    first_err = Some(MemError::InvalidArgument(format!(
                                        "io_uring short I/O: expected {expected} B, got {} B",
                                        cqe.res
                                    )));
                                }
                            } else {
                                first_err = Some(MemError::InvalidArgument(format!(
                                    "io_uring cqe user_data {} out of bounds",
                                    cqe.user_data
                                )));
                            }
                        }
                    }
                    (*cq_head_ptr).store(head, Ordering::Release);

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
        Ok(Self { ctx_id, max_events: depth as usize })
    }

    /// Submits a batch of Linux AIO requests and ALWAYS reaps every submitted completion before
    /// returning or dropping caller buffers.
    ///
    /// # Safety
    /// Every `(file_off, addr, len)` in `ops` must reference valid 4096B-aligned memory for `opcode`.
    unsafe fn submit_and_wait(&mut self, fd: c_int, opcode: u16, ops: &[(u64, u64, usize)]) -> Result<(), MemError> {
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

            let mut submitted_total = 0usize;
            let mut first_err: Option<MemError> = None;

            while submitted_total < ptrs.len() {
                let remaining = ptrs.len() - submitted_total;
                // SAFETY: `&mut ptrs[submitted_total..]` points into live `iocbs` and caller
                // guarantees all referenced I/O buffers remain valid until reaped below.
                let rc =
                    unsafe { io_submit_raw(self.ctx_id, remaining as c_long, ptrs.as_mut_ptr().add(submitted_total)) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    first_err = Some(MemError::Os { op: "SYS_io_submit", source: err });
                    break;
                }
                if rc == 0 {
                    first_err = Some(MemError::InvalidArgument("SYS_io_submit returned 0".into()));
                    break;
                }
                submitted_total += (rc as usize).min(remaining);
            }

            // ALWAYS reap all `submitted_total` in-flight completions before returning or dropping `iocbs`.
            let mut events = vec![LinuxIoEvent::default(); submitted_total];
            let mut done = 0usize;
            while done < submitted_total {
                // SAFETY: `events` has length `submitted_total`; `[done..submitted_total)` is valid writable storage.
                let got = unsafe {
                    io_getevents_raw(
                        self.ctx_id,
                        (submitted_total - done) as c_long,
                        (submitted_total - done) as c_long,
                        events.as_mut_ptr().add(done).cast::<c_void>(),
                        std::ptr::null(),
                    )
                };
                if got < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    if first_err.is_none() {
                        first_err = Some(MemError::Os { op: "SYS_io_getevents", source: err });
                    }
                    break;
                }
                if got == 0 {
                    if first_err.is_none() {
                        first_err = Some(MemError::InvalidArgument(
                            "SYS_io_getevents returned 0 before draining all ops".into(),
                        ));
                    }
                    break;
                }
                done += (got as usize).min(submitted_total - done);
            }

            for ev in &events[..done] {
                if first_err.is_none() {
                    if ev.res < 0 {
                        first_err = Some(MemError::Os {
                            op: "linux aio event",
                            source: std::io::Error::from_raw_os_error((-ev.res) as i32),
                        });
                    } else if let Some(&(_, _, expected)) = chunk.get(ev.data as usize) {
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
        // SAFETY: Destroys the AIO context created by `SYS_io_setup` once on drop.
        unsafe {
            let _ = io_destroy_raw(self.ctx_id);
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

/// High-throughput 4096B-aligned `O_DIRECT` NVMe I/O engine with automatic
/// `io_uring` -> `SYS_io_setup` Linux AIO -> `pread`/`pwrite` fallback.
pub struct NvmeDirectEngine {
    align_bytes: u64,
    active_kind: IoEngine,
    inner: std::sync::Mutex<EngineImpl>,
}

impl NvmeDirectEngine {
    pub fn new(pref: IoEngine, queue_depth: u32, align_bytes: u64) -> Result<Self, MemError> {
        let align_bytes = align_bytes.max(KEW_ALIGN_BYTES);
        if !align_bytes.is_power_of_two() || align_bytes % KEW_ALIGN_BYTES != 0 {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align: align_bytes });
        }

        let (active_kind, inner) = match pref {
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

        Ok(Self { align_bytes, active_kind, inner: std::sync::Mutex::new(inner) })
    }

    pub fn active_engine(&self) -> IoEngine {
        self.active_kind
    }

    pub fn align_bytes(&self) -> u64 {
        self.align_bytes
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
        unsafe { self.read_raw_aligned(file, file_offset, dst.as_mut_ptr(), dst.len()) }
    }

    /// Writes 4096B-aligned bytes directly from `src` into `file` (bypassing Linux Page Cache).
    pub fn write_at(&self, file: &DirectFile, file_offset: u64, src: &AlignedBuf) -> Result<(), MemError> {
        // SAFETY: `src` is an owned `AlignedBuf` aligned to >= 4096B with length `src.len()`.
        unsafe { self.write_raw_aligned(file, file_offset, src.as_ptr(), src.len()) }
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
        let chunk = self.aligned_io_chunk_bytes()?;
        let mut ops = Vec::with_capacity(len.div_ceil(chunk));
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(chunk);
            let cur_file_off = file_offset
                .checked_add(off as u64)
                .ok_or_else(|| MemError::InvalidArgument("O_DIRECT read file offset overflow".into()))?;
            // SAFETY: `off < len` stays within caller's `[dst, dst + len)` allocation.
            let ptr = unsafe { dst.add(off) } as u64;
            ops.push((cur_file_off, ptr, take));
            off += take;
        }
        // SAFETY: Alignment verified above and caller guarantees `[dst, dst + len)` is writable.
        unsafe { self.exec_batch(file.raw_fd(), false, &ops) }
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
        let chunk = self.aligned_io_chunk_bytes()?;
        let mut ops = Vec::with_capacity(len.div_ceil(chunk));
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(chunk);
            let cur_file_off = file_offset
                .checked_add(off as u64)
                .ok_or_else(|| MemError::InvalidArgument("O_DIRECT write file offset overflow".into()))?;
            // SAFETY: `off < len` stays within caller's `[src, src + len)` allocation.
            let ptr = unsafe { src.add(off) } as u64;
            ops.push((cur_file_off, ptr, take));
            off += take;
        }
        // SAFETY: Alignment verified above and caller guarantees `[src, src + len)` is readable.
        unsafe { self.exec_batch(file.raw_fd(), true, &ops) }
    }

    /// Submits a batch of 4096B-aligned `O_DIRECT` reads (`(file_offset, dst_ptr, len)`).
    ///
    /// # Safety
    /// Every `(dst_ptr, len)` buffer must be valid, writable, non-overlapping, and 4096B-aligned.
    pub unsafe fn read_batch(&self, file: &DirectFile, reqs: &[(u64, *mut u8, usize)]) -> Result<(), MemError> {
        let chunk = self.aligned_io_chunk_bytes()?;
        let mut ops = Vec::with_capacity(reqs.len());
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
                ops.push((cur_file_off, chunk_ptr, take));
                off += take;
            }
        }
        if ops.is_empty() {
            return Ok(());
        }
        // SAFETY: Alignment verified above and caller guarantees all buffers are valid & disjoint.
        unsafe { self.exec_batch(file.raw_fd(), false, &ops) }
    }

    unsafe fn exec_batch(&self, fd: c_int, is_write: bool, ops: &[(u64, u64, usize)]) -> Result<(), MemError> {
        let mut guard =
            self.inner.lock().map_err(|_| MemError::InvalidArgument("nvme engine mutex poisoned".into()))?;
        match &mut *guard {
            EngineImpl::IoUring(ring) => {
                let opcode = if is_write { IORING_OP_WRITE } else { IORING_OP_READ };
                // SAFETY: Caller guarantees `fd` and all `ops` buffers match `is_write` and alignment.
                unsafe { ring.submit_and_wait(fd, opcode, ops) }
            }
            EngineImpl::Aio(aio) => {
                let opcode = if is_write { IOCB_CMD_PWRITE } else { IOCB_CMD_PREAD };
                // SAFETY: Caller guarantees `fd` and all `ops` buffers match `is_write` and alignment.
                unsafe { aio.submit_and_wait(fd, opcode, ops) }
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
                    if (rc as usize) != len {
                        return Err(MemError::InvalidArgument(format!(
                            "short O_DIRECT I/O: expected {len} B, got {rc} B"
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
    /// - Deduplicates overlapping 4096B NVMe sectors so each unique sector is read once.
    /// - Fast-paths direct zero-copy `read_batch` into `dst_host_ptr` when every row and
    ///   destination address is already 4096B-aligned and unique.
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
        let align_usize =
            usize::try_from(align).map_err(|_| MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align })?;
        let row_u64 = row_bytes as u64;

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

        // Fast zero-copy path: 4096B-aligned rows directly into 4096B-aligned dst (no duplicates).
        if row_u64 % align == 0 && (dst_host_ptr as u64) % align == 0 && byte_offsets.iter().all(|&o| o % align == 0) {
            let mut seen = BTreeMap::<u64, usize>::new();
            let mut unique_reqs: Vec<(u64, *mut u8, usize)> = Vec::new();
            let mut dup_copies: Vec<(usize, usize)> = Vec::new(); // (src_req_idx, dst_req_idx)
            for (i, &rel_off) in byte_offsets.iter().enumerate() {
                if let Some(&first_i) = seen.get(&rel_off) {
                    dup_copies.push((first_i, i));
                } else {
                    seen.insert(rel_off, i);
                    let dst_off = i
                        .checked_mul(row_bytes)
                        .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed dst offset overflow".into()))?;
                    let abs_off = backing
                        .base_offset
                        .checked_add(rel_off)
                        .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed file offset overflow".into()))?;
                    // SAFETY: `dst_off < byte_offsets.len() * row_bytes` stays within caller's `dst_host_ptr`.
                    let dst_slot = unsafe { dst_host_ptr.add(dst_off) };
                    unique_reqs.push((abs_off, dst_slot, row_bytes));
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
            // SAFETY: Every destination slot in `unique_reqs` is distinct, 4096B-aligned, and in bounds.
            unsafe { self.read_batch(backing.file(), &unique_reqs)? };
            for (src_i, dst_i) in dup_copies {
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
            let bytes_read = (unique_reqs.len() as u64).saturating_mul(row_u64);
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: (bytes_read / align) as usize,
                bytes_read_odirect: bytes_read,
                cancelled: false,
            });
        }

        // General sector-deduplicated O_DIRECT path (handles sub-4096B table rows as well as rows
        // straddling 4096B sector boundaries).
        // Collecting into BTreeMap sorts sectors in ascending LBA order so contiguous sectors
        // ALWAYS coalesce into fewer io_uring SQEs even when `byte_offsets` are unsorted!
        let mut sector_to_slot: BTreeMap<u64, usize> = BTreeMap::new();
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
            let mut sec = first_sec;
            while sec <= last_sec {
                sector_to_slot.entry(sec).or_insert(0);
                match sec.checked_add(align) {
                    Some(next) => sec = next,
                    None => break,
                }
            }
        }
        let mut unique_sectors: Vec<u64> = Vec::with_capacity(sector_to_slot.len());
        for (slot, (&sec, slot_val)) in sector_to_slot.iter_mut().enumerate() {
            *slot_val = slot;
            unique_sectors.push(sec);
        }

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: 0,
                bytes_read_odirect: 0,
                cancelled: true,
            });
        }

        let total_stage_bytes = unique_sectors
            .len()
            .checked_mul(align_usize)
            .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed staging buffer size overflow".into()))?;
        let mut stage = AlignedBuf::new(total_stage_bytes, align_usize)?;
        let stage_ptr = stage.as_mut_ptr();

        // Coalesce contiguous runs of unique sectors (up to max(1 MiB, align)) into fewer SQEs.
        let max_coalesce = align_usize.max(1024 * 1024);
        let mut reqs: Vec<(u64, *mut u8, usize)> = Vec::with_capacity(unique_sectors.len());
        let mut i = 0usize;
        while i < unique_sectors.len() {
            let run_start_sec = unique_sectors[i];
            let run_start_slot = i;
            let mut run_len = align_usize;
            while i + 1 < unique_sectors.len()
                && unique_sectors[i].checked_add(align) == Some(unique_sectors[i + 1])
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
            // SAFETY: `stage_off + run_len <= total_stage_bytes == stage.len()`.
            let dst_stage = unsafe { stage_ptr.add(stage_off) };
            reqs.push((run_start_sec, dst_stage, run_len));
            i += 1;
        }

        // SAFETY: All coalesced runs map to disjoint, `align`-aligned slices of `stage`.
        unsafe { self.read_batch(backing.file(), &reqs)? };

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(NvmeGatherStats {
                rows_requested: byte_offsets.len(),
                unique_sectors_read: unique_sectors.len(),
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
                let slot = sector_to_slot[&sec];
                let src_off = slot
                    .checked_mul(align_usize)
                    .and_then(|base| base.checked_add(in_sec))
                    .ok_or_else(|| MemError::InvalidArgument("nvme_gather_fixed stage read offset overflow".into()))?;
                // SAFETY: `stage` is freshly allocated (disjoint from `dst_host_ptr`), and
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
            unique_sectors_read: unique_sectors.len(),
            bytes_read_odirect: total_stage_bytes as u64,
            cancelled: false,
        })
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
    /// Opens an existing 4096B-aligned span (e.g. a `.kew` shard) as a read-only `NvmeBacking`.
    pub fn open_existing(
        file_path: PathBuf,
        base_offset: u64,
        logical_bytes: u64,
        disk_bytes: u64,
        align_bytes: u64,
        temp_owned: bool,
    ) -> Result<Self, MemError> {
        let align = align_bytes.max(KEW_ALIGN_BYTES);
        if base_offset % align != 0 || disk_bytes % align != 0 || disk_bytes < logical_bytes {
            return Err(MemError::InvalidAlignment { tier: ArenaTier::NvmeDirect, align });
        }
        let file = DirectFile::open_readonly(&file_path)?;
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
/// `engine.align_bytes()`.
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
    let file = DirectFile::create_readwrite(path)?;
    if logical_bytes == 0 {
        return Ok(0);
    }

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
            engine.write_at(&file, aligned_prefix, &tail)?;
            return aligned_prefix
                .checked_add(align)
                .ok_or_else(|| MemError::InvalidArgument("spill disk_bytes overflow".into()));
        }
        return Ok(aligned_prefix);
    }

    // Fallback for unaligned caller pointer: bounded aligned reusable AlignedBuf.
    let disk_bytes =
        align_up(logical_bytes, align).ok_or_else(|| MemError::InvalidArgument("spill disk_bytes overflow".into()))?;
    let buf_len = disk_bytes.min(chunk_bytes as u64) as usize;
    let mut stage = AlignedBuf::new(buf_len, align_usize)?;
    let mut off = 0u64;
    while off < disk_bytes {
        let disk_take = (disk_bytes - off).min(buf_len as u64) as usize;
        let copy_take = logical_bytes.saturating_sub(off).min(disk_take as u64) as usize;
        stage.as_mut_slice()[..disk_take].fill(0);
        if copy_take > 0 {
            // SAFETY: `[off, off + copy_take) <= logical_bytes` and `stage` is freshly allocated.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr.add(off as usize), stage.as_mut_ptr(), copy_take);
            }
        }
        // SAFETY: `stage` is `align`-aligned with length >= `disk_take`.
        unsafe {
            engine.write_raw_aligned(&file, off, stage.as_ptr(), disk_take)?;
        }
        off += disk_take as u64;
    }
    Ok(disk_bytes)
}

/// Restores `[dst_ptr, dst_ptr + logical_bytes)` from `path` via `O_DIRECT` chunks aligned to
/// `engine.align_bytes()`.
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
    let file = DirectFile::open_readonly(path)?;
    if logical_bytes == 0 {
        return Ok(0);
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
            engine.read_at(&file, aligned_prefix, &mut tail)?;
            // SAFETY: `[aligned_prefix, aligned_prefix + rem) == logical_bytes`, disjoint from `tail`.
            unsafe {
                std::ptr::copy_nonoverlapping(tail.as_ptr(), dst_ptr.add(aligned_prefix as usize), rem);
            }
            return aligned_prefix
                .checked_add(align)
                .ok_or_else(|| MemError::InvalidArgument("restore disk_bytes overflow".into()));
        }
        return Ok(aligned_prefix);
    }

    // Fallback for unaligned caller pointer: bounded aligned reusable AlignedBuf.
    let disk_bytes = align_up(logical_bytes, align)
        .ok_or_else(|| MemError::InvalidArgument("restore disk_bytes overflow".into()))?;
    let buf_len = disk_bytes.min(chunk_bytes as u64) as usize;
    let mut stage = AlignedBuf::new(buf_len, align_usize)?;
    let mut off = 0u64;
    while off < disk_bytes {
        let disk_take = (disk_bytes - off).min(buf_len as u64) as usize;
        // SAFETY: `stage` is `align`-aligned with length >= `disk_take`.
        unsafe {
            engine.read_raw_aligned(&file, off, stage.as_mut_ptr(), disk_take)?;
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

/// Safe wrapper over [`spill_region_odirect`] for a 4096B-aligned [`AlignedBuf`].
pub fn spill_aligned_buf(engine: &NvmeDirectEngine, path: &Path, buf: &AlignedBuf) -> Result<u64, MemError> {
    // SAFETY: `buf.as_ptr()` is valid and readable for `buf.len()` bytes.
    unsafe { spill_region_odirect(engine, path, buf.as_ptr(), buf.len() as u64) }
}

/// Safe wrapper over [`restore_region_odirect`] for a 4096B-aligned [`AlignedBuf`].
pub fn restore_aligned_buf(engine: &NvmeDirectEngine, path: &Path, buf: &mut AlignedBuf) -> Result<u64, MemError> {
    // SAFETY: `buf.as_mut_ptr()` is valid and writable for `buf.len()` bytes.
    unsafe { restore_region_odirect(engine, path, buf.as_mut_ptr(), buf.len() as u64) }
}
