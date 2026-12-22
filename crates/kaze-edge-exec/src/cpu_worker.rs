//! Resident NUMA-pinned CPU worker reactor and `KazeCpuCtx` thread pool
//! matching the C-ABI contract (`include/kaze_edge_cpu_abi.h`) byte-for-byte.
//!
//! Features:
//! - Exact `#[repr(C)]` `KazeCpuCtx` with `parallel_for`, `parallel_steal` (atomic `fetch_add`),
//!   and 64B-aligned 256 KiB per-thread `thread_scratch`.
//! - Dynamic NUMA topology discovery and thread affinity pinning to physical cores in
//!   NUMA-distance order from the GPU-local node (delegated via `kaze_edge_mem::os`).
//! - Lock-free doorbell polling on `host_mapped` `host_ptr` supporting `nonzero_u64`/`nonzero_u32`
//!   (`clear_on_ack`), `monotonic_u32`/`monotonic_u64`, and `store_release_u64`/`store_release_u32`.
//! - Hybrid `spin_budget` spin -> `Condvar` park so idle workers consume 0% CPU.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use kaze_edge_manifest::{NumaPolicy, SignalMode, SignalSpecialValue, SignalValue, WatchMode};
use kaze_edge_mem::os;
pub use kaze_edge_mem::os::{
    numa_node_physical_cores, numa_nodes_by_distance, parse_cpulist, physical_cores_from_cpus,
    pin_current_thread_to_cpu,
};

use crate::dma_worker::DmaWorkerReactor;
use crate::nvme_worker::NvmeWorkerReactor;
use crate::ExecError;

/// Exact frozen ABI version from `include/kaze_edge_cpu_abi.h`.
pub const KAZE_EDGE_CPU_ABI_VERSION: u32 = 1;

/// Default per-worker 64-byte aligned thread scratch size (256 KiB).
pub const THREAD_SCRATCH_BYTES: usize = 256 * 1024;
pub const THREAD_SCRATCH_ALIGN: usize = 64;

/// Idle spin/yield grace window (in ms) before disarmed reactors and pool helpers auto-park on
/// `Condvar` (`0%` idle CPU) so steady-state back-to-back decode steps incur zero futex churn.
pub(crate) const WORKER_IDLE_PARK_MS: u64 = 3;

/// `typedef void (*kaze_cpu_task_fn_t)(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx);`
pub type KazeCpuTaskFn = unsafe extern "C" fn(worker_idx: u32, chunk_id: u32, user_ctx: *mut c_void);

/// `typedef int32_t (*kaze_cpu_op_fn_t)(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx);`
pub type KazeCpuOpFn = unsafe extern "C" fn(args_pack: *const u8, args_size: u32, ctx: *const KazeCpuCtx) -> i32;

/// Exact C-ABI `struct KazeCpuCtx` matching `include/kaze_edge_cpu_abi.h` byte-for-byte
/// (`sizeof == 112`, `offsetof(worker_numa_node) == 96`, zero implicit padding).
#[repr(C)]
pub struct KazeCpuCtx {
    pub abi_version: u32,
    pub struct_size: u32,
    pub num_workers: u32,
    pub numa_node: u32,
    pub num_numa_nodes: u32,
    pub flags: u32,
    pub step_id: u64,
    pub watch_value: u64,
    pub pool_handle: *mut c_void,
    pub cancel_flag: *const u32,
    pub reserved: [u64; 2],
    pub parallel_for: Option<
        unsafe extern "C" fn(pool_handle: *mut c_void, total_chunks: u32, fn_ptr: KazeCpuTaskFn, user_ctx: *mut c_void),
    >,
    pub parallel_steal: Option<
        unsafe extern "C" fn(pool_handle: *mut c_void, total_chunks: u32, fn_ptr: KazeCpuTaskFn, user_ctx: *mut c_void),
    >,
    pub thread_scratch:
        Option<unsafe extern "C" fn(pool_handle: *mut c_void, worker_idx: u32, out_bytes: *mut usize) -> *mut c_void>,
    pub worker_numa_node: Option<unsafe extern "C" fn(pool_handle: *mut c_void, worker_idx: u32) -> u32>,
    pub parallel_for_numa: Option<
        unsafe extern "C" fn(
            pool_handle: *mut c_void,
            numa_node: u32,
            total_chunks: u32,
            fn_ptr: KazeCpuTaskFn,
            user_ctx: *mut c_void,
        ),
    >,
}

/// 8-byte-aligned byte buffer backed by `Vec<u64>`, guaranteeing `as_ptr()` meets the
/// C-ABI contract alignment requirement for `cpu_cabi` `args_pack` struct casts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AlignedPackBuf {
    words: Vec<u64>,
    byte_len: usize,
}

impl AlignedPackBuf {
    /// Allocates an empty buffer with capacity for at least `bytes` bytes.
    pub fn with_byte_capacity(bytes: usize) -> Self {
        Self { words: Vec::with_capacity(bytes.div_ceil(8)), byte_len: 0 }
    }

    /// Allocates a zero-initialized buffer of `bytes` bytes.
    pub fn zeroed(bytes: usize) -> Self {
        Self { words: vec![0u64; bytes.div_ceil(8)], byte_len: bytes }
    }

    /// Creates an 8-byte-aligned copy of `src`.
    pub fn from_bytes(src: &[u8]) -> Self {
        let mut buf = Self::with_byte_capacity(src.len());
        buf.copy_from_slice(src);
        buf
    }

    /// Logical byte length of the packed arguments.
    pub fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` when `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Resets length to 0 while keeping underlying `u64` capacity for zero-alloc reuse.
    pub fn clear(&mut self) {
        self.byte_len = 0;
    }

    /// Resizes the logical byte length, zero-initializing any newly exposed bytes.
    pub fn resize_zeroed(&mut self, new_len: usize) {
        let needed_words = new_len.div_ceil(8);
        if needed_words > self.words.len() {
            self.words.resize(needed_words, 0);
        }
        let old_len = self.byte_len;
        self.byte_len = new_len;
        if new_len > old_len {
            self.as_bytes_mut()[old_len..new_len].fill(0);
        }
    }

    /// Replaces the contents with `src` while preserving 8-byte alignment.
    pub fn copy_from_slice(&mut self, src: &[u8]) {
        let needed_words = src.len().div_ceil(8);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, 0);
        }
        self.byte_len = src.len();
        if !src.is_empty() {
            self.as_bytes_mut().copy_from_slice(src);
        }
    }

    /// Returns an 8-byte-aligned read-only pointer to the packed argument bytes.
    pub fn as_ptr(&self) -> *const u8 {
        if self.words.is_empty() {
            std::ptr::NonNull::<u64>::dangling().as_ptr().cast::<u8>()
        } else {
            self.words.as_ptr().cast::<u8>()
        }
    }

    /// Views the packed argument bytes as a byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        if self.byte_len == 0 {
            return &[];
        }
        // SAFETY: `self.words` holds initialized `u64` words with `self.words.len() * 8 >= self.byte_len`.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.byte_len) }
    }

    /// Views the packed argument bytes as a mutable byte slice.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            return &mut [];
        }
        // SAFETY: `&mut self` grants exclusive access and `self.words.len() * 8 >= self.byte_len`.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.byte_len) }
    }
}

// ---------------------------------------------------------------------------
// NUMA physical core selection (delegating OS affinity/sysfs to kaze-edge-mem::os)
// ---------------------------------------------------------------------------

/// Pure-CPU topology core selector (testable across arbitrary sparse NUMA topologies).
///
/// Returns `(core_ids, core_numa_nodes, primary_numa_node, num_numa_nodes)` where
/// `num_numa_nodes` is computed strictly AFTER truncating to `num_workers`.
pub(crate) fn select_worker_cores_from_topology(
    policy: NumaPolicy,
    base_node: u32,
    by_dist: &[(u32, u32)],
    node_physical_cores: &BTreeMap<u32, Vec<u32>>,
    num_workers: usize,
    excluded_cores: &BTreeSet<u32>,
) -> (Vec<u32>, Vec<u32>, u32, u32) {
    let want = num_workers.max(1);
    let mut seen_avail = BTreeSet::new();
    let mut avail_by_node: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut fallback_by_node: Vec<(u32, Vec<u32>)> = Vec::new();

    for &(_dist, node_id) in by_dist {
        let Some(node_cores) = node_physical_cores.get(&node_id) else {
            continue;
        };
        let mut unclaimed = Vec::new();
        let mut claimed = Vec::new();
        for &c in node_cores {
            if !seen_avail.insert(c) {
                continue;
            }
            if excluded_cores.contains(&c) {
                claimed.push(c);
            } else {
                unclaimed.push(c);
            }
        }
        if !unclaimed.is_empty() {
            avail_by_node.push((node_id, unclaimed));
        }
        if !claimed.is_empty() {
            fallback_by_node.push((node_id, claimed));
        }
    }

    let collect_from = |buckets: &[(u32, Vec<u32>)], need: usize, out: &mut Vec<(u32, u32)>| {
        if need == 0 || buckets.is_empty() {
            return;
        }
        match policy {
            NumaPolicy::GpuLocal | NumaPolicy::Any => {
                for (node_id, cores) in buckets {
                    for &c in cores {
                        if out.len() >= need {
                            return;
                        }
                        out.push((c, *node_id));
                    }
                }
            }
            NumaPolicy::NumaTp => {
                // Balance worker count across all online nodes with available cores, keeping each
                // node's assigned workers contiguous in worker_idx for StaticFor cache/NUMA locality.
                let mut take = vec![0usize; buckets.len()];
                let mut assigned = out.len();
                while assigned < need {
                    let mut progressed = false;
                    for (i, (_, cores)) in buckets.iter().enumerate() {
                        if assigned >= need {
                            break;
                        }
                        if take[i] < cores.len() {
                            take[i] += 1;
                            assigned += 1;
                            progressed = true;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
                for (i, (node_id, cores)) in buckets.iter().enumerate() {
                    for &c in cores.iter().take(take[i]) {
                        out.push((c, *node_id));
                    }
                }
            }
        }
    };

    let mut selected: Vec<(u32, u32)> = Vec::with_capacity(want);
    collect_from(&avail_by_node, want, &mut selected);
    if selected.len() < want {
        collect_from(&fallback_by_node, want, &mut selected);
    }
    if selected.is_empty() {
        let n = thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
        for c in 0..(n as u32) {
            selected.push((c, base_node));
        }
    }
    selected.truncate(want);

    let mut used_nodes = BTreeSet::new();
    let mut core_ids = Vec::with_capacity(selected.len());
    let mut core_nodes = Vec::with_capacity(selected.len());
    for (c, node) in selected {
        used_nodes.insert(node);
        core_ids.push(c);
        core_nodes.push(node);
    }
    let primary_node = core_nodes.first().copied().unwrap_or(base_node);
    let num_nodes = used_nodes.len().max(1) as u32;
    (core_ids, core_nodes, primary_node, num_nodes)
}

/// Selects physical CPU cores to pin `num_workers` threads according to `policy` and GPU NUMA node,
/// strictly avoiding `excluded_cores` whenever unclaimed physical cores exist.
///
/// Returns `(core_ids, core_numa_nodes, primary_numa_node, num_numa_nodes)`.
pub fn select_worker_cores_excluding(
    policy: NumaPolicy,
    gpu_numa_node: i32,
    num_workers: usize,
    excluded_cores: &BTreeSet<u32>,
) -> (Vec<u32>, Vec<u32>, u32, u32) {
    let base_node = if gpu_numa_node >= 0 { gpu_numa_node as u32 } else { 0 };
    let topo = os::cached_numa_topology();
    let by_dist = numa_nodes_by_distance(base_node);
    select_worker_cores_from_topology(
        policy,
        base_node,
        &by_dist,
        &topo.node_physical_cores,
        num_workers,
        excluded_cores,
    )
}

/// Selects physical CPU cores to pin `num_workers` threads according to `policy` and GPU NUMA node.
///
/// Orders NUMA nodes by ACPI/SLIT distance from `gpu_numa_node`:
/// - `GpuLocal`: fills from the GPU-local node first and spills to nearest neighbor nodes only if needed.
/// - `NumaTp`: balances workers evenly across actual online NUMA nodes.
/// - `Any`: fills physical cores across online NUMA nodes in distance order.
pub fn select_worker_cores(policy: NumaPolicy, gpu_numa_node: i32, num_workers: usize) -> (Vec<u32>, u32, u32) {
    let (cores, _nodes, primary_node, num_nodes) =
        select_worker_cores_excluding(policy, gpu_numa_node, num_workers, &BTreeSet::new());
    (cores, primary_node, num_nodes)
}

/// Selects a dedicated physical CPU core for a lightweight auxiliary I/O reactor (`dma` or `nvme`)
/// that strictly avoids colliding with any physical core already pinned by `CpuWorkerReactor`s.
///
/// Picks the closest unclaimed physical core in NUMA distance order from `gpu_numa_node` so
/// DMA/NVMe polling never contends with SIMD compute workers.
pub fn select_aux_reactor_core(gpu_numa_node: i32, excluded_cores: &BTreeSet<u32>, slot_idx: usize) -> Option<u32> {
    let base_node = if gpu_numa_node >= 0 { gpu_numa_node as u32 } else { 0 };
    let topo = os::cached_numa_topology();
    let by_dist = numa_nodes_by_distance(base_node);
    let mut free = Vec::new();
    for &(_dist, node_id) in &by_dist {
        let cores =
            topo.node_physical_cores.get(&node_id).cloned().unwrap_or_else(|| numa_node_physical_cores(node_id));
        for core in cores {
            if !excluded_cores.contains(&core) && !free.contains(&core) {
                free.push(core);
            }
        }
    }
    if free.is_empty() {
        return None;
    }
    Some(free[slot_idx % free.len()])
}

// ---------------------------------------------------------------------------
// 64B-aligned NUMA-local per-thread scratch memory
// ---------------------------------------------------------------------------

struct AlignedScratch {
    ptr: *mut u8,
    logical_bytes: usize,
    mapped_len: usize,
}

// SAFETY: `AlignedScratch` exclusively owns its page-aligned anonymous mapping, indexed uniquely per worker.
unsafe impl Send for AlignedScratch {}
// SAFETY: Each worker thread accesses only its own `scratches[worker_idx]` slot.
unsafe impl Sync for AlignedScratch {}

impl AlignedScratch {
    fn new(bytes: usize, numa_node: Option<u32>) -> Result<Self, ExecError> {
        let logical_bytes = bytes.max(THREAD_SCRATCH_ALIGN);
        let (ptr, mapped_len) = os::mmap_anonymous(logical_bytes)?;
        if let Some(node) = numa_node {
            if node < 64 {
                // Bind physical pages strictly to the worker's pinned NUMA node before faulting.
                // SAFETY: `[ptr, +mapped_len)` is a fresh OS-page-aligned anonymous mapping.
                let _ = unsafe { os::mbind_pages(ptr, mapped_len, os::NumaBindTarget::SingleNode(node)) };
            }
        }
        // Fault and zero-initialize the mapping so `mbind` placement is materialized immediately.
        // SAFETY: `[ptr, +mapped_len)` is writable memory freshly mapped above.
        unsafe {
            std::ptr::write_bytes(ptr, 0, mapped_len);
        }
        Ok(Self { ptr, logical_bytes, mapped_len })
    }
}

impl Drop for AlignedScratch {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.mapped_len > 0 {
            // SAFETY: `(self.ptr, self.mapped_len)` was created by `os::mmap_anonymous` in `AlignedScratch::new`.
            unsafe {
                os::munmap_region(self.ptr, self.mapped_len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Resident Lock-Free Thread Pool implementing KazeCpuCtx callbacks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum DispatchMode {
    StaticFor,
    DynamicSteal,
    StaticForNuma(u32),
}

struct ActiveJob {
    mode: DispatchMode,
    total_chunks: u32,
    fn_ptr: Option<KazeCpuTaskFn>,
    user_ctx: usize, // *mut c_void stored as usize for Send/Sync
}

/// 64-byte cache-line-aligned wrapper eliminating cross-core false sharing between hot
/// contended atomics (`next_chunk`, `done_workers`) and read-mostly dispatch metadata (`job`/`job_epoch`).
#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

struct JobDispatchSlot {
    job_epoch: AtomicU64,
    // Protected only when publishing the job before epoch increment
    job: std::cell::UnsafeCell<ActiveJob>,
}

struct ParkState {
    armed: AtomicBool,
    arm_epoch: AtomicU64,
    shutdown: AtomicBool,
    parked_helpers: AtomicU32,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

pub(crate) struct PoolShared {
    num_workers: u32,
    primary_numa_node: u32,
    worker_numa_nodes: Vec<u32>,
    worker_numa_rank: Vec<u32>,
    worker_numa_group_size: Vec<u32>,
    numa_group_counts: BTreeMap<u32, u32>,
    spin_budget: u64,
    scratches: Vec<AlignedScratch>,

    // Lock-free job dispatch state isolated onto dedicated 64B cache lines:
    // - `job_dispatch`: read-mostly during worker execution (written only by worker 0 between epochs)
    // - `next_chunk`: heavily contended atomic `fetch_add` across all workers in `DynamicSteal`
    // - `done_workers`: heavily contended atomic `fetch_add` at job barrier
    // - `park`: cold park/wake state isolated from hot dispatch counters
    job_dispatch: CachePadded<JobDispatchSlot>,
    next_chunk: CachePadded<AtomicU64>,
    done_workers: CachePadded<AtomicU32>,
    park: CachePadded<ParkState>,
}

impl PoolShared {
    /// Wakes helpers into hot spin using a lock-free `SeqCst` Dekker fast path (0 mutex/futex
    /// when helpers are already spinning within their hot window).
    pub(crate) fn arm_helpers(&self) {
        self.park.arm_epoch.fetch_add(1, Ordering::SeqCst);
        self.park.armed.store(true, Ordering::SeqCst);
        if self.park.parked_helpers.load(Ordering::SeqCst) > 0 {
            let _g = self.park.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.park.park_cv.notify_all();
        }
    }

    /// Releases helpers from armed state into their `WORKER_IDLE_PARK_MS` auto-park grace window.
    pub(crate) fn quiesce_helpers(&self) {
        self.park.armed.store(false, Ordering::Release);
    }
}

// SAFETY: `PoolShared` coordinates worker access to `job` via `job_epoch` release/acquire
// synchronization and only mutates `job` from worker 0 while all helpers are idle.
unsafe impl Send for PoolShared {}
// SAFETY: Shared references perform atomic/mutex-synchronized pool dispatch.
unsafe impl Sync for PoolShared {}

pub struct CpuThreadPool {
    pub(crate) shared: Arc<PoolShared>,
    helpers: Vec<JoinHandle<()>>,
    cancel_flag: Arc<AtomicU32>,
    pub numa_node: u32,
    pub num_numa_nodes: u32,
    pub core_ids: Vec<u32>,
    pub core_numa_nodes: Vec<u32>,
}

impl CpuThreadPool {
    pub fn new(
        num_workers: usize,
        policy: NumaPolicy,
        gpu_numa_node: i32,
        spin_budget: u64,
    ) -> Result<Self, ExecError> {
        Self::new_with_options(
            num_workers,
            policy,
            gpu_numa_node,
            spin_budget,
            THREAD_SCRATCH_BYTES,
            &BTreeSet::new(),
            None,
        )
    }

    pub fn new_with_options(
        num_workers: usize,
        policy: NumaPolicy,
        gpu_numa_node: i32,
        spin_budget: u64,
        scratch_bytes: usize,
        excluded_cores: &BTreeSet<u32>,
        cancel_flag: Option<Arc<AtomicU32>>,
    ) -> Result<Self, ExecError> {
        let n = num_workers.max(1);
        let (core_ids, core_numa_nodes, numa_node, num_numa_nodes) =
            select_worker_cores_excluding(policy, gpu_numa_node, n, excluded_cores);
        Self::from_selected_topology(
            n,
            core_ids,
            core_numa_nodes,
            numa_node,
            num_numa_nodes,
            spin_budget,
            scratch_bytes,
            cancel_flag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_selected_topology(
        n: usize,
        core_ids: Vec<u32>,
        core_numa_nodes: Vec<u32>,
        numa_node: u32,
        num_numa_nodes: u32,
        spin_budget: u64,
        scratch_bytes: usize,
        cancel_flag: Option<Arc<AtomicU32>>,
    ) -> Result<Self, ExecError> {
        let (worker_numa_nodes, worker_numa_rank, worker_numa_group_size, numa_group_counts) =
            build_worker_numa_tables(n, &core_numa_nodes, numa_node);

        let mut scratches = Vec::with_capacity(n);
        for &node in &worker_numa_nodes {
            scratches.push(AlignedScratch::new(scratch_bytes, Some(node))?);
        }

        let shared = Arc::new(PoolShared {
            num_workers: n as u32,
            primary_numa_node: numa_node,
            worker_numa_nodes,
            worker_numa_rank,
            worker_numa_group_size,
            numa_group_counts,
            spin_budget: spin_budget.max(1024),
            scratches,
            job_dispatch: CachePadded(JobDispatchSlot {
                job_epoch: AtomicU64::new(0),
                job: std::cell::UnsafeCell::new(ActiveJob {
                    mode: DispatchMode::StaticFor,
                    total_chunks: 0,
                    fn_ptr: None,
                    user_ctx: 0,
                }),
            }),
            next_chunk: CachePadded(AtomicU64::new(0)),
            done_workers: CachePadded(AtomicU32::new(0)),
            park: CachePadded(ParkState {
                armed: AtomicBool::new(false),
                arm_epoch: AtomicU64::new(0),
                shutdown: AtomicBool::new(false),
                parked_helpers: AtomicU32::new(0),
                park_mu: Mutex::new(()),
                park_cv: Condvar::new(),
            }),
        });

        // Spawn helper threads for worker_idx = 1..n (worker_idx = 0 is the reactor thread).
        let mut helpers = Vec::with_capacity(n.saturating_sub(1));
        for widx in 1..n {
            let shared_cl = Arc::clone(&shared);
            let pin_core = core_ids.get(widx).copied();
            match thread::Builder::new().name(format!("kaze-cpu-w{widx}")).spawn(move || {
                if let Some(c) = pin_core {
                    pin_current_thread_to_cpu(c);
                }
                helper_thread_loop(shared_cl, widx as u32);
            }) {
                Ok(handle) => helpers.push(handle),
                Err(e) => {
                    // Roll back and join all already-spawned helper threads so zero threads leak.
                    {
                        let _g = shared.park.park_mu.lock().unwrap_or_else(|x| x.into_inner());
                        shared.park.shutdown.store(true, Ordering::Release);
                        shared.park.armed.store(false, Ordering::Release);
                        shared.park.park_cv.notify_all();
                    }
                    for h in helpers {
                        let _ = h.join();
                    }
                    return Err(ExecError::Worker(format!("failed to spawn CPU helper thread: {e}")));
                }
            }
        }

        let cancel_flag = cancel_flag.unwrap_or_else(|| Arc::new(AtomicU32::new(0)));
        Ok(Self { shared, helpers, cancel_flag, numa_node, num_numa_nodes, core_ids, core_numa_nodes })
    }

    pub fn num_workers(&self) -> u32 {
        self.shared.num_workers
    }

    pub fn primary_core(&self) -> Option<u32> {
        self.core_ids.first().copied()
    }

    pub fn cancel_flag(&self) -> &Arc<AtomicU32> {
        &self.cancel_flag
    }

    /// Returns `(ptr, logical_bytes)` of worker `worker_idx`'s NUMA-bound scratch slab.
    pub fn scratch_info(&self, worker_idx: usize) -> Option<(*const u8, usize)> {
        self.shared.scratches.get(worker_idx).map(|s| (s.ptr as *const u8, s.logical_bytes))
    }

    /// Wakes helpers into hot spin using a lock-free `SeqCst` Dekker fast path (0 mutex/futex
    /// when helpers are already within their hot-spin window).
    pub fn arm_helpers(&self) {
        self.shared.arm_helpers();
    }

    /// Releases helpers from armed state into their `WORKER_IDLE_PARK_MS` auto-park grace window
    /// (zero mutex/futex churn between consecutive decode steps).
    pub fn quiesce_helpers(&self) {
        self.shared.quiesce_helpers();
    }

    /// Builds a `KazeCpuCtx` valid for the duration of a single CPU op invocation on worker 0.
    pub fn make_ctx(&self, step_id: u64, watch_value: u64) -> KazeCpuCtx {
        KazeCpuCtx {
            abi_version: KAZE_EDGE_CPU_ABI_VERSION,
            struct_size: std::mem::size_of::<KazeCpuCtx>() as u32,
            num_workers: self.shared.num_workers,
            numa_node: self.numa_node,
            num_numa_nodes: self.num_numa_nodes,
            flags: 0,
            step_id,
            watch_value,
            pool_handle: Arc::as_ptr(&self.shared) as *mut c_void,
            cancel_flag: self.cancel_flag.as_ptr() as *const u32,
            reserved: [0u64; 2],
            parallel_for: Some(c_parallel_for),
            parallel_steal: Some(c_parallel_steal),
            thread_scratch: Some(c_thread_scratch),
            worker_numa_node: Some(c_worker_numa_node),
            parallel_for_numa: Some(c_parallel_for_numa),
        }
    }

    pub fn shutdown(&mut self) {
        // Never mutate `self.cancel_flag` here: it may be shared with a live `Engine` and
        // resident workers (e.g. dropping a pre-derive `direct_cpu_pool` during init).
        // Helper threads exit cleanly via `shared.park.shutdown` + `park_cv.notify_all()`.
        {
            let _g = self.shared.park.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.park.shutdown.store(true, Ordering::Release);
            self.shared.park.armed.store(false, Ordering::Release);
            self.shared.park.park_cv.notify_all();
        }
        for h in self.helpers.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for CpuThreadPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn helper_thread_loop(shared: Arc<PoolShared>, worker_idx: u32) {
    const ARMED_YIELD_BUDGET: u32 = 64;
    let mut last_epoch = 0u64;
    let mut idle_spins = 0u64;
    let mut armed_yields = 0u32;

    loop {
        if shared.park.shutdown.load(Ordering::Acquire) {
            return;
        }

        let cur = shared.job_dispatch.job_epoch.load(Ordering::Acquire);
        if cur != last_epoch {
            last_epoch = cur;
            idle_spins = 0;
            armed_yields = 0;
            // SAFETY: `job_epoch` acquire pairs with worker 0's `SeqCst` publish after writing `job`.
            unsafe { execute_worker_slice(&shared, worker_idx) };
            shared.done_workers.fetch_add(1, Ordering::Release);
            continue;
        }

        if shared.park.armed.load(Ordering::Acquire) {
            if idle_spins < shared.spin_budget {
                idle_spins += 1;
                std::hint::spin_loop();
                continue;
            }
            if armed_yields < ARMED_YIELD_BUDGET {
                armed_yields += 1;
                thread::yield_now();
                continue;
            }
            // Adaptive park during long GPU phases while `armed == true` (0% CPU burn instead of
            // indefinite `yield_now()`). Preserves Lesson #4: predicate is checked under `park_mu`
            // paired with `SeqCst` Dekker `(job_epoch, arm_epoch) <-> parked_helpers` so `dispatch_job`
            // and `arm_helpers` never lose a wakeup.
            let cur_arm = shared.park.arm_epoch.load(Ordering::Acquire);
            let mut guard = shared.park.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.park.parked_helpers.fetch_add(1, Ordering::SeqCst);
            while !shared.park.shutdown.load(Ordering::Acquire)
                && shared.job_dispatch.job_epoch.load(Ordering::SeqCst) == last_epoch
                && shared.park.arm_epoch.load(Ordering::SeqCst) == cur_arm
            {
                guard = shared.park.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            shared.park.parked_helpers.fetch_sub(1, Ordering::SeqCst);
            idle_spins = 0;
            armed_yields = 0;
            continue;
        }

        // Disarmed grace period (`WORKER_IDLE_PARK_MS`): stay warm across rapid back-to-back steps
        // without futex churn, then auto-park on Condvar at 0% idle CPU.
        let idle_start = Instant::now();
        let mut grace_spins = 0u32;
        while !shared.park.shutdown.load(Ordering::Acquire)
            && shared.job_dispatch.job_epoch.load(Ordering::Acquire) == last_epoch
            && !shared.park.armed.load(Ordering::Acquire)
        {
            grace_spins += 1;
            if grace_spins <= 512 {
                std::hint::spin_loop();
            } else {
                if grace_spins & 63 == 0 && idle_start.elapsed() >= Duration::from_millis(WORKER_IDLE_PARK_MS) {
                    break;
                }
                thread::yield_now();
            }
        }
        if shared.park.shutdown.load(Ordering::Acquire)
            || shared.job_dispatch.job_epoch.load(Ordering::Acquire) != last_epoch
            || shared.park.armed.load(Ordering::Acquire)
        {
            idle_spins = 0;
            armed_yields = 0;
            continue;
        }

        // Park on Condvar after grace timeout (between requests: 0% idle CPU).
        // `parked_helpers` + `park_mu` + `SeqCst` Dekker pair guarantees zero lost wakeups on x86_64 and ARM64.
        let mut guard = shared.park.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        shared.park.parked_helpers.fetch_add(1, Ordering::SeqCst);
        while !shared.park.shutdown.load(Ordering::Acquire)
            && shared.job_dispatch.job_epoch.load(Ordering::SeqCst) == last_epoch
            && !shared.park.armed.load(Ordering::SeqCst)
        {
            guard = shared.park.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        shared.park.parked_helpers.fetch_sub(1, Ordering::SeqCst);
        idle_spins = 0;
        armed_yields = 0;
    }
}

thread_local! {
    /// Re-entrancy flag set while a thread is executing a `KazeCpuTaskFn` callback inside
    /// `CpuThreadPool`. Prevents nested `parallel_for` / `parallel_steal` / `parallel_for_numa`
    /// calls from clobbering `job_dispatch` or deadlocking the worker barrier.
    static IN_CPU_DISPATCH: Cell<bool> = const { Cell::new(false) };
    /// Active `worker_idx` of the thread currently inside `execute_worker_slice` / inline dispatch.
    static CURRENT_WORKER_IDX: Cell<u32> = const { Cell::new(0) };
}

struct DispatchReentrancyGuard {
    prev_in_dispatch: bool,
    prev_worker_idx: u32,
}

impl DispatchReentrancyGuard {
    fn enter(worker_idx: u32) -> Self {
        let prev_in_dispatch = IN_CPU_DISPATCH.with(|f| f.replace(true));
        let prev_worker_idx = CURRENT_WORKER_IDX.with(|w| w.replace(worker_idx));
        Self { prev_in_dispatch, prev_worker_idx }
    }
}

impl Drop for DispatchReentrancyGuard {
    fn drop(&mut self) {
        IN_CPU_DISPATCH.with(|f| f.set(self.prev_in_dispatch));
        CURRENT_WORKER_IDX.with(|w| w.set(self.prev_worker_idx));
    }
}

unsafe fn execute_worker_slice(shared: &PoolShared, worker_idx: u32) {
    let _reentrancy = DispatchReentrancyGuard::enter(worker_idx);
    // SAFETY: Caller synchronized via `job_epoch` so `shared.job_dispatch.job` is immutable for this epoch.
    let job = unsafe { &*shared.job_dispatch.job.get() };
    let Some(task_fn) = job.fn_ptr else {
        return;
    };
    let user_ctx = job.user_ctx as *mut c_void;
    let total = job.total_chunks;
    if total == 0 {
        return;
    }

    match job.mode {
        DispatchMode::StaticFor => {
            let nw = shared.num_workers.max(1);
            let base = total / nw;
            let rem = total % nw;
            let start = worker_idx * base + worker_idx.min(rem);
            let count = base + u32::from(worker_idx < rem);
            for chunk in start..(start + count) {
                // SAFETY: Caller guarantees `task_fn` and `user_ctx` are thread-safe for disjoint chunks.
                unsafe { task_fn(worker_idx, chunk, user_ctx) };
            }
        }
        DispatchMode::DynamicSteal => loop {
            let chunk = shared.next_chunk.fetch_add(1, Ordering::Relaxed);
            if chunk >= u64::from(total) {
                break;
            }
            // SAFETY: `fetch_add` assigns each `chunk < total` uniquely across workers.
            unsafe { task_fn(worker_idx, chunk as u32, user_ctx) };
        },
        DispatchMode::StaticForNuma(target_node) => {
            if shared.worker_numa_nodes.get(worker_idx as usize).copied() != Some(target_node) {
                return;
            }
            let rank = shared.worker_numa_rank[worker_idx as usize];
            let nw = shared.worker_numa_group_size[worker_idx as usize].max(1);
            let base = total / nw;
            let rem = total % nw;
            let start = rank * base + rank.min(rem);
            let count = base + u32::from(rank < rem);
            for chunk in start..(start + count) {
                // SAFETY: Caller guarantees `task_fn` and `user_ctx` are thread-safe for disjoint chunks.
                unsafe { task_fn(worker_idx, chunk, user_ctx) };
            }
        }
    }
}

fn build_worker_numa_tables(
    n: usize,
    core_numa_nodes: &[u32],
    primary_numa_node: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, BTreeMap<u32, u32>) {
    let mut worker_numa_nodes = Vec::with_capacity(n);
    let mut numa_group_counts: BTreeMap<u32, u32> = BTreeMap::new();
    for widx in 0..n {
        let node = core_numa_nodes.get(widx).copied().unwrap_or(primary_numa_node);
        worker_numa_nodes.push(node);
        *numa_group_counts.entry(node).or_insert(0) += 1;
    }
    let mut seen_per_node: BTreeMap<u32, u32> = BTreeMap::new();
    let mut worker_numa_rank = Vec::with_capacity(n);
    let mut worker_numa_group_size = Vec::with_capacity(n);
    for &node in &worker_numa_nodes {
        let rank = seen_per_node.entry(node).or_insert(0);
        worker_numa_rank.push(*rank);
        *rank += 1;
        worker_numa_group_size.push(numa_group_counts[&node]);
    }
    (worker_numa_nodes, worker_numa_rank, worker_numa_group_size, numa_group_counts)
}

unsafe fn dispatch_job(
    pool_handle: *mut c_void,
    mode: DispatchMode,
    total_chunks: u32,
    fn_ptr: KazeCpuTaskFn,
    user_ctx: *mut c_void,
) {
    if pool_handle.is_null() || total_chunks == 0 {
        return;
    }
    // Re-entrancy guard: nested `parallel_for`/`parallel_steal`/`parallel_for_numa` calls from
    // inside an active task callback fall back to inline serial execution on the calling thread,
    // preserving its `worker_idx` scratch slot and preventing barrier deadlock.
    if IN_CPU_DISPATCH.with(|f| f.get()) {
        let cur_widx = CURRENT_WORKER_IDX.with(|w| w.get());
        for chunk in 0..total_chunks {
            // SAFETY: Caller guarantees `fn_ptr` and `user_ctx` are valid for `0..total_chunks`.
            unsafe { fn_ptr(cur_widx, chunk, user_ctx) };
        }
        return;
    }
    // SAFETY: `pool_handle` comes from `CpuThreadPool::make_ctx` and outlives the `KazeCpuOpFn` call.
    let shared = unsafe { &*(pool_handle as *const PoolShared) };

    // Fast path: single-worker pool (or 1-chunk non-NUMA-targeted job) executes inline with zero sync overhead.
    if shared.num_workers <= 1 || (total_chunks == 1 && !matches!(mode, DispatchMode::StaticForNuma(_))) {
        let _reentrancy = DispatchReentrancyGuard::enter(0);
        for chunk in 0..total_chunks {
            // SAFETY: Caller guarantees `fn_ptr` and `user_ctx` are valid for `0..total_chunks`.
            unsafe { fn_ptr(0, chunk, user_ctx) };
        }
        return;
    }

    // Publish job description, reset counters, and bump epoch.
    // SAFETY: Only worker 0 calls `dispatch_job` and all helpers finished the prior epoch before returning.
    unsafe {
        *shared.job_dispatch.job.get() =
            ActiveJob { mode, total_chunks, fn_ptr: Some(fn_ptr), user_ctx: user_ctx as usize };
    }
    shared.next_chunk.store(0, Ordering::Relaxed);
    shared.done_workers.store(0, Ordering::Release);
    shared.job_dispatch.job_epoch.fetch_add(1, Ordering::SeqCst);

    if shared.park.parked_helpers.load(Ordering::SeqCst) > 0 {
        let _g = shared.park.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        shared.park.park_cv.notify_all();
    }

    // Worker 0 executes concurrently with helpers 1..num_workers.
    // SAFETY: `shared.job` was published above and remains valid until all helpers finish.
    unsafe { execute_worker_slice(shared, 0) };

    // Wait for all helpers (num_workers - 1) to complete with bounded yield backoff.
    let expected_helpers = shared.num_workers - 1;
    let mut wait_spins = 0u64;
    while shared.done_workers.load(Ordering::Acquire) < expected_helpers {
        wait_spins += 1;
        if wait_spins < 4096 {
            std::hint::spin_loop();
        } else {
            thread::yield_now();
            wait_spins = 2048;
        }
    }
}

unsafe extern "C" fn c_parallel_for(
    pool_handle: *mut c_void,
    total_chunks: u32,
    fn_ptr: KazeCpuTaskFn,
    user_ctx: *mut c_void,
) {
    // SAFETY: Forwards C-ABI callback arguments to `dispatch_job` per the C-ABI contract.
    unsafe { dispatch_job(pool_handle, DispatchMode::StaticFor, total_chunks, fn_ptr, user_ctx) };
}

unsafe extern "C" fn c_parallel_steal(
    pool_handle: *mut c_void,
    total_chunks: u32,
    fn_ptr: KazeCpuTaskFn,
    user_ctx: *mut c_void,
) {
    // SAFETY: Forwards C-ABI callback arguments to `dispatch_job` per the C-ABI contract.
    unsafe { dispatch_job(pool_handle, DispatchMode::DynamicSteal, total_chunks, fn_ptr, user_ctx) };
}

unsafe extern "C" fn c_thread_scratch(pool_handle: *mut c_void, worker_idx: u32, out_bytes: *mut usize) -> *mut c_void {
    if pool_handle.is_null() {
        if !out_bytes.is_null() {
            // SAFETY: Caller passes either null or a valid writable `*mut usize`.
            unsafe { *out_bytes = 0 };
        }
        return std::ptr::null_mut();
    }
    // SAFETY: `pool_handle` comes from `CpuThreadPool::make_ctx` and outlives the op call.
    let shared = unsafe { &*(pool_handle as *const PoolShared) };
    let Some(buf) = shared.scratches.get(worker_idx as usize) else {
        if !out_bytes.is_null() {
            // SAFETY: Caller passes either null or a valid writable `*mut usize`.
            unsafe { *out_bytes = 0 };
        }
        return std::ptr::null_mut();
    };
    if !out_bytes.is_null() {
        // SAFETY: Caller passes either null or a valid writable `*mut usize`.
        unsafe { *out_bytes = buf.logical_bytes };
    }
    buf.ptr as *mut c_void
}

unsafe extern "C" fn c_worker_numa_node(pool_handle: *mut c_void, worker_idx: u32) -> u32 {
    if pool_handle.is_null() {
        return 0;
    }
    // SAFETY: `pool_handle` comes from `CpuThreadPool::make_ctx` and outlives the op call.
    let shared = unsafe { &*(pool_handle as *const PoolShared) };
    shared.worker_numa_nodes.get(worker_idx as usize).copied().unwrap_or(shared.primary_numa_node)
}

unsafe extern "C" fn c_parallel_for_numa(
    pool_handle: *mut c_void,
    numa_node: u32,
    total_chunks: u32,
    fn_ptr: KazeCpuTaskFn,
    user_ctx: *mut c_void,
) {
    if pool_handle.is_null() || total_chunks == 0 {
        return;
    }
    if IN_CPU_DISPATCH.with(|f| f.get()) {
        let cur_widx = CURRENT_WORKER_IDX.with(|w| w.get());
        for chunk in 0..total_chunks {
            // SAFETY: Caller guarantees `fn_ptr` and `user_ctx` are valid for `0..total_chunks`.
            unsafe { fn_ptr(cur_widx, chunk, user_ctx) };
        }
        return;
    }
    // SAFETY: `pool_handle` comes from `CpuThreadPool::make_ctx` and outlives the op call.
    let shared = unsafe { &*(pool_handle as *const PoolShared) };
    let group_size = shared.numa_group_counts.get(&numa_node).copied().unwrap_or(0);
    if group_size == 0 {
        // Clean fallback when `numa_node` has no dedicated threads in this pool.
        // SAFETY: Forwards C-ABI callback arguments to `dispatch_job` per the C-ABI contract.
        unsafe { dispatch_job(pool_handle, DispatchMode::StaticFor, total_chunks, fn_ptr, user_ctx) };
        return;
    }
    // Inline fast path ONLY when worker 0 belongs to `numa_node` and owns every chunk.
    let w0_on_target = shared.worker_numa_nodes.first().copied() == Some(numa_node);
    if w0_on_target && (group_size == 1 || total_chunks == 1) {
        let _reentrancy = DispatchReentrancyGuard::enter(0);
        for chunk in 0..total_chunks {
            // SAFETY: Caller guarantees `fn_ptr` and `user_ctx` are valid for `0..total_chunks`.
            unsafe { fn_ptr(0, chunk, user_ctx) };
        }
        return;
    }
    // SAFETY: Forwards C-ABI callback arguments to `dispatch_job` per the C-ABI contract.
    unsafe { dispatch_job(pool_handle, DispatchMode::StaticForNuma(numa_node), total_chunks, fn_ptr, user_ctx) };
}

// ---------------------------------------------------------------------------
// Pre-compiled args_pack template & Resident Worker Reactor
// ---------------------------------------------------------------------------

/// Byte template for `cpu_cabi` `args_pack` with offsets patched per-trigger with `watch_value`.
#[derive(Clone, Debug)]
pub struct CpuPackTemplate {
    pub bytes: AlignedPackBuf,
    /// `(byte_offset, width_in_bytes)` slots receiving `watch_value` on each doorbell firing.
    pub watch_value_patches: Vec<(usize, usize)>,
}

impl CpuPackTemplate {
    pub fn materialize(&self, watch_value: u64, scratch: &mut AlignedPackBuf) {
        scratch.copy_from_slice(self.bytes.as_bytes());
        let dst = scratch.as_bytes_mut();
        for &(offset, width) in &self.watch_value_patches {
            match width {
                8 => {
                    if offset.checked_add(8).is_some_and(|end| end <= dst.len()) {
                        dst[offset..offset + 8].copy_from_slice(&watch_value.to_ne_bytes());
                    }
                }
                4 if offset.checked_add(4).is_some_and(|end| end <= dst.len()) => {
                    dst[offset..offset + 4].copy_from_slice(&(watch_value as u32).to_ne_bytes());
                }
                2 if offset.checked_add(2).is_some_and(|end| end <= dst.len()) => {
                    dst[offset..offset + 2].copy_from_slice(&(watch_value as u16).to_ne_bytes());
                }
                1 if offset < dst.len() => {
                    dst[offset] = watch_value as u8;
                }
                _ => {}
            }
        }
    }
}

/// Configuration for a resident CPU worker reactor thread.
pub struct CpuWorkerConfig {
    pub name: String,
    pub op_fn: KazeCpuOpFn,
    pub pack_template: CpuPackTemplate,
    pub watch_host_ptr: usize,
    pub watch_mode: WatchMode,
    pub clear_on_ack: bool,
    pub signal_host_ptr: usize,
    pub signal_mode: SignalMode,
    pub signal_value: SignalValue,
    pub num_workers: usize,
    pub numa_policy: NumaPolicy,
    pub gpu_numa_node: i32,
    pub spin_budget: u64,
    /// Per-worker NUMA-bound scratch size in bytes (defaults to `THREAD_SCRATCH_BYTES` when 0).
    pub scratch_bytes: usize,
    /// Physical CPU core IDs already claimed by other workers (avoided during core selection).
    pub excluded_cores: BTreeSet<u32>,
    /// Optional shared cooperative cancellation flag wired to `KazeCpuCtx::cancel_flag`.
    pub cancel_flag: Option<Arc<AtomicU32>>,
}

struct ReactorControl {
    armed: AtomicBool,
    in_dispatch: AtomicBool,
    quiesce_req: AtomicBool,
    parked: AtomicBool,
    quiesce_waiters: AtomicBool,
    shutdown: AtomicBool,
    has_error: AtomicBool,
    step_id: AtomicU64,
    last_monotonic: AtomicU64,
    dispatches: AtomicU64,
    busy_ns: AtomicU64,
    state_mu: Mutex<()>,
    state_cv: Condvar,
    idle_cv: Condvar,
    last_error: Mutex<Option<String>>,
}

/// Resident out-of-graph worker reactor covering all 3 coprocessor classes (`cpu`, `dma`, `nvme`).
pub enum WorkerReactor {
    Cpu(CpuWorkerReactor),
    Dma(DmaWorkerReactor),
    Nvme(NvmeWorkerReactor),
}

impl WorkerReactor {
    pub fn name(&self) -> &str {
        match self {
            WorkerReactor::Cpu(w) => &w.name,
            WorkerReactor::Dma(w) => &w.name,
            WorkerReactor::Nvme(w) => &w.name,
        }
    }

    pub fn reset_for_step(&self) {
        match self {
            WorkerReactor::Cpu(w) => w.reset_for_step(),
            WorkerReactor::Dma(w) => w.reset_for_step(),
            WorkerReactor::Nvme(w) => w.reset_for_step(),
        }
    }

    pub fn arm(&self, step_id: u64) -> Result<(), ExecError> {
        match self {
            WorkerReactor::Cpu(w) => w.arm(step_id),
            WorkerReactor::Dma(w) => w.arm(step_id),
            WorkerReactor::Nvme(w) => w.arm(step_id),
        }
        Ok(())
    }

    pub fn quiesce(&self) {
        match self {
            WorkerReactor::Cpu(w) => w.quiesce(),
            WorkerReactor::Dma(w) => w.quiesce(),
            WorkerReactor::Nvme(w) => w.quiesce(),
        }
    }

    /// Signals cooperative cancellation to workers that maintain a per-worker cancel latch
    /// (currently `NvmeWorkerReactor`; CPU workers observe the shared `Engine::cancel_flag`).
    pub fn request_cancel(&self) {
        if let WorkerReactor::Nvme(w) = self {
            w.request_cancel();
        }
    }

    pub fn take_error(&self) -> Option<String> {
        match self {
            WorkerReactor::Cpu(w) => w.take_error(),
            WorkerReactor::Dma(w) => w.take_error(),
            WorkerReactor::Nvme(w) => w.take_error(),
        }
    }

    pub fn dispatch_count(&self) -> u64 {
        match self {
            WorkerReactor::Cpu(w) => w.dispatch_count(),
            WorkerReactor::Dma(w) => w.dispatch_count(),
            WorkerReactor::Nvme(w) => w.dispatch_count(),
        }
    }

    pub fn dma_bytes_transferred(&self) -> u64 {
        match self {
            WorkerReactor::Dma(w) => w.bytes_transferred(),
            _ => 0,
        }
    }

    pub fn nvme_unique_sectors(&self) -> u64 {
        match self {
            WorkerReactor::Nvme(w) => w.unique_sectors(),
            _ => 0,
        }
    }

    pub fn nvme_bytes_read(&self) -> u64 {
        match self {
            WorkerReactor::Nvme(w) => w.bytes_read_odirect(),
            _ => 0,
        }
    }

    pub fn cpu_dispatch_count(&self) -> u64 {
        match self {
            WorkerReactor::Cpu(w) => w.dispatch_count(),
            _ => 0,
        }
    }

    pub fn cpu_busy_ns(&self) -> u64 {
        match self {
            WorkerReactor::Cpu(w) => w.busy_ns(),
            _ => 0,
        }
    }

    pub fn dma_busy_ns(&self) -> u64 {
        match self {
            WorkerReactor::Dma(w) => w.busy_ns(),
            _ => 0,
        }
    }

    pub fn nvme_busy_ns(&self) -> u64 {
        match self {
            WorkerReactor::Nvme(w) => w.busy_ns(),
            _ => 0,
        }
    }
}

/// Active resident CPU worker polling a `host_mapped` doorbell and executing `cpu_cabi` ops.
pub struct CpuWorkerReactor {
    pub name: String,
    core_ids: Vec<u32>,
    ctrl: Arc<ReactorControl>,
    pool: Arc<CpuThreadPool>,
    pool_armed: Arc<PoolShared>,
    cancel_flag: Arc<AtomicU32>,
    thread: Option<JoinHandle<()>>,
}

/// Validates `WorkerWatch::clear_on_ack` invariants fail-closed:
/// - `NonzeroU32` / `NonzeroU64` MUST set `clear_on_ack == true` (else infinite dispatch storm).
/// - `MonotonicU32` / `MonotonicU64` MUST set `clear_on_ack == false`.
pub(crate) fn validate_watch_clear_on_ack(
    worker_name: &str,
    mode: WatchMode,
    clear_on_ack: bool,
) -> Result<(), ExecError> {
    match mode {
        WatchMode::NonzeroU32 | WatchMode::NonzeroU64 if !clear_on_ack => Err(ExecError::Worker(format!(
            "worker `{worker_name}`: watch mode `{mode:?}` requires `clear_on_ack: true` to prevent infinite re-dispatch"
        ))),
        WatchMode::MonotonicU32 | WatchMode::MonotonicU64 if clear_on_ack => Err(ExecError::Worker(format!(
            "worker `{worker_name}`: watch mode `{mode:?}` forbids `clear_on_ack: true`"
        ))),
        _ => Ok(()),
    }
}

/// Required byte alignment for a doorbell watched with `mode`.
pub(crate) const fn required_watch_align(mode: WatchMode) -> usize {
    match mode {
        WatchMode::NonzeroU32 | WatchMode::MonotonicU32 => std::mem::align_of::<AtomicU32>(),
        WatchMode::NonzeroU64 | WatchMode::MonotonicU64 => std::mem::align_of::<AtomicU64>(),
    }
}

/// Required byte alignment for a completion signal written with `mode`.
pub(crate) const fn required_signal_align(mode: SignalMode) -> usize {
    match mode {
        SignalMode::StoreReleaseU32 | SignalMode::StreamWriteU32 => std::mem::align_of::<AtomicU32>(),
        SignalMode::StoreReleaseU64 | SignalMode::StreamWriteU64 => std::mem::align_of::<AtomicU64>(),
    }
}

/// Validates that a non-zero pointer `addr` satisfies `align`-byte alignment.
pub(crate) fn check_ptr_align(worker_name: &str, role: &str, addr: u64, align: usize) -> Result<(), ExecError> {
    if addr % (align as u64) != 0 {
        return Err(ExecError::Worker(format!(
            "worker `{worker_name}`: {role} pointer {addr:#x} is not {align}-byte aligned"
        )));
    }
    Ok(())
}

impl CpuWorkerReactor {
    pub fn spawn(cfg: CpuWorkerConfig) -> Result<Self, ExecError> {
        let scratch_bytes = if cfg.scratch_bytes == 0 { THREAD_SCRATCH_BYTES } else { cfg.scratch_bytes };
        let pool = Arc::new(CpuThreadPool::new_with_options(
            cfg.num_workers,
            cfg.numa_policy,
            cfg.gpu_numa_node,
            cfg.spin_budget,
            scratch_bytes,
            &cfg.excluded_cores,
            cfg.cancel_flag.clone(),
        )?);
        Self::spawn_with_pool(cfg, pool)
    }

    /// Spawns a resident CPU worker reactor backed by a shared [`Arc<CpuThreadPool>`] (for
    /// mutually exclusive program workers that are never armed concurrently).
    pub fn spawn_with_pool(cfg: CpuWorkerConfig, pool: Arc<CpuThreadPool>) -> Result<Self, ExecError> {
        validate_watch_clear_on_ack(&cfg.name, cfg.watch_mode, cfg.clear_on_ack)?;
        if cfg.watch_host_ptr == 0 || cfg.signal_host_ptr == 0 {
            return Err(ExecError::Worker(format!(
                "worker `{}`: watch/signal host pointers must be non-null mapped addresses",
                cfg.name
            )));
        }
        check_ptr_align(&cfg.name, "watch_host_ptr", cfg.watch_host_ptr as u64, required_watch_align(cfg.watch_mode))?;
        check_ptr_align(
            &cfg.name,
            "signal_host_ptr",
            cfg.signal_host_ptr as u64,
            required_signal_align(cfg.signal_mode),
        )?;

        let core_ids = pool.core_ids.clone();
        let pool_armed = Arc::clone(&pool.shared);
        let cancel_flag = Arc::clone(pool.cancel_flag());
        let ctrl = Arc::new(ReactorControl {
            armed: AtomicBool::new(false),
            in_dispatch: AtomicBool::new(false),
            quiesce_req: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            quiesce_waiters: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            step_id: AtomicU64::new(0),
            last_monotonic: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            state_mu: Mutex::new(()),
            state_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            last_error: Mutex::new(None),
        });

        let name_clone = cfg.name.clone();
        let ctrl_clone = Arc::clone(&ctrl);
        let pool_thread = Arc::clone(&pool);
        let spin_budget = cfg.spin_budget.max(1024);

        let thread = thread::Builder::new()
            .name(format!("kaze-reactor-{}", cfg.name))
            .spawn(move || {
                if let Some(core) = pool_thread.primary_core() {
                    pin_current_thread_to_cpu(core);
                }
                reactor_loop(cfg, pool_thread, ctrl_clone, spin_budget);
            })
            .map_err(|e| ExecError::Worker(format!("failed to spawn reactor thread: {e}")))?;

        Ok(Self { name: name_clone, core_ids, ctrl, pool, pool_armed, cancel_flag, thread: Some(thread) })
    }

    /// Underlying thread pool (may be shared across mutually exclusive program workers).
    pub fn pool(&self) -> &Arc<CpuThreadPool> {
        &self.pool
    }

    /// Physical CPU core IDs claimed by this CPU worker pool.
    pub fn pinned_cores(&self) -> &[u32] {
        &self.core_ids
    }

    /// Cooperative cancellation flag wired into `KazeCpuCtx::cancel_flag`.
    pub fn cancel_flag(&self) -> &Arc<AtomicU32> {
        &self.cancel_flag
    }

    /// Resets monotonic watch state before a new step (called while disarmed in Step 1).
    pub fn reset_for_step(&self) {
        self.ctrl.last_monotonic.store(0, Ordering::SeqCst);
        if self.ctrl.has_error.swap(false, Ordering::AcqRel) {
            let mut err = self.ctrl.last_error.lock().unwrap_or_else(|e| e.into_inner());
            *err = None;
        }
    }

    /// Step 2 of the execution lifecycle: wake reactor & thread pool helpers into hot spin
    /// using lock-free Dekker fast paths (0 mutex/futex during steady-state decode).
    pub fn arm(&self, step_id: u64) {
        self.ctrl.step_id.store(step_id, Ordering::Release);
        self.pool_armed.arm_helpers();
        self.ctrl.quiesce_req.store(false, Ordering::Release);
        self.ctrl.armed.store(true, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.state_cv.notify_all();
        }
    }

    /// Step 5 of the execution lifecycle: disarm reactor, wait via fast atomic handshake until any
    /// active `op_fn` completes and `reactor_loop` resets `seq = 0`, then release helpers into
    /// their idle auto-park grace window.
    pub fn quiesce(&self) {
        self.ctrl.quiesce_req.store(true, Ordering::SeqCst);
        let was_armed = self.ctrl.armed.swap(false, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.state_cv.notify_all();
        }
        let mut spins = 0u32;
        while (self.ctrl.in_dispatch.load(Ordering::Acquire) || self.ctrl.quiesce_req.load(Ordering::Acquire))
            && !self.ctrl.shutdown.load(Ordering::Acquire)
        {
            if spins < 2048 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let mut g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                self.ctrl.quiesce_waiters.store(true, Ordering::SeqCst);
                while (self.ctrl.in_dispatch.load(Ordering::SeqCst) || self.ctrl.quiesce_req.load(Ordering::SeqCst))
                    && !self.ctrl.shutdown.load(Ordering::Acquire)
                {
                    g = self.ctrl.idle_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                self.ctrl.quiesce_waiters.store(false, Ordering::SeqCst);
                break;
            }
        }
        if was_armed {
            self.pool_armed.quiesce_helpers();
        }
    }

    pub fn take_error(&self) -> Option<String> {
        if !self.ctrl.has_error.swap(false, Ordering::AcqRel) {
            return None;
        }
        self.ctrl.last_error.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub fn dispatch_count(&self) -> u64 {
        self.ctrl.dispatches.load(Ordering::Relaxed)
    }

    pub fn busy_ns(&self) -> u64 {
        self.ctrl.busy_ns.load(Ordering::Relaxed)
    }
}

impl Drop for CpuWorkerReactor {
    fn drop(&mut self) {
        // Shut down ONLY this reactor thread without mutating the shared `Engine::cancel_flag`
        // or disarming a shared `CpuThreadPool` that may still serve live sibling reactors.
        let was_armed = {
            let _g = self.ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.ctrl.shutdown.store(true, Ordering::Release);
            let armed = self.ctrl.armed.swap(false, Ordering::SeqCst);
            self.ctrl.quiesce_req.store(false, Ordering::Release);
            self.ctrl.state_cv.notify_all();
            self.ctrl.idle_cv.notify_all();
            armed
        };
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        if was_armed {
            self.pool_armed.quiesce_helpers();
        }
    }
}

pub(crate) fn poll_doorbell(
    watch_ptr: usize,
    mode: WatchMode,
    clear_on_ack: bool,
    last_monotonic: &AtomicU64,
) -> Option<u64> {
    // SAFETY: `watch_ptr` is a live `host_mapped` mailbox verified non-null and aligned for `mode` in `::spawn`.
    unsafe {
        match mode {
            WatchMode::NonzeroU64 => {
                let atom = &*(watch_ptr as *const AtomicU64);
                let v = atom.load(Ordering::Acquire);
                if v != 0 {
                    if clear_on_ack {
                        let swapped = atom.swap(0, Ordering::AcqRel);
                        if swapped != 0 {
                            return Some(swapped);
                        }
                        return None;
                    }
                    return Some(v);
                }
                None
            }
            WatchMode::NonzeroU32 => {
                let atom = &*(watch_ptr as *const AtomicU32);
                let v = atom.load(Ordering::Acquire);
                if v != 0 {
                    if clear_on_ack {
                        let swapped = atom.swap(0, Ordering::AcqRel);
                        if swapped != 0 {
                            return Some(swapped as u64);
                        }
                        return None;
                    }
                    return Some(v as u64);
                }
                None
            }
            WatchMode::MonotonicU64 => {
                let atom = &*(watch_ptr as *const AtomicU64);
                let v = atom.load(Ordering::Acquire);
                let prev = last_monotonic.load(Ordering::Relaxed);
                if v > prev {
                    last_monotonic.store(v, Ordering::Relaxed);
                    return Some(v);
                }
                None
            }
            WatchMode::MonotonicU32 => {
                let atom = &*(watch_ptr as *const AtomicU32);
                let v = atom.load(Ordering::Acquire) as u64;
                let prev = last_monotonic.load(Ordering::Relaxed);
                if v > prev {
                    last_monotonic.store(v, Ordering::Relaxed);
                    return Some(v);
                }
                None
            }
        }
    }
}

/// Resolves the numeric completion signal payload.
///
/// For `WatchSeq` under `MonotonicU32`/`MonotonicU64`, returns the monotonic doorbell value
/// `watch_val` itself so bypassed layers never cause local dispatch counters to lag behind GPU
/// `memop:wait_u32_ge(mb.done, layer + 1)` expectations!
pub(crate) fn resolve_signal_payload(value: SignalValue, watch_mode: WatchMode, watch_val: u64, seq: u64) -> u64 {
    match value {
        SignalValue::Const(c) => c,
        SignalValue::Special(SignalSpecialValue::WatchValue) => watch_val,
        SignalValue::Special(SignalSpecialValue::WatchSeq) => match watch_mode {
            WatchMode::MonotonicU32 | WatchMode::MonotonicU64 => watch_val,
            WatchMode::NonzeroU32 | WatchMode::NonzeroU64 => seq,
        },
    }
}

pub(crate) fn write_signal(
    signal_ptr: usize,
    mode: SignalMode,
    value: SignalValue,
    watch_mode: WatchMode,
    watch_val: u64,
    seq: u64,
) {
    let payload = resolve_signal_payload(value, watch_mode, watch_val, seq);
    // SAFETY: `signal_ptr` is a live `host_mapped` mailbox verified non-null and aligned for `mode` in `::spawn`.
    unsafe {
        match mode {
            SignalMode::StoreReleaseU64 | SignalMode::StreamWriteU64 => {
                let atom = &*(signal_ptr as *const AtomicU64);
                atom.store(payload, Ordering::Release);
            }
            SignalMode::StoreReleaseU32 | SignalMode::StreamWriteU32 => {
                let atom = &*(signal_ptr as *const AtomicU32);
                atom.store(payload as u32, Ordering::Release);
            }
        }
    }
}

fn reactor_loop(cfg: CpuWorkerConfig, pool: Arc<CpuThreadPool>, ctrl: Arc<ReactorControl>, spin_budget: u64) {
    let mut pack_buf = AlignedPackBuf::with_byte_capacity(cfg.pack_template.bytes.len());
    let mut seq = 0u64;
    let mut idle_spins = 0u64;

    loop {
        if ctrl.shutdown.load(Ordering::Acquire) {
            // `pool` drops cleanly once all sharing `CpuWorkerReactor`s have joined.
            return;
        }

        if !ctrl.armed.load(Ordering::Acquire) {
            idle_spins = 0;
            seq = 0;
            if ctrl.quiesce_req.load(Ordering::Acquire) {
                ctrl.quiesce_req.store(false, Ordering::SeqCst);
                if ctrl.quiesce_waiters.load(Ordering::SeqCst) {
                    let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                    ctrl.idle_cv.notify_all();
                }
            }
            let idle_start = Instant::now();
            let mut grace_spins = 0u32;
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::Acquire)
                && !ctrl.quiesce_req.load(Ordering::Acquire)
            {
                grace_spins += 1;
                if grace_spins <= 512 {
                    std::hint::spin_loop();
                } else {
                    if grace_spins & 63 == 0 && idle_start.elapsed() >= Duration::from_millis(WORKER_IDLE_PARK_MS) {
                        break;
                    }
                    thread::yield_now();
                }
            }
            if ctrl.shutdown.load(Ordering::Acquire)
                || ctrl.armed.load(Ordering::Acquire)
                || ctrl.quiesce_req.load(Ordering::Acquire)
            {
                continue;
            }
            let mut guard = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.parked.store(true, Ordering::SeqCst);
            while !ctrl.shutdown.load(Ordering::Acquire)
                && !ctrl.armed.load(Ordering::SeqCst)
                && !ctrl.quiesce_req.load(Ordering::SeqCst)
            {
                guard = ctrl.state_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            ctrl.parked.store(false, Ordering::SeqCst);
            continue;
        }

        if let Some(watch_val) =
            poll_doorbell(cfg.watch_host_ptr, cfg.watch_mode, cfg.clear_on_ack, &ctrl.last_monotonic)
        {
            idle_spins = 0;
            seq += 1;
            ctrl.in_dispatch.store(true, Ordering::Release);
            let step_id = ctrl.step_id.load(Ordering::Acquire);
            cfg.pack_template.materialize(watch_val, &mut pack_buf);
            let ctx = pool.make_ctx(step_id, watch_val);

            let t_op = Instant::now();
            // SAFETY: `cfg.op_fn` was resolved from a SHA-256 verified `cpu_cabi` `.so`, `pack_buf`
            // holds the 8-byte-aligned manifest-checked `args_pack`, and `ctx` outlives the call.
            let rc = unsafe { (cfg.op_fn)(pack_buf.as_ptr(), pack_buf.len() as u32, &ctx) };
            ctrl.busy_ns.fetch_add(t_op.elapsed().as_nanos() as u64, Ordering::Relaxed);
            ctrl.dispatches.fetch_add(1, Ordering::Relaxed);
            if rc != 0 {
                let mut e = ctrl.last_error.lock().unwrap_or_else(|x| x.into_inner());
                *e = Some(format!(
                    "worker `{}` op returned non-zero error code {rc} (step={step_id}, watch_value={watch_val:#x})",
                    cfg.name
                ));
                ctrl.has_error.store(true, Ordering::Release);
            }
            // Always release GPU completion signal (even on error) to prevent GPU deadlock;
            // Engine checks `take_error()` immediately after `cuStreamSynchronize`.
            write_signal(cfg.signal_host_ptr, cfg.signal_mode, cfg.signal_value, cfg.watch_mode, watch_val, seq);
            ctrl.in_dispatch.store(false, Ordering::SeqCst);
            if ctrl.quiesce_waiters.load(Ordering::SeqCst) {
                let _g = ctrl.state_mu.lock().unwrap_or_else(|e| e.into_inner());
                ctrl.idle_cv.notify_all();
            }
            continue;
        }

        idle_spins += 1;
        if idle_spins < spin_budget {
            std::hint::spin_loop();
        } else {
            // Hybrid yield after spin_budget while still armed (rare long GPU stage).
            thread::yield_now();
            idle_spins = spin_budget / 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn kaze_cpu_ctx_layout_matches_c_header() {
        assert_eq!(size_of::<KazeCpuCtx>(), 112);
        assert_eq!(align_of::<KazeCpuCtx>(), 8);
        assert_eq!(offset_of!(KazeCpuCtx, abi_version), 0);
        assert_eq!(offset_of!(KazeCpuCtx, struct_size), 4);
        assert_eq!(offset_of!(KazeCpuCtx, num_workers), 8);
        assert_eq!(offset_of!(KazeCpuCtx, numa_node), 12);
        assert_eq!(offset_of!(KazeCpuCtx, num_numa_nodes), 16);
        assert_eq!(offset_of!(KazeCpuCtx, flags), 20);
        assert_eq!(offset_of!(KazeCpuCtx, step_id), 24);
        assert_eq!(offset_of!(KazeCpuCtx, watch_value), 32);
        assert_eq!(offset_of!(KazeCpuCtx, pool_handle), 40);
        assert_eq!(offset_of!(KazeCpuCtx, cancel_flag), 48);
        assert_eq!(offset_of!(KazeCpuCtx, reserved), 56);
        assert_eq!(offset_of!(KazeCpuCtx, parallel_for), 72);
        assert_eq!(offset_of!(KazeCpuCtx, parallel_steal), 80);
        assert_eq!(offset_of!(KazeCpuCtx, thread_scratch), 88);
        assert_eq!(offset_of!(KazeCpuCtx, worker_numa_node), 96);
        assert_eq!(offset_of!(KazeCpuCtx, parallel_for_numa), 104);
    }

    #[test]
    fn parse_cpulist_works() {
        assert_eq!(parse_cpulist("12-17,36-41\n"), vec![12, 13, 14, 15, 16, 17, 36, 37, 38, 39, 40, 41]);
        assert_eq!(parse_cpulist("0,2-4"), vec![0, 2, 3, 4]);
    }

    unsafe extern "C" fn test_steal_op(args_pack: *const u8, args_size: u32, ctx: *const KazeCpuCtx) -> i32 {
        if args_size < 16 || ctx.is_null() {
            return -1;
        }
        if (args_pack as usize) % 8 != 0 {
            return -4;
        }
        // SAFETY: `ctx` is non-null and points to a valid `KazeCpuCtx` for this test op.
        let ctx = unsafe { &*ctx };
        if ctx.abi_version != KAZE_EDGE_CPU_ABI_VERSION || (ctx.struct_size as usize) < size_of::<KazeCpuCtx>() {
            return -2;
        }
        // SAFETY: `args_size >= 16` verified above; first 8 bytes encode `out_ptr`.
        let out_ptr =
            u64::from_ne_bytes(unsafe { std::slice::from_raw_parts(args_pack, 8) }.try_into().unwrap()) as *mut u32;
        // SAFETY: `args_size >= 16` verified above; bytes 8..16 encode `watch_in`.
        let watch_in =
            u64::from_ne_bytes(unsafe { std::slice::from_raw_parts(args_pack.add(8), 8) }.try_into().unwrap());
        if watch_in != ctx.watch_value {
            return -3;
        }

        struct State {
            out: *mut u32,
            add: u32,
            pool: *mut c_void,
            scratch_fn: unsafe extern "C" fn(*mut c_void, u32, *mut usize) -> *mut c_void,
        }
        unsafe extern "C" fn task(widx: u32, chunk: u32, uctx: *mut c_void) {
            // SAFETY: `uctx` points to live `State` on `test_steal_op`'s stack until `parallel_steal` returns.
            let st = unsafe { &*(uctx as *const State) };
            let mut sz = 0usize;
            // SAFETY: `st.pool` and `widx` come from `KazeCpuCtx`.
            let sc = unsafe { (st.scratch_fn)(st.pool, widx, &mut sz) };
            assert!(!sc.is_null());
            assert_eq!((sc as usize) % 64, 0);
            assert_eq!(sz, THREAD_SCRATCH_BYTES);
            // SAFETY: Each `chunk < 64` is uniquely dispatched and `st.out` has 64 `u32` slots.
            unsafe {
                *st.out.add(chunk as usize) = chunk * 3 + st.add;
            }
        }

        let mut st = State {
            out: out_ptr,
            add: (watch_in & 0xFFFF) as u32,
            pool: ctx.pool_handle,
            scratch_fn: ctx.thread_scratch.unwrap(),
        };
        // SAFETY: `ctx.parallel_steal` and `ctx.pool_handle` are valid callbacks from `CpuThreadPool`.
        unsafe {
            (ctx.parallel_steal.unwrap())(ctx.pool_handle, 64, task, &mut st as *mut _ as *mut c_void);
        }
        0
    }

    #[test]
    fn cpu_reactor_parallel_steal_and_doorbell_roundtrip() {
        let mut out = vec![0u32; 64];
        #[repr(align(64))]
        struct Mailbox {
            ready: AtomicU64,
            _pad: [u8; 56],
            done: AtomicU64,
        }
        let mb = Box::new(Mailbox { ready: AtomicU64::new(0), _pad: [0; 56], done: AtomicU64::new(0) });

        let mut bytes = AlignedPackBuf::zeroed(16);
        bytes.as_bytes_mut()[0..8].copy_from_slice(&(out.as_mut_ptr() as u64).to_ne_bytes());

        let reactor = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "test_cpu".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes, watch_value_patches: vec![(8, 8)] },
            watch_host_ptr: (&mb.ready as *const AtomicU64) as usize,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: true,
            signal_host_ptr: (&mb.done as *const AtomicU64) as usize,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Const(1),
            num_workers: 4,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 8192,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .expect("spawn reactor");

        for step in 1..=5u64 {
            mb.ready.store(0, Ordering::SeqCst);
            mb.done.store(0, Ordering::SeqCst);
            reactor.reset_for_step();
            reactor.arm(step);

            let payload = (step << 32) | (step * 10);
            mb.ready.store(payload, Ordering::Release);
            while mb.done.load(Ordering::Acquire) < 1 {
                std::hint::spin_loop();
            }
            reactor.quiesce();

            assert!(reactor.take_error().is_none());
            assert_eq!(mb.ready.load(Ordering::Acquire), 0);
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, (i as u32) * 3 + (step as u32) * 10);
            }
        }
        assert_eq!(reactor.dispatch_count(), 5);
    }

    #[test]
    fn cpu_pool_no_lost_wakeup_stress_low_spin_budget() {
        let mut out = vec![0u32; 64];
        #[repr(align(64))]
        struct Mailbox {
            ready: AtomicU64,
            _pad: [u8; 56],
            done: AtomicU64,
        }
        let mb = Box::new(Mailbox { ready: AtomicU64::new(0), _pad: [0; 56], done: AtomicU64::new(0) });
        let mut bytes = AlignedPackBuf::zeroed(16);
        bytes.as_bytes_mut()[0..8].copy_from_slice(&(out.as_mut_ptr() as u64).to_ne_bytes());

        // Low spin_budget=1024 + repeated multi-layer dispatches with deliberate inter-dispatch
        // gaps to force helpers past spin_budget on every dispatch and catch condvar lost wakeups.
        let reactor = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "stress_cpu".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes, watch_value_patches: vec![(8, 8)] },
            watch_host_ptr: (&mb.ready as *const AtomicU64) as usize,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: true,
            signal_host_ptr: (&mb.done as *const AtomicU64) as usize,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Const(1),
            num_workers: 8,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .expect("spawn stress reactor");

        for step in 1..=20u64 {
            mb.ready.store(0, Ordering::SeqCst);
            mb.done.store(0, Ordering::SeqCst);
            reactor.reset_for_step();
            reactor.arm(step);

            for layer in 0..8u64 {
                // Force helpers past spin_budget on alternating layers before firing doorbell.
                if layer % 2 == 0 {
                    thread::sleep(std::time::Duration::from_micros(250));
                }
                mb.done.store(0, Ordering::SeqCst);
                let payload = ((layer + 1) << 32) | (step * 10 + layer);
                mb.ready.store(payload, Ordering::Release);
                while mb.done.load(Ordering::Acquire) < 1 {
                    std::hint::spin_loop();
                }
                assert!(reactor.take_error().is_none());
                assert_eq!(out[17], 17 * 3 + (step * 10 + layer) as u32);
            }
            reactor.quiesce();
        }
        assert_eq!(reactor.dispatch_count(), 160);
    }

    #[test]
    fn cpu_reactor_quiesce_barrier_resets_seq_every_step() {
        let mut out = vec![0u32; 64];
        #[repr(align(64))]
        struct Mailbox {
            ready: AtomicU64,
            _pad: [u8; 56],
            done: AtomicU64,
        }
        let mb = Box::new(Mailbox { ready: AtomicU64::new(0), _pad: [0; 56], done: AtomicU64::new(0) });
        let mut bytes = AlignedPackBuf::zeroed(16);
        bytes.as_bytes_mut()[0..8].copy_from_slice(&(out.as_mut_ptr() as u64).to_ne_bytes());

        // `WatchSeq` under `NonzeroU64` emits the local `seq` counter (1, 2, ...).
        // Calling `quiesce()` between steps MUST wait until `reactor_loop` enters the disarmed path
        // and resets `seq = 0`, so every step observes `done == 1` (never 2, 3, ...).
        let reactor = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "seq_reset_cpu".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes, watch_value_patches: vec![(8, 8)] },
            watch_host_ptr: (&mb.ready as *const AtomicU64) as usize,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: true,
            signal_host_ptr: (&mb.done as *const AtomicU64) as usize,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
            num_workers: 2,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 2048,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .expect("spawn seq_reset_cpu reactor");

        for step in 1..=25u64 {
            mb.ready.store(0, Ordering::SeqCst);
            mb.done.store(0, Ordering::SeqCst);
            reactor.reset_for_step();
            reactor.arm(step);

            mb.ready.store((step << 32) | step, Ordering::Release);
            while mb.done.load(Ordering::Acquire) == 0 {
                std::hint::spin_loop();
            }
            assert_eq!(mb.done.load(Ordering::Acquire), 1, "step {step}: quiesce failed to reset local seq to 0");
            reactor.quiesce();
            assert!(reactor.take_error().is_none());
        }
        assert_eq!(reactor.dispatch_count(), 25);
    }

    #[test]
    fn cpu_reactor_rejects_misaligned_watch_and_signal_ptrs() {
        let mut buf = [0u64; 4];
        let base = buf.as_mut_ptr() as usize;

        // 4B-offset watch ptr rejected for 8B WatchMode::NonzeroU64.
        let err = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "misaligned_watch_u64".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes: AlignedPackBuf::zeroed(16), watch_value_patches: vec![] },
            watch_host_ptr: base + 4,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: true,
            signal_host_ptr: base + 16,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Const(1),
            num_workers: 1,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .err()
        .expect("must reject 4B-aligned watch ptr for u64 watch mode");
        assert!(err.to_string().contains("8-byte aligned"), "unexpected error: {err}");

        // 2B-offset watch ptr rejected for 4B WatchMode::MonotonicU32.
        let err = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "misaligned_watch_u32".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes: AlignedPackBuf::zeroed(16), watch_value_patches: vec![] },
            watch_host_ptr: base + 2,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: base + 16,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Const(1),
            num_workers: 1,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .err()
        .expect("must reject 2B-aligned watch ptr for u32 watch mode");
        assert!(err.to_string().contains("4-byte aligned"), "unexpected error: {err}");

        // 4B-offset signal ptr rejected for 8B SignalMode::StoreReleaseU64.
        let err = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "misaligned_sig_u64".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes: AlignedPackBuf::zeroed(16), watch_value_patches: vec![] },
            watch_host_ptr: base,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: true,
            signal_host_ptr: base + 12,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Const(1),
            num_workers: 1,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .err()
        .expect("must reject 4B-aligned signal ptr for u64 signal mode");
        assert!(err.to_string().contains("8-byte aligned"), "unexpected error: {err}");
    }

    #[test]
    fn validate_watch_clear_on_ack_enforces_mode_invariants() {
        assert!(validate_watch_clear_on_ack("w", WatchMode::NonzeroU32, true).is_ok());
        assert!(validate_watch_clear_on_ack("w", WatchMode::NonzeroU64, true).is_ok());
        assert!(validate_watch_clear_on_ack("w", WatchMode::MonotonicU32, false).is_ok());
        assert!(validate_watch_clear_on_ack("w", WatchMode::MonotonicU64, false).is_ok());

        assert!(validate_watch_clear_on_ack("w", WatchMode::NonzeroU32, false).is_err());
        assert!(validate_watch_clear_on_ack("w", WatchMode::NonzeroU64, false).is_err());
        assert!(validate_watch_clear_on_ack("w", WatchMode::MonotonicU32, true).is_err());
        assert!(validate_watch_clear_on_ack("w", WatchMode::MonotonicU64, true).is_err());

        // End-to-end spawn must also reject invalid `clear_on_ack` combinations.
        let mut buf = [0u64; 4];
        let base = buf.as_mut_ptr() as usize;
        let err = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "bad_clear_on_ack".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes: AlignedPackBuf::zeroed(16), watch_value_patches: vec![] },
            watch_host_ptr: base,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: false,
            signal_host_ptr: base + 16,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Const(1),
            num_workers: 1,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .err()
        .expect("NonzeroU64 with clear_on_ack=false must fail closed");
        assert!(err.to_string().contains("clear_on_ack"), "unexpected error: {err}");
    }

    #[test]
    fn select_worker_cores_disjoint_sparse_numa_and_exact_num_numa_nodes() {
        let mut node_physical_cores = BTreeMap::new();
        node_physical_cores.insert(0, vec![0, 1, 2, 3]);
        node_physical_cores.insert(4, vec![16, 17, 18, 19]);
        node_physical_cores.insert(9, vec![32, 33, 34, 35]);
        let topo = kaze_edge_mem::os::NumaTopology {
            num_nodes: 3,
            node_cpus: node_physical_cores.clone(),
            node_physical_cores,
        };
        let dist_order = vec![(10, 0), (20, 4), (30, 9)];

        // 1. GpuLocal truncated to 2 workers sits purely on node 0 -> `num_numa_nodes` must be 1 (NOT 3!).
        let mut excluded = BTreeSet::new();
        let (cores_a, nodes_a, primary_a, num_nodes_a) = select_worker_cores_from_topology(
            NumaPolicy::GpuLocal,
            0,
            &dist_order,
            &topo.node_physical_cores,
            2,
            &excluded,
        );
        assert_eq!(cores_a, vec![0, 1]);
        assert_eq!(nodes_a, vec![0, 0]);
        assert_eq!(primary_a, 0);
        assert_eq!(num_nodes_a, 1);

        // 2. Second CPU worker excludes cores_a -> claims disjoint cores [2, 3] on node 0.
        excluded.extend(cores_a.iter().copied());
        let (cores_b, nodes_b, primary_b, num_nodes_b) = select_worker_cores_from_topology(
            NumaPolicy::GpuLocal,
            0,
            &dist_order,
            &topo.node_physical_cores,
            2,
            &excluded,
        );
        assert_eq!(cores_b, vec![2, 3]);
        assert_eq!(nodes_b, vec![0, 0]);
        assert_eq!(primary_b, 0);
        assert_eq!(num_nodes_b, 1);
        assert!(cores_a.iter().all(|c| !cores_b.contains(c)));

        // 3. NumaTp across sparse [0, 4, 9] with 6 workers balances 2/node contiguously -> num_numa_nodes == 3.
        let (tp_cores, tp_nodes, _, tp_num_nodes) = select_worker_cores_from_topology(
            NumaPolicy::NumaTp,
            0,
            &dist_order,
            &topo.node_physical_cores,
            6,
            &BTreeSet::new(),
        );
        assert_eq!(tp_cores, vec![0, 1, 16, 17, 32, 33]);
        assert_eq!(tp_nodes, vec![0, 0, 4, 4, 9, 9]);
        assert_eq!(tp_num_nodes, 3);
    }

    #[test]
    fn cpu_pool_numa_scratch_custom_size_and_cancel_flag_wiring() {
        let cancel = Arc::new(AtomicU32::new(0));
        let custom_scratch = 128 * 1024;
        let pool = CpuThreadPool::new_with_options(
            2,
            NumaPolicy::NumaTp,
            0,
            1024,
            custom_scratch,
            &BTreeSet::new(),
            Some(Arc::clone(&cancel)),
        )
        .expect("create CpuThreadPool with custom scratch & cancel_flag");
        let ctx = pool.make_ctx(7, 42);
        assert!(!ctx.cancel_flag.is_null(), "cancel_flag must be non-null");
        // SAFETY: `ctx.cancel_flag` points to live `Arc<AtomicU32>` inside `pool`.
        assert_eq!(unsafe { std::ptr::read_volatile(ctx.cancel_flag) }, 0);
        cancel.store(1, Ordering::Release);
        // SAFETY: `ctx.cancel_flag` points to live `Arc<AtomicU32>` inside `pool`.
        assert_eq!(unsafe { std::ptr::read_volatile(ctx.cancel_flag) }, 1);

        for widx in 0..pool.num_workers() {
            let mut reported = 0usize;
            // SAFETY: `ctx.pool_handle` and `&mut reported` are valid while `pool` is alive.
            let ptr = unsafe { (ctx.thread_scratch.unwrap())(ctx.pool_handle, widx, &mut reported) };
            assert!(!ptr.is_null());
            assert_eq!(reported, custom_scratch);
            assert_eq!((ptr as usize) % 64, 0, "scratch must be >= 64B aligned");
            if let Some(&expected_node) = pool.core_numa_nodes.get(widx as usize) {
                // SAFETY: `ptr` points to a live mapped anonymous scratch page owned by `pool`.
                let actual_res = unsafe { kaze_edge_mem::os::query_page_numa_node(ptr as *const u8) };
                if let Ok(actual_node) = actual_res {
                    if actual_node >= 0 {
                        assert_eq!(
                            actual_node as u32, expected_node,
                            "worker {widx} scratch must reside on its pinned NUMA node {expected_node}"
                        );
                    }
                }
            }
        }
        cancel.store(0, Ordering::Release);
        drop(pool);
        assert_eq!(cancel.load(Ordering::Acquire), 0, "CpuThreadPool::drop must NOT poison shared cancel_flag");
    }

    #[test]
    fn cpu_reactor_idle_auto_parks_and_wakes_cleanly() {
        #[repr(C, align(64))]
        struct Mailbox {
            ready: AtomicU64,
            _p0: [u8; 56],
            done: AtomicU64,
        }
        let mb = Mailbox { ready: AtomicU64::new(0), _p0: [0; 56], done: AtomicU64::new(0) };
        let mut out_val = [0u32; 64];
        let mut template_bytes = AlignedPackBuf::zeroed(16);
        template_bytes.as_bytes_mut()[0..8].copy_from_slice(&(out_val.as_mut_ptr() as u64).to_ne_bytes());

        let reactor = CpuWorkerReactor::spawn(CpuWorkerConfig {
            name: "auto_park_cpu".to_string(),
            op_fn: test_steal_op,
            pack_template: CpuPackTemplate { bytes: template_bytes, watch_value_patches: vec![(8, 8)] },
            watch_host_ptr: (&mb.ready as *const AtomicU64) as usize,
            watch_mode: WatchMode::NonzeroU64,
            clear_on_ack: true,
            signal_host_ptr: (&mb.done as *const AtomicU64) as usize,
            signal_mode: SignalMode::StoreReleaseU64,
            signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
            num_workers: 2,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: None,
        })
        .expect("spawn auto_park_cpu");

        // Wait past `WORKER_IDLE_PARK_MS` so reactor & helper park cleanly on Condvar, then run 2 steps
        // separated by another idle park window!
        thread::sleep(Duration::from_millis(WORKER_IDLE_PARK_MS + 10));
        assert!(reactor.ctrl.parked.load(Ordering::Acquire), "reactor must auto-park when idle");

        for step in 1..=2u64 {
            mb.ready.store(0, Ordering::SeqCst);
            mb.done.store(0, Ordering::SeqCst);
            reactor.reset_for_step();
            reactor.arm(step);
            mb.ready.store((step << 32) | step, Ordering::Release);
            while mb.done.load(Ordering::Acquire) == 0 {
                std::hint::spin_loop();
            }
            reactor.quiesce();
            assert!(reactor.take_error().is_none());
            if step == 1 {
                thread::sleep(Duration::from_millis(WORKER_IDLE_PARK_MS + 10));
                assert!(reactor.ctrl.parked.load(Ordering::Acquire), "reactor must re-park after idle window");
            }
        }
        assert_eq!(reactor.dispatch_count(), 2);
    }

    #[test]
    fn cpu_pool_worker_numa_node_and_parallel_for_numa_dispatch_and_fallback() {
        let topo = os::cached_numa_topology();
        let avail_cores: Vec<u32> = topo.node_physical_cores.values().flat_map(|v| v.iter().copied()).collect();
        let cores = if avail_cores.len() >= 4 { avail_cores[..4].to_vec() } else { vec![0, 0, 0, 0] };
        // Assign workers 0,1 -> synthetic NUMA node 2, workers 2,3 -> synthetic NUMA node 7.
        let pool =
            CpuThreadPool::from_selected_topology(4, cores, vec![2, 2, 7, 7], 2, 2, 2048, THREAD_SCRATCH_BYTES, None)
                .expect("create multi-NUMA test pool");
        pool.arm_helpers();
        let ctx = pool.make_ctx(11, 0xCAFE);
        assert_eq!(ctx.abi_version, KAZE_EDGE_CPU_ABI_VERSION);
        assert_eq!(ctx.struct_size, 112);

        let wnode_fn = ctx.worker_numa_node.expect("worker_numa_node callback present");
        let pfor_numa_fn = ctx.parallel_for_numa.expect("parallel_for_numa callback present");
        // SAFETY: `ctx.pool_handle` is valid for the lifetime of `pool`.
        let nodes: Vec<u32> = (0..4).map(|w| unsafe { wnode_fn(ctx.pool_handle, w) }).collect();
        assert_eq!(nodes, vec![2, 2, 7, 7]);
        // Null handle returns 0 safely; out-of-range worker_idx falls back to primary node 2.
        // SAFETY: Null handle and OOB worker_idx are explicitly handled safely by `c_worker_numa_node`.
        assert_eq!(unsafe { wnode_fn(std::ptr::null_mut(), 0) }, 0);
        // SAFETY: `ctx.pool_handle` is live; OOB index 99 falls back cleanly.
        assert_eq!(unsafe { wnode_fn(ctx.pool_handle, 99) }, 2);

        struct RecordState {
            chunk_worker: Vec<AtomicU32>,
            chunk_hits: Vec<AtomicU32>,
        }
        unsafe extern "C" fn record_task(widx: u32, chunk: u32, uctx: *mut c_void) {
            // SAFETY: `uctx` points to live `RecordState` until `parallel_for_numa` returns.
            let st = unsafe { &*(uctx as *const RecordState) };
            st.chunk_worker[chunk as usize].store(widx, Ordering::Release);
            st.chunk_hits[chunk as usize].fetch_add(1, Ordering::AcqRel);
        }

        // 1. Target node 7 (workers 2, 3 ONLY — worker 0 is on node 2 and must NOT execute any chunk!).
        let st7 = RecordState {
            chunk_worker: (0..17).map(|_| AtomicU32::new(u32::MAX)).collect(),
            chunk_hits: (0..17).map(|_| AtomicU32::new(0)).collect(),
        };
        // SAFETY: `ctx.pool_handle` and `&st7` remain valid for the synchronous dispatch.
        unsafe {
            pfor_numa_fn(ctx.pool_handle, 7, 17, record_task, (&st7 as *const RecordState) as *mut c_void);
        }
        for c in 0..17 {
            assert_eq!(st7.chunk_hits[c].load(Ordering::Acquire), 1, "chunk {c} must run exactly once");
            let w = st7.chunk_worker[c].load(Ordering::Acquire);
            assert!(w == 2 || w == 3, "node 7 chunk {c} ran on wrong worker {w} (expected 2 or 3)");
        }

        // 2. Single chunk on non-worker-0 node 7 must still run strictly on a node-7 worker (worker 2).
        let st7_one = RecordState { chunk_worker: vec![AtomicU32::new(u32::MAX)], chunk_hits: vec![AtomicU32::new(0)] };
        // SAFETY: `ctx.pool_handle` and `&st7_one` remain valid for the synchronous dispatch.
        unsafe {
            pfor_numa_fn(ctx.pool_handle, 7, 1, record_task, (&st7_one as *const RecordState) as *mut c_void);
        }
        assert_eq!(st7_one.chunk_hits[0].load(Ordering::Acquire), 1);
        assert_eq!(st7_one.chunk_worker[0].load(Ordering::Acquire), 2);

        // 3. Target node 2 (workers 0, 1 ONLY).
        let st2 = RecordState {
            chunk_worker: (0..12).map(|_| AtomicU32::new(u32::MAX)).collect(),
            chunk_hits: (0..12).map(|_| AtomicU32::new(0)).collect(),
        };
        // SAFETY: `ctx.pool_handle` and `&st2` remain valid for the synchronous dispatch.
        unsafe {
            pfor_numa_fn(ctx.pool_handle, 2, 12, record_task, (&st2 as *const RecordState) as *mut c_void);
        }
        for c in 0..12 {
            assert_eq!(st2.chunk_hits[c].load(Ordering::Acquire), 1);
            let w = st2.chunk_worker[c].load(Ordering::Acquire);
            assert!(w == 0 || w == 1, "node 2 chunk {c} ran on wrong worker {w} (expected 0 or 1)");
        }

        // 4. Unknown NUMA node 99 falls back cleanly across the pool and executes every chunk once.
        let st_fb = RecordState {
            chunk_worker: (0..12).map(|_| AtomicU32::new(u32::MAX)).collect(),
            chunk_hits: (0..12).map(|_| AtomicU32::new(0)).collect(),
        };
        // SAFETY: `ctx.pool_handle` and `&st_fb` remain valid for the synchronous dispatch.
        unsafe {
            pfor_numa_fn(ctx.pool_handle, 99, 12, record_task, (&st_fb as *const RecordState) as *mut c_void);
        }
        for c in 0..12 {
            assert_eq!(st_fb.chunk_hits[c].load(Ordering::Acquire), 1);
            assert!(st_fb.chunk_worker[c].load(Ordering::Acquire) < 4);
        }
        pool.quiesce_helpers();
    }

    #[test]
    fn pool_shared_cache_line_padding_separates_hot_atomics() {
        assert_eq!(align_of::<CachePadded<AtomicU64>>(), 64);
        assert_eq!(align_of::<CachePadded<AtomicU32>>(), 64);
        let off_dispatch = offset_of!(PoolShared, job_dispatch);
        let off_next = offset_of!(PoolShared, next_chunk);
        let off_done = offset_of!(PoolShared, done_workers);
        let off_park = offset_of!(PoolShared, park);
        assert_eq!(off_dispatch % 64, 0);
        assert_eq!(off_next % 64, 0);
        assert_eq!(off_done % 64, 0);
        assert_eq!(off_park % 64, 0);
        assert_ne!(off_dispatch / 64, off_next / 64);
        assert_ne!(off_next / 64, off_done / 64);
        assert_ne!(off_done / 64, off_park / 64);
    }

    #[test]
    fn cpu_pool_armed_idle_parks_and_wakes_without_lost_wakeup() {
        let pool = CpuThreadPool::new(4, NumaPolicy::Any, -1, 1024).expect("spawn 4-worker pool");
        pool.arm_helpers();
        // Wait briefly while `armed == true` with no CPU jobs (simulating a long GPU phase);
        // helpers must transition from bounded spin -> adaptive park at 0% CPU.
        let deadline = Instant::now() + Duration::from_secs(2);
        while pool.shared.park.parked_helpers.load(Ordering::SeqCst) < 3 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            pool.shared.park.parked_helpers.load(Ordering::SeqCst),
            3,
            "helpers must adaptively park during long armed GPU idle phases"
        );

        // Immediately dispatch parallel work across all 4 workers while armed: must wake all
        // parked helpers cleanly with zero lost wakeups.
        unsafe extern "C" fn count_task(_widx: u32, _chunk: u32, uctx: *mut c_void) {
            // SAFETY: `uctx` points to live `AtomicU32` for the duration of `parallel_for`.
            let ctr = unsafe { &*(uctx as *const AtomicU32) };
            ctr.fetch_add(1, Ordering::Relaxed);
        }
        let ctx = pool.make_ctx(1, 1);
        let pfor = ctx.parallel_for.expect("parallel_for callback");
        let counter = AtomicU32::new(0);
        for _ in 0..32 {
            // SAFETY: `ctx.pool_handle` and `&counter` remain valid for the synchronous dispatch.
            unsafe { pfor(ctx.pool_handle, 16, count_task, (&counter as *const AtomicU32) as *mut c_void) };
        }
        assert_eq!(counter.load(Ordering::Acquire), 32 * 16);
        pool.quiesce_helpers();
    }

    #[test]
    fn shared_cpu_thread_pool_serves_mutually_exclusive_reactors_cleanly() {
        let shared_pool = Arc::new(CpuThreadPool::new(2, NumaPolicy::Any, -1, 1024).expect("shared pool"));
        let mut out_a = vec![0u32; 64];
        let mut out_b = vec![0u32; 64];
        let watch_a = Box::new(AtomicU32::new(0));
        let sig_a = Box::new(AtomicU32::new(0));
        let watch_b = Box::new(AtomicU32::new(0));
        let sig_b = Box::new(AtomicU32::new(0));

        let make_tpl = |out_ptr: *mut u32| {
            let mut bytes = vec![0u8; 16];
            bytes[0..8].copy_from_slice(&(out_ptr as usize as u64).to_ne_bytes());
            CpuPackTemplate { bytes: AlignedPackBuf::from_bytes(&bytes), watch_value_patches: vec![(8, 8)] }
        };

        let r_a = CpuWorkerReactor::spawn_with_pool(
            CpuWorkerConfig {
                name: "w_prefill".into(),
                op_fn: test_steal_op,
                pack_template: make_tpl(out_a.as_mut_ptr()),
                watch_host_ptr: (&*watch_a as *const AtomicU32) as usize,
                watch_mode: WatchMode::MonotonicU32,
                clear_on_ack: false,
                signal_host_ptr: (&*sig_a as *const AtomicU32) as usize,
                signal_mode: SignalMode::StoreReleaseU32,
                signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
                num_workers: 2,
                numa_policy: NumaPolicy::Any,
                gpu_numa_node: -1,
                spin_budget: 1024,
                scratch_bytes: THREAD_SCRATCH_BYTES,
                excluded_cores: BTreeSet::new(),
                cancel_flag: None,
            },
            Arc::clone(&shared_pool),
        )
        .expect("spawn reactor A");
        let r_b = CpuWorkerReactor::spawn_with_pool(
            CpuWorkerConfig {
                name: "w_decode".into(),
                op_fn: test_steal_op,
                pack_template: make_tpl(out_b.as_mut_ptr()),
                watch_host_ptr: (&*watch_b as *const AtomicU32) as usize,
                watch_mode: WatchMode::MonotonicU32,
                clear_on_ack: false,
                signal_host_ptr: (&*sig_b as *const AtomicU32) as usize,
                signal_mode: SignalMode::StoreReleaseU32,
                signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
                num_workers: 2,
                numa_policy: NumaPolicy::Any,
                gpu_numa_node: -1,
                spin_budget: 1024,
                scratch_bytes: THREAD_SCRATCH_BYTES,
                excluded_cores: BTreeSet::new(),
                cancel_flag: None,
            },
            Arc::clone(&shared_pool),
        )
        .expect("spawn reactor B");

        assert!(Arc::ptr_eq(r_a.pool(), r_b.pool()));

        // Arm A (exclusively), fire doorbell, quiesce.
        r_a.reset_for_step();
        r_a.arm(1);
        watch_a.store(1, Ordering::Release);
        while sig_a.load(Ordering::Acquire) < 1 {
            thread::yield_now();
        }
        r_a.quiesce();
        assert_eq!(out_a[0], 1);
        assert_eq!(out_a[63], 63 * 3 + 1);

        // Arm B (exclusively), fire doorbell, quiesce.
        r_b.reset_for_step();
        r_b.arm(2);
        watch_b.store(2, Ordering::Release);
        while sig_b.load(Ordering::Acquire) < 2 {
            thread::yield_now();
        }
        r_b.quiesce();
        assert_eq!(out_b[0], 2);
        assert_eq!(out_b[63], 63 * 3 + 2);
    }

    #[test]
    fn cpu_pool_nested_dispatch_falls_back_inline_without_deadlock() {
        let pool = CpuThreadPool::new(4, NumaPolicy::Any, -1, 1024).expect("spawn 4-worker pool");
        pool.arm_helpers();
        let ctx = pool.make_ctx(1, 0);

        struct NestedCtx {
            pool_handle: *mut c_void,
            pfor: unsafe extern "C" fn(*mut c_void, u32, KazeCpuTaskFn, *mut c_void),
            psteal: unsafe extern "C" fn(*mut c_void, u32, KazeCpuTaskFn, *mut c_void),
            pnuma: unsafe extern "C" fn(*mut c_void, u32, u32, KazeCpuTaskFn, *mut c_void),
            inner_hits: AtomicU32,
            widx_mismatch: AtomicU32,
        }
        struct InnerArg<'a> {
            outer_widx: u32,
            parent: &'a NestedCtx,
        }
        unsafe extern "C" fn inner_task(widx: u32, _chunk: u32, uctx: *mut c_void) {
            // SAFETY: `uctx` points to live `InnerArg` on the outer task's stack.
            let arg = unsafe { &*(uctx as *const InnerArg<'_>) };
            if widx != arg.outer_widx {
                arg.parent.widx_mismatch.fetch_add(1, Ordering::Relaxed);
            }
            arg.parent.inner_hits.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "C" fn outer_task(widx: u32, chunk: u32, uctx: *mut c_void) {
            // SAFETY: `uctx` points to live `NestedCtx` for the duration of the outer dispatch.
            let nc = unsafe { &*(uctx as *const NestedCtx) };
            let mut arg = InnerArg { outer_widx: widx, parent: nc };
            let arg_ptr = (&mut arg as *mut InnerArg<'_>).cast::<c_void>();
            // Exercise all 3 nested dispatch entry points from inside workers 0..3.
            // SAFETY: `nc.pool_handle` and `arg_ptr` are valid for the synchronous inline fallback.
            unsafe {
                match chunk % 3 {
                    0 => (nc.pfor)(nc.pool_handle, 5, inner_task, arg_ptr),
                    1 => (nc.psteal)(nc.pool_handle, 5, inner_task, arg_ptr),
                    _ => (nc.pnuma)(nc.pool_handle, 0, 5, inner_task, arg_ptr),
                }
            }
        }

        let nc = NestedCtx {
            pool_handle: ctx.pool_handle,
            pfor: ctx.parallel_for.unwrap(),
            psteal: ctx.parallel_steal.unwrap(),
            pnuma: ctx.parallel_for_numa.unwrap(),
            inner_hits: AtomicU32::new(0),
            widx_mismatch: AtomicU32::new(0),
        };
        // SAFETY: `ctx.pool_handle` and `&nc` remain alive for the full outer dispatch.
        unsafe {
            (nc.pfor)(ctx.pool_handle, 12, outer_task, (&nc as *const NestedCtx) as *mut c_void);
        }
        assert_eq!(nc.inner_hits.load(Ordering::Acquire), 12 * 5);
        assert_eq!(nc.widx_mismatch.load(Ordering::Acquire), 0, "inline fallback must preserve caller worker_idx");
        pool.quiesce_helpers();
    }

    #[test]
    fn dropping_one_shared_pool_reactor_preserves_sibling_and_cancel_flag() {
        let cancel = Arc::new(AtomicU32::new(0));
        let shared_pool = Arc::new(
            CpuThreadPool::new_with_options(
                2,
                NumaPolicy::Any,
                -1,
                1024,
                THREAD_SCRATCH_BYTES,
                &BTreeSet::new(),
                Some(Arc::clone(&cancel)),
            )
            .expect("shared pool"),
        );
        let mut out_a = vec![0u32; 64];
        let mut out_b = vec![0u32; 64];
        let watch_a = Box::new(AtomicU32::new(0));
        let sig_a = Box::new(AtomicU32::new(0));
        let watch_b = Box::new(AtomicU32::new(0));
        let sig_b = Box::new(AtomicU32::new(0));

        let make_tpl = |out_ptr: *mut u32| {
            let mut bytes = vec![0u8; 16];
            bytes[0..8].copy_from_slice(&(out_ptr as usize as u64).to_ne_bytes());
            CpuPackTemplate { bytes: AlignedPackBuf::from_bytes(&bytes), watch_value_patches: vec![(8, 8)] }
        };
        let mk_cfg = |name: &str, out_ptr: *mut u32, w: &AtomicU32, s: &AtomicU32| CpuWorkerConfig {
            name: name.into(),
            op_fn: test_steal_op,
            pack_template: make_tpl(out_ptr),
            watch_host_ptr: (w as *const AtomicU32) as usize,
            watch_mode: WatchMode::MonotonicU32,
            clear_on_ack: false,
            signal_host_ptr: (s as *const AtomicU32) as usize,
            signal_mode: SignalMode::StoreReleaseU32,
            signal_value: SignalValue::Special(SignalSpecialValue::WatchSeq),
            num_workers: 2,
            numa_policy: NumaPolicy::Any,
            gpu_numa_node: -1,
            spin_budget: 1024,
            scratch_bytes: THREAD_SCRATCH_BYTES,
            excluded_cores: BTreeSet::new(),
            cancel_flag: Some(Arc::clone(&cancel)),
        };

        let r_a = CpuWorkerReactor::spawn_with_pool(
            mk_cfg("drop_a", out_a.as_mut_ptr(), &watch_a, &sig_a),
            Arc::clone(&shared_pool),
        )
        .expect("spawn A");
        let r_b = CpuWorkerReactor::spawn_with_pool(
            mk_cfg("keep_b", out_b.as_mut_ptr(), &watch_b, &sig_b),
            Arc::clone(&shared_pool),
        )
        .expect("spawn B");

        // Arm B, then drop idle reactor A — shared cancel_flag must stay 0 and B must remain armed & working!
        r_b.reset_for_step();
        r_b.arm(1);
        drop(r_a);
        assert_eq!(cancel.load(Ordering::Acquire), 0, "dropping reactor A must NOT poison shared cancel_flag");
        assert!(
            shared_pool.shared.park.armed.load(Ordering::Acquire),
            "dropping idle reactor A must NOT disarm B's pool"
        );

        watch_b.store(3, Ordering::Release);
        while sig_b.load(Ordering::Acquire) < 3 {
            thread::yield_now();
        }
        r_b.quiesce();
        assert!(r_b.take_error().is_none());
        assert_eq!(out_b[0], 3);
        assert_eq!(out_b[63], 63 * 3 + 3);
    }

    #[test]
    fn cpu_pool_drop_does_not_poison_shared_cancel_flag() {
        let cancel = Arc::new(AtomicU32::new(0));
        let pool = CpuThreadPool::new_with_options(
            2,
            NumaPolicy::Any,
            -1,
            1024,
            THREAD_SCRATCH_BYTES,
            &BTreeSet::new(),
            Some(Arc::clone(&cancel)),
        )
        .expect("create CpuThreadPool with shared cancel_flag");
        assert_eq!(cancel.load(Ordering::Acquire), 0);
        drop(pool);
        assert_eq!(
            cancel.load(Ordering::Acquire),
            0,
            "dropping a CpuThreadPool sharing Engine::cancel_flag must leave cancel_flag == 0"
        );
    }
}
