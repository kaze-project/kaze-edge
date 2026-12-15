//! High-level unified [`MemoryManager`] provisioning all 5 physical arena tiers,
//! persistent [`StateRegion`]s (CUDA VMM `vram_vmm` with smart auto-sizing + backing host pools),
//! `--ram-budget` overflow routing, `PinMode` (`PinAfterFill` vs `NaiveHostAlloc`),
//! `reset_mailboxes()`, and pipelined multi-threaded `.kew`/`.safetensors` weight loading.

use crate::arena::{
    HostMappedArena, HostPinnedRegion, MappedRegion, PinMode, RamBudgetLedger, VramBuffer, VramVmmPool,
};
use crate::cuda_driver::CudaContext;
use crate::kew::{KewReader, KewVramLoadItem};
use crate::numa::{page_size, read_proc_mem_status};
use crate::nvme::{
    restore_region_odirect, spill_region_odirect, AlignedBuf, NvmeBacking, NvmeDirectEngine, NvmeGatherStats,
};
use crate::safetensors::{CopyOp, SafetensorsIndex};
use crate::{MemConfig, MemError};
use kern_edge_manifest::{
    align_up, buffer_allocation_order_key, compute_layout_with_calib, derive_written_buffers,
    kew_fingerprint_matches_with_context, Arena, ArenaTier, BufferKind, BufferSpec, CalibRole, ConstValue, EvalEnv,
    Fill, IoEngine, KewFingerprintContext, KewIndex, Manifest, PinStrategy, StateSpec, VarRole, Verified,
    KEW_ALIGN_BYTES, KEW_INDEX_FILENAME, MAILBOX_CACHE_LINE_BYTES,
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn default_nvme_spill_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KERN_EDGE_SPILL_DIR") {
        let p = PathBuf::from(dir);
        if std::fs::create_dir_all(&p).is_ok() {
            return p;
        }
    }
    let fallback = std::env::temp_dir().join("kern-edge-spill");
    let _ = std::fs::create_dir_all(&fallback);
    fallback
}

const AUTO_VRAM_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB headroom for cuBLASLt + CUDA Graph + driver
const MIN_VRAM_SAFETY_BYTES: u64 = 256 * 1024 * 1024;

fn required_mmap_align(bspec: &BufferSpec) -> u64 {
    let elem = bspec.dtype.bytes().max(1);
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

fn is_file_mmap_eligible(bname: &str, bspec: &BufferSpec, allow_pin: bool, derive_written: &BTreeSet<String>) -> bool {
    !allow_pin
        && bspec.kind == BufferKind::Weight
        && !derive_written.contains(bname)
        && required_mmap_align(bspec) <= page_size() as u64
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
    expected_manifest_sha256: Option<&str>,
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
    if kew_fingerprint_matches_with_context(&idx, manifest, expected_manifest_sha256, kew_ctx).is_err() {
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocateOptions {
    pub pin_mode: PinMode,
    /// When `true`, skips allocating all `BufferKind::Source` buffers (for post-`derive` `.kew`
    /// caches detected via [`peek_kew_derive_completed`] so dead `Source` buffers neither cause
    /// phantom OOMs nor strand `BytePool` VRAM).
    pub skip_source_buffers: bool,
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

/// Options controlling weight loading (`PinMode`, page-cache pre-eviction, thread count,
/// and optional raw manifest SHA-256 override for `.kew` validation).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadOptions {
    pub pin_mode: PinMode,
    /// If `true`, evicts all `.safetensors` shards from OS page cache via
    /// `POSIX_FADV_DONTNEED` right before timing the cold load.
    pub pre_evict_page_cache: bool,
    /// Override worker I/O thread count (`None` = auto up to 16).
    pub num_threads: Option<usize>,
    /// Optional expected raw `manifest.json` file SHA-256 hex digest for `.kew` validation
    /// (matched in addition to the canonical manifest JSON SHA-256).
    pub manifest_sha256: Option<String>,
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
}

struct OwnedState {
    region: StateRegion,
    primary: StateBacking,
    host_backing: Option<HostPinnedRegion>,
    byte_pool_meta: Option<BytePoolMeta>,
}

struct AllocatedBuffers {
    vram_buffers: BTreeMap<String, VramBuffer>,
    host_pinned_buffers: BTreeMap<String, HostPinnedRegion>,
    host_mapped_arenas: BTreeMap<String, HostMappedArena>,
    host_mapped_buffer_arenas: BTreeMap<String, String>,
    nvme_engines: BTreeMap<String, NvmeDirectEngine>,
    nvme_buffer_arenas: BTreeMap<String, String>,
    buffers: BTreeMap<String, BufferAddr>,
    source_buffers: BTreeSet<String>,
    overflowed_buffers: BTreeSet<String>,
    deferred_budget_buffers: BTreeSet<String>,
    deferred_overflow_arenas: BTreeMap<String, String>,
    alloc_pin_ms: u64,
}

type PinThreadOutput = (Vec<(String, u64, u64)>, Option<MemError>);

/// RAII join guard for the background `Pin-After-Fill` CUDA registration thread.
///
/// Guarantees that even on panic unwind inside `.safetensors` or `.kew` host/VRAM loading,
/// `pin_tx` is dropped, `pin_thread` is joined, and every region already registered via
/// `cuMemHostRegister_v2` is marked via `mark_externally_pinned` BEFORE `MemoryManager`
/// (and `host_pinned_buffers`) can ever drop and `munmap`.
struct PinThreadGuard<'a> {
    host_pinned_buffers: &'a mut BTreeMap<String, HostPinnedRegion>,
    buffers: &'a mut BTreeMap<String, BufferAddr>,
    pin_tx: Option<mpsc::Sender<(String, usize, usize)>>,
    pin_thread: Option<std::thread::JoinHandle<PinThreadOutput>>,
}

impl<'a> PinThreadGuard<'a> {
    fn spawn(
        host_pinned_buffers: &'a mut BTreeMap<String, HostPinnedRegion>,
        buffers: &'a mut BTreeMap<String, BufferAddr>,
        ctx: &Arc<CudaContext>,
        enable_thread: bool,
    ) -> Self {
        if !enable_thread {
            return Self { host_pinned_buffers, buffers, pin_tx: None, pin_thread: None };
        }
        let (pin_tx, pin_rx) = mpsc::channel::<(String, usize, usize)>();
        let pin_ctx = Arc::clone(ctx);
        // Always return all buffers registered so far alongside any error so callers mark every
        // successful `cuMemHostRegister_v2` before `MemoryManager::drop` unmaps regions.
        let pin_thread = std::thread::spawn(move || -> PinThreadOutput {
            let mut results = Vec::new();
            while let Ok((name, ptr_addr, mapped_len)) = pin_rx.recv() {
                let tp = Instant::now();
                match HostPinnedRegion::register_raw_range(&pin_ctx, ptr_addr as *mut u8, mapped_len) {
                    Ok(dev_ptr) => {
                        let elapsed = tp.elapsed().as_millis() as u64;
                        results.push((name, dev_ptr, elapsed));
                    }
                    Err(e) => return (results, Some(e)),
                }
            }
            (results, None)
        });
        Self { host_pinned_buffers, buffers, pin_tx: Some(pin_tx), pin_thread: Some(pin_thread) }
    }

    fn send(&self, item: (String, usize, usize)) -> bool {
        self.pin_tx.as_ref().is_some_and(|tx| tx.send(item).is_ok())
    }

    fn close_channel(&mut self) {
        drop(self.pin_tx.take());
    }

    fn finish_inner(&mut self) -> (u64, Option<MemError>) {
        drop(self.pin_tx.take());
        let Some(handle) = self.pin_thread.take() else {
            return (0, None);
        };
        let (pin_results, pin_err) = match handle.join() {
            Ok(pair) => pair,
            Err(_) => (Vec::new(), Some(MemError::Weights("background CUDA pin thread panicked".into()))),
        };
        let mut pin_ms = 0u64;
        for (name, dev_ptr, ms) in pin_results {
            pin_ms = pin_ms.saturating_add(ms);
            if let Some(hreg) = self.host_pinned_buffers.get_mut(&name) {
                hreg.mark_externally_pinned(dev_ptr);
            }
            if let Some(addr) = self.buffers.get_mut(&name) {
                addr.dev_ptr = dev_ptr;
            }
        }
        (pin_ms, pin_err)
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

/// Complete five-tier physical memory manager for a verified `kern-edge` manifest.
pub struct MemoryManager {
    mem_config: MemConfig,
    pin_mode: PinMode,
    vmm_granularity_bytes: u64,
    /// Cumulative pinning/allocation time paid during allocation
    /// (e.g. `cuMemHostAlloc` cost in `PinMode::NaiveHostAlloc`).
    alloc_pin_ms: u64,
    resolved_calib: BTreeMap<String, ConstValue>,
    source_buffers_skipped: bool,
    budget: Arc<RamBudgetLedger>,

    // Arena backing ownership: Rust drops struct fields in top-to-bottom declaration order,
    // so every GPU/host/NVMe allocation drops BEFORE `ctx` (and each CUDA allocation also holds
    // its own `Arc<CudaContext>` keeping the primary context alive until teardown completes).
    vram_buffers: BTreeMap<String, VramBuffer>,
    host_pinned_buffers: BTreeMap<String, HostPinnedRegion>,
    host_mapped_arenas: BTreeMap<String, HostMappedArena>,
    host_mapped_buffer_arenas: BTreeMap<String, String>,
    nvme_engines: BTreeMap<String, NvmeDirectEngine>,
    default_nvme_engine: NvmeDirectEngine,
    nvme_spill_dir: PathBuf,
    nvme_backings: BTreeMap<String, NvmeBacking>,
    nvme_buffer_arenas: BTreeMap<String, String>,
    states: BTreeMap<String, OwnedState>,

    // Flat address tables queried by `kern-edge-exec`
    buffers: BTreeMap<String, BufferAddr>,
    source_buffers: BTreeSet<String>,
    state_regions: BTreeMap<String, StateRegion>,
    overflowed_buffers: BTreeSet<String>,
    deferred_budget_buffers: BTreeSet<String>,
    deferred_overflow_arenas: BTreeMap<String, String>,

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
            AllocateOptions { pin_mode, skip_source_buffers: false },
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
        let ctx = CudaContext::new(gpu_index)?;
        let gpu_numa_node = if mem_config.gpu_numa_node >= 0 { mem_config.gpu_numa_node } else { ctx.numa_node() };
        let effective_cfg = MemConfig { ram_budget_bytes: mem_config.ram_budget_bytes, gpu_numa_node };
        let budget = RamBudgetLedger::new(effective_cfg.ram_budget_bytes);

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

        // Sort buffers in canonical `buffer_allocation_order_key` order,
        // optionally omitting `BufferKind::Source` when loading from a verified post-`derive` `.kew`.
        let mut ordered_bufs: Vec<(&String, &kern_edge_manifest::BufferLayout)> = layout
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
            !(matches!(manifest.arenas.get(&bl.arena), Some(Arena::HostPinned { respect_ram_budget: true, .. }))
                && bl.overflow_arena.is_some())
        });

        // Step 1 + 2: Pre-create `host_mapped` arenas & `nvme_direct` engines, then allocate all
        // mandatory (non-overflowable) buffers.
        let mut allocated = Self::init_arenas_and_allocate_mandatory(
            &ctx,
            manifest,
            &mandatory_bufs,
            &overflowable_bufs,
            &derive_written,
            gpu_numa_node,
            &budget,
            alloc_opts.pin_mode,
        )?;

        // Step 3: Provision Pass A states (`per_seq` and `paged_tokens`) BEFORE overflowable
        // weight buffers so mandatory KV/GDN host `backing_arena`s never starve.
        let gran = VramVmmPool::query_granularity(&ctx).unwrap_or(2 * 1024 * 1024);
        let total_vram = ctx.total_mem().unwrap_or(0);
        let total_vram_aligned = if total_vram > 0 { align_down(total_vram, gran).max(gran) } else { u64::MAX };

        let (mut states, mut state_regions, byte_pool_states) = Self::provision_states_pass_a(
            &ctx,
            manifest,
            &eval_env,
            &effective_calib,
            gran,
            total_vram_aligned,
            gpu_numa_node,
            &budget,
        )?;

        // Step 4: Allocate optional `overflow_arena` host_pinned buffers (overflowing to NVMe
        // cleanly when `--ram-budget` is tight after mandatory buffers + state backings).
        Self::allocate_buffer_slice(
            &ctx,
            manifest,
            &overflowable_bufs,
            &derive_written,
            gpu_numa_node,
            &budget,
            alloc_opts.pin_mode,
            &mut allocated,
        )?;

        // Step 5: Provision Pass B `byte_pool` states (`expert_cache`), auto-sizing from remaining
        // free VRAM minus headroom and reserving VA covering Pass A active VMM + live Source VRAM.
        let source_vram_bytes: u64 =
            allocated.source_buffers.iter().filter_map(|n| allocated.vram_buffers.get(n)).map(VramBuffer::bytes).sum();
        Self::provision_states_pass_b(
            &ctx,
            manifest,
            &byte_pool_states,
            &eval_env,
            gran,
            total_vram_aligned,
            source_vram_bytes,
            gpu_numa_node,
            &budget,
            expert_cache_cap_bytes,
            &mut states,
            &mut state_regions,
        )?;

        let default_nvme_engine = NvmeDirectEngine::new(IoEngine::Auto, 64, KEW_ALIGN_BYTES)?;
        let nvme_spill_dir = default_nvme_spill_dir();

        Ok(Self {
            mem_config: effective_cfg,
            pin_mode: alloc_opts.pin_mode,
            vmm_granularity_bytes: gran,
            alloc_pin_ms: allocated.alloc_pin_ms,
            resolved_calib: effective_calib,
            source_buffers_skipped: alloc_opts.skip_source_buffers,
            budget,
            vram_buffers: allocated.vram_buffers,
            host_pinned_buffers: allocated.host_pinned_buffers,
            host_mapped_arenas: allocated.host_mapped_arenas,
            host_mapped_buffer_arenas: allocated.host_mapped_buffer_arenas,
            nvme_engines: allocated.nvme_engines,
            default_nvme_engine,
            nvme_spill_dir,
            nvme_backings: BTreeMap::new(),
            nvme_buffer_arenas: allocated.nvme_buffer_arenas,
            states,
            buffers: allocated.buffers,
            source_buffers: allocated.source_buffers,
            state_regions,
            overflowed_buffers: allocated.overflowed_buffers,
            deferred_budget_buffers: allocated.deferred_budget_buffers,
            deferred_overflow_arenas: allocated.deferred_overflow_arenas,
            ctx,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn init_arenas_and_allocate_mandatory(
        ctx: &Arc<CudaContext>,
        manifest: &Manifest,
        mandatory_bufs: &[(&String, &kern_edge_manifest::BufferLayout)],
        overflowable_bufs: &[(&String, &kern_edge_manifest::BufferLayout)],
        derive_written: &BTreeSet<String>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        pin_mode: PinMode,
    ) -> Result<AllocatedBuffers, MemError> {
        let mut allocated = AllocatedBuffers {
            vram_buffers: BTreeMap::new(),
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

        // Pre-create `host_mapped` arenas (charging `RamBudgetLedger`) and `nvme_direct` engines.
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
                    allocated.nvme_engines.insert(aname.clone(), eng);
                }
                _ => {}
            }
        }

        Self::allocate_buffer_slice(
            ctx,
            manifest,
            mandatory_bufs,
            derive_written,
            gpu_numa_node,
            budget,
            pin_mode,
            &mut allocated,
        )?;

        Ok(allocated)
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_buffer_slice(
        ctx: &Arc<CudaContext>,
        manifest: &Manifest,
        slice: &[(&String, &kern_edge_manifest::BufferLayout)],
        derive_written: &BTreeSet<String>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        pin_mode: PinMode,
        allocated: &mut AllocatedBuffers,
    ) -> Result<(), MemError> {
        for &(bname, bl) in slice {
            let bspec = &manifest.buffers[bname];
            if bspec.kind == BufferKind::Source {
                allocated.source_buffers.insert(bname.clone());
            }
            let arena = &manifest.arenas[&bl.arena];
            match arena {
                Arena::VramStatic {} | Arena::VramVmm { .. } => {
                    let vbuf = VramBuffer::alloc_zeroed(Arc::clone(ctx), bl.bytes)?;
                    let dev_ptr = vbuf.dev_ptr();
                    allocated.vram_buffers.insert(bname.clone(), vbuf);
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
                    let defer_budget_for_mmap =
                        *respect_ram_budget && is_file_mmap_eligible(bname, bspec, allow_pin, derive_written);

                    if !defer_budget_for_mmap {
                        let enforce = *respect_ram_budget && !budget.is_unrestricted();
                        if enforce && !budget.would_fit(bl.bytes) {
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
                            return Err(MemError::RamBudgetExceeded {
                                requested_bytes: bl.bytes,
                                remaining_bytes: budget.remaining_bytes(),
                            });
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
                        let dp = if defer_pin || !allow_pin {
                            // Leave `PinStrategy::None` anonymous mappings lazy zero-on-first-touch
                            // so large cold tables are neither zero-faulted into RSS before
                            // `FileMmapReadOnly` replaces them nor eagerly materialized when untouched.
                            0
                        } else {
                            reg.touch_pages_zero();
                            let (dp, ms) = reg.pin_timed()?;
                            allocated.alloc_pin_ms = allocated.alloc_pin_ms.saturating_add(ms);
                            dp
                        };
                        (reg, dp)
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn provision_states_pass_a<'a>(
        ctx: &Arc<CudaContext>,
        manifest: &'a Manifest,
        eval_env: &EvalEnv<'_>,
        effective_calib: &BTreeMap<String, ConstValue>,
        gran: u64,
        total_vram_aligned: u64,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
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
            if !matches!(arena, Arena::VramStatic {} | Arena::VramVmm { .. }) {
                return Err(MemError::InvalidArgument(format!(
                    "state `{sname}` must reside in a VRAM arena (`vram_static` or `vram_vmm`), got `{}`",
                    arena.tier()
                )));
            }
            let has_state_capacity_fill = manifest.buffers.values().any(|bspec| {
                bspec.fill == Some(Fill::StateCapacity)
                    && bspec.domain.as_ref().and_then(|d| d.capacity_of.as_deref()) == Some(sname.as_str())
            });
            let is_vmm = matches!(arena, Arena::VramVmm { .. });

            let (reserve_bytes, initial_bytes, vmm_chunk, backing_target_bytes) = match st {
                StateSpec::PerSeq { bytes_per_seq, .. } => {
                    let need = bytes_per_seq
                        .checked_mul(max_seqs.saturating_add(1))
                        .ok_or_else(|| MemError::InvalidArgument(format!("state `{sname}` byte size overflow")))?;
                    // Reserve elastic GPU VA (0 physical VRAM cost) for VMM `PerSeq` states
                    // carrying `fill: "state_capacity"` so they can grow at invariant `base_dev_ptr`.
                    let reserve = if is_vmm && has_state_capacity_fill { need.max(total_vram_aligned) } else { need };
                    (reserve, need, gran, None)
                }
                StateSpec::PagedTokens { bytes_per_token, page_tokens, initial_pages, backing_pages, .. } => {
                    let pages = if let Some(expr) = initial_pages {
                        expr.eval(eval_env)
                            .map_err(|e| {
                                MemError::InvalidArgument(format!("state `{sname}` initial_pages eval failed: {e}"))
                            })?
                            .max(1)
                    } else if let Some(p) = role_kv_resident_pages {
                        p.max(1)
                    } else {
                        let target_toks = max_tokens.max(4096).saturating_add(512).saturating_mul(max_seqs.min(4));
                        target_toks.div_ceil((*page_tokens).max(1)).max(1024)
                    };
                    let bytes_per_page = bytes_per_token
                        .checked_mul(*page_tokens)
                        .ok_or_else(|| MemError::InvalidArgument(format!("state `{sname}` bytes_per_page overflow")))?;
                    let need = bytes_per_page.checked_mul(pages).ok_or_else(|| {
                        MemError::InvalidArgument(format!("state `{sname}` initial byte size overflow"))
                    })?;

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

                    // Reserve elastic GPU VA (0 physical VRAM cost) up to `max_context`
                    // derived bytes (or `total_vram_aligned` for `fill: "state_capacity"` states)
                    // while keeping `initial_bytes = need` so KV can grow into shrunk `expert_cache`
                    // VRAM at invariant `base_dev_ptr`.
                    let reserve = if is_vmm {
                        let mc_bytes = max_context
                            .map(|mc| {
                                let mc_pages = mc.div_ceil((*page_tokens).max(1)).saturating_mul(max_seqs.max(1));
                                bytes_per_page.saturating_mul(mc_pages)
                            })
                            .unwrap_or(0);
                        let elastic_ceiling = if has_state_capacity_fill {
                            total_vram_aligned
                        } else {
                            mc_bytes.max(back_bytes.unwrap_or(0))
                        };
                        need.max(elastic_ceiling.min(total_vram_aligned))
                    } else {
                        need
                    };
                    (reserve, need, gran, back_bytes)
                }
                StateSpec::BytePool { .. } => unreachable!(),
            };

            let owned = Self::provision_one_state(
                ctx,
                manifest,
                sname,
                st,
                arena,
                reserve_bytes,
                initial_bytes,
                vmm_chunk,
                backing_target_bytes,
                None,
                gpu_numa_node,
                budget,
            )?;
            state_regions.insert(sname.clone(), owned.region);
            states.insert(sname.clone(), owned);
        }

        Ok((states, state_regions, byte_pool_states))
    }

    #[allow(clippy::too_many_arguments)]
    fn provision_states_pass_b(
        ctx: &Arc<CudaContext>,
        manifest: &Manifest,
        byte_pool_states: &[(&String, &StateSpec)],
        eval_env: &EvalEnv<'_>,
        gran: u64,
        total_vram_aligned: u64,
        source_vram_bytes: u64,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        expert_cache_cap_bytes: Option<u64>,
        states: &mut BTreeMap<String, OwnedState>,
        state_regions: &mut BTreeMap<String, StateRegion>,
    ) -> Result<(), MemError> {
        // Sum Pass A VMM `active_bytes` (reclaimable physical VRAM) rather than `reserved_bytes`
        // so elastic VA headroom on KV/GDN does not inflate `BytePool` VA past `total_vram_aligned`.
        let pass_a_vmm_active_bytes: u64 = states
            .values()
            .filter(|os| matches!(os.primary, StateBacking::Vmm(_)))
            .map(|os| os.region.active_bytes)
            .sum();
        let num_byte_pools = byte_pool_states.len().max(1) as u64;
        for &(sname, st) in byte_pool_states {
            let StateSpec::BytePool { min_bytes, max_bytes, .. } = st else { unreachable!() };
            let arena = manifest.arenas.get(st.arena()).ok_or_else(|| {
                MemError::InvalidArgument(format!("state `{sname}` references unknown arena `{}`", st.arena()))
            })?;
            // Fail closed on non-VRAM `BytePool` arenas.
            if !matches!(arena, Arena::VramStatic {} | Arena::VramVmm { .. }) {
                return Err(MemError::InvalidArgument(format!(
                    "state `{sname}` must reside in a VRAM arena (`vram_static` or `vram_vmm`), got `{}`",
                    arena.tier()
                )));
            }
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
            let free_vram =
                if expert_cache_cap_bytes.is_none() { ctx.mem_info().map(|(free, _)| free).unwrap_or(0) } else { 0 };
            let (reserve_bytes, initial_bytes, vmm_chunk) = plan_byte_pool_vmm(
                *min_bytes,
                upper,
                manifest_chunk,
                gran,
                total_vram_aligned,
                free_vram,
                num_byte_pools,
                pass_a_vmm_active_bytes,
                source_vram_bytes,
                expert_cache_cap_bytes,
            );

            let owned = Self::provision_one_state(
                ctx,
                manifest,
                sname,
                st,
                arena,
                reserve_bytes,
                initial_bytes,
                vmm_chunk,
                None,
                Some(BytePoolMeta { upper_bytes: upper, explicit_cap_bytes: expert_cache_cap_bytes }),
                gpu_numa_node,
                budget,
            )?;
            state_regions.insert(sname.clone(), owned.region);
            states.insert(sname.clone(), owned);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn provision_one_state(
        ctx: &Arc<CudaContext>,
        manifest: &Manifest,
        sname: &str,
        st: &StateSpec,
        arena: &Arena,
        reserve_bytes: u64,
        initial_bytes: u64,
        vmm_chunk: u64,
        backing_target_bytes: Option<u64>,
        byte_pool_meta: Option<BytePoolMeta>,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
    ) -> Result<OwnedState, MemError> {
        let (primary, base_dev_ptr, reserved_bytes, active_bytes) = match arena {
            Arena::VramVmm { .. } => {
                let pool = VramVmmPool::new(Arc::clone(ctx), reserve_bytes, initial_bytes, vmm_chunk)?;
                let base = pool.base_ptr();
                let res = pool.reserved_bytes();
                let act = pool.active_bytes();
                (StateBacking::Vmm(pool), base, res, act)
            }
            Arena::VramStatic {} => {
                let vbuf = VramBuffer::alloc_zeroed(Arc::clone(ctx), initial_bytes)?;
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
        let (host_backing, backing_host_ptr, backing_dev_ptr, backing_bytes) = if let Some(ba_name) = st.backing_arena()
        {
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
                    let hreg = if *pin_strategy == PinStrategy::None {
                        // Lazy zero-on-first-touch anonymous mapping without upfront page-faulting
                        // or `cuMemHostRegister` when the backing arena opts out of GPU pinning.
                        let mut r =
                            HostPinnedRegion::alloc_unpinned(Arc::clone(ctx), req_usize, *numa, gpu_numa_node, b_opt)?;
                        r.set_allow_pin(false);
                        r
                    } else {
                        HostPinnedRegion::alloc_pinned_zeroed(Arc::clone(ctx), req_usize, *numa, gpu_numa_node, b_opt)?
                    };
                    let hp = hreg.host_ptr();
                    let dp = hreg.dev_ptr().unwrap_or(0);
                    let bb = hreg.logical_bytes() as u64;
                    (Some(hreg), Some(hp), dp, bb)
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
            (None, None, 0, 0)
        };

        let region = StateRegion {
            base_dev_ptr,
            reserved_bytes,
            active_bytes,
            backing_host_ptr,
            backing_dev_ptr,
            backing_bytes,
        };
        Ok(OwnedState { region, primary, host_backing, byte_pool_meta })
    }

    pub fn cuda_ctx(&self) -> &Arc<CudaContext> {
        &self.ctx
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
        self.nvme_engines.get(arena_name)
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
    /// or `--ram-budget`-overflowed buffer, if materialized/opened.
    pub fn nvme_backing(&self, buf_name: &str) -> Option<&NvmeBacking> {
        self.nvme_backings.get(buf_name)
    }

    /// Executes `extern:nvme_gather_fixed` for `workers(device="nvme")`.
    ///
    /// - If `buf_name` is backed on NVMe (native `nvme_direct` or `--ram-budget` overflow),
    ///   performs batched 4096B sector-deduplicated `io_uring`/AIO `O_DIRECT` reads directly
    ///   into `dst_host_ptr` with cooperative `cancel` support.
    /// - If `buf_name` remained resident in `host_pinned` RAM (unrestricted budget), serves
    ///   the gather directly via host `memcpy` with the exact same interface!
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

    /// Zero-double-buffer `O_DIRECT` spill of a state's entire `host_pinned` backing pool
    /// (`backing_bytes`) to `path` in 16 MiB chunks. Returns aligned `disk_bytes` written.
    pub fn spill_state_backing_odirect(&self, state_name: &str, path: &Path) -> Result<u64, MemError> {
        let backing_bytes = self
            .states
            .get(state_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?
            .region
            .backing_bytes;
        self.spill_state_backing_slice_odirect(state_name, 0, backing_bytes, path)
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
        let owned = self
            .states
            .get(state_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
        let hreg = owned.host_backing.as_ref().ok_or_else(|| {
            MemError::InvalidArgument(format!("state `{state_name}` has no host_pinned backing pool allocated"))
        })?;
        let cap = owned.region.backing_bytes;
        if byte_offset.checked_add(logical_bytes).is_none_or(|e| e > cap) {
            return Err(MemError::InvalidArgument(format!(
                "spill slice [{byte_offset}, +{logical_bytes}) exceeds state `{state_name}` backing ({cap} B)"
            )));
        }
        // SAFETY: Bounds check above verifies `[byte_offset, byte_offset + logical_bytes) <= cap`.
        unsafe {
            spill_region_odirect(
                &self.default_nvme_engine,
                path,
                hreg.host_ptr().add(byte_offset as usize),
                logical_bytes,
            )
        }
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
        let owned = self
            .states
            .get_mut(state_name)
            .ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{state_name}`")))?;
        let hreg = owned.host_backing.as_mut().ok_or_else(|| {
            MemError::InvalidArgument(format!("state `{state_name}` has no host_pinned backing pool allocated"))
        })?;
        let cap = owned.region.backing_bytes;
        if byte_offset.checked_add(logical_bytes).is_none_or(|e| e > cap) {
            return Err(MemError::InvalidArgument(format!(
                "restore slice [{byte_offset}, +{logical_bytes}) exceeds state `{state_name}` backing ({cap} B)"
            )));
        }
        // SAFETY: `&mut self` grants exclusive host access and bounds check verifies `[byte_offset, +logical_bytes) <= cap`.
        unsafe {
            restore_region_odirect(
                &self.default_nvme_engine,
                path,
                hreg.host_ptr().add(byte_offset as usize),
                logical_bytes,
            )
        }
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
            if let Some(ref hb) = os.host_backing {
                let bytes = hb.logical_bytes() as u64;
                if hb.is_readonly() {
                    out.host_file_mmap = out.host_file_mmap.saturating_add(bytes);
                } else if hb.is_pinned() {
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

    /// Dynamically resizes a `vram_vmm` state's physically mapped bytes while keeping
    /// `base_dev_ptr` invariant! Returns the updated live `active_bytes` (for `fill: "state_capacity"`).
    ///
    /// Fails closed on `StateBacking::Static` whenever `target_bytes != vbuf.bytes()`.
    pub fn set_state_active_bytes(&mut self, name: &str, target_bytes: u64) -> Result<u64, MemError> {
        let owned =
            self.states.get_mut(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        match &mut owned.primary {
            StateBacking::Vmm(pool) => {
                let res = pool.resize_to(target_bytes);
                let live = pool.active_bytes();
                owned.region.active_bytes = live;
                if let Some(sr) = self.state_regions.get_mut(name) {
                    sr.active_bytes = live;
                }
                res
            }
            StateBacking::Static(vbuf) => {
                if target_bytes != vbuf.bytes() {
                    return Err(MemError::InvalidArgument(format!(
                        "static state `{name}` cannot resize from {} B to {target_bytes} B (requires `vram_vmm` arena)",
                        vbuf.bytes()
                    )));
                }
                Ok(vbuf.bytes())
            }
        }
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
        if let Some(vbuf) = self.vram_buffers.get(name) {
            return vbuf.zero();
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
    /// (`pin_strategy: "none"`) pages into physical RSS (`madvise(MADV_DONTNEED)` for unpinned
    /// anonymous mappings; in-place zeroing for CUDA-pinned backings).
    pub fn zero_state_backing(&mut self, name: &str) -> Result<(), MemError> {
        let owned =
            self.states.get_mut(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        if let Some(hreg) = owned.host_backing.as_mut() {
            hreg.reset_zero()?;
        }
        Ok(())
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
        for (name, reg) in &mut self.host_pinned_buffers {
            if reg.allows_pin() && !reg.is_pinned() {
                reg.touch_pages_zero();
                let dp = reg.pin()?;
                if let Some(addr) = self.buffers.get_mut(name) {
                    addr.dev_ptr = dp;
                }
            }
        }
        Ok(())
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
            self.ctx.synchronize()?;
        }

        let to_release = std::mem::take(&mut self.source_buffers);
        let mut freed_bytes = 0u64;
        let mut touched_mapped_arenas: BTreeSet<String> = BTreeSet::new();

        for bname in to_release {
            let removed_addr = self.buffers.remove(&bname);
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
            self.nvme_buffer_arenas.remove(&bname);
            self.overflowed_buffers.remove(&bname);
            self.deferred_budget_buffers.remove(&bname);
            self.deferred_overflow_arenas.remove(&bname);
        }

        for aname in touched_mapped_arenas {
            let still_in_use = self.host_mapped_buffer_arenas.values().any(|a| a == &aname);
            if !still_in_use {
                if let Some(arena) = self.host_mapped_arenas.remove(&aname) {
                    // Dropping `arena` releases CUDA registration, unmaps pages, and drops `RamBudgetGuard`.
                    freed_bytes = freed_bytes.saturating_add(arena.capacity_bytes() as u64);
                }
            }
        }

        Ok(freed_bytes)
    }

    /// Grows auto-sized `vram_vmm` `BytePool` states into GPU VRAM freed after
    /// [`Self::release_source_buffers`] (keeping `base_dev_ptr` invariant and respecting
    /// `AUTO_VRAM_HEADROOM_BYTES` and declared `max_bytes`).
    ///
    /// Returns the total newly mapped physical VRAM bytes across all grown `BytePool`s.
    pub fn reclaim_free_vram_for_byte_pools(&mut self) -> Result<u64, MemError> {
        let auto_pools: Vec<String> = self
            .states
            .iter()
            .filter_map(|(name, os)| {
                let meta = os.byte_pool_meta?;
                if meta.explicit_cap_bytes.is_some() {
                    return None;
                }
                match &os.primary {
                    StateBacking::Vmm(pool) if pool.active_bytes() < pool.reserved_bytes().min(meta.upper_bytes) => {
                        Some(name.clone())
                    }
                    _ => None,
                }
            })
            .collect();
        if auto_pools.is_empty() {
            return Ok(0);
        }

        let (free_vram, _total_vram) = self.ctx.mem_info()?;
        let gran = self.vmm_granularity_bytes.max(1);
        let avail = align_down(free_vram.saturating_sub(AUTO_VRAM_HEADROOM_BYTES), gran);
        if avail == 0 {
            return Ok(0);
        }

        let per_pool_add = avail / (auto_pools.len() as u64);
        let mut total_grown = 0u64;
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
            match self.budget.try_reserve(buf_bytes) {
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
        }
        Ok(true)
    }

    /// Loads all bound `weight` / `source` buffers using default [`LoadOptions`].
    pub fn load_weights(&mut self, verified: &Verified, weights_dir: &Path) -> Result<WeightLoadStats, MemError> {
        let opts = LoadOptions {
            pin_mode: self.pin_mode,
            pre_evict_page_cache: false,
            num_threads: None,
            manifest_sha256: None,
        };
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
        let mut pin_ms: u64 = self.alloc_pin_ms;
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
            reader.validate_against_manifest_with_context(manifest, opts.manifest_sha256.as_deref(), &effective_ctx)?;
            derive_already_completed = reader.index().derive_completed;
            if self.source_buffers_skipped && !derive_already_completed {
                return Err(MemError::Weights(
                    "MemoryManager allocated with `skip_source_buffers = true`, which requires a verified post-derive `.kew` cache (`derive_completed = true`)".into(),
                ));
            }

            let mut st_fallback_bufs: Vec<String> = Vec::new();
            let mut kew_nvme_work: Vec<(String, u64, kern_edge_manifest::DType)> = Vec::new();
            let mut kew_host_work: Vec<(String, u64, kern_edge_manifest::DType)> = Vec::new();
            let mut kew_mapped_work: Vec<(String, u64, kern_edge_manifest::DType)> = Vec::new();
            let mut kew_vram_work: Vec<(String, u64, kern_edge_manifest::DType)> = Vec::new();

            for (bname, bspec) in &manifest.buffers {
                if !matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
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
                } else if self.host_pinned_buffers.contains_key(bname) {
                    kew_host_work.push((bname.clone(), addr.bytes, bspec.dtype));
                } else if addr.tier == ArenaTier::HostMapped && addr.host_ptr.is_some() {
                    kew_mapped_work.push((bname.clone(), addr.bytes, bspec.dtype));
                }
            }

            // 1. Native/overflowed `nvme_direct` zero-copy `.kew` shard backings.
            for (bname, expected_bytes, dtype) in kew_nvme_work {
                let backing = reader.open_buffer_nvme_backing_typed(&bname, expected_bytes, Some(dtype))?;
                self.nvme_backings.insert(bname.clone(), backing);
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
            let mut eager_kew_host: Vec<(String, u64, kern_edge_manifest::DType)> =
                Vec::with_capacity(kew_host_work.len());
            for (bname, expected_bytes, dtype) in kew_host_work {
                let bspec = &manifest.buffers[&bname];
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
                    self.nvme_backings.insert(bname, backing);
                    nvme_overflow_buffers += 1;
                    kew_buffers_loaded += 1;
                    buffers_loaded += 1;
                    continue;
                }
                eager_kew_host.push((bname, expected_bytes, dtype));
            }

            let needs_kew_pin_thread = eager_kew_host.iter().any(|(bname, _, _)| {
                self.host_pinned_buffers.get(bname).is_some_and(|r| r.allows_pin() && !r.is_pinned())
            });
            let mut pin_guard = PinThreadGuard::spawn(
                &mut self.host_pinned_buffers,
                &mut self.buffers,
                &self.ctx,
                needs_kew_pin_thread,
            );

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

            // 4. Batched double-buffered pinned async H2D for `.kew` `vram_static` buffers.
            let (kew_vram_read_ms, kew_vram_h2d_ms) =
                if main_err.is_none() && !pin_send_failed && !kew_vram_work.is_empty() {
                    let vram_items: Vec<KewVramLoadItem<'_>> = kew_vram_work
                        .iter()
                        .map(|(bname, expected_bytes, dtype)| {
                            let vbuf = &self.vram_buffers[bname];
                            vram_bytes_loaded += vbuf.bytes();
                            kew_buffers_loaded += 1;
                            buffers_loaded += 1;
                            KewVramLoadItem {
                                buf_name: bname.as_str(),
                                vram_buf: vbuf,
                                vram_base_offset: 0,
                                expected_bytes: *expected_bytes,
                                expected_dtype: Some(*dtype),
                            }
                        })
                        .collect();
                    match reader.load_many_into_vram(&vram_items, &self.ctx, self.mem_config.gpu_numa_node) {
                        Ok(times) => times,
                        Err(e) => {
                            main_err = Some(e);
                            (0, 0)
                        }
                    }
                } else {
                    (0, 0)
                };

            let (kew_pin_ms, pin_err) = pin_guard.finish();
            if let Some(err) = main_err.or(pin_err) {
                return Err(err);
            }
            if pin_send_failed {
                return Err(MemError::Weights("background CUDA pin thread terminated early".into()));
            }
            read_ms = read_ms.saturating_add((kew_host_read_ns / 1_000_000) as u64).saturating_add(kew_vram_read_ms);
            pin_ms = pin_ms.saturating_add(kew_pin_ms);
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
                .filter(|(_, bspec)| {
                    matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) && !bspec.bind.is_empty()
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
        let total_ms = self.alloc_pin_ms.saturating_add(load_wall_ms);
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
            } else if self.host_pinned_buffers.contains_key(bname) {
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

        // Zero-copy read-only file `mmap` fast path for unpinned (`pin_strategy: "none"`)
        // read-only `BufferKind::Weight` buffers backed by a single contiguous aligned shard slice.
        let os_page_size = page_size() as u64;
        let mut eager_host_work: Vec<(String, u64, Vec<CopyOp>)> = Vec::with_capacity(host_work.len());
        for (bname, buf_bytes, copies) in host_work {
            let bspec = &manifest.buffers[&bname];
            let req_align = required_mmap_align(bspec);
            let can_mmap = bspec.kind == BufferKind::Weight
                && !derive_written.contains(&bname)
                && self.host_pinned_buffers.get(&bname).is_some_and(|r| !r.allows_pin() && !r.is_pinned())
                && copies.len() == 1
                && copies[0].is_contiguous()
                && copies[0].dst_offset == 0
                && copies[0].total_bytes() == buf_bytes
                && req_align <= os_page_size
                && copies[0].src_file_offset % req_align == 0;
            if can_mmap {
                if let Some(shard_file) = st.shard_file(copies[0].shard_idx) {
                    if let Some(hreg) = self.host_pinned_buffers.get_mut(&bname) {
                        if hreg.replace_with_file_mmap_readonly(shard_file, copies[0].src_file_offset).is_ok() {
                            if let Some(addr) = self.buffers.get_mut(&bname) {
                                addr.host_ptr = Some(hreg.host_ptr());
                                addr.dev_ptr = 0;
                                addr.align = effective_mmap_align(copies[0].src_file_offset);
                            }
                            host_pinned_bytes_loaded += buf_bytes;
                            buffers_loaded += 1;
                            continue;
                        }
                    }
                }
            }
            // Reconcile deferred `--ram-budget` and transition any prior `FileMmapReadOnly`
            // region back to writable anonymous memory.
            if !self.reconcile_host_pinned_for_write(&bname)? {
                nvme_work.push((bname, buf_bytes, copies, true));
                continue;
            }
            eager_host_work.push((bname, buf_bytes, copies));
        }

        // Stream any nvme_direct / --ram-budget-overflowed buffers into 4096B-aligned
        // O_DIRECT backing files inside `self.nvme_spill_dir` using bounded 8 MiB RAM.
        let mut nvme_mat_ns: u128 = 0;
        for (bname, buf_bytes, copies, is_overflow) in nvme_work {
            let seq = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let safe_name: String = bname.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            let backing_path =
                self.nvme_spill_dir.join(format!("kern_edge_nvme_{}_{}_{}.bin", std::process::id(), safe_name, seq));
            let engine = self
                .nvme_buffer_arenas
                .get(&bname)
                .and_then(|aname| self.nvme_engines.get(aname))
                .unwrap_or(&self.default_nvme_engine);
            let tm = Instant::now();
            let backing = st.materialize_nvme_backing(&copies, buf_bytes, &backing_path, engine, threads)?;
            nvme_mat_ns += tm.elapsed().as_nanos();
            self.nvme_backings.insert(bname, backing);
            if is_overflow {
                nvme_overflow_buffers += 1;
            }
            buffers_loaded += 1;
        }

        let host_work = eager_host_work;
        let needs_pin_thread = host_work
            .iter()
            .any(|(bname, _, _)| self.host_pinned_buffers.get(bname).is_some_and(|r| r.allows_pin() && !r.is_pinned()));
        let mut pin_guard =
            PinThreadGuard::spawn(&mut self.host_pinned_buffers, &mut self.buffers, &self.ctx, needs_pin_thread);

        let mut main_err: Option<MemError> = None;
        let mut pin_send_failed = false;
        let mut host_read_ns: u128 = 0;
        for (bname, buf_bytes, copies) in host_work {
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
        // ALWAYS close the pin channel before VRAM upload so `pin_thread` finishes draining concurrently.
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

        let (vram_read_ms, vram_h2d_ms) = if main_err.is_none() && !pin_send_failed && !vram_names.is_empty() {
            let vram_items: Vec<(Vec<CopyOp>, &VramBuffer, u64)> = vram_names
                .into_iter()
                .map(|(name, copies)| {
                    let vb = &self.vram_buffers[&name];
                    vram_bytes_loaded += vb.bytes();
                    buffers_loaded += 1;
                    (copies, vb, 0u64)
                })
                .collect();
            match st.load_many_into_vram(&vram_items, &self.ctx, self.mem_config.gpu_numa_node, threads) {
                Ok(times) => times,
                Err(e) => {
                    main_err = Some(e);
                    (0, 0)
                }
            }
        } else {
            (0, 0)
        };

        // Join `pin_thread` and record every completed CUDA host registration BEFORE returning
        // any error (`PinThreadGuard::drop` also enforces this invariant on panic unwind).
        let (pin_ms, pin_err) = pin_guard.finish();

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
        if let Some(hp) = addr.host_ptr {
            if let Some(hreg) = self.host_pinned_buffers.get_mut(name) {
                if hreg.is_readonly() {
                    return Err(MemError::InvalidArgument(format!(
                        "buffer `{name}` is backed by a read-only file mmap and cannot be written"
                    )));
                }
                if self.deferred_budget_buffers.contains(name) && !hreg.has_budget_guard() {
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
        } else if let Some(vbuf) = self.vram_buffers.get(name) {
            vbuf.copy_from_host(0, src)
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
                unsafe {
                    engine.read_raw_aligned(backing.file(), file_off, stage.as_mut_ptr(), disk_len)?;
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
        if let Some(hp) = addr.host_ptr {
            // SAFETY: Bounds check above verifies `[offset, offset + dst.len()) <= addr.bytes`,
            // and `hp` is owned by `self` and does not overlap `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(hp.add(offset as usize), dst.as_mut_ptr(), dst.len());
            }
            Ok(())
        } else if let Some(vbuf) = self.vram_buffers.get(name) {
            vbuf.copy_to_host(offset, dst)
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

    /// Bounds-checked slice D2H copy of `[byte_offset, byte_offset + dst.len())` from persistent
    /// state `name`'s mapped device region (for single-slot `PerSeq` checkpoints).
    pub fn copy_state_slice_d2h(&self, name: &str, byte_offset: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let st =
            self.state_regions.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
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
        self.ctx.bind_to_thread()?;
        let drv = self.ctx.driver();
        // SAFETY: Context is bound, `[st.base_dev_ptr + byte_offset, +dst.len())` lies inside
        // mapped `[0, st.active_bytes)`, and `dst` is valid writable host memory.
        drv.check(
            unsafe { (drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), dev_addr, dst.len()) },
            "cuMemcpyDtoH_v2(state_slice)",
        )
    }

    /// Copies `src` into the start of persistent state `name`'s mapped device region
    /// (must satisfy `src.len() <= active_bytes`).
    pub fn copy_to_state(&mut self, name: &str, src: &[u8]) -> Result<(), MemError> {
        self.copy_state_slice_h2d(name, 0, src)
    }

    /// Bounds-checked slice H2D copy of `src` into `[byte_offset, byte_offset + src.len())` of
    /// persistent state `name`'s mapped device region (for single-slot `PerSeq` checkpoint restore).
    pub fn copy_state_slice_h2d(&mut self, name: &str, byte_offset: u64, src: &[u8]) -> Result<(), MemError> {
        let st =
            self.state_regions.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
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
        self.ctx.bind_to_thread()?;
        let drv = self.ctx.driver();
        drv.check(
            // SAFETY: Context is bound, `&mut self` grants exclusive device write access,
            // `[st.base_dev_ptr + byte_offset, +src.len())` lies inside mapped `[0, st.active_bytes)`,
            // and `src` is valid readable host memory.
            unsafe { (drv.cuMemcpyHtoD_v2)(dev_addr, src.as_ptr().cast(), src.len()) },
            "cuMemcpyHtoD_v2(state_slice)",
        )?;
        // Synchronize legacy stream 0 so non-blocking compute streams observe completed H2D writes.
        drv.check(
            // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(state_slice_h2d)",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::NumaPolicy;

    #[test]
    fn gpu_pin_thread_guard_joins_and_marks_pinned_on_panic_unwind() {
        let gpu = std::env::var("KERN_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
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
            let guard = PinThreadGuard::spawn(&mut host_pinned_buffers, &mut buffers, &ctx, true);
            assert!(guard.send(("w".to_string(), ptr_addr, mapped_len)));
            panic!("simulated load panic during Pin-After-Fill");
        }));
        assert!(unwind.is_err(), "expected panic to unwind through PinThreadGuard");

        // `PinThreadGuard::drop` must have closed `pin_tx`, joined `pin_thread`, and marked `w` pinned!
        assert!(host_pinned_buffers["w"].is_pinned(), "registered region must be marked pinned on unwind");
        assert_ne!(buffers["w"].dev_ptr, 0, "BufferAddr dev_ptr must be updated on unwind");
    }
}
