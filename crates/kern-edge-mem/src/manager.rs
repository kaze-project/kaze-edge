//! High-level unified [`MemoryManager`] provisioning all 5 physical arena tiers,
//! persistent [`StateRegion`]s (CUDA VMM `vram_vmm` with smart auto-sizing + backing host pools),
//! `--ram-budget` overflow routing, `PinMode` (`PinAfterFill` vs `NaiveHostAlloc`),
//! `reset_mailboxes()`, and pipelined multi-threaded `.kew`/`.safetensors` weight loading.

use crate::arena::{
    HostMappedArena, HostPinnedRegion, MappedRegion, PinMode, RamBudgetLedger, VramBuffer, VramVmmPool,
};
use crate::cuda_driver::CudaContext;
use crate::kew::KewReader;
use crate::numa::read_proc_mem_status;
use crate::nvme::{restore_region_odirect, spill_region_odirect, NvmeBacking, NvmeDirectEngine, NvmeGatherStats};
use crate::safetensors::{CopyOp, SafetensorsIndex};
use crate::{MemConfig, MemError};
use kern_edge_manifest::{
    align_up, compute_layout_with_calib, Arena, ArenaTier, BufferKind, BufferSpec, CalibRole, CallArg, ConstValue, Dir,
    EvalEnv, IoEngine, Manifest, MemoryLayout, PinStrategy, StateSpec, VarRole, Verified, KEW_ALIGN_BYTES,
    KEW_INDEX_FILENAME, MAILBOX_CACHE_LINE_BYTES,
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
const AUTO_SIZE_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;

/// Collects every buffer written (`out` / `inout` or via `triggers_worker.writes`) by any
/// `derive: true` program so those buffers are never replaced with `PROT_READ` file `mmap`
/// before `derive` runs.
fn derive_written_buffers(manifest: &Manifest) -> BTreeSet<String> {
    let mut written = BTreeSet::new();
    for pspec in manifest.programs.values() {
        if !pspec.derive {
            continue;
        }
        for call in &pspec.calls {
            if let Some(op) = manifest.ops.get(&call.op) {
                for (param, arg) in op.params.iter().zip(call.args.iter()) {
                    if matches!(param.dir(), Some(Dir::Out | Dir::InOut)) {
                        if let CallArg::Buf { buf, .. } = arg {
                            written.insert(buf.clone());
                        }
                    }
                }
            }
            if let Some(ref wname) = call.triggers_worker {
                if let Some(w) = manifest.workers.get(wname) {
                    for b in &w.writes {
                        written.insert(b.clone());
                    }
                }
            }
        }
    }
    written
}

fn required_mmap_align(bspec: &BufferSpec) -> u64 {
    let elem = bspec.dtype.bytes().max(1);
    bspec.align.unwrap_or(elem).max(elem)
}

fn effective_mmap_align(file_offset: u64) -> u64 {
    let ps = crate::numa::page_size() as u64;
    if file_offset == 0 {
        ps
    } else {
        (file_offset & file_offset.wrapping_neg()).min(ps)
    }
}

#[inline]
fn align_down(value: u64, align: u64) -> u64 {
    if align == 0 || !align.is_power_of_two() {
        return value;
    }
    value & !(align - 1)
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

struct OwnedState {
    region: StateRegion,
    primary: StateBacking,
    host_backing: Option<HostPinnedRegion>,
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
    alloc_pin_ms: u64,
}

type PinThreadOutput = (Vec<(String, u64, u64)>, Option<MemError>);

/// RAII join guard for the background `Pin-After-Fill` CUDA registration thread.
///
/// Guarantees that even on panic unwind inside `.safetensors` host/VRAM loading,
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
    ctx: Arc<CudaContext>,
    mem_config: MemConfig,
    pin_mode: PinMode,
    vmm_granularity_bytes: u64,
    /// Cumulative pinning/allocation time paid during `allocate_with_pin_mode`
    /// (e.g. `cuMemHostAlloc` cost in `PinMode::NaiveHostAlloc`).
    alloc_pin_ms: u64,
    budget: Arc<RamBudgetLedger>,

    // Arena backing ownership (dropped last in reverse declaration order)
    vram_buffers: BTreeMap<String, VramBuffer>,
    host_pinned_buffers: BTreeMap<String, HostPinnedRegion>,
    host_mapped_arenas: BTreeMap<String, HostMappedArena>,
    host_mapped_buffer_arenas: BTreeMap<String, String>,
    nvme_engines: BTreeMap<String, NvmeDirectEngine>,
    default_nvme_engine: NvmeDirectEngine,
    nvme_spill_dir: PathBuf,
    nvme_backings: BTreeMap<String, NvmeBacking>,
    nvme_buffer_arenas: BTreeMap<String, String>,

    // Flat address tables queried by `kern-edge-exec`
    buffers: BTreeMap<String, BufferAddr>,
    source_buffers: BTreeSet<String>,
    states: BTreeMap<String, OwnedState>,
    state_regions: BTreeMap<String, StateRegion>,
    overflowed_buffers: BTreeSet<String>,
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
        Self::allocate_with_pin_mode(
            0,
            verified,
            mem_config,
            resolved_calib,
            expert_cache_cap_bytes,
            PinMode::PinAfterFill,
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
        Self::allocate_with_pin_mode(
            gpu_index,
            verified,
            mem_config,
            resolved_calib,
            expert_cache_cap_bytes,
            PinMode::PinAfterFill,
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

        let allocated = Self::allocate_buffers(&ctx, manifest, &layout, gpu_numa_node, &budget, pin_mode)?;

        // Provision persistent states in two passes:
        //   Pass A: `per_seq` and `paged_tokens` (exact sizes first).
        //   Pass B: `byte_pool` (`expert_cache`), auto-sizing from remaining free VRAM minus headroom.
        let gran = VramVmmPool::query_granularity(&ctx).unwrap_or(2 * 1024 * 1024);
        let (mut states, mut state_regions, byte_pool_states) =
            Self::provision_states_pass_a(&ctx, manifest, &eval_env, &effective_calib, gran, gpu_numa_node, &budget)?;
        Self::provision_states_pass_b(
            &ctx,
            manifest,
            &byte_pool_states,
            &eval_env,
            gran,
            gpu_numa_node,
            &budget,
            expert_cache_cap_bytes,
            &mut states,
            &mut state_regions,
        )?;

        let default_nvme_engine = NvmeDirectEngine::new(IoEngine::Auto, 64, KEW_ALIGN_BYTES)?;
        let nvme_spill_dir = default_nvme_spill_dir();

        Ok(Self {
            ctx,
            mem_config: effective_cfg,
            pin_mode,
            vmm_granularity_bytes: gran,
            alloc_pin_ms: allocated.alloc_pin_ms,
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
            buffers: allocated.buffers,
            source_buffers: allocated.source_buffers,
            states,
            state_regions,
            overflowed_buffers: allocated.overflowed_buffers,
        })
    }

    fn allocate_buffers(
        ctx: &Arc<CudaContext>,
        manifest: &Manifest,
        layout: &MemoryLayout,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        pin_mode: PinMode,
    ) -> Result<AllocatedBuffers, MemError> {
        let mut vram_buffers = BTreeMap::new();
        let mut host_pinned_buffers = BTreeMap::new();
        let mut host_mapped_arenas = BTreeMap::new();
        let mut host_mapped_buffer_arenas = BTreeMap::new();
        let mut nvme_engines = BTreeMap::new();
        let mut nvme_buffer_arenas = BTreeMap::new();
        let mut buffers = BTreeMap::new();
        let mut source_buffers = BTreeSet::new();
        let mut overflowed_buffers = BTreeSet::new();
        let mut alloc_pin_ms: u64 = 0;

        // Determine buffer allocation order BEFORE sizing `host_mapped` slabs so the slab
        // capacity matches the exact aligned bump layout in `ordered_bufs` order.
        // Priority order for `host_pinned` under `--ram-budget`:
        //   (a) non-overflowable buffers first (mandatory RAM allocations),
        //   (b) overflowable buffers (`overflow_arena.is_some()`) second, smallest-first,
        //       so large overflowable tables overflow cleanly to `nvme_direct` without
        //       starving mandatory RAM buffers.
        let mut ordered_bufs: Vec<(&String, &kern_edge_manifest::BufferLayout)> = layout.buffers.iter().collect();
        ordered_bufs.sort_by_key(|(bname, bl)| {
            let is_overflowable =
                matches!(manifest.arenas.get(&bl.arena), Some(Arena::HostPinned { respect_ram_budget: true, .. }))
                    && bl.overflow_arena.is_some();
            (is_overflowable as u8, bl.bytes, (*bname).as_str())
        });

        let mut host_mapped_caps: BTreeMap<String, usize> = BTreeMap::new();
        for (_bname, bl) in &ordered_bufs {
            if matches!(manifest.arenas.get(&bl.arena), Some(Arena::HostMapped { .. })) {
                let cursor = host_mapped_caps.entry(bl.arena.clone()).or_insert(0usize);
                let eff_align = bl.align.max(MAILBOX_CACHE_LINE_BYTES);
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

        // 1. Pre-create `host_mapped` arenas (single NUMA-local coherent slab per arena)
        //    and `nvme_direct` engines.
        for (aname, arena) in &manifest.arenas {
            match arena {
                Arena::HostMapped { numa, .. } => {
                    let cap = host_mapped_caps.get(aname).copied().unwrap_or(0).max(4096);
                    let mapped = HostMappedArena::new(Arc::clone(ctx), cap, *numa, gpu_numa_node)?;
                    host_mapped_arenas.insert(aname.clone(), mapped);
                }
                Arena::NvmeDirect { io_engine, align_bytes } => {
                    let eng = NvmeDirectEngine::new(*io_engine, 64, *align_bytes)?;
                    nvme_engines.insert(aname.clone(), eng);
                }
                _ => {}
            }
        }

        // 2. Allocate every buffer according to its arena tier.
        for (bname, bl) in ordered_bufs {
            let bspec = &manifest.buffers[bname];
            if bspec.kind == BufferKind::Source {
                source_buffers.insert(bname.clone());
            }
            let arena = &manifest.arenas[&bl.arena];
            match arena {
                Arena::VramStatic {} | Arena::VramVmm { .. } => {
                    let vbuf = VramBuffer::alloc_zeroed(Arc::clone(ctx), bl.bytes)?;
                    let dev_ptr = vbuf.dev_ptr();
                    vram_buffers.insert(bname.clone(), vbuf);
                    buffers.insert(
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
                    let enforce = *respect_ram_budget && !budget.is_unrestricted();
                    if enforce && !budget.would_fit(bl.bytes) {
                        if let Some(ref ov_arena) = bl.overflow_arena {
                            overflowed_buffers.insert(bname.clone());
                            nvme_buffer_arenas.insert(bname.clone(), ov_arena.clone());
                            buffers.insert(
                                bname.clone(),
                                BufferAddr {
                                    host_ptr: None,
                                    dev_ptr: 0,
                                    bytes: bl.bytes,
                                    tier: ArenaTier::NvmeDirect,
                                    align: bl.align.max(4096),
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

                    let budget_opt = if *respect_ram_budget { Some(budget) } else { None };
                    let bl_bytes_usize = usize::try_from(bl.bytes).map_err(|_| {
                        MemError::InvalidArgument(format!("buffer `{bname}` size {} exceeds usize", bl.bytes))
                    })?;
                    let allow_pin = *pin_strategy != PinStrategy::None;

                    let (region, dev_ptr) = if pin_mode == PinMode::NaiveHostAlloc && allow_pin {
                        let (reg, ms) = HostPinnedRegion::alloc_naive_host_alloc(
                            Arc::clone(ctx),
                            bl_bytes_usize,
                            *numa,
                            gpu_numa_node,
                            budget_opt,
                        )?;
                        alloc_pin_ms = alloc_pin_ms.saturating_add(ms);
                        let dp = reg.dev_ptr().unwrap_or(0);
                        (reg, dp)
                    } else {
                        let mut reg = HostPinnedRegion::alloc_unpinned(
                            Arc::clone(ctx),
                            bl_bytes_usize,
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
                            alloc_pin_ms = alloc_pin_ms.saturating_add(ms);
                            dp
                        };
                        (reg, dp)
                    };

                    let host_ptr = region.host_ptr();
                    host_pinned_buffers.insert(bname.clone(), region);
                    buffers.insert(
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
                    let mapped_arena = host_mapped_arenas.get_mut(&bl.arena).expect("host_mapped arena created above");
                    let bl_bytes_usize = usize::try_from(bl.bytes).map_err(|_| {
                        MemError::InvalidArgument(format!("buffer `{bname}` size {} exceeds usize", bl.bytes))
                    })?;
                    let reg = mapped_arena.alloc_isolated(
                        bl_bytes_usize,
                        bl.align.max(MAILBOX_CACHE_LINE_BYTES),
                        bl.reset_before_exec,
                    )?;
                    host_mapped_buffer_arenas.insert(bname.clone(), bl.arena.clone());
                    buffers.insert(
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
                    nvme_buffer_arenas.insert(bname.clone(), bl.arena.clone());
                    buffers.insert(
                        bname.clone(),
                        BufferAddr {
                            host_ptr: None,
                            dev_ptr: 0,
                            bytes: bl.bytes,
                            tier: ArenaTier::NvmeDirect,
                            align: bl.align.max(4096),
                            reset_before_exec: bl.reset_before_exec,
                        },
                    );
                }
            }
        }

        Ok(AllocatedBuffers {
            vram_buffers,
            host_pinned_buffers,
            host_mapped_arenas,
            host_mapped_buffer_arenas,
            nvme_engines,
            nvme_buffer_arenas,
            buffers,
            source_buffers,
            overflowed_buffers,
            alloc_pin_ms,
        })
    }

    fn provision_states_pass_a<'a>(
        ctx: &Arc<CudaContext>,
        manifest: &'a Manifest,
        eval_env: &EvalEnv<'_>,
        effective_calib: &BTreeMap<String, ConstValue>,
        gran: u64,
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
    ) -> Result<(BTreeMap<String, OwnedState>, BTreeMap<String, StateRegion>, Vec<(&'a String, &'a StateSpec)>), MemError>
    {
        let max_seqs = manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map_or(1, |v| v.max);
        let max_tokens = manifest.vars.values().find(|v| v.role == Some(VarRole::TotalTokens)).map_or(512, |v| v.max);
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
            let arena = &manifest.arenas[st.arena()];
            let (reserve_bytes, initial_bytes, vmm_chunk, backing_target_bytes) = match st {
                StateSpec::PerSeq { bytes_per_seq, .. } => {
                    let need = bytes_per_seq
                        .checked_mul(max_seqs.saturating_add(1))
                        .ok_or_else(|| MemError::InvalidArgument(format!("state `{sname}` byte size overflow")))?;
                    (need, need, gran, None)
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
                    (need, need, gran, back_bytes)
                }
                StateSpec::BytePool { .. } => unreachable!(),
            };

            let owned = Self::provision_one_state(
                ctx,
                manifest,
                st,
                arena,
                reserve_bytes,
                initial_bytes,
                vmm_chunk,
                backing_target_bytes,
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
        gpu_numa_node: i32,
        budget: &Arc<RamBudgetLedger>,
        expert_cache_cap_bytes: Option<u64>,
        states: &mut BTreeMap<String, OwnedState>,
        state_regions: &mut BTreeMap<String, StateRegion>,
    ) -> Result<(), MemError> {
        // Reserve virtual address headroom covering Pass A elastic VMM states so when sessions
        // demote to DRAM, `BytePool` can grow into the freed physical chunks (reserving GPU VA
        // costs 0 bytes of physical VRAM).
        let pass_a_vmm_bytes: u64 = states
            .values()
            .filter(|os| matches!(os.primary, StateBacking::Vmm(_)))
            .map(|os| os.region.reserved_bytes)
            .sum();
        let num_byte_pools = byte_pool_states.len().max(1) as u64;
        for &(sname, st) in byte_pool_states {
            let StateSpec::BytePool { min_bytes, max_bytes, .. } = st else { unreachable!() };
            let arena = &manifest.arenas[st.arena()];
            let chunk = match arena {
                Arena::VramVmm { chunk_mib, .. } => (*chunk_mib) * 1024 * 1024,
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
            let (reserve_bytes, initial_bytes, vmm_chunk) = if let Some(cap) = expert_cache_cap_bytes {
                let aligned_cap = align_up(cap.max(gran), gran).unwrap_or(cap);
                let res = aligned_cap.saturating_add(pass_a_vmm_bytes).min(upper).max(aligned_cap).max(*min_bytes);
                (res, aligned_cap, gran.min(chunk))
            } else if *min_bytes >= AUTO_SIZE_THRESHOLD_BYTES {
                // Auto-size from remaining free GPU VRAM minus safe headroom!
                let (free_vram, _total_vram) = ctx.mem_info().unwrap_or((0, 0));
                let per_pool_free = free_vram / num_byte_pools;
                let safe_max = align_down(per_pool_free.saturating_sub(MIN_VRAM_SAFETY_BYTES), gran);
                let target_avail = align_down(per_pool_free.saturating_sub(AUTO_VRAM_HEADROOM_BYTES), gran);
                let mut init = target_avail.min(upper);
                if init < *min_bytes && safe_max >= *min_bytes {
                    init = align_up(*min_bytes, gran).unwrap_or(*min_bytes);
                } else if init > safe_max {
                    init = safe_max;
                }
                let init = init.max(gran);
                let res = init
                    .saturating_add(pass_a_vmm_bytes)
                    .min(upper)
                    .max(init)
                    .max(align_up(*min_bytes, gran).unwrap_or(*min_bytes));
                (res, init, gran.min(chunk))
            } else {
                let init = align_up((*min_bytes).max(gran), gran).unwrap_or(*min_bytes);
                let res = init.saturating_add(pass_a_vmm_bytes).min(upper).max(init).max(chunk);
                (res, init, chunk)
            };

            let owned = Self::provision_one_state(
                ctx,
                manifest,
                st,
                arena,
                reserve_bytes,
                initial_bytes,
                vmm_chunk,
                None,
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
        st: &StateSpec,
        arena: &Arena,
        reserve_bytes: u64,
        initial_bytes: u64,
        vmm_chunk: u64,
        backing_target_bytes: Option<u64>,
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
            _ => {
                let vbuf = VramBuffer::alloc_zeroed(Arc::clone(ctx), initial_bytes)?;
                let base = vbuf.dev_ptr();
                let bytes = vbuf.bytes();
                (StateBacking::Static(vbuf), base, bytes, bytes)
            }
        };

        let backing_req_bytes = backing_target_bytes.unwrap_or(active_bytes);
        let (host_backing, backing_host_ptr, backing_dev_ptr, backing_bytes) = if let Some(ba_name) = st.backing_arena()
        {
            if let Some(Arena::HostPinned { numa, pin_strategy, respect_ram_budget, .. }) = manifest.arenas.get(ba_name)
            {
                let b_opt = if *respect_ram_budget { Some(budget) } else { None };
                if !*respect_ram_budget || budget.would_fit(backing_req_bytes) {
                    let req_usize = usize::try_from(backing_req_bytes).map_err(|_| {
                        MemError::InvalidArgument(format!("state host backing size {backing_req_bytes} exceeds usize"))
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
                } else {
                    (None, None, 0, 0)
                }
            } else {
                (None, None, 0, 0)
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
        Ok(OwnedState { region, primary, host_backing })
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

    /// Total bytes currently allocated across each physical tier.
    ///
    /// Note: read-only file-mmapped regions (`pin_strategy: "none"` backed by OS page cache)
    /// are excluded from `host_pinned` bytes (inspectable separately via [`Self::file_mmap_bytes`])
    /// so reclaimable file-backed tables do not starve pinned DRAM budgets.
    pub fn tier_bytes(&self) -> (u64, u64, u64, u64) {
        let vram_static: u64 = self.vram_buffers.values().map(VramBuffer::bytes).sum();
        let vram_vmm: u64 = self.state_regions.values().map(|s| s.active_bytes).sum();
        let host_pinned: u64 =
            self.host_pinned_buffers.values().filter(|r| !r.is_readonly()).map(|r| r.logical_bytes() as u64).sum();
        let host_mapped: u64 = self.host_mapped_arenas.values().map(|a| a.capacity_bytes() as u64).sum();
        (vram_static, vram_vmm, host_pinned, host_mapped)
    }

    /// Total logical bytes currently backed by read-only file-mmapped weight regions.
    pub fn file_mmap_bytes(&self) -> u64 {
        self.host_pinned_buffers.values().filter(|r| r.is_readonly()).map(|r| r.logical_bytes() as u64).sum()
    }

    /// Dynamically resizes a `vram_vmm` state's physically mapped bytes while keeping
    /// `base_dev_ptr` invariant! Returns the updated live `active_bytes` (for `fill: "state_capacity"`).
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
                if target_bytes > vbuf.bytes() {
                    return Err(MemError::InvalidArgument(format!(
                        "static state `{name}` cannot grow to {target_bytes} B > {} B",
                        vbuf.bytes()
                    )));
                }
                owned.region.active_bytes = target_bytes;
                if let Some(sr) = self.state_regions.get_mut(name) {
                    sr.active_bytes = target_bytes;
                }
                Ok(target_bytes)
            }
        }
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
    /// Automatically refunds any released `host_pinned` reservations in [`RamBudgetLedger`]
    /// and removes released entries from [`Self::buffers`]. Idempotent if called again.
    /// Returns the total physical bytes freed.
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
        }

        for aname in touched_mapped_arenas {
            let still_in_use = self.host_mapped_buffer_arenas.values().any(|a| a == &aname);
            if !still_in_use {
                if let Some(arena) = self.host_mapped_arenas.remove(&aname) {
                    freed_bytes = freed_bytes.saturating_add(arena.capacity_bytes() as u64);
                }
            }
        }

        Ok(freed_bytes)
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
    /// and reusable pinned-staging H2D for `vram_static`!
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
    ///   `primary_dir` (+ optional overlays): buffers present in `.kew` load via zero-copy
    ///   `O_DIRECT`, while unpacked buffers fall back transparently to pipelined `.safetensors`,
    /// - Pure HuggingFace `.safetensors` (+ optional overlays).
    pub fn load_weights_hybrid(
        &mut self,
        verified: &Verified,
        primary_dir: &Path,
        overlays: &[(&str, &Path)],
        kew_cache: Option<&Path>,
        opts: LoadOptions,
    ) -> Result<WeightLoadStats, MemError> {
        let manifest = verified.manifest();
        let threads = opts
            .num_threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()).min(16))
            .clamp(1, 32);

        let primary_is_kew = primary_dir.join(KEW_INDEX_FILENAME).is_file();
        let kew_dir_opt: Option<&Path> =
            if primary_is_kew { Some(primary_dir) } else { kew_cache.filter(|p| p.join(KEW_INDEX_FILENAME).is_file()) };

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
            // Fail closed on model or manifest SHA-256 mismatch BEFORE honoring `derive_completed`
            // or loading any shard data.
            reader.validate_against_manifest(manifest, opts.manifest_sha256.as_deref())?;
            derive_already_completed = reader.index().derive_completed;
            let mut st_fallback_bufs: Vec<String> = Vec::new();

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

                let expected_bytes = self
                    .buffers
                    .get(bname)
                    .map(|a| a.bytes)
                    .ok_or_else(|| MemError::Weights(format!("unallocated buffer `{bname}`")))?;

                let is_nvme_tier = self.buffers.get(bname).is_some_and(|a| a.tier == ArenaTier::NvmeDirect);
                if self.overflowed_buffers.contains(bname) || is_nvme_tier {
                    // Zero-copy O_DIRECT NvmeBacking directly on the 4096B-aligned .kew shard!
                    let backing = reader.open_buffer_nvme_backing(bname, expected_bytes)?;
                    self.nvme_backings.insert(bname.clone(), backing);
                    if self.overflowed_buffers.contains(bname) {
                        nvme_overflow_buffers += 1;
                    }
                    kew_buffers_loaded += 1;
                    buffers_loaded += 1;
                    continue;
                }
                if let Some(vbuf) = self.vram_buffers.get(bname) {
                    let ts = Instant::now();
                    reader.load_buffer_into_vram(bname, vbuf, 0, expected_bytes)?;
                    h2d_ms = h2d_ms.saturating_add(ts.elapsed().as_millis() as u64);
                    vram_bytes_loaded += vbuf.bytes();
                    kew_buffers_loaded += 1;
                    buffers_loaded += 1;
                } else if let Some(hreg) = self.host_pinned_buffers.get_mut(bname) {
                    let derive_written =
                        if derive_already_completed { BTreeSet::new() } else { derive_written_buffers(manifest) };
                    let req_align = required_mmap_align(bspec);
                    if bspec.kind == BufferKind::Weight
                        && !derive_written.contains(bname)
                        && !hreg.allows_pin()
                        && !hreg.is_pinned()
                    {
                        if let Ok(actual_align) = reader.mmap_buffer_readonly(bname, req_align, hreg) {
                            if let Some(addr) = self.buffers.get_mut(bname) {
                                addr.host_ptr = Some(hreg.host_ptr());
                                addr.dev_ptr = 0;
                                addr.align = actual_align;
                            }
                        } else {
                            let (dev_ptr, r_ms, p_ms) = reader.load_buffer_into_pinned_timed(bname, hreg)?;
                            read_ms = read_ms.saturating_add(r_ms);
                            pin_ms = pin_ms.saturating_add(p_ms);
                            if let Some(addr) = self.buffers.get_mut(bname) {
                                addr.dev_ptr = dev_ptr;
                            }
                        }
                    } else {
                        let (dev_ptr, r_ms, p_ms) = reader.load_buffer_into_pinned_timed(bname, hreg)?;
                        read_ms = read_ms.saturating_add(r_ms);
                        pin_ms = pin_ms.saturating_add(p_ms);
                        if let Some(addr) = self.buffers.get_mut(bname) {
                            addr.dev_ptr = dev_ptr;
                        }
                    }
                    host_pinned_bytes_loaded += hreg.logical_bytes() as u64;
                    kew_buffers_loaded += 1;
                    buffers_loaded += 1;
                }
            }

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
                    self.load_selected_from_safetensors(manifest, &st, &st_fallback_bufs, threads)?;
                read_ms = read_ms.saturating_add(st_r);
                pin_ms = pin_ms.saturating_add(st_p);
                h2d_ms = h2d_ms.saturating_add(st_h);
                vram_bytes_loaded = vram_bytes_loaded.saturating_add(st_vb);
                host_pinned_bytes_loaded = host_pinned_bytes_loaded.saturating_add(st_hb);
                nvme_overflow_buffers += st_ov;
                buffers_loaded += st_cnt;
            }
        } else {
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
                self.load_selected_from_safetensors(manifest, &st, &all_bound, threads)?;
            read_ms = st_r;
            pin_ms = pin_ms.saturating_add(st_p);
            h2d_ms = st_h;
            vram_bytes_loaded = st_vb;
            host_pinned_bytes_loaded = st_hb;
            nvme_overflow_buffers = st_ov;
            buffers_loaded = st_cnt;
        }

        if derive_already_completed {
            let _ = self.release_source_buffers()?;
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
        st: &SafetensorsIndex,
        buf_names: &[String],
        threads: usize,
    ) -> Result<(u64, u64, u64, u64, u64, usize, usize), MemError> {
        let mut host_work: Vec<(String, u64, Vec<CopyOp>)> = Vec::new();
        let mut vram_names: Vec<(String, Vec<CopyOp>)> = Vec::new();
        let mut nvme_work: Vec<(String, u64, Vec<CopyOp>, bool)> = Vec::new();

        let mut vram_bytes_loaded = 0u64;
        let mut host_pinned_bytes_loaded = 0u64;
        let mut nvme_overflow_buffers = 0usize;
        let mut buffers_loaded = 0usize;

        for bname in buf_names {
            let bspec = &manifest.buffers[bname];
            let buf_bytes = self
                .buffers
                .get(bname)
                .map(|b| b.bytes)
                .ok_or_else(|| MemError::Weights(format!("unallocated buffer `{bname}`")))?;
            let copies = st.plan_buffer_copies(bname, bspec, buf_bytes)?;
            let is_overflow = self.overflowed_buffers.contains(bname);
            let is_nvme_tier = self.buffers.get(bname).is_some_and(|a| a.tier == ArenaTier::NvmeDirect);

            if is_overflow || is_nvme_tier {
                nvme_work.push((bname.clone(), buf_bytes, copies, is_overflow));
            } else if self.host_pinned_buffers.contains_key(bname) {
                host_work.push((bname.clone(), buf_bytes, copies));
            } else if self.vram_buffers.contains_key(bname) {
                vram_names.push((bname.clone(), copies));
            }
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

        // Sort host_pinned buffers largest-first so background `cuMemHostRegister_v2` overlaps
        // with NVMe reads of subsequent buffers and VRAM uploads.
        host_work.sort_by_key(|item| Reverse(item.1));

        // Zero-copy read-only file `mmap` fast path for unpinned (`pin_strategy: "none"`)
        // read-only `BufferKind::Weight` buffers backed by a single contiguous aligned shard slice
        // (eliminates multi-second startup read and upfront RSS for large cold tables).
        // Excludes buffers written in-place by `derive: true` programs and verifies offset alignment.
        let derive_written = derive_written_buffers(manifest);
        let os_page_size = crate::numa::page_size() as u64;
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
            eager_host_work.push((bname, buf_bytes, copies));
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
                if let Err(e) = st.load_into_slice(&copies, hreg.as_mut_slice(), threads) {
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
            self.buffers.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown buffer `{name}`")))?;
        if (src.len() as u64) > addr.bytes {
            return Err(MemError::InvalidArgument(format!(
                "write of {} B exceeds buffer `{name}` size {} B",
                src.len(),
                addr.bytes
            )));
        }
        if let Some(hp) = addr.host_ptr {
            if self.host_pinned_buffers.get(name).is_some_and(HostPinnedRegion::is_readonly) {
                return Err(MemError::InvalidArgument(format!(
                    "buffer `{name}` is backed by a read-only file mmap and cannot be written"
                )));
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
            let align = backing.align_bytes.max(KEW_ALIGN_BYTES);
            let aligned_start = align_down(offset, align);
            let head_skip = (offset - aligned_start) as usize;
            let total_needed = align_up((head_skip + dst.len()) as u64, align)
                .ok_or_else(|| MemError::InvalidArgument("nvme range align overflow".into()))?
                as usize;
            let file_off = backing
                .base_offset
                .checked_add(aligned_start)
                .ok_or_else(|| MemError::InvalidArgument("nvme range file offset overflow".into()))?;
            let mut tmp = crate::nvme::AlignedBuf::new(total_needed, align as usize)?;
            engine.read_at(backing.file(), file_off, &mut tmp)?;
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
        let st =
            self.state_regions.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        if (dst.len() as u64) > st.active_bytes {
            return Err(MemError::InvalidArgument(format!(
                "state read of {} B exceeds state `{name}` active_bytes {} B",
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
        self.ctx.bind_to_thread()?;
        let drv = self.ctx.driver();
        // SAFETY: Context is bound, `st.base_dev_ptr` is mapped for at least `st.active_bytes >= dst.len()`
        // bytes, and `dst` is valid writable host memory.
        drv.check(
            unsafe { (drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), st.base_dev_ptr, dst.len()) },
            "cuMemcpyDtoH_v2(state)",
        )
    }

    /// Copies `src` into the start of persistent state `name`'s mapped device region
    /// (must satisfy `src.len() <= active_bytes`).
    pub fn copy_to_state(&mut self, name: &str, src: &[u8]) -> Result<(), MemError> {
        let st =
            self.state_regions.get(name).ok_or_else(|| MemError::InvalidArgument(format!("unknown state `{name}`")))?;
        if (src.len() as u64) > st.active_bytes {
            return Err(MemError::InvalidArgument(format!(
                "state write of {} B exceeds state `{name}` active_bytes {} B",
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
        self.ctx.bind_to_thread()?;
        let drv = self.ctx.driver();
        drv.check(
            // SAFETY: Context is bound, `&mut self` grants exclusive device write access,
            // `st.base_dev_ptr` is mapped for at least `st.active_bytes >= src.len()` bytes,
            // and `src` is valid readable host memory.
            unsafe { (drv.cuMemcpyHtoD_v2)(st.base_dev_ptr, src.as_ptr().cast(), src.len()) },
            "cuMemcpyHtoD_v2(state)",
        )?;
        // Synchronize legacy stream 0 so non-blocking compute streams observe completed H2D writes.
        drv.check(
            // SAFETY: Context is bound and `null_mut()` denotes the legacy default stream.
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(state_h2d)",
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
