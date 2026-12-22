//! Pure-CPU deterministic control-plane ledger (`#![forbid(unsafe_code)]`) for `kaze-edge`:
//!
//! 1. [`vmm`]: Unified elastic `vram_vmm` ledger sliding physical chunks between
//!    `kv_vram`/`gdn_rec` and `expert_cache` between decode steps plus dynamic
//!    [`OffloadPolicy`] (`frac_q16`, `promote_min_k`) recommendations.
//! 2. [`radix`]: Compressed Radix prefix tree keyed by opaque multimodal [`PrefixKey`]
//!    values with explicit recurrent anchor checkpoints (`</think>`, `</tool_call>`,
//!    `</tool_output>`) and Union-Find connected-component eviction skipping
//!    0-byte pinned subtrees.
//! 3. [`lifecycle`]: Single-user multi-session / subagent KV lifecycle state machine
//!    (`Active`, `ToolCallsPinned`, `DramCold`, `NvmeSpilled`, `Warming`), `POST /v1/kv/warm`,
//!    immediate `Stop`/`tab_blur` DRAM demotion + `expert_cache` reclamation, and
//!    `SpillCost` DRAM -> NVMe gating (`T_recompute > 1.25 * (T_write + T_read)`).
//! 4. [`scheduler`]: Anti-expert-union-avalanche concurrency gate (`B_max_offload`,
//!    speculative-round priority, shared-prefix subagent co-batching, full capacity unlock
//!    at `residency >= 0.95`) and two-speed (`SparseHybrid` / `ChunkedStreaming`),
//!    priority-aware (`Foreground` / `Background`) prefill time-slicer (never mixed batch).
//! 5. [`page_table`]: Pure-CPU Copy-on-Write refcounted [`PhysicalPageAllocator`] for
//!    physical KV pages (with tail-shrink compaction planning) and 1-based [`SlotTable`]
//!    for `PerSeq` recurrent slots (slot `0` always reserved null).

#![forbid(unsafe_code)]

pub mod lifecycle;
pub mod page_table;
pub mod radix;
pub mod scheduler;
pub mod vmm;

pub use lifecycle::{
    ActivationResult, DropReason, FinishReason, LifecycleConfig, PoolAction, PrefillReuse, SessionId, SessionInfo,
    SessionPoolManager, SessionState, SpillCostParams, DEFAULT_MAX_TRACKED_SESSIONS, DEFAULT_SPILL_COST_MIN_RATIO,
    DEFAULT_STOP_IDLE_GRACE_MS, DEFAULT_TOOL_CALLS_TTL_MS, DEFAULT_WARMING_TTL_MS,
};
pub use page_table::{PhysicalPageAllocator, SessionPhysicalBinding, SlotTable};
pub use radix::{
    AnchorCheckpoint, EvictableComponent, EvictionScanStats, NodeId, PrefixKey, PrefixLookup, PrefixMatch,
    RadixPrefixTree, StorageTier,
};
pub use scheduler::{
    ConcurrencyGate, ConcurrencyGateConfig, DecodeBatchDecision, DecodeCandidate, PrefillChunkPlan, PrefillJob,
    PrefillMode, PrefillSlicerConfig, PrefillTimeSlicer, RequestPriority, ScheduledStep,
    DEFAULT_BACKGROUND_DECODE_BUDGET_STEPS, DEFAULT_FAIRNESS_AGING_MS, DEFAULT_PREFILL_HYBRID_MAX_TOKENS,
    FULL_RESIDENCY_UNLOCK_THRESHOLD,
};
pub use vmm::{
    ElasticVmmLedger, OffloadPolicy, TransientBorrowPlan, TransientStateRequest, VmmLedgerConfig, VmmResizeAction,
    DEFAULT_VMM_GRANULARITY_BYTES,
};

use kaze_edge_manifest::SpillPolicy;
use thiserror::Error;

/// Errors emitted by the deterministic state pool ledger.
#[derive(Debug, Error)]
pub enum PoolError {
    #[error("pool capacity exhausted (requested {requested_bytes} B, available {available_bytes} B)")]
    OutOfCapacity { requested_bytes: u64, available_bytes: u64 },
    #[error("invalid pool configuration: {0}")]
    InvalidConfig(String),
    #[error("unknown session `{0}`")]
    UnknownSession(String),
    #[error("unsupported pool operation: {0}")]
    UnsupportedOperation(String),
}

/// Summary of the elastic `vram_vmm` budget split across external reservations,
/// KV/recurrent states, and `expert_cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticBudget {
    pub total_bytes: u64,
    pub reserved_vram_bytes: u64,
    pub effective_total_bytes: u64,
    pub kv_reserved_bytes: u64,
    pub expert_cache_bytes: u64,
    pub spill_policy: SpillPolicy,
}
