//! Anti-expert-union-avalanche concurrency gate and two-speed chunked prefill time-slicer.
//!
//! - Under heavy MoE offload, batching `B` unrelated requests expands the per-layer unique
//!   expert union `|A_{t,l}|` and drives cache misses sharply upward (e.g. `B=1` ~28% miss
//!   -> `B=8` ~91% miss on 24 GB GPUs). [`ConcurrencyGate`] computes `B_max_offload`
//!   from live `expert_cache` residency and shared-prefix affinity, prioritizing single-session
//!   lossless speculative decode and shared-prefix subagent co-batching, while unlocking full
//!   capacity automatically at `expert_residency >= 0.95`.
//! - [`PrefillTimeSlicer`] enforces strict phase separation (never mixed batch), two-speed
//!   prefill classification ([`PrefillMode::SparseHybrid`] vs [`PrefillMode::ChunkedStreaming`]),
//!   and priority-aware (`Foreground` vs `Background`) 2K-4K chunked prefill interleaving
//!   eliminating multi-second decode freeze stalls.

use crate::lifecycle::SessionId;
use kaze_edge_manifest::{CalibRole, ConstValue, MachineConfig, Protocol};
use std::collections::BTreeMap;

/// Live `expert_cache` residency threshold (`>= 0.95`) at which [`ConcurrencyGate`] unlocks
/// full resident decode concurrency (`max_resident_seqs` / `hard_max_batch`).
pub const FULL_RESIDENCY_UNLOCK_THRESHOLD: f64 = 0.95;

/// Default maximum uncached prefill tail routed to [`PrefillMode::SparseHybrid`] (`<= 128` tokens).
pub const DEFAULT_PREFILL_HYBRID_MAX_TOKENS: usize = 128;

/// Default consecutive active decode steps before a [`RequestPriority::Background`] prefill
/// chunk receives a bounded slice (`16` steps -> guaranteed progress without starving foreground).
pub const DEFAULT_BACKGROUND_DECODE_BUDGET_STEPS: usize = 16;

/// Default waiting-time aging interval (ms) after which waiting decode candidates gain priority.
pub const DEFAULT_FAIRNESS_AGING_MS: u64 = 500;

/// Two-speed prefill execution mode selected by uncached prompt length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillMode {
    /// Short uncached tail (`<= prefill_hybrid_max_tokens`, default `128`): uses sparse
    /// CPU+GPU hybrid routing instead of streaming all routed experts over PCIe.
    SparseHybrid,
    /// Long uncached prompt (`> prefill_hybrid_max_tokens`): uses PCIe-amortized 2K-4K
    /// chunked dual-buffer streaming.
    ChunkedStreaming,
}

/// Interactive scheduling class for prefill/decode arbitration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestPriority {
    /// Interactive foreground user request receiving bounded time-sliced prefill chunks
    /// interleaved with active decode.
    Foreground,
    /// Background work (e.g. subagent indexing / proactive prefill) that yields to active
    /// decode unless idle or explicitly permitted by background budget.
    Background,
}

impl RequestPriority {
    #[inline]
    pub const fn is_foreground(self) -> bool {
        matches!(self, RequestPriority::Foreground)
    }

    #[inline]
    pub const fn is_background(self) -> bool {
        matches!(self, RequestPriority::Background)
    }
}

/// Configuration for the anti-expert-union-avalanche concurrency gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConcurrencyGateConfig {
    /// Routed experts per MoE layer (`0` for dense models; derived from `Protocol`).
    pub num_experts_per_layer: usize,
    /// Active routed experts per token (`0` for dense models; derived from `Protocol`).
    pub top_k: usize,
    /// Hard upper bound on co-batched decode sequences under offload (default `1`; derived from `Protocol`).
    pub hard_max_batch: usize,
    /// Optional full-VRAM resident decode sequence ceiling unlocked automatically when
    /// `expert_residency >= 0.95` (`None` uses `hard_max_batch`).
    pub max_resident_seqs: Option<usize>,
    /// Maximum tolerable expected expert cache miss rate before blocking extra concurrency
    /// (default `0.45`).
    pub max_expected_miss_rate: f64,
    /// Minimum shared token prefix length to qualify as high-affinity subagents (default `2048`).
    pub shared_prefix_threshold_tokens: usize,
    /// Expert-routing overlap correlation for shared-prefix subagents in `[0.0, 1.0]` (default `0.45`).
    pub shared_prefix_correlation: f64,
    /// Expert-routing overlap correlation across tokens in a single-session speculative step
    /// (`T=4..8`, default `0.75`).
    pub speculative_correlation: f64,
    /// Below this `expert_cache` residency ratio (default `0.85`), prioritize single-session
    /// lossless speculative rounds over mixing unrelated decode requests.
    pub prefer_speculative_below_residency: f64,
    /// Waiting-time interval in milliseconds after which deferred/lower-priority decode
    /// candidates gain `+fairness_aging_boost_per_step` effective priority (`0` disables aging;
    /// default `500` ms).
    pub fairness_aging_ms: u64,
    /// Effective priority boost added per `fairness_aging_ms` interval spent waiting (default `1`).
    pub fairness_aging_boost_per_step: u32,
}

impl Default for ConcurrencyGateConfig {
    fn default() -> Self {
        Self {
            num_experts_per_layer: 0,
            top_k: 0,
            hard_max_batch: 1,
            max_resident_seqs: None,
            max_expected_miss_rate: 0.45,
            shared_prefix_threshold_tokens: 2048,
            shared_prefix_correlation: 0.45,
            speculative_correlation: 0.75,
            prefer_speculative_below_residency: 0.85,
            fairness_aging_ms: DEFAULT_FAIRNESS_AGING_MS,
            fairness_aging_boost_per_step: 1,
        }
    }
}

impl ConcurrencyGateConfig {
    /// Derives concurrency-gating parameters from a verified [`Protocol`].
    ///
    /// - When `proto.moe` is `Some(moe)`, sets `(num_experts_per_layer, top_k)` from the
    ///   manifest's declared MoE topology.
    /// - When `proto.moe` is `None` (dense model), sets `num_experts_per_layer = 0` and
    ///   `top_k = 0` so [`ConcurrencyGate`] disables MoE avalanche clamping and unlocks
    ///   `hard_max_batch` cleanly.
    /// - Derives `hard_max_batch` from `proto.decode.max_seqs` (falling back to
    ///   `proto.num_seqs.max`, or the default cap when neither is declared).
    pub fn from_protocol(proto: &Protocol) -> Self {
        let mut cfg = Self::default();
        match proto.moe {
            Some(moe) => {
                cfg.num_experts_per_layer = moe.num_experts_per_layer as usize;
                cfg.top_k = moe.top_k as usize;
            }
            None => {
                cfg.num_experts_per_layer = 0;
                cfg.top_k = 0;
            }
        }
        if let Some(dec) = &proto.decode {
            cfg.hard_max_batch = (dec.max_seqs as usize).max(1);
        } else if let Some(ns) = &proto.num_seqs {
            cfg.hard_max_batch = (ns.max as usize).max(1);
        }
        if let Some(ps_max) = proto.per_seq_state_info().and_then(|s| s.max_seqs_resolved) {
            cfg.hard_max_batch = cfg.hard_max_batch.min((ps_max as usize).max(1));
        }
        cfg
    }
}

/// One decode-ready session candidate evaluated by [`ConcurrencyGate::select_decode_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeCandidate {
    pub session_id: SessionId,
    /// Number of draft+verify tokens for lossless speculative decode (`1` = standard decode,
    /// `4..=8` = multi-token speculative step).
    pub speculative_draft_tokens: usize,
    /// Scheduling priority (higher wins).
    pub priority: u32,
    /// Milliseconds spent waiting since ready (fairness tie-break).
    pub waiting_ms: u64,
    /// Current context length in tokens.
    pub token_count: usize,
}

/// Output of [`ConcurrencyGate::select_decode_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeBatchDecision {
    pub selected_sessions: Vec<SessionId>,
    pub deferred_sessions: Vec<SessionId>,
    pub b_max_offload: usize,
    pub prefer_speculative_round: bool,
    pub estimated_unique_experts_per_layer: f64,
    pub estimated_miss_rate: f64,
}

/// Deterministic concurrency gate protecting against MoE expert-union avalanche.
#[derive(Debug, Clone, Copy)]
pub struct ConcurrencyGate {
    cfg: ConcurrencyGateConfig,
}

impl ConcurrencyGate {
    pub fn new(cfg: ConcurrencyGateConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &ConcurrencyGateConfig {
        &self.cfg
    }

    /// Returns `true` when MoE expert-union modeling is disabled (dense model:
    /// `num_experts_per_layer == 0 || top_k == 0`).
    #[inline]
    pub fn is_dense(&self) -> bool {
        self.cfg.num_experts_per_layer == 0 || self.cfg.top_k == 0
    }

    /// Expected per-layer unique expert union size `E[|A_{t,l}|]` for `batch_size` sequences/tokens
    /// with pairwise routing correlation `correlation in [0.0, 1.0]`.
    pub fn expected_unique_experts(&self, batch_size: usize, correlation: f64) -> f64 {
        if batch_size == 0 || self.cfg.num_experts_per_layer == 0 || self.cfg.top_k == 0 {
            return 0.0;
        }
        let n = self.cfg.num_experts_per_layer as f64;
        let k = (self.cfg.top_k.min(self.cfg.num_experts_per_layer)) as f64;
        let corr = correlation.clamp(0.0, 1.0);
        let eff_draws = 1.0 + (batch_size.saturating_sub(1) as f64) * (1.0 - corr);
        let p_miss_single = (1.0 - k / n).max(0.0);
        n * (1.0 - p_miss_single.powf(eff_draws))
    }

    /// Zipf-aware LRU expected expert cache miss rate given `unique_experts` per layer and
    /// live `residency_ratio in [0.0, 1.0]`.
    ///
    /// Calibrated for typical MoE routing (`N=256, k=8, r=0.48`):
    /// - `B=1` (`unique=8`): ~28% miss
    /// - `B=2` shared-prefix subagents (`unique=12.3`): ~40% miss (admitted)
    /// - `B=2` unrelated (`unique=15.75`): ~48% miss (gated under heavy offload)
    /// - `B=8` unrelated (`unique=57.4`): ~91% miss (avalanche prevented!)
    pub fn expected_miss_rate(&self, unique_experts: f64, residency_ratio: f64) -> f64 {
        let r = residency_ratio.clamp(0.0, 1.0);
        if r >= 0.999 || unique_experts <= 0.0 {
            return 0.0;
        }
        if r <= 0.0 {
            return 1.0;
        }
        let k = self.cfg.top_k.max(1) as f64;
        let hot_core_hit = r.powf(0.45);
        let union_stretch = (unique_experts / k).max(1.0);
        let eff_hit = hot_core_hit.powf(union_stretch).clamp(0.0, 1.0);
        (1.0 - eff_hit).clamp(0.0, 1.0)
    }

    /// Computes aging-adjusted effective priority for a decode candidate so lower-priority or
    /// deferred requests make bounded progress once `waiting_ms >= fairness_aging_ms`.
    #[inline]
    pub fn effective_priority(&self, cand: &DecodeCandidate) -> u32 {
        if self.cfg.fairness_aging_ms == 0 || self.cfg.fairness_aging_boost_per_step == 0 {
            return cand.priority;
        }
        let intervals = cand.waiting_ms / self.cfg.fairness_aging_ms;
        let boost = (intervals.min(u32::MAX as u64) as u32).saturating_mul(self.cfg.fairness_aging_boost_per_step);
        cand.priority.saturating_add(boost)
    }

    /// Configured full-residency decode sequence capacity (`max_resident_seqs`, defaulting to
    /// `hard_max_batch`, clamped to `>= 1`).
    pub fn max_resident_seqs(&self) -> usize {
        self.cfg.max_resident_seqs.unwrap_or(self.cfg.hard_max_batch).max(1)
    }

    /// Returns `true` when `residency_ratio` is known (`Some(r)`) and `r >= 0.95`, unlocking
    /// full configured decode capacity. Unknown (`None`) residency NEVER unlocks full capacity.
    pub fn is_full_residency_unlocked(&self, residency_ratio: Option<f64>) -> bool {
        residency_ratio.is_some_and(|r| r.clamp(0.0, 1.0) >= FULL_RESIDENCY_UNLOCK_THRESHOLD)
    }

    /// Computes safe `B_max_offload` (`1..=hard_max_batch` under offload, or full
    /// `max_resident_seqs` when `residency_ratio` is `Some(r)` with `r >= 0.95`) given live
    /// `residency_ratio` (`None` when unknown, e.g. omitted `BytePool::max_bytes`) and
    /// pairwise routing `correlation` (`0.0` for unrelated requests, `shared_prefix_correlation`
    /// for shared-codebase subagents).
    ///
    /// - Dense models (`is_dense() == true`) bypass MoE avalanche gating directly regardless of
    ///   `residency_ratio`.
    /// - MoE models with unknown (`None`) residency stay conservatively gated at `1` instead of
    ///   assuming `r == 1.0`.
    pub fn compute_b_max_offload(&self, residency_ratio: Option<f64>, correlation: f64) -> usize {
        let Some(r) = residency_ratio.map(|v| v.clamp(0.0, 1.0)) else {
            return if self.is_dense() { self.cfg.hard_max_batch.max(1) } else { 1 };
        };
        if r >= FULL_RESIDENCY_UNLOCK_THRESHOLD {
            return self.max_resident_seqs();
        }
        let hard_max = self.cfg.hard_max_batch.max(1);
        if self.is_dense() {
            return hard_max;
        }
        let mut best = 1usize;
        for b in 2..=hard_max {
            let uniq = self.expected_unique_experts(b, correlation);
            let miss = self.expected_miss_rate(uniq, r);
            if miss <= self.cfg.max_expected_miss_rate {
                best = b;
            } else {
                break;
            }
        }
        best
    }

    /// Selects a decode batch from `candidates` while preventing MoE expert-union avalanche:
    /// 0. At known full VRAM residency (`Some(r >= 0.95)`), unlocks full `max_resident_seqs`
    ///    capacity immediately without offload gating.
    /// 1. Under offload (`None` or `Some(r < prefer_speculative_below_residency)`), prioritizes
    ///    a single-session lossless speculative round (`speculative_draft_tokens > 1`) on MoE
    ///    models (bypassed for dense models via `is_dense()`).
    /// 2. Ranks candidates by waiting-time aging-adjusted [`Self::effective_priority`] so
    ///    lower-priority waiting requests cannot starve indefinitely.
    /// 3. Prefers co-batching subagents that share a long prefix (`>= threshold`) with the
    ///    primary session up to the dynamically computed `B_max_offload`.
    /// 4. Defers unrelated extra requests cleanly instead of blowing out the LRU working set.
    pub fn select_decode_batch<F>(
        &self,
        candidates: &[DecodeCandidate],
        residency_ratio: Option<f64>,
        shared_prefix_fn: F,
    ) -> DecodeBatchDecision
    where
        F: Fn(&str, &str) -> usize,
    {
        if candidates.is_empty() {
            return DecodeBatchDecision {
                selected_sessions: Vec::new(),
                deferred_sessions: Vec::new(),
                b_max_offload: self.compute_b_max_offload(residency_ratio, 0.0),
                prefer_speculative_round: false,
                estimated_unique_experts_per_layer: 0.0,
                estimated_miss_rate: 0.0,
            };
        }

        let mut ranked: Vec<&DecodeCandidate> = candidates.iter().collect();
        ranked.sort_by(|a, b| {
            self.effective_priority(b)
                .cmp(&self.effective_priority(a))
                .then_with(|| b.speculative_draft_tokens.cmp(&a.speculative_draft_tokens))
                .then_with(|| b.waiting_ms.cmp(&a.waiting_ms))
                .then_with(|| a.session_id.cmp(&b.session_id))
        });

        // Known full VRAM residency (>= 95%): automatically unlock full resident decode capacity!
        if let Some(r) = residency_ratio.map(|v| v.clamp(0.0, 1.0)).filter(|&v| v >= FULL_RESIDENCY_UNLOCK_THRESHOLD) {
            let full_cap = self.max_resident_seqs();
            let selected: Vec<SessionId> = ranked.iter().take(full_cap).map(|c| c.session_id.clone()).collect();
            let deferred: Vec<SessionId> = ranked.iter().skip(full_cap).map(|c| c.session_id.clone()).collect();
            let uniq = self.expected_unique_experts(selected.len(), 0.0);
            let miss = self.expected_miss_rate(uniq, r);
            return DecodeBatchDecision {
                selected_sessions: selected,
                deferred_sessions: deferred,
                b_max_offload: full_cap,
                prefer_speculative_round: false,
                estimated_unique_experts_per_layer: uniq,
                estimated_miss_rate: miss,
            };
        }

        let r_eff = residency_ratio.map_or(0.0, |v| v.clamp(0.0, 1.0));
        let primary = ranked[0];
        let rest = &ranked[1..];

        // Priority 1: Under MoE offload, single-session lossless speculative steps beat mixing unrelated requests.
        if !self.is_dense()
            && r_eff < self.cfg.prefer_speculative_below_residency
            && primary.speculative_draft_tokens > 1
        {
            let uniq = self.expected_unique_experts(primary.speculative_draft_tokens, self.cfg.speculative_correlation);
            let miss = self.expected_miss_rate(uniq, r_eff);
            return DecodeBatchDecision {
                selected_sessions: vec![primary.session_id.clone()],
                deferred_sessions: rest.iter().map(|c| c.session_id.clone()).collect(),
                b_max_offload: 1,
                prefer_speculative_round: true,
                estimated_unique_experts_per_layer: uniq,
                estimated_miss_rate: miss,
            };
        }

        // Priority 2: Sort remaining candidates by shared-prefix affinity with `primary`.
        let mut scored_rest: Vec<(usize, &DecodeCandidate)> =
            rest.iter().map(|&c| (shared_prefix_fn(&primary.session_id, &c.session_id), c)).collect();
        scored_rest.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| self.effective_priority(b.1).cmp(&self.effective_priority(a.1)))
                .then_with(|| b.1.waiting_ms.cmp(&a.1.waiting_ms))
                .then_with(|| a.1.session_id.cmp(&b.1.session_id))
        });

        let mut selected = vec![primary.session_id.clone()];
        let mut deferred = Vec::new();
        let mut sum_corr = 0.0f64;

        let max_corr_avail =
            if scored_rest.first().is_some_and(|(shared, _)| *shared >= self.cfg.shared_prefix_threshold_tokens) {
                self.cfg.shared_prefix_correlation
            } else {
                0.0
            };
        let b_max_offload = self.compute_b_max_offload(residency_ratio, max_corr_avail);

        for (shared_tokens, cand) in scored_rest {
            let pair_corr = if shared_tokens >= self.cfg.shared_prefix_threshold_tokens {
                self.cfg.shared_prefix_correlation
            } else {
                0.0
            };
            let next_b = selected.len() + 1;
            let avg_corr = (sum_corr + pair_corr) / (next_b - 1) as f64;
            let limit_for_corr = self.compute_b_max_offload(residency_ratio, avg_corr);

            if next_b <= limit_for_corr && next_b <= self.cfg.hard_max_batch.max(1) {
                selected.push(cand.session_id.clone());
                sum_corr += pair_corr;
            } else {
                deferred.push(cand.session_id.clone());
            }
        }

        let final_corr = if selected.len() <= 1 { 0.0 } else { sum_corr / (selected.len() - 1) as f64 };
        let uniq = self.expected_unique_experts(selected.len(), final_corr);
        let miss = self.expected_miss_rate(uniq, r_eff);

        DecodeBatchDecision {
            selected_sessions: selected,
            deferred_sessions: deferred,
            b_max_offload,
            prefer_speculative_round: false,
            estimated_unique_experts_per_layer: uniq,
            estimated_miss_rate: miss,
        }
    }
}

// ---------------------------------------------------------------------------
// 2K-4K Chunked Prefill Time-Slicer (Zero Multi-Second Decode Freeze Stalls)
// ---------------------------------------------------------------------------

/// Configuration for [`PrefillTimeSlicer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillSlicerConfig {
    /// Minimum prefill chunk size in tokens (default `2048` = 2K).
    pub min_chunk_tokens: usize,
    /// Maximum prefill chunk size in tokens (default `4096` = 4K).
    pub max_chunk_tokens: usize,
    /// Number of active decode steps interleaved after every prefill chunk (default `2`).
    pub decode_steps_per_prefill_chunk: usize,
    /// Target maximum duration per prefill chunk in milliseconds when active decode is present
    /// (default `1800.0` ms -> picks 2K chunk at ~1.25K tok/s so active decode never stalls!).
    pub target_chunk_ms_with_decode: f64,
    /// Estimated prefill throughput in tokens/sec (default `1250.0` tok/s).
    pub estimated_prefill_tok_per_sec: f64,
    /// Maximum uncached token tail routed to [`PrefillMode::SparseHybrid`] instead of
    /// [`PrefillMode::ChunkedStreaming`] (default `128`).
    pub prefill_hybrid_max_tokens: usize,
    /// Consecutive active decode steps required before a [`RequestPriority::Background`]
    /// prefill chunk may run while decode is active (`0` = background yields completely while
    /// decode is active unless caller explicitly grants budget; default `16`).
    pub background_decode_budget_steps: usize,
}

impl Default for PrefillSlicerConfig {
    fn default() -> Self {
        Self {
            min_chunk_tokens: 2048,
            max_chunk_tokens: 4096,
            decode_steps_per_prefill_chunk: 2,
            target_chunk_ms_with_decode: 1800.0,
            estimated_prefill_tok_per_sec: 1250.0,
            prefill_hybrid_max_tokens: DEFAULT_PREFILL_HYBRID_MAX_TOKENS,
            background_decode_budget_steps: DEFAULT_BACKGROUND_DECODE_BUDGET_STEPS,
        }
    }
}

impl PrefillSlicerConfig {
    /// Clamps `min_chunk_tokens` and `max_chunk_tokens` to fit within `max_total_tokens`
    /// (e.g. `proto.total_tokens.max`) so a single prefill chunk never forces multiple
    /// uninterruptible backend sub-chunks.
    pub fn clamp_chunk_bounds(&mut self, max_total_tokens: usize) {
        let cap = max_total_tokens.max(1);
        self.max_chunk_tokens = self.max_chunk_tokens.min(cap).max(1);
        self.min_chunk_tokens = self.min_chunk_tokens.min(self.max_chunk_tokens).max(1);
    }

    /// Derives [`PrefillSlicerConfig`] from a verified [`Protocol`], clamping chunk bounds to
    /// `proto.total_tokens.max` when declared.
    pub fn from_protocol(proto: &Protocol) -> Self {
        let mut cfg = Self::default();
        if let Some(tt) = &proto.total_tokens {
            cfg.clamp_chunk_bounds(tt.max as usize);
        }
        cfg
    }

    /// Derives [`PrefillSlicerConfig`] from a verified [`Protocol`] and optional `machine.toml`,
    /// clamping chunk bounds to `proto.total_tokens.max` and calibrating
    /// `prefill_hybrid_max_tokens` from [`CalibRole::PrefillCpuThreshold`] when present.
    pub fn from_protocol_with_machine(proto: &Protocol, machine: Option<&MachineConfig>) -> Self {
        let mut cfg = Self::from_protocol(proto);
        if let Some(m) = machine {
            let calib_val = proto
                .calib_name(CalibRole::PrefillCpuThreshold)
                .and_then(|name| m.calib.get(name))
                .or_else(|| m.calib_roles.get(&CalibRole::PrefillCpuThreshold))
                .or_else(|| m.calib.get(CalibRole::PrefillCpuThreshold.machine_key()))
                .copied();
            if let Some(v) = calib_val.and_then(|c| c.as_u64()) {
                cfg.prefill_hybrid_max_tokens = v as usize;
            }
        }
        cfg
    }

    /// Derives [`PrefillSlicerConfig`] from a verified [`Protocol`] and an already-resolved
    /// calibration map (e.g. `MachineConfig::resolve_calib`), clamping chunk bounds to
    /// `proto.total_tokens.max` and applying [`CalibRole::PrefillCpuThreshold`] when present.
    pub fn from_protocol_with_calib(proto: &Protocol, resolved_calib: &BTreeMap<String, ConstValue>) -> Self {
        let mut cfg = Self::from_protocol(proto);
        if let Some(name) = proto.calib_name(CalibRole::PrefillCpuThreshold) {
            if let Some(v) = resolved_calib.get(name).and_then(|c| c.as_u64()) {
                cfg.prefill_hybrid_max_tokens = v as usize;
            }
        }
        cfg
    }

    /// Classifies an uncached prompt tail of `uncached_tokens` into the two-speed execution
    /// mode (`<= prefill_hybrid_max_tokens` => [`PrefillMode::SparseHybrid`], else
    /// [`PrefillMode::ChunkedStreaming`]).
    pub fn classify_prefill_mode(&self, uncached_tokens: usize) -> PrefillMode {
        if uncached_tokens <= self.prefill_hybrid_max_tokens {
            PrefillMode::SparseHybrid
        } else {
            PrefillMode::ChunkedStreaming
        }
    }
}

/// Pending prompt-ingestion job managed by [`PrefillTimeSlicer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillJob {
    pub session_id: SessionId,
    pub total_tokens: usize,
    pub completed_tokens: usize,
    pub priority: u32,
    pub request_priority: RequestPriority,
}

impl PrefillJob {
    /// Creates a [`RequestPriority::Foreground`] prefill job.
    pub fn new(session_id: impl Into<SessionId>, total_tokens: usize, priority: u32) -> Self {
        Self::with_request_priority(session_id, total_tokens, priority, RequestPriority::Foreground)
    }

    /// Creates a prefill job with an explicit [`RequestPriority`] (`Foreground` or `Background`).
    pub fn with_request_priority(
        session_id: impl Into<SessionId>,
        total_tokens: usize,
        priority: u32,
        request_priority: RequestPriority,
    ) -> Self {
        Self { session_id: session_id.into(), total_tokens, completed_tokens: 0, priority, request_priority }
    }

    /// Convenience constructor for a [`RequestPriority::Background`] prefill job.
    pub fn background(session_id: impl Into<SessionId>, total_tokens: usize, priority: u32) -> Self {
        Self::with_request_priority(session_id, total_tokens, priority, RequestPriority::Background)
    }

    pub fn remaining_tokens(&self) -> usize {
        self.total_tokens.saturating_sub(self.completed_tokens)
    }

    pub fn is_done(&self) -> bool {
        self.completed_tokens >= self.total_tokens
    }
}

/// Single prefill slice emitted by [`PrefillTimeSlicer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillChunkPlan {
    pub session_id: SessionId,
    pub token_offset: usize,
    pub chunk_tokens: usize,
    pub remaining_after: usize,
    pub is_final_chunk: bool,
    pub mode: PrefillMode,
    pub request_priority: RequestPriority,
}

/// One time-sliced execution step (strictly either a pure decode step OR a bounded prefill chunk;
/// never a mixed batch).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduledStep {
    Decode { active_sessions: Vec<SessionId> },
    Prefill(PrefillChunkPlan),
}

/// Deterministic two-speed chunked prefill time-slicer interleaving prompt ingestion with active
/// decode steps to eliminate multi-second prefill-freeze stalls (strict phase separation, no mixed batch).
#[derive(Debug, Clone)]
pub struct PrefillTimeSlicer {
    cfg: PrefillSlicerConfig,
    jobs: Vec<PrefillJob>,
    decode_steps_remaining_before_prefill: usize,
    consecutive_decode_steps: usize,
}

impl PrefillTimeSlicer {
    pub fn new(cfg: PrefillSlicerConfig) -> Self {
        Self { cfg, jobs: Vec::new(), decode_steps_remaining_before_prefill: 0, consecutive_decode_steps: 0 }
    }

    pub fn config(&self) -> &PrefillSlicerConfig {
        &self.cfg
    }

    pub fn pending_jobs(&self) -> &[PrefillJob] {
        &self.jobs
    }

    /// Number of consecutive active decode steps elapsed since the last prefill chunk.
    pub fn consecutive_decode_steps(&self) -> usize {
        self.consecutive_decode_steps
    }

    /// Remaining active decode steps required before a [`RequestPriority::Background`] prefill
    /// chunk is automatically granted a slice (`None` when `background_decode_budget_steps == 0`).
    pub fn decode_steps_until_background_budget(&self) -> Option<usize> {
        let budget = self.cfg.background_decode_budget_steps;
        if budget == 0 {
            None
        } else {
            Some(budget.saturating_sub(self.consecutive_decode_steps))
        }
    }

    /// Returns `true` when the configured `background_decode_budget_steps` stride has been met.
    pub fn background_budget_ready(&self) -> bool {
        self.cfg.background_decode_budget_steps > 0
            && self.consecutive_decode_steps >= self.cfg.background_decode_budget_steps
    }

    /// Updates `estimated_prefill_tok_per_sec` with an exponential moving average (`alpha = 0.25`)
    /// from an observed completed prefill chunk so adaptive chunk sizing tracks live hardware speed.
    pub fn observe_prefill_throughput(&mut self, tokens: usize, elapsed_ms: f64) {
        if tokens == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let sample = (tokens as f64) / (elapsed_ms / 1000.0);
        if !sample.is_finite() || sample <= 0.0 {
            return;
        }
        if self.cfg.estimated_prefill_tok_per_sec > 0.0 && self.cfg.estimated_prefill_tok_per_sec.is_finite() {
            self.cfg.estimated_prefill_tok_per_sec = 0.75 * self.cfg.estimated_prefill_tok_per_sec + 0.25 * sample;
        } else {
            self.cfg.estimated_prefill_tok_per_sec = sample;
        }
    }

    /// Classifies an uncached prompt tail of `uncached_tokens` into [`PrefillMode::SparseHybrid`]
    /// (`<= prefill_hybrid_max_tokens`) or [`PrefillMode::ChunkedStreaming`]
    /// (`> prefill_hybrid_max_tokens`).
    pub fn classify_prefill_mode(&self, uncached_tokens: usize) -> PrefillMode {
        self.cfg.classify_prefill_mode(uncached_tokens)
    }

    pub fn enqueue_prefill(&mut self, job: PrefillJob) {
        if job.is_done() {
            return;
        }
        self.jobs.retain(|j| j.session_id != job.session_id);
        self.jobs.push(job);
    }

    pub fn cancel_prefill(&mut self, session_id: &str) -> bool {
        let before = self.jobs.len();
        self.jobs.retain(|j| j.session_id != session_id);
        self.jobs.len() < before
    }

    /// Computes the chunk size in tokens (strictly within `[min_chunk_tokens, max_chunk_tokens]`,
    /// aligned to 256 tokens when adaptive and `max_chunk_tokens >= 256`).
    pub fn chunk_tokens(&self, has_active_decode: bool) -> usize {
        let lo = self.cfg.min_chunk_tokens.max(1);
        let hi = self.cfg.max_chunk_tokens.max(lo);
        if !has_active_decode {
            return hi;
        }
        if self.cfg.estimated_prefill_tok_per_sec <= 0.0 || self.cfg.target_chunk_ms_with_decode <= 0.0 {
            return lo;
        }
        let target =
            ((self.cfg.target_chunk_ms_with_decode / 1000.0) * self.cfg.estimated_prefill_tok_per_sec).floor() as usize;
        let aligned = if hi >= 256 { (target / 256) * 256 } else { target };
        aligned.clamp(lo, hi)
    }

    /// Returns whether a prefill chunk of `priority` is permitted right now:
    /// - When no decode is active (`!has_active_decode`), both `Foreground` and `Background`
    ///   prefill chunks are permitted immediately.
    /// - When decode is active and the mandatory inter-chunk decode slice has not elapsed,
    ///   neither class may prefill (prevents consecutive prefill stalls).
    /// - Once the decode slice has elapsed:
    ///   - `Foreground` is permitted (bounded time-sliced progress).
    ///   - `Background` yields unless `background_budget_permits` is `true` or
    ///     `background_decode_budget_steps > 0` has been satisfied.
    pub fn allow_prefill_chunk(
        &self,
        priority: RequestPriority,
        has_active_decode: bool,
        background_budget_permits: bool,
    ) -> bool {
        if !has_active_decode {
            return true;
        }
        if self.decode_steps_remaining_before_prefill > 0 {
            return false;
        }
        match priority {
            RequestPriority::Foreground => true,
            RequestPriority::Background => {
                background_budget_permits
                    || (self.cfg.background_decode_budget_steps > 0
                        && self.consecutive_decode_steps >= self.cfg.background_decode_budget_steps)
            }
        }
    }

    fn select_best_job_index(&self, target_priority: RequestPriority) -> Option<usize> {
        self.jobs
            .iter()
            .enumerate()
            .filter(|(_, j)| j.request_priority == target_priority)
            .max_by(|(i_a, a), (i_b, b)| a.priority.cmp(&b.priority).then_with(|| i_b.cmp(i_a)))
            .map(|(idx, _)| idx)
    }

    /// Priority-aware step scheduler respecting strict phase separation (NEVER mixed batch)
    /// and [`RequestPriority::Foreground`] vs [`RequestPriority::Background`]:
    /// - `Foreground` prefill jobs strictly outrank `Background` jobs and receive bounded
    ///   time-sliced chunks interleaved with active decode steps.
    /// - `Background` prefill jobs yield to active decode unless decode is idle (`empty`),
    ///   `background_budget_permits` is `true`, or `background_decode_budget_steps` is met.
    pub fn decide_with_priority(
        &mut self,
        active_decode_sessions: &[SessionId],
        background_budget_permits: bool,
    ) -> Option<ScheduledStep> {
        let has_decode = !active_decode_sessions.is_empty();
        if self.jobs.is_empty() {
            self.decode_steps_remaining_before_prefill = 0;
            if has_decode {
                self.consecutive_decode_steps = self.consecutive_decode_steps.saturating_add(1);
                return Some(ScheduledStep::Decode { active_sessions: active_decode_sessions.to_vec() });
            }
            self.consecutive_decode_steps = 0;
            return None;
        }

        // Interleave active decode steps between prefill chunks!
        if has_decode && self.decode_steps_remaining_before_prefill > 0 {
            self.decode_steps_remaining_before_prefill -= 1;
            self.consecutive_decode_steps = self.consecutive_decode_steps.saturating_add(1);
            return Some(ScheduledStep::Decode { active_sessions: active_decode_sessions.to_vec() });
        }

        // Foreground strictly outranks Background.
        let chosen_idx = if let Some(fg_idx) = self.select_best_job_index(RequestPriority::Foreground) {
            self.allow_prefill_chunk(RequestPriority::Foreground, has_decode, background_budget_permits)
                .then_some(fg_idx)
        } else {
            self.select_best_job_index(RequestPriority::Background).filter(|_| {
                self.allow_prefill_chunk(RequestPriority::Background, has_decode, background_budget_permits)
            })
        };

        let Some(best_idx) = chosen_idx else {
            // Background yielded while decode is active.
            if has_decode {
                self.consecutive_decode_steps = self.consecutive_decode_steps.saturating_add(1);
                return Some(ScheduledStep::Decode { active_sessions: active_decode_sessions.to_vec() });
            }
            return None;
        };

        let chunk_cap = self.chunk_tokens(has_decode);
        let job = &mut self.jobs[best_idx];
        let token_offset = job.completed_tokens;
        let take = job.remaining_tokens().min(chunk_cap);
        job.completed_tokens += take;
        let remaining_after = job.remaining_tokens();
        let is_final_chunk = remaining_after == 0;
        let session_id = job.session_id.clone();
        let request_priority = job.request_priority;
        let mode = self.cfg.classify_prefill_mode(take);

        if is_final_chunk {
            self.jobs.remove(best_idx);
        }
        self.consecutive_decode_steps = 0;
        if has_decode {
            self.decode_steps_remaining_before_prefill = self.cfg.decode_steps_per_prefill_chunk;
        }

        Some(ScheduledStep::Prefill(PrefillChunkPlan {
            session_id,
            token_offset,
            chunk_tokens: take,
            remaining_after,
            is_final_chunk,
            mode,
            request_priority,
        }))
    }

    /// Emits the next prefill chunk strictly for `session_id` (used by single-slot backends
    /// that execute one active request run-to-completion without cross-session preemption).
    pub fn next_chunk_for_session(&mut self, session_id: &str) -> Option<PrefillChunkPlan> {
        let idx = self.jobs.iter().position(|j| j.session_id == session_id)?;
        let chunk_cap = self.chunk_tokens(false);
        let job = &mut self.jobs[idx];
        let token_offset = job.completed_tokens;
        let take = job.remaining_tokens().min(chunk_cap);
        job.completed_tokens += take;
        let remaining_after = job.remaining_tokens();
        let is_final_chunk = remaining_after == 0;
        let sid = job.session_id.clone();
        let request_priority = job.request_priority;
        let mode = self.cfg.classify_prefill_mode(take);
        if is_final_chunk {
            self.jobs.remove(idx);
        }
        self.consecutive_decode_steps = 0;
        Some(PrefillChunkPlan {
            session_id: sid,
            token_offset,
            chunk_tokens: take,
            remaining_after,
            is_final_chunk,
            mode,
            request_priority,
        })
    }

    /// Emits the next interleaved execution step (`Decode` or bounded `Prefill`), delegating
    /// to [`Self::decide_with_priority`] with `background_budget_permits = false`.
    pub fn next_step(&mut self, active_decode_sessions: &[SessionId]) -> Option<ScheduledStep> {
        self.decide_with_priority(active_decode_sessions, false)
    }

    /// Pure deterministic planner returning the full interleaved schedule for a single `job`
    /// running alongside `active_decode_sessions`.
    ///
    /// Note: if `job` is [`RequestPriority::Background`] while decode is active and
    /// `background_decode_budget_steps == 0`, the background job yields indefinitely until
    /// decode becomes idle, so this returns a single `ScheduledStep::Decode` step.
    pub fn plan_interleaved_schedule(
        &self,
        job: &PrefillJob,
        active_decode_sessions: &[SessionId],
    ) -> Vec<ScheduledStep> {
        if job.request_priority.is_background()
            && !active_decode_sessions.is_empty()
            && self.cfg.background_decode_budget_steps == 0
        {
            return vec![ScheduledStep::Decode { active_sessions: active_decode_sessions.to_vec() }];
        }
        let mut sim = PrefillTimeSlicer::new(self.cfg);
        sim.enqueue_prefill(job.clone());
        let mut steps = Vec::new();
        while !sim.pending_jobs().is_empty() {
            if let Some(step) = sim.next_step(active_decode_sessions) {
                steps.push(step);
            } else {
                break;
            }
        }
        steps
    }
}
