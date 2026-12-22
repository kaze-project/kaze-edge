//! Central single-thread control-plane scheduler actor wiring `kaze-edge-pool`
//! (`SessionPoolManager`, `ConcurrencyGate`, `PrefillTimeSlicer`, `ElasticVmmLedger`)
//! to [`ServeBackend`].
//!
//! Design properties:
//! - Sole owner of `Arc<dyn ServeBackend>` so `SIGINT`/`SIGTERM` teardown deterministically
//!   drops GPU/VMM/worker resources before `ServeHandle::shutdown` returns.
//! - Zero `thread::sleep` head-of-line stalls: non-blocking `try_send` + bounded per-request
//!   outbound event queue isolates stalled SSE consumers to their own session and emits an
//!   explicit error on backpressure timeout (never `"stop"`/`"end_turn"`).
//! - Single-slot admission queue: when `max_resident_slots <= 1` and slot 1 is busy, arriving
//!   requests wait in a priority-ordered `waiting_queue` without shrinking `expert_cache`,
//!   evicting slot 1 on waiter cancel, or computing stale `cached_tokens`.
//! - Async background I/O worker (`kaze-edge-io`) offloads `ScheduleDramWriteThrough`,
//!   `SpillToNvme`, and `PromoteFromNvme` off the hot actor thread when
//!   `supports_device_state_demote == true`, keeping active decode responsive.
//! - Fail-closed VMM resync on any `execute_pool_actions` error via `query_vmm_active_bytes()`
//!   + `state_capacity_actions()` + `set_offload_policy()`.

use crate::backend::{
    BackendDescriptor, BatchDecodeItem, DecodeStepOutput, MediaAttachment, PhysicalLayoutOp, PrefillChunkRequest,
    SamplingRequest, ServeBackend, SessionControlOp, SessionTransferOp, StepTraceSink, TokenLogprob, VmmBackendOp,
};
use crate::parsers::{
    longest_suffix_matching_prefix, parse_assistant_output_with_schemas, ParsedAssistantOutput, ToolParamSchemas,
};
use crate::protocol::{
    build_multimodal_prefix_keys, describe_pool_action, describe_session_state, PoolStatusResponse, ServeStatsSnapshot,
    SessionStatusEntry, SpecDecodeStats, VmmStatusSnapshot, VramControlResponse,
};
use crate::{ServeConfig, ServeError};
use kaze_edge_manifest::ToolParser;
use kaze_edge_pool::{
    ConcurrencyGate, DecodeCandidate, FinishReason, OffloadPolicy, PoolAction, PrefillJob, PrefillTimeSlicer,
    PrefixKey, RequestPriority, ScheduledStep, SessionPhysicalBinding, SessionPoolManager, SessionState,
    VmmResizeAction,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

/// Upper bound on generated tokens per request accepted by the scheduler.
pub const MAX_TOKENS_LIMIT: usize = 1_048_576;

/// Bounded capacity of the HTTP-to-scheduler actor command channel (`sync_channel`).
pub const ACTOR_COMMAND_QUEUE_CAPACITY: usize = 256;

/// Default maximum time a session may remain backpressured (bounded SSE channel full) before
/// ONLY that session is aborted with an explicit backpressure error.
pub const DEFAULT_STREAM_BACKPRESSURE_TIMEOUT_MS: u64 = 5_000;

/// Maximum buffered events held per request in its non-blocking backpressure queue.
const MAX_PENDING_EVENTS_PER_REQUEST: usize = 512;

/// Maximum initial KV lookahead tokens reserved upfront at `activate_request`.
const MAX_INITIAL_DECODE_LOOKAHEAD_TOKENS: usize = 2048;

/// Streaming event pushed from the scheduler actor to an HTTP handler task.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Started {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Token {
        token_id: u32,
        text: String,
        logprob: Option<TokenLogprob>,
    },
    Done {
        finish_reason: FinishReason,
        stop_sequence: Option<String>,
        prompt_tokens: usize,
        completion_tokens: usize,
        /// Pre-parsed output when non-streaming single-pass parsing ran inside the actor.
        parsed: Option<ParsedAssistantOutput>,
        /// Per-request counters, present only when speculative decoding ran.
        spec_stats: Option<SpecDecodeStats>,
    },
    Error(String),
}

/// Generation submission sent from HTTP handlers to the scheduler actor.
pub struct GenerateCommand {
    pub session_id: String,
    pub prompt: String,
    pub prompt_tokens: Option<Vec<u32>>,
    /// Optional content-addressed multimodal [`PrefixKey`] sequence (1-to-1 with `prompt_tokens`).
    pub prompt_prefix_keys: Option<Vec<PrefixKey>>,
    /// Multimodal media attachments parsed from OpenAI `image_url` / Anthropic `image` blocks.
    pub media_attachments: Vec<MediaAttachment>,
    /// Requested max completion tokens (`None` = remaining model context up to `MAX_TOKENS_LIMIT`;
    /// `Some(0)` is rejected fail-closed with HTTP 400).
    pub max_tokens: Option<usize>,
    pub sampling: SamplingRequest,
    pub starts_in_think: bool,
    pub stop_sequences: Vec<String>,
    pub priority: RequestPriority,
    pub speculative_draft_tokens: usize,
    /// Declared tool parameter schemas for schema-aware XML parsing on non-streaming requests.
    pub tool_schemas: ToolParamSchemas,
    /// Suppresses tool-call parsing and `FinishReason::ToolCalls` upgrade (`tool_choice: "none"`).
    pub suppress_tool_parsing: bool,
    /// Optional request-scoped prefix for deterministic tool-call IDs (`call_{prefix}_{idx}`).
    pub tool_call_id_prefix: Option<String>,
    /// When `true`, parses `generated_text` once on finish and attaches it to [`StreamEvent::Done`].
    pub parse_output_on_finish: bool,
    pub cancel: Arc<AtomicBool>,
    /// Set by the actor if this request is aborted specifically due to SSE backpressure timeout
    /// so the HTTP handler/SSE adapter emits an explicit error instead of `"stop"`/`"end_turn"`.
    pub backpressure_timed_out: Arc<AtomicBool>,
    pub stream_tx: tokio_mpsc::Sender<StreamEvent>,
}

/// Control/data command sent to [`SchedulerHandle`].
pub enum ActorCommand {
    Generate { cmd: Box<GenerateCommand>, reply_tx: oneshot::Sender<Result<(), ServeError>> },
    CountTokens { prompt: String, reply_tx: oneshot::Sender<Result<usize, ServeError>> },
    Tokenize { prompt: String, reply_tx: oneshot::Sender<Result<Vec<u32>, ServeError>> },
    Detokenize { tokens: Vec<u32>, reply_tx: oneshot::Sender<Result<String, ServeError>> },
    Warm { session_id: String, reply_tx: oneshot::Sender<Result<Value, ServeError>> },
    Blur { session_id: String, reply_tx: oneshot::Sender<Result<Value, ServeError>> },
    VramResize { reserve_mib: u64, reply_tx: oneshot::Sender<Result<VramControlResponse, ServeError>> },
    Status { reply_tx: oneshot::Sender<PoolStatusResponse> },
    Shutdown,
}

/// Cloneable handle used by HTTP handlers to communicate with the scheduler actor.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::SyncSender<ActorCommand>,
    shutdown_flag: Arc<AtomicBool>,
    active_prefill_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    model_name: String,
}

impl SchedulerHandle {
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    fn send_cmd(&self, cmd: ActorCommand) -> Result<(), ServeError> {
        self.tx.try_send(cmd).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => ServeError::Capacity("scheduler command queue full".into()),
            mpsc::TrySendError::Disconnected(_) => ServeError::Backend("scheduler actor stopped".into()),
        })
    }

    fn call_sync<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<Result<T, ServeError>>) -> ActorCommand,
    ) -> Result<T, ServeError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_cmd(build(reply_tx))?;
        reply_rx.blocking_recv().map_err(|_| ServeError::Backend("scheduler actor dropped reply".into()))?
    }

    async fn call_async<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<Result<T, ServeError>>) -> ActorCommand,
    ) -> Result<T, ServeError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_cmd(build(reply_tx))?;
        reply_rx.await.map_err(|_| ServeError::Backend("scheduler actor dropped reply".into()))?
    }

    pub fn submit_generate(&self, cmd: GenerateCommand) -> Result<(), ServeError> {
        self.call_sync(|reply_tx| ActorCommand::Generate { cmd: Box::new(cmd), reply_tx })
    }

    pub async fn submit_generate_async(&self, cmd: GenerateCommand) -> Result<(), ServeError> {
        self.call_async(|reply_tx| ActorCommand::Generate { cmd: Box::new(cmd), reply_tx }).await
    }

    pub async fn count_tokens_async(&self, prompt: String) -> Result<usize, ServeError> {
        self.call_async(|reply_tx| ActorCommand::CountTokens { prompt, reply_tx }).await
    }

    pub async fn tokenize_async(&self, prompt: String) -> Result<Vec<u32>, ServeError> {
        self.call_async(|reply_tx| ActorCommand::Tokenize { prompt, reply_tx }).await
    }

    pub async fn detokenize_async(&self, tokens: Vec<u32>) -> Result<String, ServeError> {
        self.call_async(|reply_tx| ActorCommand::Detokenize { tokens, reply_tx }).await
    }

    pub fn kv_warm(&self, session_id: String) -> Result<Value, ServeError> {
        self.call_sync(|reply_tx| ActorCommand::Warm { session_id, reply_tx })
    }

    pub async fn kv_warm_async(&self, session_id: String) -> Result<Value, ServeError> {
        self.call_async(|reply_tx| ActorCommand::Warm { session_id, reply_tx }).await
    }

    pub fn kv_blur(&self, session_id: String) -> Result<Value, ServeError> {
        self.call_sync(|reply_tx| ActorCommand::Blur { session_id, reply_tx })
    }

    pub async fn kv_blur_async(&self, session_id: String) -> Result<Value, ServeError> {
        self.call_async(|reply_tx| ActorCommand::Blur { session_id, reply_tx }).await
    }

    pub fn vram_reserve(&self, reserve_mib: u64) -> Result<VramControlResponse, ServeError> {
        self.call_sync(|reply_tx| ActorCommand::VramResize { reserve_mib, reply_tx })
    }

    pub async fn vram_reserve_async(&self, reserve_mib: u64) -> Result<VramControlResponse, ServeError> {
        self.call_async(|reply_tx| ActorCommand::VramResize { reserve_mib, reply_tx }).await
    }

    pub fn pool_status(&self) -> Result<PoolStatusResponse, ServeError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_cmd(ActorCommand::Status { reply_tx })?;
        reply_rx.blocking_recv().map_err(|_| ServeError::Backend("scheduler actor dropped reply".into()))
    }

    pub async fn pool_status_async(&self) -> Result<PoolStatusResponse, ServeError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_cmd(ActorCommand::Status { reply_tx })?;
        reply_rx.await.map_err(|_| ServeError::Backend("scheduler actor dropped reply".into()))
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        if let Ok(guard) = self.active_prefill_cancel.lock() {
            if let Some(ref cancel) = *guard {
                cancel.store(true, Ordering::Release);
            }
        }
        let _ = self.tx.try_send(ActorCommand::Shutdown);
    }
}

struct ValidatedGenerateRequest {
    session_id: String,
    tokens: Vec<u32>,
    prefix_keys: Vec<PrefixKey>,
    media_attachments: Vec<MediaAttachment>,
    max_tokens: usize,
    sampling: SamplingRequest,
    starts_in_think: bool,
    stop_sequences: Vec<String>,
    priority: RequestPriority,
    speculative_draft_tokens: usize,
    tool_schemas: ToolParamSchemas,
    suppress_tool_parsing: bool,
    tool_call_id_prefix: Option<String>,
    parse_output_on_finish: bool,
    arrival_seq: u64,
    cancel: Arc<AtomicBool>,
    backpressure_timed_out: Arc<AtomicBool>,
    stream_tx: tokio_mpsc::Sender<StreamEvent>,
}

struct InFlightRequest {
    session_id: String,
    tokens: Vec<u32>,
    prefix_keys: Vec<PrefixKey>,
    media_attachments: Vec<MediaAttachment>,
    unmatched_start: usize,
    max_tokens: usize,
    sampling: SamplingRequest,
    starts_in_think: bool,
    stop_sequences: Vec<String>,
    /// Un-emitted trailing text that may still complete a multi-token stop sequence.
    stop_pending: String,
    priority: RequestPriority,
    speculative_draft_tokens: usize,
    tool_schemas: ToolParamSchemas,
    suppress_tool_parsing: bool,
    tool_call_id_prefix: Option<String>,
    parse_output_on_finish: bool,
    decode_steps_done: usize,
    spec_stats: Option<SpecDecodeStats>,
    generated_text: String,
    ready_at: Instant,
    /// `true` while an async `PromoteFromNvme` job is still restoring this session's state,
    /// deferring post-promote `reusable_prefix_len` checks, `Started`, and `slicer.enqueue_prefill`.
    awaiting_promote: bool,
    cancel: Arc<AtomicBool>,
    backpressure_timed_out: Arc<AtomicBool>,
    stream_tx: tokio_mpsc::Sender<StreamEvent>,
    /// Non-blocking outbound event queue for brief channel fullness without blocking the actor.
    pending_events: VecDeque<StreamEvent>,
    /// Instant when `pending_events` first became non-empty (drives per-session timeout).
    backpressure_since: Option<Instant>,
}

impl InFlightRequest {
    fn is_backpressured(&self) -> bool {
        !self.pending_events.is_empty()
    }
}

struct DrainingClient {
    stream_tx: tokio_mpsc::Sender<StreamEvent>,
    cancel: Arc<AtomicBool>,
    backpressure_timed_out: Arc<AtomicBool>,
    pending_events: VecDeque<StreamEvent>,
    backpressure_since: Instant,
}

enum SendOutcome {
    Delivered,
    Buffered,
    Overflow,
    Closed,
}

fn is_terminal_stream_event(ev: &StreamEvent) -> bool {
    matches!(ev, StreamEvent::Done { .. } | StreamEvent::Error(_))
}

fn enqueue_stream_event(
    pending_events: &mut VecDeque<StreamEvent>,
    backpressure_since: &mut Option<Instant>,
    tx: &tokio_mpsc::Sender<StreamEvent>,
    ev: StreamEvent,
) -> SendOutcome {
    if pending_events.is_empty() {
        match tx.try_send(ev) {
            Ok(()) => SendOutcome::Delivered,
            Err(tokio_mpsc::error::TrySendError::Closed(_)) => SendOutcome::Closed,
            Err(tokio_mpsc::error::TrySendError::Full(returned)) => {
                pending_events.push_back(returned);
                *backpressure_since = Some(Instant::now());
                SendOutcome::Buffered
            }
        }
    } else if tx.is_closed() {
        SendOutcome::Closed
    } else {
        if !is_terminal_stream_event(&ev) && pending_events.len() >= MAX_PENDING_EVENTS_PER_REQUEST {
            return SendOutcome::Overflow;
        }
        pending_events.push_back(ev);
        if backpressure_since.is_none() {
            *backpressure_since = Some(Instant::now());
        }
        SendOutcome::Buffered
    }
}

fn drain_event_queue(
    pending_events: &mut VecDeque<StreamEvent>,
    backpressure_since: &mut Option<Instant>,
    tx: &tokio_mpsc::Sender<StreamEvent>,
) -> bool {
    while let Some(ev) = pending_events.pop_front() {
        match tx.try_send(ev) {
            Ok(()) => {}
            Err(tokio_mpsc::error::TrySendError::Closed(_)) => {
                pending_events.clear();
                *backpressure_since = None;
                return false;
            }
            Err(tokio_mpsc::error::TrySendError::Full(returned)) => {
                pending_events.push_front(returned);
                return true;
            }
        }
    }
    *backpressure_since = None;
    true
}

// ---------------------------------------------------------------------------
// Async Background I/O Worker (Write-Through / NVMe Spill & Restore)
// ---------------------------------------------------------------------------

enum IoJob {
    WriteThrough {
        session_id: String,
        kv_bytes: u64,
        gdn_bytes: u64,
        binding: Option<SessionPhysicalBinding>,
    },
    SpillToNvme {
        session_id: String,
        path: String,
        total_bytes: u64,
        binding: Option<SessionPhysicalBinding>,
    },
    PromoteFromNvme {
        session_id: String,
        promote_gen: u64,
        path: String,
        total_bytes: u64,
        binding: Option<SessionPhysicalBinding>,
        then_promote_dram: Option<(u64, u64)>,
    },
    ReleaseSession {
        session_id: String,
    },
}

enum IoCompletion {
    WriteThrough {
        session_id: String,
        result: Result<(), ServeError>,
    },
    Spill {
        session_id: String,
        result: Result<u64, ServeError>,
    },
    Promote {
        session_id: String,
        promote_gen: u64,
        then_promote_dram: Option<(u64, u64)>,
        result: Result<(), ServeError>,
    },
    Release {
        session_id: String,
    },
}

struct AsyncIoWorker {
    tx: Option<mpsc::Sender<IoJob>>,
    done_rx: mpsc::Receiver<IoCompletion>,
    join: Option<JoinHandle<()>>,
}

impl AsyncIoWorker {
    fn spawn(backend: Arc<dyn ServeBackend>) -> Result<Self, ServeError> {
        let (job_tx, job_rx) = mpsc::channel::<IoJob>();
        let (done_tx, done_rx) = mpsc::channel::<IoCompletion>();
        let join = thread::Builder::new()
            .name("kaze-edge-io".to_string())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    match job {
                        IoJob::WriteThrough { session_id, kv_bytes, gdn_bytes, binding } => {
                            let result = backend
                                .transfer_session(SessionTransferOp::WriteThroughDram {
                                    session_id: &session_id,
                                    kv_bytes,
                                    gdn_bytes,
                                    binding: binding.as_ref(),
                                })
                                .map(|_| ());
                            let _ = done_tx.send(IoCompletion::WriteThrough { session_id, result });
                        }
                        IoJob::SpillToNvme { session_id, path, total_bytes, binding } => {
                            let result = backend.transfer_session(SessionTransferOp::SpillToNvme {
                                session_id: &session_id,
                                path: Path::new(&path),
                                total_bytes,
                                binding: binding.as_ref(),
                            });
                            let _ = done_tx.send(IoCompletion::Spill { session_id, result });
                        }
                        IoJob::PromoteFromNvme {
                            session_id,
                            promote_gen,
                            path,
                            total_bytes,
                            binding,
                            then_promote_dram,
                        } => {
                            // Perform ONLY blocking NVMe -> DRAM restore on the background I/O thread;
                            // `BindSession` + `PromoteToVram` execute back on the scheduler actor thread
                            // using a fresh live `SessionPhysicalBinding` (never a stale pre-I/O copy).
                            let res = backend
                                .transfer_session(SessionTransferOp::RestoreFromNvme {
                                    session_id: &session_id,
                                    path: Path::new(&path),
                                    total_bytes,
                                    binding: binding.as_ref(),
                                })
                                .map(|_| ());
                            let _ = done_tx.send(IoCompletion::Promote {
                                session_id,
                                promote_gen,
                                then_promote_dram,
                                result: res,
                            });
                        }
                        IoJob::ReleaseSession { session_id } => {
                            let _ = backend.session_control(SessionControlOp::Release { session_id: &session_id });
                            let _ = done_tx.send(IoCompletion::Release { session_id });
                        }
                    }
                }
            })
            .map_err(|e| ServeError::Io(e.to_string()))?;
        Ok(Self { tx: Some(job_tx), done_rx, join: Some(join) })
    }

    fn shutdown_and_join(&mut self) {
        self.tx.take();
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

#[derive(Default)]
struct ActionExecReport {
    cow_heritage: BTreeMap<String, Vec<(u32, u32)>>,
    had_compaction: bool,
    mutated_backend: bool,
}

fn remap_cow_pairs(pairs: &mut [(u32, u32)], moves: &[(u32, u32)]) {
    for &(mv_src, mv_dst) in moves {
        for (c_src, c_dst) in pairs.iter_mut() {
            if *c_src == mv_src {
                *c_src = mv_dst;
            }
            if *c_dst == mv_src {
                *c_dst = mv_dst;
            }
        }
    }
}

struct SchedulerActor {
    backend: Arc<dyn ServeBackend>,
    desc: BackendDescriptor,
    pool: SessionPoolManager,
    gate: ConcurrencyGate,
    slicer: PrefillTimeSlicer,
    current_offload_policy: OffloadPolicy,
    tick_interval: Duration,
    last_tick_at: Instant,
    stream_backpressure_timeout: Duration,
    started_at: Instant,
    prefill_reqs: BTreeMap<String, InFlightRequest>,
    decode_reqs: BTreeMap<String, InFlightRequest>,
    /// Single-slot deferred admission queue preserving priority + FIFO arrival order.
    waiting_queue: Vec<ValidatedGenerateRequest>,
    next_arrival_seq: u64,
    /// Finished requests with remaining buffered outbound events still draining non-blockingly.
    draining_clients: Vec<DrainingClient>,
    pinned_active_session: Option<String>,
    /// Lazy background I/O thread for write-through and NVMe spill/restore.
    io_worker: Option<AsyncIoWorker>,
    pending_io_counts: BTreeMap<String, usize>,
    pending_promote_counts: BTreeMap<String, usize>,
    sessions_awaiting_promote: BTreeSet<String>,
    next_promote_gen: u64,
    pending_promote_gens: BTreeMap<String, u64>,
    stats: ServeStatsSnapshot,
    trace_sink: Option<Arc<dyn StepTraceSink>>,
    active_prefill_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    shutdown_flag: Arc<AtomicBool>,
    shutdown: bool,
}

fn effective_max_slots(pool_slots: usize, cap_slots: usize) -> usize {
    match (pool_slots, cap_slots) {
        (0, usize::MAX) => usize::MAX,
        (0, c) => c.max(1),
        (p, usize::MAX) => p,
        (p, c) => p.min(c.max(1)),
    }
}

/// Spawns the central scheduler actor thread and returns `(handle, join_handle)`.
///
/// The actor takes sole ownership of `backend` so dropping the actor on shutdown
/// deterministically tears down GPU/VMM/worker resources.
pub fn spawn_scheduler_actor(
    cfg: &ServeConfig,
    backend: Arc<dyn ServeBackend>,
) -> Result<(SchedulerHandle, JoinHandle<()>), ServeError> {
    let desc = backend.descriptor();
    let caps = desc.capabilities;
    let mut lifecycle_cfg = cfg.lifecycle_config.clone();
    lifecycle_cfg.supports_device_state_demote &= caps.supports_device_state_demote;
    if caps.max_resident_slots < usize::MAX {
        let cap_slots = caps.max_resident_slots.max(1);
        if lifecycle_cfg.max_resident_slots == 0 {
            lifecycle_cfg.max_resident_slots = cap_slots;
        } else {
            lifecycle_cfg.max_resident_slots = lifecycle_cfg.max_resident_slots.min(cap_slots);
        }
    }
    let pool = SessionPoolManager::new(cfg.vmm_config.clone(), lifecycle_cfg)?;

    let mut gate_cfg = cfg.gate_config;
    if cfg.max_concurrent_offload > 0 {
        gate_cfg.hard_max_batch = gate_cfg.hard_max_batch.min(cfg.max_concurrent_offload);
    }
    let eff_slots = effective_max_slots(pool.max_resident_slots(), caps.max_resident_slots);
    if eff_slots < usize::MAX {
        gate_cfg.hard_max_batch = gate_cfg.hard_max_batch.min(eff_slots.max(1));
    }
    let gate = ConcurrencyGate::new(gate_cfg);
    let slicer = PrefillTimeSlicer::new(cfg.prefill_slicer_config);
    let model_name = desc.model_name.clone();
    let tick_interval = Duration::from_millis(cfg.tick_interval_ms.clamp(5, 1000));
    let stream_backpressure_timeout = Duration::from_millis(cfg.stream_backpressure_timeout_ms.max(20));

    let total_experts = desc.total_routed_expert_bytes;
    let initial_policy = pool.vmm().recommended_offload_policy(desc.base_frac_q16, total_experts);
    let _ = backend.apply_vmm_op(VmmBackendOp::SetOffloadPolicy {
        frac_q16: initial_policy.frac_q16,
        promote_min_k: initial_policy.promote_min_k,
    })?;

    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let active_prefill_cancel = Arc::new(Mutex::new(None));

    let (tx, rx) = mpsc::sync_channel::<ActorCommand>(ACTOR_COMMAND_QUEUE_CAPACITY);
    let now = Instant::now();
    let mut actor = SchedulerActor {
        backend,
        desc,
        pool,
        gate,
        slicer,
        current_offload_policy: initial_policy,
        tick_interval,
        last_tick_at: now,
        stream_backpressure_timeout,
        started_at: now,
        prefill_reqs: BTreeMap::new(),
        decode_reqs: BTreeMap::new(),
        waiting_queue: Vec::new(),
        next_arrival_seq: 0,
        draining_clients: Vec::new(),
        pinned_active_session: None,
        io_worker: None,
        pending_io_counts: BTreeMap::new(),
        pending_promote_counts: BTreeMap::new(),
        sessions_awaiting_promote: BTreeSet::new(),
        next_promote_gen: 0,
        pending_promote_gens: BTreeMap::new(),
        stats: ServeStatsSnapshot::default(),
        trace_sink: cfg.trace_sink.clone(),
        active_prefill_cancel: Arc::clone(&active_prefill_cancel),
        shutdown_flag: Arc::clone(&shutdown_flag),
        shutdown: false,
    };

    let join = thread::Builder::new()
        .name("kaze-edge-sched".to_string())
        .spawn(move || {
            actor.run_loop(rx);
            // Always join the background I/O worker before dropping `actor.backend`.
            if let Some(ref mut io) = actor.io_worker {
                io.shutdown_and_join();
            }
        })
        .map_err(|e| ServeError::Io(e.to_string()))?;

    Ok((SchedulerHandle { tx, shutdown_flag, active_prefill_cancel, model_name }, join))
}

impl SchedulerActor {
    fn now_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    fn effective_max_resident_slots(&self) -> usize {
        effective_max_slots(self.pool.max_resident_slots(), self.desc.capabilities.max_resident_slots)
    }

    fn active_resident_count(&self) -> usize {
        self.prefill_reqs.len() + self.decode_reqs.len()
    }

    fn is_single_slot(&self) -> bool {
        self.effective_max_resident_slots() <= 1
    }

    fn live_expert_residency(&self) -> Option<f64> {
        self.pool.vmm().expert_residency_ratio(self.desc.total_routed_expert_bytes)
    }

    fn sync_offload_policy_if_changed(&mut self) -> Result<OffloadPolicy, ServeError> {
        let total_experts = self.desc.total_routed_expert_bytes;
        let policy = self.pool.vmm().recommended_offload_policy(self.desc.base_frac_q16, total_experts);
        if policy != self.current_offload_policy {
            let _ = self.backend.apply_vmm_op(VmmBackendOp::SetOffloadPolicy {
                frac_q16: policy.frac_q16,
                promote_min_k: policy.promote_min_k,
            })?;
            self.current_offload_policy = policy;
        }
        Ok(policy)
    }

    /// Resynchronizes [`ElasticVmmLedger`] against physical backend VMM active bytes and
    /// unconditionally re-issues `state_capacity` scalars + dynamic `offload_policy` after ANY
    /// mid-plan `execute_pool_actions` error.
    fn resync_vmm_after_action_error(&mut self) {
        if let Some((kv_active, gdn_active, expert_active)) = self.backend.query_vmm_active_bytes() {
            self.pool.resync_vmm_active_bytes(kv_active, gdn_active, expert_active);
        }
        for scalar_act in self.pool.vmm().state_capacity_actions() {
            if let VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes } = scalar_act {
                if self
                    .backend
                    .apply_vmm_op(VmmBackendOp::SyncStateCapacity { state_name: &state_name, active_bytes })
                    .is_err()
                {
                    self.stats.pool_action_errors += 1;
                }
            }
        }
        let total_experts = self.desc.total_routed_expert_bytes;
        let policy = self.pool.vmm().recommended_offload_policy(self.desc.base_frac_q16, total_experts);
        if self
            .backend
            .apply_vmm_op(VmmBackendOp::SetOffloadPolicy {
                frac_q16: policy.frac_q16,
                promote_min_k: policy.promote_min_k,
            })
            .is_ok()
        {
            self.current_offload_policy = policy;
        } else {
            self.stats.pool_action_errors += 1;
        }
    }

    /// Executes `actions` and resynchronizes VMM + `state_capacity` + `offload_policy` on error.
    fn execute_pool_actions_with_resync(&mut self, actions: &[PoolAction]) -> Result<ActionExecReport, ServeError> {
        self.execute_pool_actions_with_resync_and_bind(actions, None)
    }

    /// Executes `actions` (optionally syncing a newly activated/adopted session's trimmed
    /// `page_table` right before any `ShrinkState` on `kv_cache`), resynchronizing VMM on error.
    fn execute_pool_actions_with_resync_and_bind(
        &mut self,
        actions: &[PoolAction],
        pending_bind: Option<(&str, &SessionPhysicalBinding, &mut bool)>,
    ) -> Result<ActionExecReport, ServeError> {
        match self.execute_pool_actions_inner(actions, pending_bind) {
            Ok(report) => Ok(report),
            Err((e, _mutated)) => {
                self.stats.pool_action_errors += 1;
                self.resync_vmm_after_action_error();
                Err(e)
            }
        }
    }

    /// Executes pool actions in non-HTTP-returning paths (teardown/tick) without silently
    /// discarding failures: always resyncs VMM/scalars/policy and records `pool_action_errors`.
    fn run_pool_actions_checked(&mut self, actions: &[PoolAction]) {
        if !actions.is_empty() {
            let _ = self.execute_pool_actions_with_resync(actions);
        }
    }

    fn ensure_io_worker(&mut self) -> Result<&AsyncIoWorker, ServeError> {
        if self.io_worker.is_none() {
            let worker = AsyncIoWorker::spawn(Arc::clone(&self.backend))?;
            self.io_worker = Some(worker);
        }
        Ok(self.io_worker.as_ref().expect("io worker initialized"))
    }

    fn dispatch_io_job(&mut self, session_id: &str, job: IoJob) -> Result<(), ServeError> {
        let worker = self.ensure_io_worker()?;
        let tx = worker.tx.as_ref().ok_or_else(|| ServeError::Backend("background I/O worker stopped".into()))?;
        tx.send(job).map_err(|_| ServeError::Backend("background I/O worker disconnected".into()))?;
        *self.pending_io_counts.entry(session_id.to_string()).or_insert(0) += 1;
        Ok(())
    }

    fn drain_io_completions(&mut self) {
        let mut completed = Vec::new();
        if let Some(ref worker) = self.io_worker {
            while let Ok(done) = worker.done_rx.try_recv() {
                completed.push(done);
            }
        }
        let now = self.now_ms();
        for done in completed {
            match done {
                IoCompletion::WriteThrough { session_id, result } => {
                    self.dec_pending_io(&session_id);
                    match result {
                        Ok(()) => {
                            let _ = self.pool.on_write_through_complete(&session_id);
                        }
                        Err(_) => {
                            self.stats.pool_action_errors += 1;
                        }
                    }
                }
                IoCompletion::Spill { session_id, result } => {
                    self.dec_pending_io(&session_id);
                    if result.is_err() {
                        self.stats.pool_action_errors += 1;
                        let cleanup_acts = self.pool.drop_failed_spill_session(&session_id);
                        self.run_pool_actions_checked(&cleanup_acts);
                    }
                }
                IoCompletion::Promote { session_id, promote_gen, then_promote_dram, result } => {
                    self.dec_pending_io(&session_id);
                    if let Some(cnt) = self.pending_promote_counts.get_mut(&session_id) {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            self.pending_promote_counts.remove(&session_id);
                        }
                    }
                    let is_current_gen = self.pending_promote_gens.get(&session_id).copied() == Some(promote_gen);
                    if is_current_gen {
                        self.pending_promote_gens.remove(&session_id);
                        self.sessions_awaiting_promote.remove(&session_id);
                    }
                    let prefill_cancelled = self
                        .prefill_reqs
                        .get(&session_id)
                        .is_some_and(|req| req.cancel.load(Ordering::Relaxed) || req.stream_tx.is_closed());
                    let pool_sess = self.pool.session(&session_id);
                    let is_vram_target = pool_sess
                        .as_ref()
                        .is_some_and(|s| matches!(s.state, SessionState::Active | SessionState::Warming { .. }));
                    let live_binding = self
                        .pool
                        .session_binding(&session_id)
                        .filter(|b| b.slot_id.is_some() || !b.page_table.is_empty());

                    let mut released_orphan = false;
                    let final_res = match result {
                        Ok(()) => {
                            if is_current_gen && !prefill_cancelled && is_vram_target {
                                if let Some((kv_bytes, gdn_bytes)) = then_promote_dram {
                                    if let Some(ref b) = live_binding {
                                        self.backend
                                            .apply_physical_op(PhysicalLayoutOp::BindSession {
                                                session_id: &session_id,
                                                binding: b,
                                                cow_copies: &[],
                                            })
                                            .and_then(|()| {
                                                self.backend
                                                    .transfer_session(SessionTransferOp::PromoteToVram {
                                                        session_id: &session_id,
                                                        kv_bytes,
                                                        gdn_bytes,
                                                        binding: Some(b),
                                                    })
                                                    .map(|_| ())
                                            })
                                    } else {
                                        Ok(())
                                    }
                                } else {
                                    Ok(())
                                }
                            } else {
                                // Session was cancelled, blurred, expired, or preempted while
                                // `RestoreFromNvme` ran off-thread: NEVER bind or upload into
                                // VRAM (which could clobber another session's slot/KV pages!).
                                // If the session is gone from `pool`, release the restored DRAM
                                // snapshot immediately so `RamBudgetGuard` is never leaked; if it
                                // transitioned to `DramCold`, keep the restored DRAM snapshot.
                                if pool_sess.is_none() {
                                    let _ = self
                                        .backend
                                        .session_control(SessionControlOp::Release { session_id: &session_id });
                                    released_orphan = true;
                                }
                                Ok(())
                            }
                        }
                        Err(e) => Err(e),
                    };
                    match final_res {
                        Ok(()) => {
                            if is_current_gen {
                                self.on_promote_complete(&session_id, now);
                                if !released_orphan && self.pool.session(&session_id).is_none() {
                                    let _ = self
                                        .backend
                                        .session_control(SessionControlOp::Release { session_id: &session_id });
                                }
                            }
                        }
                        Err(e) => {
                            self.stats.pool_action_errors += 1;
                            let msg = e.to_string();
                            if is_current_gen && self.prefill_reqs.contains_key(&session_id) {
                                if let Ok(dg_acts) = self.pool.downgrade_session_prefix(&session_id, &[], now) {
                                    self.run_pool_actions_checked(&dg_acts);
                                }
                                self.abort_prefill_with_error(&session_id, msg, now);
                                let _ =
                                    self.backend.session_control(SessionControlOp::Release { session_id: &session_id });
                            } else if is_current_gen && self.decode_reqs.contains_key(&session_id) {
                                self.abort_decode_with_error(&session_id, msg, now);
                            } else if self.pool.session(&session_id).is_some() {
                                if let Ok(dg_acts) = self.pool.downgrade_session_prefix(&session_id, &[], now) {
                                    self.run_pool_actions_checked(&dg_acts);
                                }
                                if let Ok(acts) = self.pool.abort_prefill_session(&session_id, now) {
                                    self.finish_and_run_pool_actions(&session_id, &acts);
                                }
                                let _ =
                                    self.backend.session_control(SessionControlOp::Release { session_id: &session_id });
                            } else {
                                let _ =
                                    self.backend.session_control(SessionControlOp::Release { session_id: &session_id });
                            }
                        }
                    }
                }
                IoCompletion::Release { session_id } => {
                    self.dec_pending_io(&session_id);
                }
            }
        }
    }

    fn on_promote_complete(&mut self, session_id: &str, now: u64) {
        let (is_cancelled, awaiting, prompt_tokens, mut cached_tokens) = match self.prefill_reqs.get(session_id) {
            Some(req) => (
                req.cancel.load(Ordering::Relaxed) || req.stream_tx.is_closed(),
                req.awaiting_promote,
                req.tokens.len(),
                req.unmatched_start,
            ),
            None => return,
        };
        if !awaiting {
            return;
        }
        if is_cancelled {
            let _ = self.backend.session_control(SessionControlOp::ClearPendingPrefixHint { session_id });
            self.cancel_prefill_session(session_id, now);
            return;
        }
        let _ = self.backend.session_control(SessionControlOp::ClearPendingPrefixHint { session_id });

        // Re-verify LIVE physical VRAM residency NOW that async `PromoteFromNvme` (+ `PromoteFromDram`) completed.
        if cached_tokens > 0 {
            let post_physical = {
                let req = &self.prefill_reqs[session_id];
                self.backend
                    .query_prefix_reuse(session_id, &req.tokens[..cached_tokens])
                    .live_reusable_len
                    .min(cached_tokens)
            };
            if post_physical < cached_tokens {
                let keys_to_keep = self.prefill_reqs[session_id].prefix_keys[..post_physical].to_vec();
                let dg_acts = match self.pool.downgrade_session_prefix(session_id, &keys_to_keep, now) {
                    Ok(acts) => acts,
                    Err(e) => {
                        self.abort_prefill_with_error(session_id, e.to_string(), now);
                        return;
                    }
                };
                let dg_report = if dg_acts.is_empty() {
                    ActionExecReport::default()
                } else {
                    match self.execute_pool_actions_with_resync(&dg_acts) {
                        Ok(rep) => rep,
                        Err(e) => {
                            self.abort_prefill_with_error(session_id, e.to_string(), now);
                            return;
                        }
                    }
                };
                cached_tokens = post_physical;
                if let Some(updated_binding) = self.pool.session_binding(session_id) {
                    let cow_slice = dg_report.cow_heritage.get(session_id).map(Vec::as_slice).unwrap_or(&[]);
                    if let Err(e) = self.backend.apply_physical_op(PhysicalLayoutOp::BindSession {
                        session_id,
                        binding: &updated_binding,
                        cow_copies: cow_slice,
                    }) {
                        self.abort_prefill_with_error(session_id, e.to_string(), now);
                        return;
                    }
                }
            }
        }

        let send_outcome = {
            let req = self.prefill_reqs.get_mut(session_id).expect("prefill request present");
            req.awaiting_promote = false;
            req.unmatched_start = cached_tokens;
            req.ready_at = Instant::now();
            enqueue_stream_event(
                &mut req.pending_events,
                &mut req.backpressure_since,
                &req.stream_tx,
                StreamEvent::Started { prompt_tokens, cached_tokens },
            )
        };
        match send_outcome {
            SendOutcome::Closed => {
                self.cancel_prefill_session(session_id, now);
                return;
            }
            SendOutcome::Overflow => {
                self.abort_prefill_backpressure_timeout(session_id, now);
                return;
            }
            SendOutcome::Delivered | SendOutcome::Buffered => {}
        }

        let unmatched_len = prompt_tokens.saturating_sub(cached_tokens);
        if unmatched_len > 0 {
            let prio = self.prefill_reqs[session_id].priority;
            let numeric_prio = if prio.is_foreground() { 10 } else { 1 };
            self.slicer.enqueue_prefill(PrefillJob::with_request_priority(
                session_id.to_string(),
                unmatched_len,
                numeric_prio,
                prio,
            ));
        } else if let Some(req) = self.prefill_reqs.remove(session_id) {
            self.decode_reqs.insert(session_id.to_string(), req);
        }
    }

    fn dec_pending_io(&mut self, session_id: &str) {
        if let Some(cnt) = self.pending_io_counts.get_mut(session_id) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.pending_io_counts.remove(session_id);
            }
        }
    }

    fn run_loop(&mut self, rx: mpsc::Receiver<ActorCommand>) {
        while !self.shutdown && !self.shutdown_flag.load(Ordering::Acquire) {
            // 1. Drain all immediately queued commands before stepping.
            while let Ok(cmd) = rx.try_recv() {
                if self.shutdown || self.shutdown_flag.load(Ordering::Acquire) {
                    return;
                }
                self.handle_command(cmd);
                if self.shutdown || self.shutdown_flag.load(Ordering::Acquire) {
                    return;
                }
            }

            // 2. Drain background I/O completions (write-through / NVMe spill & restore).
            self.drain_io_completions();

            // 3. Non-blockingly drain any backpressured SSE client queues & enforce per-session timeout.
            self.drain_backpressured_streams();

            // 4. Sweep cancelled requests (in-flight + single-slot waiters).
            self.sweep_cancelled_requests();

            // 5. If single-slot and idle, activate the next highest-priority waiter.
            let now = self.now_ms();
            self.maybe_activate_next_waiter(now);

            // 6. Throttled periodic TTL expiry & SpillCost DRAM pressure check.
            if self.last_tick_at.elapsed() >= self.tick_interval {
                self.last_tick_at = Instant::now();
                let tick_now = self.now_ms();
                if let Ok(tick_actions) = self.pool.on_tick(tick_now) {
                    self.run_pool_actions_checked(&tick_actions);
                }
            }

            // 7. Determine whether any active request is immediately runnable.
            let has_runnable_prefill = self.prefill_reqs.values().any(|r| {
                !r.is_backpressured()
                    && !r.cancel.load(Ordering::Relaxed)
                    && !self.sessions_awaiting_promote.contains(&r.session_id)
            });
            let has_runnable_decode = self.decode_reqs.values().any(|r| {
                !r.is_backpressured()
                    && !r.cancel.load(Ordering::Relaxed)
                    && !self.sessions_awaiting_promote.contains(&r.session_id)
            });

            if !has_runnable_prefill && !has_runnable_decode {
                if self.shutdown || self.shutdown_flag.load(Ordering::Acquire) {
                    break;
                }
                let has_pending_drain_or_io = !self.draining_clients.is_empty()
                    || !self.pending_io_counts.is_empty()
                    || !self.prefill_reqs.is_empty()
                    || !self.decode_reqs.is_empty()
                    || !self.waiting_queue.is_empty();
                let wait_dur = if has_pending_drain_or_io {
                    Duration::from_millis(1).min(self.tick_interval)
                } else {
                    self.tick_interval
                };
                match rx.recv_timeout(wait_dur) {
                    Ok(cmd) => {
                        if self.shutdown || self.shutdown_flag.load(Ordering::Acquire) {
                            break;
                        }
                        self.handle_command(cmd);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
                continue;
            }

            // 8. Execute ONE interleaved step (bounded prefill chunk OR anti-avalanche decode batch).
            self.step_once();
        }
    }

    fn drain_backpressured_streams(&mut self) {
        let now = self.now_ms();
        let timeout = self.stream_backpressure_timeout;

        // 1. Finished requests still flushing their trailing events / `Done`.
        self.draining_clients.retain_mut(|client| {
            if client.cancel.load(Ordering::Relaxed) || client.stream_tx.is_closed() {
                return false;
            }
            let mut since = Some(client.backpressure_since);
            if !drain_event_queue(&mut client.pending_events, &mut since, &client.stream_tx) {
                return false;
            }
            if client.pending_events.is_empty() {
                return false;
            }
            if client.backpressure_since.elapsed() >= timeout {
                client.backpressure_timed_out.store(true, Ordering::Release);
                return false;
            }
            true
        });

        // 2. Active prefill requests with buffered `Started` event.
        let mut prefill_timed_out = Vec::new();
        let mut prefill_closed = Vec::new();
        for (sid, req) in &mut self.prefill_reqs {
            if req.pending_events.is_empty() {
                continue;
            }
            if !drain_event_queue(&mut req.pending_events, &mut req.backpressure_since, &req.stream_tx) {
                prefill_closed.push(sid.clone());
            } else if !req.pending_events.is_empty() && req.backpressure_since.is_some_and(|t| t.elapsed() >= timeout) {
                prefill_timed_out.push(sid.clone());
            }
        }
        for sid in prefill_closed {
            self.cancel_prefill_session(&sid, now);
        }
        for sid in prefill_timed_out {
            self.abort_prefill_backpressure_timeout(&sid, now);
        }

        // 3. Active decode requests with buffered token events.
        let mut decode_timed_out = Vec::new();
        let mut decode_closed = Vec::new();
        for (sid, req) in &mut self.decode_reqs {
            if req.pending_events.is_empty() {
                continue;
            }
            if !drain_event_queue(&mut req.pending_events, &mut req.backpressure_since, &req.stream_tx) {
                decode_closed.push(sid.clone());
            } else if !req.pending_events.is_empty() && req.backpressure_since.is_some_and(|t| t.elapsed() >= timeout) {
                decode_timed_out.push(sid.clone());
            }
        }
        for sid in decode_closed {
            self.cancel_decode_session(&sid, now);
        }
        for sid in decode_timed_out {
            self.abort_decode_backpressure_timeout(&sid, now);
        }
    }

    fn sweep_cancelled_requests(&mut self) {
        let now = self.now_ms();

        // Reap cancelled single-slot waiters cleanly WITHOUT touching pool / VMM / GPU slot 1.
        let mut idx = 0usize;
        while idx < self.waiting_queue.len() {
            let cancelled =
                self.waiting_queue[idx].cancel.load(Ordering::Relaxed) || self.waiting_queue[idx].stream_tx.is_closed();
            if cancelled {
                let w = self.waiting_queue.remove(idx);
                self.stats.requests_cancelled += 1;
                let _ = w.stream_tx.try_send(StreamEvent::Done {
                    finish_reason: FinishReason::Cancelled,
                    stop_sequence: None,
                    prompt_tokens: w.tokens.len(),
                    completion_tokens: 0,
                    parsed: None,
                    spec_stats: None,
                });
            } else {
                idx += 1;
            }
        }

        let cancelled_prefill: Vec<String> = self
            .prefill_reqs
            .iter()
            .filter(|(_, r)| r.cancel.load(Ordering::Relaxed) || r.stream_tx.is_closed())
            .map(|(k, _)| k.clone())
            .collect();
        for sid in cancelled_prefill {
            self.cancel_prefill_session(&sid, now);
        }

        let cancelled_decode: Vec<String> = self
            .decode_reqs
            .iter()
            .filter(|(_, r)| r.cancel.load(Ordering::Relaxed) || r.stream_tx.is_closed())
            .map(|(k, _)| k.clone())
            .collect();
        for sid in cancelled_decode {
            self.cancel_decode_session(&sid, now);
        }
    }

    fn clear_pinned_if_matches(&mut self, sid: &str) {
        if self.pinned_active_session.as_deref() == Some(sid) {
            self.pinned_active_session = None;
        }
    }

    fn cancel_prefill_session(&mut self, sid: &str, now: u64) {
        if let Some(req) = self.prefill_reqs.remove(sid) {
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);
            self.pending_promote_gens.remove(sid);
            let _ = self.backend.session_control(SessionControlOp::ClearPendingPrefixHint { session_id: sid });
            self.slicer.cancel_prefill(sid);
            let _ = self.backend.session_control(SessionControlOp::AbortPrefill { session_id: sid });
            self.stats.requests_cancelled += 1;
            if req.awaiting_promote {
                if let Ok(dg_acts) = self.pool.downgrade_session_prefix(sid, &[], now) {
                    self.run_pool_actions_checked(&dg_acts);
                }
            }
            if let Ok(acts) = self.pool.abort_prefill_session(sid, now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
            let _ = req.stream_tx.try_send(StreamEvent::Done {
                finish_reason: FinishReason::Cancelled,
                stop_sequence: None,
                prompt_tokens: req.tokens.len(),
                completion_tokens: 0,
                parsed: None,
                spec_stats: None,
            });
        }
    }

    fn abort_prefill_with_error(&mut self, sid: &str, err_msg: String, now: u64) {
        if let Some(mut req) = self.prefill_reqs.remove(sid) {
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);
            let _ = self.backend.session_control(SessionControlOp::ClearPendingPrefixHint { session_id: sid });
            self.slicer.cancel_prefill(sid);
            let _ = self.backend.session_control(SessionControlOp::AbortPrefill { session_id: sid });
            let _ = enqueue_stream_event(
                &mut req.pending_events,
                &mut req.backpressure_since,
                &req.stream_tx,
                StreamEvent::Error(err_msg),
            );
            self.handoff_draining_if_needed(req);
            if let Ok(acts) = self.pool.abort_prefill_session(sid, now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
        }
    }

    fn abort_prefill_backpressure_timeout(&mut self, sid: &str, now: u64) {
        if let Some(req) = self.prefill_reqs.remove(sid) {
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);
            self.pending_promote_gens.remove(sid);
            let _ = self.backend.session_control(SessionControlOp::ClearPendingPrefixHint { session_id: sid });
            self.slicer.cancel_prefill(sid);
            let _ = self.backend.session_control(SessionControlOp::AbortPrefill { session_id: sid });
            self.stats.requests_cancelled += 1;
            req.backpressure_timed_out.store(true, Ordering::Release);
            let _ = req.stream_tx.try_send(StreamEvent::Error("stream backpressure timeout".into()));
            if let Ok(acts) = self.pool.abort_prefill_session(sid, now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
        }
    }

    fn cancel_decode_session(&mut self, sid: &str, now: u64) {
        if let Some(req) = self.decode_reqs.remove(sid) {
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);
            self.stats.requests_cancelled += 1;
            let prompt_tokens = req.tokens.len().saturating_sub(req.decode_steps_done);
            let _ = self.pool.commit_session_keys(sid, &req.prefix_keys, now);
            if let Ok(acts) = self.pool.on_finish(sid, FinishReason::Cancelled, now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
            let _ = req.stream_tx.try_send(StreamEvent::Done {
                finish_reason: FinishReason::Cancelled,
                stop_sequence: None,
                prompt_tokens,
                completion_tokens: req.decode_steps_done,
                parsed: None,
                spec_stats: req.spec_stats,
            });
        }
    }

    fn abort_decode_with_error(&mut self, sid: &str, err_msg: String, now: u64) {
        if let Some(mut req) = self.decode_reqs.remove(sid) {
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);
            let _ = enqueue_stream_event(
                &mut req.pending_events,
                &mut req.backpressure_since,
                &req.stream_tx,
                StreamEvent::Error(err_msg),
            );
            self.handoff_draining_if_needed(req);
            if let Ok(acts) = self.pool.on_finish(sid, FinishReason::Cancelled, now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
        }
    }

    fn abort_decode_backpressure_timeout(&mut self, sid: &str, now: u64) {
        if let Some(req) = self.decode_reqs.remove(sid) {
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);
            self.stats.requests_cancelled += 1;
            req.backpressure_timed_out.store(true, Ordering::Release);
            let _ = req.stream_tx.try_send(StreamEvent::Error("stream backpressure timeout".into()));
            let _ = self.pool.commit_session_keys(sid, &req.prefix_keys, now);
            if let Ok(acts) = self.pool.on_finish(sid, FinishReason::Cancelled, now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
        }
    }

    /// Synchronizes any retained VRAM binding (after `on_finish` / `abort_prefill_session` trims
    /// trailing decode headroom pages for `VramIdle` / `ToolCallsPinned` sessions) into `backend`
    /// in strict causal order: AFTER any `CompactKvPages` / `CompactRecurrentSlots` /
    /// `CowCopyKvPages` and BEFORE any `VmmResize(ShrinkState)` or `ScheduleDramWriteThrough`.
    fn finish_and_run_pool_actions(&mut self, sid: &str, acts: &[PoolAction]) {
        let _ = self.backend.session_control(SessionControlOp::FinishTurn { session_id: sid });
        let retained_binding =
            self.pool.session_binding(sid).filter(|b| b.slot_id.is_some() || !b.page_table.is_empty());
        let mut bound = false;
        let ok = if !acts.is_empty() {
            let pending_bind = retained_binding.as_ref().map(|b| (sid, b, &mut bound));
            self.execute_pool_actions_with_resync_and_bind(acts, pending_bind).is_ok()
        } else {
            true
        };
        if ok && !bound {
            if let Some(binding) =
                self.pool.session_binding(sid).filter(|b| b.slot_id.is_some() || !b.page_table.is_empty())
            {
                let _ = self.backend.apply_physical_op(PhysicalLayoutOp::BindSession {
                    session_id: sid,
                    binding: &binding,
                    cow_copies: &[],
                });
            }
        }
    }

    fn handoff_draining_if_needed(&mut self, req: InFlightRequest) {
        if !req.pending_events.is_empty() && !req.stream_tx.is_closed() {
            self.draining_clients.push(DrainingClient {
                stream_tx: req.stream_tx,
                cancel: req.cancel,
                backpressure_timed_out: req.backpressure_timed_out,
                pending_events: req.pending_events,
                backpressure_since: req.backpressure_since.unwrap_or_else(Instant::now),
            });
        }
    }

    fn handle_command(&mut self, cmd: ActorCommand) {
        let now = self.now_ms();
        match cmd {
            ActorCommand::Shutdown => {
                self.shutdown = true;
            }
            ActorCommand::Generate { cmd: gen_cmd, reply_tx } => {
                let res = self.handle_generate(*gen_cmd, now);
                let _ = reply_tx.send(res);
            }
            ActorCommand::CountTokens { prompt, reply_tx } => {
                let res = self.backend.tokenize(&prompt).map(|t| t.len());
                let _ = reply_tx.send(res);
            }
            ActorCommand::Tokenize { prompt, reply_tx } => {
                let res = self.backend.tokenize(&prompt);
                let _ = reply_tx.send(res);
            }
            ActorCommand::Detokenize { tokens, reply_tx } => {
                let mut out = String::new();
                for tid in tokens {
                    out.push_str(&self.backend.detokenize(tid));
                }
                let _ = reply_tx.send(Ok(out));
            }
            ActorCommand::Warm { session_id, reply_tx } => {
                let t0 = Instant::now();
                self.stats.kv_warm_calls += 1;
                self.sweep_cancelled_requests();
                if self.is_single_slot() {
                    let other_active =
                        self.prefill_reqs.keys().chain(self.decode_reqs.keys()).any(|k| k != &session_id);
                    if other_active {
                        let _ = reply_tx.send(Err(ServeError::Conflict(format!(
                            "cannot warm session `{session_id}` while single-slot backend has another active request"
                        ))));
                        return;
                    }
                }
                let res = self.handle_kv_control(&session_id, now, t0, true);
                let _ = reply_tx.send(res);
            }
            ActorCommand::Blur { session_id, reply_tx } => {
                let t0 = Instant::now();
                self.stats.kv_blur_calls += 1;
                self.sweep_cancelled_requests();
                if self.prefill_reqs.contains_key(&session_id)
                    || self.decode_reqs.contains_key(&session_id)
                    || self.waiting_queue.iter().any(|w| w.session_id == session_id)
                    || self.sessions_awaiting_promote.contains(&session_id)
                    || self.pending_promote_counts.contains_key(&session_id)
                {
                    let _ = reply_tx.send(Err(ServeError::Conflict(format!(
                        "cannot blur active session `{session_id}` while generation or background I/O is in flight"
                    ))));
                    return;
                }
                let res = self.handle_kv_control(&session_id, now, t0, false);
                let _ = reply_tx.send(res);
            }
            ActorCommand::VramResize { reserve_mib, reply_tx } => {
                let res = self.handle_vram_resize(reserve_mib, now);
                let _ = reply_tx.send(res);
            }
            ActorCommand::Status { reply_tx } => {
                self.drain_io_completions();
                let _ = reply_tx.send(self.build_status_snapshot());
            }
        }
    }

    fn handle_kv_control(
        &mut self,
        session_id: &str,
        now: u64,
        t0: Instant,
        is_warm: bool,
    ) -> Result<Value, ServeError> {
        let rollback_pool = self.pool.clone();
        let actions = if is_warm {
            let deadline = now.saturating_add(self.pool.config().warming_ttl_ms);
            self.pool.on_kv_warm_with_deadline(session_id, now, Some(deadline))?
        } else {
            self.pool.on_tab_blur(session_id, now)?
        };
        let action_vals: Vec<Value> = actions.iter().map(describe_pool_action).collect();
        if let Err((e, mutated_backend)) = self.execute_pool_actions_inner(&actions, None) {
            if !mutated_backend {
                self.pool = rollback_pool;
            } else if is_warm
                && self.pool.session(session_id).is_some_and(|s| matches!(s.state, SessionState::Warming { .. }))
            {
                if let Ok(dg_acts) = self.pool.downgrade_session_prefix(session_id, &[], now) {
                    self.run_pool_actions_checked(&dg_acts);
                }
                if let Ok(unwind_acts) = self.pool.abort_prefill_session(session_id, now) {
                    self.run_pool_actions_checked(&unwind_acts);
                }
            }
            self.stats.pool_action_errors += 1;
            self.resync_vmm_after_action_error();
            return Err(e);
        }
        let state_val = self.pool.session(session_id).map(|s| describe_session_state(&s.state)).unwrap_or(Value::Null);
        Ok(json!({
            "status": "ok",
            "session_id": session_id,
            "state": state_val,
            "actions": action_vals,
            "expert_cache_bytes": self.pool.vmm().expert_mapped_bytes(),
            "elapsed_us": t0.elapsed().as_micros() as u64,
        }))
    }

    fn handle_vram_resize(&mut self, reserve_mib: u64, now: u64) -> Result<VramControlResponse, ServeError> {
        let reserve_bytes = reserve_mib.saturating_mul(1024 * 1024);
        let prev_reserved_bytes = self.pool.vmm().reserved_vram_bytes();
        let rollback_pool = self.pool.clone();
        let actions = self.pool.set_reserved_vram_bytes(reserve_bytes, now)?;
        if let Err((e, mutated_backend)) = self.execute_pool_actions_inner(&actions, None) {
            if !mutated_backend {
                self.pool = rollback_pool;
            } else {
                self.pool.resync_reserved_vram_bytes(prev_reserved_bytes);
            }
            self.stats.pool_action_errors += 1;
            self.resync_vmm_after_action_error();
            return Err(e);
        }

        let _ = self.backend.apply_vmm_op(VmmBackendOp::SetExternalVramReserved { reserved_bytes: reserve_bytes });
        let policy = self.sync_offload_policy_if_changed()?;
        let residency = self.pool.vmm().expert_residency_ratio(self.desc.total_routed_expert_bytes);

        Ok(VramControlResponse {
            reserve_mib,
            vmm_total_bytes: self.pool.vmm().effective_total_bytes(),
            expert_cache_bytes: self.pool.vmm().expert_mapped_bytes(),
            expert_residency: residency,
            offload_frac_q16: policy.frac_q16,
            promote_min_k: policy.promote_min_k,
        })
    }

    /// Computes a bounded initial KV decode headroom (`<= 1` VMM chunk / `<= 2048` tokens) so
    /// requests with large `max_tokens` (e.g. `65536`) do not evict multi-GiB `expert_cache`
    /// upfront or spuriously `409` on VRAM-only models.
    fn compute_initial_decode_headroom(
        &self,
        prompt_tokens: usize,
        clamped_max_tokens: usize,
        eff_spec_draft: usize,
    ) -> usize {
        let base_desired = clamped_max_tokens.saturating_add(1);
        let desired =
            if eff_spec_draft > 1 && clamped_max_tokens >= 2 { base_desired.max(eff_spec_draft) } else { base_desired };
        let chunk_bytes = self.pool.vmm().config().chunk_bytes;
        let bytes_per_tok = self.pool.config().bytes_per_kv_token;
        let page_tokens = self.pool.config().page_tokens.max(1);

        let lookahead_cap = if bytes_per_tok == 0 || chunk_bytes == 0 {
            MAX_INITIAL_DECODE_LOOKAHEAD_TOKENS
        } else {
            let bytes_per_page = (page_tokens as u64).saturating_mul(bytes_per_tok);
            let tokens_per_chunk = ((chunk_bytes / bytes_per_tok) as usize).max(1);
            let prompt_pages = prompt_tokens.div_ceil(page_tokens) as u64;
            let prompt_bytes = prompt_pages.saturating_mul(bytes_per_page);
            let aligned_chunks = prompt_bytes.div_ceil(chunk_bytes).max(1);
            let aligned_bytes = aligned_chunks.saturating_mul(chunk_bytes);
            let chunk_token_cap = (aligned_bytes / bytes_per_tok) as usize;
            let spare_in_current_chunk = chunk_token_cap.saturating_sub(prompt_tokens);
            if spare_in_current_chunk > 0 {
                spare_in_current_chunk.min(MAX_INITIAL_DECODE_LOOKAHEAD_TOKENS)
            } else {
                eff_spec_draft.max(1).min(tokens_per_chunk).min(MAX_INITIAL_DECODE_LOOKAHEAD_TOKENS)
            }
        };

        let mut headroom = desired.min(lookahead_cap);
        if let Some(max_ctx) = self.desc.max_context_tokens {
            headroom = headroom.min(max_ctx.saturating_sub(prompt_tokens));
        }
        headroom
    }

    fn handle_generate(&mut self, cmd: GenerateCommand, now: u64) -> Result<(), ServeError> {
        // Drain already-completed background I/O and reap disconnected requests before
        // checking for duplicate active sessions or in-flight background I/O.
        self.drain_io_completions();
        self.sweep_cancelled_requests();

        if cmd.cancel.load(Ordering::Relaxed) || cmd.stream_tx.is_closed() {
            self.stats.requests_cancelled += 1;
            return Ok(());
        }

        if self.prefill_reqs.contains_key(&cmd.session_id)
            || self.decode_reqs.contains_key(&cmd.session_id)
            || self.waiting_queue.iter().any(|w| w.session_id == cmd.session_id)
            || ((self.pending_promote_counts.contains_key(&cmd.session_id)
                || self.pending_io_counts.contains_key(&cmd.session_id))
                && !self.sessions_awaiting_promote.contains(&cmd.session_id))
        {
            return Err(ServeError::Conflict(format!(
                "session `{}` already has an active request or pending background I/O",
                cmd.session_id
            )));
        }

        if cmd.max_tokens == Some(0) {
            return Err(ServeError::Http("max_tokens must be >= 1".into()));
        }

        let vision_supported = self.desc.capabilities.supports_vision;
        if !cmd.media_attachments.is_empty() && !vision_supported {
            return Err(ServeError::Http("multimodal media attachments are not supported by active backend".into()));
        }

        let tokens = match cmd.prompt_tokens {
            Some(t) => t,
            None => self.backend.tokenize(&cmd.prompt)?,
        };
        if tokens.is_empty() {
            return Err(ServeError::Http("prompt tokenized to 0 tokens".into()));
        }

        let prefix_keys = match cmd.prompt_prefix_keys {
            Some(keys) => {
                if keys.len() != tokens.len() {
                    return Err(ServeError::Http(format!(
                        "prompt_prefix_keys length {} does not match prompt token length {}",
                        keys.len(),
                        tokens.len()
                    )));
                }
                keys
            }
            None => {
                if cmd.media_attachments.is_empty() {
                    tokens.iter().copied().map(PrefixKey::text).collect()
                } else {
                    let ph_toks = self
                        .desc
                        .chat_config
                        .media_placeholder_token
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .and_then(|ph| self.backend.tokenize(ph).ok())
                        .filter(|v| !v.is_empty());
                    build_multimodal_prefix_keys(&tokens, ph_toks.as_deref(), &cmd.media_attachments)
                }
            }
        };

        let clamped_max_tokens = match (cmd.max_tokens, self.desc.max_context_tokens) {
            (_, Some(max_ctx)) if tokens.len() >= max_ctx => {
                return Err(ServeError::Http(format!(
                    "prompt length {} exceeds or fills model max_context {}",
                    tokens.len(),
                    max_ctx
                )));
            }
            (Some(requested), Some(max_ctx)) => {
                let remaining = max_ctx.saturating_sub(tokens.len()).max(1);
                requested.clamp(1, MAX_TOKENS_LIMIT).min(remaining)
            }
            (None, Some(max_ctx)) => max_ctx.saturating_sub(tokens.len()).clamp(1, MAX_TOKENS_LIMIT),
            (Some(requested), None) => requested.clamp(1, MAX_TOKENS_LIMIT),
            (None, None) => MAX_TOKENS_LIMIT,
        };

        let default_spec = self.desc.default_speculative_draft_tokens.max(1);
        let eff_spec_draft = if cmd.speculative_draft_tokens <= 1 || default_spec <= 1 {
            1
        } else {
            cmd.speculative_draft_tokens.min(default_spec)
        };

        let arrival_seq = self.next_arrival_seq;
        self.next_arrival_seq += 1;
        let stop_sequences: Vec<String> = cmd.stop_sequences.into_iter().filter(|s| !s.is_empty()).collect();

        let validated = ValidatedGenerateRequest {
            session_id: cmd.session_id,
            tokens,
            prefix_keys,
            media_attachments: cmd.media_attachments,
            max_tokens: clamped_max_tokens,
            sampling: cmd.sampling,
            starts_in_think: cmd.starts_in_think,
            stop_sequences,
            priority: cmd.priority,
            speculative_draft_tokens: eff_spec_draft,
            tool_schemas: cmd.tool_schemas,
            suppress_tool_parsing: cmd.suppress_tool_parsing,
            tool_call_id_prefix: cmd.tool_call_id_prefix,
            parse_output_on_finish: cmd.parse_output_on_finish,
            arrival_seq,
            cancel: cmd.cancel,
            backpressure_timed_out: cmd.backpressure_timed_out,
            stream_tx: cmd.stream_tx,
        };

        // Resident-slot admission queue: admit up to `effective_max_resident_slots()` concurrent
        // active sessions, queueing overflow waiters without touching pool/VMM state or sending `Started`.
        let max_slots = self.effective_max_resident_slots();
        let slots_full = if max_slots <= 1 {
            self.pinned_active_session.is_some() || self.active_resident_count() >= 1
        } else {
            self.active_resident_count() >= max_slots
        };
        if slots_full {
            self.waiting_queue.push(validated);
            return Ok(());
        }

        let sid = validated.session_id.clone();
        self.activate_request(validated, now)?;
        if max_slots <= 1 && (self.prefill_reqs.contains_key(&sid) || self.decode_reqs.contains_key(&sid)) {
            self.pinned_active_session = Some(sid);
        }
        Ok(())
    }

    fn maybe_activate_next_waiter(&mut self, now: u64) {
        let max_slots = self.effective_max_resident_slots();
        if self.waiting_queue.is_empty() {
            return;
        }
        if max_slots <= 1 && self.pinned_active_session.is_some() {
            return;
        }

        while !self.waiting_queue.is_empty() && self.active_resident_count() < max_slots {
            let best_idx = self
                .waiting_queue
                .iter()
                .enumerate()
                .min_by_key(|(_, w)| (!w.priority.is_foreground(), w.arrival_seq))
                .map(|(i, _)| i)
                .expect("non-empty waiting_queue");
            let next = self.waiting_queue.remove(best_idx);
            if next.cancel.load(Ordering::Relaxed) || next.stream_tx.is_closed() {
                self.stats.requests_cancelled += 1;
                let _ = next.stream_tx.try_send(StreamEvent::Done {
                    finish_reason: FinishReason::Cancelled,
                    stop_sequence: None,
                    prompt_tokens: next.tokens.len(),
                    completion_tokens: 0,
                    parsed: None,
                    spec_stats: None,
                });
                continue;
            }
            let sid = next.session_id.clone();
            let err_tx = next.stream_tx.clone();
            match self.activate_request(next, now) {
                Ok(()) => {
                    if max_slots <= 1 && (self.prefill_reqs.contains_key(&sid) || self.decode_reqs.contains_key(&sid)) {
                        self.pinned_active_session = Some(sid);
                        break;
                    }
                }
                Err(e) => {
                    let _ = err_tx.try_send(StreamEvent::Error(e.to_string()));
                }
            }
        }
    }

    fn activate_request(&mut self, req: ValidatedGenerateRequest, now: u64) -> Result<(), ServeError> {
        let prompt_tokens = req.tokens.len();
        // Zero-unmatched safety: always evaluate at least the final prompt token through
        // `prefill_chunk` so fresh logits / token 0 are produced (never emitting a dummy token).
        let max_prefix_cap = prompt_tokens.saturating_sub(1);

        // Query physical residency BEFORE pool activation in ONE call so `token_count`,
        // `pending_prefill_tokens`, and incremental commits match physical device state from Chunk 0.
        let (pre_physical, preferred_cold_donor) = if max_prefix_cap > 0 {
            let info = self.backend.query_prompt_reuse(
                &req.session_id,
                &req.tokens[..max_prefix_cap],
                &req.prefix_keys[..max_prefix_cap],
            );
            let total = info.reusable_len.min(max_prefix_cap);
            let live = info.live_reusable_len.min(max_prefix_cap);
            let donor = if total > live { info.cold_donor } else { None };
            (total, donor)
        } else {
            (0, None)
        };

        let decode_headroom =
            self.compute_initial_decode_headroom(prompt_tokens, req.max_tokens, req.speculative_draft_tokens);
        let covers = |sid: &str, len: usize| self.backend.live_kv_covers(sid, &req.tokens[..len]);
        let reuse = kaze_edge_pool::PrefillReuse {
            max_reusable_prefix: Some(pre_physical),
            preferred_cold_donor: preferred_cold_donor.as_deref(),
            live_kv_covers: if self.pool.config().bytes_per_kv_token > 0 { Some(&covers) } else { None },
        };
        let act = self.pool.activate_session_keys_for_prefill_checked(
            &req.session_id,
            &req.prefix_keys,
            decode_headroom,
            reuse,
            now,
        )?;

        let hint_len = act.prefix_match.matched_tokens.min(max_prefix_cap);
        if hint_len > 0 {
            let _ = self.backend.session_control(SessionControlOp::SetPendingPrefixHint {
                session_id: &req.session_id,
                prefix_tokens: &req.tokens[..hint_len],
            });
        }
        let mut activation_bound = false;
        let act_report = match self.execute_pool_actions_with_resync_and_bind(
            &act.actions,
            Some((&req.session_id, &act.binding, &mut activation_bound)),
        ) {
            Ok(rep) => rep,
            Err(e) => {
                let _ = self
                    .backend
                    .session_control(SessionControlOp::ClearPendingPrefixHint { session_id: &req.session_id });
                self.sessions_awaiting_promote.remove(&req.session_id);
                if let Ok(rollback_acts) = self.pool.abort_prefill_session(&req.session_id, now) {
                    self.run_pool_actions_checked(&rollback_acts);
                }
                return Err(e);
            }
        };

        let awaiting_promote = self.sessions_awaiting_promote.contains(&req.session_id);
        if !awaiting_promote {
            let _ =
                self.backend.session_control(SessionControlOp::ClearPendingPrefixHint { session_id: &req.session_id });
        }

        // Re-verify LIVE physical VRAM residency AFTER pool actions so `cached_tokens` never
        // over-reports an unpromoted cold snapshot or a VMM-shrink-invalidated slot.
        let mut cached_tokens = act.prefix_match.matched_tokens.min(max_prefix_cap);
        let mut downgraded_prefix = false;
        let mut dg_cow_heritage: Vec<(u32, u32)> = Vec::new();
        if cached_tokens > 0 && !awaiting_promote {
            let post_physical = self
                .backend
                .query_prefix_reuse(&req.session_id, &req.tokens[..cached_tokens])
                .live_reusable_len
                .min(cached_tokens);
            if post_physical < cached_tokens {
                let dg_acts =
                    match self.pool.downgrade_session_prefix(&req.session_id, &req.prefix_keys[..post_physical], now) {
                        Ok(acts) => acts,
                        Err(e) => {
                            if let Ok(rollback_acts) = self.pool.abort_prefill_session(&req.session_id, now) {
                                self.run_pool_actions_checked(&rollback_acts);
                            }
                            return Err(e.into());
                        }
                    };
                if !dg_acts.is_empty() {
                    match self.execute_pool_actions_with_resync(&dg_acts) {
                        Ok(rep) => {
                            if let Some(pairs) = rep.cow_heritage.get(&req.session_id) {
                                dg_cow_heritage.extend_from_slice(pairs);
                            }
                        }
                        Err(e) => {
                            if let Ok(rollback_acts) = self.pool.abort_prefill_session(&req.session_id, now) {
                                self.run_pool_actions_checked(&rollback_acts);
                            }
                            return Err(e);
                        }
                    }
                }
                cached_tokens = post_physical;
                downgraded_prefix = true;
            }
        }

        if !activation_bound || downgraded_prefix {
            let final_binding = self.pool.session_binding(&req.session_id).unwrap_or(act.binding);
            let mut combined_cow: Vec<(u32, u32)> = Vec::new();
            if !activation_bound {
                if let Some(pairs) = act_report.cow_heritage.get(&req.session_id) {
                    combined_cow.extend_from_slice(pairs);
                }
            }
            combined_cow.extend_from_slice(&dg_cow_heritage);
            if let Err(e) = self.backend.apply_physical_op(PhysicalLayoutOp::BindSession {
                session_id: &req.session_id,
                binding: &final_binding,
                cow_copies: &combined_cow,
            }) {
                let _ = self
                    .backend
                    .session_control(SessionControlOp::ClearPendingPrefixHint { session_id: &req.session_id });
                self.sessions_awaiting_promote.remove(&req.session_id);
                if awaiting_promote {
                    if let Ok(dg_acts) = self.pool.downgrade_session_prefix(&req.session_id, &[], now) {
                        self.run_pool_actions_checked(&dg_acts);
                    }
                }
                if let Ok(rollback_acts) = self.pool.abort_prefill_session(&req.session_id, now) {
                    self.run_pool_actions_checked(&rollback_acts);
                }
                return Err(e);
            }
        }

        let mut pending_events = VecDeque::new();
        let mut backpressure_since = None;
        if !awaiting_promote {
            match enqueue_stream_event(
                &mut pending_events,
                &mut backpressure_since,
                &req.stream_tx,
                StreamEvent::Started { prompt_tokens, cached_tokens },
            ) {
                SendOutcome::Closed | SendOutcome::Overflow => {
                    self.stats.requests_cancelled += 1;
                    if let Ok(rollback_acts) = self.pool.abort_prefill_session(&req.session_id, now) {
                        self.run_pool_actions_checked(&rollback_acts);
                    }
                    return Ok(());
                }
                SendOutcome::Delivered | SendOutcome::Buffered => {}
            }
        }

        let unmatched_len = prompt_tokens.saturating_sub(cached_tokens);
        let sid = req.session_id.clone();
        let inflight = InFlightRequest {
            session_id: req.session_id,
            tokens: req.tokens,
            prefix_keys: req.prefix_keys,
            media_attachments: req.media_attachments,
            unmatched_start: cached_tokens,
            max_tokens: req.max_tokens,
            sampling: req.sampling,
            starts_in_think: req.starts_in_think,
            stop_sequences: req.stop_sequences,
            stop_pending: String::new(),
            priority: req.priority,
            speculative_draft_tokens: req.speculative_draft_tokens,
            tool_schemas: req.tool_schemas,
            suppress_tool_parsing: req.suppress_tool_parsing,
            tool_call_id_prefix: req.tool_call_id_prefix,
            parse_output_on_finish: req.parse_output_on_finish,
            decode_steps_done: 0,
            spec_stats: None,
            generated_text: String::new(),
            ready_at: Instant::now(),
            awaiting_promote,
            cancel: req.cancel,
            backpressure_timed_out: req.backpressure_timed_out,
            stream_tx: req.stream_tx,
            pending_events,
            backpressure_since,
        };

        if awaiting_promote {
            // Defer `slicer.enqueue_prefill(...)` until `IoCompletion::Promote` completes so
            // `PrefillTimeSlicer` never pops/drops a prefill chunk while async restore is running.
            self.prefill_reqs.insert(sid, inflight);
        } else if unmatched_len > 0 {
            let numeric_prio = if inflight.priority.is_foreground() { 10 } else { 1 };
            self.slicer.enqueue_prefill(PrefillJob::with_request_priority(
                sid.clone(),
                unmatched_len,
                numeric_prio,
                inflight.priority,
            ));
            self.prefill_reqs.insert(sid, inflight);
        } else {
            self.decode_reqs.insert(sid, inflight);
        }
        Ok(())
    }

    fn select_single_slot_session(&self) -> Option<String> {
        let best_from = |map: &BTreeMap<String, InFlightRequest>| -> Option<String> {
            map.values()
                .filter(|r| {
                    !r.cancel.load(Ordering::Relaxed)
                        && !r.is_backpressured()
                        && !self.sessions_awaiting_promote.contains(&r.session_id)
                })
                .min_by_key(|r| (!r.priority.is_foreground(), r.ready_at, r.session_id.as_str()))
                .map(|r| r.session_id.clone())
        };
        best_from(&self.decode_reqs).or_else(|| best_from(&self.prefill_reqs))
    }

    fn step_once(&mut self) {
        let now = self.now_ms();
        if self.is_single_slot() {
            if let Some(ref sid) = self.pinned_active_session {
                if !self.prefill_reqs.contains_key(sid) && !self.decode_reqs.contains_key(sid) {
                    self.pinned_active_session = None;
                }
            }
            if self.pinned_active_session.is_none() {
                self.pinned_active_session = self.select_single_slot_session();
            }
            let Some(sid) = self.pinned_active_session.clone() else {
                return;
            };
            if self.sessions_awaiting_promote.contains(&sid) {
                return;
            }
            if let Some(r) = self.decode_reqs.get(&sid) {
                if r.is_backpressured() {
                    return;
                }
                self.execute_decode_step(vec![sid], now);
                return;
            }
            if let Some(r) = self.prefill_reqs.get(&sid) {
                if r.is_backpressured() {
                    return;
                }
            }
            if let Some(chunk) = self.slicer.next_chunk_for_session(&sid) {
                self.execute_prefill_step(chunk, now);
            }
            return;
        }
        let residency = self.live_expert_residency();

        // Anti-expert-union-avalanche concurrency gate (skips backpressured / promoting sessions):
        let decode_cands: Vec<DecodeCandidate> = self
            .decode_reqs
            .values()
            .filter(|r| {
                !r.cancel.load(Ordering::Relaxed)
                    && !r.is_backpressured()
                    && !self.sessions_awaiting_promote.contains(&r.session_id)
            })
            .map(|r| DecodeCandidate {
                session_id: r.session_id.clone(),
                speculative_draft_tokens: r.speculative_draft_tokens,
                priority: if r.priority.is_foreground() { 10 } else { 1 },
                waiting_ms: r.ready_at.elapsed().as_millis() as u64,
                token_count: r.tokens.len(),
            })
            .collect();

        let decision =
            self.gate.select_decode_batch(&decode_cands, residency, |a, b| self.pool.shared_prefix_tokens(a, b));
        self.stats.anti_avalanche_deferrals += decision.deferred_sessions.len() as u64;

        // Wire `background_budget_ready()` so `RequestPriority::Background` prefills make bounded
        // progress under continuous foreground decode.
        let background_budget_permits = self.slicer.background_budget_ready();
        let Some(step) = self.slicer.decide_with_priority(&decision.selected_sessions, background_budget_permits)
        else {
            return;
        };

        match step {
            ScheduledStep::Prefill(chunk) => self.execute_prefill_step(chunk, now),
            ScheduledStep::Decode { active_sessions } => self.execute_decode_step(active_sessions, now),
        }
    }

    fn execute_prefill_step(&mut self, chunk: kaze_edge_pool::PrefillChunkPlan, now: u64) {
        let (is_cancelled, abs_start, abs_end, req_cancel) = match self.prefill_reqs.get(&chunk.session_id) {
            Some(req) => (
                req.cancel.load(Ordering::Relaxed) || req.stream_tx.is_closed(),
                req.unmatched_start + chunk.token_offset,
                (req.unmatched_start + chunk.token_offset + chunk.chunk_tokens).min(req.tokens.len()),
                Arc::clone(&req.cancel),
            ),
            None => return,
        };
        if is_cancelled {
            self.cancel_prefill_session(&chunk.session_id, now);
            return;
        }

        // Publish per-request cancel flag to `SchedulerHandle::shutdown()` so `SIGINT`/`SIGTERM`
        // cancels multi-pass backend prefill loops immediately.
        if let Ok(mut guard) = self.active_prefill_cancel.lock() {
            *guard = Some(Arc::clone(&req_cancel));
        }
        if self.shutdown_flag.load(Ordering::Acquire) {
            req_cancel.store(true, Ordering::Release);
            if let Ok(mut guard) = self.active_prefill_cancel.lock() {
                *guard = None;
            }
            self.cancel_prefill_session(&chunk.session_id, now);
            return;
        }

        let chunk_t0 = Instant::now();
        let res = (|| {
            let req = self.prefill_reqs.get_mut(&chunk.session_id).expect("live prefill request");
            // Wait for physical activation and any asynchronous restore. Only the first chunk
            // prepares media. The backend stages each participating image next to its consumer.
            if !req.media_attachments.is_empty() {
                self.backend.encode_vision(&req.session_id, &req.media_attachments, &req.prefix_keys)?;
                req.media_attachments.clear();
            }
            self.backend.prefill_chunk(&PrefillChunkRequest {
                session_id: &chunk.session_id,
                expected_prefix: &req.tokens[..abs_start],
                tokens: &req.tokens[abs_start..abs_end],
                token_offset: abs_start,
                is_final_chunk: chunk.is_final_chunk,
                sampling: req.sampling,
                cancel: &req.cancel,
            })
        })();
        if let Ok(mut guard) = self.active_prefill_cancel.lock() {
            *guard = None;
        }

        if req_cancel.load(Ordering::Relaxed) || self.shutdown_flag.load(Ordering::Acquire) {
            self.cancel_prefill_session(&chunk.session_id, now);
            return;
        }

        if let Err(e) = res {
            self.abort_prefill_with_error(&chunk.session_id, e.to_string(), now);
            return;
        }

        let processed = abs_end.saturating_sub(abs_start);
        let elapsed_ms = chunk_t0.elapsed().as_secs_f64() * 1000.0;
        self.slicer.observe_prefill_throughput(processed, elapsed_ms);
        self.stats.prefill_chunks_executed += 1;
        self.stats.prefill_tokens_processed += processed as u64;
        if let Some(ref sink) = self.trace_sink {
            while let Some(sample) = self.backend.take_last_step_trace() {
                sink.record_step(&sample);
            }
        }

        // Commit ONLY the tokens whose prefill chunk has actually completed into RadixPrefixTree.
        if let Some(req) = self.prefill_reqs.get(&chunk.session_id) {
            let _ = self.pool.commit_session_keys(&chunk.session_id, &req.prefix_keys[..abs_end], now);
        }

        if chunk.is_final_chunk {
            if let Some(mut finished_pf) = self.prefill_reqs.remove(&chunk.session_id) {
                if finished_pf.cancel.load(Ordering::Relaxed) || finished_pf.stream_tx.is_closed() {
                    self.clear_pinned_if_matches(&chunk.session_id);
                    let _ =
                        self.backend.session_control(SessionControlOp::AbortPrefill { session_id: &chunk.session_id });
                    self.stats.requests_cancelled += 1;
                    if let Ok(acts) = self.pool.abort_prefill_session(&chunk.session_id, now) {
                        self.finish_and_run_pool_actions(&chunk.session_id, &acts);
                    }
                    let _ = finished_pf.stream_tx.try_send(StreamEvent::Done {
                        finish_reason: FinishReason::Cancelled,
                        stop_sequence: None,
                        prompt_tokens: finished_pf.tokens.len(),
                        completion_tokens: 0,
                        parsed: None,
                        spec_stats: None,
                    });
                    return;
                }
                finished_pf.ready_at = Instant::now();
                self.decode_reqs.insert(chunk.session_id, finished_pf);
            }
        }
    }

    fn execute_decode_step(&mut self, active_sessions: Vec<String>, now: u64) {
        let mut ready_sessions = Vec::with_capacity(active_sessions.len());

        for sid in active_sessions {
            // Check client-disconnect cancellation BEFORE executing EVERY decode step!
            let cancelled =
                self.decode_reqs.get(&sid).is_some_and(|r| r.cancel.load(Ordering::Relaxed) || r.stream_tx.is_closed());
            if cancelled {
                self.cancel_decode_session(&sid, now);
                continue;
            }

            let needed_tokens = match self.decode_reqs.get(&sid) {
                Some(r) => {
                    let remaining_gen = r.max_tokens.saturating_sub(r.decode_steps_done).max(1);
                    // Speculative verification runs a full `block_k` verify step whenever
                    // `remaining_gen >= 2`, so reserve KV pages for all `block_k` positions
                    // (clamped to `max_context`) rather than truncating to `remaining_gen`.
                    let step_lookahead = if r.speculative_draft_tokens > 1 && remaining_gen >= 2 {
                        r.speculative_draft_tokens
                    } else {
                        1
                    };
                    let mut needed = r.tokens.len().saturating_add(step_lookahead);
                    // Never request KV capacity past `max_context`.
                    if let Some(max_ctx) = self.desc.max_context_tokens {
                        needed = needed.min(max_ctx);
                    }
                    needed
                }
                None => continue,
            };

            let prev_slot = self.pool.session_slot(&sid);
            let prev_pt_len = self.pool.session_page_table(&sid).map(|pt| pt.len());
            match self.pool.ensure_session_kv_capacity(&sid, needed_tokens, now) {
                Ok(grow_acts) => {
                    let report = if grow_acts.is_empty() {
                        ActionExecReport::default()
                    } else {
                        match self.execute_pool_actions_inner(&grow_acts, None) {
                            Ok(rep) => rep,
                            Err((e, _mutated)) => {
                                self.stats.pool_action_errors += 1;
                                if let Some(prev_len) = prev_pt_len {
                                    self.pool.trim_session_pages_to(&sid, prev_len);
                                }
                                self.resync_vmm_after_action_error();
                                self.abort_decode_with_error(&sid, e.to_string(), now);
                                continue;
                            }
                        }
                    };
                    let cow_for_sid = report.cow_heritage.get(&sid).map(Vec::as_slice).unwrap_or(&[]);
                    let cur_slot = self.pool.session_slot(&sid);
                    let cur_pt_len = self.pool.session_page_table(&sid).map(|pt| pt.len());
                    if cur_slot != prev_slot
                        || cur_pt_len != prev_pt_len
                        || !cow_for_sid.is_empty()
                        || report.had_compaction
                    {
                        if let Some(nb) = self.pool.session_binding(&sid) {
                            if let Err(e) = self.backend.apply_physical_op(PhysicalLayoutOp::BindSession {
                                session_id: &sid,
                                binding: &nb,
                                cow_copies: cow_for_sid,
                            }) {
                                self.abort_decode_with_error(&sid, e.to_string(), now);
                                continue;
                            }
                        }
                    }
                }
                Err(e) => {
                    self.abort_decode_with_error(&sid, e.to_string(), now);
                    continue;
                }
            }
            ready_sessions.push(sid);
        }

        if ready_sessions.is_empty() {
            return;
        }

        let use_batched = ready_sessions.len() > 1 && self.desc.capabilities.supports_batched_decode;
        if use_batched {
            let mut batch_items = Vec::with_capacity(ready_sessions.len());
            for sid in &ready_sessions {
                let Some(r) = self.decode_reqs.get(sid) else {
                    continue;
                };
                let (slot_id, page_table) = match self.pool.session_binding(sid) {
                    Some(b) => (b.slot_id, b.page_table),
                    None => (None, Vec::new()),
                };
                batch_items.push(BatchDecodeItem {
                    session_id: sid.clone(),
                    slot_id,
                    page_table,
                    step_idx: r.decode_steps_done,
                    max_tokens: r.max_tokens,
                    sampling: r.sampling,
                    max_burst: r.speculative_draft_tokens.max(1),
                });
            }
            if batch_items.is_empty() {
                return;
            }
            let batch_results = match self.backend.decode_batch(&batch_items) {
                Ok(v) => v,
                Err(e) => {
                    let msg = e.to_string();
                    for item in &batch_items {
                        self.abort_decode_with_error(&item.session_id, msg.clone(), now);
                    }
                    return;
                }
            };
            // Increment `decode_steps_executed` ONCE per true GPU batched decode launch across B
            // sequences — NEVER when emitting only zero-GPU-launch prefill-end `tok0`.
            if batch_results.iter().any(|r| r.exec_meta.gpu_launched) {
                self.stats.decode_steps_executed += 1;
                if let Some(ref sink) = self.trace_sink {
                    if let Some(sample) =
                        batch_results.iter().filter(|r| r.exec_meta.gpu_launched).find_map(|r| r.exec_meta.step_trace)
                    {
                        sink.record_step(&sample);
                    }
                }
            }

            let mut results_by_sid: BTreeMap<String, crate::backend::BatchDecodeResult> =
                batch_results.into_iter().map(|r| (r.session_id.clone(), r)).collect();
            for sid in ready_sessions {
                match results_by_sid.remove(&sid) {
                    Some(res) if !res.outputs.is_empty() => {
                        self.record_spec_decode_meta(&sid, res.exec_meta);
                        self.process_decode_outputs(&sid, res.outputs, now);
                    }
                    _ => self.abort_decode_with_error(&sid, "decode_batch returned zero tokens".into(), now),
                }
            }
            return;
        }

        for sid in ready_sessions {
            let item = match self.decode_reqs.get(&sid) {
                Some(r) => {
                    let (slot_id, page_table) = match self.pool.session_binding(&sid) {
                        Some(b) => (b.slot_id, b.page_table),
                        None => (None, Vec::new()),
                    };
                    BatchDecodeItem {
                        session_id: sid.clone(),
                        slot_id,
                        page_table,
                        step_idx: r.decode_steps_done,
                        max_tokens: r.max_tokens,
                        sampling: r.sampling,
                        max_burst: r.speculative_draft_tokens.max(1),
                    }
                }
                None => continue,
            };
            let res = match self.backend.decode_batch(std::slice::from_ref(&item)) {
                Ok(mut v) => match v.pop() {
                    Some(r) if !r.outputs.is_empty() => r,
                    _ => {
                        self.abort_decode_with_error(&sid, "decode_step_batch returned zero tokens".into(), now);
                        continue;
                    }
                },
                Err(e) => {
                    self.abort_decode_with_error(&sid, e.to_string(), now);
                    continue;
                }
            };
            if res.exec_meta.gpu_launched {
                self.stats.decode_steps_executed += 1;
                if let Some(ref sink) = self.trace_sink {
                    if let Some(ref sample) = res.exec_meta.step_trace {
                        sink.record_step(sample);
                    }
                }
            }
            self.record_spec_decode_meta(&sid, res.exec_meta);
            self.process_decode_outputs(&sid, res.outputs, now);
        }
    }

    fn record_spec_decode_meta(&mut self, sid: &str, meta: crate::backend::DecodeExecutionMeta) {
        if !meta.is_speculative {
            return;
        }
        let acc = u64::from(meta.spec_accepted_tokens.max(1));
        self.stats.spec_decode_steps += 1;
        self.stats.spec_accepted_tokens = self.stats.spec_accepted_tokens.saturating_add(acc);
        self.stats.mean_accept_len = self.stats.spec_stats().mean_accept_len();
        if let Some(req) = self.decode_reqs.get_mut(sid) {
            let stats = req.spec_stats.get_or_insert_default();
            stats.spec_decode_steps += 1;
            stats.spec_accepted_tokens = stats.spec_accepted_tokens.saturating_add(acc);
        }
    }

    fn process_decode_outputs(&mut self, sid: &str, outputs: Vec<DecodeStepOutput>, _now: u64) {
        let total_emitted = outputs.len();
        let mut consumed = 0usize;
        let mut finish_outcome: Option<(FinishReason, Option<String>, bool, bool)> = None;

        for out in outputs {
            consumed += 1;
            let (token_id, text, mut finish_reason, logprob) = (out.token_id, out.text, out.finish_reason, out.logprob);

            let Some(req) = self.decode_reqs.get_mut(sid) else {
                break;
            };
            req.decode_steps_done += 1;
            self.stats.decode_tokens_generated += 1;
            req.tokens.push(token_id);
            req.prefix_keys.push(PrefixKey::text(token_id));

            // Honor `ignore_eos` and `min_tokens` on backend EOS stop.
            if finish_reason == Some(FinishReason::Stop)
                && (req.sampling.ignore_eos || req.decode_steps_done < req.sampling.min_tokens)
                && req.decode_steps_done < req.max_tokens
            {
                finish_reason = None;
            }

            // Fast-path empty `stop_sequences`: zero `stop_pending` copies or `drain().collect()`.
            let (mut emit_text, matched_stop) = if req.stop_sequences.is_empty() {
                if !text.is_empty() {
                    req.generated_text.push_str(&text);
                }
                (text, None)
            } else {
                let mut emitted = String::new();
                let mut matched: Option<String> = None;
                if !text.is_empty() {
                    req.stop_pending.push_str(&text);
                }
                if let Some((cut_at, matched_seq)) = find_earliest_stop_match(&req.stop_pending, &req.stop_sequences) {
                    emitted = req.stop_pending[..cut_at].to_string();
                    matched = Some(matched_seq.to_string());
                    req.stop_pending.clear();
                    req.generated_text.push_str(&emitted);
                    finish_reason = Some(FinishReason::Stop);
                } else if !req.stop_pending.is_empty() {
                    let keep = longest_suffix_matching_prefix(&req.stop_pending, &req.stop_sequences);
                    let safe_len = req.stop_pending.len().saturating_sub(keep);
                    if safe_len > 0 {
                        emitted = req.stop_pending.drain(..safe_len).collect();
                        req.generated_text.push_str(&emitted);
                    }
                }
                (emitted, matched)
            };

            let mut client_disconnected = req.cancel.load(Ordering::Relaxed);
            let mut final_reason = if client_disconnected {
                Some(FinishReason::Cancelled)
            } else if let Some(r) = finish_reason {
                Some(r)
            } else if req.decode_steps_done >= req.max_tokens {
                Some(FinishReason::Length)
            } else {
                None
            };

            // On non-stop completion, flush any buffered suffix that could no longer form a stop sequence.
            if final_reason.is_some()
                && final_reason != Some(FinishReason::Cancelled)
                && matched_stop.is_none()
                && !req.stop_pending.is_empty()
            {
                let tail = std::mem::take(&mut req.stop_pending);
                req.generated_text.push_str(&tail);
                emit_text.push_str(&tail);
            }

            let mut backpressure_overflow = false;
            if !client_disconnected && (!emit_text.is_empty() || logprob.is_some()) {
                match enqueue_stream_event(
                    &mut req.pending_events,
                    &mut req.backpressure_since,
                    &req.stream_tx,
                    StreamEvent::Token { token_id, text: emit_text, logprob },
                ) {
                    SendOutcome::Closed => {
                        client_disconnected = true;
                        final_reason = Some(FinishReason::Cancelled);
                    }
                    SendOutcome::Overflow => {
                        req.backpressure_timed_out.store(true, Ordering::Release);
                        backpressure_overflow = true;
                        final_reason = Some(FinishReason::Cancelled);
                    }
                    SendOutcome::Delivered | SendOutcome::Buffered => {}
                }
            }

            if let Some(reason) = final_reason {
                finish_outcome = Some((reason, matched_stop, client_disconnected, backpressure_overflow));
                break;
            }
        }

        if let Some((mut reason, matched_stop, client_disconnected, backpressure_overflow)) = finish_outcome {
            if consumed < total_emitted {
                // Pass exact `discarded_tokens = total_emitted - consumed`!
                let discarded_tokens = total_emitted.saturating_sub(consumed);
                let _ = self
                    .backend
                    .session_control(SessionControlOp::TruncateGeneration { session_id: sid, discarded_tokens });
            }
            let mut done_req = self.decode_reqs.remove(sid).expect("req exists");
            self.clear_pinned_if_matches(sid);
            self.sessions_awaiting_promote.remove(sid);

            // Single-pass parse for tool-call finish-reason derivation & non-streaming.
            let mut effective_chat_cfg = self.desc.chat_config.clone();
            if done_req.suppress_tool_parsing {
                effective_chat_cfg.tool_parser = Some(ToolParser::None);
            }
            let tool_parser_active = effective_chat_cfg.tool_parser.unwrap_or(ToolParser::None) != ToolParser::None;
            let parsed_for_done = if done_req.parse_output_on_finish || tool_parser_active {
                let parsed = parse_assistant_output_with_schemas(
                    &effective_chat_cfg,
                    &done_req.generated_text,
                    done_req.starts_in_think,
                    &done_req.tool_schemas,
                    done_req.tool_call_id_prefix.as_deref(),
                );
                if tool_parser_active {
                    if reason == FinishReason::Stop && matched_stop.is_none() && !parsed.tool_calls.is_empty() {
                        reason = FinishReason::ToolCalls;
                    } else if reason == FinishReason::ToolCalls && parsed.tool_calls.is_empty() {
                        reason = FinishReason::Stop;
                    }
                } else if done_req.suppress_tool_parsing && reason == FinishReason::ToolCalls {
                    reason = FinishReason::Stop;
                }
                done_req.parse_output_on_finish.then_some(parsed)
            } else {
                if done_req.suppress_tool_parsing && reason == FinishReason::ToolCalls {
                    reason = FinishReason::Stop;
                }
                None
            };

            let finish_now = self.now_ms();
            let prompt_tokens = done_req.tokens.len().saturating_sub(done_req.decode_steps_done);
            let _ = self.pool.commit_session_keys(sid, &done_req.prefix_keys, finish_now);
            if let Ok(acts) = self.pool.on_finish(sid, reason, finish_now) {
                self.finish_and_run_pool_actions(sid, &acts);
            }
            if reason == FinishReason::Cancelled {
                self.stats.requests_cancelled += 1;
            } else {
                self.stats.requests_completed += 1;
            }

            let done_ev = StreamEvent::Done {
                finish_reason: reason,
                stop_sequence: matched_stop,
                prompt_tokens,
                completion_tokens: done_req.decode_steps_done,
                parsed: parsed_for_done,
                spec_stats: done_req.spec_stats,
            };
            if backpressure_overflow {
                let _ = enqueue_stream_event(
                    &mut done_req.pending_events,
                    &mut done_req.backpressure_since,
                    &done_req.stream_tx,
                    StreamEvent::Error("stream backpressure queue limit exceeded".into()),
                );
                self.handoff_draining_if_needed(done_req);
            } else if client_disconnected || reason == FinishReason::Cancelled {
                let _ = done_req.stream_tx.try_send(done_ev);
            } else {
                let _ = enqueue_stream_event(
                    &mut done_req.pending_events,
                    &mut done_req.backpressure_since,
                    &done_req.stream_tx,
                    done_ev,
                );
                self.handoff_draining_if_needed(done_req);
            }
        } else if let Some(req) = self.decode_reqs.get_mut(sid) {
            // Refresh `ready_at` after each decode step so equal-priority sessions round-robin
            // fairly under `ConcurrencyGate` instead of degenerating into FIFO.
            req.ready_at = Instant::now();
        }
    }

    fn execute_pool_actions_inner(
        &mut self,
        actions: &[PoolAction],
        mut pending_bind: Option<(&str, &SessionPhysicalBinding, &mut bool)>,
    ) -> Result<ActionExecReport, (ServeError, bool)> {
        let kv_state_name = self.pool.vmm().config().kv_state_name.clone();
        let gdn_state_name = self.pool.vmm().config().gdn_state_name.clone();
        let expert_state_name = self.pool.vmm().config().expert_cache_state_name.clone();
        let offload_async_io = self.pool.supports_device_state_demote();
        let mut expert_changed = false;
        let mut batch_released_bindings: BTreeMap<String, SessionPhysicalBinding> = BTreeMap::new();
        let mut report = ActionExecReport::default();

        let mut i = 0usize;
        while i < actions.len() {
            match &actions[i] {
                PoolAction::CowCopyKvPages { session_id, copies } => {
                    if !copies.is_empty() {
                        self.backend
                            .apply_physical_op(PhysicalLayoutOp::CowCopyKvPages { copies })
                            .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                        report.cow_heritage.entry(session_id.clone()).or_default().extend(copies.iter().copied());
                    }
                }
                PoolAction::CompactKvPages(moves) => {
                    if !moves.is_empty() {
                        self.backend
                            .apply_physical_op(PhysicalLayoutOp::CompactKvPages { moves })
                            .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                        report.had_compaction = true;
                        for pairs in report.cow_heritage.values_mut() {
                            remap_cow_pairs(pairs, moves);
                        }
                    }
                }
                PoolAction::CompactRecurrentSlots(moves) => {
                    if !moves.is_empty() {
                        self.backend
                            .apply_physical_op(PhysicalLayoutOp::CompactRecurrentSlots { moves })
                            .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                        report.had_compaction = true;
                    }
                }
                PoolAction::VmmResize(r) => {
                    self.stats.vmm_resizes += 1;
                    match r {
                        VmmResizeAction::ShrinkState { state_name, target_bytes, shrink_tail_first, .. } => {
                            if kv_state_name.as_deref() == Some(state_name.as_str())
                                || gdn_state_name.as_deref() == Some(state_name.as_str())
                            {
                                if let Some((psid, pbind, bound_flag)) = pending_bind.as_mut() {
                                    let layout_pending_later = actions[i + 1..].iter().any(|a| {
                                        matches!(a, PoolAction::CowCopyKvPages { session_id, .. } if session_id == *psid)
                                            || matches!(
                                                a,
                                                PoolAction::CompactKvPages(_) | PoolAction::CompactRecurrentSlots(_)
                                            )
                                    });
                                    if !**bound_flag && !layout_pending_later {
                                        let cur_bind =
                                            self.pool.session_binding(psid).unwrap_or_else(|| (*pbind).clone());
                                        let cow_slice =
                                            report.cow_heritage.get(*psid).map(Vec::as_slice).unwrap_or(&[]);
                                        self.backend
                                            .apply_physical_op(PhysicalLayoutOp::BindSession {
                                                session_id: psid,
                                                binding: &cur_bind,
                                                cow_copies: cow_slice,
                                            })
                                            .map_err(|e| (e, report.mutated_backend))?;
                                        report.mutated_backend = true;
                                        **bound_flag = true;
                                    }
                                }
                            }
                            let actual = self
                                .backend
                                .apply_vmm_op(VmmBackendOp::ResizeState {
                                    state_name,
                                    target_bytes: *target_bytes,
                                    shrink_tail_first: *shrink_tail_first,
                                })
                                .map_err(|e| (e, report.mutated_backend))?;
                            report.mutated_backend = true;
                            if actual > *target_bytes {
                                return Err((
                                    ServeError::Backend(format!(
                                        "VMM shrink for state `{state_name}` clamped above target: requested <= {target_bytes} B, actual {actual} B"
                                    )),
                                    report.mutated_backend,
                                ));
                            }
                            if expert_state_name.as_deref() == Some(state_name.as_str()) {
                                expert_changed = true;
                            }
                        }
                        VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                            let actual = self
                                .backend
                                .apply_vmm_op(VmmBackendOp::ResizeState {
                                    state_name,
                                    target_bytes: *target_bytes,
                                    shrink_tail_first: false,
                                })
                                .map_err(|e| (e, report.mutated_backend))?;
                            report.mutated_backend = true;
                            if actual < *target_bytes {
                                return Err((
                                    ServeError::Backend(format!(
                                        "VMM grow for state `{state_name}` clamped below target: requested >= {target_bytes} B, actual {actual} B"
                                    )),
                                    report.mutated_backend,
                                ));
                            }
                            if expert_state_name.as_deref() == Some(state_name.as_str()) {
                                expert_changed = true;
                            }
                        }
                        VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes } => {
                            let _ = self
                                .backend
                                .apply_vmm_op(VmmBackendOp::SyncStateCapacity {
                                    state_name,
                                    active_bytes: *active_bytes,
                                })
                                .map_err(|e| (e, report.mutated_backend))?;
                            report.mutated_backend = true;
                        }
                    }
                }
                PoolAction::ScheduleDramWriteThrough { session_id, kv_bytes, gdn_bytes } => {
                    if let Some((psid, pbind, bound_flag)) = pending_bind.as_mut() {
                        if !**bound_flag && *psid == session_id.as_str() {
                            let layout_pending_later = actions[i + 1..].iter().any(|a| {
                                matches!(a, PoolAction::CowCopyKvPages { session_id: s, .. } if s == *psid)
                                    || matches!(a, PoolAction::CompactKvPages(_) | PoolAction::CompactRecurrentSlots(_))
                            });
                            if !layout_pending_later {
                                let cur_bind = self.pool.session_binding(psid).unwrap_or_else(|| (*pbind).clone());
                                let cow_slice = report.cow_heritage.get(*psid).map(Vec::as_slice).unwrap_or(&[]);
                                self.backend
                                    .apply_physical_op(PhysicalLayoutOp::BindSession {
                                        session_id: psid,
                                        binding: &cur_bind,
                                        cow_copies: cow_slice,
                                    })
                                    .map_err(|e| (e, report.mutated_backend))?;
                                report.mutated_backend = true;
                                **bound_flag = true;
                            }
                        }
                    }
                    let binding = self.pool.session_binding(session_id);
                    if offload_async_io {
                        self.dispatch_io_job(
                            session_id,
                            IoJob::WriteThrough {
                                session_id: session_id.clone(),
                                kv_bytes: *kv_bytes,
                                gdn_bytes: *gdn_bytes,
                                binding,
                            },
                        )
                        .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                    } else {
                        let _ = self
                            .backend
                            .transfer_session(SessionTransferOp::WriteThroughDram {
                                session_id,
                                kv_bytes: *kv_bytes,
                                gdn_bytes: *gdn_bytes,
                                binding: binding.as_ref(),
                            })
                            .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                        let _ = self.pool.on_write_through_complete(session_id);
                    }
                }
                PoolAction::DemoteToDram { session_id, kv_bytes, gdn_bytes, already_written_through } => {
                    self.stats.dram_demotions += 1;
                    let binding = self.pool.take_released_binding(session_id);
                    if let Some(ref b) = binding {
                        batch_released_bindings.insert(session_id.clone(), b.clone());
                    }
                    // If `session_id` is still awaiting async `RestoreFromNvme`, its VRAM slot has
                    // never been populated yet; skip copying empty VRAM over the cold snapshot and
                    // invalidate the pending promote generation so `IoCompletion::Promote` leaves
                    // the restored snapshot intact in DRAM (matching `SessionState::DramCold`).
                    if self.sessions_awaiting_promote.remove(session_id) {
                        self.pending_promote_gens.remove(session_id);
                        i += 1;
                        continue;
                    }
                    let _ = self
                        .backend
                        .transfer_session(SessionTransferOp::DemoteToDram {
                            session_id,
                            kv_bytes: *kv_bytes,
                            gdn_bytes: *gdn_bytes,
                            already_written_through: *already_written_through,
                            binding: binding.as_ref(),
                        })
                        .map_err(|e| (e, report.mutated_backend))?;
                    report.mutated_backend = true;
                }
                PoolAction::SpillToNvme { session_id, path, total_bytes, .. } => {
                    self.stats.nvme_spills += 1;
                    let binding = self
                        .pool
                        .take_released_binding(session_id)
                        .or_else(|| batch_released_bindings.get(session_id).cloned());
                    if offload_async_io {
                        self.dispatch_io_job(
                            session_id,
                            IoJob::SpillToNvme {
                                session_id: session_id.clone(),
                                path: path.clone(),
                                total_bytes: *total_bytes,
                                binding,
                            },
                        )
                        .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                    } else {
                        let _ = self
                            .backend
                            .transfer_session(SessionTransferOp::SpillToNvme {
                                session_id,
                                path: Path::new(path),
                                total_bytes: *total_bytes,
                                binding: binding.as_ref(),
                            })
                            .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                    }
                }
                PoolAction::PromoteFromNvme { session_id, path, total_bytes } => {
                    self.stats.nvme_restores += 1;
                    if let Some((psid, pbind, bound_flag)) = pending_bind.as_mut() {
                        if !**bound_flag && *psid == session_id.as_str() {
                            let cur_bind = self.pool.session_binding(psid).unwrap_or_else(|| (*pbind).clone());
                            let cow_slice = report.cow_heritage.get(*psid).map(Vec::as_slice).unwrap_or(&[]);
                            self.backend
                                .apply_physical_op(PhysicalLayoutOp::BindSession {
                                    session_id: psid,
                                    binding: &cur_bind,
                                    cow_copies: cow_slice,
                                })
                                .map_err(|e| (e, report.mutated_backend))?;
                            report.mutated_backend = true;
                            **bound_flag = true;
                        }
                    }
                    let binding = self.pool.session_binding(session_id);
                    if offload_async_io {
                        let then_promote_dram = match actions.get(i + 1) {
                            Some(PoolAction::PromoteFromDram { session_id: next_sid, kv_bytes, gdn_bytes })
                                if next_sid == session_id =>
                            {
                                self.stats.dram_promotions += 1;
                                i += 1;
                                Some((*kv_bytes, *gdn_bytes))
                            }
                            _ => None,
                        };
                        self.next_promote_gen = self.next_promote_gen.wrapping_add(1).max(1);
                        let promote_gen = self.next_promote_gen;
                        self.dispatch_io_job(
                            session_id,
                            IoJob::PromoteFromNvme {
                                session_id: session_id.clone(),
                                promote_gen,
                                path: path.clone(),
                                total_bytes: *total_bytes,
                                binding,
                                then_promote_dram,
                            },
                        )
                        .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                        *self.pending_promote_counts.entry(session_id.clone()).or_insert(0) += 1;
                        self.sessions_awaiting_promote.insert(session_id.clone());
                        self.pending_promote_gens.insert(session_id.clone(), promote_gen);
                    } else {
                        let _ = self
                            .backend
                            .transfer_session(SessionTransferOp::RestoreFromNvme {
                                session_id,
                                path: Path::new(path),
                                total_bytes: *total_bytes,
                                binding: binding.as_ref(),
                            })
                            .map_err(|e| (e, report.mutated_backend))?;
                        report.mutated_backend = true;
                    }
                }
                PoolAction::PromoteFromDram { session_id, kv_bytes, gdn_bytes } => {
                    self.stats.dram_promotions += 1;
                    let binding = self.pool.session_binding(session_id);
                    let mut already_bound = false;
                    if let Some((psid, pbind, bound_flag)) = pending_bind.as_mut() {
                        if !**bound_flag && *psid == session_id.as_str() {
                            let cur_bind = binding.clone().unwrap_or_else(|| (*pbind).clone());
                            let cow_slice = report.cow_heritage.get(*psid).map(Vec::as_slice).unwrap_or(&[]);
                            self.backend
                                .apply_physical_op(PhysicalLayoutOp::BindSession {
                                    session_id: psid,
                                    binding: &cur_bind,
                                    cow_copies: cow_slice,
                                })
                                .map_err(|e| (e, report.mutated_backend))?;
                            report.mutated_backend = true;
                            **bound_flag = true;
                            already_bound = true;
                        }
                    }
                    if !already_bound {
                        if let Some(ref b) = binding {
                            let cow_slice = report.cow_heritage.get(session_id).map(Vec::as_slice).unwrap_or(&[]);
                            self.backend
                                .apply_physical_op(PhysicalLayoutOp::BindSession {
                                    session_id,
                                    binding: b,
                                    cow_copies: cow_slice,
                                })
                                .map_err(|e| (e, report.mutated_backend))?;
                            report.mutated_backend = true;
                        }
                    }
                    let _ = self
                        .backend
                        .transfer_session(SessionTransferOp::PromoteToVram {
                            session_id,
                            kv_bytes: *kv_bytes,
                            gdn_bytes: *gdn_bytes,
                            binding: binding.as_ref(),
                        })
                        .map_err(|e| (e, report.mutated_backend))?;
                    report.mutated_backend = true;
                }
                PoolAction::DropColdSession { session_id, .. } => {
                    if self.pending_io_counts.contains_key(session_id) {
                        let _ =
                            self.dispatch_io_job(session_id, IoJob::ReleaseSession { session_id: session_id.clone() });
                    } else {
                        let _ = self.backend.session_control(SessionControlOp::Release { session_id });
                    }
                    report.mutated_backend = true;
                }
                PoolAction::EvictRadixComponent { .. } => {}
            }
            i += 1;
        }

        if expert_changed {
            self.sync_offload_policy_if_changed().map_err(|e| (e, report.mutated_backend))?;
        }
        Ok(report)
    }

    fn build_status_snapshot(&self) -> PoolStatusResponse {
        let residency = self.live_expert_residency();
        let shared_corr = self.gate.config().shared_prefix_correlation;
        let sessions = self
            .pool
            .sessions()
            .into_iter()
            .map(|s| SessionStatusEntry {
                session_id: s.session_id,
                state: describe_session_state(&s.state),
                token_count: s.token_count,
                vram_pinned: s.vram_pinned,
            })
            .collect();

        let awaiting_prefill = self.prefill_reqs.values().filter(|r| r.awaiting_promote).count();
        PoolStatusResponse {
            model: self.desc.model_name.clone(),
            vram_vmm: VmmStatusSnapshot {
                total_bytes: self.pool.vmm().effective_total_bytes(),
                kv_mapped_bytes: self.pool.vmm().kv_mapped_bytes(),
                gdn_mapped_bytes: self.pool.vmm().gdn_mapped_bytes(),
                expert_cache_bytes: self.pool.vmm().expert_mapped_bytes(),
                expert_residency_ratio: residency,
            },
            dram_used_bytes: self.pool.live_dram_usage(),
            dram_budget_bytes: self.pool.config().dram_budget_bytes,
            b_max_offload_unrelated: self.gate.compute_b_max_offload(residency, 0.0),
            b_max_offload_shared_prefix: self.gate.compute_b_max_offload(residency, shared_corr),
            active_decode_sessions: self.decode_reqs.len(),
            pending_prefill_jobs: self.slicer.pending_jobs().len() + awaiting_prefill + self.waiting_queue.len(),
            sessions,
            stats: self.stats.clone(),
        }
    }
}

/// Finds the earliest occurrence of any non-empty stop sequence in `buf` (breaking same-offset
/// ties in favor of the longer stop sequence).
fn find_earliest_stop_match<'a>(buf: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = buf.find(stop.as_str()) {
            let better = match best {
                None => true,
                Some((best_pos, best_stop)) => pos < best_pos || (pos == best_pos && stop.len() > best_stop.len()),
            };
            if better {
                best = Some((pos, stop.as_str()));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BatchDecodeResult, SimBackend};
    use std::sync::Barrier;

    struct BlockingPrefillBackend {
        inner: SimBackend,
        entered_prefill: Arc<Barrier>,
        release_prefill: Arc<Barrier>,
    }

    impl ServeBackend for BlockingPrefillBackend {
        fn descriptor(&self) -> BackendDescriptor {
            self.inner.descriptor()
        }
        fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
            self.inner.tokenize(text)
        }
        fn detokenize(&self, token_id: u32) -> String {
            self.inner.detokenize(token_id)
        }
        fn apply_vmm_op(&self, op: VmmBackendOp<'_>) -> Result<u64, ServeError> {
            self.inner.apply_vmm_op(op)
        }
        fn transfer_session(&self, op: SessionTransferOp<'_>) -> Result<u64, ServeError> {
            self.inner.transfer_session(op)
        }
        fn prefill_chunk(&self, req: &PrefillChunkRequest<'_>) -> Result<(), ServeError> {
            self.entered_prefill.wait();
            self.release_prefill.wait();
            self.inner.prefill_chunk(req)
        }
        fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
            self.inner.decode_batch(items)
        }
    }

    #[test]
    fn bounded_command_queue_returns_capacity_error_and_shutdown_never_blocks() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = Arc::new(BlockingPrefillBackend {
            inner: SimBackend::new("queue-test").with_default_reply_tokens(1),
            entered_prefill: Arc::clone(&entered),
            release_prefill: Arc::clone(&release),
        });
        let (handle, join) = spawn_scheduler_actor(&ServeConfig::default(), backend).expect("spawn actor");

        let (stream_tx, _stream_rx) = tokio_mpsc::channel(8);
        let cancel = Arc::new(AtomicBool::new(false));
        handle
            .submit_generate(GenerateCommand {
                session_id: "blocker".to_string(),
                prompt: "hello".to_string(),
                prompt_tokens: Some(vec![1, 2, 3]),
                prompt_prefix_keys: None,
                media_attachments: Vec::new(),
                max_tokens: Some(1),
                sampling: SamplingRequest::default(),
                starts_in_think: false,
                stop_sequences: Vec::new(),
                priority: RequestPriority::Foreground,
                speculative_draft_tokens: 1,
                tool_schemas: ToolParamSchemas::new(),
                suppress_tool_parsing: false,
                tool_call_id_prefix: None,
                parse_output_on_finish: false,
                cancel: Arc::clone(&cancel),
                backpressure_timed_out: Arc::new(AtomicBool::new(false)),
                stream_tx,
            })
            .expect("admit blocker");

        // Wait until the actor is blocked inside `prefill_chunk` so no further commands are drained.
        entered.wait();

        // Fill all `ACTOR_COMMAND_QUEUE_CAPACITY` slots in the bounded channel.
        let mut _replies = Vec::with_capacity(ACTOR_COMMAND_QUEUE_CAPACITY);
        for _ in 0..ACTOR_COMMAND_QUEUE_CAPACITY {
            let (reply_tx, reply_rx) = oneshot::channel();
            handle.send_cmd(ActorCommand::Status { reply_tx }).expect("slot fits within bounded capacity");
            _replies.push(reply_rx);
        }

        // Next command MUST fail immediately with `ServeError::Capacity`.
        let err = handle.pool_status().expect_err("full queue must reject immediately");
        assert!(matches!(err, ServeError::Capacity(_)), "expected ServeError::Capacity, got {err:?}");

        // `shutdown()` MUST NOT block even when the bounded command queue is 100% full,
        // and MUST immediately signal the active prefill's cancel flag!
        let t0 = Instant::now();
        handle.shutdown();
        assert!(t0.elapsed() < Duration::from_millis(200), "shutdown blocked on full queue: {:?}", t0.elapsed());
        assert!(cancel.load(Ordering::Acquire), "shutdown must immediately flip active prefill cancel flag");

        // Unblock `prefill_chunk` and confirm the actor observes `shutdown_flag` and exits cleanly.
        release.wait();
        join.join().expect("actor joined cleanly");
    }

    #[test]
    fn enqueue_stream_event_never_drops_terminal_events_and_overflows_non_terminal() {
        let (tx, mut rx) = tokio_mpsc::channel(1);
        let mut pending = VecDeque::new();
        let mut since = None;

        // Fill the 1-slot channel so subsequent events enter `pending`.
        assert!(matches!(
            enqueue_stream_event(
                &mut pending,
                &mut since,
                &tx,
                StreamEvent::Started { prompt_tokens: 4, cached_tokens: 0 },
            ),
            SendOutcome::Delivered
        ));
        assert!(pending.is_empty());

        // Fill `pending` up to `MAX_PENDING_EVENTS_PER_REQUEST`.
        for i in 0..MAX_PENDING_EVENTS_PER_REQUEST {
            let out = enqueue_stream_event(
                &mut pending,
                &mut since,
                &tx,
                StreamEvent::Token { token_id: i as u32, text: format!("t{i}"), logprob: None },
            );
            assert!(matches!(out, SendOutcome::Buffered), "token {i} must buffer cleanly");
        }
        assert_eq!(pending.len(), MAX_PENDING_EVENTS_PER_REQUEST);

        // Next non-terminal `Token` MUST return `SendOutcome::Overflow` (never silently drop!).
        let overflow_out = enqueue_stream_event(
            &mut pending,
            &mut since,
            &tx,
            StreamEvent::Token { token_id: 9999, text: "overflow".into(), logprob: None },
        );
        assert!(
            matches!(overflow_out, SendOutcome::Overflow),
            "non-terminal event past MAX_PENDING_EVENTS_PER_REQUEST must return Overflow"
        );
        assert_eq!(pending.len(), MAX_PENDING_EVENTS_PER_REQUEST);

        // Terminal `Error` and `Done` events MUST NEVER be dropped even when at/above capacity!
        let err_out = enqueue_stream_event(&mut pending, &mut since, &tx, StreamEvent::Error("backpressure".into()));
        assert!(matches!(err_out, SendOutcome::Buffered));
        assert_eq!(pending.len(), MAX_PENDING_EVENTS_PER_REQUEST + 1);
        assert!(matches!(pending.back(), Some(StreamEvent::Error(m)) if m == "backpressure"));

        let done_out = enqueue_stream_event(
            &mut pending,
            &mut since,
            &tx,
            StreamEvent::Done {
                finish_reason: FinishReason::Stop,
                stop_sequence: None,
                prompt_tokens: 4,
                completion_tokens: 512,
                parsed: None,
                spec_stats: None,
            },
        );
        assert!(matches!(done_out, SendOutcome::Buffered));
        assert_eq!(pending.len(), MAX_PENDING_EVENTS_PER_REQUEST + 2);
        assert!(matches!(pending.back(), Some(StreamEvent::Done { finish_reason: FinishReason::Stop, .. })));

        // Drain channel slot + verify receiver can still receive everything cleanly.
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Started { .. })));
    }
}
