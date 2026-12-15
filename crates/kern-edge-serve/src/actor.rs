//! Central single-thread control-plane scheduler actor wiring `kern-edge-pool`
//! (`SessionPoolManager`, `ConcurrencyGate`, `PrefillTimeSlicer`, `ElasticVmmLedger`)
//! to [`ServeBackend`].
//!
//! Design properties:
//! - Zero GPU/pool lock contention: one actor thread owns the pool ledger & steps the backend.
//! - Immediate control-plane responsiveness: `/v1/kv/warm`, `/v1/kv/blur`, `/v1/vram`, and
//!   `/v1/pool/status` are drained between every 2K-4K prefill chunk and every decode step.
//! - Immediate client-disconnect cancellation: `cancel: Arc<AtomicBool>` is checked before
//!   EVERY prefill chunk and EVERY decode step.
//! - Real-time SSE token delivery over bounded `tokio::sync::mpsc::Sender` channels with
//!   strict multi-token stop-sequence holdback so stop tokens never leak into SSE/JSON output.

use crate::backend::{SamplingRequest, ServeBackend};
use crate::parsers::{longest_suffix_matching_prefix, parse_assistant_output_with_options};
use crate::protocol::{
    describe_pool_action, describe_session_state, PoolStatusResponse, ServeStatsSnapshot, SessionStatusEntry,
    VmmStatusSnapshot, VramControlResponse,
};
use crate::{ServeConfig, ServeError};
use kern_edge_pool::{
    ConcurrencyGate, DecodeCandidate, FinishReason, OffloadPolicy, PoolAction, PrefillJob, PrefillTimeSlicer,
    RequestPriority, ScheduledStep, SessionPoolManager, VmmResizeAction,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

/// Upper bound on generated tokens per request accepted by the scheduler.
pub const MAX_TOKENS_LIMIT: usize = 1_048_576;

/// Bounded capacity of the HTTP-to-scheduler actor command channel (`sync_channel`).
pub const ACTOR_COMMAND_QUEUE_CAPACITY: usize = 256;

/// Maximum time the actor waits when a client's bounded stream channel is full before treating
/// the client as stalled/disconnected (prevents one slow socket from deadlocking the actor).
const STREAM_BACKPRESSURE_TIMEOUT: Duration = Duration::from_secs(5);

/// Streaming event pushed from the scheduler actor to an HTTP handler task.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Started { prompt_tokens: usize, cached_tokens: usize },
    Token { token_id: u32, text: String },
    Done { finish_reason: FinishReason, stop_sequence: Option<String>, prompt_tokens: usize, completion_tokens: usize },
    Error(String),
}

/// Generation submission sent from HTTP handlers to the scheduler actor.
pub struct GenerateCommand {
    pub session_id: String,
    pub prompt: String,
    pub prompt_tokens: Option<Vec<u32>>,
    pub history_tokens: Option<usize>,
    pub max_tokens: usize,
    pub sampling: SamplingRequest,
    pub starts_in_think: bool,
    pub stop_sequences: Vec<String>,
    pub priority: RequestPriority,
    pub speculative_draft_tokens: usize,
    pub cancel: Arc<AtomicBool>,
    pub stream_tx: tokio_mpsc::Sender<StreamEvent>,
}

/// Control/data command sent to [`SchedulerHandle`].
pub enum ActorCommand {
    Generate { cmd: GenerateCommand, reply_tx: oneshot::Sender<Result<(), ServeError>> },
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
        self.call_sync(|reply_tx| ActorCommand::Generate { cmd, reply_tx })
    }

    pub async fn submit_generate_async(&self, cmd: GenerateCommand) -> Result<(), ServeError> {
        self.call_async(|reply_tx| ActorCommand::Generate { cmd, reply_tx }).await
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
        let _ = self.tx.try_send(ActorCommand::Shutdown);
    }
}

struct InFlightRequest {
    session_id: String,
    tokens: Vec<u32>,
    unmatched_start: usize,
    max_tokens: usize,
    sampling: SamplingRequest,
    starts_in_think: bool,
    stop_sequences: Vec<String>,
    /// Un-emitted trailing text that may still complete a multi-token stop sequence.
    stop_pending: String,
    priority: RequestPriority,
    speculative_draft_tokens: usize,
    decode_steps_done: usize,
    generated_text: String,
    ready_at: Instant,
    cancel: Arc<AtomicBool>,
    stream_tx: tokio_mpsc::Sender<StreamEvent>,
}

struct SchedulerActor {
    backend: Arc<dyn ServeBackend>,
    pool: SessionPoolManager,
    gate: ConcurrencyGate,
    slicer: PrefillTimeSlicer,
    current_offload_policy: OffloadPolicy,
    tick_interval: Duration,
    started_at: Instant,
    prefill_reqs: BTreeMap<String, InFlightRequest>,
    decode_reqs: BTreeMap<String, InFlightRequest>,
    pinned_active_session: Option<String>,
    stats: ServeStatsSnapshot,
    shutdown_flag: Arc<AtomicBool>,
    shutdown: bool,
}

/// Spawns the central scheduler actor thread and returns `(handle, join_handle)`.
pub fn spawn_scheduler_actor(
    cfg: &ServeConfig,
    backend: Arc<dyn ServeBackend>,
) -> Result<(SchedulerHandle, JoinHandle<()>), ServeError> {
    let pool = SessionPoolManager::new(cfg.vmm_config.clone(), cfg.lifecycle_config.clone())?;
    let mut gate_cfg = cfg.gate_config;
    if cfg.max_concurrent_offload > 0 {
        gate_cfg.hard_max_batch = gate_cfg.hard_max_batch.min(cfg.max_concurrent_offload);
    }
    if backend.capabilities().max_resident_slots <= 1 {
        gate_cfg.hard_max_batch = 1;
    }
    let gate = ConcurrencyGate::new(gate_cfg);
    let slicer = PrefillTimeSlicer::new(cfg.prefill_slicer_config);
    let model_name = backend.model_name().to_string();
    let tick_interval = Duration::from_millis(cfg.tick_interval_ms.clamp(5, 1000));

    let total_experts = backend.total_routed_expert_bytes();
    let initial_policy = pool.vmm().recommended_offload_policy(backend.base_frac_q16(), total_experts);
    backend.set_offload_policy(initial_policy.frac_q16, initial_policy.promote_min_k)?;
    let shutdown_flag = Arc::new(AtomicBool::new(false));

    let (tx, rx) = mpsc::sync_channel::<ActorCommand>(ACTOR_COMMAND_QUEUE_CAPACITY);
    let mut actor = SchedulerActor {
        backend,
        pool,
        gate,
        slicer,
        current_offload_policy: initial_policy,
        tick_interval,
        started_at: Instant::now(),
        prefill_reqs: BTreeMap::new(),
        decode_reqs: BTreeMap::new(),
        pinned_active_session: None,
        stats: ServeStatsSnapshot::default(),
        shutdown_flag: Arc::clone(&shutdown_flag),
        shutdown: false,
    };

    let join = thread::Builder::new()
        .name("kern-edge-sched".to_string())
        .spawn(move || actor.run_loop(rx))
        .map_err(|e| ServeError::Io(e.to_string()))?;

    Ok((SchedulerHandle { tx, shutdown_flag, model_name }, join))
}

/// Sends a [`StreamEvent`] over a bounded channel without ever hanging on shutdown or stalled
/// clients, while tolerating brief bursts (e.g. fast synthetic decode loops).
fn send_stream_event(
    tx: &tokio_mpsc::Sender<StreamEvent>,
    cancel: &AtomicBool,
    shutdown_flag: &AtomicBool,
    mut ev: StreamEvent,
) -> bool {
    match tx.try_send(ev) {
        Ok(()) => return true,
        Err(tokio_mpsc::error::TrySendError::Closed(_)) => return false,
        Err(tokio_mpsc::error::TrySendError::Full(returned)) => ev = returned,
    }
    let deadline = Instant::now() + STREAM_BACKPRESSURE_TIMEOUT;
    loop {
        if cancel.load(Ordering::Relaxed) || shutdown_flag.load(Ordering::Acquire) || tx.is_closed() {
            return false;
        }
        thread::sleep(Duration::from_millis(1));
        match tx.try_send(ev) {
            Ok(()) => return true,
            Err(tokio_mpsc::error::TrySendError::Closed(_)) => return false,
            Err(tokio_mpsc::error::TrySendError::Full(returned)) => {
                if Instant::now() >= deadline {
                    return false;
                }
                ev = returned;
            }
        }
    }
}

impl SchedulerActor {
    fn now_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    fn live_expert_residency(&self) -> f64 {
        let total_experts = self.backend.total_routed_expert_bytes();
        self.pool.vmm().expert_residency_ratio(total_experts)
    }

    fn sync_offload_policy_if_changed(&mut self) -> Result<OffloadPolicy, ServeError> {
        let total_experts = self.backend.total_routed_expert_bytes();
        let policy = self.pool.vmm().recommended_offload_policy(self.backend.base_frac_q16(), total_experts);
        if policy != self.current_offload_policy {
            self.backend.set_offload_policy(policy.frac_q16, policy.promote_min_k)?;
            self.current_offload_policy = policy;
        }
        Ok(policy)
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

            // 2. Sweep any requests whose clients disconnected before starting another step.
            self.sweep_cancelled_requests();

            // 3. Periodic TTL expiry & SpillCost DRAM pressure check.
            let now = self.now_ms();
            if let Ok(tick_actions) = self.pool.on_tick(now) {
                let _ = self.execute_pool_actions(&tick_actions);
            }

            // 4. If completely idle, park cleanly on `recv_timeout` (0% idle CPU!).
            if self.prefill_reqs.is_empty() && self.decode_reqs.is_empty() {
                if self.shutdown || self.shutdown_flag.load(Ordering::Acquire) {
                    break;
                }
                match rx.recv_timeout(self.tick_interval) {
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

            // 5. Execute ONE interleaved step (bounded 2K-4K prefill chunk OR anti-avalanche decode batch).
            self.step_once();
        }
    }

    fn sweep_cancelled_requests(&mut self) {
        let now = self.now_ms();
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

    fn cancel_prefill_session(&mut self, sid: &str, now: u64) {
        if let Some(req) = self.prefill_reqs.remove(sid) {
            self.slicer.cancel_prefill(sid);
            self.stats.requests_cancelled += 1;
            if let Ok(acts) = self.pool.abort_prefill_session(sid, now) {
                let _ = self.execute_pool_actions(&acts);
            }
            let _ = req.stream_tx.try_send(StreamEvent::Done {
                finish_reason: FinishReason::Cancelled,
                stop_sequence: None,
                prompt_tokens: req.tokens.len(),
                completion_tokens: 0,
            });
        }
    }

    fn cancel_decode_session(&mut self, sid: &str, now: u64) {
        if let Some(req) = self.decode_reqs.remove(sid) {
            self.stats.requests_cancelled += 1;
            let prompt_tokens = req.tokens.len().saturating_sub(req.decode_steps_done);
            let _ = self.pool.commit_session_tokens(sid, &req.tokens, now);
            if let Ok(acts) = self.pool.on_finish(sid, FinishReason::Cancelled, now) {
                let _ = self.execute_pool_actions(&acts);
            }
            let _ = req.stream_tx.try_send(StreamEvent::Done {
                finish_reason: FinishReason::Cancelled,
                stop_sequence: None,
                prompt_tokens,
                completion_tokens: req.decode_steps_done,
            });
        }
    }

    fn abort_decode_with_error(&mut self, sid: &str, err_msg: String, now: u64) {
        if let Some(req) = self.decode_reqs.remove(sid) {
            let _ = send_stream_event(&req.stream_tx, &req.cancel, &self.shutdown_flag, StreamEvent::Error(err_msg));
            if let Ok(acts) = self.pool.on_finish(sid, FinishReason::Cancelled, now) {
                let _ = self.execute_pool_actions(&acts);
            }
        }
    }

    fn handle_command(&mut self, cmd: ActorCommand) {
        let now = self.now_ms();
        match cmd {
            ActorCommand::Shutdown => {
                self.shutdown = true;
            }
            ActorCommand::Generate { cmd: gen_cmd, reply_tx } => {
                let res = self.handle_generate(gen_cmd, now);
                let _ = reply_tx.send(res);
            }
            ActorCommand::Warm { session_id, reply_tx } => {
                let t0 = Instant::now();
                self.stats.kv_warm_calls += 1;
                self.sweep_cancelled_requests();
                if self.backend.capabilities().max_resident_slots <= 1 {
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
                if self.prefill_reqs.contains_key(&session_id) || self.decode_reqs.contains_key(&session_id) {
                    let _ = reply_tx.send(Err(ServeError::Conflict(format!(
                        "cannot blur active session `{session_id}` while generation is in flight"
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
        let actions =
            if is_warm { self.pool.on_kv_warm(session_id, now)? } else { self.pool.on_tab_blur(session_id, now)? };
        let action_vals: Vec<Value> = actions.iter().map(describe_pool_action).collect();
        if let Err(e) = self.execute_pool_actions(&actions) {
            self.pool = rollback_pool;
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
        let rollback_pool = self.pool.clone();
        let actions = self.pool.set_reserved_vram_bytes(reserve_bytes, now)?;
        if let Err(e) = self.execute_pool_actions(&actions) {
            self.pool = rollback_pool;
            return Err(e);
        }

        let policy = self.sync_offload_policy_if_changed()?;
        let total_experts = self.backend.total_routed_expert_bytes();
        let residency = self.pool.vmm().expert_residency_ratio(total_experts);

        Ok(VramControlResponse {
            reserve_mib,
            vmm_total_bytes: self.pool.vmm().effective_total_bytes(),
            expert_cache_bytes: self.pool.vmm().expert_mapped_bytes(),
            expert_residency: residency,
            offload_frac_q16: policy.frac_q16,
            promote_min_k: policy.promote_min_k,
        })
    }

    fn handle_generate(&mut self, cmd: GenerateCommand, now: u64) -> Result<(), ServeError> {
        // Reap any already-disconnected requests before checking for duplicate active sessions.
        self.sweep_cancelled_requests();

        if cmd.cancel.load(Ordering::Relaxed) || cmd.stream_tx.is_closed() {
            self.stats.requests_cancelled += 1;
            return Ok(());
        }

        if self.prefill_reqs.contains_key(&cmd.session_id) || self.decode_reqs.contains_key(&cmd.session_id) {
            return Err(ServeError::Conflict(format!("session `{}` already has an active request", cmd.session_id)));
        }

        let tokens = match cmd.prompt_tokens {
            Some(t) => t,
            None => self.backend.tokenize(&cmd.prompt)?,
        };
        if tokens.is_empty() {
            return Err(ServeError::Http("prompt tokenized to 0 tokens".into()));
        }

        let mut clamped_max_tokens = cmd.max_tokens.clamp(1, MAX_TOKENS_LIMIT);
        if let Some(max_ctx) = self.backend.max_context_tokens() {
            if tokens.len() >= max_ctx {
                return Err(ServeError::Http(format!(
                    "prompt length {} exceeds or fills model max_context {}",
                    tokens.len(),
                    max_ctx
                )));
            }
            let remaining = max_ctx.saturating_sub(tokens.len()).max(1);
            clamped_max_tokens = clamped_max_tokens.min(remaining);
        }

        let default_spec = self.backend.default_speculative_draft_tokens().max(1);
        let eff_spec_draft = if cmd.speculative_draft_tokens <= 1 || default_spec <= 1 { 1 } else { default_spec };

        let decode_headroom = clamped_max_tokens.saturating_add(1);
        let act = self.pool.activate_session_for_prefill(&cmd.session_id, &tokens, decode_headroom, now)?;

        if let Err(e) = self.execute_pool_actions(&act.actions) {
            if let Ok(rollback_acts) = self.pool.abort_prefill_session(&cmd.session_id, now) {
                let _ = self.execute_pool_actions(&rollback_acts);
            }
            return Err(e);
        }

        let prompt_tokens = tokens.len();
        let mut cached_tokens = act.prefix_match.matched_tokens;
        if let Some(hist_bound) = cmd.history_tokens {
            cached_tokens = cached_tokens.min(hist_bound);
        }
        // Zero-unmatched safety: always evaluate at least the final prompt token through
        // `prefill_chunk` so fresh logits / token 0 are produced (never emitting a dummy token).
        if cached_tokens >= prompt_tokens && prompt_tokens > 0 {
            cached_tokens = prompt_tokens - 1;
        }
        // Physical residency check: never skip prefix tokens that the backend cannot physically
        // reuse for `session_id` (e.g. single-slot GPU backends on cross-session shared prefixes
        // or non-rewindable recurrent states).
        if cached_tokens > 0 {
            let physical_match = self.backend.reusable_prefix_len(&cmd.session_id, &tokens[..cached_tokens]);
            cached_tokens = cached_tokens.min(physical_match);
        }

        if !send_stream_event(
            &cmd.stream_tx,
            &cmd.cancel,
            &self.shutdown_flag,
            StreamEvent::Started { prompt_tokens, cached_tokens },
        ) {
            self.stats.requests_cancelled += 1;
            if let Ok(rollback_acts) = self.pool.abort_prefill_session(&cmd.session_id, now) {
                let _ = self.execute_pool_actions(&rollback_acts);
            }
            return Ok(());
        }

        let unmatched_len = prompt_tokens.saturating_sub(cached_tokens);
        let stop_sequences: Vec<String> = cmd.stop_sequences.into_iter().filter(|s| !s.is_empty()).collect();
        let req = InFlightRequest {
            session_id: cmd.session_id.clone(),
            tokens,
            unmatched_start: cached_tokens,
            max_tokens: clamped_max_tokens,
            sampling: cmd.sampling,
            starts_in_think: cmd.starts_in_think,
            stop_sequences,
            stop_pending: String::new(),
            priority: cmd.priority,
            speculative_draft_tokens: eff_spec_draft,
            decode_steps_done: 0,
            generated_text: String::new(),
            ready_at: Instant::now(),
            cancel: cmd.cancel,
            stream_tx: cmd.stream_tx,
        };

        if unmatched_len > 0 {
            let numeric_prio = if req.priority.is_foreground() { 10 } else { 1 };
            self.slicer.enqueue_prefill(PrefillJob::with_request_priority(
                cmd.session_id.clone(),
                unmatched_len,
                numeric_prio,
                req.priority,
            ));
            self.prefill_reqs.insert(cmd.session_id, req);
        } else {
            self.decode_reqs.insert(cmd.session_id, req);
        }
        Ok(())
    }

    fn select_single_slot_session(&self) -> Option<String> {
        let best_from = |map: &BTreeMap<String, InFlightRequest>| -> Option<String> {
            map.values()
                .filter(|r| !r.cancel.load(Ordering::Relaxed))
                .min_by_key(|r| (!r.priority.is_foreground(), r.ready_at, r.session_id.as_str()))
                .map(|r| r.session_id.clone())
        };
        best_from(&self.decode_reqs).or_else(|| best_from(&self.prefill_reqs))
    }

    fn step_once(&mut self) {
        let now = self.now_ms();
        if self.backend.capabilities().max_resident_slots <= 1 {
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
            if self.decode_reqs.contains_key(&sid) {
                self.execute_decode_step(vec![sid], now);
                return;
            }
            if let Some(chunk) = self.slicer.next_chunk_for_session(&sid) {
                self.execute_prefill_step(chunk, now);
            }
            return;
        }
        let residency = self.live_expert_residency();

        // Anti-expert-union-avalanche concurrency gate (unlocks full concurrency at >= 0.95):
        let decode_cands: Vec<DecodeCandidate> = self
            .decode_reqs
            .values()
            .filter(|r| !r.cancel.load(Ordering::Relaxed))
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

        // Two-speed, priority-aware prefill time-slicer (pure alternation, no mixed batch).
        let Some(step) = self.slicer.decide_with_priority(&decision.selected_sessions, false) else {
            return;
        };

        match step {
            ScheduledStep::Prefill(chunk) => self.execute_prefill_step(chunk, now),
            ScheduledStep::Decode { active_sessions } => self.execute_decode_step(active_sessions, now),
        }
    }

    fn execute_prefill_step(&mut self, chunk: kern_edge_pool::PrefillChunkPlan, now: u64) {
        let (is_cancelled, abs_start, abs_end) = match self.prefill_reqs.get(&chunk.session_id) {
            Some(req) => (
                req.cancel.load(Ordering::Relaxed) || req.stream_tx.is_closed(),
                req.unmatched_start + chunk.token_offset,
                (req.unmatched_start + chunk.token_offset + chunk.chunk_tokens).min(req.tokens.len()),
            ),
            None => return,
        };
        if is_cancelled {
            self.cancel_prefill_session(&chunk.session_id, now);
            return;
        }

        let res = {
            let req = &self.prefill_reqs[&chunk.session_id];
            self.backend.prefill_chunk(
                &chunk.session_id,
                &req.tokens[..abs_start],
                &req.tokens[abs_start..abs_end],
                abs_start,
                chunk.is_final_chunk,
                req.sampling,
            )
        };

        if let Err(e) = res {
            if let Some(failed) = self.prefill_reqs.remove(&chunk.session_id) {
                let _ = send_stream_event(
                    &failed.stream_tx,
                    &failed.cancel,
                    &self.shutdown_flag,
                    StreamEvent::Error(e.to_string()),
                );
            }
            self.slicer.cancel_prefill(&chunk.session_id);
            if let Ok(acts) = self.pool.abort_prefill_session(&chunk.session_id, now) {
                let _ = self.execute_pool_actions(&acts);
            }
            return;
        }

        self.stats.prefill_chunks_executed += 1;
        self.stats.prefill_tokens_processed += (abs_end - abs_start) as u64;

        // Commit ONLY the tokens whose prefill chunk has actually completed into RadixPrefixTree.
        if let Some(req) = self.prefill_reqs.get(&chunk.session_id) {
            let _ = self.pool.commit_session_tokens(&chunk.session_id, &req.tokens[..abs_end], now);
        }

        if chunk.is_final_chunk {
            if let Some(mut finished_pf) = self.prefill_reqs.remove(&chunk.session_id) {
                if finished_pf.cancel.load(Ordering::Relaxed) || finished_pf.stream_tx.is_closed() {
                    self.stats.requests_cancelled += 1;
                    if let Ok(acts) = self.pool.abort_prefill_session(&chunk.session_id, now) {
                        let _ = self.execute_pool_actions(&acts);
                    }
                    let _ = finished_pf.stream_tx.try_send(StreamEvent::Done {
                        finish_reason: FinishReason::Cancelled,
                        stop_sequence: None,
                        prompt_tokens: finished_pf.tokens.len(),
                        completion_tokens: 0,
                    });
                    return;
                }
                finished_pf.ready_at = Instant::now();
                self.decode_reqs.insert(chunk.session_id, finished_pf);
            }
        }
    }

    fn execute_decode_step(&mut self, active_sessions: Vec<String>, now: u64) {
        for sid in active_sessions {
            // Check client-disconnect cancellation BEFORE executing EVERY decode step!
            let cancelled =
                self.decode_reqs.get(&sid).is_some_and(|r| r.cancel.load(Ordering::Relaxed) || r.stream_tx.is_closed());
            if cancelled {
                self.cancel_decode_session(&sid, now);
                continue;
            }

            let (needed_tokens, step_idx, max_tokens, sampling, spec_draft) = match self.decode_reqs.get(&sid) {
                Some(r) => (
                    r.tokens.len().saturating_add(r.speculative_draft_tokens.max(2)),
                    r.decode_steps_done,
                    r.max_tokens,
                    r.sampling,
                    r.speculative_draft_tokens,
                ),
                None => continue,
            };
            match self.pool.ensure_session_kv_capacity(&sid, needed_tokens, now) {
                Ok(grow_acts) => {
                    if !grow_acts.is_empty() {
                        if let Err(e) = self.execute_pool_actions(&grow_acts) {
                            self.abort_decode_with_error(&sid, e.to_string(), now);
                            continue;
                        }
                    }
                }
                Err(e) => {
                    self.abort_decode_with_error(&sid, e.to_string(), now);
                    continue;
                }
            }

            let outputs = match self.backend.decode_step_batch(&sid, step_idx, max_tokens, sampling, spec_draft) {
                Ok(v) if !v.is_empty() => v,
                Ok(_) => {
                    self.abort_decode_with_error(&sid, "decode_step_batch returned zero tokens".into(), now);
                    continue;
                }
                Err(e) => {
                    self.abort_decode_with_error(&sid, e.to_string(), now);
                    continue;
                }
            };
            self.stats.decode_steps_executed += 1;

            let total_emitted = outputs.len();
            let mut consumed = 0usize;
            let mut finish_outcome: Option<(FinishReason, Option<String>, bool)> = None;

            for out in outputs {
                consumed += 1;
                let (token_id, text, mut finish_reason) = (out.token_id, out.text, out.finish_reason);

                let Some(req) = self.decode_reqs.get_mut(&sid) else {
                    break;
                };
                req.decode_steps_done += 1;
                req.tokens.push(token_id);

                let mut emit_text = String::new();
                let mut matched_stop: Option<String> = None;
                if !text.is_empty() {
                    req.stop_pending.push_str(&text);
                }
                if let Some((cut_at, matched_seq)) = find_earliest_stop_match(&req.stop_pending, &req.stop_sequences) {
                    emit_text = req.stop_pending[..cut_at].to_string();
                    matched_stop = Some(matched_seq.to_string());
                    req.stop_pending.clear();
                    req.generated_text.push_str(&emit_text);
                    finish_reason = Some(FinishReason::Stop);
                } else if !req.stop_pending.is_empty() {
                    let keep = longest_suffix_matching_prefix(&req.stop_pending, &req.stop_sequences);
                    let safe_len = req.stop_pending.len().saturating_sub(keep);
                    if safe_len > 0 {
                        emit_text = req.stop_pending.drain(..safe_len).collect();
                        req.generated_text.push_str(&emit_text);
                    }
                }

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

                if !client_disconnected
                    && !emit_text.is_empty()
                    && !send_stream_event(
                        &req.stream_tx,
                        &req.cancel,
                        &self.shutdown_flag,
                        StreamEvent::Token { token_id, text: emit_text },
                    )
                {
                    client_disconnected = true;
                    final_reason = Some(FinishReason::Cancelled);
                }

                if let Some(reason) = final_reason {
                    finish_outcome = Some((reason, matched_stop, client_disconnected));
                    break;
                }
            }

            if let Some((mut reason, matched_stop, client_disconnected)) = finish_outcome {
                if consumed < total_emitted {
                    self.backend.on_generation_truncated(&sid, consumed);
                }
                let done_req = self.decode_reqs.remove(&sid).expect("req exists");
                // Upgrade Stop -> ToolCalls when declarative parser detects structured tool calls
                // (using exact `starts_in_think` hint) so `kern-edge-pool` pins KV for tool-wait TTL.
                if reason == FinishReason::Stop && matched_stop.is_none() {
                    let chat_cfg = self.backend.chat_config();
                    let parsed = parse_assistant_output_with_options(
                        &chat_cfg,
                        &done_req.generated_text,
                        done_req.starts_in_think,
                    );
                    if !parsed.tool_calls.is_empty() {
                        reason = FinishReason::ToolCalls;
                    }
                }

                let finish_now = self.now_ms();
                let prompt_tokens = done_req.tokens.len().saturating_sub(done_req.decode_steps_done);
                let _ = self.pool.commit_session_tokens(&sid, &done_req.tokens, finish_now);
                if let Ok(acts) = self.pool.on_finish(&sid, reason, finish_now) {
                    let _ = self.execute_pool_actions(&acts);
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
                };
                if client_disconnected || reason == FinishReason::Cancelled {
                    let _ = done_req.stream_tx.try_send(done_ev);
                } else {
                    let _ = send_stream_event(&done_req.stream_tx, &done_req.cancel, &self.shutdown_flag, done_ev);
                }
            }
        }
    }

    fn execute_pool_actions(&mut self, actions: &[PoolAction]) -> Result<(), ServeError> {
        let expert_state_name = self.pool.vmm().config().expert_cache_state_name.clone();
        let mut expert_changed = false;

        for action in actions {
            match action {
                PoolAction::VmmResize(r) => {
                    self.stats.vmm_resizes += 1;
                    match r {
                        VmmResizeAction::ShrinkState { state_name, target_bytes, shrink_tail_first, .. } => {
                            let actual =
                                self.backend.resize_vmm_state(state_name, *target_bytes, *shrink_tail_first)?;
                            if actual > *target_bytes {
                                return Err(ServeError::Backend(format!(
                                    "VMM shrink for state `{state_name}` clamped above target: requested <= {target_bytes} B, actual {actual} B"
                                )));
                            }
                            if expert_state_name.as_deref() == Some(state_name.as_str()) {
                                expert_changed = true;
                            }
                        }
                        VmmResizeAction::GrowState { state_name, target_bytes, .. } => {
                            let actual = self.backend.resize_vmm_state(state_name, *target_bytes, false)?;
                            if actual < *target_bytes {
                                return Err(ServeError::Backend(format!(
                                    "VMM grow for state `{state_name}` clamped below target: requested >= {target_bytes} B, actual {actual} B"
                                )));
                            }
                            if expert_state_name.as_deref() == Some(state_name.as_str()) {
                                expert_changed = true;
                            }
                        }
                        VmmResizeAction::UpdateStateCapacityScalar { state_name, active_bytes } => {
                            self.backend.sync_state_capacity_scalar(state_name, *active_bytes)?;
                        }
                    }
                }
                PoolAction::ScheduleDramWriteThrough { session_id, kv_bytes, gdn_bytes } => {
                    self.backend.schedule_dram_write_through(session_id, *kv_bytes, *gdn_bytes)?;
                    let _ = self.pool.on_write_through_complete(session_id);
                }
                PoolAction::DemoteToDram { session_id, kv_bytes, gdn_bytes, already_written_through } => {
                    self.stats.dram_demotions += 1;
                    self.backend.demote_session_to_dram(session_id, *kv_bytes, *gdn_bytes, *already_written_through)?;
                }
                PoolAction::SpillToNvme { session_id, path, total_bytes, .. } => {
                    self.stats.nvme_spills += 1;
                    self.backend.spill_session_to_nvme(session_id, Path::new(path), *total_bytes)?;
                }
                PoolAction::PromoteFromNvme { session_id, path, total_bytes } => {
                    self.stats.nvme_restores += 1;
                    self.backend.restore_session_from_nvme(session_id, Path::new(path), *total_bytes)?;
                }
                PoolAction::PromoteFromDram { session_id, kv_bytes, gdn_bytes } => {
                    self.stats.dram_promotions += 1;
                    self.backend.promote_session_to_vram(session_id, *kv_bytes, *gdn_bytes)?;
                }
                PoolAction::DropColdSession { .. } | PoolAction::EvictRadixComponent { .. } => {}
            }
        }

        if expert_changed {
            self.sync_offload_policy_if_changed()?;
        }
        Ok(())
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

        PoolStatusResponse {
            model: self.backend.model_name().to_string(),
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
            pending_prefill_jobs: self.slicer.pending_jobs().len(),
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
    use crate::backend::{DecodeStepOutput, SimBackend};
    use std::sync::Barrier;

    struct BlockingPrefillBackend {
        inner: SimBackend,
        entered_prefill: Arc<Barrier>,
        release_prefill: Arc<Barrier>,
    }

    impl ServeBackend for BlockingPrefillBackend {
        fn model_name(&self) -> &str {
            self.inner.model_name()
        }
        fn total_routed_expert_bytes(&self) -> u64 {
            self.inner.total_routed_expert_bytes()
        }
        fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
            self.inner.tokenize(text)
        }
        fn detokenize(&self, token_id: u32) -> String {
            self.inner.detokenize(token_id)
        }
        fn resize_vmm_state(
            &self,
            state_name: &str,
            target_bytes: u64,
            shrink_tail_first: bool,
        ) -> Result<u64, ServeError> {
            self.inner.resize_vmm_state(state_name, target_bytes, shrink_tail_first)
        }
        fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError> {
            self.inner.sync_state_capacity_scalar(state_name, active_bytes)
        }
        fn schedule_dram_write_through(
            &self,
            session_id: &str,
            kv_bytes: u64,
            gdn_bytes: u64,
        ) -> Result<(), ServeError> {
            self.inner.schedule_dram_write_through(session_id, kv_bytes, gdn_bytes)
        }
        fn demote_session_to_dram(
            &self,
            session_id: &str,
            kv_bytes: u64,
            gdn_bytes: u64,
            already_written_through: bool,
        ) -> Result<(), ServeError> {
            self.inner.demote_session_to_dram(session_id, kv_bytes, gdn_bytes, already_written_through)
        }
        fn promote_session_to_vram(&self, session_id: &str, kv_bytes: u64, gdn_bytes: u64) -> Result<(), ServeError> {
            self.inner.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
        }
        fn spill_session_to_nvme(&self, session_id: &str, path: &Path, total_bytes: u64) -> Result<u64, ServeError> {
            self.inner.spill_session_to_nvme(session_id, path, total_bytes)
        }
        fn restore_session_from_nvme(
            &self,
            session_id: &str,
            path: &Path,
            total_bytes: u64,
        ) -> Result<u64, ServeError> {
            self.inner.restore_session_from_nvme(session_id, path, total_bytes)
        }
        fn prefill_chunk(
            &self,
            session_id: &str,
            expected_prefix: &[u32],
            tokens: &[u32],
            token_offset: usize,
            is_final_chunk: bool,
            sampling: SamplingRequest,
        ) -> Result<(), ServeError> {
            self.entered_prefill.wait();
            self.release_prefill.wait();
            self.inner.prefill_chunk(session_id, expected_prefix, tokens, token_offset, is_final_chunk, sampling)
        }
        fn decode_step(
            &self,
            session_id: &str,
            step_idx: usize,
            max_tokens: usize,
            sampling: SamplingRequest,
        ) -> Result<DecodeStepOutput, ServeError> {
            self.inner.decode_step(session_id, step_idx, max_tokens, sampling)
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
        handle
            .submit_generate(GenerateCommand {
                session_id: "blocker".to_string(),
                prompt: "hello".to_string(),
                prompt_tokens: Some(vec![1, 2, 3]),
                history_tokens: None,
                max_tokens: 1,
                sampling: SamplingRequest::default(),
                starts_in_think: false,
                stop_sequences: Vec::new(),
                priority: RequestPriority::Foreground,
                speculative_draft_tokens: 1,
                cancel: Arc::new(AtomicBool::new(false)),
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

        // `shutdown()` MUST NOT block even when the bounded command queue is 100% full!
        let t0 = Instant::now();
        handle.shutdown();
        assert!(t0.elapsed() < Duration::from_millis(200), "shutdown blocked on full queue: {:?}", t0.elapsed());

        // Unblock `prefill_chunk` and confirm the actor observes `shutdown_flag` and exits cleanly.
        release.wait();
        join.join().expect("actor joined cleanly");
    }
}
