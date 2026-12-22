//! Lightweight `axum` + `tokio` HTTP/1.1 + SSE server for `kaze-edge-serve`.
//!
//! Endpoints:
//! - `POST /v1/chat/completions` (OpenAI-compatible SSE + JSON, `tools`, `reasoning_content`, `logprobs`)
//! - `POST /v1/completions` (OpenAI legacy text completions for eval harnesses, `logprobs`, `echo`)
//! - `POST /v1/messages` (Anthropic-compatible 6-event SSE + JSON, `thinking` + `signature_delta`, `tool_use`)
//! - `POST /v1/messages/count_tokens` (Anthropic context pre-flight token counting)
//! - `POST /tokenize` (vLLM/RigMark `prompt` and llama.cpp `content` pure-CPU tokenization)
//! - `POST /v1/kv/warm` (frontend focus/keystroke KV/GDN promotion oracle)
//! - `POST /v1/kv/blur` (tab blur immediate DRAM demotion + `expert_cache` reclaim)
//! - `POST /v1/vram` (`{"reserve_mib": N}` elastic CUDA VMM shrink/grow + dynamic `offload_policy`)
//! - `GET /v1/pool/status` (live VMM/DRAM/Radix/ConcurrencyGate snapshot)
//! - `GET /v1/models` and `GET /v1/models/{id}`
//! - `GET /health`
//!
//! Features:
//! - Sole-owner `ServeBackend` teardown: `AppState` holds only lightweight [`PromptFrontend`]
//!   while `SchedulerActor` is the sole owner of `Arc<dyn ServeBackend>`.
//! - Per-session delta tokenization cache anchored strictly at verified special-token boundaries.
//! - CORS middleware handling `OPTIONS` preflight + permissive local-agent CORS headers (`anthropic-beta`).
//! - `DefaultBodyLimit::max(64 * 1024 * 1024)` (64 MiB) for long-context prompts.
//! - `Drop`-based client-disconnect cancellation ([`CancelOnDropStream`] & [`CancelGuard`]).
//! - Bounded shutdown drain timeout + immediate scheduler shutdown on `SIGINT`/`SIGTERM`.

use crate::actor::{spawn_scheduler_actor, GenerateCommand, SchedulerHandle, StreamEvent};
use crate::backend::{MediaAttachment, SamplingRequest, ServeBackend, StepTraceSink, TokenLogprob};
use crate::chat::{ChatRenderOptions, ChatRenderer};
use crate::parsers::{
    extract_tool_param_schemas, parse_assistant_output_with_schemas, prompt_ends_with_open_reasoning,
    ParsedAssistantOutput, ReasoningParserKind, StreamDelta, StreamOutputParser, ToolParamSchemas,
};
use crate::protocol::{
    attach_kaze_stats, build_multimodal_prefix_keys, canonicalize_anthropic_tools, canonicalize_messages_with_media,
    extract_anthropic_enable_thinking, format_anthropic_block_delta_payload, format_anthropic_block_start_payload,
    format_anthropic_block_stop_payload, format_anthropic_message_delta_payload,
    format_anthropic_message_start_payload, format_anthropic_parsed_json_response,
    format_openai_completion_json_response, format_openai_completion_sse_chunk, format_openai_completion_sse_usage,
    format_openai_parsed_json_response_with_logprobs, format_openai_sse_delta_payload_with_logprobs,
    format_openai_sse_done_payload, format_openai_sse_reasoning_payload, format_openai_sse_role_payload,
    format_openai_sse_tool_call_args_delta_payload, format_openai_sse_tool_call_payload,
    format_openai_sse_tool_call_start_payload, format_openai_sse_usage_payload, parse_request_priority,
    AnthropicCountTokensRequest, AnthropicMessagesRequest, CompletionPrompt, KvControlRequest, OpenAiChatRequest,
    OpenAiCompletionRequest, TokenizeRequest, VramControlRequest,
};
use crate::tokenizer::{longest_common_byte_prefix, EdgeTokenizer, SpecialTokenBoundary};
use crate::{ServeConfig, ServeError};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Request, State};
use axum::http::header::{
    HeaderName, HeaderValue, ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use kaze_edge_manifest::{ChatConfig, ToolParser, SCHEMA_VERSION};
use kaze_edge_pool::{FinishReason, PoolError, PrefixKey, RequestPriority};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::future::IntoFuture;
use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::Stream;

/// Maximum accepted HTTP request body size (`64 MiB`).
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Bounded per-request stream event channel capacity.
pub const STREAM_CHANNEL_CAPACITY: usize = 256;

/// Bounded drain window after shutdown signal so stalled sockets never deadlock `Drop` teardown.
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const RUNTIME_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

/// Bounded LRU prompt delta-tokenization cache limits.
const DELTA_CACHE_MAX_ENTRIES: usize = 64;
const DELTA_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn unix_timestamp_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn next_req_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

// ---------------------------------------------------------------------------
// Per-Session Delta Tokenization Cache & Lightweight `PromptFrontend`
// ---------------------------------------------------------------------------

struct CachedPromptData {
    prompt: String,
    tokens: Vec<u32>,
    boundaries: Vec<SpecialTokenBoundary>,
}

struct CachedPromptEntry {
    data: Arc<CachedPromptData>,
    approx_bytes: usize,
    last_used_seq: u64,
}

#[derive(Default)]
struct PromptTokenCache {
    entries: BTreeMap<String, CachedPromptEntry>,
    total_bytes: usize,
    seq: u64,
}

impl PromptTokenCache {
    fn find_best_base(&mut self, session_id: &str, new_prompt: &str) -> Option<Arc<CachedPromptData>> {
        if self.entries.contains_key(session_id) {
            self.seq = self.seq.wrapping_add(1);
            let seq = self.seq;
            if let Some(entry) = self.entries.get_mut(session_id) {
                entry.last_used_seq = seq;
                return Some(Arc::clone(&entry.data));
            }
        }
        // Anonymous multi-turn support: pick the cached entry with the longest shared prefix (>= 32 B).
        let new_bytes = new_prompt.as_bytes();
        let mut best_key: Option<String> = None;
        let mut best_lcp = 31usize;
        for (k, entry) in &self.entries {
            let lcp = longest_common_byte_prefix(entry.data.prompt.as_bytes(), new_bytes);
            if lcp > best_lcp {
                best_lcp = lcp;
                best_key = Some(k.clone());
            }
        }
        let key = best_key?;
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        let entry = self.entries.get_mut(&key)?;
        entry.last_used_seq = seq;
        Some(Arc::clone(&entry.data))
    }

    fn insert(&mut self, session_id: String, data: Arc<CachedPromptData>, approx_bytes: usize) {
        if approx_bytes > DELTA_CACHE_MAX_BYTES {
            return;
        }
        if let Some(old) = self.entries.remove(&session_id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes);
        }
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        while self.entries.len() >= DELTA_CACHE_MAX_ENTRIES
            || self.total_bytes.saturating_add(approx_bytes) > DELTA_CACHE_MAX_BYTES
        {
            let Some(oldest_key) = self.entries.iter().min_by_key(|(_, e)| e.last_used_seq).map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(approx_bytes);
        self.entries.insert(session_id, CachedPromptEntry { data, approx_bytes, last_used_seq: seq });
    }
}

/// Lightweight pure-CPU prompt rendering & tokenization frontend stored in [`AppState`] and
/// moved into `tokio::task::spawn_blocking` tasks so `SchedulerActor` remains the SOLE owner of
/// `Arc<dyn ServeBackend>` (guaranteeing deterministic GPU/VMM/worker `Drop` teardown).
#[derive(Clone)]
pub struct PromptFrontend {
    pub model_name: String,
    pub max_context_tokens: Option<usize>,
    pub created_epoch_secs: u64,
    pub chat_config: ChatConfig,
    pub chat_renderer: Option<Arc<ChatRenderer>>,
    fallback_renderer: Arc<ChatRenderer>,
    pub edge_tokenizer: Option<Arc<EdgeTokenizer>>,
    pub default_speculative_draft_tokens: usize,
    pub supports_logprobs: bool,
    pub supports_vision: bool,
    delta_cache: Arc<Mutex<PromptTokenCache>>,
}

impl PromptFrontend {
    /// Extracts pure-CPU frontend components from `backend` without cloning `Arc<dyn ServeBackend>`.
    pub fn from_backend(backend: &dyn ServeBackend) -> Self {
        let desc = backend.descriptor();
        let fallback_renderer = Arc::new(ChatRenderer::fallback_chatml_for_config(&desc.chat_config));
        Self {
            model_name: desc.model_name,
            max_context_tokens: desc.max_context_tokens,
            created_epoch_secs: unix_timestamp_secs(),
            chat_config: desc.chat_config,
            chat_renderer: desc.chat_renderer,
            fallback_renderer,
            edge_tokenizer: desc.edge_tokenizer,
            default_speculative_draft_tokens: desc.default_speculative_draft_tokens.max(1),
            supports_logprobs: desc.supports_logprobs,
            supports_vision: desc.capabilities.supports_vision,
            delta_cache: Arc::new(Mutex::new(PromptTokenCache::default())),
        }
    }

    fn tokenize_with_delta_cache(
        &self,
        cache_session_id: Option<&str>,
        prompt: &str,
    ) -> Result<Option<Vec<u32>>, ServeError> {
        let Some(ref tok) = self.edge_tokenizer else {
            return Ok(None);
        };
        let Some(session_id) = cache_session_id else {
            // Pure token-counting paths (`/v1/messages/count_tokens`) never pollute the LRU cache.
            return Ok(Some(tok.encode(prompt, false)?));
        };
        let cached_base = self.delta_cache.lock().ok().and_then(|mut c| c.find_best_base(session_id, prompt));
        let (tokens, boundaries) = if let Some(base) = cached_base {
            tok.encode_incremental(prompt, &base.prompt, &base.tokens, &base.boundaries)?
        } else {
            tok.encode_with_boundaries(prompt)?
        };
        let approx_bytes = prompt
            .len()
            .saturating_add(tokens.len().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(boundaries.len().saturating_mul(std::mem::size_of::<SpecialTokenBoundary>()));
        if approx_bytes <= DELTA_CACHE_MAX_BYTES {
            let data = Arc::new(CachedPromptData { prompt: prompt.to_string(), tokens: tokens.clone(), boundaries });
            if let Ok(mut cache) = self.delta_cache.lock() {
                cache.insert(session_id.to_string(), data, approx_bytes);
            }
        }
        Ok(Some(tokens))
    }

    fn prepare_chat_prompt(
        &self,
        cache_session_id: Option<&str>,
        system: Option<&crate::protocol::MessageContent>,
        messages: &[crate::protocol::ChatMessage],
        opts: &ChatRenderOptions,
        extra_kwargs: &BTreeMap<String, Value>,
    ) -> Result<PreparedPrompt, ServeError> {
        // Route both templated and template-less checkpoints through canonical Jinja2 rendering
        // (using `ChatRenderer::fallback_chatml_for_config()` when no checkpoint template exists).
        let renderer = self.chat_renderer.as_deref().unwrap_or(self.fallback_renderer.as_ref());
        let (canonical, media_attachments) =
            canonicalize_messages_with_media(system, messages, self.chat_config.media_placeholder_token.as_deref())?;
        let prompt = renderer.render_messages_with_kwargs(&canonical, opts, extra_kwargs)?;
        let prompt_tokens = self.tokenize_with_delta_cache(cache_session_id, &prompt)?;

        let prompt_prefix_keys = match (&prompt_tokens, media_attachments.is_empty()) {
            (Some(toks), false) => {
                let ph_toks =
                    self.chat_config.media_placeholder_token.as_deref().filter(|s| !s.is_empty()).and_then(|ph| {
                        let tok = self.edge_tokenizer.as_ref()?;
                        if let Some(id) = tok.inner().token_to_id(ph) {
                            Some(vec![id])
                        } else {
                            tok.encode(ph, false).ok().filter(|v| !v.is_empty())
                        }
                    });
                Some(build_multimodal_prefix_keys(toks, ph_toks.as_deref(), &media_attachments))
            }
            _ => None,
        };

        let starts_in_think = ReasoningParserKind::from_config(&self.chat_config) == ReasoningParserKind::ThinkTags
            && prompt_ends_with_open_reasoning(&self.chat_config, &prompt);

        Ok(PreparedPrompt { prompt, prompt_tokens, prompt_prefix_keys, media_attachments, starts_in_think })
    }
}

/// Shared application state cloned cheaply across `axum` handlers (owns ZERO `Arc<dyn ServeBackend>`).
#[derive(Clone)]
pub struct AppState {
    pub sched: SchedulerHandle,
    pub frontend: PromptFrontend,
    pub trace_sink: Option<Arc<dyn StepTraceSink>>,
}

/// Builds the complete `axum::Router` with all OpenAI, Anthropic, and control-plane endpoints,
/// CORS middleware, JSON 404 fallback, and 64 MiB body limit.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/completions", post(handle_openai_completions))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/v1/messages/count_tokens", post(handle_anthropic_count_tokens))
        .route("/tokenize", post(handle_tokenize))
        .route("/v1/kv/warm", post(handle_kv_warm))
        .route("/v1/kv/blur", post(handle_kv_blur))
        .route("/v1/vram", post(handle_vram_control))
        .route("/v1/pool/status", get(handle_pool_status))
        .route("/stats", get(handle_stats))
        .route("/kaze/trace/rotate", post(handle_trace_rotate))
        .route("/v1/models", get(handle_models))
        .route("/v1/models/{id}", get(handle_model_by_id))
        .route("/health", get(handle_health))
        .fallback(handle_not_found)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

fn build_trace_control_router(state: AppState) -> Router {
    Router::new()
        .route("/kaze/trace/rotate", post(handle_trace_rotate))
        .route("/health", get(handle_health))
        .fallback(handle_not_found)
        .with_state(state)
}

/// Wraps an SSE stream and flips `cancel` to `true` immediately on `Drop` (i.e. when the HTTP
/// client disconnects or cancels the request), halting GPU/CPU compute on the next step boundary.
pub struct CancelOnDropStream<S> {
    inner: S,
    cancel: Arc<AtomicBool>,
}

impl<S> CancelOnDropStream<S> {
    pub fn new(inner: S, cancel: Arc<AtomicBool>) -> Self {
        Self { inner, cancel }
    }
}

impl<S> Drop for CancelOnDropStream<S> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl<S> Stream for CancelOnDropStream<S>
where
    S: Stream + Unpin,
{
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

/// Guard held across async admission and non-streaming handlers so dropping the handler future on
/// client disconnect immediately cancels in-flight generation. Disarmed once handed off to an SSE
/// [`CancelOnDropStream`].
struct CancelGuard {
    cancel: Arc<AtomicBool>,
    armed: bool,
}

impl CancelGuard {
    fn new(cancel: Arc<AtomicBool>) -> Self {
        Self { cancel, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Running `axum` + `tokio` HTTP/1.1 + SSE server handle supporting non-blocking ephemeral
/// port bind (`127.0.0.1:0`) and deterministic graceful shutdown.
pub struct ServeHandle {
    local_addr: SocketAddr,
    sched: SchedulerHandle,
    shutdown_tx: Option<oneshot::Sender<()>>,
    server_thread: Option<JoinHandle<()>>,
    actor_thread: Option<JoinHandle<()>>,
}

impl ServeHandle {
    /// Starts the `axum` HTTP/SSE server and central scheduler actor in background threads.
    pub fn start(cfg: ServeConfig, backend: Arc<dyn ServeBackend>) -> Result<Self, ServeError> {
        Self::start_with_signals(cfg, backend, false)
    }

    fn start_with_signals(
        cfg: ServeConfig,
        backend: Arc<dyn ServeBackend>,
        listen_os_signals: bool,
    ) -> Result<Self, ServeError> {
        let std_listener = StdTcpListener::bind((cfg.host.as_str(), cfg.port))
            .map_err(|e| ServeError::Io(format!("bind {}:{}: {e}", cfg.host, cfg.port)))?;
        let local_addr = std_listener.local_addr().map_err(|e| ServeError::Io(format!("local_addr: {e}")))?;
        std_listener.set_nonblocking(true).map_err(|e| ServeError::Io(format!("set_nonblocking: {e}")))?;

        let std_trace_listener = match cfg.trace_port {
            Some(tp) if tp != cfg.port && tp != local_addr.port() => {
                let tl = StdTcpListener::bind((cfg.host.as_str(), tp))
                    .map_err(|e| ServeError::Io(format!("bind trace control {}:{}: {e}", cfg.host, tp)))?;
                tl.set_nonblocking(true).map_err(|e| ServeError::Io(format!("trace listener set_nonblocking: {e}")))?;
                Some(tl)
            }
            _ => None,
        };

        // Extract pure-CPU `PromptFrontend` BEFORE moving `backend` exclusively into `SchedulerActor`.
        let frontend = PromptFrontend::from_backend(backend.as_ref());
        let (sched, actor_thread) = spawn_scheduler_actor(&cfg, backend)?;
        let state = AppState { sched: sched.clone(), frontend, trace_sink: cfg.trace_sink.clone() };
        let sched_for_shutdown = sched.clone();

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), ServeError>>();

        let server_thread = thread::Builder::new()
            .name("kaze-edge-http".to_string())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build() {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = ready_tx.send(Err(ServeError::Io(format!("tokio runtime init: {e}"))));
                        return;
                    }
                };

                rt.block_on(async move {
                    let listener = match tokio::net::TcpListener::from_std(std_listener) {
                        Ok(l) => l,
                        Err(e) => {
                            let _ = ready_tx.send(Err(ServeError::Io(format!("tokio listener: {e}"))));
                            return;
                        }
                    };
                    let trace_listener = match std_trace_listener {
                        Some(tl) => match tokio::net::TcpListener::from_std(tl) {
                            Ok(l) => Some(l),
                            Err(e) => {
                                let _ = ready_tx.send(Err(ServeError::Io(format!("tokio trace listener: {e}"))));
                                return;
                            }
                        },
                        None => None,
                    };
                    let trace_state = state.clone();
                    let app = build_router(state);
                    let _ = ready_tx.send(Ok(()));

                    let (drain_tx, drain_rx) = oneshot::channel::<()>();
                    let (trace_shut_tx, trace_shut_rx) = oneshot::channel::<()>();
                    let trace_task = trace_listener.map(|tl| {
                        let trace_app = build_trace_control_router(trace_state);
                        tokio::spawn(async move {
                            let _ = axum::serve(tl, trace_app)
                                .with_graceful_shutdown(async move {
                                    let _ = trace_shut_rx.await;
                                })
                                .await;
                        })
                    });

                    let serve_fut = axum::serve(listener, app)
                        .with_graceful_shutdown(async move {
                            if listen_os_signals {
                                wait_for_shutdown_signal(shutdown_rx).await;
                            } else {
                                let _ = shutdown_rx.await;
                            }
                            let _ = trace_shut_tx.send(());
                            sched_for_shutdown.shutdown();
                            let _ = drain_tx.send(());
                        })
                        .into_future();
                    tokio::pin!(serve_fut);

                    tokio::select! {
                        res = &mut serve_fut => {
                            let _ = res;
                        }
                        _ = drain_rx => {
                            let _ = tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, &mut serve_fut).await;
                        }
                    }
                    if let Some(t) = trace_task {
                        let _ = tokio::time::timeout(Duration::from_secs(1), t).await;
                    }
                });

                // Bound Tokio blocking-pool / task teardown so no stalled client can hang Drop.
                rt.shutdown_timeout(RUNTIME_SHUTDOWN_TIMEOUT);
            })
            .map_err(|e| ServeError::Io(e.to_string()))?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                sched.shutdown();
                let _ = actor_thread.join();
                let _ = server_thread.join();
                return Err(e);
            }
            Err(_) => {
                sched.shutdown();
                let _ = actor_thread.join();
                let _ = server_thread.join();
                return Err(ServeError::Io("HTTP server thread exited before ready".into()));
            }
        }

        Ok(Self {
            local_addr,
            sched,
            shutdown_tx: Some(shutdown_tx),
            server_thread: Some(server_thread),
            actor_thread: Some(actor_thread),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn scheduler(&self) -> &SchedulerHandle {
        &self.sched
    }

    /// Signals graceful shutdown and joins both the scheduler actor (dropping `Arc<dyn ServeBackend>`
    /// deterministically) and the HTTP runtime thread.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    /// Blocks until the HTTP server thread exits (used by [`run_server`]).
    pub fn wait_forever(mut self) {
        if let Some(h) = self.server_thread.take() {
            let _ = h.join();
        }
        self.sched.shutdown();
        if let Some(h) = self.actor_thread.take() {
            let _ = h.join();
        }
    }

    fn stop_inner(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.sched.shutdown();
        // Join the scheduler actor FIRST so the sole `Arc<dyn ServeBackend>` drops deterministically
        // even while Tokio's blocking pool finishes draining any pure-CPU `PromptFrontend` tasks.
        if let Some(h) = self.actor_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.server_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServeHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Non-blocking convenience entrypoint starting the HTTP/SSE server and returning [`ServeHandle`].
pub fn start_server(cfg: ServeConfig, backend: Arc<dyn ServeBackend>) -> Result<ServeHandle, ServeError> {
    ServeHandle::start(cfg, backend)
}

/// Blocking server entrypoint for `kaze-edge serve`, exiting cleanly on `SIGINT` / `SIGTERM`
/// so CUDA VMM mappings, resident worker threads, and `O_DIRECT` descriptors run `Drop`.
pub fn run_server(cfg: ServeConfig, backend: Arc<dyn ServeBackend>) -> Result<(), ServeError> {
    let handle = ServeHandle::start_with_signals(cfg, backend, true)?;
    handle.wait_forever();
    Ok(())
}

async fn wait_for_shutdown_signal(shutdown_rx: oneshot::Receiver<()>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                let _ = sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = shutdown_rx => {}
        () = ctrl_c => {}
        () = terminate => {}
    }
}

// ---------------------------------------------------------------------------
// Spec-Compliant Error Envelopes (OpenAI & Anthropic)
// ---------------------------------------------------------------------------

fn openai_error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
            }
        })),
    )
        .into_response()
}

fn anthropic_error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn map_serve_error_openai(err: ServeError) -> Response {
    match err {
        ServeError::Conflict(msg) => openai_error_response(StatusCode::CONFLICT, "conflict_error", msg),
        ServeError::Capacity(msg) => {
            openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable_error", msg)
        }
        ServeError::Pool(PoolError::UnknownSession(sid)) => {
            openai_error_response(StatusCode::NOT_FOUND, "not_found_error", format!("unknown session `{sid}`"))
        }
        ServeError::Pool(PoolError::UnsupportedOperation(msg)) => {
            openai_error_response(StatusCode::NOT_IMPLEMENTED, "unsupported_operation_error", msg)
        }
        ServeError::Pool(PoolError::OutOfCapacity { requested_bytes, available_bytes }) => openai_error_response(
            StatusCode::CONFLICT,
            "conflict_error",
            format!("VRAM capacity exhausted (need {requested_bytes} B, available {available_bytes} B)"),
        ),
        ServeError::Pool(PoolError::InvalidConfig(msg)) | ServeError::Http(msg) => {
            openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        ServeError::Json(e) => openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
        ServeError::Backend(msg) if msg.contains("scheduler actor") => {
            openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable_error", msg)
        }
        other => openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", other.to_string()),
    }
}

fn map_serve_error_anthropic(err: ServeError) -> Response {
    match err {
        ServeError::Conflict(msg) => anthropic_error_response(StatusCode::CONFLICT, "conflict_error", msg),
        ServeError::Capacity(msg) => anthropic_error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", msg),
        ServeError::Pool(PoolError::UnknownSession(sid)) => {
            anthropic_error_response(StatusCode::NOT_FOUND, "not_found_error", format!("unknown session `{sid}`"))
        }
        ServeError::Pool(PoolError::UnsupportedOperation(msg)) => {
            anthropic_error_response(StatusCode::NOT_IMPLEMENTED, "invalid_request_error", msg)
        }
        ServeError::Pool(PoolError::OutOfCapacity { requested_bytes, available_bytes }) => anthropic_error_response(
            StatusCode::CONFLICT,
            "overloaded_error",
            format!("VRAM capacity exhausted (need {requested_bytes} B, available {available_bytes} B)"),
        ),
        ServeError::Pool(PoolError::InvalidConfig(msg)) | ServeError::Http(msg) => {
            anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        ServeError::Json(e) => {
            anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string())
        }
        ServeError::Backend(msg) if msg.contains("scheduler actor") => {
            anthropic_error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", msg)
        }
        other => anthropic_error_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Request Validation Helpers
// ---------------------------------------------------------------------------

enum ToolChoiceDecision {
    Auto,
    None,
}

fn validate_openai_tool_choice(val: Option<&Value>) -> Result<ToolChoiceDecision, String> {
    let Some(v) = val else {
        return Ok(ToolChoiceDecision::Auto);
    };
    match v {
        Value::Null => Ok(ToolChoiceDecision::Auto),
        Value::String(s) if s == "auto" => Ok(ToolChoiceDecision::Auto),
        Value::String(s) if s == "none" => Ok(ToolChoiceDecision::None),
        Value::String(s) if s == "required" => {
            Err("tool_choice=\"required\" is not supported without constrained decoding".to_string())
        }
        Value::Object(_) => {
            Err("forced function selection in tool_choice is not supported without constrained decoding".to_string())
        }
        _ => Err(format!("unsupported tool_choice value: {v}")),
    }
}

fn validate_anthropic_tool_choice(val: Option<&Value>) -> Result<ToolChoiceDecision, String> {
    let Some(v) = val else {
        return Ok(ToolChoiceDecision::Auto);
    };
    match v {
        Value::Null => Ok(ToolChoiceDecision::Auto),
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("auto") | None => Ok(ToolChoiceDecision::Auto),
            Some("none") => Ok(ToolChoiceDecision::None),
            Some(other) => Err(format!("tool_choice.type=\"{other}\" is not supported without constrained decoding")),
        },
        _ => Err(format!("unsupported Anthropic tool_choice value: {v}")),
    }
}

fn validate_response_format(val: Option<&Value>) -> Result<(), String> {
    let Some(v) = val else {
        return Ok(());
    };
    match v {
        Value::Null => Ok(()),
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("text") | None => Ok(()),
            Some(other) => {
                Err(format!("response_format.type=\"{other}\" is not supported without constrained decoding"))
            }
        },
        _ => Err(format!("unsupported response_format value: {v}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_validated_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    seed: Option<i64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    min_tokens: Option<usize>,
    max_tokens: Option<usize>,
    ignore_eos: bool,
    logprobs: bool,
    top_logprobs: usize,
    tokenizer: Option<&EdgeTokenizer>,
) -> Result<SamplingRequest, String> {
    if let Some(k) = top_k {
        if k < 0 {
            return Err("top_k must be >= 0".into());
        }
    }
    let temperature = temperature.unwrap_or(0.0);
    let default_top_p =
        if temperature > 0.0 { tokenizer.and_then(EdgeTokenizer::default_top_p).unwrap_or(1.0) } else { 1.0 };
    let default_top_k =
        if temperature > 0.0 { tokenizer.and_then(EdgeTokenizer::default_top_k).unwrap_or(0).max(0) } else { 0 };
    let top_p = top_p.unwrap_or(default_top_p);
    let top_k = top_k.unwrap_or(default_top_k);
    let min_p = min_p.unwrap_or(0.0);
    let presence_penalty = presence_penalty.unwrap_or(0.0);
    let frequency_penalty = frequency_penalty.unwrap_or(0.0);
    let repetition_penalty = repetition_penalty.unwrap_or(1.0);
    let min_tokens = min_tokens.unwrap_or(0);

    if let Some(max_tok) = max_tokens {
        if min_tokens > max_tok {
            return Err(format!("min_tokens ({min_tokens}) must be <= max_tokens ({max_tok})"));
        }
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be a finite number >= 0.0".into());
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err("top_p must be a finite number in [0.0, 1.0]".into());
    }
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err("min_p must be a finite number in [0.0, 1.0]".into());
    }
    if !presence_penalty.is_finite() {
        return Err("presence_penalty must be finite".into());
    }
    if !frequency_penalty.is_finite() {
        return Err("frequency_penalty must be finite".into());
    }
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err("repetition_penalty must be a finite number > 0.0".into());
    }

    Ok(SamplingRequest {
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        min_tokens,
        ignore_eos,
        logprobs,
        top_logprobs,
    })
}

fn with_session_id_header(mut resp: Response, session_id: &str) -> Response {
    if let Ok(val) = HeaderValue::from_str(session_id) {
        resp.headers_mut().insert(HeaderName::from_static("x-session-id"), val);
    }
    resp
}

struct CompletedGeneration {
    text: String,
    logprobs: Vec<TokenLogprob>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_reason: FinishReason,
    stop_sequence: Option<String>,
    parsed: Option<ParsedAssistantOutput>,
    mean_accept_len: Option<f64>,
}

enum GenerationCollectError {
    Backend(String),
    Interrupted(&'static str),
}

async fn run_generation_to_completion(
    mut rx: tokio_mpsc::Receiver<StreamEvent>,
    collect_logprobs: bool,
    backpressure_timed_out: &AtomicBool,
) -> Result<CompletedGeneration, GenerationCollectError> {
    let mut text = String::new();
    let mut logprobs = Vec::new();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::Stop;
    let mut stop_sequence = None;
    let mut parsed = None;
    let mut mean_accept_len = None;
    let mut saw_done = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Started { prompt_tokens: pt, cached_tokens: ct } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token { text: piece, logprob, .. } => {
                text.push_str(&piece);
                if collect_logprobs {
                    if let Some(lp) = logprob {
                        logprobs.push(lp);
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                stop_sequence: ss,
                prompt_tokens: pt,
                completion_tokens: ct,
                parsed: p,
                mean_accept_len: mal,
            } => {
                finish_reason = fr;
                stop_sequence = ss;
                prompt_tokens = pt;
                completion_tokens = ct;
                parsed = p;
                mean_accept_len = mal;
                saw_done = true;
                break;
            }
            StreamEvent::Error(msg) => {
                return Err(GenerationCollectError::Backend(msg));
            }
        }
    }

    if !saw_done {
        let msg = if backpressure_timed_out.load(Ordering::Acquire) {
            "stream backpressure timeout"
        } else {
            "generation interrupted before completion"
        };
        return Err(GenerationCollectError::Interrupted(msg));
    }

    Ok(CompletedGeneration {
        text,
        logprobs,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        finish_reason,
        stop_sequence,
        parsed,
        mean_accept_len,
    })
}

// ---------------------------------------------------------------------------
// Middleware & Route Handlers
// ---------------------------------------------------------------------------

async fn cors_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        attach_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    attach_cors_headers(resp.headers_mut());
    resp
}

fn attach_cors_headers(headers: &mut HeaderMap) {
    headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    headers.insert(ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
    headers.insert(
        ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(
            "Content-Type, Authorization, X-Session-Id, X-Priority, x-api-key, anthropic-version, anthropic-beta",
        ),
    );
}

async fn handle_not_found(method: Method, uri: axum::http::Uri) -> impl IntoResponse {
    let msg = format!("unknown route {method} {}", uri.path());
    if uri.path().starts_with("/v1/messages") {
        anthropic_error_response(StatusCode::NOT_FOUND, "not_found_error", msg)
    } else {
        openai_error_response(StatusCode::NOT_FOUND, "not_found_error", msg)
    }
}

async fn handle_health(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "model": state.sched.model_name(),
        "schema_version": SCHEMA_VERSION,
    }))
}

async fn handle_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.sched.model_name(),
            "object": "model",
            "created": state.frontend.created_epoch_secs,
            "owned_by": "kaze-edge",
            "max_model_len": state.frontend.max_context_tokens,
        }]
    }))
}

async fn handle_model_by_id(State(state): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    if id == state.sched.model_name() {
        Json(json!({
            "id": state.sched.model_name(),
            "object": "model",
            "created": state.frontend.created_epoch_secs,
            "owned_by": "kaze-edge",
            "max_model_len": state.frontend.max_context_tokens,
        }))
        .into_response()
    } else {
        openai_error_response(StatusCode::NOT_FOUND, "not_found_error", format!("model `{id}` not found"))
    }
}

async fn handle_tokenize(State(state): State<AppState>, body: Bytes) -> Response {
    let parsed: TokenizeRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid tokenize request: {e}"),
            );
        }
    };
    let (text, default_add_special) = match (parsed.prompt, parsed.content) {
        (Some(prompt), None) => (prompt, true),
        (None, Some(content)) => (content, false),
        (Some(_), Some(_)) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "specify only one of `prompt` or `content`",
            );
        }
        (None, None) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "either `prompt` or `content` is required",
            );
        }
    };
    let add_special_tokens = parsed.add_special_tokens.or(parsed.add_special).unwrap_or(default_add_special);

    let tokens = if let Some(tok) = state.frontend.edge_tokenizer.clone() {
        match tokio::task::spawn_blocking(move || tok.encode(&text, add_special_tokens)).await {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return map_serve_error_openai(e),
            Err(e) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("tokenize task failed: {e}"),
                );
            }
        }
    } else if text.is_empty() {
        Vec::new()
    } else {
        match state.sched.tokenize_async(text).await {
            Ok(ids) => ids,
            Err(e) => return map_serve_error_openai(e),
        }
    };

    let count = tokens.len();
    Json(json!({
        "tokens": tokens,
        "count": count,
        "max_model_len": state.frontend.max_context_tokens,
    }))
    .into_response()
}

async fn handle_pool_status(State(state): State<AppState>) -> Response {
    match state.sched.pool_status_async().await {
        Ok(status) => Json(status).into_response(),
        Err(e) => map_serve_error_openai(e),
    }
}

async fn handle_stats(State(state): State<AppState>) -> Response {
    match state.sched.pool_status_async().await {
        Ok(status) => {
            let mut val = serde_json::to_value(&status.stats).unwrap_or_else(|_| json!({}));
            attach_kaze_stats(&mut val, Some(status.stats.mean_accept_len));
            Json(val).into_response()
        }
        Err(e) => map_serve_error_openai(e),
    }
}

async fn handle_trace_rotate(State(state): State<AppState>) -> Response {
    let Some(ref sink) = state.trace_sink else {
        return openai_error_response(StatusCode::NOT_FOUND, "not_found_error", "online tracing is not enabled");
    };
    let sink = Arc::clone(sink);
    match tokio::task::spawn_blocking(move || sink.rotate_now()).await {
        Ok(Ok(path)) => Json(json!({ "status": "ok", "rotated": path })).into_response(),
        Ok(Err(e)) => openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
        Err(e) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            format!("trace rotate task failed: {e}"),
        ),
    }
}

async fn handle_kv_warm(State(state): State<AppState>, body: Bytes) -> Response {
    handle_kv_control(state, body, true).await
}

async fn handle_kv_blur(State(state): State<AppState>, body: Bytes) -> Response {
    handle_kv_control(state, body, false).await
}

async fn handle_kv_control(state: AppState, body: Bytes, is_warm: bool) -> Response {
    let parsed: KvControlRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON: {e}"),
            );
        }
    };
    let res = if is_warm {
        state.sched.kv_warm_async(parsed.session_id).await
    } else {
        state.sched.kv_blur_async(parsed.session_id).await
    };
    match res {
        Ok(val) => Json(val).into_response(),
        Err(e) => map_serve_error_openai(e),
    }
}

async fn handle_vram_control(State(state): State<AppState>, body: Bytes) -> Response {
    let parsed: VramControlRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON: {e}"),
            );
        }
    };
    match state.sched.vram_reserve_async(parsed.reserve_mib).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => map_serve_error_openai(e),
    }
}

fn resolve_session_id(body_sid: Option<String>, headers: &HeaderMap) -> String {
    if let Some(s) = body_sid.filter(|s| !s.trim().is_empty()) {
        return s;
    }
    if let Some(s) = headers.get("x-session-id").and_then(|v| v.to_str().ok()).filter(|s| !s.trim().is_empty()) {
        return s.to_string();
    }
    next_req_id("sess")
}

fn resolve_priority(body_priority: Option<&str>, headers: &HeaderMap) -> RequestPriority {
    if let Some(p) = body_priority.filter(|s| !s.trim().is_empty()) {
        return parse_request_priority(Some(p));
    }
    let header_prio = headers.get("x-priority").and_then(|v| v.to_str().ok());
    parse_request_priority(header_prio)
}

struct PreparedPrompt {
    prompt: String,
    prompt_tokens: Option<Vec<u32>>,
    prompt_prefix_keys: Option<Vec<PrefixKey>>,
    media_attachments: Vec<MediaAttachment>,
    starts_in_think: bool,
}

async fn handle_openai_chat(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let parsed: OpenAiChatRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid OpenAI chat request: {e}"),
            );
        }
    };
    if parsed.messages.is_empty() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be a non-empty array",
        );
    }
    if let Some(n) = parsed.n {
        if n != 1 {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("n={n} is not supported (only n=1 is supported)"),
            );
        }
    }
    if let Err(msg) = validate_response_format(parsed.response_format.as_ref()) {
        return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }
    let tool_choice = match validate_openai_tool_choice(parsed.tool_choice.as_ref()) {
        Ok(tc) => tc,
        Err(msg) => return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let suppress_tool_parsing = matches!(tool_choice, ToolChoiceDecision::None);

    let requested_max_tokens = parsed.max_completion_tokens.or(parsed.max_tokens);
    if requested_max_tokens == Some(0) {
        return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", "max_tokens must be >= 1");
    }

    if let Some(top_lp) = parsed.top_logprobs {
        if top_lp > 20 {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "top_logprobs must be <= 20",
            );
        }
        if parsed.logprobs == Some(false) {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "top_logprobs requires logprobs=true",
            );
        }
    }
    let want_logprobs = parsed.logprobs.unwrap_or(false) || parsed.top_logprobs.is_some();
    if want_logprobs && !state.frontend.supports_logprobs {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "logprobs requested but active backend does not expose logits output",
        );
    }
    let top_logprobs = parsed.top_logprobs.unwrap_or(0);

    let sampling = match build_validated_sampling(
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.seed,
        parsed.presence_penalty,
        parsed.frequency_penalty,
        parsed.repetition_penalty,
        parsed.min_tokens,
        requested_max_tokens,
        parsed.ignore_eos,
        want_logprobs,
        top_logprobs,
        state.frontend.edge_tokenizer.as_deref(),
    ) {
        Ok(s) => s,
        Err(msg) => return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };

    let session_id = resolve_session_id(parsed.session_id, &headers);
    let priority = resolve_priority(parsed.priority.as_deref(), &headers);
    let model = parsed.model.unwrap_or_else(|| state.sched.model_name().to_string());
    let req_id = next_req_id("chatcmpl");
    let created = unix_timestamp_secs();

    let mut extra_kwargs = BTreeMap::new();
    if let Some(Value::Object(map)) = parsed.chat_template_kwargs {
        for (k, v) in map {
            extra_kwargs.insert(k, v);
        }
    }
    if let Some(effort) = parsed.reasoning_effort {
        extra_kwargs.insert("reasoning_effort".to_string(), Value::String(effort));
    }

    // Keep `tools` in the rendered prompt even when `tool_choice == "none"` so the KV prefix
    // cache stays warm across turns; tool parsing/emission remains suppressed via `suppress_tool_parsing`.
    let tool_schemas =
        if suppress_tool_parsing { ToolParamSchemas::new() } else { extract_tool_param_schemas(&parsed.tools) };
    let render_opts =
        ChatRenderOptions { add_generation_prompt: true, enable_thinking: parsed.enable_thinking, tools: parsed.tools };

    let frontend_for_prep = state.frontend.clone();
    let sid_for_prep = session_id.clone();
    let messages_for_prep = parsed.messages;
    let prepared = match tokio::task::spawn_blocking(move || {
        frontend_for_prep.prepare_chat_prompt(
            Some(&sid_for_prep),
            None,
            &messages_for_prep,
            &render_opts,
            &extra_kwargs,
        )
    })
    .await
    {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
        }
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("prompt preparation task failed: {e}"),
            );
        }
    };

    let mut effective_chat_cfg = state.frontend.chat_config.clone();
    if suppress_tool_parsing {
        effective_chat_cfg.tool_parser = Some(ToolParser::None);
    }
    let stop_sequences = parsed.stop.map_or_else(Vec::new, crate::protocol::StopCondition::into_vec);

    let cancel = Arc::new(AtomicBool::new(false));
    let backpressure_timed_out = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelGuard::new(Arc::clone(&cancel));
    let (tx, rx) = tokio_mpsc::channel(STREAM_CHANNEL_CAPACITY);

    let cmd = GenerateCommand {
        session_id: session_id.clone(),
        prompt: prepared.prompt,
        prompt_tokens: prepared.prompt_tokens,
        prompt_prefix_keys: prepared.prompt_prefix_keys,
        media_attachments: prepared.media_attachments,
        max_tokens: requested_max_tokens,
        sampling,
        starts_in_think: prepared.starts_in_think,
        stop_sequences,
        priority,
        speculative_draft_tokens: parsed
            .speculative_draft_tokens
            .unwrap_or(state.frontend.default_speculative_draft_tokens)
            .max(1),
        tool_schemas: tool_schemas.clone(),
        suppress_tool_parsing,
        tool_call_id_prefix: Some(req_id.clone()),
        parse_output_on_finish: !parsed.stream,
        cancel: Arc::clone(&cancel),
        backpressure_timed_out: Arc::clone(&backpressure_timed_out),
        stream_tx: tx,
    };

    if let Err(e) = state.sched.submit_generate_async(cmd).await {
        return map_serve_error_openai(e);
    }

    if parsed.stream {
        cancel_guard.disarm();
        let include_usage = parsed.stream_options.as_ref().and_then(|opts| opts.include_usage).unwrap_or(false);
        let stream = OpenAiSseStream::new(
            ReceiverStream::new(rx),
            effective_chat_cfg,
            prepared.starts_in_think,
            tool_schemas,
            req_id,
            created,
            model,
            session_id.clone(),
            include_usage,
            backpressure_timed_out,
        );
        let resp = Sse::new(CancelOnDropStream::new(stream, cancel))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
            .into_response();
        return with_session_id_header(resp, &session_id);
    }

    let done = match run_generation_to_completion(rx, want_logprobs, &backpressure_timed_out).await {
        Ok(d) => d,
        Err(GenerationCollectError::Backend(msg)) => {
            return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
        }
        Err(GenerationCollectError::Interrupted(msg)) => {
            return openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
        }
    };

    // Single-pass parse: reuse the actor's already-parsed output when present.
    let parsed_out = done.parsed.unwrap_or_else(|| {
        parse_assistant_output_with_schemas(
            &effective_chat_cfg,
            &done.text,
            prepared.starts_in_think,
            &tool_schemas,
            Some(&req_id),
        )
    });
    let mut finish_reason = done.finish_reason;
    if !suppress_tool_parsing {
        let tool_parser_active = effective_chat_cfg.tool_parser.unwrap_or(ToolParser::None) != ToolParser::None;
        if tool_parser_active {
            if finish_reason == FinishReason::Stop && done.stop_sequence.is_none() && !parsed_out.tool_calls.is_empty()
            {
                finish_reason = FinishReason::ToolCalls;
            } else if finish_reason == FinishReason::ToolCalls && parsed_out.tool_calls.is_empty() {
                finish_reason = FinishReason::Stop;
            }
        }
    }

    let lp_slice = want_logprobs.then_some(done.logprobs.as_slice());
    let mut payload = format_openai_parsed_json_response_with_logprobs(
        &req_id,
        created,
        &model,
        &session_id,
        &parsed_out,
        finish_reason,
        done.prompt_tokens,
        done.completion_tokens,
        done.cached_tokens,
        lp_slice,
    );
    attach_kaze_stats(&mut payload, done.mean_accept_len);
    with_session_id_header(Json(payload).into_response(), &session_id)
}

async fn handle_openai_completions(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let parsed: OpenAiCompletionRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid OpenAI completions request: {e}"),
            );
        }
    };
    if let Some(n) = parsed.n {
        if n != 1 {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("n={n} is not supported (only n=1 is supported)"),
            );
        }
    }
    if parsed.max_tokens == Some(0) {
        return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", "max_tokens must be >= 1");
    }

    let want_logprobs = parsed.logprobs.is_some();
    if want_logprobs && !state.frontend.supports_logprobs {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "logprobs requested but active backend does not expose logits output",
        );
    }
    let top_logprobs = parsed.logprobs.unwrap_or(0).min(20);

    let sampling = match build_validated_sampling(
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.seed,
        parsed.presence_penalty,
        parsed.frequency_penalty,
        parsed.repetition_penalty,
        parsed.min_tokens,
        parsed.max_tokens,
        parsed.ignore_eos,
        want_logprobs,
        top_logprobs,
        state.frontend.edge_tokenizer.as_deref(),
    ) {
        Ok(s) => s,
        Err(msg) => return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };

    let (prompt_str, explicit_tokens): (String, Option<Vec<u32>>) = match parsed.prompt {
        CompletionPrompt::Single(s) => (s, None),
        CompletionPrompt::Multiple(mut v) => {
            if v.len() != 1 {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "prompt array must contain exactly 1 prompt",
                );
            }
            (v.remove(0), None)
        }
        CompletionPrompt::Tokens(toks) => {
            if toks.is_empty() {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "prompt token array must be non-empty",
                );
            }
            (String::new(), Some(toks))
        }
        CompletionPrompt::TokenBatches(mut batches) => {
            if batches.len() != 1 || batches[0].is_empty() {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "prompt token batch array must contain exactly 1 non-empty sequence",
                );
            }
            (String::new(), Some(batches.remove(0)))
        }
    };

    let session_id = resolve_session_id(parsed.session_id, &headers);
    let priority = resolve_priority(parsed.priority.as_deref(), &headers);
    let model = parsed.model.unwrap_or_else(|| state.sched.model_name().to_string());
    let req_id = next_req_id("cmpl");
    let created = unix_timestamp_secs();

    let echo_prompt = if parsed.echo {
        if let Some(ref toks) = explicit_tokens {
            if let Some(tok) = state.frontend.edge_tokenizer.clone() {
                let toks_owned = toks.clone();
                match tokio::task::spawn_blocking(move || tok.decode(&toks_owned, false)).await {
                    Ok(Ok(s)) => s,
                    Ok(Err(e)) => return map_serve_error_openai(e),
                    Err(e) => {
                        return openai_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "server_error",
                            format!("prompt decode task failed: {e}"),
                        );
                    }
                }
            } else {
                match state.sched.detokenize_async(toks.clone()).await {
                    Ok(s) => s,
                    Err(e) => return map_serve_error_openai(e),
                }
            }
        } else {
            prompt_str.clone()
        }
    } else {
        String::new()
    };

    let prompt_tokens = if let Some(toks) = explicit_tokens {
        Some(toks)
    } else if state.frontend.edge_tokenizer.is_some() {
        let frontend_for_tok = state.frontend.clone();
        let sid_for_tok = session_id.clone();
        let prompt_for_tok = prompt_str.clone();
        match tokio::task::spawn_blocking(move || {
            frontend_for_tok.tokenize_with_delta_cache(Some(&sid_for_tok), &prompt_for_tok)
        })
        .await
        {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                return openai_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
            }
            Err(e) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("prompt tokenization task failed: {e}"),
                );
            }
        }
    } else {
        None
    };

    let stop_sequences = parsed.stop.map_or_else(Vec::new, crate::protocol::StopCondition::into_vec);
    let cancel = Arc::new(AtomicBool::new(false));
    let backpressure_timed_out = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelGuard::new(Arc::clone(&cancel));
    let (tx, rx) = tokio_mpsc::channel(STREAM_CHANNEL_CAPACITY);

    let cmd = GenerateCommand {
        session_id: session_id.clone(),
        prompt: prompt_str,
        prompt_tokens,
        prompt_prefix_keys: None,
        media_attachments: Vec::new(),
        max_tokens: parsed.max_tokens,
        sampling,
        starts_in_think: false,
        stop_sequences,
        priority,
        speculative_draft_tokens: parsed
            .speculative_draft_tokens
            .unwrap_or(state.frontend.default_speculative_draft_tokens)
            .max(1),
        tool_schemas: ToolParamSchemas::new(),
        suppress_tool_parsing: true,
        tool_call_id_prefix: None,
        parse_output_on_finish: false,
        cancel: Arc::clone(&cancel),
        backpressure_timed_out: Arc::clone(&backpressure_timed_out),
        stream_tx: tx,
    };

    if let Err(e) = state.sched.submit_generate_async(cmd).await {
        return map_serve_error_openai(e);
    }

    if parsed.stream {
        cancel_guard.disarm();
        let include_usage = parsed.stream_options.as_ref().and_then(|opts| opts.include_usage).unwrap_or(false);
        let echo_prefix = parsed.echo.then_some(echo_prompt);
        let stream = OpenAiCompletionsSseStream::new(
            ReceiverStream::new(rx),
            req_id,
            created,
            model,
            session_id.clone(),
            echo_prefix,
            include_usage,
            want_logprobs,
            backpressure_timed_out,
        );
        let resp = Sse::new(CancelOnDropStream::new(stream, cancel))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
            .into_response();
        return with_session_id_header(resp, &session_id);
    }

    let done = match run_generation_to_completion(rx, want_logprobs, &backpressure_timed_out).await {
        Ok(d) => d,
        Err(GenerationCollectError::Backend(msg)) => {
            return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
        }
        Err(GenerationCollectError::Interrupted(msg)) => {
            return openai_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
        }
    };

    let base_offset = if parsed.echo { echo_prompt.chars().count() } else { 0 };
    let full_text = if parsed.echo {
        let mut combined = echo_prompt;
        combined.push_str(&done.text);
        combined
    } else {
        done.text
    };

    let lp_slice = want_logprobs.then_some(done.logprobs.as_slice());
    let mut payload = format_openai_completion_json_response(
        &req_id,
        created,
        &model,
        &session_id,
        &full_text,
        done.finish_reason,
        done.prompt_tokens,
        done.completion_tokens,
        done.cached_tokens,
        lp_slice,
        base_offset,
    );
    attach_kaze_stats(&mut payload, done.mean_accept_len);
    with_session_id_header(Json(payload).into_response(), &session_id)
}

async fn handle_anthropic_count_tokens(State(state): State<AppState>, body: Bytes) -> Response {
    let parsed: AnthropicCountTokensRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid Anthropic count_tokens request: {e}"),
            );
        }
    };
    if parsed.messages.is_empty() {
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be a non-empty array",
        );
    }
    let _tool_choice = match validate_anthropic_tool_choice(parsed.tool_choice.as_ref()) {
        Ok(tc) => tc,
        Err(msg) => return anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let enable_thinking = extract_anthropic_enable_thinking(parsed.thinking.as_ref());
    let tools = canonicalize_anthropic_tools(&parsed.tools);
    let render_opts = ChatRenderOptions { add_generation_prompt: true, enable_thinking, tools };

    let frontend_for_prep = state.frontend.clone();
    let system_for_prep = parsed.system;
    let messages_for_prep = parsed.messages;
    let prepared = match tokio::task::spawn_blocking(move || {
        frontend_for_prep.prepare_chat_prompt(
            None,
            system_for_prep.as_ref(),
            &messages_for_prep,
            &render_opts,
            &BTreeMap::new(),
        )
    })
    .await
    {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            return anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
        }
        Err(e) => {
            return anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                format!("token counting task failed: {e}"),
            );
        }
    };

    let count = match prepared.prompt_tokens {
        Some(toks) => toks.len(),
        None => match state.sched.count_tokens_async(prepared.prompt).await {
            Ok(n) => n,
            Err(e) => return map_serve_error_anthropic(e),
        },
    };
    Json(json!({ "input_tokens": count })).into_response()
}

async fn handle_anthropic_messages(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let parsed: AnthropicMessagesRequest = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid Anthropic messages request: {e}"),
            );
        }
    };
    if parsed.messages.is_empty() {
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be a non-empty array",
        );
    }
    // Per Anthropic Messages API spec, `max_tokens` is required and must be >= 1.
    let Some(max_tokens) = parsed.max_tokens.filter(|&m| m >= 1) else {
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_tokens is required and must be >= 1",
        );
    };
    let tool_choice = match validate_anthropic_tool_choice(parsed.tool_choice.as_ref()) {
        Ok(tc) => tc,
        Err(msg) => return anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let suppress_tool_parsing = matches!(tool_choice, ToolChoiceDecision::None);

    let sampling = match build_validated_sampling(
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.seed,
        parsed.presence_penalty,
        parsed.frequency_penalty,
        parsed.repetition_penalty,
        parsed.min_tokens,
        Some(max_tokens),
        parsed.ignore_eos,
        false,
        0,
        state.frontend.edge_tokenizer.as_deref(),
    ) {
        Ok(s) => s,
        Err(msg) => return anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };

    let session_id = resolve_session_id(parsed.session_id, &headers);
    let priority = resolve_priority(parsed.priority.as_deref(), &headers);
    let model = parsed.model.unwrap_or_else(|| state.sched.model_name().to_string());
    let req_id = next_req_id("msg");

    let enable_thinking = extract_anthropic_enable_thinking(parsed.thinking.as_ref());
    let tools = canonicalize_anthropic_tools(&parsed.tools);
    let tool_schemas = if suppress_tool_parsing { ToolParamSchemas::new() } else { extract_tool_param_schemas(&tools) };
    let render_opts = ChatRenderOptions { add_generation_prompt: true, enable_thinking, tools };

    let frontend_for_prep = state.frontend.clone();
    let sid_for_prep = session_id.clone();
    let system_for_prep = parsed.system;
    let messages_for_prep = parsed.messages;
    let prepared = match tokio::task::spawn_blocking(move || {
        frontend_for_prep.prepare_chat_prompt(
            Some(&sid_for_prep),
            system_for_prep.as_ref(),
            &messages_for_prep,
            &render_opts,
            &BTreeMap::new(),
        )
    })
    .await
    {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            return anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
        }
        Err(e) => {
            return anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                format!("prompt preparation task failed: {e}"),
            );
        }
    };

    let mut effective_chat_cfg = state.frontend.chat_config.clone();
    if suppress_tool_parsing {
        effective_chat_cfg.tool_parser = Some(ToolParser::None);
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let backpressure_timed_out = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelGuard::new(Arc::clone(&cancel));
    let (tx, rx) = tokio_mpsc::channel(STREAM_CHANNEL_CAPACITY);

    let cmd = GenerateCommand {
        session_id: session_id.clone(),
        prompt: prepared.prompt,
        prompt_tokens: prepared.prompt_tokens,
        prompt_prefix_keys: prepared.prompt_prefix_keys,
        media_attachments: prepared.media_attachments,
        max_tokens: Some(max_tokens),
        sampling,
        starts_in_think: prepared.starts_in_think,
        stop_sequences: parsed.stop_sequences,
        priority,
        speculative_draft_tokens: parsed
            .speculative_draft_tokens
            .unwrap_or(state.frontend.default_speculative_draft_tokens)
            .max(1),
        tool_schemas: tool_schemas.clone(),
        suppress_tool_parsing,
        tool_call_id_prefix: Some(req_id.clone()),
        parse_output_on_finish: !parsed.stream,
        cancel: Arc::clone(&cancel),
        backpressure_timed_out: Arc::clone(&backpressure_timed_out),
        stream_tx: tx,
    };

    if let Err(e) = state.sched.submit_generate_async(cmd).await {
        return map_serve_error_anthropic(e);
    }

    if parsed.stream {
        cancel_guard.disarm();
        let stream = AnthropicSseStream::new(
            ReceiverStream::new(rx),
            effective_chat_cfg,
            prepared.starts_in_think,
            tool_schemas,
            req_id,
            model,
            backpressure_timed_out,
        );
        let resp = Sse::new(CancelOnDropStream::new(stream, cancel))
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .event(Event::default().event("ping").data(r#"{"type":"ping"}"#)),
            )
            .into_response();
        return with_session_id_header(resp, &session_id);
    }

    let done = match run_generation_to_completion(rx, false, &backpressure_timed_out).await {
        Ok(d) => d,
        Err(GenerationCollectError::Backend(msg)) => {
            return anthropic_error_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", msg);
        }
        Err(GenerationCollectError::Interrupted(msg)) => {
            // Anthropic 503 uses `"overloaded_error"`.
            return anthropic_error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", msg);
        }
    };

    let parsed_out = done.parsed.unwrap_or_else(|| {
        parse_assistant_output_with_schemas(
            &effective_chat_cfg,
            &done.text,
            prepared.starts_in_think,
            &tool_schemas,
            Some(&req_id),
        )
    });
    let mut finish_reason = done.finish_reason;
    if !suppress_tool_parsing {
        let tool_parser_active = effective_chat_cfg.tool_parser.unwrap_or(ToolParser::None) != ToolParser::None;
        if tool_parser_active {
            if finish_reason == FinishReason::Stop && done.stop_sequence.is_none() && !parsed_out.tool_calls.is_empty()
            {
                finish_reason = FinishReason::ToolCalls;
            } else if finish_reason == FinishReason::ToolCalls && parsed_out.tool_calls.is_empty() {
                finish_reason = FinishReason::Stop;
            }
        }
    }

    let mut payload = format_anthropic_parsed_json_response(
        &req_id,
        &model,
        &session_id,
        &parsed_out,
        finish_reason,
        done.stop_sequence.as_deref(),
        done.prompt_tokens,
        done.completion_tokens,
        done.cached_tokens,
    );
    attach_kaze_stats(&mut payload, done.mean_accept_len);
    with_session_id_header(Json(payload).into_response(), &session_id)
}

// ---------------------------------------------------------------------------
// Real-Time Incremental SSE Stream Adapters (OpenAI Chat, OpenAI Completions, Anthropic)
// ---------------------------------------------------------------------------

struct OpenAiSseStream {
    inner: ReceiverStream<StreamEvent>,
    pending: VecDeque<Event>,
    pending_logprobs: Vec<TokenLogprob>,
    parser: StreamOutputParser,
    tool_parser_active: bool,
    req_id: String,
    created: u64,
    model: String,
    session_id: String,
    cached_tokens: usize,
    include_usage: bool,
    include_role: bool,
    next_tool_index: usize,
    backpressure_timed_out: Arc<AtomicBool>,
    finished: bool,
}

impl OpenAiSseStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: ReceiverStream<StreamEvent>,
        chat_cfg: ChatConfig,
        starts_in_think: bool,
        tool_schemas: ToolParamSchemas,
        req_id: String,
        created: u64,
        model: String,
        session_id: String,
        include_usage: bool,
        backpressure_timed_out: Arc<AtomicBool>,
    ) -> Self {
        let tool_parser_active = chat_cfg.tool_parser.unwrap_or(ToolParser::None) != ToolParser::None;
        let parser = StreamOutputParser::with_options(&chat_cfg, starts_in_think, tool_schemas, Some(req_id.clone()));
        Self {
            inner,
            pending: VecDeque::new(),
            pending_logprobs: Vec::new(),
            parser,
            tool_parser_active,
            req_id,
            created,
            model,
            session_id,
            cached_tokens: 0,
            include_usage,
            include_role: true,
            next_tool_index: 0,
            backpressure_timed_out,
            finished: false,
        }
    }

    fn enqueue_deltas(&mut self, deltas: Vec<StreamDelta>) {
        for delta in deltas {
            match delta {
                StreamDelta::Reasoning(r) => {
                    let payload = format_openai_sse_reasoning_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        &r,
                        self.include_role,
                    );
                    self.include_role = false;
                    self.pending.push_back(Event::default().data(payload.to_string()));
                }
                StreamDelta::Content(c) => {
                    let lps = std::mem::take(&mut self.pending_logprobs);
                    let payload = format_openai_sse_delta_payload_with_logprobs(
                        &self.req_id,
                        self.created,
                        &self.model,
                        &c,
                        self.include_role,
                        &lps,
                    );
                    self.include_role = false;
                    self.pending.push_back(Event::default().data(payload.to_string()));
                }
                StreamDelta::ToolCall(tc) => {
                    let idx = self.next_tool_index;
                    self.next_tool_index += 1;
                    let payload = format_openai_sse_tool_call_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        idx,
                        &tc,
                        self.include_role,
                    );
                    self.include_role = false;
                    self.pending.push_back(Event::default().data(payload.to_string()));
                }
                StreamDelta::ToolCallStart { index, id, name } => {
                    self.next_tool_index = self.next_tool_index.max(index + 1);
                    let payload = format_openai_sse_tool_call_start_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        index,
                        &id,
                        &name,
                        self.include_role,
                    );
                    self.include_role = false;
                    self.pending.push_back(Event::default().data(payload.to_string()));
                }
                StreamDelta::ToolCallArgumentsDelta { index, delta: args_delta } => {
                    let payload = format_openai_sse_tool_call_args_delta_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        index,
                        &args_delta,
                    );
                    self.pending.push_back(Event::default().data(payload.to_string()));
                }
                StreamDelta::ToolCallEnd { .. } => {}
            }
        }
    }
}

impl Stream for OpenAiSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if self.finished {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    let msg = if self.backpressure_timed_out.load(Ordering::Acquire) {
                        "stream backpressure timeout"
                    } else {
                        "generation interrupted before completion"
                    };
                    let err_payload = json!({ "error": { "message": msg, "type": "server_error" } });
                    self.pending.push_back(Event::default().data(err_payload.to_string()));
                    self.pending.push_back(Event::default().data("[DONE]"));
                    self.finished = true;
                    continue;
                }
                Poll::Ready(Some(StreamEvent::Started { cached_tokens, .. })) => {
                    self.cached_tokens = cached_tokens;
                    continue;
                }
                Poll::Ready(Some(StreamEvent::Token { text, logprob, .. })) => {
                    if let Some(lp) = logprob {
                        self.pending_logprobs.push(lp);
                    }
                    let deltas = self.parser.push(&text);
                    if deltas.is_empty() && text.is_empty() && !self.pending_logprobs.is_empty() {
                        let lps = std::mem::take(&mut self.pending_logprobs);
                        let payload = format_openai_sse_delta_payload_with_logprobs(
                            &self.req_id,
                            self.created,
                            &self.model,
                            "",
                            self.include_role,
                            &lps,
                        );
                        self.include_role = false;
                        self.pending.push_back(Event::default().data(payload.to_string()));
                    } else {
                        self.enqueue_deltas(deltas);
                    }
                }
                Poll::Ready(Some(StreamEvent::Done {
                    finish_reason,
                    stop_sequence,
                    prompt_tokens,
                    completion_tokens,
                    mean_accept_len,
                    ..
                })) => {
                    let tail = self.parser.finish();
                    self.enqueue_deltas(tail);
                    if !self.pending_logprobs.is_empty() {
                        let lps = std::mem::take(&mut self.pending_logprobs);
                        let payload = format_openai_sse_delta_payload_with_logprobs(
                            &self.req_id,
                            self.created,
                            &self.model,
                            "",
                            self.include_role,
                            &lps,
                        );
                        self.include_role = false;
                        self.pending.push_back(Event::default().data(payload.to_string()));
                    }
                    // Always emit `"role": "assistant"` even on 0-token EOS responses.
                    if self.include_role {
                        let role_payload = format_openai_sse_role_payload(&self.req_id, self.created, &self.model);
                        self.include_role = false;
                        self.pending.push_back(Event::default().data(role_payload.to_string()));
                    }
                    let eff_reason = if self.tool_parser_active {
                        if finish_reason == FinishReason::Stop
                            && stop_sequence.is_none()
                            && self.parser.has_tool_calls()
                        {
                            FinishReason::ToolCalls
                        } else if finish_reason == FinishReason::ToolCalls && !self.parser.has_tool_calls() {
                            FinishReason::Stop
                        } else {
                            finish_reason
                        }
                    } else {
                        finish_reason
                    };
                    let mut done_payload = format_openai_sse_done_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        eff_reason,
                        &self.session_id,
                    );
                    if !self.include_usage {
                        attach_kaze_stats(&mut done_payload, mean_accept_len);
                    }
                    self.pending.push_back(Event::default().data(done_payload.to_string()));
                    if self.include_usage {
                        let mut usage_payload = format_openai_sse_usage_payload(
                            &self.req_id,
                            self.created,
                            &self.model,
                            &self.session_id,
                            prompt_tokens,
                            completion_tokens,
                            self.cached_tokens,
                        );
                        attach_kaze_stats(&mut usage_payload, mean_accept_len);
                        self.pending.push_back(Event::default().data(usage_payload.to_string()));
                    }
                    self.pending.push_back(Event::default().data("[DONE]"));
                    self.finished = true;
                }
                Poll::Ready(Some(StreamEvent::Error(msg))) => {
                    let err_payload = json!({ "error": { "message": msg, "type": "server_error" } });
                    self.pending.push_back(Event::default().data(err_payload.to_string()));
                    self.pending.push_back(Event::default().data("[DONE]"));
                    self.finished = true;
                }
            }
        }
    }
}

struct OpenAiCompletionsSseStream {
    inner: ReceiverStream<StreamEvent>,
    pending: VecDeque<Event>,
    req_id: String,
    created: u64,
    model: String,
    session_id: String,
    echo_prefix: Option<String>,
    text_offset: usize,
    cached_tokens: usize,
    include_usage: bool,
    want_logprobs: bool,
    backpressure_timed_out: Arc<AtomicBool>,
    finished: bool,
}

impl OpenAiCompletionsSseStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: ReceiverStream<StreamEvent>,
        req_id: String,
        created: u64,
        model: String,
        session_id: String,
        echo_prefix: Option<String>,
        include_usage: bool,
        want_logprobs: bool,
        backpressure_timed_out: Arc<AtomicBool>,
    ) -> Self {
        Self {
            inner,
            pending: VecDeque::new(),
            req_id,
            created,
            model,
            session_id,
            echo_prefix,
            text_offset: 0,
            cached_tokens: 0,
            include_usage,
            want_logprobs,
            backpressure_timed_out,
            finished: false,
        }
    }

    fn flush_echo_if_needed(&mut self) {
        if let Some(prefix) = self.echo_prefix.take() {
            if !prefix.is_empty() {
                let chunk = format_openai_completion_sse_chunk(
                    &self.req_id,
                    self.created,
                    &self.model,
                    &prefix,
                    None,
                    None,
                    self.text_offset,
                );
                self.text_offset += prefix.chars().count();
                self.pending.push_back(Event::default().data(chunk.to_string()));
            }
        }
    }
}

impl Stream for OpenAiCompletionsSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if self.finished {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    let msg = if self.backpressure_timed_out.load(Ordering::Acquire) {
                        "stream backpressure timeout"
                    } else {
                        "generation interrupted before completion"
                    };
                    let err_payload = json!({ "error": { "message": msg, "type": "server_error" } });
                    self.pending.push_back(Event::default().data(err_payload.to_string()));
                    self.pending.push_back(Event::default().data("[DONE]"));
                    self.finished = true;
                    continue;
                }
                Poll::Ready(Some(StreamEvent::Started { cached_tokens, .. })) => {
                    self.cached_tokens = cached_tokens;
                    self.flush_echo_if_needed();
                }
                Poll::Ready(Some(StreamEvent::Token { text, logprob, .. })) => {
                    self.flush_echo_if_needed();
                    let lp = if self.want_logprobs { logprob.as_ref() } else { None };
                    let chunk = format_openai_completion_sse_chunk(
                        &self.req_id,
                        self.created,
                        &self.model,
                        &text,
                        None,
                        lp,
                        self.text_offset,
                    );
                    self.text_offset += text.chars().count();
                    self.pending.push_back(Event::default().data(chunk.to_string()));
                }
                Poll::Ready(Some(StreamEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    mean_accept_len,
                    ..
                })) => {
                    self.flush_echo_if_needed();
                    let mut done_chunk = format_openai_completion_sse_chunk(
                        &self.req_id,
                        self.created,
                        &self.model,
                        "",
                        Some(finish_reason),
                        None,
                        self.text_offset,
                    );
                    if !self.include_usage {
                        attach_kaze_stats(&mut done_chunk, mean_accept_len);
                    }
                    self.pending.push_back(Event::default().data(done_chunk.to_string()));
                    if self.include_usage {
                        let mut usage = format_openai_completion_sse_usage(
                            &self.req_id,
                            self.created,
                            &self.model,
                            &self.session_id,
                            prompt_tokens,
                            completion_tokens,
                            self.cached_tokens,
                        );
                        attach_kaze_stats(&mut usage, mean_accept_len);
                        self.pending.push_back(Event::default().data(usage.to_string()));
                    }
                    self.pending.push_back(Event::default().data("[DONE]"));
                    self.finished = true;
                }
                Poll::Ready(Some(StreamEvent::Error(msg))) => {
                    let err_payload = json!({ "error": { "message": msg, "type": "server_error" } });
                    self.pending.push_back(Event::default().data(err_payload.to_string()));
                    self.pending.push_back(Event::default().data("[DONE]"));
                    self.finished = true;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
    ToolUse,
}

struct AnthropicSseStream {
    inner: ReceiverStream<StreamEvent>,
    pending: VecDeque<Event>,
    parser: StreamOutputParser,
    tool_parser_active: bool,
    req_id: String,
    model: String,
    started_sent: bool,
    open_block: Option<(usize, AnthropicBlockKind)>,
    next_block_index: usize,
    any_block_emitted: bool,
    backpressure_timed_out: Arc<AtomicBool>,
    finished: bool,
}

impl AnthropicSseStream {
    fn new(
        inner: ReceiverStream<StreamEvent>,
        chat_cfg: ChatConfig,
        starts_in_think: bool,
        tool_schemas: ToolParamSchemas,
        req_id: String,
        model: String,
        backpressure_timed_out: Arc<AtomicBool>,
    ) -> Self {
        let tool_parser_active = chat_cfg.tool_parser.unwrap_or(ToolParser::None) != ToolParser::None;
        let parser = StreamOutputParser::with_options(&chat_cfg, starts_in_think, tool_schemas, Some(req_id.clone()));
        Self {
            inner,
            pending: VecDeque::new(),
            parser,
            tool_parser_active,
            req_id,
            model,
            started_sent: false,
            open_block: None,
            next_block_index: 0,
            any_block_emitted: false,
            backpressure_timed_out,
            finished: false,
        }
    }

    fn ensure_started(&mut self, prompt_tokens: usize, cached_tokens: usize) {
        if !self.started_sent {
            let msg_start =
                format_anthropic_message_start_payload(&self.req_id, &self.model, prompt_tokens, cached_tokens);
            self.pending.push_back(Event::default().event("message_start").data(msg_start.to_string()));
            self.started_sent = true;
        }
    }

    fn close_open_block(&mut self) {
        if let Some((idx, kind)) = self.open_block.take() {
            // Emit `signature_delta` before closing a `thinking` block.
            if kind == AnthropicBlockKind::Thinking {
                let sig =
                    format_anthropic_block_delta_payload(idx, json!({ "type": "signature_delta", "signature": "" }));
                self.pending.push_back(Event::default().event("content_block_delta").data(sig.to_string()));
            }
            let stop = format_anthropic_block_stop_payload(idx);
            self.pending.push_back(Event::default().event("content_block_stop").data(stop.to_string()));
        }
    }

    fn ensure_open_block(&mut self, kind: AnthropicBlockKind) -> usize {
        if let Some((idx, cur_kind)) = self.open_block {
            if cur_kind == kind {
                return idx;
            }
            self.close_open_block();
        }
        let idx = self.next_block_index;
        self.next_block_index += 1;
        self.any_block_emitted = true;
        let block = match kind {
            AnthropicBlockKind::Thinking => json!({ "type": "thinking", "thinking": "", "signature": "" }),
            AnthropicBlockKind::Text => json!({ "type": "text", "text": "" }),
            AnthropicBlockKind::ToolUse => json!({ "type": "tool_use", "id": "", "name": "", "input": {} }),
        };
        let start = format_anthropic_block_start_payload(idx, block);
        self.pending.push_back(Event::default().event("content_block_start").data(start.to_string()));
        self.open_block = Some((idx, kind));
        idx
    }

    fn enqueue_deltas(&mut self, deltas: Vec<StreamDelta>) {
        for delta in deltas {
            match delta {
                StreamDelta::Reasoning(r) => {
                    let idx = self.ensure_open_block(AnthropicBlockKind::Thinking);
                    let d =
                        format_anthropic_block_delta_payload(idx, json!({ "type": "thinking_delta", "thinking": r }));
                    self.pending.push_back(Event::default().event("content_block_delta").data(d.to_string()));
                }
                StreamDelta::Content(c) => {
                    let idx = self.ensure_open_block(AnthropicBlockKind::Text);
                    let d = format_anthropic_block_delta_payload(idx, json!({ "type": "text_delta", "text": c }));
                    self.pending.push_back(Event::default().event("content_block_delta").data(d.to_string()));
                }
                StreamDelta::ToolCall(tc) => {
                    self.close_open_block();
                    let idx = self.next_block_index;
                    self.next_block_index += 1;
                    self.any_block_emitted = true;
                    let start = format_anthropic_block_start_payload(
                        idx,
                        json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {}
                        }),
                    );
                    let delta_ev = format_anthropic_block_delta_payload(
                        idx,
                        json!({ "type": "input_json_delta", "partial_json": tc.arguments }),
                    );
                    let stop = format_anthropic_block_stop_payload(idx);
                    self.pending.push_back(Event::default().event("content_block_start").data(start.to_string()));
                    self.pending.push_back(Event::default().event("content_block_delta").data(delta_ev.to_string()));
                    self.pending.push_back(Event::default().event("content_block_stop").data(stop.to_string()));
                }
                StreamDelta::ToolCallStart { id, name, .. } => {
                    self.close_open_block();
                    let idx = self.next_block_index;
                    self.next_block_index += 1;
                    self.any_block_emitted = true;
                    let start = format_anthropic_block_start_payload(
                        idx,
                        json!({
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {}
                        }),
                    );
                    self.pending.push_back(Event::default().event("content_block_start").data(start.to_string()));
                    self.open_block = Some((idx, AnthropicBlockKind::ToolUse));
                }
                StreamDelta::ToolCallArgumentsDelta { delta: partial_json, .. } => {
                    if let Some((idx, AnthropicBlockKind::ToolUse)) = self.open_block {
                        let delta_ev = format_anthropic_block_delta_payload(
                            idx,
                            json!({ "type": "input_json_delta", "partial_json": partial_json }),
                        );
                        self.pending
                            .push_back(Event::default().event("content_block_delta").data(delta_ev.to_string()));
                    }
                }
                StreamDelta::ToolCallEnd { .. } => {
                    if matches!(self.open_block, Some((_, AnthropicBlockKind::ToolUse))) {
                        self.close_open_block();
                    }
                }
            }
        }
    }
}

impl Stream for AnthropicSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if self.finished {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    let msg = if self.backpressure_timed_out.load(Ordering::Acquire) {
                        "stream backpressure timeout"
                    } else {
                        "generation interrupted before completion"
                    };
                    let err_payload = json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": msg }
                    });
                    self.pending.push_back(Event::default().event("error").data(err_payload.to_string()));
                    self.finished = true;
                    continue;
                }
                Poll::Ready(Some(StreamEvent::Started { prompt_tokens, cached_tokens })) => {
                    self.ensure_started(prompt_tokens, cached_tokens);
                }
                Poll::Ready(Some(StreamEvent::Token { text, .. })) => {
                    self.ensure_started(0, 0);
                    let deltas = self.parser.push(&text);
                    self.enqueue_deltas(deltas);
                }
                Poll::Ready(Some(StreamEvent::Done {
                    finish_reason,
                    stop_sequence,
                    completion_tokens,
                    mean_accept_len,
                    ..
                })) => {
                    self.ensure_started(0, 0);
                    let tail = self.parser.finish();
                    self.enqueue_deltas(tail);
                    if !self.any_block_emitted {
                        let _ = self.ensure_open_block(AnthropicBlockKind::Text);
                    }
                    self.close_open_block();
                    let eff_reason = if self.tool_parser_active {
                        if finish_reason == FinishReason::Stop
                            && stop_sequence.is_none()
                            && self.parser.has_tool_calls()
                        {
                            FinishReason::ToolCalls
                        } else if finish_reason == FinishReason::ToolCalls && !self.parser.has_tool_calls() {
                            FinishReason::Stop
                        } else {
                            finish_reason
                        }
                    } else {
                        finish_reason
                    };
                    let mut msg_delta =
                        format_anthropic_message_delta_payload(eff_reason, stop_sequence.as_deref(), completion_tokens);
                    attach_kaze_stats(&mut msg_delta, mean_accept_len);
                    self.pending.push_back(Event::default().event("message_delta").data(msg_delta.to_string()));
                    self.pending.push_back(
                        Event::default().event("message_stop").data(json!({ "type": "message_stop" }).to_string()),
                    );
                    self.finished = true;
                }
                Poll::Ready(Some(StreamEvent::Error(msg))) => {
                    let err_payload = json!({ "type": "error", "error": { "type": "api_error", "message": msg } });
                    self.pending.push_back(Event::default().event("error").data(err_payload.to_string()));
                    self.finished = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    async fn capacity_and_unsupported_errors_map_to_spec_envelopes() {
        let oai_resp = map_serve_error_openai(ServeError::Capacity("scheduler command queue full".into()));
        assert_eq!(oai_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let oai_bytes = to_bytes(oai_resp.into_body(), 1024 * 1024).await.expect("oai body");
        let oai_json: Value = serde_json::from_slice(&oai_bytes).expect("oai json");
        assert_eq!(oai_json["error"]["type"], "service_unavailable_error");
        assert_eq!(oai_json["error"]["message"], "scheduler command queue full");

        let anth_resp = map_serve_error_anthropic(ServeError::Capacity("scheduler command queue full".into()));
        assert_eq!(anth_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let anth_bytes = to_bytes(anth_resp.into_body(), 1024 * 1024).await.expect("anth body");
        let anth_json: Value = serde_json::from_slice(&anth_bytes).expect("anth json");
        assert_eq!(anth_json["type"], "error");
        assert_eq!(anth_json["error"]["type"], "overloaded_error");
        assert_eq!(anth_json["error"]["message"], "scheduler command queue full");

        let unsup = map_serve_error_openai(ServeError::Pool(PoolError::UnsupportedOperation(
            "kv/warm requires device-state demote".into(),
        )));
        assert_eq!(unsup.status(), StatusCode::NOT_IMPLEMENTED);
    }

    #[tokio::test]
    async fn sse_streams_emit_error_on_unexpected_rx_drop_and_preserve_buffered_logprobs() {
        use tokio_stream::StreamExt;

        // 1. OpenAI chat SSE preserves buffered logprobs across partial `<` tag prefix and emits
        //    explicit error payload when sender drops before `StreamEvent::Done`.
        let (tx, rx) = tokio_mpsc::channel(8);
        let cfg = ChatConfig {
            reasoning_parser: Some(kaze_edge_manifest::ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::XmlFunction),
            ..ChatConfig::default()
        };
        let bp = Arc::new(AtomicBool::new(false));
        let mut oai_stream = OpenAiSseStream::new(
            ReceiverStream::new(rx),
            cfg.clone(),
            false,
            ToolParamSchemas::new(),
            "req_lp".into(),
            1234,
            "m".into(),
            "s".into(),
            false,
            Arc::clone(&bp),
        );
        let lp1 = TokenLogprob { token: "<".into(), token_id: 1, logprob: -0.25, top_logprobs: Vec::new() };
        let lp2 = TokenLogprob { token: "ok".into(), token_id: 2, logprob: -0.5, top_logprobs: Vec::new() };
        tx.send(StreamEvent::Token { token_id: 1, text: "<".into(), logprob: Some(lp1) }).await.unwrap();
        tx.send(StreamEvent::Token { token_id: 2, text: "ok".into(), logprob: Some(lp2) }).await.unwrap();
        drop(tx); // Unexpected drop without `Done`!

        let mut events = Vec::new();
        while let Some(Ok(ev)) = oai_stream.next().await {
            events.push(format!("{ev:?}"));
        }
        let joined = events.join("\n");
        assert!(joined.contains("-0.25") && joined.contains("-0.5"), "buffered logprobs must both survive: {joined}");
        assert!(
            joined.contains("generation interrupted before completion"),
            "unexpected rx drop must emit explicit OpenAI SSE error event: {joined}"
        );
        assert!(joined.contains("[DONE]"), "OpenAI error stream must terminate with [DONE]: {joined}");

        // 2. Anthropic SSE emits `event: error` on unexpected rx drop without `Done`.
        let (atx, arx) = tokio_mpsc::channel(8);
        drop(atx);
        let mut anth_stream = AnthropicSseStream::new(
            ReceiverStream::new(arx),
            cfg,
            false,
            ToolParamSchemas::new(),
            "msg_drop".into(),
            "m".into(),
            bp,
        );
        let mut aevents = Vec::new();
        while let Some(Ok(ev)) = anth_stream.next().await {
            aevents.push(format!("{ev:?}"));
        }
        let ajoined = aevents.join("\n");
        assert!(
            ajoined.contains("generation interrupted before completion"),
            "unexpected rx drop must emit explicit Anthropic error event: {ajoined}"
        );
    }

    #[test]
    fn prompt_token_cache_is_true_lru_via_arc() {
        let mut cache = PromptTokenCache::default();
        let make_data = |s: &str| {
            let d = Arc::new(CachedPromptData { prompt: s.to_string(), tokens: vec![1, 2, 3], boundaries: Vec::new() });
            let sz = s.len() + 12;
            (d, sz)
        };
        for i in 0..DELTA_CACHE_MAX_ENTRIES {
            let (d, sz) = make_data(&format!("prompt_{i:04}_padding_padding_padding_padding"));
            cache.insert(format!("sess_{i:04}"), d, sz);
        }
        // Touch `sess_0000` (oldest inserted) via `find_best_base` -> promotes it to MRU!
        let hit = cache.find_best_base("sess_0000", "prompt_0000_padding_padding_padding_padding");
        assert!(hit.is_some());
        // Insert one more entry -> must evict `sess_0001` (true LRU), keeping `sess_0000`!
        let (d_new, sz_new) = make_data("prompt_new_padding_padding_padding_padding");
        cache.insert("sess_new".to_string(), d_new, sz_new);
        assert!(cache.entries.contains_key("sess_0000"), "LRU hit must protect sess_0000 from eviction");
        assert!(!cache.entries.contains_key("sess_0001"), "oldest untouched entry sess_0001 must be evicted");
    }
}
