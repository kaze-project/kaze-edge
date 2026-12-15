//! Lightweight `axum` + `tokio` HTTP/1.1 + SSE server for `kern-edge-serve`.
//!
//! Endpoints:
//! - `POST /v1/chat/completions` (OpenAI-compatible SSE + JSON, `tools`, `reasoning_content`)
//! - `POST /v1/messages` (Anthropic-compatible 6-event SSE + JSON, `thinking` & `tool_use`)
//! - `POST /v1/kv/warm` (frontend focus/keystroke KV/GDN promotion oracle)
//! - `POST /v1/kv/blur` (tab blur immediate DRAM demotion + `expert_cache` reclaim)
//! - `POST /v1/vram` (`{"reserve_mib": N}` elastic CUDA VMM shrink/grow + dynamic `offload_policy`)
//! - `GET /v1/pool/status` (live VMM/DRAM/Radix/ConcurrencyGate snapshot)
//! - `GET /v1/models`
//! - `GET /health`
//!
//! Features:
//! - CORS middleware handling `OPTIONS` preflight + permissive local-agent CORS headers.
//! - `DefaultBodyLimit::max(64 * 1024 * 1024)` (64 MiB) for long-context prompts.
//! - `Drop`-based client-disconnect cancellation ([`CancelOnDropStream`] & [`CancelGuard`])
//!   flipping `cancel: Arc<AtomicBool>` immediately when a client aborts.
//! - Bounded shutdown drain timeout + immediate scheduler shutdown on `SIGINT`/`SIGTERM`.

use crate::actor::{spawn_scheduler_actor, GenerateCommand, SchedulerHandle, StreamEvent, MAX_TOKENS_LIMIT};
use crate::backend::{SamplingRequest, ServeBackend};
use crate::chat::ChatRenderOptions;
use crate::parsers::{
    parse_assistant_output_with_options, prompt_ends_with_open_think, ReasoningParserKind, StreamDelta,
    StreamOutputParser,
};
use crate::protocol::{
    canonicalize_anthropic_tools, canonicalize_messages, extract_anthropic_enable_thinking,
    format_anthropic_block_delta_payload, format_anthropic_block_start_payload, format_anthropic_block_stop_payload,
    format_anthropic_message_delta_payload, format_anthropic_message_start_payload,
    format_anthropic_parsed_json_response, format_openai_parsed_json_response, format_openai_sse_delta_payload,
    format_openai_sse_done_payload, format_openai_sse_reasoning_payload, format_openai_sse_tool_call_payload,
    format_openai_sse_usage_payload, parse_request_priority, render_chat_prompt, AnthropicMessagesRequest,
    KvControlRequest, OpenAiChatRequest, VramControlRequest,
};
use crate::{ServeConfig, ServeError};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::header::{
    HeaderValue, ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use kern_edge_manifest::{ChatConfig, SCHEMA_VERSION};
use kern_edge_pool::{FinishReason, PoolError, RequestPriority};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::future::IntoFuture;
use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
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

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn unix_timestamp_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn next_req_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

/// Shared application state cloned cheaply across `axum` handlers.
#[derive(Clone)]
pub struct AppState {
    pub sched: SchedulerHandle,
    pub backend: Arc<dyn ServeBackend>,
}

/// Builds the complete `axum::Router` with all OpenAI, Anthropic, and control-plane endpoints,
/// CORS middleware, JSON 404 fallback, and 64 MiB body limit.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/v1/kv/warm", post(handle_kv_warm))
        .route("/v1/kv/blur", post(handle_kv_blur))
        .route("/v1/vram", post(handle_vram_control))
        .route("/v1/pool/status", get(handle_pool_status))
        .route("/v1/models", get(handle_models))
        .route("/health", get(handle_health))
        .fallback(handle_not_found)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .layer(middleware::from_fn(cors_middleware))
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

        let (sched, actor_thread) = spawn_scheduler_actor(&cfg, Arc::clone(&backend))?;
        let state = AppState { sched: sched.clone(), backend };
        let sched_for_shutdown = sched.clone();

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), ServeError>>();

        let server_thread = thread::Builder::new()
            .name("kern-edge-http".to_string())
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
                    let app = build_router(state);
                    let _ = ready_tx.send(Ok(()));

                    let (drain_tx, drain_rx) = oneshot::channel::<()>();
                    let serve_fut = axum::serve(listener, app)
                        .with_graceful_shutdown(async move {
                            if listen_os_signals {
                                wait_for_shutdown_signal(shutdown_rx).await;
                            } else {
                                let _ = shutdown_rx.await;
                            }
                            // Immediately stop the scheduler actor so all active SSE stream_tx
                            // senders drop and open SSE responses terminate cleanly instead of
                            // deadlocking graceful shutdown.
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
                });

                // Bound Tokio blocking-pool / task teardown so no stalled client can hang Drop.
                rt.shutdown_timeout(RUNTIME_SHUTDOWN_TIMEOUT);
            })
            .map_err(|e| ServeError::Io(e.to_string()))?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                sched.shutdown();
                let _ = server_thread.join();
                let _ = actor_thread.join();
                return Err(e);
            }
            Err(_) => {
                sched.shutdown();
                let _ = server_thread.join();
                let _ = actor_thread.join();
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

    /// Signals graceful shutdown and joins both the HTTP runtime thread and scheduler actor.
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
        if let Some(h) = self.server_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.actor_thread.take() {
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

/// Blocking server entrypoint for `kern-edge serve`, exiting cleanly on `SIGINT` / `SIGTERM`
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
        HeaderValue::from_static("Content-Type, Authorization, X-Session-Id, X-Priority, x-api-key, anthropic-version"),
    );
}

async fn handle_not_found(method: Method, uri: axum::http::Uri) -> impl IntoResponse {
    openai_error_response(StatusCode::NOT_FOUND, "not_found_error", format!("unknown route {method} {}", uri.path()))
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
            "created": unix_timestamp_secs(),
            "owned_by": "kern-edge",
        }]
    }))
}

async fn handle_pool_status(State(state): State<AppState>) -> Response {
    match state.sched.pool_status_async().await {
        Ok(status) => Json(status).into_response(),
        Err(e) => map_serve_error_openai(e),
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
    history_tokens: Option<usize>,
    starts_in_think: bool,
}

fn prepare_prompt(
    backend: &dyn ServeBackend,
    system: Option<&crate::protocol::MessageContent>,
    messages: &[crate::protocol::ChatMessage],
    opts: &ChatRenderOptions,
    extra_kwargs: &BTreeMap<String, Value>,
) -> Result<PreparedPrompt, ServeError> {
    let chat_cfg = backend.chat_config();
    let (prompt, prompt_tokens, history_tokens) = if let Some(renderer) = backend.chat_renderer() {
        let canonical = canonicalize_messages(system, messages);
        if let Some(tok) = backend.edge_tokenizer() {
            let (p, toks, hist) = renderer.render_full_with_history_split(&tok, &canonical, opts, extra_kwargs)?;
            (p, Some(toks), hist)
        } else {
            let p = renderer.render_messages_with_kwargs(&canonical, opts, extra_kwargs)?;
            (p, None, None)
        }
    } else {
        (render_chat_prompt(system, messages), None, None)
    };

    let starts_in_think = ReasoningParserKind::from_config(&chat_cfg) == ReasoningParserKind::ThinkTags
        && prompt_ends_with_open_think(&prompt);

    Ok(PreparedPrompt { prompt, prompt_tokens, history_tokens, starts_in_think })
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

    let render_opts =
        ChatRenderOptions { add_generation_prompt: true, enable_thinking: parsed.enable_thinking, tools: parsed.tools };
    let backend_for_prep = Arc::clone(&state.backend);
    let messages_for_prep = parsed.messages;
    let prepared = match tokio::task::spawn_blocking(move || {
        prepare_prompt(backend_for_prep.as_ref(), None, &messages_for_prep, &render_opts, &extra_kwargs)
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

    let chat_cfg = state.backend.chat_config();
    let max_tokens = parsed.max_completion_tokens.unwrap_or(parsed.max_tokens).clamp(1, MAX_TOKENS_LIMIT);
    let stop_sequences = parsed.stop.map_or_else(Vec::new, crate::protocol::StopCondition::into_vec);
    let sampling = SamplingRequest {
        temperature: parsed.temperature.unwrap_or(0.0),
        top_p: parsed.top_p.unwrap_or(1.0),
        top_k: parsed.top_k.unwrap_or(0),
        min_p: parsed.min_p.unwrap_or(0.0),
        seed: parsed.seed,
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelGuard::new(Arc::clone(&cancel));
    let (tx, mut rx) = tokio_mpsc::channel(STREAM_CHANNEL_CAPACITY);

    let cmd = GenerateCommand {
        session_id: session_id.clone(),
        prompt: prepared.prompt,
        prompt_tokens: prepared.prompt_tokens,
        history_tokens: prepared.history_tokens,
        max_tokens,
        sampling,
        starts_in_think: prepared.starts_in_think,
        stop_sequences,
        priority,
        speculative_draft_tokens: parsed
            .speculative_draft_tokens
            .unwrap_or_else(|| state.backend.default_speculative_draft_tokens())
            .max(1),
        cancel: Arc::clone(&cancel),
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
            chat_cfg,
            prepared.starts_in_think,
            req_id,
            created,
            model,
            session_id,
            include_usage,
        );
        return Sse::new(CancelOnDropStream::new(stream, cancel))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
            .into_response();
    }

    let mut full_text = String::new();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::Stop;
    let mut matched_stop: Option<String> = None;
    let mut saw_done = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Started { prompt_tokens: pt, cached_tokens: ct } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token { text, .. } => full_text.push_str(&text),
            StreamEvent::Done { finish_reason: fr, stop_sequence, prompt_tokens: pt, completion_tokens: ct } => {
                finish_reason = fr;
                matched_stop = stop_sequence;
                prompt_tokens = pt;
                completion_tokens = ct;
                saw_done = true;
                break;
            }
            StreamEvent::Error(msg) => {
                return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
        }
    }

    if !saw_done {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "generation interrupted before completion",
        );
    }

    let parsed_out = parse_assistant_output_with_options(&chat_cfg, &full_text, prepared.starts_in_think);
    if finish_reason == FinishReason::Stop && matched_stop.is_none() && !parsed_out.tool_calls.is_empty() {
        finish_reason = FinishReason::ToolCalls;
    }

    let payload = format_openai_parsed_json_response(
        &req_id,
        created,
        &model,
        &session_id,
        &parsed_out,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
    );
    Json(payload).into_response()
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

    let session_id = resolve_session_id(parsed.session_id, &headers);
    let priority = resolve_priority(parsed.priority.as_deref(), &headers);
    let model = parsed.model.unwrap_or_else(|| state.sched.model_name().to_string());
    let req_id = next_req_id("msg");

    let enable_thinking = extract_anthropic_enable_thinking(parsed.thinking.as_ref());
    let tools = canonicalize_anthropic_tools(&parsed.tools);
    let render_opts = ChatRenderOptions { add_generation_prompt: true, enable_thinking, tools };

    let backend_for_prep = Arc::clone(&state.backend);
    let system_for_prep = parsed.system;
    let messages_for_prep = parsed.messages;
    let prepared = match tokio::task::spawn_blocking(move || {
        prepare_prompt(
            backend_for_prep.as_ref(),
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

    let chat_cfg = state.backend.chat_config();
    let max_tokens = parsed.max_tokens.clamp(1, MAX_TOKENS_LIMIT);
    let sampling = SamplingRequest {
        temperature: parsed.temperature.unwrap_or(0.0),
        top_p: parsed.top_p.unwrap_or(1.0),
        top_k: parsed.top_k.unwrap_or(0),
        min_p: parsed.min_p.unwrap_or(0.0),
        seed: parsed.seed,
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelGuard::new(Arc::clone(&cancel));
    let (tx, mut rx) = tokio_mpsc::channel(STREAM_CHANNEL_CAPACITY);

    let cmd = GenerateCommand {
        session_id: session_id.clone(),
        prompt: prepared.prompt,
        prompt_tokens: prepared.prompt_tokens,
        history_tokens: prepared.history_tokens,
        max_tokens,
        sampling,
        starts_in_think: prepared.starts_in_think,
        stop_sequences: parsed.stop_sequences,
        priority,
        speculative_draft_tokens: parsed
            .speculative_draft_tokens
            .unwrap_or_else(|| state.backend.default_speculative_draft_tokens())
            .max(1),
        cancel: Arc::clone(&cancel),
        stream_tx: tx,
    };

    if let Err(e) = state.sched.submit_generate_async(cmd).await {
        return map_serve_error_anthropic(e);
    }

    if parsed.stream {
        cancel_guard.disarm();
        let stream =
            AnthropicSseStream::new(ReceiverStream::new(rx), chat_cfg, prepared.starts_in_think, req_id, model);
        return Sse::new(CancelOnDropStream::new(stream, cancel))
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .event(Event::default().event("ping").data(r#"{"type":"ping"}"#)),
            )
            .into_response();
    }

    let mut full_text = String::new();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::Stop;
    let mut stop_sequence: Option<String> = None;
    let mut saw_done = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Started { prompt_tokens: pt, cached_tokens: ct } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token { text, .. } => full_text.push_str(&text),
            StreamEvent::Done { finish_reason: fr, stop_sequence: ss, prompt_tokens: pt, completion_tokens: ct } => {
                finish_reason = fr;
                stop_sequence = ss;
                prompt_tokens = pt;
                completion_tokens = ct;
                saw_done = true;
                break;
            }
            StreamEvent::Error(msg) => {
                return anthropic_error_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", msg);
            }
        }
    }

    if !saw_done {
        return anthropic_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "generation interrupted before completion",
        );
    }

    let parsed_out = parse_assistant_output_with_options(&chat_cfg, &full_text, prepared.starts_in_think);
    if finish_reason == FinishReason::Stop && stop_sequence.is_none() && !parsed_out.tool_calls.is_empty() {
        finish_reason = FinishReason::ToolCalls;
    }

    let payload = format_anthropic_parsed_json_response(
        &req_id,
        &model,
        &session_id,
        &parsed_out,
        finish_reason,
        stop_sequence.as_deref(),
        prompt_tokens,
        completion_tokens,
        cached_tokens,
    );
    Json(payload).into_response()
}

// ---------------------------------------------------------------------------
// Real-Time Incremental SSE Stream Adapters (OpenAI & Anthropic)
// ---------------------------------------------------------------------------

struct OpenAiSseStream {
    inner: ReceiverStream<StreamEvent>,
    pending: VecDeque<Event>,
    parser: StreamOutputParser,
    req_id: String,
    created: u64,
    model: String,
    session_id: String,
    cached_tokens: usize,
    include_usage: bool,
    include_role: bool,
    tool_index: usize,
    finished: bool,
}

impl OpenAiSseStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: ReceiverStream<StreamEvent>,
        chat_cfg: ChatConfig,
        starts_in_think: bool,
        req_id: String,
        created: u64,
        model: String,
        session_id: String,
        include_usage: bool,
    ) -> Self {
        Self {
            inner,
            pending: VecDeque::new(),
            parser: StreamOutputParser::with_starts_in_think(&chat_cfg, starts_in_think),
            req_id,
            created,
            model,
            session_id,
            cached_tokens: 0,
            include_usage,
            include_role: true,
            tool_index: 0,
            finished: false,
        }
    }

    fn enqueue_deltas(&mut self, deltas: Vec<StreamDelta>) {
        for delta in deltas {
            let payload = match delta {
                StreamDelta::Reasoning(r) => {
                    format_openai_sse_reasoning_payload(&self.req_id, self.created, &self.model, &r, self.include_role)
                }
                StreamDelta::Content(c) => {
                    format_openai_sse_delta_payload(&self.req_id, self.created, &self.model, &c, self.include_role)
                }
                StreamDelta::ToolCall(tc) => {
                    let idx = self.tool_index;
                    self.tool_index += 1;
                    format_openai_sse_tool_call_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        idx,
                        &tc,
                        self.include_role,
                    )
                }
            };
            self.include_role = false;
            self.pending.push_back(Event::default().data(payload.to_string()));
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
                    self.finished = true;
                    return Poll::Ready(None);
                }
                Poll::Ready(Some(StreamEvent::Started { cached_tokens, .. })) => {
                    self.cached_tokens = cached_tokens;
                    continue;
                }
                Poll::Ready(Some(StreamEvent::Token { text, .. })) => {
                    let deltas = self.parser.push(&text);
                    self.enqueue_deltas(deltas);
                }
                Poll::Ready(Some(StreamEvent::Done {
                    finish_reason,
                    stop_sequence,
                    prompt_tokens,
                    completion_tokens,
                })) => {
                    let tail = self.parser.finish();
                    self.enqueue_deltas(tail);
                    let eff_reason = if finish_reason == FinishReason::Stop
                        && stop_sequence.is_none()
                        && self.parser.has_tool_calls()
                    {
                        FinishReason::ToolCalls
                    } else {
                        finish_reason
                    };
                    let done_payload = format_openai_sse_done_payload(
                        &self.req_id,
                        self.created,
                        &self.model,
                        eff_reason,
                        &self.session_id,
                    );
                    self.pending.push_back(Event::default().data(done_payload.to_string()));
                    if self.include_usage {
                        let usage_payload = format_openai_sse_usage_payload(
                            &self.req_id,
                            self.created,
                            &self.model,
                            &self.session_id,
                            prompt_tokens,
                            completion_tokens,
                            self.cached_tokens,
                        );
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
}

struct AnthropicSseStream {
    inner: ReceiverStream<StreamEvent>,
    pending: VecDeque<Event>,
    parser: StreamOutputParser,
    req_id: String,
    model: String,
    started_sent: bool,
    open_block: Option<(usize, AnthropicBlockKind)>,
    next_block_index: usize,
    any_block_emitted: bool,
    finished: bool,
}

impl AnthropicSseStream {
    fn new(
        inner: ReceiverStream<StreamEvent>,
        chat_cfg: ChatConfig,
        starts_in_think: bool,
        req_id: String,
        model: String,
    ) -> Self {
        Self {
            inner,
            pending: VecDeque::new(),
            parser: StreamOutputParser::with_starts_in_think(&chat_cfg, starts_in_think),
            req_id,
            model,
            started_sent: false,
            open_block: None,
            next_block_index: 0,
            any_block_emitted: false,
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
        if let Some((idx, _)) = self.open_block.take() {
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
            AnthropicBlockKind::Thinking => json!({ "type": "thinking", "thinking": "" }),
            AnthropicBlockKind::Text => json!({ "type": "text", "text": "" }),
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
                    self.finished = true;
                    return Poll::Ready(None);
                }
                Poll::Ready(Some(StreamEvent::Started { prompt_tokens, cached_tokens })) => {
                    self.ensure_started(prompt_tokens, cached_tokens);
                }
                Poll::Ready(Some(StreamEvent::Token { text, .. })) => {
                    self.ensure_started(0, 0);
                    let deltas = self.parser.push(&text);
                    self.enqueue_deltas(deltas);
                }
                Poll::Ready(Some(StreamEvent::Done { finish_reason, stop_sequence, completion_tokens, .. })) => {
                    self.ensure_started(0, 0);
                    let tail = self.parser.finish();
                    self.enqueue_deltas(tail);
                    if !self.any_block_emitted {
                        let _ = self.ensure_open_block(AnthropicBlockKind::Text);
                    }
                    self.close_open_block();
                    let eff_reason = if finish_reason == FinishReason::Stop
                        && stop_sequence.is_none()
                        && self.parser.has_tool_calls()
                    {
                        FinishReason::ToolCalls
                    } else {
                        finish_reason
                    };
                    let msg_delta =
                        format_anthropic_message_delta_payload(eff_reason, stop_sequence.as_deref(), completion_tokens);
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
    async fn capacity_error_maps_to_503_openai_and_anthropic_envelopes() {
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
    }
}
