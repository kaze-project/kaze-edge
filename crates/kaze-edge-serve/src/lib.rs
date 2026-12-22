//! Lightweight `axum` + `tokio` HTTP/1.1 + SSE single-user Agent server (`kaze-edge-serve`)
//! wired end-to-end with `kaze-edge-pool` (elastic `vram_vmm` ledger, Radix/Union-Find
//! eviction, `tool_calls` TTL / `stop` immediate DRAM demotion, `SpillCost` NVMe persistence,
//! anti-expert-union-avalanche concurrency gating, and two-speed chunked prefill
//! interleaving).
//!
//! Supported endpoints:
//! - OpenAI-compatible: `POST /v1/chat/completions`, `POST /v1/completions` (`stream: true` SSE & `stream: false` JSON)
//! - Anthropic-compatible: `POST /v1/messages`, `POST /v1/messages/count_tokens` (`stream: true` SSE & `stream: false` JSON)
//! - Tokenizer & model metadata: `POST /tokenize`, `GET /v1/models`, `GET /v1/models/{id}` (`max_model_len`)
//! - Frontend oracle & pool control: `POST /v1/kv/warm`, `POST /v1/kv/blur`,
//!   `POST /v1/vram`, `GET /v1/pool/status`, `GET /stats`, `POST /kaze/trace/rotate`, `GET /health`

#![forbid(unsafe_code)]

pub mod actor;
pub mod backend;
pub mod chat;
pub mod http;
pub mod parsers;
pub mod protocol;
pub mod tokenizer;

pub use actor::{
    GenerateCommand, SchedulerHandle, StreamEvent, ACTOR_COMMAND_QUEUE_CAPACITY,
    DEFAULT_STREAM_BACKPRESSURE_TIMEOUT_MS, MAX_TOKENS_LIMIT,
};
pub use backend::{
    BackendCapabilities, BackendDescriptor, BatchDecodeItem, BatchDecodeResult, DecodeExecutionMeta, DecodeStepOutput,
    MediaAttachment, PhysicalLayoutOp, PrefillChunkRequest, PrefixReuseInfo, SamplingRequest, ServeBackend,
    SessionControlOp, SessionTransferOp, SimBackend, SimTrace, StepTraceSample, StepTraceSink, TokenLogprob,
    TopLogprobEntry, VisionEncodeOutput, VmmBackendOp,
};
pub use chat::{ChatRenderOptions, ChatRenderer};
pub use http::{build_router, run_server, start_server, AppState, CancelOnDropStream, PromptFrontend, ServeHandle};
pub use parsers::{
    extract_tool_param_schemas, parse_assistant_output, parse_assistant_output_with_options,
    parse_assistant_output_with_schemas, prompt_ends_with_open_reasoning, prompt_ends_with_open_think, AssistantBlock,
    ParsedAssistantOutput, ParsedToolCall, ParserDelimiters, ReasoningParserKind, StreamDelta, StreamOutputParser,
    ToolParamSchemas, ToolParserKind, DEFAULT_TOOL_CLOSE_TAG, DEFAULT_TOOL_OPEN_TAG, REASONING_CLOSE_TAG,
    REASONING_OPEN_TAG,
};
pub use protocol::{
    build_multimodal_prefix_keys, canonicalize_messages, canonicalize_messages_with_media, decode_base64,
    media_content_hash, AnthropicCountTokensRequest, AnthropicMessagesRequest, ChatMessage, CompletionPrompt,
    ContentBlock, KvControlRequest, MessageContent, OpenAiChatRequest, OpenAiCompletionRequest, PoolStatusResponse,
    ServeStatsSnapshot, SessionStatusEntry, StopCondition, StreamOptions, TokenizeRequest, VmmStatusSnapshot,
    VramControlRequest, VramControlResponse,
};
pub use tokenizer::{EdgeTokenizer, SpecialTokenBoundary, StreamDecoder};

use kaze_edge_manifest::{MachineConfig, Protocol, SCHEMA_VERSION};
use kaze_edge_pool::{ConcurrencyGateConfig, LifecycleConfig, PoolError, PrefillSlicerConfig, VmmLedgerConfig};
use thiserror::Error;

/// Errors emitted by the edge serving frontend.
#[derive(Debug, Error)]
pub enum ServeError {
    #[error("pool error: {0}")]
    Pool(#[from] PoolError),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("HTTP protocol error: {0}")]
    Http(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("capacity exceeded: {0}")]
    Capacity(String),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("backend error: {0}")]
    Backend(String),
}

/// Server runtime configuration (host/port, anti-avalanche cap, and `kaze-edge-pool` settings).
#[derive(Clone)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub max_concurrent_offload: usize,
    pub vmm_config: VmmLedgerConfig,
    pub lifecycle_config: LifecycleConfig,
    pub gate_config: ConcurrencyGateConfig,
    pub prefill_slicer_config: PrefillSlicerConfig,
    pub tick_interval_ms: u64,
    /// Per-session SSE backpressure timeout before aborting ONLY the stalled client.
    pub stream_backpressure_timeout_ms: u64,
    /// Optional zero-privilege online trace sink (`kaze-edge serve --trace`).
    pub trace_sink: Option<std::sync::Arc<dyn StepTraceSink>>,
    /// Optional dedicated HTTP control port for `POST /kaze/trace/rotate` (`--trace-port`).
    pub trace_port: Option<u16>,
}

impl std::fmt::Debug for ServeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServeConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("max_concurrent_offload", &self.max_concurrent_offload)
            .field("vmm_config", &self.vmm_config)
            .field("lifecycle_config", &self.lifecycle_config)
            .field("gate_config", &self.gate_config)
            .field("prefill_slicer_config", &self.prefill_slicer_config)
            .field("tick_interval_ms", &self.tick_interval_ms)
            .field("stream_backpressure_timeout_ms", &self.stream_backpressure_timeout_ms)
            .field("trace_enabled", &self.trace_sink.is_some())
            .field("trace_port", &self.trace_port)
            .finish()
    }
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8000,
            max_concurrent_offload: 1,
            vmm_config: VmmLedgerConfig::default(),
            lifecycle_config: LifecycleConfig::default(),
            gate_config: ConcurrencyGateConfig::default(),
            prefill_slicer_config: PrefillSlicerConfig::default(),
            tick_interval_ms: 50,
            stream_backpressure_timeout_ms: DEFAULT_STREAM_BACKPRESSURE_TIMEOUT_MS,
            trace_sink: None,
            trace_port: None,
        }
    }
}

impl ServeConfig {
    /// Derives a pure-CPU [`ServeConfig`] directly from a projected [`Protocol`], wiring
    /// [`VmmLedgerConfig::from_protocol`], [`LifecycleConfig::from_protocol`],
    /// [`ConcurrencyGateConfig::from_protocol`], and [`PrefillSlicerConfig::from_protocol`].
    pub fn from_protocol(
        proto: &Protocol,
        host: String,
        port: u16,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
        dram_budget_bytes: u64,
    ) -> Self {
        Self::from_protocol_with_machine(
            proto,
            None,
            host,
            port,
            total_vmm_bytes,
            vmm_granularity_bytes,
            dram_budget_bytes,
        )
    }

    /// Derives a pure-CPU [`ServeConfig`] from a projected [`Protocol`] and optional
    /// `machine.toml` calibration/bandwidth overrides, wiring
    /// [`VmmLedgerConfig::from_protocol_with_machine`],
    /// [`LifecycleConfig::from_protocol_with_machine`],
    /// [`ConcurrencyGateConfig::from_protocol`], and
    /// [`PrefillSlicerConfig::from_protocol_with_machine`].
    pub fn from_protocol_with_machine(
        proto: &Protocol,
        machine: Option<&MachineConfig>,
        host: String,
        port: u16,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
        dram_budget_bytes: u64,
    ) -> Self {
        let vmm_config =
            VmmLedgerConfig::from_protocol_with_machine(proto, machine, total_vmm_bytes, vmm_granularity_bytes);
        let mut lifecycle_config = LifecycleConfig::from_protocol_with_machine(proto, machine);
        lifecycle_config.dram_budget_bytes = dram_budget_bytes;
        let gate_config = ConcurrencyGateConfig::from_protocol(proto);
        let prefill_slicer_config = PrefillSlicerConfig::from_protocol_with_machine(proto, machine);
        let max_concurrent_offload = gate_config.hard_max_batch.max(1);
        Self {
            host,
            port,
            max_concurrent_offload,
            vmm_config,
            lifecycle_config,
            gate_config,
            prefill_slicer_config,
            ..Self::default()
        }
    }
}

/// Returns a human-readable readiness banner string for `kaze-edge serve`.
pub fn describe_server(model: &str, cfg: &ServeConfig) -> String {
    format!("kaze-edge-serve ({SCHEMA_VERSION}) model={model} bind={}:{}", cfg.host, cfg.port)
}
