//! Lightweight `axum` + `tokio` HTTP/1.1 + SSE single-user Agent server (`kaze-edge-serve`)
//! wired end-to-end with `kaze-edge-pool` (elastic `vram_vmm` ledger, Radix/Union-Find
//! eviction, `tool_calls` TTL / `stop` immediate DRAM demotion, `SpillCost` NVMe persistence,
//! anti-expert-union-avalanche concurrency gating, and two-speed chunked prefill
//! interleaving).
//!
//! Supported endpoints:
//! - OpenAI-compatible: `POST /v1/chat/completions`, `POST /v1/completions` (`stream: true` SSE & `stream: false` JSON)
//! - Anthropic-compatible: `POST /v1/messages`, `POST /v1/messages/count_tokens` (`stream: true` SSE & `stream: false` JSON)
//! - Frontend oracle & pool control: `POST /v1/kv/warm`, `POST /v1/kv/blur`,
//!   `POST /v1/vram`, `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/pool/status`, `GET /health`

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
    BackendCapabilities, BatchDecodeItem, BatchDecodeResult, DecodeExecutionMeta, DecodeStepOutput, MediaAttachment,
    SamplingRequest, ServeBackend, SimBackend, SimTrace, TokenLogprob, TopLogprobEntry, VisionEncodeOutput,
};
pub use chat::{ChatRenderOptions, ChatRenderer};
pub use http::{build_router, run_server, start_server, AppState, CancelOnDropStream, PromptFrontend, ServeHandle};
pub use parsers::{
    extract_tool_param_schemas, parse_assistant_output, parse_assistant_output_with_options,
    parse_assistant_output_with_schemas, prompt_ends_with_open_reasoning, prompt_ends_with_open_think,
    ParsedAssistantOutput, ParsedToolCall, ParserDelimiters, ReasoningParserKind, StreamDelta, StreamOutputParser,
    ToolParamSchemas, ToolParserKind, DEFAULT_TOOL_CLOSE_TAG, DEFAULT_TOOL_OPEN_TAG, REASONING_CLOSE_TAG,
    REASONING_OPEN_TAG,
};
pub use protocol::{
    build_multimodal_prefix_keys, canonicalize_messages, canonicalize_messages_with_media, decode_base64,
    media_content_hash, AnthropicCountTokensRequest, AnthropicMessagesRequest, ChatMessage, CompletionPrompt,
    ContentBlock, KvControlRequest, MessageContent, OpenAiChatRequest, OpenAiCompletionRequest, PoolStatusResponse,
    ServeStatsSnapshot, SessionStatusEntry, StopCondition, StreamOptions, VmmStatusSnapshot, VramControlRequest,
    VramControlResponse,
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
#[derive(Debug, Clone)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{ChatConfig, ReasoningParser, SpillPolicy, ToolParser};
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    const TEST_MODEL: &str = "synthetic-moe-test";

    fn decode_chunked_body(raw: &str) -> String {
        let mut out = String::new();
        let mut rest = raw;
        while let Some((size_line, after_size)) = rest.split_once("\r\n") {
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let Ok(len) = usize::from_str_radix(hex, 16) else {
                return raw.to_string();
            };
            if len == 0 {
                break;
            }
            if after_size.len() < len {
                out.push_str(after_size);
                break;
            }
            out.push_str(&after_size[..len]);
            rest = after_size[len..].strip_prefix("\r\n").unwrap_or(&after_size[len..]);
        }
        out
    }

    fn http_request_full(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).expect("connect loopback");
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let body_bytes = body.unwrap_or("").as_bytes();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if body.is_some() {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
        }
        req.push_str("Connection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).unwrap();
        if !body_bytes.is_empty() {
            stream.write_all(body_bytes).unwrap();
        }
        stream.flush().unwrap();

        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let (head, body_part) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
        let status_line = head.lines().next().unwrap();
        let status: u16 = status_line.split_whitespace().nth(1).unwrap().parse().unwrap();
        let is_chunked = head.to_ascii_lowercase().contains("transfer-encoding: chunked");
        let decoded_body = if is_chunked { decode_chunked_body(body_part) } else { body_part.to_string() };
        (status, head.to_string(), decoded_body)
    }

    fn http_request_raw(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String) {
        let (status, _, body_part) = http_request_full(addr, method, path, extra_headers, body);
        (status, body_part)
    }

    fn http_json(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> (u16, Value) {
        let body_str = body.map(|v| v.to_string());
        let (status, raw) = http_request_raw(addr, method, path, extra_headers, body_str.as_deref());
        let val: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("invalid JSON response ({e}): {raw}"));
        (status, val)
    }

    fn test_cfg() -> ServeConfig {
        ServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            max_concurrent_offload: 4,
            vmm_config: VmmLedgerConfig {
                total_vmm_bytes: 16 * GIB,
                chunk_bytes: 64 * MIB,
                expert_cache_min_bytes: 2 * GIB,
                expert_cache_max_bytes: Some(30 * GIB),
                kv_min_bytes: 0,
                kv_initial_bytes: None,
                kv_max_bytes: None,
                gdn_min_bytes: 0,
                gdn_initial_bytes: None,
                gdn_max_bytes: None,
                kv_state_name: Some("kv_cache".to_string()),
                gdn_state_name: Some("gdn_rec".to_string()),
                expert_cache_state_name: Some("expert_cache".to_string()),
                shrink_tail_first: true,
                spill_policy: SpillPolicy::SpillCost,
                ..VmmLedgerConfig::default()
            },
            lifecycle_config: LifecycleConfig {
                bytes_per_kv_token: 4096,
                page_tokens: 16,
                gdn_bytes_per_seq: 128 * MIB,
                ..LifecycleConfig::default()
            },
            gate_config: ConcurrencyGateConfig {
                num_experts_per_layer: 256,
                top_k: 8,
                hard_max_batch: 8,
                ..ConcurrencyGateConfig::default()
            },
            tick_interval_ms: 10,
            ..ServeConfig::default()
        }
    }

    #[test]
    fn http_openai_and_anthropic_json_and_sse_plus_health_models_status_and_cors() {
        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_default_reply_tokens(4));
        let server = ServeHandle::start(test_cfg(), backend).expect("start server");
        let addr = server.local_addr();

        // 0. CORS OPTIONS preflight
        let (st, head, _) = http_request_full(addr, "OPTIONS", "/v1/chat/completions", &[], None);
        assert_eq!(st, 204);
        assert!(head.to_ascii_lowercase().contains("access-control-allow-origin: *"));

        // 1. GET /health & GET /v1/models
        let (st, health) = http_json(addr, "GET", "/health", &[], None);
        assert_eq!(st, 200);
        assert_eq!(health["status"], "ok");
        assert_eq!(health["model"], TEST_MODEL);

        let (st, models) = http_json(addr, "GET", "/v1/models", &[], None);
        assert_eq!(st, 200);
        assert_eq!(models["object"], "list");
        assert_eq!(models["data"][0]["id"], TEST_MODEL);

        // 2. OpenAI non-streaming JSON
        let (st, oai) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "oai_json_sess")],
            Some(json!({
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(oai["object"], "chat.completion");
        assert_eq!(oai["session_id"], "oai_json_sess");
        assert_eq!(oai["choices"][0]["finish_reason"], "stop");
        assert!(oai["choices"][0]["message"]["content"].as_str().unwrap().contains("chunk_0"));

        // 3. OpenAI SSE streaming (`data: {...}\n\n` + `data: [DONE]\n\n`)
        let (st, sse) = http_request_raw(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(
                &json!({
                    "session_id": "oai_sse_sess",
                    "messages": [{"role": "user", "content": "stream me"}],
                    "max_tokens": 4,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(sse.contains("\"object\":\"chat.completion.chunk\""));
        assert!(sse.contains("chunk_0"));
        assert!(sse.contains("\"finish_reason\":\"stop\""));
        assert!(sse.contains("data: [DONE]\n\n"));

        // 4. Anthropic non-streaming JSON (with content-block array!)
        let (st, anth) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[("X-Session-Id", "anth_json_sess")],
            Some(json!({
                "model": TEST_MODEL,
                "system": "You are concise.",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "text", "text": "ping anthropic"}]
                }],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(anth["type"], "message");
        assert_eq!(anth["stop_reason"], "end_turn");
        assert_eq!(anth["content"][0]["type"], "text");

        // 5. Anthropic SSE streaming (`message_start` / `content_block_delta` / `message_delta` / `message_stop`)
        let (st, anth_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(
                &json!({
                    "session_id": "anth_sse_sess",
                    "messages": [{"role": "user", "content": "stream anthropic"}],
                    "max_tokens": 3,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(anth_sse.contains("event: message_start\n"));
        assert!(anth_sse.contains("event: content_block_start\n"));
        assert!(anth_sse.contains("event: content_block_delta\n"));
        assert!(anth_sse.contains("event: content_block_stop\n"));
        assert!(anth_sse.contains("event: message_delta\n"));
        assert!(anth_sse.contains("event: message_stop\n"));

        // 6. Fail-closed 404 & 400
        let (st, _) = http_json(addr, "GET", "/v1/does_not_exist", &[], None);
        assert_eq!(st, 404);
        let (st, _) = http_request_raw(addr, "POST", "/v1/kv/warm", &[], Some("{bad json"));
        assert_eq!(st, 400);

        server.shutdown();
    }

    #[test]
    fn http_stop_immediate_demotion_vs_tool_calls_pin_kv_warm_and_blur() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 16 * GIB;
        cfg.lifecycle_config.tool_calls_ttl_ms = 20_000;
        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_default_reply_tokens(3));
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        // 1. Session ending with `finish_reason == "stop"` -> IMMEDIATE DRAM demotion & full expert_cache reclaim!
        let (st, resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "tab_stop",
                "messages": [{"role": "user", "content": "[tokens:1024] explain Rust"}],
                "max_tokens": 3,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(resp["choices"][0]["finish_reason"], "stop");

        let (st, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(st, 200);
        assert_eq!(status["vram_vmm"]["expert_cache_bytes"], 16 * GIB);
        assert_eq!(status["vram_vmm"]["kv_mapped_bytes"], 0);
        assert_eq!(status["sessions"][0]["session_id"], "tab_stop");
        assert_eq!(status["sessions"][0]["state"]["kind"], "dram_cold");
        assert_eq!(status["sessions"][0]["vram_pinned"], false);

        // 2. `POST /v1/kv/warm` proactively warms `tab_stop` back into VRAM!
        let (st, warm) = http_json(addr, "POST", "/v1/kv/warm", &[], Some(json!({ "session_id": "tab_stop" })));
        assert_eq!(st, 200);
        assert_eq!(warm["state"]["kind"], "warming");
        assert!(warm["actions"].as_array().unwrap().iter().any(|a| a["action"] == "promote_from_dram"));
        assert!(warm["expert_cache_bytes"].as_u64().unwrap() < 16 * GIB);

        // 3. `POST /v1/kv/blur` immediately demotes back to DRAM & returns 100% VRAM to expert_cache!
        let (st, blur) = http_json(addr, "POST", "/v1/kv/blur", &[], Some(json!({ "session_id": "tab_stop" })));
        assert_eq!(st, 200);
        assert_eq!(blur["state"]["kind"], "dram_cold");
        assert_eq!(blur["expert_cache_bytes"], 16 * GIB);

        // 4. Session ending with `finish_reason == "tool_calls"` -> stays pinned in VRAM for 20s TTL + write-through!
        let (st, tc_resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "tab_tool",
                "messages": [{"role": "user", "content": "[tokens:1024] [tool_call] run grep"}],
                "max_tokens": 3,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(tc_resp["choices"][0]["finish_reason"], "tool_calls");

        // Wait briefly for the async background `kaze-edge-io` write-through worker to report completion.
        let mut wt_done = false;
        let wt_deadline = Instant::now() + Duration::from_secs(2);
        let mut status2 = Value::Null;
        while Instant::now() < wt_deadline {
            let (_, s) = http_json(addr, "GET", "/v1/pool/status", &[], None);
            let tab_tool = s["sessions"].as_array().unwrap().iter().find(|x| x["session_id"] == "tab_tool").unwrap();
            if tab_tool["state"]["write_through_done"] == true {
                wt_done = true;
                status2 = s;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(wt_done, "async write-through did not finish within 2s");
        let tab_tool = status2["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "tab_tool").unwrap();
        assert_eq!(tab_tool["state"]["kind"], "tool_calls_pinned");
        assert_eq!(tab_tool["state"]["write_through_done"], true);
        assert_eq!(tab_tool["vram_pinned"], true);
        assert!(status2["vram_vmm"]["expert_cache_bytes"].as_u64().unwrap() < 16 * GIB);

        server.shutdown();

        let trace = backend.trace_snapshot();
        assert!(!trace.demotes.is_empty());
        assert!(!trace.promotes.is_empty());
        assert!(!trace.write_throughs.is_empty());
    }

    #[test]
    fn http_concurrent_8k_prefill_chunked_2k_4k_interleaves_with_active_decode_sse_zero_freeze() {
        let mut cfg = test_cfg();
        cfg.prefill_slicer_config.min_chunk_tokens = 2048;
        cfg.prefill_slicer_config.max_chunk_tokens = 4096;
        cfg.prefill_slicer_config.decode_steps_per_prefill_chunk = 2;
        cfg.prefill_slicer_config.target_chunk_ms_with_decode = 1800.0;
        cfg.prefill_slicer_config.estimated_prefill_tok_per_sec = 1250.0;

        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(12), Duration::from_millis(4))
                .with_default_reply_tokens(12),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        let (first_tok_tx, first_tok_rx) = std::sync::mpsc::channel::<()>();
        let decode_handle = thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let body = json!({
                "session_id": "active_main",
                "messages": [{"role": "user", "content": "short prompt"}],
                "max_tokens": 12,
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();

            let mut reader = BufReader::new(stream);
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }

            let mut token_times = Vec::new();
            let mut notified = false;
            loop {
                let mut line = String::new();
                let n = reader.read_line(&mut line).unwrap();
                if n == 0 {
                    break;
                }
                if line.starts_with("data: ") && line.contains("chunk_") {
                    token_times.push(Instant::now());
                    if !notified {
                        let _ = first_tok_tx.send(());
                        notified = true;
                    }
                }
                if line.contains("[DONE]") {
                    break;
                }
            }
            token_times
        });

        first_tok_rx.recv_timeout(Duration::from_secs(5)).expect("active decode emitted first token");

        let prefill_handle = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "subagent_8k",
                    "messages": [{"role": "user", "content": "[tokens:8192] analyze entire repo"}],
                    "max_tokens": 2,
                    "stream": false
                })),
            )
        });

        let token_times = decode_handle.join().unwrap();
        let (pf_status, _) = prefill_handle.join().unwrap();
        assert_eq!(pf_status, 200);
        assert_eq!(token_times.len(), 12);

        let trace = backend.trace_snapshot();
        let pf_indices: Vec<(usize, usize)> = trace
            .timeline
            .iter()
            .enumerate()
            .filter(|(_, (kind, sid, _, _))| kind == "prefill" && sid == "subagent_8k")
            .map(|(idx, (_, _, tok_len, _))| (idx, *tok_len))
            .collect();
        assert!(pf_indices.len() >= 2, "8K prefill MUST be split into >= 2 chunks, got {pf_indices:?}");
        for &(_, chunk_len) in &pf_indices {
            assert!(chunk_len <= 4096, "chunk_len {chunk_len} exceeded 4K prefill slice bound");
        }

        let first_pf = pf_indices.first().unwrap().0;
        let last_pf = pf_indices.last().unwrap().0;
        let interleaved_decodes = trace.timeline[first_pf..last_pf]
            .iter()
            .filter(|(kind, sid, _, _)| kind == "decode" && sid == "active_main")
            .count();
        assert!(
            interleaved_decodes >= 2,
            "active_main decode MUST interleave between subagent_8k prefill chunks (got {interleaved_decodes})"
        );

        server.shutdown();
    }

    #[test]
    fn http_anti_avalanche_concurrency_gate_and_spill_cost_nvme_warm_roundtrip() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 14 * GIB;
        cfg.max_concurrent_offload = 8;
        cfg.lifecycle_config.dram_budget_bytes = 200 * MIB;
        cfg.lifecycle_config.gdn_bytes_per_seq = 128 * MIB;
        cfg.lifecycle_config.bytes_per_kv_token = 4096;

        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(1), Duration::from_millis(5))
                .with_default_reply_tokens(6),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        let (st, init_status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(st, 200);
        assert_eq!(init_status["b_max_offload_unrelated"], 1);
        assert_eq!(init_status["b_max_offload_shared_prefix"], 2);

        let h1 = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "unrelated_1",
                    "messages": [{"role": "user", "content": "[tokens:256] alpha task"}],
                    "max_tokens": 6,
                    "stream": false
                })),
            )
        });
        let h2 = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "unrelated_2",
                    "messages": [{"role": "user", "content": "[tokens:256] beta task"}],
                    "max_tokens": 6,
                    "stream": false
                })),
            )
        });
        assert_eq!(h1.join().unwrap().0, 200);
        assert_eq!(h2.join().unwrap().0, 200);

        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "long_codebase",
                "messages": [{"role": "user", "content": "[tokens:32768] huge context"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 200);

        let (_, status_after) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let long_entry =
            status_after["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "long_codebase").unwrap();
        assert_eq!(long_entry["state"]["kind"], "nvme_spilled");
        assert!(status_after["stats"]["nvme_spills"].as_u64().unwrap() >= 1);
        assert!(status_after["dram_used_bytes"].as_u64().unwrap() <= 200 * MIB);

        let (st, warm_nvme) =
            http_json(addr, "POST", "/v1/kv/warm", &[], Some(json!({ "session_id": "long_codebase" })));
        assert_eq!(st, 200);
        assert_eq!(warm_nvme["state"]["kind"], "warming");
        assert_eq!(warm_nvme["state"]["from_nvme"], true);
        let actions = warm_nvme["actions"].as_array().unwrap();
        assert!(actions.iter().any(|a| a["action"] == "promote_from_nvme"));
        assert!(actions.iter().any(|a| a["action"] == "promote_from_dram"));

        server.shutdown();

        let trace = backend.trace_snapshot();
        assert!(!trace.nvme_spills.is_empty());
        assert!(!trace.nvme_restores.is_empty());
    }

    #[test]
    fn http_shared_prefix_subagents_reuse_radix_and_tool_calls_ttl_auto_expires_on_tick() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 14 * GIB;
        cfg.lifecycle_config.tool_calls_ttl_ms = 60;
        cfg.tick_interval_ms = 10;

        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(1), Duration::from_millis(2))
                .with_default_reply_tokens(3),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        let (st, r_main) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "agent_main",
                "messages": [{"role": "user", "content": "[prefix:4096] [tokens:128] [tool_call] main"}],
                "max_tokens": 3,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(r_main["choices"][0]["finish_reason"], "tool_calls");

        let (_, st1) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(st1["sessions"][0]["state"]["kind"], "tool_calls_pinned");
        assert!(st1["vram_vmm"]["expert_cache_bytes"].as_u64().unwrap() < 14 * GIB);

        let prefill_toks_before = st1["stats"]["prefill_tokens_processed"].as_u64().unwrap();
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "agent_sub",
                "messages": [{"role": "user", "content": "[prefix:4096] [tokens:128] subagent task"}],
                "max_tokens": 3,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        let (_, st2) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let prefill_toks_delta = st2["stats"]["prefill_tokens_processed"].as_u64().unwrap() - prefill_toks_before;
        assert_eq!(
            prefill_toks_delta, 128,
            "subagent MUST reuse the 4096 cached Radix prefix tokens and only prefill its 128-token tail!"
        );

        thread::sleep(Duration::from_millis(120));
        let (_, st3) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let main_after = st3["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "agent_main").unwrap();
        assert_eq!(main_after["state"]["kind"], "dram_cold");
        assert_eq!(st3["vram_vmm"]["expert_cache_bytes"], 14 * GIB);

        server.shutdown();
    }

    #[test]
    fn http_anti_avalanche_defers_unrelated_concurrent_decode_under_heavy_offload() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 14 * GIB;
        cfg.max_concurrent_offload = 8;

        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(0), Duration::from_millis(12))
                .with_default_reply_tokens(8),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let h_a = thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let body = json!({
                "session_id": "unrel_a",
                "messages": [{"role": "user", "content": "[tokens:128] unrelated alpha"}],
                "max_tokens": 8,
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut reader = BufReader::new(stream);
            let mut sent = false;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 {
                    break;
                }
                if !sent && line.contains("chunk_0") {
                    let _ = tx.send(());
                    sent = true;
                }
                if line.contains("[DONE]") {
                    break;
                }
            }
        });

        rx.recv_timeout(Duration::from_secs(5)).expect("unrel_a started decoding");
        let h_b = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "unrel_b",
                    "messages": [{"role": "user", "content": "[tokens:128] unrelated beta"}],
                    "max_tokens": 4,
                    "stream": false
                })),
            )
        });

        h_a.join().unwrap();
        assert_eq!(h_b.join().unwrap().0, 200);

        let (_, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert!(
            status["stats"]["anti_avalanche_deferrals"].as_u64().unwrap() >= 1,
            "anti-expert-union-avalanche gate MUST defer concurrent unrelated decode under heavy offload!"
        );

        server.shutdown();
    }

    #[test]
    fn http_decode_headroom_maps_kv_vram_for_prompt_plus_max_tokens() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 16 * GIB;
        cfg.vmm_config.chunk_bytes = 2 * MIB;
        cfg.vmm_config.kv_state_name = Some("kv_vram".to_string());
        cfg.lifecycle_config.bytes_per_kv_token = 32_768;
        cfg.lifecycle_config.page_tokens = 4;
        cfg.lifecycle_config.gdn_bytes_per_seq = 2 * 64 * MIB;

        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_default_reply_tokens(64));
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        let (st, resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "decode_headroom_sess",
                "messages": [{"role": "user", "content": "[tokens:45] generate 64 tokens"}],
                "max_tokens": 64,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(resp["usage"]["prompt_tokens"], 45);
        assert_eq!(resp["usage"]["completion_tokens"], 64);

        let trace = backend.trace_snapshot();
        let max_kv_mapped = trace
            .vmm_resizes
            .iter()
            .filter(|(name, _, _)| name == "kv_vram")
            .map(|(_, bytes, _)| *bytes)
            .max()
            .unwrap_or(0);
        assert!(
            max_kv_mapped >= 4 * MIB,
            "expected kv_vram mapped >= 4 MiB for 45+64 tokens @ 32 KiB/tok, got {max_kv_mapped} B"
        );
        let max_gdn_mapped = trace
            .vmm_resizes
            .iter()
            .filter(|(name, _, _)| name == "gdn_rec")
            .map(|(_, bytes, _)| *bytes)
            .max()
            .unwrap_or(0);
        assert!(
            max_gdn_mapped >= 128 * MIB,
            "expected gdn_rec mapped >= 128 MiB for 2 * bytes_per_seq, got {max_gdn_mapped} B"
        );

        server.shutdown();
    }

    #[test]
    fn http_vram_reserve_adjusts_expert_cache_offload_policy_and_residency_unlock() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 16 * GIB;
        cfg.vmm_config.chunk_bytes = 64 * MIB;
        cfg.vmm_config.expert_cache_min_bytes = 2 * GIB;
        cfg.vmm_config.expert_cache_max_bytes = Some(16 * GIB);
        cfg.max_concurrent_offload = 8;

        // Balanced/PCIe-fast overlap calibration so 75% residency scales frac_q16 above 40_000.
        cfg.vmm_config = cfg.vmm_config.with_overlap_bandwidths(48.0, 16.0);

        // 16 GiB total experts: at 0 MiB reserved -> 100% residency (>= 0.95) -> full concurrency unlocked!
        let backend =
            Arc::new(SimBackend::new(TEST_MODEL).with_total_experts_bytes(16 * GIB).with_base_frac_q16(16_384));
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        // 1. Reserve 8 GiB for another app -> expert_cache shrinks to 8 GiB (50% residency < 0.55)
        let (st, r1) = http_json(addr, "POST", "/v1/vram", &[], Some(json!({ "reserve_mib": 8192 })));
        assert_eq!(st, 200);
        assert_eq!(r1["reserve_mib"], 8192);
        assert_eq!(r1["expert_cache_bytes"], 8 * GIB);
        assert!((r1["expert_residency"].as_f64().unwrap() - 0.5).abs() < 1e-4);
        assert_eq!(r1["offload_frac_q16"], 16_384);
        assert_eq!(r1["promote_min_k"], 0);

        let (_, status_shrunk) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(status_shrunk["vram_vmm"]["expert_cache_bytes"], 8 * GIB);
        assert_eq!(status_shrunk["b_max_offload_unrelated"], 1);

        // 2. Reserve 4 GiB -> expert_cache grows to 12 GiB (75% residency -> promote_min_k == 2, higher frac_q16)
        let (st, r2) = http_json(addr, "POST", "/v1/vram", &[], Some(json!({ "reserve_mib": 4096 })));
        assert_eq!(st, 200);
        assert_eq!(r2["expert_cache_bytes"], 12 * GIB);
        assert!((r2["expert_residency"].as_f64().unwrap() - 0.75).abs() < 1e-4);
        assert!(r2["offload_frac_q16"].as_u64().unwrap() > 40_000);
        assert_eq!(r2["promote_min_k"], 2);

        // 3. Release all reservation (`reserve_mib: 0`) -> 100% residency (>= 0.95) -> frac_q16=65536 & full concurrency!
        let (st, r3) = http_json(addr, "POST", "/v1/vram", &[], Some(json!({ "reserve_mib": 0 })));
        assert_eq!(st, 200);
        assert_eq!(r3["expert_cache_bytes"], 16 * GIB);
        assert!((r3["expert_residency"].as_f64().unwrap() - 1.0).abs() < 1e-4);
        assert_eq!(r3["offload_frac_q16"], 65_536);
        assert_eq!(r3["promote_min_k"], 2);

        let (_, status_full) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(status_full["b_max_offload_unrelated"], 8);

        // 4. Fail-closed 409 when reserving more than `total - expert_min`
        let (st, _) = http_json(addr, "POST", "/v1/vram", &[], Some(json!({ "reserve_mib": 15_360 })));
        assert_eq!(st, 409);

        let trace = backend.trace_snapshot();
        // 1 initial startup sync (100% residency) + 3 `/v1/vram` transitions.
        assert_eq!(trace.offload_policies.len(), 4);
        assert_eq!(trace.offload_policies[0], (65_536, 2));
        assert_eq!(trace.offload_policies[1], (16_384, 0));
        assert_eq!(trace.offload_policies[3], (65_536, 2));

        server.shutdown();
    }

    #[test]
    fn http_client_disconnect_cancels_sse_decode_early() {
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(0), Duration::from_millis(8))
                .with_default_reply_tokens(200),
        );
        let server =
            ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let body = json!({
                "session_id": "cancel_me",
                "messages": [{"role": "user", "content": "write a very long essay"}],
                "max_tokens": 200,
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();

            let mut reader = BufReader::new(stream);
            let mut saw_first_chunk = false;
            for _ in 0..64 {
                let mut line = String::new();
                let n = reader.read_line(&mut line).unwrap();
                if n == 0 {
                    break;
                }
                if line.contains("chunk_0") {
                    saw_first_chunk = true;
                    break;
                }
            }
            assert!(saw_first_chunk, "client must receive at least 1 SSE chunk before disconnecting");
            // Drop TCP connection abruptly!
        }

        // Wait briefly for CancelOnDropStream::drop -> actor cancellation to take effect.
        thread::sleep(Duration::from_millis(200));

        let (_, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(status["active_decode_sessions"], 0);
        assert!(status["stats"]["requests_cancelled"].as_u64().unwrap() >= 1);

        let trace = backend.trace_snapshot();
        let decode_steps = trace.timeline.iter().filter(|(k, sid, _, _)| k == "decode" && sid == "cancel_me").count();
        assert!(
            decode_steps < 50,
            "client disconnect MUST cancel decode early (< 50 steps), but executed {decode_steps} steps!"
        );

        server.shutdown();
    }

    #[test]
    fn http_parsers_xml_function_json_tag_and_think_tags_non_stream_and_sse() {
        // 1. xml_function XML tool calls + think_tags reasoning (OpenAI JSON + OpenAI SSE + Anthropic JSON + Anthropic SSE)
        let chunks = vec![
            "<thi".to_string(),
            "nk>plan step".to_string(),
            "</think>\nChecking file.\n<tool_".to_string(),
            "call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>"
                .to_string(),
        ];
        let xml_cfg = ChatConfig {
            tool_parser: Some(ToolParser::XmlFunction),
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_call_end_token: Some("</tool_call>".into()),
            ..ChatConfig::default()
        };
        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_chat_config(xml_cfg).with_reply_chunks(chunks));
        let server =
            ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        // OpenAI JSON
        let (st, oai) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "xml_oai_json",
                "messages": [{"role": "user", "content": "read Cargo.toml"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(oai["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(oai["choices"][0]["message"]["reasoning_content"], "plan step");
        assert_eq!(oai["choices"][0]["message"]["content"], "Checking file.");
        assert_eq!(oai["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(oai["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"path\":\"Cargo.toml\"}");

        // Verify session stayed pinned in VRAM because parser upgraded Stop -> ToolCalls.
        let (_, pool_st) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let sess = pool_st["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "xml_oai_json").unwrap();
        assert_eq!(sess["state"]["kind"], "tool_calls_pinned");

        // OpenAI SSE
        let (st, oai_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(
                &json!({
                    "session_id": "xml_oai_sse",
                    "messages": [{"role": "user", "content": "read Cargo.toml"}],
                    "max_tokens": 16,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(oai_sse.contains("\"reasoning_content\":\"plan step\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"content\":\"Checking file.\\n\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"tool_calls\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"name\":\"read_file\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"finish_reason\":\"tool_calls\""), "sse={oai_sse}");
        assert!(oai_sse.contains("data: [DONE]\n\n"));

        // Anthropic JSON
        let (st, anth) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "xml_anth_json",
                "messages": [{"role": "user", "content": "read Cargo.toml"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(anth["stop_reason"], "tool_use");
        assert_eq!(anth["content"][0]["type"], "thinking");
        assert_eq!(anth["content"][0]["thinking"], "plan step");
        assert_eq!(anth["content"][1]["type"], "text");
        assert_eq!(anth["content"][1]["text"], "Checking file.");
        assert_eq!(anth["content"][2]["type"], "tool_use");
        assert_eq!(anth["content"][2]["name"], "read_file");
        assert_eq!(anth["content"][2]["input"]["path"], "Cargo.toml");

        // Anthropic SSE
        let (st, anth_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(
                &json!({
                    "session_id": "xml_anth_sse",
                    "messages": [{"role": "user", "content": "read Cargo.toml"}],
                    "max_tokens": 16,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(anth_sse.contains("\"type\":\"thinking_delta\""), "anth_sse={anth_sse}");
        assert!(anth_sse.contains("\"type\":\"text_delta\""), "anth_sse={anth_sse}");
        assert!(anth_sse.contains("\"type\":\"tool_use\""), "anth_sse={anth_sse}");
        assert!(anth_sse.contains("\"type\":\"input_json_delta\""), "anth_sse={anth_sse}");
        assert!(anth_sse.contains("\"stop_reason\":\"tool_use\""), "anth_sse={anth_sse}");

        server.shutdown();

        // 2. JSON-in-tag tool parser (non-stream + SSE)
        let json_tag_chunks = vec![
            "<tool_call>\n{\"name\":\"list_dir\",".to_string(),
            "\"arguments\":{\"path\":\".\"}}\n</tool_call>".to_string(),
        ];
        let json_tag_backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_chat_config(ChatConfig {
                    tool_parser: Some(ToolParser::JsonTag),
                    reasoning_parser: Some(ReasoningParser::None),
                    ..ChatConfig::default()
                })
                .with_reply_chunks(json_tag_chunks),
        );
        let server2 = ServeHandle::start(test_cfg(), json_tag_backend).expect("start json_tag server");
        let addr2 = server2.local_addr();

        let (st, h_oai) = http_json(
            addr2,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [{"role": "user", "content": "ls"}],
                "max_tokens": 8,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(h_oai["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(h_oai["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "list_dir");
        assert_eq!(h_oai["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"path\":\".\"}");

        let (st, h_sse) = http_request_raw(
            addr2,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(
                &json!({
                    "messages": [{"role": "user", "content": "ls"}],
                    "max_tokens": 8,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(h_sse.contains("\"name\":\"list_dir\""), "h_sse={h_sse}");
        assert!(h_sse.contains("\"finish_reason\":\"tool_calls\""), "h_sse={h_sse}");

        server2.shutdown();
    }

    #[test]
    fn real_hf_tokenizer_and_chat_template_integration() {
        let Ok(weights_dir_str) = std::env::var("KAZE_EDGE_TEST_WEIGHTS") else {
            return;
        };
        let weights_dir = PathBuf::from(weights_dir_str);
        if !weights_dir.is_dir() {
            return;
        }

        let tokenizer = Arc::new(EdgeTokenizer::discover(&weights_dir).expect("discover EdgeTokenizer"));
        assert!(tokenizer.vocab_size() > 1000);
        assert!(
            !tokenizer.eos_token_ids().is_empty(),
            "must discover EOS token IDs from generation_config/tokenizer_config"
        );

        let renderer = ChatRenderer::discover(&weights_dir)
            .expect("discover ChatRenderer")
            .expect("weights_dir must provide a chat template");

        // Multi-turn render with tools + enable_thinking=true and history boundary measurement!
        let messages = vec![
            json!({"role": "system", "content": "You are a helpful coding assistant."}),
            json!({"role": "user", "content": "Read main.rs"}),
            json!({
                "role": "assistant",
                "reasoning_content": "I should call read_file.",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": "src/main.rs"}
                    }
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_0", "content": "fn main() {}"}),
            json!({"role": "user", "content": "Summarize it."}),
        ];
        let opts = ChatRenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            tools: vec![json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Reads a file",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }
            })],
        };

        let rendered = renderer.render_messages(&messages, &opts).expect("render real HF template");
        assert!(rendered.contains("read_file"));
        assert!(rendered.contains("Summarize it."));

        let (rendered_again, prompt_tokens) =
            renderer.render_and_tokenize(&tokenizer, &messages, &opts).expect("single render and tokenize");
        assert_eq!(rendered_again, rendered);
        assert!(!prompt_tokens.is_empty());

        // Verify StreamDecoder round-trips multi-byte UTF-8 (3-byte CJK + 4-byte emoji) cleanly without U+FFFD.
        let sample = "Hello \u{4e16}\u{754c} \u{1f980} -- streaming UTF-8!";
        let ids = tokenizer.encode(sample, false).expect("encode utf8 sample");
        let mut decoder = StreamDecoder::new(Arc::clone(&tokenizer));
        let mut out = String::new();
        for &id in &ids {
            let delta = decoder.push(id).expect("push token");
            assert!(!delta.contains('\u{FFFD}'), "premature U+FFFD in delta: {delta:?}");
            out.push_str(&delta);
        }
        out.push_str(&decoder.finish().expect("finish decoder"));
        assert_eq!(out, sample);
    }

    #[test]
    fn http_multitoken_stop_sequence_holdback_and_anthropic_stop_sequence() {
        let chunks = vec![
            "Hello ".to_string(),
            "ST".to_string(),
            "OP_".to_string(),
            "NOW trailing".to_string(),
            "never".to_string(),
        ];
        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_reply_chunks(chunks));
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. OpenAI JSON: multi-token stop sequence must never leak prefix tokens.
        let (st, oai_json) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "stop_oai_json",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "stop": ["STOP_NOW"],
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(oai_json["choices"][0]["message"]["content"], "Hello ");
        assert_eq!(oai_json["choices"][0]["finish_reason"], "stop");

        // 2. OpenAI SSE: zero prefix bytes (`ST`, `OP_`, `NOW`) may leak into SSE stream.
        let (st, oai_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(
                &json!({
                    "session_id": "stop_oai_sse",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 10,
                    "stop": "STOP_NOW",
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(oai_sse.contains("\"content\":\"Hello \""), "oai_sse={oai_sse}");
        assert!(!oai_sse.contains("\"content\":\"ST\""), "leaked partial stop prefix in SSE: {oai_sse}");
        assert!(!oai_sse.contains("STOP_NOW"), "leaked stop sequence in SSE: {oai_sse}");
        assert!(!oai_sse.contains("trailing"), "leaked post-stop text in SSE: {oai_sse}");

        // 3. Anthropic JSON: emits `"stop_reason": "stop_sequence"` and `"stop_sequence": "STOP_NOW"`.
        let (st, anth_json) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "stop_anth_json",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "stop_sequences": ["STOP_NOW"],
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(anth_json["content"][0]["text"], "Hello ");
        assert_eq!(anth_json["stop_reason"], "stop_sequence");
        assert_eq!(anth_json["stop_sequence"], "STOP_NOW");

        // 4. Anthropic SSE: emits `"stop_reason":"stop_sequence"` and `"stop_sequence":"STOP_NOW"`.
        let (st, anth_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(
                &json!({
                    "session_id": "stop_anth_sse",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 10,
                    "stop_sequences": ["STOP_NOW"],
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(!anth_sse.contains("\"text\":\"ST\""), "leaked partial stop prefix in Anthropic SSE: {anth_sse}");
        assert!(anth_sse.contains("\"stop_reason\":\"stop_sequence\""), "anth_sse={anth_sse}");
        assert!(anth_sse.contains("\"stop_sequence\":\"STOP_NOW\""), "anth_sse={anth_sse}");

        // 5. Partial prefix that never completes must flush cleanly on non-stop completion.
        let (st, false_alarm) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "stop_false_alarm",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "stop_sequences": ["STOP_DIFFERENT"],
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(false_alarm["content"][0]["text"], "Hello STOP_NOW trailingnever");
        assert_eq!(false_alarm["stop_reason"], "end_turn");
        assert!(false_alarm["stop_sequence"].is_null());

        server.shutdown();
    }

    #[test]
    fn http_duplicate_session_id_and_active_blur_return_409_conflict() {
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(0), Duration::from_millis(12))
                .with_default_reply_tokens(15),
        );
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
        let live_handle = thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let body = json!({
                "session_id": "live_sess",
                "messages": [{"role": "user", "content": "keep busy"}],
                "max_tokens": 15,
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();

            let mut reader = BufReader::new(stream);
            let mut notified = false;
            let mut chunks_seen = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 {
                    break;
                }
                if line.contains("chunk_") {
                    chunks_seen += 1;
                    if !notified {
                        let _ = started_tx.send(());
                        notified = true;
                    }
                }
                if line.contains("[DONE]") {
                    break;
                }
            }
            chunks_seen
        });

        started_rx.recv_timeout(Duration::from_secs(5)).expect("live_sess entered decode");

        // 1. Duplicate session_id on OpenAI endpoint -> 409 Conflict with OpenAI error envelope.
        let (st, dup_oai) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "live_sess",
                "messages": [{"role": "user", "content": "clobber me"}],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st, 409);
        assert_eq!(dup_oai["error"]["type"], "conflict_error");
        assert!(dup_oai["error"]["message"].as_str().unwrap().contains("live_sess"));

        // 2. Duplicate session_id on Anthropic streaming endpoint -> 409 Conflict BEFORE HTTP 200 SSE!
        let (st, dup_anth) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "live_sess",
                "messages": [{"role": "user", "content": "clobber me"}],
                "max_tokens": 4,
                "stream": true
            })),
        );
        assert_eq!(st, 409);
        assert_eq!(dup_anth["type"], "error");
        assert_eq!(dup_anth["error"]["type"], "conflict_error");

        // 3. POST /v1/kv/blur targeting active session -> 409 Conflict (never unmap live GPU chunks!).
        let (st, blur_conflict) =
            http_json(addr, "POST", "/v1/kv/blur", &[], Some(json!({ "session_id": "live_sess" })));
        assert_eq!(st, 409);
        assert_eq!(blur_conflict["error"]["type"], "conflict_error");

        // 4. Original live stream finishes all 15 chunks unharmed.
        let chunks_seen = live_handle.join().unwrap();
        assert_eq!(chunks_seen, 15, "live stream must finish intact after rejecting conflicts");

        // 5. Once finished, blur succeeds cleanly with 200.
        let (st, blur_ok) = http_json(addr, "POST", "/v1/kv/blur", &[], Some(json!({ "session_id": "live_sess" })));
        assert_eq!(st, 200);
        assert_eq!(blur_ok["status"], "ok");

        server.shutdown();
    }

    #[test]
    fn http_graceful_shutdown_terminates_active_sse_promptly_without_deadlock() {
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(0), Duration::from_millis(15))
                .with_default_reply_tokens(200),
        );
        let server = ServeHandle::start(test_cfg(), backend).expect("start");
        let addr = server.local_addr();

        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let body = json!({
            "session_id": "shutdown_sse",
            "messages": [{"role": "user", "content": "long stream"}],
            "max_tokens": 200,
            "stream": true
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut reader = BufReader::new(stream);
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            if line.contains("chunk_0") {
                break;
            }
        }

        // Keep `reader` (client TCP socket) open while calling `server.shutdown()`.
        // Graceful shutdown must drop `stream_tx` via `sched.shutdown()` and exit promptly.
        let t0 = Instant::now();
        server.shutdown();
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "graceful shutdown took {:?} with an active SSE stream",
            t0.elapsed()
        );
    }

    #[test]
    fn http_zero_unmatched_forces_last_token_prefill_and_plumbs_sampling_and_x_priority() {
        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_default_reply_tokens(2));
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. Turn 1: establish exact 64-token prefix in Radix with custom sampling params + X-Priority.
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Priority", "background")],
            Some(json!({
                "session_id": "exact_match_1",
                "messages": [{"role": "user", "content": "[prefix:64]"}],
                "max_tokens": 2,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "seed": 12345,
                "stream": false
            })),
        );
        assert_eq!(st, 200);

        // 2. Turn 2 (different session, IDENTICAL 64-token prompt -> 100% prefix match):
        // zero-unmatched safety MUST force at least the final token through `prefill_chunk`.
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "exact_match_2",
                "messages": [{"role": "user", "content": "[prefix:64]"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 200);

        let trace = backend.trace_snapshot();
        let pf2: Vec<usize> = trace
            .timeline
            .iter()
            .filter(|(k, sid, _, _)| k == "prefill" && sid == "exact_match_2")
            .map(|(_, _, n, _)| *n)
            .collect();
        assert_eq!(pf2, vec![1], "100% prefix match MUST still prefill the final token (got {pf2:?})");

        let expected_sampling = SamplingRequest {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            seed: Some(12345),
            ..SamplingRequest::default()
        };
        let pf1_sampling = trace
            .sampling_calls
            .iter()
            .find(|(k, sid, _)| k == "prefill" && sid == "exact_match_1")
            .map(|(_, _, s)| *s)
            .expect("prefill sampling recorded");
        let dec1_sampling = trace
            .sampling_calls
            .iter()
            .find(|(k, sid, _)| k == "decode" && sid == "exact_match_1")
            .map(|(_, _, s)| *s)
            .expect("decode sampling recorded");
        assert_eq!(pf1_sampling, expected_sampling);
        assert_eq!(dec1_sampling, expected_sampling);

        // 3. Verify spec-compliant OpenAI & Anthropic 400 error envelopes.
        let (st, bad_oai) = http_json(addr, "POST", "/v1/chat/completions", &[], Some(json!({ "wrong": true })));
        assert_eq!(st, 400);
        assert_eq!(bad_oai["error"]["type"], "invalid_request_error");
        assert!(bad_oai["error"]["message"].is_string());

        let (st, bad_anth) = http_json(addr, "POST", "/v1/messages", &[], Some(json!({ "wrong": true })));
        assert_eq!(st, 400);
        assert_eq!(bad_anth["type"], "error");
        assert_eq!(bad_anth["error"]["type"], "invalid_request_error");
        assert!(bad_anth["error"]["message"].is_string());

        server.shutdown();
    }

    #[test]
    fn http_vram_reserve_enforces_hard_ceiling_against_subsequent_kv_allocation() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 4 * GIB;
        cfg.vmm_config.chunk_bytes = 64 * MIB;
        cfg.vmm_config.expert_cache_min_bytes = GIB;
        cfg.vmm_config.expert_cache_max_bytes = Some(4 * GIB);
        cfg.lifecycle_config.gdn_bytes_per_seq = 512 * MIB;
        cfg.lifecycle_config.bytes_per_kv_token = 64 * 1024; // 64 KiB/tok

        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_default_reply_tokens(2));
        let server = ServeHandle::start(cfg, backend).expect("start");
        let addr = server.local_addr();

        // Reserve 2.5 GiB out of 4 GiB -> effective_total = 1.5 GiB, expert_min = 1 GiB -> max KV+GDN = 512 MiB!
        let (st, r) = http_json(addr, "POST", "/v1/vram", &[], Some(json!({ "reserve_mib": 2560 })));
        assert_eq!(st, 200);
        assert_eq!(r["vmm_total_bytes"], 1536 * MIB);

        // Request needs 512 MiB GDN + ~64 MiB KV = 576 MiB > 512 MiB available -> MUST fail closed with 409!
        let (st, err) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "oversub_req",
                "messages": [{"role": "user", "content": "[tokens:1024] too big"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 409, "must reject KV allocation exceeding total - reserved - expert_min: {err}");
        assert_eq!(err["error"]["type"], "conflict_error");

        server.shutdown();
    }

    #[test]
    fn http_prefill_cancel_commits_only_completed_chunks_never_uncomputed_suffix() {
        let mut cfg = test_cfg();
        cfg.prefill_slicer_config.min_chunk_tokens = 2048;
        cfg.prefill_slicer_config.max_chunk_tokens = 2048;
        cfg.prefill_slicer_config.target_chunk_ms_with_decode = 1800.0;
        cfg.prefill_slicer_config.estimated_prefill_tok_per_sec = 1250.0;

        // Slow prefill chunks (60 ms each) so client disconnect cancels mid-8K-prefill.
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_delays(Duration::from_millis(60), Duration::from_millis(2))
                .with_default_reply_tokens(2),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let body = json!({
                "session_id": "abort_pf_sess",
                "messages": [{"role": "user", "content": "[prefix:8192] abort mid prefill"}],
                "max_tokens": 2,
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();
            // Wait until HTTP headers arrive (request admitted), then disconnect immediately during chunk 1.
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
        }

        // Wait for actor to finish chunk 1 and sweep cancellation before chunk 2.
        thread::sleep(Duration::from_millis(200));

        let (_, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert!(status["stats"]["requests_cancelled"].as_u64().unwrap() >= 1);
        let committed_tokens = status["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["session_id"] == "abort_pf_sess")
            .map_or(0u64, |s| s["token_count"].as_u64().unwrap());
        assert!(
            committed_tokens < 8192,
            "cancelled mid-prefill session MUST NOT commit uncomputed 8K tokens to Radix (committed={committed_tokens})"
        );

        server.shutdown();
    }

    #[test]
    fn http_single_slot_backend_reusable_prefix_len_forces_full_prefill_for_new_session() {
        use std::sync::Mutex;

        /// Strict single-slot backend wrapper mirroring `CliServeBackend`:
        /// - Only one session can be physically resident at a time (cleared on demote).
        /// - Cross-session shared Radix prefixes have `reusable_prefix_len == 0`.
        /// - Fails closed with `ServeError::Backend` (HTTP 500) if `prefill_chunk` is ever
        ///   invoked at `token_offset > 0` without exact physical residency for `session_id`.
        struct SingleSlotSimBackend {
            inner: SimBackend,
            slot: Mutex<(Option<String>, Vec<u32>)>,
            prefill_calls: Mutex<Vec<(String, usize, usize)>>,
        }

        impl SingleSlotSimBackend {
            fn new() -> Self {
                Self {
                    inner: SimBackend::new(TEST_MODEL).with_default_reply_tokens(2),
                    slot: Mutex::new((None, Vec::new())),
                    prefill_calls: Mutex::new(Vec::new()),
                }
            }
        }

        impl ServeBackend for SingleSlotSimBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                if text.contains("[extend_tool]") {
                    let mut out: Vec<u32> = (1..=16).collect();
                    out.push(u32::MAX - 1); // SIM_TOOL_CALL_MARKER_TOKEN
                    out.extend_from_slice(&[100, 101, 5001, 5002]);
                    return Ok(out);
                }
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
                let mut slot = self.slot.lock().expect("slot mutex");
                if slot.0.as_deref() == Some(session_id) {
                    slot.0 = None;
                    slot.1.clear();
                }
                self.inner.demote_session_to_dram(session_id, kv_bytes, gdn_bytes, already_written_through)
            }
            fn promote_session_to_vram(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
            ) -> Result<(), ServeError> {
                let mut slot = self.slot.lock().expect("slot mutex");
                if slot.0.as_deref() != Some(session_id) {
                    slot.0 = None;
                    slot.1.clear();
                }
                self.inner.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
            }
            fn spill_session_to_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(session_id, path, total_bytes)
            }
            fn restore_session_from_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(session_id, path, total_bytes)
            }
            fn reusable_prefix_len(&self, session_id: &str, prefix_tokens: &[u32]) -> usize {
                let slot = self.slot.lock().expect("slot mutex");
                if slot.0.as_deref() == Some(session_id)
                    && !slot.1.is_empty()
                    && prefix_tokens.len() >= slot.1.len()
                    && prefix_tokens[..slot.1.len()] == slot.1[..]
                {
                    slot.1.len()
                } else {
                    0
                }
            }
            fn prefill_chunk(
                &self,
                session_id: &str,
                expected_prefix: &[u32],
                tokens: &[u32],
                token_offset: usize,
                is_final_chunk: bool,
                sampling: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                let mut slot = self.slot.lock().expect("slot mutex");
                if token_offset == 0 {
                    slot.0 = Some(session_id.to_string());
                    slot.1 = tokens.to_vec();
                } else if slot.0.as_deref() == Some(session_id) && slot.1.as_slice() == expected_prefix {
                    slot.1.extend_from_slice(tokens);
                } else {
                    return Err(ServeError::Backend(format!(
                        "session `{session_id}` requested prefill at token_offset={token_offset} without resident sequence state"
                    )));
                }
                drop(slot);
                self.prefill_calls.lock().expect("calls mutex").push((
                    session_id.to_string(),
                    token_offset,
                    tokens.len(),
                ));
                self.inner.prefill_chunk(
                    session_id,
                    expected_prefix,
                    tokens,
                    token_offset,
                    is_final_chunk,
                    sampling,
                    cancel,
                )
            }
            fn decode_step(
                &self,
                session_id: &str,
                step_idx: usize,
                max_tokens: usize,
                sampling: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                let out = self.inner.decode_step(session_id, step_idx, max_tokens, sampling)?;
                if out.finish_reason.is_none() {
                    let mut slot = self.slot.lock().expect("slot mutex");
                    if slot.0.as_deref() == Some(session_id) {
                        slot.1.push(out.token_id);
                    }
                }
                Ok(out)
            }
        }

        let backend = Arc::new(SingleSlotSimBackend::new());
        let server =
            ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        // 1. Session 1 (`d_oai`) finishes with `stop` (demoted), populating shared 16-token prefix in Radix.
        let (st1, r1) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "d_oai",
                "messages": [{"role": "user", "content": "[prefix:16] [tokens:8] first request"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st1, 200, "d_oai failed: {r1}");

        // 2. Session 2 (`d_conf`) shares the 16-token chat prefix with `d_oai`: MUST return HTTP 200
        //    and prefill ALL 22 tokens from `token_offset = 0`!
        let (st2, r2) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "d_conf",
                "messages": [{"role": "user", "content": "[prefix:16] [tokens:6] second request"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st2, 200, "d_conf sharing chat prefix must succeed with HTTP 200, got: {r2}");
        assert_eq!(r2["usage"]["prompt_tokens"], 22);

        // 3. Session 3 (`d_tool`) finishes with `tool_calls` (stays pinned in VRAM).
        let (st3, r3) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "d_tool",
                "messages": [{"role": "user", "content": "[prefix:16] [tool_call]"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st3, 200, "d_tool failed: {r3}");
        assert_eq!(r3["choices"][0]["finish_reason"], "tool_calls");

        // 3b. Same pinned session `d_tool` Turn 2 extending its resident 18-token prefix:
        //     reuses physical slot-1 state at `token_offset = 18` and prefills only the 3 new tokens!
        let (st3b, r3b) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "d_tool",
                "messages": [{"role": "user", "content": "[extend_tool]"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st3b, 200, "d_tool Turn 2 fast-path reuse failed: {r3b}");
        assert_eq!(r3b["usage"]["prompt_tokens"], 21);

        // 4. Session 4 (`d_other`) shares `[prefix:16]` after `d_tool` (or while pinned):
        //    MUST return HTTP 200 and prefill from `token_offset = 0`!
        let (st4, r4) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "d_other",
                "messages": [{"role": "user", "content": "[prefix:16] [tokens:5] another session"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st4, 200, "d_other sharing prefix must succeed with HTTP 200, got: {r4}");

        let calls = backend.prefill_calls.lock().expect("calls mutex").clone();
        assert_eq!(calls[0], ("d_oai".to_string(), 0, 24));
        assert_eq!(calls[1], ("d_conf".to_string(), 0, 22));
        assert_eq!(calls[2], ("d_tool".to_string(), 0, 17));
        assert_eq!(calls[3], ("d_tool".to_string(), 18, 3));
        assert_eq!(calls[4], ("d_other".to_string(), 0, 21));

        server.shutdown();
    }

    #[test]
    fn serve_config_default_is_neutral_with_no_hardcoded_model_assumptions() {
        let cfg = ServeConfig::default();
        assert_eq!(cfg.max_concurrent_offload, 1);
        assert_eq!(cfg.vmm_config.kv_state_name, None);
        assert_eq!(cfg.vmm_config.gdn_state_name, None);
        assert_eq!(cfg.vmm_config.expert_cache_state_name, None);
        assert_eq!(cfg.vmm_config.expert_cache_min_bytes, 0);
        assert_eq!(cfg.vmm_config.expert_cache_max_bytes, None);
        assert_eq!(cfg.lifecycle_config.bytes_per_kv_token, 0);
        assert_eq!(cfg.lifecycle_config.gdn_bytes_per_seq, 0);
        assert_eq!(cfg.gate_config.num_experts_per_layer, 0);
        assert_eq!(cfg.gate_config.top_k, 0);
    }

    #[test]
    fn http_clamped_vmm_grow_fails_closed_without_over_admitting_tokens() {
        struct ClampingVmmBackend {
            inner: SimBackend,
        }

        impl ServeBackend for ClampingVmmBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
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
                let actual = self.inner.resize_vmm_state(state_name, target_bytes, shrink_tail_first)?;
                if state_name == "kv_cache" && target_bytes > 0 {
                    // Simulate backend silently clamping KV grow below the requested target.
                    return Ok(target_bytes / 2);
                }
                Ok(actual)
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
            fn promote_session_to_vram(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
            ) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
            }
            fn spill_session_to_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(session_id, path, total_bytes)
            }
            fn restore_session_from_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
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
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(
                    session_id,
                    expected_prefix,
                    tokens,
                    token_offset,
                    is_final_chunk,
                    sampling,
                    cancel,
                )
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

        let backend = Arc::new(ClampingVmmBackend { inner: SimBackend::new(TEST_MODEL).with_default_reply_tokens(2) });
        let server = ServeHandle::start(test_cfg(), backend).expect("start");
        let addr = server.local_addr();

        let (st, err) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "clamped_grow",
                "messages": [{"role": "user", "content": "[tokens:1024] trigger kv grow"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 500, "clamped VMM GrowState must fail closed: {err}");
        assert!(err["error"]["message"].as_str().unwrap_or("").contains("clamped below target"), "err={err}");

        let (_, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(status["vram_vmm"]["kv_mapped_bytes"], 0);
        assert_eq!(status["vram_vmm"]["expert_cache_bytes"], 16 * GIB);

        server.shutdown();
    }

    #[test]
    fn http_empty_prompt_returns_400_bad_request_on_openai_and_anthropic() {
        struct EmptyTokBackend {
            inner: SimBackend,
        }

        impl ServeBackend for EmptyTokBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn tokenize(&self, _text: &str) -> Result<Vec<u32>, ServeError> {
                Ok(Vec::new())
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
            fn promote_session_to_vram(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
            ) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
            }
            fn spill_session_to_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(session_id, path, total_bytes)
            }
            fn restore_session_from_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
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
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(
                    session_id,
                    expected_prefix,
                    tokens,
                    token_offset,
                    is_final_chunk,
                    sampling,
                    cancel,
                )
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

        let backend = Arc::new(EmptyTokBackend { inner: SimBackend::new(TEST_MODEL) });
        let server = ServeHandle::start(test_cfg(), backend).expect("start");
        let addr = server.local_addr();

        for stream in [false, true] {
            for messages in [json!([]), json!([{ "role": "user", "content": "" }])] {
                let (st, oai) = http_json(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    &[],
                    Some(json!({ "messages": messages, "max_tokens": 4, "stream": stream })),
                );
                assert_eq!(st, 400, "OpenAI stream={stream} must reject 0-token prompt with 400: {oai}");
                assert_eq!(oai["error"]["type"], "invalid_request_error");

                let (st, anth) = http_json(
                    addr,
                    "POST",
                    "/v1/messages",
                    &[],
                    Some(json!({ "messages": messages, "max_tokens": 4, "stream": stream })),
                );
                assert_eq!(st, 400, "Anthropic stream={stream} must reject 0-token prompt with 400: {anth}");
                assert_eq!(anth["type"], "error");
                assert_eq!(anth["error"]["type"], "invalid_request_error");
            }
        }

        server.shutdown();
    }

    #[test]
    fn http_empty_messages_returns_400_with_active_jinja_chat_renderer() {
        let renderer = Arc::new(ChatRenderer::fallback_chatml());
        // Sanity check: the Jinja2 template with `add_generation_prompt: true` renders non-empty
        // boilerplate tokens for `messages: []`, so HTTP handlers must reject empty `messages`
        // before prompt rendering rather than relying on 0-token detection downstream.
        let rendered = renderer
            .render_messages(&[], &ChatRenderOptions { add_generation_prompt: true, ..Default::default() })
            .expect("fallback ChatML renders empty messages");
        assert!(!rendered.is_empty(), "expected non-empty generation prompt boilerplate");

        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_chat_renderer(renderer));
        assert!(
            !backend.tokenize(&rendered).expect("tokenize boilerplate").is_empty(),
            "boilerplate must tokenize to >0 tokens"
        );

        let server = ServeHandle::start(test_cfg(), backend).expect("start");
        let addr = server.local_addr();

        for stream in [false, true] {
            let (st, oai) = http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({ "messages": [], "max_tokens": 4, "stream": stream })),
            );
            assert_eq!(st, 400, "OpenAI stream={stream} must reject empty messages with 400: {oai}");
            assert_eq!(oai["error"]["type"], "invalid_request_error");
            assert_eq!(oai["error"]["message"], "messages must be a non-empty array");

            let (st, anth) = http_json(
                addr,
                "POST",
                "/v1/messages",
                &[],
                Some(json!({ "system": "be helpful", "messages": [], "max_tokens": 4, "stream": stream })),
            );
            assert_eq!(st, 400, "Anthropic stream={stream} must reject empty messages with 400: {anth}");
            assert_eq!(anth["type"], "error");
            assert_eq!(anth["error"]["type"], "invalid_request_error");
            assert_eq!(anth["error"]["message"], "messages must be a non-empty array");
        }

        server.shutdown();
    }

    #[test]
    fn http_non_streaming_shutdown_truncation_returns_503_error_envelope() {
        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 8;
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_total_experts_bytes(16 * GIB)
                .with_delays(Duration::from_millis(0), Duration::from_millis(25))
                .with_default_reply_tokens(200),
        );
        let server = ServeHandle::start(cfg, backend).expect("start");
        let addr = server.local_addr();

        let h_oai = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "trunc_oai",
                    "messages": [{"role": "user", "content": "long reply"}],
                    "max_tokens": 200,
                    "stream": false
                })),
            )
        });
        let h_anth = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/messages",
                &[],
                Some(json!({
                    "session_id": "trunc_anth",
                    "messages": [{"role": "user", "content": "long reply"}],
                    "max_tokens": 200,
                    "stream": false
                })),
            )
        });

        // Wait until both non-streaming requests are admitted and decoding, then shut down mid-generation.
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            let (st, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
            if st == 200 && status["active_decode_sessions"].as_u64().unwrap_or(0) >= 2 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        server.shutdown();

        let (st_oai, oai_body) = h_oai.join().expect("oai join");
        assert_eq!(st_oai, 503, "interrupted non-streaming OpenAI must return 503: {oai_body}");
        assert_eq!(oai_body["error"]["type"], "server_error");

        let (st_anth, anth_body) = h_anth.join().expect("anth join");
        assert_eq!(st_anth, 503, "interrupted non-streaming Anthropic must return 503: {anth_body}");
        assert_eq!(anth_body["type"], "error");
        assert_eq!(anth_body["error"]["type"], "overloaded_error");
    }

    #[test]
    fn http_openai_sse_stream_options_include_usage_and_multi_token_spec_decode() {
        struct BurstSpecBackend {
            inner: SimBackend,
            rounds: std::sync::atomic::AtomicUsize,
        }
        impl ServeBackend for BurstSpecBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, token_id: u32) -> String {
                self.inner.detokenize(token_id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, stf: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, stf)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, awt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, awt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                expected_prefix: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, expected_prefix, toks, off, fin, s, cancel)
            }
            fn default_speculative_draft_tokens(&self) -> usize {
                4
            }
            fn decode_step(
                &self,
                sid: &str,
                step_idx: usize,
                max_tokens: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step_idx, max_tokens, s)
            }
            fn decode_step_batch(
                &self,
                _sid: &str,
                step_idx: usize,
                max_tokens: usize,
                _s: SamplingRequest,
                spec_draft: usize,
            ) -> Result<Vec<DecodeStepOutput>, ServeError> {
                assert_eq!(spec_draft, 4, "OpenAI request should inherit default_speculative_draft_tokens=4");
                self.rounds.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let pieces = ["Alpha ", "Beta ", "Gamma", " STOP ", "Ignored"];
                let mut out = Vec::new();
                for offset in 0..3 {
                    let idx = step_idx + offset;
                    if idx >= pieces.len() || idx >= max_tokens {
                        break;
                    }
                    let fr = if idx + 1 >= pieces.len() {
                        Some(kaze_edge_pool::FinishReason::Stop)
                    } else if idx + 1 >= max_tokens {
                        Some(kaze_edge_pool::FinishReason::Length)
                    } else {
                        None
                    };
                    out.push(DecodeStepOutput {
                        token_id: 500 + idx as u32,
                        text: pieces[idx].into(),
                        finish_reason: fr,
                        logprob: None,
                    });
                    if fr.is_some() {
                        break;
                    }
                }
                Ok(out)
            }
        }

        let backend = Arc::new(BurstSpecBackend {
            inner: SimBackend::new(TEST_MODEL).with_total_experts_bytes(16 * GIB),
            rounds: std::sync::atomic::AtomicUsize::new(0),
        });
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. SSE with `stream_options.include_usage: true` and mid-burst stop sequence `" STOP "`.
        let body1 = json!({
            "messages": [{"role": "user", "content": "[tokens:10]"}],
            "max_tokens": 16,
            "stop": [" STOP "],
            "stream": true,
            "stream_options": { "include_usage": true }
        })
        .to_string();
        let (st, raw) = http_request_raw(addr, "POST", "/v1/chat/completions", &[], Some(&body1));
        assert_eq!(st, 200, "SSE failed: {raw}");
        let mut combined = String::new();
        let mut usage_chunk: Option<Value> = None;
        let mut saw_done_marker = false;
        for line in raw.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    saw_done_marker = true;
                    continue;
                }
                let v: Value = serde_json::from_str(data).expect("valid SSE json");
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    combined.push_str(c);
                }
                if v["choices"].as_array().is_some_and(Vec::is_empty) && v["usage"].is_object() {
                    usage_chunk = Some(v);
                }
            }
        }
        assert!(saw_done_marker);
        assert_eq!(combined, "Alpha Beta Gamma");
        let usage = usage_chunk.expect("include_usage=true must emit final usage chunk before [DONE]");
        assert_eq!(usage["usage"]["prompt_tokens"].as_u64(), Some(10));
        assert_eq!(usage["usage"]["completion_tokens"].as_u64(), Some(4));
        assert_eq!(usage["usage"]["total_tokens"].as_u64(), Some(14));
        // 4 tokens emitted across only 2 speculative rounds (3 + 1)!
        assert_eq!(backend.rounds.load(std::sync::atomic::Ordering::Relaxed), 2);

        // 2. Without `stream_options.include_usage` (or with explicit JSON `null`), no usage chunk is emitted.
        let body2 = json!({
            "messages": [{"role": "user", "content": "[tokens:6]"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": { "include_usage": null },
            "speculative_draft_tokens": 100_000_000
        })
        .to_string();
        let (st2, raw2) = http_request_raw(addr, "POST", "/v1/chat/completions", &[], Some(&body2));
        assert_eq!(st2, 200, "null include_usage and huge speculative_draft_tokens must be normalized cleanly: {raw2}");
        for line in raw2.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(data).expect("valid SSE json");
                assert!(v.get("usage").is_none(), "usage chunk must be omitted unless include_usage=true");
            }
        }

        // Verify `usage.prompt_tokens_details.cached_tokens` is emitted in OpenAI SSE usage chunk.
        assert!(usage["usage"]["prompt_tokens_details"]["cached_tokens"].is_u64());

        server.shutdown();
    }

    #[test]
    fn http_max_context_rejection_and_single_slot_run_to_completion_and_truncated_callback() {
        struct BoundedSingleSlotBackend {
            inner: SimBackend,
            truncated_calls: std::sync::atomic::AtomicUsize,
        }
        impl ServeBackend for BoundedSingleSlotBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                BackendCapabilities {
                    max_resident_slots: 1,
                    supports_batched_decode: false,
                    supports_device_state_demote: false,
                    supports_vision: false,
                }
            }
            fn max_context_tokens(&self) -> Option<usize> {
                Some(32)
            }
            fn default_speculative_draft_tokens(&self) -> usize {
                4
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
            fn decode_step_batch(
                &self,
                _sid: &str,
                _step: usize,
                _max_t: usize,
                _s: SamplingRequest,
                _spec: usize,
            ) -> Result<Vec<DecodeStepOutput>, ServeError> {
                Ok(vec![
                    DecodeStepOutput { token_id: 10, text: "A".into(), finish_reason: None, logprob: None },
                    DecodeStepOutput { token_id: 11, text: "B".into(), finish_reason: None, logprob: None },
                    DecodeStepOutput { token_id: 12, text: "C".into(), finish_reason: None, logprob: None },
                ])
            }
            fn on_generation_truncated(&self, _sid: &str, discarded_tokens: usize) {
                self.truncated_calls.store(discarded_tokens, std::sync::atomic::Ordering::Relaxed);
            }
        }

        let backend = Arc::new(BoundedSingleSlotBackend {
            inner: SimBackend::new("single-slot-test"),
            truncated_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. Prompt >= max_context (32) must fail closed with HTTP 400.
        let too_long = json!({
            "messages": [{"role": "user", "content": "[tokens:32]"}],
            "max_tokens": 4,
            "stream": false
        })
        .to_string();
        let (st_long, _) = http_request_raw(addr, "POST", "/v1/chat/completions", &[], Some(&too_long));
        assert_eq!(st_long, 400);

        // 2. Burst of 3 tokens cut at `max_tokens: 2` must fire `on_generation_truncated`.
        let trunc_req = json!({
            "messages": [{"role": "user", "content": "[tokens:8]"}],
            "max_tokens": 2,
            "stream": false
        })
        .to_string();
        let (st_tr, body_tr) = http_request_raw(addr, "POST", "/v1/chat/completions", &[], Some(&trunc_req));
        assert_eq!(st_tr, 200, "trunc_req failed: {body_tr}");
        let v: Value = serde_json::from_str(&body_tr).expect("json");
        assert_eq!(v["choices"][0]["message"]["content"], "AB");
        assert_eq!(v["usage"]["completion_tokens"], 2);
        // Burst emitted 3 tokens, consumed 2 -> discarded_tokens = 3 - 2 = 1!
        assert_eq!(backend.truncated_calls.load(std::sync::atomic::Ordering::Relaxed), 1);

        server.shutdown();
    }

    // =========================================================================
    // Device-State-Faithful & Client-Compatibility Regression Suite
    // =========================================================================

    /// Pure-CPU backend replicating `CliServeBackend`'s exact single-slot device-state behavior:
    /// - `max_resident_slots = 1`, `supports_device_state_demote = false`
    /// - Any VMM `ShrinkState` on `kv_cache` invalidates slot-1 residency
    /// - `reusable_prefix_len` checks exact slot-1 token prefix
    /// - `query_vmm_active_bytes` reports live mapped bytes
    /// - Tracks `released_sessions`, `vmm_resizes`, `scalar_syncs`, `prefill_calls`
    struct DeviceStateFaithfulSingleSlotBackend {
        inner: SimBackend,
        slot_tokens: Mutex<Vec<u32>>,
        vmm_active: Mutex<(u64, u64, u64)>,
        fail_kv_grow: std::sync::atomic::AtomicBool,
        prefill_calls: Mutex<Vec<(String, usize, usize)>>,
        released_sessions: Mutex<Vec<String>>,
        prefill_barrier: Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
    }

    impl DeviceStateFaithfulSingleSlotBackend {
        fn new(initial_expert_bytes: u64) -> Self {
            Self {
                inner: SimBackend::new("faithful-single-slot").with_default_reply_tokens(4),
                slot_tokens: Mutex::new(Vec::new()),
                vmm_active: Mutex::new((0, 0, initial_expert_bytes)),
                fail_kv_grow: std::sync::atomic::AtomicBool::new(false),
                prefill_calls: Mutex::new(Vec::new()),
                released_sessions: Mutex::new(Vec::new()),
                prefill_barrier: None,
            }
        }
    }

    impl ServeBackend for DeviceStateFaithfulSingleSlotBackend {
        fn model_name(&self) -> &str {
            self.inner.model_name()
        }
        fn total_routed_expert_bytes(&self) -> Option<u64> {
            self.inner.total_routed_expert_bytes()
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                max_resident_slots: 1,
                supports_batched_decode: false,
                supports_device_state_demote: false,
                supports_vision: false,
            }
        }
        fn max_context_tokens(&self) -> Option<usize> {
            Some(32_768)
        }
        fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
            self.inner.tokenize(text)
        }
        fn detokenize(&self, token_id: u32) -> String {
            self.inner.detokenize(token_id)
        }
        fn query_vmm_active_bytes(&self) -> Option<(u64, u64, u64)> {
            Some(*self.vmm_active.lock().expect("vmm_active"))
        }
        fn resize_vmm_state(
            &self,
            state_name: &str,
            target_bytes: u64,
            shrink_tail_first: bool,
        ) -> Result<u64, ServeError> {
            let mut active = self.vmm_active.lock().expect("vmm_active");
            if state_name == "kv_cache"
                && target_bytes > active.0
                && self.fail_kv_grow.load(std::sync::atomic::Ordering::Acquire)
            {
                return Err(ServeError::Backend("simulated CUDA OOM on kv_cache GrowState".into()));
            }
            if state_name == "kv_cache" && target_bytes < active.0 {
                // Replicates `CliServeBackend`: any KV VMM shrink invalidates GPU slot-1 residency!
                self.slot_tokens.lock().expect("slot_tokens").clear();
            }
            match state_name {
                "kv_cache" => active.0 = target_bytes,
                "gdn_rec" => active.1 = target_bytes,
                "expert_cache" => active.2 = target_bytes,
                _ => {}
            }
            drop(active);
            self.inner.resize_vmm_state(state_name, target_bytes, shrink_tail_first)
        }
        fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError> {
            self.inner.sync_state_capacity_scalar(state_name, active_bytes)
        }
        fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
            self.inner.schedule_dram_write_through(sid, k, g)
        }
        fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
            self.inner.demote_session_to_dram(sid, k, g, wt)
        }
        fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
            self.inner.promote_session_to_vram(sid, k, g)
        }
        fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
            self.inner.spill_session_to_nvme(sid, p, b)
        }
        fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
            self.inner.restore_session_from_nvme(sid, p, b)
        }
        fn release_session(&self, session_id: &str) {
            self.released_sessions.lock().expect("released").push(session_id.to_string());
        }
        fn reusable_prefix_len(&self, _session_id: &str, prefix_tokens: &[u32]) -> usize {
            let slot = self.slot_tokens.lock().expect("slot_tokens");
            slot.iter().zip(prefix_tokens.iter()).take_while(|(a, b)| a == b).count()
        }
        fn prefill_chunk(
            &self,
            session_id: &str,
            expected_prefix: &[u32],
            tokens: &[u32],
            token_offset: usize,
            is_final_chunk: bool,
            sampling: SamplingRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<(), ServeError> {
            if let Some((ref entered, ref release)) = self.prefill_barrier {
                if session_id == "req_a" {
                    entered.wait();
                    release.wait();
                }
            }
            let mut slot = self.slot_tokens.lock().expect("slot_tokens");
            if token_offset == 0 {
                *slot = tokens.to_vec();
            } else {
                assert!(
                    slot.len() >= token_offset && &slot[..token_offset] == expected_prefix,
                    "slot-1 prefix mismatch for {session_id} at offset {token_offset}"
                );
                slot.truncate(token_offset);
                slot.extend_from_slice(tokens);
            }
            drop(slot);
            self.prefill_calls.lock().expect("prefill_calls").push((
                session_id.to_string(),
                token_offset,
                tokens.len(),
            ));
            self.inner.prefill_chunk(
                session_id,
                expected_prefix,
                tokens,
                token_offset,
                is_final_chunk,
                sampling,
                cancel,
            )
        }
        fn decode_step(
            &self,
            session_id: &str,
            step_idx: usize,
            max_tokens: usize,
            sampling: SamplingRequest,
        ) -> Result<DecodeStepOutput, ServeError> {
            let out = self.inner.decode_step(session_id, step_idx, max_tokens, sampling)?;
            self.slot_tokens.lock().expect("slot_tokens").push(out.token_id);
            Ok(out)
        }
    }

    #[test]
    fn elastic_single_slot_turn2_reuse_kv_warm_501_release_session_and_midplan_resync() {
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 4 * GIB;
        cfg.vmm_config.chunk_bytes = 64 * MIB;
        cfg.vmm_config.expert_cache_min_bytes = GIB;
        cfg.vmm_config.expert_cache_max_bytes = Some(4 * GIB);
        cfg.vmm_config.kv_min_bytes = 0;
        cfg.vmm_config.gdn_min_bytes = 0;
        cfg.lifecycle_config.bytes_per_kv_token = 64 * 1024;
        cfg.lifecycle_config.gdn_bytes_per_seq = 64 * MIB;
        cfg.lifecycle_config.max_tracked_sessions = 4;

        let backend = Arc::new(DeviceStateFaithfulSingleSlotBackend::new(4 * GIB));
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. Turn 1 finishes with Stop: MUST stay lazily warm in `vram_idle` (NO ShrinkState -> 0, NO DemoteToDram!).
        let (st1, r1) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "turn_sess",
                "messages": [{"role": "user", "content": "[prefix:1024] [tokens:16] turn 1"}],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st1, 200, "turn 1 failed: {r1}");

        let (_, status1) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(
            status1["dram_used_bytes"], 0,
            "must never bill phantom DRAM when supports_device_state_demote=false"
        );
        let s1 = status1["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "turn_sess").unwrap();
        assert_eq!(s1["state"]["kind"], "vram_idle");
        let expert_before_warm = status1["vram_vmm"]["expert_cache_bytes"].as_u64().unwrap();

        // 2. `/v1/kv/warm` MUST fail cleanly with 501 WITHOUT shrinking expert_cache or wiping slot 1.
        let (st_warm, warm_err) =
            http_json(addr, "POST", "/v1/kv/warm", &[], Some(json!({ "session_id": "turn_sess" })));
        assert_eq!(st_warm, 501, "expected 501 UnsupportedOperation, got {warm_err}");
        let (_, status_after_warm) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(status_after_warm["vram_vmm"]["expert_cache_bytes"].as_u64().unwrap(), expert_before_warm);

        // 3. Turn 2 extends the 1024-token prefix -> MUST reuse 1024/1056 (>96%) tokens on GPU slot 1!
        let (st2, r2) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "turn_sess",
                "messages": [{"role": "user", "content": "[prefix:1024] [tokens:32] turn 2"}],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st2, 200, "turn 2 failed: {r2}");
        assert_eq!(r2["usage"]["prompt_tokens_details"]["cached_tokens"], 1024);
        let calls = backend.prefill_calls.lock().expect("prefill_calls").clone();
        assert_eq!(calls[1], ("turn_sess".to_string(), 1024, 32), "Turn 2 must prefill only the 32 new tokens");

        // 4. Mid-plan VMM GrowState failure MUST resync ledger + re-sync state_capacity scalars!
        backend.fail_kv_grow.store(true, std::sync::atomic::Ordering::Release);
        let (st_fail, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "fail_grow_sess",
                "messages": [{"role": "user", "content": "[tokens:4096] force kv grow"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st_fail, 500);
        backend.fail_kv_grow.store(false, std::sync::atomic::Ordering::Release);

        let (_, status_resync) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let live_phys = backend.query_vmm_active_bytes().unwrap();
        assert_eq!(status_resync["vram_vmm"]["kv_mapped_bytes"], live_phys.0);
        assert_eq!(status_resync["vram_vmm"]["gdn_mapped_bytes"], live_phys.1);
        assert_eq!(status_resync["vram_vmm"]["expert_cache_bytes"], live_phys.2);
        assert!(status_resync["stats"]["pool_action_errors"].as_u64().unwrap() >= 1);

        // 5. Bounded session tracking + `release_session` wiring on `DropColdSession`.
        for i in 0..8 {
            let (st, _) = http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": format!("anon_{i}"),
                    "messages": [{"role": "user", "content": format!("[tokens:64] turn {i}")}],
                    "max_tokens": 2,
                    "stream": false
                })),
            );
            assert_eq!(st, 200);
        }
        let (_, status_bounded) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert!(status_bounded["sessions"].as_array().unwrap().len() <= 4);
        assert!(
            !backend.released_sessions.lock().expect("released").is_empty(),
            "DropColdSession must call ServeBackend::release_session"
        );

        server.shutdown();
    }

    #[test]
    fn bounded_decode_headroom_65536_no_409_and_single_chunk_upfront() {
        // Elastic VRAM-only 32K-KV model (64 KiB/tok, chunk = 64 MiB = 1024 tok/chunk, kv_max = 2 GiB = 32K tok).
        let mut cfg = test_cfg();
        cfg.vmm_config.total_vmm_bytes = 4 * GIB;
        cfg.vmm_config.chunk_bytes = 64 * MIB;
        cfg.vmm_config.expert_cache_min_bytes = GIB;
        cfg.vmm_config.expert_cache_max_bytes = Some(4 * GIB);
        cfg.vmm_config.kv_min_bytes = 0;
        cfg.vmm_config.kv_max_bytes = Some(2 * GIB);
        cfg.vmm_config.kv_has_dram_backing = false;
        cfg.vmm_config.gdn_state_name = None;
        cfg.lifecycle_config.bytes_per_kv_token = 64 * 1024;
        cfg.lifecycle_config.page_tokens = 16;
        cfg.lifecycle_config.gdn_bytes_per_seq = 0;

        let backend = Arc::new(SimBackend::new("vram-only-32k").with_default_reply_tokens(8));
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 100-token prompt with coding-agent `max_tokens: 65536`:
        // MUST NOT 409, and MUST reserve only 1 VMM chunk (64 MiB) upfront!
        let (st, resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "coding_agent",
                "messages": [{"role": "user", "content": "[tokens:100] write a short function"}],
                "max_tokens": 65536,
                "stream": false
            })),
        );
        assert_eq!(st, 200, "max_tokens=65536 must not 409 on 32K VRAM-only model: {resp}");
        let trace = backend.trace_snapshot();
        let max_kv_bytes = trace
            .vmm_resizes
            .iter()
            .filter(|(name, _, _)| name == "kv_cache")
            .map(|(_, bytes, _)| *bytes)
            .max()
            .unwrap_or(0);
        assert_eq!(max_kv_bytes, 64 * MIB, "100-token prompt + 8 decode tokens must reserve only 1 VMM chunk (64 MiB)");

        server.shutdown();
    }

    #[test]
    fn single_slot_waiting_queue_and_waiter_cancel_never_evicts_slot1() {
        let mut cfg = test_cfg();
        // Tight VRAM: 1.5 GiB total, 1 GiB expert_min -> max KV+GDN = 512 MiB (fits ONLY 1 request at a time!).
        cfg.vmm_config.total_vmm_bytes = 1536 * MIB;
        cfg.vmm_config.chunk_bytes = 64 * MIB;
        cfg.vmm_config.expert_cache_min_bytes = GIB;
        cfg.vmm_config.expert_cache_max_bytes = Some(1536 * MIB);
        cfg.vmm_config.kv_min_bytes = 0;
        cfg.vmm_config.gdn_min_bytes = 0;
        cfg.lifecycle_config.bytes_per_kv_token = 64 * 1024;
        cfg.lifecycle_config.gdn_bytes_per_seq = 128 * MIB;

        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let mut raw_backend = DeviceStateFaithfulSingleSlotBackend::new(1536 * MIB);
        raw_backend.prefill_barrier = Some((Arc::clone(&entered), Arc::clone(&release)));
        let backend = Arc::new(raw_backend);
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. Request A enters slot 1 (needs 128 MiB KV + 256 MiB GDN = 384 MiB <= 512 MiB).
        let h_a = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "req_a",
                    "messages": [{"role": "user", "content": "[prefix:1024] [tokens:512] request A"}],
                    "max_tokens": 4,
                    "stream": false
                })),
            )
        });
        entered.wait();

        // 2. While A holds slot 1, Request C arrives as SSE and immediately disconnects (cancels while waiting).
        let mut c_sock = TcpStream::connect(addr).expect("connect C");
        let c_body = json!({
            "session_id": "req_c_cancel",
            "messages": [{"role": "user", "content": "[tokens:2048] cancelled waiter"}],
            "max_tokens": 4,
            "stream": true
        })
        .to_string();
        let c_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            c_body.len(),
            c_body
        );
        c_sock.write_all(c_req.as_bytes()).unwrap();
        c_sock.flush().unwrap();

        // 3. Request B arrives while A holds slot 1 -> MUST queue cleanly without 409!
        let h_b = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "req_b",
                    "messages": [{"role": "user", "content": "[prefix:1024] [tokens:128] request B"}],
                    "max_tokens": 4,
                    "stream": false
                })),
            )
        });

        // Give HTTP tasks time to enqueue C and B into `waiting_queue`, then drop C's socket to cancel it.
        thread::sleep(Duration::from_millis(60));
        drop(c_sock);
        thread::sleep(Duration::from_millis(30));

        // Release A: A MUST complete cleanly without slot-1 eviction, then B runs sequentially with 200 OK!
        release.wait();
        let (st_a, resp_a) = h_a.join().expect("join A");
        let (st_b, resp_b) = h_b.join().expect("join B");
        assert_eq!(st_a, 200, "req_a failed: {resp_a}");
        assert_eq!(st_b, 200, "req_b failed: {resp_b}");
        // B shares 1024 prefix with A which stayed lazily warm in slot 1 after A finished!
        assert_eq!(resp_b["usage"]["prompt_tokens_details"]["cached_tokens"], 1024);

        server.shutdown();
    }

    #[test]
    fn stalled_sse_reader_isolated_under_5ms_and_never_formatted_as_stop() {
        // On-demand 64 KiB/token backend for `stalled_sse` (`max_tokens: 10_000` = 640 MiB max)
        // so the unread TCP socket genuinely fills kernel TCP buffers + the 256-event channel
        // regardless of Linux loopback `tcp_rmem`/`tcp_wmem` tuning, while `fast_client` gets tiny replies.
        struct FloodOrFastBackend {
            inner: SimBackend,
            payload_64k: String,
        }
        impl ServeBackend for FloodOrFastBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn tokenize(&self, t: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(t)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                if sid == "stalled_sse" {
                    return Ok(DecodeStepOutput {
                        token_id: 100 + step as u32,
                        text: self.payload_64k.clone(),
                        finish_reason: (step + 1 >= max_t).then_some(kaze_edge_pool::FinishReason::Length),
                        logprob: None,
                    });
                }
                self.inner.decode_step(sid, step, max_t, s)
            }
        }

        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 4;
        cfg.stream_backpressure_timeout_ms = 200;
        let backend = Arc::new(FloodOrFastBackend {
            inner: SimBackend::new(TEST_MODEL).with_total_experts_bytes(16 * GIB).with_default_reply_tokens(2),
            payload_64k: "x".repeat(64 * 1024),
        });
        let server = ServeHandle::start(cfg, backend).expect("start");
        let addr = server.local_addr();

        // 1. Open a completely stalled SSE client (writes request, reads ZERO bytes!).
        let mut stalled = TcpStream::connect(addr).expect("connect stalled");
        let stalled_body = json!({
            "session_id": "stalled_sse",
            "messages": [{"role": "user", "content": "flood stream"}],
            "max_tokens": 10_000,
            "stream": true
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            stalled_body.len(),
            stalled_body
        );
        stalled.write_all(req.as_bytes()).unwrap();
        stalled.flush().unwrap();

        // Wait briefly so both kernel socket buffer and the 256-event channel saturate.
        thread::sleep(Duration::from_millis(80));

        // 2. While `stalled_sse` is backpressured, `/v1/pool/status` AND a fast concurrent client
        // MUST complete promptly without any 5s head-of-line freeze.
        let mut max_status_ms = 0u128;
        for _ in 0..5 {
            let t0 = Instant::now();
            let (st, _) = http_json(addr, "GET", "/v1/pool/status", &[], None);
            assert_eq!(st, 200);
            max_status_ms = max_status_ms.max(t0.elapsed().as_millis());
        }
        assert!(max_status_ms < 50, "stalled SSE froze /v1/pool/status for {max_status_ms} ms!");

        let t_fast = Instant::now();
        let (st_fast, fast_resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "fast_client",
                "messages": [{"role": "user", "content": "quick"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st_fast, 200, "fast client failed: {fast_resp}");
        assert!(t_fast.elapsed() < Duration::from_millis(150), "fast client stalled: {:?}", t_fast.elapsed());

        // 3. Wait past backpressure timeout, then drain the stalled socket: MUST end with explicit error,
        // NEVER `"finish_reason":"stop"`!
        thread::sleep(Duration::from_millis(280));
        stalled.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut raw = String::new();
        let _ = stalled.read_to_string(&mut raw);
        assert!(
            !raw.contains("\"finish_reason\":\"stop\""),
            "backpressure timeout must NEVER format as stop (tail={:?})",
            &raw[raw.len().saturating_sub(400)..]
        );
        assert!(
            raw.contains("stream backpressure timeout"),
            "expected explicit backpressure error event (tail={:?})",
            &raw[raw.len().saturating_sub(400)..]
        );

        server.shutdown();

        // 4. Deterministic direct-actor backpressure test (independent of OS TCP buffer sizing):
        //    fill a 2-slot mpsc channel with an unread receiver and verify <5ms actor latency +
        //    explicit `backpressure_timed_out` flag.
        let mut actor_cfg = test_cfg();
        actor_cfg.stream_backpressure_timeout_ms = 80;
        let actor_backend = Arc::new(SimBackend::new("actor-bp").with_default_reply_tokens(50));
        let (sched, join) = actor::spawn_scheduler_actor(&actor_cfg, actor_backend).expect("spawn");
        let (tx, mut _rx_unread) = tokio::sync::mpsc::channel(2);
        let bp_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        sched
            .submit_generate(GenerateCommand {
                session_id: "bp_direct".into(),
                prompt: "hi".into(),
                prompt_tokens: Some(vec![1, 2, 3]),
                prompt_prefix_keys: None,
                media_attachments: Vec::new(),
                max_tokens: Some(50),
                sampling: SamplingRequest::default(),
                starts_in_think: false,
                stop_sequences: Vec::new(),
                priority: kaze_edge_pool::RequestPriority::Foreground,
                speculative_draft_tokens: 1,
                tool_schemas: ToolParamSchemas::new(),
                suppress_tool_parsing: false,
                tool_call_id_prefix: None,
                parse_output_on_finish: false,
                cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                backpressure_timed_out: Arc::clone(&bp_flag),
                stream_tx: tx,
            })
            .expect("submit bp_direct");

        thread::sleep(Duration::from_millis(15));
        let t_probe = Instant::now();
        let _ = sched.pool_status().expect("pool_status while backpressured");
        assert!(t_probe.elapsed() < Duration::from_millis(5), "actor probe jitter {:?}", t_probe.elapsed());

        thread::sleep(Duration::from_millis(120));
        assert!(bp_flag.load(std::sync::atomic::Ordering::Acquire), "expected backpressure_timed_out == true");
        sched.shutdown();
        join.join().expect("join actor");
    }

    #[test]
    fn prompt_frontend_guarantees_deterministic_backend_drop_on_shutdown() {
        struct DropTrackerBackend {
            inner: SimBackend,
            dropped: Arc<std::sync::atomic::AtomicBool>,
        }
        impl Drop for DropTrackerBackend {
            fn drop(&mut self) {
                self.dropped.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        impl ServeBackend for DropTrackerBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn tokenize(&self, t: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(t)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
        }

        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let backend: Arc<dyn ServeBackend> = Arc::new(DropTrackerBackend {
            inner: SimBackend::new("drop-test").with_default_reply_tokens(2),
            dropped: Arc::clone(&dropped),
        });
        let server = ServeHandle::start(test_cfg(), backend).expect("start");
        let addr = server.local_addr();
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({ "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2 })),
        );
        assert_eq!(st, 200);
        assert!(!dropped.load(std::sync::atomic::Ordering::Acquire));

        server.shutdown();
        assert!(
            dropped.load(std::sync::atomic::Ordering::Acquire),
            "ServeBackend::drop MUST execute deterministically before ServeHandle::shutdown returns"
        );
    }

    #[test]
    fn real_client_eval_endpoints_null_tolerance_anthropic_usage_and_parsers() {
        let chunks = vec![
            "<think>check </tool_call> safely</think>\n".to_string(),
            "<tool_call>\n<function=edit_file>\n<parameter=code>\n404\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n</tool_call>\n".to_string(),
            "<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>".to_string(),
        ];
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_chat_config(ChatConfig {
                    tool_parser: Some(ToolParser::XmlFunction),
                    reasoning_parser: Some(ReasoningParser::ThinkTags),
                    tool_call_end_token: Some("</tool_call>".into()),
                    ..ChatConfig::default()
                })
                .with_reply_chunks(chunks),
        );
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // 1. CORS includes `anthropic-beta`.
        let (st, head, _) = http_request_full(addr, "OPTIONS", "/v1/messages", &[], None);
        assert_eq!(st, 204);
        assert!(head.to_ascii_lowercase().contains("anthropic-beta"), "missing anthropic-beta CORS header: {head}");

        // 2. `GET /v1/models/{id}`.
        let (st, m_ok) = http_json(addr, "GET", &format!("/v1/models/{TEST_MODEL}"), &[], None);
        assert_eq!(st, 200);
        assert_eq!(m_ok["id"], TEST_MODEL);
        let (st, _) = http_json(addr, "GET", "/v1/models/no-such-model", &[], None);
        assert_eq!(st, 404);

        // 3. Explicit JSON `null` fields on OpenAI + parallel multi-tool calls + schema-preserved string params!
        let (st, oai) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [
                    {"role": "developer", "content": "be strict"},
                    {"role": "user", "content": "edit and read"}
                ],
                "max_tokens": null,
                "stream": null,
                "temperature": null,
                "top_p": null,
                "stop": null,
                "presence_penalty": 0.2,
                "frequency_penalty": 0.1,
                "repetition_penalty": 1.05,
                "min_tokens": 1,
                "logprobs": true,
                "top_logprobs": 2,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": { "type": "string" },
                                "flag": { "type": "string" }
                            }
                        }
                    }
                }]
            })),
        );
        assert_eq!(st, 200, "nullable OpenAI payload failed: {oai}");
        assert_eq!(oai["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(oai["choices"][0]["message"]["reasoning_content"], "check </tool_call> safely");
        let calls = oai["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2, "parallel multi-tool calls must not truncate after tool #1: {calls:?}");
        let args0: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args0["code"], json!("404"), "schema string param must remain JSON string");
        assert_eq!(args0["flag"], json!("true"), "schema string param must remain JSON string");
        assert!(oai["choices"][0]["logprobs"]["content"].is_array());

        // 4. `tool_choice: "none"` suppresses tool parsing.
        let (st, no_tools) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [{"role": "user", "content": "plain text"}],
                "tool_choice": "none",
                "tools": [{"type": "function", "function": {"name": "edit_file"}}],
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(no_tools["choices"][0]["finish_reason"], "stop");
        assert!(no_tools["choices"][0]["message"].get("tool_calls").is_none());

        // 5. Validation rejections -> HTTP 400.
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({ "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0 })),
        );
        assert_eq!(st, 400);
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({ "messages": [{"role": "user", "content": "hi"}], "n": 2 })),
        );
        assert_eq!(st, 400);
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": { "type": "json_schema", "json_schema": { "name": "x" } }
            })),
        );
        assert_eq!(st, 400);
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({ "messages": [{"role": "user", "content": "hi"}], "tool_choice": "required" })),
        );
        assert_eq!(st, 400);

        // 6. Anthropic omitted/`null` `max_tokens` -> 400, `/v1/messages/count_tokens`,
        // Anthropic 404 envelope on `/v1/messages/*`, additive usage, & thinking signature!
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({ "messages": [{"role": "user", "content": "hi"}] })),
        );
        assert_eq!(st, 400);

        let (st, ct) = http_json(
            addr,
            "POST",
            "/v1/messages/count_tokens",
            &[],
            Some(json!({ "system": "sys", "messages": [{"role": "user", "content": "[tokens:42] count me"}] })),
        );
        assert_eq!(st, 200, "count_tokens failed: {ct}");
        assert!(ct["input_tokens"].as_u64().unwrap() >= 42);

        let (st, anth_404) = http_json(addr, "POST", "/v1/messages/unknown_subroute", &[], Some(json!({})));
        assert_eq!(st, 404);
        assert_eq!(anth_404["type"], "error");
        assert_eq!(anth_404["error"]["type"], "not_found_error");

        // Warm Turn 1 + Turn 2 on Anthropic to verify `input_tokens + cache_read_input_tokens == prompt_tokens`.
        let (st, a1) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "anth_cache_1",
                "messages": [{"role": "user", "content": "[prefix:64] [tokens:10] turn 1"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(a1["content"][0]["type"], "thinking");
        assert!(a1["content"][0].get("signature").is_some(), "Anthropic thinking block must include signature");

        let (st, a2) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "anth_cache_2",
                "messages": [{"role": "user", "content": "[prefix:64] [tokens:12] turn 2"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        let in_tok = a2["usage"]["input_tokens"].as_u64().unwrap();
        let cache_create = a2["usage"]["cache_creation_input_tokens"].as_u64().unwrap();
        let cache_read = a2["usage"]["cache_read_input_tokens"].as_u64().unwrap();
        assert_eq!(cache_create, 0);
        assert_eq!(cache_read, 64);
        assert_eq!(in_tok + cache_read, 76, "Anthropic input_tokens must be strictly non-cached");

        // Anthropic SSE verifies `signature_delta` and additive usage in `message_start`.
        let (st, a_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(
                &json!({
                    "session_id": "anth_cache_3",
                    "messages": [{"role": "user", "content": "[prefix:64] [tokens:12] turn 3"}],
                    "max_tokens": 16,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(a_sse.contains("\"type\":\"signature_delta\""), "missing signature_delta: {a_sse}");
        assert!(a_sse.contains("\"cache_creation_input_tokens\":0"), "missing cache_creation_input_tokens: {a_sse}");
        assert!(a_sse.contains("\"input_tokens\":12"), "SSE message_start input_tokens must subtract cached: {a_sse}");

        // 7. `POST /v1/completions` (JSON + echo + logprobs + SSE).
        let (st, cmpl) = http_json(
            addr,
            "POST",
            "/v1/completions",
            &[],
            Some(json!({
                "prompt": "The answer is ",
                "max_tokens": 3,
                "echo": true,
                "logprobs": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 200, "completions failed: {cmpl}");
        assert_eq!(cmpl["object"], "text_completion");
        assert!(cmpl["choices"][0]["text"].as_str().unwrap().starts_with("The answer is "));
        assert!(cmpl["choices"][0]["logprobs"]["tokens"].is_array());
        assert!(cmpl["choices"][0]["logprobs"]["top_logprobs"].is_array());

        let (st, cmpl_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/completions",
            &[],
            Some(
                &json!({
                    "prompt": "Stream ",
                    "max_tokens": 2,
                    "echo": true,
                    "stream": true,
                    "stream_options": { "include_usage": true }
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(cmpl_sse.contains("\"object\":\"text_completion\""));
        assert!(cmpl_sse.contains("data: [DONE]\n\n"));

        server.shutdown();
    }

    #[test]
    fn unknown_total_experts_preserves_base_frac_and_keeps_concurrency_gate_active() {
        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 8;
        let backend = Arc::new(
            SimBackend::new("omitted-max-bytes").with_total_experts_bytes_opt(None).with_base_frac_q16(12_345),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        let (st, status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(st, 200);
        assert!(status["vram_vmm"]["expert_residency_ratio"].is_null());
        assert_eq!(status["b_max_offload_unrelated"], 1, "unknown residency must keep MoE ConcurrencyGate active");

        let trace = backend.trace_snapshot();
        assert_eq!(trace.offload_policies[0], (12_345, 0), "unknown residency must preserve calibrated base_frac_q16");

        server.shutdown();
    }

    #[test]
    fn delta_tokenization_cache_and_shared_prefix_reuse_without_history_clamp() {
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTok;
        use tokenizers::{AddedToken, Tokenizer};

        // Build a pure-CPU ByteLevel BPE tokenizer with isolated ChatML special tokens.
        let mut bs: Vec<u8> = Vec::new();
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut vocab = tokenizers::models::bpe::Vocab::default();
        for (idx, &cp) in cs.iter().enumerate() {
            vocab.insert(char::from_u32(cp).unwrap().to_string(), idx as u32);
        }
        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().expect("bpe");
        let mut inner = Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(ByteLevelPreTok::new(false, true, false)));
        inner.with_decoder(Some(ByteLevelDecoder::new(false, true, false)));
        inner.add_special_tokens(&[AddedToken::from("<|im_start|>", true), AddedToken::from("<|im_end|>", true)]);
        let tok = Arc::new(EdgeTokenizer::from_inner(inner));

        // 1. Direct exactness test for `encode_incremental` anchored on verified special tokens.
        let p1 = "<|im_start|>system\nShared repo context repeated many times!<|im_end|>\n<|im_start|>user\nTurn 1 question<|im_end|>\n<|im_start|>assistant\n";
        let p2 = "<|im_start|>system\nShared repo context repeated many times!<|im_end|>\n<|im_start|>user\nTurn 1 question<|im_end|>\n<|im_start|>assistant\nTurn 1 answer<|im_end|>\n<|im_start|>user\nTurn 2 question<|im_end|>\n<|im_start|>assistant\n";
        let (ids1, bounds1) = tok.encode_with_boundaries(p1).expect("encode p1");
        assert!(!bounds1.is_empty());
        let (ids2_inc, _bounds2) = tok.encode_incremental(p2, p1, &ids1, &bounds1).expect("incremental p2");
        let ids2_full = tok.encode(p2, false).expect("full p2");
        assert_eq!(ids2_inc, ids2_full, "delta tokenization must be 100% bit-identical to full encode");

        // 2. End-to-end HTTP test proving `[system, user(long shared prefix + distinct tail)]`
        // reuses the shared prefix inside `user` (NOT clamped to end of `system`)!
        let backend = Arc::new(
            SimBackend::new("delta-cache-test")
                .with_edge_tokenizer(Arc::clone(&tok))
                .with_chat_renderer(Arc::new(ChatRenderer::fallback_chatml()))
                .with_default_reply_tokens(2),
        );
        let server = ServeHandle::start(test_cfg(), backend).expect("start");
        let addr = server.local_addr();

        let shared_repo = "fn shared_code() { let x = 42; }\n".repeat(40);
        let (st1, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "shared_u1",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": format!("{shared_repo}Question A")}
                ],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st1, 200);

        let (st2, r2) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "shared_u2",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": format!("{shared_repo}Question B")}
                ],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st2, 200);
        let cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        let prompt_toks = r2["usage"]["prompt_tokens"].as_u64().unwrap();
        // Shared repo is ~1320 bytes/tokens; system alone is ~15 tokens -> cached MUST be > 1000!
        assert!(
            cached > 1000 && cached < prompt_toks,
            "shared prefix inside user message must be reused (got cached={cached}, prompt={prompt_toks})"
        );

        server.shutdown();
    }

    #[test]
    fn async_nvme_spill_does_not_block_active_decode_and_background_prefill_progresses() {
        struct SlowSpillBackend {
            inner: SimBackend,
            spill_delay: Duration,
            spill_entered: Arc<std::sync::atomic::AtomicBool>,
        }
        impl ServeBackend for SlowSpillBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn tokenize(&self, t: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(t)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.spill_entered.store(true, std::sync::atomic::Ordering::Release);
                thread::sleep(self.spill_delay);
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
        }

        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 8;
        cfg.lifecycle_config.dram_budget_bytes = 200 * MIB;
        cfg.lifecycle_config.gdn_bytes_per_seq = 128 * MIB;
        cfg.lifecycle_config.bytes_per_kv_token = 4096;
        cfg.prefill_slicer_config.background_decode_budget_steps = 2;

        let spill_entered = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let backend = Arc::new(SlowSpillBackend {
            inner: SimBackend::new("async-spill-test").with_total_experts_bytes(16 * GIB).with_default_reply_tokens(3),
            spill_delay: Duration::from_millis(250),
            spill_entered: Arc::clone(&spill_entered),
        });
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        // Trigger a SpillToNvme (250 ms slow NVMe write) on `long_spill`.
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "long_spill",
                "messages": [{"role": "user", "content": "[tokens:32768] spill me"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 200);

        // Immediately run a fast decode request WHILE the 250 ms NVMe spill runs on `kaze-edge-io`:
        // MUST complete in < 100 ms (proving SpillToNvme does not freeze the actor thread)!
        let t0 = Instant::now();
        let (st_fast, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Priority", "background")],
            Some(json!({
                "session_id": "fast_during_spill",
                "messages": [{"role": "user", "content": "[tokens:64] quick"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st_fast, 200);
        assert!(
            t0.elapsed() < Duration::from_millis(120),
            "SpillToNvme blocked active request for {:?}!",
            t0.elapsed()
        );

        server.shutdown();
        assert!(spill_entered.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn zero_token_eos_emits_role_assistant_and_ignore_eos_runs_to_max_tokens() {
        // 1. 0-token OpenAI SSE EOS emits `"role": "assistant"`.
        let empty_backend = Arc::new(SimBackend::new("zero-tok-eos").with_reply_chunks(vec![String::new()]));
        let server = ServeHandle::start(test_cfg(), empty_backend).expect("start");
        let addr = server.local_addr();

        let (st, sse) = http_request_raw(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(sse.contains("\"role\":\"assistant\""), "0-token SSE must emit role assistant: {sse}");
        server.shutdown();

        // 2. `ignore_eos: true` continues past backend default reply length up to `max_tokens`.
        let eos_backend = Arc::new(SimBackend::new("ignore-eos-test").with_default_reply_tokens(2));
        let server2 = ServeHandle::start(test_cfg(), eos_backend).expect("start2");
        let addr2 = server2.local_addr();

        let (st, resp) = http_json(
            addr2,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [{"role": "user", "content": "keep going"}],
                "max_tokens": 5,
                "ignore_eos": true,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(resp["usage"]["completion_tokens"], 5);
        assert_eq!(resp["choices"][0]["finish_reason"], "length");
        server2.shutdown();
    }

    #[test]
    fn abandoned_kv_warm_expires_and_preempts_under_pressure() {
        let mut cfg = test_cfg();
        // Tight VRAM: 4.5 GiB total, 4 GiB expert_min -> max KV+GDN = 512 MiB (fits 1 session at 320 MiB).
        cfg.vmm_config.total_vmm_bytes = 4 * GIB + 512 * MIB;
        cfg.vmm_config.chunk_bytes = 64 * MIB;
        cfg.vmm_config.expert_cache_min_bytes = 4 * GIB;
        cfg.vmm_config.expert_cache_max_bytes = Some(4 * GIB + 512 * MIB);
        cfg.lifecycle_config.gdn_bytes_per_seq = 128 * MIB;
        cfg.lifecycle_config.bytes_per_kv_token = 4096;
        cfg.lifecycle_config.warming_ttl_ms = 60;
        cfg.tick_interval_ms = 10;

        let backend = Arc::new(SimBackend::new("warm-ttl-test").with_default_reply_tokens(2));
        let server = ServeHandle::start(cfg, backend).expect("start");
        let addr = server.local_addr();

        // 1. Session A finishes Stop -> DramCold.
        let (st, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "warm_a",
                "messages": [{"role": "user", "content": "[tokens:4096] session A"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st, 200);

        // 2. Abandoned `/v1/kv/warm` pins VRAM briefly, then auto-expires via `on_tick`!
        let (st, _) = http_json(addr, "POST", "/v1/kv/warm", &[], Some(json!({ "session_id": "warm_a" })));
        assert_eq!(st, 200);
        thread::sleep(Duration::from_millis(120));
        let (_, status_after_ttl) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let sa = status_after_ttl["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "warm_a").unwrap();
        assert_eq!(sa["state"]["kind"], "dram_cold", "abandoned Warming session must auto-expire to DramCold");
        assert_eq!(status_after_ttl["vram_vmm"]["expert_cache_bytes"], 4 * GIB + 512 * MIB);

        // 3. Re-warm A, then immediately submit Session B under tight VRAM: MUST preempt Warming (200, NOT 409)!
        let (st, _) = http_json(addr, "POST", "/v1/kv/warm", &[], Some(json!({ "session_id": "warm_a" })));
        assert_eq!(st, 200);
        let (st_b, resp_b) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "active_b",
                "messages": [{"role": "user", "content": "[tokens:4096] session B preempts warming"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st_b, 200, "active request must preempt abandoned Warming instead of 409: {resp_b}");

        server.shutdown();
    }

    #[test]
    fn background_prefill_makes_progress_under_foreground_decode_and_slicer_clamps_to_protocol() {
        // 1. Verify `ServeConfig::from_protocol_with_machine` clamps `PrefillSlicerConfig` to `proto.total_tokens.max`.
        let sha = "1".repeat(64);
        let manifest_json = serde_json::json!({
            "schema_version": "edge-1",
            "model": "clamp-slicer-test",
            "constants": { "VOCAB": 128 },
            "vars": {
                "t": { "role": "total_tokens", "max": 512, "graph_mode": "dynamic" },
                "b": { "role": "num_seqs", "max": 1, "graph_mode": "bucket", "buckets": [1] },
                "ctx": { "role": "max_context", "max": 4096, "graph_mode": "bucket", "buckets": [4096] }
            },
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 }
            },
            "states": {
                "kv_cache": { "kind": "paged_tokens", "arena": "elastic", "bytes_per_token": 1024, "page_tokens": 16, "initial_pages": 16 }
            },
            "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "fill": "input_tokens", "dtype": "i32", "shape": ["t"] },
                "in_pos": { "arena": "vram", "kind": "input", "fill": "position", "dtype": "i32", "shape": ["t"] },
                "in_seqlens": { "arena": "vram", "kind": "input", "fill": "seq_len", "dtype": "i32", "shape": ["b"] },
                "out_logits": { "arena": "vram", "kind": "output", "fill": "logits", "dtype": "f32", "shape": ["t", "VOCAB"] }
            },
            "modules": { "m0": { "target": "cubin", "source": "m0.cubin", "sha256": sha } },
            "ops": {
                "op0": {
                    "params": ["in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "inout state", "u32"],
                    "impl": { "launches": [{ "module": "m0", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
                }
            },
            "programs": {
                "forward": {
                    "calls": [{
                        "op": "op0",
                        "args": [
                            { "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_seqlens" },
                            { "buf": "out_logits" }, { "state": "kv_cache" }, { "var": "ctx" }
                        ]
                    }]
                }
            }
        });
        let verified = kaze_edge_manifest::Verified::from_json_str(&manifest_json.to_string(), None).unwrap();
        let proto = kaze_edge_manifest::Protocol::check(&verified).unwrap();
        let derived =
            ServeConfig::from_protocol_with_machine(&proto, None, "127.0.0.1".into(), 0, 256 * MIB, 2 * MIB, 0);
        assert!(derived.prefill_slicer_config.max_chunk_tokens <= 512);
        assert!(derived.prefill_slicer_config.min_chunk_tokens <= 512);

        // 2. Verify `RequestPriority::Background` prefill progresses during active `Foreground` decode!
        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 4;
        cfg.prefill_slicer_config.min_chunk_tokens = 256;
        cfg.prefill_slicer_config.max_chunk_tokens = 512;
        cfg.prefill_slicer_config.background_decode_budget_steps = 3;

        let backend = Arc::new(
            SimBackend::new("bg-progress")
                .with_total_experts_bytes(16 * GIB)
                .with_delays(Duration::from_millis(2), Duration::from_millis(4))
                .with_default_reply_tokens(20),
        );
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        let h_fg = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("X-Priority", "foreground")],
                Some(json!({
                    "session_id": "fg_decode",
                    "messages": [{"role": "user", "content": "long foreground"}],
                    "max_tokens": 20,
                    "stream": false
                })),
            )
        });
        thread::sleep(Duration::from_millis(10));
        let h_bg = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("X-Priority", "background")],
                Some(json!({
                    "session_id": "bg_prefill",
                    "messages": [{"role": "user", "content": "[tokens:1024] background index"}],
                    "max_tokens": 2,
                    "stream": false
                })),
            )
        });

        assert_eq!(h_fg.join().unwrap().0, 200);
        assert_eq!(h_bg.join().unwrap().0, 200);

        // Confirm at least one `bg_prefill` chunk executed BEFORE `fg_decode`'s final decode step!
        let trace = backend.trace_snapshot();
        let last_fg_decode =
            trace.timeline.iter().rposition(|(k, sid, _, _)| k == "decode" && sid == "fg_decode").unwrap();
        let first_bg_prefill =
            trace.timeline.iter().position(|(k, sid, _, _)| k == "prefill" && sid == "bg_prefill").unwrap();
        assert!(
            first_bg_prefill < last_fg_decode,
            "background prefill must make bounded progress during foreground decode (first_bg={first_bg_prefill}, last_fg={last_fg_decode})"
        );

        server.shutdown();
    }

    #[test]
    fn speculative_truncation_passes_exact_discarded_tokens_and_anthropic_streams_tool_deltas() {
        // 1. Speculative burst of 4 tokens cut by stop_sequence after 2 -> discarded_tokens == 2!
        struct FourBurstBackend {
            inner: SimBackend,
            discarded: Mutex<Vec<(String, usize)>>,
        }
        impl ServeBackend for FourBurstBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn default_speculative_draft_tokens(&self) -> usize {
                4
            }
            fn tokenize(&self, t: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(t)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
            fn decode_step_batch(
                &self,
                _sid: &str,
                _step: usize,
                _max_t: usize,
                _s: SamplingRequest,
                _spec: usize,
            ) -> Result<Vec<DecodeStepOutput>, ServeError> {
                Ok(vec![
                    DecodeStepOutput { token_id: 201, text: "keep1 ".into(), finish_reason: None, logprob: None },
                    DecodeStepOutput { token_id: 202, text: "HALT".into(), finish_reason: None, logprob: None },
                    DecodeStepOutput { token_id: 203, text: "drop1".into(), finish_reason: None, logprob: None },
                    DecodeStepOutput { token_id: 204, text: "drop2".into(), finish_reason: None, logprob: None },
                ])
            }
            fn on_generation_truncated(&self, session_id: &str, discarded_tokens: usize) {
                self.discarded.lock().expect("discarded").push((session_id.to_string(), discarded_tokens));
            }
        }

        let backend =
            Arc::new(FourBurstBackend { inner: SimBackend::new("spec-trunc-math"), discarded: Mutex::new(Vec::new()) });
        let server = ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start");
        let addr = server.local_addr();

        let (st, resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "spec_trunc",
                "messages": [{"role": "user", "content": "[tokens:1000] spec"}],
                "max_tokens": 16,
                "stop": ["HALT"],
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(resp["choices"][0]["message"]["content"], "keep1 ");
        assert_eq!(
            *backend.discarded.lock().expect("discarded"),
            vec![("spec_trunc".to_string(), 2)],
            "4-token burst stopped at token 2 MUST report discarded_tokens = 2 (NOT consumed = 2 for 1-token stop!)"
        );
        server.shutdown();

        // 2. Anthropic SSE streams multiple incremental `input_json_delta` events BEFORE `</tool_call>`!
        let chunks = vec![
            "<tool_call>\n<function=write_file>\n<parameter=content>\n".to_string(),
            "line one of code\n".to_string(),
            "line two of code\n".to_string(),
            "</parameter>\n</function>\n</tool_call>".to_string(),
        ];
        let stream_backend = Arc::new(
            SimBackend::new("anth-inc-tool")
                .with_chat_config(ChatConfig {
                    tool_parser: Some(ToolParser::XmlFunction),
                    reasoning_parser: Some(ReasoningParser::None),
                    ..ChatConfig::default()
                })
                .with_reply_chunks(chunks),
        );
        let server2 = ServeHandle::start(test_cfg(), stream_backend).expect("start2");
        let addr2 = server2.local_addr();
        let (st, sse) = http_request_raw(
            addr2,
            "POST",
            "/v1/messages",
            &[],
            Some(
                &json!({
                    "messages": [{"role": "user", "content": "write code"}],
                    "max_tokens": 16,
                    "tools": [{
                        "name": "write_file",
                        "input_schema": {
                            "type": "object",
                            "properties": { "content": { "type": "string" } }
                        }
                    }],
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        let input_delta_count = sse.matches("\"type\":\"input_json_delta\"").count();
        assert!(
            input_delta_count >= 3,
            "expected multiple incremental input_json_delta events, got {input_delta_count}:\n{sse}"
        );
        server2.shutdown();
    }

    #[test]
    fn http_declarative_custom_delimiters_and_json_array_non_stream_and_sse() {
        // 1. Custom `<reasoning>`/`</reasoning>` + `[TOOL_CALLS]`/`[/TOOL_CALLS]` + `ToolParser::JsonArray`
        //    with a Jinja2 chat template ending in `<reasoning>\n` (verifying `prompt_ends_with_open_reasoning`).
        let chunks = vec![
            "plan multi call".to_string(),
            "</reasoning>\nRunning two tools.\n[TOOL_".to_string(),
            "CALLS][{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}},".to_string(),
            "{\"name\":\"stat\",\"arguments\":{\"path\":\"b.rs\"}}][/TOOL_CALLS]".to_string(),
        ];
        let custom_cfg = ChatConfig {
            tool_parser: Some(ToolParser::JsonArray),
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            reasoning_open: Some("<reasoning>".into()),
            reasoning_close: Some("</reasoning>".into()),
            tool_open: Some("[TOOL_CALLS]".into()),
            tool_close: Some("[/TOOL_CALLS]".into()),
            ..ChatConfig::default()
        };
        let custom_tmpl = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:\n<reasoning>\n{% endif %}";
        let renderer = Arc::new(ChatRenderer::from_template(custom_tmpl, None, None).expect("compile template"));
        let backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_chat_config(custom_cfg)
                .with_chat_renderer(renderer)
                .with_reply_chunks(chunks),
        );
        let server =
            ServeHandle::start(test_cfg(), Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start custom server");
        let addr = server.local_addr();

        // OpenAI JSON (non-streaming)
        let (st, oai) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "custom_oai_json",
                "messages": [{"role": "user", "content": "inspect a.rs and b.rs"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(oai["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(oai["choices"][0]["message"]["reasoning_content"], "plan multi call");
        assert_eq!(oai["choices"][0]["message"]["content"], "Running two tools.");
        let tcs = oai["choices"][0]["message"]["tool_calls"].as_array().expect("tool_calls array");
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["function"]["name"], "read_file");
        assert_eq!(tcs[0]["function"]["arguments"], r#"{"path":"a.rs"}"#);
        assert_eq!(tcs[1]["function"]["name"], "stat");
        assert_eq!(tcs[1]["function"]["arguments"], r#"{"path":"b.rs"}"#);

        // OpenAI SSE (streaming) — MUST emit distinct sequential tool indices 0 and 1!
        let (st, oai_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(
                &json!({
                    "session_id": "custom_oai_sse",
                    "messages": [{"role": "user", "content": "inspect a.rs and b.rs"}],
                    "max_tokens": 16,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(oai_sse.contains("\"reasoning_content\":\"plan multi call\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"content\":\"Running two tools.\\n\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"index\":0"), "missing tool index 0 in sse={oai_sse}");
        assert!(oai_sse.contains("\"index\":1"), "missing tool index 1 in sse={oai_sse}");
        assert!(oai_sse.contains("\"name\":\"read_file\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"name\":\"stat\""), "sse={oai_sse}");
        assert!(oai_sse.contains("\"finish_reason\":\"tool_calls\""), "sse={oai_sse}");

        // Anthropic JSON (non-streaming)
        let (st, anth) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "custom_anth_json",
                "messages": [{"role": "user", "content": "inspect a.rs and b.rs"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(anth["stop_reason"], "tool_use");
        assert_eq!(anth["content"][0]["type"], "thinking");
        assert_eq!(anth["content"][0]["thinking"], "plan multi call");
        assert_eq!(anth["content"][1]["type"], "text");
        assert_eq!(anth["content"][1]["text"], "Running two tools.");
        assert_eq!(anth["content"][2]["type"], "tool_use");
        assert_eq!(anth["content"][2]["name"], "read_file");
        assert_eq!(anth["content"][3]["type"], "tool_use");
        assert_eq!(anth["content"][3]["name"], "stat");

        // Anthropic SSE (streaming)
        let (st, anth_sse) = http_request_raw(
            addr,
            "POST",
            "/v1/messages",
            &[],
            Some(
                &json!({
                    "session_id": "custom_anth_sse",
                    "messages": [{"role": "user", "content": "inspect a.rs and b.rs"}],
                    "max_tokens": 16,
                    "stream": true
                })
                .to_string(),
            ),
        );
        assert_eq!(st, 200);
        assert!(anth_sse.contains("\"type\":\"thinking_delta\""), "anth_sse={anth_sse}");
        assert_eq!(anth_sse.matches("\"type\":\"tool_use\"").count(), 2, "anth_sse={anth_sse}");
        assert!(anth_sse.contains("\"stop_reason\":\"tool_use\""), "anth_sse={anth_sse}");
        server.shutdown();

        // 2. Raw bracketed JSON array (no delimiters in output)
        let raw_chunks =
            vec!["Checking now.\n[{\"name\":\"ping\",\"arguments\":{\"host\":\"127.0.0.1\"}}]".to_string()];
        let raw_backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_chat_config(ChatConfig {
                    tool_parser: Some(ToolParser::JsonArray),
                    reasoning_parser: Some(ReasoningParser::None),
                    ..ChatConfig::default()
                })
                .with_reply_chunks(raw_chunks),
        );
        let server2 = ServeHandle::start(test_cfg(), raw_backend).expect("start raw json array server");
        let addr2 = server2.local_addr();
        let (st, raw_oai) = http_json(
            addr2,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 8,
                "stream": false
            })),
        );
        assert_eq!(st, 200);
        assert_eq!(raw_oai["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(raw_oai["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "ping");
        server2.shutdown();
    }

    #[test]
    fn http_batched_b4_multi_slot_decode_shared_cow_prefix_and_distinct_sampling() {
        struct SynchronizedMultiSlotBackend {
            inner: SimBackend,
            gate_session: String,
            entered_prefill: Arc<std::sync::Barrier>,
            release_prefill: Arc<std::sync::Barrier>,
            gated_once: std::sync::atomic::AtomicBool,
            bound_core: std::sync::Mutex<std::collections::BTreeSet<String>>,
            b4_gate: Arc<(std::sync::Mutex<(bool, bool)>, std::sync::Condvar)>,
            gated_b4_once: std::sync::atomic::AtomicBool,
        }

        impl ServeBackend for SynchronizedMultiSlotBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                self.inner.capabilities()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, token_id: u32) -> String {
                self.inner.detokenize(token_id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn demote_session_to_dram_with_binding(
                &self,
                sid: &str,
                k: u64,
                g: u64,
                wt: bool,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram_with_binding(sid, k, g, wt, binding)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn promote_session_to_vram_with_binding(
                &self,
                sid: &str,
                k: u64,
                g: u64,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram_with_binding(sid, k, g, binding)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn bind_session_physical(
                &self,
                sid: &str,
                binding: &kaze_edge_pool::SessionPhysicalBinding,
                cow_copies: &[(u32, u32)],
            ) -> Result<(), ServeError> {
                if matches!(sid, "b4_s1" | "b4_s2" | "b4_s3" | "b4_s4") {
                    self.bound_core.lock().unwrap().insert(sid.to_string());
                }
                self.inner.bind_session_physical(sid, binding, cow_copies)
            }
            fn apply_kv_compaction(&self, moves: &[(u32, u32)]) -> Result<(), ServeError> {
                self.inner.apply_kv_compaction(moves)
            }
            fn apply_slot_compaction(&self, moves: &[(String, u32, u32)]) -> Result<(), ServeError> {
                self.inner.apply_slot_compaction(moves)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                if sid == self.gate_session && !self.gated_once.swap(true, std::sync::atomic::Ordering::AcqRel) {
                    self.entered_prefill.wait();
                    self.release_prefill.wait();
                }
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
            fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
                if items.len() < 4 && self.bound_core.lock().unwrap().len() < 4 {
                    // Give concurrent HTTP clients `b4_s2..b4_s4` headroom to arrive before `b4_s1` completes.
                    thread::sleep(Duration::from_millis(80));
                }
                let res = self.inner.decode_batch(items);
                if items.len() == 4 && !self.gated_b4_once.swap(true, std::sync::atomic::Ordering::AcqRel) {
                    let (lock, cvar) = &*self.b4_gate;
                    let mut state = lock.lock().unwrap();
                    state.0 = true;
                    cvar.notify_all();
                    let deadline = std::time::Instant::now() + Duration::from_secs(5);
                    while !state.1 {
                        let rem = deadline.saturating_duration_since(std::time::Instant::now());
                        if rem.is_zero() {
                            break;
                        }
                        let (guard, timeout) = cvar.wait_timeout(state, rem).unwrap();
                        state = guard;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                }
                res
            }
        }

        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 4;
        cfg.lifecycle_config.max_resident_slots = 4;
        cfg.lifecycle_config.page_tokens = 16;
        cfg.lifecycle_config.bytes_per_kv_token = 4096;
        cfg.lifecycle_config.gdn_bytes_per_seq = 64 * MIB;
        cfg.gate_config.hard_max_batch = 4;

        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let b4_gate = Arc::new((std::sync::Mutex::new((false, false)), std::sync::Condvar::new()));
        let backend = Arc::new(SynchronizedMultiSlotBackend {
            // 4 GiB total experts fits 100% inside 16 GiB VMM -> full B=4 unlock!
            inner: SimBackend::new(TEST_MODEL)
                .with_total_experts_bytes(4 * GIB)
                .with_default_reply_tokens(8)
                .with_capabilities(BackendCapabilities {
                    max_resident_slots: 4,
                    supports_batched_decode: true,
                    supports_device_state_demote: true,
                    supports_vision: false,
                }),
            gate_session: "b4_s1".to_string(),
            entered_prefill: Arc::clone(&entered),
            release_prefill: Arc::clone(&release),
            gated_once: std::sync::atomic::AtomicBool::new(false),
            bound_core: std::sync::Mutex::new(std::collections::BTreeSet::new()),
            b4_gate: Arc::clone(&b4_gate),
            gated_b4_once: std::sync::atomic::AtomicBool::new(false),
        });
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start b4 server");
        let addr = server.local_addr();

        // 0. Seed a shared 64-token (4-page) prefix in VRAM pinned via ToolCalls so all 4
        //    concurrent subagents immediately share the exact same 4 physical CoW prefix pages!
        let (st_seed, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "seed_prefix",
                "messages": [{"role": "user", "content": "[prefix:64] [tokens:1] [tool_call]"}],
                "max_tokens": 1,
                "stream": false
            })),
        );
        assert_eq!(st_seed, 200);

        // 1. Launch b4_s1 (pauses inside prefill_chunk so b4_s2..b4_s5 arrive before decode begins).
        let h1 = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "b4_s1",
                    "messages": [{"role": "user", "content": "[prefix:64] [tokens:16] branch_1"}],
                    "max_tokens": 8,
                    "temperature": 0.1,
                    "seed": 101,
                    "stream": false
                })),
            )
        });
        entered.wait();

        // 2. Deterministically admit b4_s2, b4_s3, b4_s4 into slots 2..4 BEFORE spawning overflow b4_s5.
        let core_specs = [
            ("b4_s2", 0.2f32, 102i64, 8usize, "branch_2"),
            ("b4_s3", 0.3f32, 103i64, 8usize, "branch_3"),
            ("b4_s4", 0.4f32, 104i64, 8usize, "branch_4"),
        ];
        let mut handles = vec![h1];
        for (sid, temp, seed, max_t, branch) in core_specs {
            let sid_s = sid.to_string();
            let branch_s = branch.to_string();
            handles.push(thread::spawn(move || {
                http_json(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    &[],
                    Some(json!({
                        "session_id": sid_s,
                        "messages": [{"role": "user", "content": format!("[prefix:64] [tokens:16] {branch_s}")}],
                        "max_tokens": max_t,
                        "temperature": temp,
                        "seed": seed,
                        "stream": false
                    })),
                )
            }));
        }
        // Give the HTTP worker tasks a brief moment to enqueue b4_s2..b4_s4 into the actor channel.
        thread::sleep(Duration::from_millis(50));
        release.wait();

        // Wait until all 4 resident slots (b4_s1..b4_s4) are active and have executed their first
        // B=4 decode_batch step, THEN submit overflow request b4_s5 into the waiting_queue!
        {
            let (lock, cvar) = &*b4_gate;
            let mut state = lock.lock().unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !state.0 {
                let rem = deadline.saturating_duration_since(std::time::Instant::now());
                assert!(!rem.is_zero(), "timed out waiting for b4_s1..b4_s4 to reach B=4 decode_batch");
                let (guard, timeout) = cvar.wait_timeout(state, rem).unwrap();
                state = guard;
                assert!(!timeout.timed_out(), "timed out waiting for b4_s1..b4_s4 to reach B=4 decode_batch");
            }
        }
        handles.push(thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "b4_s5",
                    "messages": [{"role": "user", "content": "[prefix:64] [tokens:16] branch_5"}],
                    "max_tokens": 2,
                    "temperature": 0.5f32,
                    "seed": 105i64,
                    "stream": false
                })),
            )
        }));
        thread::sleep(Duration::from_millis(30));
        {
            let (lock, cvar) = &*b4_gate;
            let mut state = lock.lock().unwrap();
            state.1 = true;
            cvar.notify_all();
        }

        let mut total_completion_tokens = 0usize;
        for h in handles {
            let (st, resp) = h.join().expect("thread join");
            assert_eq!(st, 200, "unexpected error response: {resp}");
            total_completion_tokens += resp["usage"]["completion_tokens"].as_u64().unwrap() as usize;
        }
        assert_eq!(total_completion_tokens, 8 * 4 + 2);

        let (st_ps, pool_status) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        assert_eq!(st_ps, 200);
        let decode_steps_executed = pool_status["stats"]["decode_steps_executed"].as_u64().unwrap() as usize;

        let trace = backend.inner.trace_snapshot();
        let b4_calls: Vec<&Vec<BatchDecodeItem>> =
            trace.batch_decodes.iter().filter(|batch| batch.len() == 4).collect();
        assert!(
            !b4_calls.is_empty(),
            "expected true B=4 decode_batch invocations; got batch sizes: {:?}",
            trace.batch_decodes.iter().map(Vec::len).collect::<Vec<_>>()
        );
        // Each B=4 batch increments `decode_steps_executed` ONCE for 4 tokens!
        assert!(
            decode_steps_executed < total_completion_tokens,
            "decode_steps_executed ({decode_steps_executed}) must be strictly less than total tokens ({total_completion_tokens})"
        );

        let sample_batch = b4_calls[0];
        let slots: std::collections::BTreeSet<u32> = sample_batch.iter().filter_map(|i| i.slot_id).collect();
        assert_eq!(
            slots,
            [1u32, 2, 3, 4].into_iter().collect(),
            "B=4 batch must hold distinct 1-based slots 1..=4 (never slot 0): {sample_batch:?}"
        );

        // Verify shared CoW prefix pages (first 4 pages identical across all 4 sequences) + distinct suffix pages!
        let prefix_pages = &sample_batch[0].page_table[..4];
        let mut suffix_pages = std::collections::BTreeSet::new();
        let mut temps_and_seeds = std::collections::BTreeMap::new();
        for item in sample_batch {
            assert!(item.page_table.len() >= 5, "expected prefix + suffix pages: {:?}", item.page_table);
            assert_eq!(
                &item.page_table[..4],
                prefix_pages,
                "all 4 sessions must share identical CoW physical prefix pages"
            );
            assert!(suffix_pages.insert(item.page_table[4]), "suffix pages must be distinct across active sessions");
            temps_and_seeds.insert(
                item.session_id.clone(),
                ((item.sampling.temperature * 10.0).round() as i32, item.sampling.seed),
            );
        }
        assert_eq!(temps_and_seeds.get("b4_s1"), Some(&(1, Some(101))));
        assert_eq!(temps_and_seeds.get("b4_s2"), Some(&(2, Some(102))));
        assert_eq!(temps_and_seeds.get("b4_s3"), Some(&(3, Some(103))));
        assert_eq!(temps_and_seeds.get("b4_s4"), Some(&(4, Some(104))));

        server.shutdown();
    }

    #[test]
    fn http_per_session_demote_promote_with_exact_binding_while_other_slots_decode() {
        struct GateFirstPrefillBackend {
            inner: SimBackend,
            entered: Arc<std::sync::Barrier>,
            release: Arc<std::sync::Barrier>,
            gated_once: std::sync::atomic::AtomicBool,
        }

        impl ServeBackend for GateFirstPrefillBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                self.inner.capabilities()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn demote_session_to_dram_with_binding(
                &self,
                sid: &str,
                k: u64,
                g: u64,
                wt: bool,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram_with_binding(sid, k, g, wt, binding)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn promote_session_to_vram_with_binding(
                &self,
                sid: &str,
                k: u64,
                g: u64,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram_with_binding(sid, k, g, binding)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn bind_session_physical(
                &self,
                sid: &str,
                binding: &kaze_edge_pool::SessionPhysicalBinding,
                cow_copies: &[(u32, u32)],
            ) -> Result<(), ServeError> {
                self.inner.bind_session_physical(sid, binding, cow_copies)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                if sid == "short_sess" && !self.gated_once.swap(true, std::sync::atomic::Ordering::AcqRel) {
                    self.entered.wait();
                    self.release.wait();
                }
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
            fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
                self.inner.decode_batch(items)
            }
        }

        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 4;
        cfg.lifecycle_config.max_resident_slots = 4;
        cfg.lifecycle_config.page_tokens = 16;
        cfg.lifecycle_config.bytes_per_kv_token = 4096;
        cfg.lifecycle_config.gdn_bytes_per_seq = 64 * MIB;
        cfg.gate_config.hard_max_batch = 4;

        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let backend = Arc::new(GateFirstPrefillBackend {
            inner: SimBackend::new(TEST_MODEL)
                .with_total_experts_bytes(4 * GIB)
                .with_default_reply_tokens(10)
                .with_capabilities(BackendCapabilities {
                    max_resident_slots: 4,
                    supports_batched_decode: true,
                    supports_device_state_demote: true,
                    supports_vision: false,
                }),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            gated_once: std::sync::atomic::AtomicBool::new(false),
        });
        let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        // Launch short_sess (max_tokens=2 -> finishes & demotes while long_a & long_b keep decoding!).
        let h_short = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "short_sess",
                    "messages": [{"role": "user", "content": "[tokens:32] short_req"}],
                    "max_tokens": 2,
                    "stream": false
                })),
            )
        });
        entered.wait();

        let h_long_a = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "long_a",
                    "messages": [{"role": "user", "content": "[tokens:32] long_a_req"}],
                    "max_tokens": 10,
                    "stream": false
                })),
            )
        });
        let h_long_b = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "long_b",
                    "messages": [{"role": "user", "content": "[tokens:32] long_b_req"}],
                    "max_tokens": 10,
                    "stream": false
                })),
            )
        });
        thread::sleep(Duration::from_millis(60));
        release.wait();

        let (st_s, _) = h_short.join().unwrap();
        assert_eq!(st_s, 200);
        // Immediately warm `short_sess` back from DRAM -> VRAM (may even overlap with long_a/long_b!).
        let (st_w, warm_resp) =
            http_json(addr, "POST", "/v1/kv/warm", &[], Some(json!({ "session_id": "short_sess" })));
        assert_eq!(st_w, 200, "warm failed: {warm_resp}");

        let (st_a, _) = h_long_a.join().unwrap();
        let (st_b, _) = h_long_b.join().unwrap();
        assert_eq!(st_a, 200);
        assert_eq!(st_b, 200);

        let trace = backend.inner.trace_snapshot();
        let initial_short_binding = trace
            .physical_bindings
            .iter()
            .find(|(sid, _, _)| sid == "short_sess")
            .map(|(_, b, _)| b.clone())
            .expect("short_sess initial physical binding");
        assert!(initial_short_binding.slot_id.is_some());
        assert!(!initial_short_binding.page_table.is_empty());

        let demote_binding = trace
            .demote_bindings
            .iter()
            .find(|(sid, _)| sid == "short_sess")
            .and_then(|(_, b)| b.clone())
            .expect("short_sess demote must pass released SessionPhysicalBinding");
        assert_eq!(
            demote_binding.slot_id, initial_short_binding.slot_id,
            "demote_session_to_dram_with_binding must pass exact released slot_id"
        );
        assert_eq!(
            demote_binding.page_table, initial_short_binding.page_table,
            "demote_session_to_dram_with_binding must pass exact released page_table"
        );

        let promote_binding = trace
            .promote_bindings
            .iter()
            .find(|(sid, _)| sid == "short_sess")
            .and_then(|(_, b)| b.clone())
            .expect("short_sess promote must pass fresh SessionPhysicalBinding");
        assert!(promote_binding.slot_id.is_some());
        assert!(!promote_binding.page_table.is_empty());

        // Verify long_a and long_b decoded concurrently via decode_batch on distinct slots!
        assert!(
            trace.batch_decodes.iter().any(|batch| {
                let sids: std::collections::BTreeSet<&str> = batch.iter().map(|i| i.session_id.as_str()).collect();
                sids.contains("long_a") && sids.contains("long_b")
            }),
            "long_a and long_b must continue batched decode while short_sess demotes/promotes"
        );

        server.shutdown();
    }

    #[test]
    fn http_multimodal_vlm_openai_anthropic_encode_vision_and_prefix_cache_isolation() {
        // 1. Fail closed with HTTP 400 when backend does NOT support vision (`supports_vision == false`).
        let text_only_backend = Arc::new(SimBackend::new(TEST_MODEL).with_vision_support(false));
        let text_server = ServeHandle::start(test_cfg(), text_only_backend).expect("start text-only server");
        let text_addr = text_server.local_addr();

        // Base64 of b"IMG_A_BYTES" -> "SU1HX0FfQllURVM="
        let img_a_b64 = "SU1HX0FfQllURVM=";
        // Base64 of b"IMG_B_BYTES" -> "SU1HX0JfQllURVM="
        let img_b_b64 = "SU1HX0JfQllURVM=";

        let (st_oai_reject, oai_err) = http_json(
            text_addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is shown?"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{img_a_b64}")}}
                    ]
                }],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st_oai_reject, 400, "non-vision backend must reject OpenAI image_url with 400: {oai_err}");

        let (st_anth_reject, anth_err) = http_json(
            text_addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is shown?"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_a_b64}}
                    ]
                }],
                "max_tokens": 4,
                "stream": false
            })),
        );
        assert_eq!(st_anth_reject, 400, "non-vision backend must reject Anthropic image with 400: {anth_err}");
        text_server.shutdown();

        // 2. Vision-capable backend with declarative `media_placeholder_token`:
        //    - OpenAI `image_url` base64 PNG A -> encodes vision, populates 3D positions, caches PrefixKey::media_patch(hash_a)
        //    - Anthropic `image` base64 PNG A (identical text + identical image) -> 100% prefix cache hit!
        //    - OpenAI `image_url` base64 PNG B (identical text + DIFFERENT image) -> cache miss at media placeholder!
        let vlm_backend = Arc::new(
            SimBackend::new(TEST_MODEL).with_vision_support(true).with_default_reply_tokens(2).with_chat_config(
                ChatConfig { media_placeholder_token: Some("<|image_pad|>".into()), ..ChatConfig::default() },
            ),
        );
        let vlm_server = ServeHandle::start(test_cfg(), Arc::clone(&vlm_backend) as Arc<dyn ServeBackend>)
            .expect("start vlm server");
        let vlm_addr = vlm_server.local_addr();

        // Request 1: OpenAI image A
        let (st1, r1) = http_json(
            vlm_addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "vlm_s1",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect carefully this diagram:"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{img_a_b64}")}},
                        {"type": "text", "text": "Summarize key points in detail."}
                    ]
                }],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st1, 200, "vlm req 1 failed: {r1}");
        let prompt_tokens = r1["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        let cached_1 = r1["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize;
        assert!(prompt_tokens >= 8, "expected multi-token prompt, got {prompt_tokens}");
        assert_eq!(cached_1, 0, "cold first image request must have 0 cached tokens");

        // Request 2: Anthropic image A (same text + same PNG A bytes -> 100% cache hit up to prompt_tokens - 1!)
        let (st2, r2) = http_json(
            vlm_addr,
            "POST",
            "/v1/messages",
            &[],
            Some(json!({
                "session_id": "vlm_s2",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect carefully this diagram:"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_a_b64}},
                        {"type": "text", "text": "Summarize key points in detail."}
                    ]
                }],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st2, 200, "vlm req 2 failed: {r2}");
        let cached_2 = r2["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize;
        let uncached_2 = r2["usage"]["input_tokens"].as_u64().unwrap() as usize;
        assert_eq!(
            cached_2,
            prompt_tokens - 1,
            "identical text + identical image must achieve full Radix prefix cache hit (prompt_tokens={prompt_tokens})"
        );
        assert_eq!(uncached_2, 1, "only the final token must remain uncached");

        // Request 3: OpenAI image B (same text + DIFFERENT PNG B bytes -> cache miss AT image placeholder!)
        let (st3, r3) = http_json(
            vlm_addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(json!({
                "session_id": "vlm_s3",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect carefully this diagram:"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{img_b_b64}")}},
                        {"type": "text", "text": "Summarize key points in detail."}
                    ]
                }],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st3, 200, "vlm req 3 failed: {r3}");
        let cached_3 = r3["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize;
        assert!(
            cached_3 > 0 && cached_3 < cached_2,
            "different image must reuse ONLY text prefix before <|image_pad|> and miss at media patch (cached_3={cached_3}, cached_2={cached_2})"
        );

        let trace = vlm_backend.trace_snapshot();
        assert_eq!(trace.vision_encodes.len(), 3, "encode_vision must run for all 3 multimodal requests");
        assert_eq!(trace.vision_encodes[0].1[0].data, b"IMG_A_BYTES");
        assert_eq!(trace.vision_encodes[1].1[0].data, b"IMG_A_BYTES");
        assert_eq!(trace.vision_encodes[0].1[0].content_hash, trace.vision_encodes[1].1[0].content_hash);
        assert_eq!(trace.vision_encodes[2].1[0].data, b"IMG_B_BYTES");
        assert_ne!(trace.vision_encodes[0].1[0].content_hash, trace.vision_encodes[2].1[0].content_hash);
        assert_eq!(trace.positions_3d_calls.len(), 3, "set_session_positions_3d must be invoked for all 3 requests");

        vlm_server.shutdown();
    }

    #[test]
    fn http_async_nvme_promote_defers_prefill_without_chunk_drop_or_prefix_downgrade() {
        struct AsyncNvmePromoteBackend {
            inner: SimBackend,
            fail_restore: bool,
            /// Simulated session token histories in VRAM, DRAM, and NVMe spill metadata.
            vram_tokens: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>>,
            dram_tokens: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>>,
            spilled_tokens: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>>,
            restoring_tokens: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>>,
            prefill_offsets: std::sync::Mutex<Vec<(String, usize, usize)>>,
            spilled_ready: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
            promote_gate: Arc<(std::sync::Mutex<(bool, bool)>, std::sync::Condvar)>,
            a_decode_steps_during_promote: Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
            a_started_decoding: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        }

        impl AsyncNvmePromoteBackend {
            fn lcp(stored: &[u32], query: &[u32]) -> usize {
                stored.iter().zip(query.iter()).take_while(|(a, b)| a == b).count()
            }

            fn on_sess_a_decode(&self) {
                {
                    let (lock, cvar) = &*self.a_started_decoding;
                    let mut started = lock.lock().unwrap();
                    if !*started {
                        *started = true;
                        cvar.notify_all();
                    }
                }
                let (promoting, released) = {
                    let (lock, _) = &*self.promote_gate;
                    *lock.lock().unwrap()
                };
                if promoting && !released {
                    let (lock, cvar) = &*self.a_decode_steps_during_promote;
                    let mut steps = lock.lock().unwrap();
                    *steps += 1;
                    cvar.notify_all();
                    drop(steps);
                    thread::sleep(Duration::from_millis(15));
                } else if !released {
                    // Give Turn 2 of `sess_b` headroom to arrive while `sess_a` is decoding.
                    thread::sleep(Duration::from_millis(40));
                }
            }
        }

        impl ServeBackend for AsyncNvmePromoteBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                self.inner.capabilities()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, id: u32) -> String {
                self.inner.detokenize(id)
            }
            fn resize_vmm_state(&self, s: &str, t: u64, f: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, t, f)
            }
            fn sync_state_capacity_scalar(&self, s: &str, a: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, a)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn demote_session_to_dram_with_binding(
                &self,
                sid: &str,
                k: u64,
                g: u64,
                wt: bool,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<(), ServeError> {
                if let Some(toks) = self.vram_tokens.lock().unwrap().remove(sid) {
                    self.dram_tokens.lock().unwrap().insert(sid.to_string(), toks);
                }
                self.inner.demote_session_to_dram_with_binding(sid, k, g, wt, binding)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn promote_session_to_vram_with_binding(
                &self,
                sid: &str,
                k: u64,
                g: u64,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<(), ServeError> {
                if let Some(toks) = self.dram_tokens.lock().unwrap().remove(sid) {
                    self.vram_tokens.lock().unwrap().insert(sid.to_string(), toks);
                }
                self.inner.promote_session_to_vram_with_binding(sid, k, g, binding)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn spill_session_to_nvme_with_binding(
                &self,
                sid: &str,
                p: &std::path::Path,
                b: u64,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<u64, ServeError> {
                let toks = self
                    .dram_tokens
                    .lock()
                    .unwrap()
                    .remove(sid)
                    .or_else(|| self.vram_tokens.lock().unwrap().remove(sid));
                if let Some(t) = toks {
                    self.spilled_tokens.lock().unwrap().insert(sid.to_string(), t);
                }
                let res = self.inner.spill_session_to_nvme_with_binding(sid, p, b, binding);
                if sid == "sess_b" {
                    let (lock, cvar) = &*self.spilled_ready;
                    *lock.lock().unwrap() = true;
                    cvar.notify_all();
                }
                res
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn restore_session_from_nvme_with_binding(
                &self,
                sid: &str,
                p: &std::path::Path,
                b: u64,
                binding: Option<&kaze_edge_pool::SessionPhysicalBinding>,
            ) -> Result<u64, ServeError> {
                // Move out of `spilled_tokens` while restore is in flight so a buggy premature
                // `reusable_prefix_len` call BEFORE `IoCompletion::Promote` would see 0!
                if let Some(t) = self.spilled_tokens.lock().unwrap().remove(sid) {
                    self.restoring_tokens.lock().unwrap().insert(sid.to_string(), t);
                }
                if sid == "sess_b" {
                    let (lock, cvar) = &*self.promote_gate;
                    let mut st = lock.lock().unwrap();
                    st.0 = true;
                    cvar.notify_all();
                    let deadline = std::time::Instant::now() + Duration::from_secs(5);
                    while !st.1 {
                        let rem = deadline.saturating_duration_since(std::time::Instant::now());
                        if rem.is_zero() {
                            break;
                        }
                        let (guard, timeout) = cvar.wait_timeout(st, rem).unwrap();
                        st = guard;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                }
                if self.fail_restore && sid == "sess_b" {
                    self.restoring_tokens.lock().unwrap().remove(sid);
                    return Err(ServeError::Io("simulated corrupt spill".into()));
                }
                if let Some(t) = self.restoring_tokens.lock().unwrap().remove(sid) {
                    self.dram_tokens.lock().unwrap().insert(sid.to_string(), t);
                }
                self.inner.restore_session_from_nvme_with_binding(sid, p, b, binding)
            }
            fn release_session(&self, sid: &str) {
                self.vram_tokens.lock().unwrap().remove(sid);
                self.dram_tokens.lock().unwrap().remove(sid);
                self.spilled_tokens.lock().unwrap().remove(sid);
                self.restoring_tokens.lock().unwrap().remove(sid);
                self.inner.release_session(sid);
            }
            fn reusable_prefix_len(&self, sid: &str, prefix_tokens: &[u32]) -> usize {
                if let Some(t) = self.vram_tokens.lock().unwrap().get(sid) {
                    return Self::lcp(t, prefix_tokens);
                }
                if let Some(t) = self.dram_tokens.lock().unwrap().get(sid) {
                    return Self::lcp(t, prefix_tokens);
                }
                if let Some(t) = self.spilled_tokens.lock().unwrap().get(sid) {
                    return Self::lcp(t, prefix_tokens);
                }
                0
            }
            fn bind_session_physical(
                &self,
                sid: &str,
                binding: &kaze_edge_pool::SessionPhysicalBinding,
                cow_copies: &[(u32, u32)],
            ) -> Result<(), ServeError> {
                self.inner.bind_session_physical(sid, binding, cow_copies)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                ep: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.prefill_offsets.lock().unwrap().push((sid.to_string(), off, toks.len()));
                let mut full = ep.to_vec();
                full.extend_from_slice(toks);
                self.vram_tokens.lock().unwrap().insert(sid.to_string(), full);
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s, cancel)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                if sid == "sess_a" {
                    self.on_sess_a_decode();
                }
                self.inner.decode_step(sid, step, max_t, s)
            }
            fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
                if items.iter().any(|i| i.session_id == "sess_a") {
                    self.on_sess_a_decode();
                }
                self.inner.decode_batch(items)
            }
        }

        let run_scenario = |fail_restore: bool| {
            let mut cfg = test_cfg();
            cfg.vmm_config.total_vmm_bytes = 16 * GIB;
            cfg.max_concurrent_offload = 4;
            cfg.lifecycle_config.max_resident_slots = 4;
            cfg.lifecycle_config.dram_budget_bytes = 200 * MIB;
            cfg.lifecycle_config.gdn_bytes_per_seq = 128 * MIB;
            cfg.lifecycle_config.bytes_per_kv_token = 4096;
            cfg.lifecycle_config.page_tokens = 16;
            cfg.gate_config.hard_max_batch = 4;

            let spilled_ready = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
            let promote_gate = Arc::new((std::sync::Mutex::new((false, false)), std::sync::Condvar::new()));
            let a_decode_steps_during_promote = Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
            let a_started_decoding = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));

            let backend = Arc::new(AsyncNvmePromoteBackend {
                inner: SimBackend::new(TEST_MODEL)
                    .with_total_experts_bytes(4 * GIB)
                    .with_default_reply_tokens(12)
                    .with_capabilities(BackendCapabilities {
                        max_resident_slots: 4,
                        supports_batched_decode: true,
                        supports_device_state_demote: true,
                        supports_vision: false,
                    }),
                fail_restore,
                vram_tokens: std::sync::Mutex::new(std::collections::BTreeMap::new()),
                dram_tokens: std::sync::Mutex::new(std::collections::BTreeMap::new()),
                spilled_tokens: std::sync::Mutex::new(std::collections::BTreeMap::new()),
                restoring_tokens: std::sync::Mutex::new(std::collections::BTreeMap::new()),
                prefill_offsets: std::sync::Mutex::new(Vec::new()),
                spilled_ready: Arc::clone(&spilled_ready),
                promote_gate: Arc::clone(&promote_gate),
                a_decode_steps_during_promote: Arc::clone(&a_decode_steps_during_promote),
                a_started_decoding: Arc::clone(&a_started_decoding),
            });
            let server = ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start server");
            let addr = server.local_addr();

            // 1. Run Turn 1 of `sess_b` (32K prefix -> KV+GDN = 256 MiB > 200 MiB DRAM budget -> spills to NVMe!).
            let (st1, _) = http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[],
                Some(json!({
                    "session_id": "sess_b",
                    "messages": [{"role": "user", "content": "[prefix:32768] [tokens:1]"}],
                    "max_tokens": 1,
                    "stream": false
                })),
            );
            assert_eq!(st1, 200);

            // Wait deterministically until background `SpillToNvme` completes.
            {
                let (lock, cvar) = &*spilled_ready;
                let mut ready = lock.lock().unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !*ready {
                    let rem = deadline.saturating_duration_since(std::time::Instant::now());
                    assert!(!rem.is_zero(), "timed out waiting for sess_b NVMe spill");
                    let (guard, timeout) = cvar.wait_timeout(ready, rem).unwrap();
                    ready = guard;
                    assert!(!timeout.timed_out(), "timed out waiting for sess_b NVMe spill");
                }
            }
            let (_, st_mid) = http_json(addr, "GET", "/v1/pool/status", &[], None);
            let b_entry = st_mid["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "sess_b").unwrap();
            assert_eq!(b_entry["state"]["kind"], "nvme_spilled");

            // 2. Start Session A decoding (`max_tokens: 12`), wait until A is actively decoding.
            let h_a = thread::spawn(move || {
                http_json(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    &[],
                    Some(json!({
                        "session_id": "sess_a",
                        "messages": [{"role": "user", "content": "[tokens:32] active_decode"}],
                        "max_tokens": 12,
                        "stream": false
                    })),
                )
            });
            {
                let (lock, cvar) = &*a_started_decoding;
                let mut started = lock.lock().unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !*started {
                    let rem = deadline.saturating_duration_since(std::time::Instant::now());
                    assert!(!rem.is_zero(), "timed out waiting for sess_a to begin decoding");
                    let (guard, timeout) = cvar.wait_timeout(started, rem).unwrap();
                    started = guard;
                    assert!(!timeout.timed_out(), "timed out waiting for sess_a to begin decoding");
                }
            }

            // 3. Submit Session B Turn 2 while Session A is decoding -> triggers async `PromoteFromNvme`!
            let h_b = thread::spawn(move || {
                http_json(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    &[],
                    Some(json!({
                        "session_id": "sess_b",
                        "messages": [{"role": "user", "content": "[prefix:32768] [tokens:1] followup_turn_2"}],
                        "max_tokens": 3,
                        "stream": false
                    })),
                )
            });

            // Wait until `sess_b` enters async `restore_session_from_nvme_with_binding`.
            {
                let (lock, cvar) = &*promote_gate;
                let mut st = lock.lock().unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !st.0 {
                    let rem = deadline.saturating_duration_since(std::time::Instant::now());
                    assert!(!rem.is_zero(), "timed out waiting for sess_b PromoteFromNvme");
                    let (guard, timeout) = cvar.wait_timeout(st, rem).unwrap();
                    st = guard;
                    assert!(!timeout.timed_out(), "timed out waiting for sess_b PromoteFromNvme");
                }
            }

            // Ensure Session A runs >= 2 decode steps WHILE Session B is awaiting async PromoteFromNvme
            // (this exact overlap previously popped and dropped Session B's only prefill chunk!).
            {
                let (lock, cvar) = &*a_decode_steps_during_promote;
                let mut steps = lock.lock().unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while *steps < 2 {
                    let rem = deadline.saturating_duration_since(std::time::Instant::now());
                    assert!(!rem.is_zero(), "timed out waiting for sess_a decode steps during promote");
                    let (guard, timeout) = cvar.wait_timeout(steps, rem).unwrap();
                    steps = guard;
                    assert!(!timeout.timed_out(), "timed out waiting for sess_a decode steps during promote");
                }
            }

            // Release async `PromoteFromNvme`!
            {
                let (lock, cvar) = &*promote_gate;
                let mut st = lock.lock().unwrap();
                st.1 = true;
                cvar.notify_all();
            }

            let (st_a, resp_a) = h_a.join().expect("sess_a thread");
            let (st_b, resp_b) = h_b.join().expect("sess_b thread");
            assert_eq!(st_a, 200, "sess_a failed: {resp_a}");

            let (_, st_final) = http_json(addr, "GET", "/v1/pool/status", &[], None);
            let trace = backend.inner.trace_snapshot();
            let pf_offsets = backend.prefill_offsets.lock().unwrap().clone();
            server.shutdown();
            (st_b, resp_b, st_final, trace, pf_offsets)
        };

        // Scenario 1: Healthy async PromoteFromNvme -> completes cleanly with preserved cached_tokens!
        let (st_b, resp_b, _st_final, trace, pf_offsets) = run_scenario(false);
        assert_eq!(st_b, 200, "sess_b Turn 2 must complete cleanly after async promote: {resp_b}");
        let cached_b = resp_b["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize;
        assert!(
            cached_b >= 32768,
            "Turn 2 cached_tokens must NOT be downgraded to 0 while awaiting async promote (got {cached_b})"
        );
        assert_eq!(resp_b["usage"]["completion_tokens"].as_u64().unwrap(), 3);
        assert!(
            trace.nvme_restores.iter().any(|(sid, _, _)| sid == "sess_b"),
            "Turn 2 must invoke restore_session_from_nvme for sess_b"
        );
        assert!(
            trace.promotes.iter().any(|(sid, _, _)| sid == "sess_b"),
            "Turn 2 must invoke promote_session_to_vram for sess_b"
        );
        assert!(
            pf_offsets.iter().any(|(sid, off, _)| sid == "sess_b" && *off >= 32768),
            "Turn 2 prefill chunk must start at restored prefix offset >= 32768 (got {pf_offsets:?})"
        );

        // Scenario 2: Failing async PromoteFromNvme -> fails cleanly with HTTP 500 (never hangs!).
        let (st_err, resp_err, st_final_err, _trace_err, _pf_err) = run_scenario(true);
        assert_eq!(st_err, 500, "corrupt NVMe promote must return HTTP 500 instead of hanging: {resp_err}");
        assert!(
            resp_err["error"]["message"].as_str().unwrap_or("").contains("simulated corrupt spill"),
            "unexpected error envelope: {resp_err}"
        );
        assert!(st_final_err["stats"]["pool_action_errors"].as_u64().unwrap() >= 1);
        assert_eq!(st_final_err["pending_prefill_jobs"].as_u64().unwrap(), 0);
        assert_eq!(st_final_err["active_decode_sessions"].as_u64().unwrap(), 0);
    }

    #[test]
    fn anonymous_openai_clients_adopt_cold_dram_and_nvme_prefix_donors() {
        // Phase 1: Turn 1 (anonymous OpenAI request, no `X-Session-Id`) finishes with `Stop` ->
        // demotes to `DramCold`. Turn 2 (brand new anonymous `session_id`) MUST hit `cached_tokens`
        // via `PromoteFromDram`!
        let mut cfg_dram = test_cfg();
        cfg_dram.lifecycle_config.supports_device_state_demote = true;
        cfg_dram.lifecycle_config.dram_budget_bytes = 256 * MIB;
        cfg_dram.lifecycle_config.spill_policy = SpillPolicy::Never;
        cfg_dram.lifecycle_config.max_resident_slots = 4;

        let backend_dram = Arc::new(SimBackend::new("anon-dram").with_default_reply_tokens(2).with_capabilities(
            BackendCapabilities {
                max_resident_slots: 4,
                supports_batched_decode: true,
                supports_device_state_demote: true,
                supports_vision: false,
            },
        ));
        let server_dram =
            ServeHandle::start(cfg_dram, Arc::clone(&backend_dram) as Arc<dyn ServeBackend>).expect("start server");
        let addr_dram = server_dram.local_addr();

        let (st1, resp1) = http_json(
            addr_dram,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(serde_json::json!({
                "model": "anon-dram",
                "messages": [{"role": "user", "content": "[prefix:256] [tokens:4] turn_one"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st1, 200, "anonymous turn 1 failed: {resp1}");
        let trace1 = backend_dram.trace_snapshot();
        assert_eq!(trace1.demotes.len(), 1, "turn 1 Stop must demote to DramCold");

        // Turn 2: no `X-Session-Id` header -> brand new anonymous session_id sharing `[prefix:256]`.
        let (st2, resp2) = http_json(
            addr_dram,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(serde_json::json!({
                "model": "anon-dram",
                "messages": [{"role": "user", "content": "[prefix:256] [tokens:4] turn_two"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st2, 200, "anonymous turn 2 failed: {resp2}");
        let cached2 = resp2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize;
        assert!(cached2 >= 256, "anonymous DRAM Turn 2 must hit cached_tokens >= 256 (got {cached2})");
        let trace2 = backend_dram.trace_snapshot();
        assert!(!trace2.promotes.is_empty(), "anonymous DRAM Turn 2 must invoke promote_session_to_vram");
        assert_ne!(trace2.promotes[0].0, trace1.demotes[0].0, "turn 2 must be a distinct anonymous session_id");
        server_dram.shutdown();

        // Phase 2: Turn 1 spills straight to NVMe (`dram_budget_bytes = 1024`, `SpillPolicy::Always`).
        // Anonymous Turn 2 (no `X-Session-Id`) MUST restore from donor's NVMe `.spill` + promote!
        let mut cfg_nvme = test_cfg();
        cfg_nvme.lifecycle_config.supports_device_state_demote = true;
        cfg_nvme.lifecycle_config.dram_budget_bytes = 1024;
        cfg_nvme.lifecycle_config.spill_policy = SpillPolicy::Always;
        cfg_nvme.lifecycle_config.max_resident_slots = 4;

        let backend_nvme = Arc::new(SimBackend::new("anon-nvme").with_default_reply_tokens(2).with_capabilities(
            BackendCapabilities {
                max_resident_slots: 4,
                supports_batched_decode: true,
                supports_device_state_demote: true,
                supports_vision: false,
            },
        ));
        let server_nvme =
            ServeHandle::start(cfg_nvme, Arc::clone(&backend_nvme) as Arc<dyn ServeBackend>).expect("start server");
        let addr_nvme = server_nvme.local_addr();

        let (nst1, nresp1) = http_json(
            addr_nvme,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(serde_json::json!({
                "model": "anon-nvme",
                "messages": [{"role": "user", "content": "[prefix:256] [tokens:4] nvme_turn_one"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(nst1, 200, "anonymous NVMe turn 1 failed: {nresp1}");
        // Wait for async spill of Turn 1 to finish before sending Turn 2.
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while backend_nvme.trace_snapshot().nvme_spills.is_empty() {
            assert!(std::time::Instant::now() < deadline, "timed out waiting for Turn 1 NVMe spill");
            std::thread::sleep(Duration::from_millis(5));
        }
        let donor_spill = backend_nvme.trace_snapshot().nvme_spills[0].clone();

        let (nst2, nresp2) = http_json(
            addr_nvme,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(serde_json::json!({
                "model": "anon-nvme",
                "messages": [{"role": "user", "content": "[prefix:256] [tokens:4] nvme_turn_two"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(nst2, 200, "anonymous NVMe turn 2 failed: {nresp2}");
        let ncached2 = nresp2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize;
        assert!(ncached2 >= 256, "anonymous NVMe Turn 2 must hit cached_tokens >= 256 (got {ncached2})");
        let ntrace2 = backend_nvme.trace_snapshot();
        assert!(
            ntrace2.nvme_restores.iter().any(|(sid, path, _)| sid != &donor_spill.0 && path == &donor_spill.1),
            "anonymous NVMe Turn 2 must restore from donor's spill path `{}`: {:?}",
            donor_spill.1,
            ntrace2.nvme_restores
        );
        assert!(
            ntrace2.promotes.iter().any(|(sid, _, _)| sid != &donor_spill.0),
            "anonymous NVMe Turn 2 must promote restored snapshot to VRAM: {:?}",
            ntrace2.promotes
        );
        server_nvme.shutdown();
    }

    #[test]
    fn post_promotion_uses_live_reusable_prefix_len_to_prevent_cached_tokens_overreport() {
        /// Backend whose cold metadata reports a 256-token match (`reusable_prefix_len`), while
        /// live VRAM residency remains 0 (`live_reusable_prefix_len == 0`) — e.g. when a hybrid
        /// cold checkpoint donor was not promoted into VRAM.
        struct ColdOnlyMismatchBackend {
            inner: SimBackend,
        }
        impl ServeBackend for ColdOnlyMismatchBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                self.inner.capabilities()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, token_id: u32) -> String {
                self.inner.detokenize(token_id)
            }
            fn resize_vmm_state(&self, s: &str, b: u64, t: bool) -> Result<u64, ServeError> {
                self.inner.resize_vmm_state(s, b, t)
            }
            fn sync_state_capacity_scalar(&self, s: &str, b: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(s, b)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, wt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, wt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn reusable_prefix_len(&self, _sid: &str, prefix_tokens: &[u32]) -> usize {
                prefix_tokens.len().min(256)
            }
            fn live_reusable_prefix_len(&self, _sid: &str, _prefix_tokens: &[u32]) -> usize {
                0
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                exp: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                c: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, exp, toks, off, fin, s, c)
            }
            fn decode_step(
                &self,
                sid: &str,
                step: usize,
                max_t: usize,
                s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.inner.decode_step(sid, step, max_t, s)
            }
        }

        let mut cfg = test_cfg();
        cfg.lifecycle_config.supports_device_state_demote = true;
        cfg.lifecycle_config.max_resident_slots = 4;
        let backend = Arc::new(ColdOnlyMismatchBackend {
            inner: SimBackend::new("live-check").with_default_reply_tokens(2).with_capabilities(BackendCapabilities {
                max_resident_slots: 4,
                supports_batched_decode: true,
                supports_device_state_demote: true,
                supports_vision: false,
            }),
        });
        let server = ServeHandle::start(cfg, backend as Arc<dyn ServeBackend>).expect("start server");
        let addr = server.local_addr();

        // Turn 1 populates Radix tree `[prefix:256]`.
        let (st1, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(serde_json::json!({
                "model": "live-check",
                "messages": [{"role": "user", "content": "[prefix:256] [tokens:4] turn_one"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st1, 200);

        // Turn 2: `reusable_prefix_len` reports 256 (cold) while `live_reusable_prefix_len` reports 0 ->
        // post-promotion verification MUST downgrade `cached_tokens` to 0 instead of over-reporting 256!
        let (st2, resp2) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(serde_json::json!({
                "model": "live-check",
                "messages": [{"role": "user", "content": "[prefix:256] [tokens:4] turn_two"}],
                "max_tokens": 2,
                "stream": false
            })),
        );
        assert_eq!(st2, 200, "turn 2 failed: {resp2}");
        let cached2 = resp2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        assert_eq!(cached2, 0, "cached_tokens must NEVER over-report unpromoted cold snapshots (got {cached2})");
        server.shutdown();
    }

    #[test]
    fn on_finish_vram_idle_syncs_trimmed_page_table_before_vmm_shrink() {
        // When `stop_idle_grace_ms > 0` keeps a `FinishReason::Stop` session warm in `VramIdle`
        // AND decode headroom had crossed a VMM chunk boundary, `on_finish` trims the trailing
        // headroom page and shrinks `kv_cache`. `SchedulerActor` MUST sync the trimmed binding
        // via `bind_session_physical` BEFORE calling `resize_vmm_state(ShrinkState)`, so the
        // backend never sees stale pages >= surviving_pages during `invalidate_kv_pages_above`!
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        struct ShrinkOrderBackend {
            inner: SimBackend,
            events: Mutex<Vec<String>>,
            bound_pages: Mutex<BTreeMap<String, Vec<u32>>>,
            stale_page_seen_on_shrink: std::sync::atomic::AtomicBool,
        }

        impl ServeBackend for ShrinkOrderBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                self.inner.capabilities()
            }
            fn default_speculative_draft_tokens(&self) -> usize {
                16
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.inner.tokenize(text)
            }
            fn detokenize(&self, token_id: u32) -> String {
                self.inner.detokenize(token_id)
            }
            fn bind_session_physical(
                &self,
                session_id: &str,
                binding: &kaze_edge_pool::SessionPhysicalBinding,
                cow_copies: &[(u32, u32)],
            ) -> Result<(), ServeError> {
                self.bound_pages.lock().unwrap().insert(session_id.to_string(), binding.page_table.clone());
                self.events.lock().unwrap().push(format!("bind:{session_id}:len={}", binding.page_table.len()));
                self.inner.bind_session_physical(session_id, binding, cow_copies)
            }
            fn resize_vmm_state(
                &self,
                state_name: &str,
                target_bytes: u64,
                shrink_tail_first: bool,
            ) -> Result<u64, ServeError> {
                if state_name == "kv_cache" && shrink_tail_first {
                    let surviving_pages = (target_bytes / (16 * 4096)) as u32;
                    for pages in self.bound_pages.lock().unwrap().values() {
                        if pages.iter().any(|&p| p >= surviving_pages) {
                            self.stale_page_seen_on_shrink.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    self.events.lock().unwrap().push(format!("shrink:{state_name}:pages={surviving_pages}"));
                }
                self.inner.resize_vmm_state(state_name, target_bytes, shrink_tail_first)
            }
            fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(state_name, active_bytes)
            }
            fn set_offload_policy(&self, frac_q16: u32, promote_min_k: u32) -> Result<(), ServeError> {
                self.inner.set_offload_policy(frac_q16, promote_min_k)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, awt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, awt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                exp: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                c: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, exp, toks, off, fin, s, c)
            }
            fn decode_step(
                &self,
                _sid: &str,
                step: usize,
                _max_t: usize,
                _s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                // Stop immediately after emitting 2 tokens (prompt=510 + 2 = 512 tokens == 32 pages = 2 MiB,
                // while spec lookahead=16 pushed active page_table to 33 pages = 4 MiB!).
                if step >= 1 {
                    Ok(DecodeStepOutput {
                        token_id: 999,
                        text: " done".into(),
                        finish_reason: Some(kaze_edge_pool::FinishReason::Stop),
                        logprob: None,
                    })
                } else {
                    Ok(DecodeStepOutput { token_id: 998, text: " ok".into(), finish_reason: None, logprob: None })
                }
            }
        }

        let mut cfg = test_cfg();
        cfg.vmm_config = kaze_edge_pool::VmmLedgerConfig {
            total_vmm_bytes: 16 * MIB,
            chunk_bytes: 2 * MIB,
            expert_cache_min_bytes: 4 * MIB,
            expert_cache_max_bytes: Some(16 * MIB),
            kv_min_bytes: 2 * MIB,
            kv_initial_bytes: Some(2 * MIB),
            kv_max_bytes: Some(8 * MIB),
            kv_state_name: Some("kv_cache".into()),
            expert_cache_state_name: Some("expert_cache".into()),
            ..kaze_edge_pool::VmmLedgerConfig::default()
        };
        cfg.lifecycle_config.bytes_per_kv_token = 4096; // 16 * 4096 = 64 KiB/page (32 pages = 512 tok = 2 MiB)
        cfg.lifecycle_config.page_tokens = 16;
        cfg.lifecycle_config.max_resident_slots = 4;
        cfg.lifecycle_config.supports_device_state_demote = true;
        cfg.lifecycle_config.stop_idle_grace_ms = 10_000;

        let backend = Arc::new(ShrinkOrderBackend {
            inner: SimBackend::new("trim-sync").with_capabilities(BackendCapabilities {
                max_resident_slots: 4,
                supports_batched_decode: false,
                supports_device_state_demote: true,
                supports_vision: false,
            }),
            events: Mutex::new(Vec::new()),
            bound_pages: Mutex::new(BTreeMap::new()),
            stale_page_seen_on_shrink: std::sync::atomic::AtomicBool::new(false),
        });
        let server =
            ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start trim-sync server");
        let addr = server.local_addr();

        // 510 prompt tokens + 2 generated = 512 tokens (32 pages = 2 MiB), while spec_draft=16
        // during decode pushes `needed_tokens = 510 + 16 = 526` -> 33 pages (4 MiB)!
        let (st, resp) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "trim-sess")],
            Some(serde_json::json!({
                "model": "trim-sync",
                "messages": [{"role": "user", "content": "[tokens:510]"}],
                "max_tokens": 16,
                "stream": false
            })),
        );
        assert_eq!(st, 200, "request failed: {resp}");
        assert!(
            !backend.stale_page_seen_on_shrink.load(std::sync::atomic::Ordering::SeqCst),
            "backend MUST receive trimmed page_table BEFORE VMM ShrinkState runs! events={:?}",
            *backend.events.lock().unwrap()
        );
        let events = backend.events.lock().unwrap().clone();
        let shrink_idx = events
            .iter()
            .position(|e| e == "shrink:kv_cache:pages=32")
            .expect("expected kv_cache shrink back to 32 pages after trimming headroom");
        let trimmed_bind_idx = events[..shrink_idx]
            .iter()
            .rposition(|e| e == "bind:trim-sess:len=32")
            .expect("expected trimmed bind (len=32) strictly BEFORE shrink:kv_cache:pages=32");
        assert!(trimmed_bind_idx < shrink_idx, "events={events:?}");
        server.shutdown();
    }

    #[test]
    fn activate_kv_shrink_syncs_adopted_page_table_before_shrink_preserving_slot() {
        // Hybrid GDN+KV with `stop_idle_grace_ms = 10_000`:
        // Turn 1 (`turn1`, 520 tokens -> 33 pages -> grows KV 2 MiB -> 4 MiB) finishes into `VramIdle`.
        // Anonymous Turn 2 (`turn2`, 400 shared prefix tokens + 10 new = 410 -> 26 pages) strips a
        // long `<think>` tail, adopts `turn1`'s slot 1 in-place, AND shrinks `kv_cache` back 4 -> 2 MiB!
        // `SchedulerActor` MUST bind `turn2`'s trimmed page_table (< 32 pages) BEFORE calling
        // `resize_vmm_state(ShrinkState)`, otherwise `invalidate_kv_pages_above(32)` would see
        // `turn1`'s stale page 32 and wipe slot 1's `<think>` checkpoint!
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        struct AdoptShrinkBackend {
            inner: SimBackend,
            events: Mutex<Vec<String>>,
            slot_pages: Mutex<BTreeMap<u32, Vec<u32>>>,
            slot_prefix_tokens: Mutex<BTreeMap<u32, Vec<u32>>>,
            stale_page_seen_on_shrink: std::sync::atomic::AtomicBool,
        }

        impl ServeBackend for AdoptShrinkBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                self.inner.capabilities()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                // Deterministic token IDs `1..=N` for `[seq:N]` and `1..=P` + `9000..9000+S` for `[seq:P+S]`.
                if let Some(rest) = text.split("[seq:").nth(1).and_then(|s| s.split(']').next()) {
                    if let Some((p, s)) = rest.split_once('+') {
                        let plen: u32 = p.parse().unwrap_or(0);
                        let slen: u32 = s.parse().unwrap_or(0);
                        let mut out: Vec<u32> = (1..=plen).collect();
                        out.extend(9_000..(9_000 + slen));
                        return Ok(out);
                    }
                    let n: u32 = rest.parse().unwrap_or(0);
                    return Ok((1..=n).collect());
                }
                self.inner.tokenize(text)
            }
            fn detokenize(&self, token_id: u32) -> String {
                self.inner.detokenize(token_id)
            }
            fn reusable_prefix_len(&self, _session_id: &str, prefix_tokens: &[u32]) -> usize {
                self.live_reusable_prefix_len(_session_id, prefix_tokens)
            }
            fn live_reusable_prefix_len(&self, _session_id: &str, prefix_tokens: &[u32]) -> usize {
                let guard = self.slot_prefix_tokens.lock().unwrap();
                guard
                    .values()
                    .map(|stored| stored.iter().zip(prefix_tokens.iter()).take_while(|(a, b)| a == b).count())
                    .max()
                    .unwrap_or(0)
            }
            fn bind_session_physical(
                &self,
                session_id: &str,
                binding: &kaze_edge_pool::SessionPhysicalBinding,
                cow_copies: &[(u32, u32)],
            ) -> Result<(), ServeError> {
                let slot_id = binding.slot_id.unwrap_or(1);
                self.slot_pages.lock().unwrap().insert(slot_id, binding.page_table.clone());
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("bind:{session_id}:slot={slot_id}:len={}", binding.page_table.len()));
                self.inner.bind_session_physical(session_id, binding, cow_copies)
            }
            fn resize_vmm_state(
                &self,
                state_name: &str,
                target_bytes: u64,
                shrink_tail_first: bool,
            ) -> Result<u64, ServeError> {
                if state_name == "kv_cache" && shrink_tail_first {
                    let surviving_pages = (target_bytes / (16 * 4096)) as u32;
                    let mut pages_map = self.slot_pages.lock().unwrap();
                    let mut prefixes = self.slot_prefix_tokens.lock().unwrap();
                    for (&slot_id, pages) in pages_map.iter_mut() {
                        if pages.iter().any(|&p| p >= surviving_pages) {
                            self.stale_page_seen_on_shrink.store(true, std::sync::atomic::Ordering::SeqCst);
                            prefixes.remove(&slot_id);
                        }
                    }
                    self.events.lock().unwrap().push(format!("shrink:{state_name}:pages={surviving_pages}"));
                }
                self.inner.resize_vmm_state(state_name, target_bytes, shrink_tail_first)
            }
            fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError> {
                self.inner.sync_state_capacity_scalar(state_name, active_bytes)
            }
            fn set_offload_policy(&self, frac_q16: u32, promote_min_k: u32) -> Result<(), ServeError> {
                self.inner.set_offload_policy(frac_q16, promote_min_k)
            }
            fn schedule_dram_write_through(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.schedule_dram_write_through(sid, k, g)
            }
            fn demote_session_to_dram(&self, sid: &str, k: u64, g: u64, awt: bool) -> Result<(), ServeError> {
                self.inner.demote_session_to_dram(sid, k, g, awt)
            }
            fn promote_session_to_vram(&self, sid: &str, k: u64, g: u64) -> Result<(), ServeError> {
                self.inner.promote_session_to_vram(sid, k, g)
            }
            fn spill_session_to_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(sid, p, b)
            }
            fn restore_session_from_nvme(&self, sid: &str, p: &std::path::Path, b: u64) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(sid, p, b)
            }
            fn prefill_chunk(
                &self,
                sid: &str,
                exp: &[u32],
                toks: &[u32],
                off: usize,
                fin: bool,
                s: SamplingRequest,
                c: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                let mut full = exp.to_vec();
                full.extend_from_slice(toks);
                self.slot_prefix_tokens.lock().unwrap().insert(1, full);
                self.events.lock().unwrap().push(format!("prefill:{sid}:off={off}"));
                self.inner.prefill_chunk(sid, exp, toks, off, fin, s, c)
            }
            fn decode_step(
                &self,
                _sid: &str,
                _step: usize,
                _max_t: usize,
                _s: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                Ok(DecodeStepOutput {
                    token_id: 7777,
                    text: " ok".into(),
                    finish_reason: Some(kaze_edge_pool::FinishReason::Stop),
                    logprob: None,
                })
            }
        }

        let mut cfg = test_cfg();
        cfg.vmm_config = kaze_edge_pool::VmmLedgerConfig {
            total_vmm_bytes: 48 * MIB,
            chunk_bytes: 2 * MIB,
            expert_cache_min_bytes: 8 * MIB,
            expert_cache_max_bytes: Some(48 * MIB),
            kv_min_bytes: 2 * MIB,
            kv_initial_bytes: Some(2 * MIB),
            kv_max_bytes: Some(8 * MIB),
            gdn_min_bytes: 16 * MIB,
            gdn_initial_bytes: Some(16 * MIB),
            gdn_max_bytes: Some(32 * MIB),
            kv_state_name: Some("kv_cache".into()),
            gdn_state_name: Some("gdn_rec".into()),
            expert_cache_state_name: Some("expert_cache".into()),
            ..kaze_edge_pool::VmmLedgerConfig::default()
        };
        cfg.lifecycle_config.bytes_per_kv_token = 4096; // 64 KiB/page @ 16 tok (32 pages = 512 tok = 2 MiB)
        cfg.lifecycle_config.page_tokens = 16;
        cfg.lifecycle_config.gdn_bytes_per_seq = 8 * MIB;
        cfg.lifecycle_config.max_resident_slots = 4;
        cfg.lifecycle_config.supports_device_state_demote = true;
        cfg.lifecycle_config.stop_idle_grace_ms = 10_000;

        let backend = Arc::new(AdoptShrinkBackend {
            inner: SimBackend::new("adopt-shrink").with_capabilities(BackendCapabilities {
                max_resident_slots: 4,
                supports_batched_decode: false,
                supports_device_state_demote: true,
                supports_vision: false,
            }),
            events: Mutex::new(Vec::new()),
            slot_pages: Mutex::new(BTreeMap::new()),
            slot_prefix_tokens: Mutex::new(BTreeMap::new()),
            stale_page_seen_on_shrink: std::sync::atomic::AtomicBool::new(false),
        });
        let server =
            ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start adopt-shrink server");
        let addr = server.local_addr();

        // Turn 1 (`turn1`): 520 tokens -> 33 pages -> grows KV to 4 MiB, parks in `VramIdle` on slot 1.
        let (st1, resp1) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "turn1")],
            Some(serde_json::json!({
                "model": "adopt-shrink",
                "messages": [{"role": "user", "content": "[seq:520]"}],
                "max_tokens": 1,
                "stream": false
            })),
        );
        assert_eq!(st1, 200, "turn1 failed: {resp1}");

        // Turn 2 (`turn2`, different anonymous session_id!): 400 shared prefix + 10 new tokens
        // (26 pages <= 32 pages -> shrinks KV 4 MiB -> 2 MiB while adopting slot 1 in-place!).
        let (st2, resp2) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "turn2")],
            Some(serde_json::json!({
                "model": "adopt-shrink",
                "messages": [{"role": "user", "content": "[seq:400+10]"}],
                "max_tokens": 1,
                "stream": false
            })),
        );
        assert_eq!(st2, 200, "turn2 failed: {resp2}");
        assert!(
            !backend.stale_page_seen_on_shrink.load(std::sync::atomic::Ordering::SeqCst),
            "adopted turn2 MUST bind trimmed page_table strictly BEFORE ShrinkState(kv_cache)! events={:?}",
            *backend.events.lock().unwrap()
        );
        let cached = resp2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
        assert_eq!(cached, 400, "shrink must NOT wipe adopted slot prefix: resp2={resp2}");
        let events = backend.events.lock().unwrap().clone();
        let shrink_idx = events
            .iter()
            .position(|e| e == "shrink:kv_cache:pages=32")
            .expect("expected kv_cache shrink back to 32 pages on stripped turn2 activation");
        let bind_turn2_idx = events[..shrink_idx]
            .iter()
            .rposition(|e| e.starts_with("bind:turn2:slot=1:"))
            .expect("expected bind:turn2:slot=1 strictly BEFORE shrink:kv_cache:pages=32");
        let prefill_turn2_idx =
            events.iter().position(|e| e.starts_with("prefill:turn2:")).expect("expected prefill:turn2 event");
        assert!(
            bind_turn2_idx < shrink_idx && shrink_idx < prefill_turn2_idx,
            "KV shrink must run DURING turn2 activation AFTER bind:turn2 and BEFORE prefill:turn2! events={events:?}"
        );
        server.shutdown();
    }

    #[test]
    fn batched_decode_propagates_step_idx_and_max_tokens_and_binds_before_promote() {
        struct OrderingInspectBackend {
            inner: SimBackend,
            events: Mutex<Vec<String>>,
            seen_batch_items: Mutex<Vec<Vec<BatchDecodeItem>>>,
        }

        impl ServeBackend for OrderingInspectBackend {
            fn model_name(&self) -> &str {
                self.inner.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                BackendCapabilities {
                    max_resident_slots: 4,
                    supports_batched_decode: true,
                    supports_device_state_demote: true,
                    supports_vision: false,
                }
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
                self.events.lock().unwrap().push(format!("demote:{session_id}"));
                self.inner.demote_session_to_dram(session_id, kv_bytes, gdn_bytes, already_written_through)
            }
            fn promote_session_to_vram(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
            ) -> Result<(), ServeError> {
                self.events.lock().unwrap().push(format!("promote:{session_id}"));
                self.inner.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
            }
            fn spill_session_to_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.inner.spill_session_to_nvme(session_id, path, total_bytes)
            }
            fn restore_session_from_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.inner.restore_session_from_nvme(session_id, path, total_bytes)
            }
            fn bind_session_physical(
                &self,
                session_id: &str,
                binding: &kaze_edge_pool::SessionPhysicalBinding,
                cow_copies: &[(u32, u32)],
            ) -> Result<(), ServeError> {
                self.events.lock().unwrap().push(format!("bind:{session_id}:cow={}", cow_copies.len()));
                self.inner.bind_session_physical(session_id, binding, cow_copies)
            }
            fn prefill_chunk(
                &self,
                session_id: &str,
                expected_prefix: &[u32],
                tokens: &[u32],
                token_offset: usize,
                is_final_chunk: bool,
                sampling: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(
                    session_id,
                    expected_prefix,
                    tokens,
                    token_offset,
                    is_final_chunk,
                    sampling,
                    cancel,
                )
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
            fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
                self.seen_batch_items.lock().unwrap().push(items.to_vec());
                self.inner.decode_batch(items)
            }
        }

        let mut cfg = test_cfg();
        cfg.max_concurrent_offload = 4;
        cfg.gate_config.hard_max_batch = 4;
        cfg.lifecycle_config.max_resident_slots = 4;
        cfg.lifecycle_config.stop_idle_grace_ms = 0;

        let backend = Arc::new(OrderingInspectBackend {
            inner: SimBackend::new("batch-meta")
                .with_total_experts_bytes(4 * GIB)
                .with_default_reply_tokens(8)
                .with_delays(Duration::ZERO, Duration::from_millis(15)),
            events: Mutex::new(Vec::new()),
            seen_batch_items: Mutex::new(Vec::new()),
        });
        let server =
            ServeHandle::start(cfg, Arc::clone(&backend) as Arc<dyn ServeBackend>).expect("start batch-meta server");
        let addr = server.local_addr();

        // 1. Run `s_cold` -> FinishReason::Stop demotes to DramCold -> re-activate `s_cold` and
        //    confirm `bind:s_cold` executes strictly BEFORE `promote:s_cold` (and never after!).
        let (st1, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "s_cold")],
            Some(serde_json::json!({
                "model": "batch-meta",
                "messages": [{"role": "user", "content": "shared cold prefix for ordering test"}],
                "max_tokens": 1,
                "stream": false
            })),
        );
        assert_eq!(st1, 200);
        backend.events.lock().unwrap().clear();
        let (st2, _) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "s_cold")],
            Some(serde_json::json!({
                "model": "batch-meta",
                "messages": [{"role": "user", "content": "shared cold prefix for ordering test follow up"}],
                "max_tokens": 1,
                "stream": false
            })),
        );
        assert_eq!(st2, 200);
        let evs = backend.events.lock().unwrap().clone();
        let prom_idx = evs.iter().position(|e| e == "promote:s_cold").expect("expected promote:s_cold");
        let first_bind = evs.iter().position(|e| e.starts_with("bind:s_cold:")).expect("expected bind:s_cold");
        assert!(first_bind < prom_idx, "bind:s_cold must strictly precede promote:s_cold: {evs:?}");
        assert!(
            !evs[prom_idx + 1..].iter().any(|e| e.starts_with("bind:s_cold:")),
            "no redundant bind:s_cold may run after promote:s_cold: {evs:?}"
        );

        // 2. Concurrent B=2 decode with distinct `max_tokens` (2 vs 5): verify `BatchDecodeItem`
        //    carries exact `max_tokens` and monotonic `step_idx` for each sequence!
        let h1 = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("X-Session-Id", "b_short")],
                Some(serde_json::json!({
                    "model": "batch-meta",
                    "messages": [{"role": "user", "content": "alpha concurrent batch item"}],
                    "max_tokens": 2,
                    "stream": false
                })),
            )
        });
        let h2 = thread::spawn(move || {
            http_json(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("X-Session-Id", "b_long")],
                Some(serde_json::json!({
                    "model": "batch-meta",
                    "messages": [{"role": "user", "content": "beta concurrent batch item"}],
                    "max_tokens": 5,
                    "stream": false
                })),
            )
        });
        let (sb1, rb1) = h1.join().unwrap();
        let (sb2, rb2) = h2.join().unwrap();
        assert_eq!(sb1, 200, "b_short failed: {rb1}");
        assert_eq!(sb2, 200, "b_long failed: {rb2}");
        assert_eq!(rb1["choices"][0]["finish_reason"], "length");
        assert_eq!(rb2["choices"][0]["finish_reason"], "length");
        let batches = backend.seen_batch_items.lock().unwrap().clone();
        for batch in &batches {
            for item in batch {
                if item.session_id == "b_short" {
                    assert_eq!(item.max_tokens, 2, "BatchDecodeItem must carry exact max_tokens for b_short");
                    assert!(item.step_idx < 2, "b_short step_idx must stay < max_tokens");
                } else if item.session_id == "b_long" {
                    assert_eq!(item.max_tokens, 5, "BatchDecodeItem must carry exact max_tokens for b_long");
                    assert!(item.step_idx < 5, "b_long step_idx must stay < max_tokens");
                }
            }
        }
        server.shutdown();
    }

    #[test]
    fn zero_gpu_tok0_and_speculative_kaze_stats_across_openai_anthropic_and_stats_endpoint() {
        use kaze_edge_pool::FinishReason;

        struct SpecMetricsBackend {
            base: SimBackend,
        }
        impl ServeBackend for SpecMetricsBackend {
            fn model_name(&self) -> &str {
                self.base.model_name()
            }
            fn total_routed_expert_bytes(&self) -> Option<u64> {
                self.base.total_routed_expert_bytes()
            }
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, ServeError> {
                self.base.tokenize(text)
            }
            fn detokenize(&self, token_id: u32) -> String {
                self.base.detokenize(token_id)
            }
            fn resize_vmm_state(
                &self,
                state_name: &str,
                target_bytes: u64,
                shrink_tail_first: bool,
            ) -> Result<u64, ServeError> {
                self.base.resize_vmm_state(state_name, target_bytes, shrink_tail_first)
            }
            fn sync_state_capacity_scalar(&self, state_name: &str, active_bytes: u64) -> Result<(), ServeError> {
                self.base.sync_state_capacity_scalar(state_name, active_bytes)
            }
            fn schedule_dram_write_through(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
            ) -> Result<(), ServeError> {
                self.base.schedule_dram_write_through(session_id, kv_bytes, gdn_bytes)
            }
            fn demote_session_to_dram(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
                already_written_through: bool,
            ) -> Result<(), ServeError> {
                self.base.demote_session_to_dram(session_id, kv_bytes, gdn_bytes, already_written_through)
            }
            fn promote_session_to_vram(
                &self,
                session_id: &str,
                kv_bytes: u64,
                gdn_bytes: u64,
            ) -> Result<(), ServeError> {
                self.base.promote_session_to_vram(session_id, kv_bytes, gdn_bytes)
            }
            fn spill_session_to_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.base.spill_session_to_nvme(session_id, path, total_bytes)
            }
            fn restore_session_from_nvme(
                &self,
                session_id: &str,
                path: &std::path::Path,
                total_bytes: u64,
            ) -> Result<u64, ServeError> {
                self.base.restore_session_from_nvme(session_id, path, total_bytes)
            }
            fn prefill_chunk(
                &self,
                session_id: &str,
                expected_prefix: &[u32],
                tokens: &[u32],
                token_offset: usize,
                is_final_chunk: bool,
                sampling: SamplingRequest,
                cancel: &std::sync::atomic::AtomicBool,
            ) -> Result<(), ServeError> {
                self.base.prefill_chunk(
                    session_id,
                    expected_prefix,
                    tokens,
                    token_offset,
                    is_final_chunk,
                    sampling,
                    cancel,
                )
            }
            fn default_speculative_draft_tokens(&self) -> usize {
                4
            }
            fn decode_step(
                &self,
                session_id: &str,
                step_idx: usize,
                max_tokens: usize,
                sampling: SamplingRequest,
            ) -> Result<DecodeStepOutput, ServeError> {
                self.base.decode_step(session_id, step_idx, max_tokens, sampling)
            }
            fn decode_batch(&self, items: &[BatchDecodeItem]) -> Result<Vec<BatchDecodeResult>, ServeError> {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    if item.step_idx == 0 {
                        // Zero-GPU-launch prefill-end `tok0`.
                        out.push(BatchDecodeResult {
                            session_id: item.session_id.clone(),
                            outputs: vec![DecodeStepOutput {
                                token_id: 100,
                                text: "t0".into(),
                                finish_reason: (item.max_tokens <= 1).then_some(FinishReason::Length),
                                logprob: None,
                            }],
                            exec_meta: DecodeExecutionMeta {
                                gpu_launched: false,
                                is_speculative: false,
                                spec_accepted_tokens: 0,
                            },
                        });
                    } else if item.max_burst > 1 {
                        // Speculative verify round accepting 3 tokens (total 1 + 3 = 4).
                        out.push(BatchDecodeResult {
                            session_id: item.session_id.clone(),
                            outputs: vec![
                                DecodeStepOutput {
                                    token_id: 101,
                                    text: " a".into(),
                                    finish_reason: None,
                                    logprob: None,
                                },
                                DecodeStepOutput {
                                    token_id: 102,
                                    text: " b".into(),
                                    finish_reason: None,
                                    logprob: None,
                                },
                                DecodeStepOutput {
                                    token_id: 103,
                                    text: " c".into(),
                                    finish_reason: Some(FinishReason::Stop),
                                    logprob: None,
                                },
                            ],
                            exec_meta: DecodeExecutionMeta {
                                gpu_launched: true,
                                is_speculative: true,
                                spec_accepted_tokens: 3,
                            },
                        });
                    } else {
                        // Standard non-speculative GPU decode step.
                        out.push(BatchDecodeResult {
                            session_id: item.session_id.clone(),
                            outputs: vec![DecodeStepOutput {
                                token_id: 200,
                                text: " plain".into(),
                                finish_reason: Some(FinishReason::Stop),
                                logprob: None,
                            }],
                            exec_meta: DecodeExecutionMeta {
                                gpu_launched: true,
                                is_speculative: false,
                                spec_accepted_tokens: 0,
                            },
                        });
                    }
                }
                Ok(out)
            }
        }

        let backend = Arc::new(SpecMetricsBackend { base: SimBackend::new("spec-metrics-model") });
        let server = ServeHandle::start(test_cfg(), backend).expect("start server");
        let addr = server.local_addr();

        // 1. Non-speculative request (`speculative_draft_tokens: 1`, 2 tokens: zero-GPU tok0 + 1 GPU step):
        //    `decode_steps_executed` must be 1 (NOT 2!), `decode_tokens_generated` = 2, and NO `kaze_stats`.
        let (s0, r0) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "plain_req")],
            Some(serde_json::json!({
                "model": "spec-metrics-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "speculative_draft_tokens": 1,
                "stream": false
            })),
        );
        assert_eq!(s0, 200, "plain request failed: {r0}");
        assert!(r0.get("kaze_stats").is_none(), "non-speculative OpenAI response must omit kaze_stats: {r0}");

        let (ss0, stats0) = http_json(addr, "GET", "/stats", &[], None);
        assert_eq!(ss0, 200, "/stats failed: {stats0}");
        assert_eq!(stats0["decode_steps_executed"], 1, "zero-GPU tok0 must NOT increment decode_steps_executed");
        assert_eq!(stats0["decode_tokens_generated"], 2);
        assert_eq!(stats0["spec_decode_steps"], 0);

        // 2. Speculative OpenAI request (tok0 + 1 spec round accepting 3 tokens -> mean_accept_len == 3.0):
        let (s1, r1) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Session-Id", "spec_oai")],
            Some(serde_json::json!({
                "model": "spec-metrics-model",
                "messages": [{"role": "user", "content": "speculate openai"}],
                "max_tokens": 8,
                "stream": false
            })),
        );
        assert_eq!(s1, 200, "spec OpenAI request failed: {r1}");
        assert_eq!(r1["kaze_stats"]["mean_accept_len"].as_f64(), Some(3.0));

        // 3. Speculative Anthropic request -> must also include `kaze_stats.mean_accept_len == 3.0`.
        let (s2, r2) = http_json(
            addr,
            "POST",
            "/v1/messages",
            &[("X-Session-Id", "spec_anth")],
            Some(serde_json::json!({
                "model": "spec-metrics-model",
                "messages": [{"role": "user", "content": "speculate anthropic"}],
                "max_tokens": 8,
                "stream": false
            })),
        );
        assert_eq!(s2, 200, "spec Anthropic request failed: {r2}");
        assert_eq!(r2["kaze_stats"]["mean_accept_len"].as_f64(), Some(3.0));

        // 4. `/stats` reports exact cumulative counters + `kaze_stats.mean_accept_len`.
        let (ss1, stats1) = http_json(addr, "GET", "/stats", &[], None);
        assert_eq!(ss1, 200);
        assert_eq!(stats1["decode_steps_executed"], 3, "1 plain + 2 spec GPU launches (3 zero-GPU tok0 excluded)");
        assert_eq!(stats1["decode_tokens_generated"], 10, "2 + 4 + 4 tokens generated");
        assert_eq!(stats1["spec_decode_steps"], 2);
        assert_eq!(stats1["spec_accepted_tokens"], 6);
        assert_eq!(stats1["mean_accept_len"].as_f64(), Some(3.0));
        assert_eq!(stats1["kaze_stats"]["mean_accept_len"].as_f64(), Some(3.0));

        server.shutdown();
    }
}
