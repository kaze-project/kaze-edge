//! Lightweight `axum` + `tokio` HTTP/1.1 + SSE single-user Agent server (`kern-edge-serve`)
//! wired end-to-end with `kern-edge-pool` (elastic `vram_vmm` ledger, Radix/Union-Find
//! eviction, `tool_calls` TTL / `stop` immediate DRAM demotion, `SpillCost` NVMe persistence,
//! anti-expert-union-avalanche concurrency gating, and two-speed chunked prefill
//! interleaving).
//!
//! Supported endpoints:
//! - OpenAI-compatible: `POST /v1/chat/completions` (`stream: true` SSE & `stream: false` JSON)
//! - Anthropic-compatible: `POST /v1/messages` (`stream: true` SSE & `stream: false` JSON)
//! - Frontend oracle & pool control: `POST /v1/kv/warm`, `POST /v1/kv/blur`,
//!   `POST /v1/vram`, `GET /v1/models`, `GET /v1/pool/status`, `GET /health`

#![forbid(unsafe_code)]

pub mod actor;
pub mod backend;
pub mod chat;
pub mod http;
pub mod parsers;
pub mod protocol;
pub mod tokenizer;

pub use actor::{GenerateCommand, SchedulerHandle, StreamEvent, ACTOR_COMMAND_QUEUE_CAPACITY, MAX_TOKENS_LIMIT};
pub use backend::{BackendCapabilities, DecodeStepOutput, SamplingRequest, ServeBackend, SimBackend, SimTrace};
pub use chat::{ChatRenderOptions, ChatRenderer};
pub use http::{build_router, run_server, start_server, AppState, CancelOnDropStream, ServeHandle};
pub use parsers::{
    parse_assistant_output, parse_assistant_output_with_options, ParsedAssistantOutput, ParsedToolCall,
    ReasoningParserKind, StreamDelta, StreamOutputParser, ToolParserKind, REASONING_CLOSE_TAG, REASONING_OPEN_TAG,
};
pub use protocol::{
    AnthropicMessagesRequest, ChatMessage, ContentBlock, KvControlRequest, MessageContent, OpenAiChatRequest,
    PoolStatusResponse, ServeStatsSnapshot, SessionStatusEntry, StopCondition, StreamOptions, VmmStatusSnapshot,
    VramControlRequest, VramControlResponse,
};
pub use tokenizer::{EdgeTokenizer, StreamDecoder};

use kern_edge_manifest::{MachineConfig, Protocol, Verified, SCHEMA_VERSION};
use kern_edge_pool::{ConcurrencyGateConfig, LifecycleConfig, PoolError, PrefillSlicerConfig, VmmLedgerConfig};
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

/// Server runtime configuration (host/port, anti-avalanche cap, and `kern-edge-pool` settings).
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
        }
    }
}

impl ServeConfig {
    /// Derives a pure-CPU [`ServeConfig`] directly from a statically [`Verified`] manifest and
    /// its projected [`Protocol`], wiring [`VmmLedgerConfig::from_protocol`],
    /// [`LifecycleConfig::from_protocol`], and [`ConcurrencyGateConfig::from_protocol`].
    pub fn from_protocol(
        verified: &Verified,
        proto: &Protocol,
        host: String,
        port: u16,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
        dram_budget_bytes: u64,
    ) -> Self {
        Self::from_protocol_with_machine(
            verified,
            proto,
            None,
            host,
            port,
            total_vmm_bytes,
            vmm_granularity_bytes,
            dram_budget_bytes,
        )
    }

    /// Derives a pure-CPU [`ServeConfig`] from a statically [`Verified`] manifest, its projected
    /// [`Protocol`], and optional `machine.toml` calibration/bandwidth overrides, wiring
    /// [`VmmLedgerConfig::from_protocol_with_machine`], [`LifecycleConfig::from_protocol_with_machine`],
    /// and [`ConcurrencyGateConfig::from_protocol`].
    pub fn from_protocol_with_machine(
        verified: &Verified,
        proto: &Protocol,
        machine: Option<&MachineConfig>,
        host: String,
        port: u16,
        total_vmm_bytes: u64,
        vmm_granularity_bytes: u64,
        dram_budget_bytes: u64,
    ) -> Self {
        let vmm_config = VmmLedgerConfig::from_protocol_with_machine(
            verified,
            proto,
            machine,
            total_vmm_bytes,
            vmm_granularity_bytes,
        );
        let mut lifecycle_config = LifecycleConfig::from_protocol_with_machine(verified, proto, machine);
        lifecycle_config.dram_budget_bytes = dram_budget_bytes;
        let gate_config = ConcurrencyGateConfig::from_protocol(proto);
        let max_concurrent_offload = gate_config.hard_max_batch.max(1);
        Self { host, port, max_concurrent_offload, vmm_config, lifecycle_config, gate_config, ..Self::default() }
    }
}

/// Returns a human-readable readiness banner string for `kern-edge serve`.
pub fn describe_server(model: &str, cfg: &ServeConfig) -> String {
    format!("kern-edge-serve ({SCHEMA_VERSION}) model={model} bind={}:{}", cfg.host, cfg.port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_edge_manifest::{ChatConfig, ReasoningParser, SpillPolicy, ToolParser};
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::path::PathBuf;
    use std::sync::Arc;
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

        let (_, status2) = http_json(addr, "GET", "/v1/pool/status", &[], None);
        let tab_tool = status2["sessions"].as_array().unwrap().iter().find(|s| s["session_id"] == "tab_tool").unwrap();
        assert_eq!(tab_tool["state"]["kind"], "tool_calls_pinned");
        assert_eq!(tab_tool["state"]["write_through_done"], true);
        assert_eq!(tab_tool["vram_pinned"], true);
        assert!(status2["vram_vmm"]["expert_cache_bytes"].as_u64().unwrap() < 16 * GIB);

        let trace = backend.trace_snapshot();
        assert!(!trace.demotes.is_empty());
        assert!(!trace.promotes.is_empty());
        assert!(!trace.write_throughs.is_empty());

        server.shutdown();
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

        let trace = backend.trace_snapshot();
        assert!(!trace.nvme_spills.is_empty());
        assert!(!trace.nvme_restores.is_empty());

        server.shutdown();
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
    fn http_parsers_qwen3_coder_hermes_and_think_tags_non_stream_and_sse() {
        // 1. qwen3_coder XML tool calls + think_tags reasoning (OpenAI JSON + OpenAI SSE + Anthropic JSON + Anthropic SSE)
        let chunks = vec![
            "<thi".to_string(),
            "nk>plan step".to_string(),
            "</think>\nChecking file.\n<tool_".to_string(),
            "call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>"
                .to_string(),
        ];
        let qwen3_cfg = ChatConfig {
            tool_parser: Some(ToolParser::Qwen3Coder),
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_call_end_token: Some("</tool_call>".into()),
        };
        let backend = Arc::new(SimBackend::new(TEST_MODEL).with_chat_config(qwen3_cfg).with_reply_chunks(chunks));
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

        // 2. Hermes JSON tool parser (non-stream + SSE)
        let hermes_chunks = vec![
            "<tool_call>\n{\"name\":\"list_dir\",".to_string(),
            "\"arguments\":{\"path\":\".\"}}\n</tool_call>".to_string(),
        ];
        let hermes_backend = Arc::new(
            SimBackend::new(TEST_MODEL)
                .with_chat_config(ChatConfig {
                    tool_parser: Some(ToolParser::Hermes),
                    reasoning_parser: Some(ReasoningParser::None),
                    tool_call_end_token: None,
                })
                .with_reply_chunks(hermes_chunks),
        );
        let server2 = ServeHandle::start(test_cfg(), hermes_backend).expect("start hermes server");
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
        let Ok(weights_dir_str) = std::env::var("KERN_EDGE_TEST_WEIGHTS") else {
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

        let (prompt_tokens, history_tokens) =
            renderer.render_with_history_split(&tokenizer, &messages, &opts).expect("dual render history split");
        let history_tokens = history_tokens.expect("multi-turn prompt must have Some(history_tokens)");
        assert!(history_tokens > 0, "multi-turn prompt must have non-zero history_tokens");
        assert!(
            history_tokens < prompt_tokens.len(),
            "history_tokens ({history_tokens}) must be strictly less than total prompt_tokens ({})",
            prompt_tokens.len()
        );

        // Single-message prompt must return history_tokens = None so Radix prefix reuse stays active.
        let (_, single_hist) = renderer
            .render_with_history_split(&tokenizer, &messages[..1], &opts)
            .expect("single-turn render history split");
        assert_eq!(single_hist, None);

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

        let expected_sampling =
            SamplingRequest { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, seed: Some(12345) };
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
            fn total_routed_expert_bytes(&self) -> u64 {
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
                self.inner.prefill_chunk(session_id, expected_prefix, tokens, token_offset, is_final_chunk, sampling)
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
            ) -> Result<(), ServeError> {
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
            fn total_routed_expert_bytes(&self) -> u64 {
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
            ) -> Result<(), ServeError> {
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
        assert_eq!(anth_body["error"]["type"], "api_error");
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
            fn total_routed_expert_bytes(&self) -> u64 {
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
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, expected_prefix, toks, off, fin, s)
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
                        Some(kern_edge_pool::FinishReason::Stop)
                    } else if idx + 1 >= max_tokens {
                        Some(kern_edge_pool::FinishReason::Length)
                    } else {
                        None
                    };
                    out.push(DecodeStepOutput {
                        token_id: 500 + idx as u32,
                        text: pieces[idx].into(),
                        finish_reason: fr,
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
            fn total_routed_expert_bytes(&self) -> u64 {
                self.inner.total_routed_expert_bytes()
            }
            fn capabilities(&self) -> BackendCapabilities {
                BackendCapabilities {
                    max_resident_slots: 1,
                    supports_batched_decode: false,
                    supports_device_state_demote: false,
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
            ) -> Result<(), ServeError> {
                self.inner.prefill_chunk(sid, ep, toks, off, fin, s)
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
                    DecodeStepOutput { token_id: 10, text: "A".into(), finish_reason: None },
                    DecodeStepOutput { token_id: 11, text: "B".into(), finish_reason: None },
                    DecodeStepOutput { token_id: 12, text: "C".into(), finish_reason: None },
                ])
            }
            fn on_generation_truncated(&self, _sid: &str, _accepted: usize) {
                self.truncated_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
        assert_eq!(backend.truncated_calls.load(std::sync::atomic::Ordering::Relaxed), 1);

        server.shutdown();
    }
}
