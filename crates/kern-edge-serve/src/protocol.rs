//! OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`,
//! `/v1/messages/count_tokens`), and control-plane (`/v1/kv/warm`, `/v1/kv/blur`,
//! `/v1/vram`, `/v1/models`, `/v1/models/{id}`, `/v1/pool/status`, `/health`) wire DTOs,
//! canonical message conversion, and JSON/SSE formatters.

use crate::backend::TokenLogprob;
use crate::parsers::{ParsedAssistantOutput, ParsedToolCall};
use kern_edge_pool::{FinishReason, PoolAction, RequestPriority, SessionState};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Deserializes an omitted field or explicit JSON `null` into `T::default()`.
pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    let opt = Option::<T>::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

/// OpenAI `stop` parameter accepting either a single string or a list of stop sequences.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum StopCondition {
    Single(String),
    Multiple(Vec<String>),
}

impl StopCondition {
    /// Normalizes into a list of non-empty stop sequence strings.
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopCondition::Single(s) if !s.is_empty() => vec![s],
            StopCondition::Single(_) => Vec::new(),
            StopCondition::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

/// Maps optional `"foreground"` / `"background"` priority header/field into [`RequestPriority`].
pub fn parse_request_priority(raw: Option<&str>) -> RequestPriority {
    match raw.map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("background") || s.eq_ignore_ascii_case("low") => RequestPriority::Background,
        _ => RequestPriority::Foreground,
    }
}

/// Message content accepting a plain string, an array of content blocks (Anthropic & OpenAI
/// Agent SDKs), or `null` (common on assistant tool-call messages).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
    #[default]
    Null,
}

impl MessageContent {
    /// Flattens textual parts of this content into a single string (joining multi-block text with `"\n"`).
    pub fn flatten_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Blocks(blocks) => {
                let parts: Vec<&str> = blocks.iter().filter_map(|b| b.text.as_deref()).collect();
                parts.join("\n")
            }
            MessageContent::Null => String::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            MessageContent::Text(s) => s.is_empty(),
            MessageContent::Blocks(b) => b.is_empty(),
            MessageContent::Null => true,
        }
    }
}

/// Structured content block supporting text, thinking, Anthropic `tool_use` / `tool_result`,
/// and multimodal parts (`image`, `image_url`, `video`, `audio`).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ContentBlock {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_use_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// OpenAI / Anthropic chat message supporting text, multi-part content, tool calls,
/// tool results, and optional reasoning content.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: MessageContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// OpenAI SSE streaming options (`stream_options`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// Request payload for `POST /v1/chat/completions` (OpenAI-compatible).
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub min_tokens: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub ignore_eos: bool,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    #[serde(default)]
    pub stop: Option<StopCondition>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub priority: Option<String>,
    /// Optional explicit session ID (also accepted via `X-Session-Id` HTTP header).
    #[serde(default)]
    pub session_id: Option<String>,
    /// Optional lossless speculative draft width (`1` = standard, `4..=8` = multi-token speculative step).
    #[serde(default)]
    pub speculative_draft_tokens: Option<usize>,
}

/// Prompt input accepted by `POST /v1/completions` (string, single-element string array,
/// or pre-tokenized token ID list).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Single(String),
    Multiple(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatches(Vec<Vec<u32>>),
}

/// Request payload for `POST /v1/completions` (OpenAI legacy text completions for eval harnesses).
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: CompletionPrompt,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub min_tokens: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub ignore_eos: bool,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub logprobs: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub echo: bool,
    #[serde(default)]
    pub stop: Option<StopCondition>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub priority: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub speculative_draft_tokens: Option<usize>,
}

/// Request payload for `POST /v1/messages` (Anthropic-compatible).
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<MessageContent>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub min_tokens: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub ignore_eos: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stop_sequences: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stream: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub priority: Option<String>,
    /// Optional explicit session ID (also accepted via `X-Session-Id` HTTP header).
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub speculative_draft_tokens: Option<usize>,
}

/// Request payload for `POST /v1/messages/count_tokens` (Anthropic context pre-flight).
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicCountTokensRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<MessageContent>,
    pub messages: Vec<ChatMessage>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

/// Request payload for `POST /v1/kv/warm` and `POST /v1/kv/blur`.
#[derive(Debug, Clone, Deserialize)]
pub struct KvControlRequest {
    pub session_id: String,
}

/// Request payload for `POST /v1/vram` elastic VRAM reservation.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VramControlRequest {
    pub reserve_mib: u64,
}

/// Response payload returned by `POST /v1/vram`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VramControlResponse {
    pub reserve_mib: u64,
    pub vmm_total_bytes: u64,
    pub expert_cache_bytes: u64,
    pub expert_residency: Option<f64>,
    pub offload_frac_q16: u32,
    pub promote_min_k: u32,
}

/// Extracts `enable_thinking` from Anthropic's `thinking` object (`{"type": "enabled"|"disabled"}`).
pub fn extract_anthropic_enable_thinking(thinking: Option<&Value>) -> Option<bool> {
    match thinking? {
        Value::Bool(b) => Some(*b),
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("enabled") | Some("adaptive") => Some(true),
            Some("disabled") => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Normalizes Anthropic tool definitions (`{"name", "description", "input_schema"}`) into
/// OpenAI/HF function tool schemas (`{"type": "function", "function": {"name", "description", "parameters"}}`).
pub fn canonicalize_anthropic_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let Some(obj) = tool.as_object() else {
                return tool.clone();
            };
            if obj.get("type").and_then(Value::as_str) == Some("function") && obj.contains_key("function") {
                return tool.clone();
            }
            if obj.contains_key("name") && obj.contains_key("input_schema") {
                let mut func = Map::new();
                if let Some(n) = obj.get("name") {
                    func.insert("name".to_string(), n.clone());
                }
                if let Some(d) = obj.get("description") {
                    func.insert("description".to_string(), d.clone());
                }
                if let Some(schema) = obj.get("input_schema") {
                    func.insert("parameters".to_string(), schema.clone());
                }
                return json!({
                    "type": "function",
                    "function": Value::Object(func),
                });
            }
            tool.clone()
        })
        .collect()
}

fn canonical_role(role: &str) -> &str {
    if role == "developer" {
        "system"
    } else {
        role
    }
}

/// Converts OpenAI or Anthropic [`ChatMessage`] slices into canonical HuggingFace Jinja2
/// chat-template message JSON objects:
/// - Normalizes OpenAI `"role": "developer"` to `"system"`.
/// - Expands Anthropic `thinking` blocks into `reasoning_content`, `tool_use` blocks into
///   `tool_calls`, and `tool_result` blocks into `role: "tool"` messages (preserving
///   `is_error` and non-text content blocks, while filtering opaque `redacted_thinking`).
/// - Normalizes stringified JSON `tool_calls[].function.arguments` into JSON objects so
///   HuggingFace templates inspecting `arguments is mapping` render cleanly.
pub fn canonicalize_messages(system: Option<&MessageContent>, messages: &[ChatMessage]) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len() + usize::from(system.is_some()));

    if let Some(sys) = system {
        if !sys.is_empty() {
            out.push(json!({
                "role": "system",
                "content": message_content_to_value(sys),
            }));
        }
    }

    for msg in messages {
        match &msg.content {
            MessageContent::Blocks(blocks) => canonicalize_block_message(msg, blocks, &mut out),
            _ => {
                let mut obj = Map::new();
                obj.insert("role".to_string(), Value::String(canonical_role(&msg.role).to_string()));
                obj.insert("content".to_string(), message_content_to_value(&msg.content));
                if let Some(ref name) = msg.name {
                    obj.insert("name".to_string(), Value::String(name.clone()));
                }
                if let Some(ref tcid) = msg.tool_call_id {
                    obj.insert("tool_call_id".to_string(), Value::String(tcid.clone()));
                }
                if let Some(ref rc) = msg.reasoning_content {
                    obj.insert("reasoning_content".to_string(), Value::String(rc.clone()));
                }
                if let Some(ref tcs) = msg.tool_calls {
                    obj.insert("tool_calls".to_string(), Value::Array(normalize_tool_calls(tcs)));
                }
                out.push(Value::Object(obj));
            }
        }
    }
    out
}

fn canonicalize_block_message(msg: &ChatMessage, blocks: &[ContentBlock], out: &mut Vec<Value>) {
    let mut reasoning_parts = Vec::new();
    let mut tool_calls_from_blocks = Vec::new();
    let mut tool_result_msgs = Vec::new();
    let mut remaining_blocks = Vec::new();
    let mut all_text_only = true;

    for b in blocks {
        match b.kind.as_str() {
            "thinking" => {
                if let Some(t) = b.thinking.as_ref().or(b.text.as_ref()) {
                    reasoning_parts.push(t.clone());
                }
            }
            "redacted_thinking" => {
                // Encrypted Anthropic `redacted_thinking` blobs must not pollute visible `content`
                // or break string-only template rendering.
            }
            "tool_use" => {
                let args = b.input.clone().unwrap_or_else(|| json!({}));
                let mut tc = Map::new();
                if let Some(ref id) = b.id {
                    tc.insert("id".to_string(), Value::String(id.clone()));
                }
                tc.insert("type".to_string(), Value::String("function".to_string()));
                tc.insert(
                    "function".to_string(),
                    json!({
                        "name": b.name.clone().unwrap_or_default(),
                        "arguments": normalize_arguments_value(&args),
                    }),
                );
                tool_calls_from_blocks.push(Value::Object(tc));
            }
            "tool_result" => {
                let mut tr = Map::new();
                tr.insert("role".to_string(), Value::String("tool".to_string()));
                if let Some(ref tid) = b.tool_use_id {
                    tr.insert("tool_call_id".to_string(), Value::String(tid.clone()));
                }
                if b.is_error == Some(true) {
                    tr.insert("is_error".to_string(), Value::Bool(true));
                }
                let tr_content = match &b.content {
                    Some(Value::String(s)) => Value::String(s.clone()),
                    Some(Value::Array(arr)) => {
                        let all_text = !arr.is_empty()
                            && arr.iter().all(|item| {
                                item.is_string()
                                    || (item.get("type").and_then(Value::as_str).is_none_or(|t| t == "text")
                                        && item.get("text").and_then(Value::as_str).is_some())
                            });
                        if all_text {
                            let parts: Vec<&str> = arr
                                .iter()
                                .filter_map(|item| item.get("text").and_then(Value::as_str).or_else(|| item.as_str()))
                                .collect();
                            Value::String(parts.join("\n"))
                        } else {
                            Value::Array(arr.clone())
                        }
                    }
                    Some(other) => other.clone(),
                    None => Value::String(b.text.clone().unwrap_or_default()),
                };
                tr.insert("content".to_string(), tr_content);
                tool_result_msgs.push(Value::Object(tr));
            }
            "text" | "" => {
                remaining_blocks.push(b);
            }
            _ => {
                all_text_only = false;
                remaining_blocks.push(b);
            }
        }
    }

    // Emit expanded Anthropic `tool_result` blocks as standard `role: "tool"` messages.
    if !tool_result_msgs.is_empty() {
        out.extend(tool_result_msgs);
        if remaining_blocks.is_empty() && tool_calls_from_blocks.is_empty() && reasoning_parts.is_empty() {
            return;
        }
    }

    let mut obj = Map::new();
    obj.insert("role".to_string(), Value::String(canonical_role(&msg.role).to_string()));
    if remaining_blocks.is_empty() {
        obj.insert("content".to_string(), Value::String(String::new()));
    } else if all_text_only {
        let parts: Vec<&str> = remaining_blocks.iter().filter_map(|b| b.text.as_deref()).collect();
        obj.insert("content".to_string(), Value::String(parts.join("\n")));
    } else {
        let arr: Vec<Value> = remaining_blocks.iter().filter_map(|b| serde_json::to_value(b).ok()).collect();
        obj.insert("content".to_string(), Value::Array(arr));
    }

    if let Some(ref name) = msg.name {
        obj.insert("name".to_string(), Value::String(name.clone()));
    }
    if let Some(ref tcid) = msg.tool_call_id {
        obj.insert("tool_call_id".to_string(), Value::String(tcid.clone()));
    }
    if let Some(ref rc) = msg.reasoning_content {
        obj.insert("reasoning_content".to_string(), Value::String(rc.clone()));
    } else if !reasoning_parts.is_empty() {
        obj.insert("reasoning_content".to_string(), Value::String(reasoning_parts.join("\n")));
    }

    let mut merged_calls = msg.tool_calls.as_deref().map(normalize_tool_calls).unwrap_or_default();
    merged_calls.extend(tool_calls_from_blocks);
    if !merged_calls.is_empty() {
        obj.insert("tool_calls".to_string(), Value::Array(merged_calls));
    }

    out.push(Value::Object(obj));
}

fn message_content_to_value(content: &MessageContent) -> Value {
    match content {
        MessageContent::Text(s) => Value::String(s.clone()),
        MessageContent::Blocks(blocks) => {
            if blocks.iter().all(|b| b.kind == "text" || b.kind.is_empty()) {
                Value::String(content.flatten_text())
            } else {
                Value::Array(blocks.iter().filter_map(|b| serde_json::to_value(b).ok()).collect())
            }
        }
        MessageContent::Null => Value::String(String::new()),
    }
}

fn normalize_tool_calls(tool_calls: &[Value]) -> Vec<Value> {
    tool_calls
        .iter()
        .map(|tc| {
            let mut cloned = tc.clone();
            if let Some(obj) = cloned.as_object_mut() {
                if let Some(func) = obj.get_mut("function").and_then(Value::as_object_mut) {
                    if let Some(args) = func.get("arguments").cloned() {
                        func.insert("arguments".to_string(), normalize_arguments_value(&args));
                    }
                } else if let Some(args) = obj.get("arguments").cloned() {
                    obj.insert("arguments".to_string(), normalize_arguments_value(&args));
                }
            }
            cloned
        })
        .collect()
}

fn normalize_arguments_value(val: &Value) -> Value {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                json!({})
            } else if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                if parsed.is_object() {
                    parsed
                } else {
                    val.clone()
                }
            } else {
                val.clone()
            }
        }
        Value::Null => json!({}),
        other => other.clone(),
    }
}

/// Renders messages into a single deterministic ChatML prompt string (fallback when no
/// `ChatRenderer` is attached to the backend).
pub fn render_chat_prompt(system: Option<&MessageContent>, messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    if let Some(sys) = system {
        let txt = sys.flatten_text();
        if !txt.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(&txt);
            out.push_str("<|im_end|>\n");
        }
    }
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content.flatten_text());
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Maps `kern_edge_pool::FinishReason` to OpenAI `finish_reason` string.
pub fn openai_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Length => "length",
    }
}

/// Maps `kern_edge_pool::FinishReason` to Anthropic `stop_reason` string.
pub fn anthropic_stop_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => "end_turn",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Length => "max_tokens",
    }
}

/// Formats one OpenAI `logprobs.content[]` entry from a [`TokenLogprob`].
pub fn format_openai_logprob_content_entry(lp: &TokenLogprob) -> Value {
    let top: Vec<Value> = lp
        .top_logprobs
        .iter()
        .map(|entry| {
            json!({
                "token": entry.token,
                "logprob": entry.logprob,
                "bytes": entry.token.as_bytes(),
            })
        })
        .collect();
    json!({
        "token": lp.token,
        "logprob": lp.logprob,
        "bytes": lp.token.as_bytes(),
        "top_logprobs": top,
    })
}

/// Formats one OpenAI SSE `chat.completion.chunk` JSON payload for visible content text.
pub fn format_openai_sse_delta_payload(
    req_id: &str,
    created: u64,
    model: &str,
    delta_text: &str,
    include_role: bool,
) -> Value {
    format_openai_sse_delta_payload_with_logprob(req_id, created, model, delta_text, include_role, None)
}

/// Formats one OpenAI SSE `chat.completion.chunk` JSON payload with optional per-token logprobs.
pub fn format_openai_sse_delta_payload_with_logprob(
    req_id: &str,
    created: u64,
    model: &str,
    delta_text: &str,
    include_role: bool,
    logprob: Option<&TokenLogprob>,
) -> Value {
    let delta = if include_role {
        json!({ "role": "assistant", "content": delta_text })
    } else {
        json!({ "content": delta_text })
    };
    let mut choice = json!({
        "index": 0,
        "delta": delta,
        "finish_reason": Value::Null
    });
    if let Some(lp) = logprob {
        choice["logprobs"] = json!({ "content": [format_openai_logprob_content_entry(lp)] });
    }
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [choice]
    })
}

/// Formats an initial OpenAI SSE role-only chunk emitted on 0-token EOS responses so clients
/// always observe `"role": "assistant"`.
pub fn format_openai_sse_role_payload(req_id: &str, created: u64, model: &str) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": "" },
            "finish_reason": Value::Null
        }]
    })
}

/// Formats an incremental OpenAI SSE `chat.completion.chunk` opening a tool call header.
pub fn format_openai_sse_tool_call_start_payload(
    req_id: &str,
    created: u64,
    model: &str,
    tool_index: usize,
    id: &str,
    name: &str,
    include_role: bool,
) -> Value {
    let tc_val = json!({
        "index": tool_index,
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": "",
        }
    });
    let delta = if include_role {
        json!({ "role": "assistant", "tool_calls": [tc_val] })
    } else {
        json!({ "tool_calls": [tc_val] })
    };
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null
        }]
    })
}

/// Formats an incremental OpenAI SSE `chat.completion.chunk` streaming tool call `arguments`.
pub fn format_openai_sse_tool_call_args_delta_payload(
    req_id: &str,
    created: u64,
    model: &str,
    tool_index: usize,
    args_delta: &str,
) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": tool_index,
                    "function": {
                        "arguments": args_delta,
                    }
                }]
            },
            "finish_reason": Value::Null
        }]
    })
}

/// Formats one OpenAI SSE `chat.completion.chunk` JSON payload for `reasoning_content`.
pub fn format_openai_sse_reasoning_payload(
    req_id: &str,
    created: u64,
    model: &str,
    reasoning_delta: &str,
    include_role: bool,
) -> Value {
    let delta = if include_role {
        json!({ "role": "assistant", "reasoning_content": reasoning_delta })
    } else {
        json!({ "reasoning_content": reasoning_delta })
    };
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null
        }]
    })
}

/// Formats one OpenAI SSE `chat.completion.chunk` JSON payload for a structured tool call.
pub fn format_openai_sse_tool_call_payload(
    req_id: &str,
    created: u64,
    model: &str,
    tool_index: usize,
    tc: &ParsedToolCall,
    include_role: bool,
) -> Value {
    let tc_val = json!({
        "index": tool_index,
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments,
        }
    });
    let delta = if include_role {
        json!({ "role": "assistant", "tool_calls": [tc_val] })
    } else {
        json!({ "tool_calls": [tc_val] })
    };
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null
        }]
    })
}

/// Formats the terminal OpenAI SSE `chat.completion.chunk` payload carrying `finish_reason`.
pub fn format_openai_sse_done_payload(
    req_id: &str,
    created: u64,
    model: &str,
    finish_reason: FinishReason,
    session_id: &str,
) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "session_id": session_id,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": openai_finish_reason(finish_reason)
        }]
    })
}

/// Formats the final OpenAI SSE `chat.completion.chunk` usage payload emitted before `[DONE]`
/// when `stream_options.include_usage` is `true`.
#[allow(clippy::too_many_arguments)]
pub fn format_openai_sse_usage_payload(
    req_id: &str,
    created: u64,
    model: &str,
    session_id: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "session_id": session_id,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens),
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens
            }
        }
    })
}

/// Formats a non-streaming OpenAI `chat.completion` JSON response with optional
/// `reasoning_content`, structured `tool_calls`, and optional `logprobs`.
#[allow(clippy::too_many_arguments)]
pub fn format_openai_parsed_json_response(
    req_id: &str,
    created: u64,
    model: &str,
    session_id: &str,
    parsed: &ParsedAssistantOutput,
    finish_reason: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    format_openai_parsed_json_response_with_logprobs(
        req_id,
        created,
        model,
        session_id,
        parsed,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        None,
    )
}

/// Formats a non-streaming OpenAI `chat.completion` JSON response with optional `logprobs`.
#[allow(clippy::too_many_arguments)]
pub fn format_openai_parsed_json_response_with_logprobs(
    req_id: &str,
    created: u64,
    model: &str,
    session_id: &str,
    parsed: &ParsedAssistantOutput,
    finish_reason: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    logprobs: Option<&[TokenLogprob]>,
) -> Value {
    let mut msg = Map::new();
    msg.insert("role".to_string(), Value::String("assistant".to_string()));
    if !parsed.tool_calls.is_empty() && parsed.content.is_empty() {
        msg.insert("content".to_string(), Value::Null);
    } else {
        msg.insert("content".to_string(), Value::String(parsed.content.clone()));
    }
    if let Some(ref reasoning) = parsed.reasoning {
        msg.insert("reasoning_content".to_string(), Value::String(reasoning.clone()));
    }
    if !parsed.tool_calls.is_empty() {
        let calls: Vec<Value> = parsed
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                })
            })
            .collect();
        msg.insert("tool_calls".to_string(), Value::Array(calls));
    }

    let logprobs_val = match logprobs {
        Some(items) => {
            let content: Vec<Value> = items.iter().map(format_openai_logprob_content_entry).collect();
            json!({ "content": content })
        }
        None => Value::Null,
    };

    json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "session_id": session_id,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "logprobs": logprobs_val,
            "finish_reason": openai_finish_reason(finish_reason)
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens
            }
        }
    })
}

/// Formats OpenAI legacy `/v1/completions` `logprobs` object.
pub fn format_openai_completion_logprobs(items: &[TokenLogprob], base_offset: usize) -> Value {
    let mut tokens = Vec::with_capacity(items.len());
    let mut token_logprobs = Vec::with_capacity(items.len());
    let mut top_logprobs = Vec::with_capacity(items.len());
    let mut text_offset = Vec::with_capacity(items.len());
    let mut cursor = base_offset;
    for lp in items {
        tokens.push(Value::String(lp.token.clone()));
        token_logprobs.push(json!(lp.logprob));
        text_offset.push(json!(cursor));
        cursor += lp.token.len();
        let mut top_map = Map::new();
        for entry in &lp.top_logprobs {
            top_map.insert(entry.token.clone(), json!(entry.logprob));
        }
        top_logprobs.push(Value::Object(top_map));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

/// Formats a non-streaming OpenAI `text_completion` JSON response for `POST /v1/completions`.
#[allow(clippy::too_many_arguments)]
pub fn format_openai_completion_json_response(
    req_id: &str,
    created: u64,
    model: &str,
    session_id: &str,
    text: &str,
    finish_reason: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    logprobs: Option<&[TokenLogprob]>,
    logprob_base_offset: usize,
) -> Value {
    let lp_val = logprobs.map_or(Value::Null, |items| format_openai_completion_logprobs(items, logprob_base_offset));
    json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "session_id": session_id,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": lp_val,
            "finish_reason": openai_finish_reason(finish_reason)
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens),
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens
            }
        }
    })
}

/// Formats one streaming SSE chunk for `POST /v1/completions`.
pub fn format_openai_completion_sse_chunk(
    req_id: &str,
    created: u64,
    model: &str,
    text: &str,
    finish_reason: Option<FinishReason>,
    logprob: Option<&TokenLogprob>,
    text_offset: usize,
) -> Value {
    let lp_val =
        logprob.map_or(Value::Null, |lp| format_openai_completion_logprobs(std::slice::from_ref(lp), text_offset));
    json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": lp_val,
            "finish_reason": finish_reason.map(openai_finish_reason)
        }]
    })
}

/// Formats the final SSE usage chunk for `POST /v1/completions` when `stream_options.include_usage` is true.
#[allow(clippy::too_many_arguments)]
pub fn format_openai_completion_sse_usage(
    req_id: &str,
    created: u64,
    model: &str,
    session_id: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "session_id": session_id,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens),
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens
            }
        }
    })
}

/// Builds the Anthropic SSE `message_start` payload with spec-compliant additive usage
/// (`input_tokens = prompt_tokens - cached_tokens`, `cache_creation_input_tokens = 0`,
/// `cache_read_input_tokens = cached_tokens`).
pub fn format_anthropic_message_start_payload(
    req_id: &str,
    model: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model,
            "stop_reason": Value::Null,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": cached_tokens,
                "output_tokens": 0
            }
        }
    })
}

/// Builds the Anthropic SSE `content_block_start` payload for `text`, `thinking`, or `tool_use`.
pub fn format_anthropic_block_start_payload(index: usize, content_block: Value) -> Value {
    json!({
        "type": "content_block_start",
        "index": index,
        "content_block": content_block
    })
}

/// Builds the Anthropic SSE `content_block_delta` payload.
pub fn format_anthropic_block_delta_payload(index: usize, delta: Value) -> Value {
    json!({
        "type": "content_block_delta",
        "index": index,
        "delta": delta
    })
}

/// Builds the Anthropic SSE `content_block_stop` payload.
pub fn format_anthropic_block_stop_payload(index: usize) -> Value {
    json!({
        "type": "content_block_stop",
        "index": index
    })
}

/// Builds the Anthropic SSE `message_delta` payload.
pub fn format_anthropic_message_delta_payload(
    finish_reason: FinishReason,
    stop_sequence: Option<&str>,
    output_tokens: usize,
) -> Value {
    let (stop_reason, stop_seq_val) = if finish_reason == FinishReason::Stop {
        if let Some(seq) = stop_sequence {
            ("stop_sequence", Value::String(seq.to_string()))
        } else {
            (anthropic_stop_reason(finish_reason), Value::Null)
        }
    } else {
        (anthropic_stop_reason(finish_reason), Value::Null)
    };
    json!({
        "type": "message_delta",
        "delta": {
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq_val
        },
        "usage": {
            "output_tokens": output_tokens
        }
    })
}

/// Formats a non-streaming Anthropic `/v1/messages` JSON response emitting `thinking`, `text`,
/// and `tool_use` content blocks when present.
#[allow(clippy::too_many_arguments)]
pub fn format_anthropic_parsed_json_response(
    req_id: &str,
    model: &str,
    session_id: &str,
    parsed: &ParsedAssistantOutput,
    finish_reason: FinishReason,
    stop_sequence: Option<&str>,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    let mut blocks = Vec::new();
    if let Some(ref thinking) = parsed.reasoning {
        if !thinking.is_empty() {
            blocks.push(json!({
                "type": "thinking",
                "thinking": thinking,
                "signature": ""
            }));
        }
    }
    if !parsed.content.is_empty() || (blocks.is_empty() && parsed.tool_calls.is_empty()) {
        blocks.push(json!({
            "type": "text",
            "text": parsed.content
        }));
    }
    for tc in &parsed.tool_calls {
        let input: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input
        }));
    }

    let (stop_reason, stop_seq_val) = if finish_reason == FinishReason::Stop {
        if let Some(seq) = stop_sequence {
            ("stop_sequence", Value::String(seq.to_string()))
        } else {
            (anthropic_stop_reason(finish_reason), Value::Null)
        }
    } else {
        (anthropic_stop_reason(finish_reason), Value::Null)
    };

    json!({
        "id": req_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "session_id": session_id,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_seq_val,
        "usage": {
            "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached_tokens,
            "output_tokens": completion_tokens
        }
    })
}

/// Compact serializable summary of a [`PoolAction`] for `/v1/kv/warm` and `/v1/kv/blur` responses.
pub fn describe_pool_action(action: &PoolAction) -> Value {
    match action {
        PoolAction::VmmResize(r) => json!({ "action": "vmm_resize", "detail": format!("{r:?}") }),
        PoolAction::ScheduleDramWriteThrough { session_id, kv_bytes, gdn_bytes } => json!({
            "action": "schedule_dram_write_through",
            "session_id": session_id,
            "kv_bytes": kv_bytes,
            "gdn_bytes": gdn_bytes,
        }),
        PoolAction::DemoteToDram { session_id, kv_bytes, gdn_bytes, already_written_through } => json!({
            "action": "demote_to_dram",
            "session_id": session_id,
            "kv_bytes": kv_bytes,
            "gdn_bytes": gdn_bytes,
            "already_written_through": already_written_through,
        }),
        PoolAction::SpillToNvme { session_id, path, total_bytes, recompute_ms, io_ms } => json!({
            "action": "spill_to_nvme",
            "session_id": session_id,
            "path": path,
            "total_bytes": total_bytes,
            "recompute_ms": recompute_ms,
            "io_ms": io_ms,
        }),
        PoolAction::DropColdSession { session_id, freed_dram_bytes, reason } => json!({
            "action": "drop_cold_session",
            "session_id": session_id,
            "freed_dram_bytes": freed_dram_bytes,
            "reason": format!("{reason:?}"),
        }),
        PoolAction::PromoteFromNvme { session_id, path, total_bytes } => json!({
            "action": "promote_from_nvme",
            "session_id": session_id,
            "path": path,
            "total_bytes": total_bytes,
        }),
        PoolAction::PromoteFromDram { session_id, kv_bytes, gdn_bytes } => json!({
            "action": "promote_from_dram",
            "session_id": session_id,
            "kv_bytes": kv_bytes,
            "gdn_bytes": gdn_bytes,
        }),
        PoolAction::EvictRadixComponent { node_ids, tier, reclaimed_bytes } => json!({
            "action": "evict_radix_component",
            "nodes": node_ids.len(),
            "tier": format!("{tier:?}"),
            "reclaimed_bytes": reclaimed_bytes,
        }),
    }
}

/// Compact serializable label for [`SessionState`].
pub fn describe_session_state(state: &SessionState) -> Value {
    match state {
        SessionState::Active => json!({ "kind": "active" }),
        SessionState::ToolCallsPinned { ttl_until_ms, write_through_done } => json!({
            "kind": "tool_calls_pinned",
            "ttl_until_ms": ttl_until_ms,
            "write_through_done": write_through_done,
        }),
        SessionState::VramIdle { idle_since_ms } => json!({
            "kind": "vram_idle",
            "idle_since_ms": idle_since_ms,
        }),
        SessionState::DramCold { demoted_at_ms } => json!({
            "kind": "dram_cold",
            "demoted_at_ms": demoted_at_ms,
        }),
        SessionState::NvmeSpilled { path, bytes, spilled_at_ms } => json!({
            "kind": "nvme_spilled",
            "path": path,
            "bytes": bytes,
            "spilled_at_ms": spilled_at_ms,
        }),
        SessionState::Warming { target_ready_by_ms, from_nvme } => json!({
            "kind": "warming",
            "target_ready_by_ms": target_ready_by_ms,
            "from_nvme": from_nvme,
        }),
    }
}

/// JSON snapshot returned by `GET /v1/pool/status`.
#[derive(Debug, Clone, Serialize)]
pub struct PoolStatusResponse {
    pub model: String,
    pub vram_vmm: VmmStatusSnapshot,
    pub dram_used_bytes: u64,
    pub dram_budget_bytes: u64,
    pub b_max_offload_unrelated: usize,
    pub b_max_offload_shared_prefix: usize,
    pub active_decode_sessions: usize,
    pub pending_prefill_jobs: usize,
    pub sessions: Vec<SessionStatusEntry>,
    pub stats: ServeStatsSnapshot,
}

#[derive(Debug, Clone, Serialize)]
pub struct VmmStatusSnapshot {
    pub total_bytes: u64,
    pub kv_mapped_bytes: u64,
    pub gdn_mapped_bytes: u64,
    pub expert_cache_bytes: u64,
    pub expert_residency_ratio: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionStatusEntry {
    pub session_id: String,
    pub state: Value,
    pub token_count: usize,
    pub vram_pinned: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ServeStatsSnapshot {
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub prefill_chunks_executed: u64,
    pub prefill_tokens_processed: u64,
    pub decode_steps_executed: u64,
    pub kv_warm_calls: u64,
    pub kv_blur_calls: u64,
    pub vmm_resizes: u64,
    pub dram_demotions: u64,
    pub dram_promotions: u64,
    pub nvme_spills: u64,
    pub nvme_restores: u64,
    pub anti_avalanche_deferrals: u64,
    pub pool_action_errors: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalize_messages_joins_multiblock_text_with_newlines_and_expands_anthropic_blocks() {
        let sys = MessageContent::Blocks(vec![
            ContentBlock { kind: "text".into(), text: Some("Rule 1.".into()), ..Default::default() },
            ContentBlock { kind: "text".into(), text: Some("Rule 2.".into()), ..Default::default() },
        ]);
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: MessageContent::Blocks(vec![
                    ContentBlock { kind: "text".into(), text: Some("First paragraph".into()), ..Default::default() },
                    ContentBlock { kind: "text".into(), text: Some("Second paragraph".into()), ..Default::default() },
                ]),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: MessageContent::Blocks(vec![
                    ContentBlock { kind: "thinking".into(), thinking: Some("plan step".into()), ..Default::default() },
                    ContentBlock { kind: "text".into(), text: Some("Running tool.".into()), ..Default::default() },
                    ContentBlock {
                        kind: "tool_use".into(),
                        id: Some("toolu_1".into()),
                        name: Some("read_file".into()),
                        input: Some(json!({"path": "Cargo.toml"})),
                        ..Default::default()
                    },
                ]),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".into(),
                content: MessageContent::Blocks(vec![ContentBlock {
                    kind: "tool_result".into(),
                    tool_use_id: Some("toolu_1".into()),
                    content: Some(json!([
                        {"type": "text", "text": "line A"},
                        {"type": "text", "text": "line B"}
                    ])),
                    ..Default::default()
                }]),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: MessageContent::Null,
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![json!({
                    "id": "call_99",
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "arguments": "{\"host\":\"localhost\"}"
                    }
                })]),
                reasoning_content: None,
            },
        ];

        let canonical = canonicalize_messages(Some(&sys), &msgs);
        assert_eq!(canonical.len(), 5);
        assert_eq!(canonical[0]["role"], "system");
        assert_eq!(canonical[0]["content"], "Rule 1.\nRule 2.");

        assert_eq!(canonical[1]["role"], "user");
        assert_eq!(canonical[1]["content"], "First paragraph\nSecond paragraph");

        assert_eq!(canonical[2]["role"], "assistant");
        assert_eq!(canonical[2]["reasoning_content"], "plan step");
        assert_eq!(canonical[2]["content"], "Running tool.");
        assert_eq!(canonical[2]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(canonical[2]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(canonical[2]["tool_calls"][0]["function"]["arguments"]["path"], "Cargo.toml");

        assert_eq!(canonical[3]["role"], "tool");
        assert_eq!(canonical[3]["tool_call_id"], "toolu_1");
        assert_eq!(canonical[3]["content"], "line A\nline B");

        assert_eq!(canonical[4]["role"], "assistant");
        assert_eq!(canonical[4]["tool_calls"][0]["function"]["arguments"], json!({"host": "localhost"}));
    }

    #[test]
    fn canonicalize_anthropic_tools_and_thinking_and_stop_sequence_formatting() {
        let tools = canonicalize_anthropic_tools(&[json!({
            "name": "search",
            "description": "Search codebase",
            "input_schema": { "type": "object", "properties": { "q": { "type": "string" } } }
        })]);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "search");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");

        assert_eq!(extract_anthropic_enable_thinking(Some(&json!({"type": "enabled"}))), Some(true));
        assert_eq!(extract_anthropic_enable_thinking(Some(&json!({"type": "disabled"}))), Some(false));
        assert_eq!(extract_anthropic_enable_thinking(None), None);

        assert_eq!(parse_request_priority(Some("background")), RequestPriority::Background);
        assert_eq!(parse_request_priority(Some("low")), RequestPriority::Background);
        assert_eq!(parse_request_priority(Some("foreground")), RequestPriority::Foreground);
        assert_eq!(parse_request_priority(None), RequestPriority::Foreground);

        let delta = format_anthropic_message_delta_payload(FinishReason::Stop, Some("\nUser:"), 7);
        assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
        assert_eq!(delta["delta"]["stop_sequence"], "\nUser:");
        assert_eq!(delta["usage"]["output_tokens"], 7);

        let parsed = ParsedAssistantOutput { reasoning: None, content: "Hello".into(), tool_calls: Vec::new() };
        let resp = format_anthropic_parsed_json_response(
            "msg_1",
            "test-model",
            "s1",
            &parsed,
            FinishReason::Stop,
            Some("END_SEQ"),
            10,
            3,
            4,
        );
        assert_eq!(resp["stop_reason"], "stop_sequence");
        assert_eq!(resp["stop_sequence"], "END_SEQ");
        assert_eq!(resp["usage"]["input_tokens"], 6);
        assert_eq!(resp["usage"]["cache_creation_input_tokens"], 0);
        assert_eq!(resp["usage"]["cache_read_input_tokens"], 4);
    }

    #[test]
    fn canonicalize_preserves_is_error_non_text_tool_results_developer_role_and_filters_redacted_thinking() {
        let msgs = vec![
            ChatMessage {
                role: "developer".into(),
                content: MessageContent::Text("Strict policy.".into()),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: MessageContent::Blocks(vec![
                    ContentBlock {
                        kind: "redacted_thinking".into(),
                        data: Some("opaque_blob".into()),
                        ..Default::default()
                    },
                    ContentBlock { kind: "text".into(), text: Some("Running check.".into()), ..Default::default() },
                ]),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".into(),
                content: MessageContent::Blocks(vec![ContentBlock {
                    kind: "tool_result".into(),
                    tool_use_id: Some("toolu_err".into()),
                    is_error: Some(true),
                    content: Some(json!([
                        {"type": "text", "text": "screenshot:"},
                        {"type": "image", "source": {"type": "base64", "data": "AA=="}}
                    ])),
                    ..Default::default()
                }]),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
        ];

        let canonical = canonicalize_messages(None, &msgs);
        assert_eq!(canonical[0]["role"], "system");
        assert_eq!(canonical[0]["content"], "Strict policy.");
        assert_eq!(canonical[1]["role"], "assistant");
        assert_eq!(canonical[1]["content"], "Running check.");
        assert_eq!(canonical[2]["role"], "tool");
        assert_eq!(canonical[2]["tool_call_id"], "toolu_err");
        assert_eq!(canonical[2]["is_error"], true);
        assert!(canonical[2]["content"].is_array(), "non-text image block inside tool_result must be preserved");
        assert_eq!(canonical[2]["content"].as_array().unwrap().len(), 2);

        // Template-less fallback ChatML must preserve tools, tool_calls, tool_call_id, is_error, reasoning_content.
        let renderer = crate::chat::ChatRenderer::fallback_chatml();
        let rendered = renderer
            .render_messages(
                &[
                    json!({"role": "system", "content": "rules"}),
                    json!({
                        "role": "assistant",
                        "reasoning_content": "plan",
                        "content": "",
                        "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "ls", "arguments": {"path": "."}}}]
                    }),
                    json!({"role": "tool", "tool_call_id": "c0", "is_error": true, "content": "denied"}),
                ],
                &crate::chat::ChatRenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: None,
                    tools: vec![json!({"type": "function", "function": {"name": "ls"}})],
                },
            )
            .expect("fallback chatml render");
        assert!(rendered.contains("# Tools"), "rendered={rendered}");
        assert!(rendered.contains("<think>\nplan\n</think>"), "rendered={rendered}");
        assert!(rendered.contains("\"name\":\"ls\""), "rendered={rendered}");
        assert!(rendered.contains("id=c0"), "rendered={rendered}");
        assert!(rendered.contains("is_error=true"), "rendered={rendered}");
    }
}
