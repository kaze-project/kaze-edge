//! OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`,
//! `/v1/messages/count_tokens`), and control-plane (`/v1/kv/warm`, `/v1/kv/blur`,
//! `/v1/vram`, `/v1/models`, `/v1/models/{id}`, `/v1/pool/status`, `/health`) wire DTOs,
//! canonical message conversion, and JSON/SSE formatters.

use crate::backend::{MediaAttachment, TokenLogprob};
use crate::parsers::{AssistantBlock, ParsedAssistantOutput, ParsedToolCall};
use crate::ServeError;
use kaze_edge_manifest::Sha256;
use kaze_edge_pool::{FinishReason, PoolAction, PrefixKey, RequestPriority, SessionState};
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

/// Request payload for `POST /tokenize` (accepts both vLLM/RigMark `prompt` + `add_special_tokens`
/// and llama.cpp `content` + `add_special` payloads).
#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub add_special_tokens: Option<bool>,
    #[serde(default)]
    pub add_special: Option<bool>,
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

/// Computes a deterministic 64-bit content fingerprint from SHA-256 over `(mime_type, data)`.
pub fn media_content_hash(mime_type: &str, data: &[u8]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"kaze-edge-media-v1:");
    hasher.update(mime_type.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(data);
    let digest = hasher.finalize();
    u64::from_le_bytes([digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]])
}

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace) fail-closed.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, ServeError> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    let mut pad_count = 0usize;
    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad_count += 1;
            vals.push(0xFF);
            continue;
        }
        if pad_count > 0 {
            return Err(ServeError::Http("invalid base64 payload: data after padding".into()));
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(ServeError::Http(format!("invalid base64 byte 0x{b:02x}"))),
        };
        vals.push(v);
    }
    if vals.is_empty() {
        return Ok(Vec::new());
    }
    if vals.len() % 4 != 0 || pad_count > 2 {
        return Err(ServeError::Http("invalid base64 payload length or padding".into()));
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for (chunk_idx, chunk) in vals.chunks_exact(4).enumerate() {
        let is_last = (chunk_idx + 1) * 4 == vals.len();
        let (a, b, c, d) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        if a == 0xFF || b == 0xFF || (!is_last && (c == 0xFF || d == 0xFF)) {
            return Err(ServeError::Http("invalid base64 padding placement".into()));
        }
        out.push((a << 2) | (b >> 4));
        if c != 0xFF {
            out.push((b << 4) | (c >> 2));
            if d != 0xFF {
                out.push((c << 6) | d);
            }
        } else if d != 0xFF {
            return Err(ServeError::Http("invalid base64 padding sequence".into()));
        }
    }
    Ok(out)
}

fn parse_data_or_url_image(url: &str) -> Result<MediaAttachment, ServeError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(ServeError::Http("image_url must be a non-empty string".into()));
    }
    if let Some(after_scheme) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = after_scheme.split_once(',') else {
            return Err(ServeError::Http("malformed data: URL in image_url block".into()));
        };
        let parts: Vec<&str> = meta.split(';').map(str::trim).collect();
        let is_base64 = parts.iter().any(|p| p.eq_ignore_ascii_case("base64"));
        if !is_base64 {
            return Err(ServeError::Http("only base64-encoded data: URLs are supported in image_url".into()));
        }
        let mime_type = parts
            .first()
            .copied()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("base64"))
            .unwrap_or("application/octet-stream")
            .to_string();
        let data = decode_base64(payload)?;
        let content_hash = media_content_hash(&mime_type, &data);
        Ok(MediaAttachment { content_hash, mime_type, data })
    } else {
        let mime_type = "text/uri-list".to_string();
        let data = trimmed.as_bytes().to_vec();
        let content_hash = media_content_hash(&mime_type, &data);
        Ok(MediaAttachment { content_hash, mime_type, data })
    }
}

fn parse_openai_image_url_value(val: &Value) -> Result<MediaAttachment, ServeError> {
    let url = match val {
        Value::String(s) => s.as_str(),
        Value::Object(map) => map
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| ServeError::Http("image_url object missing string `url` field".into()))?,
        _ => return Err(ServeError::Http("image_url field must be a string or object with `url`".into())),
    };
    parse_data_or_url_image(url)
}

fn parse_anthropic_image_source(source: &Value) -> Result<MediaAttachment, ServeError> {
    let obj =
        source.as_object().ok_or_else(|| ServeError::Http("Anthropic image block missing `source` object".into()))?;
    match obj.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mime_type = obj
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("application/octet-stream")
                .to_string();
            let raw_b64 = obj
                .get("data")
                .and_then(Value::as_str)
                .ok_or_else(|| ServeError::Http("Anthropic base64 image source missing string `data`".into()))?;
            let data = decode_base64(raw_b64)?;
            let content_hash = media_content_hash(&mime_type, &data);
            Ok(MediaAttachment { content_hash, mime_type, data })
        }
        Some("url") => {
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| ServeError::Http("Anthropic url image source missing string `url`".into()))?;
            parse_data_or_url_image(url)
        }
        other => Err(ServeError::Http(format!("unsupported Anthropic image source type: {other:?}"))),
    }
}

fn parse_media_block(block: &ContentBlock) -> Result<Option<MediaAttachment>, ServeError> {
    match block.kind.as_str() {
        "image_url" => {
            let val = block
                .extra
                .get("image_url")
                .ok_or_else(|| ServeError::Http("image_url content block missing `image_url` field".into()))?;
            Ok(Some(parse_openai_image_url_value(val)?))
        }
        "image" => {
            let src = block
                .extra
                .get("source")
                .ok_or_else(|| ServeError::Http("image content block missing `source` field".into()))?;
            Ok(Some(parse_anthropic_image_source(src)?))
        }
        _ => Ok(None),
    }
}

/// Builds content-addressed [`PrefixKey`] entries (strictly 1-to-1 with `tokens`) mapping
/// every occurrence/span of `placeholder_tokens` to [`PrefixKey::media_patch`] keyed by the
/// corresponding [`MediaAttachment::content_hash`].
///
/// Guarantees `out.len() == tokens.len()` so `RadixPrefixTree` distinguishes identical text
/// paired with different images and hits 100% cache on identical images.
pub fn build_multimodal_prefix_keys(
    tokens: &[u32],
    placeholder_tokens: Option<&[u32]>,
    attachments: &[MediaAttachment],
) -> Vec<PrefixKey> {
    let mut keys: Vec<PrefixKey> = tokens.iter().copied().map(PrefixKey::text).collect();
    if attachments.is_empty() || tokens.is_empty() {
        return keys;
    }

    if let Some(ph) = placeholder_tokens.filter(|p| !p.is_empty()) {
        let mut occurrences = Vec::new();
        let mut i = 0usize;
        while i + ph.len() <= tokens.len() {
            if &tokens[i..i + ph.len()] == ph {
                occurrences.push(i);
                i += ph.len();
            } else {
                i += 1;
            }
        }

        if occurrences.len() == attachments.len() {
            for (att_idx, &start) in occurrences.iter().enumerate() {
                let content_hash = attachments[att_idx].content_hash;
                for j in 0..ph.len() {
                    keys[start + j] = PrefixKey::media_patch(content_hash, j as u32);
                }
            }
            return keys;
        }

        if !occurrences.is_empty() {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for &start in &occurrences {
                let end = start + ph.len();
                if let Some(last) = runs.last_mut() {
                    if last.1 == start {
                        last.1 = end;
                        continue;
                    }
                }
                runs.push((start, end));
            }
            for (run_idx, (run_start, run_end)) in runs.into_iter().enumerate() {
                let att = &attachments[run_idx.min(attachments.len() - 1)];
                for (patch_idx, pos) in (run_start..run_end).enumerate() {
                    keys[pos] = PrefixKey::media_patch(att.content_hash, patch_idx as u32);
                }
            }
            return keys;
        }
    }

    // Fallback when no placeholder token appeared in `tokens`: fold all attachment hashes
    // deterministically into position 0 so different media inputs never falsely collide.
    let mut hasher = Sha256::new();
    hasher.update(b"kaze-edge-media-fallback-v1:");
    for att in attachments {
        hasher.update(&att.content_hash.to_le_bytes());
    }
    let digest = hasher.finalize();
    let combined =
        u64::from_le_bytes([digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]]);
    keys[0] = PrefixKey::media_patch(combined, tokens[0]);
    keys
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
            MessageContent::Blocks(blocks) => {
                let mut ignored_media = Vec::new();
                let _ = canonicalize_block_message_with_media(msg, blocks, None, false, &mut out, &mut ignored_media);
            }
            _ => push_non_block_message(msg, &mut out),
        }
    }
    out
}

/// Canonicalizes OpenAI / Anthropic messages while extracting multimodal OpenAI `image_url`
/// and Anthropic `image` content blocks into deterministic content-addressed [`MediaAttachment`]s.
///
/// When `media_placeholder` is `Some(token)` (from `ChatConfig::media_placeholder_token`),
/// each parsed media block inserts `token` into the canonical message text so downstream
/// tokenization and [`build_multimodal_prefix_keys`] map the exact span to [`PrefixKey::media_patch`].
pub fn canonicalize_messages_with_media(
    system: Option<&MessageContent>,
    messages: &[ChatMessage],
    media_placeholder: Option<&str>,
) -> Result<(Vec<Value>, Vec<MediaAttachment>), ServeError> {
    let placeholder = media_placeholder.filter(|s| !s.is_empty());
    let mut out = Vec::with_capacity(messages.len() + usize::from(system.is_some()));
    let mut attachments = Vec::new();

    if let Some(sys) = system {
        if !sys.is_empty() {
            match sys {
                MessageContent::Blocks(blocks) => {
                    let sys_msg = ChatMessage {
                        role: "system".to_string(),
                        content: sys.clone(),
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                        reasoning_content: None,
                    };
                    canonicalize_block_message_with_media(
                        &sys_msg,
                        blocks,
                        placeholder,
                        true,
                        &mut out,
                        &mut attachments,
                    )?;
                }
                _ => {
                    out.push(json!({
                        "role": "system",
                        "content": message_content_to_value(sys),
                    }));
                }
            }
        }
    }

    for msg in messages {
        match &msg.content {
            MessageContent::Blocks(blocks) => {
                canonicalize_block_message_with_media(msg, blocks, placeholder, true, &mut out, &mut attachments)?;
            }
            _ => push_non_block_message(msg, &mut out),
        }
    }
    Ok((out, attachments))
}

fn push_non_block_message(msg: &ChatMessage, out: &mut Vec<Value>) {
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

fn canonicalize_block_message_with_media(
    msg: &ChatMessage,
    blocks: &[ContentBlock],
    media_placeholder: Option<&str>,
    extract_media: bool,
    out: &mut Vec<Value>,
    attachments: &mut Vec<MediaAttachment>,
) -> Result<(), ServeError> {
    let mut reasoning_parts = Vec::new();
    let mut tool_calls_from_blocks = Vec::new();
    let mut tool_result_msgs = Vec::new();
    let mut remaining_blocks: Vec<ContentBlock> = Vec::new();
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
                        let mut extracted_parts: Vec<Value> = Vec::with_capacity(arr.len());
                        let mut tr_all_text = !arr.is_empty();
                        for item in arr {
                            let item_type = item.get("type").and_then(Value::as_str);
                            if extract_media && matches!(item_type, Some("image") | Some("image_url")) {
                                if let Ok(cb) = serde_json::from_value::<ContentBlock>(item.clone()) {
                                    if let Some(att) = parse_media_block(&cb)? {
                                        attachments.push(att);
                                        if let Some(ph) = media_placeholder {
                                            extracted_parts.push(json!({"type": "text", "text": ph}));
                                            continue;
                                        }
                                    }
                                }
                            }
                            let is_text_item = item.is_string()
                                || (item_type.is_none_or(|t| t == "text")
                                    && item.get("text").and_then(Value::as_str).is_some());
                            if !is_text_item {
                                tr_all_text = false;
                            }
                            extracted_parts.push(item.clone());
                        }
                        if tr_all_text {
                            let parts: Vec<&str> = extracted_parts
                                .iter()
                                .filter_map(|item| item.get("text").and_then(Value::as_str).or_else(|| item.as_str()))
                                .collect();
                            Value::String(parts.join("\n"))
                        } else {
                            Value::Array(extracted_parts)
                        }
                    }
                    Some(other) => other.clone(),
                    None => Value::String(b.text.clone().unwrap_or_default()),
                };
                tr.insert("content".to_string(), tr_content);
                tool_result_msgs.push(Value::Object(tr));
            }
            "text" | "" => {
                remaining_blocks.push(b.clone());
            }
            "image_url" | "image" if extract_media => {
                if let Some(att) = parse_media_block(b)? {
                    attachments.push(att);
                }
                if let Some(ph) = media_placeholder {
                    remaining_blocks.push(ContentBlock {
                        kind: "text".to_string(),
                        text: Some(ph.to_string()),
                        ..Default::default()
                    });
                } else {
                    all_text_only = false;
                    remaining_blocks.push(b.clone());
                }
            }
            _ => {
                all_text_only = false;
                remaining_blocks.push(b.clone());
            }
        }
    }

    // Emit expanded Anthropic `tool_result` blocks as standard `role: "tool"` messages.
    if !tool_result_msgs.is_empty() {
        out.extend(tool_result_msgs);
        if remaining_blocks.is_empty() && tool_calls_from_blocks.is_empty() && reasoning_parts.is_empty() {
            return Ok(());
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
    Ok(())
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

/// Maps `kaze_edge_pool::FinishReason` to OpenAI `finish_reason` string.
pub fn openai_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Length => "length",
    }
}

/// Maps `kaze_edge_pool::FinishReason` to Anthropic `stop_reason` string.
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
    let slice = logprob.map(std::slice::from_ref).unwrap_or(&[]);
    format_openai_sse_delta_payload_with_logprobs(req_id, created, model, delta_text, include_role, slice)
}

/// Formats one OpenAI SSE `chat.completion.chunk` JSON payload carrying one or more buffered
/// per-token logprob entries (preserving logprobs across parser tag-buffering boundaries).
pub fn format_openai_sse_delta_payload_with_logprobs(
    req_id: &str,
    created: u64,
    model: &str,
    delta_text: &str,
    include_role: bool,
    logprobs: &[TokenLogprob],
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
    if !logprobs.is_empty() {
        let content: Vec<Value> = logprobs.iter().map(format_openai_logprob_content_entry).collect();
        choice["logprobs"] = json!({ "content": content });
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
    _session_id: &str,
) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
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
    _session_id: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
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
    _session_id: &str,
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

/// Formats OpenAI legacy `/v1/completions` `logprobs` object (counting Unicode scalar chars for
/// `text_offset`, matching OpenAI's character-offset specification).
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
        cursor += lp.token.chars().count();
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
    _session_id: &str,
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
    _session_id: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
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
    _session_id: &str,
    parsed: &ParsedAssistantOutput,
    finish_reason: FinishReason,
    stop_sequence: Option<&str>,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    let mut blocks = Vec::new();
    for block in &parsed.blocks {
        match block {
            AssistantBlock::Thinking(range) => {
                if let Some(s) = parsed.reasoning.as_deref().and_then(|r| r.get(range.clone())) {
                    blocks.push(json!({"type":"thinking","thinking":s,"signature":""}));
                }
            }
            AssistantBlock::Text(range) => {
                if let Some(s) = parsed.content.get(range.clone()) {
                    blocks.push(json!({"type":"text","text":s}));
                }
            }
            AssistantBlock::ToolUse(i) => {
                if let Some(tc) = parsed.tool_calls.get(*i) {
                    let input: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
                    blocks.push(json!({"type":"tool_use","id":tc.id,"name":tc.name,"input":input}));
                }
            }
        }
    }
    if blocks.is_empty() {
        blocks.push(json!({"type":"text","text":parsed.content}));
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

/// Exact counters for combining acceptance rates across requests of different lengths.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecDecodeStats {
    pub spec_decode_steps: u64,
    pub spec_accepted_tokens: u64,
}

impl SpecDecodeStats {
    pub fn mean_accept_len(self) -> f64 {
        self.spec_accepted_tokens as f64 / self.spec_decode_steps.max(1) as f64
    }
}

/// Per-request statistics are omitted when no speculative rounds ran.
pub fn attach_kaze_stats(payload: &mut Value, stats: Option<SpecDecodeStats>) {
    if let (Some(s), Some(obj)) = (stats, payload.as_object_mut()) {
        obj.insert(
            "kaze_stats".to_string(),
            json!({
                "spec_decode_steps": s.spec_decode_steps,
                "spec_accepted_tokens": s.spec_accepted_tokens,
                "mean_accept_len": s.mean_accept_len(),
            }),
        );
    }
}

/// Compact serializable summary of a [`PoolAction`] for `/v1/kv/warm` and `/v1/kv/blur` responses.
pub fn describe_pool_action(action: &PoolAction) -> Value {
    match action {
        PoolAction::VmmResize(r) => json!({ "action": "vmm_resize", "detail": format!("{r:?}") }),
        PoolAction::CowCopyKvPages { session_id, copies } => json!({
            "action": "cow_copy_kv_pages",
            "session_id": session_id,
            "pages": copies.len(),
        }),
        PoolAction::CompactKvPages(moves) => json!({
            "action": "compact_kv_pages",
            "pages": moves.len(),
        }),
        PoolAction::CompactRecurrentSlots(moves) => json!({
            "action": "compact_recurrent_slots",
            "slots": moves.len(),
        }),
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
    pub decode_tokens_generated: u64,
    pub spec_decode_steps: u64,
    pub spec_accepted_tokens: u64,
    pub mean_accept_len: f64,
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

impl ServeStatsSnapshot {
    pub fn spec_stats(&self) -> SpecDecodeStats {
        SpecDecodeStats { spec_decode_steps: self.spec_decode_steps, spec_accepted_tokens: self.spec_accepted_tokens }
    }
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
    fn anthropic_json_keeps_text_and_tools_in_stream_order() {
        let cfg = kaze_edge_manifest::ChatConfig {
            reasoning_parser: Some(kaze_edge_manifest::ReasoningParser::ThinkTags),
            tool_parser: Some(kaze_edge_manifest::ToolParser::JsonTag),
            ..Default::default()
        };
        let raw = r#"<think>x</think>前<tool_call>{"name":"f","arguments":{}}</tool_call> 后<tool_call>{"name":"g","arguments":{"a":1}}</tool_call>!"#;
        let parsed = crate::parse_assistant_output(&cfg, raw);
        let payload =
            format_anthropic_parsed_json_response("r", "m", "s", &parsed, FinishReason::ToolCalls, None, 1, 2, 0);
        let blocks = payload["content"].as_array().unwrap();
        assert_eq!(
            blocks.iter().map(|b| b["type"].as_str().unwrap()).collect::<Vec<_>>(),
            ["thinking", "text", "tool_use", "text", "tool_use", "text"]
        );
        assert_eq!(blocks[1]["text"], "前");
        assert_eq!(blocks[2]["name"], "f");
        assert_eq!(blocks[3]["text"], " 后");
        assert_eq!(blocks[4]["input"], json!({"a":1}));
        assert_eq!(blocks[5]["text"], "!");
        assert_eq!(parsed.content, "前 后!");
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

        let parsed = crate::parse_assistant_output(&Default::default(), "Hello");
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

    #[test]
    fn multimodal_openai_and_anthropic_media_extraction_and_prefix_keys() {
        // Base64 of b"\x89PNG\r\n" -> "iVBORw0K"
        let openai_msg: ChatMessage = serde_json::from_value(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
                {"type": "image_url", "image_url": {"url": "https://example.test/img.png"}}
            ]
        }))
        .expect("parse openai multimodal msg");

        let (canonical, attachments) =
            canonicalize_messages_with_media(None, &[openai_msg], Some("<|image_pad|>")).expect("canonicalize openai");
        assert_eq!(canonical.len(), 1);
        assert_eq!(canonical[0]["content"], "Describe this:\n<|image_pad|>\n<|image_pad|>");
        assert_eq!(attachments.len(), 2);
        assert_eq!(attachments[0].mime_type, "image/png");
        assert_eq!(attachments[0].data, b"\x89PNG\r\n");
        assert_eq!(attachments[0].content_hash, media_content_hash("image/png", b"\x89PNG\r\n"));
        assert_eq!(attachments[1].mime_type, "text/uri-list");
        assert_eq!(attachments[1].data, b"https://example.test/img.png");
        assert_ne!(attachments[0].content_hash, attachments[1].content_hash);

        // Anthropic base64 image block produces identical content_hash for identical mime + bytes!
        let anth_msg: ChatMessage = serde_json::from_value(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this:"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0K"
                    }
                }
            ]
        }))
        .expect("parse anthropic multimodal msg");
        let (anth_canonical, anth_attachments) =
            canonicalize_messages_with_media(None, &[anth_msg], Some("<|image_pad|>")).expect("canonicalize anth");
        assert_eq!(anth_canonical[0]["content"], "Describe this:\n<|image_pad|>");
        assert_eq!(anth_attachments.len(), 1);
        assert_eq!(anth_attachments[0].content_hash, attachments[0].content_hash);

        // PrefixKey mapping distinguishes different images at the placeholder span while preserving text prefix.
        let tokens = vec![10u32, 20, 999, 999, 30];
        let img_a = MediaAttachment {
            content_hash: media_content_hash("image/png", b"IMG_A"),
            mime_type: "image/png".into(),
            data: b"IMG_A".to_vec(),
        };
        let img_b = MediaAttachment {
            content_hash: media_content_hash("image/png", b"IMG_B"),
            mime_type: "image/png".into(),
            data: b"IMG_B".to_vec(),
        };
        let keys_a = build_multimodal_prefix_keys(&tokens, Some(&[999]), std::slice::from_ref(&img_a));
        let keys_a2 = build_multimodal_prefix_keys(&tokens, Some(&[999]), &[img_a]);
        let keys_b = build_multimodal_prefix_keys(&tokens, Some(&[999]), &[img_b]);
        assert_eq!(keys_a, keys_a2);
        assert_eq!(keys_a[0], PrefixKey::text(10));
        assert_eq!(keys_a[1], PrefixKey::text(20));
        assert!(keys_a[2].is_media() && keys_a[3].is_media());
        assert_ne!(keys_a[2], keys_a[3], "distinct patch indices must produce distinct keys");
        assert_eq!(keys_a[4], PrefixKey::text(30));
        assert_eq!(keys_a[..2], keys_b[..2], "text prefix before image must stay shared");
        assert_ne!(keys_a[2], keys_b[2], "different images must diverge at placeholder span");

        // Malformed base64 fails closed.
        let bad_msg: ChatMessage = serde_json::from_value(json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not!valid!"}}]
        }))
        .unwrap();
        assert!(canonicalize_messages_with_media(None, &[bad_msg], Some("<|image_pad|>")).is_err());
    }
}
