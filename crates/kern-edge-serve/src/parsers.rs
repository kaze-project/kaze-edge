//! Model-agnostic pluggable tool-call and reasoning parsers driven by
//! `kern_edge_manifest::ChatConfig` (`tool_parser` & `reasoning_parser`).
//!
//! Supports both non-streaming full-output parsing ([`parse_assistant_output`]) and
//! real-time incremental SSE streaming ([`StreamOutputParser`]).

use kern_edge_manifest::{ChatConfig, ReasoningParser, ToolParser};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Opening tag recognized by `ReasoningParser::ThinkTags` / `Auto`.
pub const REASONING_OPEN_TAG: &str = "<think>";
/// Closing tag recognized by `ReasoningParser::ThinkTags` / `Auto`.
pub const REASONING_CLOSE_TAG: &str = "</think>";

const THINK_OPEN: &str = REASONING_OPEN_TAG;
const THINK_CLOSE: &str = REASONING_CLOSE_TAG;
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNC_PREFIX: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_PREFIX: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id() -> String {
    let id = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("call_{id}")
}

/// Selected tool-call output parser kind (configured via `manifest.chat.tool_parser`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolParserKind {
    #[default]
    None,
    /// XML-inline format: `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
    Qwen3Coder,
    /// JSON-in-tag format: `<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>`.
    Hermes,
    /// Auto-detects `Qwen3Coder` vs `Hermes` inside `<tool_call>...</tool_call>` blocks.
    Auto,
}

impl ToolParserKind {
    /// Resolves parser kind from a `manifest.chat` configuration.
    pub fn from_config(cfg: &ChatConfig) -> Self {
        match cfg.tool_parser.unwrap_or(ToolParser::None) {
            ToolParser::None => ToolParserKind::None,
            ToolParser::Qwen3Coder => ToolParserKind::Qwen3Coder,
            ToolParser::Hermes => ToolParserKind::Hermes,
            ToolParser::Auto => ToolParserKind::Auto,
        }
    }
}

/// Selected reasoning / thinking output parser kind (configured via `manifest.chat.reasoning_parser`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningParserKind {
    #[default]
    None,
    /// `<think>...</think>` blocks (including leading implicit or unclosed `<think>`).
    ThinkTags,
}

impl ReasoningParserKind {
    /// Resolves reasoning parser kind from a `manifest.chat` configuration.
    pub fn from_config(cfg: &ChatConfig) -> Self {
        match cfg.reasoning_parser.unwrap_or(ReasoningParser::None) {
            ReasoningParser::None => ReasoningParserKind::None,
            ReasoningParser::ThinkTags | ReasoningParser::Auto => ReasoningParserKind::ThinkTags,
        }
    }
}

/// Structured tool invocation extracted from assistant output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Valid JSON object string representing function arguments.
    pub arguments: String,
}

/// Structured assistant output split into optional reasoning, visible content, and tool calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Incremental delta emitted by [`StreamOutputParser`] for real-time SSE streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

/// Returns `true` if `rendered_prompt` ends with an unclosed `<think>` tag so the assistant's
/// very first generated tokens belong inside the reasoning block (implicit leading `<think>`).
pub fn prompt_ends_with_open_think(rendered_prompt: &str) -> bool {
    let trimmed = rendered_prompt.trim_end();
    trimmed.ends_with(THINK_OPEN)
}

/// Parses a complete raw assistant completion using `cfg`.
pub fn parse_assistant_output(cfg: &ChatConfig, raw: &str) -> ParsedAssistantOutput {
    parse_assistant_output_with_options(cfg, raw, false)
}

/// Parses a complete raw assistant completion using `cfg` and an optional `starts_in_think` hint
/// (set when the rendered prompt already ended with an opening `<think>` tag).
pub fn parse_assistant_output_with_options(
    cfg: &ChatConfig,
    raw: &str,
    starts_in_think: bool,
) -> ParsedAssistantOutput {
    let reasoning_kind = ReasoningParserKind::from_config(cfg);
    let tool_kind = ToolParserKind::from_config(cfg);

    let (reasoning, remaining) = match reasoning_kind {
        ReasoningParserKind::None => (None, raw.to_string()),
        ReasoningParserKind::ThinkTags => extract_think_tags(raw, starts_in_think),
    };

    let (content, tool_calls) = match tool_kind {
        ToolParserKind::None => (remaining, Vec::new()),
        ToolParserKind::Qwen3Coder | ToolParserKind::Hermes | ToolParserKind::Auto => {
            extract_tool_calls(&remaining, tool_kind)
        }
    };

    ParsedAssistantOutput { reasoning, content, tool_calls }
}

fn extract_think_tags(raw: &str, starts_in_think: bool) -> (Option<String>, String) {
    // When the prompt already ended with `<think>`, scan for closing `</think>` FIRST so any
    // literal `<think>` appearing inside reasoning or after `</think>` cannot hijack parsing.
    if starts_in_think {
        if let Some(close_idx) = raw.find(THINK_CLOSE) {
            let think_body = &raw[..close_idx];
            let after_close = strip_single_leading_newline(&raw[close_idx + THINK_CLOSE.len()..]);
            let reasoning = (!think_body.is_empty()).then(|| think_body.to_string());
            return (reasoning, after_close.to_string());
        }
        let reasoning = (!raw.is_empty()).then(|| raw.to_string());
        return (reasoning, String::new());
    }

    if let Some(open_idx) = raw.find(THINK_OPEN) {
        let before = &raw[..open_idx];
        if before.trim().is_empty() {
            let after_open = &raw[open_idx + THINK_OPEN.len()..];
            if let Some(close_rel) = after_open.find(THINK_CLOSE) {
                let think_body = &after_open[..close_rel];
                let after_close = &after_open[close_rel + THINK_CLOSE.len()..];
                let mut content = String::new();
                content.push_str(before);
                content.push_str(strip_single_leading_newline(after_close));
                let reasoning = (!think_body.is_empty()).then(|| think_body.to_string());
                return (reasoning, content);
            }
            // Unclosed `<think>`: everything after `<think>` is reasoning.
            let reasoning = (!after_open.is_empty()).then(|| after_open.to_string());
            return (reasoning, before.to_string());
        }
    }

    // No explicit `<think>` tag, but closing `</think>` appears (implicit leading `<think>`).
    if let Some(close_idx) = raw.find(THINK_CLOSE) {
        let think_body = &raw[..close_idx];
        let after_close = strip_single_leading_newline(&raw[close_idx + THINK_CLOSE.len()..]);
        let reasoning = (!think_body.is_empty()).then(|| think_body.to_string());
        return (reasoning, after_close.to_string());
    }

    (None, raw.to_string())
}

/// Finds the byte offset of the closing `</tool_call>` tag inside `after_open`.
/// For Hermes JSON payloads (starting with `{`), skips any `</tool_call>` appearing inside
/// quoted JSON string literals (properly honoring `\"` and `\\` escapes).
fn find_tool_call_close(after_open: &str, kind: ToolParserKind) -> Option<usize> {
    let check_json_strings =
        matches!(kind, ToolParserKind::Hermes | ToolParserKind::Auto) && after_open.trim_start().starts_with('{');
    if !check_json_strings {
        return after_open.find(TOOL_CALL_CLOSE);
    }

    let bytes = after_open.as_bytes();
    let close_bytes = TOOL_CALL_CLOSE.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
        } else if b == b'"' {
            in_string = true;
            i += 1;
        } else if b == b'<' && bytes[i..].starts_with(close_bytes) {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

fn extract_tool_calls(input: &str, kind: ToolParserKind) -> (String, Vec<ParsedToolCall>) {
    let mut visible = String::with_capacity(input.len());
    let mut calls = Vec::new();
    let mut rest = input;

    while let Some(open_idx) = rest.find(TOOL_CALL_OPEN) {
        visible.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + TOOL_CALL_OPEN.len()..];
        let Some(close_rel) = find_tool_call_close(after_open, kind) else {
            // Unclosed `<tool_call>`: leave raw tail visible so nothing is silently dropped.
            visible.push_str(&rest[open_idx..]);
            rest = "";
            break;
        };
        let block = &after_open[..close_rel];
        if let Some(mut tc) = parse_single_tool_block(block, kind, "") {
            tc.id = next_tool_call_id();
            calls.push(tc);
        } else {
            // Unparseable block: preserve original text transparently.
            visible.push_str(&rest[open_idx..open_idx + TOOL_CALL_OPEN.len() + close_rel + TOOL_CALL_CLOSE.len()]);
        }
        rest = strip_single_leading_newline(&after_open[close_rel + TOOL_CALL_CLOSE.len()..]);
    }
    visible.push_str(rest);

    let cleaned = if calls.is_empty() { visible } else { visible.trim().to_string() };
    (cleaned, calls)
}

fn parse_single_tool_block(block: &str, kind: ToolParserKind, id: &str) -> Option<ParsedToolCall> {
    match kind {
        ToolParserKind::None => None,
        ToolParserKind::Qwen3Coder => parse_qwen3_coder_block(block, id),
        ToolParserKind::Hermes => parse_hermes_block(block, id),
        ToolParserKind::Auto => {
            if block.trim_start().starts_with('{') {
                parse_hermes_block(block, id).or_else(|| parse_qwen3_coder_block(block, id))
            } else if block.contains(FUNC_PREFIX) {
                parse_qwen3_coder_block(block, id).or_else(|| parse_hermes_block(block, id))
            } else {
                parse_hermes_block(block, id).or_else(|| parse_qwen3_coder_block(block, id))
            }
        }
    }
}

fn parse_qwen3_coder_block(block: &str, id: &str) -> Option<ParsedToolCall> {
    let fn_start = block.find(FUNC_PREFIX)?;
    let after_fn_prefix = &block[fn_start + FUNC_PREFIX.len()..];
    let fn_name_end = after_fn_prefix.find('>')?;
    let name = after_fn_prefix[..fn_name_end].trim();
    if name.is_empty() {
        return None;
    }

    let body_start = &after_fn_prefix[fn_name_end + 1..];
    let body = match body_start.rfind(FUNC_CLOSE) {
        Some(end) => &body_start[..end],
        None => body_start,
    };

    let mut params: BTreeMap<String, Value> = BTreeMap::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find(PARAM_PREFIX) {
        let after_p = &cursor[p_start + PARAM_PREFIX.len()..];
        let Some(key_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..key_end].trim();
        let val_after_gt = &after_p[key_end + 1..];
        let Some(close_idx) = val_after_gt.find(PARAM_CLOSE) else {
            break;
        };
        let raw_val = strip_single_enclosing_newlines(&val_after_gt[..close_idx]);
        if !key.is_empty() {
            params.insert(key.to_string(), parse_param_value(raw_val));
        }
        cursor = &val_after_gt[close_idx + PARAM_CLOSE.len()..];
    }

    let arguments = serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_string());
    Some(ParsedToolCall { id: id.to_string(), name: name.to_string(), arguments })
}

fn parse_hermes_block(block: &str, id: &str) -> Option<ParsedToolCall> {
    let trimmed = block.trim();
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }

    let arguments = match obj.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::Object(map)) => {
            let ordered: BTreeMap<&String, &Value> = map.iter().collect();
            serde_json::to_string(&ordered).unwrap_or_else(|_| "{}".to_string())
        }
        Some(Value::String(s)) => {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(s) {
                let ordered: BTreeMap<&String, &Value> = map.iter().collect();
                serde_json::to_string(&ordered).unwrap_or_else(|_| "{}".to_string())
            } else {
                let mut wrapper = BTreeMap::new();
                wrapper.insert("raw", Value::String(s.clone()));
                serde_json::to_string(&wrapper).unwrap_or_else(|_| "{}".to_string())
            }
        }
        Some(other) => {
            let mut wrapper = BTreeMap::new();
            wrapper.insert("value", other.clone());
            serde_json::to_string(&wrapper).unwrap_or_else(|_| "{}".to_string())
        }
    };

    Some(ParsedToolCall { id: id.to_string(), name: name.to_string(), arguments })
}

fn parse_param_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            match parsed {
                Value::Object(_) | Value::Array(_) | Value::Bool(_) | Value::Null | Value::Number(_) => {
                    return parsed;
                }
                Value::String(_) => {}
            }
        }
    }
    Value::String(raw.to_string())
}

fn strip_single_leading_newline(s: &str) -> &str {
    s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s)
}

fn strip_single_enclosing_newlines(s: &str) -> &str {
    let s = strip_single_leading_newline(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Think,
    Content,
    ToolCall,
}

/// Incremental SSE output parser transforming raw streamed text chunks into typed
/// [`StreamDelta::Reasoning`], [`StreamDelta::Content`], and [`StreamDelta::ToolCall`] events.
#[derive(Debug)]
pub struct StreamOutputParser {
    reasoning_kind: ReasoningParserKind,
    tool_kind: ToolParserKind,
    state: StreamState,
    think_closed: bool,
    pending: String,
    tool_buf: String,
    tool_scan_pos: usize,
    tool_in_json_str: bool,
    tool_json_escape: bool,
    trim_next_newline: bool,
    tool_call_count: usize,
}

impl StreamOutputParser {
    /// Creates an incremental parser from `cfg` (starting outside `<think>`).
    pub fn new(cfg: &ChatConfig) -> Self {
        Self::with_starts_in_think(cfg, false)
    }

    /// Creates an incremental parser from `cfg`, optionally starting inside `<think>` when
    /// the rendered prompt ended with an opening `<think>` tag.
    pub fn with_starts_in_think(cfg: &ChatConfig, starts_in_think: bool) -> Self {
        let reasoning_kind = ReasoningParserKind::from_config(cfg);
        let tool_kind = ToolParserKind::from_config(cfg);
        let state = if reasoning_kind == ReasoningParserKind::ThinkTags && starts_in_think {
            StreamState::Think
        } else {
            StreamState::Content
        };
        Self {
            reasoning_kind,
            tool_kind,
            state,
            think_closed: false,
            pending: String::new(),
            tool_buf: String::new(),
            tool_scan_pos: 0,
            tool_in_json_str: false,
            tool_json_escape: false,
            trim_next_newline: false,
            tool_call_count: 0,
        }
    }

    /// Returns `true` if at least one structured tool call has been emitted.
    pub fn has_tool_calls(&self) -> bool {
        self.tool_call_count > 0
    }

    /// Returns the number of structured tool calls emitted so far.
    pub fn tool_call_count(&self) -> usize {
        self.tool_call_count
    }

    /// Feeds one raw text delta and returns all immediately ready structured deltas.
    pub fn push(&mut self, chunk: &str) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.pending.push_str(chunk);
        self.drain_ready(&mut out);
        out
    }

    /// Flushes any buffered trailing state at end-of-stream.
    /// Never parses an unclosed `<tool_call>` block on truncation: flushes raw text as content.
    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        self.drain_ready(&mut out);
        match self.state {
            StreamState::Think => {
                if !self.pending.is_empty() {
                    out.push(StreamDelta::Reasoning(std::mem::take(&mut self.pending)));
                }
            }
            StreamState::Content => {
                if !self.pending.is_empty() {
                    out.push(StreamDelta::Content(std::mem::take(&mut self.pending)));
                }
            }
            StreamState::ToolCall => {
                self.tool_buf.push_str(&std::mem::take(&mut self.pending));
                out.push(StreamDelta::Content(format!("{TOOL_CALL_OPEN}{}", self.tool_buf)));
                self.reset_tool_buf();
            }
        }
        self.state = StreamState::Content;
        out
    }

    fn reset_tool_buf(&mut self) {
        self.tool_buf.clear();
        self.tool_scan_pos = 0;
        self.tool_in_json_str = false;
        self.tool_json_escape = false;
    }

    /// Incrementally scans `self.tool_buf` for the closing `</tool_call>` tag, skipping any
    /// occurrences inside quoted JSON string literals on Hermes JSON payloads.
    fn scan_tool_buf_for_close(&mut self) -> Option<usize> {
        let trimmed = self.tool_buf.trim_start();
        if trimmed.is_empty() {
            return None;
        }
        let check_json_strings =
            matches!(self.tool_kind, ToolParserKind::Hermes | ToolParserKind::Auto) && trimmed.starts_with('{');

        if !check_json_strings {
            if let Some(rel) = self.tool_buf[self.tool_scan_pos..].find(TOOL_CALL_CLOSE) {
                return Some(self.tool_scan_pos + rel);
            }
            let mut next_pos = self.tool_buf.len().saturating_sub(TOOL_CALL_CLOSE.len() - 1);
            while next_pos > 0 && !self.tool_buf.is_char_boundary(next_pos) {
                next_pos -= 1;
            }
            self.tool_scan_pos = next_pos;
            return None;
        }

        let bytes = self.tool_buf.as_bytes();
        let close_bytes = TOOL_CALL_CLOSE.as_bytes();
        let mut i = self.tool_scan_pos;
        while i < bytes.len() {
            let b = bytes[i];
            if self.tool_in_json_str {
                if self.tool_json_escape {
                    self.tool_json_escape = false;
                } else if b == b'\\' {
                    self.tool_json_escape = true;
                } else if b == b'"' {
                    self.tool_in_json_str = false;
                }
                i += 1;
            } else if b == b'"' {
                self.tool_in_json_str = true;
                i += 1;
            } else if b == b'<' {
                let tail = &bytes[i..];
                if tail.starts_with(close_bytes) {
                    return Some(i);
                }
                if tail.len() < close_bytes.len() && close_bytes.starts_with(tail) {
                    // Partial `</tool_call>` prefix at buffer end: pause scan here until more bytes arrive.
                    break;
                }
                i += 1;
            } else {
                i += 1;
            }
        }
        self.tool_scan_pos = i;
        None
    }

    fn drain_ready(&mut self, out: &mut Vec<StreamDelta>) {
        loop {
            if self.trim_next_newline {
                if self.pending.starts_with("\r\n") {
                    self.pending.drain(..2);
                    self.trim_next_newline = false;
                } else if self.pending.starts_with('\n') {
                    self.pending.drain(..1);
                    self.trim_next_newline = false;
                } else if self.pending == "\r" {
                    // Wait to see if `\n` follows.
                    return;
                } else if !self.pending.is_empty() {
                    self.trim_next_newline = false;
                }
            }

            match self.state {
                StreamState::Think => {
                    if let Some(close_idx) = self.pending.find(THINK_CLOSE) {
                        if close_idx > 0 {
                            out.push(StreamDelta::Reasoning(self.pending[..close_idx].to_string()));
                        }
                        self.pending.drain(..close_idx + THINK_CLOSE.len());
                        self.state = StreamState::Content;
                        self.think_closed = true;
                        self.trim_next_newline = true;
                        continue;
                    }
                    let keep = longest_suffix_matching_prefix(&self.pending, &[THINK_CLOSE]);
                    let emit_len = self.pending.len().saturating_sub(keep);
                    if emit_len > 0 {
                        let piece: String = self.pending.drain(..emit_len).collect();
                        out.push(StreamDelta::Reasoning(piece));
                    }
                    return;
                }
                StreamState::Content => {
                    let check_think = self.reasoning_kind == ReasoningParserKind::ThinkTags && !self.think_closed;
                    let check_tool = self.tool_kind != ToolParserKind::None;
                    if !check_think && !check_tool {
                        if !self.pending.is_empty() {
                            let piece = std::mem::take(&mut self.pending);
                            if !piece.trim().is_empty() {
                                self.think_closed = true;
                            }
                            out.push(StreamDelta::Content(piece));
                        }
                        return;
                    }

                    let think_pos = if check_think {
                        self.pending.find(THINK_OPEN).filter(|&ti| self.pending[..ti].trim().is_empty())
                    } else {
                        None
                    };
                    let tool_pos = if check_tool { self.pending.find(TOOL_CALL_OPEN) } else { None };

                    match (think_pos, tool_pos) {
                        (Some(ti), Some(ci)) if ti <= ci => {
                            if ti > 0 {
                                out.push(StreamDelta::Content(self.pending[..ti].to_string()));
                            }
                            self.pending.drain(..ti + THINK_OPEN.len());
                            self.state = StreamState::Think;
                            continue;
                        }
                        (Some(ti), None) => {
                            if ti > 0 {
                                out.push(StreamDelta::Content(self.pending[..ti].to_string()));
                            }
                            self.pending.drain(..ti + THINK_OPEN.len());
                            self.state = StreamState::Think;
                            continue;
                        }
                        (_, Some(ci)) => {
                            if ci > 0 {
                                let piece = self.pending[..ci].to_string();
                                if !piece.trim().is_empty() {
                                    self.think_closed = true;
                                }
                                out.push(StreamDelta::Content(piece));
                            }
                            self.pending.drain(..ci + TOOL_CALL_OPEN.len());
                            self.reset_tool_buf();
                            self.think_closed = true;
                            self.state = StreamState::ToolCall;
                            continue;
                        }
                        (None, None) => {
                            let mut tags: [&str; 2] = ["", ""];
                            let mut ntags = 0usize;
                            if check_think {
                                tags[ntags] = THINK_OPEN;
                                ntags += 1;
                            }
                            if check_tool {
                                tags[ntags] = TOOL_CALL_OPEN;
                                ntags += 1;
                            }
                            let keep = longest_suffix_matching_prefix(&self.pending, &tags[..ntags]);
                            let emit_len = self.pending.len().saturating_sub(keep);
                            if emit_len > 0 {
                                let piece: String = self.pending.drain(..emit_len).collect();
                                let closed_now = !self.think_closed && !piece.trim().is_empty();
                                if closed_now {
                                    self.think_closed = true;
                                }
                                out.push(StreamDelta::Content(piece));
                                if closed_now && !self.pending.is_empty() {
                                    continue;
                                }
                            }
                            return;
                        }
                    }
                }
                StreamState::ToolCall => {
                    if !self.pending.is_empty() {
                        self.tool_buf.push_str(&std::mem::take(&mut self.pending));
                    }
                    if let Some(close_idx) = self.scan_tool_buf_for_close() {
                        let tail_start = close_idx + TOOL_CALL_CLOSE.len();
                        let remainder = self.tool_buf[tail_start..].to_string();
                        self.tool_buf.truncate(close_idx);
                        if let Some(mut tc) = parse_single_tool_block(&self.tool_buf, self.tool_kind, "") {
                            tc.id = next_tool_call_id();
                            self.tool_call_count += 1;
                            out.push(StreamDelta::ToolCall(tc));
                        } else {
                            out.push(StreamDelta::Content(format!(
                                "{TOOL_CALL_OPEN}{}{TOOL_CALL_CLOSE}",
                                self.tool_buf
                            )));
                        }
                        self.reset_tool_buf();
                        self.pending = remainder;
                        self.state = StreamState::Content;
                        self.trim_next_newline = true;
                        continue;
                    }
                    return;
                }
            }
        }
    }
}

/// Returns the longest byte suffix of `buf` that is a strict non-empty prefix of any pattern
/// in `patterns` (ignoring empty patterns).
pub(crate) fn longest_suffix_matching_prefix<S: AsRef<str>>(buf: &str, patterns: &[S]) -> usize {
    let mut best = 0usize;
    for pat in patterns {
        let pat = pat.as_ref();
        if pat.is_empty() {
            continue;
        }
        let max_len = buf.len().min(pat.len().saturating_sub(1));
        for len in (best + 1..=max_len).rev() {
            if pat.is_char_boundary(len) && buf.ends_with(&pat[..len]) {
                best = len;
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_think_tags_explicit_implicit_and_unclosed() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::None),
            tool_call_end_token: None,
        };

        // Explicit <think>...</think>
        let out = parse_assistant_output(&cfg, "<think>step 1</think>\nFinal answer");
        assert_eq!(out.reasoning.as_deref(), Some("step 1"));
        assert_eq!(out.content, "Final answer");
        assert!(out.tool_calls.is_empty());

        // Implicit leading <think> (only </think> appears)
        let out2 = parse_assistant_output(&cfg, "implicit thought</think>\nVisible reply");
        assert_eq!(out2.reasoning.as_deref(), Some("implicit thought"));
        assert_eq!(out2.content, "Visible reply");

        // Unclosed <think>
        let out3 = parse_assistant_output(&cfg, "<think>still thinking...");
        assert_eq!(out3.reasoning.as_deref(), Some("still thinking..."));
        assert_eq!(out3.content, "");
    }

    #[test]
    fn starts_in_think_scans_close_before_open_tag() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::None),
            tool_call_end_token: None,
        };
        // Output starts inside an open `<think>` from prompt; visible answer mentions `<think>`.
        let raw = "internal plan</think>\nUse <think> tags carefully.";
        let out = parse_assistant_output_with_options(&cfg, raw, true);
        assert_eq!(out.reasoning.as_deref(), Some("internal plan"));
        assert_eq!(out.content, "Use <think> tags carefully.");

        // Literal `<think>` inside reasoning before `</think>` stays inside reasoning.
        let raw2 = "quoting <think> inside thought</think>\nAnswer.";
        let out2 = parse_assistant_output_with_options(&cfg, raw2, true);
        assert_eq!(out2.reasoning.as_deref(), Some("quoting <think> inside thought"));
        assert_eq!(out2.content, "Answer.");
    }

    #[test]
    fn parse_qwen3_coder_xml_tool_calls_and_monotonic_ids() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::Qwen3Coder),
            tool_call_end_token: Some("</tool_call>".into()),
        };
        let raw = "<think>need to inspect Cargo.toml</think>\nLet me check.\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=max_lines>\n50\n</parameter>\n</function>\n</tool_call>";
        let out = parse_assistant_output(&cfg, raw);
        assert_eq!(out.reasoning.as_deref(), Some("need to inspect Cargo.toml"));
        assert_eq!(out.content, "Let me check.");
        assert_eq!(out.tool_calls.len(), 1);
        assert!(out.tool_calls[0].id.starts_with("call_"));
        assert_eq!(out.tool_calls[0].name, "read_file");
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).expect("valid json args");
        assert_eq!(args["path"], "Cargo.toml");
        assert_eq!(args["max_lines"], 50);

        // Second parse across turns must never collide on tool call ID.
        let out_turn2 = parse_assistant_output(&cfg, raw);
        assert_ne!(out.tool_calls[0].id, out_turn2.tool_calls[0].id);
    }

    #[test]
    fn parse_hermes_json_tool_calls_and_none_mode() {
        let hermes_cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::Hermes),
            tool_call_end_token: None,
        };
        let raw = "Sure!\n<tool_call>\n{\"name\": \"grep\", \"arguments\": {\"pattern\": \"fn main\"}}\n</tool_call>";
        let out = parse_assistant_output(&hermes_cfg, raw);
        assert_eq!(out.reasoning, None);
        assert_eq!(out.content, "Sure!");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "grep");
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).expect("valid json");
        assert_eq!(args["pattern"], "fn main");

        let none_cfg = ChatConfig::default();
        let untouched = parse_assistant_output(&none_cfg, raw);
        assert_eq!(untouched.content, raw);
        assert!(untouched.tool_calls.is_empty());
    }

    #[test]
    fn hermes_json_string_containing_closing_tag_and_function_prefix_in_auto_mode() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::Auto),
            tool_call_end_token: None,
        };
        let raw = concat!(
            "Writing file.\n<tool_call>\n",
            r#"{"name":"write_file","arguments":{"content":"literal </tool_call> and \" </tool_call> \\\" <function=fake> \\"}}"#,
            "\n</tool_call>\nDone!"
        );

        // Non-streaming parse: must skip `</tool_call>` inside JSON string and prefer JSON in Auto mode.
        let out = parse_assistant_output(&cfg, raw);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "write_file");
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).expect("valid json");
        assert_eq!(args["content"], "literal </tool_call> and \" </tool_call> \\\" <function=fake> \\");
        assert_eq!(out.content, "Writing file.\nDone!");

        // Streaming parse (1-byte chunks): must match non-streaming exactly!
        let mut parser = StreamOutputParser::new(&cfg);
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            for d in parser.push(ch.encode_utf8(&mut buf)) {
                match d {
                    StreamDelta::Content(c) => content.push_str(&c),
                    StreamDelta::ToolCall(tc) => calls.push(tc),
                    StreamDelta::Reasoning(_) => panic!("unexpected reasoning"),
                }
            }
        }
        for d in parser.finish() {
            match d {
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::ToolCall(tc) => calls.push(tc),
                StreamDelta::Reasoning(_) => panic!("unexpected reasoning"),
            }
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let s_args: Value = serde_json::from_str(&calls[0].arguments).expect("valid json");
        assert_eq!(s_args["content"], args["content"]);
        assert_eq!(content, "Writing file.\nDone!");
    }

    #[test]
    fn stream_output_parser_flushes_unclosed_tool_call_as_content_never_executing_truncation() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::Auto),
            tool_call_end_token: None,
        };
        // Truncated before `</tool_call>` even though inner JSON/XML looks partially valid!
        let truncated = "Preface <tool_call>\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>";
        let mut parser = StreamOutputParser::new(&cfg);
        let mut content = String::new();
        let mut calls = Vec::new();
        for d in parser.push(truncated) {
            match d {
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::ToolCall(tc) => calls.push(tc),
                StreamDelta::Reasoning(_) => {}
            }
        }
        for d in parser.finish() {
            match d {
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::ToolCall(tc) => calls.push(tc),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert!(calls.is_empty(), "unclosed <tool_call> MUST NOT emit a ToolCall on truncation");
        assert!(!parser.has_tool_calls());
        assert_eq!(content, truncated);
    }

    #[test]
    fn stream_output_parser_handles_arbitrary_split_boundaries() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::Qwen3Coder),
            tool_call_end_token: Some("</tool_call>".into()),
        };
        let full = "<think>plan A</think>\nDone.<tool_call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_call>";

        // Feed 2 bytes at a time to stress-test every partial tag prefix boundary!
        let mut parser = StreamOutputParser::new(&cfg);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();

        for chunk in full.as_bytes().chunks(2) {
            let s = std::str::from_utf8(chunk).expect("ascii");
            for d in parser.push(s) {
                match d {
                    StreamDelta::Reasoning(r) => reasoning.push_str(&r),
                    StreamDelta::Content(c) => content.push_str(&c),
                    StreamDelta::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for d in parser.finish() {
            match d {
                StreamDelta::Reasoning(r) => reasoning.push_str(&r),
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::ToolCall(tc) => calls.push(tc),
            }
        }

        assert_eq!(reasoning, "plan A");
        assert_eq!(content, "Done.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments, "{\"host\":\"127.0.0.1\"}");
        assert!(parser.has_tool_calls());
    }

    #[test]
    fn stream_xml_tool_call_multibyte_utf8_no_char_boundary_panic() {
        let raw = concat!(
            "Saving note.\n<tool_call>\n<function=write_note>\n<parameter=content>\n",
            "Prefix \u{4e2d}\u{6587} \u{1f600} em\u{2014}dash \u{4e16}\u{754c}\u{1f980}\u{2014}tail",
            "\n</parameter>\n</function>\n</tool_call>\nDone."
        );
        for tool_parser in [ToolParser::Qwen3Coder, ToolParser::Auto] {
            let cfg = ChatConfig {
                reasoning_parser: Some(ReasoningParser::None),
                tool_parser: Some(tool_parser),
                tool_call_end_token: Some("</tool_call>".into()),
            };
            let expected = parse_assistant_output(&cfg, raw);
            assert_eq!(expected.tool_calls.len(), 1);
            assert_eq!(expected.tool_calls[0].name, "write_note");

            let chars: Vec<char> = raw.chars().collect();
            for chunk_chars in [1usize, 2, 3, 5, 7] {
                let mut parser = StreamOutputParser::new(&cfg);
                let mut content = String::new();
                let mut calls = Vec::new();
                for slice in chars.chunks(chunk_chars) {
                    let s: String = slice.iter().collect();
                    for d in parser.push(&s) {
                        match d {
                            StreamDelta::Content(c) => content.push_str(&c),
                            StreamDelta::ToolCall(tc) => calls.push(tc),
                            StreamDelta::Reasoning(_) => panic!("unexpected reasoning"),
                        }
                    }
                }
                for d in parser.finish() {
                    match d {
                        StreamDelta::Content(c) => content.push_str(&c),
                        StreamDelta::ToolCall(tc) => calls.push(tc),
                        StreamDelta::Reasoning(_) => panic!("unexpected reasoning"),
                    }
                }
                assert_eq!(calls.len(), 1, "tool_parser={tool_parser:?} chunk_chars={chunk_chars}");
                assert_eq!(calls[0].name, "write_note");
                assert_eq!(calls[0].arguments, expected.tool_calls[0].arguments);
                assert_eq!(content, "Saving note.\nDone.");
            }
        }
    }

    #[test]
    fn stream_output_parser_does_not_reenter_think_after_close_or_visible_content() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::Qwen3Coder),
            tool_call_end_token: Some("</tool_call>".into()),
        };

        let cases = [
            (
                false,
                "<think>plan step</think>\nMention literal <think> tag.\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                true,
                "plan step</think>\nMention literal <think> tag.\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                false,
                "Use <think> carefully.\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                false,
                "  \n<think>spaced plan</think>\nAfter <think> literal.\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
            ),
        ];

        for (starts_in_think, raw) in cases {
            let expected = parse_assistant_output_with_options(&cfg, raw, starts_in_think);
            assert_eq!(expected.tool_calls.len(), 1, "non-streaming must find tool call for {raw:?}");

            let chars: Vec<char> = raw.chars().collect();
            for chunk_chars in [1usize, 2, 5, raw.len()] {
                let mut parser = StreamOutputParser::with_starts_in_think(&cfg, starts_in_think);
                let mut reasoning = String::new();
                let mut content = String::new();
                let mut calls = Vec::new();
                for slice in chars.chunks(chunk_chars) {
                    let s: String = slice.iter().collect();
                    for d in parser.push(&s) {
                        match d {
                            StreamDelta::Reasoning(r) => reasoning.push_str(&r),
                            StreamDelta::Content(c) => content.push_str(&c),
                            StreamDelta::ToolCall(tc) => calls.push(tc),
                        }
                    }
                }
                for d in parser.finish() {
                    match d {
                        StreamDelta::Reasoning(r) => reasoning.push_str(&r),
                        StreamDelta::Content(c) => content.push_str(&c),
                        StreamDelta::ToolCall(tc) => calls.push(tc),
                    }
                }

                assert_eq!(
                    (!reasoning.is_empty()).then_some(reasoning),
                    expected.reasoning,
                    "reasoning mismatch for starts_in_think={starts_in_think} chunk_chars={chunk_chars}"
                );
                assert_eq!(
                    content.trim(),
                    expected.content.trim(),
                    "content mismatch for starts_in_think={starts_in_think} chunk_chars={chunk_chars}"
                );
                assert_eq!(
                    calls.len(),
                    expected.tool_calls.len(),
                    "tool_call count mismatch for starts_in_think={starts_in_think} chunk_chars={chunk_chars}"
                );
                assert_eq!(calls[0].name, expected.tool_calls[0].name);
                assert_eq!(calls[0].arguments, expected.tool_calls[0].arguments);
                assert!(parser.has_tool_calls());
            }
        }
    }
}
