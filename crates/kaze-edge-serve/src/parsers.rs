//! Model-agnostic pluggable tool-call and reasoning parsers driven by
//! `kaze_edge_manifest::ChatConfig` (`tool_parser`, `reasoning_parser`, and optional
//! declarative `reasoning_open`/`reasoning_close`/`tool_open`/`tool_close` delimiters).
//!
//! Supports both non-streaming full-output parsing ([`parse_assistant_output`],
//! [`parse_assistant_output_with_schemas`]) and real-time incremental SSE streaming
//! ([`StreamOutputParser`]) with schema-aware XML parameter typing and live
//! incremental `arguments` / `input_json_delta` streaming before the closing tool tag.

use kaze_edge_manifest::{ChatConfig, ReasoningParser, ToolParser};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Default opening tag recognized by `ReasoningParser::ThinkTags` / `Auto`.
pub const REASONING_OPEN_TAG: &str = "<think>";
/// Default closing tag recognized by `ReasoningParser::ThinkTags` / `Auto`.
pub const REASONING_CLOSE_TAG: &str = "</think>";
/// Default opening tag recognized for tool-call blocks when `ChatConfig::tool_open` is `None`.
pub const DEFAULT_TOOL_OPEN_TAG: &str = "<tool_call>";
/// Default closing tag recognized for tool-call blocks when `ChatConfig::tool_close` is `None`.
pub const DEFAULT_TOOL_CLOSE_TAG: &str = "</tool_call>";

const FUNC_PREFIX: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_PREFIX: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

/// Declarative delimiter strings resolved from [`ChatConfig`] (defaulting to `<think>`,
/// `</think>`, `<tool_call>`, and `</tool_call>` when `None`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParserDelimiters {
    pub reasoning_open: String,
    pub reasoning_close: String,
    pub tool_open: String,
    pub tool_close: String,
}

impl Default for ParserDelimiters {
    fn default() -> Self {
        Self {
            reasoning_open: REASONING_OPEN_TAG.to_string(),
            reasoning_close: REASONING_CLOSE_TAG.to_string(),
            tool_open: DEFAULT_TOOL_OPEN_TAG.to_string(),
            tool_close: DEFAULT_TOOL_CLOSE_TAG.to_string(),
        }
    }
}

impl ParserDelimiters {
    /// Resolves declarative delimiters from `cfg`, falling back to standard defaults when
    /// omitted (`None`) or empty.
    pub fn from_config(cfg: &ChatConfig) -> Self {
        let resolve = |opt: Option<&String>, default: &str| -> String {
            opt.map(String::as_str).filter(|s| !s.is_empty()).unwrap_or(default).to_string()
        };
        Self {
            reasoning_open: resolve(cfg.reasoning_open.as_ref(), REASONING_OPEN_TAG),
            reasoning_close: resolve(cfg.reasoning_close.as_ref(), REASONING_CLOSE_TAG),
            tool_open: resolve(cfg.tool_open.as_ref(), DEFAULT_TOOL_OPEN_TAG),
            tool_close: resolve(cfg.tool_close.as_ref(), DEFAULT_TOOL_CLOSE_TAG),
        }
    }
}

/// Declared JSON Schema parameter types keyed by `tool_name -> param_name -> json_type`
/// (e.g. `"string"`, `"integer"`, `"number"`, `"boolean"`, `"array"`, `"object"`).
pub type ToolParamSchemas = BTreeMap<String, BTreeMap<String, String>>;

/// Builds a [`ToolParamSchemas`] map from canonical OpenAI or Anthropic `tools` JSON definitions
/// so XML tool parsers never coerce declared `"string"` parameters (like `"true"`, `"404"`,
/// `"null"`, `"[]"`) into JSON booleans, numbers, nulls, or arrays.
pub fn extract_tool_param_schemas(tools: &[Value]) -> ToolParamSchemas {
    let mut out = ToolParamSchemas::new();
    for tool in tools {
        let Some(obj) = tool.as_object() else {
            continue;
        };
        let (name_opt, schema_opt) = if let Some(func) = obj.get("function").and_then(Value::as_object) {
            (func.get("name").and_then(Value::as_str), func.get("parameters").and_then(Value::as_object))
        } else {
            (
                obj.get("name").and_then(Value::as_str),
                obj.get("input_schema").or_else(|| obj.get("parameters")).and_then(Value::as_object),
            )
        };
        let Some(name) = name_opt.filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(props) = schema_opt.and_then(|s| s.get("properties")).and_then(Value::as_object) else {
            continue;
        };
        let entry = out.entry(name.to_string()).or_default();
        for (param_name, prop_val) in props {
            if let Some(ty) = extract_json_schema_type(prop_val) {
                entry.insert(param_name.clone(), ty);
            }
        }
    }
    out
}

fn extract_json_schema_type(prop_val: &Value) -> Option<String> {
    let ty_val = prop_val.get("type")?;
    match ty_val {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) => {
            let non_null: Vec<&str> = arr.iter().filter_map(Value::as_str).filter(|&s| s != "null").collect();
            (non_null.len() == 1).then(|| non_null[0].to_string())
        }
        _ => None,
    }
}

fn format_tool_call_id(id_prefix: Option<&str>, index: usize) -> String {
    match id_prefix {
        Some(prefix) if !prefix.is_empty() => format!("call_{prefix}_{index}"),
        _ => format!("call_{index}"),
    }
}

/// Selected tool-call output parser kind (configured via `manifest.chat.tool_parser`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolParserKind {
    #[default]
    None,
    /// XML-inline format: `<tool_open>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n<tool_close>`.
    XmlFunction,
    /// JSON-in-tag format: `<tool_open>\n{"name": "...", "arguments": {...}}\n<tool_close>`.
    JsonTag,
    /// JSON-array format: `[{"name": "...", "arguments": {...}}, ...]` inside optional
    /// `<tool_open>`/`<tool_close>` tags or as a raw bracketed tool block.
    JsonArray,
    /// Auto-detects `XmlFunction`, `JsonTag`, or `JsonArray` inside `<tool_open>...</tool_close>` blocks.
    Auto,
}

impl ToolParserKind {
    /// Resolves parser kind from a `manifest.chat` configuration.
    pub fn from_config(cfg: &ChatConfig) -> Self {
        match cfg.tool_parser.unwrap_or(ToolParser::None) {
            ToolParser::None => ToolParserKind::None,
            ToolParser::XmlFunction => ToolParserKind::XmlFunction,
            ToolParser::JsonTag => ToolParserKind::JsonTag,
            ToolParser::JsonArray => ToolParserKind::JsonArray,
            ToolParser::Auto => ToolParserKind::Auto,
        }
    }
}

/// Selected reasoning / thinking output parser kind (configured via `manifest.chat.reasoning_parser`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningParserKind {
    #[default]
    None,
    /// `<think>...</think>` blocks (including leading implicit `<think>` when `starts_in_think == true`).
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
    /// Blocks in emission order, with tool arguments stored only in `tool_calls`.
    pub blocks: Vec<AssistantBlock>,
}

/// A complete block in stream order. Byte ranges index the parsed reasoning or content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantBlock {
    Thinking(std::ops::Range<usize>),
    Text(std::ops::Range<usize>),
    ToolUse(usize),
}

/// Incremental delta emitted by [`StreamOutputParser`] for real-time SSE streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    /// Atomic tool call emitted when incremental streaming cannot determine the header early.
    ToolCall(ParsedToolCall),
    /// Opening header of an incrementally streamed tool call (`id` and `name` known).
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Incremental JSON fragment for the currently open tool call's arguments (`partial_json`).
    ToolCallArgumentsDelta {
        index: usize,
        delta: String,
    },
    /// Completion marker of the currently open tool call (emitted only upon closing `</tool_call>`).
    ToolCallEnd {
        index: usize,
    },
}

/// Returns `true` if `rendered_prompt` ends with an unclosed default `<think>` tag so the
/// assistant's very first generated tokens belong inside the reasoning block.
pub fn prompt_ends_with_open_think(rendered_prompt: &str) -> bool {
    rendered_prompt.trim_end().ends_with(REASONING_OPEN_TAG)
}

/// Returns `true` if `rendered_prompt` ends with the configured declarative `reasoning_open`
/// delimiter (defaulting to `<think>` when `cfg.reasoning_open` is `None`).
pub fn prompt_ends_with_open_reasoning(cfg: &ChatConfig, rendered_prompt: &str) -> bool {
    let delims = ParserDelimiters::from_config(cfg);
    rendered_prompt.trim_end().ends_with(delims.reasoning_open.as_str())
}

/// Parses a complete raw assistant completion using `cfg` (deterministic local IDs `call_0`, `call_1`, ...).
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
    parse_assistant_output_with_schemas(cfg, raw, starts_in_think, &ToolParamSchemas::new(), None)
}

/// Parses a complete raw assistant completion using `cfg`, `starts_in_think`, declared
/// `tool_schemas` (preventing XML string-to-JSON coercion on `"string"` parameters), and
/// optional request-scoped `id_prefix`.
///
/// Implemented directly over [`StreamOutputParser`] + [`StreamOutputParser::finish`] so
/// streaming and non-streaming parsing have 100% behavioral parity.
pub fn parse_assistant_output_with_schemas(
    cfg: &ChatConfig,
    raw: &str,
    starts_in_think: bool,
    tool_schemas: &ToolParamSchemas,
    id_prefix: Option<&str>,
) -> ParsedAssistantOutput {
    let mut parser =
        StreamOutputParser::with_options(cfg, starts_in_think, tool_schemas.clone(), id_prefix.map(str::to_string));
    let mut out = ParsedAssistantOutput::default();
    let mut active_calls = BTreeMap::new();
    let mut deltas = parser.push(raw);
    deltas.extend(parser.finish());
    for delta in deltas {
        let call = match delta {
            StreamDelta::Reasoning(r) => {
                if r.is_empty() {
                    continue;
                }
                let reasoning = out.reasoning.get_or_insert_with(String::new);
                let start = reasoning.len();
                reasoning.push_str(&r);
                match out.blocks.last_mut() {
                    Some(AssistantBlock::Thinking(range)) => range.end = reasoning.len(),
                    _ => out.blocks.push(AssistantBlock::Thinking(start..reasoning.len())),
                }
                continue;
            }
            StreamDelta::Content(c) => {
                if c.is_empty() {
                    continue;
                }
                let start = out.content.len();
                out.content.push_str(&c);
                match out.blocks.last_mut() {
                    Some(AssistantBlock::Text(range)) => range.end = out.content.len(),
                    _ => out.blocks.push(AssistantBlock::Text(start..out.content.len())),
                }
                continue;
            }
            StreamDelta::ToolCall(tc) => tc,
            StreamDelta::ToolCallStart { index, id, name } => {
                active_calls.insert(index, ParsedToolCall { id, name, arguments: String::new() });
                continue;
            }
            StreamDelta::ToolCallArgumentsDelta { index, delta } => {
                if let Some(tc) = active_calls.get_mut(&index) {
                    tc.arguments.push_str(&delta);
                }
                continue;
            }
            StreamDelta::ToolCallEnd { index } => {
                // Closing an unfinished stream at EOF does not complete the tool call.
                let Some(call) = active_calls.remove(&index).filter(|_| parser.is_tool_call_completed(index)) else {
                    continue;
                };
                call
            }
        };
        out.blocks.push(AssistantBlock::ToolUse(out.tool_calls.len()));
        out.tool_calls.push(call);
    }
    if !out.tool_calls.is_empty() {
        // Trim only the outer text boundary, preserving whitespace between blocks.
        let left = out.content.len() - out.content.trim_start().len();
        out.content.truncate(out.content.trim_end().len());
        out.content.drain(..left.min(out.content.len()));
        out.blocks.retain_mut(|block| {
            if let AssistantBlock::Text(range) = block {
                range.start = range.start.saturating_sub(left);
                range.end = range.end.saturating_sub(left).min(out.content.len());
                range.start < range.end
            } else {
                true
            }
        });
    }
    out
}

fn find_json_tool_call_close(after_open: &str, tool_close: &str) -> Option<usize> {
    let bytes = after_open.as_bytes();
    let close_bytes = tool_close.as_bytes();
    if close_bytes.is_empty() {
        return None;
    }
    let first_close = close_bytes[0];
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
        } else if b == first_close && bytes[i..].starts_with(close_bytes) {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

/// Scans `s` (starting with optional whitespace then `[`) for the matching balanced closing `]`
/// outside JSON string literals, returning the byte offset immediately AFTER `]`.
fn find_balanced_json_array_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'[' {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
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
        } else {
            match b {
                b'"' => in_string = true,
                b'[' => depth += 1,
                b']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Finds the byte offset of `tool_close` immediately following `</function>` (plus optional
/// ASCII whitespace), skipping any candidate that is still followed by an unmatched `</parameter>`
/// before the next `tool_open` or `<parameter=`.
fn find_xml_tool_call_close(after_open: &str, tool_open: &str, tool_close: &str) -> Option<usize> {
    let mut search_from = 0usize;
    let mut fallback: Option<usize> = None;
    while let Some(rel_fc) = after_open[search_from..].find(FUNC_CLOSE) {
        let fc_end = search_from + rel_fc + FUNC_CLOSE.len();
        let after_fc = &after_open[fc_end..];
        let ws_len = after_fc.len() - after_fc.trim_start().len();
        let after_ws = &after_fc[ws_len..];
        if after_ws.starts_with(tool_close) {
            let tc_close_pos = fc_end + ws_len;
            let after_tc = &after_open[tc_close_pos + tool_close.len()..];
            // Check whether a dangling `</parameter>` appears before the next `tool_open` or
            // `<parameter=` (which means this `</function><tool_close>` was literal text inside
            // a parameter value).
            let next_param_close = after_tc.find(PARAM_CLOSE);
            let next_open = after_tc.find(tool_open).into_iter().chain(after_tc.find(PARAM_PREFIX)).min();
            let inside_param = match (next_param_close, next_open) {
                (Some(pc), Some(no)) => pc < no,
                (Some(_), None) => true,
                _ => false,
            };
            if !inside_param {
                return Some(tc_close_pos);
            }
            fallback = Some(tc_close_pos);
        }
        search_from = fc_end;
    }
    fallback
}

fn parse_tool_block_multi(
    block: &str,
    kind: ToolParserKind,
    base_index: usize,
    tool_schemas: &ToolParamSchemas,
    id_prefix: Option<&str>,
) -> Vec<ParsedToolCall> {
    let single_id = format_tool_call_id(id_prefix, base_index);
    match kind {
        ToolParserKind::None => Vec::new(),
        ToolParserKind::XmlFunction => parse_xml_function_block(block, &single_id, tool_schemas).into_iter().collect(),
        ToolParserKind::JsonTag => parse_json_tag_block(block, &single_id).into_iter().collect(),
        ToolParserKind::JsonArray => parse_json_array_block(block, base_index, id_prefix).unwrap_or_default(),
        ToolParserKind::Auto => {
            let trimmed = block.trim_start();
            if trimmed.starts_with('[') {
                if let Some(arr) = parse_json_array_block(block, base_index, id_prefix) {
                    return arr;
                }
                parse_json_tag_block(block, &single_id)
                    .or_else(|| parse_xml_function_block(block, &single_id, tool_schemas))
                    .into_iter()
                    .collect()
            } else if trimmed.starts_with('{') {
                parse_json_tag_block(block, &single_id)
                    .or_else(|| parse_xml_function_block(block, &single_id, tool_schemas))
                    .into_iter()
                    .collect()
            } else if block.contains(FUNC_PREFIX) {
                parse_xml_function_block(block, &single_id, tool_schemas)
                    .or_else(|| parse_json_tag_block(block, &single_id))
                    .into_iter()
                    .collect()
            } else {
                parse_json_tag_block(block, &single_id)
                    .or_else(|| parse_xml_function_block(block, &single_id, tool_schemas))
                    .into_iter()
                    .collect()
            }
        }
    }
}

fn is_valid_xml_param_key(key: &str) -> bool {
    !key.is_empty() && !key.bytes().any(|b| b.is_ascii_whitespace() || matches!(b, b'<' | b'>' | b'"' | b'\'' | b'='))
}

fn parse_next_param_key(s: &str) -> Option<&str> {
    let after = s.strip_prefix(PARAM_PREFIX)?;
    let gt = after.find('>')?;
    let key = after[..gt].trim();
    is_valid_xml_param_key(key).then_some(key)
}

/// Finds the anchored closing `</parameter>` inside `val_after_gt` (which is already bounded by
/// `</function>`): prefers a `</parameter>` followed by optional whitespace + either end-of-body
/// or the next valid `<parameter=KEY>` (preferring declared parameter keys when schemas exist),
/// falling back to `rfind("</parameter>")` so literal `</parameter>` inside code never truncates.
fn find_anchored_param_close(val_after_gt: &str, declared_params: Option<&BTreeMap<String, String>>) -> Option<usize> {
    let mut search_from = 0usize;
    let mut fallback_anchored: Option<usize> = None;
    while let Some(rel) = val_after_gt[search_from..].find(PARAM_CLOSE) {
        let pos = search_from + rel;
        let after = val_after_gt[pos + PARAM_CLOSE.len()..].trim_start();
        if after.is_empty() {
            return Some(pos);
        }
        if let Some(next_key) = parse_next_param_key(after) {
            if let Some(schema_map) = declared_params {
                if !schema_map.is_empty() {
                    if schema_map.contains_key(next_key) {
                        return Some(pos);
                    }
                    fallback_anchored.get_or_insert(pos);
                } else {
                    return Some(pos);
                }
            } else {
                return Some(pos);
            }
        }
        search_from = pos + PARAM_CLOSE.len();
    }
    fallback_anchored.or_else(|| val_after_gt.rfind(PARAM_CLOSE))
}

fn parse_xml_function_block(block: &str, id: &str, tool_schemas: &ToolParamSchemas) -> Option<ParsedToolCall> {
    let fn_start = block.find(FUNC_PREFIX)?;
    let after_fn_prefix = &block[fn_start + FUNC_PREFIX.len()..];
    let fn_name_end = after_fn_prefix.find('>')?;
    let name = after_fn_prefix[..fn_name_end].trim();
    if name.is_empty() {
        return None;
    }

    let body_start = &after_fn_prefix[fn_name_end + 1..];
    // Anchor strictly on `</function>` (`rfind`) — never accept an unclosed `<function=...>`.
    let func_end = body_start.rfind(FUNC_CLOSE)?;
    let body = &body_start[..func_end];
    let declared_params = tool_schemas.get(name);

    let mut params: BTreeMap<String, Value> = BTreeMap::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find(PARAM_PREFIX) {
        let after_p = &cursor[p_start + PARAM_PREFIX.len()..];
        let Some(key_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..key_end].trim();
        let val_after_gt = &after_p[key_end + 1..];
        let Some(close_idx) = find_anchored_param_close(val_after_gt, declared_params) else {
            break;
        };
        let raw_val = strip_single_enclosing_newlines(&val_after_gt[..close_idx]);
        if !key.is_empty() {
            let declared_type = declared_params.and_then(|m| m.get(key)).map(String::as_str);
            params.insert(key.to_string(), parse_param_value_with_schema(raw_val, declared_type));
        }
        cursor = &val_after_gt[close_idx + PARAM_CLOSE.len()..];
    }

    let arguments = serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_string());
    Some(ParsedToolCall { id: id.to_string(), name: name.to_string(), arguments })
}

fn parse_json_tool_call_value(val: &Value, id: &str) -> Option<ParsedToolCall> {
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

fn parse_json_tag_block(block: &str, id: &str) -> Option<ParsedToolCall> {
    let trimmed = block.trim();
    let val: Value = serde_json::from_str(trimmed).ok()?;
    parse_json_tool_call_value(&val, id)
}

fn parse_json_array_block(block: &str, base_index: usize, id_prefix: Option<&str>) -> Option<Vec<ParsedToolCall>> {
    let trimmed = block.trim();
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let items = val.as_array()?;
    if items.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for (offset, item) in items.iter().enumerate() {
        let id = format_tool_call_id(id_prefix, base_index + offset);
        out.push(parse_json_tool_call_value(item, &id)?);
    }
    Some(out)
}

fn parse_param_value_with_schema(raw: &str, declared_type: Option<&str>) -> Value {
    // Declared `"string"` parameters MUST NEVER be coerced to JSON Bool / Number / Null / Array / Object.
    if declared_type == Some("string") {
        return Value::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            let matches_schema = match declared_type {
                Some("boolean") => parsed.is_boolean(),
                Some("integer") => parsed.as_i64().is_some() || parsed.as_u64().is_some(),
                Some("number") => parsed.is_number(),
                Some("array") => parsed.is_array(),
                Some("object") => parsed.is_object(),
                Some("null") => parsed.is_null(),
                _ => matches!(
                    parsed,
                    Value::Object(_) | Value::Array(_) | Value::Bool(_) | Value::Null | Value::Number(_)
                ),
            };
            if matches_schema {
                return parsed;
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

fn escape_json_str_fragment(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Returns `true` if `trimmed_start` cannot possibly parse as a JSON Object/Array/Bool/Null/Number,
/// meaning an untyped XML parameter starting with these characters is guaranteed to be a string.
fn cannot_be_json_non_string(s: &str) -> bool {
    let trimmed = s.trim_start();
    let Some(first) = trimmed.as_bytes().first().copied() else {
        return false;
    };
    !matches!(first, b'{' | b'[' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Think,
    Content,
    ToolCall,
    RawJsonArray,
}

#[derive(Debug)]
enum XmlParamMode {
    BetweenParams,
    /// Streaming a known-string parameter live chunk-by-chunk as JSON-escaped characters.
    InStringParam {
        stripped_leading_nl: bool,
        pending_val: String,
    },
    /// Buffering a potentially non-string parameter until its anchored `</parameter>` boundary.
    InTypedParam {
        key: String,
        declared_type: Option<String>,
        buf: String,
    },
    /// Saw `</function>`, waiting for declarative `tool_close`.
    AwaitingToolCallClose,
}

#[derive(Debug)]
struct XmlStreamState {
    index: usize,
    name: String,
    opened_brace: bool,
    param_count: usize,
    mode: XmlParamMode,
    buf: String,
}

#[derive(Debug)]
struct JsonTagStreamState {
    index: usize,
    brace_depth: usize,
    in_string: bool,
    escaped: bool,
    args_done: bool,
    /// Scan cursor into `tool_buf` for bytes already emitted as `ToolCallArgumentsDelta` or scanned.
    pos: usize,
}

#[derive(Debug)]
enum ToolStreamMode {
    Undecided,
    Xml(XmlStreamState),
    JsonTag(JsonTagStreamState),
    /// Buffered fallback (e.g. JSON arrays, or JSON-in-tag where `"arguments"` appeared before `"name"` or is a string).
    BufferedFallback,
}

/// Incremental SSE output parser transforming raw streamed text chunks into typed
/// [`StreamDelta`] events (including live incremental `ToolCallStart`,
/// `ToolCallArgumentsDelta`, and `ToolCallEnd` deltas before the closing tool tag).
#[derive(Debug)]
pub struct StreamOutputParser {
    reasoning_kind: ReasoningParserKind,
    tool_kind: ToolParserKind,
    delimiters: ParserDelimiters,
    allow_close_at_bracket: bool,
    tool_schemas: ToolParamSchemas,
    id_prefix: Option<String>,
    state: StreamState,
    think_closed: bool,
    pending: String,
    tool_buf: String,
    tool_mode: ToolStreamMode,
    tool_scan_pos: usize,
    tool_in_json_str: bool,
    tool_json_escape: bool,
    trim_next_newline: bool,
    next_tool_index: usize,
    completed_tool_calls: usize,
    completed_tool_indices: BTreeSet<usize>,
}

impl StreamOutputParser {
    /// Creates an incremental parser from `cfg` (starting outside reasoning block).
    pub fn new(cfg: &ChatConfig) -> Self {
        Self::with_options(cfg, false, ToolParamSchemas::new(), None)
    }

    /// Creates an incremental parser from `cfg`, optionally starting inside a reasoning block
    /// when the rendered prompt ended with the configured `reasoning_open` delimiter.
    pub fn with_starts_in_think(cfg: &ChatConfig, starts_in_think: bool) -> Self {
        Self::with_options(cfg, starts_in_think, ToolParamSchemas::new(), None)
    }

    /// Creates an incremental parser with declared `tool_schemas` and optional request `id_prefix`.
    pub fn with_options(
        cfg: &ChatConfig,
        starts_in_think: bool,
        tool_schemas: ToolParamSchemas,
        id_prefix: Option<String>,
    ) -> Self {
        let reasoning_kind = ReasoningParserKind::from_config(cfg);
        let tool_kind = ToolParserKind::from_config(cfg);
        let delimiters = ParserDelimiters::from_config(cfg);
        let allow_close_at_bracket = cfg.tool_open.as_deref().is_some_and(|s| !s.is_empty())
            && cfg.tool_close.as_deref().is_none_or(str::is_empty);
        let state = if reasoning_kind == ReasoningParserKind::ThinkTags && starts_in_think {
            StreamState::Think
        } else {
            StreamState::Content
        };
        Self {
            reasoning_kind,
            tool_kind,
            delimiters,
            allow_close_at_bracket,
            tool_schemas,
            id_prefix,
            state,
            think_closed: false,
            pending: String::new(),
            tool_buf: String::new(),
            tool_mode: ToolStreamMode::Undecided,
            tool_scan_pos: 0,
            tool_in_json_str: false,
            tool_json_escape: false,
            trim_next_newline: false,
            next_tool_index: 0,
            completed_tool_calls: 0,
            completed_tool_indices: BTreeSet::new(),
        }
    }

    /// Returns `true` if at least one **completed** structured tool call has been emitted.
    /// Unclosed truncated tool calls never set this to `true`.
    pub fn has_tool_calls(&self) -> bool {
        self.completed_tool_calls > 0
    }

    /// Returns the number of completed structured tool calls emitted so far.
    pub fn tool_call_count(&self) -> usize {
        self.completed_tool_calls
    }

    /// Returns `true` if the tool call emitted with `index` completed cleanly (matching closing
    /// delimiter) rather than being closed by stray trailing text or EOF truncation.
    pub fn is_tool_call_completed(&self, index: usize) -> bool {
        self.completed_tool_indices.contains(&index)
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
    /// Never marks an unclosed tool block as completed on truncation:
    /// - If no tool header was emitted yet, flushes raw buffered text as `Content`.
    /// - If an incremental tool call was already started, closes the open tool call block
    ///   without incrementing `completed_tool_calls` (so `finish_reason` stays `length`/`stop`).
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
                match &self.tool_mode {
                    ToolStreamMode::Undecided | ToolStreamMode::BufferedFallback => {
                        self.tool_buf.push_str(&std::mem::take(&mut self.pending));
                        out.push(StreamDelta::Content(format!("{}{}", self.delimiters.tool_open, self.tool_buf)));
                    }
                    ToolStreamMode::Xml(x) => {
                        out.push(StreamDelta::ToolCallEnd { index: x.index });
                    }
                    ToolStreamMode::JsonTag(h) => {
                        out.push(StreamDelta::ToolCallEnd { index: h.index });
                    }
                }
                self.reset_tool_buf();
            }
            StreamState::RawJsonArray => {
                self.tool_buf.push_str(&std::mem::take(&mut self.pending));
                if !self.tool_buf.is_empty() {
                    out.push(StreamDelta::Content(std::mem::take(&mut self.tool_buf)));
                }
                self.reset_tool_buf();
            }
        }
        self.state = StreamState::Content;
        out
    }

    fn reset_tool_buf(&mut self) {
        self.tool_buf.clear();
        self.tool_mode = ToolStreamMode::Undecided;
        self.tool_scan_pos = 0;
        self.tool_in_json_str = false;
        self.tool_json_escape = false;
    }

    fn alloc_tool_index_and_id(&mut self) -> (usize, String) {
        let idx = self.next_tool_index;
        self.next_tool_index += 1;
        let id = format_tool_call_id(self.id_prefix.as_deref(), idx);
        (idx, id)
    }

    /// Incrementally scans `self.tool_buf` for the closing `self.delimiters.tool_close` tag when
    /// in buffered fallback mode.
    fn scan_tool_buf_for_close_buffered(&mut self) -> Option<usize> {
        let trimmed = self.tool_buf.trim_start();
        if trimmed.is_empty() {
            return None;
        }
        let tool_close = self.delimiters.tool_close.as_str();
        let check_json_strings = (matches!(self.tool_kind, ToolParserKind::JsonTag | ToolParserKind::Auto)
            && trimmed.starts_with('{'))
            || (matches!(self.tool_kind, ToolParserKind::JsonArray | ToolParserKind::Auto) && trimmed.starts_with('['));

        if !check_json_strings {
            if trimmed.starts_with(FUNC_PREFIX) {
                return find_xml_tool_call_close(&self.tool_buf, self.delimiters.tool_open.as_str(), tool_close);
            }
            if let Some(rel) = self.tool_buf[self.tool_scan_pos..].find(tool_close) {
                return Some(self.tool_scan_pos + rel);
            }
            let mut next_pos = self.tool_buf.len().saturating_sub(tool_close.len().saturating_sub(1));
            while next_pos > 0 && !self.tool_buf.is_char_boundary(next_pos) {
                next_pos -= 1;
            }
            self.tool_scan_pos = next_pos;
            return None;
        }

        let bytes = self.tool_buf.as_bytes();
        let close_bytes = tool_close.as_bytes();
        if close_bytes.is_empty() {
            return None;
        }
        let first_close = close_bytes[0];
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
            } else if b == first_close {
                let tail = &bytes[i..];
                if tail.starts_with(close_bytes) {
                    return Some(i);
                }
                if tail.len() < close_bytes.len() && close_bytes.starts_with(tail) {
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
                    return;
                } else if !self.pending.is_empty() {
                    self.trim_next_newline = false;
                }
            }

            match self.state {
                StreamState::Think => {
                    let think_close_len = self.delimiters.reasoning_close.len();
                    if let Some(close_idx) = self.pending.find(self.delimiters.reasoning_close.as_str()) {
                        if close_idx > 0 {
                            out.push(StreamDelta::Reasoning(self.pending[..close_idx].to_string()));
                        }
                        self.pending.drain(..close_idx + think_close_len);
                        self.state = StreamState::Content;
                        self.think_closed = true;
                        self.trim_next_newline = true;
                        continue;
                    }
                    let keep =
                        longest_suffix_matching_prefix(&self.pending, &[self.delimiters.reasoning_close.as_str()]);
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
                        self.pending
                            .find(self.delimiters.reasoning_open.as_str())
                            .filter(|&ti| self.pending[..ti].trim().is_empty())
                    } else {
                        None
                    };
                    let tool_pos =
                        if check_tool { self.pending.find(self.delimiters.tool_open.as_str()) } else { None };

                    // For `ToolParserKind::JsonArray`, also scan for raw bracketed `[{...}]` blocks
                    // while respecting prefixes of `tool_open` (e.g. `[TOOL_CALLS]`).
                    let mut raw_arr_pos: Option<usize> = None;
                    let mut raw_arr_hold_at: Option<usize> = None;
                    if self.tool_kind == ToolParserKind::JsonArray {
                        let limit = tool_pos.unwrap_or(self.pending.len());
                        let mut scan = 0usize;
                        while scan < limit {
                            let Some(rel) = self.pending[scan..limit].find('[') else {
                                break;
                            };
                            let pos = scan + rel;
                            let tail = &self.pending[pos..];
                            if tail.len() < self.delimiters.tool_open.len()
                                && self.delimiters.tool_open.starts_with(tail)
                            {
                                raw_arr_hold_at = Some(pos);
                                break;
                            }
                            let after_ws = self.pending[pos + 1..].trim_start();
                            if after_ws.is_empty() {
                                raw_arr_hold_at = Some(pos);
                                break;
                            }
                            if after_ws.starts_with('{') {
                                raw_arr_pos = Some(pos);
                                break;
                            }
                            scan = pos + 1;
                        }
                    }

                    // Determine the earliest confirmed event among think_open, tool_open, raw_arr_pos.
                    enum NextEvent {
                        Think(usize),
                        Tool(usize),
                        RawArray(usize),
                    }
                    let mut earliest: Option<NextEvent> = None;
                    if let Some(ti) = think_pos {
                        earliest = Some(NextEvent::Think(ti));
                    }
                    if let Some(ci) = tool_pos {
                        let replace = match earliest {
                            None => true,
                            Some(NextEvent::Think(ti)) => ci < ti,
                            _ => false,
                        };
                        if replace {
                            earliest = Some(NextEvent::Tool(ci));
                        }
                    }
                    if let Some(ai) = raw_arr_pos {
                        let replace = match earliest {
                            None => true,
                            Some(NextEvent::Think(ti)) => ai < ti,
                            Some(NextEvent::Tool(ci)) => ai < ci,
                            Some(NextEvent::RawArray(_)) => false,
                        };
                        if replace {
                            earliest = Some(NextEvent::RawArray(ai));
                        }
                    }

                    match earliest {
                        Some(NextEvent::Think(ti)) => {
                            if ti > 0 {
                                out.push(StreamDelta::Content(self.pending[..ti].to_string()));
                            }
                            let open_len = self.delimiters.reasoning_open.len();
                            self.pending.drain(..ti + open_len);
                            self.state = StreamState::Think;
                            continue;
                        }
                        Some(NextEvent::Tool(ci)) => {
                            if ci > 0 {
                                let piece = self.pending[..ci].to_string();
                                if !piece.trim().is_empty() {
                                    self.think_closed = true;
                                }
                                out.push(StreamDelta::Content(piece));
                            }
                            let open_len = self.delimiters.tool_open.len();
                            self.pending.drain(..ci + open_len);
                            self.reset_tool_buf();
                            self.think_closed = true;
                            self.state = StreamState::ToolCall;
                            continue;
                        }
                        Some(NextEvent::RawArray(ai)) => {
                            if ai > 0 {
                                let piece = self.pending[..ai].to_string();
                                if !piece.trim().is_empty() {
                                    self.think_closed = true;
                                }
                                out.push(StreamDelta::Content(piece));
                            }
                            self.pending.drain(..ai);
                            self.reset_tool_buf();
                            self.think_closed = true;
                            self.state = StreamState::RawJsonArray;
                            continue;
                        }
                        None => {
                            let mut tags: [&str; 2] = ["", ""];
                            let mut ntags = 0usize;
                            if check_think {
                                tags[ntags] = self.delimiters.reasoning_open.as_str();
                                ntags += 1;
                            }
                            if check_tool {
                                tags[ntags] = self.delimiters.tool_open.as_str();
                                ntags += 1;
                            }
                            let keep = longest_suffix_matching_prefix(&self.pending, &tags[..ntags]);
                            let mut emit_len = self.pending.len().saturating_sub(keep);
                            if let Some(hold_pos) = raw_arr_hold_at {
                                emit_len = emit_len.min(hold_pos);
                            }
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
                    if self.drive_tool_call(out) {
                        continue;
                    }
                    return;
                }
                StreamState::RawJsonArray => {
                    if self.drive_raw_json_array(out) {
                        continue;
                    }
                    return;
                }
            }
        }
    }

    fn drive_raw_json_array(&mut self, out: &mut Vec<StreamDelta>) -> bool {
        if !self.pending.is_empty() {
            self.tool_buf.push_str(&std::mem::take(&mut self.pending));
        }
        let Some(arr_end) = find_balanced_json_array_end(&self.tool_buf) else {
            return false;
        };
        let remainder = self.tool_buf[arr_end..].to_string();
        let block = self.tool_buf[..arr_end].to_string();
        if let Some(calls) = parse_json_array_block(&block, self.next_tool_index, self.id_prefix.as_deref()) {
            let base = self.next_tool_index;
            self.next_tool_index += calls.len();
            self.completed_tool_calls += calls.len();
            for offset in 0..calls.len() {
                self.completed_tool_indices.insert(base + offset);
            }
            for tc in calls {
                out.push(StreamDelta::ToolCall(tc));
            }
            self.trim_next_newline = true;
        } else {
            out.push(StreamDelta::Content(block));
        }
        self.reset_tool_buf();
        self.pending = remainder;
        self.state = StreamState::Content;
        true
    }

    /// Drives the incremental tool-call parser. Returns `true` when the tool call closed and
    /// `self.state` transitioned back to `StreamState::Content` so `drain_ready` should loop.
    fn drive_tool_call(&mut self, out: &mut Vec<StreamDelta>) -> bool {
        if matches!(self.tool_mode, ToolStreamMode::Undecided) {
            if !self.pending.is_empty() {
                self.tool_buf.push_str(&std::mem::take(&mut self.pending));
            }
            let trimmed = self.tool_buf.trim_start();
            if trimmed.is_empty() {
                return false;
            }
            let allow_xml = matches!(self.tool_kind, ToolParserKind::XmlFunction | ToolParserKind::Auto);
            let allow_json_tag = matches!(self.tool_kind, ToolParserKind::JsonTag | ToolParserKind::Auto);

            if allow_xml && (trimmed.starts_with(FUNC_PREFIX) || FUNC_PREFIX.starts_with(trimmed)) {
                if let Some(after_prefix) = trimmed.strip_prefix(FUNC_PREFIX) {
                    if let Some(gt_rel) = after_prefix.find('>') {
                        let name = after_prefix[..gt_rel].trim().to_string();
                        if name.is_empty() {
                            self.tool_mode = ToolStreamMode::BufferedFallback;
                        } else {
                            let rest_body = after_prefix[gt_rel + 1..].to_string();
                            let (index, id) = self.alloc_tool_index_and_id();
                            out.push(StreamDelta::ToolCallStart { index, id, name: name.clone() });
                            self.tool_buf.clear();
                            self.tool_mode = ToolStreamMode::Xml(XmlStreamState {
                                index,
                                name,
                                opened_brace: false,
                                param_count: 0,
                                mode: XmlParamMode::BetweenParams,
                                buf: rest_body,
                            });
                        }
                    } else if self.tool_buf.contains(self.delimiters.tool_close.as_str()) {
                        self.tool_mode = ToolStreamMode::BufferedFallback;
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            } else if allow_json_tag && trimmed.starts_with('{') {
                match try_parse_json_tag_stream_header(&self.tool_buf) {
                    JsonTagHeaderProbe::NeedMore => {
                        if self.scan_tool_buf_for_close_buffered().is_some() {
                            self.tool_mode = ToolStreamMode::BufferedFallback;
                        } else {
                            return false;
                        }
                    }
                    JsonTagHeaderProbe::Fallback => {
                        self.tool_mode = ToolStreamMode::BufferedFallback;
                    }
                    JsonTagHeaderProbe::Ready { name, args_open_brace_pos } => {
                        let (index, id) = self.alloc_tool_index_and_id();
                        out.push(StreamDelta::ToolCallStart { index, id, name });
                        self.tool_mode = ToolStreamMode::JsonTag(JsonTagStreamState {
                            index,
                            brace_depth: 0,
                            in_string: false,
                            escaped: false,
                            args_done: false,
                            pos: args_open_brace_pos,
                        });
                    }
                }
            } else {
                self.tool_mode = ToolStreamMode::BufferedFallback;
            }
        }

        match &mut self.tool_mode {
            ToolStreamMode::Xml(_) => self.drive_xml_tool_call(out),
            ToolStreamMode::JsonTag(_) => self.drive_json_tag_tool_call(out),
            ToolStreamMode::BufferedFallback => {
                if !self.pending.is_empty() {
                    self.tool_buf.push_str(&std::mem::take(&mut self.pending));
                }
                if let Some(close_idx) = self.scan_tool_buf_for_close_buffered() {
                    let close_len = self.delimiters.tool_close.len();
                    let tail_start = close_idx + close_len;
                    let remainder = self.tool_buf[tail_start..].to_string();
                    self.tool_buf.truncate(close_idx);
                    let calls = parse_tool_block_multi(
                        &self.tool_buf,
                        self.tool_kind,
                        self.next_tool_index,
                        &self.tool_schemas,
                        self.id_prefix.as_deref(),
                    );
                    if !calls.is_empty() {
                        let base = self.next_tool_index;
                        self.next_tool_index += calls.len();
                        self.completed_tool_calls += calls.len();
                        for offset in 0..calls.len() {
                            self.completed_tool_indices.insert(base + offset);
                        }
                        for tc in calls {
                            out.push(StreamDelta::ToolCall(tc));
                        }
                    } else {
                        out.push(StreamDelta::Content(format!(
                            "{}{}{}",
                            self.delimiters.tool_open, self.tool_buf, self.delimiters.tool_close
                        )));
                    }
                    self.reset_tool_buf();
                    self.pending = remainder;
                    self.state = StreamState::Content;
                    self.trim_next_newline = true;
                    return true;
                }
                if self.allow_close_at_bracket
                    && matches!(self.tool_kind, ToolParserKind::JsonArray | ToolParserKind::Auto)
                    && self.tool_buf.trim_start().starts_with('[')
                {
                    if let Some(arr_end) = find_balanced_json_array_end(&self.tool_buf) {
                        let remainder = self.tool_buf[arr_end..].to_string();
                        let block = self.tool_buf[..arr_end].to_string();
                        if let Some(calls) =
                            parse_json_array_block(&block, self.next_tool_index, self.id_prefix.as_deref())
                        {
                            let base = self.next_tool_index;
                            self.next_tool_index += calls.len();
                            self.completed_tool_calls += calls.len();
                            for offset in 0..calls.len() {
                                self.completed_tool_indices.insert(base + offset);
                            }
                            for tc in calls {
                                out.push(StreamDelta::ToolCall(tc));
                            }
                            self.reset_tool_buf();
                            self.pending = remainder;
                            self.state = StreamState::Content;
                            self.trim_next_newline = true;
                            return true;
                        }
                    }
                }
                false
            }
            ToolStreamMode::Undecided => false,
        }
    }

    fn drive_xml_tool_call(&mut self, out: &mut Vec<StreamDelta>) -> bool {
        let incoming = std::mem::take(&mut self.pending);
        let declared_params = match &self.tool_mode {
            ToolStreamMode::Xml(x) => self.tool_schemas.get(&x.name).cloned(),
            _ => return false,
        };
        let ToolStreamMode::Xml(ref mut xml) = self.tool_mode else {
            return false;
        };

        if !incoming.is_empty() {
            match &mut xml.mode {
                XmlParamMode::InStringParam { pending_val, .. } => pending_val.push_str(&incoming),
                XmlParamMode::InTypedParam { buf, .. } => buf.push_str(&incoming),
                XmlParamMode::BetweenParams | XmlParamMode::AwaitingToolCallClose => xml.buf.push_str(&incoming),
            }
        }

        loop {
            match &mut xml.mode {
                XmlParamMode::BetweenParams => {
                    let trimmed_len = xml.buf.len() - xml.buf.trim_start().len();
                    if trimmed_len > 0 {
                        xml.buf.drain(..trimmed_len);
                    }
                    if xml.buf.is_empty() {
                        return false;
                    }
                    if xml.buf.starts_with(FUNC_CLOSE) {
                        xml.buf.drain(..FUNC_CLOSE.len());
                        xml.mode = XmlParamMode::AwaitingToolCallClose;
                        continue;
                    }
                    if xml.buf.starts_with(PARAM_PREFIX) {
                        let Some(gt_pos) = xml.buf[PARAM_PREFIX.len()..].find('>') else {
                            return false;
                        };
                        let key = xml.buf[PARAM_PREFIX.len()..PARAM_PREFIX.len() + gt_pos].trim().to_string();
                        let remainder = xml.buf[PARAM_PREFIX.len() + gt_pos + 1..].to_string();
                        xml.buf.clear();
                        let declared_type = if key.is_empty() {
                            None
                        } else {
                            declared_params.as_ref().and_then(|m| m.get(&key)).cloned()
                        };
                        if !key.is_empty() && declared_type.as_deref() == Some("string") {
                            let mut prefix = String::new();
                            if !xml.opened_brace {
                                prefix.push('{');
                                xml.opened_brace = true;
                            } else {
                                prefix.push(',');
                            }
                            let key_json = serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                            prefix.push_str(&key_json);
                            prefix.push_str(":\"");
                            out.push(StreamDelta::ToolCallArgumentsDelta { index: xml.index, delta: prefix });
                            xml.param_count += 1;
                            xml.mode =
                                XmlParamMode::InStringParam { stripped_leading_nl: false, pending_val: remainder };
                        } else {
                            xml.mode = XmlParamMode::InTypedParam { key, declared_type, buf: remainder };
                        }
                        continue;
                    }
                    // Wait if buffer is a partial prefix of `<parameter=` or `</function>`.
                    if PARAM_PREFIX.starts_with(&xml.buf) || FUNC_CLOSE.starts_with(&xml.buf) {
                        return false;
                    }
                    // Skip any stray characters between tags until next `<` (UTF-8 char-boundary safe).
                    let first_len = xml.buf.chars().next().map_or(0, char::len_utf8);
                    if let Some(next_lt) = xml.buf[first_len..].find('<') {
                        xml.buf.drain(..first_len + next_lt);
                        continue;
                    }
                    xml.buf.clear();
                    return false;
                }
                XmlParamMode::InStringParam { stripped_leading_nl, pending_val } => {
                    if !*stripped_leading_nl {
                        if pending_val.is_empty() {
                            return false;
                        }
                        if pending_val == "\r" {
                            return false;
                        }
                        if pending_val.starts_with("\r\n") {
                            pending_val.drain(..2);
                        } else if pending_val.starts_with('\n') {
                            pending_val.drain(..1);
                        }
                        *stripped_leading_nl = true;
                    }

                    if let Some(close_pos) = pending_val.find(PARAM_CLOSE) {
                        let after_close = &pending_val[close_pos + PARAM_CLOSE.len()..];
                        let after_ws = after_close.trim_start();
                        let confirmed = after_ws.starts_with(FUNC_CLOSE)
                            || parse_next_param_key(after_ws).is_some_and(|next_k| {
                                declared_params.as_ref().is_none_or(|m| m.is_empty() || m.contains_key(next_k))
                            });
                        if confirmed {
                            let body_slice = &pending_val[..close_pos];
                            let clean_body = body_slice
                                .strip_suffix("\r\n")
                                .or_else(|| body_slice.strip_suffix('\n'))
                                .unwrap_or(body_slice);
                            let mut delta = escape_json_str_fragment(clean_body);
                            delta.push('"');
                            out.push(StreamDelta::ToolCallArgumentsDelta { index: xml.index, delta });
                            let rest = after_close.to_string();
                            xml.buf = rest;
                            xml.mode = XmlParamMode::BetweenParams;
                            continue;
                        }
                        let maybe_more = after_ws.is_empty()
                            || FUNC_CLOSE.starts_with(after_ws)
                            || PARAM_PREFIX.starts_with(after_ws)
                            || (after_ws.starts_with(PARAM_PREFIX) && !after_ws.contains('>'));
                        if maybe_more {
                            // Emit any safe bytes strictly before `close_pos` (leaving 2 bytes for optional `\r\n`).
                            let mut safe = close_pos.saturating_sub(2);
                            while safe > 0 && !pending_val.is_char_boundary(safe) {
                                safe -= 1;
                            }
                            if safe > 0 {
                                let piece: String = pending_val.drain(..safe).collect();
                                out.push(StreamDelta::ToolCallArgumentsDelta {
                                    index: xml.index,
                                    delta: escape_json_str_fragment(&piece),
                                });
                            }
                            return false;
                        }
                        // Confirmed literal `</parameter>` inside string content! Emit through it and continue.
                        let end = close_pos + PARAM_CLOSE.len();
                        let piece: String = pending_val.drain(..end).collect();
                        out.push(StreamDelta::ToolCallArgumentsDelta {
                            index: xml.index,
                            delta: escape_json_str_fragment(&piece),
                        });
                        continue;
                    }

                    // No `</parameter>` yet: hold back partial tag suffix + optional 2-byte `\r\n` before tag.
                    let tag_hold = longest_suffix_matching_prefix(pending_val, &[PARAM_CLOSE]);
                    let before_tag = &pending_val[..pending_val.len() - tag_hold];
                    let nl_hold = if before_tag.ends_with("\r\n") {
                        2
                    } else if before_tag.ends_with('\n') || before_tag.ends_with('\r') {
                        1
                    } else {
                        0
                    };
                    let mut emit_len = pending_val.len().saturating_sub(tag_hold + nl_hold);
                    while emit_len > 0 && !pending_val.is_char_boundary(emit_len) {
                        emit_len -= 1;
                    }
                    if emit_len > 0 {
                        let piece: String = pending_val.drain(..emit_len).collect();
                        out.push(StreamDelta::ToolCallArgumentsDelta {
                            index: xml.index,
                            delta: escape_json_str_fragment(&piece),
                        });
                    }
                    return false;
                }
                XmlParamMode::InTypedParam { key, declared_type, buf } => {
                    // Promote schema-less non-empty parameters whose value cannot parse as any JSON
                    // non-string (e.g. code/prose edits) directly into live string streaming!
                    if !key.is_empty() && declared_type.is_none() && cannot_be_json_non_string(buf) {
                        let mut prefix = String::new();
                        if !xml.opened_brace {
                            prefix.push('{');
                            xml.opened_brace = true;
                        } else {
                            prefix.push(',');
                        }
                        let key_json = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string());
                        prefix.push_str(&key_json);
                        prefix.push_str(":\"");
                        out.push(StreamDelta::ToolCallArgumentsDelta { index: xml.index, delta: prefix });
                        xml.param_count += 1;
                        let pending_val = std::mem::take(buf);
                        xml.mode = XmlParamMode::InStringParam { stripped_leading_nl: false, pending_val };
                        continue;
                    }

                    // Otherwise scan for an anchored `</parameter>` boundary.
                    let mut search_from = 0usize;
                    let mut confirmed_pos = None;
                    let mut need_more = false;
                    while let Some(rel) = buf[search_from..].find(PARAM_CLOSE) {
                        let pos = search_from + rel;
                        let after = &buf[pos + PARAM_CLOSE.len()..];
                        let after_ws = after.trim_start();
                        let is_anchored = after_ws.starts_with(FUNC_CLOSE)
                            || parse_next_param_key(after_ws).is_some_and(|next_k| {
                                declared_params.as_ref().is_none_or(|m| m.is_empty() || m.contains_key(next_k))
                            });
                        if is_anchored {
                            confirmed_pos = Some(pos);
                            break;
                        }
                        if after_ws.is_empty()
                            || FUNC_CLOSE.starts_with(after_ws)
                            || PARAM_PREFIX.starts_with(after_ws)
                            || (after_ws.starts_with(PARAM_PREFIX) && !after_ws.contains('>'))
                        {
                            need_more = true;
                            break;
                        }
                        search_from = pos + PARAM_CLOSE.len();
                    }
                    if let Some(pos) = confirmed_pos {
                        if !key.is_empty() {
                            let raw_val = strip_single_enclosing_newlines(&buf[..pos]);
                            let val = parse_param_value_with_schema(raw_val, declared_type.as_deref());
                            let mut delta = String::new();
                            if !xml.opened_brace {
                                delta.push('{');
                                xml.opened_brace = true;
                            } else {
                                delta.push(',');
                            }
                            let key_json = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string());
                            let val_json = serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string());
                            delta.push_str(&key_json);
                            delta.push(':');
                            delta.push_str(&val_json);
                            out.push(StreamDelta::ToolCallArgumentsDelta { index: xml.index, delta });
                            xml.param_count += 1;
                        }
                        let rest = buf[pos + PARAM_CLOSE.len()..].to_string();
                        xml.buf = rest;
                        xml.mode = XmlParamMode::BetweenParams;
                        continue;
                    }
                    if need_more {
                        return false;
                    }
                    return false;
                }
                XmlParamMode::AwaitingToolCallClose => {
                    let trimmed_len = xml.buf.len() - xml.buf.trim_start().len();
                    if trimmed_len > 0 {
                        xml.buf.drain(..trimmed_len);
                    }
                    if xml.buf.is_empty() {
                        return false;
                    }
                    let tool_close = self.delimiters.tool_close.as_str();
                    if xml.buf.starts_with(tool_close) {
                        let remainder = xml.buf[tool_close.len()..].to_string();
                        let close_delta = if xml.opened_brace { "}" } else { "{}" };
                        let index = xml.index;
                        out.push(StreamDelta::ToolCallArgumentsDelta { index, delta: close_delta.to_string() });
                        out.push(StreamDelta::ToolCallEnd { index });
                        self.completed_tool_calls += 1;
                        self.completed_tool_indices.insert(index);
                        self.reset_tool_buf();
                        self.pending = remainder;
                        self.state = StreamState::Content;
                        self.trim_next_newline = true;
                        return true;
                    }
                    if tool_close.starts_with(&xml.buf) {
                        return false;
                    }
                    // Stray non-whitespace characters after `</function>` that cannot begin
                    // `tool_close`: never swallow the rest of the stream forever! Close the open
                    // JSON object without marking the unclosed tool call completed, and hand the
                    // stray text straight back to `StreamState::Content`.
                    let remainder = std::mem::take(&mut xml.buf);
                    let close_delta = if xml.opened_brace { "}" } else { "{}" };
                    out.push(StreamDelta::ToolCallArgumentsDelta { index: xml.index, delta: close_delta.to_string() });
                    out.push(StreamDelta::ToolCallEnd { index: xml.index });
                    self.reset_tool_buf();
                    self.pending = remainder;
                    self.state = StreamState::Content;
                    return true;
                }
            }
        }
    }

    fn drive_json_tag_tool_call(&mut self, out: &mut Vec<StreamDelta>) -> bool {
        if !self.pending.is_empty() {
            self.tool_buf.push_str(&std::mem::take(&mut self.pending));
        }
        let ToolStreamMode::JsonTag(ref mut h) = self.tool_mode else {
            return false;
        };

        if !h.args_done {
            let bytes = self.tool_buf.as_bytes();
            let start_pos = h.pos;
            let mut i = h.pos;
            while i < bytes.len() {
                let b = bytes[i];
                if h.in_string {
                    if h.escaped {
                        h.escaped = false;
                    } else if b == b'\\' {
                        h.escaped = true;
                    } else if b == b'"' {
                        h.in_string = false;
                    }
                } else {
                    match b {
                        b'"' => h.in_string = true,
                        b'{' => h.brace_depth += 1,
                        b'}' => {
                            h.brace_depth = h.brace_depth.saturating_sub(1);
                            if h.brace_depth == 0 {
                                i += 1;
                                h.args_done = true;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            // Emit valid UTF-8 chunk `[start_pos..emit_end]`.
            let mut emit_end = i;
            while emit_end > start_pos && !self.tool_buf.is_char_boundary(emit_end) {
                emit_end -= 1;
            }
            if emit_end > start_pos {
                let delta = self.tool_buf[start_pos..emit_end].to_string();
                out.push(StreamDelta::ToolCallArgumentsDelta { index: h.index, delta });
            }
            h.pos = emit_end;
            if !h.args_done {
                return false;
            }
        }

        // Arguments JSON object finished; wait for closing `tool_close` outside strings.
        let tool_close = self.delimiters.tool_close.as_str();
        let tail = &self.tool_buf[h.pos..];
        if let Some(rel_close) = find_json_tool_call_close(tail, tool_close) {
            let close_end = h.pos + rel_close + tool_close.len();
            let remainder = self.tool_buf[close_end..].to_string();
            let index = h.index;
            out.push(StreamDelta::ToolCallEnd { index });
            self.completed_tool_calls += 1;
            self.completed_tool_indices.insert(index);
            self.reset_tool_buf();
            self.pending = remainder;
            self.state = StreamState::Content;
            self.trim_next_newline = true;
            return true;
        }
        false
    }
}

enum JsonTagHeaderProbe {
    NeedMore,
    Fallback,
    Ready { name: String, args_open_brace_pos: usize },
}

/// Scans a streaming JSON-in-tag object `{"name": "NAME", "arguments": { ...` to detect the
/// function name and the byte index of the opening `{` of `"arguments"` so argument deltas can
/// stream live before the closing tool tag.
fn try_parse_json_tag_stream_header(buf: &str) -> JsonTagHeaderProbe {
    let bytes = buf.as_bytes();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let parse_json_str = |idx: &mut usize| -> Option<Result<String, ()>> {
        if *idx >= bytes.len() {
            return None;
        }
        if bytes[*idx] != b'"' {
            return Some(Err(()));
        }
        let start = *idx;
        *idx += 1;
        let mut escaped = false;
        while *idx < bytes.len() {
            let b = bytes[*idx];
            *idx += 1;
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                let slice = &buf[start..*idx];
                return Some(serde_json::from_str::<String>(slice).map_err(|_| ()));
            }
        }
        None
    };

    skip_ws(&mut i);
    if i >= bytes.len() {
        return JsonTagHeaderProbe::NeedMore;
    }
    if bytes[i] != b'{' {
        return JsonTagHeaderProbe::Fallback;
    }
    i += 1;

    let mut found_name: Option<String> = None;
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() {
            return JsonTagHeaderProbe::NeedMore;
        }
        if bytes[i] == b'}' {
            return JsonTagHeaderProbe::Fallback;
        }
        let key = match parse_json_str(&mut i) {
            None => return JsonTagHeaderProbe::NeedMore,
            Some(Err(())) => return JsonTagHeaderProbe::Fallback,
            Some(Ok(k)) => k,
        };
        skip_ws(&mut i);
        if i >= bytes.len() {
            return JsonTagHeaderProbe::NeedMore;
        }
        if bytes[i] != b':' {
            return JsonTagHeaderProbe::Fallback;
        }
        i += 1;
        skip_ws(&mut i);
        if i >= bytes.len() {
            return JsonTagHeaderProbe::NeedMore;
        }

        if key == "name" {
            match parse_json_str(&mut i) {
                None => return JsonTagHeaderProbe::NeedMore,
                Some(Err(())) => return JsonTagHeaderProbe::Fallback,
                Some(Ok(n)) if !n.trim().is_empty() => found_name = Some(n.trim().to_string()),
                Some(Ok(_)) => return JsonTagHeaderProbe::Fallback,
            }
            skip_ws(&mut i);
            if i >= bytes.len() {
                return JsonTagHeaderProbe::NeedMore;
            }
            if bytes[i] == b',' {
                i += 1;
                continue;
            }
            return JsonTagHeaderProbe::Fallback;
        } else if key == "arguments" {
            let Some(name) = found_name else {
                return JsonTagHeaderProbe::Fallback;
            };
            if bytes[i] == b'{' {
                return JsonTagHeaderProbe::Ready { name, args_open_brace_pos: i };
            }
            return JsonTagHeaderProbe::Fallback;
        } else {
            return JsonTagHeaderProbe::Fallback;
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
    use serde_json::json;

    #[derive(Default)]
    struct CollectedStream {
        reasoning: String,
        content: String,
        calls: Vec<ParsedToolCall>,
        arg_deltas_count: usize,
        active_calls: BTreeMap<usize, ParsedToolCall>,
    }

    impl CollectedStream {
        fn absorb(&mut self, deltas: Vec<StreamDelta>) {
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(r) => self.reasoning.push_str(&r),
                    StreamDelta::Content(c) => self.content.push_str(&c),
                    StreamDelta::ToolCall(tc) => self.calls.push(tc),
                    StreamDelta::ToolCallStart { index, id, name } => {
                        self.active_calls.insert(index, ParsedToolCall { id, name, arguments: String::new() });
                    }
                    StreamDelta::ToolCallArgumentsDelta { index, delta } => {
                        self.arg_deltas_count += 1;
                        if let Some(tc) = self.active_calls.get_mut(&index) {
                            tc.arguments.push_str(&delta);
                        }
                    }
                    StreamDelta::ToolCallEnd { index } => {
                        if let Some(tc) = self.active_calls.remove(&index) {
                            self.calls.push(tc);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parse_think_tags_explicit_implicit_only_when_starts_in_think_and_unclosed() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::None),
            ..ChatConfig::default()
        };

        // Explicit <think>...</think>
        let out = parse_assistant_output(&cfg, "<think>step 1</think>\nFinal answer");
        assert_eq!(out.reasoning.as_deref(), Some("step 1"));
        assert_eq!(out.content, "Final answer");
        assert!(out.tool_calls.is_empty());

        // Implicit leading <think> ONLY when starts_in_think == true.
        let out2 = parse_assistant_output_with_options(&cfg, "implicit thought</think>\nVisible reply", true);
        assert_eq!(out2.reasoning.as_deref(), Some("implicit thought"));
        assert_eq!(out2.content, "Visible reply");

        // When starts_in_think == false, literal `</think>` MUST stay in visible `content`!
        let literal = "To close reasoning, emit a </think> tag.";
        let out_lit = parse_assistant_output_with_options(&cfg, literal, false);
        assert_eq!(out_lit.reasoning, None);
        assert_eq!(out_lit.content, literal);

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
            ..ChatConfig::default()
        };
        let raw = "internal plan</think>\nUse <think> tags carefully.";
        let out = parse_assistant_output_with_options(&cfg, raw, true);
        assert_eq!(out.reasoning.as_deref(), Some("internal plan"));
        assert_eq!(out.content, "Use <think> tags carefully.");

        let raw2 = "quoting <think> inside thought</think>\nAnswer.";
        let out2 = parse_assistant_output_with_options(&cfg, raw2, true);
        assert_eq!(out2.reasoning.as_deref(), Some("quoting <think> inside thought"));
        assert_eq!(out2.content, "Answer.");
    }

    #[test]
    fn parse_xml_function_tool_calls_deterministic_ids_and_schema_preserved_strings() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::XmlFunction),
            tool_close: Some("</tool_call>".into()),
            ..ChatConfig::default()
        };
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "status_code": { "type": "string" },
                        "flag_text": { "type": "string" },
                        "empty_list_text": { "type": "string" },
                        "null_text": { "type": "string" },
                        "max_lines": { "type": "integer" }
                    }
                }
            }
        })];
        let schemas = extract_tool_param_schemas(&tools);
        let raw = concat!(
            "<think>check schema</think>\nEditing.\n",
            "<tool_call>\n<function=edit_file>\n",
            "<parameter=path>\nCargo.toml\n</parameter>\n",
            "<parameter=status_code>\n404\n</parameter>\n",
            "<parameter=flag_text>\ntrue\n</parameter>\n",
            "<parameter=empty_list_text>\n[]\n</parameter>\n",
            "<parameter=null_text>\nnull\n</parameter>\n",
            "<parameter=max_lines>\n50\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let out = parse_assistant_output_with_schemas(&cfg, raw, false, &schemas, None);
        assert_eq!(out.reasoning.as_deref(), Some("check schema"));
        assert_eq!(out.content, "Editing.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_0");
        assert_eq!(out.tool_calls[0].name, "edit_file");
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).expect("valid json args");
        assert_eq!(args["path"], json!("Cargo.toml"));
        assert_eq!(args["status_code"], json!("404"), "string param must not be coerced to number");
        assert_eq!(args["flag_text"], json!("true"), "string param must not be coerced to bool");
        assert_eq!(args["empty_list_text"], json!("[]"), "string param must not be coerced to array");
        assert_eq!(args["null_text"], json!("null"), "string param must not be coerced to null");
        assert_eq!(args["max_lines"], json!(50));

        // Calling parse twice produces byte-identical deterministic outputs.
        let out_again = parse_assistant_output_with_schemas(&cfg, raw, false, &schemas, None);
        assert_eq!(out, out_again);
    }

    #[test]
    fn xml_anchored_closure_preserves_embedded_parameter_and_tool_call_tags() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::XmlFunction),
            ..ChatConfig::default()
        };
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": { "type": "string" },
                        "path": { "type": "string" }
                    }
                }
            }
        })];
        let schemas = extract_tool_param_schemas(&tools);
        let raw = concat!(
            "<tool_call>\n<function=write_file>\n",
            "<parameter=content>\nconst TAG = \"</parameter> and </tool_call>\";\n</parameter>\n",
            "<parameter=path>\nsrc/parsers.rs\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let out = parse_assistant_output_with_schemas(&cfg, raw, false, &schemas, None);
        assert_eq!(out.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).expect("json");
        assert_eq!(args["content"], "const TAG = \"</parameter> and </tool_call>\";");
        assert_eq!(args["path"], "src/parsers.rs");

        // Unclosed `<function=...>` without `</function>` must fail closed (never truncate silently).
        let unclosed = "<tool_call>\n<function=write_file>\n<parameter=path>\na.rs\n</parameter>\n</tool_call>";
        let bad = parse_assistant_output_with_schemas(&cfg, unclosed, false, &schemas, None);
        assert!(bad.tool_calls.is_empty());
    }

    #[test]
    fn stream_output_parser_emits_incremental_deltas_before_closing_tool_call() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::Auto),
            ..ChatConfig::default()
        };
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": { "type": "string" },
                        "flag": { "type": "string" }
                    }
                }
            }
        })];
        let schemas = extract_tool_param_schemas(&tools);

        // 1. XML incremental streaming: MUST emit ToolCallStart + ToolCallArgumentsDelta BEFORE `</tool_call>`!
        let mut xml_parser = StreamOutputParser::with_options(&cfg, false, schemas.clone(), None);
        let mut xml_acc = CollectedStream::default();
        xml_acc.absorb(xml_parser.push("<tool_call>\n<function=write_file>\n<parameter=content>\n"));
        assert!(xml_acc.active_calls.contains_key(&0), "ToolCallStart must emit before parameters finish");

        xml_acc.absorb(xml_parser.push("fn main() {\n    println!(\"hello\");\n}\n"));
        assert!(
            xml_acc.arg_deltas_count >= 2,
            "XML string arguments MUST stream incrementally before </parameter> / </tool_call>"
        );
        assert!(!xml_parser.has_tool_calls(), "has_tool_calls must stay false until </tool_call>");

        xml_acc
            .absorb(xml_parser.push("</parameter>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n</tool_call>"));
        xml_acc.absorb(xml_parser.finish());
        assert!(xml_parser.has_tool_calls());
        assert_eq!(xml_acc.calls.len(), 1);
        let args: Value = serde_json::from_str(&xml_acc.calls[0].arguments).expect("valid assembled JSON");
        assert_eq!(args["content"], "fn main() {\n    println!(\"hello\");\n}");
        assert_eq!(args["flag"], json!("true"), "streaming must also preserve string schema typing");

        // 2. JSON-in-tag incremental streaming: MUST emit deltas BEFORE `</tool_call>`!
        let mut j_parser = StreamOutputParser::with_options(&cfg, false, schemas, None);
        let mut j_acc = CollectedStream::default();
        j_acc.absorb(j_parser.push("<tool_call>\n{\"name\":\"write_file\",\"arguments\":{\"content\":\"part 1 "));
        assert!(j_acc.active_calls.contains_key(&0));
        assert!(j_acc.arg_deltas_count >= 1, "JSON-in-tag arguments must stream before </tool_call>");
        assert!(!j_parser.has_tool_calls());

        j_acc.absorb(j_parser.push("part 2\"}}"));
        j_acc.absorb(j_parser.push("\n</tool_call>"));
        j_acc.absorb(j_parser.finish());
        assert!(j_parser.has_tool_calls());
        assert_eq!(j_acc.calls.len(), 1);
        let j_args: Value = serde_json::from_str(&j_acc.calls[0].arguments).expect("valid assembled json-tag JSON");
        assert_eq!(j_args["content"], "part 1 part 2");
    }

    #[test]
    fn parse_json_tag_tool_calls_and_none_mode() {
        let json_tag_cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::JsonTag),
            ..ChatConfig::default()
        };
        let raw = "Sure!\n<tool_call>\n{\"name\": \"grep\", \"arguments\": {\"pattern\": \"fn main\"}}\n</tool_call>";
        let out = parse_assistant_output(&json_tag_cfg, raw);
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
    fn json_tag_string_containing_closing_tag_and_function_prefix_in_auto_mode() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::Auto),
            ..ChatConfig::default()
        };
        let raw = concat!(
            "Writing file.\n<tool_call>\n",
            r#"{"name":"write_file","arguments":{"content":"literal </tool_call> and \" </tool_call> \\\" <function=fake> \\"}}"#,
            "\n</tool_call>\nDone!"
        );

        let out = parse_assistant_output(&cfg, raw);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "write_file");
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).expect("valid json");
        assert_eq!(args["content"], "literal </tool_call> and \" </tool_call> \\\" <function=fake> \\");
        assert_eq!(out.content, "Writing file.\nDone!");

        let mut parser = StreamOutputParser::new(&cfg);
        let mut acc = CollectedStream::default();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            acc.absorb(parser.push(ch.encode_utf8(&mut buf)));
        }
        acc.absorb(parser.finish());
        assert_eq!(acc.calls.len(), 1);
        assert_eq!(acc.calls[0].name, "write_file");
        let s_args: Value = serde_json::from_str(&acc.calls[0].arguments).expect("valid json");
        assert_eq!(s_args["content"], args["content"]);
        assert_eq!(acc.content, "Writing file.\nDone!");
    }

    #[test]
    fn stream_output_parser_never_marks_unclosed_tool_call_completed_on_truncation() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::Auto),
            ..ChatConfig::default()
        };
        // 1. Truncated before header closes: flushed verbatim as visible content, 0 tool calls.
        let truncated_early = "Preface <tool_call>\n<function=delete_all";
        let mut p1 = StreamOutputParser::new(&cfg);
        let mut acc1 = CollectedStream::default();
        acc1.absorb(p1.push(truncated_early));
        acc1.absorb(p1.finish());
        assert!(!p1.has_tool_calls());
        assert!(acc1.calls.is_empty());
        assert_eq!(acc1.content, truncated_early);

        // 2. Truncated after header before `</tool_call>`: NEVER sets `has_tool_calls()`.
        let truncated_late =
            "Preface <tool_call>\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>";
        let mut p2 = StreamOutputParser::new(&cfg);
        let mut acc2 = CollectedStream::default();
        acc2.absorb(p2.push(truncated_late));
        acc2.absorb(p2.finish());
        assert!(!p2.has_tool_calls(), "unclosed <tool_call> MUST NOT count as completed tool call");
    }

    #[test]
    fn stream_output_parser_handles_arbitrary_split_boundaries() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::XmlFunction),
            tool_close: Some("</tool_call>".into()),
            ..ChatConfig::default()
        };
        let full = "<think>plan A</think>\nDone.<tool_call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_call>";

        let mut parser = StreamOutputParser::new(&cfg);
        let mut acc = CollectedStream::default();

        for chunk in full.as_bytes().chunks(2) {
            let s = std::str::from_utf8(chunk).expect("ascii");
            acc.absorb(parser.push(s));
        }
        acc.absorb(parser.finish());

        assert_eq!(acc.reasoning, "plan A");
        assert_eq!(acc.content, "Done.");
        assert_eq!(acc.calls.len(), 1);
        assert_eq!(acc.calls[0].name, "ping");
        assert_eq!(acc.calls[0].arguments, "{\"host\":\"127.0.0.1\"}");
        assert!(parser.has_tool_calls());
    }

    #[test]
    fn stream_xml_tool_call_multibyte_utf8_no_char_boundary_panic() {
        let raw = concat!(
            "Saving note.\n<tool_call>\n<function=write_note>\n<parameter=content>\n",
            "Prefix \u{4e2d}\u{6587} \u{1f600} em\u{2014}dash \u{4e16}\u{754c}\u{1f980}\u{2014}tail",
            "\n</parameter>\n</function>\n</tool_call>\nDone."
        );
        for tool_parser in [ToolParser::XmlFunction, ToolParser::Auto] {
            let cfg = ChatConfig {
                reasoning_parser: Some(ReasoningParser::None),
                tool_parser: Some(tool_parser),
                tool_close: Some("</tool_call>".into()),
                ..ChatConfig::default()
            };
            let expected = parse_assistant_output(&cfg, raw);
            assert_eq!(expected.tool_calls.len(), 1);
            assert_eq!(expected.tool_calls[0].name, "write_note");

            let chars: Vec<char> = raw.chars().collect();
            for chunk_chars in [1usize, 2, 3, 5, 7] {
                let mut parser = StreamOutputParser::new(&cfg);
                let mut acc = CollectedStream::default();
                for slice in chars.chunks(chunk_chars) {
                    let s: String = slice.iter().collect();
                    acc.absorb(parser.push(&s));
                }
                acc.absorb(parser.finish());
                assert!(acc.reasoning.is_empty());
                assert_eq!(acc.calls.len(), 1, "tool_parser={tool_parser:?} chunk_chars={chunk_chars}");
                assert_eq!(acc.calls[0].name, "write_note");
                assert_eq!(acc.calls[0].arguments, expected.tool_calls[0].arguments);
                assert_eq!(acc.content, "Saving note.\nDone.");
            }
        }
    }

    #[test]
    fn stream_output_parser_does_not_reenter_think_after_close_or_visible_content() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::XmlFunction),
            tool_close: Some("</tool_call>".into()),
            ..ChatConfig::default()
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
                "Use <think> and </think> carefully.\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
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
                let mut acc = CollectedStream::default();
                for slice in chars.chunks(chunk_chars) {
                    let s: String = slice.iter().collect();
                    acc.absorb(parser.push(&s));
                }
                acc.absorb(parser.finish());

                assert_eq!(
                    (!acc.reasoning.is_empty()).then_some(acc.reasoning),
                    expected.reasoning,
                    "reasoning mismatch for starts_in_think={starts_in_think} chunk_chars={chunk_chars}"
                );
                assert_eq!(
                    acc.content.trim(),
                    expected.content.trim(),
                    "content mismatch for starts_in_think={starts_in_think} chunk_chars={chunk_chars}"
                );
                assert_eq!(
                    acc.calls.len(),
                    expected.tool_calls.len(),
                    "tool_call count mismatch for starts_in_think={starts_in_think} chunk_chars={chunk_chars}"
                );
                assert_eq!(acc.calls[0].name, expected.tool_calls[0].name);
                assert_eq!(acc.calls[0].arguments, expected.tool_calls[0].arguments);
                assert!(parser.has_tool_calls());
            }
        }
    }

    #[test]
    fn declarative_custom_delimiters_and_json_array_non_streaming_and_streaming() {
        // 1. Custom `<reasoning>`/`</reasoning>` + `[TOOL_CALLS]`/`[/TOOL_CALLS]` with `JsonArray`.
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::JsonArray),
            reasoning_open: Some("<reasoning>".into()),
            reasoning_close: Some("</reasoning>".into()),
            tool_open: Some("[TOOL_CALLS]".into()),
            tool_close: Some("[/TOOL_CALLS]".into()),
            ..ChatConfig::default()
        };
        assert!(prompt_ends_with_open_reasoning(&cfg, "assistant:\n<reasoning>"));
        assert!(!prompt_ends_with_open_reasoning(&cfg, "assistant:\n<think>"));

        let raw = concat!(
            "<reasoning>plan two calls</reasoning>\nCalling tools.\n",
            "[TOOL_CALLS][",
            r#"{"name":"get_weather","arguments":{"city":"Paris","note":"contains [/TOOL_CALLS] safely"}},"#,
            r#"{"name":"get_time","arguments":{"tz":"UTC"}}"#,
            "][/TOOL_CALLS]"
        );

        let expected = parse_assistant_output(&cfg, raw);
        assert_eq!(expected.reasoning.as_deref(), Some("plan two calls"));
        assert_eq!(expected.content, "Calling tools.");
        assert_eq!(expected.tool_calls.len(), 2);
        assert_eq!(expected.tool_calls[0].id, "call_0");
        assert_eq!(expected.tool_calls[0].name, "get_weather");
        let args0: Value = serde_json::from_str(&expected.tool_calls[0].arguments).expect("json 0");
        assert_eq!(args0["city"], "Paris");
        assert_eq!(args0["note"], "contains [/TOOL_CALLS] safely");
        assert_eq!(expected.tool_calls[1].id, "call_1");
        assert_eq!(expected.tool_calls[1].name, "get_time");
        assert_eq!(expected.tool_calls[1].arguments, r#"{"tz":"UTC"}"#);

        // Stream across arbitrary chunk sizes (including 1-char splits across `[TOOL_CALLS]` and `[/TOOL_CALLS]`).
        let chars: Vec<char> = raw.chars().collect();
        for chunk_chars in [1usize, 2, 3, 7, raw.len()] {
            let mut parser = StreamOutputParser::new(&cfg);
            let mut acc = CollectedStream::default();
            for slice in chars.chunks(chunk_chars) {
                let s: String = slice.iter().collect();
                acc.absorb(parser.push(&s));
            }
            acc.absorb(parser.finish());
            assert_eq!(acc.reasoning, "plan two calls", "chunk_chars={chunk_chars}");
            assert_eq!(acc.content.trim(), "Calling tools.", "chunk_chars={chunk_chars}");
            assert_eq!(acc.calls, expected.tool_calls, "chunk_chars={chunk_chars}");
            assert!(parser.has_tool_calls());
            assert_eq!(parser.tool_call_count(), 2);
        }

        // 2. Prefix-only `[TOOL_CALLS]` (no `tool_close` configured) closes cleanly at matching `]`.
        let prefix_only_cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::JsonArray),
            tool_open: Some("[TOOL_CALLS]".into()),
            tool_close: None,
            ..ChatConfig::default()
        };
        let prefix_raw = r#"Done. [TOOL_CALLS][{"name":"ping","arguments":{"host":"localhost"}}]"#;
        let p_out = parse_assistant_output(&prefix_only_cfg, prefix_raw);
        assert_eq!(p_out.content, "Done.");
        assert_eq!(p_out.tool_calls.len(), 1);
        assert_eq!(p_out.tool_calls[0].name, "ping");

        let mut p_stream = StreamOutputParser::new(&prefix_only_cfg);
        let mut p_acc = CollectedStream::default();
        for ch in prefix_raw.chars() {
            let mut b = [0u8; 4];
            p_acc.absorb(p_stream.push(ch.encode_utf8(&mut b)));
        }
        p_acc.absorb(p_stream.finish());
        assert_eq!(p_acc.content.trim(), "Done.");
        assert_eq!(p_acc.calls, p_out.tool_calls);

        // 3. Raw bracketed JSON array without any tags (and non-tool brackets preserved verbatim!).
        let raw_cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::JsonArray),
            ..ChatConfig::default()
        };
        let raw_input = concat!(
            "Note [1, 2, 3] and [ref].\n",
            r#"[{"name":"read_file","arguments":{"path":"a.rs"}},{"name":"stat","arguments":{}}]"#,
            "\nAfter."
        );
        let r_out = parse_assistant_output(&raw_cfg, raw_input);
        assert_eq!(r_out.content, "Note [1, 2, 3] and [ref].\nAfter.");
        assert_eq!(r_out.tool_calls.len(), 2);
        assert_eq!(r_out.tool_calls[0].name, "read_file");
        assert_eq!(r_out.tool_calls[1].name, "stat");

        for chunk_chars in [1usize, 2, 5, raw_input.len()] {
            let mut r_stream = StreamOutputParser::new(&raw_cfg);
            let mut r_acc = CollectedStream::default();
            let r_chars: Vec<char> = raw_input.chars().collect();
            for slice in r_chars.chunks(chunk_chars) {
                let s: String = slice.iter().collect();
                r_acc.absorb(r_stream.push(&s));
            }
            r_acc.absorb(r_stream.finish());
            assert_eq!(r_acc.content.trim(), r_out.content.trim(), "chunk_chars={chunk_chars}");
            assert_eq!(r_acc.calls, r_out.tool_calls, "chunk_chars={chunk_chars}");
        }

        // 4. Custom delimiters with `XmlFunction` and `JsonTag` (streaming + non-streaming).
        let custom_json_cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_parser: Some(ToolParser::JsonTag),
            reasoning_open: Some("<reasoning>".into()),
            reasoning_close: Some("</reasoning>".into()),
            tool_open: Some("[TOOL_CALL]".into()),
            tool_close: Some("[/TOOL_CALL]".into()),
            ..ChatConfig::default()
        };
        let custom_json_raw = concat!(
            "implicit thought</reasoning>\n",
            "[TOOL_CALL]{\"name\":\"search\",\"arguments\":{\"q\":\"a [/TOOL_CALL] b\"}}[/TOOL_CALL]"
        );
        let cj_out = parse_assistant_output_with_options(&custom_json_cfg, custom_json_raw, true);
        assert_eq!(cj_out.reasoning.as_deref(), Some("implicit thought"));
        assert_eq!(cj_out.tool_calls.len(), 1);
        assert_eq!(cj_out.tool_calls[0].name, "search");
        let cj_args: Value = serde_json::from_str(&cj_out.tool_calls[0].arguments).expect("json");
        assert_eq!(cj_args["q"], "a [/TOOL_CALL] b");

        let mut cj_stream = StreamOutputParser::with_starts_in_think(&custom_json_cfg, true);
        let mut cj_acc = CollectedStream::default();
        for ch in custom_json_raw.chars() {
            let mut b = [0u8; 4];
            cj_acc.absorb(cj_stream.push(ch.encode_utf8(&mut b)));
        }
        cj_acc.absorb(cj_stream.finish());
        assert_eq!(cj_acc.reasoning, "implicit thought");
        assert_eq!(cj_acc.calls.len(), 1);
        assert_eq!(cj_acc.calls[0].name, "search");
        assert_eq!(
            serde_json::from_str::<Value>(&cj_acc.calls[0].arguments).unwrap(),
            serde_json::from_str::<Value>(&cj_out.tool_calls[0].arguments).unwrap()
        );
    }

    #[test]
    fn xml_schema_anchored_close_empty_key_utf8_stray_and_awaiting_close_parity() {
        let cfg = ChatConfig {
            reasoning_parser: Some(ReasoningParser::None),
            tool_parser: Some(ToolParser::XmlFunction),
            tool_close: Some("</tool_call>".into()),
            ..ChatConfig::default()
        };
        // 1. When declared schema is non-empty (`{"content": "string", "path": "string"}`),
        //    literal `</parameter>\n<parameter=fake>` inside `content` MUST NOT split into a fake
        //    parameter — matching non-streaming `find_anchored_param_close` across 1-char streaming
        //    and non-streaming!
        let mut schemas = ToolParamSchemas::new();
        let mut write_schema = BTreeMap::new();
        write_schema.insert("content".to_string(), "string".to_string());
        write_schema.insert("path".to_string(), "string".to_string());
        schemas.insert("write_file".to_string(), write_schema);

        let fake_embedded_raw = concat!(
            "<tool_call>\n<function=write_file>\n",
            "<parameter=content>\nexample:\n</parameter>\n<parameter=fake>\nnot a param\n</parameter>\n",
            "<parameter=path>\nsrc/lib.rs\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let parsed = parse_assistant_output_with_schemas(&cfg, fake_embedded_raw, false, &schemas, Some("req1"));
        assert_eq!(parsed.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).expect("valid args json");
        assert_eq!(args["content"], "example:\n</parameter>\n<parameter=fake>\nnot a param");
        assert_eq!(args["path"], "src/lib.rs");
        assert!(args.get("fake").is_none(), "undeclared <parameter=fake> must not split declared string param");

        // When no schema is declared, any valid `<parameter=KEY>` still anchors cleanly.
        let noschema_raw = concat!(
            "<tool_call>\n<function=read_file>\n",
            "<parameter=path>\nCargo.toml\n</parameter>\n",
            "<parameter=extra_flag>\ntrue\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let parsed_ns =
            parse_assistant_output_with_schemas(&cfg, noschema_raw, false, &ToolParamSchemas::new(), Some("req1b"));
        assert_eq!(parsed_ns.tool_calls.len(), 1);
        let args_ns: Value = serde_json::from_str(&parsed_ns.tool_calls[0].arguments).expect("valid args json");
        assert_eq!(args_ns["path"], "Cargo.toml");
        assert_eq!(args_ns["extra_flag"], true);

        // 2. Empty parameter keys (`<parameter=>val</parameter>`) are skipped in streaming & non-streaming,
        //    and multi-byte UTF-8 CJK/emoji stray characters in BetweenParams NEVER panic!
        for utf8_raw in [
            "<tool_call><function=search>中🔥<parameter=q>rust</parameter></function></tool_call>",
            "<tool_call><function=search>中🔥<parameter=>skipme</parameter><parameter=q>rust</parameter></function></tool_call>",
        ] {
            let parsed_u = parse_assistant_output(&cfg, utf8_raw);
            assert_eq!(parsed_u.tool_calls.len(), 1);
            assert_eq!(parsed_u.tool_calls[0].name, "search");
            assert_eq!(parsed_u.tool_calls[0].arguments, r#"{"q":"rust"}"#);

            let chars: Vec<char> = utf8_raw.chars().collect();
            for chunk_chars in [1usize, 2, 3, 5, chars.len()] {
                let mut s_parser = StreamOutputParser::new(&cfg);
                let mut acc = CollectedStream::default();
                for slice in chars.chunks(chunk_chars) {
                    let s: String = slice.iter().collect();
                    acc.absorb(s_parser.push(&s));
                }
                acc.absorb(s_parser.finish());
                assert_eq!(s_parser.tool_call_count(), 1, "raw={utf8_raw} chunk_chars={chunk_chars}");
                assert_eq!(acc.calls.len(), 1, "raw={utf8_raw} chunk_chars={chunk_chars}");
                assert_eq!(acc.calls[0].arguments, r#"{"q":"rust"}"#, "raw={utf8_raw} chunk_chars={chunk_chars}");
            }
        }

        // 3. Stray text after `</function>` without `</tool_call>` must NOT swallow infinitely,
        //    must NOT count as completed, AND if followed by a valid second tool call, non-streaming
        //    MUST preserve the valid second tool call (not keep the unclosed first one!).
        let stray_raw = concat!(
            "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n",
            "Oops forgot closing tag!"
        );
        let mut stream = StreamOutputParser::with_options(&cfg, false, ToolParamSchemas::new(), Some("req2".into()));
        let mut acc = CollectedStream::default();
        for ch in stray_raw.chars() {
            let mut b = [0u8; 4];
            acc.absorb(stream.push(ch.encode_utf8(&mut b)));
        }
        acc.absorb(stream.finish());
        assert!(
            acc.content.contains("Oops forgot closing tag!"),
            "stray text after </function> must be surfaced as Content: content={:?}",
            acc.content
        );
        assert!(!stream.has_tool_calls(), "unclosed tool_call lacking </tool_call> must not count as completed");
        let non_stream =
            parse_assistant_output_with_schemas(&cfg, stray_raw, false, &ToolParamSchemas::new(), Some("req2"));
        assert_eq!(non_stream.tool_calls.len(), 0);
        assert!(non_stream.content.contains("Oops forgot closing tag!"));

        let stray_then_valid = concat!(
            "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n",
            "Oops!\n",
            "<tool_call>\n<function=pong>\n<parameter=m>\n2\n</parameter>\n</function>\n</tool_call>"
        );
        let non_stream_2 =
            parse_assistant_output_with_schemas(&cfg, stray_then_valid, false, &ToolParamSchemas::new(), Some("req3"));
        assert_eq!(non_stream_2.tool_calls.len(), 1);
        assert_eq!(non_stream_2.tool_calls[0].name, "pong", "valid second call must be kept, not unclosed first call");
        assert_eq!(non_stream_2.tool_calls[0].arguments, r#"{"m":2}"#);
    }
}
