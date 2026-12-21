//! Model-agnostic `minijinja` Jinja2 chat template renderer with Python dict/string/list
//! compatibility methods, HF `{% generation %}` tag normalization, `strftime_now`, `tojson`
//! (without HTML entity escaping), `items`, `raise_exception`, and single-pass prompt
//! rendering & tokenization.

use crate::parsers::ParserDelimiters;
use crate::tokenizer::{extract_token_string, read_optional_json, EdgeTokenizer};
use crate::ServeError;
use kaze_edge_manifest::ChatConfig;
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{AutoEscape, Environment, Error as JinjaError, ErrorKind, State, Value as JinjaValue};
use serde_json::Value as JsonValue;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const TEMPLATE_NAME: &str = "chat";

/// Standard ChatML fallback template body used when a model directory ships no Jinja2 template.
/// Uses declarative `_reasoning_open`/`_reasoning_close`/`_tool_open`/`_tool_close` variables
/// prepended by [`build_fallback_chatml_template`] while preserving `tools`, `tool_calls`,
/// `tool_call_id`, `is_error`, and `reasoning_content`.
const FALLBACK_CHATML_BODY: &str = r#"{%- set has_tools = tools is defined and tools -%}
{%- set has_leading_system = messages and messages[0].get('role') == 'system' -%}
{%- if has_tools and not has_leading_system -%}
{{- '<|im_start|>system\n# Tools\n' ~ (tools | tojson) ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{%- set role = message.get('role', 'user') -%}
{{- '<|im_start|>' ~ role ~ '\n' -}}
{%- set reasoning = message.get('reasoning_content') -%}
{%- if reasoning -%}
{{- _reasoning_open ~ '\n' ~ reasoning ~ '\n' ~ _reasoning_close ~ '\n' -}}
{%- endif -%}
{%- if role == 'tool' and (message.get('tool_call_id') or message.get('is_error')) -%}
{{- '[tool' -}}
{%- if message.get('tool_call_id') -%}{{- ' id=' ~ message.get('tool_call_id') -}}{%- endif -%}
{%- if message.get('is_error') -%}{{- ' is_error=true' -}}{%- endif -%}
{{- ']\n' -}}
{%- endif -%}
{%- set content = message.get('content', '') -%}
{%- if content is string -%}
{{- content -}}
{%- elif content is iterable and content is not mapping -%}
{%- for part in content -%}
{%- if part is string -%}{{- part -}}{%- elif part is mapping and part.get('type') == 'text' -%}{{- part.get('text', '') -}}{%- endif -%}
{%- endfor -%}
{%- elif content is not none -%}
{{- content | tojson -}}
{%- endif -%}
{%- if loop.first and has_tools and has_leading_system -%}
{{- '\n# Tools\n' ~ (tools | tojson) -}}
{%- endif -%}
{%- set tool_calls = message.get('tool_calls') -%}
{%- if tool_calls -%}
{%- for tc in tool_calls -%}
{%- set fn = tc.get('function', tc) -%}
{{- '\n' ~ _tool_open ~ '\n' ~ ({'name': fn.get('name', ''), 'arguments': fn.get('arguments', {})} | tojson) ~ '\n' ~ _tool_close -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}"#;

fn build_fallback_chatml_template(delims: &ParserDelimiters) -> String {
    let ro = serde_json::to_string(&delims.reasoning_open).unwrap_or_else(|_| "\"<think>\"".to_string());
    let rc = serde_json::to_string(&delims.reasoning_close).unwrap_or_else(|_| "\"</think>\"".to_string());
    let to = serde_json::to_string(&delims.tool_open).unwrap_or_else(|_| "\"<tool_call>\"".to_string());
    let tc = serde_json::to_string(&delims.tool_close).unwrap_or_else(|_| "\"</tool_call>\"".to_string());
    format!(
        "{{%- set _reasoning_open = {ro} -%}}{{%- set _reasoning_close = {rc} -%}}{{%- set _tool_open = {to} -%}}{{%- set _tool_close = {tc} -%}}{FALLBACK_CHATML_BODY}"
    )
}

/// Rendering options passed to [`ChatRenderer::render_messages`] and
/// [`ChatRenderer::render_and_tokenize`].
#[derive(Debug, Clone, Default)]
pub struct ChatRenderOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub tools: Vec<JsonValue>,
}

/// Compiled HuggingFace Jinja2 chat template renderer.
pub struct ChatRenderer {
    env: Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

impl std::fmt::Debug for ChatRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatRenderer").field("bos_token", &self.bos_token).field("eos_token", &self.eos_token).finish()
    }
}

impl ChatRenderer {
    /// Discovers and compiles a standard HuggingFace chat template from `weights_dir`:
    /// 1. `chat_template.jinja`
    /// 2. `tokenizer_config.json["chat_template"]`
    ///
    /// Returns `Ok(None)` when no chat template exists in `weights_dir`.
    pub fn discover(weights_dir: &Path) -> Result<Option<Self>, ServeError> {
        let (bos_token, eos_token) = discover_bos_eos_strings(weights_dir);

        let jinja_path = weights_dir.join("chat_template.jinja");
        if jinja_path.is_file() {
            let source = std::fs::read_to_string(&jinja_path)
                .map_err(|e| ServeError::Io(format!("read chat template `{}`: {e}", jinja_path.display())))?;
            return Ok(Some(Self::from_template(&source, bos_token, eos_token)?));
        }

        let cfg_path = weights_dir.join("tokenizer_config.json");
        if let Some(val) = read_optional_json(&cfg_path) {
            if let Some(source) = extract_chat_template_field(&val) {
                return Ok(Some(Self::from_template(&source, bos_token, eos_token)?));
            }
        }

        Ok(None)
    }

    /// Returns a compiled standard ChatML fallback renderer for checkpoints without a template.
    pub fn fallback_chatml() -> Self {
        Self::fallback_chatml_with_delimiters(&ParserDelimiters::default())
    }

    /// Returns a compiled ChatML fallback renderer using declarative delimiters from `cfg`.
    pub fn fallback_chatml_for_config(cfg: &ChatConfig) -> Self {
        Self::fallback_chatml_with_delimiters(&ParserDelimiters::from_config(cfg))
    }

    /// Returns a compiled ChatML fallback renderer parameterized by `delims`.
    pub fn fallback_chatml_with_delimiters(delims: &ParserDelimiters) -> Self {
        let tmpl = build_fallback_chatml_template(delims);
        Self::from_template(&tmpl, None, Some("<|im_end|>".to_string()))
            .expect("built-in fallback ChatML template compiles")
    }

    /// Compiles an arbitrary HuggingFace Jinja2 chat template source with full Python
    /// compatibility methods (`get`, `strip`, `startswith`, `split`, `title`, `find`,
    /// `splitlines`, `Seq::append`, `items`, `tojson`, `strftime_now`, `raise_exception`,
    /// and HF `{% generation %}` / `{% endgeneration %}` normalization).
    pub fn from_template(
        source: &str,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Result<Self, ServeError> {
        let normalized = preprocess_hf_template(source);

        let mut env = Environment::new();
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.add_function("raise_exception", raise_exception_fn);
        env.add_function("strftime_now", strftime_now_fn);
        env.add_filter("items", items_filter);
        env.add_filter("tojson", tojson_filter);
        env.set_unknown_method_callback(python_compat_method);

        env.add_template_owned(TEMPLATE_NAME.to_string(), normalized)
            .map_err(|e| ServeError::Backend(format!("failed to compile chat template: {e}")))?;

        Ok(Self { env, bos_token, eos_token })
    }

    /// Renders `messages` (canonical JSON message objects) with `opts`.
    pub fn render_messages(&self, messages: &[JsonValue], opts: &ChatRenderOptions) -> Result<String, ServeError> {
        self.render_messages_with_kwargs(messages, opts, &BTreeMap::new())
    }

    /// Renders `messages` with `opts` plus optional extra template keyword arguments
    /// (such as `reasoning_effort` or `chat_template_kwargs`).
    ///
    /// Leaves `"enable_thinking"` and `"tools"` undefined (omitted from the Jinja2 context)
    /// when `None` / empty so templates checking `enable_thinking is not defined` or
    /// `enable_thinking | default(true)` honor checkpoint defaults accurately.
    pub fn render_messages_with_kwargs(
        &self,
        messages: &[JsonValue],
        opts: &ChatRenderOptions,
        extra_kwargs: &BTreeMap<String, JsonValue>,
    ) -> Result<String, ServeError> {
        let mut ctx_map: BTreeMap<String, JsonValue> = extra_kwargs.clone();
        ctx_map.insert("messages".to_string(), JsonValue::Array(messages.to_vec()));
        ctx_map.insert("add_generation_prompt".to_string(), JsonValue::Bool(opts.add_generation_prompt));
        if let Some(et) = opts.enable_thinking {
            ctx_map.insert("enable_thinking".to_string(), JsonValue::Bool(et));
        }
        if !opts.tools.is_empty() {
            ctx_map.insert("tools".to_string(), JsonValue::Array(opts.tools.clone()));
        }
        ctx_map
            .entry("bos_token".to_string())
            .or_insert_with(|| self.bos_token.clone().map_or(JsonValue::Null, JsonValue::String));
        ctx_map
            .entry("eos_token".to_string())
            .or_insert_with(|| self.eos_token.clone().map_or(JsonValue::Null, JsonValue::String));

        let tmpl = self
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|e| ServeError::Backend(format!("chat template lookup failed: {e}")))?;
        tmpl.render(JinjaValue::from_serialize(&ctx_map))
            .map_err(|e| ServeError::Backend(format!("chat template render failed: {e}")))
    }

    /// Renders `messages` once and tokenizes the rendered prompt once (`1` render + `1` encode).
    pub fn render_and_tokenize(
        &self,
        tokenizer: &EdgeTokenizer,
        messages: &[JsonValue],
        opts: &ChatRenderOptions,
    ) -> Result<(String, Vec<u32>), ServeError> {
        self.render_and_tokenize_with_kwargs(tokenizer, messages, opts, &BTreeMap::new())
    }

    /// Renders `messages` once with `extra_kwargs` and tokenizes the rendered prompt once.
    pub fn render_and_tokenize_with_kwargs(
        &self,
        tokenizer: &EdgeTokenizer,
        messages: &[JsonValue],
        opts: &ChatRenderOptions,
        extra_kwargs: &BTreeMap<String, JsonValue>,
    ) -> Result<(String, Vec<u32>), ServeError> {
        let full_prompt = self.render_messages_with_kwargs(messages, opts, extra_kwargs)?;
        let full_tokens = tokenizer.encode(&full_prompt, false)?;
        Ok((full_prompt, full_tokens))
    }
}

fn discover_bos_eos_strings(weights_dir: &Path) -> (Option<String>, Option<String>) {
    let cfg_path = weights_dir.join("tokenizer_config.json");
    if let Some(val) = read_optional_json(&cfg_path) {
        let bos = val.get("bos_token").and_then(extract_token_string);
        let eos = val.get("eos_token").and_then(extract_token_string);
        (bos, eos)
    } else {
        (None, None)
    }
}

fn extract_chat_template_field(val: &JsonValue) -> Option<String> {
    match val.get("chat_template") {
        Some(JsonValue::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .find(|item| item.get("name").and_then(JsonValue::as_str) == Some("default"))
            .or_else(|| arr.first())
            .and_then(|item| item.get("template"))
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        _ => None,
    }
}

/// Normalizes HuggingFace Jinja2 template extensions unsupported directly by `minijinja`:
/// 1. `{% generation %}` / `{% endgeneration %}` -> `{{ '' }}` preserving whitespace trim markers.
/// 2. `{% set _ = target.append(arg) %}` and `{% do target.append(arg) %}` ->
///    `{% set target = target + [arg] %}` so Python-style list accumulation on `namespace` fields
///    works across loop iterations.
fn preprocess_hf_template(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end_rel) = after_open.find("%}") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let raw_inner = &after_open[..end_rel];
        let (trim_left, s1) = match raw_inner.strip_prefix('-') {
            Some(trimmed) => (true, trimmed),
            None => (false, raw_inner),
        };
        let (trim_right, s2) = match s1.strip_suffix('-') {
            Some(trimmed) => (true, trimmed),
            None => (false, s1),
        };
        let keyword = s2.trim();
        if keyword == "generation" || keyword == "endgeneration" {
            out.push_str(if trim_left { "{{-" } else { "{{" });
            out.push_str(" '' ");
            out.push_str(if trim_right { "-}}" } else { "}}" });
        } else if let Some((target, arg)) = parse_append_statement(keyword) {
            out.push_str(if trim_left { "{%- " } else { "{% " });
            out.push_str("set ");
            out.push_str(target);
            out.push_str(" = ");
            out.push_str(target);
            out.push_str(" + [");
            out.push_str(arg);
            out.push(']');
            out.push_str(if trim_right { " -%}" } else { " %}" });
        } else {
            out.push_str(&rest[start..start + 2 + end_rel + 2]);
        }
        rest = &after_open[end_rel + 2..];
    }
    out.push_str(rest);
    out
}

fn parse_append_statement(stmt: &str) -> Option<(&str, &str)> {
    let expr = if let Some(after_set) = stmt.strip_prefix("set ") {
        let (lhs, rhs) = after_set.split_once('=')?;
        if lhs.trim() != "_" {
            return None;
        }
        rhs.trim()
    } else {
        let after_do = stmt.strip_prefix("do ")?;
        after_do.trim()
    };
    let dot_append = expr.find(".append(")?;
    let target = expr[..dot_append].trim();
    if target.is_empty()
        || !target.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        || !expr.ends_with(')')
    {
        return None;
    }
    let arg_region = &expr[dot_append + ".append(".len()..expr.len() - 1];
    // Verify balanced parentheses outside string literals inside `arg_region`.
    let mut depth = 0i32;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    for b in arg_region.bytes() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
        } else if b == b'\'' || b == b'"' {
            in_quote = Some(b);
        } else if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth < 0 {
                return None;
            }
        }
    }
    if depth != 0 || in_quote.is_some() {
        return None;
    }
    Some((target, arg_region.trim()))
}

fn raise_exception_fn(msg: String) -> Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}

/// Pure-Rust UTC `strftime_now(fmt)` matching HuggingFace Jinja2's global (used by standard chat templates).
fn strftime_now_fn(fmt: String) -> Result<String, JinjaError> {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    Ok(format_utc_strftime(secs, &fmt))
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + i64::from(m <= 2);
    (y, m as u32, d as u32)
}

fn format_utc_strftime(unix_secs: i64, fmt: &str) -> String {
    const MONTHS_SHORT: [&str; 12] =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const MONTHS_LONG: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const DAYS_LONG: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400) as u32;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    let weekday = (days + 4).rem_euclid(7) as usize;
    let month_idx = month.saturating_sub(1).min(11) as usize;

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{year:04}")),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:2}")),
            Some('b') | Some('h') => out.push_str(MONTHS_SHORT[month_idx]),
            Some('B') => out.push_str(MONTHS_LONG[month_idx]),
            Some('a') => out.push_str(DAYS_SHORT[weekday]),
            Some('A') => out.push_str(DAYS_LONG[weekday]),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('I') => {
                let h12 = match hour % 12 {
                    0 => 12,
                    h => h,
                };
                out.push_str(&format!("{h12:02}"));
            }
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('p') => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            Some('F') => out.push_str(&format!("{year:04}-{month:02}-{day:02}")),
            Some('T') => out.push_str(&format!("{hour:02}:{minute:02}:{second:02}")),
            Some('Z') => out.push_str("UTC"),
            Some('z') => out.push_str("+0000"),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

fn items_filter(value: JinjaValue) -> Result<JinjaValue, JinjaError> {
    if value.kind() != ValueKind::Map {
        return Err(JinjaError::new(
            ErrorKind::InvalidOperation,
            format!("items filter requires a mapping, got {}", value.kind()),
        ));
    }
    let mut pairs = Vec::new();
    for key in value.try_iter()? {
        let item = value.get_item(&key)?;
        pairs.push(JinjaValue::from(vec![key, item]));
    }
    Ok(JinjaValue::from(pairs))
}

/// JSON serializer matching HuggingFace Python `tojson` (does NOT HTML-escape `<`, `>`, `&`, `'`,
/// and accepts optional `indent` / `ensure_ascii` / `sort_keys` kwargs).
fn tojson_filter(value: &JinjaValue, indent: Option<JinjaValue>, kwargs: Kwargs) -> Result<JinjaValue, JinjaError> {
    let indent_val = match indent {
        Some(v) => Some(v),
        None => kwargs.get::<Option<JinjaValue>>("indent")?,
    };
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let _sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;

    let indent_spaces = match indent_val {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => match bool::try_from(v.clone()) {
            Ok(true) => Some(2usize),
            Ok(false) => None,
            Err(_) => Some(usize::try_from(v)?),
        },
    };

    let rendered = if let Some(spaces) = indent_spaces {
        let mut buf = Vec::new();
        let pad = " ".repeat(spaces);
        let fmt = serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes());
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
        serde::Serialize::serialize(value, &mut ser)
            .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}")))?;
        String::from_utf8(buf)
            .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, format!("tojson utf8 failed: {e}")))?
    } else {
        serde_json::to_string(value)
            .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}")))?
    };

    Ok(JinjaValue::from(rendered))
}

fn python_compat_method(
    _state: &State,
    value: &JinjaValue,
    method: &str,
    args: &[JinjaValue],
) -> Result<JinjaValue, JinjaError> {
    match value.kind() {
        ValueKind::Map => python_dict_method(value, method, args),
        ValueKind::String => python_str_method(value.as_str().unwrap_or(""), method, args),
        ValueKind::Seq => python_seq_method(value, method, args),
        _ => Err(JinjaError::from(ErrorKind::UnknownMethod)),
    }
}

fn python_seq_method(value: &JinjaValue, method: &str, args: &[JinjaValue]) -> Result<JinjaValue, JinjaError> {
    match method {
        "append" => {
            let item = args
                .first()
                .ok_or_else(|| JinjaError::new(ErrorKind::MissingArgument, "list.append() requires 1 argument"))?;
            let mut items: Vec<JinjaValue> = value.try_iter()?.collect();
            items.push(item.clone());
            Ok(JinjaValue::from(items))
        }
        "copy" => {
            let items: Vec<JinjaValue> = value.try_iter()?.collect();
            Ok(JinjaValue::from(items))
        }
        _ => Err(JinjaError::from(ErrorKind::UnknownMethod)),
    }
}

fn python_dict_method(value: &JinjaValue, method: &str, args: &[JinjaValue]) -> Result<JinjaValue, JinjaError> {
    match method {
        "get" => {
            let key = args.first().ok_or_else(|| {
                JinjaError::new(ErrorKind::MissingArgument, "dict.get() requires at least 1 argument")
            })?;
            let default = args.get(1).cloned().unwrap_or_else(|| JinjaValue::from(()));
            let found = value.get_item(key)?;
            if found.is_undefined() {
                Ok(default)
            } else {
                Ok(found)
            }
        }
        "keys" => {
            let keys: Vec<JinjaValue> = value.try_iter()?.collect();
            Ok(JinjaValue::from(keys))
        }
        "values" => {
            let mut vals = Vec::new();
            for key in value.try_iter()? {
                vals.push(value.get_item(&key)?);
            }
            Ok(JinjaValue::from(vals))
        }
        "items" => items_filter(value.clone()),
        _ => Err(JinjaError::from(ErrorKind::UnknownMethod)),
    }
}

fn python_str_method(s: &str, method: &str, args: &[JinjaValue]) -> Result<JinjaValue, JinjaError> {
    match method {
        "strip" => Ok(JinjaValue::from(match args.first().and_then(JinjaValue::as_str) {
            Some(chars) => s.trim_matches(|c| chars.contains(c)),
            None => s.trim(),
        })),
        "lstrip" => Ok(JinjaValue::from(match args.first().and_then(JinjaValue::as_str) {
            Some(chars) => s.trim_start_matches(|c| chars.contains(c)),
            None => s.trim_start(),
        })),
        "rstrip" => Ok(JinjaValue::from(match args.first().and_then(JinjaValue::as_str) {
            Some(chars) => s.trim_end_matches(|c| chars.contains(c)),
            None => s.trim_end(),
        })),
        "startswith" => {
            let arg = args
                .first()
                .ok_or_else(|| JinjaError::new(ErrorKind::MissingArgument, "str.startswith() requires 1 argument"))?;
            Ok(JinjaValue::from(matches_prefix_or_suffix(s, arg, true)?))
        }
        "endswith" => {
            let arg = args
                .first()
                .ok_or_else(|| JinjaError::new(ErrorKind::MissingArgument, "str.endswith() requires 1 argument"))?;
            Ok(JinjaValue::from(matches_prefix_or_suffix(s, arg, false)?))
        }
        "split" => python_str_split(s, args, false),
        "rsplit" => python_str_split(s, args, true),
        "lower" => Ok(JinjaValue::from(s.to_lowercase())),
        "upper" => Ok(JinjaValue::from(s.to_uppercase())),
        "title" => Ok(JinjaValue::from(python_str_title(s))),
        "find" => python_str_find(s, args),
        "splitlines" => Ok(JinjaValue::from(python_str_splitlines(s, args))),
        "replace" => {
            if args.len() < 2 {
                return Err(JinjaError::new(ErrorKind::MissingArgument, "str.replace() requires at least 2 arguments"));
            }
            let old = args[0].as_str().unwrap_or("");
            let new = args[1].as_str().unwrap_or("");
            let out = if let Some(count_val) = args.get(2) {
                let count = i64::try_from(count_val.clone()).unwrap_or(-1);
                if count < 0 {
                    s.replace(old, new)
                } else {
                    s.replacen(old, new, count as usize)
                }
            } else {
                s.replace(old, new)
            };
            Ok(JinjaValue::from(out))
        }
        _ => Err(JinjaError::from(ErrorKind::UnknownMethod)),
    }
}

fn python_str_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            if prev_cased {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            } else {
                for uc in ch.to_uppercase() {
                    out.push(uc);
                }
            }
            prev_cased = true;
        } else {
            out.push(ch);
            prev_cased = false;
        }
    }
    out
}

fn python_str_find(s: &str, args: &[JinjaValue]) -> Result<JinjaValue, JinjaError> {
    let sub = args
        .first()
        .and_then(JinjaValue::as_str)
        .ok_or_else(|| JinjaError::new(ErrorKind::MissingArgument, "str.find() requires a substring argument"))?;
    let char_count = s.chars().count();
    let resolve_idx = |arg: Option<&JinjaValue>, default: usize| -> usize {
        let Some(v) = arg else {
            return default;
        };
        if v.is_none() {
            return default;
        }
        let raw = i64::try_from(v.clone()).unwrap_or(default as i64);
        if raw < 0 {
            (char_count as i64 + raw).max(0) as usize
        } else {
            (raw as usize).min(char_count)
        }
    };
    let start = resolve_idx(args.get(1), 0);
    let end = resolve_idx(args.get(2), char_count);
    if start > end {
        return Ok(JinjaValue::from(-1i64));
    }
    let byte_start = s.char_indices().nth(start).map_or(s.len(), |(i, _)| i);
    let byte_end = s.char_indices().nth(end).map_or(s.len(), |(i, _)| i);
    let slice = &s[byte_start..byte_end];
    match slice.find(sub) {
        Some(rel_byte) => {
            let char_offset = slice[..rel_byte].chars().count();
            Ok(JinjaValue::from((start + char_offset) as i64))
        }
        None => Ok(JinjaValue::from(-1i64)),
    }
}

fn python_str_splitlines(s: &str, args: &[JinjaValue]) -> Vec<String> {
    let keepends = args.first().is_some_and(JinjaValue::is_true);
    let mut out = Vec::new();
    let mut line_start = 0usize;
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        let is_break = matches!(
            ch,
            '\n' | '\r'
                | '\u{000B}'
                | '\u{000C}'
                | '\u{001C}'
                | '\u{001D}'
                | '\u{001E}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !is_break {
            continue;
        }
        let mut break_end = idx + ch.len_utf8();
        if ch == '\r' && matches!(chars.peek(), Some(&(_, '\n'))) {
            if let Some((nl_idx, _)) = chars.next() {
                break_end = nl_idx + 1;
            }
        }
        if keepends {
            out.push(s[line_start..break_end].to_string());
        } else {
            out.push(s[line_start..idx].to_string());
        }
        line_start = break_end;
    }
    if line_start < s.len() {
        out.push(s[line_start..].to_string());
    }
    out
}

fn matches_prefix_or_suffix(s: &str, arg: &JinjaValue, is_prefix: bool) -> Result<bool, JinjaError> {
    if let Some(pat) = arg.as_str() {
        return Ok(if is_prefix { s.starts_with(pat) } else { s.ends_with(pat) });
    }
    if arg.kind() == ValueKind::Seq {
        for item in arg.try_iter()? {
            if let Some(pat) = item.as_str() {
                if (is_prefix && s.starts_with(pat)) || (!is_prefix && s.ends_with(pat)) {
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }
    Err(JinjaError::new(ErrorKind::InvalidOperation, "expected string or tuple of strings"))
}

fn python_str_split(s: &str, args: &[JinjaValue], reverse: bool) -> Result<JinjaValue, JinjaError> {
    let sep = args.first().and_then(|v| if v.is_none() { None } else { v.as_str() });
    let maxsplit: Option<usize> =
        args.get(1).and_then(|v| i64::try_from(v.clone()).ok()).filter(|&n| n >= 0).map(|n| n as usize);

    let parts: Vec<String> = match (sep, maxsplit, reverse) {
        (None, None, _) => s.split_whitespace().map(str::to_string).collect(),
        (None, Some(max), false) => split_whitespace_limit(s, max),
        (None, Some(max), true) => rsplit_whitespace_limit(s, max),
        (Some(p), None, false) => s.split(p).map(str::to_string).collect(),
        (Some(p), None, true) => {
            let mut v: Vec<String> = s.rsplit(p).map(str::to_string).collect();
            v.reverse();
            v
        }
        (Some(p), Some(max), false) => s.splitn(max.saturating_add(1), p).map(str::to_string).collect(),
        (Some(p), Some(max), true) => {
            let mut v: Vec<String> = s.rsplitn(max.saturating_add(1), p).map(str::to_string).collect();
            v.reverse();
            v
        }
    };
    Ok(JinjaValue::from(parts))
}

fn split_whitespace_limit(s: &str, maxsplit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s.trim_start();
    for _ in 0..maxsplit {
        if rest.is_empty() {
            return out;
        }
        if let Some(ws_idx) = rest.find(char::is_whitespace) {
            out.push(rest[..ws_idx].to_string());
            rest = rest[ws_idx..].trim_start();
        } else {
            out.push(rest.to_string());
            return out;
        }
    }
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out
}

fn rsplit_whitespace_limit(s: &str, maxsplit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s.trim_end();
    for _ in 0..maxsplit {
        if rest.is_empty() {
            out.reverse();
            return out;
        }
        if let Some(ws_idx) = rest.rfind(char::is_whitespace) {
            let ch_len = rest[ws_idx..].chars().next().map_or(1, char::len_utf8);
            out.push(rest[ws_idx + ch_len..].to_string());
            rest = rest[..ws_idx].trim_end();
        } else {
            out.push(rest.to_string());
            out.reverse();
            return out;
        }
    }
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_renderer_supports_python_methods_items_tojson_and_raise_exception() {
        let tmpl = r#"{%- for m in messages -%}
{%- set role = m.get('role', 'user').strip().lower() -%}
{%- if role not in ('system', 'user', 'assistant') -%}
{{- raise_exception('bad role: ' ~ role) -}}
{%- endif -%}
{%- set text = m.get('content', '').strip() -%}
{%- if text.startswith('hi') -%}
[GREET:{{ role.upper() }}:{{ text.replace('hi', 'hello') }}]
{%- else -%}
[{{ role }}:{{ text }}]
{%- endif -%}
{%- endfor -%}
{%- if tools -%}
|TOOLS:{%- for t in tools -%}{%- for k, v in t | items -%}{{ k }}={{ v | tojson }};{%- endfor -%}{%- endfor -%}
{%- endif -%}
{%- if add_generation_prompt -%}|GEN{%- endif -%}"#;

        let renderer = ChatRenderer::from_template(tmpl, None, None).expect("compile");
        let msgs =
            vec![json!({"role": "  User ", "content": "  hi world  "}), json!({"role": "assistant", "content": "ok"})];
        let opts = ChatRenderOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            tools: vec![json!({"name": "search<fast>"})],
        };
        let rendered = renderer.render_messages(&msgs, &opts).expect("render");
        assert!(rendered.contains("[GREET:USER:hello world]"));
        assert!(rendered.contains("[assistant:ok]"));
        assert!(rendered.contains("name=\"search<fast>\";"), "tojson must not HTML-escape <: {rendered}");
        assert!(rendered.ends_with("|GEN"));

        // Verify raise_exception returns an error cleanly.
        let bad_msgs = vec![json!({"role": "invalid", "content": "x"})];
        let err = renderer.render_messages(&bad_msgs, &opts).expect_err("must raise");
        assert!(err.to_string().contains("bad role: invalid"));
    }

    #[test]
    fn chat_renderer_normalizes_hf_generation_tags_and_string_splits() {
        let tmpl = r#"{%- for m in messages -%}
{%- generation -%}
{{- m.get('content').lstrip('-').rstrip('!').split(',')[0] -}}
{{- '/' ~ m.get('content').rsplit(',', 1)[1] -}}
{%- endgeneration -%}
{%- endfor -%}"#;
        let renderer = ChatRenderer::from_template(tmpl, None, None).expect("compile");
        let out = renderer
            .render_messages(&[json!({"role": "user", "content": "--a,b,c!"})], &ChatRenderOptions::default())
            .expect("render");
        assert_eq!(out, "a/c!");
    }

    #[test]
    fn rsplit_whitespace_limit_handles_multibyte_unicode_whitespace_without_panic() {
        // Ideographic space U+3000 (3 bytes) and NBSP U+00A0 (2 bytes).
        assert_eq!(rsplit_whitespace_limit("alpha\u{3000}beta\u{3000}gamma", 1), vec!["alpha\u{3000}beta", "gamma"]);
        assert_eq!(rsplit_whitespace_limit("one\u{00A0}two\u{3000}three\u{3000}", 2), vec!["one", "two", "three"]);

        let tmpl = r#"{{- messages[0].get('content').rsplit(none, 1) | tojson -}}"#;
        let renderer = ChatRenderer::from_template(tmpl, None, None).expect("compile");
        let rendered = renderer
            .render_messages(
                &[json!({"role": "user", "content": "foo\u{3000}bar\u{00A0}baz"})],
                &ChatRenderOptions::default(),
            )
            .expect("render");
        assert_eq!(rendered, r#"["foo\u3000bar","baz"]"#.replace("\\u3000", "\u{3000}"));
    }

    #[test]
    fn single_render_and_tokenize_preserves_enable_thinking_defaults_and_jinja_helpers() {
        use tokenizers::models::bpe::Vocab;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::Tokenizer;

        // 1. Omitted `enable_thinking` and `tools` MUST remain undefined (not `none`), so standard
        //    HF templates checking `enable_thinking is not defined or enable_thinking` keep thinking enabled.
        let tmpl = r#"{%- if enable_thinking is not defined or enable_thinking -%}THINK_ON{%- else -%}THINK_OFF{%- endif -%}|{%- if tools is defined -%}HAS_TOOLS{%- else -%}NO_TOOLS{%- endif -%}"#;
        let renderer = ChatRenderer::from_template(tmpl, None, None).expect("compile");
        let msgs = vec![json!({"role": "user", "content": "hi"})];

        let default_out = renderer.render_messages(&msgs, &ChatRenderOptions::default()).expect("default render");
        assert_eq!(default_out, "THINK_ON|NO_TOOLS");

        let explicit_off = renderer
            .render_messages(&msgs, &ChatRenderOptions { enable_thinking: Some(false), ..Default::default() })
            .expect("explicit false");
        assert_eq!(explicit_off, "THINK_OFF|NO_TOOLS");

        // 2. Standard chat-template `strftime_now`, `Seq::append`, and `str.{title,find,splitlines}`.
        let helper_tmpl = concat!(
            "Date={{ strftime_now('%d %b %Y') }}|",
            "{% set ns = namespace(items=[]) %}",
            "{% for m in messages %}{% set _ = ns.items.append(m.content.title()) %}{% endfor %}",
            "Items={{ ns.items | tojson }}|",
            "FuncAppend={{ [1, 2].append(3) | tojson }}|",
            "Find={{ 'hello world'.find('world') }}/{{ 'hello'.find('z') }}|",
            "Lines={{ 'a\\r\\nb\\nc\\n'.splitlines() | tojson }}|",
            "Keep={{ 'a\\nb\\n'.splitlines(true) | tojson }}"
        );
        let helper_renderer =
            ChatRenderer::from_template(helper_tmpl, None, None).expect("compile chat template helpers");
        let helper_out = helper_renderer
            .render_messages(
                &[json!({"role": "user", "content": "hello world"}), json!({"role": "user", "content": "foo_bar"})],
                &ChatRenderOptions::default(),
            )
            .expect("render chat template helpers");
        assert!(helper_out.starts_with("Date="), "helper_out={helper_out}");
        assert!(helper_out.contains(r#"Items=["Hello World","Foo_Bar"]"#), "helper_out={helper_out}");
        assert!(helper_out.contains("FuncAppend=[1,2,3]"), "helper_out={helper_out}");
        assert!(helper_out.contains("Find=6/-1"), "helper_out={helper_out}");
        assert!(helper_out.contains(r#"Lines=["a","b","c"]"#), "helper_out={helper_out}");
        assert!(helper_out.contains(r#"Keep=["a\n","b\n"]"#), "helper_out={helper_out}");

        // 3. Single-pass `render_and_tokenize` renders once and tokenizes once.
        let mut vocab = Vocab::default();
        for (idx, tok) in
            ["<unk>", "<|im_start|>", "<|im_end|>", "user", "assistant", "hello", "world"].iter().enumerate()
        {
            vocab.insert((*tok).to_string(), idx as u32);
        }
        let wl = WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().expect("wordlevel");
        let mut inner = Tokenizer::new(wl);
        inner.with_pre_tokenizer(Some(Whitespace));
        let tok = EdgeTokenizer::from_inner(inner);
        let chatml = ChatRenderer::fallback_chatml();
        let (rendered, toks) = chatml
            .render_and_tokenize(
                &tok,
                &[json!({"role": "user", "content": "hello world"})],
                &ChatRenderOptions { add_generation_prompt: true, ..Default::default() },
            )
            .expect("render_and_tokenize");
        assert!(rendered.contains("hello world"));
        assert!(!toks.is_empty());
    }

    #[test]
    fn chat_renderer_discover_loads_standard_root_files_and_ignores_subdirs() {
        let unique = format!(
            "kaze-edge-serve-chat-disc-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())
        );
        let dir = std::env::temp_dir().join(unique);
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _guard = Cleanup(dir.clone());
        std::fs::create_dir_all(dir.join("custom-subdir")).expect("mkdir");

        // Subdirectory decoy must never be discovered when root has no template.
        std::fs::write(dir.join("custom-subdir").join("chat_template.jinja"), "SUBDIR_ONLY").expect("write decoy");
        assert!(ChatRenderer::discover(&dir).expect("discover empty root").is_none());

        // Root `tokenizer_config.json` template is discovered cleanly.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": "ROOT_CFG:{{ messages[0].content }}", "bos_token": "<bos>"}"#,
        )
        .expect("write root cfg");
        let r = ChatRenderer::discover(&dir).expect("discover").expect("root cfg renderer");
        let out =
            r.render_messages(&[json!({"role": "user", "content": "hi"})], &ChatRenderOptions::default()).unwrap();
        assert_eq!(out, "ROOT_CFG:hi");

        // Root `chat_template.jinja` takes precedence over `tokenizer_config.json`.
        std::fs::write(dir.join("chat_template.jinja"), "ROOT_JINJA:{{ bos_token }}:{{ messages[0].content }}")
            .expect("write root jinja");
        let r2 = ChatRenderer::discover(&dir).expect("discover").expect("root jinja renderer");
        let out2 =
            r2.render_messages(&[json!({"role": "user", "content": "hi"})], &ChatRenderOptions::default()).unwrap();
        assert_eq!(out2, "ROOT_JINJA:<bos>:hi");
    }

    #[test]
    fn fallback_chatml_for_config_uses_declarative_delimiters() {
        let cfg = ChatConfig {
            reasoning_open: Some("<reasoning>".into()),
            reasoning_close: Some("</reasoning>".into()),
            tool_open: Some("[TOOL_CALLS]".into()),
            tool_close: Some("[/TOOL_CALLS]".into()),
            ..ChatConfig::default()
        };
        let renderer = ChatRenderer::fallback_chatml_for_config(&cfg);
        let rendered = renderer
            .render_messages(
                &[json!({
                    "role": "assistant",
                    "reasoning_content": "plan",
                    "content": "ok",
                    "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "ping", "arguments": {"host": "127.0.0.1"}}}]
                })],
                &ChatRenderOptions { add_generation_prompt: true, ..Default::default() },
            )
            .expect("render");
        assert!(rendered.contains("<reasoning>\nplan\n</reasoning>"), "rendered={rendered}");
        assert!(rendered.contains("[TOOL_CALLS]\n"), "rendered={rendered}");
        assert!(rendered.contains("\n[/TOOL_CALLS]"), "rendered={rendered}");
        assert!(!rendered.contains("<think>"), "default think tag must not appear");
        assert!(!rendered.contains("<tool_call>"), "default tool_call tag must not appear");
    }
}
