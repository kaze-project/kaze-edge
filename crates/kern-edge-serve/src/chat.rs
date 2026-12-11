//! Model-agnostic `minijinja` Jinja2 chat template renderer with Python dict/string
//! compatibility methods, HF `{% generation %}` tag normalization, `tojson` (without HTML
//! entity escaping), `items`, `raise_exception`, and exact `(prompt_tokens, history_tokens)`
//! dual-render prefix boundary measurement.

use crate::tokenizer::{extract_token_string, read_optional_json, EdgeTokenizer};
use crate::ServeError;
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{AutoEscape, Environment, Error as JinjaError, ErrorKind, State, Value as JinjaValue};
use serde_json::Value as JsonValue;
use std::collections::BTreeMap;
use std::path::Path;

const TEMPLATE_NAME: &str = "chat";

/// Standard ChatML fallback template used when a model directory ships no Jinja2 template.
const FALLBACK_CHATML_TEMPLATE: &str = r#"{%- for message in messages -%}
{{- '<|im_start|>' ~ message.get('role', 'user') ~ '\n' -}}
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
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}"#;

/// Rendering options passed to [`ChatRenderer::render_messages`] and
/// [`ChatRenderer::render_with_history_split`].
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
        Self::from_template(FALLBACK_CHATML_TEMPLATE, None, Some("<|im_end|>".to_string()))
            .expect("built-in fallback ChatML template compiles")
    }

    /// Compiles an arbitrary HuggingFace Jinja2 chat template source with full Python
    /// compatibility methods (`get`, `strip`, `startswith`, `split`, `items`, `tojson`,
    /// `raise_exception`, and HF `{% generation %}` / `{% endgeneration %}` normalization).
    pub fn from_template(
        source: &str,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Result<Self, ServeError> {
        let normalized = preprocess_hf_generation_tags(source);

        let mut env = Environment::new();
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.add_function("raise_exception", raise_exception_fn);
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
        } else {
            ctx_map.entry("enable_thinking".to_string()).or_insert(JsonValue::Null);
        }
        if !opts.tools.is_empty() {
            ctx_map.insert("tools".to_string(), JsonValue::Array(opts.tools.clone()));
        } else {
            ctx_map.entry("tools".to_string()).or_insert(JsonValue::Null);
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

    /// Computes exact `(prompt_tokens, history_tokens)` via dual render (`messages[..n-1]`
    /// without generation prompt vs full `messages` with `opts`).
    /// Returns `history_tokens = None` when `messages.len() <= 1` so single-message prompts
    /// are not artificially prevented from reusing cached Radix prefixes.
    pub fn render_with_history_split(
        &self,
        tokenizer: &EdgeTokenizer,
        messages: &[JsonValue],
        opts: &ChatRenderOptions,
    ) -> Result<(Vec<u32>, Option<usize>), ServeError> {
        let (_, tokens, history) = self.render_full_with_history_split(tokenizer, messages, opts, &BTreeMap::new())?;
        Ok((tokens, history))
    }

    /// Renders `(rendered_prompt, prompt_tokens, history_tokens)` with extra template kwargs.
    /// Returns `history_tokens = None` when `messages.len() <= 1`.
    pub fn render_full_with_history_split(
        &self,
        tokenizer: &EdgeTokenizer,
        messages: &[JsonValue],
        opts: &ChatRenderOptions,
        extra_kwargs: &BTreeMap<String, JsonValue>,
    ) -> Result<(String, Vec<u32>, Option<usize>), ServeError> {
        let full_prompt = self.render_messages_with_kwargs(messages, opts, extra_kwargs)?;
        let full_tokens = tokenizer.encode(&full_prompt, false)?;

        if messages.len() <= 1 {
            return Ok((full_prompt, full_tokens, None));
        }

        let prefix_opts = ChatRenderOptions {
            add_generation_prompt: false,
            enable_thinking: opts.enable_thinking,
            tools: opts.tools.clone(),
        };
        // Best-effort prefix dual-render: some templates reject standalone `[system]` prefixes on
        // Turn 1 (`[system, user]`), so fall back cleanly to `history_tokens = None`.
        let Ok(prefix_prompt) =
            self.render_messages_with_kwargs(&messages[..messages.len() - 1], &prefix_opts, extra_kwargs)
        else {
            return Ok((full_prompt, full_tokens, None));
        };
        let Ok(prefix_tokens) = tokenizer.encode(&prefix_prompt, false) else {
            return Ok((full_prompt, full_tokens, None));
        };

        let history_tokens = prefix_tokens.iter().zip(full_tokens.iter()).take_while(|(a, b)| a == b).count();

        Ok((full_prompt, full_tokens, Some(history_tokens)))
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

/// Replaces HuggingFace Transformers `{% generation %}` / `{% endgeneration %}` extension tags
/// (including `{%- ... -%}` whitespace trim markers) with equivalent no-op empty output
/// expressions `{{- '' -}}` that preserve exact left/right whitespace trimming semantics.
fn preprocess_hf_generation_tags(source: &str) -> String {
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
        } else {
            out.push_str(&rest[start..start + 2 + end_rel + 2]);
        }
        rest = &after_open[end_rel + 2..];
    }
    out.push_str(rest);
    out
}

fn raise_exception_fn(msg: String) -> Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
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
    fn single_message_history_split_returns_none_while_multiturn_returns_some() {
        use tokenizers::models::bpe::Vocab;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::Tokenizer;

        let mut vocab = Vocab::default();
        for (idx, tok) in
            ["<unk>", "<|im_start|>", "<|im_end|>", "user", "assistant", "hello", "world", "reply", "next"]
                .iter()
                .enumerate()
        {
            vocab.insert((*tok).to_string(), idx as u32);
        }
        let wl = WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().expect("wordlevel");
        let mut inner = Tokenizer::new(wl);
        inner.with_pre_tokenizer(Some(Whitespace));
        let tok = EdgeTokenizer::from_inner(inner);
        let renderer = ChatRenderer::fallback_chatml();
        let opts = ChatRenderOptions { add_generation_prompt: true, ..Default::default() };

        let (single_toks, single_hist) = renderer
            .render_with_history_split(&tok, &[json!({"role": "user", "content": "hello world"})], &opts)
            .expect("single render");
        assert!(!single_toks.is_empty());
        assert_eq!(single_hist, None, "single-message prompt must not force history_tokens = Some(0)");

        let (multi_toks, multi_hist) = renderer
            .render_with_history_split(
                &tok,
                &[
                    json!({"role": "user", "content": "hello world"}),
                    json!({"role": "assistant", "content": "reply"}),
                    json!({"role": "user", "content": "next"}),
                ],
                &opts,
            )
            .expect("multi render");
        let hist = multi_hist.expect("multi-turn must return Some(history_tokens)");
        assert!(hist > 0 && hist < multi_toks.len());
    }

    #[test]
    fn best_effort_prefix_dual_render_survives_turn1_system_only_template_rejection() {
        use tokenizers::models::bpe::Vocab;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::Tokenizer;

        // Mirrors strict HuggingFace templates that reject `[system]` without any user/assistant turn.
        let strict_tmpl = r#"{%- if messages | length == 1 and messages[0].role == 'system' -%}
{{- raise_exception('conversation must include a user message') -}}
{%- endif -%}
{%- for m in messages -%}{{ m.role }} {{ m.content }} {% endfor -%}
{%- if add_generation_prompt -%}assistant {% endif -%}"#;

        let mut vocab = Vocab::default();
        for (idx, tok) in ["<unk>", "system", "user", "assistant", "rules", "hello", "reply", "next"].iter().enumerate()
        {
            vocab.insert((*tok).to_string(), idx as u32);
        }
        let wl = WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().expect("wordlevel");
        let mut inner = Tokenizer::new(wl);
        inner.with_pre_tokenizer(Some(Whitespace));
        let tok = EdgeTokenizer::from_inner(inner);
        let renderer = ChatRenderer::from_template(strict_tmpl, None, None).expect("compile");
        let opts = ChatRenderOptions { add_generation_prompt: true, ..Default::default() };

        // Turn 1 `[system, user]`: prefix render of `[system]` raises, so must fall back cleanly to `None`.
        let (turn1_toks, turn1_hist) = renderer
            .render_with_history_split(
                &tok,
                &[json!({"role": "system", "content": "rules"}), json!({"role": "user", "content": "hello"})],
                &opts,
            )
            .expect("turn 1 [system, user] must succeed");
        assert!(!turn1_toks.is_empty());
        assert_eq!(turn1_hist, None);

        // Turn 2 `[system, user, assistant, user]`: prefix `[system, user, assistant]` succeeds with `Some(hist)`.
        let (turn2_toks, turn2_hist) = renderer
            .render_with_history_split(
                &tok,
                &[
                    json!({"role": "system", "content": "rules"}),
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": "reply"}),
                    json!({"role": "user", "content": "next"}),
                ],
                &opts,
            )
            .expect("turn 2 must succeed");
        let hist = turn2_hist.expect("turn 2 must compute history_tokens");
        assert!(hist > 0 && hist < turn2_toks.len());
    }

    #[test]
    fn chat_renderer_discover_loads_standard_root_files_and_ignores_subdirs() {
        let unique = format!(
            "kern-edge-serve-chat-disc-{}-{}",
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
}
