//! Batch JSONL input/output and crash-resumable `--resume` helpers for `kaze-edge run --prompts-jsonl`.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;

use kaze_edge_runtime::{round2, round3};

/// One prompt record parsed from `--prompts-jsonl`.
#[derive(Debug, Clone)]
pub struct BatchPromptItem {
    pub id: Value,
    pub id_key: String,
    pub prompt: Option<String>,
    pub tokens: Option<Vec<i64>>,
    pub system: Option<String>,
    pub max_tokens: Option<usize>,
    pub chat: Option<bool>,
    pub no_think: Option<bool>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub stop: Option<Vec<String>>,
    pub seed: Option<u64>,
    pub ignore_eos: Option<bool>,
}

/// One completed result record written as a single JSON line to `--out-jsonl`.
#[derive(Debug, Clone)]
pub struct BatchResultRecord {
    pub id: Value,
    pub prompt_len: usize,
    pub decode_tokens: usize,
    pub finish_reason: &'static str,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub speculative_rounds: usize,
    pub total_accepted_tokens: usize,
    pub mean_accept_len: f64,
    pub acceptance_rate: f64,
    pub generated_tokens: Vec<i64>,
    pub generated_text: String,
}

impl BatchResultRecord {
    pub fn to_json_value(&self) -> Value {
        serde_json::json!({
            "id": self.id,
            "prompt_len": self.prompt_len,
            "decode_tokens": self.decode_tokens,
            "finish_reason": self.finish_reason,
            "prefill_ms": round2(self.prefill_ms),
            "decode_ms": round2(self.decode_ms),
            "decode_tok_s": round2(self.decode_tok_s),
            "speculative_rounds": self.speculative_rounds,
            "total_accepted_tokens": self.total_accepted_tokens,
            "mean_accept_len": round3(self.mean_accept_len),
            "acceptance_rate": round3(self.acceptance_rate),
            "generated_tokens": self.generated_tokens,
            "generated_text": self.generated_text,
        })
    }
}

pub fn canonical_id_key(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| v.to_string())
}

/// Parses `--prompts-jsonl` (one JSON object per non-empty line).
pub fn load_prompts_jsonl(path: &Path) -> Result<Vec<BatchPromptItem>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read `--prompts-jsonl` `{}`: {e}", path.display()))?;
    parse_prompts_jsonl_str(&raw, &path.display().to_string())
}

pub fn parse_prompts_jsonl_str(raw: &str, source_label: &str) -> Result<Vec<BatchPromptItem>, String> {
    let mut items = Vec::new();
    for (line_idx, raw_line) in raw.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = line_idx + 1;
        let val: Value =
            serde_json::from_str(line).map_err(|e| format!("{source_label}:{line_no}: invalid JSON: {e}"))?;
        let obj = val.as_object().ok_or_else(|| format!("{source_label}:{line_no}: expected JSON object"))?;

        let id = match obj.get("id") {
            Some(v) if !v.is_null() => v.clone(),
            _ => Value::from(items.len() as u64),
        };
        let id_key = canonical_id_key(&id);

        let prompt = match obj.get("prompt") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Null) | None => None,
            Some(_) => {
                return Err(format!("{source_label}:{line_no}: field `prompt` must be a string"));
            }
        };

        let tokens = match obj.get("tokens") {
            Some(Value::Array(arr)) => {
                let mut toks = Vec::with_capacity(arr.len());
                for (ti, tv) in arr.iter().enumerate() {
                    let t = tv
                        .as_i64()
                        .ok_or_else(|| format!("{source_label}:{line_no}: `tokens[{ti}]` must be an integer"))?;
                    toks.push(t);
                }
                Some(toks)
            }
            Some(Value::Null) | None => None,
            Some(_) => {
                return Err(format!("{source_label}:{line_no}: field `tokens` must be an array of integers"));
            }
        };

        if prompt.is_none() && tokens.is_none() {
            return Err(format!("{source_label}:{line_no}: each JSONL record must provide `prompt` or `tokens`"));
        }

        let system = match obj.get("system") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Null) | None => None,
            Some(_) => {
                return Err(format!("{source_label}:{line_no}: field `system` must be a string"));
            }
        };

        let max_tokens = match obj.get("max_tokens").or_else(|| obj.get("steps")) {
            Some(v) if !v.is_null() => {
                let n = v.as_u64().ok_or_else(|| {
                    format!("{source_label}:{line_no}: field `max_tokens` must be a non-negative integer")
                })?;
                Some(n as usize)
            }
            _ => None,
        };

        let parse_opt_bool = |key: &str| -> Result<Option<bool>, String> {
            match obj.get(key) {
                Some(Value::Bool(b)) => Ok(Some(*b)),
                Some(Value::Null) | None => Ok(None),
                Some(_) => Err(format!("{source_label}:{line_no}: field `{key}` must be a boolean")),
            }
        };
        let chat = parse_opt_bool("chat")?;
        let no_think = parse_opt_bool("no_think")?;
        let ignore_eos = parse_opt_bool("ignore_eos")?;

        let parse_opt_f32 = |key: &str| -> Result<Option<f32>, String> {
            match obj.get(key) {
                Some(v) if !v.is_null() => {
                    let f = v
                        .as_f64()
                        .ok_or_else(|| format!("{source_label}:{line_no}: field `{key}` must be a number"))?;
                    Ok(Some(f as f32))
                }
                _ => Ok(None),
            }
        };
        let temperature = parse_opt_f32("temperature")?;
        let top_p = parse_opt_f32("top_p")?;
        let min_p = parse_opt_f32("min_p")?;

        let stop = match obj.get("stop").or_else(|| obj.get("stop_sequences")) {
            Some(Value::String(s)) => {
                if s.is_empty() {
                    None
                } else {
                    Some(vec![s.clone()])
                }
            }
            Some(Value::Array(arr)) => {
                let mut seqs = Vec::with_capacity(arr.len());
                for (si, sv) in arr.iter().enumerate() {
                    let s = sv
                        .as_str()
                        .ok_or_else(|| format!("{source_label}:{line_no}: `stop[{si}]` must be a string"))?;
                    if !s.is_empty() {
                        seqs.push(s.to_string());
                    }
                }
                if seqs.is_empty() {
                    None
                } else {
                    Some(seqs)
                }
            }
            Some(Value::Null) | None => None,
            Some(_) => {
                return Err(format!("{source_label}:{line_no}: field `stop` must be a string or array of strings"));
            }
        };

        let top_k = match obj.get("top_k") {
            Some(v) if !v.is_null() => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| format!("{source_label}:{line_no}: field `top_k` must be a non-negative integer"))?;
                Some(n as usize)
            }
            _ => None,
        };

        let seed = match obj.get("seed") {
            Some(v) if !v.is_null() => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| format!("{source_label}:{line_no}: field `seed` must be a non-negative integer"))?;
                Some(n)
            }
            _ => None,
        };

        items.push(BatchPromptItem {
            id,
            id_key,
            prompt,
            tokens,
            system,
            max_tokens,
            chat,
            no_think,
            temperature,
            top_k,
            top_p,
            min_p,
            stop,
            seed,
            ignore_eos,
        });
    }
    Ok(items)
}

/// Parsed crash-resumable state for an existing `--out-jsonl` file.
#[derive(Debug, Clone, Default)]
pub struct ResumeState {
    pub completed_ids: BTreeSet<String>,
    /// Byte length of the valid JSONL prefix to keep (truncating any partial trailing line).
    pub valid_prefix_bytes: usize,
    /// `true` when an incomplete trailing JSON line was detected and must be truncated.
    pub had_truncated_tail: bool,
    /// `true` when the retained valid prefix is non-empty and does not end with `\n`.
    pub needs_leading_newline: bool,
}

/// Loads already-completed prompt `id` keys and truncation metadata from an existing
/// `--out-jsonl` file for `--resume`. Reads raw bytes so a mid-character UTF-8 crash
/// truncation on the final line is cleanly truncated instead of aborting.
pub fn load_resume_state(out_path: &Path) -> Result<ResumeState, String> {
    if !out_path.is_file() {
        return Ok(ResumeState::default());
    }
    let raw = std::fs::read(out_path)
        .map_err(|e| format!("failed to read existing `--out-jsonl` `{}`: {e}", out_path.display()))?;
    parse_resume_state_bytes(&raw, &out_path.display().to_string())
}

#[cfg(test)]
pub fn parse_resume_state_str(raw: &str, source_label: &str) -> Result<ResumeState, String> {
    parse_resume_state_bytes(raw.as_bytes(), source_label)
}

pub fn parse_resume_state_bytes(bytes: &[u8], source_label: &str) -> Result<ResumeState, String> {
    let mut completed = BTreeSet::new();
    let mut valid_prefix_bytes = 0usize;
    let mut had_truncated_tail = false;

    let mut offset = 0usize;
    let mut line_no = 0usize;
    while offset < bytes.len() {
        let next_nl = bytes[offset..].iter().position(|&b| b == b'\n');
        let line_end = match next_nl {
            Some(rel) => offset + rel + 1,
            None => bytes.len(),
        };
        let is_last = line_end == bytes.len();
        line_no += 1;

        let raw_line = &bytes[offset..line_end];
        let line_str = match std::str::from_utf8(raw_line) {
            Ok(s) => s,
            Err(e) if is_last => {
                had_truncated_tail = true;
                eprintln!(
                    "warning: truncating incomplete UTF-8 trailing line {line_no} in `{source_label}` during --resume: {e}"
                );
                break;
            }
            Err(e) => {
                return Err(format!("{source_label}:{line_no}: invalid UTF-8 in existing `--out-jsonl`: {e}"));
            }
        };

        let line = line_str.trim();
        if line.is_empty() {
            valid_prefix_bytes = line_end;
            offset = line_end;
            continue;
        }

        match serde_json::from_str::<Value>(line) {
            Ok(val) => {
                if let Some(id_val) = val.get("id") {
                    if !id_val.is_null() {
                        completed.insert(canonical_id_key(id_val));
                    }
                }
                valid_prefix_bytes = line_end;
            }
            Err(e) if is_last => {
                had_truncated_tail = true;
                eprintln!(
                    "warning: truncating incomplete trailing line {line_no} in `{source_label}` during --resume: {e}"
                );
                break;
            }
            Err(e) => {
                return Err(format!("{source_label}:{line_no}: corrupted JSONL line in existing `--out-jsonl`: {e}"));
            }
        }
        offset = line_end;
    }

    let retained = &bytes[..valid_prefix_bytes];
    let needs_leading_newline = !retained.is_empty() && !retained.ends_with(b"\n");
    Ok(ResumeState { completed_ids: completed, valid_prefix_bytes, had_truncated_tail, needs_leading_newline })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_prompts_jsonl_with_defaults_and_overrides() {
        let raw = r####"
{"id": 0, "prompt": "What is 2+2?", "system": "Reasoning effort is set to off.", "max_tokens": 512, "stop": "END"}

{"id": "q-1", "tokens": [10, 20, 30], "temperature": 0.6, "top_k": 40, "top_p": 0.9, "min_p": 0.05, "stop": ["\n\n", "###"], "seed": 7, "chat": false, "no_think": true, "ignore_eos": true}
{"prompt": "No explicit id"}
"####;
        let items = parse_prompts_jsonl_str(raw, "test.jsonl").expect("parse");
        assert_eq!(items.len(), 3);

        assert_eq!(items[0].id, serde_json::json!(0));
        assert_eq!(items[0].id_key, "0");
        assert_eq!(items[0].prompt.as_deref(), Some("What is 2+2?"));
        assert_eq!(items[0].system.as_deref(), Some("Reasoning effort is set to off."));
        assert_eq!(items[0].max_tokens, Some(512));
        assert_eq!(items[0].min_p, None);
        assert_eq!(items[0].stop.as_deref(), Some(&["END".to_string()][..]));

        assert_eq!(items[1].id, serde_json::json!("q-1"));
        assert_eq!(items[1].id_key, "\"q-1\"");
        assert_eq!(items[1].tokens.as_deref(), Some(&[10, 20, 30][..]));
        assert_eq!(items[1].temperature, Some(0.6));
        assert_eq!(items[1].top_k, Some(40));
        assert_eq!(items[1].top_p, Some(0.9));
        assert_eq!(items[1].min_p, Some(0.05));
        assert_eq!(items[1].stop.as_deref(), Some(&["\n\n".to_string(), "###".to_string()][..]));
        assert_eq!(items[1].seed, Some(7));
        assert_eq!(items[1].chat, Some(false));
        assert_eq!(items[1].no_think, Some(true));
        assert_eq!(items[1].ignore_eos, Some(true));

        assert_eq!(items[2].id, serde_json::json!(2));
        assert_eq!(items[2].prompt.as_deref(), Some("No explicit id"));
        assert_eq!(items[2].min_p, None);
        assert_eq!(items[2].stop, None);
    }

    #[test]
    fn rejects_invalid_min_p_and_stop_fields() {
        let err_min_p = parse_prompts_jsonl_str("{\"prompt\": \"hi\", \"min_p\": \"bad\"}\n", "bad.jsonl").unwrap_err();
        assert!(err_min_p.contains("min_p"));

        let err_stop = parse_prompts_jsonl_str("{\"prompt\": \"hi\", \"stop\": 123}\n", "bad.jsonl").unwrap_err();
        assert!(err_stop.contains("stop"));

        let err_stop_elem =
            parse_prompts_jsonl_str("{\"prompt\": \"hi\", \"stop\": [\"ok\", 42]}\n", "bad.jsonl").unwrap_err();
        assert!(err_stop_elem.contains("stop[1]"));
    }

    #[test]
    fn rejects_line_without_prompt_or_tokens() {
        let err = parse_prompts_jsonl_str("{\"id\": 5}\n", "bad.jsonl").unwrap_err();
        assert!(err.contains("bad.jsonl:1"));
    }

    #[test]
    fn resume_loads_completed_ids_and_truncates_partial_tail() {
        let valid_prefix = "{\"id\": 0, \"decode_tokens\": 10}\n{\"id\": \"a\", \"decode_tokens\": 5}\n";
        let existing = format!("{valid_prefix}{{\"id\": 2, \"trunc");
        let st = parse_resume_state_str(&existing, "out.jsonl").expect("resume parse");
        assert!(st.had_truncated_tail);
        assert_eq!(st.valid_prefix_bytes, valid_prefix.len());
        assert!(!st.needs_leading_newline, "retained prefix ends with newline");
        assert!(st.completed_ids.contains("0"));
        assert!(st.completed_ids.contains("\"a\""));
        assert!(!st.completed_ids.contains("2"));

        let no_nl = "{\"id\": 0, \"decode_tokens\": 10}";
        let st2 = parse_resume_state_str(no_nl, "out2.jsonl").expect("resume valid without nl");
        assert!(!st2.had_truncated_tail);
        assert_eq!(st2.valid_prefix_bytes, no_nl.len());
        assert!(st2.needs_leading_newline);
        assert!(st2.completed_ids.contains("0"));
    }

    #[test]
    fn resume_truncates_mid_utf8_character_on_trailing_line_and_rejects_interior_corruption() {
        let valid_prefix = "{\"id\": 0, \"generated_text\": \"ok\"}\n{\"id\": 1, \"generated_text\": \"done\"}\n";
        // Simulate SIGKILL truncating a 4-byte UTF-8 sequence (e.g. U+1F680: F0 9F 9A 80) after 2 bytes.
        let mut raw = valid_prefix.as_bytes().to_vec();
        raw.extend_from_slice(b"{\"id\": 2, \"generated_text\": \"hi ");
        raw.extend_from_slice(&[0xF0, 0x9F]);

        let st = parse_resume_state_bytes(&raw, "crash.jsonl").expect("must recover from trailing mid-UTF-8 crash");
        assert!(st.had_truncated_tail);
        assert_eq!(st.valid_prefix_bytes, valid_prefix.len());
        assert!(!st.needs_leading_newline);
        assert!(st.completed_ids.contains("0"));
        assert!(st.completed_ids.contains("1"));
        assert!(!st.completed_ids.contains("2"));

        // Verify `load_resume_state` handles raw bytes on disk without failing `read_to_string`.
        let tmp = std::env::temp_dir().join(format!("kaze-edge-resume-utf8-{}.jsonl", std::process::id()));
        std::fs::write(&tmp, &raw).expect("write truncated utf8 file");
        let st_disk = load_resume_state(&tmp).expect("load_resume_state must handle mid-UTF-8 tail");
        let _ = std::fs::remove_file(&tmp);
        assert!(st_disk.had_truncated_tail);
        assert_eq!(st_disk.valid_prefix_bytes, valid_prefix.len());
        assert_eq!(st_disk.completed_ids, st.completed_ids);

        // Interior (non-final) invalid UTF-8 line must still fail closed.
        let mut bad_interior = valid_prefix.as_bytes().to_vec();
        bad_interior.extend_from_slice(&[0xF0, 0x9F, b'\n']);
        bad_interior.extend_from_slice(b"{\"id\": 3}\n");
        let err = parse_resume_state_bytes(&bad_interior, "corrupt.jsonl").unwrap_err();
        assert!(err.contains("corrupt.jsonl:3: invalid UTF-8"), "unexpected error: {err}");
    }

    #[test]
    fn result_record_matches_agreed_schema() {
        let rec = BatchResultRecord {
            id: serde_json::json!(42),
            prompt_len: 120,
            decode_tokens: 64,
            finish_reason: "eos",
            prefill_ms: 85.432,
            decode_ms: 1234.567,
            decode_tok_s: 51.841,
            speculative_rounds: 16,
            total_accepted_tokens: 68,
            mean_accept_len: 4.25,
            acceptance_rate: 0.46428,
            generated_tokens: vec![1, 2, 3],
            generated_text: "hello".to_string(),
        };
        let v = rec.to_json_value();
        assert_eq!(v["id"], 42);
        assert_eq!(v["prompt_len"], 120);
        assert_eq!(v["decode_tokens"], 64);
        assert_eq!(v["finish_reason"], "eos");
        assert_eq!(v["prefill_ms"], 85.43);
        assert_eq!(v["decode_ms"], 1234.57);
        assert_eq!(v["decode_tok_s"], 51.84);
        assert_eq!(v["speculative_rounds"], 16);
        assert_eq!(v["total_accepted_tokens"], 68);
        assert_eq!(v["mean_accept_len"], 4.25);
        assert_eq!(v["acceptance_rate"], 0.464);
        assert_eq!(v["generated_tokens"], serde_json::json!([1, 2, 3]));
        assert_eq!(v["generated_text"], "hello");
    }
}
