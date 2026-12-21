//! Industry-standard HuggingFace `tokenizers` (`0.22`) wrapper and incremental UTF-8
//! streaming decoder (`StreamDecoder`) with automatic `generation_config.json` /
//! `tokenizer_config.json` EOS & BOS discovery.

use crate::ServeError;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use tokenizers::{DecoderWrapper, Tokenizer};

/// Maximum sliding window of tokens retained in [`StreamDecoder`] after a clean UTF-8 boundary.
const STREAM_WINDOW_MAX_TOKENS: usize = 10;
/// Context tokens kept across window trims to preserve tokenizer-dependent leading-space context.
const STREAM_WINDOW_KEEP_TOKENS: usize = 2;
/// Maximum consecutive tokens held back for trailing `U+FFFD` replacement characters (a valid
/// UTF-8 scalar spans at most 4 bytes, so >= 4 unresolved byte tokens cannot complete validly).
const STREAM_FFFD_MAX_HOLDBACK_TOKENS: usize = 4;

/// Verified isolated special-token boundary recorded during prompt encoding so incremental
/// delta tokenization can reuse an exact prefix without arbitrary token backoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokenBoundary {
    pub token_index: usize,
    pub token_id: u32,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Model-agnostic wrapper around HuggingFace [`tokenizers::Tokenizer`] plus discovered
/// EOS/BOS metadata from `generation_config.json` and `tokenizer_config.json`.
#[derive(Debug)]
pub struct EdgeTokenizer {
    inner: Tokenizer,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    default_top_k: Option<i32>,
    default_top_p: Option<f32>,
    boundary_special_token_ids: BTreeSet<u32>,
    fast_byte_level_cache: Option<Box<[OnceLock<Option<Box<str>>>]>>,
    fast_excluded_ids: BTreeSet<u32>,
}

impl EdgeTokenizer {
    /// Discovers a standard HuggingFace tokenizer inside `weights_dir`:
    /// - Loads `weights_dir/tokenizer.json`.
    /// - Parses optional `generation_config.json` (`eos_token_id` as int or int array,
    ///   `bos_token_id`) and `tokenizer_config.json` (`eos_token`, `bos_token`) to populate
    ///   EOS/BOS metadata automatically without hardcoding any model-specific token IDs.
    pub fn discover(weights_dir: &Path) -> Result<Self, ServeError> {
        let tok_path = weights_dir.join("tokenizer.json");
        if !tok_path.is_file() {
            return Err(ServeError::Io(format!("no tokenizer.json found under `{}`", weights_dir.display())));
        }
        Self::from_file_with_metadata_dir(&tok_path, Some(weights_dir))
    }

    /// Loads a tokenizer directly from a `tokenizer.json` file path.
    pub fn from_file(path: &Path) -> Result<Self, ServeError> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| ServeError::Io(format!("failed to load tokenizer `{}`: {e}", path.display())))?;
        Ok(Self::from_inner(inner))
    }

    /// Loads a tokenizer from `path` and applies optional `generation_config.json` /
    /// `tokenizer_config.json` EOS/BOS metadata from `metadata_dir` when provided.
    pub fn from_file_with_metadata_dir(path: &Path, metadata_dir: Option<&Path>) -> Result<Self, ServeError> {
        let mut tok = Self::from_file(path)?;
        if let Some(dir) = metadata_dir {
            tok.apply_dir_metadata(dir);
        }
        Ok(tok)
    }

    /// Loads a tokenizer from in-memory `tokenizer.json` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ServeError> {
        let inner = Tokenizer::from_bytes(bytes)
            .map_err(|e| ServeError::Backend(format!("failed to parse tokenizer bytes: {e}")))?;
        Ok(Self::from_inner(inner))
    }

    /// Wraps an already-constructed [`tokenizers::Tokenizer`].
    pub fn from_inner(inner: Tokenizer) -> Self {
        let added = inner.get_added_tokens_decoder();
        let boundary_special_token_ids: BTreeSet<u32> = added
            .iter()
            .filter(|(_, a)| a.special && !a.lstrip && !a.rstrip && !a.single_word)
            .map(|(&id, _)| id)
            .collect();
        let fast_excluded_ids: BTreeSet<u32> =
            added.iter().filter(|(_, a)| a.lstrip || a.rstrip).map(|(&id, _)| id).collect();
        let fast_byte_level_cache = if matches!(inner.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            let n = inner.get_vocab_size(true);
            Some((0..n).map(|_| OnceLock::new()).collect::<Vec<_>>().into_boxed_slice())
        } else {
            None
        };
        Self {
            inner,
            eos_token_ids: Vec::new(),
            bos_token_id: None,
            bos_token: None,
            eos_token: None,
            default_top_k: None,
            default_top_p: None,
            boundary_special_token_ids,
            fast_byte_level_cache,
            fast_excluded_ids,
        }
    }

    pub(crate) fn has_fast_byte_level(&self) -> bool {
        self.fast_byte_level_cache.is_some()
    }

    /// Lock-free lazy single-token UTF-8 lookup for context-independent ByteLevel decoders.
    /// Returns `None` for non-ByteLevel decoders, added tokens with `lstrip`/`rstrip`, or tokens
    /// whose standalone decode contains `U+FFFD` (incomplete multi-byte UTF-8 sequence).
    pub(crate) fn fast_byte_level_piece(&self, id: u32) -> Option<&str> {
        let cache = self.fast_byte_level_cache.as_deref()?;
        if self.fast_excluded_ids.contains(&id) {
            return None;
        }
        let slot = cache.get(id as usize)?;
        slot.get_or_init(|| {
            let s = self.inner.decode(&[id], false).ok()?;
            (!s.contains('\u{FFFD}')).then(|| s.into_boxed_str())
        })
        .as_deref()
    }

    /// Attaches explicit EOS token IDs (deduplicated, preserving order).
    pub fn with_eos_token_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        for id in ids {
            if !self.eos_token_ids.contains(&id) {
                self.eos_token_ids.push(id);
            }
        }
        self
    }

    /// Sets explicit BOS token string and resolves its ID if present in vocabulary.
    pub fn with_bos_token(mut self, tok: impl Into<String>) -> Self {
        let s = tok.into();
        if self.bos_token_id.is_none() {
            self.bos_token_id = self.inner.token_to_id(&s);
        }
        self.bos_token = Some(s);
        self
    }

    /// Sets explicit EOS token string and adds its resolved ID (if present) to `eos_token_ids`.
    pub fn with_eos_token(mut self, tok: impl Into<String>) -> Self {
        let s = tok.into();
        if let Some(id) = self.inner.token_to_id(&s) {
            if !self.eos_token_ids.contains(&id) {
                self.eos_token_ids.push(id);
            }
        }
        self.eos_token = Some(s);
        self
    }

    /// Applies optional `generation_config.json` and `tokenizer_config.json` EOS/BOS metadata
    /// from `dir` (builder form of [`Self::apply_dir_metadata`]).
    pub fn with_dir_metadata(mut self, dir: &Path) -> Self {
        self.apply_dir_metadata(dir);
        self
    }

    /// Applies optional `generation_config.json` and `tokenizer_config.json` EOS/BOS metadata
    /// from `dir` without hardcoding any model-specific token IDs.
    pub fn apply_dir_metadata(&mut self, dir: &Path) {
        // 1. Parse optional generation_config.json.
        let gen_path = dir.join("generation_config.json");
        if let Some(val) = read_optional_json(&gen_path) {
            if let Some(eos_val) = val.get("eos_token_id") {
                for id in parse_token_id_list(eos_val) {
                    if !self.eos_token_ids.contains(&id) {
                        self.eos_token_ids.push(id);
                    }
                }
            }
            if self.bos_token_id.is_none() {
                if let Some(id) = val.get("bos_token_id").and_then(parse_single_token_id) {
                    self.bos_token_id = Some(id);
                }
            }
            if self.default_top_k.is_none() {
                if let Some(k) = val.get("top_k").and_then(Value::as_i64).and_then(|v| i32::try_from(v).ok()) {
                    if k > 0 {
                        self.default_top_k = Some(k);
                    }
                }
            }
            if self.default_top_p.is_none() {
                if let Some(p) = val.get("top_p").and_then(Value::as_f64) {
                    let pf = p as f32;
                    if pf.is_finite() && (0.0..=1.0).contains(&pf) && pf > 0.0 {
                        self.default_top_p = Some(pf);
                    }
                }
            }
        }

        // 2. Parse optional tokenizer_config.json.
        let cfg_path = dir.join("tokenizer_config.json");
        if let Some(val) = read_optional_json(&cfg_path) {
            if self.eos_token.is_none() {
                if let Some(tok) = val.get("eos_token").and_then(extract_token_string) {
                    if let Some(id) = self.inner.token_to_id(&tok) {
                        if !self.eos_token_ids.contains(&id) {
                            self.eos_token_ids.push(id);
                        }
                    }
                    self.eos_token = Some(tok);
                }
            }
            if self.bos_token.is_none() {
                if let Some(tok) = val.get("bos_token").and_then(extract_token_string) {
                    if self.bos_token_id.is_none() {
                        self.bos_token_id = self.inner.token_to_id(&tok);
                    }
                    self.bos_token = Some(tok);
                }
            }
        }

        // 3. Backfill string forms from discovered IDs when tokenizer_config omitted them.
        if self.eos_token.is_none() {
            if let Some(&first_eos) = self.eos_token_ids.first() {
                self.eos_token = self.inner.id_to_token(first_eos);
            }
        }
        if self.bos_token.is_none() {
            if let Some(bos_id) = self.bos_token_id {
                self.bos_token = self.inner.id_to_token(bos_id);
            }
        }
    }

    /// Borrows the underlying HuggingFace [`tokenizers::Tokenizer`].
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    /// Encodes `text` into vocabulary token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, ServeError> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| ServeError::Backend(format!("tokenizer encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    fn encode_with_boundaries_inner(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, Vec<SpecialTokenBoundary>, Option<(usize, usize)>), ServeError> {
        let enc =
            self.inner.encode(text, false).map_err(|e| ServeError::Backend(format!("tokenizer encode failed: {e}")))?;
        let ids = enc.get_ids().to_vec();
        let offsets = enc.get_offsets();
        let first_offset = offsets.first().copied();
        let mut boundaries = Vec::new();
        for (idx, (&id, &(b_start, b_end))) in ids.iter().zip(offsets.iter()).enumerate() {
            if idx == 0 || b_start == 0 || b_end <= b_start || b_end > text.len() {
                continue;
            }
            if !self.boundary_special_token_ids.contains(&id) {
                continue;
            }
            if !text.is_char_boundary(b_start) || !text.is_char_boundary(b_end) {
                continue;
            }
            if offsets[idx - 1].1 > b_start {
                continue;
            }
            boundaries.push(SpecialTokenBoundary {
                token_index: idx,
                token_id: id,
                byte_start: b_start,
                byte_end: b_end,
            });
        }
        Ok((ids, boundaries, first_offset))
    }

    /// Encodes `text` (with `add_special_tokens = false`) and returns verified isolated
    /// special-token boundaries safe for exact incremental delta tokenization.
    pub fn encode_with_boundaries(&self, text: &str) -> Result<(Vec<u32>, Vec<SpecialTokenBoundary>), ServeError> {
        let (ids, boundaries, _) = self.encode_with_boundaries_inner(text)?;
        Ok((ids, boundaries))
    }

    /// Incrementally encodes `new_text` by reusing a cached `(prev_text, prev_tokens, prev_boundaries)`
    /// prefix strictly up to the rightmost verified special-token boundary inside their common byte
    /// prefix. Falls back cleanly to a full single encode when no verified special-token boundary
    /// qualifies or when the boundary token verification disagrees.
    pub fn encode_incremental(
        &self,
        new_text: &str,
        prev_text: &str,
        prev_tokens: &[u32],
        prev_boundaries: &[SpecialTokenBoundary],
    ) -> Result<(Vec<u32>, Vec<SpecialTokenBoundary>), ServeError> {
        if new_text == prev_text {
            return Ok((prev_tokens.to_vec(), prev_boundaries.to_vec()));
        }
        let lcp_bytes = longest_common_byte_prefix(prev_text.as_bytes(), new_text.as_bytes());
        let candidate = prev_boundaries.iter().rev().find(|b| {
            b.byte_end <= lcp_bytes
                && b.token_index <= prev_tokens.len()
                && new_text.is_char_boundary(b.byte_start)
                && new_text.is_char_boundary(b.byte_end)
        });
        if let Some(anchor) = candidate {
            let suffix = &new_text[anchor.byte_start..];
            let (suffix_ids, suffix_bounds, first_offset) = self.encode_with_boundaries_inner(suffix)?;
            let expected_len = anchor.byte_end - anchor.byte_start;
            if suffix_ids.first().copied() == Some(anchor.token_id) && first_offset == Some((0, expected_len)) {
                let mut combined_ids = Vec::with_capacity(anchor.token_index + suffix_ids.len());
                combined_ids.extend_from_slice(&prev_tokens[..anchor.token_index]);
                combined_ids.extend_from_slice(&suffix_ids);

                let mut combined_bounds: Vec<SpecialTokenBoundary> =
                    prev_boundaries.iter().copied().take_while(|b| b.token_index <= anchor.token_index).collect();
                for b in suffix_bounds {
                    combined_bounds.push(SpecialTokenBoundary {
                        token_index: anchor.token_index + b.token_index,
                        token_id: b.token_id,
                        byte_start: anchor.byte_start + b.byte_start,
                        byte_end: anchor.byte_start + b.byte_end,
                    });
                }
                return Ok((combined_ids, combined_bounds));
            }
        }
        self.encode_with_boundaries(new_text)
    }

    /// Decodes `ids` into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, ServeError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| ServeError::Backend(format!("tokenizer decode failed: {e}")))
    }

    /// Decodes a single token ID lossily into UTF-8 text (preserving special tokens).
    pub fn decode_token(&self, id: u32) -> String {
        self.inner.decode(&[id], false).unwrap_or_default()
    }

    /// Looks up the token ID for `token`, if present in the vocabulary or added tokens.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Looks up the vocabulary token string for `id`, if valid.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Discovered end-of-sequence token IDs.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Discovered beginning-of-sequence token ID, if any.
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Returns `true` if `id` is one of the discovered EOS token IDs.
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    /// Discovered BOS token string, if any.
    pub fn bos_token(&self) -> Option<&str> {
        self.bos_token.as_deref()
    }

    /// Discovered EOS token string, if any.
    pub fn eos_token(&self) -> Option<&str> {
        self.eos_token.as_deref()
    }

    /// Optional default `top_k` from `generation_config.json` (used when `temperature > 0`
    /// and the client omits `top_k`).
    pub fn default_top_k(&self) -> Option<i32> {
        self.default_top_k
    }

    /// Optional default `top_p` from `generation_config.json` (used when `temperature > 0`
    /// and the client omits `top_p`).
    pub fn default_top_p(&self) -> Option<f32> {
        self.default_top_p
    }

    /// Total vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

/// Incremental UTF-8 streaming decoder that buffers token IDs across multi-byte UTF-8
/// BPE boundaries so incomplete byte sequences never emit premature `U+FFFD` replacement
/// characters. Call [`StreamDecoder::finish`] at end-of-stream to flush any trailing remainder.
#[derive(Debug)]
pub struct StreamDecoder {
    tokenizer: Arc<EdgeTokenizer>,
    skip_special_tokens: bool,
    window_tokens: Vec<u32>,
    emitted_bytes: usize,
    held_tokens: usize,
}

impl StreamDecoder {
    /// Creates a streaming decoder (defaults to `skip_special_tokens = false` so structural
    /// tags like `<think>` / `<tool_call>` remain visible to downstream parsers).
    pub fn new(tokenizer: Arc<EdgeTokenizer>) -> Self {
        Self { tokenizer, skip_special_tokens: false, window_tokens: Vec::new(), emitted_bytes: 0, held_tokens: 0 }
    }

    /// Configures whether special tokens are skipped during incremental decoding.
    pub fn with_skip_special_tokens(mut self, skip: bool) -> Self {
        self.skip_special_tokens = skip;
        self
    }

    /// Appends `token_id` and returns only newly completed valid UTF-8 delta text.
    /// Incomplete multi-byte UTF-8 sequences at the tail are buffered until subsequent tokens
    /// complete them (or until [`Self::finish`] flushes the remainder).
    pub fn push(&mut self, token_id: u32) -> Result<String, ServeError> {
        if !self.skip_special_tokens && self.held_tokens == 0 && self.window_tokens.is_empty() {
            if let Some(piece) = self.tokenizer.fast_byte_level_piece(token_id) {
                return Ok(piece.to_string());
            }
        }
        self.window_tokens.push(token_id);
        let decoded = self.tokenizer.decode(&self.window_tokens, self.skip_special_tokens)?;

        // Guard against unexpected prefix length contraction (e.g. normalizer rewrites).
        if self.emitted_bytes > decoded.len() || !decoded.is_char_boundary(self.emitted_bytes) {
            self.emitted_bytes = clamp_char_boundary(&decoded, self.emitted_bytes);
        }

        // Hold back any trailing U+FFFD run caused by an incomplete multi-byte UTF-8 sequence,
        // capped at `STREAM_FFFD_MAX_HOLDBACK_TOKENS` (4) so invalid byte runs never cause O(N^2)
        // unbounded window growth.
        let mut safe_end = decoded.len();
        while safe_end > self.emitted_bytes {
            let prefix = &decoded[..safe_end];
            if let Some('\u{FFFD}') = prefix.chars().next_back() {
                safe_end -= '\u{FFFD}'.len_utf8();
            } else {
                break;
            }
        }
        if safe_end < decoded.len() {
            self.held_tokens += 1;
            if self.held_tokens >= STREAM_FFFD_MAX_HOLDBACK_TOKENS {
                safe_end = decoded.len();
                self.held_tokens = 0;
            }
        } else {
            self.held_tokens = 0;
        }

        let delta = if safe_end > self.emitted_bytes {
            let out = decoded[self.emitted_bytes..safe_end].to_string();
            self.emitted_bytes = safe_end;
            out
        } else {
            String::new()
        };

        // Keep per-token decode cost O(1) by trimming the window once all bytes are emitted.
        if !self.skip_special_tokens
            && self.tokenizer.has_fast_byte_level()
            && self.emitted_bytes == decoded.len()
            && self.held_tokens == 0
        {
            self.window_tokens.clear();
            self.emitted_bytes = 0;
        } else if self.window_tokens.len() > STREAM_WINDOW_MAX_TOKENS && self.emitted_bytes == decoded.len() {
            let drain_count = self.window_tokens.len().saturating_sub(STREAM_WINDOW_KEEP_TOKENS);
            self.window_tokens.drain(..drain_count);
            let kept = self.tokenizer.decode(&self.window_tokens, self.skip_special_tokens)?;
            self.emitted_bytes = kept.len();
            self.held_tokens = 0;
        }

        Ok(delta)
    }

    /// Flushes any buffered trailing text (including incomplete byte sequences) at end-of-stream.
    pub fn finish(&mut self) -> Result<String, ServeError> {
        if self.window_tokens.is_empty() {
            return Ok(String::new());
        }
        let decoded = self.tokenizer.decode(&self.window_tokens, self.skip_special_tokens)?;
        let start = clamp_char_boundary(&decoded, self.emitted_bytes);
        let remainder = if start < decoded.len() { decoded[start..].to_string() } else { String::new() };
        self.window_tokens.clear();
        self.emitted_bytes = 0;
        self.held_tokens = 0;
        Ok(remainder)
    }
}

pub(crate) fn longest_common_byte_prefix(a: &[u8], b: &[u8]) -> usize {
    let min_len = a.len().min(b.len());
    let mut i = 0usize;
    while i + 64 <= min_len && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < min_len && a[i] == b[i] {
        i += 1;
    }
    i
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

pub(crate) fn read_optional_json(path: &Path) -> Option<Value> {
    if !path.is_file() {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub(crate) fn extract_token_string(val: &Value) -> Option<String> {
    match val {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Object(map) => map.get("content").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
        _ => None,
    }
}

fn parse_single_token_id(val: &Value) -> Option<u32> {
    val.as_u64().and_then(|v| u32::try_from(v).ok())
}

fn parse_token_id_list(val: &Value) -> Vec<u32> {
    match val {
        Value::Number(_) => parse_single_token_id(val).into_iter().collect(),
        Value::Array(arr) => arr.iter().filter_map(parse_single_token_id).collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTok;
    use tokenizers::AddedToken;

    /// Builds a tiny in-memory ByteLevel BPE tokenizer capable of splitting a 4-byte UTF-8
    /// emoji (U+1F980 = F0 9F A6 80) and 3-byte CJK scalar (U+4E2D = E4 B8 AD) across bytes.
    fn build_byte_level_test_tokenizer() -> Arc<EdgeTokenizer> {
        let mut vocab = ahash_free_byte_vocab();
        let next_id = vocab.len() as u32;
        vocab.insert("hello".to_string(), next_id);

        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().expect("build byte bpe");
        let mut inner = Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(ByteLevelPreTok::new(false, true, false)));
        inner.with_decoder(Some(ByteLevelDecoder::new(false, true, false)));
        inner.add_special_tokens(&[
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<think>", true),
            AddedToken::from("</think>", true),
        ]);

        let tok = EdgeTokenizer::from_inner(inner).with_eos_token("<|im_end|>");
        Arc::new(tok)
    }

    fn ahash_free_byte_vocab() -> tokenizers::models::bpe::Vocab {
        // Construct standard GPT-2 byte-to-unicode mapping for all 256 byte values.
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
            let ch = char::from_u32(cp).expect("valid unicode scalar");
            vocab.insert(ch.to_string(), idx as u32);
        }
        vocab
    }

    #[test]
    fn stream_decoder_buffers_multibyte_utf8_across_tokens_without_fffd() {
        let tok = build_byte_level_test_tokenizer();
        let text = "Hi \u{4e2d}\u{6587} \u{1f980} ok!";
        let ids = tok.encode(text, false).expect("encode");
        assert!(ids.len() > text.chars().count(), "multi-byte chars must split into multiple byte tokens");

        let mut decoder = StreamDecoder::new(Arc::clone(&tok));
        let mut assembled = String::new();
        let mut saw_buffered_empty = false;
        for &id in &ids {
            let delta = decoder.push(id).expect("push token");
            assert!(!delta.contains('\u{FFFD}'), "StreamDecoder must NEVER emit premature U+FFFD: got {delta:?}");
            if delta.is_empty() {
                saw_buffered_empty = true;
            }
            assembled.push_str(&delta);
        }
        let tail = decoder.finish().expect("finish");
        assert!(!tail.contains('\u{FFFD}'));
        assembled.push_str(&tail);

        assert!(saw_buffered_empty, "expected intermediate buffering for multi-byte UTF-8 tokens");
        assert_eq!(assembled, text);
    }

    #[test]
    fn stream_decoder_preserves_special_tags_and_eos_lookup() {
        let tok = build_byte_level_test_tokenizer();
        let eos_id = tok.token_to_id("<|im_end|>").expect("eos id");
        assert!(tok.is_eos(eos_id));
        assert_eq!(tok.eos_token(), Some("<|im_end|>"));

        let ids = tok.encode("<think>hi</think>", false).expect("encode tags");
        let mut decoder = StreamDecoder::new(Arc::clone(&tok));
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&decoder.push(id).expect("push"));
        }
        out.push_str(&decoder.finish().expect("finish"));
        assert_eq!(out, "<think>hi</think>");
    }

    #[test]
    fn stream_decoder_caps_invalid_utf8_holdback_window_to_four_tokens() {
        let tok = build_byte_level_test_tokenizer();
        // Token ID for lone continuation byte 0x80 in GPT-2 byte-to-unicode vocab.
        let invalid_byte_id = tok
            .token_to_id(&char::from_u32(256 + 34).expect("scalar").to_string())
            .or_else(|| {
                // Find any single-byte token that decodes to U+FFFD on its own.
                (0..256u32).find(|&id| tok.decode(&[id], false).ok().as_deref() == Some("\u{FFFD}"))
            })
            .expect("invalid utf8 byte token");
        assert_eq!(tok.decode(&[invalid_byte_id], false).expect("decode"), "\u{FFFD}");

        let mut decoder = StreamDecoder::new(Arc::clone(&tok));
        let mut flushed_count = 0usize;
        for _ in 0..200 {
            let delta = decoder.push(invalid_byte_id).expect("push invalid byte");
            if !delta.is_empty() {
                flushed_count += 1;
            }
            assert!(
                decoder.window_tokens.len() <= STREAM_WINDOW_MAX_TOKENS + STREAM_FFFD_MAX_HOLDBACK_TOKENS,
                "window_tokens grew unbounded: {}",
                decoder.window_tokens.len()
            );
        }
        assert!(flushed_count >= 45, "invalid UTF-8 holdback must flush every <= 4 tokens, got {flushed_count}");
    }

    #[test]
    fn discover_and_apply_dir_metadata_use_standard_root_files_only() {
        let unique = format!(
            "kaze-edge-serve-tok-meta-{}-{}",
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

        let tok = build_byte_level_test_tokenizer();
        let eos_id = tok.token_to_id("<|im_end|>").expect("eos id");
        let bos_id = tok.token_to_id("<think>").expect("bos id");
        let root_tok_path = dir.join("tokenizer.json");
        tok.inner().save(&root_tok_path, false).expect("save tokenizer.json");

        std::fs::write(
            dir.join("generation_config.json"),
            format!("{{\"eos_token_id\": [{eos_id}], \"bos_token_id\": {bos_id}, \"top_k\": 20, \"top_p\": 0.95}}"),
        )
        .expect("write generation_config.json");
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "<|im_end|>", "bos_token": "<think>"}"#)
            .expect("write tokenizer_config.json");
        // Decoy non-standard `custom-subdir/` directory must be ignored.
        std::fs::write(
            dir.join("custom-subdir").join("tokenizer_config.json"),
            r#"{"eos_token": "</think>", "bos_token": "</think>"}"#,
        )
        .expect("write decoy");

        let discovered = EdgeTokenizer::discover(&dir).expect("discover");
        assert_eq!(discovered.eos_token_ids(), &[eos_id]);
        assert_eq!(discovered.bos_token_id(), Some(bos_id));
        assert_eq!(discovered.eos_token(), Some("<|im_end|>"));
        assert_eq!(discovered.bos_token(), Some("<think>"));
        assert_eq!(discovered.default_top_k(), Some(20));
        assert_eq!(discovered.default_top_p(), Some(0.95));

        let via_helper =
            EdgeTokenizer::from_file_with_metadata_dir(&root_tok_path, Some(&dir)).expect("from_file_with_metadata");
        assert_eq!(via_helper.eos_token_ids(), &[eos_id]);
        assert_eq!(via_helper.bos_token_id(), Some(bos_id));
        assert_eq!(via_helper.eos_token(), Some("<|im_end|>"));
        assert_eq!(via_helper.bos_token(), Some("<think>"));

        let via_builder = EdgeTokenizer::from_file(&root_tok_path).expect("from_file").with_dir_metadata(&dir);
        assert_eq!(via_builder.eos_token_ids(), &[eos_id]);
        assert_eq!(via_builder.bos_token_id(), Some(bos_id));
    }
}
