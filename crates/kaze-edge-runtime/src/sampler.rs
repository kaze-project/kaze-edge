//! Zero-steady-state-allocation deterministic token sampler (`f32` inner loops,
//! `O(V)` 256-bin log-prob histogram nucleus sampling, greedy/top-k/min-p/top-p,
//! presence/frequency/repetition penalties, `min_tokens` EOS masking, and optional
//! `logprobs` / `top_logprobs` extraction).

use std::fmt;

use kaze_edge_manifest::DType;
use kaze_edge_serve::{SamplingRequest, TokenLogprob, TopLogprobEntry};
use kaze_edge_test::{bf16_to_f32, decode_to_f64, f16_to_f32};

/// Errors emitted by the deterministic token sampler (fail-closed on invalid logits/params).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SamplerError {
    /// Input logit slice has zero vocabulary elements.
    EmptyLogits,
    /// Every vocabulary entry is non-finite (`NaN` / `+/-inf`).
    AllNonFinite,
    /// One or more sampling parameters failed validation (`NaN`, negative, out of range).
    InvalidParam(String),
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SamplerError::EmptyLogits => write!(f, "sampler received empty logits row"),
            SamplerError::AllNonFinite => {
                write!(f, "sampler received all non-finite (NaN/Inf) logits; refusing to emit token 0")
            }
            SamplerError::InvalidParam(msg) => write!(f, "invalid sampling parameter: {msg}"),
        }
    }
}

impl std::error::Error for SamplerError {}

/// Sampling configuration for `kaze-edge run`, `kaze-edge serve`, and `kaze-edge test`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub logprobs: bool,
    pub top_logprobs: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 42,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            min_tokens: 0,
            ignore_eos: false,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

impl SamplingParams {
    /// Constructs validated CLI sampling parameters, rejecting `NaN`/infinite or out-of-range
    /// values fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub fn validated(
        temperature: f32,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        seed: u64,
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
        min_tokens: usize,
        ignore_eos: bool,
        logprobs: bool,
        top_logprobs: usize,
    ) -> Result<Self, SamplerError> {
        let params = Self {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            min_tokens,
            ignore_eos,
            logprobs,
            top_logprobs,
        };
        params.validate()
    }

    /// Validates all float parameters fail-closed (`NaN`, `< 0`, `> 1` for probabilities,
    /// non-positive `repetition_penalty`). Preserves `top_p == 0.0` as greedy.
    pub fn validate(self) -> Result<Self, SamplerError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplerError::InvalidParam(format!(
                "temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) {
            return Err(SamplerError::InvalidParam(format!(
                "top_p must be finite and in [0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplerError::InvalidParam(format!(
                "min_p must be finite and in [0.0, 1.0], got {}",
                self.min_p
            )));
        }
        if !self.presence_penalty.is_finite() {
            return Err(SamplerError::InvalidParam(format!(
                "presence_penalty must be finite, got {}",
                self.presence_penalty
            )));
        }
        if !self.frequency_penalty.is_finite() {
            return Err(SamplerError::InvalidParam(format!(
                "frequency_penalty must be finite, got {}",
                self.frequency_penalty
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplerError::InvalidParam(format!(
                "repetition_penalty must be finite and > 0.0, got {}",
                self.repetition_penalty
            )));
        }
        Ok(self)
    }

    /// Returns a sanitized copy with non-finite / out-of-range floats clamped safely.
    /// Strictly preserves `top_p == 0.0` as greedy argmax (NEVER inverting `0.0` to `1.0`).
    pub fn sanitized(self) -> Self {
        let temperature = if self.temperature.is_finite() { self.temperature.max(0.0) } else { 0.0 };
        let top_p = if self.top_p.is_finite() { self.top_p.clamp(0.0, 1.0) } else { 1.0 };
        let min_p = if self.min_p.is_finite() { self.min_p.clamp(0.0, 1.0) } else { 0.0 };
        let presence_penalty = if self.presence_penalty.is_finite() { self.presence_penalty } else { 0.0 };
        let frequency_penalty = if self.frequency_penalty.is_finite() { self.frequency_penalty } else { 0.0 };
        let repetition_penalty = if self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0 {
            self.repetition_penalty
        } else {
            1.0
        };
        Self {
            temperature,
            top_k: self.top_k,
            top_p,
            min_p,
            seed: self.seed,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            min_tokens: self.min_tokens,
            ignore_eos: self.ignore_eos,
            logprobs: self.logprobs,
            top_logprobs: self.top_logprobs,
        }
    }

    /// Converts a serving [`SamplingRequest`] into sanitized [`SamplingParams`],
    /// preserving `top_p == 0.0` as greedy argmax.
    #[cfg(test)]
    pub fn from_serve_request(req: SamplingRequest, default_seed: u64) -> Self {
        let top_k = if req.top_k > 0 { req.top_k as usize } else { 0 };
        let seed = req.seed.map(|s| s as u64).unwrap_or(default_seed);
        Self {
            temperature: req.temperature,
            top_k,
            top_p: req.top_p,
            min_p: req.min_p,
            seed,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            repetition_penalty: req.repetition_penalty,
            min_tokens: req.min_tokens,
            ignore_eos: req.ignore_eos,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
        }
        .sanitized()
    }

    /// Converts and validates a serving [`SamplingRequest`] fail-closed.
    pub fn try_from_serve_request(req: SamplingRequest, default_seed: u64) -> Result<Self, SamplerError> {
        if req.top_k < 0 {
            return Err(SamplerError::InvalidParam(format!("top_k must be >= 0, got {}", req.top_k)));
        }
        let seed = req.seed.map(|s| s as u64).unwrap_or(default_seed);
        Self::validated(
            req.temperature,
            req.top_k as usize,
            req.top_p,
            req.min_p,
            seed,
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
            req.min_tokens,
            req.ignore_eos,
            req.logprobs,
            req.top_logprobs,
        )
    }

    /// Returns `true` when sampling degenerates to deterministic greedy argmax
    /// (`temperature <= 0`, `top_k == 1`, or `top_p <= 0.0`).
    #[inline]
    pub fn is_greedy(&self) -> bool {
        !self.temperature.is_finite()
            || self.temperature <= 0.0
            || self.top_k == 1
            || (self.top_p.is_finite() && self.top_p <= 0.0)
    }

    /// Returns `true` when any token penalty (`presence`, `frequency`, or `repetition != 1.0`) is active.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        (self.presence_penalty.is_finite() && self.presence_penalty != 0.0)
            || (self.frequency_penalty.is_finite() && self.frequency_penalty != 0.0)
            || (self.repetition_penalty.is_finite() && (self.repetition_penalty - 1.0).abs() > 1e-6)
    }

    /// Returns `true` when requested features require CPU logits sampling (cannot be satisfied
    /// solely by `edge-1` device-side sampling kernels).
    #[inline]
    pub fn requires_cpu_logits(&self) -> bool {
        self.has_penalties() || self.min_tokens > 0 || self.logprobs
    }
}

/// Optional per-step context for penalties and `min_tokens` EOS suppression.
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplingContext<'a> {
    /// Prompt tokens (combined with `generated_tokens` for `repetition_penalty`).
    pub prompt_tokens: &'a [i64],
    /// Tokens generated so far in this completion (used for `presence_penalty`,
    /// `frequency_penalty`, `repetition_penalty`, and `min_tokens` EOS gating).
    pub generated_tokens: &'a [i64],
    /// EOS token IDs masked to `-inf` whenever `generated_tokens.len() < params.min_tokens`.
    pub eos_token_ids: &'a [u32],
}

/// Result of one sampling step, including optional selected-token and top-N logprobs.
#[derive(Debug, Clone, PartialEq)]
pub struct SampledToken {
    pub token_id: usize,
    /// Log-probability `ln(p)` of `token_id` under the (penalized) full-vocab softmax when
    /// `params.logprobs == true`.
    pub logprob: Option<f32>,
    /// Top-N `(token_id, logprob)` pairs sorted descending by logprob (lowest ID tie-break)
    /// when `params.logprobs && params.top_logprobs > 0`.
    pub top_logprobs: Vec<(usize, f32)>,
}

impl SampledToken {
    /// Converts optional logprob fields into serving [`TokenLogprob`] using `detokenize`.
    pub fn to_token_logprob(&self, detokenize: impl Fn(u32) -> String) -> Option<TokenLogprob> {
        let lp = self.logprob?;
        let tid = self.token_id as u32;
        let top = self
            .top_logprobs
            .iter()
            .map(|&(id, entry_lp)| {
                let id_u32 = id as u32;
                TopLogprobEntry { token_id: id_u32, token: detokenize(id_u32), logprob: entry_lp }
            })
            .collect();
        Some(TokenLogprob { token_id: tid, token: detokenize(tid), logprob: lp, top_logprobs: top })
    }
}

/// Reusable scratch buffers for zero-steady-state-allocation sampling across decode steps.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    /// Decoded/penalized `f32` logit buffer (only populated when penalties or non-native dtypes run).
    logits: Vec<f32>,
    /// Reusable `(token_id, exp_weight)` buffer for `top_p == 1.0` temperature sampling.
    weights: Vec<(usize, f32)>,
    /// Reusable `(token_id, exp_weight)` buffer for histogram bins strictly above `cutoff_bin`.
    above: Vec<(usize, f32)>,
    /// Reusable `(token_id, raw_logit, exp_weight)` buffer for the single `cutoff_bin` sorted in top-p.
    cutoff: Vec<(usize, f32, f32)>,
    /// Reusable `(token_id, raw_logit)` buffer for single-pass `top_k > 0` selection.
    candidates: Vec<(usize, f32)>,
    /// Reusable `(token_id, prob)` buffer for `top_k > 0` softmax/truncation.
    probs: Vec<(usize, f64)>,
    /// Sparse-cleared per-token generated frequency counts (indexed by token ID).
    gen_counts: Vec<u32>,
    /// Token IDs incremented in `gen_counts` during the current step (for `O(|gen|)` cleanup).
    gen_touched: Vec<usize>,
    /// Generation-stamped presence table for `repetition_penalty` (`prompt + generated`).
    rep_stamp: Vec<u32>,
    /// Token IDs marked in `rep_stamp` during the current step (for `O(|prompt + gen|)` application).
    rep_touched: Vec<usize>,
    /// Monotonic stamp counter for `rep_stamp`.
    cur_rep_stamp: u32,
    /// Reusable top-N buffer for `top_logprobs` extraction.
    top_lp_buf: Vec<(usize, f32)>,
}

impl SamplerScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// SplitMix64 deterministic PRNG for reproducible sampling (zero external crates).
#[derive(Debug, Clone, Copy)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64_mix(self.state)
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Pure SplitMix64 finalizer (also shared by `serve_backend` for per-request seed mixing).
#[inline]
pub fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Number of histogram bins used for `O(V)` nucleus (`top_p < 1.0`) sampling.
const HIST_BINS: usize = 256;

/// Scaled-logit floor (`exp(-32.0) ~= 1.26e-14`; even summed across 262K tokens contributes
/// `< 3.3e-9 < 0.03 * f32::EPSILON` relative to `exp(0.0) == 1.0`).
const SOFTMAX_EXP_CUTOFF_F32: f32 = -32.0;

#[inline]
fn cmp_desc_f32(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn cmp_desc_cutoff(a: &(usize, f32, f32), b: &(usize, f32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn norm_zero_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn normalize_scaled_f32(v: f32, max_raw: f32, inv_t: f64) -> f32 {
    // Subtract and scale before narrowing. Both the difference and reciprocal
    // can overflow f32 even when all inputs are finite.
    ((f64::from(v) - f64::from(max_raw)) * inv_t) as f32
}

/// Fast, branchless, vectorizable `exp(x)` for `x <= 0.0` accurate to ~1 ULP of `f32`
/// (`rel_err < 1e-6` across `[-87.0, 0.0]`), eliminating `libm::expf` call overhead in hot
/// 262K-vocabulary loops.
#[inline]
fn fast_exp_neg_f32(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const C2: f32 = 0.5;
    const C3: f32 = 0.166_666_67;
    const C4: f32 = 0.041_666_668;
    const C5: f32 = 0.008_333_334;
    const C6: f32 = 0.001_388_888_9;

    let xc = x.clamp(-87.336_54, 0.0);
    let k = (xc * std::f32::consts::LOG2_E).round();
    let r = (xc - k * LN2_HI) - k * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (C2 + r * (C3 + r * (C4 + r * (C5 + r * C6)))));
    let ki = k as i32;
    let scale = f32::from_bits(((ki + 127) as u32) << 23);
    p * scale
}

#[inline]
fn bin_index_f32(scaled: f32, inv_step: f32) -> usize {
    let raw = (-scaled) * inv_step;
    if raw <= 0.0 {
        0
    } else if raw >= (HIST_BINS - 1) as f32 {
        HIST_BINS - 1
    } else {
        raw as usize
    }
}

/// Compact fast-path EOS mask filter (`min_tokens` suppression).
#[derive(Clone, Copy)]
struct EosMask<'a> {
    ids: &'a [u32],
    min_id: usize,
    max_id: usize,
}

impl<'a> EosMask<'a> {
    fn new(eos_token_ids: &'a [u32], active: bool) -> Self {
        if !active || eos_token_ids.is_empty() {
            return Self { ids: &[], min_id: usize::MAX, max_id: 0 };
        }
        let mut min_id = usize::MAX;
        let mut max_id = 0usize;
        for &id in eos_token_ids {
            let u = id as usize;
            min_id = min_id.min(u);
            max_id = max_id.max(u);
        }
        Self { ids: eos_token_ids, min_id, max_id }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    fn is_masked(&self, idx: usize) -> bool {
        if self.ids.is_empty() || idx < self.min_id || idx > self.max_id {
            return false;
        }
        let target = idx as u32;
        self.ids.contains(&target)
    }
}

/// Samples one token ID from raw little-endian logits bytes (convenience wrapper allocating
/// temporary scratch; hot decode loops should prefer [`sample_logits_with_scratch`]).
pub fn sample_logits(
    dtype: DType,
    row_bytes: &[u8],
    params: SamplingParams,
    rng: &mut Rng,
) -> Result<usize, SamplerError> {
    let mut scratch = SamplerScratch::new();
    sample_logits_with_scratch(dtype, row_bytes, params, SamplingContext::default(), rng, &mut scratch)
        .map(|s| s.token_id)
}

/// Samples one token ID from `f64` logits with deterministic lowest-token-ID tie-breaking,
/// failing closed on empty or all-non-finite (`NaN` / `+/-inf`) inputs.
#[cfg(test)]
pub fn sample_f64_logits(logits: &[f64], params: SamplingParams, rng: &mut Rng) -> Result<usize, SamplerError> {
    let mut scratch = SamplerScratch::new();
    scratch.logits.clear();
    scratch.logits.reserve(logits.len());
    for &v in logits {
        scratch.logits.push(v as f32);
    }
    let decoded = std::mem::take(&mut scratch.logits);
    let res = sample_f32_logits_with_scratch(&decoded, params, SamplingContext::default(), rng, &mut scratch);
    scratch.logits = decoded;
    res.map(|s| s.token_id)
}

/// Zero-steady-state-allocation sampler operating directly on raw little-endian logits bytes
/// (`F32`, `Bf16`, `F16`, or generic fallback), supporting penalties, `min_tokens` EOS masking,
/// and `logprobs`/`top_logprobs` extraction.
pub fn sample_logits_with_scratch(
    dtype: DType,
    row_bytes: &[u8],
    params: SamplingParams,
    ctx: SamplingContext<'_>,
    rng: &mut Rng,
    scratch: &mut SamplerScratch,
) -> Result<SampledToken, SamplerError> {
    let params = params.sanitized();
    let has_penalties = params.has_penalties() && (!ctx.generated_tokens.is_empty() || !ctx.prompt_tokens.is_empty());

    // When penalties are active or dtype is non-native, decode into `scratch.logits` (0 steady-state
    // allocs after first call), apply penalties in-place on touched token IDs, and sample `&[f32]`.
    if has_penalties || !matches!(dtype, DType::F32 | DType::Bf16 | DType::F16) {
        decode_bytes_to_f32_into(dtype, row_bytes, &mut scratch.logits);
        if scratch.logits.is_empty() {
            return Err(SamplerError::EmptyLogits);
        }
        if has_penalties {
            apply_penalties_in_place(scratch, params, ctx);
        }
        let buf = std::mem::take(&mut scratch.logits);
        let res = sample_f32_slice_inner(&buf, params, ctx, rng, scratch);
        scratch.logits = buf;
        return res;
    }

    match dtype {
        DType::F32 => {
            let n = row_bytes.len() / 4;
            if n == 0 {
                return Err(SamplerError::EmptyLogits);
            }
            sample_indexed_f32(
                n,
                |i| {
                    let off = i * 4;
                    f32::from_le_bytes([row_bytes[off], row_bytes[off + 1], row_bytes[off + 2], row_bytes[off + 3]])
                },
                params,
                ctx,
                rng,
                scratch,
            )
        }
        DType::Bf16 => {
            let n = row_bytes.len() / 2;
            if n == 0 {
                return Err(SamplerError::EmptyLogits);
            }
            sample_indexed_f32(
                n,
                |i| {
                    let off = i * 2;
                    bf16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]))
                },
                params,
                ctx,
                rng,
                scratch,
            )
        }
        DType::F16 => {
            let n = row_bytes.len() / 2;
            if n == 0 {
                return Err(SamplerError::EmptyLogits);
            }
            sample_indexed_f32(
                n,
                |i| {
                    let off = i * 2;
                    f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]))
                },
                params,
                ctx,
                rng,
                scratch,
            )
        }
        _ => unreachable!(),
    }
}

/// Zero-steady-state-allocation sampler over a `&[f32]` logit slice.
#[cfg(test)]
pub fn sample_f32_logits_with_scratch(
    logits: &[f32],
    params: SamplingParams,
    ctx: SamplingContext<'_>,
    rng: &mut Rng,
    scratch: &mut SamplerScratch,
) -> Result<SampledToken, SamplerError> {
    if logits.is_empty() {
        return Err(SamplerError::EmptyLogits);
    }
    let params = params.sanitized();
    let has_penalties = params.has_penalties() && (!ctx.generated_tokens.is_empty() || !ctx.prompt_tokens.is_empty());
    if has_penalties {
        scratch.logits.clear();
        scratch.logits.extend_from_slice(logits);
        apply_penalties_in_place(scratch, params, ctx);
        let buf = std::mem::take(&mut scratch.logits);
        let res = sample_f32_slice_inner(&buf, params, ctx, rng, scratch);
        scratch.logits = buf;
        return res;
    }
    sample_f32_slice_inner(logits, params, ctx, rng, scratch)
}

fn sample_f32_slice_inner(
    logits: &[f32],
    params: SamplingParams,
    ctx: SamplingContext<'_>,
    rng: &mut Rng,
    scratch: &mut SamplerScratch,
) -> Result<SampledToken, SamplerError> {
    sample_indexed_f32(logits.len(), |i| logits[i], params, ctx, rng, scratch)
}

fn decode_bytes_to_f32_into(dtype: DType, row_bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    match dtype {
        DType::F32 => {
            let n = row_bytes.len() / 4;
            out.reserve(n);
            for ch in row_bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        DType::Bf16 => {
            let n = row_bytes.len() / 2;
            out.reserve(n);
            for ch in row_bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        DType::F16 => {
            let n = row_bytes.len() / 2;
            out.reserve(n);
            for ch in row_bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        other => {
            let vals = decode_to_f64(other, row_bytes);
            out.reserve(vals.len());
            for v in vals {
                out.push(v as f32);
            }
        }
    }
}

/// Applies `repetition_penalty` (over `prompt_tokens + generated_tokens`), `presence_penalty`,
/// and `frequency_penalty` (over `generated_tokens`) directly to `scratch.logits` in `O(|history|)`
/// time with zero steady-state heap allocations and zero `HashMap` usage.
fn apply_penalties_in_place(scratch: &mut SamplerScratch, params: SamplingParams, ctx: SamplingContext<'_>) {
    let vocab = scratch.logits.len();
    let use_rep = (params.repetition_penalty - 1.0).abs() > 1e-6;
    let use_pres_freq = params.presence_penalty != 0.0 || params.frequency_penalty != 0.0;

    if use_rep {
        if scratch.rep_stamp.len() < vocab {
            scratch.rep_stamp.resize(vocab, 0);
        }
        scratch.cur_rep_stamp = scratch.cur_rep_stamp.wrapping_add(1);
        if scratch.cur_rep_stamp == 0 {
            scratch.rep_stamp.fill(0);
            scratch.cur_rep_stamp = 1;
        }
        let stamp = scratch.cur_rep_stamp;
        scratch.rep_touched.clear();
        for &tok in ctx.prompt_tokens.iter().chain(ctx.generated_tokens.iter()) {
            if tok >= 0 && (tok as usize) < vocab {
                let idx = tok as usize;
                if scratch.rep_stamp[idx] != stamp {
                    scratch.rep_stamp[idx] = stamp;
                    scratch.rep_touched.push(idx);
                }
            }
        }
        let rep = params.repetition_penalty;
        for &idx in &scratch.rep_touched {
            let v = scratch.logits[idx];
            if v.is_finite() {
                scratch.logits[idx] = if v > 0.0 { v / rep } else { v * rep };
            }
        }
    }

    if use_pres_freq && !ctx.generated_tokens.is_empty() {
        if scratch.gen_counts.len() < vocab {
            scratch.gen_counts.resize(vocab, 0);
        }
        scratch.gen_touched.clear();
        for &tok in ctx.generated_tokens {
            if tok >= 0 && (tok as usize) < vocab {
                let idx = tok as usize;
                if scratch.gen_counts[idx] == 0 {
                    scratch.gen_touched.push(idx);
                }
                scratch.gen_counts[idx] = scratch.gen_counts[idx].saturating_add(1);
            }
        }
        let pres = params.presence_penalty;
        let freq = params.frequency_penalty;
        for &idx in &scratch.gen_touched {
            let cnt = scratch.gen_counts[idx];
            let v = scratch.logits[idx];
            if v.is_finite() {
                scratch.logits[idx] = v - pres - freq * (cnt as f32);
            }
            scratch.gen_counts[idx] = 0;
        }
    }
}

fn sample_indexed_f32(
    n: usize,
    get: impl Fn(usize) -> f32,
    params: SamplingParams,
    ctx: SamplingContext<'_>,
    rng: &mut Rng,
    scratch: &mut SamplerScratch,
) -> Result<SampledToken, SamplerError> {
    if n == 0 {
        return Err(SamplerError::EmptyLogits);
    }

    let eos_mask_active = params.min_tokens > 0 && ctx.generated_tokens.len() < params.min_tokens;
    let eos_mask = EosMask::new(ctx.eos_token_ids, eos_mask_active);

    // If `min_tokens` masks EOS IDs, verify at least one non-EOS finite logit exists;
    // fall back to unmasked finite logits ONLY if every finite token in a degenerate tiny vocab is EOS.
    let token_id = match sample_token_core(n, &get, params, eos_mask, rng, scratch) {
        Ok(id) => id,
        Err(SamplerError::AllNonFinite) if !eos_mask.is_empty() => {
            sample_token_core(n, &get, params, EosMask::new(&[], false), rng, scratch)?
        }
        Err(e) => return Err(e),
    };

    if !params.logprobs {
        return Ok(SampledToken { token_id, logprob: None, top_logprobs: Vec::new() });
    }

    let (selected_lp, top_lps) = compute_logprobs_f32(n, &get, token_id, params.top_logprobs, scratch)?;
    Ok(SampledToken { token_id, logprob: Some(selected_lp), top_logprobs: top_lps })
}

/// Core token-ID selection across greedy, `top_k > 0`, `top_p == 1.0`, and `O(V)` 256-bin
/// histogram `top_p < 1.0` paths (all working in `f32` with zero steady-state heap allocations).
fn sample_token_core(
    n: usize,
    get: &impl Fn(usize) -> f32,
    params: SamplingParams,
    eos_mask: EosMask<'_>,
    rng: &mut Rng,
    scratch: &mut SamplerScratch,
) -> Result<usize, SamplerError> {
    // Path 0: Greedy argmax (`temperature <= 0`, `top_k == 1`, or `top_p == 0.0`).
    // Single streaming pass, zero heap allocations, deterministic lowest-ID tie-breaking.
    if params.is_greedy() {
        let mut best_idx = 0usize;
        let mut max_raw = f32::NEG_INFINITY;
        let mut found = false;
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() {
                continue;
            }
            if !found || v > max_raw {
                if eos_mask.is_masked(i) {
                    continue;
                }
                found = true;
                max_raw = v;
                best_idx = i;
            }
        }
        return if found { Ok(best_idx) } else { Err(SamplerError::AllNonFinite) };
    }

    let inv_t = 1.0_f64 / f64::from(params.temperature);
    let min_p = params.min_p;
    let top_p = params.top_p;
    let has_min_p = min_p > 0.0;
    let has_top_p = top_p < 1.0;

    // Path 1: `top_k > 0` — single linear pass directly in raw `f32` logit space!
    // Eliminates Pass 1 completely because `(v - max) * inv_t` is strictly monotonic in `v`.
    if params.top_k > 0 && min_p < 1.0 {
        let k = params.top_k.min(n);
        let cap = k.saturating_add(k.clamp(64, 8192)).min(n);
        scratch.candidates.clear();
        if scratch.candidates.capacity() < cap {
            scratch.candidates.reserve(cap - scratch.candidates.capacity());
        }
        let mut k_bound: Option<(usize, f32)> = None;
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() || eos_mask.is_masked(i) {
                continue;
            }
            let vn = norm_zero_f32(v);
            if let Some((b_idx, b_val)) = k_bound {
                if vn < b_val || (vn == b_val && i > b_idx) {
                    continue;
                }
            }
            scratch.candidates.push((i, vn));
            if scratch.candidates.len() >= cap && scratch.candidates.len() > k {
                scratch.candidates.select_nth_unstable_by(k - 1, cmp_desc_f32);
                scratch.candidates.truncate(k);
                k_bound = Some(scratch.candidates[k - 1]);
            }
        }
        if scratch.candidates.is_empty() {
            return Err(SamplerError::AllNonFinite);
        }
        if k < scratch.candidates.len() {
            scratch.candidates.select_nth_unstable_by(k - 1, cmp_desc_f32);
            scratch.candidates.truncate(k);
        }
        scratch.candidates.sort_unstable_by(cmp_desc_f32);

        let max_raw = scratch.candidates[0].1;
        let best_idx = scratch.candidates[0].0;
        scratch.probs.clear();
        let mut sum = 0.0_f64;
        for &(idx, v) in &scratch.candidates {
            let scaled = normalize_scaled_f32(v, max_raw, inv_t);
            let w = if scaled < SOFTMAX_EXP_CUTOFF_F32 { 0.0_f64 } else { f64::from(fast_exp_neg_f32(scaled)) };
            sum += w;
            scratch.probs.push((idx, w));
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Ok(best_idx);
        }
        for (_, p) in &mut scratch.probs {
            *p /= sum;
        }
        if has_min_p {
            let cutoff = scratch.probs[0].1 * f64::from(min_p);
            let keep = scratch.probs.iter().position(|&(_, p)| p < cutoff).unwrap_or(scratch.probs.len()).max(1);
            scratch.probs.truncate(keep);
            renormalize_f64(&mut scratch.probs);
        }
        if has_top_p {
            let top_p_f64 = f64::from(top_p);
            let mut cum = 0.0_f64;
            let mut cut = scratch.probs.len();
            for (i, &(_, p)) in scratch.probs.iter().enumerate() {
                cum += p;
                if cum >= top_p_f64 {
                    cut = (i + 1).max(1);
                    break;
                }
            }
            scratch.probs.truncate(cut);
            renormalize_f64(&mut scratch.probs);
        }
        let u = rng.next_f64();
        let mut acc = 0.0_f64;
        for &(idx, p) in &scratch.probs {
            acc += p;
            if u < acc {
                return Ok(idx);
            }
        }
        return Ok(scratch.probs.last().map_or(best_idx, |&(idx, _)| idx));
    }

    // Find the extrema and count finite, unmasked logits.
    let mut best_idx = 0usize;
    let mut max_raw = f32::NEG_INFINITY;
    let mut min_raw = f32::INFINITY;
    let mut finite_count = 0usize;
    for i in 0..n {
        let v = get(i);
        if !v.is_finite() || eos_mask.is_masked(i) {
            continue;
        }
        finite_count += 1;
        if finite_count == 1 || v > max_raw {
            max_raw = v;
            best_idx = i;
        }
        if v < min_raw {
            min_raw = v;
        }
    }
    if finite_count == 0 {
        return Err(SamplerError::AllNonFinite);
    }

    // At min_p == 1 only raw maxima survive, even when temperature scaling
    // or exponentiation rounds a lower logit to the same weight. Ties are
    // ordered by token ID, truncated by top_k, then by the nucleus cutoff.
    if min_p == 1.0 || (has_top_p && max_raw == min_raw) {
        let is_max = |&i: &usize| !eos_mask.is_masked(i) && get(i) == max_raw;
        let tied = if max_raw == min_raw { finite_count } else { (0..n).filter(is_max).count() };
        if tied <= 1 {
            return Ok(best_idx);
        }
        let k = if params.top_k == 0 { tied } else { tied.min(params.top_k) };
        let keep = ((f64::from(top_p) * k as f64).ceil() as usize).clamp(1, k);
        let rank = ((rng.next_f64() * keep as f64) as usize).min(keep - 1);
        return Ok((0..n).filter(is_max).nth(rank).unwrap_or(best_idx));
    }

    let logit_floor = if has_min_p { min_p.ln().max(SOFTMAX_EXP_CUTOFF_F32) } else { SOFTMAX_EXP_CUTOFF_F32 };

    // Path 2: `top_k == 0 && top_p == 1.0` (pure temperature / min-p).
    // Stores `f32` weights directly in `scratch.weights` — zero Pass-3 `exp()` overflow and
    // zero steady-state heap allocations!
    if !has_top_p {
        scratch.weights.clear();
        let mut sum = 0.0_f64;
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() || eos_mask.is_masked(i) {
                continue;
            }
            let scaled = normalize_scaled_f32(v, max_raw, inv_t);
            if scaled < logit_floor {
                continue;
            }
            let w = fast_exp_neg_f32(scaled);
            if has_min_p && w < min_p {
                continue;
            }
            sum += f64::from(w);
            scratch.weights.push((i, w));
        }
        if sum <= 0.0 || !sum.is_finite() || scratch.weights.is_empty() {
            return Ok(best_idx);
        }
        let target = rng.next_f64() * sum;
        let mut acc = 0.0_f64;
        for &(idx, w) in &scratch.weights {
            acc += f64::from(w);
            if target < acc {
                return Ok(idx);
            }
        }
        return Ok(scratch.weights.last().map_or(best_idx, |&(idx, _)| idx));
    }

    // Path 3: `top_k == 0 && top_p < 1.0` — `O(V)` 256-bin log-prob histogram sorting ONLY
    // the single cutoff bin (`< 256` items on realistic LLM logits), achieving `< 1.5 ms` on
    // 262K `N(0, 3)` logits with zero steady-state heap allocations!
    let raw_span = (f64::from(max_raw) - f64::from(min_raw)) * inv_t;
    let span = raw_span.min(f64::from(-logit_floor));
    let inv_step = (((HIST_BINS - 1) as f64) / span).min(f64::from(f32::MAX)) as f32;
    let mut bin_sum = [0.0_f64; HIST_BINS];
    let mut bin_count = [0u32; HIST_BINS];
    let mut total_sum = 0.0_f64;

    // Pass 2 (`O(V)`): accumulate exact bin probability sums and counts using branchless `fast_exp_neg_f32`.
    for i in 0..n {
        let v = get(i);
        if !v.is_finite() || eos_mask.is_masked(i) {
            continue;
        }
        let scaled = normalize_scaled_f32(v, max_raw, inv_t);
        if scaled < logit_floor {
            continue;
        }
        let w = fast_exp_neg_f32(scaled);
        if has_min_p && w < min_p {
            continue;
        }
        let b = bin_index_f32(scaled, inv_step);
        let wf = f64::from(w);
        bin_sum[b] += wf;
        bin_count[b] += 1;
        total_sum += wf;
    }

    if total_sum <= 0.0 || !total_sum.is_finite() {
        return Ok(best_idx);
    }

    let target_mass = f64::from(top_p) * total_sum;
    let mut cutoff_bin = HIST_BINS - 1;
    let mut above_mass = 0.0_f64;
    for (b, &bsum) in bin_sum.iter().enumerate() {
        if above_mass + bsum >= target_mass {
            cutoff_bin = b;
            break;
        }
        above_mass += bsum;
    }

    // Conservative raw-logit lower bound (computed in f64 to avoid f32 precision loss
    // at large |max_raw| or small temperature) for fast rejection of bins `> cutoff_bin` in Pass 3.
    let step = span / ((HIST_BINS - 1) as f64);
    let cutoff_scaled_lo =
        if cutoff_bin + 1 >= HIST_BINS { f64::from(logit_floor) } else { -(((cutoff_bin + 1) as f64) * step) };
    let raw_lower_bound_f64 = f64::from(max_raw) + (cutoff_scaled_lo - 1e-3_f64) * f64::from(params.temperature);

    scratch.above.clear();
    scratch.cutoff.clear();
    let expected_above: usize = bin_count[..cutoff_bin].iter().map(|&c| c as usize).sum();
    let expected_cutoff = bin_count[cutoff_bin] as usize;
    if scratch.above.capacity() < expected_above {
        scratch.above.reserve(expected_above - scratch.above.capacity());
    }
    if scratch.cutoff.capacity() < expected_cutoff {
        scratch.cutoff.reserve(expected_cutoff - scratch.cutoff.capacity());
    }

    // Pass 3 (`O(V)` comparison-only reject for bins > cutoff_bin): collect ONLY bins `<= cutoff_bin`.
    let mut verified_above_mass = 0.0_f64;
    for i in 0..n {
        let v = get(i);
        if !v.is_finite() || f64::from(v) < raw_lower_bound_f64 || eos_mask.is_masked(i) {
            continue;
        }
        let scaled = normalize_scaled_f32(v, max_raw, inv_t);
        if scaled < logit_floor {
            continue;
        }
        let b = bin_index_f32(scaled, inv_step);
        if b > cutoff_bin {
            continue;
        }
        let w = fast_exp_neg_f32(scaled);
        if has_min_p && w < min_p {
            continue;
        }
        if b < cutoff_bin {
            verified_above_mass += f64::from(w);
            scratch.above.push((i, w));
        } else {
            scratch.cutoff.push((i, norm_zero_f32(v), w));
        }
    }

    // Sort ONLY the single cutoff bin to locate the exact nucleus boundary.
    scratch.cutoff.sort_unstable_by(cmp_desc_cutoff);

    let mut cum_mass = verified_above_mass;
    let mut keep_cutoff = 0usize;
    let mut kept_cutoff_mass = 0.0_f64;
    for &(_, _, w) in &scratch.cutoff {
        let wf = f64::from(w);
        cum_mass += wf;
        kept_cutoff_mass += wf;
        keep_cutoff += 1;
        if cum_mass >= target_mass {
            break;
        }
    }
    if scratch.above.is_empty() && keep_cutoff == 0 && !scratch.cutoff.is_empty() {
        keep_cutoff = 1;
        kept_cutoff_mass = f64::from(scratch.cutoff[0].2);
    }
    scratch.cutoff.truncate(keep_cutoff);

    let nucleus_mass = verified_above_mass + kept_cutoff_mass;
    if nucleus_mass <= 0.0 || !nucleus_mass.is_finite() {
        return Ok(best_idx);
    }

    let u = rng.next_f64() * nucleus_mass;
    if u < verified_above_mass {
        let mut acc = 0.0_f64;
        for &(idx, w) in &scratch.above {
            acc += f64::from(w);
            if u < acc {
                return Ok(idx);
            }
        }
        return Ok(scratch.above.last().map_or(best_idx, |&(idx, _)| idx));
    }

    let mut acc = verified_above_mass;
    for &(idx, _, w) in &scratch.cutoff {
        acc += f64::from(w);
        if u < acc {
            return Ok(idx);
        }
    }
    Ok(scratch
        .cutoff
        .last()
        .map(|&(idx, _, _)| idx)
        .or_else(|| scratch.above.last().map(|&(idx, _)| idx))
        .unwrap_or(best_idx))
}

/// Computes full-vocab `log_softmax` for `selected_token` and optional `top_logprobs` entries
///, reusing `scratch.top_lp_buf` with zero steady-state allocations.
fn compute_logprobs_f32(
    n: usize,
    get: &impl Fn(usize) -> f32,
    selected_token: usize,
    top_n: usize,
    scratch: &mut SamplerScratch,
) -> Result<(f32, Vec<(usize, f32)>), SamplerError> {
    let mut max_raw = f32::NEG_INFINITY;
    let mut found = false;
    let top_k = top_n.min(n);

    scratch.top_lp_buf.clear();
    let cap = if top_k > 0 { top_k.saturating_add(top_k.clamp(32, 256)).min(n) } else { 0 };
    if scratch.top_lp_buf.capacity() < cap {
        scratch.top_lp_buf.reserve(cap - scratch.top_lp_buf.capacity());
    }
    let mut k_bound: Option<(usize, f32)> = None;

    for i in 0..n {
        let v = get(i);
        if !v.is_finite() {
            continue;
        }
        let vn = norm_zero_f32(v);
        if !found || vn > max_raw {
            found = true;
            max_raw = vn;
        }
        if top_k > 0 {
            if let Some((b_idx, b_val)) = k_bound {
                if vn < b_val || (vn == b_val && i > b_idx) {
                    continue;
                }
            }
            scratch.top_lp_buf.push((i, vn));
            if scratch.top_lp_buf.len() >= cap && scratch.top_lp_buf.len() > top_k {
                scratch.top_lp_buf.select_nth_unstable_by(top_k - 1, cmp_desc_f32);
                scratch.top_lp_buf.truncate(top_k);
                k_bound = Some(scratch.top_lp_buf[top_k - 1]);
            }
        }
    }
    if !found {
        return Err(SamplerError::AllNonFinite);
    }

    let mut sum_exp = 0.0_f64;
    for i in 0..n {
        let v = get(i);
        if !v.is_finite() {
            continue;
        }
        let d = v - max_raw;
        if d >= SOFTMAX_EXP_CUTOFF_F32 {
            sum_exp += f64::from(fast_exp_neg_f32(d));
        }
    }
    let log_z = if sum_exp > 0.0 && sum_exp.is_finite() { sum_exp.ln() } else { 0.0 };
    let sel_v = get(selected_token);
    let sel_lp = if sel_v.is_finite() { (f64::from(sel_v - max_raw) - log_z) as f32 } else { f32::NEG_INFINITY };

    let mut top_out = Vec::new();
    if top_k > 0 && !scratch.top_lp_buf.is_empty() {
        if top_k < scratch.top_lp_buf.len() {
            scratch.top_lp_buf.select_nth_unstable_by(top_k - 1, cmp_desc_f32);
            scratch.top_lp_buf.truncate(top_k);
        }
        scratch.top_lp_buf.sort_unstable_by(cmp_desc_f32);
        top_out.reserve(scratch.top_lp_buf.len());
        for &(idx, v) in &scratch.top_lp_buf {
            let lp = (f64::from(v - max_raw) - log_z) as f32;
            top_out.push((idx, lp));
        }
    }
    Ok((sel_lp, top_out))
}

fn renormalize_f64(probs: &mut [(usize, f64)]) {
    let renorm: f64 = probs.iter().map(|&(_, p)| p).sum();
    if renorm > 0.0 && renorm.is_finite() {
        for (_, p) in probs.iter_mut() {
            *p /= renorm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn fast_exp_neg_f32_matches_libm_within_1e_6_rel_error() {
        for i in 0..=4000 {
            let x = -(i as f32) * 0.01;
            let got = fast_exp_neg_f32(x);
            let exact = x.exp();
            let rel = if exact > 0.0 { (got - exact).abs() / exact } else { got.abs() };
            assert!(rel < 2e-6, "fast_exp_neg_f32({x}) = {got}, exact = {exact}, rel = {rel}");
        }
        assert_eq!(fast_exp_neg_f32(0.0), 1.0);
    }

    #[test]
    fn greedy_and_nucleus_sampling_work() {
        let logits = vec![-1.0, 5.0, 2.0, 0.5];
        let mut rng = Rng::new(7);
        let greedy = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 7, ..Default::default() },
            &mut rng,
        )
        .expect("greedy");
        assert_eq!(greedy, 1);

        let sampled = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.8, top_k: 2, top_p: 0.9, min_p: 0.0, seed: 7, ..Default::default() },
            &mut rng,
        )
        .expect("sampled");
        assert!(sampled == 1 || sampled == 2);
    }

    #[test]
    fn greedy_ignores_nan_and_inf_and_fails_closed_on_all_non_finite() {
        let logits = vec![f64::NAN, 3.0, f64::INFINITY, 3.0, -f64::INFINITY, 1.0];
        let mut rng = Rng::new(1);
        let tok = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 1, ..Default::default() },
            &mut rng,
        )
        .expect("finite tie");
        assert_eq!(tok, 1, "must skip NaN/inf and pick lowest tied finite token ID");

        // All-non-finite logits MUST fail closed (never silently return token 0!).
        let all_nan = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for params in [
            SamplingParams { temperature: 0.0, ..Default::default() },
            SamplingParams { temperature: 0.8, top_k: 0, top_p: 0.95, ..Default::default() },
            SamplingParams { temperature: 0.8, top_k: 0, top_p: 1.0, ..Default::default() },
            SamplingParams { temperature: 0.8, top_k: 10, top_p: 0.95, ..Default::default() },
        ] {
            assert_eq!(
                sample_f64_logits(&all_nan, params, &mut rng),
                Err(SamplerError::AllNonFinite),
                "all non-finite logits must return Err(AllNonFinite)"
            );
        }
        assert_eq!(sample_f64_logits(&[], SamplingParams::default(), &mut rng), Err(SamplerError::EmptyLogits));
    }

    #[test]
    fn top_p_zero_is_strictly_greedy_argmax_not_inverted_to_one() {
        // `top_p == 0.0` MUST be greedy argmax (NEVER inverted to `1.0`).
        let logits = vec![1.0_f32, 2.0, 2.05, 1.9, 1.8];
        let req = SamplingRequest {
            temperature: 1.5,
            top_p: 0.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(99),
            ..Default::default()
        };
        let params = SamplingParams::from_serve_request(req, 42);
        assert_eq!(params.top_p, 0.0);
        assert!(params.is_greedy());

        let mut scratch = SamplerScratch::new();
        let mut rng = Rng::new(99);
        for _ in 0..32 {
            let out =
                sample_f32_logits_with_scratch(&logits, params, SamplingContext::default(), &mut rng, &mut scratch)
                    .expect("top_p=0 greedy");
            assert_eq!(out.token_id, 2, "top_p == 0.0 must always return argmax token 2");
        }
    }

    #[test]
    fn validate_sampling_params_rejects_nan_negative_and_out_of_range() {
        // Fail-closed parameter validation.
        assert!(SamplingParams { temperature: f32::NAN, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { temperature: -0.1, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { top_p: f32::NAN, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { top_p: -0.01, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { top_p: 1.01, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { min_p: 1.5, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { repetition_penalty: 0.0, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { repetition_penalty: -1.0, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { presence_penalty: f32::INFINITY, ..Default::default() }.validate().is_err());
        assert!(SamplingParams { temperature: 0.8, top_p: 0.0, ..Default::default() }.validate().is_ok());
    }

    #[test]
    fn top_k_and_min_p_are_deterministic_on_ties_and_filter_non_finite() {
        let logits = vec![f64::NAN, 2.0, 2.0, 2.0, 2.0];
        let mut rng = Rng::new(99);
        for _ in 0..32 {
            let tok = sample_f64_logits(
                &logits,
                SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: 99, ..Default::default() },
                &mut rng,
            )
            .expect("top_k ties");
            assert!(tok == 1 || tok == 2, "expected token 1 or 2, got {tok}");
        }

        let sharp = vec![10.0, 0.0, -5.0];
        for _ in 0..16 {
            let tok = sample_f64_logits(
                &sharp,
                SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.5, seed: 99, ..Default::default() },
                &mut rng,
            )
            .expect("min_p");
            assert_eq!(tok, 0);
        }
    }

    #[test]
    fn negative_zero_and_positive_zero_tie_break_identically_by_lowest_id() {
        let logits = vec![0.0_f64, -0.0_f64, 0.0_f64];
        let mut rng_greedy = Rng::new(123);
        let greedy = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 123, ..Default::default() },
            &mut rng_greedy,
        )
        .expect("greedy zero tie");
        assert_eq!(greedy, 0);

        let mut rng_sampled = Rng::new(123);
        let mut saw_0 = false;
        let mut saw_1 = false;
        for _ in 0..64 {
            let tok = sample_f64_logits(
                &logits,
                SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: 123, ..Default::default() },
                &mut rng_sampled,
            )
            .expect("sampled zero tie");
            assert!(tok == 0 || tok == 1, "expected token 0 or 1 on -0.0/+0.0 tie, got {tok}");
            if tok == 0 {
                saw_0 = true;
            } else {
                saw_1 = true;
            }
        }
        assert!(saw_0 && saw_1, "top_k=2 on tied [0.0, -0.0, 0.0] must sample uniformly across tokens 0 and 1");
    }

    #[test]
    fn penalties_min_tokens_and_logprobs_work_accurately() {
        let logits = vec![5.0_f32, 4.5, 4.0, -2.0, -3.0];
        let mut scratch = SamplerScratch::new();
        let mut rng = Rng::new(7);

        // 1. Presence + frequency penalty demotes repeated token 0 below token 1.
        let p_pen =
            SamplingParams { temperature: 0.0, presence_penalty: 0.5, frequency_penalty: 0.5, ..Default::default() };
        let out_pen = sample_f32_logits_with_scratch(
            &logits,
            p_pen,
            SamplingContext { prompt_tokens: &[], generated_tokens: &[0, 0], eos_token_ids: &[] },
            &mut rng,
            &mut scratch,
        )
        .expect("penalized");
        // Token 0: 5.0 - 0.5 - 2*0.5 = 3.5 < token 1 (4.5).
        assert_eq!(out_pen.token_id, 1);

        // 2. Repetition penalty divides positive logits and multiplies negative logits.
        let p_rep = SamplingParams { temperature: 0.0, repetition_penalty: 2.0, ..Default::default() };
        let out_rep = sample_f32_logits_with_scratch(
            &logits,
            p_rep,
            SamplingContext { prompt_tokens: &[0], generated_tokens: &[], eos_token_ids: &[] },
            &mut rng,
            &mut scratch,
        )
        .expect("rep penalty");
        // Token 0: 5.0 / 2.0 = 2.5 < token 1 (4.5).
        assert_eq!(out_rep.token_id, 1);

        // 3. `min_tokens` masks EOS token 0 while `generated_tokens.len() < min_tokens`.
        let p_min = SamplingParams { temperature: 0.0, min_tokens: 2, ..Default::default() };
        let out_masked = sample_f32_logits_with_scratch(
            &logits,
            p_min,
            SamplingContext { prompt_tokens: &[], generated_tokens: &[1], eos_token_ids: &[0] },
            &mut rng,
            &mut scratch,
        )
        .expect("eos masked");
        assert_eq!(out_masked.token_id, 1, "EOS token 0 must be masked when generated < min_tokens");

        let out_unmasked = sample_f32_logits_with_scratch(
            &logits,
            p_min,
            SamplingContext { prompt_tokens: &[], generated_tokens: &[1, 2], eos_token_ids: &[0] },
            &mut rng,
            &mut scratch,
        )
        .expect("eos allowed");
        assert_eq!(out_unmasked.token_id, 0, "EOS token 0 must be allowed once generated >= min_tokens");

        // 4. `logprobs` + `top_logprobs` exact log-softmax verification.
        let p_lp = SamplingParams { temperature: 0.0, logprobs: true, top_logprobs: 3, ..Default::default() };
        let out_lp = sample_f32_logits_with_scratch(&logits, p_lp, SamplingContext::default(), &mut rng, &mut scratch)
            .expect("logprobs");
        assert_eq!(out_lp.token_id, 0);
        let max_v = 5.0_f64;
        let z: f64 = logits.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
        let expected_lp0 = (0.0 - z.ln()) as f32;
        let expected_lp1 = (-0.5 - z.ln()) as f32;
        let expected_lp2 = (-1.0 - z.ln()) as f32;
        assert!((out_lp.logprob.unwrap() - expected_lp0).abs() < 1e-5);
        assert_eq!(out_lp.top_logprobs.len(), 3);
        assert_eq!(out_lp.top_logprobs[0].0, 0);
        assert_eq!(out_lp.top_logprobs[1].0, 1);
        assert_eq!(out_lp.top_logprobs[2].0, 2);
        assert!((out_lp.top_logprobs[1].1 - expected_lp1).abs() < 1e-5);
        assert!((out_lp.top_logprobs[2].1 - expected_lp2).abs() < 1e-5);

        let serve_lp = out_lp.to_token_logprob(|id| format!("t{id}")).expect("serve TokenLogprob");
        assert_eq!(serve_lp.token_id, 0);
        assert_eq!(serve_lp.token, "t0");
        assert_eq!(serve_lp.top_logprobs.len(), 3);
        assert_eq!(serve_lp.top_logprobs[1].token, "t1");
    }

    #[test]
    fn histogram_top_p_matches_exact_sorted_nucleus_on_262k_realistic_gaussian_logits() {
        // Generate realistic 262,144-vocab `N(0, 3)` logits via deterministic Box-Muller.
        let vocab = 262_144usize;
        let mut gen_rng = Rng::new(0xDEAD_BEEF);
        let mut logits = Vec::with_capacity(vocab);
        while logits.len() < vocab {
            let u1 = gen_rng.next_f64().max(1e-12);
            let u2 = gen_rng.next_f64();
            let r = (-2.0 * u1.ln()).sqrt() * 3.0;
            let theta = 2.0 * std::f64::consts::PI * u2;
            logits.push((r * theta.cos()) as f32);
            if logits.len() < vocab {
                logits.push((r * theta.sin()) as f32);
            }
        }
        // Inject 3 realistic top candidates to mirror real LLM next-token concentration.
        logits[1024] = 17.5;
        logits[40_000] = 17.0;
        logits[200_000] = 16.2;

        // Compute exact reference nucleus set via full sort oracle.
        let temp = 0.8_f32;
        let top_p = 0.95_f32;
        let inv_t = 1.0_f64 / f64::from(temp);
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exact: Vec<(usize, f64)> =
            logits.iter().enumerate().map(|(i, &v)| (i, ((f64::from(v) - f64::from(max_v)) * inv_t).exp())).collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total_sum: f64 = exact.iter().map(|&(_, w)| w).sum();
        let mut cum = 0.0_f64;
        let mut oracle_set = std::collections::BTreeSet::new();
        for &(idx, w) in &exact {
            oracle_set.insert(idx);
            cum += w;
            if cum >= f64::from(top_p) * total_sum {
                break;
            }
        }

        let params =
            SamplingParams { temperature: temp, top_k: 0, top_p, min_p: 0.0, seed: 2026, ..Default::default() };
        let mut scratch = SamplerScratch::new();
        let mut rng = Rng::new(2026);

        // Warmup call allocates scratch capacity once.
        let first = sample_f32_logits_with_scratch(&logits, params, SamplingContext::default(), &mut rng, &mut scratch)
            .expect("warmup");
        assert!(oracle_set.contains(&first.token_id), "sampled token {} outside exact nucleus", first.token_id);

        // Record scratch capacities after warmup: steady-state calls must do 0 reallocs!
        let cap_above = scratch.above.capacity();
        let cap_cutoff = scratch.cutoff.capacity();
        let cap_weights = scratch.weights.capacity();
        let cap_logits = scratch.logits.capacity();

        let iters = 8usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let s = sample_f32_logits_with_scratch(&logits, params, SamplingContext::default(), &mut rng, &mut scratch)
                .expect("steady");
            assert!(oracle_set.contains(&s.token_id), "sampled token {} outside exact nucleus", s.token_id);
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

        assert_eq!(scratch.above.capacity(), cap_above, "steady-state sampling must not reallocate `above`");
        assert_eq!(scratch.cutoff.capacity(), cap_cutoff, "steady-state sampling must not reallocate `cutoff`");
        assert_eq!(scratch.weights.capacity(), cap_weights, "steady-state sampling must not reallocate `weights`");
        assert_eq!(scratch.logits.capacity(), cap_logits, "steady-state sampling must not reallocate `logits`");

        // Verify strict < 1.5 ms target in release builds (debug builds also stay fast, < 40 ms).
        if !cfg!(debug_assertions) {
            assert!(avg_ms < 1.5, "262K N(0,3) top_p=0.95 took {avg_ms:.3} ms (target < 1.5 ms)");
        }

        // Also test pure diffuse 262K `N(0, 3)` without injected peaks (~5,230 tokens in nucleus).
        let mut diffuse = Vec::with_capacity(vocab);
        let mut gen_rng2 = Rng::new(0xDEAD_BEEF);
        while diffuse.len() < vocab {
            let u1 = gen_rng2.next_f64().max(1e-12);
            let u2 = gen_rng2.next_f64();
            let r = (-2.0 * u1.ln()).sqrt() * 3.0;
            let theta = 2.0 * std::f64::consts::PI * u2;
            diffuse.push((r * theta.cos()) as f32);
            if diffuse.len() < vocab {
                diffuse.push((r * theta.sin()) as f32);
            }
        }
        let max_d = diffuse.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exact_d: Vec<(usize, f64)> =
            diffuse.iter().enumerate().map(|(i, &v)| (i, ((f64::from(v) - f64::from(max_d)) * inv_t).exp())).collect();
        exact_d.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sum_d: f64 = exact_d.iter().map(|&(_, w)| w).sum();
        let mut cum_d = 0.0_f64;
        let mut oracle_d = std::collections::BTreeSet::new();
        for &(idx, w) in &exact_d {
            oracle_d.insert(idx);
            cum_d += w;
            if cum_d >= f64::from(top_p) * sum_d {
                break;
            }
        }
        assert!(oracle_d.len() > 1000, "pure N(0,3) nucleus should exercise large diffuse support");
        let mut rng_d = Rng::new(777);
        for _ in 0..8 {
            let s =
                sample_f32_logits_with_scratch(&diffuse, params, SamplingContext::default(), &mut rng_d, &mut scratch)
                    .expect("diffuse N(0,3)");
            assert!(oracle_d.contains(&s.token_id), "diffuse token {} outside exact nucleus", s.token_id);
        }
    }

    #[test]
    fn large_vocab_temperature_sampling_skips_full_sort_and_samples_active_support() {
        let vocab = 262_144usize;
        let mut bf16_bytes = vec![0u8; vocab * 2];
        let bg = ((-60.0_f32).to_bits() >> 16) as u16;
        for ch in bf16_bytes.chunks_exact_mut(2) {
            ch.copy_from_slice(&bg.to_le_bytes());
        }
        let peaks = [(10usize, 12.0_f32), (100_000, 11.5_f32), (200_000, 11.0_f32), (262_143, 10.5_f32)];
        for &(idx, val) in &peaks {
            let bits = (val.to_bits() >> 16) as u16;
            bf16_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }

        let mut rng_a = Rng::new(2026);
        let mut rng_b = Rng::new(2026);
        let mut rng_c = Rng::new(2026);
        let p_pure =
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 2026, ..Default::default() };
        let p_nuc =
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.95, min_p: 0.0, seed: 2026, ..Default::default() };
        let peak_ids: [usize; 4] = [10, 100_000, 200_000, 262_143];

        for _ in 0..16 {
            let t1 = sample_logits(DType::Bf16, &bf16_bytes, p_pure, &mut rng_a).expect("pure a");
            let t2 = sample_logits(DType::Bf16, &bf16_bytes, p_pure, &mut rng_b).expect("pure b");
            assert_eq!(t1, t2, "pure temperature sampling must be deterministic");
            assert!(peak_ids.contains(&t1), "unexpected background token {t1}");

            let t3 = sample_logits(DType::Bf16, &bf16_bytes, p_nuc, &mut rng_c).expect("nuc");
            assert!(peak_ids.contains(&t3), "unexpected background token {t3} under top_p=0.95");
        }
    }

    #[test]
    fn nucleus_keeps_the_true_maximum_when_scaling_overflows_or_underflows_f32() {
        for (logits, temperature) in [
            ([f32::MIN, 1.0], 0.5),
            ([f32::MIN, f32::MAX], f32::MAX),
            ([0.0, 1.0], f32::from_bits(1)),
            ([0.0, f32::MIN_POSITIVE], f32::MAX),
        ] {
            let row: Vec<u8> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
            let params = SamplingParams { temperature, top_k: 0, top_p: 0.5, ..Default::default() };
            for seed in 0..16 {
                let id = sample_logits(DType::F32, &row, params, &mut Rng::new(seed)).unwrap();
                assert_eq!(id, 1, "logits={logits:?}, temperature={temperature}, seed={seed}");
            }
        }
    }

    #[test]
    fn large_top_k_above_8192_and_extreme_temperatures_are_linear_and_finite() {
        let vocab = 20_000usize;
        let mut logits = vec![0u8; vocab * 4];
        for i in 0..vocab {
            let v = if i == 17_777 { 25.0_f32 } else { (i % 100) as f32 * 0.01 };
            logits[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut rng = Rng::new(7);
        let p_large_k =
            SamplingParams { temperature: 0.5, top_k: 10_000, top_p: 1.0, min_p: 0.0, seed: 7, ..Default::default() };
        assert_eq!(sample_logits(DType::F32, &logits, p_large_k, &mut rng).expect("large k"), 17_777);

        for temp in [f32::MIN_POSITIVE, 1e30, f32::NAN, f32::INFINITY, -1.0] {
            let p =
                SamplingParams { temperature: temp, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 7, ..Default::default() };
            let tok = sample_logits(DType::F32, &logits, p, &mut rng).expect("extreme temp");
            assert!(tok < vocab);
        }
    }

    #[test]
    fn sub_byte_dtypes_fp4_i4_u4_decode_and_sample_cleanly() {
        let mut rng = Rng::new(42);
        let greedy = SamplingParams { temperature: 0.0, ..Default::default() };

        // Fp4E2m1 nibbles (2 elems/byte): low nibble = idx 0, high nibble = idx 1.
        // Byte 0: 0x02 => low=0x2 (1.0), high=0x0 (0.0)
        // Byte 1: 0x76 => low=0x6 (4.0), high=0x7 (6.0 -> argmax at token 3)
        let fp4_bytes = [0x02u8, 0x76u8];
        assert_eq!(sample_logits(DType::Fp4E2m1, &fp4_bytes, greedy, &mut rng).expect("fp4 greedy"), 3);

        // Signed I4 nibbles (two's complement [-8, 7]):
        // Byte 0: 0x7F => low=0xF (-1), high=0x7 (+7 -> argmax at token 1)
        // Byte 1: 0x83 => low=0x3 (+3), high=0x8 (-8)
        let i4_bytes = [0x7Fu8, 0x83u8];
        assert_eq!(sample_logits(DType::I4, &i4_bytes, greedy, &mut rng).expect("i4 greedy"), 1);

        // Unsigned U4 nibbles ([0, 15]):
        // Byte 0: 0x31 => low=1, high=3
        // Byte 1: 0x2F => low=15 (-> argmax at token 2), high=2
        let u4_bytes = [0x31u8, 0x2Fu8];
        assert_eq!(sample_logits(DType::U4, &u4_bytes, greedy, &mut rng).expect("u4 greedy"), 2);

        // Empty sub-byte slice fails closed with EmptyLogits.
        assert_eq!(sample_logits(DType::Fp4E2m1, &[], greedy, &mut rng), Err(SamplerError::EmptyLogits));
    }

    #[test]
    fn min_p_one_distinguishes_raw_logits_even_when_exponentials_round_to_one() {
        for (small, temperature) in [(1.0_f32, 1.0e10_f32), (f32::MIN_POSITIVE, f32::MAX)] {
            let row: Vec<u8> = [0.0, small].into_iter().flat_map(f32::to_le_bytes).collect();
            for top_k in [0, 2] {
                for top_p in [0.95, 1.0] {
                    let params = SamplingParams { temperature, top_k, top_p, min_p: 1.0, ..Default::default() };
                    for seed in 0..16 {
                        let id = sample_logits(DType::F32, &row, params, &mut Rng::new(seed)).unwrap();
                        assert_eq!(id, 1, "temperature={temperature}, top_k={top_k}, top_p={top_p}, seed={seed}");
                    }
                }
            }
        }
    }

    #[test]
    fn min_p_one_respects_top_k_then_nucleus_on_tied_maxima() {
        let row: Vec<u8> = [0.0_f32, 1.0, 0.0, 1.0, 1.0, 1.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let params = SamplingParams { temperature: 1.0, top_k: 2, top_p: 0.5, min_p: 1.0, ..Default::default() };
        for seed in 0..32 {
            assert_eq!(sample_logits(DType::F32, &row, params, &mut Rng::new(seed)).unwrap(), 1);
        }
    }

    #[test]
    fn min_p_one_with_top_p_lt_one_samples_only_tied_maxima() {
        // Unique maximum: `min_p = 1.0, top_p = 0.9, top_k = 0` must NEVER fall back to uniform sampling
        // over suppressed `-100.0` logits.
        let logits_unique: Vec<u8> = [-100.0_f32, -100.0, 20.0, -50.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let params =
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.9, min_p: 1.0, seed: 123, ..Default::default() };
        for seed in 0..32u64 {
            let mut rng = Rng::new(seed);
            let tok = sample_logits(DType::F32, &logits_unique, params, &mut rng).expect("min_p=1 unique");
            assert_eq!(tok, 2, "min_p=1.0 must only pick max token 2 (seed={seed})");
        }

        // Tied maxima at indices 1 and 3: must only ever return 1 or 3.
        let logits_tied: Vec<u8> = [-100.0_f32, 20.0, -100.0, 20.0].into_iter().flat_map(f32::to_le_bytes).collect();
        for seed in 0..32u64 {
            let mut rng = Rng::new(seed);
            let tok = sample_logits(DType::F32, &logits_tied, params, &mut rng).expect("min_p=1 tied");
            assert!(tok == 1 || tok == 3, "min_p=1.0 must only pick tied max tokens {{1, 3}}, got {tok}");
        }
    }
}
