//! Lightweight deterministic token sampler (greedy, temperature, top-k, min-p, top-p / nucleus).

use kern_edge_manifest::DType;
use kern_edge_serve::SamplingRequest;
use kern_edge_test::{bf16_to_f32, decode_to_f64, f16_to_f32};

/// Sampling configuration for `kern-edge run` and `kern-edge serve`.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 42 }
    }
}

impl SamplingParams {
    /// Converts a serving [`SamplingRequest`] into runtime [`SamplingParams`].
    pub fn from_serve_request(req: SamplingRequest, default_seed: u64) -> Self {
        let temperature = if req.temperature.is_finite() { req.temperature.max(0.0) } else { 0.0 };
        let top_k = if req.top_k > 0 { req.top_k as usize } else { 0 };
        let top_p = if req.top_p.is_finite() && req.top_p > 0.0 { req.top_p.clamp(0.0, 1.0) } else { 1.0 };
        let min_p = if req.min_p.is_finite() && req.min_p > 0.0 { req.min_p.clamp(0.0, 1.0) } else { 0.0 };
        let seed = req.seed.map(|s| s as u64).unwrap_or(default_seed);
        Self { temperature, top_k, top_p, min_p, seed }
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
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exp cutoff (`exp(-40.0) ~= 4.2e-18 < 0.5 * f64::EPSILON`) below which scaled logits
/// contribute strictly zero relative to `exp(0.0) == 1.0` in IEEE-754 `f64` softmax.
const SOFTMAX_EXP_CUTOFF: f64 = -40.0;

#[inline]
fn cmp_desc_f64(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn normalize_scaled(v: f64, max_raw: f64, inv_t: f64) -> f64 {
    let scaled = (v - max_raw) * inv_t;
    if scaled == 0.0 {
        0.0
    } else {
        scaled
    }
}

/// Samples one token ID from raw little-endian logits bytes without full-vocab allocation on
/// common dtypes (`F32`, `Bf16`, `F16`).
pub fn sample_logits(dtype: DType, row_bytes: &[u8], params: SamplingParams, rng: &mut Rng) -> usize {
    match dtype {
        DType::F32 => {
            let n = row_bytes.len() / 4;
            sample_indexed_iter(
                n,
                |i| {
                    let off = i * 4;
                    f32::from_le_bytes([row_bytes[off], row_bytes[off + 1], row_bytes[off + 2], row_bytes[off + 3]])
                        as f64
                },
                params,
                rng,
            )
        }
        DType::Bf16 => {
            let n = row_bytes.len() / 2;
            sample_indexed_iter(
                n,
                |i| {
                    let off = i * 2;
                    bf16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]])) as f64
                },
                params,
                rng,
            )
        }
        DType::F16 => {
            let n = row_bytes.len() / 2;
            sample_indexed_iter(
                n,
                |i| {
                    let off = i * 2;
                    f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]])) as f64
                },
                params,
                rng,
            )
        }
        _ => {
            let vals = decode_to_f64(dtype, row_bytes);
            sample_f64_logits(&vals, params, rng)
        }
    }
}

/// Samples one token ID from `f64` logits with deterministic lowest-token-ID tie-breaking,
/// ignoring non-finite (`NaN` / `+/-inf`) entries.
pub fn sample_f64_logits(logits: &[f64], params: SamplingParams, rng: &mut Rng) -> usize {
    sample_indexed_iter(logits.len(), |i| logits[i], params, rng)
}

fn sample_indexed_iter(n: usize, get: impl Fn(usize) -> f64, params: SamplingParams, rng: &mut Rng) -> usize {
    if n == 0 {
        return 0;
    }

    // Pass 1 (zero heap allocation): find maximum finite logit and its lowest token ID.
    let mut best_idx = 0usize;
    let mut max_raw = f64::NEG_INFINITY;
    let mut found_finite = false;
    for i in 0..n {
        let v = get(i);
        if !v.is_finite() {
            continue;
        }
        if !found_finite || v > max_raw {
            found_finite = true;
            max_raw = v;
            best_idx = i;
        }
    }
    if !found_finite {
        return 0;
    }

    // Greedy argmax when temperature <= 0 (or non-finite) or top_k == 1.
    if !params.temperature.is_finite() || params.temperature <= 0.0 || params.top_k == 1 {
        return best_idx;
    }

    let inv_t = 1.0 / (params.temperature as f64);
    let min_p = if params.min_p.is_finite() { (params.min_p as f64).clamp(0.0, 1.0) } else { 0.0 };
    let top_p = if params.top_p.is_finite() { (params.top_p as f64).clamp(0.0, 1.0) } else { 1.0 };
    let has_min_p = min_p > 0.0;
    let has_top_p = top_p > 0.0 && top_p < 1.0;

    // Fast path A: pure temperature sampling (`top_k == 0`, no `min_p`, no `top_p`).
    // Avoids O(V log V) sort and full-vocab allocation completely: skips sub-epsilon tail
    // entries (`scaled < -40.0`) so typical LLM vocabularies evaluate `exp()` on only a tiny
    // active support while staying mathematically identical in `f64`.
    if params.top_k == 0 && !has_min_p && !has_top_p {
        let mut sum = 0.0_f64;
        let mut active: Vec<(usize, f64)> = Vec::with_capacity(256);
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() {
                continue;
            }
            let scaled = normalize_scaled(v, max_raw, inv_t);
            if scaled < SOFTMAX_EXP_CUTOFF {
                continue;
            }
            let w = scaled.exp();
            sum += w;
            if active.len() < 4096 {
                active.push((i, w));
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
            return best_idx;
        }
        let target = rng.next_f64() * sum;
        if active.len() < 4096 {
            let mut acc = 0.0_f64;
            for &(idx, w) in &active {
                acc += w;
                if target < acc {
                    return idx;
                }
            }
            return active.last().map_or(best_idx, |&(idx, _)| idx);
        }
        // Fallback streaming pass when active support >= 4096 (e.g. flat/uniform logits).
        let mut acc = 0.0_f64;
        let mut last_idx = best_idx;
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() {
                continue;
            }
            let scaled = normalize_scaled(v, max_raw, inv_t);
            if scaled < SOFTMAX_EXP_CUTOFF {
                continue;
            }
            last_idx = i;
            acc += scaled.exp();
            if target < acc {
                return i;
            }
        }
        return last_idx;
    }

    // Fast path B: bounded `top_k > 0` or `min_p` / `top_p` truncation.
    // Lower-bound cutoff in scaled logit space eliminates negligible tail entries before sorting:
    //   - `min_p` guarantees any token with `exp(scaled) < min_p` (`scaled < ln(min_p)`) is cut.
    //   - `SOFTMAX_EXP_CUTOFF` eliminates entries strictly below IEEE-754 `f64` epsilon of `exp(0)`.
    let logit_floor = if has_min_p { min_p.ln().max(SOFTMAX_EXP_CUTOFF) } else { SOFTMAX_EXP_CUTOFF };

    let mut indexed: Vec<(usize, f64)> = if params.top_k > 0 {
        let k = params.top_k.min(n);
        let cap = k.saturating_add(k.clamp(64, 8192)).min(n);
        let mut buf: Vec<(usize, f64)> = Vec::with_capacity(cap);
        // Running lower bound `(idx, min_scaled)` of the current top-k set once full.
        let mut k_bound: Option<(usize, f64)> = None;
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() {
                continue;
            }
            let scaled = normalize_scaled(v, max_raw, inv_t);
            if let Some((b_idx, b_val)) = k_bound {
                if scaled < b_val || (scaled == b_val && i > b_idx) {
                    continue;
                }
            }
            buf.push((i, scaled));
            if buf.len() >= cap && buf.len() > k {
                buf.select_nth_unstable_by(k - 1, cmp_desc_f64);
                buf.truncate(k);
                k_bound = Some(buf[k - 1]);
            }
        }
        if k < buf.len() {
            buf.select_nth_unstable_by(k - 1, cmp_desc_f64);
            buf.truncate(k);
        }
        buf
    } else {
        let mut buf: Vec<(usize, f64)> = Vec::with_capacity(256);
        for i in 0..n {
            let v = get(i);
            if !v.is_finite() {
                continue;
            }
            let scaled = normalize_scaled(v, max_raw, inv_t);
            if scaled >= logit_floor {
                buf.push((i, scaled));
            }
        }
        buf
    };

    if indexed.is_empty() {
        return best_idx;
    }

    indexed.sort_by(cmp_desc_f64);

    let max_v = indexed[0].1;
    let mut probs: Vec<(usize, f64)> = indexed.iter().map(|&(idx, v)| (idx, (v - max_v).exp())).collect();
    let sum: f64 = probs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs[0].0;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // Min-p truncation relative to top-1 probability (always retain at least 1 token).
    if has_min_p {
        let cutoff = probs[0].1 * min_p;
        let keep = probs.iter().position(|&(_, p)| p < cutoff).unwrap_or(probs.len()).max(1);
        probs.truncate(keep);
        renormalize(&mut probs);
    }

    // Top-p nucleus truncation (always retain at least 1 token).
    if has_top_p {
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cut = (i + 1).max(1);
                break;
            }
        }
        probs.truncate(cut);
        renormalize(&mut probs);
    }

    let u = rng.next_f64();
    let mut acc = 0.0;
    for &(idx, p) in &probs {
        acc += p;
        if u < acc {
            return idx;
        }
    }
    probs.last().map_or(best_idx, |&(idx, _)| idx)
}

fn renormalize(probs: &mut [(usize, f64)]) {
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

    #[test]
    fn greedy_and_nucleus_sampling_work() {
        let logits = vec![-1.0, 5.0, 2.0, 0.5];
        let mut rng = Rng::new(7);
        let greedy = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 7 },
            &mut rng,
        );
        assert_eq!(greedy, 1);

        let sampled = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.8, top_k: 2, top_p: 0.9, min_p: 0.0, seed: 7 },
            &mut rng,
        );
        assert!(sampled == 1 || sampled == 2);
    }

    #[test]
    fn greedy_ignores_nan_and_inf_and_breaks_ties_by_lowest_id() {
        let logits = vec![f64::NAN, 3.0, f64::INFINITY, 3.0, -f64::INFINITY, 1.0];
        let mut rng = Rng::new(1);
        let tok = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 1 },
            &mut rng,
        );
        assert_eq!(tok, 1, "must skip NaN/inf and pick lowest tied finite token ID");

        let all_nan = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        assert_eq!(sample_f64_logits(&all_nan, SamplingParams::default(), &mut rng), 0);
    }

    #[test]
    fn top_k_and_min_p_are_deterministic_on_ties_and_filter_non_finite() {
        // Equal finite logits across tokens 1, 2, 3, 4, plus NaN at 0.
        // With top_k = 2, lowest token IDs (1 and 2) must deterministically win the tie cut.
        let logits = vec![f64::NAN, 2.0, 2.0, 2.0, 2.0];
        let mut rng = Rng::new(99);
        for _ in 0..32 {
            let tok = sample_f64_logits(
                &logits,
                SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: 99 },
                &mut rng,
            );
            assert!(tok == 1 || tok == 2, "expected token 1 or 2, got {tok}");
        }

        // min_p = 0.5 with token 0 logit=10.0 vs token 1 logit=0.0 must keep only token 0.
        let sharp = vec![10.0, 0.0, -5.0];
        for _ in 0..16 {
            let tok = sample_f64_logits(
                &sharp,
                SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.5, seed: 99 },
                &mut rng,
            );
            assert_eq!(tok, 0);
        }
    }

    #[test]
    fn negative_zero_and_positive_zero_tie_break_identically_by_lowest_id() {
        // Without -0.0 -> +0.0 normalization, `(v - max_raw) * inv_t` yields `[+0.0, -0.0, +0.0]`
        // and `total_cmp` ranks token 2 ahead of token 1 under `top_k = 2`.
        let logits = vec![0.0_f64, -0.0_f64, 0.0_f64];
        let mut rng_greedy = Rng::new(123);
        let greedy = sample_f64_logits(
            &logits,
            SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 123 },
            &mut rng_greedy,
        );
        assert_eq!(greedy, 0);

        let mut rng_sampled = Rng::new(123);
        let mut saw_0 = false;
        let mut saw_1 = false;
        for _ in 0..64 {
            let tok = sample_f64_logits(
                &logits,
                SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: 123 },
                &mut rng_sampled,
            );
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
    fn large_vocab_temperature_sampling_skips_full_sort_and_samples_active_support() {
        // Large synthetic vocabulary (`262,144` bf16 logits) with 4 sharp active tokens and background noise.
        // Verifies both `top_k == 0, top_p == 1.0` (OpenAI `T=1.0` default) and `top_p == 0.95`
        // select exclusively from the active support deterministically.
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
        let p_pure = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 2026 };
        let p_nuc = SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.95, min_p: 0.0, seed: 2026 };
        let peak_ids: [usize; 4] = [10, 100_000, 200_000, 262_143];

        for _ in 0..16 {
            let t1 = sample_logits(DType::Bf16, &bf16_bytes, p_pure, &mut rng_a);
            let t2 = sample_logits(DType::Bf16, &bf16_bytes, p_pure, &mut rng_b);
            assert_eq!(t1, t2, "pure temperature sampling must be deterministic");
            assert!(peak_ids.contains(&t1), "unexpected background token {t1}");

            let t3 = sample_logits(DType::Bf16, &bf16_bytes, p_nuc, &mut rng_c);
            assert!(peak_ids.contains(&t3), "unexpected background token {t3} under top_p=0.95");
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
        // `top_k = 10_000 > 8192` must stay linear (no quadratic cap cliff) and pick the peak.
        let p_large_k = SamplingParams { temperature: 0.5, top_k: 10_000, top_p: 1.0, min_p: 0.0, seed: 7 };
        assert_eq!(sample_logits(DType::F32, &logits, p_large_k, &mut rng), 17_777);

        // Extreme temperatures (`MIN_POSITIVE`, `NaN`, `+inf`) must never panic or return OOB.
        for temp in [f32::MIN_POSITIVE, 1e30, f32::NAN, f32::INFINITY, -1.0] {
            let p = SamplingParams { temperature: temp, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 7 };
            let tok = sample_logits(DType::F32, &logits, p, &mut rng);
            assert!(tok < vocab);
        }
    }
}
