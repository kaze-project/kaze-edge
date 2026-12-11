//! Lightweight deterministic token sampler (greedy, temperature, top-k, min-p, top-p / nucleus).

use kern_edge_manifest::DType;
use kern_edge_serve::SamplingRequest;
use kern_edge_test::decode_to_f64;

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

/// Samples one token ID from raw little-endian logits bytes.
pub fn sample_logits(dtype: DType, row_bytes: &[u8], params: SamplingParams, rng: &mut Rng) -> usize {
    let vals = decode_to_f64(dtype, row_bytes);
    sample_f64_logits(&vals, params, rng)
}

/// Samples one token ID from `f64` logits with deterministic lowest-token-ID tie-breaking,
/// ignoring non-finite (`NaN` / `+/-inf`) entries.
pub fn sample_f64_logits(logits: &[f64], params: SamplingParams, rng: &mut Rng) -> usize {
    if logits.is_empty() {
        return 0;
    }

    // Greedy argmax when temperature <= 0 (or non-finite) or top_k == 1.
    // Ignores non-finite logits so `+NaN` / `+inf` are never selected over finite values,
    // and breaks ties deterministically by lowest token ID.
    if !params.temperature.is_finite() || params.temperature <= 0.0 || params.top_k == 1 {
        let mut best: Option<(usize, f64)> = None;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            match best {
                None => best = Some((i, v)),
                Some((best_i, best_v)) => {
                    if v > best_v || (v == best_v && i < best_i) {
                        best = Some((i, v));
                    }
                }
            }
        }
        return best.map_or(0, |(i, _)| i);
    }

    // Find maximum finite logit first so temperature scaling never overflows to +inf.
    let mut max_raw = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_raw {
            max_raw = v;
        }
    }
    if !max_raw.is_finite() {
        return 0;
    }

    let inv_t = 1.0 / (params.temperature as f64);
    let mut indexed: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| {
            let scaled = (v - max_raw) * inv_t;
            // Normalize -0.0 to +0.0 so `total_cmp` breaks -0.0/+0.0 ties strictly by lowest token ID
            // (matching greedy mode).
            let scaled = if scaled == 0.0 { 0.0 } else { scaled };
            (i, scaled)
        })
        .collect();
    if indexed.is_empty() {
        return 0;
    }

    // Deterministic descending value order with lowest token ID winning ties.
    let cmp_desc = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

    let k = if params.top_k == 0 { indexed.len() } else { params.top_k.min(indexed.len()) };
    if k < indexed.len() {
        indexed.select_nth_unstable_by(k - 1, cmp_desc);
        indexed.truncate(k);
    }
    indexed.sort_by(cmp_desc);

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
    let min_p = if params.min_p.is_finite() { (params.min_p as f64).clamp(0.0, 1.0) } else { 0.0 };
    if min_p > 0.0 {
        let cutoff = probs[0].1 * min_p;
        let keep = probs.iter().position(|&(_, p)| p < cutoff).unwrap_or(probs.len()).max(1);
        probs.truncate(keep);
        renormalize(&mut probs);
    }

    // Top-p nucleus truncation (always retain at least 1 token).
    let top_p = if params.top_p.is_finite() { (params.top_p as f64).clamp(0.0, 1.0) } else { 1.0 };
    if top_p > 0.0 && top_p < 1.0 {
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
    probs.last().map_or(0, |&(idx, _)| idx)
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
}
