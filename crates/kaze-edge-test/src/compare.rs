//! Element-wise tensor comparison metrics (cosine similarity, max/mean abs diff,
//! relative L2 error) and logits distribution comparison metrics (forward/reverse/symmetric
//! KL divergence, top-1 / top-5 / top-20 overlap, argmax rank).

use kaze_edge_manifest::DType;
use serde::{Deserialize, Serialize};

/// Element-wise numerical comparison metrics between a reference and candidate tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorMetrics {
    pub n_elems: usize,
    pub n_diff: usize,
    pub cosine_similarity: f64,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub rel_l2_error: f64,
    pub nan_only_one_side: usize,
    #[serde(default)]
    pub nan_both_sides: usize,
    #[serde(default)]
    pub inf_mismatch: usize,
    pub signed_zero: usize,
}

/// Distribution-level comparison metrics for one logits row (vocab size `V`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitsMetrics {
    pub vocab_size: usize,
    /// `KL(P_ref || P_cand)` in nats (`inf` if either side contains NaN, `+inf`, or mismatched `-inf`).
    pub kl_forward: f64,
    /// `KL(P_cand || P_ref)` in nats.
    pub kl_reverse: f64,
    /// Symmetric KL: `0.5 * (kl_forward + kl_reverse)` in nats.
    pub kl_symmetric: f64,
    pub argmax_ref: usize,
    pub argmax_cand: usize,
    pub top1_match: bool,
    pub top5_overlap: usize,
    pub top20_overlap: usize,
    /// 1-based rank of `argmax_ref` inside `cand`'s sorted logits.
    pub rank_of_ref_argmax_in_cand: usize,
    /// `ref_top1 - ref_top2` logit margin.
    pub margin_ref: f64,
    /// `cand_top1 - cand_top2` logit margin.
    pub margin_cand: f64,
    /// Logit regret of candidate's greedy choice under reference logits:
    /// `(a[argmax_ref] - a[argmax_cand]).max(0.0)` (`0.0` when `top1_match`).
    pub top1_regret: f64,
    /// Reference softmax probability at `argmax_ref`: `P_ref(argmax_ref)`.
    pub prob_ref_of_ref_argmax: f64,
    /// Reference softmax probability at `argmax_cand`: `P_ref(argmax_cand)`.
    pub prob_ref_of_cand_argmax: f64,
    pub cosine_similarity: f64,
    pub max_abs_diff: f64,
    pub nan_only_one_side: usize,
    #[serde(default)]
    pub nan_both_sides: usize,
    #[serde(default)]
    pub inf_mismatch: usize,
}

/// Converts a raw byte length into an exact logical element count for `dtype`,
/// returning `None` if `byte_len` is misaligned for a whole-byte dtype or the
/// resulting element count overflows `usize`.
#[inline]
pub(crate) fn checked_elems_from_bytes(dtype: DType, byte_len: usize) -> Option<usize> {
    if let Some(bw) = dtype.byte_width_if_whole() {
        let w = usize::try_from(bw).ok()?;
        if w == 0 || byte_len % w != 0 {
            return None;
        }
        Some(byte_len / w)
    } else {
        let bits = dtype.bits();
        if bits == 0 || 8 % bits != 0 {
            return None;
        }
        let elems_per_byte = usize::try_from(8 / bits).ok()?;
        byte_len.checked_mul(elems_per_byte)
    }
}

/// Converts a logical element count into exact packed storage bytes for `dtype`,
/// returning `None` if `elems` is not divisible by `dtype.packing_divisor()`
/// (e.g. odd element count for 4-bit dtypes) or the byte count overflows `usize`.
#[inline]
pub(crate) fn checked_bytes_for_elems_usize(dtype: DType, elems: usize) -> Option<usize> {
    let elems_u64 = u64::try_from(elems).ok()?;
    let bytes_u64 = dtype.checked_bytes_for_elems(elems_u64)?;
    usize::try_from(bytes_u64).ok()
}

/// Decodes a signed 4-bit two's-complement nibble (`nibble & 0x0f`) to `i8` in `[-8, 7]`.
#[inline]
pub fn i4_to_i8(nibble: u8) -> i8 {
    (((nibble & 0x0f) as i8) << 4) >> 4
}

/// Decodes an unsigned 4-bit nibble (`nibble & 0x0f`) to `u8` in `[0, 15]`.
#[inline]
pub fn u4_to_u8(nibble: u8) -> u8 {
    nibble & 0x0f
}

/// Decodes an integer byte buffer into exact `i128` values (lossless for all `DType::is_integer()`
/// types, including 4-bit packed `i4`/`u4` where low nibble = element `2i` and high nibble =
/// element `2i+1`, and `i64`/`u64` values beyond `f64`'s 53-bit mantissa). Returns `None` for
/// floating-point dtypes.
pub fn decode_int_to_i128(dtype: DType, bytes: &[u8]) -> Option<Vec<i128>> {
    if !dtype.is_integer() {
        return None;
    }
    if let Some(w) = dtype.byte_width_if_whole().map(|b| b as usize) {
        let mut out = Vec::with_capacity(bytes.len() / w);
        for chunk in bytes.chunks_exact(w) {
            let v = match dtype {
                DType::I8 => (chunk[0] as i8) as i128,
                DType::U8 => chunk[0] as i128,
                DType::I32 => i32::from_le_bytes(chunk.try_into().unwrap()) as i128,
                DType::U32 => u32::from_le_bytes(chunk.try_into().unwrap()) as i128,
                DType::I64 => i64::from_le_bytes(chunk.try_into().unwrap()) as i128,
                DType::U64 => u64::from_le_bytes(chunk.try_into().unwrap()) as i128,
                _ => return None,
            };
            out.push(v);
        }
        return Some(out);
    }
    let mut out = Vec::with_capacity(bytes.len().saturating_mul(2));
    match dtype {
        DType::I4 => {
            for &b in bytes {
                out.push(i4_to_i8(b) as i128);
                out.push(i4_to_i8(b >> 4) as i128);
            }
        }
        DType::U4 => {
            for &b in bytes {
                out.push(u4_to_u8(b) as i128);
                out.push(u4_to_u8(b >> 4) as i128);
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Decodes a raw little-endian tensor byte slice of `dtype` into `Vec<f64>`.
/// For 4-bit packed dtypes (`fp4e2m1`, `i4`, `u4`), each byte stores element `2i` in the
/// low nibble (`b & 0x0f`) and element `2i+1` in the high nibble (`(b >> 4) & 0x0f`).
pub fn decode_to_f64(dtype: DType, bytes: &[u8]) -> Vec<f64> {
    if let Some(w) = dtype.byte_width_if_whole().map(|b| b as usize) {
        let n = bytes.len() / w;
        let mut out = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(w) {
            let v = match dtype {
                DType::F32 => f32::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::Bf16 => bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())) as f64,
                DType::F16 => f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())) as f64,
                DType::Fp8E4m3 => fp8_e4m3_to_f32(chunk[0]) as f64,
                DType::Fp8E5m2 => fp8_e5m2_to_f32(chunk[0]) as f64,
                DType::Fp8E8m0 => fp8_e8m0_to_f32(chunk[0]) as f64,
                DType::I8 => (chunk[0] as i8) as f64,
                DType::U8 => chunk[0] as f64,
                DType::I32 => i32::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::U32 => u32::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::I64 => i64::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::U64 => u64::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::Fp4E2m1 | DType::I4 | DType::U4 => unreachable!("sub-byte dtype handled below"),
            };
            out.push(v);
        }
        return out;
    }
    let mut out = Vec::with_capacity(bytes.len().saturating_mul(2));
    match dtype {
        DType::Fp4E2m1 => {
            for &b in bytes {
                out.push(fp4_e2m1_to_f32(b) as f64);
                out.push(fp4_e2m1_to_f32(b >> 4) as f64);
            }
        }
        DType::I4 => {
            for &b in bytes {
                out.push(i4_to_i8(b) as f64);
                out.push(i4_to_i8(b >> 4) as f64);
            }
        }
        DType::U4 => {
            for &b in bytes {
                out.push(u4_to_u8(b) as f64);
                out.push(u4_to_u8(b >> 4) as f64);
            }
        }
        _ => unreachable!("whole-byte dtype handled above"),
    }
    out
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // Always emit canonical quiet NaN (`0x7fc0`) for any NaN input; never round a signaling
        // or high-payload NaN into infinity (`0x7f80`/`0xff80`) or `-0.0` (`0x8000`).
        return 0x7fc0;
    }
    // Round-to-nearest-even
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3ff;
        f32::from_bits(sign | (e << 23) | (f << 13))
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits(sign | (0xff << 23))
        } else {
            f32::from_bits(sign | (0xff << 23) | (frac << 13) | 0x400000)
        }
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (frac << 13))
    }
}

/// IEEE/OCP FP8 E4M3FN (`S=1, E=4, M=3`, bias=7, no inf, `0x7f`/`0xff` = NaN).
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0f) as i32;
    let mant = (bits & 0x07) as i32;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant as f32) * (2.0f32).powi(-9)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * (2.0f32).powi(exp - 7)
    }
}

/// IEEE FP8 E5M2 (`S=1, E=5, M=2`, bias=15).
#[inline]
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = ((bits >> 7) as u32) << 31;
    let exp = ((bits >> 2) & 0x1f) as u32;
    let mant = (bits & 0x03) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let s = if sign != 0 { -1.0f32 } else { 1.0f32 };
            s * (mant as f32) * (2.0f32).powi(-16)
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | (0xff << 23))
        } else {
            f32::NAN
        }
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 21))
    }
}

/// OCP UE8M0 scale exponent (`2^(bits - 127)`, `0xff` = NaN; `bits == 0` is `2^-127` = `0x0040_0000`).
#[inline]
pub fn fp8_e8m0_to_f32(bits: u8) -> f32 {
    if bits == 0xff {
        f32::NAN
    } else if bits == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((bits as u32) << 23)
    }
}

/// IEEE/OCP MXFP4 E2M1 (`S=1, E=2, M=1`, bias=1, no inf/NaN) single-nibble decoder.
///
/// Decodes the low 4 bits (`nibble & 0x0f`) using the exact E2M1 lookup table
/// `±{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`, preserving `-0.0` for `0x8`.
#[inline]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    LUT[(nibble & 0x0f) as usize]
}

/// Compares two typed byte buffers element-by-element.
pub fn compare_tensors_bytes(dtype: DType, ref_bytes: &[u8], cand_bytes: &[u8]) -> TensorMetrics {
    let a = decode_to_f64(dtype, ref_bytes);
    let b = decode_to_f64(dtype, cand_bytes);
    let mut m = compare_f64_slices(&a, &b);
    // Refine signed-zero vs exact-encoding diff counts from raw bytes/nibbles.
    let mut n_diff = 0usize;
    let mut signed_zero = 0usize;
    if let Some(w) = dtype.byte_width_if_whole().map(|b| b as usize) {
        for ((xb, yb), (&fx, &fy)) in ref_bytes.chunks_exact(w).zip(cand_bytes.chunks_exact(w)).zip(a.iter().zip(&b)) {
            if xb != yb {
                n_diff += 1;
                if fx == fy && fx == 0.0 {
                    signed_zero += 1;
                }
            }
        }
    } else {
        debug_assert_eq!(dtype.bits(), 4);
        for (i, (&xb, &yb)) in ref_bytes.iter().zip(cand_bytes.iter()).enumerate() {
            if (xb & 0x0f) != (yb & 0x0f) {
                n_diff += 1;
                if a[2 * i] == b[2 * i] && a[2 * i] == 0.0 {
                    signed_zero += 1;
                }
            }
            if (xb >> 4) != (yb >> 4) {
                n_diff += 1;
                if a[2 * i + 1] == b[2 * i + 1] && a[2 * i + 1] == 0.0 {
                    signed_zero += 1;
                }
            }
        }
    }
    m.n_diff = n_diff;
    m.signed_zero = signed_zero;
    m
}

/// Compute tensor metrics and, when either side is discrete, an exact verdict.
/// Integer encodings can differ across implementations, and f64 cannot
/// distinguish adjacent integer values above 2^53.
pub(crate) fn compare_typed_tensors(
    dtype_a: DType,
    dtype_b: DType,
    a: &[u8],
    b: &[u8],
) -> (TensorMetrics, Option<bool>) {
    let mut metrics = if dtype_a == dtype_b {
        compare_tensors_bytes(dtype_a, a, b)
    } else {
        compare_f64_slices(&decode_to_f64(dtype_a, a), &decode_to_f64(dtype_b, b))
    };
    if !dtype_a.is_integer() && !dtype_b.is_integer() {
        return (metrics, None);
    }
    if dtype_a != dtype_b {
        let (Some(ia), Some(ib)) = (decode_int_to_i128(dtype_a, a), decode_int_to_i128(dtype_b, b)) else {
            return (metrics, Some(false));
        };
        metrics.n_diff = ia.iter().zip(&ib).filter(|(x, y)| x != y).count() + ia.len().abs_diff(ib.len());
    }
    let equal = metrics.n_diff == 0
        && matches!(
            (checked_elems_from_bytes(dtype_a, a.len()), checked_elems_from_bytes(dtype_b, b.len())),
            (Some(na), Some(nb)) if na == nb
        );
    (metrics, Some(equal))
}

/// Compares two `f64` slices (length = `min(a.len(), b.len())`).
pub fn compare_f64_slices(a: &[f64], b: &[f64]) -> TensorMetrics {
    let n = a.len().min(b.len());
    let mut n_diff = 0usize;
    let mut nan_only_one_side = 0usize;
    let mut nan_both_sides = 0usize;
    let mut inf_mismatch = 0usize;
    let mut has_both_pos_inf = false;
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a2 = 0.0f64;
    let mut norm_b2 = 0.0f64;
    let mut diff_l2_2 = 0.0f64;

    for i in 0..n {
        let x = a[i];
        let y = b[i];
        if x.is_nan() != y.is_nan() {
            nan_only_one_side += 1;
            n_diff += 1;
            continue;
        }
        if x.is_nan() && y.is_nan() {
            nan_both_sides += 1;
            n_diff += 1;
            continue;
        }
        if x.is_infinite() || y.is_infinite() {
            if x != y {
                inf_mismatch += 1;
                n_diff += 1;
                max_abs = f64::INFINITY;
                sum_abs = f64::INFINITY;
                diff_l2_2 = f64::INFINITY;
            } else if x.is_sign_positive() {
                // Matching +inf indicates overflow on both sides; never treat as clean match.
                has_both_pos_inf = true;
            }
            // Matching -inf (e.g. masked logits/attention) contributes 0 diff without corrupting norms.
            continue;
        }
        let d = (x - y).abs();
        if d > 0.0 {
            n_diff += 1;
        }
        max_abs = max_abs.max(d);
        sum_abs += d;
        dot += x * y;
        norm_a2 += x * x;
        norm_b2 += y * y;
        diff_l2_2 += d * d;
    }

    let invalid = nan_only_one_side > 0 || nan_both_sides > 0 || inf_mismatch > 0 || has_both_pos_inf;

    let cosine_similarity = if invalid {
        f64::NAN
    } else if norm_a2 == 0.0 && norm_b2 == 0.0 {
        1.0
    } else if norm_a2 == 0.0 || norm_b2 == 0.0 {
        0.0
    } else {
        let denom = norm_a2.sqrt() * norm_b2.sqrt();
        let cos = dot / denom;
        if cos.is_nan() {
            f64::NAN
        } else {
            cos.clamp(-1.0, 1.0)
        }
    };

    let rel_l2_error = if invalid {
        f64::INFINITY
    } else if norm_a2 == 0.0 {
        diff_l2_2.sqrt()
    } else {
        diff_l2_2.sqrt() / norm_a2.sqrt()
    };

    TensorMetrics {
        n_elems: n,
        n_diff,
        cosine_similarity,
        max_abs_diff: max_abs,
        mean_abs_diff: if n > 0 { sum_abs / (n as f64) } else { 0.0 },
        rel_l2_error,
        nan_only_one_side,
        nan_both_sides,
        inf_mismatch,
        signed_zero: 0,
    }
}

/// Compares a single logits row (raw bytes of `dtype`) against a reference logits row.
pub fn compare_logits_bytes(dtype: DType, ref_bytes: &[u8], cand_bytes: &[u8]) -> LogitsMetrics {
    let a = decode_to_f64(dtype, ref_bytes);
    let b = decode_to_f64(dtype, cand_bytes);
    compare_logits_f64(&a, &b)
}

/// Strict descending ordering on `(value, index)` matching `val_j.total_cmp(&val_i).then(i.cmp(&j))`.
#[inline]
fn logit_rank_before(val_i: f64, idx_i: usize, val_j: f64, idx_j: usize) -> bool {
    match val_i.total_cmp(&val_j) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => idx_i < idx_j,
    }
}

/// Maintains the top-`K` `(value, index)` pairs in strict [`logit_rank_before`] order in O(1) extra space.
#[inline]
fn insert_top_k<const K: usize>(top: &mut [(f64, usize); K], len: &mut usize, val: f64, idx: usize) {
    if *len == K && !logit_rank_before(val, idx, top[K - 1].0, top[K - 1].1) {
        return;
    }
    let mut pos = if *len < K {
        let p = *len;
        *len += 1;
        p
    } else {
        K - 1
    };
    while pos > 0 && logit_rank_before(val, idx, top[pos - 1].0, top[pos - 1].1) {
        top[pos] = top[pos - 1];
        pos -= 1;
    }
    top[pos] = (val, idx);
}

/// Compares two logits distributions (reference `a` vs candidate `b`), computing forward KL,
/// reverse KL, symmetric KL, top-1 / top-5 / top-20 agreement, and cosine similarity in `O(V)`.
pub fn compare_logits_f64(a: &[f64], b: &[f64]) -> LogitsMetrics {
    let v = a.len().min(b.len());
    let tensor_m = compare_f64_slices(&a[..v], &b[..v]);

    let mut has_any_nan = false;
    let mut has_any_pos_inf = false;
    let mut has_mismatched_neg_inf = false;
    let mut all_a_neg_inf = v > 0;
    let mut all_b_neg_inf = v > 0;
    let mut top_a = [(0.0f64, 0usize); 20];
    let mut len_a = 0usize;
    let mut top_b = [(0.0f64, 0usize); 20];
    let mut len_b = 0usize;

    for i in 0..v {
        let xa = a[i];
        let xb = b[i];
        if xa.is_nan() || xb.is_nan() {
            has_any_nan = true;
        }
        if xa == f64::INFINITY || xb == f64::INFINITY {
            has_any_pos_inf = true;
        }
        if (xa == f64::NEG_INFINITY) != (xb == f64::NEG_INFINITY) {
            has_mismatched_neg_inf = true;
        }
        if xa != f64::NEG_INFINITY {
            all_a_neg_inf = false;
        }
        if xb != f64::NEG_INFINITY {
            all_b_neg_inf = false;
        }
        insert_top_k(&mut top_a, &mut len_a, xa, i);
        insert_top_k(&mut top_b, &mut len_b, xb, i);
    }

    let all_neg_inf = all_a_neg_inf || all_b_neg_inf;
    let invalid_dist = v == 0 || has_any_nan || has_any_pos_inf || has_mismatched_neg_inf || all_neg_inf;

    let argmax_ref = if len_a > 0 { top_a[0].1 } else { 0 };
    let argmax_cand = if len_b > 0 { top_b[0].1 } else { 0 };
    let ref_top1 = if len_a > 0 { top_a[0].0 } else { f64::NEG_INFINITY };
    let ref_top2 = if len_a > 1 { top_a[1].0 } else { f64::NEG_INFINITY };
    let margin_ref = ref_top1 - ref_top2;

    let cand_top1 = if len_b > 0 { top_b[0].0 } else { f64::NEG_INFINITY };
    let cand_top2 = if len_b > 1 { top_b[1].0 } else { f64::NEG_INFINITY };
    let margin_cand = cand_top1 - cand_top2;

    let broken_argmax = has_any_nan || has_any_pos_inf || all_neg_inf;
    let top1_match = !broken_argmax && v > 0 && argmax_ref == argmax_cand;
    let top1_regret = if broken_argmax {
        f64::INFINITY
    } else if v == 0 || top1_match {
        0.0
    } else {
        let diff = a[argmax_ref] - a[argmax_cand];
        if diff.is_nan() {
            f64::INFINITY
        } else {
            diff.max(0.0)
        }
    };

    let k5 = 5.min(len_a).min(len_b);
    let top5_overlap = top_a[..k5].iter().filter(|&&(_, ia)| top_b[..k5].iter().any(|&(_, ib)| ib == ia)).count();
    let k20 = 20.min(len_a).min(len_b);
    let top20_overlap = top_a[..k20].iter().filter(|&&(_, ia)| top_b[..k20].iter().any(|&(_, ib)| ib == ia)).count();
    let rank_of_ref_argmax_in_cand = if v == 0 {
        0
    } else {
        let target_val = b[argmax_ref];
        1 + b[..v].iter().enumerate().filter(|&(j, &bj)| logit_rank_before(bj, j, target_val, argmax_ref)).count()
    };

    let (kl_forward, kl_reverse, kl_symmetric, prob_ref_of_ref_argmax, prob_ref_of_cand_argmax) = if invalid_dist {
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 0.0)
    } else {
        let max_a = ref_top1;
        let max_b = cand_top1;
        let lse_a = max_a + a[..v].iter().map(|&x| (x - max_a).exp()).sum::<f64>().ln();
        let lse_b = max_b + b[..v].iter().map(|&x| (x - max_b).exp()).sum::<f64>().ln();
        if !lse_a.is_finite() || !lse_b.is_finite() {
            (f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 0.0)
        } else {
            let mut fwd = 0.0f64;
            let mut rev = 0.0f64;
            for i in 0..v {
                let log_pa = a[i] - lse_a;
                let log_pb = b[i] - lse_b;
                let pa = log_pa.exp();
                let pb = log_pb.exp();
                if pa == 0.0 && pb == 0.0 {
                    continue;
                }
                if pa > 0.0 {
                    fwd += pa * (log_pa - log_pb);
                }
                if pb > 0.0 {
                    rev += pb * (log_pb - log_pa);
                }
            }
            let fwd = if fwd.is_nan() { f64::INFINITY } else { fwd.max(0.0) };
            let rev = if rev.is_nan() { f64::INFINITY } else { rev.max(0.0) };
            let sym = if fwd.is_nan() || rev.is_nan() { f64::INFINITY } else { 0.5 * (fwd + rev) };
            let p_ref_ref = (a[argmax_ref] - lse_a).exp();
            let p_ref_cand = (a[argmax_cand] - lse_a).exp();
            (fwd, rev, sym, p_ref_ref, p_ref_cand)
        }
    };

    LogitsMetrics {
        vocab_size: v,
        kl_forward,
        kl_reverse,
        kl_symmetric,
        argmax_ref,
        argmax_cand,
        top1_match,
        top5_overlap,
        top20_overlap,
        rank_of_ref_argmax_in_cand,
        margin_ref,
        margin_cand,
        top1_regret,
        prob_ref_of_ref_argmax,
        prob_ref_of_cand_argmax,
        cosine_similarity: if all_neg_inf { f64::NAN } else { tensor_m.cosine_similarity },
        max_abs_diff: tensor_m.max_abs_diff,
        nan_only_one_side: tensor_m.nan_only_one_side,
        nan_both_sides: tensor_m.nan_both_sides,
        inf_mismatch: tensor_m.inf_mismatch,
    }
}

/// Computes the `p`-th percentile of `values` using R-7 linear interpolation.
///
/// `p` is a quantile fraction in `[0.0, 1.0]` (e.g., `0.5` for median, `0.95` for P95);
/// values in `(1.0, 100.0]` are automatically normalized by `/ 100.0`.
/// Returns `0.0` for empty slices and `NaN` if `p` or any element is `NaN`.
pub fn compute_percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if p.is_nan() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let q = if p > 1.0 { (p / 100.0).clamp(0.0, 1.0) } else { p.clamp(0.0, 1.0) };
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi || sorted[lo] == sorted[hi] {
        return sorted[lo];
    }
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Computes the median (`0.5` quantile) of `values`.
/// Returns `0.0` for empty slices and `NaN` if any element is `NaN`.
pub fn compute_median(values: &[f64]) -> f64 {
    compute_percentile(values, 0.5)
}
