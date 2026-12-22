//! Boundary tensor dump, replay loading, and directory-level numerical comparison.

use std::collections::BTreeMap;
use std::path::Path;

use kaze_edge_manifest::{sha256_hex, DType};
use serde::{Deserialize, Serialize};

use crate::compare::{
    checked_bytes_for_elems_usize, checked_elems_from_bytes, compare_logits_bytes, compare_logits_f64,
    compare_typed_tensors, compute_median, compute_percentile, decode_to_f64, LogitsMetrics, TensorMetrics,
};
use crate::TestError;

/// Current format version for frozen baseline [`LogitsRecording`] manifests (`recording.json`).
pub const LOGITS_RECORDING_VERSION: u32 = 1;

/// Metadata filename written inside a [`LogitsRecording`] directory.
pub const LOGITS_RECORDING_META_FILE: &str = "recording.json";

/// Metadata record for one dumped boundary tensor (saved alongside `<name>.bin`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorDumpEntry {
    pub name: String,
    pub file: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub bytes: usize,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_logits: Option<bool>,
}

/// Top-level `metadata.json` written to `--dump-tensors <DIR>`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DumpIndex {
    pub model: String,
    pub prompt_tokens: Vec<i64>,
    pub generated_tokens: Vec<i64>,
    pub tensors: Vec<TensorDumpEntry>,
}

/// Writes one raw tensor `.bin` file into `dir` and returns its [`TensorDumpEntry`].
pub fn write_tensor_dump(
    dir: &Path,
    name: &str,
    dtype: DType,
    shape: Vec<u64>,
    bytes: &[u8],
    step: Option<usize>,
    is_logits: bool,
) -> Result<TensorDumpEntry, TestError> {
    if dtype.is_sub_byte() && !shape.is_empty() {
        let expected =
            dtype.checked_bytes_for_shape(&shape).map_err(|e| TestError::Invalid(format!("tensor `{name}`: {e}")))?;
        if bytes.len() as u64 != expected {
            return Err(TestError::Invalid(format!(
                "tensor `{name}` byte length {} does not match packed shape {shape:?} ({expected} B for `{dtype}`)",
                bytes.len()
            )));
        }
    }
    std::fs::create_dir_all(dir).map_err(|e| TestError::Io(format!("create dump dir `{}`: {e}", dir.display())))?;
    let safe_file = safe_dump_filename(name, "bin")?;
    let path = dir.join(&safe_file);
    std::fs::write(&path, bytes).map_err(|e| TestError::Io(format!("write tensor dump `{}`: {e}", path.display())))?;
    Ok(TensorDumpEntry {
        name: name.to_string(),
        file: safe_file,
        dtype: dtype.to_string(),
        shape,
        bytes: bytes.len(),
        sha256: sha256_hex(bytes),
        step,
        is_logits: if is_logits { Some(true) } else { None },
    })
}

/// Writes `metadata.json` into `dir`.
pub fn write_dump_index(dir: &Path, index: &DumpIndex) -> Result<(), TestError> {
    let path = dir.join("metadata.json");
    let text = serde_json::to_string_pretty(index).map_err(|e| TestError::Io(format!("serialize dump index: {e}")))?;
    std::fs::write(&path, text).map_err(|e| TestError::Io(format!("write `{}`: {e}", path.display())))?;
    Ok(())
}

/// Loads `metadata.json` from a dump directory.
pub fn read_dump_index(dir: &Path) -> Result<DumpIndex, TestError> {
    let path = dir.join("metadata.json");
    let text = std::fs::read_to_string(&path).map_err(|e| TestError::Io(format!("read `{}`: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| TestError::Io(format!("parse `{}`: {e}", path.display())))
}

/// Comparison report for all matching tensors between two dump directories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirCompareReport {
    pub ref_dir: String,
    pub cand_dir: String,
    pub tensors: BTreeMap<String, TensorMetrics>,
    pub logits: BTreeMap<String, LogitsMetrics>,
    pub missing_in_cand: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub length_mismatches: Vec<String>,
    #[serde(default)]
    pub length_mismatch: bool,
    /// Integer outputs require exact element equality, including across integer dtypes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub integer_mismatches: Vec<String>,
}

impl DirCompareReport {
    /// Returns `true` iff no tensors are missing or length-mismatched and every compared
    /// tensor and logits entry satisfies finite non-NaN/non-inf-mismatch `cos_threshold`,
    /// `rel_l2_threshold` (on non-logits tensors, catching pure scale bugs like `1000.0 * x`),
    /// and `kl_threshold` (on logits tensors).
    pub fn passes_thresholds_with_rel_l2(&self, cos_threshold: f64, kl_threshold: f64, rel_l2_threshold: f64) -> bool {
        if !cos_threshold.is_finite()
            || !kl_threshold.is_finite()
            || !rel_l2_threshold.is_finite()
            || rel_l2_threshold < 0.0
            || !self.missing_in_cand.is_empty()
            || !self.integer_mismatches.is_empty()
            || self.length_mismatch
            || self.tensors.is_empty()
        {
            return false;
        }
        let tensors_ok = self.tensors.iter().all(|(name, t)| {
            let base_ok = t.nan_only_one_side == 0
                && t.nan_both_sides == 0
                && t.inf_mismatch == 0
                && t.cosine_similarity.is_finite()
                && t.cosine_similarity >= cos_threshold;
            if !base_ok {
                return false;
            }
            if !self.logits.contains_key(name) {
                t.rel_l2_error.is_finite() && t.rel_l2_error <= rel_l2_threshold
            } else {
                true
            }
        });
        let logits_ok = self.logits.values().all(|l| {
            l.nan_only_one_side == 0
                && l.nan_both_sides == 0
                && l.inf_mismatch == 0
                && l.cosine_similarity.is_finite()
                && l.cosine_similarity >= cos_threshold
                && l.kl_symmetric.is_finite()
                && l.kl_symmetric <= kl_threshold
        });
        tensors_ok && logits_ok
    }

    /// Returns `true` iff no tensors are missing or length-mismatched and every compared
    /// tensor and logits entry satisfies finite non-NaN/non-inf-mismatch `cos_threshold`,
    /// the corresponding relative L2 threshold on non-logits tensors
    /// (`sqrt(2 * (1 - cos_threshold)).min(0.15)`), and `kl_threshold` on logits.
    pub fn passes_thresholds(&self, cos_threshold: f64, kl_threshold: f64) -> bool {
        if !cos_threshold.is_finite() || !kl_threshold.is_finite() {
            return false;
        }
        let rel_l2_threshold = (2.0 * (1.0 - cos_threshold).max(0.0)).sqrt().min(0.15);
        self.passes_thresholds_with_rel_l2(cos_threshold, kl_threshold, rel_l2_threshold)
    }
}

fn verify_dump_entry_bytes(role: &str, entry: &TensorDumpEntry, raw: &[u8]) -> Result<(), TestError> {
    if raw.len() != entry.bytes {
        return Err(TestError::Invalid(format!(
            "{role} tensor `{}` size mismatch: file has {} B, metadata expects {} B",
            entry.name,
            raw.len(),
            entry.bytes
        )));
    }
    let actual_sha = sha256_hex(raw);
    if actual_sha != entry.sha256.to_ascii_lowercase() {
        return Err(TestError::Invalid(format!(
            "{role} tensor `{}` SHA-256 mismatch: expected {}, got {actual_sha}",
            entry.name, entry.sha256
        )));
    }
    Ok(())
}

fn validate_sub_byte_entry_shape(role: &str, dt: DType, entry: &TensorDumpEntry, raw: &[u8]) -> Result<(), TestError> {
    if dt.is_sub_byte() && !entry.shape.is_empty() {
        let expected = dt
            .checked_bytes_for_shape(&entry.shape)
            .map_err(|e| TestError::Invalid(format!("{role} tensor `{}`: {e}", entry.name)))?;
        if raw.len() as u64 != expected {
            return Err(TestError::Invalid(format!(
                "{role} tensor `{}` packed byte length {} does not match shape {:?} ({expected} B for `{dt}`)",
                entry.name,
                raw.len(),
                entry.shape
            )));
        }
    }
    Ok(())
}

/// Compares all tensors listed in `ref_dir/metadata.json` against `cand_dir`, verifying
/// `TensorDumpEntry` byte sizes and SHA-256 digests on both sides fail-closed.
pub fn compare_dump_dirs(ref_dir: &Path, cand_dir: &Path) -> Result<DirCompareReport, TestError> {
    let ref_idx = read_dump_index(ref_dir)?;
    let cand_idx = read_dump_index(cand_dir)?;
    let cand_map: BTreeMap<&str, &TensorDumpEntry> = cand_idx.tensors.iter().map(|e| (e.name.as_str(), e)).collect();

    let mut tensors = BTreeMap::new();
    let mut logits = BTreeMap::new();
    let mut missing = Vec::new();
    let mut length_mismatches = Vec::new();
    let mut integer_mismatches = Vec::new();

    for rentry in &ref_idx.tensors {
        let Some(centry) = cand_map.get(rentry.name.as_str()) else {
            missing.push(rentry.name.clone());
            continue;
        };
        validate_safe_rel_file(&rentry.file)?;
        validate_safe_rel_file(&centry.file)?;
        let dt_ref: DType =
            rentry.dtype.parse().map_err(|e: String| TestError::Invalid(format!("tensor `{}`: {e}", rentry.name)))?;
        let dt_cand: DType =
            centry.dtype.parse().map_err(|e: String| TestError::Invalid(format!("tensor `{}`: {e}", centry.name)))?;

        let rbytes = std::fs::read(ref_dir.join(&rentry.file))
            .map_err(|e| TestError::Io(format!("read ref `{}`: {e}", rentry.file)))?;
        verify_dump_entry_bytes("ref", rentry, &rbytes)?;
        validate_sub_byte_entry_shape("ref", dt_ref, rentry, &rbytes)?;
        let cbytes = std::fs::read(cand_dir.join(&centry.file))
            .map_err(|e| TestError::Io(format!("read cand `{}`: {e}", centry.file)))?;
        verify_dump_entry_bytes("cand", centry, &cbytes)?;
        validate_sub_byte_entry_shape("cand", dt_cand, centry, &cbytes)?;

        let ref_elems_opt = checked_elems_from_bytes(dt_ref, rbytes.len());
        let cand_elems_opt = checked_elems_from_bytes(dt_cand, cbytes.len());
        let has_len_mismatch = match (ref_elems_opt, cand_elems_opt) {
            (Some(re), Some(ce)) => re != ce || (dt_ref == dt_cand && rbytes.len() != cbytes.len()),
            _ => true,
        };
        if has_len_mismatch {
            let ref_elems = ref_elems_opt.map_or_else(|| "misaligned".to_string(), |n| n.to_string());
            let cand_elems = cand_elems_opt.map_or_else(|| "misaligned".to_string(), |n| n.to_string());
            length_mismatches.push(format!(
                "{} (ref={ref_elems} elems / {} B [{}], cand={cand_elems} elems / {} B [{}])",
                rentry.name,
                rbytes.len(),
                dt_ref,
                cbytes.len(),
                dt_cand
            ));
        }

        let is_logits = rentry.is_logits == Some(true) || rentry.name.contains("logits");

        let (metrics, exact) = compare_typed_tensors(dt_ref, dt_cand, &rbytes, &cbytes);
        if exact == Some(false) {
            integer_mismatches.push(rentry.name.clone());
        }
        tensors.insert(rentry.name.clone(), metrics);
        if is_logits {
            let lm = if dt_ref == dt_cand {
                compare_logits_bytes(dt_ref, &rbytes, &cbytes)
            } else {
                compare_logits_f64(&decode_to_f64(dt_ref, &rbytes), &decode_to_f64(dt_cand, &cbytes))
            };
            logits.insert(rentry.name.clone(), lm);
        }
    }

    let length_mismatch = !length_mismatches.is_empty();
    Ok(DirCompareReport {
        ref_dir: ref_dir.display().to_string(),
        cand_dir: cand_dir.display().to_string(),
        tensors,
        logits,
        missing_in_cand: missing,
        length_mismatches,
        length_mismatch,
        integer_mismatches,
    })
}

/// Finds the substring immediately following `'key':` / `"key":` in a NumPy `.npy` header dict.
fn find_npy_dict_value<'a>(hdr: &'a str, key: &str) -> Option<&'a str> {
    let mut search = hdr;
    while let Some(pos) = search.find(key) {
        let before = &search[..pos];
        let after_key = &search[pos + key.len()..];
        if let Some(q @ ('\'' | '"')) = before.chars().next_back() {
            if let Some(rest) = after_key.strip_prefix(q) {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix(':') {
                    return Some(rest.trim_start());
                }
            }
        }
        search = after_key;
    }
    None
}

/// Extracts the exact value of the `'descr'` / `"descr"` entry from a NumPy `.npy` header dict.
fn parse_npy_descr(hdr: &str) -> Result<&str, TestError> {
    let rest = find_npy_dict_value(hdr, "descr")
        .ok_or_else(|| TestError::Invalid(format!("missing `descr` field in .npy header: {hdr}")))?;
    let Some(val_quote @ ('\'' | '"')) = rest.chars().next() else {
        return Err(TestError::Invalid(format!("malformed .npy descr value in header: {hdr}")));
    };
    let inner = &rest[1..];
    let Some(end) = inner.find(val_quote) else {
        return Err(TestError::Invalid(format!("unterminated .npy descr string in header: {hdr}")));
    };
    Ok(&inner[..end])
}

/// Extracts `'fortran_order'` (`True` / `False`) from a NumPy `.npy` header dict.
fn parse_npy_fortran_order(hdr: &str) -> Result<bool, TestError> {
    let rest = find_npy_dict_value(hdr, "fortran_order")
        .ok_or_else(|| TestError::Invalid(format!("missing `fortran_order` field in .npy header: {hdr}")))?;
    if let Some(after) = rest.strip_prefix("True") {
        if after.is_empty() || after.starts_with([',', '}', ' ', '\t', '\n', '\r']) {
            return Ok(true);
        }
    }
    if let Some(after) = rest.strip_prefix("False") {
        if after.is_empty() || after.starts_with([',', '}', ' ', '\t', '\n', '\r']) {
            return Ok(false);
        }
    }
    Err(TestError::Invalid(format!("malformed `fortran_order` value in .npy header: {hdr}")))
}

/// Extracts `'shape'` tuple (`()`, `(N,)`, `(M, N)`, ...) from a NumPy `.npy` header dict.
fn parse_npy_shape(hdr: &str) -> Result<Vec<usize>, TestError> {
    let rest = find_npy_dict_value(hdr, "shape")
        .ok_or_else(|| TestError::Invalid(format!("missing `shape` field in .npy header: {hdr}")))?;
    let Some(inner_start) = rest.strip_prefix('(') else {
        return Err(TestError::Invalid(format!("malformed `shape` tuple in .npy header: {hdr}")));
    };
    let Some(end) = inner_start.find(')') else {
        return Err(TestError::Invalid(format!("unterminated `shape` tuple in .npy header: {hdr}")));
    };
    let inner = inner_start[..end].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        let d = tok
            .parse::<usize>()
            .map_err(|_| TestError::Invalid(format!("invalid dimension `{tok}` in .npy shape: {hdr}")))?;
        dims.push(d);
    }
    Ok(dims)
}

/// Decodes a NumPy `.npy` file (v1.0/v2.0/v3.0, explicit little-endian `<f4`, `<f8`, `<f2`,
/// `<i4`, `<i8`, `<u4`, `<u8`, or `bfloat16`) into `Vec<f64>` (zero external crates). Rejects
/// big-endian (`>f4`, `>f8`, etc.), ambiguous native-endian descriptors, ambiguous `<u2` (which
/// could be either `uint16` or raw bit-cast `bfloat16` — use [`load_npy_to_f64_with_dtype`] to
/// declare `DType::Bf16` explicitly), and Fortran-order (`fortran_order: True`) arrays with
/// rank `>= 2` fail-closed.
pub fn load_npy_to_f64(path: &Path) -> Result<Vec<f64>, TestError> {
    load_npy_to_f64_with_dtype(path, None)
}

/// Decodes a NumPy `.npy` file into `Vec<f64>` with an optional explicit [`DType`] override
/// (e.g., `Some(DType::Bf16)` to safely decode `<u2`, `<V2`, `|V2`, or `bfloat16` dumps).
pub fn load_npy_to_f64_with_dtype(path: &Path, explicit_dtype: Option<DType>) -> Result<Vec<f64>, TestError> {
    let raw = std::fs::read(path).map_err(|e| TestError::Io(format!("read npy `{}`: {e}", path.display())))?;
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        return Err(TestError::Invalid(format!("`{}` is not a valid .npy file", path.display())));
    }
    let major = raw[6];
    let (hdr_len, data_start) = match major {
        1 => {
            let l = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            (l, 10 + l)
        }
        2 | 3 => {
            if raw.len() < 12 {
                return Err(TestError::Invalid("truncated .npy v2 header".into()));
            }
            let l = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            (l, 12 + l)
        }
        v => {
            return Err(TestError::Invalid(format!("unsupported .npy format version {v}")));
        }
    };
    if data_start > raw.len() {
        return Err(TestError::Invalid("truncated .npy payload".into()));
    }
    let hdr = std::str::from_utf8(&raw[data_start - hdr_len..data_start])
        .map_err(|e| TestError::Invalid(format!("invalid .npy header utf8: {e}")))?;
    let payload = &raw[data_start..];
    let descr = parse_npy_descr(hdr)?;

    if descr.starts_with('>') {
        return Err(TestError::Invalid(format!(
            "big-endian .npy descr `{descr}` is not supported in `{}`",
            path.display()
        )));
    }

    let fortran_order = parse_npy_fortran_order(hdr)?;
    let shape = parse_npy_shape(hdr)?;
    if fortran_order && shape.len() >= 2 {
        return Err(TestError::Invalid(format!(
            "fortran_order=True on {}D .npy array (shape {shape:?}) is not supported in `{}`",
            shape.len(),
            path.display()
        )));
    }
    let shape_elems = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| {
        TestError::Invalid(format!(".npy shape {shape:?} element count overflow in `{}`", path.display()))
    })?;

    let check_payload = |elem_bytes: usize| -> Result<(), TestError> {
        if payload.len() % elem_bytes != 0 {
            return Err(TestError::Invalid(format!(
                ".npy payload size {} B in `{}` is not a multiple of {elem_bytes} B for descr `{descr}`",
                payload.len(),
                path.display()
            )));
        }
        let expected_bytes = shape_elems.checked_mul(elem_bytes).ok_or_else(|| {
            TestError::Invalid(format!(".npy byte size overflow for shape {shape:?} in `{}`", path.display()))
        })?;
        if payload.len() != expected_bytes {
            return Err(TestError::Invalid(format!(
                ".npy payload size {} B in `{}` does not match shape {shape:?} ({expected_bytes} B for `{descr}`)",
                payload.len(),
                path.display()
            )));
        }
        Ok(())
    };

    if explicit_dtype == Some(DType::Bf16) {
        if matches!(descr, "<u2" | "<V2" | "|V2" | "bfloat16") {
            check_payload(2)?;
            return Ok(crate::compare::decode_to_f64(DType::Bf16, payload));
        }
        return Err(TestError::Invalid(format!(
            "explicit bf16 .npy load expects descr `<u2`/`<V2`/`|V2`/`bfloat16`, got `{descr}` in `{}`",
            path.display()
        )));
    }

    match descr {
        "<f4" => {
            check_payload(4)?;
            Ok(crate::compare::decode_to_f64(DType::F32, payload))
        }
        "<f8" => {
            check_payload(8)?;
            Ok(payload.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
        }
        "<f2" => {
            check_payload(2)?;
            Ok(crate::compare::decode_to_f64(DType::F16, payload))
        }
        "bfloat16" => {
            check_payload(2)?;
            Ok(crate::compare::decode_to_f64(DType::Bf16, payload))
        }
        "<u2" => Err(TestError::Invalid(format!(
            "ambiguous .npy descr `<u2>` (uint16 vs bit-cast bfloat16) in `{}`: save as `<f4>`/`<f2>` or call `load_npy_to_f64_with_dtype(..., Some(DType::Bf16))`",
            path.display()
        ))),
        "<i4" => {
            check_payload(4)?;
            Ok(crate::compare::decode_to_f64(DType::I32, payload))
        }
        "<u4" => {
            check_payload(4)?;
            Ok(crate::compare::decode_to_f64(DType::U32, payload))
        }
        "<i8" => {
            check_payload(8)?;
            Ok(crate::compare::decode_to_f64(DType::I64, payload))
        }
        "<u8" => {
            check_payload(8)?;
            Ok(crate::compare::decode_to_f64(DType::U64, payload))
        }
        _ => Err(TestError::Invalid(format!("unsupported .npy descr `{descr}` in `{}`", path.display()))),
    }
}

/// Loads a named tensor from `dir` supporting `<name>.npy` or metadata-typed `.bin` entries
/// verified against `recording.json` (format_version + SHA-256) or `metadata.json` (dtype + SHA-256).
/// Untyped raw `.bin` files without explicit dtype metadata are rejected fail-closed.
pub fn load_named_tensor_f64(
    dir: &Path,
    name: &str,
    _expected_len: Option<usize>,
) -> Result<Option<Vec<f64>>, TestError> {
    if name.is_empty()
        || name.contains('\0')
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.chars().any(char::is_control)
    {
        return Err(TestError::Invalid(format!("unsafe tensor name `{name}`")));
    }
    let npy_file = format!("{name}.npy");
    if validate_safe_rel_file(&npy_file).is_ok() {
        let npy = dir.join(&npy_file);
        if npy.is_file() {
            return Ok(Some(load_npy_to_f64(&npy)?));
        }
    }

    // 1. Check `recording.json` if present: validate format_version, size, and SHA-256 fail-closed.
    if dir.join(LOGITS_RECORDING_META_FILE).is_file() {
        let meta = read_recording_meta(dir)?;
        if meta.format_version != LOGITS_RECORDING_VERSION {
            return Err(TestError::Invalid(format!(
                "unsupported logits recording format_version {} in `{}` (expected {LOGITS_RECORDING_VERSION})",
                meta.format_version,
                dir.display()
            )));
        }
        if meta.vocab_size == 0 {
            return Err(TestError::Invalid(format!("logits recording in `{}` has vocab_size == 0", dir.display())));
        }
        let expected_bytes = checked_bytes_for_elems_usize(meta.dtype, meta.vocab_size).ok_or_else(|| {
            TestError::Invalid(format!(
                "invalid vocab_size {} for dtype `{}` (odd packed element count or byte size overflow)",
                meta.vocab_size, meta.dtype
            ))
        })?;
        if let Some(step) = meta.steps.iter().find(|s| s.name == name) {
            validate_safe_rel_file(&step.file)?;
            let path = dir.join(&step.file);
            let raw = std::fs::read(&path)
                .map_err(|e| TestError::Io(format!("read recorded logits `{}`: {e}", path.display())))?;
            if raw.len() != step.bytes || raw.len() != expected_bytes {
                return Err(TestError::Invalid(format!(
                    "recorded step `{}` size mismatch: got {} B, meta={} B, expected={expected_bytes} B",
                    step.name,
                    raw.len(),
                    step.bytes
                )));
            }
            let actual_sha = sha256_hex(&raw);
            if actual_sha != step.sha256.to_ascii_lowercase() {
                return Err(TestError::Invalid(format!(
                    "recorded step `{}` SHA-256 mismatch: expected {}, got {actual_sha}",
                    step.name, step.sha256
                )));
            }
            return Ok(Some(decode_to_f64(meta.dtype, &raw)));
        }
    }

    // 2. Check `metadata.json` (`DumpIndex`) if present: validate dtype, size, and SHA-256 fail-closed.
    if dir.join("metadata.json").is_file() {
        let idx = read_dump_index(dir)?;
        if let Some(entry) = idx.tensors.iter().find(|t| t.name == name) {
            validate_safe_rel_file(&entry.file)?;
            let dt: DType =
                entry.dtype.parse().map_err(|e: String| TestError::Invalid(format!("tensor `{}`: {e}", entry.name)))?;
            let path = dir.join(&entry.file);
            let raw = std::fs::read(&path).map_err(|e| TestError::Io(format!("read `{}`: {e}", path.display())))?;
            verify_dump_entry_bytes("dump", entry, &raw)?;
            validate_sub_byte_entry_shape("dump", dt, entry, &raw)?;
            if checked_elems_from_bytes(dt, raw.len()).is_none() {
                return Err(TestError::Invalid(format!(
                    "tensor `{}` byte length {} is not aligned to dtype `{dt}` ({} bits)",
                    entry.name,
                    raw.len(),
                    dt.bits()
                )));
            }
            return Ok(Some(decode_to_f64(dt, &raw)));
        }
    }

    // 3. Reject any raw `<name>.bin` lacking explicit metadata dtype (never guess bf16/f32 from byte length).
    let bin_file = format!("{name}.bin");
    if validate_safe_rel_file(&bin_file).is_ok() {
        let bin = dir.join(&bin_file);
        if bin.is_file() {
            return Err(TestError::Invalid(format!(
                "untyped raw binary `{}` lacks explicit dtype metadata in `{}` or `metadata.json`",
                bin.display(),
                LOGITS_RECORDING_META_FILE
            )));
        }
    }

    Ok(None)
}

/// Thresholds for the v1 `test logits check` gate (every specified threshold is enforced fail-closed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogitsGateThresholds {
    pub cos_threshold: f64,
    /// Upper bound enforced on aggregate `mean_kl` across compared steps.
    pub kl_threshold: f64,
    /// Optional upper bound enforced on per-step worst-case `max_kl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_kl_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_kl_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_regret_1: Option<u32>,
}

impl LogitsGateThresholds {
    pub const fn new(cos_threshold: f64, kl_threshold: f64) -> Self {
        Self { cos_threshold, kl_threshold, max_kl_threshold: None, median_kl_threshold: None, max_regret_1: None }
    }
}

/// Canonical v1 `logits` summary object emitted by `kaze-edge test logits check --json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitsGateSummary {
    pub mean_kl: f64,
    pub median_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    pub flips: u64,
    pub regret_gt_1: u64,
    pub max_regret: f64,
    pub noise_floor: f64,
}

/// End-to-end logits KL, tail-regret, and cosine gate report (`kaze-edge test logits`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct E2eLogitsGateReport {
    pub pass: bool,
    pub reason: String,
    pub logits: LogitsGateSummary,
    pub ref_dir: String,
    pub cand_dir: String,
    pub cos_threshold: f64,
    pub kl_threshold: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_kl_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_kl_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_regret_1: Option<u32>,
    pub steps_compared: usize,
    pub min_cosine_sim: f64,
    pub max_kl_sym: f64,
    pub median_kl_sym: f64,
    pub p95_kl_sym: f64,
    pub max_kl_forward: f64,
    pub top1_matches: usize,
    pub min_top5_overlap: usize,
    pub max_top1_regret: f64,
    pub confident_flips_05: usize,
    pub confident_flips_10: usize,
    pub confident_flips_20: usize,
    pub max_regret_05: f64,
    pub max_regret_10: f64,
    pub max_regret_20: f64,
    pub missing_in_cand: Vec<String>,
    pub per_step: BTreeMap<String, LogitsMetrics>,
}

fn max_propagating_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn build_e2e_logits_gate_report(
    ref_dir: String,
    cand_dir: String,
    thresholds: LogitsGateThresholds,
    per_step: BTreeMap<String, LogitsMetrics>,
    missing_in_cand: Vec<String>,
) -> E2eLogitsGateReport {
    let mut min_cos = 1.0f64;
    let mut max_kl_sym = 0.0f64;
    let mut sum_kl_sym = 0.0f64;
    let mut max_kl_fwd = 0.0f64;
    let mut top1_matches = 0usize;
    let mut min_top5 = usize::MAX;
    let mut max_top1_regret = 0.0f64;
    let mut regret_gt_1 = 0u64;
    let mut confident_flips_05 = 0usize;
    let mut confident_flips_10 = 0usize;
    let mut confident_flips_20 = 0usize;
    let mut max_regret_05 = 0.0f64;
    let mut max_regret_10 = 0.0f64;
    let mut max_regret_20 = 0.0f64;
    let mut kl_syms = Vec::with_capacity(per_step.len());

    for m in per_step.values() {
        if m.cosine_similarity.is_finite() && min_cos.is_finite() {
            min_cos = min_cos.min(m.cosine_similarity);
        } else {
            min_cos = f64::NAN;
        }
        max_kl_sym = max_propagating_nan(max_kl_sym, m.kl_symmetric);
        sum_kl_sym += m.kl_symmetric;
        max_kl_fwd = max_propagating_nan(max_kl_fwd, m.kl_forward);
        kl_syms.push(m.kl_symmetric);
        if m.top1_match {
            top1_matches += 1;
        } else if !m.top1_regret.is_finite() || m.top1_regret >= 1.0 {
            regret_gt_1 += 1;
        }
        min_top5 = min_top5.min(m.top5_overlap);
        max_top1_regret = max_propagating_nan(max_top1_regret, m.top1_regret);

        if m.margin_ref >= 0.05 {
            if !m.top1_match {
                confident_flips_05 += 1;
            }
            max_regret_05 = max_propagating_nan(max_regret_05, m.top1_regret);
        }
        if m.margin_ref >= 0.10 {
            if !m.top1_match {
                confident_flips_10 += 1;
            }
            max_regret_10 = max_propagating_nan(max_regret_10, m.top1_regret);
        }
        if m.margin_ref >= 0.20 {
            if !m.top1_match {
                confident_flips_20 += 1;
            }
            max_regret_20 = max_propagating_nan(max_regret_20, m.top1_regret);
        }
    }

    if min_top5 == usize::MAX {
        min_top5 = 0;
    }
    let steps_compared = per_step.len();
    let mean_kl = if steps_compared > 0 { sum_kl_sym / (steps_compared as f64) } else { 0.0 };
    let median_kl_sym = compute_median(&kl_syms);
    let p95_kl_sym = compute_percentile(&kl_syms, 0.95);
    let p99_kl_sym = compute_percentile(&kl_syms, 0.99);
    let flips = steps_compared.saturating_sub(top1_matches) as u64;
    let any_nonfinite_issue =
        per_step.values().any(|m| m.nan_only_one_side > 0 || m.nan_both_sides > 0 || m.inf_mismatch > 0);

    let mut fail_reasons = Vec::new();
    if !thresholds.cos_threshold.is_finite()
        || !thresholds.kl_threshold.is_finite()
        || thresholds.kl_threshold < 0.0
        || thresholds.max_kl_threshold.is_some_and(|t| !t.is_finite() || t < 0.0)
        || thresholds.median_kl_threshold.is_some_and(|t| !t.is_finite() || t < 0.0)
    {
        fail_reasons.push("non-finite or negative threshold".to_string());
    }
    if !missing_in_cand.is_empty() {
        fail_reasons.push(format!("missing candidate step(s): {}", missing_in_cand.join(", ")));
    }
    if steps_compared == 0 {
        fail_reasons.push("no logits steps compared".to_string());
    }
    if any_nonfinite_issue {
        fail_reasons.push("non-finite (NaN/Inf) logits detected".to_string());
    }
    if !min_cos.is_finite() || min_cos < thresholds.cos_threshold {
        fail_reasons.push(format!("min_cosine_sim={min_cos} < cos_threshold={}", thresholds.cos_threshold));
    }
    if !mean_kl.is_finite() || mean_kl > thresholds.kl_threshold {
        fail_reasons.push(format!("mean_kl={mean_kl} > kl_threshold={}", thresholds.kl_threshold));
    }
    if let Some(max_lim) = thresholds.max_kl_threshold {
        if !max_kl_sym.is_finite() || max_kl_sym > max_lim {
            fail_reasons.push(format!("max_kl={max_kl_sym} > max_kl_threshold={max_lim}"));
        }
    }
    if !mean_kl.is_finite()
        || !max_kl_sym.is_finite()
        || !median_kl_sym.is_finite()
        || !p99_kl_sym.is_finite()
        || !max_top1_regret.is_finite()
    {
        fail_reasons.push("non-finite aggregate logits metric".to_string());
    }
    if let Some(med_lim) = thresholds.median_kl_threshold {
        if !median_kl_sym.is_finite() || median_kl_sym > med_lim {
            fail_reasons.push(format!("median_kl={median_kl_sym} > median_kl_threshold={med_lim}"));
        }
    }
    if let Some(max_r1) = thresholds.max_regret_1 {
        if regret_gt_1 > u64::from(max_r1) {
            fail_reasons.push(format!("regret_gt_1={regret_gt_1} > max_regret_1={max_r1}"));
        }
    }

    let pass = fail_reasons.is_empty();
    let reason = if pass { "ok".to_string() } else { fail_reasons.join("; ") };
    let logits = LogitsGateSummary {
        mean_kl,
        median_kl: median_kl_sym,
        p99_kl: p99_kl_sym,
        max_kl: max_kl_sym,
        flips,
        regret_gt_1,
        max_regret: max_top1_regret,
        noise_floor: 0.0,
    };

    E2eLogitsGateReport {
        pass,
        reason,
        logits,
        ref_dir,
        cand_dir,
        cos_threshold: thresholds.cos_threshold,
        kl_threshold: thresholds.kl_threshold,
        max_kl_threshold: thresholds.max_kl_threshold,
        median_kl_threshold: thresholds.median_kl_threshold,
        max_regret_1: thresholds.max_regret_1,
        steps_compared,
        min_cosine_sim: min_cos,
        max_kl_sym,
        median_kl_sym,
        p95_kl_sym,
        max_kl_forward: max_kl_fwd,
        top1_matches,
        min_top5_overlap: min_top5,
        max_top1_regret,
        confident_flips_05,
        confident_flips_10,
        confident_flips_20,
        max_regret_05,
        max_regret_10,
        max_regret_20,
        missing_in_cand,
        per_step,
    }
}

fn decode_recording_step_checked(rec: &LogitsRecording, name: &str) -> Result<Option<Vec<f64>>, TestError> {
    let Some(raw) = rec.step_bytes.get(name) else {
        return Ok(None);
    };
    if rec.meta.vocab_size == 0 {
        return Err(TestError::Invalid(format!("recorded step `{name}` has vocab_size == 0")));
    }
    let expected_bytes = checked_bytes_for_elems_usize(rec.meta.dtype, rec.meta.vocab_size).ok_or_else(|| {
        TestError::Invalid(format!(
            "recorded step `{name}` has invalid vocab_size {} for dtype `{}` (odd packed element count or overflow)",
            rec.meta.vocab_size, rec.meta.dtype
        ))
    })?;
    if checked_elems_from_bytes(rec.meta.dtype, raw.len()).is_none() || raw.len() != expected_bytes {
        return Err(TestError::Invalid(format!(
            "recorded step `{name}` byte length {} does not match expected {expected_bytes} B ({} x {})",
            raw.len(),
            rec.meta.vocab_size,
            rec.meta.dtype
        )));
    }
    Ok(Some(decode_to_f64(rec.meta.dtype, raw)))
}

fn compare_recording_with<F>(
    ref_rec: &LogitsRecording,
    ref_label: String,
    cand_label: String,
    thresholds: LogitsGateThresholds,
    include: &dyn Fn(&str) -> bool,
    mut get_cand: F,
) -> Result<E2eLogitsGateReport, TestError>
where
    F: FnMut(&str, usize) -> Result<Option<Vec<f64>>, TestError>,
{
    let mut keys: Vec<String> = if ref_rec.meta.steps.is_empty() {
        canonical_step_order(ref_rec.step_bytes.keys())
    } else {
        ref_rec.meta.steps.iter().map(|s| s.name.clone()).collect()
    };
    keys.retain(|name| include(name));
    if keys.is_empty() {
        return Err(TestError::Invalid("logits recording contains no selected steps".into()));
    }

    let mut per_step = BTreeMap::new();
    let mut missing = Vec::new();
    for key in &keys {
        let ref_vals = decode_recording_step_checked(ref_rec, key)?
            .ok_or_else(|| TestError::Invalid(format!("missing recorded payload for step `{key}`")))?;
        let Some(cand_vals) = get_cand(key, ref_vals.len())? else {
            missing.push(key.clone());
            continue;
        };
        if cand_vals.len() != ref_vals.len() {
            return Err(TestError::Invalid(format!(
                "logits length mismatch for `{key}`: ref={}, cand={}",
                ref_vals.len(),
                cand_vals.len()
            )));
        }
        per_step.insert(key.clone(), compare_logits_f64(&ref_vals, &cand_vals));
    }

    Ok(build_e2e_logits_gate_report(ref_label, cand_label, thresholds, per_step, missing))
}

fn evaluate_e2e_logits_against<F>(
    ref_dir: &Path,
    cand_label: String,
    thresholds: LogitsGateThresholds,
    include: &dyn Fn(&str) -> bool,
    mut load_cand: F,
) -> Result<E2eLogitsGateReport, TestError>
where
    F: FnMut(&str, usize) -> Result<Option<Vec<f64>>, TestError>,
{
    if ref_dir.join(LOGITS_RECORDING_META_FILE).is_file() {
        let recording = read_logits_recording(ref_dir)?;
        return compare_recording_with(
            &recording,
            ref_dir.display().to_string(),
            cand_label,
            thresholds,
            include,
            load_cand,
        );
    }

    // Discover all logits keys in ref_dir (`prefill_last_logits` + `step_0_logits`, `step_1_logits`, ...).
    let mut keys: Vec<String> = Vec::new();
    if ref_dir.join("prefill_last_logits.npy").is_file() || ref_dir.join("prefill_last_logits.bin").is_file() {
        keys.push("prefill_last_logits".to_string());
    }
    let mut step = 0usize;
    loop {
        let key = format!("step_{step}_logits");
        if ref_dir.join(format!("{key}.npy")).is_file() || ref_dir.join(format!("{key}.bin")).is_file() {
            keys.push(key);
            step += 1;
        } else {
            break;
        }
    }
    if keys.is_empty() {
        // Fallback: use DumpIndex if ref_dir was produced by kaze-edge run with custom logits names.
        if let Ok(idx) = read_dump_index(ref_dir) {
            for t in idx.tensors {
                if t.is_logits == Some(true) || t.name.contains("logits") {
                    keys.push(t.name);
                }
            }
        }
    }
    keys.retain(|name| include(name));
    if keys.is_empty() {
        return Err(TestError::Invalid(format!(
            "no logits tensors (`prefill_last_logits` / `step_*_logits`) found in `{}`",
            ref_dir.display()
        )));
    }

    let mut per_step = BTreeMap::new();
    let mut missing = Vec::new();
    for key in &keys {
        let ref_vals = load_named_tensor_f64(ref_dir, key, None)?
            .ok_or_else(|| TestError::Invalid(format!("failed to load ref logits `{key}`")))?;
        let Some(cand_vals) = load_cand(key, ref_vals.len())? else {
            missing.push(key.clone());
            continue;
        };
        if cand_vals.len() != ref_vals.len() {
            return Err(TestError::Invalid(format!(
                "logits length mismatch for `{key}`: ref={}, cand={}",
                ref_vals.len(),
                cand_vals.len()
            )));
        }
        per_step.insert(key.clone(), compare_logits_f64(&ref_vals, &cand_vals));
    }

    Ok(build_e2e_logits_gate_report(ref_dir.display().to_string(), cand_label, thresholds, per_step, missing))
}

/// Compares all logits files between a reference directory and a candidate directory using full
/// [`LogitsGateThresholds`] (`cos_threshold`, `kl_threshold` on `mean_kl`, optional
/// `max_kl_threshold`, optional `median_kl_threshold`, optional `max_regret_1`).
pub fn evaluate_e2e_logits_gate_with_thresholds(
    ref_dir: &Path,
    cand_dir: &Path,
    thresholds: LogitsGateThresholds,
) -> Result<E2eLogitsGateReport, TestError> {
    evaluate_e2e_logits_gate_filtered(ref_dir, cand_dir, thresholds, &|_| true)
}

/// Select steps from the reference before loading matching candidate tensors.
pub fn evaluate_e2e_logits_gate_filtered(
    ref_dir: &Path,
    cand_dir: &Path,
    thresholds: LogitsGateThresholds,
    include: &dyn Fn(&str) -> bool,
) -> Result<E2eLogitsGateReport, TestError> {
    if cand_dir.join(LOGITS_RECORDING_META_FILE).is_file() {
        let cand_rec = read_logits_recording(cand_dir)?;
        return evaluate_e2e_logits_against(ref_dir, cand_dir.display().to_string(), thresholds, include, |name, _| {
            decode_recording_step_checked(&cand_rec, name)
        });
    }
    evaluate_e2e_logits_against(ref_dir, cand_dir.display().to_string(), thresholds, include, |name, expected_len| {
        load_named_tensor_f64(cand_dir, name, Some(expected_len))
    })
}

/// Compares all logits files (`prefill_last_logits`, `step_{0..N}_logits`, or a frozen
/// [`LogitsRecording`]) between a reference directory (`.npy`, `metadata.json`, or `recording.json`)
/// and a candidate directory. When `cand_dir` contains `recording.json`, validates its
/// `format_version`, byte lengths, and SHA-256 digests fail-closed via [`read_logits_recording`].
pub fn evaluate_e2e_logits_gate(
    ref_dir: &Path,
    cand_dir: &Path,
    cos_threshold: f64,
    kl_threshold: f64,
) -> Result<E2eLogitsGateReport, TestError> {
    evaluate_e2e_logits_gate_with_thresholds(ref_dir, cand_dir, LogitsGateThresholds::new(cos_threshold, kl_threshold))
}

/// Compares a reference directory directly against an in-memory candidate [`LogitsRecording`]
/// using full [`LogitsGateThresholds`].
pub fn evaluate_e2e_logits_gate_in_memory_with_thresholds(
    ref_dir: &Path,
    cand: &LogitsRecording,
    thresholds: LogitsGateThresholds,
) -> Result<E2eLogitsGateReport, TestError> {
    evaluate_e2e_logits_gate_in_memory_filtered(ref_dir, cand, thresholds, &|_| true)
}

/// Compare selected reference steps to a live capture. Missing selected steps fail the gate.
pub fn evaluate_e2e_logits_gate_in_memory_filtered(
    ref_dir: &Path,
    cand: &LogitsRecording,
    thresholds: LogitsGateThresholds,
    include: &dyn Fn(&str) -> bool,
) -> Result<E2eLogitsGateReport, TestError> {
    evaluate_e2e_logits_against(ref_dir, format!("recording:{}", cand.meta.model), thresholds, include, |name, _| {
        decode_recording_step_checked(cand, name)
    })
}

/// Compares a reference directory (`.npy`, `.bin`, `metadata.json`, or `recording.json`)
/// directly against an in-memory candidate [`LogitsRecording`] without serializing the
/// candidate to a temporary directory.
pub fn evaluate_e2e_logits_gate_in_memory(
    ref_dir: &Path,
    cand: &LogitsRecording,
    cos_threshold: f64,
    kl_threshold: f64,
) -> Result<E2eLogitsGateReport, TestError> {
    evaluate_e2e_logits_gate_in_memory_with_thresholds(
        ref_dir,
        cand,
        LogitsGateThresholds::new(cos_threshold, kl_threshold),
    )
}

/// Compares two in-memory [`LogitsRecording`]s directly without disk I/O using full [`LogitsGateThresholds`].
pub fn evaluate_e2e_logits_recordings_with_thresholds(
    ref_rec: &LogitsRecording,
    cand_rec: &LogitsRecording,
    thresholds: LogitsGateThresholds,
) -> Result<E2eLogitsGateReport, TestError> {
    compare_recording_with(
        ref_rec,
        format!("recording:{}", ref_rec.meta.model),
        format!("recording:{}", cand_rec.meta.model),
        thresholds,
        &|_| true,
        |name, _| decode_recording_step_checked(cand_rec, name),
    )
}

/// Compares two in-memory [`LogitsRecording`]s directly without disk I/O, producing a full
/// [`E2eLogitsGateReport`] with median/P95 KL, tail regret, and margin-stratified flips.
pub fn evaluate_e2e_logits_recordings(
    ref_rec: &LogitsRecording,
    cand_rec: &LogitsRecording,
    cos_threshold: f64,
    kl_threshold: f64,
) -> Result<E2eLogitsGateReport, TestError> {
    evaluate_e2e_logits_recordings_with_thresholds(
        ref_rec,
        cand_rec,
        LogitsGateThresholds::new(cos_threshold, kl_threshold),
    )
}

// ---------------------------------------------------------------------------
// First-class LogitsRecording (`kaze-edge test logits record | check`)
// ---------------------------------------------------------------------------

/// Metadata for a single recorded step inside a [`LogitsRecording`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogitsRecordingStepMeta {
    pub name: String,
    pub file: String,
    pub bytes: usize,
    pub sha256: String,
    pub argmax_token: usize,
}

/// Top-level `recording.json` metadata for `kaze-edge test logits record` / `check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogitsRecordingMeta {
    pub format_version: u32,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub prompt_tokens: Vec<i64>,
    pub teacher_tokens: Vec<i64>,
    pub vocab_size: usize,
    pub dtype: DType,
    pub steps: Vec<LogitsRecordingStepMeta>,
}

/// Frozen teacher-forced baseline logits recording (`recording.json` + per-step `.bin` payloads).
#[derive(Debug, Clone, PartialEq)]
pub struct LogitsRecording {
    pub meta: LogitsRecordingMeta,
    /// Step name -> raw little-endian bytes encoded in `meta.dtype`.
    pub step_bytes: BTreeMap<String, Vec<u8>>,
}

fn validate_safe_rel_file(file: &str) -> Result<(), TestError> {
    if file.is_empty()
        || file == "."
        || file == ".."
        || file.starts_with('.')
        || file.contains('/')
        || file.contains('\\')
        || file.contains(':')
        || file.contains("..")
        || file.contains('\0')
        || file.chars().any(char::is_control)
    {
        return Err(TestError::Invalid(format!("unsafe dump filename `{file}`")));
    }
    let mut comps = Path::new(file).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => Err(TestError::Invalid(format!("unsafe dump filename `{file}`"))),
    }
}

fn safe_dump_filename(name: &str, ext: &str) -> Result<String, TestError> {
    if name.trim().is_empty() || name.contains('\0') || name.contains("..") || name.chars().any(char::is_control) {
        return Err(TestError::Invalid(format!("unsafe tensor dump name `{name}`")));
    }
    let sanitized: String =
        name.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') { c } else { '_' }).collect();
    let trimmed = sanitized.trim_start_matches('.');
    if trimmed.is_empty() || trimmed.contains("..") {
        return Err(TestError::Invalid(format!("unsafe tensor dump name `{name}`")));
    }
    let file = format!("{trimmed}.{ext}");
    validate_safe_rel_file(&file)?;
    Ok(file)
}

fn canonical_step_order<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut keys: Vec<String> = names.cloned().collect();
    keys.sort_by(|a, b| step_sort_key(a).cmp(&step_sort_key(b)));
    keys
}

fn step_sort_key(name: &str) -> (u8, usize, &str) {
    if name == "prefill_last_logits" {
        return (0, 0, name);
    }
    if let Some(rest) = name.strip_prefix("step_").and_then(|s| s.strip_suffix("_logits")) {
        if let Ok(idx) = rest.parse::<usize>() {
            return (1, idx, name);
        }
    }
    (2, 0, name)
}

fn compute_argmax(vals: &[f64]) -> usize {
    vals.iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
        .map_or(0, |(i, _)| i)
}

fn build_recording_step_meta(
    name: &str,
    dtype: DType,
    vocab_size: usize,
    raw: &[u8],
) -> Result<LogitsRecordingStepMeta, TestError> {
    let expected_bytes = checked_bytes_for_elems_usize(dtype, vocab_size).ok_or_else(|| {
        TestError::Invalid(format!(
            "invalid vocab_size {vocab_size} for dtype `{dtype}` (odd packed element count or byte size overflow)"
        ))
    })?;
    if raw.len() != expected_bytes {
        return Err(TestError::Invalid(format!(
            "recorded step `{name}` has {} bytes, expected {expected_bytes} ({vocab_size} x {dtype})",
            raw.len()
        )));
    }
    let decoded = decode_to_f64(dtype, raw);
    let safe_file = safe_dump_filename(name, "bin")?;
    Ok(LogitsRecordingStepMeta {
        name: name.to_string(),
        file: safe_file,
        bytes: raw.len(),
        sha256: sha256_hex(raw),
        argmax_token: compute_argmax(&decoded),
    })
}

impl LogitsRecording {
    /// Constructs a validated [`LogitsRecording`] from raw little-endian step payloads.
    pub fn new(
        model: impl Into<String>,
        manifest_sha256: Option<String>,
        prompt_tokens: Vec<i64>,
        teacher_tokens: Vec<i64>,
        vocab_size: usize,
        dtype: DType,
        step_bytes: BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, TestError> {
        if vocab_size == 0 {
            return Err(TestError::Invalid("LogitsRecording vocab_size must be > 0".into()));
        }
        if step_bytes.is_empty() {
            return Err(TestError::Invalid("LogitsRecording must contain at least one step".into()));
        }
        let ordered = canonical_step_order(step_bytes.keys());
        let mut steps = Vec::with_capacity(ordered.len());
        for name in ordered {
            let raw = &step_bytes[&name];
            steps.push(build_recording_step_meta(&name, dtype, vocab_size, raw)?);
        }
        Ok(Self {
            meta: LogitsRecordingMeta {
                format_version: LOGITS_RECORDING_VERSION,
                model: model.into(),
                manifest_sha256,
                prompt_tokens,
                teacher_tokens,
                vocab_size,
                dtype,
                steps,
            },
            step_bytes,
        })
    }

    /// Constructs a [`LogitsRecording`] by encoding `f64` logits vectors as little-endian `f32`.
    pub fn from_f64_steps(
        model: impl Into<String>,
        manifest_sha256: Option<String>,
        prompt_tokens: Vec<i64>,
        teacher_tokens: Vec<i64>,
        vocab_size: usize,
        step_logits: &BTreeMap<String, Vec<f64>>,
    ) -> Result<Self, TestError> {
        let mut step_bytes = BTreeMap::new();
        for (name, vals) in step_logits {
            if vals.len() != vocab_size {
                return Err(TestError::Invalid(format!(
                    "step `{name}` has length {}, expected vocab_size={vocab_size}",
                    vals.len()
                )));
            }
            let raw: Vec<u8> = vals.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
            step_bytes.insert(name.clone(), raw);
        }
        Self::new(model, manifest_sha256, prompt_tokens, teacher_tokens, vocab_size, DType::F32, step_bytes)
    }

    /// Decodes the recorded logits for `name` into `Vec<f64>`.
    pub fn decode_step(&self, name: &str) -> Option<Vec<f64>> {
        self.step_bytes.get(name).map(|raw| decode_to_f64(self.meta.dtype, raw))
    }

    /// Returns the ordered step names recorded in `meta.steps`.
    pub fn step_names(&self) -> Vec<&str> {
        self.meta.steps.iter().map(|s| s.name.as_str()).collect()
    }
}

fn read_recording_meta(dir: &Path) -> Result<LogitsRecordingMeta, TestError> {
    let path = dir.join(LOGITS_RECORDING_META_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| TestError::Io(format!("read `{}`: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| TestError::Invalid(format!("parse `{}`: {e}", path.display())))
}

/// Writes a [`LogitsRecording`] (`recording.json` + SHA-256 pinned `.bin` files) to `dir`.
pub fn write_logits_recording(dir: &Path, recording: &LogitsRecording) -> Result<LogitsRecordingMeta, TestError> {
    if recording.meta.vocab_size == 0 {
        return Err(TestError::Invalid("LogitsRecording vocab_size must be > 0".into()));
    }
    if recording.step_bytes.is_empty() {
        return Err(TestError::Invalid("LogitsRecording has no step payloads".into()));
    }
    std::fs::create_dir_all(dir)
        .map_err(|e| TestError::Io(format!("create logits recording dir `{}`: {e}", dir.display())))?;

    let ordered: Vec<String> = if recording.meta.steps.is_empty() {
        canonical_step_order(recording.step_bytes.keys())
    } else {
        recording.meta.steps.iter().map(|s| s.name.clone()).collect()
    };

    let mut finalized_steps = Vec::with_capacity(ordered.len());
    for name in &ordered {
        let raw = recording
            .step_bytes
            .get(name)
            .ok_or_else(|| TestError::Invalid(format!("missing payload bytes for step `{name}`")))?;
        let step_meta = build_recording_step_meta(name, recording.meta.dtype, recording.meta.vocab_size, raw)?;
        let out_path = dir.join(&step_meta.file);
        std::fs::write(&out_path, raw).map_err(|e| TestError::Io(format!("write `{}`: {e}", out_path.display())))?;
        finalized_steps.push(step_meta);
    }

    let meta = LogitsRecordingMeta {
        format_version: LOGITS_RECORDING_VERSION,
        model: recording.meta.model.clone(),
        manifest_sha256: recording.meta.manifest_sha256.clone(),
        prompt_tokens: recording.meta.prompt_tokens.clone(),
        teacher_tokens: recording.meta.teacher_tokens.clone(),
        vocab_size: recording.meta.vocab_size,
        dtype: recording.meta.dtype,
        steps: finalized_steps,
    };

    let meta_path = dir.join(LOGITS_RECORDING_META_FILE);
    let text =
        serde_json::to_string_pretty(&meta).map_err(|e| TestError::Io(format!("serialize recording metadata: {e}")))?;
    std::fs::write(&meta_path, text).map_err(|e| TestError::Io(format!("write `{}`: {e}", meta_path.display())))?;
    Ok(meta)
}

/// Reads and SHA-256 verifies a frozen [`LogitsRecording`] from `dir`.
pub fn read_logits_recording(dir: &Path) -> Result<LogitsRecording, TestError> {
    let meta = read_recording_meta(dir)?;
    if meta.format_version != LOGITS_RECORDING_VERSION {
        return Err(TestError::Invalid(format!(
            "unsupported logits recording format_version {} (expected {LOGITS_RECORDING_VERSION})",
            meta.format_version
        )));
    }
    if meta.vocab_size == 0 {
        return Err(TestError::Invalid("logits recording has vocab_size == 0".into()));
    }
    if meta.steps.is_empty() {
        return Err(TestError::Invalid("logits recording contains no steps".into()));
    }
    let expected_bytes = checked_bytes_for_elems_usize(meta.dtype, meta.vocab_size).ok_or_else(|| {
        TestError::Invalid(format!(
            "invalid vocab_size {} for dtype `{}` (odd packed element count or byte size overflow)",
            meta.vocab_size, meta.dtype
        ))
    })?;

    let mut step_bytes = BTreeMap::new();
    for step in &meta.steps {
        validate_safe_rel_file(&step.file)?;
        let path = dir.join(&step.file);
        let raw = std::fs::read(&path)
            .map_err(|e| TestError::Io(format!("read recorded logits `{}`: {e}", path.display())))?;
        if raw.len() != step.bytes || raw.len() != expected_bytes {
            return Err(TestError::Invalid(format!(
                "recorded step `{}` size mismatch: got {} B, meta={} B, expected={expected_bytes} B",
                step.name,
                raw.len(),
                step.bytes
            )));
        }
        let actual_sha = sha256_hex(&raw);
        if actual_sha != step.sha256.to_ascii_lowercase() {
            return Err(TestError::Invalid(format!(
                "recorded step `{}` SHA-256 mismatch: expected {}, got {actual_sha}",
                step.name, step.sha256
            )));
        }
        step_bytes.insert(step.name.clone(), raw);
    }

    Ok(LogitsRecording { meta, step_bytes })
}

/// Checks in-memory candidate logits against a frozen [`LogitsRecording`] using full [`LogitsGateThresholds`].
pub fn check_logits_recording_with_thresholds(
    recording: &LogitsRecording,
    cand_logits: &BTreeMap<String, Vec<f64>>,
    thresholds: LogitsGateThresholds,
) -> Result<E2eLogitsGateReport, TestError> {
    compare_recording_with(
        recording,
        format!("recording:{}", recording.meta.model),
        "candidate".to_string(),
        thresholds,
        &|_| true,
        |key, _| Ok(cand_logits.get(key).cloned()),
    )
}

/// Checks in-memory candidate logits against a frozen [`LogitsRecording`], producing a full
/// [`E2eLogitsGateReport`] with median/P95 KL, tail regret, and margin-stratified confident flips.
pub fn check_logits_recording(
    recording: &LogitsRecording,
    cand_logits: &BTreeMap<String, Vec<f64>>,
    cos_threshold: f64,
    kl_threshold: f64,
) -> Result<E2eLogitsGateReport, TestError> {
    check_logits_recording_with_thresholds(
        recording,
        cand_logits,
        LogitsGateThresholds::new(cos_threshold, kl_threshold),
    )
}
