//! `.kew` (Kern-Edge Weights) 4096B-aligned weight container index schema.
//!
//! Shared between `kern-edge-manifest` (Rule 8 alignment verification) and
//! `kern-edge-mem` (`kern-edge pack` writer and zero-copy `O_DIRECT` reader).

use crate::expr::{ConstValue, Dim};
use crate::sha256::sha256_hex;
use crate::types::{BindEntry, BufferKind, DType, Manifest, ModuleTarget, OpSpec, ProgramSpec};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Required byte alignment for `.kew` entries (`O_DIRECT` physical block size).
pub const KEW_ALIGN_BYTES: u64 = 4096;

/// Current `.kew` index format version.
pub const KEW_FORMAT_VERSION: u32 = 1;

/// Standard index filename inside a `.kew` directory.
pub const KEW_INDEX_FILENAME: &str = "index.json";

/// Metadata for a single `.kew` binary shard file (`<= 8 GiB` recommended).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KewShardMeta {
    pub file: String,
    pub total_bytes: u64,
}

/// Metadata for one manifest buffer packed into a `.kew` shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KewBufferEntry {
    /// Index into [`KewIndex::shards`].
    pub shard: usize,
    /// Byte offset inside the shard (MUST be a multiple of `align_bytes`, >= 4096).
    pub offset: u64,
    /// Exact logical tensor byte length matching the manifest buffer size.
    pub logical_bytes: u64,
    /// Padded on-disk byte length (MUST be a multiple of `align_bytes`, >= `logical_bytes`).
    pub disk_bytes: u64,
    /// Element dtype of the packed buffer.
    pub dtype: DType,
    /// Optional SHA-256 of the logical bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Top-level `index.json` for a `.kew` local materialized weight cache directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KewIndex {
    pub format_version: u32,
    pub model: String,
    pub align_bytes: u64,
    /// True when packed selectively (e.g. `--only-tier nvme_direct`); unpacked buffers fall back
    /// transparently to the original `.safetensors` checkpoint.
    #[serde(default, skip_serializing_if = "is_false")]
    pub partial: bool,
    /// True when `derive` programs were executed offline and post-`derive` final `weight` buffers
    /// are stored directly in this `.kew` cache (allowing load-time `derive` to be skipped).
    #[serde(default, skip_serializing_if = "is_false")]
    pub derive_completed: bool,
    /// Deterministic SHA-256 fingerprint binding this `.kew` cache to the materialized weight
    /// declarations (and `derive` graph/modules when `derive_completed == true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub shards: Vec<KewShardMeta>,
    pub buffers: BTreeMap<String, KewBufferEntry>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Computes the deterministic SHA-256 hex digest of `manifest`'s canonical JSON serialization.
pub fn canonical_manifest_sha256(manifest: &Manifest) -> String {
    let bytes = serde_json::to_vec(manifest).expect("manifest serializes canonically");
    sha256_hex(&bytes)
}

#[derive(Serialize)]
enum ResolvedKewDim<'a> {
    Const(u64),
    ResolvedConst(ConstValue),
    Ident(&'a str),
    CalibDefault(ConstValue),
    Calib(&'a str),
}

#[derive(Serialize)]
struct KewBufferFingerprint<'a> {
    kind: BufferKind,
    dtype: DType,
    shape: Vec<ResolvedKewDim<'a>>,
    bind: &'a [BindEntry],
}

#[derive(Serialize)]
struct KewDeriveModuleFingerprint<'a> {
    target: ModuleTarget,
    sha256: &'a str,
}

#[derive(Serialize)]
struct KewFingerprintPayload<'a> {
    format_version: u32,
    model: &'a str,
    derive_completed: bool,
    buffers: BTreeMap<&'a str, Option<KewBufferFingerprint<'a>>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_programs: BTreeMap<&'a str, &'a ProgramSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_ops: BTreeMap<&'a str, &'a OpSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_modules: BTreeMap<&'a str, KewDeriveModuleFingerprint<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    derive_constants: Option<&'a BTreeMap<String, ConstValue>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_calib_defaults: BTreeMap<&'a str, ConstValue>,
}

/// Computes the deterministic SHA-256 fingerprint over the exact manifest subset that determines
/// the bytes materialized inside a `.kew` cache for `buffer_names`.
///
/// - When `derive_completed == false`, hashes `model` plus each packed buffer's `(kind, dtype,
///   resolved_shape, bind)`. Editing compute kernels (`prefill`/`decode`/`spec_decode`), VMM
///   cache sizes, or `uva`/`dma` graphs leaves this fingerprint unchanged so `.kew` caches can be
///   shared across `kern-edge test span` and `kern-edge bench --compare` without repacking.
/// - When `derive_completed == true`, additionally hashes all `Weight`/`Source` buffers, all
///   `derive: true` programs, every op and module `(target, sha256)` invoked by `derive`, and
///   constants/calib defaults so any change to `derive` inputs or kernels still fails closed.
pub fn kew_weights_fingerprint<'a>(
    manifest: &'a Manifest,
    buffer_names: impl IntoIterator<Item = &'a str>,
    derive_completed: bool,
) -> String {
    let mut target_bufs: BTreeSet<&'a str> = buffer_names.into_iter().collect();
    if derive_completed {
        for (bname, bspec) in &manifest.buffers {
            if matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
                target_bufs.insert(bname.as_str());
            }
        }
    }

    let mut buffers = BTreeMap::new();
    for bname in target_bufs {
        let entry = manifest.buffers.get(bname).map(|bspec| {
            let shape = bspec
                .shape
                .iter()
                .map(|dim| match dim {
                    Dim::Const(v) => ResolvedKewDim::Const(*v),
                    Dim::Ident(name) => match manifest.constants.get(name) {
                        Some(cv) => ResolvedKewDim::ResolvedConst(*cv),
                        None => ResolvedKewDim::Ident(name.as_str()),
                    },
                    Dim::Calib { calib } => match manifest.calib.get(calib) {
                        Some(spec) => ResolvedKewDim::CalibDefault(spec.default),
                        None => ResolvedKewDim::Calib(calib.as_str()),
                    },
                })
                .collect();
            KewBufferFingerprint { kind: bspec.kind, dtype: bspec.dtype, shape, bind: &bspec.bind }
        });
        buffers.insert(bname, entry);
    }

    let mut derive_programs = BTreeMap::new();
    let mut derive_ops = BTreeMap::new();
    let mut derive_modules = BTreeMap::new();
    let mut derive_constants = None;
    let mut derive_calib_defaults = BTreeMap::new();

    if derive_completed {
        for (pname, pspec) in &manifest.programs {
            if pspec.derive {
                derive_programs.insert(pname.as_str(), pspec);
                for call in &pspec.calls {
                    if let Some(op_spec) = manifest.ops.get(&call.op) {
                        derive_ops.insert(call.op.as_str(), op_spec);
                        for launch in &op_spec.implementation.launches {
                            if let Some(mname) = launch.module() {
                                if let Some(mspec) = manifest.modules.get(mname) {
                                    derive_modules.insert(
                                        mname,
                                        KewDeriveModuleFingerprint {
                                            target: mspec.target,
                                            sha256: mspec.sha256.as_str(),
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        derive_constants = Some(&manifest.constants);
        for (cname, cspec) in &manifest.calib {
            derive_calib_defaults.insert(cname.as_str(), cspec.default);
        }
    }

    let payload = KewFingerprintPayload {
        format_version: KEW_FORMAT_VERSION,
        model: manifest.model.as_str(),
        derive_completed,
        buffers,
        derive_programs,
        derive_ops,
        derive_modules,
        derive_constants,
        derive_calib_defaults,
    };
    let bytes = serde_json::to_vec(&payload).expect("kew fingerprint payload serializes canonically");
    sha256_hex(&bytes)
}

/// Validates that `kew.manifest_sha256` is present and matches `manifest`'s weight/derive
/// fingerprint (or, for backwards compatibility with caller-supplied file digests, either
/// [`canonical_manifest_sha256`] or `expected_manifest_sha256`).
pub fn kew_fingerprint_matches(
    kew: &KewIndex,
    manifest: &Manifest,
    expected_manifest_sha256: Option<&str>,
) -> Result<(), String> {
    let weights_fp = kew_weights_fingerprint(manifest, kew.buffers.keys().map(String::as_str), kew.derive_completed);
    let Some(actual) = kew.manifest_sha256.as_deref() else {
        return Err(format!(".kew index is missing required `manifest_sha256` (expected `{weights_fp}`)"));
    };
    if actual.eq_ignore_ascii_case(&weights_fp) {
        return Ok(());
    }
    let canonical = canonical_manifest_sha256(manifest);
    if actual.eq_ignore_ascii_case(&canonical) {
        return Ok(());
    }
    if expected_manifest_sha256.is_some_and(|exp| actual.eq_ignore_ascii_case(exp)) {
        return Ok(());
    }
    Err(format!(".kew manifest_sha256 `{actual}` does not match manifest weight fingerprint `{weights_fp}`"))
}

impl KewIndex {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let content = std::fs::read_to_string(path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        let idx: Self =
            serde_json::from_str(&content).map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
        if idx.format_version != KEW_FORMAT_VERSION {
            return Err(format!(
                "unsupported .kew format_version {} (expected {KEW_FORMAT_VERSION})",
                idx.format_version
            ));
        }
        Ok(idx)
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}
