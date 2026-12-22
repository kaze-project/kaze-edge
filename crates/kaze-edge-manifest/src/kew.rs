//! `.kew` (Kaze-Edge Weights) 4096B-aligned weight container index schema.
//!
//! Shared between `kaze-edge-manifest` (Rule 8 alignment verification) and
//! `kaze-edge-mem` (`kaze-edge pack` writer and zero-copy `O_DIRECT` reader).

use crate::expr::{ConstValue, Dim};
use crate::sha256::{sha256_hex, Sha256};
use crate::types::{
    ArchModuleSource, BindEntry, BufferKind, DType, Manifest, ModuleTarget, OpSpec, ProgramSpec, WorkerSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Required byte alignment for `.kew` entries (`O_DIRECT` physical block size).
pub const KEW_ALIGN_BYTES: u64 = 4096;

/// Current `.kew` index format version.
pub const KEW_FORMAT_VERSION: u32 = 1;

/// Standard index filename inside a `.kew` directory.
pub const KEW_INDEX_FILENAME: &str = "index.json";

/// Upper bound (`64 MiB`) on `.safetensors` JSON header allocation during Rule 8 / digest scans.
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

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
    /// Byte offset inside the shard (MUST be a multiple of `align_bytes`, starting at `0`).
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
    /// Optional SHA-256 digest of the source `.safetensors` shard headers & file sizes used to
    /// materialize this `.kew` cache (verified fail-closed whenever source `.safetensors` are
    /// present alongside `--kew-cache`, while allowing standalone `--weights <kew_dir>` loading).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_digest: Option<String>,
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
    CalibValue(ConstValue),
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
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    arch_sources: &'a BTreeMap<String, ArchModuleSource>,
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
    derive_workers: BTreeMap<&'a str, &'a WorkerSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_ops: BTreeMap<&'a str, &'a OpSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_modules: BTreeMap<&'a str, KewDeriveModuleFingerprint<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    derive_constants: Option<&'a BTreeMap<String, ConstValue>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    derive_calib: BTreeMap<&'a str, ConstValue>,
}

/// Optional external context bound into a `.kew` weights fingerprint so calibration overrides
/// and source `.safetensors` header/size changes invalidate stale `.kew` caches fail-closed.
#[derive(Debug, Clone, Default)]
pub struct KewFingerprintContext<'a> {
    /// Resolved calibration values (e.g. from `machine.resolve_calib(&manifest.calib)` plus CLI
    /// overrides). When `None`, falls back to `manifest.calib[..].default`.
    pub resolved_calib: Option<&'a BTreeMap<String, ConstValue>>,
    /// Optional SHA-256 hex digest of source `.safetensors` headers & file sizes (computed via
    /// [`safetensors_sources_digest`]).
    pub source_digest: Option<&'a str>,
}

/// Computes a deterministic SHA-256 hex digest over the filenames, file sizes, and raw JSON
/// headers of all `.safetensors` shards in `weights_dir` and optional `draft_weights_dir`.
///
/// Reads only the 8-byte header lengths and JSON headers (zero bulk tensor I/O; headers capped
/// at [`MAX_SAFETENSORS_HEADER_BYTES`]). Returns `Ok(None)` when neither path contains any
/// `.safetensors` shards.
pub fn safetensors_sources_digest(
    weights_dir: Option<&Path>,
    draft_weights_dir: Option<&Path>,
) -> Result<Option<String>, String> {
    safetensors_sources_digest_with_overlays(weights_dir, draft_weights_dir, &[])
}

/// Computes a deterministic SHA-256 hex digest over the filenames, file sizes, and raw JSON
/// headers of all `.safetensors` shards in `weights_dir`, optional `draft_weights_dir`, and
/// optional prefixed `weight_overlays` (`(prefix, dir)` pairs sorted deterministically).
///
/// Each source class is domain-separated (`base\0`, `draft\0`, and `overlay\0{prefix}\0`) so
/// cross-source collisions or overlay renamings invalidate stale `.kew` caches fail-closed.
/// Reads only 8-byte header lengths and JSON headers (zero bulk tensor I/O; headers capped at
/// [`MAX_SAFETENSORS_HEADER_BYTES`]). Returns `Ok(None)` when no path contains `.safetensors`
/// shards.
pub fn safetensors_sources_digest_with_overlays(
    weights_dir: Option<&Path>,
    draft_weights_dir: Option<&Path>,
    weight_overlays: &[(String, PathBuf)],
) -> Result<Option<String>, String> {
    let mut hasher = Sha256::new();
    let mut shard_count = 0usize;

    let mut hash_dir = |tag: &[u8], path: &Path| -> Result<(), String> {
        let files = collect_safetensors_files(path)?;
        for fpath in files {
            let mut f = File::open(&fpath).map_err(|e| format!("{}: {e}", fpath.display()))?;
            let file_len = f.metadata().map_err(|e| format!("{}: {e}", fpath.display()))?.len();
            let mut hdr_len_bytes = [0u8; 8];
            f.read_exact(&mut hdr_len_bytes).map_err(|e| format!("{}: header length: {e}", fpath.display()))?;
            let hdr_len = u64::from_le_bytes(hdr_len_bytes);
            if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES || hdr_len > file_len.saturating_sub(8) {
                return Err(format!(
                    "{}: invalid safetensors header length {hdr_len} (file_len={file_len}, cap={MAX_SAFETENSORS_HEADER_BYTES})",
                    fpath.display()
                ));
            }
            let mut hdr_buf = vec![0u8; hdr_len as usize];
            f.read_exact(&mut hdr_buf).map_err(|e| format!("{}: header body: {e}", fpath.display()))?;

            let fname = fpath.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            hasher.update(tag);
            hasher.update(&(fname.len() as u64).to_le_bytes());
            hasher.update(fname.as_bytes());
            hasher.update(&file_len.to_le_bytes());
            hasher.update(&hdr_len.to_le_bytes());
            hasher.update(&hdr_buf);
            shard_count += 1;
        }
        Ok(())
    };

    if let Some(path) = weights_dir {
        hash_dir(b"base\0", path)?;
    }
    if let Some(path) = draft_weights_dir {
        hash_dir(b"draft\0", path)?;
    }

    if !weight_overlays.is_empty() {
        let mut sorted_overlays: Vec<(&str, &Path)> =
            weight_overlays.iter().map(|(prefix, dir)| (prefix.as_str(), dir.as_path())).collect();
        sorted_overlays.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.as_os_str().cmp(b.1.as_os_str())));
        for (prefix, dir) in sorted_overlays {
            let mut tag = Vec::with_capacity(8 + prefix.len() + 1);
            tag.extend_from_slice(b"overlay\0");
            tag.extend_from_slice(prefix.as_bytes());
            tag.push(0);
            hash_dir(&tag, dir)?;
        }
    }

    if shard_count == 0 {
        Ok(None)
    } else {
        Ok(Some(hasher.finalize_hex()))
    }
}

fn collect_safetensors_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    if path.is_file() {
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            files.push(path.to_path_buf());
        }
    } else if path.is_dir() {
        for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|ext| ext == "safetensors") {
                files.push(p);
            }
        }
        files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    } else {
        return Err(format!("path `{}` does not exist", path.display()));
    }
    Ok(files)
}

fn collect_op_and_modules<'a>(
    manifest: &'a Manifest,
    op_name: &'a str,
    derive_ops: &mut BTreeMap<&'a str, &'a OpSpec>,
    derive_modules: &mut BTreeMap<&'a str, KewDeriveModuleFingerprint<'a>>,
) {
    if let Some(op_spec) = manifest.ops.get(op_name) {
        derive_ops.insert(op_name, op_spec);
        for launch in &op_spec.implementation.launches {
            if let Some(mname) = launch.module() {
                if let Some(mspec) = manifest.modules.get(mname) {
                    derive_modules.insert(
                        mname,
                        KewDeriveModuleFingerprint {
                            target: mspec.target,
                            sha256: mspec.sha256.as_str(),
                            arch_sources: &mspec.arch_sources,
                        },
                    );
                }
            }
        }
    }
}

/// Computes the deterministic SHA-256 fingerprint over the exact manifest subset that determines
/// the bytes materialized inside a `.kew` cache for `buffer_names` (using default manifest
/// calibration constants and no source `.safetensors` digest).
///
/// Prefer [`kew_weights_fingerprint_with_context`] whenever resolved `machine.toml` calibration
/// values or source `.safetensors` directories are available.
pub fn kew_weights_fingerprint<'a>(
    manifest: &'a Manifest,
    buffer_names: impl IntoIterator<Item = &'a str>,
    derive_completed: bool,
) -> String {
    kew_weights_fingerprint_with_context(manifest, buffer_names, derive_completed, &KewFingerprintContext::default())
}

/// Computes the deterministic SHA-256 fingerprint over the exact manifest subset plus optional
/// `resolved_calib` (`ctx.resolved_calib`).
///
/// - `ctx.source_digest` is tracked separately on [`KewIndex::source_digest`] so standalone
///   `--weights <kew_dir>` loads succeed without the source `.safetensors` directory while
///   paired `--weights <st_dir> --kew-cache <kew_dir>` runs still invalidate fail-closed on
///   `.safetensors` edits.
/// - When `derive_completed == false`, hashes `model` and each packed buffer's `(kind, dtype,
///   resolved_shape, bind)` (with `Dim::Calib` resolved from `ctx.resolved_calib` or default).
/// - When `derive_completed == true`, additionally hashes all `Weight`/`Source` buffers, all
///   `derive: true` programs, every op and module `(target, sha256)` invoked directly OR via
///   `derive` `active_workers` / `triggers_worker` (including worker `cpu_cabi` `.so` SHA-256s),
///   and `constants` / resolved `calib`.
pub fn kew_weights_fingerprint_with_context<'a>(
    manifest: &'a Manifest,
    buffer_names: impl IntoIterator<Item = &'a str>,
    derive_completed: bool,
    ctx: &KewFingerprintContext<'_>,
) -> String {
    let mut target_bufs: BTreeSet<&'a str> = buffer_names.into_iter().collect();
    if derive_completed {
        for (bname, bspec) in &manifest.buffers {
            if matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
                target_bufs.insert(bname.as_str());
            }
        }
    }

    let resolve_calib_val = |cname: &str| -> Option<ConstValue> {
        ctx.resolved_calib
            .and_then(|m| m.get(cname).copied())
            .or_else(|| manifest.calib.get(cname).map(|spec| spec.default))
    };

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
                    Dim::Calib { calib } => match resolve_calib_val(calib) {
                        Some(val) => ResolvedKewDim::CalibValue(val),
                        None => ResolvedKewDim::Calib(calib.as_str()),
                    },
                })
                .collect();
            KewBufferFingerprint { kind: bspec.kind, dtype: bspec.dtype, shape, bind: &bspec.bind }
        });
        buffers.insert(bname, entry);
    }

    let mut derive_programs = BTreeMap::new();
    let mut derive_workers = BTreeMap::new();
    let mut derive_ops = BTreeMap::new();
    let mut derive_modules = BTreeMap::new();
    let mut derive_constants = None;
    let mut derive_calib = BTreeMap::new();

    if derive_completed {
        for (pname, pspec) in &manifest.programs {
            if pspec.derive {
                derive_programs.insert(pname.as_str(), pspec);
                let mut worker_names: BTreeSet<&'a str> = pspec.active_workers.iter().map(String::as_str).collect();
                for call in &pspec.calls {
                    collect_op_and_modules(manifest, call.op.as_str(), &mut derive_ops, &mut derive_modules);
                    if let Some(wname) = call.triggers_worker.as_deref() {
                        worker_names.insert(wname);
                    }
                }
                for wname in worker_names {
                    if let Some(wspec) = manifest.workers.get(wname) {
                        derive_workers.insert(wname, wspec);
                        collect_op_and_modules(manifest, wspec.op.as_str(), &mut derive_ops, &mut derive_modules);
                    }
                }
            }
        }
        derive_constants = Some(&manifest.constants);
        for (cname, cspec) in &manifest.calib {
            let val = ctx.resolved_calib.and_then(|m| m.get(cname).copied()).unwrap_or(cspec.default);
            derive_calib.insert(cname.as_str(), val);
        }
    }

    let payload = KewFingerprintPayload {
        format_version: KEW_FORMAT_VERSION,
        model: manifest.model.as_str(),
        derive_completed,
        buffers,
        derive_programs,
        derive_workers,
        derive_ops,
        derive_modules,
        derive_constants,
        derive_calib,
    };
    let bytes = serde_json::to_vec(&payload).expect("kew fingerprint payload serializes canonically");
    sha256_hex(&bytes)
}

/// Validates that `kew.manifest_sha256` is present and matches `manifest`'s weight/derive
/// fingerprint (using default calibration and no source digest).
///
/// Prefer [`kew_fingerprint_matches_with_context`] whenever resolved `machine.toml` calibration
/// values or source `.safetensors` directories are available.
pub fn kew_fingerprint_matches(kew: &KewIndex, manifest: &Manifest) -> Result<(), String> {
    kew_fingerprint_matches_with_context(kew, manifest, &KewFingerprintContext::default())
}

/// Validates that `kew.manifest_sha256` matches `manifest`'s weight/derive fingerprint under
/// `ctx.resolved_calib`, and whenever `ctx.source_digest` is `Some`, fails closed unless
/// `kew.source_digest` matches it exactly.
pub fn kew_fingerprint_matches_with_context(
    kew: &KewIndex,
    manifest: &Manifest,
    ctx: &KewFingerprintContext<'_>,
) -> Result<(), String> {
    let weights_fp = kew_weights_fingerprint_with_context(
        manifest,
        kew.buffers.keys().map(String::as_str),
        kew.derive_completed,
        ctx,
    );
    let Some(actual) = kew.manifest_sha256.as_deref() else {
        return Err(format!(".kew index is missing required `manifest_sha256` (expected `{weights_fp}`)"));
    };
    if !actual.eq_ignore_ascii_case(&weights_fp) {
        return Err(format!(
            ".kew manifest_sha256 `{actual}` does not match manifest weight fingerprint `{weights_fp}`"
        ));
    }
    if let Some(expected_src) = ctx.source_digest {
        match kew.source_digest.as_deref() {
            Some(actual_src) if actual_src.eq_ignore_ascii_case(expected_src) => {}
            Some(actual_src) => {
                return Err(format!(
                    ".kew source_digest `{actual_src}` does not match source `.safetensors` digest `{expected_src}`; re-run `kaze-edge pack`"
                ));
            }
            None => {
                return Err(format!(
                    ".kew index is missing required `source_digest` for source `.safetensors` digest `{expected_src}`; re-run `kaze-edge pack`"
                ));
            }
        }
    }
    Ok(())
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
