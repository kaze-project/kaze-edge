//! `.kew` (Kern-Edge Weights) 4096B-aligned weight container index schema.
//!
//! Shared between `kern-edge-manifest` (Rule 8 alignment verification) and
//! `kern-edge-mem` (`kern-edge pack` writer and zero-copy `O_DIRECT` reader).

use crate::types::DType;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    /// Optional SHA-256 fingerprint of the manifest JSON used to produce this `.kew` cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub shards: Vec<KewShardMeta>,
    pub buffers: BTreeMap<String, KewBufferEntry>,
}

fn is_false(b: &bool) -> bool {
    !*b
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
