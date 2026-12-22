//! Pure-CPU parser, core data model (`edge-1`), expression evaluator, `machine.toml` schema,
//! memory layout & `PackPlan` helpers, pure-Rust SHA-256, `Verified -> Protocol` typestates,
//! `schemars` JSON Schema generation, and 8-rule Fail-Closed static verifier for `kaze-edge`.

#![forbid(unsafe_code)]

pub mod contract;
pub mod cubin_abi;
pub mod expr;
pub mod kew;
pub mod layout;
pub mod machine;
pub mod protocol;
pub mod sha256;
pub mod types;
pub mod verify;

pub use contract::{
    render_contract_markdown, HardConstraints, RuntimeContract, BYTE_POOL_MIN_BYTES, CONTROL_PLANE_VERSION,
    CPU_ABI_VERSION, CPU_CTX_BYTES, PACK_DEFAULT_WIDTH_BYTES,
};
pub use cubin_abi::{
    has_elf64_section_table, parse_cubin_abi_bytes, verify_cubin_module_abi, CubinAbiInfo, CubinKernelAbi,
    CubinKernelParam, EIATTR_KPARAM_INFO, EIATTR_PARAM_CBANK,
};

pub use expr::{ConstValue, Dim, EvalEnv, EvalError, Expr, IntervalEnv};
pub use kew::{
    canonical_manifest_sha256, kew_fingerprint_matches, kew_fingerprint_matches_with_context, kew_weights_fingerprint,
    kew_weights_fingerprint_with_context, safetensors_sources_digest, safetensors_sources_digest_with_overlays,
    KewBufferEntry, KewFingerprintContext, KewIndex, KewShardMeta, KEW_ALIGN_BYTES, KEW_FORMAT_VERSION,
    KEW_INDEX_FILENAME, MAX_SAFETENSORS_HEADER_BYTES,
};
pub use layout::{
    abi_param_descriptors, abi_param_sizes, align_up, buffer_allocation_order_key, build_eval_maps, compute_layout,
    compute_layout_with_calib, effective_buffer_align, launch_var_bounds, resolve_buffer_bytes, resolve_scratch_bytes,
    resolve_shape_bytes, AbiParamDesc, ArenaLayout, BufferLayout, LayoutError, MemoryLayout, PackFieldPlan, PackPlan,
    DEFAULT_BUFFER_ALIGN, MAILBOX_CACHE_LINE_BYTES, NVME_DIRECT_ALIGN_BYTES,
};
pub use machine::{BandwidthInfo, GpuInfo, HostInfo, MachineConfig, MachineError, P2pLinkInfo, MACHINE_SCHEMA_VERSION};
pub use protocol::{
    derive_written_buffers, normalize_vars, program_reads_buffer, program_reads_buffer_unconditional,
    program_writes_buffer_unconditional, program_written_buffers, validate_graph_bucket_vars, FilledBuffer,
    ForwardProgram, IndexTable, LogitsLayout, Protocol, ProtocolError, StateInfo, VarBound, Verified,
    VerifiedLoadError,
};
pub use sha256::{sha256_file, sha256_hex, Sha256};
pub use types::*;
pub use verify::{
    arena_matches_constraint, is_known_extern, parse_arena_tier_name, parse_memop, resolve_arena_tier,
    validate_relative_artifact_path, verify_artifacts, verify_artifacts_detailed, verify_artifacts_with_context,
    verify_artifacts_with_options, ArtifactCheckOptions, MemOpInfo, ModuleAbiHook, KNOWN_EXTERN_OPS,
};

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt;
use std::path::Path;
use thiserror::Error;

/// Errors returned when loading or parsing a `manifest.json`.
#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("failed to read manifest `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
}

/// Diagnostic emitted by [`verify`] or [`verify_artifacts`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyDiagnostic {
    /// Static verification rule identifier (e.g. `"E01_UNUSED_DECL"`, `"E03_FALSE_SHARING"`).
    pub code: Cow<'static, str>,
    /// Path into the manifest where the error occurred (e.g. `"programs.decode.calls[6]"`).
    pub location: String,
    /// Human-readable actionable diagnostic message.
    pub message: String,
}

impl fmt::Display for VerifyDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}: {}", self.code, self.location, self.message)
    }
}

/// Structured binary ABI mismatch emitted by offline `.cubin` `.nv.info.<entry>` or `cpu_cabi` `.so` checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbiMismatch {
    pub op: String,
    pub param_idx: usize,
    pub manifest_bytes: u32,
    pub binary_bytes: u32,
    pub offset: u32,
}

/// Collection of all Fail-Closed static verification errors, warnings, and ABI mismatches reported together.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub struct VerifyReport {
    pub errors: Vec<VerifyDiagnostic>,
    #[serde(default)]
    pub warnings: Vec<VerifyDiagnostic>,
    #[serde(default)]
    pub abi_mismatches: Vec<AbiMismatch>,
}

impl VerifyReport {
    pub fn new() -> Self {
        Self { errors: Vec::new(), warnings: Vec::new(), abi_mismatches: Vec::new() }
    }

    pub fn push(&mut self, code: &'static str, location: impl Into<String>, message: impl Into<String>) {
        self.errors.push(VerifyDiagnostic {
            code: Cow::Borrowed(code),
            location: location.into(),
            message: message.into(),
        });
    }

    pub fn push_warning(&mut self, code: &'static str, location: impl Into<String>, message: impl Into<String>) {
        self.warnings.push(VerifyDiagnostic {
            code: Cow::Borrowed(code),
            location: location.into(),
            message: message.into(),
        });
    }

    pub fn push_abi_mismatch(&mut self, mismatch: AbiMismatch) {
        self.abi_mismatches.push(mismatch);
    }

    /// Returns `true` when there are zero errors and zero ABI mismatches (warnings do not fail).
    pub fn is_empty(&self) -> bool {
        self.errors.is_empty() && self.abi_mismatches.is_empty()
    }

    pub fn has_code(&self, code: &str) -> bool {
        self.errors.iter().any(|e| e.code == code)
    }
}

impl Default for VerifyReport {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for VerifyReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, err) in self.errors.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{err}")?;
        }
        Ok(())
    }
}

impl Manifest {
    /// Logical VRAM device declared by a buffer or state argument, before allocation.
    pub fn arg_device(&self, arg: &CallArg) -> Option<u32> {
        let arena = match arg {
            CallArg::Buf { buf, .. } => self.buffers.get(buf)?.arena.as_str(),
            CallArg::State { state, .. } => self.states.get(state)?.arena(),
            _ => return None,
        };
        self.arenas.get(arena).and_then(Arena::device)
    }

    /// Select the same device for static hardware checks and kernel dispatch. A live
    /// allocation can refine a declared arena. Host-only calls use the primary device.
    pub fn call_target_device(&self, call: &Call, primary: u32, actual: impl Fn(&CallArg) -> Option<u32>) -> u32 {
        call.args.iter().find_map(|arg| actual(arg).or_else(|| self.arg_device(arg))).unwrap_or(primary)
    }

    /// Parses a `manifest.json` string strictly (`#[serde(deny_unknown_fields)]`).
    pub fn from_json_str(input: &str) -> Result<Self, ManifestError> {
        Ok(serde_json::from_str(input)?)
    }

    /// Reads and parses a `manifest.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, ManifestError> {
        let content = std::fs::read_to_string(path)
            .map_err(|source| ManifestError::Io { path: path.display().to_string(), source })?;
        Self::from_json_str(&content)
    }
}

/// Runs pure-CPU Fail-Closed static verification (Rules 1–7) on `manifest`, returning a
/// [`Verified`] typestate handle on success.
/// Call [`verify_artifacts`] in addition for Rule 8 (binary SHA-256 & `.kew` 4096B alignment).
pub fn verify(manifest: &Manifest, machine: Option<&MachineConfig>) -> Result<Verified, VerifyReport> {
    verify_with_gpu_ordinals(manifest, machine, &[])
}

/// Verify using the logical-to-physical CUDA ordinal list supplied to allocation.
/// Without explicit ordinals, a single logical GPU uses the calibrated primary.
pub fn verify_with_gpu_ordinals(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    gpu_ordinals: &[u32],
) -> Result<Verified, VerifyReport> {
    verify::verify_manifest_with_gpu_ordinals(manifest, machine, gpu_ordinals)?;
    Ok(Verified::new_unchecked(manifest.clone()))
}

/// Generates the publishable JSON Schema projection of `Manifest` (`edge-1`).
pub fn json_schema() -> serde_json::Value {
    let mut v = serde_json::to_value(schemars::schema_for!(Manifest)).expect("manifest schema serializes");
    if let Some(obj) = v.as_object_mut() {
        obj.insert("title".into(), "kaze-edge manifest edge-1".into());
        if let Some(sv) = obj
            .get_mut("properties")
            .and_then(serde_json::Value::as_object_mut)
            .and_then(|p| p.get_mut("schema_version"))
            .and_then(serde_json::Value::as_object_mut)
        {
            sv.insert("const".into(), SCHEMA_VERSION.into());
        }
    }
    v
}

/// Generates the canonical pretty-printed JSON Schema string (with trailing newline).
pub fn json_schema_pretty() -> String {
    let mut s = serde_json::to_string_pretty(&json_schema()).expect("manifest schema serializes");
    s.push('\n');
    s
}
