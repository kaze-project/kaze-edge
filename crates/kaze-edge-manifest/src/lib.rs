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

pub use expr::{ConstValue, Dim, EvalEnv, EvalError, Expr};
pub use kew::{
    canonical_manifest_sha256, kew_fingerprint_matches, kew_fingerprint_matches_with_context, kew_weights_fingerprint,
    kew_weights_fingerprint_with_context, safetensors_sources_digest, KewBufferEntry, KewFingerprintContext, KewIndex,
    KewShardMeta, KEW_ALIGN_BYTES, KEW_FORMAT_VERSION, KEW_INDEX_FILENAME, MAX_SAFETENSORS_HEADER_BYTES,
};
pub use layout::{
    abi_param_sizes, align_up, buffer_allocation_order_key, build_eval_maps, compute_layout, compute_layout_with_calib,
    effective_buffer_align, resolve_buffer_bytes, resolve_scratch_bytes, resolve_shape_bytes, ArenaLayout,
    BufferLayout, LayoutError, MemoryLayout, PackFieldPlan, PackPlan, DEFAULT_BUFFER_ALIGN, MAILBOX_CACHE_LINE_BYTES,
    NVME_DIRECT_ALIGN_BYTES,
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
    verify::verify_manifest(manifest, machine)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kaze_edge_manifest_test_{}_{}_{}", std::process::id(), tag, id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    /// Complete, strictly-closed UVA/CPU hybrid multi-lane CUDA Graph Decode manifest (`edge-1`).
    const VALID_HYBRID_OFFLOAD_MANIFEST: &str = r#"{
      "schema_version": "edge-1",
      "model": "test-moe-block0",
      "chat": { "tool_parser": "xml_function", "reasoning_parser": "think_tags" },
      "constants": {
        "EXPERT_BYTES": 3145728,
        "HIDDEN": 2048
      },
      "calib": {
        "FRAC_Q16":    { "dtype": "u32", "default": 16384, "min": 0,   "max": 65536 },
        "CPU_WORKERS": { "dtype": "u32", "default": 6,     "min": 1,   "max": 24 }
      },
      "arenas": {
        "vram":     { "tier": "vram_static" },
        "elastic":  { "tier": "vram_vmm",    "chunk_mib": 256, "min_mib": 1024 },
        "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill",
                      "wddm_fallback": "staging", "respect_ram_budget": true },
        "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
      },
      "vars": {
        "tokens":  { "max": 16,      "role": "total_tokens", "graph_mode": "bucket",      "buckets": [1, 2, 4, 8, 16] },
        "seqs":    { "max": 4,       "role": "num_seqs",     "graph_mode": "bucket",      "buckets": [1, 2, 4] },
        "max_ctx": { "max": 1048576, "role": "max_context",  "graph_mode": "update_node", "buckets": [2048, 8192, 32768, 131072, 1048576] }
      },
      "states": {
        "expert_cache": {
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 536870912,
          "shrink_tail_first": true
        }
      },
      "buffers": {
        "token_ids":     { "arena": "vram",     "dtype": "i64",     "shape": ["tokens"], "kind": "input", "fill": "input_tokens" },
        "slots":         { "arena": "vram",     "dtype": "i32",     "shape": ["seqs"],   "kind": "input", "fill": "slot" },
        "expert_cap":    { "arena": "vram",     "dtype": "u64",     "shape": [1], "kind": "input", "fill": "state_capacity",
                           "domain": { "capacity_of": "expert_cache" } },
        "offload_pol":   { "arena": "vram",     "dtype": "u32",     "shape": [2], "kind": "input", "fill": "offload_policy" },
        "ram.experts":   { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [4, 256, "EXPERT_BYTES"], "kind": "weight",
                           "bind": ["layers.0.experts.0.gate_proj.weight"] },
        "l0.x":          { "arena": "vram",     "dtype": "bf16",    "shape": ["tokens", "HIDDEN"], "kind": "workspace" },
        "l0.gpu_out":    { "arena": "vram",     "dtype": "f32",     "shape": ["tokens", "HIDDEN"], "kind": "workspace" },
        "l0.shared_out": { "arena": "vram",     "dtype": "f32",     "shape": ["tokens", "HIDDEN"], "kind": "workspace" },
        "out_y":         { "arena": "vram",     "dtype": "bf16",    "shape": ["tokens", "HIDDEN"], "kind": "output", "fill": "logits" },
        "mb.ready":      { "arena": "mailbox",  "dtype": "u64",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.done":       { "arena": "mailbox",  "dtype": "u64",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "mb.io_x":       { "arena": "mailbox",  "dtype": "bf16",    "shape": [16, "HIDDEN"], "align": 64, "kind": "workspace" },
        "mb.io_ids":     { "arena": "mailbox",  "dtype": "i32",     "shape": [16, 8], "align": 64, "kind": "workspace" },
        "mb.io_w":       { "arena": "mailbox",  "dtype": "f32",     "shape": [16, 8], "align": 64, "kind": "workspace" },
        "mb.io_y":       { "arena": "mailbox",  "dtype": "f32",     "shape": [16, "HIDDEN"], "align": 64, "kind": "workspace" }
      },
      "modules": {
        "moe_gpu": {
          "target": "cubin",
          "source": "moe.cubin",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        },
        "moe_cpu": {
          "target": "cpu_cabi",
          "source": "moe_avx512.so",
          "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      },
      "ops": {
        "prep_and_lru": {
          "params": ["in buffer<i64>@vram", "in buffer<i32>@vram", "in buffer<u64>@vram", "in buffer<u32>@vram",
                     "inout state@elastic", "out buffer<bf16>@vram", "u32", "i32"],
          "impl": {
            "launches": [{
              "module": "moe_gpu",
              "entry": "prep_and_lru_k",
              "grid": ["tokens", 1, 1],
              "block": [128, 1, 1],
              "args": [
                { "param": 0 }, { "param": 1 }, { "param": 2 }, { "param": 3 }, { "param": 4 },
                { "param": 5 }, { "param": 6 }, { "param": 7 }
              ]
            }]
          }
        },
        "publish": {
          "params": ["in buffer<bf16>@vram", "out buffer<bf16>@mailbox", "out buffer<i32>@mailbox",
                     "out buffer<f32>@mailbox", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox", "i32"],
          "impl": {
            "launches": [{
              "module": "moe_gpu",
              "entry": "doorbell_publish_u64",
              "params": ["bytes<56>"],
              "grid": [1, 1, 1],
              "block": [32, 1, 1],
              "args": [
                { "pack": { "size": 56, "fields": [
                  { "at": 0,  "param": 0 },
                  { "at": 8,  "param": 1 },
                  { "at": 16, "param": 2 },
                  { "at": 24, "param": 3 },
                  { "at": 32, "param": 4 },
                  { "at": 40, "param": 5 },
                  { "at": 48, "param": 6 },
                  { "at": 52, "calib": "FRAC_Q16" }
                ]}}
              ]
            }]
          }
        },
        "shared_expert": {
          "params": ["in buffer<bf16>@vram", "out buffer<f32>@vram"],
          "impl": {
            "launches": [{
              "module": "moe_gpu",
              "entry": "shared_expert_k",
              "grid": ["tokens", 1, 1],
              "block": [128, 1, 1]
            }]
          }
        },
        "gpu_moe": {
          "params": ["in buffer<fp8e4m3>@ram_pool", "inout state@elastic", "in buffer<bf16>@vram", "out buffer<f32>@vram"],
          "impl": {
            "launches": [{
              "module": "moe_gpu",
              "entry": "gpu_moe_k",
              "grid": ["tokens", 1, 1],
              "block": [128, 1, 1]
            }]
          }
        },
        "wait_cpu_done": {
          "params": ["in buffer<u64>@mailbox"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "combine": {
          "params": ["in buffer<f32>@vram", "in buffer<f32>@mailbox", "in buffer<f32>@vram", "out buffer<bf16>@vram"],
          "impl": {
            "launches": [{
              "module": "moe_gpu",
              "entry": "combine_fp32_k",
              "grid": ["tokens", 1, 1],
              "block": [128, 1, 1]
            }]
          }
        },
        "cpu_moe_fp8": {
          "params": ["in buffer<fp8e4m3>@ram_pool", "in buffer<bf16>@mailbox", "in buffer<i32>@mailbox",
                     "in buffer<f32>@mailbox", "out buffer<f32>@mailbox", "u64"],
          "impl": {
            "launches": [{
              "module": "moe_cpu",
              "entry": "kaze_cpu_moe_fp8_gemv",
              "params": ["bytes<48>"],
              "args": [{
                "pack": {
                  "size": 48,
                  "fields": [
                    { "at": 0,  "param": 0 },
                    { "at": 8,  "param": 1 },
                    { "at": 16, "param": 2 },
                    { "at": 24, "param": 3 },
                    { "at": 32, "param": 4 },
                    { "at": 40, "param": 5 }
                  ]
                }
              }]
            }]
          }
        }
      },
      "workers": {
        "cpu_moe": {
          "device": "cpu",
          "numa": "gpu_local",
          "threads": { "calib": "CPU_WORKERS" },
          "spin_budget": 32768,
          "watch":  { "buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": true },
          "reads":  ["ram.experts", "mb.io_x", "mb.io_ids", "mb.io_w"],
          "writes": ["mb.io_y"],
          "op":     "cpu_moe_fp8",
          "args":   [
            { "buf": "ram.experts" }, { "buf": "mb.io_x" }, { "buf": "mb.io_ids" },
            { "buf": "mb.io_w" },     { "buf": "mb.io_y" }, { "watch_value": true }
          ],
          "signal": { "buf": "mb.done", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "spec_decode": {
          "step": { "max_seqs": 4, "tokens_per_seq": 4 },
          "graph": true,
          "active_workers": ["cpu_moe"],
          "calls": [
            {
              "label": "l0.prep",
              "op": "prep_and_lru",
              "update_on": ["max_ctx"],
              "args": [
                { "buf": "token_ids" }, { "buf": "slots" }, { "buf": "expert_cap" }, { "buf": "offload_pol" },
                { "state": "expert_cache" }, { "buf": "l0.x" },
                { "calib": "FRAC_Q16" }, { "var": "max_ctx" }
              ]
            },
            {
              "label": "l0.publish",
              "op": "publish",
              "triggers_worker": "cpu_moe",
              "bypass_signals": ["mb.done"],
              "args": [
                { "buf": "l0.x" }, { "buf": "mb.io_x" }, { "buf": "mb.io_ids" },
                { "buf": "mb.io_w" }, { "buf": "mb.done" }, { "buf": "mb.ready" }, { "i32": 0 }
              ]
            },
            {
              "label": "l0.shared",
              "op": "shared_expert",
              "lane": 1,
              "after": [0],
              "args": [{ "buf": "l0.x" }, { "buf": "l0.shared_out" }]
            },
            {
              "label": "l0.gpu_moe",
              "op": "gpu_moe",
              "args": [
                { "buf": "ram.experts" }, { "state": "expert_cache" },
                { "buf": "l0.x" }, { "buf": "l0.gpu_out" }
              ]
            },
            {
              "label": "l0.wait_cpu",
              "op": "wait_cpu_done",
              "args": [{ "buf": "mb.done" }]
            },
            {
              "label": "l0.combine",
              "op": "combine",
              "after": [2],
              "args": [
                { "buf": "l0.gpu_out" }, { "buf": "mb.io_y" },
                { "buf": "l0.shared_out" }, { "buf": "out_y" }
              ]
            }
          ]
        }
      }
    }"#;

    const SAMPLE_MACHINE_TOML: &str = r#"
schema_version = 1

[gpu]
index = 0
name = "Synthetic Edge GPU"
sm = "sm_89"
vram_mib = 24576
pcie_gen = 4
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = false
supports_pdl = false

[host]
total_ram_mib = 131072
pinned_limit_mib = 98304
numa_nodes = 2
gpu_local_cores = [0, 1, 2, 3, 4, 5]
isa = "avx512_vnni"
ram_budget_mib = 0

[bandwidth]
vram_gbps = 900.0
dram_gpu_local_gbps = 140.0
dram_all_numa_gbps = 260.0
pcie_h2d_solo_gbps = 25.0
pcie_h2d_overlap_gbps = 24.0
cpu_moe_overlap_gbps = 105.0
nvme_odirect_read_gbps = 6.5
nvme_odirect_write_gbps = 5.0

[calib]
FRAC_Q16 = 12040
CPU_WORKERS = 6
"#;

    #[test]
    fn valid_hybrid_offload_manifest_passes_all_rules_and_layout() {
        let manifest = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).expect("parse manifest");
        let machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).expect("parse machine.toml");

        let verified = verify(&manifest, Some(&machine)).expect("valid UVA/CPU manifest must pass all rules");
        let proto = Protocol::check(&verified).expect("protocol check must pass");
        assert_eq!(proto.spec_decode.len(), 1);
        assert_eq!(proto.spec_decode[0].name, "spec_decode");
        assert!(proto.spec_decode[0].emits_logits);
        assert_eq!(proto.fill(Fill::Logits).unwrap().name, "out_y");
        assert_eq!(proto.fill(Fill::OffloadPolicy).unwrap().name, "offload_pol");
        assert_eq!(proto.build_vars(4, 1, 100_000).get("max_ctx").copied(), Some(131_072));

        let layout = compute_layout(&verified, Some(&machine)).expect("compute layout");
        let ready = &layout.buffers["mb.ready"];
        let done = &layout.buffers["mb.done"];
        assert_eq!(ready.offset % 64, 0);
        assert_eq!(done.offset % 64, 0);
        assert_ne!(ready.offset / 64, done.offset / 64);

        let pack_launch = &manifest.ops["cpu_moe_fp8"].implementation.launches[0];
        assert_eq!(abi_param_sizes(pack_launch, &manifest.ops["cpu_moe_fp8"]), vec![48]);
        let roundtrip_toml = machine.to_toml_string().expect("serialize toml");
        assert_eq!(machine, MachineConfig::from_toml_str(&roundtrip_toml).unwrap());
    }

    #[test]
    fn valid_dma_and_nvme_manifest_passes() {
        let dma_nvme_json = r#"{
          "schema_version": "edge-1",
          "model": "test-moe-dma-nvme",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 256, "min_mib": 512 },
            "ram_pool": { "tier": "host_pinned", "numa": "numa_tp", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 536870912, "shrink_tail_first": true }
          },
          "buffers": {
            "ram.experts":     { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "kind": "weight", "bind": ["experts.w"] },
            "ssd.ngram":       { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["ngram.w"] },
            "ram.ngram_stage": { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "vram.out":        { "arena": "vram",     "dtype": "f32", "shape": [64],   "kind": "output" },
            "mb.dma_ready":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_done":     { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_plan":     { "arena": "mailbox",  "dtype": "u32", "shape": [64], "align": 64, "kind": "workspace" },
            "mb.ngram_req":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ngram_done":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ngram_ids":    { "arena": "mailbox",  "dtype": "i64", "shape": [3], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {
            "gpu_m": {
              "target": "cubin",
              "source": "dma_nvme.cubin",
              "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            }
          },
          "ops": {
            "ring_u32": {
              "params": ["out buffer<u32>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "wait_u32": {
              "params": ["in buffer<u32>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "use_results": {
              "params": ["in state@elastic", "in buffer<u8>@ram_pool", "out buffer<f32>@vram"],
              "impl": {
                "launches": [{
                  "module": "gpu_m",
                  "entry": "consume_k",
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1]
                }]
              }
            }
          },
          "workers": {
            "dma_moe": {
              "device": "dma",
              "watch":  { "buf": "mb.dma_ready", "mode": "monotonic_u32" },
              "reads":  ["ram.experts", "mb.dma_plan"],
              "writes": ["expert_cache"],
              "op":     "extern:dma_gather_batch",
              "args":   [{ "buf": "ram.experts" }, { "state": "expert_cache" }, { "buf": "mb.dma_plan" }, { "watch_value": true }],
              "signal": { "buf": "mb.dma_done", "mode": "stream_write_u32", "value": "watch_seq" }
            },
            "nvme_ngram": {
              "device": "nvme",
              "queue_depth": 64,
              "cancelable": true,
              "watch":  { "buf": "mb.ngram_req", "mode": "monotonic_u32" },
              "reads":  ["ssd.ngram", "mb.ngram_ids"],
              "writes": ["ram.ngram_stage"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ssd.ngram" }, { "buf": "mb.ngram_ids" }, { "buf": "ram.ngram_stage" }, { "watch_value": true }],
              "signal": { "buf": "mb.ngram_done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "graph": true,
              "active_workers": ["dma_moe", "nvme_ngram"],
              "calls": [
                { "label": "kick_dma",  "op": "ring_u32", "triggers_worker": "dma_moe",    "bypass_signals": ["mb.dma_done"],   "args": [{ "buf": "mb.dma_ready" }] },
                { "label": "kick_nvme", "op": "ring_u32", "triggers_worker": "nvme_ngram", "bypass_signals": ["mb.ngram_done"], "args": [{ "buf": "mb.ngram_req" }] },
                { "label": "wait_dma",  "op": "wait_u32", "args": [{ "buf": "mb.dma_done" }] },
                { "label": "wait_nvme", "op": "wait_u32", "args": [{ "buf": "mb.ngram_done" }] },
                { "label": "consume",   "op": "use_results", "args": [{ "state": "expert_cache" }, { "buf": "ram.ngram_stage" }, { "buf": "vram.out" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(dma_nvme_json).expect("parse DMA/NVMe manifest");
        let v = verify(&m, None).expect("valid DMA/NVMe manifest must pass");
        let p = Protocol::check(&v).expect("DMA/NVMe protocol check");
        assert_eq!(p.ngram_width, Some(3));
        assert_eq!(p.byte_pool_state.as_deref(), Some("expert_cache"));
    }

    #[test]
    fn valid_prefill_non_graph_allows_dynamic_vars_and_dual_lane_streaming() {
        let prefill = r#"{
          "schema_version": "edge-1",
          "model": "test-prefill",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local" }
          },
          "vars": {
            "tokens": { "max": 8192, "role": "total_tokens", "graph_mode": "dynamic" }
          },
          "buffers": {
            "x":       { "arena": "vram",     "dtype": "bf16", "shape": ["tokens", 2048], "kind": "input" },
            "w_host":  { "arena": "ram_pool", "dtype": "bf16", "shape": [2048, 2048],     "kind": "weight", "bind": ["w.weight"] },
            "w_stage": { "arena": "vram",     "dtype": "bf16", "shape": [2048, 2048],     "kind": "workspace" },
            "y":       { "arena": "vram",     "dtype": "bf16", "shape": ["tokens", 2048], "kind": "output" }
          },
          "modules": {
            "k": { "target": "cubin", "source": "k.cubin", "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" }
          },
          "ops": {
            "dma_copy": {
              "params": ["in buffer<bf16>@ram_pool", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "entry": "extern:dma_gather_2d" }] }
            },
            "gemm": {
              "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<bf16>@vram", "i32"],
              "impl": {
                "launches": [{
                  "module": "k",
                  "entry": "gemm_k",
                  "grid": [{"ceil_div": ["tokens", 64]}, 1, 1],
                  "block": [128, 1, 1]
                }]
              }
            }
          },
          "programs": {
            "prefill": {
              "step": { "max_seqs": 1, "tokens_per_seq": "var" },
              "graph": false,
              "calls": [
                { "label": "load_w", "op": "dma_copy", "lane": 1, "args": [{ "buf": "w_host" }, { "buf": "w_stage" }] },
                { "label": "mm",     "op": "gemm",     "lane": 0, "after": [0], "args": [{ "buf": "x" }, { "buf": "w_stage" }, { "buf": "y" }, { "var": "tokens" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(prefill).expect("parse prefill");
        verify(&m, None).expect("valid Prefill manifest must pass");
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 1
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_unknown_fields_fail_closed() {
        let bad = r#"{
            "schema_version": "edge-1",
            "model": "test",
            "extra_bogus": 123,
            "arenas": { "vram": { "tier": "vram_static" } },
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": { "p": { "init": true, "calls": [] } }
        }"#;
        assert!(Manifest::from_json_str(bad).is_err());

        let bad_arena_field = r#"{
            "schema_version": "edge-1",
            "model": "test",
            "arenas": { "vram": { "tier": "vram_static", "chunk_mib": 256 } },
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": { "p": { "init": true, "calls": [] } }
        }"#;
        assert!(Manifest::from_json_str(bad_arena_field).is_err());
    }

    #[test]
    fn rule1_rejects_unused_declarations() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.constants.insert("DEAD_CONST".into(), ConstValue::Uint(42));
        m.arenas.insert("dead_arena".into(), Arena::VramStatic { device: 0, uma_fold: false });
        m.vars.insert(
            "dead_var".into(),
            VarSpec { max: 16, role: None, graph_mode: GraphMode::Dynamic, buckets: vec![] },
        );
        let err = verify(&m, None).expect_err("must reject unused declarations");
        let unused_locs: Vec<&str> =
            err.errors.iter().filter(|d| d.code == "E01_UNUSED_DECL").map(|d| d.location.as_str()).collect();
        assert!(unused_locs.contains(&"constants.DEAD_CONST"));
        assert!(unused_locs.contains(&"arenas.dead_arena"));
        assert!(unused_locs.contains(&"vars.dead_var"));
    }

    #[test]
    fn rule1_rejects_after_ge_call_index_and_overflow_and_hw_limits() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // `after` index == call index (self-cycle)
        m.programs.get_mut("spec_decode").unwrap().calls[1].after = vec![1];
        // Buffer size u64 overflow
        m.buffers.get_mut("out_y").unwrap().shape = vec![Dim::Const(u64::MAX / 2), Dim::Const(4)];
        // Shared memory exceeds sm_89 101376B cap
        if let Launch::Module(ref mut ml) = m.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.shared_mem = Some(Expr::Int(131_072));
        }

        let machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();
        let err = verify(&m, Some(&machine)).expect_err("must catch Rule 1 errors");
        assert!(err.has_code("E01_AFTER_ORDER"), "got: {err}");
        assert!(err.has_code("E01_BUFFER_SIZE"), "got: {err}");
        assert!(err.has_code("E01_SMEM_LIMIT"), "got: {err}");
    }

    #[test]
    fn rule1_rejects_out_of_range_machine_calib() {
        let manifest = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let mut machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();
        machine.calib.insert("FRAC_Q16".to_string(), ConstValue::Uint(99999));

        let err = verify(&manifest, Some(&machine)).expect_err("must reject out-of-range calib");
        assert!(err.has_code("E01_MACHINE_CALIB"));
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 2 (Arena Isolation + Worker RW Exact Match)
    // -----------------------------------------------------------------------

    #[test]
    fn rule2_rejects_gpu_touching_nvme_and_cpu_touching_vram() {
        // GPU touching nvme_direct
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.arenas.insert("ssd_ro".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        m1.buffers.get_mut("l0.x").unwrap().arena = "ssd_ro".into();
        let err1 = verify(&m1, None).expect_err("GPU touching nvme_direct must fail");
        assert!(err1.has_code("E02_ARENA_ISOLATION"), "got: {err1}");

        // CPU worker touching vram_static
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.get_mut("mb.io_x").unwrap().arena = "vram".into();
        let err2 = verify(&m2, None).expect_err("CPU worker touching vram must fail");
        assert!(err2.has_code("E02_ARENA_ISOLATION"), "got: {err2}");
    }

    #[test]
    fn rule2_rejects_memop_on_host_pinned_or_width_mismatch() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.buffers.get_mut("mb.done").unwrap().arena = "ram_pool".into();
        let err = verify(&m, None).expect_err("memop on host_pinned must fail");
        assert!(err.has_code("E02_MEMOP_ARENA"), "got: {err}");

        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.get_mut("mb.done").unwrap().dtype = DType::U32;
        let err2 = verify(&m2, None).expect_err("memop u64 on u32 buffer must fail");
        assert!(err2.has_code("E02_MEMOP_WIDTH"), "got: {err2}");
    }

    #[test]
    fn rule2_rejects_worker_read_write_escape() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Drop `mb.io_w` from worker.reads while still passing it in worker.args
        m.workers.get_mut("cpu_moe").unwrap().reads.retain(|r| r != "mb.io_w");
        let err = verify(&m, None).expect_err("worker read escape must fail");
        assert!(err.has_code("E02_WORKER_RW_ESCAPE"), "got: {err}");
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 3 (64B Cache-Line Anti-False-Sharing)
    // -----------------------------------------------------------------------

    #[test]
    fn rule3_rejects_missing_64b_align_and_shared_watch_signal() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.buffers.get_mut("mb.done").unwrap().align = Some(8);
        let err = verify(&m, None).expect_err("align=8 on mailbox signal must fail");
        assert!(err.has_code("E03_FALSE_SHARING"), "got: {err}");

        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.get_mut("mb.ready").unwrap().align = None;
        let err2 = verify(&m2, None).expect_err("missing align on watch doorbell must fail");
        assert!(err2.has_code("E03_FALSE_SHARING"), "got: {err2}");

        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m3.workers.get_mut("cpu_moe").unwrap().signal.buf = "mb.ready".into();
        let err3 = verify(&m3, None).expect_err("watch == signal buffer must fail");
        assert!(err3.has_code("E03_FALSE_SHARING"), "got: {err3}");
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 4 (Deadlock Freedom)
    // -----------------------------------------------------------------------

    #[test]
    fn rule4_rejects_dangling_wait_and_missing_bypass_signals() {
        // Dangling wait: remove triggers_worker from l0.publish
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.programs.get_mut("spec_decode").unwrap().calls[1].triggers_worker = None;
        let err1 = verify(&m1, None).expect_err("dangling memop:wait must fail");
        assert!(err1.has_code("E04_DEADLOCK_DANGLING_WAIT"), "got: {err1}");

        // Missing bypass_signals on trigger call
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.programs.get_mut("spec_decode").unwrap().calls[1].bypass_signals.clear();
        let err2 = verify(&m2, None).expect_err("missing bypass_signals must fail");
        assert!(err2.has_code("E04_DEADLOCK_NO_BYPASS"), "got: {err2}");

        // Duplicate wait after consumed trigger -> second wait is dangling
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let dup_wait = m3.programs["spec_decode"].calls[4].clone();
        m3.programs.get_mut("spec_decode").unwrap().calls.insert(5, dup_wait);
        // Fix combine's `after` still points to [2] (shared_expert)
        let err3 = verify(&m3, None).expect_err("second wait without second trigger must fail");
        assert!(err3.has_code("E04_DEADLOCK_DANGLING_WAIT"), "got: {err3}");
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 5 (Graph Replay Safety)
    // -----------------------------------------------------------------------

    #[test]
    fn rule5_rejects_missing_reset_before_exec() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.buffers.get_mut("mb.done").unwrap().reset_before_exec = None;
        m.buffers.get_mut("mb.ready").unwrap().reset_before_exec = Some(1);
        let err = verify(&m, None).expect_err("missing/nonzero reset_before_exec must fail");
        let r5: Vec<&str> =
            err.errors.iter().filter(|d| d.code == "E05_REPLAY_UNSAFE").map(|d| d.location.as_str()).collect();
        assert!(r5.contains(&"buffers.mb.done"), "got: {err}");
        assert!(r5.contains(&"buffers.mb.ready"), "got: {err}");
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 6 (Cross-Device & Multi-Lane Races)
    // -----------------------------------------------------------------------

    #[test]
    fn rule6_rejects_gpu_reading_worker_output_before_wait() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Move `l0.combine` (reads `mb.io_y`) BEFORE `l0.wait_cpu`!
        let calls = &mut m.programs.get_mut("spec_decode").unwrap().calls;
        calls.swap(4, 5); // now calls[4] = combine (before wait), calls[5] = wait_cpu
        let err = verify(&m, None).expect_err("GPU reading mb.io_y before wait must race");
        assert!(err.has_code("E06_CROSS_DEVICE_RACE"), "got: {err}");
    }

    #[test]
    fn rule6_rejects_gpu_overwriting_worker_input_before_wait() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Add an op that writes `mb.io_x` between `l0.publish` and `l0.wait_cpu`
        m.ops.insert(
            "clobber_x".into(),
            OpSpec {
                params: vec!["out buffer<bf16>@mailbox".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Module(ModuleLaunch {
                        module: "moe_gpu".into(),
                        entry: "clobber_k".into(),
                        params: None,
                        grid: Some([Expr::Int(1), Expr::Int(1), Expr::Int(1)]),
                        block: Some([32, 1, 1]),
                        shared_mem: None,
                        when: None,
                        args: None,
                    })],
                },
            },
        );
        let calls = &mut m.programs.get_mut("spec_decode").unwrap().calls;
        // Insert at index 4 (after gpu_moe, before wait_cpu)
        calls.insert(
            4,
            Call {
                label: Some("bad_overwrite".into()),
                op: "clobber_x".into(),
                lane: 0,
                after: vec![],
                update_on: vec![],
                triggers_worker: None,
                bypass_signals: vec![],
                preserve_on_reset: false,
                args: vec![CallArg::Buf { buf: "mb.io_x".into(), offset: 0 }],
            },
        );
        let err = verify(&m, None).expect_err("GPU overwriting mb.io_x before wait must race");
        assert!(err.has_code("E06_CROSS_DEVICE_RACE"), "got: {err}");
    }

    #[test]
    fn rule6_rejects_multi_lane_gpu_race_without_after_edge() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Remove `after: [2]` from `l0.combine` so it races with `l0.shared` on lane 1!
        m.programs.get_mut("spec_decode").unwrap().calls[5].after.clear();
        let err = verify(&m, None).expect_err("missing cross-lane after edge must fail");
        assert!(err.has_code("E06_LANE_RACE"), "got: {err}");
        assert!(err.has_code("E07_GRAPH_UNJOINED_LANE"), "got: {err}");
    }

    // -----------------------------------------------------------------------
    // Negative Fail-Closed Tests: Rule 7 (CUDA Graph Capture Soundness)
    // -----------------------------------------------------------------------

    #[test]
    fn rule7_rejects_dynamic_var_in_grid_missing_update_on_and_host_blocking_op() {
        // Dynamic var in grid
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.vars.get_mut("tokens").unwrap().graph_mode = GraphMode::Dynamic;
        m1.vars.get_mut("tokens").unwrap().buckets.clear();
        let err1 = verify(&m1, None).expect_err("dynamic var in grid must fail");
        assert!(err1.has_code("E07_GRAPH_DYNAMIC_VAR_IN_GRID"), "got: {err1}");

        // update_node var missing from call.update_on
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.programs.get_mut("spec_decode").unwrap().calls[0].update_on.clear();
        let err2 = verify(&m2, None).expect_err("missing update_on must fail");
        assert!(err2.has_code("E07_GRAPH_MISSING_UPDATE_ON"), "got: {err2}");

        // cpu_cabi op called directly inside graph: true program
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m3.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("inline_cpu".into()),
            op: "cpu_moe_fp8".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![
                CallArg::Buf { buf: "ram.experts".into(), offset: 0 },
                CallArg::Buf { buf: "mb.io_x".into(), offset: 0 },
                CallArg::Buf { buf: "mb.io_ids".into(), offset: 0 },
                CallArg::Buf { buf: "mb.io_w".into(), offset: 0 },
                CallArg::Buf { buf: "mb.io_y".into(), offset: 0 },
                CallArg::U64 { u64: 1 },
            ],
        });
        let err3 = verify(&m3, None).expect_err("cpu_cabi inside graph:true must fail");
        assert!(err3.has_code("E07_GRAPH_HOST_BLOCKING"), "got: {err3}");
    }

    // -----------------------------------------------------------------------
    // Rule 8: Binary SHA-256 & `.kew` 4096B Alignment Reconciliation
    // -----------------------------------------------------------------------

    #[test]
    fn rule8_verifies_sha256_elf_kew_alignment_and_rejects_mismatches() {
        let dir = make_temp_dir("rule8");
        let kdir = dir.join("kernels");
        let wdir = dir.join("weights_kew");
        fs::create_dir_all(&kdir).unwrap();
        fs::create_dir_all(&wdir).unwrap();

        let cubin_bytes = b"\x7fELFfake_cubin_payload_for_testing";
        let so_bytes = b"\x7fELFfake_cpu_cabi_so_payload";
        fs::write(kdir.join("moe.cubin"), cubin_bytes).unwrap();
        fs::write(kdir.join("moe_avx512.so"), so_bytes).unwrap();

        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.modules.get_mut("moe_gpu").unwrap().sha256 = sha256_hex(cubin_bytes);
        m.modules.get_mut("moe_cpu").unwrap().sha256 = sha256_hex(so_bytes);
        // Shrink ram.experts shape so test shard is tiny (4096 bytes)
        m.constants.insert("EXPERT_BYTES".into(), ConstValue::Uint(4));
        m.buffers.get_mut("ram.experts").unwrap().shape =
            vec![Dim::Const(4), Dim::Const(256), Dim::Ident("EXPERT_BYTES".into())];
        // 4 * 256 * 4 = 4096 bytes

        // Create aligned .kew shard + index
        let shard_bytes = vec![0u8; 4096];
        fs::write(wdir.join("shard_0000.kew"), &shard_bytes).unwrap();
        let mut kew_bufs = BTreeMap::new();
        kew_bufs.insert(
            "ram.experts".to_string(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::Fp8E4m3,
                sha256: None,
            },
        );
        let kew_idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: m.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: false,
            derive_completed: false,
            manifest_sha256: Some(kew_weights_fingerprint(&m, ["ram.experts"], false)),
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
            buffers: kew_bufs,
        };
        fs::write(wdir.join(KEW_INDEX_FILENAME), kew_idx.to_json_pretty().unwrap()).unwrap();

        let verified = verify(&m, None).expect("valid rule8 manifest");
        // Positive check passes!
        verify_artifacts(&verified, Some(&kdir), Some(&wdir)).expect("valid artifacts must pass");

        // Negative: SHA-256 mismatch
        let mut bad_sha = m.clone();
        bad_sha.modules.get_mut("moe_gpu").unwrap().sha256 = "f".repeat(64);
        let v_bad_sha = verify(&bad_sha, None).expect("bad_sha manifest verifies statically");
        let err_sha = verify_artifacts(&v_bad_sha, Some(&kdir), Some(&wdir)).expect_err("sha mismatch");
        assert!(err_sha.has_code("E08_MODULE_SHA256_MISMATCH"), "got: {err_sha}");

        // Negative: unaligned .kew offset (512 != 4096B)
        let mut bad_idx = kew_idx.clone();
        bad_idx.buffers.get_mut("ram.experts").unwrap().offset = 512;
        fs::write(wdir.join(KEW_INDEX_FILENAME), bad_idx.to_json_pretty().unwrap()).unwrap();
        let err_align = verify_artifacts(&verified, Some(&kdir), Some(&wdir)).expect_err("unaligned .kew");
        assert!(err_align.has_code("E08_NVME_ALIGNMENT"), "got: {err_align}");

        // Negative: ABI hook failure
        let hook = |name: &str, _spec: &ModuleSpec, _p: &Path| -> Result<(), String> {
            if name == "moe_gpu" {
                Err("param 0 size mismatch".into())
            } else {
                Ok(())
            }
        };
        let err_hook = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions { kernels_dir: Some(&kdir), module_abi_hook: Some(&hook), ..Default::default() },
        )
        .expect_err("ABI hook failure must fail");
        assert!(err_hook.has_code("E08_MODULE_ABI"), "got: {err_hook}");

        // Negative: raw unaligned safetensors bound to nvme_direct
        let st_dir = dir.join("raw_st");
        fs::create_dir_all(&st_dir).unwrap();
        let hdr = br#"{"t0":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}"#;
        let mut f = fs::File::create(st_dir.join("model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr).unwrap();
        f.write_all(&vec![0u8; 4096]).unwrap();

        let nvme_json = r#"{
          "schema_version": "edge-1",
          "model": "test-nvme-raw-st",
          "arenas": {
            "ram_pool": { "tier": "host_pinned" },
            "mailbox":  { "tier": "host_mapped", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "align_bytes": 4096 }
          },
          "buffers": {
            "ssd.w":    { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["t0"] },
            "ram.dst":  { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "mb.req":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":   { "arena": "mailbox",  "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {},
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } }
          },
          "workers": {
            "nvme_w": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["ssd.w", "mb.ids"],
              "writes": ["ram.dst"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ssd.w" }, { "buf": "mb.ids" }, { "buf": "ram.dst" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nvme_w"],
              "calls": [
                { "op": "ring", "triggers_worker": "nvme_w", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] }
              ]
            }
          }
        }"#;
        let v_nvme = Verified::from_json_str(nvme_json, None).expect("nvme manifest verifies");
        let err_st =
            verify_artifacts(&v_nvme, None, Some(&st_dir)).expect_err("unaligned safetensors on nvme_direct must fail");
        assert!(err_st.has_code("E08_NVME_ALIGNMENT"), "got: {err_st}");

        let _ = fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Helper & Parsing Tests
    // -----------------------------------------------------------------------

    #[test]
    fn param_type_roundtrip_and_errors() {
        let cases = [
            "in buffer<fp8e4m3>@vram",
            "out buffer<bf16>@mailbox",
            "inout buffer<fp8e5m2>@ram_pool",
            "in buffer<fp8e8m0>",
            "inout state@elastic",
            "in state",
            "bytes<64>",
            "i32",
            "u32",
            "i64",
            "u64",
            "f32",
            "u8",
            "i8",
        ];
        for s in cases {
            let parsed: ParamType = s.parse().unwrap_or_else(|e| panic!("failed on `{s}`: {e}"));
            assert_eq!(parsed.to_string(), s);
        }
        assert!("bytes<0>".parse::<ParamType>().is_err());
        assert!("in buffer<fp4>@vram".parse::<ParamType>().is_err());
        assert!("sideways state".parse::<ParamType>().is_err());
    }

    #[test]
    fn expr_evaluation_handles_all_operators_and_errors() {
        let mut constants = BTreeMap::new();
        constants.insert("TILE".to_string(), ConstValue::Uint(128));
        let mut vars = BTreeMap::new();
        vars.insert("tokens".to_string(), 257);
        vars.insert("seqs".to_string(), 4);
        let mut calib = BTreeMap::new();
        calib.insert("CPU_WORKERS".to_string(), ConstValue::Uint(16));

        let env = EvalEnv { constants: &constants, vars: &vars, calib: &calib };

        let e: Expr = serde_json::from_str(
            r#"{"add": [{"ceil_div": ["tokens", "TILE"]}, {"mul": [{"calib": "CPU_WORKERS"}, 2]}]}"#,
        )
        .expect("parse expr");
        assert_eq!(e.eval(&env).expect("eval"), 3 + 32);

        let clamp: Expr = serde_json::from_str(r#"{"clamp": ["tokens", 100, 128]}"#).expect("parse clamp");
        assert_eq!(clamp.eval(&env).expect("eval clamp"), 128);

        let div_zero: Expr = serde_json::from_str(r#"{"ceil_div": ["tokens", 0]}"#).expect("parse div0");
        assert_eq!(div_zero.eval(&env), Err(EvalError::DivByZero));
    }

    #[test]
    fn pack_field_and_pack_plan_reject_overlaps_and_overflow() {
        let ok: PackField = serde_json::from_str(r#"{"at": 8, "calib": "FRAC_Q16"}"#).expect("valid pack field");
        assert_eq!(ok.at, 8);
        assert_eq!(ok.natural_width(), Some(4));

        assert!(serde_json::from_str::<PackField>(r#"{"at": 8}"#).is_err());
        assert!(serde_json::from_str::<PackField>(r#"{"at": 8, "i32": 1, "u32": 2}"#).is_err());
        assert!(serde_json::from_str::<PackField>(r#"{"at": 8, "i32": 1, "bogus": 2}"#).is_err());

        let overlap = Pack {
            size: 16,
            fields: vec![
                PackField { at: 0, width: Some(8), src: PackFieldSrc::U64(1) },
                PackField { at: 4, width: Some(4), src: PackFieldSrc::U32(2) },
            ],
        };
        assert!(PackPlan::from_pack(&overlap, &[]).is_err());
    }

    #[test]
    fn rule1_valid_derive_and_once_and_rejects_immutable_weight_write_and_bad_fill() {
        let derive_once = r#"{
          "schema_version": "edge-1",
          "model": "derive-init-test",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": {
            "src_w": { "arena": "vram", "dtype": "bf16", "shape": [16], "kind": "source", "bind": ["t0"] },
            "dst_w": { "arena": "vram", "dtype": "bf16", "shape": [16], "kind": "weight" },
            "rope":  { "arena": "vram", "dtype": "f32",  "shape": [16], "kind": "carry" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc" }
          },
          "ops": {
            "repack": {
              "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "repack_k", "grid": [1,1,1], "block": [32,1,1] }] }
            },
            "init_rope": {
              "params": ["out buffer<f32>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "rope_k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "prep_weights": {
              "derive": true,
              "calls": [{ "op": "repack", "args": [{ "buf": "src_w" }, { "buf": "dst_w" }] }]
            },
            "init": {
              "init": true,
              "calls": [{ "op": "init_rope", "args": [{ "buf": "rope" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(derive_once).unwrap();
        verify(&m, None).expect("valid derive + init manifest must pass");

        // Negative: writing weight buffer in non-derive program & reading source outside derive
        let mut bad = m.clone();
        bad.programs.get_mut("prep_weights").unwrap().derive = false;
        bad.programs.get_mut("prep_weights").unwrap().init = true;
        let err = verify(&bad, None).expect_err("source/weight rules outside derive must fail");
        assert!(err.has_code("E01_IMMUTABLE_WRITE"), "got: {err}");
        assert!(err.has_code("E01_SOURCE_OUTSIDE_DERIVE"), "got: {err}");

        // Negative: fill state_capacity missing domain.capacity_of + wrong dtype
        let mut bad_fill = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        bad_fill.buffers.get_mut("expert_cap").unwrap().domain = None;
        bad_fill.buffers.get_mut("expert_cap").unwrap().dtype = DType::F32;
        let err2 = verify(&bad_fill, None).expect_err("bad state_capacity fill must fail");
        assert!(err2.has_code("E01_FILL_STATE_CAP"), "got: {err2}");
        assert!(err2.has_code("E01_FILL_DTYPE"), "got: {err2}");
    }

    #[test]
    fn rule3_rejects_unaligned_memop_subbuffer_offset() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.buffers.get_mut("mb.done").unwrap().shape = vec![Dim::Const(16)];
        m.programs.get_mut("spec_decode").unwrap().calls[4].args[0] = CallArg::Buf { buf: "mb.done".into(), offset: 8 };
        let err = verify(&m, None).expect_err("non-64B offset on memop signal must fail");
        assert!(err.has_code("E03_FALSE_SHARING"), "got: {err}");
    }

    #[test]
    fn rule7_rejects_dynamic_var_directly_in_kernel_args() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.vars.get_mut("max_ctx").unwrap().graph_mode = GraphMode::Dynamic;
        m.vars.get_mut("max_ctx").unwrap().buckets.clear();
        m.programs.get_mut("spec_decode").unwrap().calls[0].update_on.clear();
        let err = verify(&m, None).expect_err("dynamic var in kernel args under graph:true must fail");
        assert!(err.has_code("E07_GRAPH_DYNAMIC_VAR_IN_ARGS"), "got: {err}");
    }

    #[test]
    fn three_workers_multistage_monotonic_overflow_and_negative_checks() {
        let multiworker_json = r#"{
          "schema_version": "edge-1",
          "model": "test-moe-three-workers",
          "calib": {
            "CPU_WORKERS": { "dtype": "u32", "default": 12, "min": 1, "max": 24 }
          },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 512 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "vars": {
            "tokens":  { "max": 8,       "role": "total_tokens", "graph_mode": "bucket",      "buckets": [1, 2, 4, 8] },
            "max_ctx": { "max": 1048576, "role": "max_context",  "graph_mode": "update_node", "buckets": [2048, 32768, 262144, 1048576] }
          },
          "states": {
            "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 536870912, "shrink_tail_first": true },
            "kv_vram":      { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 2304, "page_tokens": 4,
                              "backing_arena": "ram_pool", "spill_arena": "ssd_ro", "spill_policy": "spill_cost" }
          },
          "buffers": {
            "ram.experts":     { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [2, 256, 4096], "kind": "weight", "bind": ["experts.w"] },
            "ram.aux_ngram":   { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [4096, 128],    "kind": "weight", "bind": ["ngram.w"], "overflow_arena": "ssd_ro" },
            "ram.ngram_stage": { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [16, 128],      "kind": "workspace" },
            "vram.x":          { "arena": "vram",     "dtype": "bf16",    "shape": ["tokens", 2048], "kind": "input" },
            "vram.gpu_out":    { "arena": "vram",     "dtype": "f32",     "shape": ["tokens", 2048], "kind": "workspace" },
            "vram.shared_out": { "arena": "vram",     "dtype": "f32",     "shape": ["tokens", 2048], "kind": "workspace" },
            "vram.out":        { "arena": "vram",     "dtype": "bf16",    "shape": ["tokens", 2048], "kind": "output" },
            "mb.cpu_ready":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.cpu_done":     { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_ready":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_done":     { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_plan":     { "arena": "mailbox",  "dtype": "u32", "shape": [64], "align": 64, "kind": "workspace" },
            "mb.ngram_req":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ngram_done":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ngram_ids":    { "arena": "mailbox",  "dtype": "i64", "shape": ["tokens", 3], "align": 64, "kind": "input", "fill": "ngram_ids" },
            "mb.io_x":         { "arena": "mailbox",  "dtype": "bf16", "shape": [8, 2048], "align": 64, "kind": "workspace" },
            "mb.io_y":         { "arena": "mailbox",  "dtype": "f32",  "shape": [8, 2048], "align": 64, "kind": "workspace" }
          },
          "modules": {
            "gpu_m": { "target": "cubin",    "source": "multiworker.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" },
            "cpu_m": { "target": "cpu_cabi", "source": "moe_avx512.so",     "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" }
          },
          "ops": {
            "attn_op": {
              "params": ["in buffer<bf16>@vram", "inout state@elastic", "out buffer<u32>@mailbox", "out buffer<bf16>@mailbox", "i32"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "attn_k", "grid": ["tokens", 1, 1], "block": [128, 1, 1] }] }
            },
            "write_u32": {
              "params": ["out buffer<u32>@mailbox", "u32"],
              "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "param": 1 }] }] }
            },
            "wait_u32": {
              "params": ["in buffer<u32>@mailbox", "u32"],
              "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "param": 1 }] }] }
            },
            "shared_k": {
              "params": ["in buffer<bf16>@vram", "out buffer<f32>@vram"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "shared_k", "grid": ["tokens", 1, 1], "block": [128, 1, 1] }] }
            },
            "gpu_moe": {
              "params": ["in state@elastic", "in buffer<bf16>@vram", "out buffer<f32>@vram"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "gpu_moe_k", "grid": ["tokens", 1, 1], "block": [128, 1, 1] }] }
            },
            "combine": {
              "params": ["in buffer<f32>@vram", "in buffer<f32>@mailbox", "in buffer<f32>@vram", "in buffer<fp8e4m3>@ram_pool", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "combine_k", "grid": ["tokens", 1, 1], "block": [128, 1, 1] }] }
            },
            "cpu_moe": {
              "params": ["in buffer<fp8e4m3>@ram_pool", "in buffer<bf16>@mailbox", "out buffer<f32>@mailbox", "u32"],
              "impl": { "launches": [{ "module": "cpu_m", "entry": "kaze_cpu_moe_fp8_gemv" }] }
            }
          },
          "workers": {
            "cpu_planner_and_moe": {
              "device": "cpu",
              "numa": "gpu_local",
              "threads": { "calib": "CPU_WORKERS" },
              "spin_budget": 32768,
              "watch":  { "buf": "mb.cpu_ready", "mode": "monotonic_u32" },
              "reads":  ["ram.experts", "mb.io_x"],
              "writes": ["mb.io_y"],
              "op":     "cpu_moe",
              "args":   [{ "buf": "ram.experts" }, { "buf": "mb.io_x" }, { "buf": "mb.io_y" }, { "watch_value": true }],
              "signal": { "buf": "mb.cpu_done", "mode": "store_release_u32", "value": "watch_seq" }
            },
            "dma_moe": {
              "device": "dma",
              "watch":  { "buf": "mb.dma_ready", "mode": "monotonic_u32" },
              "reads":  ["ram.experts", "mb.dma_plan"],
              "writes": ["expert_cache"],
              "op":     "extern:dma_gather_batch",
              "args":   [{ "buf": "ram.experts" }, { "state": "expert_cache" }, { "buf": "mb.dma_plan" }, { "watch_value": true }],
              "signal": { "buf": "mb.dma_done", "mode": "stream_write_u32", "value": "watch_seq" }
            },
            "nvme_ngram": {
              "device": "nvme",
              "queue_depth": 64,
              "cancelable": true,
              "watch":  { "buf": "mb.ngram_req", "mode": "monotonic_u32" },
              "reads":  ["ram.aux_ngram", "mb.ngram_ids"],
              "writes": ["ram.ngram_stage"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ram.aux_ngram" }, { "buf": "mb.ngram_ids" }, { "buf": "ram.ngram_stage" }, { "watch_value": true }],
              "signal": { "buf": "mb.ngram_done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "graph": true,
              "active_workers": ["cpu_planner_and_moe", "dma_moe", "nvme_ngram"],
              "calls": [
                { "label": "l0.attn",      "op": "attn_op", "update_on": ["max_ctx"],
                  "args": [{ "buf": "vram.x" }, { "state": "kv_vram" }, { "buf": "mb.dma_plan" }, { "buf": "mb.io_x" }, { "var": "max_ctx" }] },
                { "label": "l0.kick_dma",  "op": "write_u32", "triggers_worker": "dma_moe",             "bypass_signals": ["mb.dma_done"],   "args": [{ "buf": "mb.dma_ready" }, { "u32": 1 }] },
                { "label": "l0.kick_cpu",  "op": "write_u32", "triggers_worker": "cpu_planner_and_moe", "bypass_signals": ["mb.cpu_done"],   "args": [{ "buf": "mb.cpu_ready" }, { "u32": 1 }] },
                { "label": "l0.kick_nvme", "op": "write_u32", "triggers_worker": "nvme_ngram",          "bypass_signals": ["mb.ngram_done"], "args": [{ "buf": "mb.ngram_req" }, { "u32": 1 }] },
                { "label": "l0.shared",    "op": "shared_k",  "lane": 1, "after": [0], "args": [{ "buf": "vram.x" }, { "buf": "vram.shared_out" }] },
                { "label": "l0.wait_dma",  "op": "wait_u32",  "args": [{ "buf": "mb.dma_done" },   { "u32": 1 }] },
                { "label": "l0.gpu_moe",   "op": "gpu_moe",   "args": [{ "state": "expert_cache" }, { "buf": "vram.x" }, { "buf": "vram.gpu_out" }] },
                { "label": "l0.wait_cpu",  "op": "wait_u32",  "args": [{ "buf": "mb.cpu_done" },   { "u32": 1 }] },
                { "label": "l0.wait_nvme", "op": "wait_u32",  "args": [{ "buf": "mb.ngram_done" }, { "u32": 1 }] },
                { "label": "l0.combine",   "op": "combine",   "after": [4],
                  "args": [{ "buf": "vram.gpu_out" }, { "buf": "mb.io_y" }, { "buf": "vram.shared_out" }, { "buf": "ram.ngram_stage" }, { "buf": "vram.out" }] },
                { "label": "l1.kick_dma",  "op": "write_u32", "triggers_worker": "dma_moe",             "bypass_signals": ["mb.dma_done"],   "args": [{ "buf": "mb.dma_ready" }, { "u32": 2 }] },
                { "label": "l1.wait_dma",  "op": "wait_u32",  "args": [{ "buf": "mb.dma_done" },   { "u32": 2 }] },
                { "label": "l1.gpu_moe",   "op": "gpu_moe",   "args": [{ "state": "expert_cache" }, { "buf": "vram.x" }, { "buf": "vram.gpu_out" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(multiworker_json).expect("parse multi-worker manifest");
        verify(&m, None).expect("valid 3-worker manifest must pass all 8 rules");

        // Negative 1: GPU reads `expert_cache` BEFORE `l0.wait_dma` completes -> cross-device race!
        let mut r_dma = m.clone();
        r_dma.programs.get_mut("decode").unwrap().calls.swap(5, 6);
        let err_dma = verify(&r_dma, None).expect_err("gpu_moe before wait_dma must race");
        assert!(err_dma.has_code("E06_CROSS_DEVICE_RACE"), "got: {err_dma}");

        // Negative 2: GPU reads `ram.ngram_stage` BEFORE `l0.wait_nvme` completes -> cross-device race!
        let mut r_nvme = m.clone();
        r_nvme.programs.get_mut("decode").unwrap().calls.swap(8, 9);
        let err_nvme = verify(&r_nvme, None).expect_err("combine before wait_nvme must race");
        assert!(err_nvme.has_code("E06_CROSS_DEVICE_RACE"), "got: {err_nvme}");

        // Negative 3: dma worker calling extern:nvme_gather_fixed -> arena/device isolation error!
        let mut bad_dev = m.clone();
        bad_dev.workers.get_mut("dma_moe").unwrap().op = "extern:nvme_gather_fixed".into();
        let err_dev = verify(&bad_dev, None).expect_err("dma worker with extern:nvme must fail");
        assert!(err_dev.has_code("E02_ARENA_ISOLATION"), "got: {err_dev}");

        // Negative 4: monotonic_u32 signal missing reset_before_exec: 0 -> replay unsafe!
        let mut bad_rst = m.clone();
        bad_rst.buffers.get_mut("mb.dma_done").unwrap().reset_before_exec = None;
        let err_rst = verify(&bad_rst, None).expect_err("missing reset_before_exec must fail");
        assert!(err_rst.has_code("E05_REPLAY_UNSAFE"), "got: {err_rst}");

        // Negative 5: Attention call missing update_on: ["max_ctx"] -> graph soundness error.
        let mut bad_upd = m.clone();
        bad_upd.programs.get_mut("decode").unwrap().calls[0].update_on.clear();
        let err_upd = verify(&bad_upd, None).expect_err("missing update_on must fail");
        assert!(err_upd.has_code("E07_GRAPH_MISSING_UPDATE_ON"), "got: {err_upd}");
    }

    #[test]
    fn speculative_decode_manifest_passes_all_rules() {
        let spec_json = r#"{
          "schema_version": "edge-1",
          "model": "test-spec-decode-8",
          "constants": { "H": 2048, "BLOCK_SIZE": 8 },
          "calib": {
            "CPU_WORKERS": { "dtype": "u32", "default": 6, "min": 1, "max": 24 }
          },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "vars": {
            "seqs":    { "max": 1,       "role": "num_seqs",     "graph_mode": "bucket",      "buckets": [1] },
            "tokens":  { "max": 8,       "role": "total_tokens", "graph_mode": "bucket",      "buckets": [1, 8] },
            "max_ctx": { "max": 1048576, "role": "max_context",  "graph_mode": "update_node", "buckets": [2048, 32768, 262144, 1048576] }
          },
          "states": {
            "kv_cache":     { "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 4096, "page_tokens": 16, "backing_arena": "ram_pool" },
            "gdn_rec":      { "arena": "elastic", "kind": "per_seq",      "bytes_per_seq": 134217728 },
            "expert_cache": { "arena": "elastic", "kind": "byte_pool",    "min_bytes": 1073741824, "shrink_tail_first": true },
            "draft_kv":     { "arena": "vram",    "kind": "paged_tokens", "bytes_per_token": 5120, "page_tokens": 16 }
          },
          "buffers": {
            "in_tokens":    { "arena": "vram",     "dtype": "i32",     "shape": ["tokens"], "kind": "input",  "fill": "input_tokens" },
            "in_pos":       { "arena": "vram",     "dtype": "i32",     "shape": [3, "tokens"], "kind": "input", "fill": "position" },
            "draft.fc":     { "arena": "vram",     "dtype": "bf16",    "shape": [2048, 10240], "kind": "weight", "bind": ["draft::fc.weight"] },
            "draft.hnorm":  { "arena": "vram",     "dtype": "bf16",    "shape": [2048],        "kind": "weight", "bind": ["draft::hidden_norm.weight"] },
            "draft.norm":   { "arena": "vram",     "dtype": "bf16",    "shape": [2048],        "kind": "weight", "bind": ["draft::norm.weight"] },
            "draft.l0_q":   { "arena": "vram",     "dtype": "bf16",    "shape": [2048, 2048],  "kind": "weight", "bind": ["draft::layers.0.self_attn.q_proj.weight"] },
            "ram.experts":  { "arena": "ram_pool", "dtype": "fp8e4m3", "shape": [256, 1024],   "kind": "weight", "bind": ["layers.0.experts.0.gate_proj.weight"] },
            "vram.hidden":  { "arena": "vram",     "dtype": "bf16",    "shape": ["tokens", "H"], "kind": "workspace" },
            "mb.ready":     { "arena": "mailbox",  "dtype": "u64",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":      { "arena": "mailbox",  "dtype": "u64",     "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.x":         { "arena": "mailbox",  "dtype": "bf16",    "shape": ["tokens", "H"], "align": 64, "kind": "workspace" },
            "mb.y":         { "arena": "mailbox",  "dtype": "f32",     "shape": ["tokens", "H"], "align": 64, "kind": "workspace" },
            "out_tokens":   { "arena": "vram",     "dtype": "i32",     "shape": ["seqs", "BLOCK_SIZE"], "kind": "output", "fill": "output_tokens" },
            "out_count":    { "arena": "vram",     "dtype": "i32",     "shape": ["seqs"],               "kind": "output", "fill": "accepted_count" }
          },
          "modules": {
            "gpu_m": { "target": "cubin",    "source": "draft.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
            "cpu_m": { "target": "cpu_cabi", "source": "moe.so",      "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "draft_propose": {
              "params": ["in buffer<i32>@vram", "in buffer<i32>@vram",
                         "in buffer<bf16>@vram", "in buffer<bf16>@vram", "in buffer<bf16>@vram", "in buffer<bf16>@vram",
                         "inout state@vram", "out buffer<bf16>@vram", "out buffer<bf16>@mailbox",
                         "out buffer<u64>@mailbox", "out buffer<u64>@mailbox"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "draft_propose_k", "grid": ["tokens", 1, 1], "block": [128, 1, 1] }] }
            },
            "cpu_moe": {
              "params": ["in buffer<fp8e4m3>@ram_pool", "in buffer<bf16>@mailbox", "out buffer<f32>@mailbox", "u64"],
              "impl": { "launches": [{ "module": "cpu_m", "entry": "cpu_moe_run" }] }
            },
            "wait_u64": {
              "params": ["in buffer<u64>@mailbox", "u64"],
              "impl": { "launches": [{ "entry": "memop:wait_u64_ge" }] }
            },
            "verify_and_replay_ssm": {
              "params": ["in buffer<bf16>@vram", "in buffer<f32>@mailbox",
                         "inout state@elastic", "inout state@elastic", "inout state@elastic",
                         "out buffer<i32>@vram", "out buffer<i32>@vram", "u32"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "verify_replay_ssm", "grid": ["seqs", 1, 1], "block": [256, 1, 1] }] }
            }
          },
          "workers": {
            "cpu_moe": {
              "device": "cpu",
              "numa": "gpu_local",
              "threads": { "calib": "CPU_WORKERS" },
              "watch":  { "buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": true },
              "reads":  ["ram.experts", "mb.x"],
              "writes": ["mb.y"],
              "op":     "cpu_moe",
              "args":   [{ "buf": "ram.experts" }, { "buf": "mb.x" }, { "buf": "mb.y" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "store_release_u64", "value": "watch_seq" }
            }
          },
          "programs": {
            "spec_decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 8 },
              "graph": true,
              "active_workers": ["cpu_moe"],
              "calls": [
                { "label": "draft_propose", "op": "draft_propose", "triggers_worker": "cpu_moe", "bypass_signals": ["mb.done"],
                  "args": [{ "buf": "in_tokens" }, { "buf": "in_pos" }, { "buf": "draft.fc" }, { "buf": "draft.hnorm" },
                           { "buf": "draft.norm" }, { "buf": "draft.l0_q" }, { "state": "draft_kv" },
                           { "buf": "vram.hidden" }, { "buf": "mb.x" }, { "buf": "mb.ready" }, { "buf": "mb.done" }] },
                { "label": "wait_cpu", "op": "wait_u64", "args": [{ "buf": "mb.done" }, { "u64": 1 }] },
                { "label": "verify_replay", "op": "verify_and_replay_ssm", "update_on": ["max_ctx"],
                  "args": [{ "buf": "vram.hidden" }, { "buf": "mb.y" }, { "state": "kv_cache" }, { "state": "gdn_rec" },
                           { "state": "expert_cache" }, { "buf": "out_tokens" }, { "buf": "out_count" }, { "var": "max_ctx" }] }
              ]
            }
          }
        }"#;

        let verified =
            Verified::from_json_str(spec_json, None).expect("speculative edge-1 manifest must pass all 8 static rules");
        let proto = Protocol::check(&verified).expect("speculative protocol check must pass");
        assert_eq!(proto.widest_spec_decode().unwrap().name, "spec_decode");
        assert_eq!(proto.widest_spec_decode().unwrap().tokens_per_seq.fixed(), Some(8));
        assert!(proto.widest_spec_decode().unwrap().emits_tokens);
        assert!(proto.widest_spec_decode().unwrap().emits_count);
        assert_eq!(proto.fill(Fill::Position).unwrap().width, 3);
        assert_eq!(proto.kv_state.as_deref(), Some("kv_cache"));
        assert_eq!(proto.per_seq_state.as_deref(), Some("gdn_rec"));
        assert_eq!(proto.byte_pool_state.as_deref(), Some("expert_cache"));
        let layout = compute_layout(&verified, None).expect("compute layout for speculative manifest");
        assert_eq!(layout.buffers["out_tokens"].bytes, 8 * 4);
        assert_eq!(layout.buffers["out_count"].bytes, 4);
        assert_eq!(layout.buffers["draft.norm"].bytes, 2048 * 2);
    }

    #[test]
    fn schema_golden_matches_rust_types() {
        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schema/manifest-edge-v1.schema.json");
        let on_disk = fs::read_to_string(&golden_path).unwrap_or_else(|e| {
            panic!(
                "missing schema golden `{}` (regenerate via `cargo run -p kaze-edge-manifest --example gen_schema > schema/manifest-edge-v1.schema.json`): {e}",
                golden_path.display()
            )
        });
        assert_eq!(
            on_disk,
            json_schema_pretty(),
            "schema/manifest-edge-v1.schema.json drifted from kaze-edge-manifest types"
        );
    }

    #[test]
    fn protocol_rejects_duplicate_fills_partial_sampling_and_duplicate_tps() {
        // 1. Duplicate fill role (`input_tokens`)
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let mut dup_tok = m1.buffers["token_ids"].clone();
        dup_tok.fill = Some(Fill::InputTokens);
        m1.buffers.insert("token_ids_dup".into(), dup_tok);
        // Reference it in an unused-bypass way? Actually add it to an op or check protocol directly
        // on a verified manifest with a second input_tokens buffer referenced by a call.
        m1.ops.insert(
            "touch_dup".into(),
            OpSpec {
                params: vec!["in buffer<i64>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Module(ModuleLaunch {
                        module: "moe_gpu".into(),
                        entry: "touch_dup_k".into(),
                        params: None,
                        grid: Some([Expr::Int(1), Expr::Int(1), Expr::Int(1)]),
                        block: Some([32, 1, 1]),
                        shared_mem: None,
                        when: None,
                        args: None,
                    })],
                },
            },
        );
        m1.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("touch_dup".into()),
            op: "touch_dup".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "token_ids_dup".into(), offset: 0 }],
        });
        let v1 = verify(&m1, None).expect("manifest valid statically");
        let e1 = Protocol::check(&v1).expect_err("duplicate input_tokens fill must fail Protocol");
        assert!(e1.to_string().contains("duplicate fill"), "got: {e1}");

        // 2. Partial sampling 5-tuple (only temperature without top_p/top_k/min_p/seed)
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.insert(
            "in_temp".into(),
            BufferSpec {
                arena: "vram".into(),
                dtype: DType::F32,
                shape: vec![Dim::Ident("seqs".into())],
                align: None,
                kind: BufferKind::Input,
                domain: None,
                bind: vec![],
                fill: Some(Fill::Temperature),
                reset_before_exec: None,
                overflow_arena: None,
                preserve_on_reset: false,
            },
        );
        m2.ops.insert(
            "touch_temp".into(),
            OpSpec {
                params: vec!["in buffer<f32>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Module(ModuleLaunch {
                        module: "moe_gpu".into(),
                        entry: "touch_temp_k".into(),
                        params: None,
                        grid: Some([Expr::Int(1), Expr::Int(1), Expr::Int(1)]),
                        block: Some([32, 1, 1]),
                        shared_mem: None,
                        when: None,
                        args: None,
                    })],
                },
            },
        );
        m2.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("touch_temp".into()),
            op: "touch_temp".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "in_temp".into(), offset: 0 }],
        });
        let v2 = verify(&m2, None).expect("manifest valid statically");
        let e2 = Protocol::check(&v2).expect_err("partial sampling tuple must fail Protocol");
        assert!(e2.to_string().contains("sampling fills"), "got: {e2}");

        // 3. Duplicate fixed tokens_per_seq in spec_decode programs
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let prog_clone = m3.programs["spec_decode"].clone();
        m3.programs.insert("spec_decode_alt".into(), prog_clone);
        let v3 = verify(&m3, None).expect("manifest valid statically");
        let e3 = Protocol::check(&v3).expect_err("duplicate fixed tokens_per_seq must fail");
        assert!(e3.to_string().contains("tokens_per_seq=4"), "got: {e3}");
    }

    #[test]
    fn auxiliary_non_step_program_accepted_and_classified_in_protocol() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.programs.insert(
            "encode_vision".into(),
            ProgramSpec {
                derive: false,
                init: false,
                step: None,
                role: Some(ProgramRole::EncodeVision),
                graph: false,
                active_workers: vec![],
                transient_vmm_states: vec![],
                calls: vec![Call {
                    label: Some("aux_call".into()),
                    op: "shared_expert".into(),
                    lane: 0,
                    after: vec![],
                    update_on: vec![],
                    triggers_worker: None,
                    bypass_signals: vec![],
                    preserve_on_reset: false,
                    args: vec![
                        CallArg::Buf { buf: "l0.x".into(), offset: 0 },
                        CallArg::Buf { buf: "l0.shared_out".into(), offset: 0 },
                    ],
                }],
            },
        );
        let verified = verify(&m, None).expect("auxiliary non-step program must verify");
        let proto = Protocol::check(&verified).expect("protocol check must succeed");
        assert_eq!(proto.auxiliary_programs, vec!["encode_vision".to_string()]);
        assert_eq!(proto.encode_vision_program.as_deref(), Some("encode_vision"));
    }

    #[test]
    fn rule8_partial_and_post_derive_kew_verification() {
        let dir = make_temp_dir("rule8_partial_derive");
        let wdir_partial = dir.join("kew_partial");
        let wdir_derived = dir.join("kew_derived");
        let wdir_st = dir.join("raw_st");
        fs::create_dir_all(&wdir_partial).unwrap();
        fs::create_dir_all(&wdir_derived).unwrap();
        fs::create_dir_all(&wdir_st).unwrap();

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-partial-derive",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned" },
            "mailbox":  { "tier": "host_mapped", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "raw_w":    { "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "source", "bind": ["raw_w"] },
            "pack_w":   { "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "weight" },
            "cold_w":   { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["cold_w"] },
            "stage_w":  { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "mb.req":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":   { "arena": "mailbox",  "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "repack": {
              "params": ["in buffer<u8>@vram", "out buffer<u8>@vram"],
              "impl": { "launches": [{ "module": "g", "entry": "repack_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            },
            "ring": {
              "params": ["out buffer<u32>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "wait": {
              "params": ["in buffer<u32>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "noop_use": {
              "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool"],
              "impl": { "launches": [{ "module": "g", "entry": "use_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
          },
          "workers": {
            "nvme_r": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["cold_w", "mb.ids"],
              "writes": ["stage_w"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "cold_w" }, { "buf": "mb.ids" }, { "buf": "stage_w" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "derive_w": {
              "derive": true,
              "calls": [{ "op": "repack", "args": [{ "buf": "raw_w" }, { "buf": "pack_w" }] }]
            },
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nvme_r"],
              "calls": [
                { "op": "ring", "triggers_worker": "nvme_r", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "noop_use", "args": [{ "buf": "pack_w" }, { "buf": "stage_w" }] }
              ]
            }
          }
        }"#;
        let verified = Verified::from_json_str(manifest_json, None).expect("manifest verifies");
        let m = verified.manifest();

        // Raw safetensors fallback containing `raw_w`
        let st_hdr = br#"{"raw_w":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}"#;
        let mut stf = fs::File::create(wdir_st.join("model.safetensors")).unwrap();
        stf.write_all(&(st_hdr.len() as u64).to_le_bytes()).unwrap();
        stf.write_all(st_hdr).unwrap();
        stf.write_all(&vec![0u8; 4096]).unwrap();

        // Partial `.kew` containing ONLY `cold_w` (nvme_direct selective pack)
        fs::write(wdir_partial.join("shard_0000.kew"), vec![0u8; 4096]).unwrap();
        let mut partial_bufs = BTreeMap::new();
        partial_bufs.insert(
            "cold_w".to_string(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: None,
            },
        );
        let partial_idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: m.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: true,
            derive_completed: false,
            manifest_sha256: Some(kew_weights_fingerprint(m, ["cold_w"], false)),
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
            buffers: partial_bufs,
        };
        fs::write(wdir_partial.join(KEW_INDEX_FILENAME), partial_idx.to_json_pretty().unwrap()).unwrap();

        // Passing partial `.kew` as SOLE `--weights` without `.safetensors` fallback MUST fail closed!
        let err_sole_partial = verify_artifacts(&verified, None, Some(&wdir_partial))
            .expect_err("partial .kew as sole weights without safetensors fallback must fail");
        assert!(err_sole_partial.has_code("E08_KEW_BUFFER_MISSING"), "got: {err_sole_partial}");

        // Passing partial `.kew` as `kew_cache_dir` alongside `.safetensors` `weights_dir` PASSES!
        verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                weights_dir: Some(&wdir_st),
                kew_cache_dir: Some(&wdir_partial),
                ..Default::default()
            },
        )
        .expect("hybrid selective .kew cache + safetensors fallback must pass Rule 8");

        // Post-derive `.kew` containing `pack_w` + `cold_w`, omitting `raw_w` (source)
        fs::write(wdir_derived.join("shard_0000.kew"), vec![0u8; 8192]).unwrap();
        let mut derived_bufs = BTreeMap::new();
        derived_bufs.insert(
            "pack_w".to_string(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: None,
            },
        );
        derived_bufs.insert(
            "cold_w".to_string(),
            KewBufferEntry {
                shard: 0,
                offset: 4096,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: None,
            },
        );
        let derived_idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: m.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: false,
            derive_completed: true,
            manifest_sha256: Some(kew_weights_fingerprint(m, ["pack_w", "cold_w"], true)),
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 8192 }],
            buffers: derived_bufs,
        };
        fs::write(wdir_derived.join(KEW_INDEX_FILENAME), derived_idx.to_json_pretty().unwrap()).unwrap();
        verify_artifacts(&verified, None, Some(&wdir_derived))
            .expect("post-derive .kew omitting source buffer must pass Rule 8");

        // Negative: post-derive `.kew` missing `pack_w` must fail
        let mut bad_derived = derived_idx.clone();
        bad_derived.buffers.remove("pack_w");
        fs::write(wdir_derived.join(KEW_INDEX_FILENAME), bad_derived.to_json_pretty().unwrap()).unwrap();
        let err = verify_artifacts(&verified, None, Some(&wdir_derived))
            .expect_err("post-derive .kew missing final weight must fail");
        assert!(err.has_code("E08_KEW_BUFFER_MISSING"), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chat_parser_enums_fail_closed_on_typos() {
        let valid = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).expect("valid chat parsers");
        let chat = valid.chat.expect("chat present");
        assert_eq!(chat.tool_parser, Some(ToolParser::XmlFunction));
        assert_eq!(chat.reasoning_parser, Some(ReasoningParser::ThinkTags));

        // Every enum variant roundtrips via FromStr/Display
        for tp in
            [ToolParser::None, ToolParser::XmlFunction, ToolParser::JsonTag, ToolParser::JsonArray, ToolParser::Auto]
        {
            assert_eq!(tp.to_string().parse::<ToolParser>().unwrap(), tp);
        }
        for rp in [ReasoningParser::None, ReasoningParser::ThinkTags, ReasoningParser::Auto] {
            assert_eq!(rp.to_string().parse::<ReasoningParser>().unwrap(), rp);
        }

        // Typo in tool_parser or reasoning_parser fails closed at parse time
        let bad_tp = VALID_HYBRID_OFFLOAD_MANIFEST.replace("xml_function", "xml_functoin");
        assert!(Manifest::from_json_str(&bad_tp).is_err());

        let bad_rp = VALID_HYBRID_OFFLOAD_MANIFEST.replace("think_tags", "thnik_tags");
        assert!(Manifest::from_json_str(&bad_rp).is_err());
    }

    #[test]
    fn moe_config_verified_and_projected_into_protocol() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.moe = Some(MoeConfig { num_experts_per_layer: 128, top_k: 4 });
        let verified = verify(&m, None).expect("valid moe config must pass");
        let proto = Protocol::check(&verified).expect("protocol check");
        assert_eq!(proto.moe, Some(MoeConfig { num_experts_per_layer: 128, top_k: 4 }));

        m.moe = Some(MoeConfig { num_experts_per_layer: 8, top_k: 16 });
        let err = verify(&m, None).expect_err("top_k > num_experts_per_layer must fail");
        assert!(err.has_code("E01_MOE_CONFIG"), "got: {err}");

        m.moe = Some(MoeConfig { num_experts_per_layer: 8, top_k: 0 });
        let err2 = verify(&m, None).expect_err("top_k == 0 must fail");
        assert!(err2.has_code("E01_MOE_CONFIG"), "got: {err2}");
    }

    #[test]
    fn preserve_on_reset_buffers_and_init_calls_and_cache_slot_owner_fill() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "test-preserve-reset",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": {
            "cache.slot_owner": {
              "arena": "vram", "dtype": "i32", "shape": [64], "kind": "carry",
              "fill": "cache_slot_owner", "preserve_on_reset": true
            },
            "seq.scratch": {
              "arena": "vram", "dtype": "i32", "shape": [64], "kind": "carry"
            }
          },
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "init_tbl": {
              "params": ["out buffer<i32>@vram"],
              "impl": { "launches": [{ "module": "g", "entry": "init_tbl_k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "init": {
              "init": true,
              "calls": [
                { "label": "init_cache", "op": "init_tbl", "preserve_on_reset": true, "args": [{ "buf": "cache.slot_owner" }] },
                { "label": "init_seq",   "op": "init_tbl", "args": [{ "buf": "seq.scratch" }] }
              ]
            }
          }
        }"#;
        let verified = Verified::from_json_str(json, None).expect("valid preserve_on_reset must pass");
        let proto = Protocol::check(&verified).expect("protocol check");
        assert!(proto.preserved_carry_buffers.contains("cache.slot_owner"));
        assert!(!proto.preserved_carry_buffers.contains("seq.scratch"));
        assert_eq!(proto.fill(Fill::CacheSlotOwner).unwrap().name, "cache.slot_owner");

        // Negative 1: preserve_on_reset on non-carry buffer
        let mut bad_buf = verified.into_inner();
        bad_buf.buffers.get_mut("seq.scratch").unwrap().kind = BufferKind::Workspace;
        bad_buf.buffers.get_mut("seq.scratch").unwrap().preserve_on_reset = true;
        let err1 = verify(&bad_buf, None).expect_err("preserve_on_reset on workspace must fail");
        assert!(err1.has_code("E01_PRESERVE_ON_RESET"), "got: {err1}");

        // Negative 2: preserve_on_reset on call outside init: true program
        let mut bad_call = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        bad_call.programs.get_mut("spec_decode").unwrap().calls[0].preserve_on_reset = true;
        let err2 = verify(&bad_call, None).expect_err("preserve_on_reset outside init program must fail");
        assert!(err2.has_code("E01_PRESERVE_ON_RESET"), "got: {err2}");

        // Negative 3: Fill::CacheSlotOwner on Input buffer instead of Carry
        let mut bad_fill = Manifest::from_json_str(json).unwrap();
        bad_fill.buffers.get_mut("cache.slot_owner").unwrap().kind = BufferKind::Input;
        bad_fill.buffers.get_mut("cache.slot_owner").unwrap().preserve_on_reset = false;
        let err3 = verify(&bad_fill, None).expect_err("CacheSlotOwner on input must fail");
        assert!(err3.has_code("E01_FILL_KIND"), "got: {err3}");
    }

    #[test]
    fn calib_roles_program_roles_states_and_ngram_width_projected_and_unique() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.calib.get_mut("FRAC_Q16").unwrap().role = Some(CalibRole::OffloadFracQ16);
        m.calib.get_mut("CPU_WORKERS").unwrap().role = Some(CalibRole::CpuWorkers);
        m.programs.insert(
            "aux_draft".into(),
            ProgramSpec {
                derive: false,
                init: false,
                step: None,
                role: Some(ProgramRole::Draft),
                graph: false,
                active_workers: vec![],
                transient_vmm_states: vec![],
                calls: vec![Call {
                    label: Some("draft_step".into()),
                    op: "shared_expert".into(),
                    lane: 0,
                    after: vec![],
                    update_on: vec![],
                    triggers_worker: None,
                    bypass_signals: vec![],
                    preserve_on_reset: false,
                    args: vec![
                        CallArg::Buf { buf: "l0.x".into(), offset: 0 },
                        CallArg::Buf { buf: "l0.shared_out".into(), offset: 0 },
                    ],
                }],
            },
        );
        let verified = verify(&m, None).expect("calib & program roles must pass");
        let proto = Protocol::check(&verified).expect("protocol check");
        assert_eq!(proto.calib_name(CalibRole::OffloadFracQ16), Some("FRAC_Q16"));
        assert_eq!(proto.calib_name(CalibRole::CpuWorkers), Some("CPU_WORKERS"));
        assert_eq!(proto.calib_name(CalibRole::KvResidentPages), None);
        assert_eq!(proto.draft_program.as_deref(), Some("aux_draft"));
        assert_eq!(proto.byte_pool_state.as_deref(), Some("expert_cache"));
        assert_eq!(proto.states.get("expert_cache"), Some(&StateKind::BytePool));

        // Duplicate CalibRole rejected
        let mut dup_calib = m.clone();
        dup_calib.calib.get_mut("CPU_WORKERS").unwrap().role = Some(CalibRole::OffloadFracQ16);
        let err_c = verify(&dup_calib, None).expect_err("duplicate calib role must fail");
        assert!(err_c.has_code("E01_CALIB_ROLE"), "got: {err_c}");

        // ProgramRole combined with step rejected
        let mut bad_prog = m.clone();
        bad_prog.programs.get_mut("spec_decode").unwrap().role = Some(ProgramRole::EncodeVision);
        let err_p = verify(&bad_prog, None).expect_err("role + step must fail");
        assert!(err_p.has_code("E01_PROGRAM_ROLE"), "got: {err_p}");

        // Duplicate ProgramRole rejected
        let mut dup_prog = m.clone();
        let draft_clone = dup_prog.programs["aux_draft"].clone();
        dup_prog.programs.insert("aux_draft_2".into(), draft_clone);
        let err_dp = verify(&dup_prog, None).expect_err("duplicate program role must fail");
        assert!(err_dp.has_code("E01_PROGRAM_ROLE"), "got: {err_dp}");

        // Ngram width projected cleanly from 1D and 2D Fill::NgramIds
        let mut ngram_m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        ngram_m.buffers.insert(
            "in_ngram".into(),
            BufferSpec {
                arena: "vram".into(),
                dtype: DType::I64,
                shape: vec![Dim::Ident("tokens".into()), Dim::Const(4)],
                kind: BufferKind::Input,
                align: None,
                reset_before_exec: None,
                fill: Some(Fill::NgramIds),
                domain: None,
                bind: vec![],
                overflow_arena: None,
                preserve_on_reset: false,
            },
        );
        ngram_m.ops.insert(
            "touch_ngram".into(),
            OpSpec {
                params: vec!["in buffer<i64>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Module(ModuleLaunch {
                        module: "moe_gpu".into(),
                        entry: "touch_ngram_k".into(),
                        params: None,
                        grid: Some([Expr::Int(1), Expr::Int(1), Expr::Int(1)]),
                        block: Some([32, 1, 1]),
                        shared_mem: None,
                        when: None,
                        args: None,
                    })],
                },
            },
        );
        ngram_m.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("touch_ngram".into()),
            op: "touch_ngram".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "in_ngram".into(), offset: 0 }],
        });
        let nv = verify(&ngram_m, None).expect("2D ngram_ids must verify");
        let np = Protocol::check(&nv).expect("protocol check");
        assert_eq!(np.ngram_width, Some(4));
    }

    #[test]
    fn state_max_bytes_and_paged_tokens_page_exprs_verified() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "test-state-exprs",
          "constants": { "TOTAL_EXPERTS": 1024, "EXPERT_BYTES": 1048576 },
          "calib": {
            "KV_RES_PAGES":  { "dtype": "u32", "default": 1024, "min": 64, "max": 8192, "role": "kv_resident_pages" },
            "KV_BACK_PAGES": { "dtype": "u32", "default": 4096, "min": 0,  "max": 32768, "role": "kv_backing_pages" }
          },
          "arenas": {
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 16, "min_mib": 64 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local" }
          },
          "states": {
            "expert_cache": {
              "arena": "elastic", "kind": "byte_pool", "min_bytes": 67108864,
              "max_bytes": { "mul": ["TOTAL_EXPERTS", "EXPERT_BYTES"] },
              "shrink_tail_first": true
            },
            "kv_cache": {
              "arena": "elastic", "kind": "paged_tokens", "bytes_per_token": 2048, "page_tokens": 16,
              "initial_pages": { "calib": "KV_RES_PAGES" },
              "backing_pages": { "calib": "KV_BACK_PAGES" },
              "backing_arena": "ram_pool"
            }
          },
          "buffers": {},
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "use_states": {
              "params": ["inout state@elastic", "inout state@elastic"],
              "impl": { "launches": [{ "module": "g", "entry": "use_k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{ "op": "use_states", "args": [{ "state": "expert_cache" }, { "state": "kv_cache" }] }]
            }
          }
        }"#;
        let verified = Verified::from_json_str(json, None).expect("state expressions must pass and mark deps used");
        let proto = Protocol::check(&verified).expect("protocol check");
        assert_eq!(proto.kv_state.as_deref(), Some("kv_cache"));
        assert_eq!(proto.byte_pool_state.as_deref(), Some("expert_cache"));
        assert_eq!(proto.calib_name(CalibRole::KvResidentPages), Some("KV_RES_PAGES"));
        assert_eq!(proto.calib_name(CalibRole::KvBackingPages), Some("KV_BACK_PAGES"));

        // Negative 1: BytePool max_bytes < min_bytes
        let mut bad_max = Manifest::from_json_str(json).unwrap();
        if let StateSpec::BytePool { ref mut max_bytes, .. } = bad_max.states.get_mut("expert_cache").unwrap() {
            *max_bytes = Some(Expr::Int(1024));
        }
        let err1 = verify(&bad_max, None).expect_err("max_bytes < min_bytes must fail");
        assert!(err1.has_code("E01_STATE_SIZE"), "got: {err1}");

        // Negative 2: backing_pages without backing_arena
        let mut bad_back = Manifest::from_json_str(json).unwrap();
        if let StateSpec::PagedTokens { ref mut backing_arena, .. } = bad_back.states.get_mut("kv_cache").unwrap() {
            *backing_arena = None;
        }
        let err2 = verify(&bad_back, None).expect_err("backing_pages without backing_arena must fail");
        assert!(err2.has_code("E01_STATE_BACKING_ARENA"), "got: {err2}");
    }

    #[test]
    fn rejects_unsupported_tvm_ffi_tensormap_and_unknown_extern() {
        // 1. ModuleTarget::TvmFfi rejected fail-closed
        let mut m_tvm = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_tvm.modules.get_mut("moe_gpu").unwrap().target = ModuleTarget::TvmFfi;
        let err_tvm = verify(&m_tvm, None).expect_err("tvm_ffi target must fail closed");
        assert!(err_tvm.has_code("E01_UNSUPPORTED_TARGET"), "got: {err_tvm}");

        // 2. PackFieldSrc::TensorMap rejected fail-closed
        let mut m_tm = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m_tm.ops.get_mut("publish").unwrap().implementation.launches[0] {
            ml.params = Some(vec![ParamType::Bytes(192)]);
            if let Some(LaunchArg::Pack { ref mut pack }) = ml.args.as_mut().and_then(|v| v.first_mut()) {
                pack.size = 192;
                pack.fields.push(PackField {
                    at: 64,
                    width: Some(128),
                    src: PackFieldSrc::TensorMap(TensorMapSpec {
                        param: 0,
                        dtype: DType::Bf16,
                        shape: vec![16, 2048],
                        box_shape: vec![16, 64],
                        strides: vec![],
                        swizzle: None,
                        interleave: None,
                        l2_promotion: None,
                        oob_fill: None,
                    }),
                });
            }
        }
        let err_tm = verify(&m_tm, None).expect_err("tensormap pack field must fail closed");
        assert!(err_tm.has_code("E01_UNSUPPORTED_PACK_SRC"), "got: {err_tm}");

        // 3. Unknown extern:* on Launch::Builtin rejected fail-closed
        let mut m_ext = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_ext.ops.get_mut("shared_expert").unwrap().implementation.launches = vec![Launch::Builtin(BuiltinLaunch {
            entry: "extern:nonexistent_magic_gemm".into(),
            params: None,
            when: None,
            algo: None,
            args: None,
        })];
        let err_ext = verify(&m_ext, None).expect_err("unknown extern:* launch must fail closed");
        assert!(err_ext.has_code("E01_UNKNOWN_EXTERN"), "got: {err_ext}");

        // 4. Known extern:cublaslt_bf16_tn_acc accepted with valid typed 6-arg signature
        let mut m_acc = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_acc.ops.get_mut("shared_expert").unwrap().implementation.launches = vec![Launch::Builtin(BuiltinLaunch {
            entry: "extern:cublaslt_bf16_tn_f32_acc".into(),
            params: None,
            when: None,
            algo: None,
            args: Some(vec![
                LaunchArg::Param { param: 0 },
                LaunchArg::Param { param: 0 },
                LaunchArg::Param { param: 1 },
                LaunchArg::Var { var: "tokens".into() },
                LaunchArg::Constant { constant: "HIDDEN".into() },
                LaunchArg::Constant { constant: "HIDDEN".into() },
            ]),
        })];
        verify(&m_acc, None).expect("known cublaslt _acc extern must pass");

        // 5. Unknown extern:* on worker rejected fail-closed
        let mut m_wext = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_wext.workers.get_mut("cpu_moe").unwrap().op = "extern:bogus_worker_op".into();
        let err_wext = verify(&m_wext, None).expect_err("unknown worker extern:* must fail closed");
        assert!(err_wext.has_code("E01_UNKNOWN_EXTERN"), "got: {err_wext}");
    }

    #[test]
    fn validates_2d_position_shape_ascending_buckets_vmm_chunk_and_machine_smem() {
        // 1. 2D Fill::Position must be [W, total_tokens], NOT [total_tokens, W] or [W, num_seqs]
        let mut m_pos = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_pos.buffers.insert(
            "pos_bad".into(),
            BufferSpec {
                arena: "vram".into(),
                dtype: DType::I32,
                shape: vec![Dim::Ident("tokens".into()), Dim::Const(3)],
                kind: BufferKind::Input,
                align: None,
                reset_before_exec: None,
                fill: Some(Fill::Position),
                domain: None,
                bind: vec![],
                overflow_arena: None,
                preserve_on_reset: false,
            },
        );
        let err_pos = verify(&m_pos, None).expect_err("transposed [tokens, 3] position must fail");
        assert!(err_pos.has_code("E01_FILL_SHAPE"), "got: {err_pos}");

        m_pos.buffers.get_mut("pos_bad").unwrap().shape = vec![Dim::Const(3), Dim::Ident("seqs".into())];
        let err_pos2 = verify(&m_pos, None).expect_err("[3, seqs] position must fail");
        assert!(err_pos2.has_code("E01_FILL_SHAPE"), "got: {err_pos2}");

        // 2. VarSpec.buckets must be strictly ascending
        let mut m_bkt = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_bkt.vars.get_mut("tokens").unwrap().buckets = vec![1, 8, 4, 16];
        let err_bkt = verify(&m_bkt, None).expect_err("unsorted buckets must fail");
        assert!(err_bkt.has_code("E01_VAR_BUCKETS"), "got: {err_bkt}");

        // 3. VramVmm chunk_mib must be a power of two >= 1 (e.g. 2 or 16 passes, 96 or 0 fails)
        let mut m_vmm = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_vmm.arenas.insert("elastic".into(), Arena::VramVmm { chunk_mib: 2, min_mib: 64, device: 0, uma_fold: false });
        verify(&m_vmm, None).expect("chunk_mib=2 (power of two) must pass");

        m_vmm
            .arenas
            .insert("elastic".into(), Arena::VramVmm { chunk_mib: 96, min_mib: 64, device: 0, uma_fold: false });
        let err_vmm = verify(&m_vmm, None).expect_err("non-power-of-two chunk_mib=96 must fail");
        assert!(err_vmm.has_code("E01_ARENA_VMM_CHUNK"), "got: {err_vmm}");

        // 4. GpuInfo::max_shared_mem_bytes takes precedence over SM fallback
        let mut m_smem = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m_smem.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.shared_mem = Some(Expr::Int(131_072));
        }
        let mut machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();
        // Default sm_89 cap (101376) rejects 131072
        assert!(verify(&m_smem, Some(&machine)).unwrap_err().has_code("E01_SMEM_LIMIT"));
        // Probed max_shared_mem_bytes = 232448 overrides fallback and allows 131072
        machine.gpu.max_shared_mem_bytes = Some(232_448);
        verify(&m_smem, Some(&machine)).expect("probed max_shared_mem_bytes should override SM fallback");
        // Probed max_shared_mem_bytes = 65536 rejects 131072
        machine.gpu.max_shared_mem_bytes = Some(65_536);
        assert!(verify(&m_smem, Some(&machine)).unwrap_err().has_code("E01_SMEM_LIMIT"));
    }

    #[test]
    fn rule8_verify_artifacts_with_options_selective_kew_cache_and_draft_overlay() {
        let dir = make_temp_dir("rule8_hybrid_draft");
        let weights_dir = dir.join("base_st");
        let draft_dir = dir.join("draft_st");
        let kew_dir = dir.join("kew_selective");
        fs::create_dir_all(&weights_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();
        fs::create_dir_all(&kew_dir).unwrap();

        let manifest_json = r#"{
          "schema_version": "edge-1",
          "model": "test-hybrid-draft",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned" },
            "mailbox":  { "tier": "host_mapped", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "base_w":   { "arena": "vram",     "dtype": "u8",  "shape": [64],   "kind": "weight", "bind": ["base.weight"] },
            "draft_w":  { "arena": "vram",     "dtype": "u8",  "shape": [64],   "kind": "weight", "bind": ["draft::head.weight"] },
            "nvme_w":   { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["cold.weight"] },
            "stage_w":  { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "mb.req":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ids":   { "arena": "mailbox",  "dtype": "i64", "shape": [1], "align": 64, "kind": "input", "fill": "ngram_ids" }
          },
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "ring": {
              "params": ["out buffer<u32>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "wait": {
              "params": ["in buffer<u32>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "use_w": {
              "params": ["in buffer<u8>@vram", "in buffer<u8>@vram", "in buffer<u8>@ram_pool"],
              "impl": { "launches": [{ "module": "g", "entry": "use_k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "workers": {
            "nvme_r": {
              "device": "nvme",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["nvme_w", "mb.ids"],
              "writes": ["stage_w"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "nvme_w" }, { "buf": "mb.ids" }, { "buf": "stage_w" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["nvme_r"],
              "calls": [
                { "op": "ring", "triggers_worker": "nvme_r", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "use_w", "args": [{ "buf": "base_w" }, { "buf": "draft_w" }, { "buf": "stage_w" }] }
              ]
            }
          }
        }"#;
        let verified = Verified::from_json_str(manifest_json, None).expect("manifest verifies");
        let m = verified.manifest();
        let m_sha = sha256_hex(manifest_json.as_bytes());

        // Write raw base safetensors with UNALIGNED `cold.weight` + `base.weight`
        let base_hdr = br#"{"base.weight":{"dtype":"U8","shape":[64],"data_offsets":[0,64]},"cold.weight":{"dtype":"U8","shape":[4096],"data_offsets":[64,4160]}}"#;
        let mut bf = fs::File::create(weights_dir.join("model.safetensors")).unwrap();
        bf.write_all(&(base_hdr.len() as u64).to_le_bytes()).unwrap();
        bf.write_all(base_hdr).unwrap();
        bf.write_all(&vec![0u8; 4160]).unwrap();

        // Write draft safetensors with `head.weight` (matched as `draft::head.weight`)
        let draft_hdr = br#"{"head.weight":{"dtype":"U8","shape":[64],"data_offsets":[0,64]}}"#;
        let mut df = fs::File::create(draft_dir.join("draft.safetensors")).unwrap();
        df.write_all(&(draft_hdr.len() as u64).to_le_bytes()).unwrap();
        df.write_all(draft_hdr).unwrap();
        df.write_all(&[0u8; 64]).unwrap();

        // Write selective partial `.kew` satisfying `nvme_w` with 4096B alignment + manifest_sha256
        fs::write(kew_dir.join("shard_0000.kew"), vec![0u8; 4096]).unwrap();
        let mut kew_bufs = BTreeMap::new();
        kew_bufs.insert(
            "nvme_w".to_string(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: None,
            },
        );
        let kew_idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: m.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: true,
            derive_completed: false,
            manifest_sha256: Some(m_sha.clone()),
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
            buffers: kew_bufs,
        };
        fs::write(kew_dir.join(KEW_INDEX_FILENAME), kew_idx.to_json_pretty().unwrap()).unwrap();

        // 1. Without kew_cache_dir, raw unaligned `cold.weight` fails E08_NVME_ALIGNMENT
        let err_no_kew = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                weights_dir: Some(&weights_dir),
                draft_weights_dir: Some(&draft_dir),
                ..Default::default()
            },
        )
        .expect_err("raw unaligned nvme_direct without kew_cache must fail");
        assert!(err_no_kew.has_code("E08_NVME_ALIGNMENT"), "got: {err_no_kew}");

        // 2. With selective kew_cache_dir + base weights_dir + draft_weights_dir + matching manifest_sha256: PASSES!
        verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                weights_dir: Some(&weights_dir),
                draft_weights_dir: Some(&draft_dir),
                kew_cache_dir: Some(&kew_dir),
                manifest_sha256: Some(&m_sha),
                ..Default::default()
            },
        )
        .expect("hybrid selective kew_cache + raw weights + draft overlay must pass");

        // 3. Draft-only verification (weights_dir = None) passes for draft:: bindings
        verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions { draft_weights_dir: Some(&draft_dir), ..Default::default() },
        )
        .expect("draft-only verification must pass");

        // 4. Mismatched manifest_sha256 fails closed
        let err_sha = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                kew_cache_dir: Some(&kew_dir),
                manifest_sha256: Some("0000000000000000000000000000000000000000000000000000000000000000"),
                ..Default::default()
            },
        )
        .expect_err("mismatched manifest_sha256 must fail");
        assert!(err_sha.has_code("E08_KEW_MANIFEST_MISMATCH"), "got: {err_sha}");

        // 5. Missing draft_weights_dir when manifest binds `draft::head.weight` fails E08_TENSOR_MISSING
        let err_draft = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                weights_dir: Some(&weights_dir),
                kew_cache_dir: Some(&kew_dir),
                ..Default::default()
            },
        )
        .expect_err("missing draft tensor must fail");
        assert!(err_draft.has_code("E08_TENSOR_MISSING"), "got: {err_draft}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_schema_pins_schema_version_const_edge1() {
        let schema = json_schema();
        let sv = &schema["properties"]["schema_version"];
        assert_eq!(sv["const"], serde_json::Value::String(SCHEMA_VERSION.to_string()));
    }

    // -----------------------------------------------------------------------
    // Round-2 P0 / P1 / P2 Fail-Closed Verifier, PackPlan, CalibRole,
    // Protocol, Rule 8, Expr & snap_bucket Tests
    // -----------------------------------------------------------------------

    #[test]
    fn rule7_rejects_update_node_on_builtin_and_when_not_bucket() {
        // 1. UpdateNode var passed into Launch::Builtin (`extern:cublaslt_bf16_tn`, args: None)
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.ops.insert(
            "builtin_gemm".into(),
            OpSpec {
                params: vec![
                    "in buffer<bf16>@vram".parse().unwrap(),
                    "out buffer<f32>@vram".parse().unwrap(),
                    "i32".parse().unwrap(),
                ],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Builtin(BuiltinLaunch {
                        entry: "extern:cublaslt_bf16_tn".into(),
                        params: None,
                        when: None,
                        algo: None,
                        args: None,
                    })],
                },
            },
        );
        m1.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("bad_builtin_upd".into()),
            op: "builtin_gemm".into(),
            lane: 0,
            after: vec![],
            update_on: vec!["max_ctx".into()],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![
                CallArg::Buf { buf: "l0.x".into(), offset: 0 },
                CallArg::Buf { buf: "l0.gpu_out".into(), offset: 0 },
                CallArg::Var { var: "max_ctx".into() },
            ],
        });
        let err1 = verify(&m1, None).expect_err("UpdateNode var on Launch::Builtin must fail");
        assert!(err1.has_code("E07_GRAPH_UPDATE_ON_BUILTIN"), "got: {err1}");

        // 2. UpdateNode var inside memop:* Launch::Builtin explicit args (even without call.update_on)
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Builtin(ref mut bl) = m2.ops.get_mut("wait_cpu_done").unwrap().implementation.launches[0] {
            bl.args = Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Var { var: "max_ctx".into() }]);
        }
        let err2 = verify(&m2, None).expect_err("UpdateNode var in memop:* args must fail");
        assert!(err2.has_code("E07_GRAPH_UPDATE_ON_BUILTIN"), "got: {err2}");

        // 3. call.update_on on an op with NO `.cubin` Launch::Module (builtin only, no update_node var referenced)
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m3.programs.get_mut("spec_decode").unwrap().calls[4].update_on = vec!["max_ctx".into()];
        let err3 = verify(&m3, None).expect_err("call.update_on on builtin-only op must fail");
        assert!(err3.has_code("E07_GRAPH_UPDATE_ON_BUILTIN"), "got: {err3}");

        // 4. `when.var` using GraphMode::UpdateNode under graph: true -> E07_GRAPH_WHEN_NOT_BUCKET
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m4.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.when = Some(When { var: "max_ctx".into(), min: Some(1), max: Some(8192) });
        }
        let err4 = verify(&m4, None).expect_err("when.var with UpdateNode under graph:true must fail");
        assert!(err4.has_code("E07_GRAPH_WHEN_NOT_BUCKET"), "got: {err4}");

        // 5. `when.var` using GraphMode::Dynamic under graph: true -> E07_GRAPH_WHEN_NOT_BUCKET
        let mut m5 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m5.vars.insert(
            "dyn_flag".into(),
            VarSpec { max: 16, role: None, graph_mode: GraphMode::Dynamic, buckets: vec![] },
        );
        if let Launch::Module(ref mut ml) = m5.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.when = Some(When { var: "dyn_flag".into(), min: Some(1), max: Some(8) });
        }
        let err5 = verify(&m5, None).expect_err("when.var with Dynamic under graph:true must fail");
        assert!(err5.has_code("E07_GRAPH_WHEN_NOT_BUCKET"), "got: {err5}");

        // 6. `when.var` using GraphMode::Bucket under graph: true -> PASSES!
        let mut m6 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m6.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.when = Some(When { var: "tokens".into(), min: Some(1), max: Some(8) });
        }
        verify(&m6, None).expect("when.var with Bucket under graph:true must pass");
    }

    #[test]
    fn rule2_and_rule4_memop_omitted_args_non_param_target_and_nonzero_wait_offset() {
        // 1. Omitted `args: None` on `memop:write_u64` targeting an `in` buffer param must NOT bypass E02_MEMOP_DIR!
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.ops.insert(
            "bad_write".into(),
            OpSpec {
                params: vec!["in buffer<u64>@mailbox".parse().unwrap(), "u64".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Builtin(BuiltinLaunch {
                        entry: "memop:write_u64".into(),
                        params: None,
                        when: None,
                        algo: None,
                        args: None,
                    })],
                },
            },
        );
        m1.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("bad_write".into()),
            op: "bad_write".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "mb.done".into(), offset: 0 }, CallArg::U64 { u64: 1 }],
        });
        let err1 = verify(&m1, None).expect_err("omitted memop:write_u64 args on `in` param must fail");
        assert!(err1.has_code("E02_MEMOP_DIR"), "got: {err1}");

        // 2. Omitted `args: None` on `memop:wait_u64_ge` with wrong op.params arity (1 != 2) -> E02_MEMOP_ARITY
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Builtin(ref mut bl) = m2.ops.get_mut("wait_cpu_done").unwrap().implementation.launches[0] {
            bl.args = None;
        }
        let err2 = verify(&m2, None).expect_err("omitted memop args with 1 param must fail E02_MEMOP_ARITY");
        assert!(err2.has_code("E02_MEMOP_ARITY"), "got: {err2}");

        // 3. Non-`Param` target at `largs[0]` (e.g. `Scratch` or scalar literal) -> E02_MEMOP_TARGET
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Builtin(ref mut bl) = m3.ops.get_mut("wait_cpu_done").unwrap().implementation.launches[0] {
            bl.args = Some(vec![LaunchArg::U64 { u64: 0 }, LaunchArg::U64 { u64: 1 }]);
        }
        let err3 = verify(&m3, None).expect_err("non-Param memop target must fail E02_MEMOP_TARGET");
        assert!(err3.has_code("E02_MEMOP_TARGET"), "got: {err3}");

        // 4. 64B-aligned non-zero offset on `memop:wait` matched against worker signal (offset 0) -> E04_WAIT_OFFSET_MISMATCH
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m4.buffers.get_mut("mb.done").unwrap().shape = vec![Dim::Const(16)]; // 128 bytes
        m4.programs.get_mut("spec_decode").unwrap().calls[4].args[0] =
            CallArg::Buf { buf: "mb.done".into(), offset: 64 };
        let err4 = verify(&m4, None).expect_err("64B-aligned non-zero wait offset vs worker signal must fail");
        assert!(err4.has_code("E04_WAIT_OFFSET_MISMATCH"), "got: {err4}");
        assert!(!err4.has_code("E03_FALSE_SHARING"), "64B offset passes Rule 3; got: {err4}");
    }

    #[test]
    fn worker_extern_validates_offset_alignment_oob_and_tier_isolation() {
        let base = r#"{
          "schema_version": "edge-1",
          "model": "test-worker-extern-checks",
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned" },
            "mailbox":  { "tier": "host_mapped", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "align_bytes": 4096 }
          },
          "buffers": {
            "ram.src":      { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "kind": "weight", "bind": ["ram.t"] },
            "ssd.src":      { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["ssd.t"] },
            "ram.dst":      { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "vram.dst":     { "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "workspace" },
            "mb.dma_ready": { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_plan":  { "arena": "mailbox",  "dtype": "u64", "shape": [16], "align": 64, "kind": "workspace" },
            "mb.nv_req":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.nv_done":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.nv_ids":    { "arena": "mailbox",  "dtype": "i64", "shape": [4], "align": 64, "kind": "workspace" }
          },
          "modules": {},
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } }
          },
          "workers": {
            "dma_w": {
              "device": "dma",
              "watch":  { "buf": "mb.dma_ready", "mode": "monotonic_u32" },
              "reads":  ["ram.src", "mb.dma_plan"],
              "writes": ["vram.dst"],
              "op":     "extern:dma_gather_batch",
              "args":   [{ "buf": "ram.src" }, { "buf": "vram.dst" }, { "buf": "mb.dma_plan" }, { "watch_value": true }],
              "signal": { "buf": "mb.dma_done", "mode": "stream_write_u32", "value": "watch_seq" }
            },
            "nvme_w": {
              "device": "nvme",
              "watch":  { "buf": "mb.nv_req", "mode": "monotonic_u32" },
              "reads":  ["ssd.src", "mb.nv_ids"],
              "writes": ["ram.dst"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ssd.src" }, { "buf": "mb.nv_ids" }, { "buf": "ram.dst" }, { "watch_value": true }],
              "signal": { "buf": "mb.nv_done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "active_workers": ["dma_w", "nvme_w"],
              "calls": [
                { "op": "ring", "triggers_worker": "dma_w",  "bypass_signals": ["mb.dma_done"], "args": [{ "buf": "mb.dma_ready" }] },
                { "op": "ring", "triggers_worker": "nvme_w", "bypass_signals": ["mb.nv_done"],  "args": [{ "buf": "mb.nv_req" }] },
                { "op": "wait", "args": [{ "buf": "mb.dma_done" }] },
                { "op": "wait", "args": [{ "buf": "mb.nv_done" }] }
              ]
            }
          }
        }"#;
        let valid = Manifest::from_json_str(base).unwrap();
        verify(&valid, None).expect("base dma+nvme manifest must verify");

        // 1. Misaligned DMA plan offset (4 % 8 != 0) -> E01_OFFSET_ALIGN
        let mut m1 = valid.clone();
        m1.workers.get_mut("dma_w").unwrap().args[2] =
            WorkerArg::Call(CallArg::Buf { buf: "mb.dma_plan".into(), offset: 4 });
        let err1 = verify(&m1, None).expect_err("misaligned DMA plan offset must fail");
        assert!(err1.has_code("E01_OFFSET_ALIGN"), "got: {err1}");

        // 2. Misaligned NVMe req offset (2 % 8 != 0) -> E01_OFFSET_ALIGN
        let mut m2 = valid.clone();
        m2.workers.get_mut("nvme_w").unwrap().args[1] =
            WorkerArg::Call(CallArg::Buf { buf: "mb.nv_ids".into(), offset: 2 });
        let err2 = verify(&m2, None).expect_err("misaligned NVMe req offset must fail");
        assert!(err2.has_code("E01_OFFSET_ALIGN"), "got: {err2}");

        // 3. OOB offset (>= max_bytes) on DMA plan buffer -> E01_OFFSET_OOB
        let mut m3 = valid.clone();
        m3.workers.get_mut("dma_w").unwrap().args[2] =
            WorkerArg::Call(CallArg::Buf { buf: "mb.dma_plan".into(), offset: 128 }); // 16 * 8 == 128
        let err3 = verify(&m3, None).expect_err("OOB DMA plan offset must fail");
        assert!(err3.has_code("E01_OFFSET_OOB"), "got: {err3}");

        // 4. DMA worker referencing `nvme_direct` buffer -> E02_ARENA_ISOLATION
        let mut m4 = valid.clone();
        m4.workers.get_mut("dma_w").unwrap().reads = vec!["ssd.src".into(), "mb.dma_plan".into()];
        m4.workers.get_mut("dma_w").unwrap().args[0] =
            WorkerArg::Call(CallArg::Buf { buf: "ssd.src".into(), offset: 0 });
        let err4 = verify(&m4, None).expect_err("dma worker referencing nvme_direct must fail");
        assert!(err4.has_code("E02_ARENA_ISOLATION"), "got: {err4}");

        // 5. DMA plan buffer placed in `vram` -> E02_ARENA_ISOLATION
        let mut m5 = valid.clone();
        m5.buffers.get_mut("mb.dma_plan").unwrap().arena = "vram".into();
        let err5 = verify(&m5, None).expect_err("dma plan in vram must fail");
        assert!(err5.has_code("E02_ARENA_ISOLATION"), "got: {err5}");
    }

    #[test]
    fn pack_plan_64bit_widths_pointer_rules_and_cpu_cabi_restrictions() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.calib.insert(
            "BIG_U64".into(),
            CalibSpec {
                dtype: CalibDType::U64,
                default: ConstValue::Uint(10),
                min: ConstValue::Uint(0),
                max: ConstValue::Uint(100),
                role: None,
            },
        );
        m.calib.insert(
            "BIG_I64".into(),
            CalibSpec {
                dtype: CalibDType::I64,
                default: ConstValue::Int(-10),
                min: ConstValue::Int(-100),
                max: ConstValue::Int(100),
                role: None,
            },
        );
        m.constants.insert("HUGE_U64".into(), ConstValue::Uint(5_000_000_000));
        m.constants.insert("HUGE_NEG_I64".into(), ConstValue::Int(-5_000_000_000));
        m.vars.insert(
            "huge_var".into(),
            VarSpec { max: 5_000_000_000, role: None, graph_mode: GraphMode::Dynamic, buckets: vec![] },
        );

        let params: Vec<ParamType> = vec![
            "in buffer<bf16>@vram".parse().unwrap(),
            "inout state@elastic".parse().unwrap(),
            "u64".parse().unwrap(),
        ];

        // 1. Natural widths resolve to 8 for U64/I64 calibs, >u32::MAX / <i32::MIN constants, >u32::MAX vars, pointers
        let pack_ok = Pack {
            size: 64,
            fields: vec![
                PackField { at: 0, width: None, src: PackFieldSrc::Param(0) },
                PackField { at: 8, width: None, src: PackFieldSrc::Param(1) },
                PackField { at: 16, width: None, src: PackFieldSrc::Calib("BIG_U64".into()) },
                PackField { at: 24, width: None, src: PackFieldSrc::Calib("BIG_I64".into()) },
                PackField { at: 32, width: None, src: PackFieldSrc::Constant("HUGE_U64".into()) },
                PackField { at: 40, width: None, src: PackFieldSrc::Constant("HUGE_NEG_I64".into()) },
                PackField { at: 48, width: None, src: PackFieldSrc::Var("huge_var".into()) },
                PackField { at: 56, width: None, src: PackFieldSrc::Scratch("sc".into()) },
            ],
        };
        let plan = PackPlan::from_pack_with_manifest(&pack_ok, &params, &m).expect("64-bit pack must succeed");
        assert!(plan.fields.iter().all(|f| f.width == 8), "all 8 fields must resolve to width 8: {:?}", plan.fields);

        // 2. Pointer param or scratch with explicit `width: 4` MUST fail!
        for bad_ptr_field in [
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Param(0) },
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Param(1) },
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Scratch("sc".into()) },
        ] {
            let p = Pack { size: 8, fields: vec![bad_ptr_field] };
            assert!(PackPlan::from_pack(&p, &params).is_err(), "pointer width 4 must fail");
            assert!(PackPlan::from_pack_with_manifest(&p, &params, &m).is_err(), "pointer width 4 must fail");
        }

        // 3. Narrowing width 4 on 64-bit calib/constant/var MUST fail!
        for bad_narrow in [
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Calib("BIG_U64".into()) },
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Constant("HUGE_U64".into()) },
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Constant("HUGE_NEG_I64".into()) },
            PackField { at: 0, width: Some(4), src: PackFieldSrc::Var("huge_var".into()) },
        ] {
            let p = Pack { size: 8, fields: vec![bad_narrow] };
            assert!(PackPlan::from_pack_with_manifest(&p, &params, &m).is_err(), "64->32 truncation must fail");
        }

        // 4. Unsupported widths outside {1, 4, 8} (e.g. 2, 3, 16) MUST fail!
        for bad_w in [2u32, 3, 16] {
            let p = Pack { size: 32, fields: vec![PackField { at: 0, width: Some(bad_w), src: PackFieldSrc::U32(1) }] };
            assert!(PackPlan::from_pack(&p, &params).is_err(), "width {bad_w} must fail");
            assert!(PackPlan::from_pack_with_manifest(&p, &params, &m).is_err(), "width {bad_w} must fail");
        }

        // 5. Missing explicit `ml.params` when `ml.args` uses `LaunchArg::Pack` -> E01_PACK_PARAMS_REQUIRED
        let mut m_noparams = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m_noparams.ops.get_mut("publish").unwrap().implementation.launches[0] {
            ml.params = None;
        }
        let err_np = verify(&m_noparams, None).expect_err("Pack without explicit ml.params must fail");
        assert!(err_np.has_code("E01_PACK_PARAMS_REQUIRED"), "got: {err_np}");

        // 6. `cpu_cabi` with non-Pack `ml.args` -> E01_CPU_LAUNCH_ARGS
        let mut m_cpu_args = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m_cpu_args.ops.get_mut("cpu_moe_fp8").unwrap().implementation.launches[0] {
            ml.params = None;
            ml.args = Some(vec![LaunchArg::Param { param: 0 }]);
        }
        let err_ca = verify(&m_cpu_args, None).expect_err("cpu_cabi with non-Pack ml.args must fail");
        assert!(err_ca.has_code("E01_CPU_LAUNCH_ARGS"), "got: {err_ca}");

        // 7. CPU worker pack referencing Scratch or Var -> E01_WORKER_PACK_SRC
        let mut m_wpack = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_wpack.ops.get_mut("cpu_moe_fp8").unwrap().scratch.insert(
            "tmp".into(),
            ScratchSpec { arena: Some("ram_pool".into()), dtype: DType::U8, shape: vec![Dim::Const(64)], align: None },
        );
        if let Launch::Module(ref mut ml) = m_wpack.ops.get_mut("cpu_moe_fp8").unwrap().implementation.launches[0] {
            ml.params = Some(vec![ParamType::Bytes(64)]);
            if let Some(LaunchArg::Pack { ref mut pack }) = ml.args.as_mut().and_then(|v| v.first_mut()) {
                pack.size = 64;
                pack.fields.push(PackField { at: 48, width: Some(8), src: PackFieldSrc::Scratch("tmp".into()) });
                pack.fields.push(PackField { at: 56, width: Some(4), src: PackFieldSrc::Var("tokens".into()) });
            }
        }
        let err_wp = verify(&m_wpack, None).expect_err("CPU worker pack with Scratch/Var must fail at verify time");
        assert!(err_wp.has_code("E01_WORKER_PACK_SRC"), "got: {err_wp}");
    }

    #[test]
    fn machine_config_resolves_calib_by_role_and_clamping() {
        assert_eq!(CalibRole::OffloadFracQ16.machine_key(), "offload_frac_q16");
        assert_eq!(CalibRole::CpuWorkers.machine_key(), "cpu_workers");
        assert_eq!(CalibRole::KvResidentPages.machine_key(), "kv_resident_pages");
        assert_eq!(CalibRole::KvBackingPages.machine_key(), "kv_backing_pages");
        assert_eq!(CalibRole::PrefillCpuThreshold.machine_key(), "prefill_cpu_threshold");

        let mut manifest_calib = BTreeMap::new();
        manifest_calib.insert(
            "OFFLOAD_RATIO".to_string(),
            CalibSpec {
                dtype: CalibDType::U32,
                default: ConstValue::Uint(16384),
                min: ConstValue::Uint(0),
                max: ConstValue::Uint(65536),
                role: Some(CalibRole::OffloadFracQ16),
            },
        );
        manifest_calib.insert(
            "THREADS".to_string(),
            CalibSpec {
                dtype: CalibDType::U32,
                default: ConstValue::Uint(4),
                min: ConstValue::Uint(1),
                max: ConstValue::Uint(24),
                role: Some(CalibRole::CpuWorkers),
            },
        );

        // 1. No legacy uppercase alias fallback: unrelated `[calib]` keys fall back to manifest defaults.
        let legacy_machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();
        let res_default = legacy_machine.resolve_calib(&manifest_calib).expect("falls back to manifest defaults");
        assert_eq!(res_default["OFFLOAD_RATIO"], ConstValue::Uint(16384));
        assert_eq!(res_default["THREADS"], ConstValue::Uint(4));

        // 2. Typed `[calib_roles]` resolves & clamps hardware recommendation (64 -> 24) cleanly!
        let mut role_machine = legacy_machine.clone();
        role_machine.calib.clear();
        role_machine.calib_roles.insert(CalibRole::OffloadFracQ16, ConstValue::Uint(22000));
        role_machine.calib_roles.insert(CalibRole::CpuWorkers, ConstValue::Uint(64));
        let toml_str = role_machine.to_toml_string().expect("serialize with calib_roles");
        assert!(toml_str.contains("[calib_roles]"), "toml:\n{toml_str}");
        let reparsed = MachineConfig::from_toml_str(&toml_str).expect("reparse calib_roles");
        assert_eq!(reparsed, role_machine);
        let res_role = reparsed.resolve_calib(&manifest_calib).expect("role resolution + clamp");
        assert_eq!(res_role["OFFLOAD_RATIO"], ConstValue::Uint(22000));
        assert_eq!(res_role["THREADS"], ConstValue::Uint(24)); // clamped from 64 to spec.max (24)

        // 3. Canonical `role.machine_key()` inside `[calib]` resolves when `[calib_roles]` is empty!
        let mut key_machine = legacy_machine.clone();
        key_machine.calib.clear();
        key_machine.calib.insert("offload_frac_q16".into(), ConstValue::Uint(30000));
        key_machine.calib.insert("cpu_workers".into(), ConstValue::Uint(10));
        let res_key = key_machine.resolve_calib(&manifest_calib).expect("machine_key lookup");
        assert_eq!(res_key["OFFLOAD_RATIO"], ConstValue::Uint(30000));
        assert_eq!(res_key["THREADS"], ConstValue::Uint(10));

        // 4. Exact manifest name in `[calib]` takes precedence over `[calib_roles]` and fails closed if OOB!
        let mut exact_machine = role_machine.clone();
        exact_machine.calib.insert("OFFLOAD_RATIO".into(), ConstValue::Uint(5000));
        assert_eq!(exact_machine.resolve_calib(&manifest_calib).unwrap()["OFFLOAD_RATIO"], ConstValue::Uint(5000));
        exact_machine.calib.insert("OFFLOAD_RATIO".into(), ConstValue::Uint(99999));
        assert!(matches!(exact_machine.resolve_calib(&manifest_calib), Err(MachineError::CalibOutOfRange { .. })));

        // 5. Dtype mismatch in `[calib_roles]` fails closed (never silently clamped)!
        let mut bad_dtype = role_machine.clone();
        bad_dtype.calib_roles.insert(CalibRole::OffloadFracQ16, ConstValue::Float(1.5));
        assert!(matches!(bad_dtype.resolve_calib(&manifest_calib), Err(MachineError::CalibTypeMismatch { .. })));
    }

    #[test]
    fn gpu_sm_shared_mem_fallback_table_is_accurate_and_fail_closed() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let base_machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();

        let mut check_cap = |sm: &str, expected_cap: u64| {
            let mut mach = base_machine.clone();
            mach.gpu.sm = sm.to_string();
            mach.gpu.max_shared_mem_bytes = None;

            if let Launch::Module(ref mut ml) = m.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
                ml.shared_mem = Some(Expr::Int(expected_cap));
            }
            verify(&m, Some(&mach)).unwrap_or_else(|e| panic!("{sm} must allow {expected_cap}B: {e}"));

            if let Launch::Module(ref mut ml) = m.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
                ml.shared_mem = Some(Expr::Int(expected_cap + 1));
            }
            let err = verify(&m, Some(&mach)).unwrap_err();
            assert!(err.has_code("E01_SMEM_LIMIT"), "{sm} must reject {}B, got: {err}", expected_cap + 1);
        };

        check_cap("sm_60", 49_152);
        check_cap("sm_61", 49_152);
        check_cap("sm_75", 65_536);
        check_cap("sm_70", 98_304);
        check_cap("sm_72", 98_304);
        check_cap("sm_86", 101_376);
        check_cap("sm_89", 101_376);
        check_cap("sm_120", 101_376);
        check_cap("sm_120a", 101_376);
        check_cap("sm_120f", 101_376);
        check_cap("sm_121", 101_376);
        check_cap("sm_121a", 101_376);
        check_cap("sm_80", 166_912);
        check_cap("sm_87", 166_912);
        check_cap("sm_90", 232_448);
        check_cap("sm_90a", 232_448);
        check_cap("sm_100", 232_448);
        check_cap("sm_100a", 232_448);
        check_cap("sm_103", 232_448);
        check_cap("sm_110", 232_448);
        // Unrecognized explicit SM fails closed at conservative 48 KiB floor!
        check_cap("sm_999", 49_152);
    }

    #[test]
    fn protocol_supports_1d_logits_width_and_check_with_machine() {
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Make `out_y` a 1D `[VOCAB]` logits buffer sized by a calib constant!
        m.calib.insert(
            "VOCAB_CAP".into(),
            CalibSpec {
                dtype: CalibDType::U32,
                default: ConstValue::Uint(32000),
                min: ConstValue::Uint(1024),
                max: ConstValue::Uint(131072),
                role: None,
            },
        );
        m.buffers.get_mut("out_y").unwrap().shape = vec![Dim::Calib { calib: "VOCAB_CAP".into() }];

        let verified = verify(&m, None).expect("1D logits manifest verifies");
        let proto_default = Protocol::check(&verified).expect("default protocol check");
        assert_eq!(proto_default.fill(Fill::Logits).unwrap().width, 32000);

        let mut machine = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();
        machine.calib.insert("VOCAB_CAP".into(), ConstValue::Uint(65536));
        let proto_machine = Protocol::check_with_machine(&verified, Some(&machine)).expect("machine protocol check");
        assert_eq!(proto_machine.fill(Fill::Logits).unwrap().width, 65536);

        // Out-of-range machine calib fails closed in `check_with_machine`
        machine.calib.insert("VOCAB_CAP".into(), ConstValue::Uint(999_999));
        assert!(Protocol::check_with_machine(&verified, Some(&machine)).is_err());
    }

    #[test]
    fn rule8_kew_checks_model_missing_manifest_sha256_and_dtype() {
        let dir = make_temp_dir("rule8_kew_parity");
        let wdir = dir.join("kew");
        fs::create_dir_all(&wdir).unwrap();

        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.constants.insert("EXPERT_BYTES".into(), ConstValue::Uint(4));
        m.buffers.get_mut("ram.experts").unwrap().shape =
            vec![Dim::Const(4), Dim::Const(256), Dim::Ident("EXPERT_BYTES".into())];
        let verified = verify(&m, None).unwrap();

        fs::write(wdir.join("shard_0000.kew"), vec![0u8; 4096]).unwrap();
        let mut bufs = BTreeMap::new();
        bufs.insert(
            "ram.experts".to_string(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::Bf16, // mismatch vs Fp8E4m3!
                sha256: None,
            },
        );
        let bad_idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: "wrong-model-name".into(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: false,
            derive_completed: false,
            manifest_sha256: None, // missing when opts.manifest_sha256 is Some(...)!
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
            buffers: bufs,
        };
        fs::write(wdir.join(KEW_INDEX_FILENAME), bad_idx.to_json_pretty().unwrap()).unwrap();

        let err = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                weights_dir: Some(&wdir),
                manifest_sha256: Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                ..Default::default()
            },
        )
        .expect_err("model, missing manifest_sha256, and dtype mismatches must all fail");
        assert!(err.has_code("E08_KEW_MODEL_MISMATCH"), "got: {err}");
        assert!(err.has_code("E08_KEW_MANIFEST_MISMATCH"), "got: {err}");
        assert!(err.has_code("E08_KEW_DTYPE_MISMATCH"), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rule1_and_rule2_overflow_tiers_worker_pairing_direct_extern_and_calib_bounds() {
        // 1. overflow_arena non-nvme_direct & primary non-host_pinned -> E01_OVERFLOW_ARENA
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.buffers.get_mut("ram.experts").unwrap().overflow_arena = Some("vram".into());
        let err1 = verify(&m1, None).expect_err("non-nvme overflow_arena must fail");
        assert!(err1.has_code("E01_OVERFLOW_ARENA"), "got: {err1}");

        let mut m1b = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1b.arenas.insert("ssd_ro".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        m1b.buffers.get_mut("l0.x").unwrap().overflow_arena = Some("ssd_ro".into());
        let err1b = verify(&m1b, None).expect_err("non-host_pinned primary arena with overflow_arena must fail");
        assert!(err1b.has_code("E01_OVERFLOW_ARENA"), "got: {err1b}");

        // 2. WorkerDevice::Cpu referencing Launch::Builtin -> E02_ARENA_ISOLATION
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.ops.get_mut("cpu_moe_fp8").unwrap().implementation.launches = vec![Launch::Builtin(BuiltinLaunch {
            entry: "extern:dma_gather_2d".into(),
            params: None,
            when: None,
            algo: None,
            args: None,
        })];
        let err2 = verify(&m2, None).expect_err("cpu worker referencing Launch::Builtin must fail");
        assert!(err2.has_code("E02_ARENA_ISOLATION"), "got: {err2}");

        // 3. WorkerDevice::Dma referencing a manifest op -> E02_ARENA_ISOLATION
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m3.workers.get_mut("cpu_moe").unwrap().device = WorkerDevice::Dma;
        let err3 = verify(&m3, None).expect_err("dma worker referencing manifest op must fail");
        assert!(err3.has_code("E02_ARENA_ISOLATION"), "got: {err3}");

        // 4. Direct program call to extern:dma_gather_2d touching nvme_direct -> E02_ARENA_ISOLATION
        //    and worker-only extern:dma_gather_batch / extern:nvme_gather_fixed -> E02_ARENA_ISOLATION
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m4.arenas.insert("ssd_ro".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        m4.buffers.insert(
            "ssd.bad".into(),
            BufferSpec {
                arena: "ssd_ro".into(),
                dtype: DType::Bf16,
                shape: vec![Dim::Const(2048)],
                kind: BufferKind::Weight,
                align: Some(4096),
                reset_before_exec: None,
                fill: None,
                domain: None,
                bind: vec![],
                overflow_arena: None,
                preserve_on_reset: false,
            },
        );
        m4.ops.insert(
            "direct_dma2d".into(),
            OpSpec {
                params: vec!["in buffer<bf16>@ssd_ro".parse().unwrap(), "out buffer<bf16>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Builtin(BuiltinLaunch {
                        entry: "extern:dma_gather_2d".into(),
                        params: None,
                        when: None,
                        algo: None,
                        args: None,
                    })],
                },
            },
        );
        m4.ops.insert(
            "direct_batch".into(),
            OpSpec {
                params: vec!["in buffer<bf16>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Builtin(BuiltinLaunch {
                        entry: "extern:dma_gather_batch".into(),
                        params: None,
                        when: None,
                        algo: None,
                        args: None,
                    })],
                },
            },
        );
        m4.programs.insert(
            "aux_dma".into(),
            ProgramSpec {
                derive: false,
                init: false,
                step: None,
                role: None,
                graph: false,
                active_workers: vec![],
                transient_vmm_states: vec![],
                calls: vec![
                    Call {
                        label: Some("dma2d_nvme".into()),
                        op: "direct_dma2d".into(),
                        lane: 0,
                        after: vec![],
                        update_on: vec![],
                        triggers_worker: None,
                        bypass_signals: vec![],
                        preserve_on_reset: false,
                        args: vec![
                            CallArg::Buf { buf: "ssd.bad".into(), offset: 0 },
                            CallArg::Buf { buf: "l0.x".into(), offset: 0 },
                        ],
                    },
                    Call {
                        label: Some("worker_only_batch".into()),
                        op: "direct_batch".into(),
                        lane: 0,
                        after: vec![],
                        update_on: vec![],
                        triggers_worker: None,
                        bypass_signals: vec![],
                        preserve_on_reset: false,
                        args: vec![CallArg::Buf { buf: "l0.x".into(), offset: 0 }],
                    },
                ],
            },
        );
        let err4 = verify(&m4, None).expect_err("direct extern arena violation & worker-only extern must fail");
        let iso_count = err4.errors.iter().filter(|d| d.code == "E02_ARENA_ISOLATION").count();
        assert!(iso_count >= 2, "expected >=2 E02_ARENA_ISOLATION errors, got: {err4}");

        // 5. Calib `min` / `max` validated against `dtype` (e.g. u32 with min=-5, max=5e9) -> E01_CALIB_RANGE
        let mut m5 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m5.calib.get_mut("FRAC_Q16").unwrap().min = ConstValue::Int(-5);
        m5.calib.get_mut("FRAC_Q16").unwrap().max = ConstValue::Uint(5_000_000_000);
        let err5 = verify(&m5, None).expect_err("out-of-dtype calib min/max must fail");
        let range_count = err5.errors.iter().filter(|d| d.code == "E01_CALIB_RANGE").count();
        assert_eq!(range_count, 2, "expected both min and max E01_CALIB_RANGE errors, got: {err5}");
    }

    #[test]
    fn p2_cancelable_non_nvme_ngram_shape_and_tightened_json_schema() {
        // 1. `cancelable: true` on non-nvme worker -> E01_UNSUPPORTED_CANCELABLE
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.workers.get_mut("cpu_moe").unwrap().cancelable = true;
        let err1 = verify(&m1, None).expect_err("cancelable:true on cpu worker must fail");
        assert!(err1.has_code("E01_UNSUPPORTED_CANCELABLE"), "got: {err1}");

        // 2. Fill::NgramIds 1D `[3]` rejected when total_tokens.max > 1; 2D `[seqs, 3]` rejected; `[tokens, 3]` passes
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.insert(
            "ng".into(),
            BufferSpec {
                arena: "vram".into(),
                dtype: DType::I64,
                shape: vec![Dim::Const(3)],
                kind: BufferKind::Input,
                align: None,
                reset_before_exec: None,
                fill: Some(Fill::NgramIds),
                domain: None,
                bind: vec![],
                overflow_arena: None,
                preserve_on_reset: false,
            },
        );
        m2.ops.insert(
            "use_ng".into(),
            OpSpec {
                params: vec!["in buffer<i64>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Module(ModuleLaunch {
                        module: "moe_gpu".into(),
                        entry: "use_ng_k".into(),
                        params: None,
                        grid: Some([Expr::Int(1), Expr::Int(1), Expr::Int(1)]),
                        block: Some([32, 1, 1]),
                        shared_mem: None,
                        when: None,
                        args: None,
                    })],
                },
            },
        );
        m2.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("use_ng".into()),
            op: "use_ng".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "ng".into(), offset: 0 }],
        });
        let err2a = verify(&m2, None).expect_err("1D [3] ngram_ids with total_tokens.max=16 must fail");
        assert!(err2a.has_code("E01_FILL_SHAPE"), "got: {err2a}");

        m2.buffers.get_mut("ng").unwrap().shape = vec![Dim::Ident("seqs".into()), Dim::Const(3)];
        let err2b = verify(&m2, None).expect_err("2D [seqs, 3] ngram_ids must fail");
        assert!(err2b.has_code("E01_FILL_SHAPE"), "got: {err2b}");

        m2.buffers.get_mut("ng").unwrap().shape = vec![Dim::Ident("tokens".into()), Dim::Const(3)];
        verify(&m2, None).expect("2D [tokens, 3] ngram_ids must pass");

        // 3. Tightened JSON Schema assertions
        let schema = json_schema();
        let pf = &schema["$defs"]["PackField"];
        let one_of = pf["oneOf"].as_array().expect("PackField must use oneOf");
        assert_eq!(one_of.len(), 14, "PackField oneOf must cover all 14 source variants");
        for branch in one_of {
            assert_eq!(branch["additionalProperties"], serde_json::Value::Bool(false));
            assert_eq!(branch["required"].as_array().unwrap().len(), 2);
        }
        let pt = &schema["$defs"]["ParamType"];
        assert!(pt["pattern"].as_str().is_some_and(|p| p.starts_with('^') && p.ends_with('$')));
        let pretty = json_schema_pretty();
        assert!(!pretty.contains("PLE"), "schema must not leak model acronym PLE");
        assert!(!pretty.contains("Frozen Contract"), "schema must not contain internal contract numbering");
    }

    #[test]
    fn expr_arithmetic_edge_cases_and_snap_bucket_invariants() {
        let mut constants = BTreeMap::new();
        constants.insert("MAX_U64".into(), ConstValue::Uint(u64::MAX));
        constants.insert("HALF_U64".into(), ConstValue::Uint(1u64 << 32));
        constants.insert("NEG".into(), ConstValue::Int(-7));
        constants.insert("FLT".into(), ConstValue::Float(2.5));
        constants.insert("AMBIG".into(), ConstValue::Uint(1));

        let mut vars = BTreeMap::new();
        vars.insert("AMBIG".into(), 2);
        vars.insert("x".into(), 100);

        let mut calib = BTreeMap::new();
        calib.insert("ZERO".into(), ConstValue::Uint(0));
        calib.insert("NEG_C".into(), ConstValue::Int(-1));

        let env = EvalEnv { constants: &constants, vars: &vars, calib: &calib };

        // CeilDiv edge cases (including u64::MAX without overflow!)
        assert_eq!(Expr::CeilDiv { ceil_div: (Box::new(Expr::Int(0)), Box::new(Expr::Int(7))) }.eval(&env), Ok(0));
        assert_eq!(
            Expr::CeilDiv { ceil_div: (Box::new(Expr::Int(u64::MAX)), Box::new(Expr::Int(1))) }.eval(&env),
            Ok(u64::MAX)
        );
        assert_eq!(
            Expr::CeilDiv { ceil_div: (Box::new(Expr::Int(u64::MAX)), Box::new(Expr::Int(u64::MAX))) }.eval(&env),
            Ok(1)
        );
        assert_eq!(
            Expr::CeilDiv { ceil_div: (Box::new(Expr::Int(0)), Box::new(Expr::Calib { calib: "ZERO".into() })) }
                .eval(&env),
            Err(EvalError::DivByZero)
        );
        for d in 1u64..=17 {
            for n in 0u64..=64 {
                let got =
                    Expr::CeilDiv { ceil_div: (Box::new(Expr::Int(n)), Box::new(Expr::Int(d))) }.eval(&env).unwrap();
                let expected = n.div_ceil(d);
                assert_eq!(got, expected, "ceil_div({n}, {d})");
            }
        }

        // Add & Mul overflow boundaries
        assert_eq!(
            Expr::Add { add: (Box::new(Expr::Constant { constant: "MAX_U64".into() }), Box::new(Expr::Int(1))) }
                .eval(&env),
            Err(EvalError::Overflow)
        );
        assert_eq!(
            Expr::Mul {
                mul: (
                    Box::new(Expr::Constant { constant: "HALF_U64".into() }),
                    Box::new(Expr::Constant { constant: "HALF_U64".into() }),
                )
            }
            .eval(&env),
            Err(EvalError::Overflow)
        );
        assert_eq!(Expr::Mul { mul: (Box::new(Expr::Int(0)), Box::new(Expr::Int(u64::MAX))) }.eval(&env), Ok(0));

        // Clamp saturating subtraction & bounds
        for x in [0u64, 5, 10, 15, 25, u64::MAX] {
            let got = Expr::Clamp { clamp: (Box::new(Expr::Int(x)), Box::new(Expr::Int(10)), Box::new(Expr::Int(8))) }
                .eval(&env)
                .unwrap();
            assert_eq!(got, x.saturating_sub(10).min(8));
        }

        // Identifier / non-integer errors
        assert_eq!(Expr::Ident("AMBIG".into()).eval(&env), Err(EvalError::AmbiguousIdent("AMBIG".into())));
        assert_eq!(Expr::Ident("NEG".into()).eval(&env), Err(EvalError::NonInteger("NEG".into())));
        assert_eq!(Expr::Ident("FLT".into()).eval(&env), Err(EvalError::NonInteger("FLT".into())));
        assert_eq!(Expr::Calib { calib: "NEG_C".into() }.eval(&env), Err(EvalError::NonInteger("NEG_C".into())));
        assert_eq!(Expr::Ident("MISSING".into()).eval(&env), Err(EvalError::UnknownIdent("MISSING".into())));
        assert_eq!(Expr::Var { var: "MISSING".into() }.eval(&env), Err(EvalError::UnknownVar("MISSING".into())));
        assert_eq!(
            Expr::Constant { constant: "MISSING".into() }.eval(&env),
            Err(EvalError::UnknownConstant("MISSING".into()))
        );
        assert_eq!(Expr::Calib { calib: "MISSING".into() }.eval(&env), Err(EvalError::UnknownCalib("MISSING".into())));

        // ConstValue::cmp_num precision near u64::MAX / i64::MIN / NaN
        assert_eq!(
            ConstValue::Uint(u64::MAX).cmp_num(ConstValue::Uint(u64::MAX - 1)),
            Some(std::cmp::Ordering::Greater)
        );
        assert_eq!(ConstValue::Int(-1).cmp_num(ConstValue::Uint(0)), Some(std::cmp::Ordering::Less));
        assert_eq!(ConstValue::Uint(0).cmp_num(ConstValue::Int(-1)), Some(std::cmp::Ordering::Greater));
        assert_eq!(ConstValue::Float(f64::NAN).cmp_num(ConstValue::Uint(0)), None);

        // VarSpec::snap_bucket, VarSpec::bucket_index, and VarBound::snap invariants
        let unbucketed = VarSpec { max: 32, role: None, graph_mode: GraphMode::Dynamic, buckets: vec![] };
        assert_eq!(unbucketed.snap_bucket(0), 1);
        assert_eq!(unbucketed.snap_bucket(1), 1);
        assert_eq!(unbucketed.snap_bucket(17), 17);
        assert_eq!(unbucketed.snap_bucket(999), 32);
        assert_eq!(unbucketed.bucket_index(17), 0);

        let zero_max = VarSpec { max: 0, role: None, graph_mode: GraphMode::Dynamic, buckets: vec![] };
        assert_eq!(zero_max.snap_bucket(0), 1);
        assert_eq!(zero_max.snap_bucket(5), 1);

        let bucketed = VarSpec { max: 64, role: None, graph_mode: GraphMode::Bucket, buckets: vec![1, 4, 16, 64] };
        let bound = VarBound {
            name: "t".into(),
            max: bucketed.max,
            graph_mode: bucketed.graph_mode,
            buckets: bucketed.buckets.clone(),
        };
        let mut prev_snap = 0u64;
        let mut prev_idx = 0usize;
        for v in 0u64..=80 {
            let s = bucketed.snap_bucket(v);
            let b = bound.snap(v);
            let idx = bucketed.bucket_index(v);
            assert_eq!(s, b, "VarSpec::snap_bucket and VarBound::snap must agree at {v}");
            assert!(s >= v.clamp(1, 64) && s <= 64, "snap({v}) = {s}");
            assert!(s >= prev_snap, "snap must be monotone at {v}");
            assert!(idx >= prev_idx, "bucket_index must be monotone at {v}");
            prev_snap = s;
            prev_idx = idx;
        }
        assert_eq!(bucketed.snap_bucket(0), 1);
        assert_eq!(bucketed.snap_bucket(2), 4);
        assert_eq!(bucketed.snap_bucket(4), 4);
        assert_eq!(bucketed.snap_bucket(5), 16);
        assert_eq!(bucketed.snap_bucket(65), 64);
        assert_eq!(bucketed.bucket_index(1), 0);
        assert_eq!(bucketed.bucket_index(2), 1);
        assert_eq!(bucketed.bucket_index(16), 2);
        assert_eq!(bucketed.bucket_index(64), 3);

        // Unsorted buckets fallback + bucket exceeding max clamped to max
        let unsorted = VarSpec { max: 20, role: None, graph_mode: GraphMode::UpdateNode, buckets: vec![32, 4, 16] };
        assert_eq!(unsorted.snap_bucket(3), 4);
        assert_eq!(unsorted.snap_bucket(17), 20);
        assert_eq!(unsorted.bucket_index(3), 0);
        assert_eq!(unsorted.bucket_index(10), 1);
        assert_eq!(unsorted.bucket_index(17), 2);
    }

    #[test]
    fn kew_weights_fingerprint_allows_kernel_edits_and_rejects_weight_or_derive_changes() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "kew-fp-model",
          "constants": { "COLD_ROWS": 4096, "UNRELATED_CACHE_SLOTS": 1024 },
          "arenas": {
            "vram":   { "tier": "vram_static" },
            "ssd_ro": { "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }
          },
          "buffers": {
            "w_cold":    { "arena": "ssd_ro", "dtype": "u8", "shape": ["COLD_ROWS"], "align": 4096, "kind": "weight", "bind": ["cold.w"] },
            "src_w":     { "arena": "vram",   "dtype": "u8", "shape": [64], "kind": "source", "bind": ["src.w"] },
            "derived_w": { "arena": "vram",   "dtype": "u8", "shape": [64], "kind": "weight" }
          },
          "modules": {
            "derive_mod": { "target": "cubin", "source": "derive.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
            "decode_mod": { "target": "cubin", "source": "decode.cubin", "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
          },
          "ops": {
            "op_derive": { "params": ["in buffer<u8>@vram", "out buffer<u8>@vram"], "impl": { "launches": [{ "module": "derive_mod", "entry": "d", "grid": [1,1,1], "block": [32,1,1] }] } },
            "op_decode": { "params": ["in buffer<u8>@vram", "in buffer<u8>@ssd_ro"], "impl": { "launches": [{ "module": "decode_mod", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } }
          },
          "programs": {
            "derive": { "derive": true, "calls": [{ "op": "op_derive", "args": [{ "buf": "src_w" }, { "buf": "derived_w" }] }] },
            "decode": { "step": { "max_seqs": 1, "tokens_per_seq": 1 }, "calls": [{ "op": "op_decode", "args": [{ "buf": "derived_w" }, { "buf": "w_cold" }] }] }
          }
        }"#;
        let base = Manifest::from_json_str(json).unwrap();
        let fp_cold = kew_weights_fingerprint(&base, ["w_cold"], false);
        let fp_post_derive = kew_weights_fingerprint(&base, ["w_cold", "derived_w"], true);

        // 1. Editing decode `.cubin` SHA-256 and unrelated constants preserves BOTH fingerprints!
        let mut kernel_opt = base.clone();
        kernel_opt.modules.get_mut("decode_mod").unwrap().sha256 = "f".repeat(64);
        kernel_opt.constants.insert("UNRELATED_CACHE_SLOTS".into(), ConstValue::Uint(2048));
        assert_eq!(kew_weights_fingerprint(&kernel_opt, ["w_cold"], false), fp_cold);
        // For post-derive, `decode_mod` edit alone preserves fingerprint when constants stay unchanged.
        let mut decode_only = base.clone();
        decode_only.modules.get_mut("decode_mod").unwrap().sha256 = "f".repeat(64);
        assert_eq!(kew_weights_fingerprint(&decode_only, ["w_cold", "derived_w"], true), fp_post_derive);

        // 2. Changing packed buffer `bind`, `dtype`, or referenced `COLD_ROWS` invalidates `fp_cold`.
        let mut bind_changed = base.clone();
        bind_changed.buffers.get_mut("w_cold").unwrap().bind = vec![BindEntry::Tensor("cold.v2".into())];
        assert_ne!(kew_weights_fingerprint(&bind_changed, ["w_cold"], false), fp_cold);

        let mut shape_const_changed = base.clone();
        shape_const_changed.constants.insert("COLD_ROWS".into(), ConstValue::Uint(8192));
        assert_ne!(kew_weights_fingerprint(&shape_const_changed, ["w_cold"], false), fp_cold);

        let mut dtype_changed = base.clone();
        dtype_changed.buffers.get_mut("w_cold").unwrap().dtype = DType::Fp8E4m3;
        assert_ne!(kew_weights_fingerprint(&dtype_changed, ["w_cold"], false), fp_cold);

        // 3. Changing `derive_mod` `.cubin` SHA-256 invalidates `fp_post_derive` (fail-closed)
        //    while leaving pre-derive `fp_cold` unaffected.
        let mut derive_changed = base.clone();
        derive_changed.modules.get_mut("derive_mod").unwrap().sha256 = "e".repeat(64);
        assert_eq!(kew_weights_fingerprint(&derive_changed, ["w_cold"], false), fp_cold);
        assert_ne!(kew_weights_fingerprint(&derive_changed, ["w_cold", "derived_w"], true), fp_post_derive);

        // 4. `kew_fingerprint_matches` accepts kernel-edited manifest against `.kew` stamped with `fp_cold`,
        //    and rejects weight-changed manifest even when caller passes raw manifest SHA-256.
        let mut bufs = BTreeMap::new();
        bufs.insert(
            "w_cold".into(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: None,
            },
        );
        let idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: base.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: true,
            derive_completed: false,
            manifest_sha256: Some(fp_cold),
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
            buffers: bufs,
        };
        kew_fingerprint_matches(&idx, &kernel_opt, Some("deadbeef")).expect("kernel edit must reuse .kew");
        assert!(kew_fingerprint_matches(&idx, &bind_changed, Some("deadbeef")).is_err());
    }

    #[test]
    fn verify_accepts_backing_arena_state_runtime_calib_roles_and_largest_kv_state() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "dual-tier-state-model",
          "vars": {
            "tokens":  { "role": "total_tokens", "max": 64, "graph_mode": "bucket", "buckets": [1, 64] },
            "seqs":    { "role": "num_seqs", "max": 1, "graph_mode": "bucket", "buckets": [1] },
            "max_ctx": { "role": "max_context", "max": 1024, "graph_mode": "update_node" }
          },
          "calib": {
            "OFFLOAD_FRAC": { "role": "offload_frac_q16", "dtype": "u32", "default": 65536, "min": 0, "max": 65536 },
            "KV_RES":       { "role": "kv_resident_pages", "dtype": "u32", "default": 16, "min": 1, "max": 64 },
            "KV_BACK":      { "role": "kv_backing_pages", "dtype": "u32", "default": 64, "min": 16, "max": 1024 }
          },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "vram_vmm": { "tier": "vram_vmm", "chunk_mib": 2 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }
          },
          "states": {
            "idx_cache": {
              "kind": "paged_tokens",
              "arena": "vram_vmm",
              "backing_arena": "ram_pool",
              "bytes_per_token": 640,
              "page_tokens": 16,
              "initial_pages": { "calib": "KV_RES" },
              "backing_pages": { "calib": "KV_BACK" }
            },
            "kv_cache": {
              "kind": "paged_tokens",
              "arena": "vram_vmm",
              "backing_arena": "ram_pool",
              "bytes_per_token": 20480,
              "page_tokens": 16,
              "initial_pages": { "calib": "KV_RES" },
              "backing_pages": { "calib": "KV_BACK" }
            }
          },
          "buffers": {
            "token_ids": { "arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens" },
            "position":  { "arena": "vram", "dtype": "i32", "shape": ["tokens"], "kind": "input", "fill": "position" },
            "slot":      { "arena": "vram", "dtype": "i32", "shape": ["seqs"],   "kind": "input", "fill": "slot" },
            "policy":    { "arena": "vram", "dtype": "u32", "shape": [2],        "kind": "input", "fill": "offload_policy" },
            "logits":    { "arena": "vram", "dtype": "f32", "shape": ["tokens", 32], "kind": "output", "fill": "logits" }
          },
          "modules": {
            "gpu_m": { "target": "cubin", "source": "gpu.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "step_op": {
              "params": [
                "in buffer<i64>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "inout state@vram_vmm",
                "inout state@ram_pool",
                "inout state@vram_vmm",
                "inout state@ram_pool",
                "out buffer<f32>@vram",
                "u32",
                "u32"
              ],
              "impl": {
                "launches": [{
                  "module": "gpu_m",
                  "entry": "step",
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1]
                }]
              }
            }
          },
          "programs": {
            "prefill": {
              "step": { "max_seqs": 1, "tokens_per_seq": "var" },
              "calls": [{
                "op": "step_op",
                "args": [
                  { "buf": "token_ids" }, { "buf": "position" }, { "buf": "slot" }, { "buf": "policy" },
                  { "state": "kv_cache" }, { "state": "kv_cache" },
                  { "state": "idx_cache" }, { "state": "idx_cache" },
                  { "buf": "logits" }, { "var": "tokens" }, { "var": "max_ctx" }
                ]
              }]
            },
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{
                "op": "step_op",
                "args": [
                  { "buf": "token_ids" }, { "buf": "position" }, { "buf": "slot" }, { "buf": "policy" },
                  { "state": "kv_cache" }, { "state": "kv_cache" },
                  { "state": "idx_cache" }, { "state": "idx_cache" },
                  { "buf": "logits" }, { "var": "tokens" }, { "var": "max_ctx" }
                ]
              }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse dual-tier state manifest");
        let verified = verify(&m, None).expect("state@backing_arena and runtime-consumed calib role must pass verify");
        let proto = Protocol::check(&verified).expect("protocol check must pass");
        // Must pick `kv_cache` (20480 B/tok) over alphabetically earlier `idx_cache` (640 B/tok).
        assert_eq!(proto.kv_state.as_deref(), Some("kv_cache"));
    }

    // -----------------------------------------------------------------------
    // Hardening Regression Suite
    // -----------------------------------------------------------------------

    #[test]
    fn symmetric_launch_args_and_params_arity_and_width() {
        // 1. ml.args: Some, ml.params: None with arity mismatch -> E01_LAUNCH_ARITY
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m1.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.params = None;
            ml.args = Some(vec![LaunchArg::Param { param: 0 }]);
        }
        let err1 = verify(&m1, None).expect_err("ml.args arity mismatch with ml.params: None must fail");
        assert!(err1.has_code("E01_LAUNCH_ARITY"), "got: {err1}");

        // 2. ml.args: Some, ml.params: None with incompatible arg type -> E01_LAUNCH_ARG_TYPE
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m2.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.params = None;
            ml.args = Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::U32 { u32: 7 }]);
        }
        let err2 = verify(&m2, None).expect_err("scalar launch arg bound to buffer op.param must fail");
        assert!(err2.has_code("E01_LAUNCH_ARG_TYPE"), "got: {err2}");

        // 3. ml.args: None, ml.params: Some with arity mismatch -> E01_LAUNCH_ARITY
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m3.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.args = None;
            ml.params = Some(vec!["in buffer<bf16>@vram".parse().unwrap()]);
        }
        let err3 = verify(&m3, None).expect_err("ml.params arity mismatch with ml.args: None must fail");
        assert!(err3.has_code("E01_LAUNCH_ARITY"), "got: {err3}");

        // 4. ml.args: None, ml.params: Some with width mismatch (u64 vs u32) -> E01_LAUNCH_ARG_TYPE
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let mut lp = m4.ops["publish"].params.clone();
        lp[6] = "u64".parse().unwrap(); // op.params[6] is i32 (4B), ml.params[6] is u64 (8B)
        if let Launch::Module(ref mut ml) = m4.ops.get_mut("publish").unwrap().implementation.launches[0] {
            ml.args = None;
            ml.params = Some(lp);
        }
        let err4 = verify(&m4, None).expect_err("ml.params scalar width mismatch with ml.args: None must fail");
        assert!(err4.has_code("E01_LAUNCH_ARG_TYPE"), "got: {err4}");

        // 5. Valid symmetric ml.args: Some + ml.params: None passes cleanly
        let mut m5 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m5.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.params = None;
            ml.args = Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Param { param: 1 }]);
        }
        verify(&m5, None).expect("matching ml.args with ml.params: None must pass");
    }

    #[test]
    fn worker_watch_clear_on_ack_invariants() {
        // NonzeroU64 with clear_on_ack: false -> E04_WATCH_CLEAR_REQUIRED
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.workers.get_mut("cpu_moe").unwrap().watch.clear_on_ack = false;
        let err1 = verify(&m1, None).expect_err("NonzeroU64 with clear_on_ack: false must fail");
        assert!(err1.has_code("E04_WATCH_CLEAR_REQUIRED"), "got: {err1}");

        // NonzeroU32 with clear_on_ack: false -> E04_WATCH_CLEAR_REQUIRED
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.get_mut("mb.ready").unwrap().dtype = DType::U32;
        m2.workers.get_mut("cpu_moe").unwrap().watch.mode = WatchMode::NonzeroU32;
        m2.workers.get_mut("cpu_moe").unwrap().watch.clear_on_ack = false;
        let err2 = verify(&m2, None).expect_err("NonzeroU32 with clear_on_ack: false must fail");
        assert!(err2.has_code("E04_WATCH_CLEAR_REQUIRED"), "got: {err2}");

        // MonotonicU64 with clear_on_ack: true -> E04_WATCH_CLEAR_FORBIDDEN
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m3.workers.get_mut("cpu_moe").unwrap().watch.mode = WatchMode::MonotonicU64;
        m3.workers.get_mut("cpu_moe").unwrap().watch.clear_on_ack = true;
        let err3 = verify(&m3, None).expect_err("MonotonicU64 with clear_on_ack: true must fail");
        assert!(err3.has_code("E04_WATCH_CLEAR_FORBIDDEN"), "got: {err3}");
    }

    #[test]
    fn worker_extern_directed_reads_writes_arg_kinds_and_rule6() {
        let base = r#"{
          "schema_version": "edge-1",
          "model": "test-worker-extern-rw",
          "vars": { "tokens": { "max": 8, "role": "total_tokens" } },
          "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pool": { "tier": "host_pinned" },
            "mailbox":  { "tier": "host_mapped", "coherent": true },
            "ssd_ro":   { "tier": "nvme_direct", "align_bytes": 4096 }
          },
          "states": {
            "cache": { "arena": "vram", "kind": "byte_pool", "min_bytes": 4096, "max_bytes": 4096 }
          },
          "buffers": {
            "ram.src":      { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "kind": "weight", "bind": ["w.ram"] },
            "ssd.src":      { "arena": "ssd_ro",   "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["w.ssd"] },
            "ram.dst":      { "arena": "ram_pool", "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "workspace" },
            "vram.dst":     { "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "workspace" },
            "mb.dma_ready": { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_done":  { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.dma_plan":  { "arena": "mailbox",  "dtype": "u64", "shape": [16], "align": 64, "kind": "workspace" },
            "mb.nv_req":    { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.nv_done":   { "arena": "mailbox",  "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.nv_ids":    { "arena": "mailbox",  "dtype": "i64", "shape": [4], "align": 64, "kind": "workspace" },
            "vram.out":     { "arena": "vram",     "dtype": "u8",  "shape": [4096], "kind": "output" }
          },
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "consume": {
              "params": ["in buffer<u8>@vram", "in buffer<u8>@ram_pool", "inout state@vram", "out buffer<u8>@vram", "u32"],
              "impl": { "launches": [{ "module": "g", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
          },
          "workers": {
            "dma_w": {
              "device": "dma",
              "watch":  { "buf": "mb.dma_ready", "mode": "monotonic_u32" },
              "reads":  ["ram.src", "mb.dma_plan"],
              "writes": ["vram.dst"],
              "op":     "extern:dma_gather_batch",
              "args":   [{ "buf": "ram.src" }, { "buf": "vram.dst" }, { "buf": "mb.dma_plan" }, { "watch_value": true }],
              "signal": { "buf": "mb.dma_done", "mode": "stream_write_u32", "value": "watch_seq" }
            },
            "nv_w": {
              "device": "nvme",
              "watch":  { "buf": "mb.nv_req", "mode": "monotonic_u32" },
              "reads":  ["ssd.src", "mb.nv_ids"],
              "writes": ["ram.dst"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "ssd.src" }, { "buf": "mb.nv_ids" }, { "buf": "ram.dst" }, { "u32": 64 }],
              "signal": { "buf": "mb.nv_done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "p": {
              "active_workers": ["dma_w", "nv_w"],
              "calls": [
                { "op": "ring", "triggers_worker": "dma_w", "args": [{ "buf": "mb.dma_ready" }] },
                { "op": "ring", "triggers_worker": "nv_w",  "args": [{ "buf": "mb.nv_req" }] },
                { "op": "wait", "args": [{ "buf": "mb.dma_done" }] },
                { "op": "wait", "args": [{ "buf": "mb.nv_done" }] },
                { "op": "consume", "args": [{ "buf": "vram.dst" }, { "buf": "ram.dst" }, { "state": "cache" }, { "buf": "vram.out" }, { "var": "tokens" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(base).unwrap();
        verify(&m, None).expect("base worker extern manifest must pass (note memop triggers need no bypass_signals)");

        // 1. Putting DMA dst in `reads` instead of `writes` fails directed RW check + Rule 6 catches race!
        let mut m1 = m.clone();
        let dw = m1.workers.get_mut("dma_w").unwrap();
        dw.writes.clear();
        dw.reads.push("vram.dst".into());
        // Also move `consume` before `wait(dma)` to verify Rule 6 still catches the write race!
        let consume_call = m1.programs.get_mut("p").unwrap().calls.pop().unwrap();
        m1.programs.get_mut("p").unwrap().calls.insert(2, consume_call);
        let err1 = verify(&m1, None).expect_err("forged DMA reads/writes must fail");
        assert!(err1.has_code("E02_WORKER_RW_ESCAPE"), "got: {err1}");
        assert!(err1.has_code("E02_WORKER_RW_MISMATCH"), "got: {err1}");
        assert!(err1.has_code("E06_CROSS_DEVICE_RACE"), "got: {err1}");

        // 2. Writing an immutable `Weight` buffer via NVMe worker dst -> E01_IMMUTABLE_WRITE
        let mut m2 = m.clone();
        let nw = m2.workers.get_mut("nv_w").unwrap();
        nw.writes = vec!["ram.src".into()];
        nw.args[2] = WorkerArg::Call(CallArg::Buf { buf: "ram.src".into(), offset: 0 });
        let err2 = verify(&m2, None).expect_err("NVMe writing immutable weight must fail");
        assert!(err2.has_code("E01_IMMUTABLE_WRITE"), "got: {err2}");

        // 3. Invalid arg kinds on nvme_gather_fixed (State in slot 2, dynamic var in slot 3, nonzero src offset)
        let mut m3 = m.clone();
        let nw3 = m3.workers.get_mut("nv_w").unwrap();
        nw3.args[0] = WorkerArg::Call(CallArg::Buf { buf: "ssd.src".into(), offset: 4096 });
        nw3.args[2] = WorkerArg::Call(CallArg::State { state: "cache".into(), offset: 0 });
        nw3.args[3] = WorkerArg::Call(CallArg::Var { var: "tokens".into() });
        let err3 = verify(&m3, None).expect_err("invalid nvme_gather_fixed args must fail");
        assert!(err3.has_code("E01_OFFSET_OOB"), "got: {err3}");
        assert!(err3.has_code("E01_WORKER_ARG"), "got: {err3}");
        assert!(err3.has_code("E01_WORKER_VAR"), "got: {err3}");

        // 4. DMA CallArg::State with OOB offset -> E01_OFFSET_OOB
        let mut m4 = m.clone();
        let dw4 = m4.workers.get_mut("dma_w").unwrap();
        dw4.writes = vec!["cache".into()];
        dw4.args[1] = WorkerArg::Call(CallArg::State { state: "cache".into(), offset: 4096 });
        let err4 = verify(&m4, None).expect_err("OOB state offset on DMA worker must fail");
        assert!(err4.has_code("E01_OFFSET_OOB"), "got: {err4}");
    }

    #[test]
    fn sync_holes_watch_write_bypass_when_unwaited_and_vram_memop() {
        // 1. Trigger op that never writes `worker.watch.buf` -> E04_TRIGGER_NO_WATCH_WRITE
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Replace `publish` arg[5] (mb.ready) with `mb.done` so `mb.ready` is never written by the trigger.
        m1.programs.get_mut("spec_decode").unwrap().calls[1].args[5] =
            CallArg::Buf { buf: "mb.done".into(), offset: 0 };
        let err1 = verify(&m1, None).expect_err("trigger not writing watch.buf must fail");
        assert!(err1.has_code("E04_TRIGGER_NO_WATCH_WRITE"), "got: {err1}");

        // 2. `.cubin` trigger op declaring bypass_signals without writable arg -> E04_DEADLOCK_NO_BYPASS
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.ops.get_mut("publish").unwrap().params[4] = "in buffer<u64>@mailbox".parse().unwrap();
        let err2 = verify(&m2, None).expect_err("read-only bypass signal arg on cubin trigger must fail");
        assert!(err2.has_code("E04_DEADLOCK_NO_BYPASS"), "got: {err2}");

        // 3. Conditional wait paired with unconditional trigger -> E04_WHEN_MISMATCH + E06_CROSS_DEVICE_RACE
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Builtin(ref mut b) = m3.ops.get_mut("wait_cpu_done").unwrap().implementation.launches[0] {
            b.when = Some(When { var: "tokens".into(), min: Some(2), max: Some(16) });
        }
        let err3 = verify(&m3, None).expect_err("conditional wait on unconditional trigger must fail");
        assert!(err3.has_code("E04_WHEN_MISMATCH"), "got: {err3}");
        assert!(err3.has_code("E06_CROSS_DEVICE_RACE"), "conditional wait must not inject happens-before: {err3}");

        // 4. Conditional trigger paired with unconditional wait -> E04_WHEN_MISMATCH
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m4.ops.get_mut("publish").unwrap().implementation.launches[0] {
            ml.when = Some(When { var: "tokens".into(), min: Some(2), max: Some(16) });
        }
        let err4 = verify(&m4, None).expect_err("conditional trigger with unconditional wait must fail");
        assert!(err4.has_code("E04_WHEN_MISMATCH"), "got: {err4}");

        // 5. Matching identical `when` on trigger AND wait passes!
        let mut m5 = m4.clone();
        if let Launch::Builtin(ref mut b) = m5.ops.get_mut("wait_cpu_done").unwrap().implementation.launches[0] {
            b.when = Some(When { var: "tokens".into(), min: Some(2), max: Some(16) });
        }
        verify(&m5, None).expect("matching trigger/wait `when` guards must pass");

        // 6. Unwaited non-cancelable trigger -> E04_UNWAITED_TRIGGER
        let mut m6 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        // Remove the `wait_cpu` call (index 4) and `merge` call (index 5) so cpu_moe is never waited.
        m6.programs.get_mut("spec_decode").unwrap().calls.truncate(4);
        let err6 = verify(&m6, None).expect_err("unwaited non-cancelable trigger must fail");
        assert!(err6.has_code("E04_UNWAITED_TRIGGER"), "got: {err6}");

        // 7. VRAM `memop:*` target in `graph: true` -> E05_REPLAY_UNSAFE
        let mut m7 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m7.buffers.insert(
            "vram.flag".into(),
            BufferSpec {
                arena: "vram".into(),
                dtype: DType::U32,
                shape: vec![Dim::Const(1)],
                align: None,
                kind: BufferKind::Workspace,
                domain: None,
                bind: vec![],
                fill: None,
                reset_before_exec: None,
                overflow_arena: None,
                preserve_on_reset: false,
            },
        );
        m7.ops.insert(
            "vram_write".into(),
            OpSpec {
                params: vec!["out buffer<u32>@vram".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Builtin(BuiltinLaunch {
                        entry: "memop:write_u32".into(),
                        params: None,
                        when: None,
                        algo: None,
                        args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::U32 { u32: 1 }]),
                    })],
                },
            },
        );
        m7.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("bad_vram_memop".into()),
            op: "vram_write".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "vram.flag".into(), offset: 0 }],
        });
        let err7 = verify(&m7, None).expect_err("VRAM memop in graph:true must fail");
        assert!(err7.has_code("E05_REPLAY_UNSAFE"), "got: {err7}");
    }

    #[test]
    fn state_and_scratch_arena_tiers_and_sizing() {
        // 1. State placed in `host_pinned` -> E01_STATE_ARENA
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let StateSpec::BytePool { ref mut arena, .. } = m1.states.get_mut("expert_cache").unwrap() {
            *arena = "ram_pool".into();
        }
        let err1 = verify(&m1, None).expect_err("state in host_pinned must fail");
        assert!(err1.has_code("E01_STATE_ARENA"), "got: {err1}");

        // 2. State backing_arena in `host_mapped` + spill_arena in `host_pinned` + dynamic var in initial_pages
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.states.insert(
            "bad_kv".into(),
            StateSpec::PagedTokens {
                arena: "elastic".into(),
                bytes_per_token: 1024,
                page_tokens: 16,
                min_pages: None,
                initial_pages: Some(Expr::Ident("tokens".into())),
                max_pages: None,
                backing_pages: None,
                backing_arena: Some("mailbox".into()),
                spill_arena: Some("ram_pool".into()),
                spill_policy: Some(SpillPolicy::SpillCost),
            },
        );
        let err2 = verify(&m2, None).expect_err("bad state backing/spill/dynamic var must fail");
        assert!(err2.has_code("E01_STATE_BACKING_ARENA"), "got: {err2}");
        assert!(err2.has_code("E01_STATE_SPILL_ARENA"), "got: {err2}");
        assert!(err2.has_code("E01_STATE_DYNAMIC_VAR"), "got: {err2}");

        // 3. BytePool max_bytes < min_bytes -> E01_STATE_SIZE
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let StateSpec::BytePool { ref mut max_bytes, .. } = m3.states.get_mut("expert_cache").unwrap() {
            *max_bytes = Some(Expr::Int(1024));
        }
        let err3 = verify(&m3, None).expect_err("max_bytes < min_bytes must fail");
        assert!(err3.has_code("E01_STATE_SIZE"), "got: {err3}");

        // 4. PerSeq bytes_per_seq * (max_seqs + 1) overflow -> E01_STATE_OVERFLOW
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m4.states.insert(
            "huge_seq".into(),
            StateSpec::PerSeq {
                arena: "vram".into(),
                bytes_per_seq: u64::MAX / 2,
                initial_seqs: None,
                max_seqs: None,
                backing_arena: None,
                spill_arena: None,
                spill_policy: Some(SpillPolicy::Never),
                anchor_tokens: vec![],
            },
        );
        let err4 = verify(&m4, None).expect_err("PerSeq bytes_per_seq*(max_seqs+1) overflow must fail");
        assert!(err4.has_code("E01_STATE_OVERFLOW"), "got: {err4}");

        // 5. Scratch in nvme_direct & non-host scratch on cpu_cabi -> E02_ARENA_ISOLATION
        let mut m5 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m5.arenas.insert("ssd_ro".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        m5.ops.get_mut("shared_expert").unwrap().scratch.insert(
            "s_nvme".into(),
            ScratchSpec { arena: Some("ssd_ro".into()), dtype: DType::U8, shape: vec![Dim::Const(64)], align: None },
        );
        m5.ops.get_mut("cpu_moe_fp8").unwrap().scratch.insert(
            "s_vram".into(),
            ScratchSpec { arena: None, dtype: DType::F32, shape: vec![Dim::Const(64)], align: None },
        );
        let err5 = verify(&m5, None).expect_err("nvme scratch and vram scratch on cpu_cabi must fail");
        assert!(err5.has_code("E02_ARENA_ISOLATION"), "got: {err5}");
    }

    #[test]
    fn rule8_kew_fingerprint_paths_safetensors_and_unbound_weights() {
        // 1. Unbound `Weight` and `Source` rejected by Rule 1 (E01_UNBOUND_WEIGHT)
        let mut m_unb = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_unb.buffers.get_mut("ram.experts").unwrap().bind.clear();
        let err_unb = verify(&m_unb, None).expect_err("unbound weight not written by derive must fail");
        assert!(err_unb.has_code("E01_UNBOUND_WEIGHT"), "got: {err_unb}");

        // 2. Path traversal in modules.source rejected in Rule 1 (E01_MODULE_PATH) and Rule 8 (E08_MODULE_PATH)
        let mut m_path = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m_path.modules.get_mut("moe_gpu").unwrap().source = "../escape.cubin".into();
        let err_p1 = verify(&m_path, None).expect_err("`..` module source must fail Rule 1");
        assert!(err_p1.has_code("E01_MODULE_SOURCE"), "got: {err_p1}");
        assert!(validate_relative_artifact_path("/abs/file.cubin").is_err());
        assert!(validate_relative_artifact_path("a/../b.cubin").is_err());
        assert!(validate_relative_artifact_path("sub/k.cubin").is_ok());

        // 3. Strengthened `kew_weights_fingerprint_with_context`: resolved_calib, derive worker .so, source_digest
        let derive_worker_json = r#"{
          "schema_version": "edge-1",
          "model": "test-rule8-kew-derive",
          "calib": {
            "SCALE": { "dtype": "u32", "default": 1, "min": 1, "max": 8 }
          },
          "arenas": {
            "ram":     { "tier": "host_pinned" },
            "mailbox": { "tier": "host_mapped", "coherent": true },
            "ssd":     { "tier": "nvme_direct", "align_bytes": 4096 }
          },
          "buffers": {
            "raw_src": { "arena": "ram",     "dtype": "u8",  "shape": [4096], "kind": "source", "bind": ["src.w"] },
            "pack_w":  { "arena": "ram",     "dtype": "u8",  "shape": [4096], "kind": "weight" },
            "cold_w":  { "arena": "ssd",     "dtype": "u8",  "shape": [4096], "align": 4096, "kind": "weight", "bind": ["cold.w"] },
            "out":     { "arena": "ram",     "dtype": "u8",  "shape": [4096], "kind": "output" },
            "mb.req":  { "arena": "mailbox", "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done": { "arena": "mailbox", "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.nreq": { "arena": "mailbox", "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.ndone":{ "arena": "mailbox", "dtype": "u32", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.nids": { "arena": "mailbox", "dtype": "i64", "shape": [4], "align": 64, "kind": "workspace" }
          },
          "modules": {
            "cpu_m": { "target": "cpu_cabi", "source": "derive.so", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "ring": { "params": ["out buffer<u32>@mailbox"], "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "wait": { "params": ["in buffer<u32>@mailbox"],  "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] } },
            "cpu_derive": {
              "params": ["in buffer<u8>@ram", "out buffer<u8>@ram", "u32"],
              "impl": { "launches": [{ "module": "cpu_m", "entry": "derive_k", "params": ["bytes<24>"], "args": [{ "pack": { "size": 24, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }, { "at": 16, "param": 2 }] } }] }] }
            },
            "use_all": {
              "params": ["in buffer<u8>@ram", "out buffer<u8>@ram"],
              "impl": { "launches": [{ "module": "cpu_m", "entry": "use_k", "params": ["bytes<16>"], "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }] }] }
            }
          },
          "workers": {
            "w_derive": {
              "device": "cpu",
              "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
              "reads":  ["raw_src"],
              "writes": ["pack_w"],
              "op":     "cpu_derive",
              "args":   [{ "buf": "raw_src" }, { "buf": "pack_w" }, { "calib": "SCALE" }],
              "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            },
            "w_nvme": {
              "device": "nvme",
              "watch":  { "buf": "mb.nreq", "mode": "monotonic_u32" },
              "reads":  ["cold_w", "mb.nids"],
              "writes": ["out"],
              "op":     "extern:nvme_gather_fixed",
              "args":   [{ "buf": "cold_w" }, { "buf": "mb.nids" }, { "buf": "out" }, { "u32": 64 }],
              "signal": { "buf": "mb.ndone", "mode": "stream_write_u32", "value": "watch_seq" }
            }
          },
          "programs": {
            "derive_p": {
              "derive": true,
              "active_workers": ["w_derive"],
              "calls": [
                { "op": "ring", "triggers_worker": "w_derive", "args": [{ "buf": "mb.req" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] }
              ]
            },
            "run_p": {
              "active_workers": ["w_nvme"],
              "calls": [
                { "op": "ring", "triggers_worker": "w_nvme", "args": [{ "buf": "mb.nreq" }] },
                { "op": "wait", "args": [{ "buf": "mb.ndone" }] },
                { "op": "use_all", "args": [{ "buf": "pack_w" }, { "buf": "out" }] }
              ]
            }
          }
        }"#;
        let verified = Verified::from_json_str(derive_worker_json, None).expect("worker derive manifest verifies");
        let m = verified.manifest();
        assert!(derive_written_buffers(m).contains("pack_w"));

        let fp_base = kew_weights_fingerprint(m, ["pack_w", "cold_w"], true);
        // Changing derive worker `.so` SHA-256 MUST change fingerprint!
        let mut m_so = m.clone();
        m_so.modules.get_mut("cpu_m").unwrap().sha256 = "2".repeat(64);
        assert_ne!(fp_base, kew_weights_fingerprint(&m_so, ["pack_w", "cold_w"], true));

        // Changing resolved_calib MUST change fingerprint!
        let mut cal = BTreeMap::new();
        cal.insert("SCALE".to_string(), ConstValue::Uint(4));
        let fp_cal = kew_weights_fingerprint_with_context(
            m,
            ["pack_w", "cold_w"],
            true,
            &KewFingerprintContext { resolved_calib: Some(&cal), source_digest: None },
        );
        assert_ne!(fp_base, fp_cal);

        // Changing source_digest MUST change fingerprint!
        let fp_src = kew_weights_fingerprint_with_context(
            m,
            ["pack_w", "cold_w"],
            true,
            &KewFingerprintContext { resolved_calib: None, source_digest: Some("abcd") },
        );
        assert_ne!(fp_base, fp_src);

        // 4. Rule 8: shard path traversal, missing manifest_sha256, buffer sha256 verification, partial post-derive
        let dir = make_temp_dir("rule8_kew_derive");
        let kew_dir = dir.join("kew");
        let st_dir = dir.join("st");
        fs::create_dir_all(&kew_dir).unwrap();
        fs::create_dir_all(&st_dir).unwrap();

        let shard_bytes = vec![0x5Au8; 8192];
        fs::write(kew_dir.join("shard_0000.kew"), &shard_bytes).unwrap();
        let good_buf_sha = sha256_hex(&shard_bytes[..4096]);

        let st_hdr = br#"{"src.w":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]},"cold.w":{"dtype":"U8","shape":[4096],"data_offsets":[4096,8192]}}"#;
        let mut stf = fs::File::create(st_dir.join("model.safetensors")).unwrap();
        stf.write_all(&(st_hdr.len() as u64).to_le_bytes()).unwrap();
        stf.write_all(st_hdr).unwrap();
        stf.write_all(&vec![0u8; 8192]).unwrap();
        let src_digest = safetensors_sources_digest(Some(&st_dir), None).unwrap().expect("digest");

        // Valid post-derive `.kew` with per-buffer SHA-256 + source_digest passes verify_artifacts_with_context!
        let mut bufs = BTreeMap::new();
        bufs.insert(
            "pack_w".into(),
            KewBufferEntry {
                shard: 0,
                offset: 0,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: Some(good_buf_sha.clone()),
            },
        );
        bufs.insert(
            "cold_w".into(),
            KewBufferEntry {
                shard: 0,
                offset: 4096,
                logical_bytes: 4096,
                disk_bytes: 4096,
                dtype: DType::U8,
                sha256: Some(good_buf_sha),
            },
        );
        let fp_with_src = kew_weights_fingerprint_with_context(
            m,
            ["pack_w", "cold_w"],
            true,
            &KewFingerprintContext { resolved_calib: None, source_digest: Some(&src_digest) },
        );
        let good_idx = KewIndex {
            format_version: KEW_FORMAT_VERSION,
            model: m.model.clone(),
            align_bytes: KEW_ALIGN_BYTES,
            partial: false,
            derive_completed: true,
            manifest_sha256: Some(fp_with_src),
            shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 8192 }],
            buffers: bufs,
        };
        fs::write(kew_dir.join(KEW_INDEX_FILENAME), good_idx.to_json_pretty().unwrap()).unwrap();
        verify_artifacts_with_context(
            &verified,
            &ArtifactCheckOptions { weights_dir: Some(&kew_dir), ..Default::default() },
            &KewFingerprintContext { resolved_calib: None, source_digest: Some(&src_digest) },
        )
        .expect("valid post-derive .kew with sha256 and source_digest must pass");

        // Tampered buffer sha256 -> E08_KEW_SHA256_MISMATCH
        let mut bad_buf_sha = good_idx.clone();
        bad_buf_sha.buffers.get_mut("pack_w").unwrap().sha256 = Some("0".repeat(64));
        fs::write(kew_dir.join(KEW_INDEX_FILENAME), bad_buf_sha.to_json_pretty().unwrap()).unwrap();
        let err_bsha = verify_artifacts_with_context(
            &verified,
            &ArtifactCheckOptions { weights_dir: Some(&kew_dir), ..Default::default() },
            &KewFingerprintContext { resolved_calib: None, source_digest: Some(&src_digest) },
        )
        .expect_err("tampered entry sha256 must fail");
        assert!(err_bsha.has_code("E08_KEW_SHA256_MISMATCH"), "got: {err_bsha}");

        // Shard path traversal -> E08_KEW_SHARD_PATH
        let mut bad_shard = good_idx.clone();
        bad_shard.shards[0].file = "../evil.kew".into();
        fs::write(kew_dir.join(KEW_INDEX_FILENAME), bad_shard.to_json_pretty().unwrap()).unwrap();
        let err_spath = verify_artifacts_with_context(
            &verified,
            &ArtifactCheckOptions { weights_dir: Some(&kew_dir), ..Default::default() },
            &KewFingerprintContext { resolved_calib: None, source_digest: Some(&src_digest) },
        )
        .expect_err("shard path traversal must fail");
        assert!(err_spath.has_code("E08_KEW_SHARD_PATH"), "got: {err_spath}");

        // Partial post-derive `.kew` omitting derive-written `pack_w` MUST fail closed even with `.safetensors`!
        let mut partial_post_derive = good_idx.clone();
        partial_post_derive.partial = true;
        partial_post_derive.buffers.remove("pack_w");
        partial_post_derive.manifest_sha256 = Some(kew_weights_fingerprint(m, ["cold_w"], true));
        fs::write(kew_dir.join(KEW_INDEX_FILENAME), partial_post_derive.to_json_pretty().unwrap()).unwrap();
        let err_partial = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions { weights_dir: Some(&st_dir), kew_cache_dir: Some(&kew_dir), ..Default::default() },
        )
        .expect_err("partial post-derive .kew omitting derived buffer must fail closed");
        assert!(err_partial.has_code("E08_KEW_BUFFER_MISSING"), "got: {err_partial}");

        // 5. Hardened safetensors header checks: inverted offsets & wrong bound byte size
        let bad_st_dir = dir.join("bad_st");
        fs::create_dir_all(&bad_st_dir).unwrap();
        let inv_hdr = br#"{"src.w":{"dtype":"U8","shape":[4096],"data_offsets":[4096,0]}}"#;
        let mut invf = fs::File::create(bad_st_dir.join("model.safetensors")).unwrap();
        invf.write_all(&(inv_hdr.len() as u64).to_le_bytes()).unwrap();
        invf.write_all(inv_hdr).unwrap();
        invf.write_all(&vec![0u8; 4096]).unwrap();
        let err_inv = verify_artifacts(&verified, None, Some(&bad_st_dir)).expect_err("inverted offsets must fail");
        assert!(err_inv.has_code("E08_WEIGHTS_IO"), "got: {err_inv}");

        let bad_sz_dir = dir.join("bad_sz");
        fs::create_dir_all(&bad_sz_dir).unwrap();
        let sz_hdr = br#"{"src.w":{"dtype":"U8","shape":[2048],"data_offsets":[0,2048]},"cold.w":{"dtype":"U8","shape":[4096],"data_offsets":[2048,6144]}}"#;
        let mut szf = fs::File::create(bad_sz_dir.join("model.safetensors")).unwrap();
        szf.write_all(&(sz_hdr.len() as u64).to_le_bytes()).unwrap();
        szf.write_all(sz_hdr).unwrap();
        szf.write_all(&vec![0u8; 6144]).unwrap();
        let err_sz = verify_artifacts(&verified, None, Some(&bad_sz_dir)).expect_err("bound size mismatch must fail");
        assert!(err_sz.has_code("E08_TENSOR_SIZE"), "got: {err_sz}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn overflow_arena_and_pin_strategy_none_isolation() {
        // 1. overflow_arena on respect_ram_budget: false -> E01_OVERFLOW_ARENA
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.arenas.insert("ssd_ro".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        if let Arena::HostPinned { ref mut respect_ram_budget, .. } = m1.arenas.get_mut("ram_pool").unwrap() {
            *respect_ram_budget = false;
        }
        m1.buffers.get_mut("ram.experts").unwrap().overflow_arena = Some("ssd_ro".into());
        let err1 = verify(&m1, None).expect_err("overflow_arena with respect_ram_budget:false must fail");
        assert!(err1.has_code("E01_OVERFLOW_ARENA"), "got: {err1}");
        assert!(err1.has_code("E02_ARENA_ISOLATION"), "GPU/CPU accessing overflow_arena must also fail: {err1}");

        // 2. GPU accessing PinStrategy::None buffer -> E02_ARENA_ISOLATION
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Arena::HostPinned { ref mut pin_strategy, .. } = m2.arenas.get_mut("ram_pool").unwrap() {
            *pin_strategy = PinStrategy::None;
        }
        let err2 = verify(&m2, None).expect_err("GPU accessing PinStrategy::None must fail");
        assert!(err2.has_code("E02_ARENA_ISOLATION"), "got: {err2}");
    }

    #[test]
    fn extern_typing_cpu_worker_restrictions_env_min_and_overflow() {
        // 1. Negative GemmAlgo & wrong arity on cublaslt extern
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.ops.get_mut("shared_expert").unwrap().implementation.launches = vec![Launch::Builtin(BuiltinLaunch {
            entry: "extern:cublaslt_bf16_tn".into(),
            params: None,
            when: None,
            algo: Some(GemmAlgo {
                id: -1,
                tile: 0,
                stages: 0,
                split_k: 0,
                reduction: 0,
                swizzle: 0,
                custom: 0,
                inner_shape: 0,
                cluster_shape: 0,
            }),
            args: None,
        })];
        let err1 = verify(&m1, None).expect_err("invalid cublaslt algo & arity must fail");
        assert!(err1.has_code("E01_EXTERN_ALGO"), "got: {err1}");
        assert!(err1.has_code("E01_EXTERN_ARITY"), "got: {err1}");

        // 2. Graph-mode H2H extern:dma_gather_2d -> E07_GRAPH_H2H_DMA
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.ops.insert(
            "h2h_copy".into(),
            OpSpec {
                params: vec!["in buffer<bf16>@mailbox".parse().unwrap(), "out buffer<bf16>@mailbox".parse().unwrap()],
                scratch: BTreeMap::new(),
                implementation: OpImpl {
                    launches: vec![Launch::Builtin(BuiltinLaunch {
                        entry: "extern:dma_gather_2d".into(),
                        params: None,
                        when: None,
                        algo: None,
                        args: None,
                    })],
                },
            },
        );
        m2.programs.get_mut("spec_decode").unwrap().calls.push(Call {
            label: Some("bad_h2h".into()),
            op: "h2h_copy".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![
                CallArg::Buf { buf: "mb.io_x".into(), offset: 0 },
                CallArg::Buf { buf: "mb.io_x".into(), offset: 0 },
            ],
        });
        let err2 = verify(&m2, None).expect_err("graph-mode H2H dma_gather_2d must fail");
        assert!(err2.has_code("E07_GRAPH_H2H_DMA"), "got: {err2}");

        // 3. CPU worker with multi-launch & `when` guard -> E01_WORKER_MULTI_LAUNCH & E01_WORKER_WHEN
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        let first_launch = m3.ops["cpu_moe_fp8"].implementation.launches[0].clone();
        if let Launch::Module(mut second) = first_launch {
            second.when = Some(When { var: "tokens".into(), min: Some(1), max: Some(4) });
            m3.ops.get_mut("cpu_moe_fp8").unwrap().implementation.launches.push(Launch::Module(second));
        }
        let err3 = verify(&m3, None).expect_err("multi-launch / when CPU worker op must fail");
        assert!(err3.has_code("E01_WORKER_MULTI_LAUNCH"), "got: {err3}");
        assert!(err3.has_code("E01_WORKER_WHEN"), "got: {err3}");

        // 4. grid == 0 at env_min (`div(tokens, 2)` at tokens=1 -> 0) & when.max == 0
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m4.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.grid = Some([
                Expr::Clamp {
                    clamp: (Box::new(Expr::Ident("tokens".into())), Box::new(Expr::Int(2)), Box::new(Expr::Int(8))),
                },
                Expr::Int(1),
                Expr::Int(1),
            ]);
            ml.when = Some(When { var: "tokens".into(), min: None, max: Some(0) });
        }
        let err4 = verify(&m4, None).expect_err("grid==0 at env_min and when.max==0 must fail");
        assert!(err4.has_code("E01_GRID_LIMIT"), "got: {err4}");
        assert!(err4.has_code("E01_WHEN_RANGE"), "got: {err4}");

        // 5. VramVmm chunk_mib u64 overflow -> E01_VMM_CHUNK
        let mut m5 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Arena::VramVmm { ref mut chunk_mib, .. } = m5.arenas.get_mut("elastic").unwrap() {
            *chunk_mib = 1u64 << 50;
        }
        let err5 = verify(&m5, None).expect_err("overflowing chunk_mib must fail");
        assert!(err5.has_code("E01_ARENA_VMM_CHUNK"), "got: {err5}");
    }

    #[test]
    fn single_source_protocol_state_info_bucketing_and_helpers() {
        let verified = Verified::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST, None).unwrap();
        let proto = Protocol::check(&verified).unwrap();

        // 1. StateInfo projects full state geometry cleanly.
        let sinfo = proto.byte_pool_state_info().expect("expert_cache StateInfo");
        assert_eq!(sinfo.name, "expert_cache");
        assert_eq!(sinfo.arena, "elastic");
        assert_eq!(sinfo.arena_tier, ArenaTier::VramVmm);
        assert_eq!(sinfo.vmm_chunk_mib, Some(256));
        assert_eq!(sinfo.vmm_chunk_bytes(), Some(256 * 1024 * 1024));
        assert!(sinfo.is_elastic());
        assert_eq!(sinfo.min_bytes, Some(536_870_912));

        // 2. Protocol::build_vars snaps BOTH Bucket (`tokens`: 3 -> 4, `seqs`: 3 -> 4) AND UpdateNode (`max_ctx`: 5000 -> 8192)!
        let snapped = proto.build_vars(3, 3, 5000);
        assert_eq!(snapped["tokens"], 4);
        assert_eq!(snapped["seqs"], 4);
        assert_eq!(snapped["max_ctx"], 8192);
        assert_eq!(snapped, normalize_vars(verified.manifest(), &snapped, true));
        validate_graph_bucket_vars(verified.manifest(), &snapped).expect("snapped vars pass graph bucket check");

        // Eager mode preserves exact Bucket values while UpdateNode with buckets still snaps.
        let eager = proto.build_vars_with_mode(3, 3, 5000, false);
        assert_eq!(eager["tokens"], 3);
        assert_eq!(eager["seqs"], 3);
        assert_eq!(eager["max_ctx"], 8192);
        assert!(validate_graph_bucket_vars(verified.manifest(), &eager).is_err());

        // 3. Per-param `when`-aware `program_written_buffers` & `program_reads_buffer_unconditional`
        let mut m = verified.manifest().clone();
        // Make `shared_expert` write `l0.shared_out` only conditionally!
        if let Launch::Module(ref mut ml) = m.ops.get_mut("shared_expert").unwrap().implementation.launches[0] {
            ml.when = Some(When { var: "tokens".into(), min: Some(2), max: Some(16) });
        }
        let all_writes = program_written_buffers(&m, "spec_decode", false);
        let uncond_writes = program_written_buffers(&m, "spec_decode", true);
        assert!(all_writes.contains("l0.shared_out"));
        assert!(
            !uncond_writes.contains("l0.shared_out"),
            "conditional write must be excluded when unconditional_only=true"
        );
        assert!(uncond_writes.contains("out_y"));
        assert!(program_reads_buffer_unconditional(&m, "spec_decode", "token_ids"));

        // 4. Canonical `arena_matches_constraint` and `parse_memop`
        assert!(arena_matches_constraint(verified.manifest(), "ram_pool", "ram_pool"));
        assert!(arena_matches_constraint(verified.manifest(), "ram_pool", "host_pinned"));
        assert!(!arena_matches_constraint(verified.manifest(), "ram_pool", "vram_static"));
        let mi = parse_memop("memop:wait_u64_ge").expect("parse memop");
        assert!(mi.is_wait && !mi.is_eq && mi.dtype == DType::U64);
    }

    #[test]
    fn fill_arena_shapes_and_domain_checks() {
        // 1. Fill on NvmeDirect -> E02_FILL_ARENA
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.arenas.insert("ssd_ro".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        m1.buffers.get_mut("offload_pol").unwrap().arena = "ssd_ro".into();
        let err1 = verify(&m1, None).expect_err("Fill on nvme_direct must fail");
        assert!(err1.has_code("E01_FILL_ARENA"), "got: {err1}");

        // 2. Undersized Fill::OffloadPolicy (`[1]`) & dynamic last dim on Fill::Logits -> E01_FILL_SHAPE
        let mut m2 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m2.buffers.get_mut("offload_pol").unwrap().shape = vec![Dim::Const(1)];
        m2.buffers.get_mut("out_y").unwrap().shape = vec![Dim::Ident("tokens".into()), Dim::Ident("tokens".into())];
        let err2 = verify(&m2, None).expect_err("undersized offload_policy and dynamic logits vocab dim must fail");
        assert!(
            err2.errors.iter().any(|e| e.code == "E01_FILL_SHAPE" && e.location == "buffers.offload_pol"),
            "got: {err2}"
        );
        assert!(err2.errors.iter().any(|e| e.code == "E01_FILL_SHAPE" && e.location == "buffers.out_y"), "got: {err2}");

        // 3. Domain.index_into on float buffer -> E01_DOMAIN_DTYPE
        let mut m3 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m3.buffers.get_mut("l0.gpu_out").unwrap().domain = Some(Domain {
            min: None,
            max: None,
            index_into: Some("token_ids".into()),
            capacity_of: None,
            monotone: false,
            stride: None,
        });
        let err3 = verify(&m3, None).expect_err("Domain.index_into on f32 must fail");
        assert!(err3.has_code("E01_DOMAIN_DTYPE"), "got: {err3}");

        // 4. Exact u64 integral Domain.min > Domain.max above 2^53 (would tie in f64!) -> E01_DOMAIN_RANGE
        let mut m4 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m4.buffers.get_mut("expert_cap").unwrap().domain = Some(Domain {
            min: Some(Bound::Expr(Expr::Int(u64::MAX))),
            max: Some(Bound::Expr(Expr::Int(u64::MAX - 1))),
            index_into: None,
            capacity_of: Some("expert_cache".into()),
            monotone: false,
            stride: None,
        });
        let err4 = verify(&m4, None).expect_err("u64::MAX > u64::MAX - 1 domain range must fail exactly");
        assert!(err4.has_code("E01_DOMAIN_RANGE"), "got: {err4}");
    }

    #[test]
    fn hygiene_bound_u64_param_regex_layout_order_and_unknown_sm() {
        // 1. reset_before_exec outside HostMapped -> E01_RESET_ARENA
        let mut m1 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m1.buffers.get_mut("l0.x").unwrap().reset_before_exec = Some(0);
        let err1 = verify(&m1, None).expect_err("reset_before_exec on vram must fail");
        assert!(err1.has_code("E01_RESET_BEFORE_EXEC_ARENA"), "got: {err1}");

        // 2. ParamType::from_str strictly matches JSON Schema regex (no spaces/leading zeros)
        assert!(" in buffer<f32>".parse::<ParamType>().is_err());
        assert!("in  buffer<f32>".parse::<ParamType>().is_err());
        assert!("bytes<08>".parse::<ParamType>().is_err());
        assert!("bytes<0>".parse::<ParamType>().is_err());
        assert!("bytes<+8>".parse::<ParamType>().is_err());
        assert_eq!("bytes<16>".parse::<ParamType>().unwrap(), ParamType::Bytes(16));

        // 3. Bound preserves large u64 losslessly without float conversion
        let b_max: Bound = serde_json::from_str(&u64::MAX.to_string()).expect("parse u64::MAX Bound");
        let empty_env = EvalEnv { constants: &BTreeMap::new(), vars: &BTreeMap::new(), calib: &BTreeMap::new() };
        assert_eq!(b_max.eval(&empty_env).unwrap(), ConstValue::Uint(u64::MAX));
        let b_above_i64: Bound =
            serde_json::from_str(&((i64::MAX as u64) + 1).to_string()).expect("parse i64::MAX+1 Bound");
        assert_eq!(b_above_i64.eval(&empty_env).unwrap(), ConstValue::Uint((i64::MAX as u64) + 1));

        // 4. Layout order aligns with MemoryManager `(overflowable, bytes, name)`
        let verified = Verified::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST, None).unwrap();
        let layout = compute_layout(&verified, None).unwrap();
        let mb_layout = &layout.arenas["mailbox"];
        for win in mb_layout.buffers.windows(2) {
            assert!(
                (win[0].bytes, win[0].name.as_str()) <= (win[1].bytes, win[1].name.as_str()),
                "mailbox layout must sort smallest-first then name: {:?} vs {:?}",
                win[0],
                win[1]
            );
        }

        // 5. Unknown SM fallback emits actionable `max_shared_mem_bytes` diagnostic
        let mut m5 = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        if let Launch::Module(ref mut ml) = m5.ops.get_mut("gpu_moe").unwrap().implementation.launches[0] {
            ml.shared_mem = Some(Expr::Int(65_536));
        }
        let mut mach = MachineConfig::from_toml_str(SAMPLE_MACHINE_TOML).unwrap();
        mach.gpu.sm = "sm_999".into();
        mach.gpu.max_shared_mem_bytes = None;
        let err5 = verify(&m5, Some(&mach)).expect_err("64 KiB on unknown SM without max_shared_mem_bytes must fail");
        assert!(err5.has_code("E01_SMEM_LIMIT"), "got: {err5}");
        assert!(err5.to_string().contains("max_shared_mem_bytes"), "must emit actionable guidance: {err5}");
    }

    #[test]
    fn minimal_offload_example_manifest_passes_all_rules_and_protocol() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/minimal_offload/build/manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let verified = Verified::from_file(&manifest_path, None).expect("minimal_offload manifest must pass verify()");
        let proto = Protocol::check(&verified).expect("minimal_offload manifest must pass Protocol::check()");
        assert_eq!(proto.decode.as_ref().map(|d| d.name.as_str()), Some("decode"));
    }

    #[test]
    fn declarative_elastic_state_bounds_and_worker_scratch_bytes() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "test-elastic-bounds",
          "calib": {
            "CPU_WORKERS": { "dtype": "u32", "default": 4, "min": 1, "max": 16, "role": "cpu_workers" },
            "KV_INIT":     { "dtype": "u32", "default": 256, "min": 64, "max": 1024 }
          },
          "arenas": {
            "vram":    { "tier": "vram_static" },
            "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64 },
            "ram":     { "tier": "host_pinned", "numa": "gpu_local" },
            "mailbox": { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
          },
          "vars": {
            "tokens": { "max": 8, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 4, 8] },
            "seqs":   { "max": 4, "role": "num_seqs",     "graph_mode": "bucket", "buckets": [1, 2, 4] }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 4096,
              "page_tokens": 16,
              "min_pages": 64,
              "initial_pages": { "calib": "KV_INIT" },
              "max_pages": 16384
            },
            "rec_state": {
              "arena": "elastic",
              "kind": "per_seq",
              "bytes_per_seq": 1048576,
              "initial_seqs": 2,
              "max_seqs": 8
            },
            "expert_cache": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 67108864,
              "max_bytes": 536870912,
              "shrink_tail_first": true
            }
          },
          "buffers": {
            "tok":      { "arena": "vram",    "dtype": "i64", "shape": ["tokens"],  "kind": "input", "fill": "input_tokens" },
            "out_y":    { "arena": "vram",    "dtype": "f32", "shape": ["seqs", 32], "kind": "output", "fill": "logits" },
            "mb.ready": { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":  { "arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "ram.io":   { "arena": "ram",     "dtype": "f32", "shape": [32], "kind": "workspace" }
          },
          "modules": {
            "gpu_m": { "target": "cubin",    "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" },
            "cpu_m": { "target": "cpu_cabi", "source": "c.so",    "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
          },
          "ops": {
            "step_k": {
              "params": ["in buffer<i64>@vram", "inout state@elastic", "inout state@elastic", "inout state@elastic", "out buffer<f32>@vram"],
              "impl": { "launches": [{ "module": "gpu_m", "entry": "step_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            },
            "ring": {
              "params": ["out buffer<u64>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:write_u64", "args": [{ "param": 0 }, { "u64": 1 }] }] }
            },
            "wait": {
              "params": ["in buffer<u64>@mailbox"],
              "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "args": [{ "param": 0 }, { "u64": 1 }] }] }
            },
            "cpu_op": {
              "params": ["inout buffer<f32>@ram", "u64"],
              "impl": { "launches": [{ "module": "cpu_m", "entry": "cpu_k", "params": ["bytes<16>"], "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }] }] }
            }
          },
          "workers": {
            "cpu_w": {
              "device": "cpu",
              "threads": { "calib": "CPU_WORKERS" },
              "scratch_bytes": 524288,
              "watch":  { "buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": true },
              "reads":  ["ram.io"],
              "writes": ["ram.io"],
              "op":     "cpu_op",
              "args":   [{ "buf": "ram.io" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "store_release_u64", "value": 1 }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 4, "tokens_per_seq": 1 },
              "graph": true,
              "active_workers": ["cpu_w"],
              "calls": [
                { "op": "ring", "triggers_worker": "cpu_w", "args": [{ "buf": "mb.ready" }] },
                { "op": "wait", "args": [{ "buf": "mb.done" }] },
                { "op": "step_k", "args": [
                  { "buf": "tok" }, { "state": "kv_cache" }, { "state": "rec_state" }, { "state": "expert_cache" }, { "buf": "out_y" }
                ]}
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse elastic bounds manifest");
        let verified = verify(&m, None).expect("valid elastic bounds manifest must pass");
        let proto = Protocol::check(&verified).expect("protocol check");

        let kv = proto.kv_state_info().expect("kv StateInfo");
        let page_bytes = 4096u64 * 16;
        assert_eq!(kv.min_pages_resolved, Some(64));
        assert_eq!(kv.initial_pages_resolved, Some(256));
        assert_eq!(kv.max_pages_resolved, Some(16384));
        assert_eq!(kv.min_bytes_resolved, 64 * page_bytes);
        assert_eq!(kv.initial_bytes_resolved, 256 * page_bytes);
        assert_eq!(kv.max_reserved_bytes_resolved, Some(16384 * page_bytes));

        let rec = proto.per_seq_state_info().expect("per_seq StateInfo");
        assert_eq!(rec.initial_seqs_resolved, Some(2));
        assert_eq!(rec.max_seqs_resolved, Some(8));
        assert_eq!(rec.initial_bytes_resolved, 3 * 1_048_576);
        assert_eq!(rec.min_bytes_resolved, 3 * 1_048_576);
        assert_eq!(rec.max_reserved_bytes_resolved, Some(9 * 1_048_576));

        let bp = proto.byte_pool_state_info().expect("byte_pool StateInfo");
        assert_eq!(bp.min_bytes_resolved, 67_108_864);
        assert_eq!(bp.initial_bytes_resolved, 67_108_864);
        assert_eq!(bp.max_reserved_bytes_resolved, Some(536_870_912));

        // Negatives: dynamic var in min_pages/max_pages/initial_seqs/max_seqs
        let mut m_dyn = m.clone();
        if let StateSpec::PagedTokens { ref mut min_pages, ref mut max_pages, .. } =
            m_dyn.states.get_mut("kv_cache").unwrap()
        {
            *min_pages = Some(Expr::Ident("tokens".into()));
            *max_pages = Some(Expr::Var { var: "seqs".into() });
        }
        if let StateSpec::PerSeq { ref mut initial_seqs, ref mut max_seqs, .. } =
            m_dyn.states.get_mut("rec_state").unwrap()
        {
            *initial_seqs = Some(Expr::Ident("seqs".into()));
            *max_seqs = Some(Expr::Ident("tokens".into()));
        }
        let err_dyn = verify(&m_dyn, None).expect_err("dynamic vars in state bounds must fail");
        assert!(err_dyn.errors.iter().filter(|d| d.code == "E01_STATE_DYNAMIC_VAR").count() >= 4, "got: {err_dyn}");

        // Negatives: min_pages > initial_pages and initial_pages > max_pages and initial_seqs > max_seqs
        let mut m_inv = m.clone();
        if let StateSpec::PagedTokens { ref mut min_pages, ref mut max_pages, .. } =
            m_inv.states.get_mut("kv_cache").unwrap()
        {
            *min_pages = Some(Expr::Int(512));
            *max_pages = Some(Expr::Int(128));
        }
        if let StateSpec::PerSeq { ref mut initial_seqs, ref mut max_seqs, .. } =
            m_inv.states.get_mut("rec_state").unwrap()
        {
            *initial_seqs = Some(Expr::Int(10));
            *max_seqs = Some(Expr::Int(4));
        }
        let err_inv = verify(&m_inv, None).expect_err("inverted state page/seq bounds must fail");
        assert!(err_inv.has_code("E01_STATE_SIZE"), "got: {err_inv}");

        // Negative: max_pages byte overflow and per_seq (max_seqs + 1) * bytes_per_seq overflow
        let mut m_ovf = m.clone();
        if let StateSpec::PagedTokens { ref mut max_pages, .. } = m_ovf.states.get_mut("kv_cache").unwrap() {
            *max_pages = Some(Expr::Int(u64::MAX / 8));
        }
        if let StateSpec::PerSeq { ref mut max_seqs, .. } = m_ovf.states.get_mut("rec_state").unwrap() {
            *max_seqs = Some(Expr::Int(u64::MAX / 4));
        }
        let err_ovf = verify(&m_ovf, None).expect_err("overflowing max_pages/max_seqs must fail");
        assert!(err_ovf.errors.iter().filter(|d| d.code == "E01_STATE_OVERFLOW").count() >= 2, "got: {err_ovf}");

        // Negatives: worker scratch_bytes too small, too large, and dynamic var
        for bad_sb in [Expr::Int(2048), Expr::Int(128 * 1024 * 1024)] {
            let mut m_sb = m.clone();
            m_sb.workers.get_mut("cpu_w").unwrap().scratch_bytes = Some(bad_sb);
            let err_sb = verify(&m_sb, None).expect_err("out-of-range worker scratch_bytes must fail");
            assert!(err_sb.has_code("E01_WORKER_SCRATCH_BYTES"), "got: {err_sb}");
        }
        let mut m_sb_var = m.clone();
        m_sb_var.workers.get_mut("cpu_w").unwrap().scratch_bytes =
            Some(Expr::Mul { mul: (Box::new(Expr::Ident("tokens".into())), Box::new(Expr::Int(4096))) });
        let err_sb_var = verify(&m_sb_var, None).expect_err("dynamic var in worker scratch_bytes must fail");
        assert!(err_sb_var.has_code("E01_WORKER_VAR"), "got: {err_sb_var}");
    }

    #[test]
    fn batched_multi_slot_fills_logits_layout_and_per_seq_sampling() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "test-batched-b4",
          "arenas": {
            "vram": { "tier": "vram_static" }
          },
          "vars": {
            "tokens": { "max": 16, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 4, 16] },
            "seqs":   { "max": 4,  "role": "num_seqs",     "graph_mode": "bucket", "buckets": [1, 2, 4] }
          },
          "buffers": {
            "tok":        { "arena": "vram", "dtype": "i64", "shape": ["tokens"],   "kind": "input",  "fill": "input_tokens" },
            "page_tbl":   { "arena": "vram", "dtype": "i32", "shape": ["seqs", 64], "kind": "input",  "fill": "page_table" },
            "line_tbl":   { "arena": "vram", "dtype": "u32", "shape": ["seqs"],     "kind": "input",  "fill": "line_table" },
            "tok_to_seq": { "arena": "vram", "dtype": "i32", "shape": ["tokens"],   "kind": "input",  "fill": "token_to_seq" },
            "temp":       { "arena": "vram", "dtype": "f32", "shape": ["seqs"],     "kind": "input",  "fill": "temperature" },
            "top_k":      { "arena": "vram", "dtype": "i32", "shape": ["seqs"],     "kind": "input",  "fill": "top_k" },
            "top_p":      { "arena": "vram", "dtype": "f32", "shape": ["seqs"],     "kind": "input",  "fill": "top_p" },
            "min_p":      { "arena": "vram", "dtype": "f32", "shape": ["seqs"],     "kind": "input",  "fill": "min_p" },
            "seed":       { "arena": "vram", "dtype": "i64", "shape": ["seqs"],     "kind": "input",  "fill": "seed" },
            "out_toks":   { "arena": "vram", "dtype": "i32", "shape": ["seqs"],     "kind": "output", "fill": "output_tokens" },
            "acc_cnt":    { "arena": "vram", "dtype": "i32", "shape": ["seqs"],     "kind": "output", "fill": "accepted_count" },
            "logits":     { "arena": "vram", "dtype": "f32", "shape": ["seqs", 128], "kind": "output", "fill": "logits" }
          },
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "step": {
              "params": [
                "in buffer<i64>@vram", "in buffer<i32>@vram", "in buffer<u32>@vram", "in buffer<i32>@vram",
                "in buffer<f32>@vram", "in buffer<i32>@vram", "in buffer<f32>@vram", "in buffer<f32>@vram",
                "in buffer<i64>@vram", "out buffer<i32>@vram", "out buffer<i32>@vram", "out buffer<f32>@vram"
              ],
              "impl": { "launches": [{ "module": "g", "entry": "step_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 4, "tokens_per_seq": 1 },
              "graph": true,
              "calls": [{
                "op": "step",
                "args": [
                  { "buf": "tok" }, { "buf": "page_tbl" }, { "buf": "line_tbl" }, { "buf": "tok_to_seq" },
                  { "buf": "temp" }, { "buf": "top_k" }, { "buf": "top_p" }, { "buf": "min_p" },
                  { "buf": "seed" }, { "buf": "out_toks" }, { "buf": "acc_cnt" }, { "buf": "logits" }
                ]
              }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse batched manifest");
        let verified = verify(&m, None).expect("batched manifest must verify");
        let proto = Protocol::check(&verified).expect("batched protocol check");
        assert_eq!(proto.logits_layout, Some(LogitsLayout::PerSeqLastToken));
        assert!(proto.has_device_sampling);
        assert!(proto.per_seq_sampling);
        assert_eq!(proto.fill(Fill::PageTable).unwrap().width, 64);
        assert_eq!(proto.fill(Fill::LineTable).unwrap().name, "line_tbl");
        assert_eq!(proto.fill(Fill::TokenToSeq).unwrap().name, "tok_to_seq");

        // Scalar `[1]` sampling + output fills also pass when num_seqs.max == 4, setting per_seq_sampling == false!
        let mut m_scalar = m.clone();
        for bname in ["temp", "top_k", "top_p", "min_p", "seed", "out_toks", "acc_cnt"] {
            m_scalar.buffers.get_mut(bname).unwrap().shape = vec![Dim::Const(1)];
        }
        m_scalar.buffers.get_mut("logits").unwrap().shape = vec![Dim::Const(1), Dim::Const(128)];
        let v_scalar = verify(&m_scalar, None).expect("scalar [1] sampling/output fills must pass under B > 1");
        let p_scalar = Protocol::check(&v_scalar).expect("scalar protocol check");
        assert!(!p_scalar.per_seq_sampling);
        assert_eq!(p_scalar.logits_layout, Some(LogitsLayout::SingleRow));

        // PerToken layout even when tokens.max == seqs.max == 4
        let mut m_tok = m.clone();
        m_tok.vars.get_mut("tokens").unwrap().max = 4;
        m_tok.vars.get_mut("tokens").unwrap().buckets = vec![1, 2, 4];
        m_tok.buffers.get_mut("logits").unwrap().shape = vec![Dim::Ident("tokens".into()), Dim::Const(128)];
        let p_tok = Protocol::check(&verify(&m_tok, None).unwrap()).unwrap();
        assert_eq!(p_tok.logits_layout, Some(LogitsLayout::PerToken));

        // Negatives: undersized page_table/line_table/token_to_seq/temperature (neither 1 nor >= max_seqs) + float dtype + NvmeDirect
        let mut m_bad = m.clone();
        m_bad.arenas.insert("ssd".into(), Arena::NvmeDirect { io_engine: IoEngine::Auto, align_bytes: 4096 });
        m_bad.buffers.get_mut("page_tbl").unwrap().shape = vec![Dim::Const(2), Dim::Const(64)];
        m_bad.buffers.get_mut("line_tbl").unwrap().arena = "ssd".into();
        m_bad.buffers.get_mut("tok_to_seq").unwrap().shape = vec![Dim::Const(8)];
        m_bad.buffers.get_mut("temp").unwrap().shape = vec![Dim::Const(2)];
        let err_bad = verify(&m_bad, None).expect_err("undersized / NVMe batched fills must fail");
        assert!(err_bad.has_code("E01_FILL_SHAPE"), "got: {err_bad}");
        assert!(err_bad.has_code("E01_FILL_ARENA"), "got: {err_bad}");

        let mut m_bad_dt = m.clone();
        m_bad_dt.buffers.get_mut("page_tbl").unwrap().dtype = DType::F32;
        m_bad_dt.buffers.get_mut("line_tbl").unwrap().dtype = DType::I4;
        let err_dt = verify(&m_bad_dt, None).expect_err("float/sub-byte page/line tables must fail");
        assert!(err_dt.errors.iter().filter(|d| d.code == "E01_FILL_DTYPE").count() >= 2, "got: {err_dt}");
    }

    #[test]
    fn structural_tool_parsers_chat_delimiters_and_sub_byte_dtypes() {
        // 1. Structural ToolParser variants & ChatConfig delimiter validation
        let mut m = Manifest::from_json_str(VALID_HYBRID_OFFLOAD_MANIFEST).unwrap();
        m.chat = Some(ChatConfig {
            tool_parser: Some(ToolParser::JsonTag),
            reasoning_parser: Some(ReasoningParser::ThinkTags),
            tool_call_end_token: Some("</tool_call>".into()),
            reasoning_open: Some("<think>".into()),
            reasoning_close: Some("</think>".into()),
            tool_open: Some("<tool_call>".into()),
            tool_close: Some("</tool_call>".into()),
            media_placeholder_token: Some("<|image_pad|>".into()),
        });
        verify(&m, None).expect("valid ChatConfig delimiters must pass");

        let mut m_empty_delim = m.clone();
        m_empty_delim.chat.as_mut().unwrap().reasoning_open = Some("".into());
        m_empty_delim.chat.as_mut().unwrap().media_placeholder_token = Some("   ".into());
        let err_chat = verify(&m_empty_delim, None).expect_err("empty ChatConfig delimiters must fail");
        assert!(err_chat.errors.iter().filter(|d| d.code == "E01_CHAT_CONFIG").count() == 2, "got: {err_chat}");

        // 2. Sub-byte DType helpers & odd inner dim rejection
        for dt in [DType::Fp4E2m1, DType::I4, DType::U4] {
            assert_eq!(dt.bits(), 4);
            assert_eq!(dt.packing_divisor(), 2);
            assert!(dt.is_sub_byte());
            assert_eq!(dt.byte_width_if_whole(), None);
            assert_eq!(dt.checked_bytes_for_elems(8), Some(4));
            assert_eq!(dt.checked_bytes_for_elems(7), None);
            assert_eq!(dt.checked_bytes_for_shape(&[1024, 4096]).unwrap(), 2_097_152);
            assert!(dt.checked_bytes_for_shape(&[2, 3]).is_err(), "odd inner dim must fail");
            assert!(dt.checked_bytes_for_shape(&[]).is_err(), "empty shape must fail");
            assert_eq!(dt.to_string().parse::<DType>().unwrap(), dt);
        }
        assert!(!DType::Fp4E2m1.is_integer());
        assert!(DType::I4.is_integer());
        assert!(DType::U4.is_integer());
        assert_eq!(DType::from_safetensors_str("FP4_E2M1"), Some(DType::Fp4E2m1));
        assert_eq!(DType::from_safetensors_str("F4_E2M1"), Some(DType::Fp4E2m1));
        assert_eq!(DType::from_safetensors_str("I4"), Some(DType::I4));
        assert_eq!(DType::from_safetensors_str("INT4"), Some(DType::I4));
        assert_eq!(DType::from_safetensors_str("U4"), Some(DType::U4));
        assert_eq!(DType::from_safetensors_str("UINT4"), Some(DType::U4));

        // 3. Manifest Rule 1 + Rule 8 native sub-byte FP4/I4 validation without U8 bypass
        let fp4_json = r#"{
          "schema_version": "edge-1",
          "model": "test-fp4-native",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": {
            "w_fp4": { "arena": "vram", "dtype": "fp4e2m1", "shape": [4, 8], "kind": "weight", "bind": ["w.fp4"] },
            "w_i4":  { "arena": "vram", "dtype": "i4",      "shape": [4, 4], "kind": "weight",
                       "bind": [{ "tensor": "w.i4", "rows": [0, 4], "cols": [0, 4] }] },
            "out":   { "arena": "vram", "dtype": "bf16",    "shape": [4],    "kind": "output" }
          },
          "modules": {
            "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "k": {
              "params": ["in buffer<fp4e2m1>@vram", "in buffer<i4>@vram", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "module": "g", "entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
          },
          "programs": {
            "decode": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{ "op": "k", "args": [{ "buf": "w_fp4" }, { "buf": "w_i4" }, { "buf": "out" }] }]
            }
          }
        }"#;
        let m_fp4 = Manifest::from_json_str(fp4_json).expect("parse fp4 manifest");
        let v_fp4 = verify(&m_fp4, None).expect("valid fp4/i4 manifest must pass");
        let lay_fp4 = compute_layout(&v_fp4, None).expect("layout fp4");
        assert_eq!(lay_fp4.buffers["w_fp4"].bytes, 16);
        assert_eq!(lay_fp4.buffers["w_i4"].bytes, 8);

        // Odd inner dimension rejected in Rule 1
        let mut m_odd = m_fp4.clone();
        m_odd.buffers.get_mut("w_fp4").unwrap().shape = vec![Dim::Const(4), Dim::Const(7)];
        let err_odd = verify(&m_odd, None).expect_err("odd inner dim on fp4e2m1 must fail Rule 1");
        assert!(err_odd.has_code("E01_BUFFER_SIZE"), "got: {err_odd}");

        // Rule 8 native sub-byte safetensors header verification
        let dir = make_temp_dir("sub_byte_st");
        let st_hdr = br#"{"w.fp4":{"dtype":"FP4_E2M1","shape":[4,8],"data_offsets":[0,16]},"w.i4":{"dtype":"I4","shape":[4,8],"data_offsets":[16,32]}}"#;
        let mut f = fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(st_hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(st_hdr).unwrap();
        f.write_all(&[0u8; 32]).unwrap();
        verify_artifacts(&v_fp4, None, Some(&dir)).expect("native FP4_E2M1 and I4 safetensors must pass Rule 8");

        // Negative: FP4_E2M1 bound into U8 buffer MUST fail closed (no U8 bypass)
        let mut m_u8 = m_fp4.clone();
        m_u8.buffers.get_mut("w_fp4").unwrap().dtype = DType::U8;
        m_u8.buffers.get_mut("w_fp4").unwrap().shape = vec![Dim::Const(4), Dim::Const(4)];
        m_u8.ops.get_mut("k").unwrap().params[0] = "in buffer<u8>@vram".parse().unwrap();
        let v_u8 = verify(&m_u8, None).unwrap();
        let err_u8 = verify_artifacts(&v_u8, None, Some(&dir)).expect_err("FP4_E2M1 bound to u8 must fail Rule 8");
        assert!(err_u8.has_code("E08_TENSOR_DTYPE"), "got: {err_u8}");

        // Negative: odd column slice on I4 segment fails E08_TENSOR_SLICE
        let mut m_odd_col = m_fp4.clone();
        m_odd_col.buffers.get_mut("w_i4").unwrap().bind = vec![BindEntry::Segment(BindSegment {
            tensor: "w.i4".into(),
            rows: Some([0, 4]),
            cols: Some([1, 5]),
            interleave: None,
        })];
        let v_odd_col = verify(&m_odd_col, None).unwrap();
        let err_col = verify_artifacts(&v_odd_col, None, Some(&dir)).expect_err("odd col slice on I4 must fail");
        assert!(err_col.has_code("E08_TENSOR_SLICE"), "got: {err_col}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_leak_vlm_fills_var_roles_and_transient_vmm_states() {
        let vlm_json = r#"{
          "schema_version": "edge-1",
          "model": "test-vlm-zero-leak",
          "chat": {
            "tool_parser": "json_array",
            "media_placeholder_token": "<|vision_pad|>"
          },
          "arenas": {
            "vram":    { "tier": "vram_static" },
            "elastic": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 0 }
          },
          "vars": {
            "tokens":  { "max": 64, "role": "total_tokens", "graph_mode": "dynamic" },
            "n_media": { "max": 4,  "role": "num_media",    "graph_mode": "dynamic" },
            "m_toks":  { "max": 32, "role": "media_tokens", "graph_mode": "dynamic" }
          },
          "states": {
            "vision_ws": {
              "arena": "elastic",
              "kind": "byte_pool",
              "min_bytes": 0,
              "max_bytes": 134217728
            },
            "vision_kv": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "bytes_per_token": 1024,
              "page_tokens": 16,
              "min_pages": 0,
              "max_pages": 64
            }
          },
          "buffers": {
            "tok":    { "arena": "vram", "dtype": "i64",  "shape": ["tokens"],     "kind": "input",     "fill": "input_tokens" },
            "pixels": { "arena": "vram", "dtype": "bf16", "shape": ["m_toks", 64], "kind": "input",     "fill": "media_pixels" },
            "grid":   { "arena": "vram", "dtype": "i32",  "shape": ["n_media", 3], "kind": "input",     "fill": "media_grid" },
            "embeds": { "arena": "vram", "dtype": "bf16", "shape": ["m_toks", 64], "kind": "workspace", "fill": "media_embeds" },
            "mask":   { "arena": "vram", "dtype": "u8",   "shape": ["tokens"],     "kind": "input",     "fill": "media_mask" },
            "logits": { "arena": "vram", "dtype": "f32",  "shape": [1, 128],       "kind": "output",    "fill": "logits" }
          },
          "modules": {
            "g": { "target": "cubin", "source": "vlm.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
          },
          "ops": {
            "vit": {
              "params": ["in buffer<bf16>@vram", "in buffer<i32>@vram", "inout state@elastic", "inout state@elastic", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "module": "g", "entry": "vit_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            },
            "lm_prefill": {
              "params": ["in buffer<i64>@vram", "in buffer<bf16>@vram", "in buffer<u8>@vram", "out buffer<f32>@vram"],
              "impl": { "launches": [{ "module": "g", "entry": "lm_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
            }
          },
          "programs": {
            "encode_vision": {
              "role": "encode_vision",
              "transient_vmm_states": ["vision_ws", "vision_kv"],
              "calls": [{
                "op": "vit",
                "args": [
                  { "buf": "pixels" }, { "buf": "grid" }, { "state": "vision_ws" }, { "state": "vision_kv" }, { "buf": "embeds" }
                ]
              }]
            },
            "prefill": {
              "step": { "max_seqs": 1, "tokens_per_seq": "var" },
              "calls": [{
                "op": "lm_prefill",
                "args": [{ "buf": "tok" }, { "buf": "embeds" }, { "buf": "mask" }, { "buf": "logits" }]
              }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(vlm_json).expect("parse VLM manifest");
        let verified = verify(&m, None).expect("valid VLM manifest must pass");
        let proto = Protocol::check(&verified).expect("VLM protocol check");
        assert_eq!(proto.encode_vision_program(), Some("encode_vision"));
        assert_eq!(proto.num_media.as_ref().map(|v| (v.name.as_str(), v.max)), Some(("n_media", 4)));
        assert_eq!(proto.media_tokens.as_ref().map(|v| (v.name.as_str(), v.max)), Some(("m_toks", 32)));
        assert_eq!(proto.transient_vmm_states, vec!["vision_kv".to_string(), "vision_ws".to_string()]);
        assert_eq!(proto.transient_vmm_states_for("encode_vision"), &["vision_ws", "vision_kv"]);
        let vkv = proto.state_info("vision_kv").unwrap();
        assert_eq!(vkv.min_bytes_resolved, 0);
        assert_eq!(vkv.initial_bytes_resolved, 0);
        assert_eq!(vkv.max_reserved_bytes_resolved, Some(64 * 16 * 1024));

        // Negative: transient VMM state with min_bytes > 0 or in VramStatic must fail
        let mut m_bad_min = m.clone();
        if let StateSpec::BytePool { ref mut min_bytes, .. } = m_bad_min.states.get_mut("vision_ws").unwrap() {
            *min_bytes = 65536;
        }
        let err_min = verify(&m_bad_min, None).expect_err("transient BytePool with min_bytes > 0 must fail");
        assert!(err_min.has_code("E01_TRANSIENT_VMM_STATE"), "got: {err_min}");

        let mut m_static = m.clone();
        if let StateSpec::BytePool { ref mut arena, .. } = m_static.states.get_mut("vision_ws").unwrap() {
            *arena = "vram".into();
        }
        let err_st = verify(&m_static, None).expect_err("transient state in vram_static must fail");
        assert!(err_st.has_code("E01_TRANSIENT_VMM_STATE"), "got: {err_st}");

        // Negative: float dtype on MediaGrid / MediaMask fails E01_FILL_DTYPE
        let mut m_dt = m.clone();
        m_dt.buffers.get_mut("grid").unwrap().dtype = DType::F32;
        m_dt.buffers.get_mut("mask").unwrap().dtype = DType::Bf16;
        let err_dt = verify(&m_dt, None).expect_err("float MediaGrid/MediaMask must fail");
        assert!(err_dt.errors.iter().filter(|d| d.code == "E01_FILL_DTYPE").count() >= 2, "got: {err_dt}");
    }

    #[test]
    fn multi_gpu_device_isolation_peer_copy_arch_sources_uma_and_machine_config() {
        let dir = make_temp_dir("multi_gpu_arch");
        let base_bytes = b"\x7fELFbase_cubin_payload";
        let sm89_bytes = b"\x7fELFsm89_cubin_payload";
        let sm120_bytes = b"\x7fELFsm120_cubin_payload";
        fs::write(dir.join("gpu.cubin"), base_bytes).unwrap();
        fs::write(dir.join("gpu_sm89.cubin"), sm89_bytes).unwrap();
        fs::write(dir.join("gpu_sm120.cubin"), sm120_bytes).unwrap();
        let sha_base = sha256_hex(base_bytes);
        let sha_89 = sha256_hex(sm89_bytes);
        let sha_120 = sha256_hex(sm120_bytes);

        let mgpu_json = format!(
            r#"{{
          "schema_version": "edge-1",
          "model": "test-multi-gpu-uma",
          "arenas": {{
            "vram0":    {{ "tier": "vram_static", "device": 0, "uma_fold": true }},
            "vram1":    {{ "tier": "vram_vmm",    "device": 1, "chunk_mib": 64, "min_mib": 64 }},
            "ram_pool": {{ "tier": "host_pinned", "numa": "gpu_local", "uma_fold": true }},
            "mailbox":  {{ "tier": "host_mapped", "numa": "gpu_local", "coherent": true, "uma_fold": true }}
          }},
          "states": {{
            "s1": {{ "arena": "vram1", "kind": "byte_pool", "min_bytes": 65536 }}
          }},
          "buffers": {{
            "x0":   {{ "arena": "vram0",    "dtype": "f32", "shape": [64], "kind": "input" }},
            "h0":   {{ "arena": "vram0",    "dtype": "f32", "shape": [64], "kind": "workspace" }},
            "h1":   {{ "arena": "vram1",    "dtype": "f32", "shape": [64], "kind": "workspace" }},
            "y1":   {{ "arena": "vram1",    "dtype": "f32", "shape": [64], "kind": "output" }},
            "ramw": {{ "arena": "ram_pool", "dtype": "f32", "shape": [64], "kind": "weight", "bind": ["w"] }},
            "mb":   {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],  "align": 64, "kind": "workspace" }}
          }},
          "modules": {{
            "gpu_m": {{
              "target": "cubin",
              "source": "gpu.cubin",
              "sha256": "{sha_base}",
              "arch_sources": {{
                "sm_89":  {{ "source": "gpu_sm89.cubin",  "sha256": "{sha_89}" }},
                "sm_120": {{ "source": "gpu_sm120.cubin", "sha256": "{sha_120}" }}
              }}
            }}
          }},
          "ops": {{
            "run_dev0": {{
              "params": ["in buffer<f32>@vram0", "in buffer<f32>@ram_pool", "out buffer<f32>@vram0", "out buffer<u32>@mailbox"],
              "impl": {{ "launches": [{{ "module": "gpu_m", "entry": "dev0_k", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
            }},
            "peer_xfer": {{
              "params": ["in buffer<f32>@vram0", "out buffer<f32>@vram1", "u64"],
              "impl": {{ "launches": [{{ "entry": "extern:peer_copy" }}] }}
            }},
            "run_dev1": {{
              "params": ["in buffer<f32>@vram1", "inout state@vram1", "out buffer<f32>@vram1"],
              "impl": {{ "launches": [{{ "module": "gpu_m", "entry": "dev1_k", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
            }}
          }},
          "programs": {{
            "decode": {{
              "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
              "calls": [
                {{ "label": "d0",   "op": "run_dev0",  "lane": 0, "args": [{{ "buf": "x0" }}, {{ "buf": "ramw" }}, {{ "buf": "h0" }}, {{ "buf": "mb" }}] }},
                {{ "label": "p2p",  "op": "peer_xfer", "lane": 0, "args": [{{ "buf": "h0" }}, {{ "buf": "h1" }}, {{ "u64": 256 }}] }},
                {{ "label": "d1",   "op": "run_dev1",  "lane": 1, "after": [1], "args": [{{ "buf": "h1" }}, {{ "state": "s1" }}, {{ "buf": "y1" }}] }}
              ]
            }}
          }}
        }}"#
        );
        let m = Manifest::from_json_str(&mgpu_json).expect("parse multi-GPU manifest");
        let verified = verify(&m, None).expect("valid multi-GPU manifest must pass");
        let proto = Protocol::check(&verified).expect("multi-GPU protocol check");
        assert_eq!(proto.devices, BTreeSet::from([0u32, 1u32]));
        assert_eq!(m.arenas["vram0"].device(), Some(0));
        assert_eq!(m.arenas["vram1"].device(), Some(1));
        assert_eq!(m.arenas["ram_pool"].device(), None);
        assert!(m.arenas["vram0"].uma_fold());
        assert!(m.arenas["ram_pool"].uma_fold());
        assert!(m.arenas["mailbox"].uma_fold());
        assert!(!m.arenas["vram1"].uma_fold());
        assert_eq!(m.modules["gpu_m"].resolve_for_arch(Some("sm_120")), ("gpu_sm120.cubin", sha_120.as_str()));
        assert_eq!(m.modules["gpu_m"].resolve_for_arch(Some("sm_90")), ("gpu.cubin", sha_base.as_str()));

        let lay = compute_layout(&verified, None).expect("multi-GPU layout");
        assert_eq!(lay.arenas["vram0"].device, Some(0));
        assert!(lay.arenas["vram0"].uma_fold);
        assert_eq!(lay.arenas["vram1"].device, Some(1));

        // Rule 8 validates primary + all arch_sources
        verify_artifacts(&verified, Some(&dir), None).expect("valid arch_sources must pass Rule 8");

        // Negative: tampered arch_sources SHA-256 fails Rule 8
        let mut m_bad_sha = m.clone();
        m_bad_sha.modules.get_mut("gpu_m").unwrap().arch_sources.get_mut("sm_120").unwrap().sha256 = "f".repeat(64);
        let v_bad_sha = verify(&m_bad_sha, None).unwrap();
        let err_sha = verify_artifacts(&v_bad_sha, Some(&dir), None).expect_err("bad arch sha256 must fail Rule 8");
        assert!(err_sha.has_code("E08_MODULE_SHA256_MISMATCH"), "got: {err_sha}");

        // Negative: GPU .cubin mixing device 0 and device 1 -> E02_DEVICE_MISMATCH
        let mut m_cross = m.clone();
        m_cross.ops.get_mut("run_dev1").unwrap().params[0] = "in buffer<f32>@vram0".parse().unwrap();
        m_cross.programs.get_mut("decode").unwrap().calls[2].args[0] = CallArg::Buf { buf: "h0".into(), offset: 0 };
        let err_cross = verify(&m_cross, None).expect_err("single GPU launch across device 0 and 1 must fail");
        assert!(err_cross.has_code("E02_DEVICE_MISMATCH"), "got: {err_cross}");

        // Negative: extern:dma_gather_2d across device 0 and device 1 -> E02_DEVICE_MISMATCH
        let mut m_dma = m.clone();
        m_dma.ops.get_mut("peer_xfer").unwrap().implementation.launches = vec![Launch::Builtin(BuiltinLaunch {
            entry: "extern:dma_gather_2d".into(),
            params: None,
            when: None,
            algo: None,
            args: None,
        })];
        let err_dma = verify(&m_dma, None).expect_err("dma_gather_2d across devices must fail");
        assert!(err_dma.has_code("E02_DEVICE_MISMATCH"), "got: {err_dma}");

        // Negative: extern:peer_copy on same device (0 -> 0) -> E02_DEVICE_MISMATCH
        let mut m_same = m.clone();
        m_same.ops.get_mut("peer_xfer").unwrap().params[1] = "out buffer<f32>@vram0".parse().unwrap();
        m_same.programs.get_mut("decode").unwrap().calls[1].args[1] = CallArg::Buf { buf: "h0".into(), offset: 0 };
        let err_same = verify(&m_same, None).expect_err("peer_copy with src_device == dst_device must fail");
        assert!(err_same.has_code("E02_DEVICE_MISMATCH"), "got: {err_same}");

        // Negative: extern:peer_copy targeting HostPinned -> E02_ARENA_ISOLATION
        let mut m_host_p2p = m.clone();
        m_host_p2p.ops.get_mut("peer_xfer").unwrap().params[0] = "in buffer<f32>@ram_pool".parse().unwrap();
        m_host_p2p.programs.get_mut("decode").unwrap().calls[1].args[0] =
            CallArg::Buf { buf: "ramw".into(), offset: 0 };
        let err_hp = verify(&m_host_p2p, None).expect_err("peer_copy from host_pinned must fail");
        assert!(err_hp.has_code("E02_ARENA_ISOLATION"), "got: {err_hp}");

        // Negative: Rule 6 catches race when lane 1 reads peer_copy dst without `after`
        let mut m_race = m.clone();
        m_race.programs.get_mut("decode").unwrap().calls[2].after.clear();
        let err_race = verify(&m_race, None).expect_err("unsynchronized peer_copy -> lane 1 read must race");
        assert!(err_race.has_code("E06_LANE_RACE"), "got: {err_race}");

        // MachineConfig multi-GPU + UMA TOML round-trip
        let multi_machine_toml = r#"
schema_version = 1

[gpu]
index = 0
name = "Unified SoC GPU 0"
sm = "sm_121"
vram_mib = 122880
pcie_gen = 5
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = true
supports_pdl = true
integrated = true

[host]
total_ram_mib = 131072
available_ram_mib = 98304
pinned_limit_mib = 98304
numa_nodes = 1
gpu_local_cores = [0, 1, 2, 3]
isa = "sve2"
ram_budget_mib = 0

[bandwidth]
vram_gbps = 273.0
dram_gpu_local_gbps = 273.0
dram_all_numa_gbps = 273.0
pcie_h2d_solo_gbps = 273.0
pcie_h2d_overlap_gbps = 273.0
cpu_moe_overlap_gbps = 180.0
nvme_odirect_read_gbps = 7.0
nvme_odirect_write_gbps = 5.5

[[gpus]]
index = 0
name = "Unified SoC GPU 0"
sm = "sm_121"
vram_mib = 122880
pcie_gen = 5
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = true
supports_pdl = true
integrated = true

[[gpus]]
index = 1
name = "Discrete Peer GPU 1"
sm = "sm_89"
vram_mib = 24576
pcie_gen = 4
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = false
supports_pdl = false
integrated = false

[[p2p_links]]
src_device = 0
dst_device = 1
p2p_accessible = true
bandwidth_gbps = 28.5
"#;
        let mach = MachineConfig::from_toml_str(multi_machine_toml).expect("parse multi-GPU UMA machine.toml");
        assert!(mach.is_uma());
        assert_eq!(mach.host.available_ram_mib, 98304);
        assert_eq!(mach.gpus.len(), 2);
        assert_eq!(mach.gpu_by_index(1).unwrap().sm, "sm_89");
        assert_eq!(mach.p2p_links.len(), 1);
        assert!(mach.p2p_links[0].p2p_accessible);
        let rt = mach.to_toml_string().expect("serialize multi-GPU machine.toml");
        assert_eq!(mach, MachineConfig::from_toml_str(&rt).expect("reparse multi-GPU machine.toml"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn contract_doc_golden_matches_rust_contract() {
        let generated = render_contract_markdown();
        let golden = include_str!("../../../docs/CONTRACT.md");
        assert_eq!(
            golden, generated,
            "docs/CONTRACT.md drifted from RuntimeContract::current(); regenerate from render_contract_markdown()"
        );
        let c = RuntimeContract::current();
        assert_eq!(c.runtime, "kaze-edge");
        assert_eq!(c.control_plane_version, 1);
        assert_eq!(c.schema_version, "edge-1");
        assert_eq!(c.cpu_abi_version, 1);
        assert_eq!(c.cpu_ctx_bytes, 112);
        assert_eq!(c.hard_constraints.pack_default_width_bytes, 4);
        assert_eq!(c.hard_constraints.byte_pool_min_bytes, 67_108_864);
    }
}
