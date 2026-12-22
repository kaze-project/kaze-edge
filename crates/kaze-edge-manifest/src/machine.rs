//! Schema for `machine.toml` produced by `kaze-edge calibrate`.

use crate::expr::ConstValue;
use crate::types::{CalibDType, CalibRole, CalibSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use thiserror::Error;

/// Current supported `machine.toml` schema version.
pub const MACHINE_SCHEMA_VERSION: u32 = 1;

/// Machine hardware profile and calibrated runtime constants (`machine.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineConfig {
    pub schema_version: u32,
    pub gpu: GpuInfo,
    pub host: HostInfo,
    pub bandwidth: BandwidthInfo,
    #[serde(default)]
    pub calib: BTreeMap<String, ConstValue>,
    /// Role-indexed calibration overrides written by `kaze-edge calibrate` and matched
    /// against `manifest.calib.<name>.role` regardless of the manifest's local calib name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub calib_roles: BTreeMap<CalibRole, ConstValue>,
    /// Optional multi-GPU inventory (`[[gpus]]`); when empty, `[gpu]` is the sole GPU device.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<GpuInfo>,
    /// Optional directed GPU-to-GPU P2P connectivity and measured bandwidth table (`[[p2p_links]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub p2p_links: Vec<P2pLinkInfo>,
}

/// Directed GPU-to-GPU peer-to-peer link capability and measured bandwidth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct P2pLinkInfo {
    pub src_device: u32,
    pub dst_device: u32,
    pub p2p_accessible: bool,
    pub bandwidth_gbps: f64,
}

/// GPU device properties and hardware feature flags probed during calibration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuInfo {
    #[serde(default)]
    pub index: u32,
    pub name: String,
    pub sm: String,
    pub vram_mib: u64,
    pub pcie_gen: u32,
    pub pcie_lanes: u32,
    /// PCIe Root Complex NUMA node from `/sys/bus/pci/devices/<bdf>/numa_node` (`-1` if non-NUMA).
    pub numa_node: i32,
    /// Verified both via `CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS` and a live CUDA Graph MemOp self-check.
    pub supports_memop_u64: bool,
    pub supports_vmm: bool,
    pub supports_tma: bool,
    pub supports_pdl: bool,
    /// True on unified-memory (UMA) integrated GPUs (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`).
    #[serde(default)]
    pub integrated: bool,
    /// Maximum opt-in dynamic shared memory per block in bytes (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shared_mem_bytes: Option<u64>,
}

/// Host CPU, DRAM, NUMA topology, and optional `--ram-budget` simulation cap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostInfo {
    pub total_ram_mib: u64,
    /// Live available host RAM in MiB probed from `/proc/meminfo` (`MemAvailable`); `0` if unprobed.
    #[serde(default)]
    pub available_ram_mib: u64,
    pub pinned_limit_mib: u64,
    pub numa_nodes: u32,
    pub gpu_local_cores: Vec<u32>,
    /// Probed CPU SIMD ISA tier (x86_64: `avx2`, `avx_vnni`, `avx512`, `avx512_vnni`, `avx512_bf16`, `amx`;
    /// aarch64: `neon`, `dotprod`, `bf16`, `i8mm`, `sve`, `sve2`; fallback: `scalar`).
    pub isa: String,
    /// Raw probed CPU feature flags from `/proc/cpuinfo` (sorted, deduplicated; empty when unprobed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cpu_features: Vec<String>,
    /// `0` means unrestricted; overridden by CLI `--ram-budget <GiB>` to simulate AI PC host RAM caps.
    #[serde(default)]
    pub ram_budget_mib: u64,
}

/// Measured memory, PCIe, CPU MoE, and NVMe `O_DIRECT` bandwidths (GB/s).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandwidthInfo {
    pub vram_gbps: f64,
    pub dram_gpu_local_gbps: f64,
    pub dram_all_numa_gbps: f64,
    pub pcie_h2d_solo_gbps: f64,
    pub pcie_h2d_overlap_gbps: f64,
    pub cpu_moe_overlap_gbps: f64,
    pub nvme_odirect_read_gbps: f64,
    pub nvme_odirect_write_gbps: f64,
}

/// Errors encountered while loading, serializing, or binding `machine.toml`.
#[derive(Debug, Error)]
pub enum MachineError {
    #[error("failed to read machine config `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse machine.toml: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("failed to serialize machine.toml: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("unsupported machine.toml schema_version {found} (expected {expected})")]
    UnsupportedVersion { found: u32, expected: u32 },
    #[error("calib `{name}` value {value} is incompatible with declared dtype `{dtype}`")]
    CalibTypeMismatch { name: String, value: ConstValue, dtype: CalibDType },
    #[error("calib `{name}` value {value} is outside declared range [{min}, {max}]")]
    CalibOutOfRange { name: String, value: ConstValue, min: ConstValue, max: ConstValue },
}

impl MachineConfig {
    /// Parses a `machine.toml` string and checks `schema_version`.
    pub fn from_toml_str(input: &str) -> Result<Self, MachineError> {
        let cfg: Self = toml::from_str(input)?;
        if cfg.schema_version != MACHINE_SCHEMA_VERSION {
            return Err(MachineError::UnsupportedVersion {
                found: cfg.schema_version,
                expected: MACHINE_SCHEMA_VERSION,
            });
        }
        Ok(cfg)
    }

    /// Reads and parses a `machine.toml` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, MachineError> {
        let content = std::fs::read_to_string(path)
            .map_err(|source| MachineError::Io { path: path.display().to_string(), source })?;
        Self::from_toml_str(&content)
    }

    /// Serializes this machine configuration to pretty-printed TOML.
    pub fn to_toml_string(&self) -> Result<String, MachineError> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Looks up GPU metadata by device index (searching `gpus` first, then primary `gpu`).
    pub fn gpu_by_index(&self, device: u32) -> Option<&GpuInfo> {
        self.gpus.iter().find(|g| g.index == device).or_else(|| (self.gpu.index == device).then_some(&self.gpu))
    }

    /// Returns `true` if any configured GPU is a unified-memory (UMA) integrated device.
    pub fn is_uma(&self) -> bool {
        self.gpu.integrated || self.gpus.iter().any(|g| g.integrated)
    }

    /// Resolves every entry declared in `manifest.calib` against `machine.toml`:
    ///
    /// 1. Explicit manifest-name override in `[calib]` (validated strictly without clamping,
    ///    except when it is an auto-duplicated `role.machine_key()` matching `[calib_roles]`).
    /// 2. If `spec.role` is declared: `[calib_roles]` by [`CalibRole`], then `[calib]`
    ///    by [`CalibRole::machine_key`] (dtype-validated and clamped to `[spec.min, spec.max]`).
    /// 3. Fallback to `spec.default`.
    pub fn resolve_calib(
        &self,
        manifest_calib: &BTreeMap<String, CalibSpec>,
    ) -> Result<BTreeMap<String, ConstValue>, MachineError> {
        let mut resolved = BTreeMap::new();
        for (name, spec) in manifest_calib {
            let exact_override = self.calib.get(name).copied().filter(|exact| {
                !spec.role.is_some_and(|role| name == role.machine_key() && self.calib_roles.get(&role) == Some(exact))
            });
            let val = if let Some(exact) = exact_override {
                validate_calib_value(name, exact, spec)?;
                exact
            } else if let Some(role) = spec.role {
                let role_val =
                    self.calib_roles.get(&role).copied().or_else(|| self.calib.get(role.machine_key()).copied());
                if let Some(raw) = role_val {
                    validate_calib_dtype(name, raw, spec.dtype)?;
                    let clamped = clamp_to_spec_range(raw, spec);
                    validate_calib_value(name, clamped, spec)?;
                    clamped
                } else {
                    validate_calib_value(name, spec.default, spec)?;
                    spec.default
                }
            } else {
                validate_calib_value(name, spec.default, spec)?;
                spec.default
            };
            resolved.insert(name.clone(), val);
        }
        Ok(resolved)
    }
}

fn clamp_to_spec_range(value: ConstValue, spec: &CalibSpec) -> ConstValue {
    if spec.min.cmp_num(spec.max).is_none_or(|ord| ord == std::cmp::Ordering::Greater) {
        return value;
    }
    if value.cmp_num(spec.min) == Some(std::cmp::Ordering::Less) {
        return spec.min;
    }
    if value.cmp_num(spec.max) == Some(std::cmp::Ordering::Greater) {
        return spec.max;
    }
    value
}

/// Validates a single calibration value against its declared dtype (without range checks).
pub fn validate_calib_dtype(name: &str, value: ConstValue, dtype: CalibDType) -> Result<(), MachineError> {
    let type_ok = match dtype {
        CalibDType::U32 => value.as_u64().is_some_and(|v| v <= u32::MAX as u64),
        CalibDType::I32 => value.as_i64().is_some_and(|v| v >= i32::MIN as i64 && v <= i32::MAX as i64),
        CalibDType::U64 => value.as_u64().is_some(),
        CalibDType::I64 => value.as_i64().is_some(),
        CalibDType::F32 => {
            let f = value.as_f64();
            f.is_finite() && (f as f32).is_finite()
        }
    };
    if !type_ok {
        return Err(MachineError::CalibTypeMismatch { name: name.to_string(), value, dtype });
    }
    Ok(())
}

/// Validates a single calibration value against its declared dtype and `[min, max]` range.
pub fn validate_calib_value(name: &str, value: ConstValue, spec: &CalibSpec) -> Result<(), MachineError> {
    validate_calib_dtype(name, value, spec.dtype)?;

    let ge_min = value.cmp_num(spec.min).is_some_and(|ord| ord != std::cmp::Ordering::Less);
    let le_max = value.cmp_num(spec.max).is_some_and(|ord| ord != std::cmp::Ordering::Greater);
    if !ge_min || !le_max {
        return Err(MachineError::CalibOutOfRange { name: name.to_string(), value, min: spec.min, max: spec.max });
    }

    Ok(())
}
