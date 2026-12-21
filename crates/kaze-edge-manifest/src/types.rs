//! Core data structures for the `edge-1` manifest contract (`manifest.json`).
//!
//! Every struct enforces `#[serde(deny_unknown_fields)]` for strict fail-closed
//! deserialization. These Rust types are the single ground truth for
//! `schema/manifest-edge-v1.schema.json` (generated via `schemars`).

use crate::expr::{ConstValue, Dim, Expr};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// Frozen schema version string for Edge v1 manifests.
pub const SCHEMA_VERSION: &str = "edge-1";

/// Closed set of declarative structural tool-call wire grammars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolParser {
    None,
    XmlFunction,
    JsonTag,
    JsonArray,
    Auto,
}

impl ToolParser {
    pub const fn as_str(self) -> &'static str {
        match self {
            ToolParser::None => "none",
            ToolParser::XmlFunction => "xml_function",
            ToolParser::JsonTag => "json_tag",
            ToolParser::JsonArray => "json_array",
            ToolParser::Auto => "auto",
        }
    }
}

impl fmt::Display for ToolParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ToolParser {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(ToolParser::None),
            "xml_function" => Ok(ToolParser::XmlFunction),
            "json_tag" => Ok(ToolParser::JsonTag),
            "json_array" => Ok(ToolParser::JsonArray),
            "auto" => Ok(ToolParser::Auto),
            other => {
                Err(format!("unknown tool_parser `{other}` (expected none|xml_function|json_tag|json_array|auto)"))
            }
        }
    }
}

/// Closed set of declarative reasoning / thinking output parsers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningParser {
    None,
    ThinkTags,
    Auto,
}

impl ReasoningParser {
    pub const fn as_str(self) -> &'static str {
        match self {
            ReasoningParser::None => "none",
            ReasoningParser::ThinkTags => "think_tags",
            ReasoningParser::Auto => "auto",
        }
    }
}

impl fmt::Display for ReasoningParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReasoningParser {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(ReasoningParser::None),
            "think_tags" => Ok(ReasoningParser::ThinkTags),
            "auto" => Ok(ReasoningParser::Auto),
            other => Err(format!("unknown reasoning_parser `{other}` (expected none|think_tags|auto)")),
        }
    }
}

/// Declarative frontend parser selection and wire-grammar delimiters (opaque to runtime executor).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatConfig {
    /// Structural tool-call wire grammar (`"none"`, `"xml_function"`, `"json_tag"`, `"json_array"`, `"auto"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_parser: Option<ToolParser>,
    /// Reasoning / thinking parser identifier (`"none"`, `"think_tags"`, `"auto"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_parser: Option<ReasoningParser>,
    /// Optional closing tag token string that signals tool-call completion for VRAM TTL pinning
    /// (e.g. `"</tool_call>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_end_token: Option<String>,
    /// Optional opening delimiter for reasoning blocks (e.g. `"<think>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_open: Option<String>,
    /// Optional closing delimiter for reasoning blocks (e.g. `"</think>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_close: Option<String>,
    /// Optional opening delimiter for tool-call blocks (e.g. `"<tool_call>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_open: Option<String>,
    /// Optional closing delimiter for tool-call blocks (e.g. `"</tool_call>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_close: Option<String>,
    /// Optional token string marking multimodal media spans in rendered chat prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_placeholder_token: Option<String>,
}

/// Optional Mixture-of-Experts routing geometry used by pool scheduling and concurrency gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MoeConfig {
    /// Total routed experts per MoE layer (`>= 1`).
    pub num_experts_per_layer: u32,
    /// Active routed experts selected per token (`1 <= top_k <= num_experts_per_layer`).
    pub top_k: u32,
}

/// Top-level `manifest.json` (`edge-1`) contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Must equal `"edge-1"`.
    pub schema_version: String,
    /// Free-form model name exposed by serving endpoints; opaque to runtime.
    pub model: String,
    /// Optional frontend template / tool / reasoning parser hints (opaque to executor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<ChatConfig>,
    /// Optional MoE routing geometry (`num_experts_per_layer`, `top_k`) for concurrency gating.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeConfig>,
    /// Optional build-time `UPPER_SNAKE_CASE` numeric constants.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub constants: BTreeMap<String, ConstValue>,
    /// Optional machine-calibrated load-time constants bound from `machine.toml`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub calib: BTreeMap<String, CalibSpec>,
    /// Five-tier physical memory domains.
    pub arenas: BTreeMap<String, Arena>,
    /// Per-step dynamic scalar variables with explicit serving roles and CUDA Graph modes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vars: BTreeMap<String, VarSpec>,
    /// Cross-step persistent states (`paged_tokens`, `per_seq`, `byte_pool`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub states: BTreeMap<String, StateSpec>,
    /// Typed tensors bound to specific arenas.
    pub buffers: BTreeMap<String, BufferSpec>,
    /// SHA-256 pinned multi-target compiled kernel binaries.
    pub modules: BTreeMap<String, ModuleSpec>,
    /// Typed operators (device kernel launches, `memop:*`, `extern:*`, `cpu_cabi`).
    pub ops: BTreeMap<String, OpSpec>,
    /// Out-of-graph resident asynchronous coprocessor reactors (`cpu`, `dma`, `nvme`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub workers: BTreeMap<String, WorkerSpec>,
    /// Flat sequential call programs (`derive`, `init`, `step`, or auxiliary).
    pub programs: BTreeMap<String, ProgramSpec>,
}

// ---------------------------------------------------------------------------
// 1. Calib
// ---------------------------------------------------------------------------

/// Allowed scalar types for load-time `calib` constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CalibDType {
    U32,
    I32,
    U64,
    I64,
    F32,
}

impl CalibDType {
    /// Byte width of this calibrated scalar type (`4` for 32-bit types, `8` for 64-bit types).
    pub const fn bytes(self) -> u32 {
        match self {
            CalibDType::U32 | CalibDType::I32 | CalibDType::F32 => 4,
            CalibDType::U64 | CalibDType::I64 => 8,
        }
    }
}

impl fmt::Display for CalibDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CalibDType::U32 => "u32",
            CalibDType::I32 => "i32",
            CalibDType::U64 => "u64",
            CalibDType::I64 => "i64",
            CalibDType::F32 => "f32",
        })
    }
}

/// Semantic role of a calibrated constant so runtime, pool, and CLI never sniff calib names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CalibRole {
    OffloadFracQ16,
    CpuWorkers,
    KvResidentPages,
    KvBackingPages,
    PrefillCpuThreshold,
}

impl CalibRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            CalibRole::OffloadFracQ16 => "offload_frac_q16",
            CalibRole::CpuWorkers => "cpu_workers",
            CalibRole::KvResidentPages => "kv_resident_pages",
            CalibRole::KvBackingPages => "kv_backing_pages",
            CalibRole::PrefillCpuThreshold => "prefill_cpu_threshold",
        }
    }

    /// Canonical `[calib]` / `[calib_roles]` key used in `machine.toml`.
    pub const fn machine_key(self) -> &'static str {
        self.as_str()
    }
}

impl fmt::Display for CalibRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Declaration of one machine-calibrated constant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibSpec {
    pub dtype: CalibDType,
    pub default: ConstValue,
    pub min: ConstValue,
    pub max: ConstValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<CalibRole>,
}

// ---------------------------------------------------------------------------
// 2. Arenas (Five Physical Memory Tiers)
// ---------------------------------------------------------------------------

/// High-level physical tier of an arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArenaTier {
    VramStatic,
    VramVmm,
    HostPinned,
    HostMapped,
    NvmeDirect,
}

impl fmt::Display for ArenaTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ArenaTier::VramStatic => "vram_static",
            ArenaTier::VramVmm => "vram_vmm",
            ArenaTier::HostPinned => "host_pinned",
            ArenaTier::HostMapped => "host_mapped",
            ArenaTier::NvmeDirect => "nvme_direct",
        })
    }
}

/// NUMA placement strategy for host memory arenas and CPU workers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NumaPolicy {
    #[default]
    GpuLocal,
    NumaTp,
    Any,
}

/// Host memory pinning strategy for `host_pinned` arenas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PinStrategy {
    #[default]
    PinAfterFill,
    Eager,
    None,
}

/// Behavior when WDDM / OS limits prevent direct pinning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WddmFallback {
    #[default]
    Staging,
    Error,
}

/// Direct NVMe I/O engine preference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IoEngine {
    #[default]
    Auto,
    IoUring,
    Aio,
    Pread,
}

fn default_vmm_chunk_mib() -> u64 {
    256
}

fn default_true() -> bool {
    true
}

fn default_nvme_align_bytes() -> u64 {
    4096
}

/// Physical memory domain declaration (internally tagged by `"tier"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "tier", rename_all = "snake_case", deny_unknown_fields)]
pub enum Arena {
    /// Fixed GPU VRAM allocation.
    VramStatic {
        #[serde(default, skip_serializing_if = "is_zero_u32")]
        device: u32,
        #[serde(default, skip_serializing_if = "is_false")]
        uma_fold: bool,
    },
    /// Elastic CUDA VMM arena with invariant virtual base address.
    VramVmm {
        #[serde(default = "default_vmm_chunk_mib")]
        chunk_mib: u64,
        #[serde(default)]
        min_mib: u64,
        #[serde(default, skip_serializing_if = "is_zero_u32")]
        device: u32,
        #[serde(default, skip_serializing_if = "is_false")]
        uma_fold: bool,
    },
    /// Pinned host DRAM (`Pin-After-Fill`, NUMA affinity, `--ram-budget`).
    HostPinned {
        #[serde(default)]
        numa: NumaPolicy,
        #[serde(default)]
        pin_strategy: PinStrategy,
        #[serde(default)]
        wddm_fallback: WddmFallback,
        #[serde(default = "default_true")]
        respect_ram_budget: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        uma_fold: bool,
    },
    /// Coherent mapped host memory holding both `host_ptr` and `CUdeviceptr` (64B doorbells / bridges).
    HostMapped {
        #[serde(default)]
        numa: NumaPolicy,
        #[serde(default = "default_true")]
        coherent: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        uma_fold: bool,
    },
    /// `O_DIRECT` NVMe storage tier accessible only to `nvme` workers.
    NvmeDirect {
        #[serde(default)]
        io_engine: IoEngine,
        #[serde(default = "default_nvme_align_bytes")]
        align_bytes: u64,
    },
}

impl Arena {
    /// Returns the physical tier discriminator of this arena.
    pub fn tier(&self) -> ArenaTier {
        match self {
            Arena::VramStatic { .. } => ArenaTier::VramStatic,
            Arena::VramVmm { .. } => ArenaTier::VramVmm,
            Arena::HostPinned { .. } => ArenaTier::HostPinned,
            Arena::HostMapped { .. } => ArenaTier::HostMapped,
            Arena::NvmeDirect { .. } => ArenaTier::NvmeDirect,
        }
    }

    /// Returns the GPU device index for VRAM arenas (`None` for host/NVMe arenas).
    pub const fn device(&self) -> Option<u32> {
        match self {
            Arena::VramStatic { device, .. } | Arena::VramVmm { device, .. } => Some(*device),
            Arena::HostPinned { .. } | Arena::HostMapped { .. } | Arena::NvmeDirect { .. } => None,
        }
    }

    /// Returns `true` if this arena opts into zero-copy unified-memory (UMA) folding.
    pub const fn uma_fold(&self) -> bool {
        match self {
            Arena::VramStatic { uma_fold, .. }
            | Arena::VramVmm { uma_fold, .. }
            | Arena::HostPinned { uma_fold, .. }
            | Arena::HostMapped { uma_fold, .. } => *uma_fold,
            Arena::NvmeDirect { .. } => false,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Vars
// ---------------------------------------------------------------------------

/// Explicit serving-protocol role of a dynamic variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VarRole {
    /// Total query token rows processed in this call (`num_seqs * tokens_per_seq` or prefill chunk).
    TotalTokens,
    /// Number of concurrent sequences in this call.
    NumSeqs,
    /// Maximum history KV length across sequences in this call.
    MaxContext,
    /// Number of multimodal media items encoded in this call.
    NumMedia,
    /// Total multimodal token rows produced or consumed in this call.
    MediaTokens,
}

impl fmt::Display for VarRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            VarRole::TotalTokens => "total_tokens",
            VarRole::NumSeqs => "num_seqs",
            VarRole::MaxContext => "max_context",
            VarRole::NumMedia => "num_media",
            VarRole::MediaTokens => "media_tokens",
        })
    }
}

/// How a variable interacts with `graph: true` CUDA Graph capture/replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GraphMode {
    Bucket,
    UpdateNode,
    #[default]
    Dynamic,
}

/// Per-step dynamic scalar variable declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VarSpec {
    pub max: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<VarRole>,
    #[serde(default)]
    pub graph_mode: GraphMode,
    /// Required for `bucket`; optional tier ceilings for `update_node` (e.g. `[2048, 8192, ...]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub buckets: Vec<u64>,
}

impl VarSpec {
    /// Snaps `value` up to the smallest configured bucket `>= value` (clamped to `[1, self.max]`).
    /// When `buckets` is empty, returns `value.clamp(1, self.max)`.
    pub fn snap_bucket(&self, value: u64) -> u64 {
        let max = self.max.max(1);
        let clamped = value.clamp(1, max);
        if self.buckets.is_empty() {
            return clamped;
        }
        self.buckets.iter().copied().filter(|&b| b >= clamped).min().map_or(max, |b| b.min(max))
    }

    /// Returns the 0-based bucket tier index for `value` (`0` when `buckets` is empty).
    pub fn bucket_index(&self, value: u64) -> usize {
        if self.buckets.is_empty() {
            return 0;
        }
        let clamped = value.clamp(1, self.max.max(1));
        if self.buckets.windows(2).all(|w| w[0] <= w[1]) {
            for (i, &b) in self.buckets.iter().enumerate() {
                if clamped <= b {
                    return i;
                }
            }
            return self.buckets.len().saturating_sub(1);
        }
        let mut sorted = self.buckets.clone();
        sorted.sort_unstable();
        for (i, &b) in sorted.iter().enumerate() {
            if clamped <= b {
                return i;
            }
        }
        sorted.len().saturating_sub(1)
    }
}

// ---------------------------------------------------------------------------
// 4. States
// ---------------------------------------------------------------------------

/// Discriminator of a cross-step persistent state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
    PagedTokens,
    PerSeq,
    BytePool,
}

/// DRAM -> NVMe spill admission policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpillPolicy {
    SpillCost,
    Always,
    Never,
}

/// Cross-step persistent state declaration (internally tagged by `"kind"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StateSpec {
    /// Paged token state (KV cache) with optional DRAM backing and NVMe spill.
    PagedTokens {
        arena: String,
        bytes_per_token: u64,
        page_tokens: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_pages: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_pages: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_pages: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backing_pages: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backing_arena: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spill_arena: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spill_policy: Option<SpillPolicy>,
    },
    /// Fixed per-sequence recurrent state (GDN / KDA / Mamba / SWA; slot 0 is null).
    PerSeq {
        arena: String,
        bytes_per_seq: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_seqs: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_seqs: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backing_arena: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spill_arena: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spill_policy: Option<SpillPolicy>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        anchor_tokens: Vec<String>,
    },
    /// Contiguous elastic byte pool (e.g. global MoE expert cache).
    BytePool {
        arena: String,
        min_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_bytes: Option<Expr>,
        #[serde(default)]
        shrink_tail_first: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backing_arena: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spill_arena: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spill_policy: Option<SpillPolicy>,
    },
}

impl StateSpec {
    pub fn kind(&self) -> StateKind {
        match self {
            StateSpec::PagedTokens { .. } => StateKind::PagedTokens,
            StateSpec::PerSeq { .. } => StateKind::PerSeq,
            StateSpec::BytePool { .. } => StateKind::BytePool,
        }
    }

    pub fn arena(&self) -> &str {
        match self {
            StateSpec::PagedTokens { arena, .. }
            | StateSpec::PerSeq { arena, .. }
            | StateSpec::BytePool { arena, .. } => arena,
        }
    }

    pub fn backing_arena(&self) -> Option<&str> {
        match self {
            StateSpec::PagedTokens { backing_arena, .. }
            | StateSpec::PerSeq { backing_arena, .. }
            | StateSpec::BytePool { backing_arena, .. } => backing_arena.as_deref(),
        }
    }

    pub fn spill_arena(&self) -> Option<&str> {
        match self {
            StateSpec::PagedTokens { spill_arena, .. }
            | StateSpec::PerSeq { spill_arena, .. }
            | StateSpec::BytePool { spill_arena, .. } => spill_arena.as_deref(),
        }
    }

    pub fn spill_policy(&self) -> Option<SpillPolicy> {
        match self {
            StateSpec::PagedTokens { spill_policy, .. }
            | StateSpec::PerSeq { spill_policy, .. }
            | StateSpec::BytePool { spill_policy, .. } => *spill_policy,
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Buffers
// ---------------------------------------------------------------------------

/// All 15 supported tensor element dtypes (including native packed 4-bit formats).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    Bf16,
    F16,
    F32,
    Fp8E4m3,
    Fp8E5m2,
    Fp8E8m0,
    Fp4E2m1,
    I4,
    U4,
    I8,
    U8,
    I32,
    U32,
    I64,
    U64,
}

impl DType {
    /// Complete ordered list of all supported tensor element dtypes.
    pub const ALL: &'static [DType] = &[
        DType::Bf16,
        DType::F16,
        DType::F32,
        DType::Fp8E4m3,
        DType::Fp8E5m2,
        DType::Fp8E8m0,
        DType::Fp4E2m1,
        DType::I4,
        DType::U4,
        DType::I8,
        DType::U8,
        DType::I32,
        DType::U32,
        DType::I64,
        DType::U64,
    ];

    /// Element width in bits (`4` for packed 4-bit dtypes, `8 * byte_width` for byte-addressed dtypes).
    pub const fn bits(self) -> u64 {
        match self {
            DType::Fp4E2m1 | DType::I4 | DType::U4 => 4,
            DType::Fp8E4m3 | DType::Fp8E5m2 | DType::Fp8E8m0 | DType::I8 | DType::U8 => 8,
            DType::Bf16 | DType::F16 => 16,
            DType::F32 | DType::I32 | DType::U32 => 32,
            DType::I64 | DType::U64 => 64,
        }
    }

    /// Number of logical elements packed per whole storage byte (`2` for 4-bit, `1` for `>= 8`-bit).
    pub const fn packing_divisor(self) -> u64 {
        match self {
            DType::Fp4E2m1 | DType::I4 | DType::U4 => 2,
            _ => 1,
        }
    }

    /// Returns `true` if this dtype packs multiple elements per byte (`bits() < 8`).
    pub const fn is_sub_byte(self) -> bool {
        self.bits() < 8
    }

    /// Element size in whole bytes, or `None` for sub-byte packed dtypes (`Fp4E2m1`, `I4`, `U4`).
    pub const fn byte_width_if_whole(self) -> Option<u64> {
        let bits = self.bits();
        if bits % 8 == 0 {
            Some(bits / 8)
        } else {
            None
        }
    }

    /// Computes exact packed storage bytes for `elems` logical elements, returning `None` if
    /// `elems` is not divisible by [`Self::packing_divisor`] or byte count overflows `u64`.
    pub const fn checked_bytes_for_elems(self, elems: u64) -> Option<u64> {
        let div = self.packing_divisor();
        if elems % div != 0 {
            return None;
        }
        if let Some(bw) = self.byte_width_if_whole() {
            elems.checked_mul(bw)
        } else {
            (elems / div).checked_mul((self.bits() * div) / 8)
        }
    }

    /// Computes exact packed storage bytes for tensor `dims`.
    ///
    /// For sub-byte packed dtypes (`packing_divisor() > 1`), requires `!dims.is_empty()` and
    /// `dims.last() % packing_divisor() == 0` so packed rows never end on half-byte boundaries.
    pub fn checked_bytes_for_shape(self, dims: &[u64]) -> Result<u64, String> {
        let div = self.packing_divisor();
        if div > 1 {
            let Some(&inner) = dims.last() else {
                return Err(format!("sub-byte dtype `{self}` requires a non-empty shape"));
            };
            if inner % div != 0 {
                return Err(format!(
                    "sub-byte dtype `{self}` requires innermost dimension ({inner}) to be a multiple of {div}"
                ));
            }
        }
        let elems = dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("shape {dims:?} element count overflows u64"))?;
        self.checked_bytes_for_elems(elems)
            .ok_or_else(|| format!("shape {dims:?} byte size overflows u64 for `{self}`"))
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            DType::Bf16 => "bf16",
            DType::F16 => "f16",
            DType::F32 => "f32",
            DType::Fp8E4m3 => "fp8e4m3",
            DType::Fp8E5m2 => "fp8e5m2",
            DType::Fp8E8m0 => "fp8e8m0",
            DType::Fp4E2m1 => "fp4e2m1",
            DType::I4 => "i4",
            DType::U4 => "u4",
            DType::I8 => "i8",
            DType::U8 => "u8",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::I64 => "i64",
            DType::U64 => "u64",
        }
    }

    /// Returns `true` if this dtype is a signed or unsigned integer element type.
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            DType::I4 | DType::U4 | DType::I8 | DType::U8 | DType::I32 | DType::U32 | DType::I64 | DType::U64
        )
    }

    /// Parses a Hugging Face `.safetensors` dtype string (e.g. `"BF16"`, `"F8_E4M3"`, `"FP4_E2M1"`, `"I4"`).
    pub fn from_safetensors_str(name: &str) -> Option<Self> {
        Some(match name {
            "BF16" => DType::Bf16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            "F8_E4M3" => DType::Fp8E4m3,
            "F8_E5M2" => DType::Fp8E5m2,
            "F8_E8M0" => DType::Fp8E8m0,
            "FP4_E2M1" | "F4_E2M1" => DType::Fp4E2m1,
            "I4" | "INT4" => DType::I4,
            "U4" | "UINT4" => DType::U4,
            "I8" => DType::I8,
            "U8" => DType::U8,
            "I32" => DType::I32,
            "U32" => DType::U32,
            "I64" => DType::I64,
            "U64" => DType::U64,
            _ => return None,
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "bf16" => Ok(DType::Bf16),
            "f16" => Ok(DType::F16),
            "f32" => Ok(DType::F32),
            "fp8e4m3" => Ok(DType::Fp8E4m3),
            "fp8e5m2" => Ok(DType::Fp8E5m2),
            "fp8e8m0" => Ok(DType::Fp8E8m0),
            "fp4e2m1" => Ok(DType::Fp4E2m1),
            "i4" => Ok(DType::I4),
            "u4" => Ok(DType::U4),
            "i8" => Ok(DType::I8),
            "u8" => Ok(DType::U8),
            "i32" => Ok(DType::I32),
            "u32" => Ok(DType::U32),
            "i64" => Ok(DType::I64),
            "u64" => Ok(DType::U64),
            other => Err(format!("unknown dtype `{other}`")),
        }
    }
}

impl Serialize for DType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for DType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for DType {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("DType")
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "enum": [
                "bf16", "f16", "f32",
                "fp8e4m3", "fp8e5m2", "fp8e8m0",
                "fp4e2m1", "i4", "u4",
                "i8", "u8", "i32", "u32", "i64", "u64"
            ]
        })
    }
}

/// All 6 supported buffer lifetimes / roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum BufferKind {
    Input,
    Output,
    Weight,
    Source,
    Workspace,
    Carry,
}

impl fmt::Display for BufferKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BufferKind::Input => "input",
            BufferKind::Output => "output",
            BufferKind::Weight => "weight",
            BufferKind::Source => "source",
            BufferKind::Workspace => "workspace",
            BufferKind::Carry => "carry",
        })
    }
}

/// Closed set of serving-protocol buffer fill roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Fill {
    /// Input token IDs (`[total_tokens]` or `[num_seqs]` anchor for speculative steps).
    InputTokens,
    /// Token position indices (`[total_tokens]` for 1D RoPE or `[W, total_tokens]` e.g. 3D mRoPE).
    Position,
    /// Per-row validity mask (`0` = padding, `1` = active).
    Valid,
    /// KV/state slot mapping per row or per sequence.
    Slot,
    /// Per-sequence context length including current step.
    SeqLen,
    /// Cumulative sequence lengths (`[num_seqs + 1]`).
    CuSeqlens,
    /// Per-sequence sampling temperature (`f32`, `0.0` = greedy).
    Temperature,
    /// Per-sequence sampling top-k (`i32`, `<= 0` = disabled).
    TopK,
    /// Per-sequence sampling top-p (`f32`, `1.0` = disabled).
    TopP,
    /// Per-sequence sampling min-p (`f32`, `0.0` = disabled).
    MinP,
    /// Per-sequence deterministic PRNG seed (`i64`).
    Seed,
    /// Output emitted token IDs (`[num_seqs]` or `[num_seqs, tokens_per_seq]`).
    OutputTokens,
    /// Output number of accepted tokens per sequence in a speculative step (`[num_seqs]`).
    AcceptedCount,
    /// First-class vocabulary logits output (`[vocab]`, `[num_seqs, vocab]`, or `[total_tokens, vocab]`).
    Logits,
    /// Live mapped physical capacity in bytes for an elastic `vram_vmm` state (`[1]` `u64`).
    StateCapacity,
    /// Dynamic runtime offload policy updated outside CUDA Graph on VMM resize (`[frac_q16, promote_min_k]`).
    OffloadPolicy,
    /// Recent token IDs for 1-step-ahead N-gram / token-indexed table / auxiliary state prefetch.
    NgramIds,
    /// Persistent `carry` cache slot-owner table inspected for cache eviction / preservation tests.
    CacheSlotOwner,
    /// Per-sequence physical KV page table (`[num_seqs]` or `[num_seqs, max_pages_per_seq]`).
    PageTable,
    /// Per-sequence recurrent state line table (`[num_seqs]`).
    LineTable,
    /// Per-token sequence index map for ragged multi-sequence batches (`[total_tokens]`).
    TokenToSeq,
    /// Raw or preprocessed multimodal pixel tensor input for vision encoding.
    MediaPixels,
    /// Multimodal spatial/temporal grid descriptor per media item (e.g. `[num_media, 3]`).
    MediaGrid,
    /// Encoded multimodal embedding tensor written by `encode_vision` and consumed by `prefill`.
    MediaEmbeds,
    /// Per-token multimodal placeholder mask (`[total_tokens]`, `0` = text, non-zero = media).
    MediaMask,
}

impl Fill {
    /// Complete ordered list of all serving-protocol buffer fill roles.
    pub const ALL: &'static [Fill] = &[
        Fill::InputTokens,
        Fill::Position,
        Fill::Valid,
        Fill::Slot,
        Fill::SeqLen,
        Fill::CuSeqlens,
        Fill::Temperature,
        Fill::TopK,
        Fill::TopP,
        Fill::MinP,
        Fill::Seed,
        Fill::OutputTokens,
        Fill::AcceptedCount,
        Fill::Logits,
        Fill::StateCapacity,
        Fill::OffloadPolicy,
        Fill::NgramIds,
        Fill::CacheSlotOwner,
        Fill::PageTable,
        Fill::LineTable,
        Fill::TokenToSeq,
        Fill::MediaPixels,
        Fill::MediaGrid,
        Fill::MediaEmbeds,
        Fill::MediaMask,
    ];

    /// Canonical snake_case JSON representation of this fill role.
    pub const fn as_str(self) -> &'static str {
        match self {
            Fill::InputTokens => "input_tokens",
            Fill::Position => "position",
            Fill::Valid => "valid",
            Fill::Slot => "slot",
            Fill::SeqLen => "seq_len",
            Fill::CuSeqlens => "cu_seqlens",
            Fill::Temperature => "temperature",
            Fill::TopK => "top_k",
            Fill::TopP => "top_p",
            Fill::MinP => "min_p",
            Fill::Seed => "seed",
            Fill::OutputTokens => "output_tokens",
            Fill::AcceptedCount => "accepted_count",
            Fill::Logits => "logits",
            Fill::StateCapacity => "state_capacity",
            Fill::OffloadPolicy => "offload_policy",
            Fill::NgramIds => "ngram_ids",
            Fill::CacheSlotOwner => "cache_slot_owner",
            Fill::PageTable => "page_table",
            Fill::LineTable => "line_table",
            Fill::TokenToSeq => "token_to_seq",
            Fill::MediaPixels => "media_pixels",
            Fill::MediaGrid => "media_grid",
            Fill::MediaEmbeds => "media_embeds",
            Fill::MediaMask => "media_mask",
        }
    }

    /// Returns true if this fill role is an output written by a program.
    pub const fn is_output(self) -> bool {
        matches!(self, Fill::OutputTokens | Fill::AcceptedCount | Fill::Logits)
    }

    /// Returns true if this fill role marks a persistent `carry` buffer observed by runtime/tests.
    pub const fn is_carry(self) -> bool {
        matches!(self, Fill::CacheSlotOwner)
    }

    /// Returns true if this fill role is an input staged by the caller.
    pub const fn is_input(self) -> bool {
        !self.is_output() && !self.is_carry()
    }

    /// Primary required [`BufferKind`] for a buffer declaring this fill role.
    pub const fn expected_buffer_kind(self) -> BufferKind {
        if self.is_output() {
            BufferKind::Output
        } else if self.is_carry() {
            BufferKind::Carry
        } else {
            BufferKind::Input
        }
    }

    /// Allowed [`BufferKind`] values for a buffer declaring this fill role.
    ///
    /// `Fill::MediaEmbeds` bridges `encode_vision` (writer) and `prefill` (reader), so it accepts
    /// `Output`, `Workspace`, `Carry`, or pre-staged `Input` (rejecting immutable `Weight`/`Source`).
    pub const fn allowed_buffer_kinds(self) -> &'static [BufferKind] {
        match self {
            Fill::MediaEmbeds => &[BufferKind::Output, BufferKind::Workspace, BufferKind::Carry, BufferKind::Input],
            Fill::OutputTokens | Fill::AcceptedCount | Fill::Logits => &[BufferKind::Output],
            Fill::CacheSlotOwner => &[BufferKind::Carry],
            _ => &[BufferKind::Input],
        }
    }

    /// Allowed buffer element types for this fill role.
    pub const fn allowed_dtypes(self) -> &'static [DType] {
        match self {
            Fill::Temperature | Fill::TopP | Fill::MinP => &[DType::F32],
            Fill::TopK => &[DType::I32],
            Fill::Seed => &[DType::I64],
            Fill::StateCapacity => &[DType::U64],
            Fill::OffloadPolicy => &[DType::U32, DType::U64],
            Fill::NgramIds => &[DType::I32, DType::I64, DType::U64],
            Fill::Logits => &[DType::F32, DType::Bf16, DType::F16],
            Fill::InputTokens | Fill::OutputTokens | Fill::CacheSlotOwner => &[DType::I32, DType::I64, DType::U32],
            Fill::PageTable | Fill::LineTable | Fill::TokenToSeq | Fill::MediaGrid | Fill::MediaMask => {
                &[DType::I8, DType::U8, DType::I32, DType::U32, DType::I64, DType::U64]
            }
            Fill::MediaPixels => &[DType::Bf16, DType::F16, DType::F32, DType::U8, DType::Fp8E4m3, DType::Fp8E5m2],
            Fill::MediaEmbeds => &[DType::Bf16, DType::F16, DType::F32, DType::Fp8E4m3, DType::Fp8E5m2],
            _ => &[DType::I32, DType::I64],
        }
    }
}

impl fmt::Display for Fill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Numeric or expression bound used inside [`Domain`].
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum Bound {
    Int(i64),
    Float(f64),
    Expr(Expr),
}

impl Bound {
    /// Evaluates this bound to an exact [`ConstValue`] under `env`, preserving 64-bit integer precision.
    pub fn eval(&self, env: &crate::expr::EvalEnv<'_>) -> Result<ConstValue, crate::expr::EvalError> {
        match self {
            Bound::Int(v) => Ok(ConstValue::Int(*v)),
            Bound::Float(v) => Ok(ConstValue::Float(*v)),
            Bound::Expr(e) => e.eval(env).map(ConstValue::Uint),
        }
    }
}

impl<'de> Deserialize<'de> for Bound {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoundVisitor;

        impl<'de> serde::de::Visitor<'de> for BoundVisitor {
            type Value = Bound;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a signed/unsigned integer, finite float, identifier, or Expr object")
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(Bound::Int(v))
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                // Preserve exact 64-bit precision for integers in `(i64::MAX, u64::MAX]` via
                // `Bound::Expr(Expr::Int(v))` without altering the frozen `edge-1` JSON Schema.
                if let Ok(iv) = i64::try_from(v) {
                    Ok(Bound::Int(iv))
                } else {
                    Ok(Bound::Expr(Expr::Int(v)))
                }
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(Bound::Float(v))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Bound::Expr(Expr::Ident(v.to_owned())))
            }

            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(Bound::Expr(Expr::Ident(v)))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                Expr::deserialize(serde::de::value::MapAccessDeserializer::new(map)).map(Bound::Expr)
            }
        }

        deserializer.deserialize_any(BoundVisitor)
    }
}

/// Optional domain metadata for inputs, capacity scalars, and test synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_of: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_into: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stride: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<Bound>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<Bound>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub monotone: bool,
}

/// Interleave specification for pairing two checkpoint tensors by row blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InterleaveSpec {
    pub with: String,
    pub rows: u64,
}

/// Structured checkpoint tensor slice bound into a `weight` or `source` buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindSegment {
    pub tensor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<[u64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cols: Option<[u64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interleave: Option<InterleaveSpec>,
}

/// One checkpoint tensor binding entry (bare tensor name or structured slice).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum BindEntry {
    Tensor(String),
    Segment(BindSegment),
}

/// Typed buffer declaration bound to an arena.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BufferSpec {
    pub arena: String,
    pub dtype: DType,
    pub shape: Vec<Dim>,
    pub kind: BufferKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_before_exec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<Fill>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<Domain>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bind: Vec<BindEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overflow_arena: Option<String>,
    /// Marks a `carry` buffer whose contents survive per-sequence resets when `preserve_expert_cache == true`.
    /// Valid only when `kind == BufferKind::Carry`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub preserve_on_reset: bool,
}

// ---------------------------------------------------------------------------
// 6. Modules & Ops
// ---------------------------------------------------------------------------

/// Compilation target of a SHA-256 pinned kernel module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModuleTarget {
    Cubin,
    Hsaco,
    Metallib,
    CpuCabi,
    TvmFfi,
}

impl fmt::Display for ModuleTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ModuleTarget::Cubin => "cubin",
            ModuleTarget::Hsaco => "hsaco",
            ModuleTarget::Metallib => "metallib",
            ModuleTarget::CpuCabi => "cpu_cabi",
            ModuleTarget::TvmFfi => "tvm_ffi",
        })
    }
}

/// Per-architecture SHA-256 pinned compiled binary override inside [`ModuleSpec::arch_sources`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchModuleSource {
    pub source: String,
    pub sha256: String,
}

/// SHA-256 pinned compiled module declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleSpec {
    pub target: ModuleTarget,
    pub source: String,
    pub sha256: String,
    /// Optional per-architecture binary overrides (e.g. keyed by `"sm_89"`, `"sm_120"`, `"avx512_vnni"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arch_sources: BTreeMap<String, ArchModuleSource>,
}

impl ModuleSpec {
    /// Resolves `(source, sha256)` for `arch` when present in `arch_sources`, falling back to
    /// the module's primary `(source, sha256)`.
    pub fn resolve_for_arch(&self, arch: Option<&str>) -> (&str, &str) {
        if let Some(key) = arch {
            if let Some(override_src) = self.arch_sources.get(key) {
                return (override_src.source.as_str(), override_src.sha256.as_str());
            }
        }
        (self.source.as_str(), self.sha256.as_str())
    }
}

/// Direction of a pointer parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dir {
    In,
    Out,
    InOut,
}

impl fmt::Display for Dir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Dir::In => "in",
            Dir::Out => "out",
            Dir::InOut => "inout",
        })
    }
}

/// By-value scalar parameter types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarType {
    I32,
    U32,
    I64,
    U64,
    F32,
    U8,
    I8,
}

impl ScalarType {
    pub const fn bytes(self) -> u64 {
        match self {
            ScalarType::U8 | ScalarType::I8 => 1,
            ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 4,
            ScalarType::I64 | ScalarType::U64 => 8,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ScalarType::I32 => "i32",
            ScalarType::U32 => "u32",
            ScalarType::I64 => "i64",
            ScalarType::U64 => "u64",
            ScalarType::F32 => "f32",
            ScalarType::U8 => "u8",
            ScalarType::I8 => "i8",
        }
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed operator / launch ABI parameter with optional `@<arena_or_tier>` annotation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ParamType {
    Buf { dir: Dir, dtype: DType, arena: Option<String> },
    State { dir: Dir, arena: Option<String> },
    Scalar(ScalarType),
    Bytes(u32),
}

impl ParamType {
    /// ABI slot size in bytes (used for `cuFuncGetParamInfo` and `cpu_cabi` `args_size` checks).
    pub const fn size_bytes(&self) -> u64 {
        match self {
            ParamType::Buf { .. } | ParamType::State { .. } => 8,
            ParamType::Scalar(s) => s.bytes(),
            ParamType::Bytes(n) => *n as u64,
        }
    }

    /// Direction of pointer params (`None` for scalars and byte packs).
    pub const fn dir(&self) -> Option<Dir> {
        match self {
            ParamType::Buf { dir, .. } | ParamType::State { dir, .. } => Some(*dir),
            ParamType::Scalar(_) | ParamType::Bytes(_) => None,
        }
    }

    /// Optional `@<arena_or_tier>` constraint on pointer params.
    pub fn arena(&self) -> Option<&str> {
        match self {
            ParamType::Buf { arena, .. } | ParamType::State { arena, .. } => arena.as_deref(),
            ParamType::Scalar(_) | ParamType::Bytes(_) => None,
        }
    }
}

impl fmt::Display for ParamType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamType::Buf { dir, dtype, arena } => {
                write!(f, "{dir} buffer<{dtype}>")?;
                if let Some(a) = arena {
                    write!(f, "@{a}")?;
                }
                Ok(())
            }
            ParamType::State { dir, arena } => {
                write!(f, "{dir} state")?;
                if let Some(a) = arena {
                    write!(f, "@{a}")?;
                }
                Ok(())
            }
            ParamType::Scalar(s) => write!(f, "{s}"),
            ParamType::Bytes(n) => write!(f, "bytes<{n}>"),
        }
    }
}

impl FromStr for ParamType {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "i32" => return Ok(ParamType::Scalar(ScalarType::I32)),
            "u32" => return Ok(ParamType::Scalar(ScalarType::U32)),
            "i64" => return Ok(ParamType::Scalar(ScalarType::I64)),
            "u64" => return Ok(ParamType::Scalar(ScalarType::U64)),
            "f32" => return Ok(ParamType::Scalar(ScalarType::F32)),
            "u8" => return Ok(ParamType::Scalar(ScalarType::U8)),
            "i8" => return Ok(ParamType::Scalar(ScalarType::I8)),
            _ => {}
        }

        if let Some(n_str) = raw.strip_prefix("bytes<").and_then(|r| r.strip_suffix('>')) {
            // Strictly match JSON Schema regex `[1-9][0-9]*` (no whitespace, `+`, or leading zeros).
            let valid_digits = n_str.as_bytes().first().is_some_and(|b| (b'1'..=b'9').contains(b))
                && n_str.bytes().all(|b| b.is_ascii_digit());
            if !valid_digits {
                return Err(format!("invalid byte count in param type `{raw}`"));
            }
            return match n_str.parse::<u32>() {
                Ok(n) if n > 0 => Ok(ParamType::Bytes(n)),
                _ => Err(format!("invalid byte count in param type `{raw}`")),
            };
        }

        let (dir_str, rest) = raw.split_once(' ').ok_or_else(|| format!("invalid param type `{raw}`"))?;
        let dir = match dir_str {
            "in" => Dir::In,
            "out" => Dir::Out,
            "inout" => Dir::InOut,
            _ => return Err(format!("invalid direction `{dir_str}` in param type `{raw}`")),
        };

        let (target, arena) = match rest.split_once('@') {
            Some((t, a)) => {
                if a.is_empty() || !a.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                    return Err(format!("invalid arena annotation `@{a}` in param type `{raw}`"));
                }
                (t, Some(a.to_string()))
            }
            None => (rest, None),
        };

        if target == "state" {
            return Ok(ParamType::State { dir, arena });
        }

        if let Some(dt_str) = target.strip_prefix("buffer<").and_then(|r| r.strip_suffix('>')) {
            let dtype = dt_str.parse::<DType>().map_err(|e| format!("{e} in param type `{raw}`"))?;
            return Ok(ParamType::Buf { dir, dtype, arena });
        }

        Err(format!("invalid param type `{raw}`"))
    }
}

impl Serialize for ParamType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ParamType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for ParamType {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("ParamType")
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "pattern": "^(i32|u32|i64|u64|f32|u8|i8|bytes<[1-9][0-9]*>|(in|out|inout) (buffer<(bf16|f16|f32|fp8e4m3|fp8e5m2|fp8e8m0|fp4e2m1|i4|u4|i8|u8|i32|u32|i64|u64)>|state)(@[A-Za-z0-9_-]+)?)$",
            "description": "Typed parameter: scalar (`i32`|`u32`|`i64`|`u64`|`f32`|`u8`|`i8`), `bytes<N>`, or `(in|out|inout) (buffer<dtype>|state)[@arena_or_tier]`"
        })
    }
}

/// Op-private scratch buffer declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScratchSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arena: Option<String>,
    pub dtype: DType,
    pub shape: Vec<Dim>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<u64>,
}

/// Inclusive var range guard selecting a launch implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct When {
    pub var: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<u64>,
}

impl When {
    pub fn holds(&self, value: u64) -> bool {
        self.min.is_none_or(|lo| value >= lo) && self.max.is_none_or(|hi| value <= hi)
    }
}

/// Pinned cuBLASLt algorithm configuration for `extern:cublaslt_*` launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GemmAlgo {
    pub id: i32,
    pub tile: u32,
    pub stages: u32,
    pub split_k: i32,
    pub reduction: u32,
    pub swizzle: u32,
    pub custom: u32,
    pub inner_shape: u16,
    pub cluster_shape: u16,
}

/// Optional 128-byte TMA descriptor packed into a `bytes<n>` param (Hopper/Blackwell targets).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TensorMapSpec {
    pub param: usize,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub box_shape: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strides: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swizzle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interleave: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_promotion: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oob_fill: Option<String>,
}

/// Source of a single field inside a [`Pack`] image.
#[derive(Debug, Clone, PartialEq)]
pub enum PackFieldSrc {
    Param(usize),
    Scratch(String),
    Var(String),
    Calib(String),
    Constant(String),
    Expr(Expr),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    U8(u8),
    I8(i8),
    TensorMap(TensorMapSpec),
}

/// One field of a `bytes<n>` `pack` argument, strictly fail-closed on unknown fields.
#[derive(Debug, Clone, PartialEq)]
pub struct PackField {
    pub at: u32,
    pub width: Option<u32>,
    pub src: PackFieldSrc,
}

impl PackField {
    /// Context-free natural field byte width (`None` for `Param`, whose width comes from `ParamType`).
    ///
    /// Note: For `Calib`, `Constant`, `Var`, and `Expr` fields that may require 64-bit width,
    /// prefer [`PackField::resolve_width`] (or [`crate::PackPlan::from_pack_with_manifest`]).
    pub fn natural_width(&self) -> Option<u32> {
        self.width.or(match &self.src {
            PackFieldSrc::Param(_) => None,
            PackFieldSrc::Scratch(_) | PackFieldSrc::I64(_) | PackFieldSrc::U64(_) => Some(8),
            PackFieldSrc::I32(_)
            | PackFieldSrc::U32(_)
            | PackFieldSrc::F32(_)
            | PackFieldSrc::Var(_)
            | PackFieldSrc::Calib(_)
            | PackFieldSrc::Constant(_)
            | PackFieldSrc::Expr(_) => Some(4),
            PackFieldSrc::U8(_) | PackFieldSrc::I8(_) => Some(1),
            PackFieldSrc::TensorMap(_) => Some(128),
        })
    }

    /// Resolves and validates this field's byte width strictly in `{1, 4, 8}` using manifest
    /// types/ranges and `op_params`.
    ///
    /// - Pointer `Param` (`buffer<...>` / `state`) and `Scratch` strictly require width `8`.
    /// - `Calib` defaults to `spec.dtype.bytes()` (`8` for `u64`/`i64`, `4` for `u32`/`i32`/`f32`).
    /// - `Constant` defaults to `8` when `> u32::MAX` or `< i32::MIN` (or `> i32::MAX` for negative-signed).
    /// - `Var` defaults to `8` when `vspec.max > u32::MAX`.
    /// - `Expr` defaults to `8` when its upper bound under `env_max` exceeds `u32::MAX`.
    /// - Any explicit `width` outside `{1, 4, 8}` or narrower than required is rejected.
    pub fn resolve_width(
        &self,
        manifest: &Manifest,
        op_params: &[ParamType],
        env_max: &crate::expr::EvalEnv<'_>,
    ) -> Result<u32, String> {
        let check_w = |w: u32| -> Result<(), String> {
            if matches!(w, 1 | 4 | 8) {
                Ok(())
            } else {
                Err(format!("pack field at offset {} has unsupported width {w} (must be 1, 4, or 8)", self.at))
            }
        };

        match &self.src {
            PackFieldSrc::Param(idx) => {
                let p = op_params.get(*idx).ok_or_else(|| {
                    format!(
                        "pack field at offset {} references out-of-range param {idx} (op has {} params)",
                        self.at,
                        op_params.len()
                    )
                })?;
                match p {
                    ParamType::Buf { .. } | ParamType::State { .. } => {
                        if let Some(w) = self.width {
                            if w != 8 {
                                return Err(format!(
                                    "pack field at offset {} references pointer param {idx}, which strictly requires width 8 (found {w})",
                                    self.at
                                ));
                            }
                        }
                        Ok(8)
                    }
                    ParamType::Scalar(st) => {
                        let min_w = st.bytes() as u32;
                        let w = self.width.unwrap_or(min_w);
                        check_w(w)?;
                        if *st == ScalarType::F32 && w != 4 {
                            return Err(format!(
                                "pack field at offset {} references f32 param {idx}, which requires width 4 (found {w})",
                                self.at
                            ));
                        }
                        if w < min_w {
                            return Err(format!(
                                "pack field at offset {} width {w} is too narrow for `{st}` param {idx} ({min_w} bytes)",
                                self.at
                            ));
                        }
                        Ok(w)
                    }
                    ParamType::Bytes(_) => {
                        Err(format!("pack field at offset {} cannot reference `bytes<N>` param {idx}", self.at))
                    }
                }
            }
            PackFieldSrc::Scratch(_) => {
                if let Some(w) = self.width {
                    if w != 8 {
                        return Err(format!(
                            "pack field at offset {} references scratch pointer, which strictly requires width 8 (found {w})",
                            self.at
                        ));
                    }
                }
                Ok(8)
            }
            PackFieldSrc::Calib(c) => {
                let cspec = manifest
                    .calib
                    .get(c)
                    .ok_or_else(|| format!("pack field at offset {} references unknown calib `{c}`", self.at))?;
                let nat = cspec.dtype.bytes();
                let w = self.width.unwrap_or(nat);
                check_w(w)?;
                if cspec.dtype == CalibDType::F32 && w != 4 {
                    return Err(format!(
                        "pack field at offset {} references f32 calib `{c}`, which requires width 4 (found {w})",
                        self.at
                    ));
                }
                if w < nat {
                    return Err(format!(
                        "pack field at offset {} width {w} is too narrow for calib `{c}` (`{}`, requires {nat} bytes)",
                        self.at, cspec.dtype
                    ));
                }
                Ok(w)
            }
            PackFieldSrc::Constant(c) => {
                let val = manifest
                    .constants
                    .get(c)
                    .ok_or_else(|| format!("pack field at offset {} references unknown constant `{c}`", self.at))?;
                if matches!(val, ConstValue::Float(_)) {
                    let w = self.width.unwrap_or(4);
                    if w != 4 {
                        return Err(format!(
                            "pack field at offset {} references float constant `{c}`, which requires width 4 (found {w})",
                            self.at
                        ));
                    }
                    return Ok(4);
                }
                if let Some(uv) = val.as_u64() {
                    let nat = if uv > u32::MAX as u64 { 8 } else { 4 };
                    let w = self.width.unwrap_or(nat);
                    check_w(w)?;
                    if (w == 1 && uv > u8::MAX as u64) || (w == 4 && uv > u32::MAX as u64) {
                        return Err(format!(
                            "pack field at offset {} width {w} is too narrow for constant `{c}` ({uv})",
                            self.at
                        ));
                    }
                    Ok(w)
                } else if let Some(iv) = val.as_i64() {
                    let nat = if iv < i32::MIN as i64 || iv > i32::MAX as i64 { 8 } else { 4 };
                    let w = self.width.unwrap_or(nat);
                    check_w(w)?;
                    if (w == 1 && (iv < i8::MIN as i64 || iv > i8::MAX as i64))
                        || (w == 4 && (iv < i32::MIN as i64 || iv > i32::MAX as i64))
                    {
                        return Err(format!(
                            "pack field at offset {} width {w} is too narrow for constant `{c}` ({iv})",
                            self.at
                        ));
                    }
                    Ok(w)
                } else {
                    Err(format!("pack field at offset {} constant `{c}` has unsupported numeric value", self.at))
                }
            }
            PackFieldSrc::Var(v) => {
                let vspec = manifest
                    .vars
                    .get(v)
                    .ok_or_else(|| format!("pack field at offset {} references unknown var `{v}`", self.at))?;
                let nat = if vspec.max > u32::MAX as u64 { 8 } else { 4 };
                let w = self.width.unwrap_or(nat);
                check_w(w)?;
                if (w == 1 && vspec.max > u8::MAX as u64) || (w == 4 && vspec.max > u32::MAX as u64) {
                    return Err(format!(
                        "pack field at offset {} width {w} is too narrow for var `{v}` (max {})",
                        self.at, vspec.max
                    ));
                }
                Ok(w)
            }
            PackFieldSrc::Expr(e) => {
                let max_v = e
                    .eval(env_max)
                    .map_err(|err| format!("pack field at offset {} expr upper-bound error: {err}", self.at))?;
                let nat = if max_v > u32::MAX as u64 { 8 } else { 4 };
                let w = self.width.unwrap_or(nat);
                check_w(w)?;
                if (w == 1 && max_v > u8::MAX as u64) || (w == 4 && max_v > u32::MAX as u64) {
                    return Err(format!(
                        "pack field at offset {} width {w} is too narrow for expr upper bound {max_v}",
                        self.at
                    ));
                }
                Ok(w)
            }
            PackFieldSrc::I64(_) | PackFieldSrc::U64(_) => {
                let w = self.width.unwrap_or(8);
                if w != 8 {
                    return Err(format!(
                        "pack field at offset {} 64-bit literal requires width 8 (found {w})",
                        self.at
                    ));
                }
                Ok(8)
            }
            PackFieldSrc::I32(_) | PackFieldSrc::U32(_) => {
                let w = self.width.unwrap_or(4);
                check_w(w)?;
                if w < 4 {
                    return Err(format!(
                        "pack field at offset {} 32-bit literal requires width >= 4 (found {w})",
                        self.at
                    ));
                }
                Ok(w)
            }
            PackFieldSrc::F32(_) => {
                let w = self.width.unwrap_or(4);
                if w != 4 {
                    return Err(format!("pack field at offset {} f32 literal requires width 4 (found {w})", self.at));
                }
                Ok(4)
            }
            PackFieldSrc::U8(_) | PackFieldSrc::I8(_) => {
                let w = self.width.unwrap_or(1);
                check_w(w)?;
                Ok(w)
            }
            PackFieldSrc::TensorMap(_) => {
                Err(format!("pack field at offset {} uses unsupported `tensormap` source", self.at))
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPackField {
    at: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    param: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scratch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    var: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calib: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    constant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expr: Option<Expr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    i32: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    u32: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    i64: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    u64: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    f32: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    u8: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    i8: Option<i8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tensormap: Option<TensorMapSpec>,
}

impl Serialize for PackField {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut raw = RawPackField {
            at: self.at,
            width: self.width,
            param: None,
            scratch: None,
            var: None,
            calib: None,
            constant: None,
            expr: None,
            i32: None,
            u32: None,
            i64: None,
            u64: None,
            f32: None,
            u8: None,
            i8: None,
            tensormap: None,
        };
        match &self.src {
            PackFieldSrc::Param(v) => raw.param = Some(*v),
            PackFieldSrc::Scratch(v) => raw.scratch = Some(v.clone()),
            PackFieldSrc::Var(v) => raw.var = Some(v.clone()),
            PackFieldSrc::Calib(v) => raw.calib = Some(v.clone()),
            PackFieldSrc::Constant(v) => raw.constant = Some(v.clone()),
            PackFieldSrc::Expr(v) => raw.expr = Some(v.clone()),
            PackFieldSrc::I32(v) => raw.i32 = Some(*v),
            PackFieldSrc::U32(v) => raw.u32 = Some(*v),
            PackFieldSrc::I64(v) => raw.i64 = Some(*v),
            PackFieldSrc::U64(v) => raw.u64 = Some(*v),
            PackFieldSrc::F32(v) => raw.f32 = Some(*v),
            PackFieldSrc::U8(v) => raw.u8 = Some(*v),
            PackFieldSrc::I8(v) => raw.i8 = Some(*v),
            PackFieldSrc::TensorMap(v) => raw.tensormap = Some(v.clone()),
        }
        raw.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PackField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawPackField::deserialize(deserializer)?;
        let mut candidates: Vec<PackFieldSrc> = Vec::with_capacity(1);
        if let Some(v) = raw.param {
            candidates.push(PackFieldSrc::Param(v));
        }
        if let Some(v) = raw.scratch {
            candidates.push(PackFieldSrc::Scratch(v));
        }
        if let Some(v) = raw.var {
            candidates.push(PackFieldSrc::Var(v));
        }
        if let Some(v) = raw.calib {
            candidates.push(PackFieldSrc::Calib(v));
        }
        if let Some(v) = raw.constant {
            candidates.push(PackFieldSrc::Constant(v));
        }
        if let Some(v) = raw.expr {
            candidates.push(PackFieldSrc::Expr(v));
        }
        if let Some(v) = raw.i32 {
            candidates.push(PackFieldSrc::I32(v));
        }
        if let Some(v) = raw.u32 {
            candidates.push(PackFieldSrc::U32(v));
        }
        if let Some(v) = raw.i64 {
            candidates.push(PackFieldSrc::I64(v));
        }
        if let Some(v) = raw.u64 {
            candidates.push(PackFieldSrc::U64(v));
        }
        if let Some(v) = raw.f32 {
            candidates.push(PackFieldSrc::F32(v));
        }
        if let Some(v) = raw.u8 {
            candidates.push(PackFieldSrc::U8(v));
        }
        if let Some(v) = raw.i8 {
            candidates.push(PackFieldSrc::I8(v));
        }
        if let Some(v) = raw.tensormap {
            candidates.push(PackFieldSrc::TensorMap(v));
        }

        if candidates.len() != 1 {
            return Err(serde::de::Error::custom(format!(
                "pack field at offset {} must specify exactly one value source (found {})",
                raw.at,
                candidates.len()
            )));
        }

        Ok(PackField { at: raw.at, width: raw.width, src: candidates.pop().expect("checked len == 1") })
    }
}

impl JsonSchema for PackField {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("PackField")
    }

    fn json_schema(gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let at_schema = gen.subschema_for::<u32>();
        let width_schema = gen.subschema_for::<Option<u32>>();
        let variant = |key: &str, val_schema: schemars::Schema| -> serde_json::Value {
            serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["at", key],
                "properties": {
                    "at": at_schema,
                    "width": width_schema,
                    key: val_schema,
                }
            })
        };
        let variants = vec![
            variant("param", gen.subschema_for::<usize>()),
            variant("scratch", gen.subschema_for::<String>()),
            variant("var", gen.subschema_for::<String>()),
            variant("calib", gen.subschema_for::<String>()),
            variant("constant", gen.subschema_for::<String>()),
            variant("expr", gen.subschema_for::<Expr>()),
            variant("i32", gen.subschema_for::<i32>()),
            variant("u32", gen.subschema_for::<u32>()),
            variant("i64", gen.subschema_for::<i64>()),
            variant("u64", gen.subschema_for::<u64>()),
            variant("f32", gen.subschema_for::<f32>()),
            variant("u8", gen.subschema_for::<u8>()),
            variant("i8", gen.subschema_for::<i8>()),
            variant("tensormap", gen.subschema_for::<TensorMapSpec>()),
        ];
        schemars::json_schema!({
            "description": "One field of a `bytes<n>` `pack` argument specifying `at`, optional `width`, and strictly one of the 14 value sources.",
            "oneOf": variants
        })
    }
}

/// Struct-packing blueprint for a `bytes<n>` argument (shared by GPU `.cubin` and CPU `cpu_cabi`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Pack {
    pub size: u32,
    pub fields: Vec<PackField>,
}

/// Launch-level argument wiring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum LaunchArg {
    Param { param: usize },
    Scratch { scratch: String },
    Var { var: String },
    Calib { calib: String },
    Constant { constant: String },
    Expr { expr: Expr },
    I32 { i32: i32 },
    U32 { u32: u32 },
    I64 { i64: i64 },
    U64 { u64: u64 },
    F32 { f32: f32 },
    U8 { u8: u8 },
    I8 { i8: i8 },
    Pack { pack: Pack },
}

/// Launch of a compiled module symbol (GPU `.cubin`/`.hsaco`/`.metallib` or CPU `cpu_cabi`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleLaunch {
    pub module: String,
    pub entry: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Vec<ParamType>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<[Expr; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_mem: Option<Expr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<When>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<LaunchArg>>,
}

/// Launch of a runtime built-in (`memop:*` or `extern:*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuiltinLaunch {
    pub entry: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Vec<ParamType>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<When>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algo: Option<GemmAlgo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<LaunchArg>>,
}

/// One launch inside `op.impl.launches`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Launch {
    Module(ModuleLaunch),
    Builtin(BuiltinLaunch),
}

impl Launch {
    pub fn entry(&self) -> &str {
        match self {
            Launch::Module(m) => &m.entry,
            Launch::Builtin(b) => &b.entry,
        }
    }

    pub fn module(&self) -> Option<&str> {
        match self {
            Launch::Module(m) => Some(&m.module),
            Launch::Builtin(_) => None,
        }
    }

    pub fn is_memop(&self) -> bool {
        matches!(self, Launch::Builtin(b) if b.entry.starts_with("memop:"))
    }

    pub fn is_extern(&self) -> bool {
        matches!(self, Launch::Builtin(b) if b.entry.starts_with("extern:"))
    }

    pub fn params_of<'a>(&'a self, op: &'a OpSpec) -> &'a [ParamType] {
        let own = match self {
            Launch::Module(m) => &m.params,
            Launch::Builtin(b) => &b.params,
        };
        own.as_deref().unwrap_or(&op.params)
    }

    pub fn when(&self) -> Option<&When> {
        match self {
            Launch::Module(m) => m.when.as_ref(),
            Launch::Builtin(b) => b.when.as_ref(),
        }
    }

    pub fn args(&self) -> Option<&[LaunchArg]> {
        match self {
            Launch::Module(m) => m.args.as_deref(),
            Launch::Builtin(b) => b.args.as_deref(),
        }
    }
}

/// Implementation block of an operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OpImpl {
    pub launches: Vec<Launch>,
}

/// Typed operator declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OpSpec {
    pub params: Vec<ParamType>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scratch: BTreeMap<String, ScratchSpec>,
    #[serde(rename = "impl")]
    pub implementation: OpImpl,
}

// ---------------------------------------------------------------------------
// 7. Workers (Out-of-Graph Resident Async Coprocessors)
// ---------------------------------------------------------------------------

/// Coprocessor hardware class of a resident worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkerDevice {
    Cpu,
    Dma,
    Nvme,
}

impl fmt::Display for WorkerDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            WorkerDevice::Cpu => "cpu",
            WorkerDevice::Dma => "dma",
            WorkerDevice::Nvme => "nvme",
        })
    }
}

/// Doorbell polling mode for `worker.watch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WatchMode {
    NonzeroU64,
    NonzeroU32,
    MonotonicU32,
    MonotonicU64,
}

impl WatchMode {
    /// Expected mailbox buffer dtype for this watch mode.
    pub const fn expected_dtype(self) -> DType {
        match self {
            WatchMode::NonzeroU64 | WatchMode::MonotonicU64 => DType::U64,
            WatchMode::NonzeroU32 | WatchMode::MonotonicU32 => DType::U32,
        }
    }
}

/// Doorbell watch specification for a resident worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerWatch {
    pub buf: String,
    pub mode: WatchMode,
    #[serde(default, skip_serializing_if = "is_false")]
    pub clear_on_ack: bool,
}

/// Completion signaling mode for `worker.signal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SignalMode {
    StoreReleaseU64,
    StoreReleaseU32,
    StreamWriteU32,
    StreamWriteU64,
}

impl SignalMode {
    /// Expected mailbox buffer dtype for this signal mode.
    pub const fn expected_dtype(self) -> DType {
        match self {
            SignalMode::StoreReleaseU64 | SignalMode::StreamWriteU64 => DType::U64,
            SignalMode::StoreReleaseU32 | SignalMode::StreamWriteU32 => DType::U32,
        }
    }
}

/// Symbolic completion signal payload referencing the triggering doorbell value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SignalSpecialValue {
    WatchSeq,
    WatchValue,
}

/// Completion signal value written by a worker (`1`, `"watch_seq"`, `"watch_value"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum SignalValue {
    Const(u64),
    Special(SignalSpecialValue),
}

/// Completion signal specification for a resident worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerSignal {
    pub buf: String,
    pub mode: SignalMode,
    pub value: SignalValue,
}

/// Argument passed to a worker op (`CallArg` or `{"watch_value": true}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum WorkerArg {
    WatchValue { watch_value: bool },
    Call(CallArg),
}

/// Resident out-of-graph asynchronous worker declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerSpec {
    pub device: WorkerDevice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numa: Option<NumaPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<Expr>,
    /// Optional per-worker thread scratch buffer size in bytes (`4096 <= scratch_bytes <= 64 MiB`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratch_bytes: Option<Expr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_budget: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<u32>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub cancelable: bool,
    pub watch: WorkerWatch,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub op: String,
    pub args: Vec<WorkerArg>,
    pub signal: WorkerSignal,
}

// ---------------------------------------------------------------------------
// 8. Programs & Calls
// ---------------------------------------------------------------------------

/// Literal `"var"` marker for variable-length per-sequence token counts (prefill chunks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum VarTokensMarker {
    #[serde(rename = "var")]
    Var,
}

/// Per-sequence token count accepted by a serving `step` program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum TokensPerSeq {
    /// Fixed tokens per sequence (`1` for plain decode, `K > 1` for fused speculative decode).
    Fixed(u64),
    /// Variable tokens per sequence (`"var"` for chunked prefill).
    Var(VarTokensMarker),
}

impl TokensPerSeq {
    pub const fn var() -> Self {
        TokensPerSeq::Var(VarTokensMarker::Var)
    }

    pub const fn is_var(self) -> bool {
        matches!(self, TokensPerSeq::Var(_))
    }

    pub const fn fixed(self) -> Option<u64> {
        match self {
            TokensPerSeq::Fixed(n) => Some(n),
            TokensPerSeq::Var(_) => None,
        }
    }
}

/// Step shape for serving-callable forward programs (`prefill` / `decode` / `spec_decode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepSpec {
    pub max_seqs: u64,
    pub tokens_per_seq: TokensPerSeq,
}

/// Call-site argument in a program call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum CallArg {
    Buf {
        buf: String,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        offset: u64,
    },
    State {
        state: String,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        offset: u64,
    },
    Var {
        var: String,
    },
    Calib {
        calib: String,
    },
    Constant {
        constant: String,
    },
    Expr {
        expr: Expr,
    },
    I32 {
        i32: i32,
    },
    U32 {
        u32: u32,
    },
    I64 {
        i64: i64,
    },
    U64 {
        u64: u64,
    },
    F32 {
        f32: f32,
    },
    U8 {
        u8: u8,
    },
    I8 {
        i8: i8,
    },
}

/// One sequential operator call inside a [`ProgramSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Call {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub op: String,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub lane: u8,
    /// 0-based indices of strictly earlier calls in the same program (`idx < current_call_index`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<usize>,
    /// `update_node` vars whose change triggers `cuGraphExecKernelNodeSetParams_v2` on this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub update_on: Vec<String>,
    /// Resident worker armed/triggered by this doorbell publish call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triggers_worker: Option<String>,
    /// Mailbox completion signals bypassed directly by this call when worker work is empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bypass_signals: Vec<String>,
    /// When `true` inside an `init: true` program, skips this call during sequence resets
    /// whenever `preserve_expert_cache == true`. Valid only inside `init: true` programs.
    #[serde(default, skip_serializing_if = "is_false")]
    pub preserve_on_reset: bool,
    pub args: Vec<CallArg>,
}

/// Semantic role of an auxiliary (non-`derive`/`init`/`step`) program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProgramRole {
    Draft,
    EncodeVision,
}

impl ProgramRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            ProgramRole::Draft => "draft",
            ProgramRole::EncodeVision => "encode_vision",
        }
    }
}

impl fmt::Display for ProgramRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Flat call program (`derive`, `init`, `step`, or auxiliary non-serving program).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProgramSpec {
    #[serde(default, skip_serializing_if = "is_false")]
    pub derive: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub init: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<StepSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<ProgramRole>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub graph: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_workers: Vec<String>,
    /// Elastic `vram_vmm` states borrowed transiently for this program and shrunk back to 0 afterwards.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transient_vmm_states: Vec<String>,
    pub calls: Vec<Call>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}
