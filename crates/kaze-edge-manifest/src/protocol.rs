//! Typestate verification (`Verified`) and serving contract projection (`Protocol`).
//!
//! Parse, don't validate:
//! - [`Verified`] can only be constructed by [`crate::verify`] (or [`Verified::from_json_str`] /
//!   [`Verified::from_file`]). Once constructed, Rules 1–7 hold by type; call
//!   [`crate::verify_artifacts`] or [`crate::verify_artifacts_with_options`] for Rule 8
//!   (binary SHA-256 and storage alignment).
//! - [`Protocol::check`] projects a read-only serving contract off `&Verified` so `kaze-edge-exec`,
//!   `kaze-edge-pool`, `kaze-edge-cli`, and `kaze-edge-serve` never hardcode buffer, program,
//!   state, calib, or variable names.

use crate::expr::{ConstValue, Dim, EvalEnv, Expr};
use crate::layout::build_eval_maps;
use crate::machine::{validate_calib_value, MachineConfig};
use crate::types::*;
use crate::VerifyReport;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Deref;
use std::path::Path;
use thiserror::Error;

/// A manifest that has passed all pure-CPU Fail-Closed static verification rules (Rules 1–7).
#[derive(Debug, Clone, PartialEq)]
pub struct Verified {
    manifest: Manifest,
}

impl Verified {
    /// Internal constructor used only by [`crate::verify`].
    pub(crate) fn new_unchecked(manifest: Manifest) -> Self {
        Self { manifest }
    }

    /// Parses and verifies a manifest JSON string in one fail-closed step.
    pub fn from_json_str(input: &str, machine: Option<&MachineConfig>) -> Result<Self, VerifiedLoadError> {
        let manifest = Manifest::from_json_str(input)?;
        Ok(crate::verify(&manifest, machine)?)
    }

    /// Reads, parses, and verifies a manifest JSON file in one fail-closed step.
    pub fn from_file(path: &Path, machine: Option<&MachineConfig>) -> Result<Self, VerifiedLoadError> {
        let manifest = Manifest::from_file(path)?;
        Ok(crate::verify(&manifest, machine)?)
    }

    /// Borrows the underlying verified [`Manifest`].
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Consumes this handle, returning the verified [`Manifest`].
    pub fn into_inner(self) -> Manifest {
        self.manifest
    }
}

impl Deref for Verified {
    type Target = Manifest;

    fn deref(&self) -> &Self::Target {
        &self.manifest
    }
}

/// Combined parse + static verify error for [`Verified::from_json_str`] / [`Verified::from_file`].
#[derive(Debug, Error)]
pub enum VerifiedLoadError {
    #[error(transparent)]
    Parse(#[from] crate::ManifestError),
    #[error("manifest verification failed:\n{0}")]
    Verify(#[from] VerifyReport),
}

/// Errors reported when checking whether a [`Verified`] manifest forms a valid serving [`Protocol`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub struct ProtocolError {
    pub errors: Vec<String>,
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, err) in self.errors.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "protocol: {err}")?;
        }
        Ok(())
    }
}

/// Dynamic variable bound projected into [`Protocol`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarBound {
    pub name: String,
    pub max: u64,
    pub graph_mode: GraphMode,
    pub buckets: Vec<u64>,
}

impl VarBound {
    /// Snaps `value` to the smallest bucket `>= value` (or clamps to `[1, max]`).
    pub fn snap(&self, value: u64) -> u64 {
        let max = self.max.max(1);
        let clamped = value.clamp(1, max);
        if self.buckets.is_empty() {
            return clamped;
        }
        self.buckets.iter().copied().filter(|&b| b >= clamped).min().map_or(max, |b| b.min(max))
    }

    /// Snaps `value` according to `graph_mode` and whether the target program runs in graph mode:
    /// - `GraphMode::UpdateNode` with non-empty `buckets`: always snaps via [`Self::snap`].
    /// - `GraphMode::Bucket` with non-empty `buckets`: snaps when `for_graph` is `true`.
    /// - Otherwise clamps to `[1, max]`.
    pub fn snap_for_mode(&self, value: u64, for_graph: bool) -> u64 {
        let should_snap = !self.buckets.is_empty()
            && (self.graph_mode == GraphMode::UpdateNode || (for_graph && self.graph_mode == GraphMode::Bucket));
        if should_snap {
            self.snap(value)
        } else {
            value.clamp(1, self.max.max(1))
        }
    }
}

/// Logical row layout of the `Fill::Logits` output buffer projected into [`Protocol`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogitsLayout {
    /// Single logits row (`[vocab]` or `[1, vocab]`).
    SingleRow,
    /// One last-token logits row per active sequence (`[num_seqs, vocab]`).
    PerSeqLastToken,
    /// One logits row per query token (`[total_tokens, vocab]`).
    PerToken,
}

impl LogitsLayout {
    /// Resolve a matrix row axis for both projected fills and explicit buffer overrides.
    /// A declared role takes precedence when batch and token capacities coincide.
    pub fn from_row_dimension(manifest: &Manifest, rows: &Dim, capacity: u64) -> Self {
        if capacity == 1 {
            return Self::SingleRow;
        }
        if let Dim::Ident(id) = rows {
            match manifest.vars.get(id).and_then(|var| var.role) {
                Some(VarRole::TotalTokens) => return Self::PerToken,
                Some(VarRole::NumSeqs) => return Self::PerSeqLastToken,
                _ => {}
            }
        }
        if manifest.vars.values().any(|v| v.role == Some(VarRole::NumSeqs) && v.max == capacity) {
            Self::PerSeqLastToken
        } else {
            Self::PerToken
        }
    }
}

/// Full static + calibration-resolved geometry of a persistent state projected into [`Protocol`].
///
/// Allows `kaze-edge-pool`, `kaze-edge-serve`, and `kaze-edge-cli` to read arena tiers, VMM chunk
/// sizes, token/sequence byte footprints, resolved page/sequence bounds, pre-resolved byte
/// bounds (`min_bytes_resolved`, `initial_bytes_resolved`, `max_reserved_bytes_resolved`),
/// device placement, and spill/anchor configuration strictly from [`Protocol`] without re-scanning
/// `manifest.states`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateInfo {
    pub name: String,
    pub kind: StateKind,
    /// Optional element dtype declared on the state (used by `span_replay` to select float vs exact grading).
    pub dtype: Option<DType>,
    pub arena: String,
    pub arena_tier: ArenaTier,
    /// GPU device index of this state's arena (`0` by default).
    pub device: u32,
    /// Whether this state's arena opts into UMA folding.
    pub uma_fold: bool,
    /// Chunk granularity in MiB when `arena_tier == ArenaTier::VramVmm`.
    pub vmm_chunk_mib: Option<u64>,
    pub bytes_per_token: Option<u64>,
    pub page_tokens: Option<u64>,
    pub min_pages_resolved: Option<u64>,
    pub initial_pages_resolved: Option<u64>,
    pub max_pages_resolved: Option<u64>,
    pub backing_pages_resolved: Option<u64>,
    pub bytes_per_seq: Option<u64>,
    pub initial_seqs_resolved: Option<u64>,
    pub max_seqs_resolved: Option<u64>,
    pub min_bytes: Option<u64>,
    pub max_bytes_resolved: Option<u64>,
    /// Pre-resolved minimum physical byte floor across `PagedTokens`, `PerSeq`, and `BytePool`.
    pub min_bytes_resolved: u64,
    /// Pre-resolved initial physical byte footprint at startup across all state kinds.
    pub initial_bytes_resolved: u64,
    /// Pre-resolved maximum virtual address reservation ceiling in bytes (`None` = unbounded VMM).
    pub max_reserved_bytes_resolved: Option<u64>,
    pub shrink_tail_first: bool,
    pub backing_arena: Option<String>,
    pub spill_arena: Option<String>,
    pub spill_policy: Option<SpillPolicy>,
    pub anchor_tokens: Vec<String>,
}

impl StateInfo {
    /// Returns `true` if this state resides in an elastic `vram_vmm` arena.
    pub const fn is_elastic(&self) -> bool {
        matches!(self.arena_tier, ArenaTier::VramVmm)
    }

    /// Returns `bytes_per_token * page_tokens` for `PagedTokens` states (checked).
    pub fn page_bytes(&self) -> Option<u64> {
        self.bytes_per_token.zip(self.page_tokens).and_then(|(b, p)| b.checked_mul(p))
    }

    /// Returns `vmm_chunk_mib * 1 MiB` for `vram_vmm` states (checked).
    pub fn vmm_chunk_bytes(&self) -> Option<u64> {
        self.vmm_chunk_mib.and_then(|m| m.checked_mul(1024 * 1024))
    }
}

/// Buffer carrying a serving-protocol [`Fill`] role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilledBuffer {
    pub name: String,
    pub fill: Fill,
    pub dtype: DType,
    pub arena: String,
    pub shape: Vec<Dim>,
    /// Leading/feature width (`2` for `[2]` offload_policy, `W` for `[W, total_tokens]` position,
    /// `N` for `[N]` / `[total_tokens, N]` ngram_ids, `vocab` for `[vocab]` / `[rows, vocab]` logits, `1` for 1D vectors).
    pub width: u64,
    /// For `Fill::StateCapacity`, the referenced state name.
    pub capacity_of: Option<String>,
}

/// Paged KV page table or per-seq recurrent line table discovered via `domain.index_into`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexTable {
    pub name: String,
    pub state: String,
    pub dtype: DType,
    pub stride: u64,
    pub shape: Vec<Dim>,
}

/// Serving-callable forward program projected from `programs.<name>.step`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardProgram {
    pub name: String,
    pub max_seqs: u64,
    pub tokens_per_seq: TokensPerSeq,
    pub graph: bool,
    pub active_workers: Vec<String>,
    pub emits_tokens: bool,
    pub emits_count: bool,
    pub emits_logits: bool,
}

/// Read-only serving protocol derived purely from a [`Verified`] manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Protocol {
    pub model: String,
    pub chat: Option<ChatConfig>,
    pub moe: Option<MoeConfig>,
    pub total_tokens: Option<VarBound>,
    pub num_seqs: Option<VarBound>,
    pub max_context: Option<VarBound>,
    pub num_media: Option<VarBound>,
    pub media_tokens: Option<VarBound>,
    /// Semantic calibration constant names indexed by [`CalibRole`].
    pub calibs_by_role: BTreeMap<CalibRole, String>,
    pub derive_programs: Vec<String>,
    pub init_programs: Vec<String>,
    pub prefill: Option<ForwardProgram>,
    pub decode: Option<ForwardProgram>,
    /// Speculative decode programs (`tokens_per_seq = Fixed(k)` with `k > 1`), sorted ascending by `k`.
    pub spec_decode: Vec<ForwardProgram>,
    /// Auxiliary program declared with `role: "draft"`, if any.
    pub draft_program: Option<String>,
    /// Auxiliary program declared with `role: "encode_vision"`, if any.
    pub encode_vision_program: Option<String>,
    pub auxiliary_programs: Vec<String>,
    /// Deduplicated elastic `vram_vmm` states declared as transient across programs (e.g. `encode_vision`).
    pub transient_vmm_states: Vec<String>,
    /// Per-program transient `vram_vmm` state names keyed by program name.
    pub program_transient_vmm_states: BTreeMap<String, Vec<String>>,
    /// Distinct GPU device indices referenced by `vram_static` and `vram_vmm` arenas.
    pub devices: BTreeSet<u32>,
    /// Unique fill role -> buffer descriptor (excludes `StateCapacity`, stored in `state_capacities`).
    pub fills: BTreeMap<Fill, FilledBuffer>,
    /// `state_name -> state_capacity` input buffer descriptor.
    pub state_capacities: BTreeMap<String, FilledBuffer>,
    /// Carry buffers marked `preserve_on_reset: true` that survive per-sequence resets when
    /// `preserve_expert_cache == true`.
    pub preserved_carry_buffers: BTreeSet<String>,
    /// N-gram token window width derived from `Fill::NgramIds` buffer shape, if declared.
    pub ngram_width: Option<usize>,
    /// Inferred logical row layout of `Fill::Logits`, if declared.
    pub logits_layout: Option<LogitsLayout>,
    pub page_tables: Vec<IndexTable>,
    pub line_tables: Vec<IndexTable>,
    /// All declared cross-step persistent states mapped to their [`StateKind`].
    pub states: BTreeMap<String, StateKind>,
    /// Full static + calibration-resolved geometry for every declared persistent state.
    pub state_infos: BTreeMap<String, StateInfo>,
    /// Primary `paged_tokens` (KV) state name (prefers elastic `vram_vmm` or host-backed state).
    pub kv_state: Option<String>,
    /// Primary `per_seq` (recurrent) state name (prefers elastic `vram_vmm` or host-backed state).
    pub per_seq_state: Option<String>,
    /// Primary `byte_pool` (expert cache) state name (prefers elastic `vram_vmm` state).
    pub byte_pool_state: Option<String>,
    pub paged_states: Vec<String>,
    pub per_seq_states: Vec<String>,
    pub byte_pool_states: Vec<String>,
    pub has_device_sampling: bool,
    /// True when all 5 device sampling fills accept per-sequence (`> 1`) vectors for batched decode.
    pub per_seq_sampling: bool,
}

impl Protocol {
    /// Checks and projects the serving protocol from a [`Verified`] manifest using default
    /// manifest calibration values. Pure CPU.
    pub fn check(verified: &Verified) -> Result<Self, ProtocolError> {
        Self::check_with_machine(verified, None)
    }

    /// Checks and projects the serving protocol from a [`Verified`] manifest with optional
    /// `machine.toml` calibration overrides. Pure CPU.
    pub fn check_with_machine(verified: &Verified, machine: Option<&MachineConfig>) -> Result<Self, ProtocolError> {
        let m = verified.manifest();
        let (_, calib_map) = match build_eval_maps(m, machine, false) {
            Ok(maps) => maps,
            Err(e) => {
                return Err(ProtocolError {
                    errors: vec![format!("failed to resolve machine calibration values: {e}")],
                });
            }
        };
        Self::check_with_calib(verified, &calib_map)
    }

    /// Checks and projects the serving protocol from a [`Verified`] manifest using an explicit
    /// resolved calibration map (e.g. `machine.resolve_calib(...)` with CLI overrides applied
    /// prior to protocol projection). Missing entries default to `manifest.calib[..].default`.
    pub fn check_with_calib(
        verified: &Verified,
        resolved_calib: &BTreeMap<String, ConstValue>,
    ) -> Result<Self, ProtocolError> {
        let m = verified.manifest();
        let mut errors = Vec::new();

        let var_roles = project_var_roles(m, &mut errors);
        let calibs_by_role = project_calib_roles(m, &mut errors);

        let vars_max: BTreeMap<String, u64> = m.vars.iter().map(|(k, v)| (k.clone(), v.max)).collect();
        let mut effective_calib: BTreeMap<String, ConstValue> = BTreeMap::new();
        for (cname, cspec) in &m.calib {
            let val = resolved_calib.get(cname).copied().unwrap_or(cspec.default);
            if let Err(err) = validate_calib_value(cname, val, cspec) {
                errors.push(format!("invalid calibration value for `{cname}`: {err}"));
            }
            effective_calib.insert(cname.clone(), val);
        }

        let eval_env = EvalEnv { constants: &m.constants, vars: &vars_max, calib: &effective_calib };
        let eval_dim = |d: &Dim| -> Option<u64> { d.eval(&eval_env).ok() };

        let projected_fills = project_fills_and_tables(m, &eval_dim, &mut errors);
        let projected_progs = project_programs(
            m,
            &projected_fills.fills,
            var_roles.total_tokens.as_ref(),
            var_roles.num_seqs.as_ref(),
            &mut errors,
        );
        let transient_state_set: BTreeSet<&str> =
            projected_progs.transient_vmm_states.iter().map(String::as_str).collect();
        let projected_states = project_states(
            m,
            &eval_env,
            &calibs_by_role,
            &effective_calib,
            var_roles.total_tokens.as_ref(),
            var_roles.num_seqs.as_ref(),
            &projected_fills.state_capacities,
            &transient_state_set,
            &mut errors,
        );
        let devices: BTreeSet<u32> = m.arenas.values().filter_map(Arena::device).collect();

        if !errors.is_empty() {
            return Err(ProtocolError { errors });
        }

        Ok(Protocol {
            model: m.model.clone(),
            chat: m.chat.clone(),
            moe: m.moe,
            total_tokens: var_roles.total_tokens,
            num_seqs: var_roles.num_seqs,
            max_context: var_roles.max_context,
            num_media: var_roles.num_media,
            media_tokens: var_roles.media_tokens,
            calibs_by_role,
            derive_programs: projected_progs.derive_programs,
            init_programs: projected_progs.init_programs,
            prefill: projected_progs.prefill,
            decode: projected_progs.decode,
            spec_decode: projected_progs.spec_decode,
            draft_program: projected_progs.draft_program,
            encode_vision_program: projected_progs.encode_vision_program,
            auxiliary_programs: projected_progs.auxiliary_programs,
            transient_vmm_states: projected_progs.transient_vmm_states,
            program_transient_vmm_states: projected_progs.program_transient_vmm_states,
            devices,
            fills: projected_fills.fills,
            state_capacities: projected_fills.state_capacities,
            preserved_carry_buffers: projected_fills.preserved_carry_buffers,
            ngram_width: projected_fills.ngram_width,
            logits_layout: projected_fills.logits_layout,
            page_tables: projected_fills.page_tables,
            line_tables: projected_fills.line_tables,
            states: projected_states.states,
            state_infos: projected_states.state_infos,
            kv_state: projected_states.kv_state,
            per_seq_state: projected_states.per_seq_state,
            byte_pool_state: projected_states.byte_pool_state,
            paged_states: projected_states.paged_states,
            per_seq_states: projected_states.per_seq_states,
            byte_pool_states: projected_states.byte_pool_states,
            has_device_sampling: projected_fills.has_device_sampling,
            per_seq_sampling: projected_fills.per_seq_sampling,
        })
    }

    /// Returns the projected [`StateInfo`] for `name`, if declared.
    pub fn state_info(&self, name: &str) -> Option<&StateInfo> {
        self.state_infos.get(name)
    }

    /// Returns the projected [`StateInfo`] for the primary KV (`paged_tokens`) state, if any.
    pub fn kv_state_info(&self) -> Option<&StateInfo> {
        self.kv_state.as_deref().and_then(|n| self.state_infos.get(n))
    }

    /// Returns the projected [`StateInfo`] for the primary recurrent (`per_seq`) state, if any.
    pub fn per_seq_state_info(&self) -> Option<&StateInfo> {
        self.per_seq_state.as_deref().and_then(|n| self.state_infos.get(n))
    }

    /// Returns the projected [`StateInfo`] for the primary `byte_pool` state, if any.
    pub fn byte_pool_state_info(&self) -> Option<&StateInfo> {
        self.byte_pool_state.as_deref().and_then(|n| self.state_infos.get(n))
    }

    /// Looks up a serving forward program (`prefill`, `decode`, or `spec_decode`) by name.
    pub fn forward_program(&self, name: &str) -> Option<&ForwardProgram> {
        self.prefill.iter().chain(self.decode.iter()).chain(self.spec_decode.iter()).find(|p| p.name == name)
    }

    /// Returns the declared `calib` name for `role`, if any.
    pub fn calib_name(&self, role: CalibRole) -> Option<&str> {
        self.calibs_by_role.get(&role).map(String::as_str)
    }

    /// Returns the serving forward program matching `(seqs, tokens_per_seq)`.
    pub fn forward_for(&self, seqs: u64, tokens_per_seq: u64) -> Option<&ForwardProgram> {
        if tokens_per_seq == 1 {
            return self.decode.as_ref().filter(|p| seqs <= p.max_seqs);
        }
        self.spec_decode.iter().find(|p| p.tokens_per_seq.fixed() == Some(tokens_per_seq) && seqs <= p.max_seqs)
    }

    /// Returns the widest speculative decode program (`max tokens_per_seq > 1`), if any.
    pub fn widest_spec_decode(&self) -> Option<&ForwardProgram> {
        self.spec_decode.last()
    }

    /// Returns any forward program (prefers `decode`, then `prefill`, then widest `spec_decode`).
    pub fn default_program(&self) -> Option<&str> {
        self.decode.as_ref().or(self.prefill.as_ref()).or_else(|| self.spec_decode.last()).map(|p| p.name.as_str())
    }

    /// Builds a var map for a step call without hardcoding variable names.
    /// Snaps BOTH `GraphMode::Bucket` and `GraphMode::UpdateNode` vars with configured `buckets`
    /// (unified graph-safe snapping; use [`Self::build_vars_for_program`] or
    /// [`Self::build_vars_with_mode`] for eager `graph: false` programs).
    pub fn build_vars(&self, total_tokens: u64, num_seqs: u64, max_context: u64) -> BTreeMap<String, u64> {
        self.build_vars_with_mode(total_tokens, num_seqs, max_context, true)
    }

    /// Builds a var map for a step call, controlling whether `GraphMode::Bucket` vars snap to
    /// declared buckets (`for_graph == true`) or stay at exact clamped values (`for_graph == false`).
    /// `GraphMode::UpdateNode` vars with configured `buckets` always snap in both modes.
    pub fn build_vars_with_mode(
        &self,
        total_tokens: u64,
        num_seqs: u64,
        max_context: u64,
        for_graph: bool,
    ) -> BTreeMap<String, u64> {
        let mut vars = BTreeMap::new();
        if let Some(tt) = &self.total_tokens {
            vars.insert(tt.name.clone(), tt.snap_for_mode(total_tokens, for_graph));
        }
        if let Some(ns) = &self.num_seqs {
            vars.insert(ns.name.clone(), ns.snap_for_mode(num_seqs, for_graph));
        }
        if let Some(mc) = &self.max_context {
            vars.insert(mc.name.clone(), mc.snap_for_mode(max_context, for_graph));
        }
        vars
    }

    /// Builds a var map tailored to serving forward program `prog_name` (snapping `Bucket` vars
    /// iff `prog_name` executes with `graph: true`).
    pub fn build_vars_for_program(
        &self,
        prog_name: &str,
        total_tokens: u64,
        num_seqs: u64,
        max_context: u64,
    ) -> BTreeMap<String, u64> {
        let for_graph = self.forward_program(prog_name).is_some_and(|p| p.graph);
        self.build_vars_with_mode(total_tokens, num_seqs, max_context, for_graph)
    }

    /// The forward program and per-call row limit for processing a single prompt.
    /// A fixed-width decode graph consumes exactly one input token on every invocation.
    pub fn prompt_forward(&self) -> Option<(&ForwardProgram, usize)> {
        if let Some(prefill) = self.prefill.as_ref() {
            let limit = self.total_tokens.as_ref().map_or(1, |bound| bound.max.max(1) as usize);
            Some((prefill, limit))
        } else {
            self.decode.as_ref().map(|decode| (decode, 1))
        }
    }

    /// Returns the name of the auxiliary program declared with `role: "encode_vision"`, if any.
    pub fn encode_vision_program(&self) -> Option<&str> {
        self.encode_vision_program.as_deref()
    }

    /// Returns the transient `vram_vmm` state names declared by `prog_name` (empty if none).
    pub fn transient_vmm_states_for(&self, prog_name: &str) -> &[String] {
        self.program_transient_vmm_states.get(prog_name).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Returns the filled buffer for `fill`, if declared.
    pub fn fill(&self, fill: Fill) -> Option<&FilledBuffer> {
        self.fills.get(&fill)
    }

    /// Formats a concise, human-readable protocol summary.
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if self.devices.len() > 1 {
            lines.push(format!("  devices      {:?}", self.devices));
        }
        if let Some(moe) = self.moe {
            lines.push(format!("  moe          experts={}, top_k={}", moe.num_experts_per_layer, moe.top_k));
        }
        if let Some(v) = &self.total_tokens {
            lines.push(format!("  total_tokens `{}` <= {} ({:?})", v.name, v.max, v.graph_mode));
        }
        if let Some(v) = &self.num_seqs {
            lines.push(format!("  num_seqs     `{}` <= {} ({:?})", v.name, v.max, v.graph_mode));
        }
        if let Some(v) = &self.max_context {
            let binfo = if v.buckets.is_empty() { String::new() } else { format!(", buckets={:?}", v.buckets) };
            lines.push(format!("  max_context  `{}` <= {} ({:?}{binfo})", v.name, v.max, v.graph_mode));
        }
        if let Some(v) = &self.num_media {
            lines.push(format!("  num_media    `{}` <= {} ({:?})", v.name, v.max, v.graph_mode));
        }
        if let Some(v) = &self.media_tokens {
            lines.push(format!("  media_tokens `{}` <= {} ({:?})", v.name, v.max, v.graph_mode));
        }
        for (role, cname) in &self.calibs_by_role {
            lines.push(format!("  calib_role   {:<20} `{cname}`", role.as_str()));
        }
        for (fill, fb) in &self.fills {
            lines.push(format!("  fill         {:<16} `{}` {} {:?}", fill.as_str(), fb.name, fb.dtype, fb.shape));
        }
        if let Some(layout) = self.logits_layout {
            lines.push(format!("  logits       {layout:?}"));
        }
        if self.per_seq_sampling {
            lines.push("  sampling     per_seq".to_string());
        }
        for (st, fb) in &self.state_capacities {
            lines.push(format!("  state_cap    `{st}` -> `{}` {}", fb.name, fb.dtype));
        }
        if !self.preserved_carry_buffers.is_empty() {
            lines.push(format!("  preserve     {:?}", self.preserved_carry_buffers));
        }
        if let Some(w) = self.ngram_width {
            lines.push(format!("  ngram_width  {w}"));
        }
        for p in &self.derive_programs {
            lines.push(format!("  derive       `{p}`"));
        }
        for p in &self.init_programs {
            lines.push(format!("  init         `{p}`"));
        }
        if let Some(p) = &self.prefill {
            lines.push(format!(
                "  prefill      `{}`: max_seqs={}, tokens_per_seq=var, graph={}, emits=[tokens={}, logits={}]",
                p.name, p.max_seqs, p.graph, p.emits_tokens, p.emits_logits
            ));
        }
        if let Some(p) = &self.decode {
            lines.push(format!(
                "  decode       `{}`: max_seqs={}, tokens_per_seq=1, graph={}, emits=[tokens={}, logits={}]",
                p.name, p.max_seqs, p.graph, p.emits_tokens, p.emits_logits
            ));
        }
        for p in &self.spec_decode {
            let k = p.tokens_per_seq.fixed().unwrap_or(0);
            lines.push(format!(
                "  spec_decode  `{}`: max_seqs={}, tokens_per_seq={k}, graph={}, emits=[tokens={}, count={}, logits={}]",
                p.name, p.max_seqs, p.graph, p.emits_tokens, p.emits_count, p.emits_logits
            ));
        }
        if let Some(p) = &self.draft_program {
            lines.push(format!("  draft        `{p}`"));
        }
        if let Some(p) = &self.encode_vision_program {
            lines.push(format!("  vision       `{p}`"));
        }
        if !self.transient_vmm_states.is_empty() {
            lines.push(format!("  transient    {:?}", self.transient_vmm_states));
        }
        for p in &self.auxiliary_programs {
            lines.push(format!("  auxiliary    `{p}`"));
        }
        lines
    }
}

struct ProjectedVarRoles {
    total_tokens: Option<VarBound>,
    num_seqs: Option<VarBound>,
    max_context: Option<VarBound>,
    num_media: Option<VarBound>,
    media_tokens: Option<VarBound>,
}

fn project_var_roles(m: &Manifest, errors: &mut Vec<String>) -> ProjectedVarRoles {
    let mut total_tokens = None;
    let mut num_seqs = None;
    let mut max_context = None;
    let mut num_media = None;
    let mut media_tokens = None;
    for (vname, vspec) in &m.vars {
        let bound = VarBound {
            name: vname.clone(),
            max: vspec.max,
            graph_mode: vspec.graph_mode,
            buckets: vspec.buckets.clone(),
        };
        match vspec.role {
            Some(VarRole::TotalTokens) => {
                if total_tokens.is_some() {
                    errors.push("multiple vars declare role `total_tokens`".into());
                }
                total_tokens = Some(bound);
            }
            Some(VarRole::NumSeqs) => {
                if num_seqs.is_some() {
                    errors.push("multiple vars declare role `num_seqs`".into());
                }
                num_seqs = Some(bound);
            }
            Some(VarRole::MaxContext) => {
                if max_context.is_some() {
                    errors.push("multiple vars declare role `max_context`".into());
                }
                max_context = Some(bound);
            }
            Some(VarRole::NumMedia) => {
                if num_media.is_some() {
                    errors.push("multiple vars declare role `num_media`".into());
                }
                num_media = Some(bound);
            }
            Some(VarRole::MediaTokens) => {
                if media_tokens.is_some() {
                    errors.push("multiple vars declare role `media_tokens`".into());
                }
                media_tokens = Some(bound);
            }
            None => {}
        }
    }
    ProjectedVarRoles { total_tokens, num_seqs, max_context, num_media, media_tokens }
}

fn project_calib_roles(m: &Manifest, errors: &mut Vec<String>) -> BTreeMap<CalibRole, String> {
    let mut calibs_by_role: BTreeMap<CalibRole, String> = BTreeMap::new();
    for (cname, cspec) in &m.calib {
        if let Some(role) = cspec.role {
            if let Some(prev) = calibs_by_role.insert(role, cname.clone()) {
                errors.push(format!("multiple calibs declare role `{role}`: `{prev}` and `{cname}`"));
            }
        }
    }
    calibs_by_role
}

struct ProjectedStates {
    states: BTreeMap<String, StateKind>,
    state_infos: BTreeMap<String, StateInfo>,
    kv_state: Option<String>,
    per_seq_state: Option<String>,
    byte_pool_state: Option<String>,
    paged_states: Vec<String>,
    per_seq_states: Vec<String>,
    byte_pool_states: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn project_states(
    m: &Manifest,
    eval_env: &EvalEnv<'_>,
    calibs_by_role: &BTreeMap<CalibRole, String>,
    effective_calib: &BTreeMap<String, ConstValue>,
    total_tokens: Option<&VarBound>,
    num_seqs: Option<&VarBound>,
    state_capacities: &BTreeMap<String, FilledBuffer>,
    transient_vmm_states: &BTreeSet<&str>,
    errors: &mut Vec<String>,
) -> ProjectedStates {
    let mut eval_opt = |sname: &str, field: &str, expr: &Option<Expr>| -> Option<u64> {
        let e = expr.as_ref()?;
        match e.eval(eval_env) {
            Ok(v) => Some(v),
            Err(err) => {
                errors.push(format!("state `{sname}`.{field} evaluation failed: {err}"));
                None
            }
        }
    };
    let mut states: BTreeMap<String, StateKind> = BTreeMap::new();
    let mut state_infos: BTreeMap<String, StateInfo> = BTreeMap::new();
    let mut paged_states = Vec::new();
    let mut per_seq_states = Vec::new();
    let mut byte_pool_states = Vec::new();

    let max_tokens = total_tokens.map_or(512, |v| v.max);
    let max_seqs_overall = num_seqs
        .map(|v| v.max)
        .into_iter()
        .chain(m.programs.values().filter_map(|p| p.step.map(|s| s.max_seqs)))
        .max()
        .unwrap_or(1)
        .max(1);
    let role_kv_resident_pages = calibs_by_role
        .get(&CalibRole::KvResidentPages)
        .and_then(|cname| effective_calib.get(cname).copied().and_then(ConstValue::as_u64));

    for (sname, st) in &m.states {
        let kind = st.kind();
        states.insert(sname.clone(), kind);
        match kind {
            StateKind::PagedTokens => paged_states.push(sname.clone()),
            StateKind::PerSeq => per_seq_states.push(sname.clone()),
            StateKind::BytePool => byte_pool_states.push(sname.clone()),
        }
        let arena_spec = m.arenas.get(st.arena());
        let arena_tier = arena_spec.map_or(ArenaTier::VramStatic, Arena::tier);
        let device = arena_spec.and_then(Arena::device).unwrap_or(0);
        let uma_fold = arena_spec.is_some_and(Arena::uma_fold);
        let vmm_chunk_mib = match arena_spec {
            Some(Arena::VramVmm { chunk_mib, .. }) => Some(*chunk_mib),
            _ => None,
        };
        let has_state_cap = state_capacities.contains_key(sname);
        let is_transient = transient_vmm_states.contains(sname.as_str());

        let info = match st {
            StateSpec::PagedTokens {
                arena,
                bytes_per_token,
                page_tokens,
                dtype,
                min_pages,
                initial_pages,
                max_pages,
                backing_pages,
                backing_arena,
                spill_arena,
                spill_policy,
            } => {
                let page_bytes = bytes_per_token.saturating_mul(*page_tokens);
                let min_pages_resolved = eval_opt(sname, "min_pages", min_pages);
                let initial_pages_resolved = eval_opt(sname, "initial_pages", initial_pages);
                let max_pages_resolved = eval_opt(sname, "max_pages", max_pages);
                let backing_pages_resolved = eval_opt(sname, "backing_pages", backing_pages);

                let effective_initial_pages = if let Some(p) = initial_pages_resolved {
                    p
                } else if is_transient {
                    0
                } else if let Some(p) = role_kv_resident_pages {
                    let mut clamped = p.max(1);
                    if let Some(lo) = min_pages_resolved {
                        clamped = clamped.max(lo);
                    }
                    if let Some(hi) = max_pages_resolved {
                        clamped = clamped.min(hi);
                    }
                    clamped
                } else if let Some(p) = min_pages_resolved {
                    p
                } else {
                    let target_toks = max_tokens.max(4096).saturating_add(512).saturating_mul(max_seqs_overall.min(4));
                    let mut fallback = target_toks.div_ceil((*page_tokens).max(1)).max(1024);
                    if let Some(lo) = min_pages_resolved {
                        fallback = fallback.max(lo);
                    }
                    if let Some(hi) = max_pages_resolved {
                        fallback = fallback.min(hi);
                    }
                    fallback
                };
                let initial_bytes_resolved = effective_initial_pages.saturating_mul(page_bytes);
                let min_bytes_resolved = if let Some(mp) = min_pages_resolved {
                    mp.saturating_mul(page_bytes)
                } else if arena_tier == ArenaTier::VramVmm && (has_state_cap || is_transient) {
                    0
                } else {
                    initial_bytes_resolved
                };
                let max_reserved_bytes_resolved = if let Some(mp) = max_pages_resolved {
                    Some(mp.saturating_mul(page_bytes))
                } else if arena_tier == ArenaTier::VramStatic {
                    Some(initial_bytes_resolved)
                } else {
                    None
                };

                StateInfo {
                    name: sname.clone(),
                    kind,
                    dtype: *dtype,
                    arena: arena.clone(),
                    arena_tier,
                    device,
                    uma_fold,
                    vmm_chunk_mib,
                    bytes_per_token: Some(*bytes_per_token),
                    page_tokens: Some(*page_tokens),
                    min_pages_resolved,
                    initial_pages_resolved,
                    max_pages_resolved,
                    backing_pages_resolved,
                    bytes_per_seq: None,
                    initial_seqs_resolved: None,
                    max_seqs_resolved: None,
                    min_bytes: None,
                    max_bytes_resolved: None,
                    min_bytes_resolved,
                    initial_bytes_resolved,
                    max_reserved_bytes_resolved,
                    shrink_tail_first: false,
                    backing_arena: backing_arena.clone(),
                    spill_arena: spill_arena.clone(),
                    spill_policy: *spill_policy,
                    anchor_tokens: Vec::new(),
                }
            }
            StateSpec::PerSeq {
                arena,
                bytes_per_seq,
                dtype,
                initial_seqs,
                max_seqs,
                backing_arena,
                spill_arena,
                spill_policy,
                anchor_tokens,
            } => {
                let initial_seqs_resolved = eval_opt(sname, "initial_seqs", initial_seqs);
                let max_seqs_resolved = eval_opt(sname, "max_seqs", max_seqs);
                let effective_initial_seqs = initial_seqs_resolved
                    .unwrap_or_else(|| max_seqs_resolved.map_or(max_seqs_overall, |ms| max_seqs_overall.min(ms)));
                let initial_bytes_resolved = if initial_seqs_resolved.is_none() && is_transient {
                    0
                } else {
                    bytes_per_seq.saturating_mul(effective_initial_seqs.saturating_add(1))
                };
                let min_bytes_resolved = if arena_tier == ArenaTier::VramVmm && (has_state_cap || is_transient) {
                    0
                } else {
                    initial_bytes_resolved
                };
                let max_reserved_bytes_resolved = if let Some(ms) = max_seqs_resolved {
                    Some(bytes_per_seq.saturating_mul(ms.saturating_add(1)))
                } else if arena_tier == ArenaTier::VramStatic {
                    Some(initial_bytes_resolved)
                } else if arena_tier == ArenaTier::VramVmm && (has_state_cap || is_transient) {
                    None
                } else {
                    Some(initial_bytes_resolved)
                };

                StateInfo {
                    name: sname.clone(),
                    kind,
                    dtype: *dtype,
                    arena: arena.clone(),
                    arena_tier,
                    device,
                    uma_fold,
                    vmm_chunk_mib,
                    bytes_per_token: None,
                    page_tokens: None,
                    min_pages_resolved: None,
                    initial_pages_resolved: None,
                    max_pages_resolved: None,
                    backing_pages_resolved: None,
                    bytes_per_seq: Some(*bytes_per_seq),
                    initial_seqs_resolved,
                    max_seqs_resolved,
                    min_bytes: None,
                    max_bytes_resolved: None,
                    min_bytes_resolved,
                    initial_bytes_resolved,
                    max_reserved_bytes_resolved,
                    shrink_tail_first: false,
                    backing_arena: backing_arena.clone(),
                    spill_arena: spill_arena.clone(),
                    spill_policy: *spill_policy,
                    anchor_tokens: anchor_tokens.clone(),
                }
            }
            StateSpec::BytePool {
                arena,
                min_bytes,
                dtype,
                max_bytes,
                shrink_tail_first,
                backing_arena,
                spill_arena,
                spill_policy,
            } => {
                let max_bytes_resolved = eval_opt(sname, "max_bytes", max_bytes);
                let (min_bytes_resolved, initial_bytes_resolved) =
                    if is_transient && arena_tier == ArenaTier::VramVmm { (0, 0) } else { (*min_bytes, *min_bytes) };
                StateInfo {
                    name: sname.clone(),
                    kind,
                    dtype: *dtype,
                    arena: arena.clone(),
                    arena_tier,
                    device,
                    uma_fold,
                    vmm_chunk_mib,
                    bytes_per_token: None,
                    page_tokens: None,
                    min_pages_resolved: None,
                    initial_pages_resolved: None,
                    max_pages_resolved: None,
                    backing_pages_resolved: None,
                    bytes_per_seq: None,
                    initial_seqs_resolved: None,
                    max_seqs_resolved: None,
                    min_bytes: Some(*min_bytes),
                    max_bytes_resolved,
                    min_bytes_resolved,
                    initial_bytes_resolved,
                    max_reserved_bytes_resolved: max_bytes_resolved,
                    shrink_tail_first: *shrink_tail_first,
                    backing_arena: backing_arena.clone(),
                    spill_arena: spill_arena.clone(),
                    spill_policy: *spill_policy,
                    anchor_tokens: Vec::new(),
                }
            }
        };
        state_infos.insert(sname.clone(), info);
    }
    let is_elastic = |st: &StateSpec| matches!(m.arenas.get(st.arena()), Some(Arena::VramVmm { .. }));
    let is_non_transient = |n: &&String| !transient_vmm_states.contains(n.as_str());
    let pick_primary = |names: &[String]| -> Option<String> {
        names
            .iter()
            .find(|n| is_non_transient(n) && m.states.get(*n).is_some_and(is_elastic))
            .or_else(|| {
                names
                    .iter()
                    .find(|n| is_non_transient(n) && m.states.get(*n).is_some_and(|s| s.backing_arena().is_some()))
            })
            .or_else(|| names.iter().find(is_non_transient))
            .or_else(|| names.iter().find(|n| m.states.get(*n).is_some_and(is_elastic)))
            .or_else(|| names.iter().find(|n| m.states.get(*n).is_some_and(|s| s.backing_arena().is_some())))
            .or_else(|| names.first())
            .cloned()
    };
    let kv_state = paged_states
        .iter()
        .max_by_key(|n| {
            let st = m.states.get(*n);
            let non_transient_rank: u8 = u8::from(is_non_transient(n));
            let tier_rank: u8 = match st {
                Some(s) if is_elastic(s) => 2,
                Some(s) if s.backing_arena().is_some() => 1,
                _ => 0,
            };
            let bpt: u64 = match st {
                Some(StateSpec::PagedTokens { bytes_per_token, .. }) => *bytes_per_token,
                _ => 0,
            };
            (non_transient_rank, tier_rank, bpt, std::cmp::Reverse((*n).as_str()))
        })
        .cloned();
    let per_seq_state = pick_primary(&per_seq_states);
    let byte_pool_state = pick_primary(&byte_pool_states);
    ProjectedStates {
        states,
        state_infos,
        kv_state,
        per_seq_state,
        byte_pool_state,
        paged_states,
        per_seq_states,
        byte_pool_states,
    }
}

struct ProjectedFills {
    fills: BTreeMap<Fill, FilledBuffer>,
    state_capacities: BTreeMap<String, FilledBuffer>,
    preserved_carry_buffers: BTreeSet<String>,
    ngram_width: Option<usize>,
    logits_layout: Option<LogitsLayout>,
    page_tables: Vec<IndexTable>,
    line_tables: Vec<IndexTable>,
    has_device_sampling: bool,
    per_seq_sampling: bool,
}

fn project_fills_and_tables(
    m: &Manifest,
    eval_dim: &impl Fn(&Dim) -> Option<u64>,
    errors: &mut Vec<String>,
) -> ProjectedFills {
    let mut fills: BTreeMap<Fill, FilledBuffer> = BTreeMap::new();
    let mut state_capacities: BTreeMap<String, FilledBuffer> = BTreeMap::new();
    let mut preserved_carry_buffers: BTreeSet<String> = BTreeSet::new();
    let mut page_tables = Vec::new();
    let mut line_tables = Vec::new();

    for (bname, bspec) in &m.buffers {
        if bspec.kind == BufferKind::Carry && bspec.preserve_on_reset {
            preserved_carry_buffers.insert(bname.clone());
        }

        if let Some(fill) = bspec.fill {
            let width = match fill {
                Fill::Position if bspec.shape.len() == 2 => {
                    // Verified shape is strictly `[W, total_tokens]`.
                    eval_dim(&bspec.shape[0]).unwrap_or(1)
                }
                Fill::NgramIds | Fill::Logits => bspec.shape.last().and_then(eval_dim).unwrap_or(1),
                Fill::OutputTokens if bspec.shape.len() >= 2 => bspec.shape.last().and_then(eval_dim).unwrap_or(1),
                Fill::OffloadPolicy => bspec.shape.first().and_then(eval_dim).unwrap_or(1),
                _ => {
                    if bspec.shape.len() >= 2 {
                        bspec.shape.last().and_then(eval_dim).unwrap_or(1)
                    } else {
                        1
                    }
                }
            };

            if fill == Fill::Position && (bspec.shape.is_empty() || bspec.shape.len() > 2) {
                errors.push(format!(
                    "buffer `{bname}` with fill `position` must be 1D or 2D (found {}D)",
                    bspec.shape.len()
                ));
            }

            let cap_of = bspec.domain.as_ref().and_then(|d| d.capacity_of.clone());
            let fb = FilledBuffer {
                name: bname.clone(),
                fill,
                dtype: bspec.dtype,
                arena: bspec.arena.clone(),
                shape: bspec.shape.clone(),
                width,
                capacity_of: cap_of.clone(),
            };

            if fill == Fill::StateCapacity {
                if let Some(st) = cap_of {
                    if state_capacities.insert(st.clone(), fb).is_some() {
                        errors.push(format!("multiple `state_capacity` buffers target state `{st}`"));
                    }
                }
            } else if let Some(prev) = fills.insert(fill, fb) {
                errors.push(format!("duplicate fill `{fill}` on buffers `{}` and `{bname}`", prev.name));
            }
        }

        if let Some(dom) = &bspec.domain {
            if let Some(target) = &dom.index_into {
                if let Some(st) = m.states.get(target) {
                    let tbl = IndexTable {
                        name: bname.clone(),
                        state: target.clone(),
                        dtype: bspec.dtype,
                        stride: dom.stride.unwrap_or(1),
                        shape: bspec.shape.clone(),
                    };
                    match st.kind() {
                        StateKind::PagedTokens => page_tables.push(tbl),
                        StateKind::PerSeq => line_tables.push(tbl),
                        StateKind::BytePool => {}
                    }
                }
            }
        }
    }

    let ngram_width = fills.get(&Fill::NgramIds).and_then(|fb| usize::try_from(fb.width).ok());
    let logits_layout = fills.get(&Fill::Logits).map(|fb| match fb.shape.as_slice() {
        [rows, _] => LogitsLayout::from_row_dimension(m, rows, eval_dim(rows).unwrap_or(1)),
        [_] => LogitsLayout::SingleRow,
        _ => {
            errors.push(format!("logits buffer `{}` must be a vector or matrix", fb.name));
            LogitsLayout::SingleRow
        }
    });

    // Sampling 5-tuple must be all-or-none
    let sampling_fills = [Fill::Temperature, Fill::TopK, Fill::TopP, Fill::MinP, Fill::Seed];
    let sampling_present = sampling_fills.iter().filter(|f| fills.contains_key(f)).count();
    if sampling_present != 0 && sampling_present != sampling_fills.len() {
        errors.push(format!(
            "sampling fills (`temperature`, `top_k`, `top_p`, `min_p`, `seed`) must appear all together or not at all (found {sampling_present}/5)"
        ));
    }
    let has_device_sampling = sampling_present == sampling_fills.len();
    let per_seq_sampling = has_device_sampling
        && sampling_fills
            .iter()
            .all(|f| fills.get(f).and_then(|fb| fb.shape.first()).and_then(eval_dim).is_some_and(|n| n > 1));

    ProjectedFills {
        fills,
        state_capacities,
        preserved_carry_buffers,
        ngram_width,
        logits_layout,
        page_tables,
        line_tables,
        has_device_sampling,
        per_seq_sampling,
    }
}

struct ProjectedPrograms {
    derive_programs: Vec<String>,
    init_programs: Vec<String>,
    prefill: Option<ForwardProgram>,
    decode: Option<ForwardProgram>,
    spec_decode: Vec<ForwardProgram>,
    draft_program: Option<String>,
    encode_vision_program: Option<String>,
    auxiliary_programs: Vec<String>,
    transient_vmm_states: Vec<String>,
    program_transient_vmm_states: BTreeMap<String, Vec<String>>,
}

fn project_programs(
    m: &Manifest,
    fills: &BTreeMap<Fill, FilledBuffer>,
    total_tokens: Option<&VarBound>,
    num_seqs: Option<&VarBound>,
    errors: &mut Vec<String>,
) -> ProjectedPrograms {
    let out_tokens_buf = fills.get(&Fill::OutputTokens).map(|f| f.name.as_str());
    let out_count_buf = fills.get(&Fill::AcceptedCount).map(|f| f.name.as_str());
    let out_logits_buf = fills.get(&Fill::Logits).map(|f| f.name.as_str());

    let mut derive_programs = Vec::new();
    let mut init_programs = Vec::new();
    let mut auxiliary_programs = Vec::new();
    let mut draft_program: Option<String> = None;
    let mut encode_vision_program: Option<String> = None;
    let mut prefill: Option<ForwardProgram> = None;
    let mut decode: Option<ForwardProgram> = None;
    let mut spec_decode: Vec<ForwardProgram> = Vec::new();
    let mut seen_fixed_tps: BTreeSet<u64> = BTreeSet::new();
    let mut all_transient_vmm_states: BTreeSet<String> = BTreeSet::new();
    let mut program_transient_vmm_states: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (pname, pspec) in &m.programs {
        if !pspec.transient_vmm_states.is_empty() {
            for s in &pspec.transient_vmm_states {
                all_transient_vmm_states.insert(s.clone());
            }
            program_transient_vmm_states.insert(pname.clone(), pspec.transient_vmm_states.clone());
        }
        if pspec.derive {
            derive_programs.push(pname.clone());
            continue;
        }
        if pspec.init {
            init_programs.push(pname.clone());
            continue;
        }
        let Some(step) = pspec.step else {
            match pspec.role {
                Some(ProgramRole::Draft) => {
                    if let Some(prev) = &draft_program {
                        errors.push(format!("multiple programs declare role `draft`: `{prev}` and `{pname}`"));
                    }
                    draft_program = Some(pname.clone());
                }
                Some(ProgramRole::EncodeVision) => {
                    if let Some(prev) = &encode_vision_program {
                        errors.push(format!("multiple programs declare role `encode_vision`: `{prev}` and `{pname}`"));
                    }
                    encode_vision_program = Some(pname.clone());
                }
                None => {}
            }
            auxiliary_programs.push(pname.clone());
            continue;
        };

        let written = program_written_buffers(m, pname, true);
        let fp = ForwardProgram {
            name: pname.clone(),
            max_seqs: step.max_seqs,
            tokens_per_seq: step.tokens_per_seq,
            graph: pspec.graph,
            active_workers: pspec.active_workers.clone(),
            emits_tokens: out_tokens_buf.is_some_and(|b| written.contains(b)),
            emits_count: out_count_buf.is_some_and(|b| written.contains(b)),
            emits_logits: out_logits_buf.is_some_and(|b| written.contains(b)),
        };

        if let Some(ns) = num_seqs {
            if step.max_seqs > ns.max {
                errors.push(format!(
                    "program `{pname}` step.max_seqs ({}) exceeds num_seqs var `{}` max ({})",
                    step.max_seqs, ns.name, ns.max
                ));
            }
        }

        match step.tokens_per_seq {
            TokensPerSeq::Var(_) => {
                if let Some(prev) = &prefill {
                    errors.push(format!("multiple variable-length prefill programs: `{}` and `{pname}`", prev.name));
                }
                prefill = Some(fp);
            }
            TokensPerSeq::Fixed(1) => {
                if !seen_fixed_tps.insert(1) {
                    errors.push(format!("multiple decode programs with tokens_per_seq=1 (duplicate `{pname}`)"));
                }
                if let Some(tt) = total_tokens {
                    if step.max_seqs > tt.max {
                        errors.push(format!(
                            "program `{pname}` max_seqs ({}) exceeds total_tokens var `{}` max ({})",
                            step.max_seqs, tt.name, tt.max
                        ));
                    }
                }
                decode = Some(fp);
            }
            TokensPerSeq::Fixed(k) => {
                if !seen_fixed_tps.insert(k) {
                    errors.push(format!("multiple spec_decode programs with tokens_per_seq={k} (duplicate `{pname}`)"));
                }
                if let Some(tt) = total_tokens {
                    if step.max_seqs.saturating_mul(k) > tt.max {
                        errors.push(format!(
                            "program `{pname}` max_seqs*tokens_per_seq ({}*{k}) exceeds total_tokens var `{}` max ({})",
                            step.max_seqs, tt.name, tt.max
                        ));
                    }
                }
                spec_decode.push(fp);
            }
        }
    }

    spec_decode.sort_by_key(|p| p.tokens_per_seq.fixed().unwrap_or(0));

    ProjectedPrograms {
        derive_programs,
        init_programs,
        prefill,
        decode,
        spec_decode,
        draft_program,
        encode_vision_program,
        auxiliary_programs,
        transient_vmm_states: all_transient_vmm_states.into_iter().collect(),
        program_transient_vmm_states,
    }
}

/// Returns `true` if `launch` has no `when` guard.
pub(crate) fn launch_is_unconditional(launch: &Launch) -> bool {
    launch.when().is_none()
}

/// Returns `true` if `launch` references `op.params[pidx]` (via omitted `args`, a direct
/// `LaunchArg::Param { param: pidx }`, or a `PackFieldSrc::Param(pidx)`).
pub(crate) fn launch_references_param(launch: &Launch, pidx: usize) -> bool {
    match launch.args() {
        None => true,
        Some(largs) => largs.iter().any(|la| match la {
            LaunchArg::Param { param } => *param == pidx,
            LaunchArg::Pack { pack } => {
                pack.fields.iter().any(|f| matches!(f.src, PackFieldSrc::Param(p) if p == pidx))
            }
            _ => false,
        }),
    }
}

fn op_touches_param(op: &OpSpec, pidx: usize, unconditional_only: bool) -> bool {
    op.implementation
        .launches
        .iter()
        .any(|l| launch_references_param(l, pidx) && (!unconditional_only || launch_is_unconditional(l)))
}

fn call_triggers_worker_applicable(m: &Manifest, call: &Call, w: &WorkerSpec, unconditional_only: bool) -> bool {
    if !unconditional_only {
        return true;
    }
    let Some(op) = m.ops.get(&call.op) else {
        return false;
    };
    // A trigger fires unconditionally iff at least one unguarded launch writes `w.watch.buf`
    // (or, for legacy partial manifests during static analysis, an unguarded launch exists on
    // the trigger op when watch_buf is bound as out/inout).
    op.params.iter().zip(call.args.iter()).enumerate().any(|(pidx, (param, arg))| {
        matches!(param.dir(), Some(Dir::Out | Dir::InOut))
            && matches!(arg, CallArg::Buf { buf, offset: 0 } if buf == &w.watch.buf)
            && op_touches_param(op, pidx, true)
    })
}

/// Normalizes runtime `vars` against `manifest.vars` for a program (`for_graph`).
///
/// - For `GraphMode::UpdateNode` with non-empty `buckets`: always snaps via [`VarSpec::snap_bucket`].
/// - For `GraphMode::Bucket` with non-empty `buckets` when `for_graph == true`: snaps via [`VarSpec::snap_bucket`].
/// - Otherwise clamps present values to `[1, vspec.max]`.
pub fn normalize_vars(manifest: &Manifest, vars: &BTreeMap<String, u64>, for_graph: bool) -> BTreeMap<String, u64> {
    let mut out = vars.clone();
    for (vname, vspec) in &manifest.vars {
        let should_snap = !vspec.buckets.is_empty()
            && (vspec.graph_mode == GraphMode::UpdateNode || (for_graph && vspec.graph_mode == GraphMode::Bucket));
        if should_snap {
            let raw = out.get(vname).copied().unwrap_or(1);
            out.insert(vname.clone(), vspec.snap_bucket(raw));
        } else if let Some(val) = out.get_mut(vname) {
            *val = (*val).clamp(1, vspec.max.max(1));
        }
    }
    out
}

/// Validates that every `GraphMode::Bucket` variable present in `vars` for a `graph: true`
/// program matches one of its declared `vspec.buckets`, failing closed on unsnapped values to
/// prevent unbounded CUDA Graph cache growth.
pub fn validate_graph_bucket_vars(manifest: &Manifest, vars: &BTreeMap<String, u64>) -> Result<(), String> {
    for (vname, vspec) in &manifest.vars {
        if vspec.graph_mode == GraphMode::Bucket && !vspec.buckets.is_empty() {
            if let Some(&val) = vars.get(vname) {
                if !vspec.buckets.contains(&val) {
                    return Err(format!(
                        "graph var `{vname}` value {val} is not in declared buckets {:?} (snap via VarSpec::snap_bucket / Protocol::build_vars)",
                        vspec.buckets
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Returns the deterministic set of buffer names written by program `prog_name`.
///
/// Inspects per-parameter launch bindings (accounting for `launch.args` / `PackFieldSrc::Param`)
/// rather than op-level launch presence. When `unconditional_only` is `true`, only writes backed
/// by an unguarded (`when: None`) launch (or an unconditionally triggered worker's `writes`) are
/// included.
pub fn program_written_buffers(m: &Manifest, prog_name: &str, unconditional_only: bool) -> BTreeSet<String> {
    let mut written = BTreeSet::new();
    let Some(pspec) = m.programs.get(prog_name) else {
        return written;
    };
    for call in &pspec.calls {
        if let Some(op) = m.ops.get(&call.op) {
            for (pidx, (param, arg)) in op.params.iter().zip(call.args.iter()).enumerate() {
                if matches!(param.dir(), Some(Dir::Out | Dir::InOut)) {
                    if let CallArg::Buf { buf, .. } = arg {
                        if op_touches_param(op, pidx, unconditional_only) {
                            written.insert(buf.clone());
                        }
                    }
                }
            }
        }
        if let Some(ref wname) = call.triggers_worker {
            if let Some(w) = m.workers.get(wname) {
                if call_triggers_worker_applicable(m, call, w, unconditional_only) {
                    for b in &w.writes {
                        if m.buffers.contains_key(b) {
                            written.insert(b.clone());
                        }
                    }
                }
            }
        }
    }
    written
}

/// Collects every buffer written (directly via `out`/`inout` op args or via `triggers_worker.writes`)
/// by any `derive: true` program in `manifest`.
pub fn derive_written_buffers(m: &Manifest) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (pname, prog) in &m.programs {
        if prog.derive {
            out.extend(program_written_buffers(m, pname, false));
        }
    }
    out
}

/// Returns `true` if program `prog_name` unconditionally writes buffer `buf_name`
/// (per-parameter launch binding check requiring an unguarded launch or unconditional trigger).
pub fn program_writes_buffer_unconditional(m: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    program_written_buffers(m, prog_name, true).contains(buf_name)
}

/// Returns `true` if program `prog_name` reads buffer `buf_name` (via an `in`/`inout` op
/// argument referenced by any launch, or via a triggered worker's `reads` list).
pub fn program_reads_buffer(m: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    program_reads_buffer_impl(m, prog_name, buf_name, false)
}

/// Returns `true` if program `prog_name` unconditionally reads buffer `buf_name` (via an
/// `in`/`inout` op argument bound to an unguarded `when: None` launch, or via an unconditionally
/// triggered worker's `reads` list).
pub fn program_reads_buffer_unconditional(m: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    program_reads_buffer_impl(m, prog_name, buf_name, true)
}

fn program_reads_buffer_impl(m: &Manifest, prog_name: &str, buf_name: &str, unconditional_only: bool) -> bool {
    let Some(prog) = m.programs.get(prog_name) else {
        return false;
    };
    for call in &prog.calls {
        if let Some(op) = m.ops.get(&call.op) {
            for (pidx, (param, arg)) in op.params.iter().zip(call.args.iter()).enumerate() {
                if matches!(param.dir(), Some(Dir::In | Dir::InOut)) {
                    if let CallArg::Buf { buf, .. } = arg {
                        if buf == buf_name && op_touches_param(op, pidx, unconditional_only) {
                            return true;
                        }
                    }
                }
            }
        }
        if let Some(ref wname) = call.triggers_worker {
            if let Some(w) = m.workers.get(wname) {
                if call_triggers_worker_applicable(m, call, w, unconditional_only)
                    && w.reads.iter().any(|b| b == buf_name)
                {
                    return true;
                }
            }
        }
    }
    false
}
