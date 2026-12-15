//! Typestate verification (`Verified`) and serving contract projection (`Protocol`).
//!
//! Parse, don't validate:
//! - [`Verified`] can only be constructed by [`crate::verify`] (or [`Verified::from_json_str`] /
//!   [`Verified::from_file`]). Once constructed, Rules 1–7 hold by type; call
//!   [`crate::verify_artifacts`] or [`crate::verify_artifacts_with_options`] for Rule 8
//!   (binary SHA-256 and storage alignment).
//! - [`Protocol::check`] projects a read-only serving contract off `&Verified` so `kern-edge-exec`,
//!   `kern-edge-pool`, `kern-edge-cli`, and `kern-edge-serve` never hardcode buffer, program,
//!   state, calib, or variable names.

use crate::expr::{Dim, EvalEnv};
use crate::layout::build_eval_maps;
use crate::machine::MachineConfig;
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
    /// Unique fill role -> buffer descriptor (excludes `StateCapacity`, stored in `state_capacities`).
    pub fills: BTreeMap<Fill, FilledBuffer>,
    /// `state_name -> state_capacity` input buffer descriptor.
    pub state_capacities: BTreeMap<String, FilledBuffer>,
    /// Carry buffers marked `preserve_on_reset: true` that survive per-sequence resets when
    /// `preserve_expert_cache == true`.
    pub preserved_carry_buffers: BTreeSet<String>,
    /// N-gram token window width derived from `Fill::NgramIds` buffer shape, if declared.
    pub ngram_width: Option<usize>,
    pub page_tables: Vec<IndexTable>,
    pub line_tables: Vec<IndexTable>,
    /// All declared cross-step persistent states mapped to their [`StateKind`].
    pub states: BTreeMap<String, StateKind>,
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
        let mut errors = Vec::new();

        let (total_tokens, num_seqs, max_context) = project_var_roles(m, &mut errors);
        let calibs_by_role = project_calib_roles(m, &mut errors);

        // Helper for static dim resolution (vars at max; calibs from machine.toml or spec.default).
        let env_maps = match build_eval_maps(m, machine, false) {
            Ok(maps) => Some(maps),
            Err(e) => {
                errors.push(format!("failed to resolve machine calibration values: {e}"));
                None
            }
        };
        let eval_dim = |d: &Dim| -> Option<u64> {
            let (vmap, cmap) = env_maps.as_ref()?;
            let env = EvalEnv { constants: &m.constants, vars: vmap, calib: cmap };
            d.eval(&env).ok()
        };

        let projected_states = project_states(m);
        let projected_fills = project_fills_and_tables(m, &eval_dim, &mut errors);
        let projected_progs =
            project_programs(m, &projected_fills.fills, total_tokens.as_ref(), num_seqs.as_ref(), &mut errors);

        if !errors.is_empty() {
            return Err(ProtocolError { errors });
        }

        Ok(Protocol {
            model: m.model.clone(),
            chat: m.chat.clone(),
            moe: m.moe,
            total_tokens,
            num_seqs,
            max_context,
            calibs_by_role,
            derive_programs: projected_progs.derive_programs,
            init_programs: projected_progs.init_programs,
            prefill: projected_progs.prefill,
            decode: projected_progs.decode,
            spec_decode: projected_progs.spec_decode,
            draft_program: projected_progs.draft_program,
            encode_vision_program: projected_progs.encode_vision_program,
            auxiliary_programs: projected_progs.auxiliary_programs,
            fills: projected_fills.fills,
            state_capacities: projected_fills.state_capacities,
            preserved_carry_buffers: projected_fills.preserved_carry_buffers,
            ngram_width: projected_fills.ngram_width,
            page_tables: projected_fills.page_tables,
            line_tables: projected_fills.line_tables,
            states: projected_states.states,
            kv_state: projected_states.kv_state,
            per_seq_state: projected_states.per_seq_state,
            byte_pool_state: projected_states.byte_pool_state,
            paged_states: projected_states.paged_states,
            per_seq_states: projected_states.per_seq_states,
            byte_pool_states: projected_states.byte_pool_states,
            has_device_sampling: projected_fills.has_device_sampling,
        })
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
    /// Automatically snaps `max_context` to its configured bucket when `graph_mode == UpdateNode`.
    pub fn build_vars(&self, total_tokens: u64, num_seqs: u64, max_context: u64) -> BTreeMap<String, u64> {
        let mut vars = BTreeMap::new();
        if let Some(tt) = &self.total_tokens {
            vars.insert(tt.name.clone(), total_tokens.clamp(1, tt.max.max(1)));
        }
        if let Some(ns) = &self.num_seqs {
            vars.insert(ns.name.clone(), num_seqs.clamp(1, ns.max.max(1)));
        }
        if let Some(mc) = &self.max_context {
            let val = if mc.graph_mode == GraphMode::UpdateNode && !mc.buckets.is_empty() {
                mc.snap(max_context)
            } else {
                max_context.clamp(1, mc.max.max(1))
            };
            vars.insert(mc.name.clone(), val);
        }
        vars
    }

    /// Returns the filled buffer for `fill`, if declared.
    pub fn fill(&self, fill: Fill) -> Option<&FilledBuffer> {
        self.fills.get(&fill)
    }

    /// Formats a concise, human-readable protocol summary.
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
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
        for (role, cname) in &self.calibs_by_role {
            lines.push(format!("  calib_role   {:<20} `{cname}`", role.as_str()));
        }
        for (fill, fb) in &self.fills {
            lines.push(format!("  fill         {:<16} `{}` {} {:?}", fill.as_str(), fb.name, fb.dtype, fb.shape));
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
        for p in &self.auxiliary_programs {
            lines.push(format!("  auxiliary    `{p}`"));
        }
        lines
    }
}

fn project_var_roles(m: &Manifest, errors: &mut Vec<String>) -> (Option<VarBound>, Option<VarBound>, Option<VarBound>) {
    let mut total_tokens = None;
    let mut num_seqs = None;
    let mut max_context = None;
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
            None => {}
        }
    }
    (total_tokens, num_seqs, max_context)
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
    kv_state: Option<String>,
    per_seq_state: Option<String>,
    byte_pool_state: Option<String>,
    paged_states: Vec<String>,
    per_seq_states: Vec<String>,
    byte_pool_states: Vec<String>,
}

fn project_states(m: &Manifest) -> ProjectedStates {
    let mut states: BTreeMap<String, StateKind> = BTreeMap::new();
    let mut paged_states = Vec::new();
    let mut per_seq_states = Vec::new();
    let mut byte_pool_states = Vec::new();
    for (sname, st) in &m.states {
        let kind = st.kind();
        states.insert(sname.clone(), kind);
        match kind {
            StateKind::PagedTokens => paged_states.push(sname.clone()),
            StateKind::PerSeq => per_seq_states.push(sname.clone()),
            StateKind::BytePool => byte_pool_states.push(sname.clone()),
        }
    }
    let is_elastic = |st: &StateSpec| matches!(m.arenas.get(st.arena()), Some(Arena::VramVmm { .. }));
    let pick_primary = |names: &[String]| -> Option<String> {
        names
            .iter()
            .find(|n| m.states.get(*n).is_some_and(is_elastic))
            .or_else(|| names.iter().find(|n| m.states.get(*n).is_some_and(|s| s.backing_arena().is_some())))
            .or_else(|| names.first())
            .cloned()
    };
    let kv_state = paged_states
        .iter()
        .max_by_key(|n| {
            let st = m.states.get(*n);
            let tier_rank: u8 = match st {
                Some(s) if is_elastic(s) => 2,
                Some(s) if s.backing_arena().is_some() => 1,
                _ => 0,
            };
            let bpt: u64 = match st {
                Some(StateSpec::PagedTokens { bytes_per_token, .. }) => *bytes_per_token,
                _ => 0,
            };
            (tier_rank, bpt, std::cmp::Reverse((*n).as_str()))
        })
        .cloned();
    let per_seq_state = pick_primary(&per_seq_states);
    let byte_pool_state = pick_primary(&byte_pool_states);
    ProjectedStates { states, kv_state, per_seq_state, byte_pool_state, paged_states, per_seq_states, byte_pool_states }
}

struct ProjectedFills {
    fills: BTreeMap<Fill, FilledBuffer>,
    state_capacities: BTreeMap<String, FilledBuffer>,
    preserved_carry_buffers: BTreeSet<String>,
    ngram_width: Option<usize>,
    page_tables: Vec<IndexTable>,
    line_tables: Vec<IndexTable>,
    has_device_sampling: bool,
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

    // Sampling 5-tuple must be all-or-none
    let sampling_fills = [Fill::Temperature, Fill::TopK, Fill::TopP, Fill::MinP, Fill::Seed];
    let sampling_present = sampling_fills.iter().filter(|f| fills.contains_key(f)).count();
    if sampling_present != 0 && sampling_present != sampling_fills.len() {
        errors.push(format!(
            "sampling fills (`temperature`, `top_k`, `top_p`, `min_p`, `seed`) must appear all together or not at all (found {sampling_present}/5)"
        ));
    }
    let has_device_sampling = sampling_present == sampling_fills.len();

    ProjectedFills {
        fills,
        state_capacities,
        preserved_carry_buffers,
        ngram_width,
        page_tables,
        line_tables,
        has_device_sampling,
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

    for (pname, pspec) in &m.programs {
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

        let written = written_buffers_of_program(m, pspec);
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
    }
}

fn launch_is_unconditional(launch: &crate::Launch) -> bool {
    match launch {
        crate::Launch::Module(m) => m.when.is_none(),
        crate::Launch::Builtin(b) => b.when.is_none(),
    }
}

fn written_buffers_of_program(m: &Manifest, pspec: &ProgramSpec) -> BTreeSet<String> {
    let mut written = BTreeSet::new();
    for call in &pspec.calls {
        if let Some(op) = m.ops.get(&call.op) {
            for (param, arg) in op.params.iter().zip(call.args.iter()) {
                if matches!(param.dir(), Some(Dir::Out | Dir::InOut)) {
                    if let CallArg::Buf { buf, .. } = arg {
                        written.insert(buf.clone());
                    }
                }
            }
        }
        if let Some(ref wname) = call.triggers_worker {
            if let Some(w) = m.workers.get(wname) {
                for b in &w.writes {
                    written.insert(b.clone());
                }
            }
        }
    }
    written
}

/// Returns `true` if program `prog_name` unconditionally writes buffer `buf_name`
/// (either via an `out`/`inout` op argument with at least one unguarded launch, or via a
/// `triggers_worker` whose `writes` list contains `buf_name` on an unguarded trigger launch).
pub fn program_writes_buffer_unconditional(m: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    let Some(prog) = m.programs.get(prog_name) else {
        return false;
    };
    for call in &prog.calls {
        let has_unconditional_launch =
            m.ops.get(&call.op).is_some_and(|op| op.implementation.launches.iter().any(launch_is_unconditional));
        if !has_unconditional_launch {
            continue;
        }
        if let Some(op) = m.ops.get(&call.op) {
            for (param, arg) in op.params.iter().zip(call.args.iter()) {
                if matches!(param.dir(), Some(Dir::Out | Dir::InOut)) {
                    if let CallArg::Buf { buf, .. } = arg {
                        if buf == buf_name {
                            return true;
                        }
                    }
                }
            }
        }
        if let Some(ref wname) = call.triggers_worker {
            if let Some(w) = m.workers.get(wname) {
                if w.writes.iter().any(|b| b == buf_name) {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` if program `prog_name` reads buffer `buf_name` (via an `in`/`inout` op
/// argument or via a triggered worker's `reads` list).
pub fn program_reads_buffer(m: &Manifest, prog_name: &str, buf_name: &str) -> bool {
    let Some(prog) = m.programs.get(prog_name) else {
        return false;
    };
    for call in &prog.calls {
        if let Some(op) = m.ops.get(&call.op) {
            for (param, arg) in op.params.iter().zip(call.args.iter()) {
                if matches!(param.dir(), Some(Dir::In | Dir::InOut)) {
                    if let CallArg::Buf { buf, .. } = arg {
                        if buf == buf_name {
                            return true;
                        }
                    }
                }
            }
        }
        if let Some(ref wname) = call.triggers_worker {
            if let Some(w) = m.workers.get(wname) {
                if w.reads.iter().any(|b| b == buf_name) {
                    return true;
                }
            }
        }
    }
    false
}
