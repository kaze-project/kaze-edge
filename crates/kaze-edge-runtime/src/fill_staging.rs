//! Zero-alloc pre-projected async step staging (`StepFillPlan`, `RaggedBatchFills`),
//! borrowed history tail views (`HistoryTail`), and program step-variable builders.

use std::collections::BTreeMap;

use kaze_edge_exec::{Engine, ExecMemory};
use kaze_edge_manifest::{
    normalize_vars, ConstValue, DType, Dim, EvalEnv, Fill, GraphMode, Manifest, Protocol, VarRole,
};

use crate::engine_load::dtype_elems_for_bytes;
use crate::sampler::SamplingParams;

fn resolve_media_var_value(buckets: &[u64], graph_mode: GraphMode, max: u64, raw: u64, for_graph: bool) -> u64 {
    let should_snap =
        !buckets.is_empty() && (graph_mode == GraphMode::UpdateNode || (for_graph && graph_mode == GraphMode::Bucket));
    if should_snap {
        let clamped = raw.clamp(1, max.max(1));
        buckets.iter().copied().filter(|&b| b >= clamped).min().map_or(max.max(1), |b| b.min(max.max(1)))
    } else {
        raw.min(max)
    }
}

/// Populates runtime `vars` tailored to `prog_name` via canonical [`Protocol::build_vars_for_program`]
/// (falling back to [`kaze_edge_manifest::normalize_vars`] for non-protocol manifests), including
/// default values (`0` or snapped bucket) for any declared `VarRole::{NumMedia, MediaTokens}`.
pub fn build_step_vars_for_program(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
) -> BTreeMap<String, u64> {
    build_step_vars_for_program_with_media(
        manifest,
        protocol,
        prog_name,
        total_tokens,
        num_seqs,
        max_context,
        None,
        None,
    )
}

/// Populates runtime `vars` tailored to `prog_name`, including explicit `VarRole::NumMedia` and
/// `VarRole::MediaTokens` values for multimodal prefill and vision encoding programs.
#[allow(clippy::too_many_arguments)]
pub fn build_step_vars_for_program_with_media(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
    num_media: Option<u64>,
    media_tokens: Option<u64>,
) -> BTreeMap<String, u64> {
    let for_graph = prog_name.and_then(|p| manifest.programs.get(p)).is_none_or(|p| p.graph);
    if let Some(proto) = protocol {
        let mut vars = if let Some(pname) = prog_name {
            proto.build_vars_for_program(pname, total_tokens, num_seqs, max_context)
        } else {
            proto.build_vars_with_mode(total_tokens, num_seqs, max_context, true)
        };
        if let Some(ref nm) = proto.num_media {
            let val = resolve_media_var_value(&nm.buckets, nm.graph_mode, nm.max, num_media.unwrap_or(0), for_graph);
            vars.insert(nm.name.clone(), val);
        }
        if let Some(ref mt) = proto.media_tokens {
            let val = resolve_media_var_value(&mt.buckets, mt.graph_mode, mt.max, media_tokens.unwrap_or(0), for_graph);
            vars.insert(mt.name.clone(), val);
        }
        return vars;
    }
    let mut raw = BTreeMap::new();
    let mut media_overrides: Vec<(String, u64)> = Vec::new();
    for (vname, vspec) in &manifest.vars {
        match vspec.role {
            Some(VarRole::TotalTokens) => {
                raw.insert(vname.clone(), total_tokens);
            }
            Some(VarRole::NumSeqs) => {
                raw.insert(vname.clone(), num_seqs);
            }
            Some(VarRole::MaxContext) => {
                raw.insert(vname.clone(), max_context);
            }
            Some(VarRole::NumMedia) => {
                let val = resolve_media_var_value(
                    &vspec.buckets,
                    vspec.graph_mode,
                    vspec.max,
                    num_media.unwrap_or(0),
                    for_graph,
                );
                media_overrides.push((vname.clone(), val));
            }
            Some(VarRole::MediaTokens) => {
                let val = resolve_media_var_value(
                    &vspec.buckets,
                    vspec.graph_mode,
                    vspec.max,
                    media_tokens.unwrap_or(0),
                    for_graph,
                );
                media_overrides.push((vname.clone(), val));
            }
            None => {}
        }
    }
    let mut vars = normalize_vars(manifest, &raw, for_graph);
    for (k, v) in media_overrides {
        vars.insert(k, v);
    }
    vars
}

/// Populates runtime `vars` tailored to a multimodal `encode_vision` program (`NumMedia`,
/// `MediaTokens`, plus step variables if referenced).
pub fn build_vision_vars(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    prog_name: Option<&str>,
    num_media: u64,
    media_tokens: u64,
) -> BTreeMap<String, u64> {
    let eff_tokens = media_tokens.max(1);
    build_step_vars_for_program_with_media(
        manifest,
        protocol,
        prog_name,
        eff_tokens,
        1,
        eff_tokens,
        Some(num_media),
        Some(media_tokens),
    )
}

/// Populates graph-safe runtime `vars` via canonical [`kaze_edge_manifest::normalize_vars`].
/// Prefer [`build_step_vars_for_program`] when the target program name is known so eager (`graph: false`)
/// programs preserve exact `GraphMode::Bucket` values.
#[cfg(test)]
pub fn build_step_vars(
    manifest: &Manifest,
    total_tokens: u64,
    num_seqs: u64,
    max_context: u64,
) -> BTreeMap<String, u64> {
    build_step_vars_for_program(manifest, None, None, total_tokens, num_seqs, max_context)
}

// ---------------------------------------------------------------------------
// Zero-Alloc Pre-Projected Step Fill Plan & Borrowed History Tail
// ---------------------------------------------------------------------------

/// Borrowed zero-copy view of a token history suffix `[base_pos .. base_pos + prefix.len() + extra.len())`,
/// eliminating per-step `Vec<i64>::clone()+push` allocations for `Fill::NgramIds`.
#[derive(Debug, Clone, Copy)]
pub struct HistoryTail<'a> {
    pub base_pos: usize,
    pub prefix: &'a [i64],
    pub extra: &'a [i64],
}

impl<'a> HistoryTail<'a> {
    /// Views an entire history slice starting at position 0.
    pub fn from_full(history: &'a [i64]) -> Self {
        Self { base_pos: 0, prefix: history, extra: &[] }
    }

    /// Views the last `keep_prefix` elements of `prefix` followed logically by `extra`
    /// (e.g. `&[emit_tok]` during decode or the current prefill chunk slice) without cloning.
    pub fn tail_with_extra(prefix: &'a [i64], extra: &'a [i64], keep_prefix: usize) -> Self {
        let start = prefix.len().saturating_sub(keep_prefix);
        Self { base_pos: start, prefix: &prefix[start..], extra }
    }

    /// Returns the token at absolute position `abs_pos` (`0` if out of range / negative).
    #[inline]
    pub fn token_at(&self, abs_pos: isize) -> i64 {
        if abs_pos < 0 {
            return 0;
        }
        let p = abs_pos as usize;
        if p < self.base_pos {
            return 0;
        }
        let rel = p - self.base_pos;
        if rel < self.prefix.len() {
            self.prefix[rel]
        } else {
            let erel = rel - self.prefix.len();
            self.extra.get(erel).copied().unwrap_or(0)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionLayout {
    /// 1D `[total_tokens]`.
    Flat,
    /// 2D `[W, total_tokens]` (axis-major: `[t_0..t_{N-1}, h_0..h_{N-1}, w_0..w_{N-1}]`).
    AxisMajor { axes: usize },
    /// 2D `[total_tokens, W]` (token-major: `[t_0, h_0, w_0, t_1, h_1, w_1, ...]`).
    TokenMajor { axes: usize },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum TargetFillCache {
    #[default]
    Empty,
    ValidOnes(usize),
    MediaMaskZeros(usize),
    I32Vec(Vec<i32>),
    U32Vec(Vec<u32>),
    UsizeVec(Vec<usize>),
    U64Vec(Vec<u64>),
    PageTable {
        stride: usize,
        rows: Vec<Vec<u32>>,
        row0_high_water: usize,
        max_page_id: Option<u32>,
    },
}

#[derive(Debug, Clone)]
struct FillTarget {
    name: String,
    fill: Fill,
    dtype: DType,
    cap_bytes: u64,
    cap_elems: usize,
    width: usize,
    pos_layout: PositionLayout,
    reset_before_exec: bool,
    cache: TargetFillCache,
}

/// Borrowed per-sequence and per-token inputs for ragged multi-slot (`B >= 1`), 3D mRoPE,
/// and multimodal `StepFillPlan` staging.
#[derive(Debug, Clone, Copy)]
pub struct RaggedBatchFills<'a> {
    /// Flat query token IDs across all sequences (`total_tokens`).
    pub tokens: &'a [i64],
    /// Flat 1D position indices (`total_tokens`). Used when `positions_3d` is `None`.
    pub positions: &'a [i32],
    /// Optional 3D mRoPE `[t, h, w]` coordinates (`total_tokens`), staged independently per axis
    /// for 2D `[3, T]` or `[T, 3]` `Fill::Position` buffers.
    pub positions_3d: Option<&'a [[i32; 3]]>,
    /// Per-sequence 1-based physical slot IDs (`num_seqs`, e.g. `[1, 2, 3, 4]`).
    pub slots: &'a [i32],
    /// Per-sequence total context lengths including the current step (`num_seqs`).
    pub seq_lens: &'a [i32],
    /// Cumulative token offsets per sequence (`num_seqs + 1`, e.g. `[0, 1, 2, 3, 4]`).
    pub cu_seqlens: &'a [i32],
    /// Optional per-row validity mask (`total_tokens`; empty defaults to all `1`s).
    pub valid_mask: &'a [u8],
    /// Per-sequence physical KV page tables (`num_seqs` slices of physical page IDs).
    pub page_tables: &'a [&'a [u32]],
    /// Optional per-sequence recurrent state line indices (`num_seqs`; empty falls back to `slots`).
    pub line_tables: &'a [i32],
    /// Optional per-token sequence index map (`total_tokens`; empty inferred from `cu_seqlens`).
    pub token_to_seq: &'a [i32],
    /// Per-sequence borrowed token history tails (`num_seqs`) for `Fill::NgramIds`.
    pub histories: &'a [HistoryTail<'a>],
    /// Per-sequence sampling parameters (`num_seqs`, or 1 broadcast to all sequences).
    pub samplings: &'a [SamplingParams],
    /// Optional raw multimodal pixel payload bytes for `Fill::MediaPixels`.
    pub media_pixels: Option<&'a [u8]>,
    /// Optional flattened multimodal grid descriptors (e.g. `[t, h, w]` per item) for `Fill::MediaGrid`.
    pub media_grid: Option<&'a [i32]>,
    /// Optional per-token multimodal placeholder mask (`total_tokens`, `0` = text, non-zero = media) for `Fill::MediaMask`.
    pub media_mask: Option<&'a [u8]>,
}

fn infer_position_layout(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    shape: &[Dim],
    shape_env: &EvalEnv<'_>,
) -> PositionLayout {
    if shape.len() != 2 {
        return PositionLayout::Flat;
    }
    let is_total_tokens_dim = |d: &Dim| -> bool {
        if let Dim::Ident(id) = d {
            if protocol.and_then(|p| p.total_tokens.as_ref()).is_some_and(|tt| tt.name == *id) {
                return true;
            }
            if manifest.vars.get(id).is_some_and(|v| v.role == Some(VarRole::TotalTokens)) {
                return true;
            }
        }
        false
    };
    if is_total_tokens_dim(&shape[0]) && !is_total_tokens_dim(&shape[1]) {
        let axes = shape[1].eval(shape_env).unwrap_or(1).max(1) as usize;
        PositionLayout::TokenMajor { axes }
    } else {
        let axes = shape[0].eval(shape_env).unwrap_or(1).max(1) as usize;
        PositionLayout::AxisMajor { axes }
    }
}

/// Pre-projected reusable staging plan over `Protocol::fills` (zero per-step `manifest.buffers`
/// `BTreeMap` rebuild, dirty-tracked scalar fills, ragged multi-slot `B > 1` + 3D mRoPE +
/// multimodal `Media*` staging, and zero-alloc `Engine::stage_fill_async` on `lanes[0].stream`).
#[derive(Debug, Clone)]
pub struct StepFillPlan {
    targets: Vec<FillTarget>,
    ngram_width: usize,
    kv_page_tokens: usize,
    pub(crate) last_max_page_id: Option<u32>,
    scratch: Vec<u8>,
}

impl StepFillPlan {
    /// Pre-projects all runtime input `Fill` buffers once from `Protocol::fills` (or `manifest.buffers`
    /// for non-protocol manifests) using `resolved_calib` (falling back to manifest defaults when `None`)
    /// and resolves buffer capacities via `buf_bytes`.
    pub fn from_sizes_with_calib<G>(
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        resolved_calib: Option<&BTreeMap<String, ConstValue>>,
        buf_bytes: G,
    ) -> Self
    where
        G: Fn(&str) -> Option<u64>,
    {
        let empty_vars = BTreeMap::new();
        let calib_defaults: BTreeMap<String, ConstValue>;
        let calib_ref: &BTreeMap<String, ConstValue> = match resolved_calib {
            Some(c) => c,
            None => {
                calib_defaults = manifest.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect();
                &calib_defaults
            }
        };
        let shape_env = EvalEnv { constants: &manifest.constants, vars: &empty_vars, calib: calib_ref };
        let mut targets = Vec::new();
        let mut ngram_width = protocol.and_then(|p| p.ngram_width).unwrap_or(1).max(1);
        let mut seen_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

        let is_staged_input = |fill: Fill| -> bool {
            matches!(
                fill,
                Fill::InputTokens
                    | Fill::Position
                    | Fill::Valid
                    | Fill::Slot
                    | Fill::SeqLen
                    | Fill::CuSeqlens
                    | Fill::NgramIds
                    | Fill::Temperature
                    | Fill::TopK
                    | Fill::TopP
                    | Fill::MinP
                    | Fill::Seed
                    | Fill::PageTable
                    | Fill::LineTable
                    | Fill::TokenToSeq
                    | Fill::MediaPixels
                    | Fill::MediaGrid
                    | Fill::MediaMask
            )
        };

        if let Some(proto) = protocol {
            for (&fill, fb) in &proto.fills {
                if !is_staged_input(fill) {
                    continue;
                }
                let cap_bytes = buf_bytes(&fb.name).unwrap_or(0);
                let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(fb.dtype, cap_bytes).max(1) } else { 1 };
                let pos_layout = if fill == Fill::Position {
                    infer_position_layout(manifest, Some(proto), &fb.shape, &shape_env)
                } else {
                    PositionLayout::Flat
                };
                let width = match fill {
                    Fill::Position => match pos_layout {
                        PositionLayout::Flat => 1,
                        PositionLayout::AxisMajor { axes } | PositionLayout::TokenMajor { axes } => axes,
                    },
                    Fill::NgramIds => {
                        let w = proto.ngram_width.unwrap_or(fb.width as usize).max(1);
                        ngram_width = ngram_width.max(w);
                        w
                    }
                    Fill::PageTable | Fill::MediaGrid => (fb.width as usize).max(1),
                    _ => 1,
                };
                seen_names.insert(fb.name.clone());
                let reset_before_exec = manifest.buffers.get(&fb.name).is_some_and(|b| b.reset_before_exec.is_some());
                targets.push(FillTarget {
                    name: fb.name.clone(),
                    fill,
                    dtype: fb.dtype,
                    cap_bytes,
                    cap_elems,
                    width,
                    pos_layout,
                    reset_before_exec,
                    cache: TargetFillCache::Empty,
                });
            }
            // Also target `domain.index_into` page/line tables that omit an explicit `fill` role.
            for tbl in &proto.page_tables {
                if seen_names.insert(tbl.name.clone()) {
                    let cap_bytes = buf_bytes(&tbl.name).unwrap_or(0);
                    let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(tbl.dtype, cap_bytes).max(1) } else { 1 };
                    let width = if tbl.shape.len() >= 2 {
                        tbl.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize
                    } else {
                        1
                    };
                    let reset_before_exec =
                        manifest.buffers.get(&tbl.name).is_some_and(|b| b.reset_before_exec.is_some());
                    targets.push(FillTarget {
                        name: tbl.name.clone(),
                        fill: Fill::PageTable,
                        dtype: tbl.dtype,
                        cap_bytes,
                        cap_elems,
                        width,
                        pos_layout: PositionLayout::Flat,
                        reset_before_exec,
                        cache: TargetFillCache::Empty,
                    });
                }
            }
            for tbl in &proto.line_tables {
                if seen_names.insert(tbl.name.clone()) {
                    let cap_bytes = buf_bytes(&tbl.name).unwrap_or(0);
                    let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(tbl.dtype, cap_bytes).max(1) } else { 1 };
                    let reset_before_exec =
                        manifest.buffers.get(&tbl.name).is_some_and(|b| b.reset_before_exec.is_some());
                    targets.push(FillTarget {
                        name: tbl.name.clone(),
                        fill: Fill::LineTable,
                        dtype: tbl.dtype,
                        cap_bytes,
                        cap_elems,
                        width: 1,
                        pos_layout: PositionLayout::Flat,
                        reset_before_exec,
                        cache: TargetFillCache::Empty,
                    });
                }
            }
        } else {
            for (bname, bspec) in &manifest.buffers {
                let Some(fill) = bspec.fill else {
                    continue;
                };
                if !is_staged_input(fill) {
                    continue;
                }
                let cap_bytes = buf_bytes(bname).unwrap_or(0);
                let cap_elems = if cap_bytes > 0 { dtype_elems_for_bytes(bspec.dtype, cap_bytes).max(1) } else { 1 };
                let pos_layout = if fill == Fill::Position {
                    infer_position_layout(manifest, None, &bspec.shape, &shape_env)
                } else {
                    PositionLayout::Flat
                };
                let width = match fill {
                    Fill::Position => match pos_layout {
                        PositionLayout::Flat => 1,
                        PositionLayout::AxisMajor { axes } | PositionLayout::TokenMajor { axes } => axes,
                    },
                    Fill::NgramIds => {
                        let w = bspec.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize;
                        ngram_width = ngram_width.max(w);
                        w
                    }
                    Fill::PageTable | Fill::MediaGrid if bspec.shape.len() >= 2 => {
                        bspec.shape.last().and_then(|d| d.eval(&shape_env).ok()).unwrap_or(1).max(1) as usize
                    }
                    _ => 1,
                };
                targets.push(FillTarget {
                    name: bname.clone(),
                    fill,
                    dtype: bspec.dtype,
                    cap_bytes,
                    cap_elems,
                    width,
                    pos_layout,
                    reset_before_exec: bspec.reset_before_exec.is_some(),
                    cache: TargetFillCache::Empty,
                });
            }
        }

        let kv_page_tokens =
            usize::try_from(crate::engine_load::kv_page_tokens(manifest, protocol)).unwrap_or(1).max(1);
        Self { targets, ngram_width, kv_page_tokens, last_max_page_id: None, scratch: Vec::with_capacity(256) }
    }

    /// Pre-projects all runtime input `Fill` buffers once using manifest default calibration values.
    pub fn from_sizes<G>(manifest: &Manifest, protocol: Option<&Protocol>, buf_bytes: G) -> Self
    where
        G: Fn(&str) -> Option<u64>,
    {
        Self::from_sizes_with_calib(manifest, protocol, None, buf_bytes)
    }

    /// Pre-projects all runtime input `Fill` buffers once from a live [`ExecMemory`] using
    /// explicit resolved calibration constants.
    pub fn new_with_calib(
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        resolved_calib: &BTreeMap<String, ConstValue>,
        mem: &dyn ExecMemory,
    ) -> Self {
        Self::from_sizes_with_calib(manifest, protocol, Some(resolved_calib), |bname| {
            mem.buffer(bname).map(|a| a.bytes)
        })
    }

    /// Pre-projects all runtime input `Fill` buffers once from a live [`Engine`] using its
    /// resolved calibration constants (`engine.resolved_calib`).
    pub fn from_engine(engine: &Engine) -> Self {
        Self::new_with_calib(engine.manifest(), engine.protocol(), &engine.resolved_calib, engine.memory())
    }

    /// Pre-projects all runtime input `Fill` buffers once from a live [`ExecMemory`].
    pub fn new(manifest: &Manifest, protocol: Option<&Protocol>, mem: &dyn ExecMemory) -> Self {
        Self::from_sizes(manifest, protocol, |bname| mem.buffer(bname).map(|a| a.bytes))
    }

    /// Returns the required `NgramIds` history window width (`>= 1`).
    #[inline]
    pub fn ngram_width(&self) -> usize {
        self.ngram_width
    }

    /// Returns `true` if this fill plan contains a target buffer for `fill`.
    #[inline]
    pub fn has_fill(&self, fill: Fill) -> bool {
        self.targets.iter().any(|t| t.fill == fill)
    }

    /// Returns the number of positional axes declared by `Fill::Position` (`1` for 1D RoPE,
    /// `3` for 3D mRoPE `[3, T]` or `[T, 3]`).
    #[inline]
    pub fn position_axes(&self) -> usize {
        self.targets.iter().find(|t| t.fill == Fill::Position).map_or(1, |t| t.width.max(1))
    }

    /// Returns the projected byte capacity for the target buffer matching `fill`, if any.
    #[inline]
    pub fn fill_capacity_bytes(&self, fill: Fill) -> Option<u64> {
        self.targets.iter().find(|t| t.fill == fill).map(|t| t.cap_bytes)
    }

    /// Returns the projected element width / inner stride for the target buffer matching `fill`.
    #[inline]
    pub fn fill_width(&self, fill: Fill) -> Option<usize> {
        self.targets.iter().find(|t| t.fill == fill).map(|t| t.width)
    }

    /// Clears dirty-tracked cached fills (MUST be called after `Engine::reset_sequence_state`,
    /// which zeroes `Input` buffers on device/host).
    #[inline]
    pub fn invalidate_cache(&mut self) {
        self.last_max_page_id = None;
        for t in &mut self.targets {
            t.cache = TargetFillCache::Empty;
        }
    }

    /// Stages all dynamic and dirty scalar fills asynchronously onto `engine`'s `lanes[0].stream`
    /// via [`Engine::stage_fill_async`] (zero legacy-stream sync barriers and zero steady-state
    /// heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_async(
        &mut self,
        engine: &mut Engine,
        tokens: &[i64],
        positions: &[i32],
        seq_len: i32,
        seqs: usize,
        rows_per_seq: usize,
        history: HistoryTail<'_>,
        sampling: SamplingParams,
    ) -> Result<(), String> {
        let max_pos_ctx = positions.iter().copied().max().map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
        let max_ctx_tokens = (seq_len.max(0) as u64).max(max_pos_ctx).saturating_mul(seqs.max(1) as u64);
        ensure_paged_backings_pinned_if_overflow(engine, Some(max_ctx_tokens), None)?;
        self.stage_with_writer(
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            tokens,
            positions,
            seq_len,
            seqs,
            rows_per_seq,
            history,
            sampling,
        )
    }

    /// Stages a ragged multi-slot (`B >= 1`), 3D mRoPE, and/or multimodal batch asynchronously
    /// onto `engine`'s `lanes[0].stream` via [`Engine::stage_fill_async`].
    pub fn stage_ragged_batch_async(
        &mut self,
        engine: &mut Engine,
        fills: &RaggedBatchFills<'_>,
    ) -> Result<(), String> {
        self.stage_ragged_batch_with_writer(
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            fills,
        )?;
        let (ctx_opt, pid_opt) = if let Some(max_pid) = self.last_max_page_id.filter(|_| !fills.page_tables.is_empty())
        {
            (None, Some(max_pid))
        } else {
            let max_sl = fills.seq_lens.iter().copied().max().unwrap_or(0).max(0) as u64;
            let max_pos_1d =
                fills.positions.iter().copied().max().map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
            let max_pos_3d = fills
                .positions_3d
                .and_then(|p3| p3.iter().map(|p| p[0]).max())
                .map_or(0u64, |p| (p.max(0) as u64).saturating_add(1));
            let seqs = fills.seq_lens.len().max(fills.slots.len()).max(1) as u64;
            (Some(max_sl.max(max_pos_1d).max(max_pos_3d).saturating_mul(seqs)), None)
        };
        ensure_paged_backings_pinned_if_overflow(engine, ctx_opt, pid_opt)
    }

    /// Stages ONLY multimodal vision encoder inputs (`Fill::MediaPixels`, `Fill::MediaGrid`)
    /// asynchronously onto `engine`'s `lanes[0].stream`.
    pub fn stage_vision_async(
        &mut self,
        engine: &mut Engine,
        media_pixels: Option<&[u8]>,
        media_grid: Option<&[i32]>,
    ) -> Result<(), String> {
        self.stage_vision_with_writer(
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            media_pixels,
            media_grid,
        )
    }

    /// Generic vision encoder input staging driver over an arbitrary writer.
    pub fn stage_vision_with_writer<F>(
        &mut self,
        mut write_buf: F,
        media_pixels: Option<&[u8]>,
        media_grid: Option<&[i32]>,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        for t in &self.targets {
            match t.fill {
                Fill::MediaPixels => {
                    if let Some(raw) = media_pixels {
                        if t.cap_bytes > 0 && (raw.len() as u64) > t.cap_bytes {
                            return Err(format!(
                                "media_pixels payload ({} B) exceeds buffer `{}` capacity ({} B)",
                                raw.len(),
                                t.name,
                                t.cap_bytes
                            ));
                        }
                        if !raw.is_empty() {
                            write_buf(&t.name, raw)?;
                        }
                    }
                }
                Fill::MediaGrid => {
                    if let Some(grid) = media_grid {
                        if grid.len() > t.cap_elems {
                            return Err(format!(
                                "media_grid length ({}) exceeds buffer `{}` capacity ({} elems)",
                                grid.len(),
                                t.name,
                                t.cap_elems
                            ));
                        }
                        if !grid.is_empty() {
                            self.scratch.clear();
                            reserve_dtype_bytes(t.dtype, grid.len(), &mut self.scratch);
                            for &g in grid {
                                push_int_le(t.dtype, i64::from(g), &mut self.scratch)?;
                            }
                            write_buf(&t.name, &self.scratch)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Generic ragged multi-slot / 3D mRoPE / multimodal staging driver over an arbitrary writer.
    pub fn stage_ragged_batch_with_writer<F>(
        &mut self,
        mut write_buf: F,
        fills: &RaggedBatchFills<'_>,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        let n = fills.tokens.len();
        let seqs = fills
            .seq_lens
            .len()
            .max(fills.slots.len())
            .max(fills.page_tables.len())
            .max(fills.line_tables.len())
            .max(fills.cu_seqlens.len().saturating_sub(1))
            .max(1);

        let seq_of_row = |row_idx: usize| -> usize {
            if let Some(&s) = fills.token_to_seq.get(row_idx) {
                return (s.max(0) as usize).min(seqs - 1);
            }
            if fills.cu_seqlens.len() > seqs {
                let r = row_idx as i32;
                for s in 0..seqs {
                    if r >= fills.cu_seqlens[s] && r < fills.cu_seqlens[s + 1] {
                        return s;
                    }
                }
                return seqs - 1;
            }
            let rps = (n / seqs).max(1);
            (row_idx / rps).min(seqs - 1)
        };

        let StepFillPlan { targets, last_max_page_id, scratch, .. } = self;
        for t in targets.iter_mut() {
            match t.fill {
                Fill::InputTokens => {
                    if !fills.tokens.is_empty() {
                        encode_ints_into(t.dtype, fills.tokens, scratch)?;
                        write_buf(&t.name, scratch)?;
                    }
                }
                Fill::Position => {
                    if let Some(pos3d) = fills.positions_3d {
                        if !pos3d.is_empty() {
                            scratch.clear();
                            match t.pos_layout {
                                PositionLayout::Flat => {
                                    reserve_dtype_bytes(t.dtype, pos3d.len(), scratch);
                                    for p in pos3d {
                                        push_int_le(t.dtype, i64::from(p[0]), scratch)?;
                                    }
                                }
                                PositionLayout::AxisMajor { axes } => {
                                    reserve_dtype_bytes(t.dtype, pos3d.len().saturating_mul(axes), scratch);
                                    for axis in 0..axes {
                                        for p in pos3d {
                                            let v = if axis < 3 { p[axis] } else { p[0] };
                                            push_int_le(t.dtype, i64::from(v), scratch)?;
                                        }
                                    }
                                }
                                PositionLayout::TokenMajor { axes } => {
                                    reserve_dtype_bytes(t.dtype, pos3d.len().saturating_mul(axes), scratch);
                                    for p in pos3d {
                                        for axis in 0..axes {
                                            let v = if axis < 3 { p[axis] } else { p[0] };
                                            push_int_le(t.dtype, i64::from(v), scratch)?;
                                        }
                                    }
                                }
                            }
                            write_buf(&t.name, scratch)?;
                        }
                    } else if !fills.positions.is_empty() {
                        scratch.clear();
                        match t.pos_layout {
                            PositionLayout::Flat => {
                                reserve_dtype_bytes(t.dtype, fills.positions.len(), scratch);
                                for &p in fills.positions {
                                    push_int_le(t.dtype, i64::from(p), scratch)?;
                                }
                            }
                            PositionLayout::AxisMajor { axes } => {
                                reserve_dtype_bytes(t.dtype, fills.positions.len().saturating_mul(axes), scratch);
                                for _ in 0..axes {
                                    for &p in fills.positions {
                                        push_int_le(t.dtype, i64::from(p), scratch)?;
                                    }
                                }
                            }
                            PositionLayout::TokenMajor { axes } => {
                                reserve_dtype_bytes(t.dtype, fills.positions.len().saturating_mul(axes), scratch);
                                for &p in fills.positions {
                                    for _ in 0..axes {
                                        push_int_le(t.dtype, i64::from(p), scratch)?;
                                    }
                                }
                            }
                        }
                        write_buf(&t.name, scratch)?;
                    }
                }
                Fill::Valid => {
                    if !fills.valid_mask.is_empty() {
                        let cnt = fills.valid_mask.len().min(t.cap_elems);
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for &v in &fills.valid_mask[..cnt] {
                            push_int_le(t.dtype, i64::from(v), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        t.cache = TargetFillCache::Empty;
                    } else if n > 0 {
                        let cnt = n.min(t.cap_elems);
                        if t.reset_before_exec || t.cache != TargetFillCache::ValidOnes(cnt) {
                            encode_int_repeat_into(t.dtype, 1, cnt, scratch)?;
                            write_buf(&t.name, scratch)?;
                            if !t.reset_before_exec {
                                t.cache = TargetFillCache::ValidOnes(cnt);
                            }
                        }
                    }
                }
                Fill::Slot => {
                    let cnt = seqs.min(t.cap_elems);
                    let slot_at = |s: usize| fills.slots.get(s).copied().unwrap_or((s + 1) as i32);
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == slot_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, i64::from(slot_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::I32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(slot_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::I32Vec((0..cnt).map(slot_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::SeqLen => {
                    let cnt = seqs.min(t.cap_elems);
                    scratch.clear();
                    reserve_dtype_bytes(t.dtype, cnt, scratch);
                    let fallback = fills.seq_lens.last().copied().unwrap_or(1);
                    for s in 0..cnt {
                        let sl = fills.seq_lens.get(s).copied().unwrap_or(fallback);
                        push_int_le(t.dtype, i64::from(sl), scratch)?;
                    }
                    write_buf(&t.name, scratch)?;
                }
                Fill::CuSeqlens => {
                    let cnt = (seqs + 1).min(t.cap_elems);
                    let rps = (n / seqs).max(1);
                    let fallback = fills.cu_seqlens.last().copied().unwrap_or(n as i32);
                    let cu_at = |s: usize| -> i32 {
                        if !fills.cu_seqlens.is_empty() {
                            fills.cu_seqlens.get(s).copied().unwrap_or(fallback)
                        } else {
                            (s * rps) as i32
                        }
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == cu_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, i64::from(cu_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::I32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(cu_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::I32Vec((0..cnt).map(cu_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::PageTable => {
                    if !fills.page_tables.is_empty() {
                        // Treat a 1D `[max_pages]` page table during single-sequence (`seqs == 1`) execution
                        // as a single row of length `cap_elems` so all logical pages `0..pt.len()` are staged.
                        let stride =
                            if t.width <= 1 && seqs == 1 && t.cap_elems > 1 { t.cap_elems } else { t.width.max(1) };
                        let max_rows = (t.cap_elems / stride).max(1);
                        let row_cnt = seqs.min(max_rows);
                        for s in 0..row_cnt {
                            let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                            if stride > 1 && pt.len() > stride {
                                return Err(format!(
                                    "page_table for sequence {s} has {} pages exceeding buffer `{}` stride {stride}",
                                    pt.len(),
                                    t.name
                                ));
                            }
                        }
                        let cached_max = if !t.reset_before_exec {
                            match &t.cache {
                                TargetFillCache::PageTable { stride: cs, rows, max_page_id, .. }
                                    if *cs == stride
                                        && rows.len() == row_cnt
                                        && (0..row_cnt).all(|s| {
                                            let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                            if stride == 1 {
                                                let v = pt.first().copied().unwrap_or(0);
                                                rows[s].as_slice() == [v]
                                            } else {
                                                rows[s].as_slice() == pt
                                            }
                                        }) =>
                                {
                                    Some(*max_page_id)
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(m) = cached_max {
                            *last_max_page_id = m;
                        } else {
                            let prev_row0_hw = match &t.cache {
                                TargetFillCache::PageTable { row0_high_water, .. } => *row0_high_water,
                                _ => 0,
                            };
                            let mut observed_max: Option<u32> = None;
                            scratch.clear();
                            if row_cnt == 1 && stride > 1 && !t.reset_before_exec {
                                // Single-sequence fast path: write only `0..max(pt.len(), prev_row0_hw)`
                                // instead of encoding and H2D-copying the full `MAX_PAGES` stride every step,
                                // while zeroing any shrunk tail `[pt.len()..prev_row0_hw)` cleanly.
                                let pt = fills.page_tables.first().copied().unwrap_or(&[]);
                                let write_elems = pt.len().max(prev_row0_hw).min(stride);
                                if write_elems > 0 {
                                    reserve_dtype_bytes(t.dtype, write_elems, scratch);
                                    for &pid in pt {
                                        observed_max = Some(observed_max.map_or(pid, |m| m.max(pid)));
                                        push_int_le(t.dtype, i64::from(pid), scratch)?;
                                    }
                                    for _ in pt.len()..write_elems {
                                        push_int_le(t.dtype, 0, scratch)?;
                                    }
                                    write_buf(&t.name, scratch)?;
                                }
                            } else {
                                reserve_dtype_bytes(t.dtype, row_cnt.saturating_mul(stride), scratch);
                                for s in 0..row_cnt {
                                    let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                    if stride == 1 {
                                        let pid = pt.first().copied().unwrap_or(0);
                                        if !pt.is_empty() {
                                            observed_max = Some(observed_max.map_or(pid, |m| m.max(pid)));
                                        }
                                        push_int_le(t.dtype, i64::from(pid), scratch)?;
                                    } else {
                                        for p_idx in 0..stride {
                                            let pid = pt.get(p_idx).copied().unwrap_or(0);
                                            if p_idx < pt.len() {
                                                observed_max = Some(observed_max.map_or(pid, |m| m.max(pid)));
                                            }
                                            push_int_le(t.dtype, i64::from(pid), scratch)?;
                                        }
                                    }
                                }
                                write_buf(&t.name, scratch)?;
                            }
                            *last_max_page_id = observed_max;
                            if !t.reset_before_exec {
                                let new_row0_hw = if stride == 1 {
                                    1
                                } else {
                                    fills.page_tables.first().map_or(0, |pt| pt.len()).min(stride)
                                };
                                match &mut t.cache {
                                    TargetFillCache::PageTable { stride: cs, rows, row0_high_water, max_page_id } => {
                                        *cs = stride;
                                        *row0_high_water = new_row0_hw;
                                        *max_page_id = observed_max;
                                        rows.resize_with(row_cnt, Vec::new);
                                        for (s, dst_row) in rows.iter_mut().enumerate() {
                                            dst_row.clear();
                                            let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                            if stride == 1 {
                                                dst_row.push(pt.first().copied().unwrap_or(0));
                                            } else {
                                                dst_row.extend_from_slice(pt);
                                            }
                                        }
                                    }
                                    _ => {
                                        let rows = (0..row_cnt)
                                            .map(|s| {
                                                let pt = fills.page_tables.get(s).copied().unwrap_or(&[]);
                                                if stride == 1 {
                                                    vec![pt.first().copied().unwrap_or(0)]
                                                } else {
                                                    pt.to_vec()
                                                }
                                            })
                                            .collect();
                                        t.cache = TargetFillCache::PageTable {
                                            stride,
                                            rows,
                                            row0_high_water: new_row0_hw,
                                            max_page_id: observed_max,
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                Fill::LineTable => {
                    let src = if !fills.line_tables.is_empty() { fills.line_tables } else { fills.slots };
                    let cnt = seqs.min(t.cap_elems);
                    let line_at = |s: usize| src.get(s).copied().unwrap_or((s + 1) as i32);
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == line_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, i64::from(line_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::I32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(line_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::I32Vec((0..cnt).map(line_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::TokenToSeq => {
                    if n > 0 {
                        let cnt = n.min(t.cap_elems);
                        let tts_at = |i: usize| seq_of_row(i) as i32;
                        let cache_hit = !t.reset_before_exec
                            && matches!(&t.cache, TargetFillCache::I32Vec(v) if v.len() == cnt && (0..cnt).all(|i| v[i] == tts_at(i)));
                        if !cache_hit {
                            scratch.clear();
                            reserve_dtype_bytes(t.dtype, cnt, scratch);
                            for i in 0..cnt {
                                push_int_le(t.dtype, i64::from(tts_at(i)), scratch)?;
                            }
                            write_buf(&t.name, scratch)?;
                            if !t.reset_before_exec {
                                match &mut t.cache {
                                    TargetFillCache::I32Vec(v) => {
                                        v.clear();
                                        v.extend((0..cnt).map(tts_at));
                                    }
                                    _ => {
                                        t.cache = TargetFillCache::I32Vec((0..cnt).map(tts_at).collect());
                                    }
                                }
                            }
                        }
                    }
                }
                Fill::NgramIds => {
                    if n > 0 {
                        let w = t.width;
                        let w_isize = w as isize;
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, n.saturating_mul(w), scratch);
                        for i in 0..n {
                            let p = fills
                                .positions
                                .get(i)
                                .copied()
                                .or_else(|| fills.positions_3d.and_then(|p3| p3.get(i).map(|v| v[0])))
                                .unwrap_or(0);
                            let pi = p as isize;
                            let s_idx = seq_of_row(i);
                            let hist = fills.histories.get(s_idx).or_else(|| fills.histories.first());
                            for k in 0..w_isize {
                                let idx = pi + k - (w_isize - 1);
                                let tok = hist.map_or(0, |h| h.token_at(idx));
                                push_int_le(t.dtype, tok, scratch)?;
                            }
                        }
                        write_buf(&t.name, scratch)?;
                    }
                }
                Fill::Temperature => {
                    let cnt = seqs.min(t.cap_elems);
                    let temp_bits_at = |s: usize| -> u32 {
                        let sp = fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized();
                        let eff_temp = if sp.is_greedy() { 0.0_f32 } else { sp.temperature };
                        eff_temp.to_bits()
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == temp_bits_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_float_le(t.dtype, f32::from_bits(temp_bits_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(temp_bits_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U32Vec((0..cnt).map(temp_bits_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::TopK => {
                    let cnt = seqs.min(t.cap_elems);
                    let topk_at = |s: usize| -> usize {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .top_k
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::UsizeVec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == topk_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, topk_at(s) as i64, scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::UsizeVec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(topk_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::UsizeVec((0..cnt).map(topk_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::TopP => {
                    let cnt = seqs.min(t.cap_elems);
                    let topp_bits_at = |s: usize| -> u32 {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .top_p
                            .to_bits()
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == topp_bits_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_float_le(t.dtype, f32::from_bits(topp_bits_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(topp_bits_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U32Vec((0..cnt).map(topp_bits_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::MinP => {
                    let cnt = seqs.min(t.cap_elems);
                    let minp_bits_at = |s: usize| -> u32 {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .min_p
                            .to_bits()
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U32Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == minp_bits_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_float_le(t.dtype, f32::from_bits(minp_bits_at(s)), scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U32Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(minp_bits_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U32Vec((0..cnt).map(minp_bits_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::Seed => {
                    let cnt = seqs.min(t.cap_elems);
                    let seed_at = |s: usize| -> u64 {
                        fills
                            .samplings
                            .get(s)
                            .or_else(|| fills.samplings.first())
                            .copied()
                            .unwrap_or_default()
                            .sanitized()
                            .seed
                    };
                    let cache_hit = !t.reset_before_exec
                        && matches!(&t.cache, TargetFillCache::U64Vec(v) if v.len() == cnt && (0..cnt).all(|s| v[s] == seed_at(s)));
                    if !cache_hit {
                        scratch.clear();
                        reserve_dtype_bytes(t.dtype, cnt, scratch);
                        for s in 0..cnt {
                            push_int_le(t.dtype, seed_at(s) as i64, scratch)?;
                        }
                        write_buf(&t.name, scratch)?;
                        if !t.reset_before_exec {
                            match &mut t.cache {
                                TargetFillCache::U64Vec(v) => {
                                    v.clear();
                                    v.extend((0..cnt).map(seed_at));
                                }
                                _ => {
                                    t.cache = TargetFillCache::U64Vec((0..cnt).map(seed_at).collect());
                                }
                            }
                        }
                    }
                }
                Fill::MediaPixels => {
                    if let Some(raw) = fills.media_pixels {
                        if t.cap_bytes > 0 && (raw.len() as u64) > t.cap_bytes {
                            return Err(format!(
                                "media_pixels payload ({} B) exceeds buffer `{}` capacity ({} B)",
                                raw.len(),
                                t.name,
                                t.cap_bytes
                            ));
                        }
                        if !raw.is_empty() {
                            write_buf(&t.name, raw)?;
                        }
                    }
                }
                Fill::MediaGrid => {
                    if let Some(grid) = fills.media_grid {
                        if grid.len() > t.cap_elems {
                            return Err(format!(
                                "media_grid length ({}) exceeds buffer `{}` capacity ({} elems)",
                                grid.len(),
                                t.name,
                                t.cap_elems
                            ));
                        }
                        if !grid.is_empty() {
                            scratch.clear();
                            reserve_dtype_bytes(t.dtype, grid.len(), scratch);
                            for &g in grid {
                                push_int_le(t.dtype, i64::from(g), scratch)?;
                            }
                            write_buf(&t.name, scratch)?;
                        }
                    }
                }
                Fill::MediaMask => {
                    if let Some(mask) = fills.media_mask {
                        let cnt = mask.len().min(t.cap_elems);
                        if cnt > 0 {
                            scratch.clear();
                            reserve_dtype_bytes(t.dtype, cnt, scratch);
                            for &m in &mask[..cnt] {
                                push_int_le(t.dtype, i64::from(m), scratch)?;
                            }
                            write_buf(&t.name, scratch)?;
                            t.cache = TargetFillCache::Empty;
                        }
                    } else if n > 0 {
                        let cnt = n.min(t.cap_elems);
                        if t.reset_before_exec || t.cache != TargetFillCache::MediaMaskZeros(cnt) {
                            encode_int_repeat_into(t.dtype, 0, cnt, scratch)?;
                            write_buf(&t.name, scratch)?;
                            if !t.reset_before_exec {
                                t.cache = TargetFillCache::MediaMaskZeros(cnt);
                            }
                        }
                    }
                }
                Fill::StateCapacity
                | Fill::OffloadPolicy
                | Fill::OutputTokens
                | Fill::AcceptedCount
                | Fill::Logits
                | Fill::CacheSlotOwner
                | Fill::MediaEmbeds => {}
            }
        }
        Ok(())
    }

    /// Generic staging driver over an arbitrary writer (delegates directly to
    /// [`Self::stage_ragged_batch_with_writer`] so single-sequence and ragged paths stay in lockstep).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_with_writer<F>(
        &mut self,
        write_buf: F,
        tokens: &[i64],
        positions: &[i32],
        seq_len: i32,
        seqs: usize,
        rows_per_seq: usize,
        history: HistoryTail<'_>,
        sampling: SamplingParams,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        let seqs = seqs.max(1);
        let rps = rows_per_seq.max(1);
        let single_cu = [0i32, rps as i32];
        let multi_cu: Vec<i32> = if seqs > 1 { (0..=seqs).map(|s| (s * rps) as i32).collect() } else { Vec::new() };
        let cu_seqlens: &[i32] = if seqs == 1 { &single_cu } else { &multi_cu };
        let seq_lens = [seq_len];
        let histories = [history];
        let samplings = [sampling];
        let auto_page_tables: Vec<Vec<u32>> = if self.has_fill(Fill::PageTable) {
            let max_pos_end = positions.iter().copied().max().map_or(0usize, |p| (p.max(0) as usize).saturating_add(1));
            let eff_seq_len = (seq_len.max(0) as usize).max(max_pos_end).max(rps);
            let pages_per_seq = eff_seq_len.div_ceil(self.kv_page_tokens.max(1)).max(1);
            (0..seqs)
                .map(|s| {
                    let base = s.saturating_mul(pages_per_seq);
                    (0..pages_per_seq).map(|p| (base + p) as u32).collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let auto_pt_slices: Vec<&[u32]> = auto_page_tables.iter().map(Vec::as_slice).collect();
        let ragged = RaggedBatchFills {
            tokens,
            positions,
            positions_3d: None,
            slots: &[],
            seq_lens: &seq_lens,
            cu_seqlens,
            valid_mask: &[],
            page_tables: &auto_pt_slices,
            line_tables: &[],
            token_to_seq: &[],
            histories: &histories,
            samplings: &samplings,
            media_pixels: None,
            media_grid: None,
            media_mask: None,
        };
        self.stage_ragged_batch_with_writer(write_buf, &ragged)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn populate_step_fills(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    mem: &mut dyn ExecMemory,
    tokens: &[i64],
    positions: &[i32],
    seq_len: i32,
    history: &[i64],
    sampling: SamplingParams,
) -> Result<(), String> {
    populate_step_fills_batched(manifest, protocol, mem, tokens, positions, seq_len, 1, tokens.len(), history, sampling)
}

#[allow(clippy::too_many_arguments)]
pub fn populate_step_fills_batched(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    mem: &mut dyn ExecMemory,
    tokens: &[i64],
    positions: &[i32],
    seq_len: i32,
    seqs: usize,
    rows_per_seq: usize,
    history: &[i64],
    sampling: SamplingParams,
) -> Result<(), String> {
    let mut plan = StepFillPlan::new(manifest, protocol, mem);
    plan.stage_with_writer(
        |bname, raw| mem.copy_h2d(bname, raw).map_err(|e| e.to_string()),
        tokens,
        positions,
        seq_len,
        seqs,
        rows_per_seq,
        HistoryTail::from_full(history),
        sampling,
    )
}

#[inline]
fn reserve_dtype_bytes(dtype: DType, elems: usize, out: &mut Vec<u8>) {
    let need = dtype
        .checked_bytes_for_elems(elems as u64)
        .unwrap_or_else(|| (elems as u64).saturating_mul(dtype.bits()).div_ceil(8));
    let need_usize = usize::try_from(need).unwrap_or(usize::MAX);
    if out.capacity() < need_usize {
        out.reserve(need_usize - out.capacity());
    }
}

#[inline]
fn push_int_le(dtype: DType, v: i64, out: &mut Vec<u8>) -> Result<(), String> {
    match dtype {
        DType::I8 => out.push((v as i8) as u8),
        DType::U8 => out.push(v as u8),
        DType::I64 => out.extend_from_slice(&v.to_le_bytes()),
        DType::U64 => out.extend_from_slice(&(v as u64).to_le_bytes()),
        DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
        DType::U32 => out.extend_from_slice(&(v as u32).to_le_bytes()),
        other => return Err(format!("cannot encode integer fill into dtype `{other}`")),
    }
    Ok(())
}

fn encode_ints_into(dtype: DType, vals: &[i64], out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    reserve_dtype_bytes(dtype, vals.len(), out);
    for &v in vals {
        push_int_le(dtype, v, out)?;
    }
    Ok(())
}

fn encode_int_repeat_into(dtype: DType, val: i64, count: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    reserve_dtype_bytes(dtype, count, out);
    for _ in 0..count {
        push_int_le(dtype, val, out)?;
    }
    Ok(())
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return if frac != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x80_0000) >> (1 - new_exp);
        let round = (mant >> 12) & 1;
        let sticky = u32::from((mant & 0xfff) != 0);
        let shifted = mant >> 13;
        let inc = u32::from(round != 0 && (sticky != 0 || (shifted & 1) != 0));
        return sign | ((shifted + inc) as u16);
    }
    let round = (frac >> 12) & 1;
    let sticky = u32::from((frac & 0xfff) != 0);
    let shifted = frac >> 13;
    let inc = u32::from(round != 0 && (sticky != 0 || (shifted & 1) != 0));
    let mut out = ((new_exp as u32) << 10) + shifted + inc;
    if out >= 0x7c00 {
        out = 0x7c00;
    }
    sign | (out as u16)
}

#[inline]
fn push_float_le(dtype: DType, v: f32, out: &mut Vec<u8>) -> Result<(), String> {
    match dtype {
        DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
        DType::Bf16 => out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
        DType::F16 => out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
        other => return Err(format!("cannot encode float fill into dtype `{other}`")),
    }
    Ok(())
}

/// `BTreeMap` lookup, and zero heap allocation on the hot path).
pub fn ensure_paged_backings_pinned_if_overflow(
    engine: &mut Engine,
    max_ctx_tokens: Option<u64>,
    max_explicit_page_id: Option<u32>,
) -> Result<(), String> {
    engine
        .ensure_paged_backings_pinned_if_overflow(max_ctx_tokens, max_explicit_page_id)
        .map_err(|e| format!("lazy pin of paged state host backing failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::verify;

    #[test]
    fn stage_with_writer_auto_populates_non_overlapping_page_tables_for_1d_and_2d() {
        // 2D `[seqs, 8]` page table with `page_tokens = 4`: seq_len = 10 requires 3 pages per seq.
        let m2d = Manifest::from_json_str(
            r#"{
              "schema_version": "edge-1",
              "model": "auto-pt-2d",
              "arenas": { "vram": { "tier": "vram_static" } },
              "vars": {
                "tokens": { "max": 32, "role": "total_tokens", "graph_mode": "dynamic" },
                "seqs": { "max": 2, "role": "num_seqs", "graph_mode": "dynamic" },
                "max_ctx": { "max": 32, "role": "max_context", "graph_mode": "dynamic" }
              },
              "states": {
                "kv": { "kind": "paged_tokens", "arena": "vram", "bytes_per_token": 16, "page_tokens": 4, "max_pages": 16 }
              },
              "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "dtype": "i32", "shape": ["tokens"], "fill": "input_tokens" },
                "in_pos": { "arena": "vram", "kind": "input", "dtype": "i32", "shape": ["tokens"], "fill": "position" },
                "in_sl": { "arena": "vram", "kind": "input", "dtype": "i32", "shape": ["seqs"], "fill": "seq_len" },
                "pt": { "arena": "vram", "kind": "input", "dtype": "u32", "shape": ["seqs", 8], "fill": "page_table" },
                "out_l": { "arena": "vram", "kind": "output", "dtype": "f32", "shape": ["seqs", 4], "fill": "logits" }
              },
              "modules": {
                "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
              },
              "ops": {
                "dec": {
                  "params": ["in buffer<i32>@vram", "in buffer<i32>@vram", "in buffer<i32>@vram", "in buffer<u32>@vram", "inout state@vram", "out buffer<f32>@vram", "u32"],
                  "impl": { "launches": [{ "module": "g", "entry": "dec_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
              },
              "workers": {},
              "programs": {
                "decode": {
                  "graph": false,
                  "step": { "max_seqs": 2, "tokens_per_seq": 1 },
                  "calls": [{ "op": "dec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_sl" }, { "buf": "pt" }, { "state": "kv" }, { "buf": "out_l" }, { "var": "max_ctx" }] }]
                }
              }
            }"#,
        )
        .expect("parse 2d");
        let v2d = verify(&m2d, None).expect("verify 2d");
        let p2d = Protocol::check(&v2d).expect("proto 2d");
        let mut plan2d = StepFillPlan::from_sizes(&m2d, Some(&p2d), |b| match b {
            "pt" => Some(2 * 8 * 4),
            _ => Some(32 * 4),
        });
        let mut writes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        plan2d
            .stage_with_writer(
                |name, bytes| {
                    writes.insert(name.to_string(), bytes.to_vec());
                    Ok(())
                },
                &[1, 2],
                &[9, 9],
                10,
                2,
                1,
                HistoryTail::from_full(&[]),
                SamplingParams::default(),
            )
            .expect("stage 2d");
        let pt_u32: Vec<u32> =
            writes["pt"].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // Row 0 -> [0, 1, 2, 0..], Row 1 -> [3, 4, 5, 0..] (non-overlapping physical pages!)
        assert_eq!(&pt_u32[0..4], &[0, 1, 2, 0]);
        assert_eq!(&pt_u32[8..12], &[3, 4, 5, 0]);

        // 1D `[8]` single-seq page table with `page_tokens = 4`: seq_len = 10 -> `[0, 1, 2]`.
        let m1d = Manifest::from_json_str(
            r#"{
              "schema_version": "edge-1",
              "model": "auto-pt-1d",
              "arenas": { "vram": { "tier": "vram_static" } },
              "vars": {
                "tokens": { "max": 32, "role": "total_tokens", "graph_mode": "dynamic" },
                "seqs": { "max": 1, "role": "num_seqs", "graph_mode": "dynamic" },
                "max_ctx": { "max": 32, "role": "max_context", "graph_mode": "dynamic" }
              },
              "states": {
                "kv": { "kind": "paged_tokens", "arena": "vram", "bytes_per_token": 16, "page_tokens": 4, "max_pages": 8 }
              },
              "buffers": {
                "in_toks": { "arena": "vram", "kind": "input", "dtype": "i32", "shape": ["tokens"], "fill": "input_tokens" },
                "in_pos": { "arena": "vram", "kind": "input", "dtype": "i32", "shape": ["tokens"], "fill": "position" },
                "in_sl": { "arena": "vram", "kind": "input", "dtype": "i32", "shape": ["seqs"], "fill": "seq_len" },
                "pt": { "arena": "vram", "kind": "input", "dtype": "u32", "shape": [8], "fill": "page_table" },
                "out_l": { "arena": "vram", "kind": "output", "dtype": "f32", "shape": ["seqs", 4], "fill": "logits" }
              },
              "modules": {
                "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
              },
              "ops": {
                "dec": {
                  "params": ["in buffer<i32>@vram", "in buffer<i32>@vram", "in buffer<i32>@vram", "in buffer<u32>@vram", "inout state@vram", "out buffer<f32>@vram", "u32"],
                  "impl": { "launches": [{ "module": "g", "entry": "dec_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                }
              },
              "workers": {},
              "programs": {
                "decode": {
                  "graph": false,
                  "step": { "max_seqs": 1, "tokens_per_seq": 1 },
                  "calls": [{ "op": "dec", "args": [{ "buf": "in_toks" }, { "buf": "in_pos" }, { "buf": "in_sl" }, { "buf": "pt" }, { "state": "kv" }, { "buf": "out_l" }, { "var": "max_ctx" }] }]
                }
              }
            }"#,
        )
        .expect("parse 1d");
        let v1d = verify(&m1d, None).expect("verify 1d");
        let p1d = Protocol::check(&v1d).expect("proto 1d");
        let mut plan1d = StepFillPlan::from_sizes(&m1d, Some(&p1d), |b| match b {
            "pt" => Some(8 * 4),
            _ => Some(32 * 4),
        });
        writes.clear();
        plan1d
            .stage_with_writer(
                |name, bytes| {
                    writes.insert(name.to_string(), bytes.to_vec());
                    Ok(())
                },
                &[1],
                &[9],
                10,
                1,
                1,
                HistoryTail::from_full(&[]),
                SamplingParams::default(),
            )
            .expect("stage 1d");
        let pt1_u32: Vec<u32> =
            writes["pt"].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(pt1_u32, vec![0, 1, 2]);
    }
}
