//! Unified speculative decode step orchestration (`SpecDecodeStep`) for both single-sequence
//! and ragged batched `B >= 1` serving/CLI runs.

use std::time::Instant;

use kaze_edge_exec::{Engine, ExecMemory, StepTelemetry};
use kaze_edge_manifest::{program_reads_buffer_unconditional, Fill, Manifest, Protocol, StateSpec, VarRole};

use crate::engine_load::{
    dtype_elems_for_bytes, find_auxiliary_draft_program, find_fill_buffer, find_spec_decode_programs,
    max_context_limit, max_total_tokens, program_reads_fill_unconditional, program_tokens_per_seq,
    program_writes_buffer, read_int_buffer,
};
use crate::fill_staging::{
    build_step_vars_for_program, ensure_paged_backings_pinned_if_overflow, HistoryTail, RaggedBatchFills, StepFillPlan,
};
use crate::sampler::SamplingParams;

// ---------------------------------------------------------------------------
// Unified Speculative Decode Contract
// ---------------------------------------------------------------------------

/// Result of executing one lossless speculative verification round (`draft_prog? + spec_prog`).
#[derive(Debug, Clone)]
pub struct SpecRoundResult {
    pub accepted_tokens: Vec<i64>,
    pub accepted_count: usize,
    pub round_us: f64,
    pub telemetry: StepTelemetry,
}

/// Single shared speculative-decode step contract across `serve`, `run`, and `bench`:
/// - Enforces unified `Fill::SeqLen = (base_pos + 1) as i32`,
/// - Executes optional `draft_prog` followed by `spec_prog`,
/// - Enforces `max_context` bounds (`base_pos + block_k <= max_ctx`),
/// - Uses zero-copy rolling [`HistoryTail`] for `Fill::NgramIds`,
/// - Stages asynchronously via [`StepFillPlan::stage_async`],
/// - Reads `Fill::AcceptedCount` (clamped `1..=block_k`) and `Fill::OutputTokens`.
#[derive(Debug, Clone)]
pub struct SpecDecodeStep {
    pub spec_prog: String,
    pub block_k: usize,
    pub draft_prog: Option<String>,
    pub output_tokens_buf: String,
    pub accepted_count_buf: String,
    pub max_context: Option<usize>,
}

/// Optional ragged physical binding for single-sequence speculative decoding in `kaze-edge serve`
/// (`Fill::Slot`, `Fill::LineTable`, `Fill::PageTable`, and optional 3D mRoPE position delta).
#[derive(Debug, Clone, Copy)]
pub struct SpecRoundRagged<'a> {
    pub slot_id: u32,
    pub page_table: &'a [u32],
    pub mrope_pos_delta: i32,
}

/// One sequence entry in a true `B > 1` batched ragged speculative decode round.
#[derive(Debug, Clone, Copy)]
pub struct SpecBatchRoundEntry<'a> {
    pub base_pos: usize,
    pub seed_token: i64,
    pub history_before: &'a [i64],
    pub sampling: SamplingParams,
    pub slot_id: u32,
    pub page_table: &'a [u32],
    pub mrope_pos_delta: i32,
}

/// Output of one true `B >= 1` batched speculative decode launch.
#[derive(Debug, Clone)]
pub struct SpecBatchRoundResult {
    /// Per-sequence accepted tokens (`1..=block_k` per sequence, matching `entries` order).
    pub per_seq_accepted: Vec<Vec<i64>>,
}

impl SpecDecodeStep {
    /// Discovers ALL compatible `spec_decode` programs (sorted ascending by `block_k > 1`)
    /// that unconditionally write both `Fill::OutputTokens` and `Fill::AcceptedCount`.
    pub fn discover_all(manifest: &Manifest, protocol: Option<&Protocol>) -> Vec<Self> {
        let Some(output_tokens_buf) = protocol
            .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))
        else {
            return Vec::new();
        };
        let Some(accepted_count_buf) = protocol
            .and_then(|p| p.fills.get(&Fill::AcceptedCount).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::AcceptedCount))
        else {
            return Vec::new();
        };
        let draft_prog = find_auxiliary_draft_program(manifest, protocol);
        let max_context = max_context_limit(manifest, protocol);

        find_spec_decode_programs(manifest, protocol)
            .into_iter()
            .filter(|(k, pname)| {
                *k > 1
                    && program_writes_buffer(manifest, pname, &output_tokens_buf)
                    && program_writes_buffer(manifest, pname, &accepted_count_buf)
            })
            .map(|(block_k, spec_prog)| Self {
                spec_prog,
                block_k,
                draft_prog: draft_prog.clone(),
                output_tokens_buf: output_tokens_buf.clone(),
                accepted_count_buf: accepted_count_buf.clone(),
                max_context,
            })
            .collect()
    }

    /// Constructs a [`SpecDecodeStep`] for a specific program name, verifying `block_k > 1`
    /// and unconditional `OutputTokens`/`AcceptedCount` writes.
    pub fn for_program(manifest: &Manifest, protocol: Option<&Protocol>, spec_prog: &str) -> Result<Self, String> {
        let block_k = program_tokens_per_seq(manifest, spec_prog);
        if block_k <= 1 {
            return Err(format!("speculative program `{spec_prog}` has tokens_per_seq={block_k} (expected > 1)"));
        }
        let output_tokens_buf = protocol
            .and_then(|p| p.fills.get(&Fill::OutputTokens).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::OutputTokens))
            .ok_or_else(|| format!("speculative program `{spec_prog}` requires a `Fill::OutputTokens` buffer"))?;
        let accepted_count_buf = protocol
            .and_then(|p| p.fills.get(&Fill::AcceptedCount).map(|fb| fb.name.clone()))
            .or_else(|| find_fill_buffer(manifest, Fill::AcceptedCount))
            .ok_or_else(|| format!("speculative program `{spec_prog}` requires a `Fill::AcceptedCount` buffer"))?;
        if !program_writes_buffer(manifest, spec_prog, &output_tokens_buf) {
            return Err(format!(
                "speculative program `{spec_prog}` does not unconditionally write `Fill::OutputTokens` `{output_tokens_buf}`"
            ));
        }
        if !program_writes_buffer(manifest, spec_prog, &accepted_count_buf) {
            return Err(format!(
                "speculative program `{spec_prog}` does not unconditionally write `Fill::AcceptedCount` `{accepted_count_buf}`"
            ));
        }
        Ok(Self {
            spec_prog: spec_prog.to_string(),
            block_k,
            draft_prog: find_auxiliary_draft_program(manifest, protocol),
            output_tokens_buf,
            accepted_count_buf,
            max_context: max_context_limit(manifest, protocol),
        })
    }

    /// Returns `true` when staging `block_k` positions `[base_pos .. base_pos + block_k)` stays
    /// strictly within `max_context`.
    #[inline]
    pub fn fits_context(&self, base_pos: usize) -> bool {
        self.max_context.is_none_or(|mc| base_pos.saturating_add(self.block_k) <= mc)
    }

    /// Returns `true` when this speculative round can safely execute on a non-default physical
    /// slot (`slot_id != 1`): either the manifest has no `PerSeq` recurrent states, or both
    /// `spec_prog` and any auxiliary `draft_prog` unconditionally read `Fill::Slot` or
    /// `Fill::LineTable`.
    pub fn supports_multislot(&self, manifest: &Manifest, protocol: Option<&Protocol>) -> bool {
        let has_per_seq = protocol
            .map(|p| !p.per_seq_states.is_empty())
            .unwrap_or_else(|| manifest.states.values().any(|s| matches!(s, StateSpec::PerSeq { .. })));
        if !has_per_seq {
            return true;
        }
        let reads_slot_or_line = |pname: &str| {
            program_reads_fill_unconditional(manifest, protocol, pname, Fill::Slot)
                || program_reads_fill_unconditional(manifest, protocol, pname, Fill::LineTable)
                || protocol.is_some_and(|p| {
                    p.line_tables.iter().any(|t| program_reads_buffer_unconditional(manifest, pname, &t.name))
                })
        };
        reads_slot_or_line(&self.spec_prog) && self.draft_prog.as_deref().is_none_or(reads_slot_or_line)
    }

    /// Stages all dynamic input fills for a speculative verification round using `write_buf`,
    /// routing through ragged staging whenever `ragged` is `Some` so `Fill::PageTable`,
    /// `Fill::Slot`, `Fill::LineTable`, and 3D mRoPE positions are updated before every launch.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_round_with_writer<F>(
        &self,
        fill_plan: &mut StepFillPlan,
        write_buf: F,
        base_pos: usize,
        seqs: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
        ragged: Option<SpecRoundRagged<'_>>,
    ) -> Result<(), String>
    where
        F: FnMut(&str, &[u8]) -> Result<(), String>,
    {
        let seqs = seqs.max(1);
        let total_rows = self.block_k.saturating_mul(seqs);
        let mut round_in_tokens = vec![0i64; total_rows];
        let mut positions = Vec::with_capacity(total_rows);
        for s in 0..seqs {
            round_in_tokens[s * self.block_k] = seed_token;
            for i in 0..self.block_k {
                positions.push((base_pos + i) as i32);
            }
        }
        let seq_len = (base_pos + 1) as i32;
        let seed_slice = [seed_token];
        let hist_tail = HistoryTail::tail_with_extra(history_before, &seed_slice, fill_plan.ngram_width());

        if let Some(r) = ragged {
            let slot = r.slot_id.max(1) as i32;
            // Keep logical token indices in `positions` so `Fill::NgramIds` indexes `HistoryTail`
            // accurately, while `positions_3d` carries the mRoPE-shifted coordinates for `Fill::Position`.
            let pos3d: Option<Vec<[i32; 3]>> = (r.mrope_pos_delta != 0).then(|| {
                positions
                    .iter()
                    .map(|&p| {
                        let eff = p.saturating_add(r.mrope_pos_delta);
                        [eff, eff, eff]
                    })
                    .collect()
            });
            let slots = [slot];
            let seq_lens = [seq_len];
            let cu_seqlens = [0i32, self.block_k as i32];
            let pt_slices: [&[u32]; 1] = [r.page_table];
            let histories = [hist_tail];
            let samplings = [sampling];
            let ragged_fills = RaggedBatchFills {
                tokens: &round_in_tokens,
                positions: &positions,
                positions_3d: pos3d.as_deref(),
                slots: &slots,
                seq_lens: &seq_lens,
                cu_seqlens: &cu_seqlens,
                valid_mask: &[],
                page_tables: &pt_slices,
                line_tables: &slots,
                token_to_seq: &[],
                histories: &histories,
                samplings: &samplings,
                media_pixels: None,
                media_grid: None,
                media_mask: None,
            };
            fill_plan.stage_ragged_batch_with_writer(write_buf, &ragged_fills)
        } else {
            fill_plan.stage_with_writer(
                write_buf,
                &round_in_tokens,
                &positions,
                seq_len,
                seqs,
                self.block_k,
                hist_tail,
                sampling,
            )
        }
    }

    /// Executes one single-sequence speculative verification round (`seqs = 1`) using `fill_plan`,
    /// returning accepted tokens (`1..=block_k`), combined `draft + spec` wall microseconds, and
    /// `StepTelemetry`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_round(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
    ) -> Result<SpecRoundResult, String> {
        self.execute_round_inner(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            1,
            seed_token,
            history_before,
            sampling,
            None,
        )
    }

    /// Executes one single-sequence speculative verification round with explicit ragged physical
    /// bindings (`slot_id`, `page_table`, `mrope_pos_delta`) so paged KV and multi-slot `serve`
    /// sessions update `Fill::PageTable` / `Fill::Slot` / `Fill::LineTable` before every round.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_round_ragged(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
        ragged: SpecRoundRagged<'_>,
    ) -> Result<SpecRoundResult, String> {
        self.execute_round_inner(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            1,
            seed_token,
            history_before,
            sampling,
            Some(ragged),
        )
    }

    /// Executes one batched (`seqs >= 1`) speculative verification round using `fill_plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_round_batched(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seqs: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
    ) -> Result<SpecRoundResult, String> {
        self.execute_round_inner(
            engine,
            manifest,
            protocol,
            fill_plan,
            base_pos,
            seqs,
            seed_token,
            history_before,
            sampling,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_round_inner(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        base_pos: usize,
        seqs: usize,
        seed_token: i64,
        history_before: &[i64],
        sampling: SamplingParams,
        ragged: Option<SpecRoundRagged<'_>>,
    ) -> Result<SpecRoundResult, String> {
        let seqs = if ragged.is_some() { 1 } else { seqs.max(1) };
        if !self.fits_context(base_pos) {
            return Err(format!(
                "spec_decode `{}` at pos={base_pos} with block_k={} exceeds max_context={}",
                self.spec_prog,
                self.block_k,
                self.max_context.unwrap_or(0)
            ));
        }

        let total_rows = self.block_k.saturating_mul(seqs);
        let max_ctx_needed = (base_pos + self.block_k) as u64;
        let vars = build_step_vars_for_program(
            manifest,
            protocol,
            Some(&self.spec_prog),
            total_rows as u64,
            seqs as u64,
            max_ctx_needed,
        );

        self.stage_round_with_writer(
            fill_plan,
            |bname, raw| engine.stage_fill_async(bname, raw).map_err(|e| e.to_string()),
            base_pos,
            seqs,
            seed_token,
            history_before,
            sampling,
            ragged,
        )?;
        let (spec_ctx_opt, spec_pid_opt) = if ragged.is_some() {
            match fill_plan.last_max_page_id {
                Some(max_pid) => (None, Some(max_pid)),
                None => (Some(max_ctx_needed.saturating_mul(seqs as u64)), None),
            }
        } else {
            (Some(max_ctx_needed.saturating_mul(seqs as u64)), None)
        };
        ensure_paged_backings_pinned_if_overflow(engine, spec_ctx_opt, spec_pid_opt)?;

        let t0 = Instant::now();
        if let Some(ref dprog) = self.draft_prog {
            let draft_vars = build_step_vars_for_program(
                manifest,
                protocol,
                Some(dprog),
                total_rows as u64,
                seqs as u64,
                max_ctx_needed,
            );
            engine.run_program(dprog, &draft_vars).map_err(|e| format!("draft `{dprog}` failed: {e}"))?;
        }
        engine
            .run_program(&self.spec_prog, &vars)
            .map_err(|e| format!("spec_decode `{}` failed: {e}", self.spec_prog))?;
        let round_us = t0.elapsed().as_secs_f64() * 1e6;
        let telemetry = engine.last_telemetry().clone();

        let raw_cnts = read_int_buffer(manifest, engine.memory(), &self.accepted_count_buf)?;
        let Some(&raw_cnt) = raw_cnts.first() else {
            return Err(format!(
                "spec_decode `{}` accepted_count buffer `{}` is empty",
                self.spec_prog, self.accepted_count_buf
            ));
        };
        if raw_cnt < 1 || raw_cnt > self.block_k as i64 {
            return Err(format!(
                "spec_decode `{}` reported out-of-range accepted_count={raw_cnt} in `{}` (expected 1..={})",
                self.spec_prog, self.accepted_count_buf, self.block_k
            ));
        }
        let n_acc = raw_cnt as usize;
        let all_toks = read_int_buffer(manifest, engine.memory(), &self.output_tokens_buf)?;
        if all_toks.len() < n_acc {
            return Err(format!(
                "spec_decode `{}` output_tokens buffer `{}` has {} elements < accepted_count {n_acc}",
                self.spec_prog,
                self.output_tokens_buf,
                all_toks.len()
            ));
        }
        let accepted_tokens: Vec<i64> = all_toks.into_iter().take(n_acc).collect();
        let accepted_count = accepted_tokens.len();

        Ok(SpecRoundResult { accepted_tokens, accepted_count, round_us, telemetry })
    }

    /// Returns `true` when this `spec_decode` program and its `AcceptedCount`/`OutputTokens`
    /// output buffers support executing a ragged batch of `batch_b > 1` sequences in a single
    /// GPU launch.
    pub fn supports_ragged_batch(
        &self,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        mem: &dyn ExecMemory,
        batch_b: usize,
    ) -> bool {
        if batch_b <= 1 {
            return true;
        }
        let max_seqs = protocol
            .and_then(|p| p.num_seqs.as_ref().map(|v| v.max as usize))
            .or_else(|| manifest.vars.values().find(|v| v.role == Some(VarRole::NumSeqs)).map(|v| v.max as usize))
            .unwrap_or(1);
        if batch_b > max_seqs {
            return false;
        }
        let prog_supports_batch = |pname: &str| -> bool {
            manifest.programs.get(pname).and_then(|p| p.step).is_none_or(|s| (s.max_seqs as usize) >= batch_b)
        };
        if !prog_supports_batch(&self.spec_prog) {
            return false;
        }
        if let Some(ref dprog) = self.draft_prog {
            if !prog_supports_batch(dprog) {
                return false;
            }
        }
        let total_rows = self.block_k.saturating_mul(batch_b);
        if let Some(max_tok) = max_total_tokens(manifest, protocol) {
            if total_rows > max_tok {
                return false;
            }
        }
        if !self.supports_multislot(manifest, protocol) {
            return false;
        }
        let buf_elems = |name: &str| -> usize {
            let Some(spec) = manifest.buffers.get(name) else { return 0 };
            let Some(addr) = mem.buffer(name) else { return 0 };
            dtype_elems_for_bytes(spec.dtype, addr.bytes)
        };
        buf_elems(&self.accepted_count_buf) >= batch_b && buf_elems(&self.output_tokens_buf) >= total_rows
    }

    /// Executes one true `B >= 1` ragged batched speculative verification round (`spec_decode`)
    /// across `entries` in a single GPU launch, returning per-sequence accepted token lists.
    pub fn execute_round_ragged_batch(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: Option<&Protocol>,
        fill_plan: &mut StepFillPlan,
        entries: &[SpecBatchRoundEntry<'_>],
    ) -> Result<SpecBatchRoundResult, String> {
        let batch_b = entries.len();
        if batch_b == 0 {
            return Ok(SpecBatchRoundResult { per_seq_accepted: Vec::new() });
        }
        for e in entries {
            if !self.fits_context(e.base_pos) {
                return Err(format!(
                    "spec_decode `{}` at pos={} with block_k={} exceeds max_context={}",
                    self.spec_prog,
                    e.base_pos,
                    self.block_k,
                    self.max_context.unwrap_or(0)
                ));
            }
        }

        let total_rows = self.block_k.saturating_mul(batch_b);
        let max_ctx_needed = entries.iter().map(|e| (e.base_pos + self.block_k) as u64).max().unwrap_or(1);
        let vars = build_step_vars_for_program(
            manifest,
            protocol,
            Some(&self.spec_prog),
            total_rows as u64,
            batch_b as u64,
            max_ctx_needed,
        );

        let mut tokens = vec![0i64; total_rows];
        let mut positions = Vec::with_capacity(total_rows);
        let any_mrope = entries.iter().any(|e| e.mrope_pos_delta != 0);
        let mut positions_3d = any_mrope.then(|| Vec::with_capacity(total_rows));
        let mut slots = Vec::with_capacity(batch_b);
        let mut seq_lens = Vec::with_capacity(batch_b);
        let mut cu_seqlens = Vec::with_capacity(batch_b + 1);
        let mut token_to_seq = Vec::with_capacity(total_rows);
        let mut page_tables: Vec<&[u32]> = Vec::with_capacity(batch_b);
        let mut samplings = Vec::with_capacity(batch_b);
        let mut histories = Vec::with_capacity(batch_b);
        let ngram_w = fill_plan.ngram_width();

        cu_seqlens.push(0i32);
        for (s, entry) in entries.iter().enumerate() {
            let row_base = s * self.block_k;
            tokens[row_base] = entry.seed_token;
            for k in 0..self.block_k {
                let p = (entry.base_pos + k) as i32;
                positions.push(p);
                if let Some(ref mut p3) = positions_3d {
                    let eff = p.saturating_add(entry.mrope_pos_delta);
                    p3.push([eff, eff, eff]);
                }
                token_to_seq.push(s as i32);
            }
            slots.push(entry.slot_id.max(1) as i32);
            seq_lens.push((entry.base_pos + 1) as i32);
            cu_seqlens.push(((s + 1) * self.block_k) as i32);
            page_tables.push(entry.page_table);
            samplings.push(entry.sampling);
        }
        for (s, entry) in entries.iter().enumerate() {
            let row_base = s * self.block_k;
            histories.push(HistoryTail::tail_with_extra(
                entry.history_before,
                &tokens[row_base..row_base + 1],
                ngram_w,
            ));
        }

        let ragged = RaggedBatchFills {
            tokens: &tokens,
            positions: &positions,
            positions_3d: positions_3d.as_deref(),
            slots: &slots,
            seq_lens: &seq_lens,
            cu_seqlens: &cu_seqlens,
            valid_mask: &[],
            page_tables: &page_tables,
            line_tables: &slots,
            token_to_seq: &token_to_seq,
            histories: &histories,
            samplings: &samplings,
            media_pixels: None,
            media_grid: None,
            media_mask: None,
        };
        fill_plan.stage_ragged_batch_async(engine, &ragged)?;

        let (spec_ctx_opt, spec_pid_opt) = match fill_plan.last_max_page_id {
            Some(max_pid) => (None, Some(max_pid)),
            None => (Some(max_ctx_needed.saturating_mul(batch_b as u64)), None),
        };
        ensure_paged_backings_pinned_if_overflow(engine, spec_ctx_opt, spec_pid_opt)?;

        if let Some(ref dprog) = self.draft_prog {
            let draft_vars = build_step_vars_for_program(
                manifest,
                protocol,
                Some(dprog),
                total_rows as u64,
                batch_b as u64,
                max_ctx_needed,
            );
            engine.run_program(dprog, &draft_vars).map_err(|e| format!("draft `{dprog}` failed: {e}"))?;
        }
        engine
            .run_program(&self.spec_prog, &vars)
            .map_err(|e| format!("spec_decode `{}` failed: {e}", self.spec_prog))?;

        let raw_cnts = read_int_buffer(manifest, engine.memory(), &self.accepted_count_buf)?;
        let all_toks = read_int_buffer(manifest, engine.memory(), &self.output_tokens_buf)?;
        let mut per_seq_accepted = Vec::with_capacity(batch_b);
        for (s, _entry) in entries.iter().enumerate() {
            let Some(&raw_cnt) = raw_cnts.get(s) else {
                return Err(format!(
                    "spec_decode `{}` accepted_count buffer `{}` missing entry for seq {s} (len={})",
                    self.spec_prog,
                    self.accepted_count_buf,
                    raw_cnts.len()
                ));
            };
            if raw_cnt < 1 || raw_cnt > self.block_k as i64 {
                return Err(format!(
                    "spec_decode `{}` reported out-of-range accepted_count={raw_cnt} for seq {s} in `{}` (expected 1..={})",
                    self.spec_prog, self.accepted_count_buf, self.block_k
                ));
            }
            let n_acc = raw_cnt as usize;
            let row_base = s * self.block_k;
            let end = row_base.saturating_add(n_acc);
            if end > all_toks.len() {
                return Err(format!(
                    "spec_decode `{}` output_tokens buffer `{}` too short for seq {s}: need [{}..{}), got {} elements",
                    self.spec_prog,
                    self.output_tokens_buf,
                    row_base,
                    end,
                    all_toks.len()
                ));
            }
            per_seq_accepted.push(all_toks[row_base..end].to_vec());
        }

        Ok(SpecBatchRoundResult { per_seq_accepted })
    }
}

// ---------------------------------------------------------------------------
// Offset-Based Last-Row Logits Readback
// ---------------------------------------------------------------------------
