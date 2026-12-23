//! Deterministic, benchmark-only acceptance replay. A model's natural output is
//! never published as forced text or reused as synthetic history.
use super::*;
use kaze_edge_manifest::BufferKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Turn {
    pos: usize,
    emitted: usize,
}

/// Stratify the requested distribution across measured sequence-rounds. Shuffle
/// with a local RNG so thermal prewarm, pass order and model RNG cannot change it.
fn schedule(
    calibration: &ForcedAcceptance,
    seed: u64,
    batch: usize,
    rounds: usize,
    last_start: usize,
) -> Result<Vec<Turn>, String> {
    let count = batch.checked_mul(rounds).ok_or("forced replay sample count overflow")?;
    let mut turns = Vec::new();
    turns.try_reserve_exact(count).map_err(|e| format!("forced replay plan: {e}"))?;
    // Align quantiles with the actual mass, including rounded trace probabilities.
    let mass = match calibration {
        ForcedAcceptance::Mean(_) => 1.0,
        ForcedAcceptance::Probabilities(p) => p.iter().sum::<f64>(),
    };
    let mut bin = 0;
    let mut cdf = 0.0;
    for i in 0..count {
        let q = (i as f64 + 0.5) / count as f64 * mass;
        let emitted = match calibration {
            ForcedAcceptance::Mean(m) => m.floor() as usize + usize::from(q >= 1.0 - m.fract()),
            ForcedAcceptance::Probabilities(p) => {
                while bin + 1 < p.len() && q >= cdf + p[bin] {
                    cdf += p[bin];
                    bin += 1;
                }
                bin + 1
            }
        };
        turns.push(Turn { pos: last_start, emitted });
    }
    let mut rng = Rng::new(seed);
    for i in (1..count).rev() {
        turns.swap(i, (rng.next_u64() % (i + 1) as u64) as usize);
    }
    // Pack each lane backwards so its last verification ends at the requested
    // context. A round that cannot fit begins a new independent replay window.
    for i in (0..count.saturating_sub(batch)).rev() {
        turns[i].pos = turns[i + batch].pos.checked_sub(turns[i].emitted).unwrap_or(last_start);
    }
    Ok(turns)
}

pub(super) struct Replay {
    batch: usize,
    turns: Vec<Turn>,
    inputs: Vec<Vec<i64>>,
    pages: Vec<Vec<u32>>,
    warmup: usize,
}

impl Replay {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        sc: &ScenarioSpec,
        plan: &StepFillPlan,
        batch: usize,
        context: usize,
        k: usize,
        vocab: u64,
        warmup: usize,
        iters: usize,
    ) -> Result<Self, String> {
        let calibration = sc.calibration()?;
        let seed = u64::from(sc.acceptance_seed.unwrap_or_default());
        let last_start = context.checked_sub(k).ok_or("forced replay K exceeds context")?;
        i32::try_from(context).map_err(|_| "forced context exceeds i32")?;
        let mut turns = schedule(&calibration, !seed, batch, warmup, last_start)?;
        turns.extend(schedule(&calibration, seed, batch, iters, last_start)?);
        let pages = plan.contiguous_page_tables(batch, context)?;
        let inputs = (0..batch)
            .map(|s| (0..=last_start).map(|pos| synthetic_token_at(pos as u64, s as u64 + seed, vocab)).collect())
            .collect();
        Ok(Self { batch, turns, inputs, pages, warmup })
    }

    pub(super) fn round(
        &self,
        i: usize,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: &Protocol,
        plan: &mut StepFillPlan,
        step: &SpecDecodeStep,
    ) -> Result<(f64, StepTelemetry, Vec<usize>), String> {
        let start = i * self.batch;
        let turns = &self.turns[start..start + self.batch];
        let previous = i.checked_sub(1).map(|p| &self.turns[p * self.batch..start]);
        let restart = i == self.warmup
            || previous.is_none_or(|prev| prev.iter().zip(turns).any(|(a, b)| a.pos + a.emitted != b.pos));
        let recurrent = !protocol.per_seq_states.is_empty()
            || manifest.buffers.values().any(|b| b.kind == BufferKind::Carry && !b.preserve_on_reset);
        // A fused kernel may only have committed its natural count. Overwrite the
        // committed KV suffix with the synthetic continuation and exclude all
        // rejected positions from the next window. Non-rewindable states need a
        // full reset and replay. Reconciliation stays outside draft+verify timing.
        let rebuild = restart || recurrent;
        if rebuild {
            engine.reset_sequence_state(true).map_err(|e| format!("forced reset: {e}"))?;
            plan.invalidate_cache();
        }
        if recurrent || !protocol.paged_states.is_empty() {
            for (lane, turn) in turns.iter().enumerate() {
                let from = if rebuild { 0 } else { previous.map_or(0, |p| p[lane].pos) };
                self.commit(engine, manifest, protocol, plan, lane, from, turn.pos)?;
            }
        }
        let entries = turns
            .iter()
            .enumerate()
            .map(|(s, t)| SpecBatchRoundEntry {
                base_pos: t.pos,
                seed_token: self.inputs[s][t.pos],
                history_before: &self.inputs[s][..t.pos],
                sampling: SamplingParams::default(),
                slot_id: (s + 1) as u32,
                page_table: self.pages.get(s).map_or(&[], Vec::as_slice),
                mrope_pos_delta: 0,
            })
            .collect::<Vec<_>>();
        // Keep all kernel output shape and accepted_count checks active, even
        // though we choose the next synthetic continuation independently.
        let result = step.execute_round_ragged_batch(engine, manifest, Some(protocol), plan, &entries)?;
        Ok((result.round_us, result.telemetry, turns.iter().map(|t| t.emitted).collect()))
    }

    #[allow(clippy::too_many_arguments)]
    fn commit(
        &self,
        engine: &mut Engine,
        manifest: &Manifest,
        protocol: &Protocol,
        plan: &mut StepFillPlan,
        lane: usize,
        start: usize,
        end: usize,
    ) -> Result<(), String> {
        if start == end {
            return Ok(());
        }
        let (program, capacity) =
            protocol.prompt_forward().ok_or("forced replay needs a prompt forward program for state restoration")?;
        let reads = |name: &str| kaze_edge_manifest::program_reads_buffer_unconditional(manifest, &program.name, name);
        if self.batch > 1 {
            if !protocol.per_seq_states.is_empty()
                && ![Fill::Slot, Fill::LineTable].iter().any(|f| protocol.fills.get(f).is_some_and(|b| reads(&b.name)))
                && !protocol.line_tables.iter().any(|t| reads(&t.name))
            {
                return Err("forced replay needs independent prompt slots for recurrent state".into());
            }
            if !protocol.paged_states.is_empty()
                && !protocol.fills.get(&Fill::PageTable).is_some_and(|t| reads(&t.name))
                && !protocol.page_tables.iter().any(|t| reads(&t.name))
            {
                return Err("forced replay needs independent prompt page tables for batched KV".into());
            }
        }
        let slot = (lane + 1) as i32;
        let pages = self.pages.get(lane).map_or(&[][..], Vec::as_slice);
        for off in (start..end).step_by(capacity) {
            let chunk_end = end.min(off.saturating_add(capacity));
            let chunk = &self.inputs[lane][off..chunk_end];
            let positions = (off as i32..chunk_end as i32).collect::<Vec<_>>();
            let history = HistoryTail::tail_with_extra(&self.inputs[lane][..off], chunk, plan.ngram_width());
            let vars = build_step_vars_for_program(
                manifest,
                Some(protocol),
                Some(&program.name),
                chunk.len() as u64,
                1,
                chunk_end as u64,
            );
            plan.stage_ragged_batch_async(
                engine,
                &RaggedBatchFills {
                    tokens: chunk,
                    positions: &positions,
                    positions_3d: None,
                    slots: &[slot],
                    seq_lens: &[chunk_end as i32],
                    cu_seqlens: &[0, chunk.len() as i32],
                    valid_mask: &[],
                    page_tables: &[pages],
                    line_tables: &[slot],
                    token_to_seq: &[],
                    histories: &[history],
                    samplings: &[SamplingParams::default()],
                    media_pixels: None,
                    media_grid: None,
                    media_mask: None,
                },
            )?;
            engine.run_program(&program.name, &vars).map_err(|e| format!("forced history replay: {e}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproducible_ragged_schedule_advances_each_lane_by_forced_counts() {
        let dist = ForcedAcceptance::new(4, None, Some(&[0.5, 0.0, 0.0, 0.5])).unwrap();
        let seq = schedule(&dist, 13, 2, 10, 128).unwrap();
        assert_eq!(seq, schedule(&dist, 13, 2, 10, 128).unwrap());
        assert_ne!(seq, schedule(&dist, 14, 2, 10, 128).unwrap());
        assert_eq!(seq.iter().filter(|t| t.emitted == 4).count(), 10);
        assert_eq!(seq.iter().map(|t| t.emitted).sum::<usize>(), 50);
        for pair in seq.windows(3) {
            assert_eq!(pair[0].pos + pair[0].emitted, pair[2].pos);
        }
        assert!(seq[18..].iter().all(|t| t.pos == 128));
        let rounded = ForcedAcceptance::new(2, None, Some(&[0.5000001, 0.5000004])).unwrap();
        assert_eq!(schedule(&rounded, 0, 1, 1, 0).unwrap()[0].emitted, 2);
        let short = schedule(&ForcedAcceptance::Mean(2.75), 0, 2, 6, 0).unwrap();
        assert!(short.iter().all(|t| t.pos == 0));
        assert_eq!(short.iter().map(|t| t.emitted).sum::<usize>(), 33);
    }
}
