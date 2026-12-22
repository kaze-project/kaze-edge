//! `kaze-edge run`: single-prompt, synthetic `--program`, speculative `spec_decode`,
//! multi-turn, and crash-resumable `--prompts-jsonl` batch inference.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kaze_edge_exec::Engine;
use kaze_edge_manifest::{GraphMode, Manifest, Protocol, StateSpec};
use kaze_edge_serve::{ChatRenderer, EdgeTokenizer};
use kaze_edge_test::{compute_median, write_dump_index, write_tensor_dump, DumpIndex};

use crate::batch::{load_prompts_jsonl, load_resume_state, BatchResultRecord, ResumeState};
use crate::config::CliPinMode;
use kaze_edge_runtime::{
    build_engine, build_step_vars_for_program, dtype_elems_for_bytes, dump_outputs_for_step, encode_prompt_tokens,
    find_decode_program, find_device_output_tokens_buffer, find_logits_buffer, find_prefill_program,
    find_slot_owner_buffer, format_json_output, is_eos_token, load_tokenizer_and_chat, max_context_limit,
    max_total_tokens, parse_after_hooks, parse_i64_csv, program_supports_device_sampling, program_tokens_per_seq,
    read_int_buffer, read_logits_last_row_into, read_proc_rss_hwm_mib, round2, round3, run_engine_spill_cost_check,
    run_program_with_after_hooks, ElasticCliVmmController, EngineLoadOpts, HistoryTail, LoadTelemetry, SpecDecodeStep,
    StepFillPlan,
};
use kaze_edge_runtime::{sample_logits_with_scratch, Rng, SamplerScratch, SamplingContext, SamplingParams};

pub struct RunOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub speculative: bool,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
    pub preserve_expert_cache: bool,
    pub context_override: Option<u64>,
    pub context_sweep: Option<String>,
    pub test_spill_cost: bool,
    pub numa_node: Option<i32>,
    pub cpu_threads: Option<usize>,
    pub pin_mode: CliPinMode,
    pub pre_evict_cache: bool,
    pub tokenizer: Option<PathBuf>,
    pub tokens: Option<String>,
    pub decode_tokens: Option<String>,
    pub prompt: Option<String>,
    pub chat: bool,
    pub system: Option<String>,
    pub no_think: bool,
    pub sampling: SamplingParams,
    pub ignore_eos: bool,
    pub steps: usize,
    pub second_prompt: Option<String>,
    pub second_tokens: Option<String>,
    pub second_steps: usize,
    pub dump_tensors: Option<PathBuf>,
    pub dump_buffers: Option<String>,
    pub dump_after_call: Option<String>,
    pub program: Option<String>,
    pub cycle_update_node_vars: bool,
    pub eager: bool,
    pub prompts_jsonl: Option<PathBuf>,
    pub out_jsonl: Option<PathBuf>,
    pub resume: bool,
    pub reset_expert_cache: bool,
    pub json: bool,
}

struct StepDumpCtx<'a> {
    dump_dir: Option<&'a Path>,
    extra_bufs: &'a [String],
    after_hooks: &'a [(String, String)],
    dump_index: Option<&'a mut DumpIndex>,
}

struct PrefillOutcome {
    prefill_ms: f64,
    next_token: Option<i64>,
}

struct SpecDecodeOutcome {
    generated_tokens: Vec<i64>,
    decode_step_us: Vec<f64>,
    round_latencies_us: Vec<f64>,
    rounds_run: usize,
    total_accepted_tokens: usize,
    block_k: usize,
    stop_reason: &'static str,
    unfed_tail_token: Option<i64>,
    gpu_overshot: bool,
    matched_stop: Option<String>,
}

struct StandardDecodeOutcome {
    generated_tokens: Vec<i64>,
    decode_step_us: Vec<f64>,
    stop_reason: &'static str,
    next_token: i64,
    matched_stop: Option<String>,
}

/// Fail-closed `max_context` bound guard shared across all `cmd_run` execution paths.
fn enforce_max_context(needed_len: usize, max_ctx: Option<usize>, label: &str) -> Result<(), String> {
    if let Some(mc) = max_ctx {
        if needed_len > mc {
            return Err(format!("{label}: sequence length {needed_len} exceeds manifest max_context ({mc})"));
        }
    }
    Ok(())
}

/// Decides whether the final decode step can be skipped without running a wasted forward pass.
/// CRITICAL CAVEAT: ONLY skip when `dump_dir` is absent, no second turn follows, `forced_decode` does
/// not cover the final step, and no `--context-sweep` is active.
fn should_skip_final_decode_step(
    has_dump_dir: bool,
    has_second_turn: bool,
    forced_decode_len: usize,
    steps: usize,
    has_context_sweep: bool,
) -> bool {
    !has_dump_dir && !has_second_turn && forced_decode_len < steps && !has_context_sweep
}

/// Computes `(decode_tokens, decode_tok_s)` for `run_batch`, excluding token 0 sampled during prefill.
fn compute_batch_decode_metrics(generated_len: usize, prefill_sampled_first: bool, decode_ms: f64) -> (usize, f64) {
    let decode_tokens = if prefill_sampled_first { generated_len.saturating_sub(1) } else { generated_len };
    let decode_tok_s =
        if decode_tokens > 0 && decode_ms > 0.0 { (decode_tokens as f64) / (decode_ms * 1e-3) } else { 0.0 };
    (decode_tokens, decode_tok_s)
}

/// Finds the earliest matching stop sequence in `text`, returning its byte offset if matched.
fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s.as_str()) {
            if best.is_none_or(|(bpos, _)| pos < bpos) {
                best = Some((pos, s.as_str()));
            }
        }
    }
    best.map(|(p, s)| (p, s.to_string()))
}

/// Selects the widest [`SpecDecodeStep`] that fits `base_pos` within `max_context` and `remaining_gen`.
fn select_spec_step_for_pos(
    spec_steps: &[SpecDecodeStep],
    base_pos: usize,
    remaining_gen: usize,
    has_decode_fallback: bool,
) -> Option<&SpecDecodeStep> {
    if remaining_gen < 2 && has_decode_fallback {
        return None;
    }
    spec_steps.iter().rev().find(|s| s.fits_context(base_pos))
}

/// Accounts a single speculative verification burst (`cur_tok` + `accepted_slice`), syncing
/// `token_history`, `generated_tokens`, and non-overshoot `consumed` count on mid-burst EOS or
/// `max_tokens` truncation.
struct SpecBurstAccounting {
    consumed: usize,
    hit_eos: bool,
    overshot: bool,
    next_cur_tok: i64,
    unfed_tail_token: Option<i64>,
}

#[allow(clippy::too_many_arguments)]
fn account_spec_burst(
    cur_tok: i64,
    accepted_slice: &[i64],
    max_tokens: usize,
    check_eos: bool,
    is_eos: impl Fn(i64) -> bool,
    token_history: &mut Vec<i64>,
    generated_tokens: &mut Vec<i64>,
) -> SpecBurstAccounting {
    token_history.push(cur_tok);
    let n_acc = accepted_slice.len();
    let mut consumed = 0usize;
    let mut hit_eos = false;
    for &tok in accepted_slice {
        if generated_tokens.len() >= max_tokens {
            break;
        }
        generated_tokens.push(tok);
        consumed += 1;
        if check_eos && is_eos(tok) {
            hit_eos = true;
            break;
        }
    }
    let overshot = consumed < n_acc;
    if overshot || hit_eos {
        // Sync `token_history` with the exact emitted prefix `[cur_tok, accepted_slice[0..consumed]]`
        // (dropping un-emitted overshoot tokens so Turn 2 never attends over or skips emitted tokens).
        token_history.extend_from_slice(&accepted_slice[..consumed]);
        let last_tok = consumed.checked_sub(1).map(|i| accepted_slice[i]).unwrap_or(cur_tok);
        SpecBurstAccounting { consumed, hit_eos, overshot, next_cur_tok: last_tok, unfed_tail_token: None }
    } else {
        // Full non-truncated round: `accepted_slice[0..n_acc - 1]` are already in GPU KV,
        // while `accepted_slice[n_acc - 1]` is the next bonus/predicted seed token not yet fed.
        if n_acc > 1 {
            token_history.extend_from_slice(&accepted_slice[..n_acc - 1]);
        }
        let next_tok = accepted_slice.last().copied().unwrap_or(cur_tok);
        SpecBurstAccounting {
            consumed,
            hit_eos: false,
            overshot: false,
            next_cur_tok: next_tok,
            unfed_tail_token: Some(next_tok),
        }
    }
}

fn manifest_has_per_seq_state(manifest: &Manifest, protocol: Option<&Protocol>) -> bool {
    if protocol.and_then(|p| p.per_seq_state.as_ref()).is_some() {
        return true;
    }
    manifest.states.values().any(|s| matches!(s, StateSpec::PerSeq { .. }))
}

/// Runs chunked prefill for `tokens` starting at `token_history.len()`, updating `token_history`.
/// Shared across turn-1, turn-2 (chunking long multi-turn prompts cleanly), and batch mode.
#[allow(clippy::too_many_arguments)]
fn run_chunked_prefill(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    fill_plan: &mut StepFillPlan,
    logits_scratch: &mut Vec<u8>,
    sampler_scratch: &mut SamplerScratch,
    prefill_prog: &str,
    logits_buf: Option<&str>,
    tokens: &[i64],
    token_history: &mut Vec<i64>,
    sampling: SamplingParams,
    sample_first_token: bool,
    rng: &mut Rng,
    prefix_label: &str,
    mut dump_ctx: StepDumpCtx<'_>,
) -> Result<PrefillOutcome, String> {
    let start_pos = token_history.len();
    enforce_max_context(start_pos.saturating_add(tokens.len()), max_context_limit(manifest, protocol), prefix_label)?;

    let max_chunk = max_total_tokens(manifest, protocol).unwrap_or(tokens.len().max(1));
    let ngram_width = fill_plan.ngram_width();

    let tp0 = Instant::now();
    let mut offset = 0usize;
    let mut last_chunk_len = 1usize;
    let mut chunk_idx = 0usize;
    while offset < tokens.len() {
        let end = (offset + max_chunk).min(tokens.len());
        let chunk = &tokens[offset..end];
        let positions: Vec<i32> = (0..chunk.len()).map(|i| (start_pos + offset + i) as i32).collect();
        let seq_len = (token_history.len() + chunk.len()) as i32;
        let vars =
            build_step_vars_for_program(manifest, protocol, Some(prefill_prog), chunk.len() as u64, 1, seq_len as u64);
        fill_plan.stage_async(
            engine,
            chunk,
            &positions,
            seq_len,
            1,
            chunk.len(),
            HistoryTail::tail_with_extra(token_history, chunk, ngram_width),
            sampling,
        )?;
        token_history.extend_from_slice(chunk);

        let chunk_prefix = if chunk_idx == 0 && end == tokens.len() {
            prefix_label.to_string()
        } else {
            format!("{prefix_label}_chunk{chunk_idx}")
        };
        run_program_with_after_hooks(
            engine,
            manifest,
            prefill_prog,
            &vars,
            dump_ctx.after_hooks,
            dump_ctx.dump_dir,
            &chunk_prefix,
            None,
            dump_ctx.dump_index.as_deref_mut(),
            &format!("{prefix_label} `{prefill_prog}` (offset={offset}) failed"),
        )?;
        last_chunk_len = chunk.len();
        offset = end;
        chunk_idx += 1;
    }
    let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;

    let mut sampled_next = None;
    let dev_out_buf = if sample_first_token && dump_ctx.dump_dir.is_none() {
        find_device_output_tokens_buffer(manifest, protocol, prefill_prog, sampling, logits_buf.is_some())?
    } else {
        None
    };
    if let Some(ref obuf) = dev_out_buf {
        if let Some(tok) = read_int_buffer(manifest, engine.memory(), obuf)?.first().copied() {
            sampled_next = Some(tok);
        }
    } else if let Some(lbuf) = logits_buf {
        if sample_first_token || dump_ctx.dump_dir.is_some() {
            read_logits_last_row_into(manifest, engine, lbuf, last_chunk_len, logits_scratch)?;
            if sample_first_token {
                let sampled = sample_logits_with_scratch(
                    manifest.buffers[lbuf].dtype,
                    logits_scratch,
                    sampling,
                    SamplingContext::default(),
                    rng,
                    sampler_scratch,
                )
                .map_err(|e| format!("{prefix_label} sampling failed: {e}"))?;
                sampled_next = Some(sampled.token_id as i64);
            }
            if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
                let dt = manifest.buffers[lbuf].dtype;
                let vocab = dtype_elems_for_bytes(dt, logits_scratch.len() as u64) as u64;
                let entry =
                    write_tensor_dump(dump_dir, "prefill_last_logits", dt, vec![vocab], logits_scratch, None, true)
                        .map_err(|e| e.to_string())?;
                idx.tensors.push(entry);
            }
        }
    }
    if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
        dump_outputs_for_step(manifest, engine, dump_dir, None, last_chunk_len, dump_ctx.extra_bufs, idx)?;
    }

    Ok(PrefillOutcome { prefill_ms, next_token: sampled_next })
}

/// Steps `tokens` sequentially through `decode_prog` on decode-only manifests (`prefill_name.is_none()`),
/// genuinely populating KV / recurrent state and sampling `next_token` from the final prompt token.
#[allow(clippy::too_many_arguments)]
fn run_decode_only_prefill(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    fill_plan: &mut StepFillPlan,
    logits_scratch: &mut Vec<u8>,
    sampler_scratch: &mut SamplerScratch,
    decode_prog: &str,
    logits_buf: Option<&str>,
    tokens: &[i64],
    token_history: &mut Vec<i64>,
    sampling: SamplingParams,
    sample_first_token: bool,
    rng: &mut Rng,
    prefix_label: &str,
    mut dump_ctx: StepDumpCtx<'_>,
) -> Result<PrefillOutcome, String> {
    let start_pos = token_history.len();
    enforce_max_context(start_pos.saturating_add(tokens.len()), max_context_limit(manifest, protocol), prefix_label)?;

    let ngram_width = fill_plan.ngram_width();
    let tp0 = Instant::now();
    for (i, &tok) in tokens.iter().enumerate() {
        let pos = (start_pos + i) as i32;
        let seq_len = pos + 1;
        let vars = build_step_vars_for_program(manifest, protocol, Some(decode_prog), 1, 1, seq_len as u64);
        fill_plan.stage_async(
            engine,
            &[tok],
            &[pos],
            seq_len,
            1,
            1,
            HistoryTail::tail_with_extra(token_history, &[tok], ngram_width),
            sampling,
        )?;
        token_history.push(tok);
        run_program_with_after_hooks(
            engine,
            manifest,
            decode_prog,
            &vars,
            dump_ctx.after_hooks,
            dump_ctx.dump_dir,
            &format!("{prefix_label}_tok{i}"),
            None,
            dump_ctx.dump_index.as_deref_mut(),
            &format!("{prefix_label} decode-only `{decode_prog}` (pos={pos}) failed"),
        )?;
    }
    let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;

    let mut sampled_next = None;
    let dev_out_buf = if sample_first_token && dump_ctx.dump_dir.is_none() {
        find_device_output_tokens_buffer(manifest, protocol, decode_prog, sampling, logits_buf.is_some())?
    } else {
        None
    };
    if let Some(ref obuf) = dev_out_buf {
        if let Some(tok) = read_int_buffer(manifest, engine.memory(), obuf)?.first().copied() {
            sampled_next = Some(tok);
        }
    } else if let Some(lbuf) = logits_buf {
        if sample_first_token || dump_ctx.dump_dir.is_some() {
            read_logits_last_row_into(manifest, engine, lbuf, 1, logits_scratch)?;
            if sample_first_token {
                let sampled = sample_logits_with_scratch(
                    manifest.buffers[lbuf].dtype,
                    logits_scratch,
                    sampling,
                    SamplingContext::default(),
                    rng,
                    sampler_scratch,
                )
                .map_err(|e| format!("{prefix_label} decode-only sampling failed: {e}"))?;
                sampled_next = Some(sampled.token_id as i64);
            }
            if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
                let dt = manifest.buffers[lbuf].dtype;
                let vocab = dtype_elems_for_bytes(dt, logits_scratch.len() as u64) as u64;
                let entry =
                    write_tensor_dump(dump_dir, "prefill_last_logits", dt, vec![vocab], logits_scratch, None, true)
                        .map_err(|e| e.to_string())?;
                idx.tensors.push(entry);
            }
        }
    }
    if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
        dump_outputs_for_step(manifest, engine, dump_dir, None, 1, dump_ctx.extra_bufs, idx)?;
    }

    Ok(PrefillOutcome { prefill_ms, next_token: sampled_next })
}

/// Shared speculative `spec_decode` generation loop routed through canonical [`SpecDecodeStep`],
/// falling back cleanly to 1-token `decode_prog` near `max_context` or on 1-token tails.
#[allow(clippy::too_many_arguments)]
fn run_speculative_decode(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    fill_plan: &mut StepFillPlan,
    logits_scratch: &mut Vec<u8>,
    sampler_scratch: &mut SamplerScratch,
    spec_steps: &[SpecDecodeStep],
    decode_prog: Option<&str>,
    logits_buf: Option<&str>,
    tokenizer: Option<&EdgeTokenizer>,
    initial_token: i64,
    max_tokens: usize,
    check_eos: bool,
    stop_sequences: &[String],
    context_override: Option<u64>,
    token_history: &mut Vec<i64>,
    sampling: SamplingParams,
    rng: &mut Rng,
    default_stop_reason: &'static str,
) -> Result<SpecDecodeOutcome, String> {
    let widest = spec_steps
        .last()
        .ok_or_else(|| "no compatible `spec_decode` program found with OutputTokens + AcceptedCount".to_string())?;
    let primary_block_k = widest.block_k;
    let max_ctx = max_context_limit(manifest, protocol);
    let ngram_width = fill_plan.ngram_width();

    let mut cur_tok = initial_token;
    let mut rounds_run = 0usize;
    let mut fallback_steps_run = 0usize;
    let mut total_accepted_tokens = 0usize;
    let mut round_latencies_us: Vec<f64> = Vec::new();
    let mut decode_step_us: Vec<f64> = Vec::with_capacity(max_tokens);
    let mut generated_tokens: Vec<i64> = Vec::with_capacity(max_tokens);
    let mut stop_reason = default_stop_reason;
    let mut unfed_tail_token: Option<i64> = None;
    let mut gpu_overshot = false;
    let mut matched_stop: Option<String> = None;

    if max_tokens > 0 {
        generated_tokens.push(cur_tok);
        unfed_tail_token = Some(cur_tok);
        if check_eos && is_eos_token(tokenizer, cur_tok) {
            stop_reason = "eos";
        } else if !stop_sequences.is_empty() {
            let decoded = decode_tokens_string(tokenizer, &generated_tokens);
            if let Some((_, matched)) = find_earliest_stop(&decoded, stop_sequences) {
                stop_reason = "stop";
                matched_stop = Some(matched);
            }
        }
    }

    while stop_reason != "eos" && stop_reason != "stop" && generated_tokens.len() < max_tokens {
        let base_pos = context_override
            .map(|c| (c as usize) + total_accepted_tokens + fallback_steps_run)
            .unwrap_or(token_history.len());
        if let Some(mc) = max_ctx {
            if base_pos >= mc {
                if context_override.is_some() {
                    return Err(format!("spec_decode at pos={base_pos} exceeds manifest max_context ({mc})"));
                }
                stop_reason = "length";
                break;
            }
        }
        let remaining_gen = max_tokens.saturating_sub(generated_tokens.len());
        let step_idx = rounds_run + fallback_steps_run;
        let round_sampling = SamplingParams { seed: sampling.seed.wrapping_add((step_idx + 1) as u64), ..sampling };

        if let Some(step) = select_spec_step_for_pos(spec_steps, base_pos, remaining_gen, decode_prog.is_some()) {
            let res = step.execute_round(
                engine,
                manifest,
                protocol,
                fill_plan,
                base_pos,
                cur_tok,
                token_history,
                round_sampling,
            )?;
            round_latencies_us.push(res.round_us);
            rounds_run += 1;

            let acc = account_spec_burst(
                cur_tok,
                &res.accepted_tokens,
                max_tokens,
                check_eos,
                |t| is_eos_token(tokenizer, t),
                token_history,
                &mut generated_tokens,
            );
            // Count ONLY non-overshoot consumed tokens.
            total_accepted_tokens += acc.consumed;
            let per_tok_us = res.round_us / (acc.consumed.max(1) as f64);
            for _ in 0..acc.consumed {
                decode_step_us.push(per_tok_us);
            }
            cur_tok = acc.next_cur_tok;
            unfed_tail_token = acc.unfed_tail_token;
            if acc.overshot {
                gpu_overshot = true;
            }
            if acc.hit_eos {
                stop_reason = "eos";
                break;
            }
            if !stop_sequences.is_empty() {
                let decoded = decode_tokens_string(tokenizer, &generated_tokens);
                if let Some((_, matched)) = find_earliest_stop(&decoded, stop_sequences) {
                    stop_reason = "stop";
                    matched_stop = Some(matched);
                    break;
                }
            }
        } else if let Some(dprog) = decode_prog {
            // Near `max_context` (`pos + block_k > max_ctx`) or `remaining_gen == 1`:
            // execute a safe 1-token decode step with `pos < max_ctx`.
            let pos = base_pos as i32;
            let seq_len = pos + 1;
            let vars = build_step_vars_for_program(manifest, protocol, Some(dprog), 1, 1, seq_len as u64);
            fill_plan.stage_async(
                engine,
                &[cur_tok],
                &[pos],
                seq_len,
                1,
                1,
                HistoryTail::tail_with_extra(token_history, &[cur_tok], ngram_width),
                round_sampling,
            )?;
            token_history.push(cur_tok);
            engine
                .run_program(dprog, &vars)
                .map_err(|e| format!("spec_decode tail fallback `{dprog}` at pos={pos} failed: {e}"))?;
            let step_us = engine.stats().last_step_us;
            decode_step_us.push(step_us);
            fallback_steps_run += 1;

            let next_tok = if let Some(obuf) =
                find_device_output_tokens_buffer(manifest, protocol, dprog, round_sampling, logits_buf.is_some())?
            {
                read_int_buffer(manifest, engine.memory(), &obuf)?.first().copied().unwrap_or(cur_tok)
            } else if let Some(lbuf) = logits_buf {
                read_logits_last_row_into(manifest, engine, lbuf, 1, logits_scratch)?;
                sample_logits_with_scratch(
                    manifest.buffers[lbuf].dtype,
                    logits_scratch,
                    round_sampling,
                    SamplingContext::default(),
                    rng,
                    sampler_scratch,
                )
                .map_err(|e| format!("spec_decode tail sampling failed: {e}"))?
                .token_id as i64
            } else {
                return Err(format!("fallback decode `{dprog}` has neither OutputTokens nor Fill::Logits"));
            };
            generated_tokens.push(next_tok);
            cur_tok = next_tok;
            unfed_tail_token = Some(cur_tok);
            if check_eos && is_eos_token(tokenizer, cur_tok) {
                stop_reason = "eos";
                break;
            }
            if !stop_sequences.is_empty() {
                let decoded = decode_tokens_string(tokenizer, &generated_tokens);
                if let Some((_, matched)) = find_earliest_stop(&decoded, stop_sequences) {
                    stop_reason = "stop";
                    matched_stop = Some(matched);
                    break;
                }
            }
        } else {
            if context_override.is_some() {
                return Err(format!(
                    "spec_decode at pos={base_pos} with block_k={primary_block_k} exceeds max_context={}",
                    max_ctx.unwrap_or(0)
                ));
            }
            stop_reason = "length";
            break;
        }
    }

    Ok(SpecDecodeOutcome {
        generated_tokens,
        decode_step_us,
        round_latencies_us,
        rounds_run,
        total_accepted_tokens,
        block_k: primary_block_k,
        stop_reason,
        unfed_tail_token,
        gpu_overshot,
        matched_stop,
    })
}

/// Shared 1-token autoregressive/teacher-forced decode loop used by Turn 1, Turn 2, and batch runs.
#[allow(clippy::too_many_arguments)]
fn run_standard_decode(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    fill_plan: &mut StepFillPlan,
    logits_scratch: &mut Vec<u8>,
    sampler_scratch: &mut SamplerScratch,
    decode_prog: &str,
    logits_buf: Option<&str>,
    tokenizer: Option<&EdgeTokenizer>,
    initial_token: i64,
    forced_decode: &[i64],
    steps: usize,
    ignore_eos: bool,
    stop_sequences: &[String],
    context_override: Option<u64>,
    context_sweep: &[u64],
    token_history: &mut Vec<i64>,
    sampling: SamplingParams,
    rng: &mut Rng,
    default_stop_reason: &'static str,
    keep_final_kv_step: bool,
    mut dump_ctx: StepDumpCtx<'_>,
) -> Result<StandardDecodeOutcome, String> {
    let max_ctx = max_context_limit(manifest, protocol);
    let ngram_width = fill_plan.ngram_width();
    let skip_final_step = should_skip_final_decode_step(
        dump_ctx.dump_dir.is_some(),
        keep_final_kv_step,
        forced_decode.len(),
        steps,
        !context_sweep.is_empty(),
    );

    let mut generated_tokens: Vec<i64> = Vec::with_capacity(steps);
    let mut decode_step_us: Vec<f64> = Vec::with_capacity(steps);
    let mut stop_reason = default_stop_reason;
    let mut next_token = initial_token;
    let mut matched_stop: Option<String> = None;

    for step in 0..steps {
        let is_forced = step < forced_decode.len();
        let cur_tok = if is_forced { forced_decode[step] } else { next_token };
        generated_tokens.push(cur_tok);
        if !ignore_eos && !is_forced && is_eos_token(tokenizer, cur_tok) {
            stop_reason = "eos";
            break;
        }
        if !is_forced && !stop_sequences.is_empty() {
            let decoded = decode_tokens_string(tokenizer, &generated_tokens);
            if let Some((_, matched)) = find_earliest_stop(&decoded, stop_sequences) {
                stop_reason = "stop";
                matched_stop = Some(matched);
                break;
            }
        }
        // Skip the wasted final forward pass when its logits/KV state will never be read
        // (guarded strictly on `!dump_dir && !second_turn && forced_decode.len() < steps && !sweep`).
        if skip_final_step && step + 1 == steps && !is_forced {
            break;
        }

        let pos_usize = if !context_sweep.is_empty() {
            (context_sweep[step % context_sweep.len()].saturating_sub(1)) as usize
        } else if let Some(ctx_ov) = context_override {
            (ctx_ov as usize).saturating_add(step)
        } else {
            token_history.len()
        };
        let seq_len_usize = pos_usize.saturating_add(1);
        if let Some(mc) = max_ctx {
            if seq_len_usize > mc {
                if context_override.is_some() || !context_sweep.is_empty() || is_forced || step == 0 {
                    return Err(format!(
                        "decode `{decode_prog}` step {step} at pos={pos_usize} (seq_len={seq_len_usize}) exceeds manifest max_context ({mc})"
                    ));
                }
                stop_reason = "length";
                break;
            }
        }
        let pos = pos_usize as i32;
        let seq_len = seq_len_usize as i32;

        let vars = build_step_vars_for_program(manifest, protocol, Some(decode_prog), 1, 1, seq_len as u64);
        let step_sampling = SamplingParams { seed: sampling.seed.wrapping_add((step + 1) as u64), ..sampling };
        fill_plan.stage_async(
            engine,
            &[cur_tok],
            &[pos],
            seq_len,
            1,
            1,
            HistoryTail::tail_with_extra(token_history, &[cur_tok], ngram_width),
            step_sampling,
        )?;
        token_history.push(cur_tok);

        run_program_with_after_hooks(
            engine,
            manifest,
            decode_prog,
            &vars,
            dump_ctx.after_hooks,
            dump_ctx.dump_dir,
            &format!("step_{step}"),
            Some(step),
            dump_ctx.dump_index.as_deref_mut(),
            &format!("decode `{decode_prog}` step {step} failed"),
        )?;
        decode_step_us.push(engine.stats().last_step_us);

        let need_next_sample = step + 1 >= forced_decode.len();
        let dev_out_buf = if need_next_sample && dump_ctx.dump_dir.is_none() {
            find_device_output_tokens_buffer(manifest, protocol, decode_prog, step_sampling, logits_buf.is_some())?
        } else {
            None
        };
        if let Some(ref obuf) = dev_out_buf {
            if let Some(tok) = read_int_buffer(manifest, engine.memory(), obuf)?.first().copied() {
                next_token = tok;
            }
        } else if let Some(lbuf) = logits_buf {
            if need_next_sample || dump_ctx.dump_dir.is_some() {
                read_logits_last_row_into(manifest, engine, lbuf, 1, logits_scratch)?;
                // Sample once teacher-forced prefix is exhausted so generation continues
                // cleanly instead of repeating token 0 when `--decode-tokens` < `--steps`.
                if need_next_sample {
                    let sampled = sample_logits_with_scratch(
                        manifest.buffers[lbuf].dtype,
                        logits_scratch,
                        step_sampling,
                        SamplingContext::default(),
                        rng,
                        sampler_scratch,
                    )
                    .map_err(|e| format!("decode step {step} sampling failed: {e}"))?;
                    next_token = sampled.token_id as i64;
                }
                if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
                    let dt = manifest.buffers[lbuf].dtype;
                    let vocab = dtype_elems_for_bytes(dt, logits_scratch.len() as u64) as u64;
                    let entry = write_tensor_dump(
                        dump_dir,
                        &format!("step_{step}_logits"),
                        dt,
                        vec![vocab],
                        logits_scratch,
                        Some(step),
                        true,
                    )
                    .map_err(|e| e.to_string())?;
                    idx.tensors.push(entry);
                }
            }
        }
        if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
            dump_outputs_for_step(manifest, engine, dump_dir, Some(step), 1, dump_ctx.extra_bufs, idx)?;
        }
    }

    Ok(StandardDecodeOutcome { generated_tokens, decode_step_us, stop_reason, next_token, matched_stop })
}

pub fn run(opts: RunOpts) -> Result<(), String> {
    opts.sampling.validate().map_err(|e| e.to_string())?;
    if opts.prompts_jsonl.is_some() {
        return run_batch(opts);
    }
    if opts.out_jsonl.is_some() || opts.resume || opts.reset_expert_cache {
        return Err(
            "`--out-jsonl`, `--resume`, and `--reset-expert-cache` require `--prompts-jsonl <PATH>`".to_string()
        );
    }

    let needs_tok = opts.prompt.is_some()
        || opts.second_prompt.is_some()
        || opts.tokenizer.is_some()
        || (opts.weights.is_some() && opts.program.is_none());
    let (tokenizer, chat_renderer) = if needs_tok {
        load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?
    } else {
        (None, None)
    };

    let prompt_tokens = encode_prompt_tokens(
        tokenizer.as_deref(),
        chat_renderer.as_deref(),
        opts.tokens.as_deref(),
        opts.prompt.as_deref(),
        opts.chat,
        opts.system.as_deref(),
        opts.no_think,
    )?;

    let forced_decode: Vec<i64> = match &opts.decode_tokens {
        Some(csv) => parse_i64_csv(csv)?,
        None => Vec::new(),
    };

    let (mut engine, mut load_telemetry) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: opts.expert_cache_mib,
        kv_resident: opts.kv_resident,
        kv_backing_pages: opts.kv_backing_pages,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: opts.numa_node,
        cpu_threads_override: opts.cpu_threads,
        pin_mode: opts.pin_mode.to_mem_pin_mode(),
        pre_evict_cache: opts.pre_evict_cache,
    })?;
    if opts.eager || opts.dump_after_call.is_some() {
        engine.set_force_eager(true);
    }

    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();

    let extra_dump_bufs: Vec<String> = opts
        .dump_buffers
        .as_deref()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default();

    let after_call_hooks: Vec<(String, String)> = match opts.dump_after_call.as_deref() {
        Some(raw) => parse_after_hooks(&[raw.to_string()], &manifest, "--dump-after-call")?,
        None => Vec::new(),
    };

    engine
        .run_derive_programs(load_telemetry.derive_already_completed)
        .map_err(|e| format!("derive program failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init program failed: {e}"))?;
    load_telemetry.refresh_post_derive(&engine);

    let mut dump_index = DumpIndex {
        model: manifest.model.clone(),
        prompt_tokens: prompt_tokens.clone(),
        generated_tokens: Vec::new(),
        tensors: Vec::new(),
    };

    if let Some(ref explicit_prog) = opts.program {
        return run_explicit_program(
            &mut engine,
            &manifest,
            protocol.as_ref(),
            &load_telemetry,
            &opts,
            explicit_prog,
            &prompt_tokens,
            &extra_dump_bufs,
            &mut dump_index,
        );
    }

    run_single_turn(
        &mut engine,
        &manifest,
        protocol.as_ref(),
        &load_telemetry,
        &opts,
        tokenizer.as_deref(),
        chat_renderer.as_deref(),
        &prompt_tokens,
        &forced_decode,
        &extra_dump_bufs,
        &after_call_hooks,
        &mut dump_index,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_explicit_program(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    load_telemetry: &LoadTelemetry,
    opts: &RunOpts,
    explicit_prog: &str,
    prompt_tokens: &[i64],
    extra_dump_bufs: &[String],
    dump_index: &mut DumpIndex,
) -> Result<(), String> {
    if !manifest.programs.contains_key(explicit_prog) {
        return Err(format!("unknown program `{explicit_prog}`"));
    }
    let block_k = program_tokens_per_seq(manifest, explicit_prog);
    let max_ctx = max_context_limit(manifest, protocol);
    let mut fill_plan = StepFillPlan::from_engine(engine);
    let ngram_width = fill_plan.ngram_width();
    let mut history: Vec<i64> = Vec::with_capacity(opts.steps.saturating_mul(block_k));

    for step in 0..opts.steps {
        let base_pos = step.saturating_mul(block_k);
        let end_pos = base_pos.saturating_add(block_k);
        enforce_max_context(end_pos, max_ctx, &format!("program `{explicit_prog}` step {step}"))?;

        let mut vars =
            build_step_vars_for_program(manifest, protocol, Some(explicit_prog), block_k as u64, 1, end_pos as u64);
        if opts.cycle_update_node_vars {
            // Explicit stress/verification mode: cycle `update_node` vars across declared buckets
            // (or strictly `1..=vspec.max` when unbucketed).
            for (vname, vspec) in &manifest.vars {
                if vspec.graph_mode == GraphMode::UpdateNode {
                    let val = if vspec.buckets.is_empty() {
                        ((step as u64) % 4 + 1).min(vspec.max.max(1))
                    } else {
                        vspec.buckets[step % vspec.buckets.len()]
                    };
                    vars.insert(vname.clone(), val);
                }
            }
        }
        let step_tokens: Vec<i64> = (0..block_k).map(|k| prompt_tokens[(base_pos + k) % prompt_tokens.len()]).collect();
        let step_positions: Vec<i32> = (0..block_k).map(|k| (base_pos + k) as i32).collect();
        let seq_len = if block_k > 1 { (base_pos + 1) as i32 } else { end_pos as i32 };
        let step_sampling = SamplingParams { seed: opts.sampling.seed.wrapping_add(step as u64), ..opts.sampling };
        fill_plan.stage_async(
            engine,
            &step_tokens,
            &step_positions,
            seq_len,
            1,
            block_k,
            HistoryTail::tail_with_extra(&history, &step_tokens, ngram_width),
            step_sampling,
        )?;
        history.extend_from_slice(&step_tokens);
        engine
            .run_program(explicit_prog, &vars)
            .map_err(|e| format!("program `{explicit_prog}` step {step} failed: {e}"))?;

        if let Some(ref dump_dir) = opts.dump_tensors {
            dump_outputs_for_step(manifest, engine, dump_dir, Some(step), block_k, extra_dump_bufs, dump_index)?;
        }
    }
    if let Some(ref dump_dir) = opts.dump_tensors {
        write_dump_index(dump_dir, dump_index).map_err(|e| e.to_string())?;
    }
    let spill_json =
        if opts.test_spill_cost { Some(run_engine_spill_cost_check(manifest, engine, &opts.nvme_dir)?) } else { None };
    print_run_summary(
        manifest,
        engine,
        load_telemetry,
        prompt_tokens,
        &dump_index.generated_tokens,
        "",
        "max_steps",
        0.0,
        &[],
        None,
        None,
        spill_json,
        None,
        opts.json,
    );
    Ok(())
}

/// Checks whether speculative decode can faithfully execute `sampling` on device,
/// falling back cleanly to 1-token CPU logits sampling when a `decode` + `Fill::Logits` path exists
/// or failing closed if neither device nor CPU logits can satisfy `sampling`.
fn should_use_speculative_for_sampling(
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    spec_steps: &[SpecDecodeStep],
    want_speculative: bool,
    decode_name: Option<&str>,
    logits_buf: Option<&str>,
    sampling: SamplingParams,
) -> Result<bool, String> {
    if !want_speculative {
        return Ok(false);
    }
    let Some(widest) = spec_steps.last() else {
        return Ok(false);
    };
    let has_cpu_fallback = decode_name.is_some() && logits_buf.is_some();
    program_supports_device_sampling(manifest, protocol, &widest.spec_prog, sampling, has_cpu_fallback)
}

#[allow(clippy::too_many_arguments)]
fn run_single_turn(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    load_telemetry: &LoadTelemetry,
    opts: &RunOpts,
    tokenizer: Option<&EdgeTokenizer>,
    chat_renderer: Option<&ChatRenderer>,
    prompt_tokens: &[i64],
    forced_decode: &[i64],
    extra_dump_bufs: &[String],
    after_call_hooks: &[(String, String)],
    dump_index: &mut DumpIndex,
) -> Result<(), String> {
    let prefill_name = find_prefill_program(manifest, protocol);
    let decode_name = find_decode_program(manifest, protocol);
    let spec_steps = SpecDecodeStep::discover_all(manifest, protocol);
    let logits_buf = find_logits_buffer(manifest, protocol);
    let mut rng = Rng::new(opts.sampling.seed);
    let mut fill_plan = StepFillPlan::from_engine(engine);
    let mut vmm_ctrl =
        ElasticCliVmmController::try_from_engine(engine, opts.kv_resident.is_some(), opts.preserve_expert_cache);
    let mut logits_scratch: Vec<u8> = Vec::new();
    let mut sampler_scratch = SamplerScratch::new();

    let context_sweep_vals: Vec<u64> = match &opts.context_sweep {
        Some(csv) => parse_i64_csv(csv)?.into_iter().filter(|&v| v > 0).map(|v| v as u64).collect(),
        None => Vec::new(),
    };

    let mut active_vmm_target_tokens = prompt_tokens.len().saturating_add(opts.steps);
    if let Some(ov) = opts.context_override {
        active_vmm_target_tokens = active_vmm_target_tokens.max(ov as usize);
    }
    if let Some(&max_sw) = context_sweep_vals.iter().max() {
        active_vmm_target_tokens = active_vmm_target_tokens.max(max_sw as usize);
    }
    if let Some(mc) = max_context_limit(manifest, protocol) {
        active_vmm_target_tokens = active_vmm_target_tokens.min(mc);
    }
    if let Some(ref mut ctrl) = vmm_ctrl {
        if ctrl.ensure_capacity(engine, active_vmm_target_tokens as u64, 1)? {
            fill_plan.invalidate_cache();
        }
    }

    let mut token_history: Vec<i64> = Vec::new();
    let mut next_token: i64 = forced_decode.first().copied().unwrap_or(0);
    let mut prefill_ms = 0.0f64;

    // 1. Prefill phase (chunked prefill OR decode-only sequential prompt stepping).
    if let Some(ref prefill_prog) = prefill_name {
        let out = run_chunked_prefill(
            engine,
            manifest,
            protocol,
            &mut fill_plan,
            &mut logits_scratch,
            &mut sampler_scratch,
            prefill_prog,
            logits_buf.as_deref(),
            prompt_tokens,
            &mut token_history,
            opts.sampling,
            forced_decode.is_empty(),
            &mut rng,
            "prefill",
            StepDumpCtx {
                dump_dir: opts.dump_tensors.as_deref(),
                extra_bufs: extra_dump_bufs,
                after_hooks: after_call_hooks,
                dump_index: Some(dump_index),
            },
        )?;
        prefill_ms = out.prefill_ms;
        if let Some(tok) = out.next_token {
            next_token = tok;
        }
    } else if let Some(ref decode_prog) = decode_name {
        let out = run_decode_only_prefill(
            engine,
            manifest,
            protocol,
            &mut fill_plan,
            &mut logits_scratch,
            &mut sampler_scratch,
            decode_prog,
            logits_buf.as_deref(),
            prompt_tokens,
            &mut token_history,
            opts.sampling,
            forced_decode.is_empty(),
            &mut rng,
            "prefill",
            StepDumpCtx {
                dump_dir: opts.dump_tensors.as_deref(),
                extra_bufs: extra_dump_bufs,
                after_hooks: after_call_hooks,
                dump_index: Some(dump_index),
            },
        )?;
        prefill_ms = out.prefill_ms;
        if let Some(tok) = out.next_token {
            next_token = tok;
        }
    } else {
        enforce_max_context(prompt_tokens.len(), max_context_limit(manifest, protocol), "prompt")?;
        token_history.extend_from_slice(prompt_tokens);
    }

    // 2. Decode phase (1-token decode OR speculative `spec_decode`).
    let mut stop_reason = "max_steps";
    let mut decode_step_us: Vec<f64> = Vec::new();
    let teacher_forcing = !forced_decode.is_empty();
    let has_second_turn = opts.second_prompt.is_some() || opts.second_tokens.is_some();

    let want_speculative = (opts.speculative || opts.draft_weights.is_some() || decode_name.is_none())
        && !spec_steps.is_empty()
        && !teacher_forcing;
    let use_speculative = should_use_speculative_for_sampling(
        manifest,
        protocol,
        &spec_steps,
        want_speculative,
        decode_name.as_deref(),
        logits_buf.as_deref(),
        opts.sampling,
    )?;
    let mut speculative_json: Option<serde_json::Value> = None;
    let mut turn1_unfed_tail: Option<i64> = None;
    let mut turn1_gpu_overshot = false;

    if use_speculative {
        let spec_prog_name = spec_steps.last().map(|s| s.spec_prog.clone()).unwrap_or_default();
        let spec_out = run_speculative_decode(
            engine,
            manifest,
            protocol,
            &mut fill_plan,
            &mut logits_scratch,
            &mut sampler_scratch,
            &spec_steps,
            decode_name.as_deref(),
            logits_buf.as_deref(),
            tokenizer,
            next_token,
            opts.steps,
            !opts.ignore_eos,
            &[],
            opts.context_override,
            &mut token_history,
            opts.sampling,
            &mut rng,
            "max_steps",
        )?;
        dump_index.generated_tokens = spec_out.generated_tokens;
        decode_step_us = spec_out.decode_step_us;
        stop_reason = spec_out.stop_reason;
        turn1_unfed_tail = spec_out.unfed_tail_token;
        turn1_gpu_overshot = spec_out.gpu_overshot;

        let mean_accept_len = if spec_out.rounds_run > 0 {
            (spec_out.total_accepted_tokens as f64) / (spec_out.rounds_run as f64)
        } else {
            0.0
        };
        let draft_width = spec_out.block_k.saturating_sub(1);
        let acceptance_rate = if spec_out.rounds_run > 0 && draft_width > 0 {
            ((spec_out.total_accepted_tokens.saturating_sub(spec_out.rounds_run)) as f64)
                / ((spec_out.rounds_run * draft_width) as f64)
        } else {
            0.0
        };
        let total_round_ms: f64 = spec_out.round_latencies_us.iter().sum::<f64>() / 1e3;
        let eff_tok_s =
            if total_round_ms > 0.0 { (spec_out.total_accepted_tokens as f64) / (total_round_ms * 1e-3) } else { 0.0 };
        speculative_json = Some(serde_json::json!({
            "enabled": true,
            "program": spec_prog_name,
            "block_size": spec_out.block_k,
            "rounds": spec_out.rounds_run,
            "total_accepted_tokens": spec_out.total_accepted_tokens,
            "mean_accept_len": round3(mean_accept_len),
            "acceptance_rate": round3(acceptance_rate),
            "median_round_ms": round3(compute_median(&spec_out.round_latencies_us) / 1e3),
            "effective_decode_tok_s": round2(eff_tok_s),
        }));
    } else if let Some(ref decode_prog) = decode_name {
        let dec_out = run_standard_decode(
            engine,
            manifest,
            protocol,
            &mut fill_plan,
            &mut logits_scratch,
            &mut sampler_scratch,
            decode_prog,
            logits_buf.as_deref(),
            tokenizer,
            next_token,
            forced_decode,
            opts.steps,
            opts.ignore_eos,
            &[],
            opts.context_override,
            &context_sweep_vals,
            &mut token_history,
            opts.sampling,
            &mut rng,
            "max_steps",
            has_second_turn,
            StepDumpCtx {
                dump_dir: opts.dump_tensors.as_deref(),
                extra_bufs: extra_dump_bufs,
                after_hooks: after_call_hooks,
                dump_index: Some(dump_index),
            },
        )?;
        dump_index.generated_tokens = dec_out.generated_tokens;
        decode_step_us = dec_out.decode_step_us;
        stop_reason = dec_out.stop_reason;
        next_token = dec_out.next_token;
    }

    // 3. Optional second-turn verification (multi-turn cache preservation check, chunked safely).
    let (second_turn_json, cache_preservation_json) = if has_second_turn {
        let (st_json, cp_json) = run_two_turn_cache_check(
            engine,
            manifest,
            protocol,
            &mut fill_plan,
            &mut logits_scratch,
            &mut sampler_scratch,
            opts,
            tokenizer,
            chat_renderer,
            prefill_name.as_deref(),
            decode_name.as_deref(),
            &spec_steps,
            use_speculative,
            logits_buf.as_deref(),
            next_token,
            turn1_unfed_tail,
            turn1_gpu_overshot,
            &mut token_history,
            &mut rng,
            vmm_ctrl.as_mut(),
            &mut active_vmm_target_tokens,
        )?;
        (Some(st_json), cp_json)
    } else {
        (None, None)
    };

    if let Some(ref dump_dir) = opts.dump_tensors {
        write_dump_index(dump_dir, dump_index).map_err(|e| e.to_string())?;
    }

    let spill_json =
        if opts.test_spill_cost { Some(run_engine_spill_cost_check(manifest, engine, &opts.nvme_dir)?) } else { None };

    let generated_text = decode_tokens_string(tokenizer, &dump_index.generated_tokens);

    print_run_summary(
        manifest,
        engine,
        load_telemetry,
        prompt_tokens,
        &dump_index.generated_tokens,
        &generated_text,
        stop_reason,
        prefill_ms,
        &decode_step_us,
        second_turn_json,
        cache_preservation_json,
        spill_json,
        speculative_json,
        opts.json,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_two_turn_cache_check(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    fill_plan: &mut StepFillPlan,
    logits_scratch: &mut Vec<u8>,
    sampler_scratch: &mut SamplerScratch,
    opts: &RunOpts,
    tokenizer: Option<&EdgeTokenizer>,
    chat_renderer: Option<&ChatRenderer>,
    prefill_name: Option<&str>,
    decode_name: Option<&str>,
    spec_steps: &[SpecDecodeStep],
    use_speculative: bool,
    logits_buf: Option<&str>,
    mut next_token: i64,
    turn1_unfed_tail: Option<i64>,
    turn1_gpu_overshot: bool,
    token_history: &mut Vec<i64>,
    rng: &mut Rng,
    vmm_ctrl: Option<&mut ElasticCliVmmController>,
    active_vmm_target_tokens: &mut usize,
) -> Result<(serde_json::Value, Option<serde_json::Value>), String> {
    let slot_owner_buf = find_slot_owner_buffer(manifest, protocol);
    let pre_turn2_owners = slot_owner_buf.as_deref().and_then(|b| read_int_buffer(manifest, engine.memory(), b).ok());

    let turn2_raw = encode_prompt_tokens(
        tokenizer,
        chat_renderer,
        opts.second_tokens.as_deref(),
        opts.second_prompt.as_deref(),
        opts.chat,
        None,
        opts.no_think,
    )?;

    // If Turn 1 was speculative and overshot on a non-rewindable PerSeq recurrent model,
    // rebuild clean sequence state over `token_history` before feeding Turn 2.
    let mut turn2_tokens = Vec::with_capacity(turn2_raw.len() + 1);
    if turn1_gpu_overshot && manifest_has_per_seq_state(manifest, protocol) {
        let saved_hist = std::mem::take(token_history);
        engine.reset_sequence_state(true).map_err(|e| format!("reset after spec overshoot before Turn 2: {e}"))?;
        fill_plan.invalidate_cache();
        turn2_tokens.extend_from_slice(&saved_hist);
    } else if let Some(tail) = turn1_unfed_tail {
        turn2_tokens.push(tail);
    }
    turn2_tokens.extend_from_slice(&turn2_raw);

    if let Some(ctrl) = vmm_ctrl {
        let mut needed = token_history
            .len()
            .saturating_add(turn2_tokens.len())
            .saturating_add(opts.second_steps)
            .max(*active_vmm_target_tokens);
        if let Some(mc) = max_context_limit(manifest, protocol) {
            needed = needed.min(mc);
        }
        *active_vmm_target_tokens = needed;
        if ctrl.ensure_capacity(engine, needed as u64, 1)? {
            fill_plan.invalidate_cache();
        }
    }

    let mut turn2_prefill_ms = 0.0f64;
    if let Some(prefill_prog) = prefill_name {
        let out2 = run_chunked_prefill(
            engine,
            manifest,
            protocol,
            fill_plan,
            logits_scratch,
            sampler_scratch,
            prefill_prog,
            logits_buf,
            &turn2_tokens,
            token_history,
            opts.sampling,
            true,
            rng,
            "second_turn_prefill",
            StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
        )?;
        turn2_prefill_ms = out2.prefill_ms;
        if let Some(tok) = out2.next_token {
            next_token = tok;
        }
    } else if let Some(decode_prog) = decode_name {
        let out2 = run_decode_only_prefill(
            engine,
            manifest,
            protocol,
            fill_plan,
            logits_scratch,
            sampler_scratch,
            decode_prog,
            logits_buf,
            &turn2_tokens,
            token_history,
            opts.sampling,
            true,
            rng,
            "second_turn_prefill",
            StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
        )?;
        turn2_prefill_ms = out2.prefill_ms;
        if let Some(tok) = out2.next_token {
            next_token = tok;
        }
    } else {
        enforce_max_context(
            token_history.len().saturating_add(turn2_tokens.len()),
            max_context_limit(manifest, protocol),
            "second_turn",
        )?;
        token_history.extend_from_slice(&turn2_tokens);
    }

    let mut cache_preservation_json = None;
    if let (Some(ref before), Some(bname)) = (&pre_turn2_owners, slot_owner_buf.as_deref()) {
        if let Ok(after) = read_int_buffer(manifest, engine.memory(), bname) {
            let hot_before = before.iter().filter(|&&v| v >= 0).count();
            let preserved = before.iter().zip(&after).filter(|&(&a, &b)| a >= 0 && a == b).count();
            let ratio = if hot_before > 0 { (preserved as f64) / (hot_before as f64) } else { 1.0 };
            cache_preservation_json = Some(serde_json::json!({
                "slot_owner_buf": bname,
                "hot_slots_before_turn2_prefill": hot_before,
                "hot_slots_preserved_after_turn2_prefill": preserved,
                "preservation_ratio": round3(ratio),
            }));
        }
    }

    let (turn2_gen, turn2_us) = if use_speculative && !spec_steps.is_empty() {
        let spec2 = run_speculative_decode(
            engine,
            manifest,
            protocol,
            fill_plan,
            logits_scratch,
            sampler_scratch,
            spec_steps,
            decode_name,
            logits_buf,
            tokenizer,
            next_token,
            opts.second_steps,
            !opts.ignore_eos,
            &[],
            None,
            token_history,
            opts.sampling,
            rng,
            "max_steps",
        )?;
        (spec2.generated_tokens, spec2.decode_step_us)
    } else if let Some(decode_prog) = decode_name {
        let dec2 = run_standard_decode(
            engine,
            manifest,
            protocol,
            fill_plan,
            logits_scratch,
            sampler_scratch,
            decode_prog,
            logits_buf,
            tokenizer,
            next_token,
            &[],
            opts.second_steps,
            opts.ignore_eos,
            &[],
            None,
            &[],
            token_history,
            opts.sampling,
            rng,
            "max_steps",
            false,
            StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
        )?;
        (dec2.generated_tokens, dec2.decode_step_us)
    } else {
        (Vec::new(), Vec::new())
    };
    let turn2_text = decode_tokens_string(tokenizer, &turn2_gen);
    let turn2_med = compute_median(&turn2_us);
    let second_turn_json = serde_json::json!({
        "prompt_len": turn2_raw.len(),
        "prefill_ms": round2(turn2_prefill_ms),
        "decode_steps": turn2_us.len(),
        "decode_median_ms": round3(turn2_med / 1e3),
        "decode_tok_s": if turn2_med > 0.0 { round2(1e6 / turn2_med) } else { 0.0 },
        "generated_tokens": turn2_gen,
        "generated_text": turn2_text,
    });
    Ok((second_turn_json, cache_preservation_json))
}

/// Decodes generated tokens preserving special markup tags (`<think>`, `<tool_call>`) to match
/// `kaze-edge serve` while still excluding EOS tokens.
fn decode_tokens_string(tok: Option<&EdgeTokenizer>, ids: &[i64]) -> String {
    let Some(t) = tok else {
        return String::new();
    };
    let u32s: Vec<u32> = ids.iter().filter(|&&id| id >= 0 && !t.is_eos(id as u32)).map(|&id| id as u32).collect();
    t.decode(&u32s, false).unwrap_or_default()
}

fn truncate_at_stop(text: String, stops: &[String]) -> String {
    if stops.is_empty() {
        return text;
    }
    if let Some((pos, _)) = find_earliest_stop(&text, stops) {
        text[..pos].to_string()
    } else {
        text
    }
}

fn run_batch(opts: RunOpts) -> Result<(), String> {
    let prompts_path = opts.prompts_jsonl.as_deref().ok_or_else(|| "missing `--prompts-jsonl`".to_string())?;
    let out_path =
        opts.out_jsonl.as_deref().ok_or_else(|| "`--prompts-jsonl` requires `--out-jsonl <PATH>`".to_string())?;
    if opts.program.is_some() {
        return Err("`--prompts-jsonl` cannot be combined with `--program`".to_string());
    }

    let items = load_prompts_jsonl(prompts_path)?;
    if items.is_empty() {
        return Err(format!("`--prompts-jsonl` `{}` contains 0 prompt records", prompts_path.display()));
    }

    let resume_state = if opts.resume { load_resume_state(out_path)? } else { ResumeState::default() };

    let (tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;

    let (mut engine, mut load_telemetry) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        gpu_ordinals: opts.gpu_ordinals.clone(),
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: opts.expert_cache_mib,
        kv_resident: opts.kv_resident,
        kv_backing_pages: opts.kv_backing_pages,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        weight_overlays: opts.weight_overlays.clone(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: opts.numa_node,
        cpu_threads_override: opts.cpu_threads,
        pin_mode: opts.pin_mode.to_mem_pin_mode(),
        pre_evict_cache: opts.pre_evict_cache,
    })?;
    if opts.eager {
        engine.set_force_eager(true);
    }

    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();
    engine
        .run_derive_programs(load_telemetry.derive_already_completed)
        .map_err(|e| format!("derive program failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init program failed: {e}"))?;
    load_telemetry.refresh_post_derive(&engine);

    let prefill_name = find_prefill_program(&manifest, protocol.as_ref());
    let decode_name = find_decode_program(&manifest, protocol.as_ref());
    let spec_steps = SpecDecodeStep::discover_all(&manifest, protocol.as_ref());
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());
    let want_speculative =
        (opts.speculative || opts.draft_weights.is_some() || decode_name.is_none()) && !spec_steps.is_empty();

    let mut fill_plan = StepFillPlan::from_engine(&engine);
    let mut vmm_ctrl =
        ElasticCliVmmController::try_from_engine(&engine, opts.kv_resident.is_some(), opts.preserve_expert_cache);
    let mut logits_scratch: Vec<u8> = Vec::new();
    let mut sampler_scratch = SamplerScratch::new();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create output dir `{}`: {e}", parent.display()))?;
        }
    }
    let mut out_file = if opts.resume {
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(out_path)
            .map_err(|e| format!("open `{}` for resume: {e}", out_path.display()))?;
        if resume_state.had_truncated_tail {
            f.set_len(resume_state.valid_prefix_bytes as u64)
                .map_err(|e| format!("truncate incomplete trailing line in `{}`: {e}", out_path.display()))?;
        }
        f.seek(SeekFrom::End(0)).map_err(|e| format!("seek `{}` to end: {e}", out_path.display()))?;
        if resume_state.needs_leading_newline {
            f.write_all(b"\n").map_err(|e| format!("write newline to `{}`: {e}", out_path.display()))?;
        }
        f
    } else {
        std::fs::File::create(out_path).map_err(|e| format!("create `{}`: {e}", out_path.display()))?
    };

    let preserve_expert_cache = !opts.reset_expert_cache;
    let total_prompts = items.len();
    let mut skipped_resume = 0usize;
    let mut processed = 0usize;
    let mut total_decode_tokens = 0usize;
    let mut total_decode_ms = 0.0f64;
    let mut total_prefill_ms = 0.0f64;
    let t_batch_start = Instant::now();

    for (idx, item) in items.iter().enumerate() {
        if opts.resume && resume_state.completed_ids.contains(&item.id_key) {
            skipped_resume += 1;
            continue;
        }
        if processed > 0 {
            engine
                .reset_sequence_state(preserve_expert_cache)
                .map_err(|e| format!("reset_sequence_state before prompt #{idx} failed: {e}"))?;
            fill_plan.invalidate_cache();
        }

        let item_chat = item.chat.unwrap_or(opts.chat);
        let item_no_think = item.no_think.unwrap_or(opts.no_think);
        let item_system = item.system.as_deref().or(opts.system.as_deref());
        let item_max_tokens = item.max_tokens.unwrap_or(opts.steps);
        let item_ignore_eos = item.ignore_eos.unwrap_or(opts.ignore_eos);
        let item_stops: &[String] = item.stop.as_deref().unwrap_or(&[]);
        let item_sampling = SamplingParams::validated(
            item.temperature.unwrap_or(opts.sampling.temperature),
            item.top_k.unwrap_or(opts.sampling.top_k),
            item.top_p.unwrap_or(opts.sampling.top_p),
            item.min_p.unwrap_or(opts.sampling.min_p),
            item.seed.unwrap_or(opts.sampling.seed),
            opts.sampling.presence_penalty,
            opts.sampling.frequency_penalty,
            opts.sampling.repetition_penalty,
            opts.sampling.min_tokens,
            item_ignore_eos,
            false,
            0,
        )
        .map_err(|e| format!("prompt id={} invalid sampling params: {e}", item.id_key))?;
        let mut rng = Rng::new(item_sampling.seed);

        let prompt_tokens = if let Some(ref toks) = item.tokens {
            if toks.is_empty() {
                return Err(format!("prompt id={} has empty `tokens` array", item.id_key));
            }
            toks.clone()
        } else {
            encode_prompt_tokens(
                tokenizer.as_deref(),
                chat_renderer.as_deref(),
                None,
                item.prompt.as_deref(),
                item_chat,
                item_system,
                item_no_think,
            )?
        };

        let mut token_history: Vec<i64> = Vec::with_capacity(prompt_tokens.len() + item_max_tokens);
        if let Some(ref mut ctrl) = vmm_ctrl {
            let mut item_target = prompt_tokens.len().saturating_add(item_max_tokens);
            if let Some(mc) = max_context_limit(&manifest, protocol.as_ref()) {
                item_target = item_target.min(mc);
            }
            if ctrl.ensure_capacity(&mut engine, item_target as u64, 1)? {
                fill_plan.invalidate_cache();
            }
        }
        let mut next_token: i64 = 0;
        let mut prefill_ms = 0.0f64;
        let mut prefill_sampled_first = false;

        if let Some(ref prefill_prog) = prefill_name {
            let out = run_chunked_prefill(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                &mut fill_plan,
                &mut logits_scratch,
                &mut sampler_scratch,
                prefill_prog,
                logits_buf.as_deref(),
                &prompt_tokens,
                &mut token_history,
                item_sampling,
                true,
                &mut rng,
                &format!("prompt id={} prefill", item.id_key),
                StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
            )?;
            prefill_ms = out.prefill_ms;
            if let Some(tok) = out.next_token {
                next_token = tok;
                prefill_sampled_first = true;
            }
        } else if let Some(ref decode_prog) = decode_name {
            let out = run_decode_only_prefill(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                &mut fill_plan,
                &mut logits_scratch,
                &mut sampler_scratch,
                decode_prog,
                logits_buf.as_deref(),
                &prompt_tokens,
                &mut token_history,
                item_sampling,
                true,
                &mut rng,
                &format!("prompt id={} prefill", item.id_key),
                StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
            )?;
            prefill_ms = out.prefill_ms;
            if let Some(tok) = out.next_token {
                next_token = tok;
                prefill_sampled_first = true;
            }
        } else {
            enforce_max_context(
                prompt_tokens.len(),
                max_context_limit(&manifest, protocol.as_ref()),
                &format!("prompt id={}", item.id_key),
            )?;
            token_history.extend_from_slice(&prompt_tokens);
        }

        let item_use_speculative = should_use_speculative_for_sampling(
            &manifest,
            protocol.as_ref(),
            &spec_steps,
            want_speculative,
            decode_name.as_deref(),
            logits_buf.as_deref(),
            item_sampling,
        )?;

        let t_decode = Instant::now();
        let (generated_tokens, finish_reason, rounds_run, total_accepted_tokens, block_k, _matched_stop) =
            if item_use_speculative {
                let spec_out = run_speculative_decode(
                    &mut engine,
                    &manifest,
                    protocol.as_ref(),
                    &mut fill_plan,
                    &mut logits_scratch,
                    &mut sampler_scratch,
                    &spec_steps,
                    decode_name.as_deref(),
                    logits_buf.as_deref(),
                    tokenizer.as_deref(),
                    next_token,
                    item_max_tokens,
                    !item_ignore_eos,
                    item_stops,
                    None,
                    &mut token_history,
                    item_sampling,
                    &mut rng,
                    "length",
                )?;
                (
                    spec_out.generated_tokens,
                    spec_out.stop_reason,
                    spec_out.rounds_run,
                    spec_out.total_accepted_tokens,
                    spec_out.block_k,
                    spec_out.matched_stop,
                )
            } else if let Some(ref decode_prog) = decode_name {
                let dec_out = run_standard_decode(
                    &mut engine,
                    &manifest,
                    protocol.as_ref(),
                    &mut fill_plan,
                    &mut logits_scratch,
                    &mut sampler_scratch,
                    decode_prog,
                    logits_buf.as_deref(),
                    tokenizer.as_deref(),
                    next_token,
                    &[],
                    item_max_tokens,
                    item_ignore_eos,
                    item_stops,
                    None,
                    &[],
                    &mut token_history,
                    item_sampling,
                    &mut rng,
                    "length",
                    false,
                    StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
                )?;
                (dec_out.generated_tokens, dec_out.stop_reason, 0, 0, 1, dec_out.matched_stop)
            } else {
                (Vec::new(), "length", 0, 0, 1, None)
            };
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;

        // Exclude token 0 sampled during prefill from decode-phase throughput denominator.
        let (decode_tokens, decode_tok_s) =
            compute_batch_decode_metrics(generated_tokens.len(), prefill_sampled_first, decode_ms);
        let mean_accept_len = if rounds_run > 0 { (total_accepted_tokens as f64) / (rounds_run as f64) } else { 0.0 };
        let draft_width = block_k.saturating_sub(1);
        let acceptance_rate = if rounds_run > 0 && draft_width > 0 {
            ((total_accepted_tokens.saturating_sub(rounds_run)) as f64) / ((rounds_run * draft_width) as f64)
        } else {
            0.0
        };

        let generated_text =
            truncate_at_stop(decode_tokens_string(tokenizer.as_deref(), &generated_tokens), item_stops);
        let record = BatchResultRecord {
            id: item.id.clone(),
            prompt_len: prompt_tokens.len(),
            decode_tokens,
            finish_reason,
            prefill_ms,
            decode_ms,
            decode_tok_s,
            speculative_rounds: rounds_run,
            total_accepted_tokens,
            mean_accept_len,
            acceptance_rate,
            generated_tokens,
            generated_text,
        };
        let line =
            serde_json::to_string(&record.to_json_value()).map_err(|e| format!("serialize result record: {e}"))?;
        writeln!(out_file, "{line}").map_err(|e| format!("write `{}`: {e}", out_path.display()))?;
        out_file.flush().map_err(|e| format!("flush `{}`: {e}", out_path.display()))?;

        processed += 1;
        total_decode_tokens += decode_tokens;
        total_decode_ms += decode_ms;
        total_prefill_ms += prefill_ms;
    }

    let wall_s = t_batch_start.elapsed().as_secs_f64();
    let agg_tok_s = if total_decode_ms > 0.0 { (total_decode_tokens as f64) / (total_decode_ms * 1e-3) } else { 0.0 };
    let (rss_now_mib, hwm_now_mib) = read_proc_rss_hwm_mib();
    let batch_summary = serde_json::json!({
        "pass": true,
        "status": "ok",
        "mode": "batch_jsonl",
        "model": manifest.model,
        "prompts_total": total_prompts,
        "prompts_processed": processed,
        "prompts_skipped_resume": skipped_resume,
        "out_jsonl": out_path.display().to_string(),
        "load_ms": round2(load_telemetry.total_ms),
        "prefill_total_ms": round2(total_prefill_ms),
        "decode_total_ms": round2(total_decode_ms),
        "decode_tokens_total": total_decode_tokens,
        "decode_tok_s": round2(agg_tok_s),
        "wall_s": round2(wall_s),
        "graph_captures": engine.stats().graph_captures,
        "graph_launches": engine.stats().graph_launches,
        "rss_mib": round2(rss_now_mib),
        "hwm_mib": round2(hwm_now_mib),
    });
    println!("{}", format_json_output(&batch_summary, opts.json)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn print_run_summary(
    manifest: &Manifest,
    engine: &Engine,
    load: &LoadTelemetry,
    prompt_tokens: &[i64],
    generated_tokens: &[i64],
    generated_text: &str,
    stop_reason: &str,
    prefill_ms: f64,
    decode_step_us: &[f64],
    second_turn: Option<serde_json::Value>,
    cache_preservation: Option<serde_json::Value>,
    spill_cost: Option<serde_json::Value>,
    speculative: Option<serde_json::Value>,
    compact_json: bool,
) {
    let st = engine.stats();
    let (rss_now_mib, hwm_now_mib) = read_proc_rss_hwm_mib();
    let decode_med_us = compute_median(decode_step_us);
    let decode_tok_s = if decode_med_us > 0.0 { 1e6 / decode_med_us } else { 0.0 };
    let prefill_tok_s = if prefill_ms > 0.0 { (prompt_tokens.len() as f64) / (prefill_ms * 1e-3) } else { 0.0 };

    let mut out = serde_json::json!({
        "pass": true,
        "status": "ok",
        "model": manifest.model,
        "numa_node": engine.gpu_numa_node,
        "prompt_len": prompt_tokens.len(),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "generated_text": generated_text,
        "stop_reason": stop_reason,
        "prefill_ms": round2(prefill_ms),
        "prefill_tok_s": round2(prefill_tok_s),
        "decode_steps": decode_step_us.len(),
        "decode_median_ms": round3(decode_med_us / 1e3),
        "decode_tok_s": round2(decode_tok_s),
        "load_stats": {
            "format": load.format,
            "pin_mode": load.pin_mode,
            "buffers_loaded": load.buffers_loaded,
            "kew_buffers_loaded": load.kew_buffers_loaded,
            "derive_already_completed": load.derive_already_completed,
            "overflowed_buffers": load.overflowed_buffers,
            "read_ms": load.read_ms,
            "pin_ms": load.pin_ms,
            "h2d_ms": load.h2d_ms,
            "alloc_ms": load.alloc_ms,
            "init_ms": load.init_ms,
            "total_ms": load.total_ms,
            "vram_static_mib": load.vram_static_mib,
            "vram_vmm_mib": load.vram_vmm_mib,
            "host_pinned_mib": load.host_pinned_mib,
            "host_unpinned_anon_mib": load.host_unpinned_anon_mib,
            "host_file_mmap_mib": load.host_file_mmap_mib,
            "host_mapped_mib": load.host_mapped_mib,
            "rss_mib": round2(rss_now_mib.max(load.rss_mib)),
            "hwm_mib": round2(hwm_now_mib.max(load.hwm_mib)),
        },
        "stats": {
            "graph_captures": st.graph_captures,
            "graph_launches": st.graph_launches,
            "eager_runs": st.eager_runs,
            "host_func_calls": st.host_func_calls,
            "node_updates": st.node_updates,
            "worker_dispatches": st.worker_dispatches,
            "dma_bytes_transferred": st.dma_bytes_transferred,
            "nvme_bytes_read": st.nvme_bytes_read,
            "nvme_unique_sectors": st.nvme_unique_sectors,
            "last_step_us": round2(st.last_step_us),
        },
        "last_telemetry": engine.last_telemetry(),
    });
    if let Some(st_val) = second_turn {
        out["second_turn"] = st_val;
    }
    if let Some(cp_val) = cache_preservation {
        out["cache_preservation"] = cp_val;
    }
    if let Some(sp_val) = spill_cost {
        out["spill_cost"] = sp_val;
    }
    if let Some(spec_val) = speculative {
        out["speculative"] = spec_val;
    }
    println!("{}", format_json_output(&out, compact_json).unwrap_or_else(|_| out.to_string()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforce_max_context_fails_closed_above_ceiling() {
        assert!(enforce_max_context(1024, Some(1024), "prefill").is_ok());
        assert!(enforce_max_context(1024, None, "prefill").is_ok());
        let err = enforce_max_context(1025, Some(1024), "prefill").unwrap_err();
        assert!(err.contains("1025") && err.contains("1024"));
    }

    #[test]
    fn final_decode_step_skip_respects_dump_second_turn_forced_and_sweep_caveats() {
        // Pure generation with no dump/second_turn/sweep/full-forcing skips wasted final step.
        assert!(should_skip_final_decode_step(false, false, 0, 12, false));
        assert!(should_skip_final_decode_step(false, false, 3, 12, false));
        // Any dump_dir, second_turn, full teacher forcing, or context sweep MUST keep final step!
        assert!(!should_skip_final_decode_step(true, false, 0, 12, false));
        assert!(!should_skip_final_decode_step(false, true, 0, 12, false));
        assert!(!should_skip_final_decode_step(false, false, 12, 12, false));
        assert!(!should_skip_final_decode_step(false, false, 0, 12, true));
    }

    #[test]
    fn batch_decode_metrics_exclude_prefill_token_zero() {
        // max_tokens = 1 with prefill-sampled token 0 -> 0 decode-phase tokens, 0.0 decode_tok_s.
        let (toks, tps) = compute_batch_decode_metrics(1, true, 0.05);
        assert_eq!(toks, 0);
        assert_eq!(tps, 0.0);

        // max_tokens = 65 (1 prefill + 64 decode in 1000 ms) -> 64 decode tokens, 64.0 tok/s.
        let (toks2, tps2) = compute_batch_decode_metrics(65, true, 1000.0);
        assert_eq!(toks2, 64);
        assert!((tps2 - 64.0).abs() < 1e-6);

        // No prefill token sampled -> all generated tokens belong to decode.
        let (toks3, tps3) = compute_batch_decode_metrics(10, false, 500.0);
        assert_eq!(toks3, 10);
        assert!((tps3 - 20.0).abs() < 1e-6);
    }

    #[test]
    fn spec_burst_accounting_syncs_history_on_mid_burst_eos_and_excludes_overshoot() {
        // Case 1: Normal non-truncated burst (K=4, all 4 accepted, max_tokens=10).
        let mut hist = vec![10, 20, 30];
        let mut gen = vec![100];
        let acc = account_spec_burst(100, &[101, 102, 103, 104], 10, true, |t| t == 2, &mut hist, &mut gen);
        assert_eq!(acc.consumed, 4);
        assert!(!acc.hit_eos);
        assert!(!acc.overshot);
        assert_eq!(gen, vec![100, 101, 102, 103, 104]);
        assert_eq!(hist, vec![10, 20, 30, 100, 101, 102, 103]);
        assert_eq!(acc.unfed_tail_token, Some(104));

        // Case 2: Mid-burst EOS at index 1 (`102 == EOS`) -> consumes ONLY 2 tokens, syncs history!
        let mut hist2 = vec![10, 20, 30];
        let mut gen2 = vec![100];
        let acc2 = account_spec_burst(100, &[101, 2, 103, 104], 10, true, |t| t == 2, &mut hist2, &mut gen2);
        assert_eq!(acc2.consumed, 2);
        assert!(acc2.hit_eos);
        assert!(acc2.overshot);
        assert_eq!(gen2, vec![100, 101, 2]);
        assert_eq!(hist2, vec![10, 20, 30, 100, 101, 2]);
        assert_eq!(acc2.unfed_tail_token, None);

        // Case 3: `max_tokens = 3` overshoot (only 2 slots left for 4-token burst).
        let mut hist3 = vec![10, 20];
        let mut gen3 = vec![100];
        let acc3 = account_spec_burst(100, &[101, 102, 103, 104], 3, true, |_| false, &mut hist3, &mut gen3);
        assert_eq!(acc3.consumed, 2);
        assert!(!acc3.hit_eos);
        assert!(acc3.overshot);
        assert_eq!(gen3, vec![100, 101, 102]);
        assert_eq!(hist3, vec![10, 20, 100, 101, 102]);
        assert_eq!(acc3.unfed_tail_token, None);
    }

    #[test]
    fn spec_step_selection_falls_back_near_max_context_and_one_token_tail() {
        let mk = |k: usize, mc: usize| SpecDecodeStep {
            spec_prog: format!("spec_{k}"),
            block_k: k,
            draft_prog: None,
            output_tokens_buf: "out_toks".to_string(),
            accepted_count_buf: "out_cnt".to_string(),
            max_context: Some(mc),
        };
        let steps = vec![mk(3, 100), mk(5, 100)];
        // Far from ceiling -> picks widest K=5.
        assert_eq!(select_spec_step_for_pos(&steps, 90, 10, true).map(|s| s.block_k), Some(5));
        // At max_ctx - 3 (pos = 97): K=5 overflows (97+5 > 100), picks narrower K=3 (97+3 == 100)!
        assert_eq!(select_spec_step_for_pos(&steps, 97, 10, true).map(|s| s.block_k), Some(3));
        // At max_ctx - 2 (pos = 98): neither K=5 nor K=3 fits -> None (falls back to 1-token decode).
        assert_eq!(select_spec_step_for_pos(&steps, 98, 10, true).map(|s| s.block_k), None);
        // Remaining 1 token with decode fallback -> None (avoids overshoot).
        assert_eq!(select_spec_step_for_pos(&steps, 50, 1, true).map(|s| s.block_k), None);
    }

    #[test]
    fn stop_sequence_matching_truncates_at_earliest_match() {
        let stops = vec!["###".to_string(), "\n\n".to_string()];
        assert_eq!(truncate_at_stop("hello\n\nworld###".to_string(), &stops), "hello");
        assert_eq!(truncate_at_stop("hello###world\n\n".to_string(), &stops), "hello");
        assert_eq!(truncate_at_stop("no stop here".to_string(), &stops), "no stop here");
    }
}
