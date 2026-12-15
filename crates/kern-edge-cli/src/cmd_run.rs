//! `kern-edge run`: single-prompt, synthetic `--program`, speculative `spec_decode`,
//! multi-turn, and crash-resumable `--prompts-jsonl` batch inference.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kern_edge_exec::Engine;
use kern_edge_manifest::{Fill, GraphMode, Manifest, Protocol};
use kern_edge_serve::{ChatRenderer, EdgeTokenizer};
use kern_edge_test::{compute_median, write_dump_index, write_tensor_dump, DumpIndex};

use crate::batch::{load_prompts_jsonl, load_resume_state, BatchResultRecord, ResumeState};
use crate::common::{
    build_engine, build_step_vars, dump_outputs_for_step, encode_prompt_tokens, find_auxiliary_draft_program,
    find_decode_program, find_device_output_tokens_buffer, find_fill_buffer, find_logits_buffer, find_prefill_program,
    find_slot_owner_buffer, find_spec_decode_program, is_eos_token, load_tokenizer_and_chat, max_total_tokens,
    parse_after_hooks, parse_i64_csv, populate_step_fills, program_tokens_per_seq, read_int_buffer,
    read_logits_last_row, read_proc_rss_hwm_mib, round2, round3, run_engine_spill_cost_check,
    run_program_with_after_hooks, CliPinMode, EngineLoadOpts, LoadTelemetry,
};
use crate::sampler::{sample_logits, Rng, SamplingParams};

pub struct RunOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub speculative: bool,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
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
    pub eager: bool,
    pub prompts_jsonl: Option<PathBuf>,
    pub out_jsonl: Option<PathBuf>,
    pub resume: bool,
    pub reset_expert_cache: bool,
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
}

struct StandardDecodeOutcome {
    generated_tokens: Vec<i64>,
    decode_step_us: Vec<f64>,
    stop_reason: &'static str,
    next_token: i64,
}

/// Runs chunked prefill for `tokens` starting at `token_history.len()`, updating `token_history`.
/// Shared across turn-1, turn-2 (chunking long multi-turn prompts cleanly), and batch mode.
#[allow(clippy::too_many_arguments)]
fn run_chunked_prefill(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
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
    let max_chunk = max_total_tokens(manifest, protocol).unwrap_or(tokens.len().max(1));
    let start_pos = token_history.len();

    let tp0 = Instant::now();
    let mut offset = 0usize;
    let mut last_chunk_len = 1usize;
    let mut chunk_idx = 0usize;
    while offset < tokens.len() {
        let end = (offset + max_chunk).min(tokens.len());
        let chunk = &tokens[offset..end];
        let positions: Vec<i32> = (0..chunk.len()).map(|i| (start_pos + offset + i) as i32).collect();
        token_history.extend_from_slice(chunk);
        let seq_len = token_history.len() as i32;
        let vars = build_step_vars(manifest, chunk.len() as u64, 1, seq_len as u64);
        populate_step_fills(
            manifest,
            protocol,
            engine.memory_mut(),
            chunk,
            &positions,
            seq_len,
            token_history,
            sampling,
        )?;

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
        find_device_output_tokens_buffer(manifest, protocol, prefill_prog, sampling, logits_buf.is_some())
    } else {
        None
    };
    if let Some(ref obuf) = dev_out_buf {
        if let Some(tok) = read_int_buffer(manifest, engine.memory(), obuf)?.first().copied() {
            sampled_next = Some(tok);
        }
    } else if let Some(lbuf) = logits_buf {
        if sample_first_token || dump_ctx.dump_dir.is_some() {
            let last_row = read_logits_last_row(manifest, engine, lbuf, last_chunk_len)?;
            if sample_first_token {
                sampled_next = Some(sample_logits(manifest.buffers[lbuf].dtype, &last_row, sampling, rng) as i64);
            }
            if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
                let dt = manifest.buffers[lbuf].dtype;
                let vocab = (last_row.len() as u64) / dt.bytes().max(1);
                let entry = write_tensor_dump(dump_dir, "prefill_last_logits", dt, vec![vocab], &last_row, None, true)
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

/// Shared speculative `spec_decode` generation loop used by both single-prompt and batch runs.
#[allow(clippy::too_many_arguments)]
fn run_speculative_decode(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    spec_prog: &str,
    draft_prog: Option<&str>,
    logits_buf: Option<&str>,
    tokenizer: Option<&EdgeTokenizer>,
    initial_token: i64,
    max_tokens: usize,
    check_eos: bool,
    context_override: Option<u64>,
    token_history: &mut Vec<i64>,
    sampling: SamplingParams,
    rng: &mut Rng,
    default_stop_reason: &'static str,
) -> Result<SpecDecodeOutcome, String> {
    let block_k = program_tokens_per_seq(manifest, spec_prog);
    let out_tokens_buf = find_fill_buffer(manifest, Fill::OutputTokens);
    let out_count_buf = find_fill_buffer(manifest, Fill::AcceptedCount);

    let mut cur_tok = initial_token;
    let mut rounds_run = 0usize;
    let mut total_accepted_tokens = 0usize;
    let mut round_latencies_us: Vec<f64> = Vec::new();
    let mut decode_step_us: Vec<f64> = Vec::with_capacity(max_tokens);
    let mut generated_tokens: Vec<i64> = Vec::with_capacity(max_tokens);
    let mut stop_reason = default_stop_reason;

    if max_tokens > 0 {
        generated_tokens.push(cur_tok);
        if check_eos && is_eos_token(tokenizer, cur_tok) {
            stop_reason = "eos";
        }
    }

    while stop_reason != "eos" && generated_tokens.len() < max_tokens {
        let base_pos = context_override.map(|c| (c as usize) + total_accepted_tokens).unwrap_or(token_history.len());
        let mut round_in_tokens = vec![0i64; block_k];
        round_in_tokens[0] = cur_tok;
        let positions: Vec<i32> = (0..block_k).map(|i| (base_pos + i) as i32).collect();
        let seq_len = (base_pos + 1) as i32;

        let mut hist_with_seed = token_history.clone();
        hist_with_seed.push(cur_tok);

        let vars = build_step_vars(manifest, block_k as u64, 1, (base_pos + block_k) as u64);
        let round_sampling = SamplingParams { seed: sampling.seed.wrapping_add(rounds_run as u64), ..sampling };
        populate_step_fills(
            manifest,
            protocol,
            engine.memory_mut(),
            &round_in_tokens,
            &positions,
            seq_len,
            &hist_with_seed,
            round_sampling,
        )?;

        let t_round = Instant::now();
        if let Some(dprog) = draft_prog {
            engine.run_program(dprog, &vars).map_err(|e| format!("draft `{dprog}` step {rounds_run} failed: {e}"))?;
        }
        engine
            .run_program(spec_prog, &vars)
            .map_err(|e| format!("spec_decode `{spec_prog}` #{rounds_run} failed: {e}"))?;
        let round_us = t_round.elapsed().as_secs_f64() * 1e6;
        round_latencies_us.push(round_us);
        rounds_run += 1;

        let accepted_slice: Vec<i64> = if let (Some(ref cbuf), Some(ref tbuf)) = (&out_count_buf, &out_tokens_buf) {
            let raw_cnt = read_int_buffer(manifest, engine.memory(), cbuf)?.first().copied().unwrap_or(1);
            let cnt = (raw_cnt.clamp(1, block_k as i64)) as usize;
            let all_toks = read_int_buffer(manifest, engine.memory(), tbuf)?;
            all_toks.into_iter().take(cnt).collect()
        } else if let Some(lbuf) = logits_buf {
            let row_bytes = read_logits_last_row(manifest, engine, lbuf, 1)?;
            let pred = sample_logits(manifest.buffers[lbuf].dtype, &row_bytes, round_sampling, rng) as i64;
            vec![pred]
        } else {
            vec![cur_tok]
        };

        let n_acc = accepted_slice.len().max(1);
        total_accepted_tokens += n_acc;
        let per_tok_us = round_us / (n_acc as f64);

        token_history.push(cur_tok);
        let mut hit_eos = false;
        for (idx, &tok) in accepted_slice.iter().enumerate() {
            if idx + 1 < accepted_slice.len() {
                token_history.push(tok);
            }
            if generated_tokens.len() < max_tokens {
                decode_step_us.push(per_tok_us);
                generated_tokens.push(tok);
                if check_eos && is_eos_token(tokenizer, tok) {
                    stop_reason = "eos";
                    hit_eos = true;
                    break;
                }
            }
        }
        cur_tok = *accepted_slice.last().unwrap_or(&cur_tok);
        if hit_eos {
            break;
        }
    }

    Ok(SpecDecodeOutcome {
        generated_tokens,
        decode_step_us,
        round_latencies_us,
        rounds_run,
        total_accepted_tokens,
        block_k,
        stop_reason,
    })
}

/// Shared 1-token autoregressive/teacher-forced decode loop used by Turn 1, Turn 2, and batch runs.
#[allow(clippy::too_many_arguments)]
fn run_standard_decode(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    decode_prog: &str,
    logits_buf: Option<&str>,
    tokenizer: Option<&EdgeTokenizer>,
    initial_token: i64,
    forced_decode: &[i64],
    steps: usize,
    ignore_eos: bool,
    context_override: Option<u64>,
    context_sweep: &[u64],
    token_history: &mut Vec<i64>,
    sampling: SamplingParams,
    rng: &mut Rng,
    default_stop_reason: &'static str,
    mut dump_ctx: StepDumpCtx<'_>,
) -> Result<StandardDecodeOutcome, String> {
    let mut generated_tokens: Vec<i64> = Vec::with_capacity(steps);
    let mut decode_step_us: Vec<f64> = Vec::with_capacity(steps);
    let mut stop_reason = default_stop_reason;
    let mut next_token = initial_token;

    for step in 0..steps {
        let is_forced = step < forced_decode.len();
        let cur_tok = if is_forced { forced_decode[step] } else { next_token };
        generated_tokens.push(cur_tok);
        if !ignore_eos && !is_forced && is_eos_token(tokenizer, cur_tok) {
            stop_reason = "eos";
            break;
        }
        let pos = if !context_sweep.is_empty() {
            (context_sweep[step % context_sweep.len()].saturating_sub(1)) as i32
        } else if let Some(ctx_ov) = context_override {
            (ctx_ov as i32) + (step as i32)
        } else {
            token_history.len() as i32
        };
        token_history.push(cur_tok);
        let seq_len = pos + 1;

        let vars = build_step_vars(manifest, 1, 1, seq_len as u64);
        let step_sampling = SamplingParams { seed: sampling.seed.wrapping_add((step + 1) as u64), ..sampling };
        populate_step_fills(
            manifest,
            protocol,
            engine.memory_mut(),
            &[cur_tok],
            &[pos],
            seq_len,
            token_history,
            step_sampling,
        )?;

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
            find_device_output_tokens_buffer(manifest, protocol, decode_prog, step_sampling, logits_buf.is_some())
        } else {
            None
        };
        if let Some(ref obuf) = dev_out_buf {
            if let Some(tok) = read_int_buffer(manifest, engine.memory(), obuf)?.first().copied() {
                next_token = tok;
            }
        } else if let Some(lbuf) = logits_buf {
            if need_next_sample || dump_ctx.dump_dir.is_some() {
                let row = read_logits_last_row(manifest, engine, lbuf, 1)?;
                // Sample once teacher-forced prefix is exhausted so generation continues
                // cleanly instead of repeating token 0 when `--decode-tokens` < `--steps`.
                if need_next_sample {
                    next_token = sample_logits(manifest.buffers[lbuf].dtype, &row, sampling, rng) as i64;
                }
                if let (Some(dump_dir), Some(ref mut idx)) = (dump_ctx.dump_dir, dump_ctx.dump_index.as_mut()) {
                    let dt = manifest.buffers[lbuf].dtype;
                    let vocab = (row.len() as u64) / dt.bytes().max(1);
                    let entry = write_tensor_dump(
                        dump_dir,
                        &format!("step_{step}_logits"),
                        dt,
                        vec![vocab],
                        &row,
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

    Ok(StandardDecodeOutcome { generated_tokens, decode_step_us, stop_reason, next_token })
}

pub fn run(opts: RunOpts) -> Result<(), String> {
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

    let (mut engine, load_telemetry) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: opts.expert_cache_mib,
        kv_resident: opts.kv_resident,
        kv_backing_pages: opts.kv_backing_pages,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: opts.numa_node,
        cpu_threads_override: opts.cpu_threads,
        pin_mode: opts.pin_mode,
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
    for step in 0..opts.steps {
        let mut vars = build_step_vars(manifest, 1, 1, (step + 1) as u64);
        // Cycle `update_node` vars across declared buckets (or strictly `1..=vspec.max` when unbucketed).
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
        let step_sampling = SamplingParams { seed: opts.sampling.seed.wrapping_add(step as u64), ..opts.sampling };
        populate_step_fills(
            manifest,
            protocol,
            engine.memory_mut(),
            &[prompt_tokens[step % prompt_tokens.len()]],
            &[step as i32],
            (step + 1) as i32,
            &prompt_tokens[..=step.min(prompt_tokens.len() - 1)],
            step_sampling,
        )?;
        engine
            .run_program(explicit_prog, &vars)
            .map_err(|e| format!("program `{explicit_prog}` step {step} failed: {e}"))?;

        if let Some(ref dump_dir) = opts.dump_tensors {
            dump_outputs_for_step(manifest, engine, dump_dir, Some(step), 1, extra_dump_bufs, dump_index)?;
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
    );
    Ok(())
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
    let spec_name = find_spec_decode_program(manifest, protocol);
    let draft_name = find_auxiliary_draft_program(manifest, protocol);
    let logits_buf = find_logits_buffer(manifest, protocol);
    let mut rng = Rng::new(opts.sampling.seed);

    let mut token_history: Vec<i64> = Vec::new();
    let mut next_token: i64 = forced_decode.first().copied().unwrap_or(0);
    let mut prefill_ms = 0.0f64;

    // 1. Prefill phase (chunked if prompt exceeds `total_tokens.max`).
    if let Some(ref prefill_prog) = prefill_name {
        let out = run_chunked_prefill(
            engine,
            manifest,
            protocol,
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
    } else {
        token_history.extend_from_slice(prompt_tokens);
    }

    // 2. Decode phase (1-token decode OR speculative `spec_decode`).
    let mut stop_reason = "max_steps";
    let mut decode_step_us: Vec<f64> = Vec::new();
    let teacher_forcing = !forced_decode.is_empty();

    let context_sweep_vals: Vec<u64> = match &opts.context_sweep {
        Some(csv) => parse_i64_csv(csv)?.into_iter().filter(|&v| v > 0).map(|v| v as u64).collect(),
        None => Vec::new(),
    };

    let use_speculative = (opts.speculative || opts.draft_weights.is_some() || decode_name.is_none())
        && spec_name.is_some()
        && !teacher_forcing;
    let mut speculative_json: Option<serde_json::Value> = None;

    if use_speculative {
        let spec_prog = spec_name.as_deref().expect("checked is_some");
        let spec_out = run_speculative_decode(
            engine,
            manifest,
            protocol,
            spec_prog,
            draft_name.as_deref(),
            logits_buf.as_deref(),
            tokenizer,
            next_token,
            opts.steps,
            !opts.ignore_eos,
            opts.context_override,
            &mut token_history,
            opts.sampling,
            &mut rng,
            "max_steps",
        )?;
        dump_index.generated_tokens = spec_out.generated_tokens;
        decode_step_us = spec_out.decode_step_us;
        stop_reason = spec_out.stop_reason;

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
            "program": spec_prog,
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
            decode_prog,
            logits_buf.as_deref(),
            tokenizer,
            next_token,
            forced_decode,
            opts.steps,
            opts.ignore_eos,
            opts.context_override,
            &context_sweep_vals,
            &mut token_history,
            opts.sampling,
            &mut rng,
            "max_steps",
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
    let (second_turn_json, cache_preservation_json) = if opts.second_prompt.is_some() || opts.second_tokens.is_some() {
        let (st_json, cp_json) = run_two_turn_cache_check(
            engine,
            manifest,
            protocol,
            opts,
            tokenizer,
            chat_renderer,
            prefill_name.as_deref(),
            decode_name.as_deref(),
            logits_buf.as_deref(),
            next_token,
            &mut token_history,
            &mut rng,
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
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_two_turn_cache_check(
    engine: &mut Engine,
    manifest: &Manifest,
    protocol: Option<&Protocol>,
    opts: &RunOpts,
    tokenizer: Option<&EdgeTokenizer>,
    chat_renderer: Option<&ChatRenderer>,
    prefill_name: Option<&str>,
    decode_name: Option<&str>,
    logits_buf: Option<&str>,
    mut next_token: i64,
    token_history: &mut Vec<i64>,
    rng: &mut Rng,
) -> Result<(serde_json::Value, Option<serde_json::Value>), String> {
    let slot_owner_buf = find_slot_owner_buffer(manifest, protocol);
    let pre_turn2_owners = slot_owner_buf.as_deref().and_then(|b| read_int_buffer(manifest, engine.memory(), b).ok());

    let turn2_tokens = encode_prompt_tokens(
        tokenizer,
        chat_renderer,
        opts.second_tokens.as_deref(),
        opts.second_prompt.as_deref(),
        opts.chat,
        None,
        opts.no_think,
    )?;
    let mut turn2_prefill_ms = 0.0f64;
    if let Some(prefill_prog) = prefill_name {
        let out2 = run_chunked_prefill(
            engine,
            manifest,
            protocol,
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
    } else {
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

    let (turn2_gen, turn2_us) = if let Some(decode_prog) = decode_name {
        let dec2 = run_standard_decode(
            engine,
            manifest,
            protocol,
            decode_prog,
            logits_buf,
            tokenizer,
            next_token,
            &[],
            opts.second_steps,
            opts.ignore_eos,
            None,
            &[],
            token_history,
            opts.sampling,
            rng,
            "max_steps",
            StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
        )?;
        (dec2.generated_tokens, dec2.decode_step_us)
    } else {
        (Vec::new(), Vec::new())
    };
    let turn2_text = decode_tokens_string(tokenizer, &turn2_gen);
    let turn2_med = compute_median(&turn2_us);
    let second_turn_json = serde_json::json!({
        "prompt_len": turn2_tokens.len(),
        "prefill_ms": round2(turn2_prefill_ms),
        "decode_steps": turn2_us.len(),
        "decode_median_ms": round3(turn2_med / 1e3),
        "decode_tok_s": if turn2_med > 0.0 { round2(1e6 / turn2_med) } else { 0.0 },
        "generated_tokens": turn2_gen,
        "generated_text": turn2_text,
    });
    Ok((second_turn_json, cache_preservation_json))
}

fn decode_tokens_string(tok: Option<&EdgeTokenizer>, ids: &[i64]) -> String {
    let Some(t) = tok else {
        return String::new();
    };
    let u32s: Vec<u32> = ids.iter().filter(|&&id| id >= 0 && !t.is_eos(id as u32)).map(|&id| id as u32).collect();
    t.decode(&u32s, true).unwrap_or_default()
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

    let (mut engine, load_telemetry) = build_engine(&EngineLoadOpts {
        manifest_path: &opts.manifest,
        machine_path: opts.machine.as_deref(),
        gpu: opts.gpu,
        kernels_dir: &opts.kernels,
        ram_budget: opts.ram_budget.as_deref(),
        nvme_dir: &opts.nvme_dir,
        expert_cache_mib: opts.expert_cache_mib,
        kv_resident: opts.kv_resident,
        kv_backing_pages: opts.kv_backing_pages,
        weights_dir: opts.weights.as_deref(),
        draft_weights_dir: opts.draft_weights.as_deref(),
        kew_cache_dir: opts.kew_cache.as_deref(),
        numa_node_override: opts.numa_node,
        cpu_threads_override: opts.cpu_threads,
        pin_mode: opts.pin_mode,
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

    let prefill_name = find_prefill_program(&manifest, protocol.as_ref());
    let decode_name = find_decode_program(&manifest, protocol.as_ref());
    let spec_name = find_spec_decode_program(&manifest, protocol.as_ref());
    let draft_name = find_auxiliary_draft_program(&manifest, protocol.as_ref());
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());
    let use_speculative =
        (opts.speculative || opts.draft_weights.is_some() || decode_name.is_none()) && spec_name.is_some();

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
        }

        let item_chat = item.chat.unwrap_or(opts.chat);
        let item_no_think = item.no_think.unwrap_or(opts.no_think);
        let item_system = item.system.as_deref().or(opts.system.as_deref());
        let item_max_tokens = item.max_tokens.unwrap_or(opts.steps);
        let item_ignore_eos = item.ignore_eos.unwrap_or(opts.ignore_eos);
        let item_sampling = SamplingParams {
            temperature: item.temperature.unwrap_or(opts.sampling.temperature),
            top_k: item.top_k.unwrap_or(opts.sampling.top_k),
            top_p: item.top_p.unwrap_or(opts.sampling.top_p),
            min_p: opts.sampling.min_p,
            seed: item.seed.unwrap_or(opts.sampling.seed),
        };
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
        let mut next_token: i64 = 0;
        let mut prefill_ms = 0.0f64;

        if let Some(ref prefill_prog) = prefill_name {
            let out = run_chunked_prefill(
                &mut engine,
                &manifest,
                protocol.as_ref(),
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
            }
        } else {
            token_history.extend_from_slice(&prompt_tokens);
        }

        let t_decode = Instant::now();
        let (generated_tokens, finish_reason, rounds_run, total_accepted_tokens, block_k) = if use_speculative {
            let spec_prog = spec_name.as_deref().expect("checked is_some");
            let spec_out = run_speculative_decode(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                spec_prog,
                draft_name.as_deref(),
                logits_buf.as_deref(),
                tokenizer.as_deref(),
                next_token,
                item_max_tokens,
                !item_ignore_eos,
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
            )
        } else if let Some(ref decode_prog) = decode_name {
            let dec_out = run_standard_decode(
                &mut engine,
                &manifest,
                protocol.as_ref(),
                decode_prog,
                logits_buf.as_deref(),
                tokenizer.as_deref(),
                next_token,
                &[],
                item_max_tokens,
                item_ignore_eos,
                None,
                &[],
                &mut token_history,
                item_sampling,
                &mut rng,
                "length",
                StepDumpCtx { dump_dir: None, extra_bufs: &[], after_hooks: &[], dump_index: None },
            )?;
            (dec_out.generated_tokens, dec_out.stop_reason, 0, 0, 1)
        } else {
            (Vec::new(), "length", 0, 0, 1)
        };
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;

        let decode_tokens = generated_tokens.len();
        let decode_tok_s = if decode_ms > 0.0 { (decode_tokens as f64) / (decode_ms * 1e-3) } else { 0.0 };
        let mean_accept_len = if rounds_run > 0 { (total_accepted_tokens as f64) / (rounds_run as f64) } else { 0.0 };
        let draft_width = block_k.saturating_sub(1);
        let acceptance_rate = if rounds_run > 0 && draft_width > 0 {
            ((total_accepted_tokens.saturating_sub(rounds_run)) as f64) / ((rounds_run * draft_width) as f64)
        } else {
            0.0
        };

        let generated_text = decode_tokens_string(tokenizer.as_deref(), &generated_tokens);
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
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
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
        }))
        .map_err(|e| e.to_string())?
    );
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
) {
    let st = engine.stats();
    let (rss_now_mib, hwm_now_mib) = read_proc_rss_hwm_mib();
    let decode_med_us = compute_median(decode_step_us);
    let decode_tok_s = if decode_med_us > 0.0 { 1e6 / decode_med_us } else { 0.0 };
    let prefill_tok_s = if prefill_ms > 0.0 { (prompt_tokens.len() as f64) / (prefill_ms * 1e-3) } else { 0.0 };

    let mut out = serde_json::json!({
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
            "total_ms": load.total_ms,
            "vram_static_mib": load.vram_static_mib,
            "vram_vmm_mib": load.vram_vmm_mib,
            "host_pinned_mib": load.host_pinned_mib,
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
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_else(|_| out.to_string()));
}
