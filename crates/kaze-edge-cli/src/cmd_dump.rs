//! `kaze-edge dump`: dedicated eager tensor & worker trace inspection command.

use std::path::PathBuf;

use kaze_edge_manifest::Fill;
use kaze_edge_test::{write_dump_index, write_tensor_dump, DumpIndex};

use crate::config::CliPinMode;
use kaze_edge_runtime::{
    build_engine, build_step_vars_for_program, dtype_elems_for_bytes, dump_outputs_for_step, encode_prompt_tokens,
    find_auxiliary_draft_program, find_decode_program, find_fill_buffer, find_logits_buffer, find_prefill_program,
    format_json_output, is_variable_token_program, load_tokenizer_and_chat, max_context_limit, max_total_tokens,
    parse_after_hooks, parse_i64_csv, program_tokens_per_seq, program_writes_buffer, read_int_buffer,
    read_logits_last_row_into, run_program_with_after_hooks, EngineLoadOpts, HistoryTail, StepFillPlan,
};
use kaze_edge_runtime::{sample_logits_with_scratch, Rng, SamplerScratch, SamplingContext, SamplingParams};

pub struct DumpOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub weight_overlays: Vec<(String, PathBuf)>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
    pub gpu_ordinals: Vec<u32>,
    pub ram_budget: Option<String>,
    pub nvme_dir: PathBuf,
    pub expert_cache_mib: Option<u64>,
    pub kv_resident: Option<u64>,
    pub kv_backing_pages: Option<u64>,
    pub numa_node: Option<i32>,
    pub cpu_threads: Option<usize>,
    pub pin_mode: CliPinMode,
    pub pre_evict_cache: bool,
    pub tokenizer: Option<PathBuf>,
    pub tokens: Option<String>,
    pub decode_tokens: Option<String>,
    pub prompt: Option<String>,
    pub program: Option<String>,
    pub prefill_first: Option<bool>,
    pub steps: usize,
    pub after: Vec<String>,
    pub buffers: Vec<String>,
    pub out: PathBuf,
    pub trace_workers: bool,
    pub json: bool,
}

/// Resolves whether fixed-token `dump` (`decode` / `spec_decode`) should run `prefill` over
/// `prompt_tokens` first so KV / recurrent state is genuinely populated.
fn resolve_should_prefill_first(
    explicit: Option<bool>,
    target_prog: &str,
    prefill_prog: Option<&str>,
    prompt_len: usize,
    forced_decode_len: usize,
) -> Result<bool, String> {
    match explicit {
        Some(true) => {
            let p = prefill_prog
                .ok_or_else(|| "`--prefill-first` requested, but manifest declares no `prefill` program".to_string())?;
            Ok(p != target_prog)
        }
        Some(false) => Ok(false),
        None => Ok(prefill_prog.is_some_and(|p| p != target_prog) && (prompt_len > 1 || forced_decode_len > 0)),
    }
}

pub fn run(opts: DumpOpts) -> Result<(), String> {
    let (tokenizer, chat_renderer) = load_tokenizer_and_chat(opts.tokenizer.as_deref(), opts.weights.as_deref())?;
    let prompt_tokens = encode_prompt_tokens(
        tokenizer.as_deref(),
        chat_renderer.as_deref(),
        opts.tokens.as_deref(),
        opts.prompt.as_deref(),
        false,
        None,
        false,
    )?;
    let forced_decode: Vec<i64> = match opts.decode_tokens.as_deref() {
        Some(csv) => parse_i64_csv(csv)?,
        None => Vec::new(),
    };

    let (mut engine, mut load_tel) = build_engine(&EngineLoadOpts {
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
    engine.set_force_eager(true);

    let manifest = engine.manifest().clone();
    let protocol = engine.protocol().cloned();

    // Validate `--after` syntax and referenced buffers fail-closed before executing.
    let after_hooks = parse_after_hooks(&opts.after, &manifest, "--after")?;
    let extra_bufs: Vec<String> = opts
        .buffers
        .iter()
        .flat_map(|s| s.split(','))
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect();
    for b in &extra_bufs {
        if !manifest.buffers.contains_key(b) {
            return Err(format!("unknown buffer `{b}` passed to `--buffers`"));
        }
    }

    let prefill_prog = find_prefill_program(&manifest, protocol.as_ref());
    let prog_name = opts
        .program
        .clone()
        .or_else(|| prefill_prog.clone())
        .or_else(|| find_decode_program(&manifest, protocol.as_ref()))
        .ok_or_else(|| "no runnable program found in manifest".to_string())?;
    if !manifest.programs.contains_key(&prog_name) {
        return Err(format!("unknown program `{prog_name}`"));
    }

    let is_var_prefill = is_variable_token_program(&manifest, protocol.as_ref(), &prog_name);
    let should_prefill_first = if is_var_prefill {
        false
    } else {
        resolve_should_prefill_first(
            opts.prefill_first,
            &prog_name,
            prefill_prog.as_deref(),
            prompt_tokens.len(),
            forced_decode.len(),
        )?
    };
    let max_ctx = max_context_limit(&manifest, protocol.as_ref());
    if let Some(mc) = max_ctx {
        if (is_var_prefill || should_prefill_first) && prompt_tokens.len() > mc {
            return Err(format!("prompt length {} exceeds manifest max_context ({mc})", prompt_tokens.len()));
        }
    }

    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;
    load_tel.refresh_post_derive(&engine);

    std::fs::create_dir_all(&opts.out).map_err(|e| format!("create dump dir `{}`: {e}", opts.out.display()))?;

    let mut dump_index = DumpIndex {
        model: manifest.model.clone(),
        prompt_tokens: prompt_tokens.clone(),
        generated_tokens: Vec::new(),
        tensors: Vec::new(),
    };
    let mut step_traces = Vec::new();
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());
    let mut fill_plan = StepFillPlan::from_engine(&engine);
    let mut logits_scratch: Vec<u8> = Vec::new();
    let mut sampler_scratch = SamplerScratch::new();
    let mut rng = Rng::new(SamplingParams::default().seed);

    if is_var_prefill {
        let max_chunk = max_total_tokens(&manifest, protocol.as_ref()).unwrap_or(prompt_tokens.len().max(1));
        let mut offset = 0usize;
        let mut chunk_idx = 0usize;
        let mut last_chunk_len = 1usize;
        while offset < prompt_tokens.len() {
            let end = (offset + max_chunk).min(prompt_tokens.len());
            let chunk = &prompt_tokens[offset..end];
            let positions: Vec<i32> = (offset..end).map(|i| i as i32).collect();
            let seq_len = end as i32;
            let vars = build_step_vars_for_program(
                &manifest,
                protocol.as_ref(),
                Some(&prog_name),
                chunk.len() as u64,
                1,
                seq_len as u64,
            );
            fill_plan.stage_async(
                &mut engine,
                chunk,
                &positions,
                seq_len,
                1,
                chunk.len(),
                HistoryTail::tail_with_extra(&prompt_tokens[..offset], chunk, fill_plan.ngram_width()),
                SamplingParams::default(),
            )?;
            let prefix = if chunk_idx == 0 && end == prompt_tokens.len() {
                "prefill".to_string()
            } else {
                format!("prefill_chunk{chunk_idx}")
            };
            run_program_with_after_hooks(
                &mut engine,
                &manifest,
                &prog_name,
                &vars,
                &after_hooks,
                Some(&opts.out),
                &prefix,
                None,
                Some(&mut dump_index),
                &format!("program `{prog_name}` failed"),
            )?;
            if opts.trace_workers {
                step_traces.push(serde_json::json!({
                    "phase": "prefill",
                    "chunk": chunk_idx,
                    "program": prog_name,
                    "telemetry": engine.last_telemetry(),
                }));
            }
            last_chunk_len = chunk.len();
            offset = end;
            chunk_idx += 1;
        }

        if let Some(ref lbuf) = logits_buf {
            read_logits_last_row_into(&manifest, &engine, lbuf, last_chunk_len, &mut logits_scratch)?;
            let dt = manifest.buffers[lbuf].dtype;
            let vocab = dtype_elems_for_bytes(dt, logits_scratch.len() as u64) as u64;
            let entry =
                write_tensor_dump(&opts.out, "prefill_last_logits", dt, vec![vocab], &logits_scratch, None, true)
                    .map_err(|e| e.to_string())?;
            dump_index.tensors.push(entry);
        }
        dump_outputs_for_step(&manifest, &engine, &opts.out, None, last_chunk_len, &extra_bufs, &mut dump_index)?;
    } else {
        let block_k = program_tokens_per_seq(&manifest, &prog_name);
        let draft_prog = if block_k > 1 { find_auxiliary_draft_program(&manifest, protocol.as_ref()) } else { None };
        let out_tokens_buf =
            find_fill_buffer(&manifest, Fill::OutputTokens).filter(|b| program_writes_buffer(&manifest, &prog_name, b));
        let acc_count_buf = find_fill_buffer(&manifest, Fill::AcceptedCount)
            .filter(|b| program_writes_buffer(&manifest, &prog_name, b));

        let mut history: Vec<i64> = Vec::new();
        let mut next_tok: Option<i64> = None;

        // Prefill prompt first when dumping `decode` / `spec_decode` on multi-token prompts
        // (or when `--prefill-first` / `--decode-tokens` is provided), instead of wrapping prompt
        // tokens from pos=0 over an empty KV cache.
        if should_prefill_first {
            let pprog = prefill_prog.as_deref().expect("checked in resolve_should_prefill_first");
            let max_chunk = max_total_tokens(&manifest, protocol.as_ref()).unwrap_or(prompt_tokens.len().max(1));
            let mut offset = 0usize;
            let mut chunk_idx = 0usize;
            let mut last_chunk_len = 1usize;
            while offset < prompt_tokens.len() {
                let end = (offset + max_chunk).min(prompt_tokens.len());
                let chunk = &prompt_tokens[offset..end];
                let positions: Vec<i32> = (offset..end).map(|i| i as i32).collect();
                let seq_len = end as i32;
                let vars = build_step_vars_for_program(
                    &manifest,
                    protocol.as_ref(),
                    Some(pprog),
                    chunk.len() as u64,
                    1,
                    seq_len as u64,
                );
                fill_plan.stage_async(
                    &mut engine,
                    chunk,
                    &positions,
                    seq_len,
                    1,
                    chunk.len(),
                    HistoryTail::tail_with_extra(&history, chunk, fill_plan.ngram_width()),
                    SamplingParams::default(),
                )?;
                history.extend_from_slice(chunk);
                engine
                    .run_program(pprog, &vars)
                    .map_err(|e| format!("prefill-first `{pprog}` (offset={offset}) failed: {e}"))?;
                if opts.trace_workers {
                    step_traces.push(serde_json::json!({
                        "phase": "prefill_first",
                        "chunk": chunk_idx,
                        "program": pprog,
                        "telemetry": engine.last_telemetry(),
                    }));
                }
                last_chunk_len = chunk.len();
                offset = end;
                chunk_idx += 1;
            }
            if let Some(ref lbuf) = logits_buf {
                read_logits_last_row_into(&manifest, &engine, lbuf, last_chunk_len, &mut logits_scratch)?;
                let dt = manifest.buffers[lbuf].dtype;
                if forced_decode.is_empty() {
                    let sampled = sample_logits_with_scratch(
                        dt,
                        &logits_scratch,
                        SamplingParams::default(),
                        SamplingContext::default(),
                        &mut rng,
                        &mut sampler_scratch,
                    )
                    .map_err(|e| format!("prefill-first sampling failed: {e}"))?;
                    next_tok = Some(sampled.token_id as i64);
                }
                let vocab = dtype_elems_for_bytes(dt, logits_scratch.len() as u64) as u64;
                let entry =
                    write_tensor_dump(&opts.out, "prefill_last_logits", dt, vec![vocab], &logits_scratch, None, true)
                        .map_err(|e| e.to_string())?;
                dump_index.tensors.push(entry);
            } else if let Some(ref obuf) =
                find_fill_buffer(&manifest, Fill::OutputTokens).filter(|b| program_writes_buffer(&manifest, pprog, b))
            {
                if let Some(tok) = read_int_buffer(&manifest, engine.memory(), obuf)?.first().copied() {
                    next_tok = Some(tok);
                }
            }
        }

        for step in 0..opts.steps.max(1) {
            let base_pos = history.len();
            if let Some(mc) = max_ctx {
                if base_pos.saturating_add(block_k) > mc {
                    return Err(format!(
                        "dump `{prog_name}` step {step} at pos={base_pos} with block_k={block_k} exceeds manifest max_context ({mc})"
                    ));
                }
            }
            let mut step_toks = Vec::with_capacity(block_k);
            let mut step_pos = Vec::with_capacity(block_k);
            for k in 0..block_k {
                let tok = if block_k == 1 {
                    if step < forced_decode.len() {
                        forced_decode[step]
                    } else if let Some(nt) = next_tok {
                        nt
                    } else {
                        prompt_tokens[(base_pos + k) % prompt_tokens.len()]
                    }
                } else if k == 0 {
                    if step < forced_decode.len() {
                        forced_decode[step]
                    } else if let Some(nt) = next_tok {
                        nt
                    } else {
                        prompt_tokens[base_pos % prompt_tokens.len()]
                    }
                } else {
                    let forced_idx = step * block_k + k;
                    if forced_idx < forced_decode.len() {
                        forced_decode[forced_idx]
                    } else if draft_prog.is_some() || should_prefill_first {
                        0
                    } else {
                        prompt_tokens[(base_pos + k) % prompt_tokens.len()]
                    }
                };
                step_toks.push(tok);
                step_pos.push((base_pos + k) as i32);
            }
            let seq_len = (base_pos + 1) as i32;
            let max_ctx_needed = (base_pos + block_k) as u64;
            let vars = build_step_vars_for_program(
                &manifest,
                protocol.as_ref(),
                Some(&prog_name),
                block_k as u64,
                1,
                max_ctx_needed,
            );
            let hist_extra = if block_k == 1 { &step_toks[..] } else { &step_toks[..1] };
            fill_plan.stage_async(
                &mut engine,
                &step_toks,
                &step_pos,
                seq_len,
                1,
                block_k,
                HistoryTail::tail_with_extra(&history, hist_extra, fill_plan.ngram_width()),
                SamplingParams::default(),
            )?;

            if let Some(ref dprog) = draft_prog {
                let draft_vars = build_step_vars_for_program(
                    &manifest,
                    protocol.as_ref(),
                    Some(dprog),
                    block_k as u64,
                    1,
                    max_ctx_needed,
                );
                engine
                    .run_program(dprog, &draft_vars)
                    .map_err(|e| format!("draft `{dprog}` step {step} failed: {e}"))?;
            }

            run_program_with_after_hooks(
                &mut engine,
                &manifest,
                &prog_name,
                &vars,
                &after_hooks,
                Some(&opts.out),
                &format!("step_{step}"),
                Some(step),
                Some(&mut dump_index),
                &format!("program `{prog_name}` failed"),
            )?;

            if block_k == 1 {
                history.push(step_toks[0]);
                dump_index.generated_tokens.push(step_toks[0]);
            } else if let (Some(ref cbuf), Some(ref tbuf)) = (&acc_count_buf, &out_tokens_buf) {
                let raw_cnt = read_int_buffer(&manifest, engine.memory(), cbuf)?.first().copied().unwrap_or(1);
                let n_acc = raw_cnt.clamp(1, block_k as i64) as usize;
                let all_toks = read_int_buffer(&manifest, engine.memory(), tbuf)?;
                let accepted: Vec<i64> = all_toks.into_iter().take(n_acc).collect();
                history.push(step_toks[0]);
                for &tok in accepted.iter().take(accepted.len().saturating_sub(1)) {
                    history.push(tok);
                }
                dump_index.generated_tokens.push(step_toks[0]);
                next_tok = accepted.last().copied();
            } else {
                history.extend_from_slice(&step_toks);
                dump_index.generated_tokens.extend_from_slice(&step_toks);
            }

            if let Some(ref lbuf) = logits_buf {
                read_logits_last_row_into(&manifest, &engine, lbuf, block_k, &mut logits_scratch)?;
                let dt = manifest.buffers[lbuf].dtype;
                if block_k == 1 && (should_prefill_first || step + 1 >= forced_decode.len()) {
                    if let Ok(sampled) = sample_logits_with_scratch(
                        dt,
                        &logits_scratch,
                        SamplingParams::default(),
                        SamplingContext::default(),
                        &mut rng,
                        &mut sampler_scratch,
                    ) {
                        next_tok = Some(sampled.token_id as i64);
                    }
                }
                let vocab = dtype_elems_for_bytes(dt, logits_scratch.len() as u64) as u64;
                let entry = write_tensor_dump(
                    &opts.out,
                    &format!("step_{step}_logits"),
                    dt,
                    vec![vocab],
                    &logits_scratch,
                    Some(step),
                    true,
                )
                .map_err(|e| e.to_string())?;
                dump_index.tensors.push(entry);
            } else if block_k == 1 {
                if let Some(ref obuf) = out_tokens_buf {
                    if let Some(tok) = read_int_buffer(&manifest, engine.memory(), obuf)?.first().copied() {
                        next_tok = Some(tok);
                    }
                }
            }
            dump_outputs_for_step(&manifest, &engine, &opts.out, Some(step), block_k, &extra_bufs, &mut dump_index)?;
            if opts.trace_workers {
                step_traces.push(serde_json::json!({
                    "step": step,
                    "program": prog_name,
                    "telemetry": engine.last_telemetry(),
                }));
            }
        }
    }

    write_dump_index(&opts.out, &dump_index).map_err(|e| e.to_string())?;
    let mut summary = serde_json::json!({
        "pass": true,
        "status": "ok",
        "model": manifest.model,
        "program": prog_name,
        "prefill_first": should_prefill_first,
        "out": opts.out.display().to_string(),
        "tensors_dumped": dump_index.tensors.len(),
        "stats": {
            "eager_runs": engine.stats().eager_runs,
            "worker_dispatches": engine.stats().worker_dispatches,
            "dma_bytes_transferred": engine.stats().dma_bytes_transferred,
            "nvme_bytes_read": engine.stats().nvme_bytes_read,
            "nvme_unique_sectors": engine.stats().nvme_unique_sectors,
        },
    });
    if opts.trace_workers {
        summary["worker_trace"] = serde_json::json!(step_traces);
    }
    println!("{}", format_json_output(&summary, opts.json)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_should_prefill_first_defaults_true_for_multi_token_decode_dump_and_respects_overrides() {
        // Default enables prefill-first when prefill exists and prompt has > 1 token.
        assert!(resolve_should_prefill_first(None, "decode", Some("prefill"), 4, 0).unwrap());
        // Also enables prefill-first when explicit `--decode-tokens` are provided.
        assert!(resolve_should_prefill_first(None, "decode", Some("prefill"), 1, 2).unwrap());
        // Single-token synthetic dump without decode_tokens does not force prefill.
        assert!(!resolve_should_prefill_first(None, "decode", Some("prefill"), 1, 0).unwrap());
        // Decode-only manifest defaults to false.
        assert!(!resolve_should_prefill_first(None, "decode", None, 4, 0).unwrap());
        // Explicit `--prefill-first=false` overrides default.
        assert!(!resolve_should_prefill_first(Some(false), "decode", Some("prefill"), 8, 2).unwrap());
        // Explicit `--prefill-first=true` fails closed when manifest has no prefill program.
        assert!(resolve_should_prefill_first(Some(true), "decode", None, 4, 0).is_err());
    }

    #[test]
    fn sub_byte_logits_row_vocab_and_tensor_dump_round_trip() {
        use kaze_edge_manifest::DType;

        let dir = std::env::temp_dir().join(format!("kaze-edge-dump-subbyte-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        // 4 packed bytes hold 8 sub-byte elements for Fp4E2m1, I4, and U4.
        let packed = [0x12u8, 0x34, 0x56, 0x78];
        for dt in [DType::Fp4E2m1, DType::I4, DType::U4] {
            let vocab = dtype_elems_for_bytes(dt, packed.len() as u64) as u64;
            assert_eq!(vocab, 8, "sub-byte dtype {dt} must unpack 2 elems/byte");
            let entry = write_tensor_dump(&dir, &format!("logits_{dt}"), dt, vec![vocab], &packed, Some(0), true)
                .expect("write_tensor_dump must accept sub-byte shape");
            assert_eq!(entry.shape, vec![8]);
            assert_eq!(entry.bytes, 4);
        }

        // Byte-addressed dtypes still compute exact element counts.
        assert_eq!(dtype_elems_for_bytes(DType::Bf16, 16), 8);
        assert_eq!(dtype_elems_for_bytes(DType::F32, 16), 4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
