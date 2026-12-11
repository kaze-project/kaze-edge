//! `kern-edge dump`: dedicated eager tensor & worker trace inspection command.

use std::path::PathBuf;

use kern_edge_test::{write_dump_index, write_tensor_dump, DumpIndex};

use crate::common::{
    build_engine, build_step_vars, dump_outputs_for_step, encode_prompt_tokens, find_decode_program,
    find_logits_buffer, find_prefill_program, is_variable_token_program, load_tokenizer_and_chat, max_total_tokens,
    parse_after_hooks, populate_step_fills, program_tokens_per_seq, read_logits_last_row, run_program_with_after_hooks,
    CliPinMode, EngineLoadOpts,
};
use crate::sampler::SamplingParams;

pub struct DumpOpts {
    pub manifest: PathBuf,
    pub kernels: PathBuf,
    pub weights: Option<PathBuf>,
    pub draft_weights: Option<PathBuf>,
    pub kew_cache: Option<PathBuf>,
    pub machine: Option<PathBuf>,
    pub gpu: u32,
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
    pub prompt: Option<String>,
    pub program: Option<String>,
    pub steps: usize,
    pub after: Vec<String>,
    pub buffers: Vec<String>,
    pub out: PathBuf,
    pub trace_workers: bool,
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

    let (mut engine, load_tel) = build_engine(&EngineLoadOpts {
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

    let prog_name = opts
        .program
        .clone()
        .or_else(|| find_prefill_program(&manifest, protocol.as_ref()))
        .or_else(|| find_decode_program(&manifest, protocol.as_ref()))
        .ok_or_else(|| "no runnable program found in manifest".to_string())?;
    if !manifest.programs.contains_key(&prog_name) {
        return Err(format!("unknown program `{prog_name}`"));
    }

    engine.run_derive_programs(load_tel.derive_already_completed).map_err(|e| format!("derive failed: {e}"))?;
    engine.run_init_programs().map_err(|e| format!("init failed: {e}"))?;

    std::fs::create_dir_all(&opts.out).map_err(|e| format!("create dump dir `{}`: {e}", opts.out.display()))?;

    let mut dump_index = DumpIndex {
        model: manifest.model.clone(),
        prompt_tokens: prompt_tokens.clone(),
        generated_tokens: Vec::new(),
        tensors: Vec::new(),
    };
    let mut step_traces = Vec::new();
    let logits_buf = find_logits_buffer(&manifest, protocol.as_ref());

    // Detect variable-token prefill vs fixed-token decode strictly via Protocol / StepSpec.
    let is_var_prefill = is_variable_token_program(&manifest, protocol.as_ref(), &prog_name);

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
            let vars = build_step_vars(&manifest, chunk.len() as u64, 1, seq_len as u64);
            populate_step_fills(
                &manifest,
                protocol.as_ref(),
                engine.memory_mut(),
                chunk,
                &positions,
                seq_len,
                &prompt_tokens[..end],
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
            let last_row = read_logits_last_row(&manifest, &engine, lbuf, last_chunk_len)?;
            let dt = manifest.buffers[lbuf].dtype;
            let vocab = (last_row.len() as u64) / dt.bytes().max(1);
            let entry = write_tensor_dump(&opts.out, "prefill_last_logits", dt, vec![vocab], &last_row, None, true)
                .map_err(|e| e.to_string())?;
            dump_index.tensors.push(entry);
        }
        dump_outputs_for_step(&manifest, &engine, &opts.out, None, last_chunk_len, &extra_bufs, &mut dump_index)?;
    } else {
        let block_k = program_tokens_per_seq(&manifest, &prog_name);
        let mut history = Vec::new();
        for step in 0..opts.steps.max(1) {
            let base_pos = history.len();
            let mut step_toks = Vec::with_capacity(block_k);
            let mut step_pos = Vec::with_capacity(block_k);
            for k in 0..block_k {
                let tok = prompt_tokens[(base_pos + k) % prompt_tokens.len()];
                step_toks.push(tok);
                step_pos.push((base_pos + k) as i32);
                history.push(tok);
            }
            let seq_len = history.len() as i32;
            let vars = build_step_vars(&manifest, block_k as u64, 1, seq_len as u64);
            populate_step_fills(
                &manifest,
                protocol.as_ref(),
                engine.memory_mut(),
                &step_toks,
                &step_pos,
                seq_len,
                &history,
                SamplingParams::default(),
            )?;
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

            if let Some(ref lbuf) = logits_buf {
                let last_row = read_logits_last_row(&manifest, &engine, lbuf, block_k)?;
                let dt = manifest.buffers[lbuf].dtype;
                let vocab = (last_row.len() as u64) / dt.bytes().max(1);
                let entry = write_tensor_dump(
                    &opts.out,
                    &format!("step_{step}_logits"),
                    dt,
                    vec![vocab],
                    &last_row,
                    Some(step),
                    true,
                )
                .map_err(|e| e.to_string())?;
                dump_index.tensors.push(entry);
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
        "status": "ok",
        "model": manifest.model,
        "program": prog_name,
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
    println!("{}", serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?);
    Ok(())
}
