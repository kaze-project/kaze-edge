//! `kaze-edge pack`: materializes 4096B-aligned local `.kew` cache shards from HuggingFace
//! `.safetensors` (+ optional draft overlays), supporting selective `--only-tier <tier>`
//! packing and `--run-derive` post-derive layout caching.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use kaze_edge_exec::{Engine, EngineOptions, SharedMemoryManager};
use kaze_edge_manifest::{
    safetensors_sources_digest_with_overlays, verify_with_gpu_ordinals, ArenaTier, ConstValue, KewFingerprintContext,
    MachineConfig, Manifest,
};
use kaze_edge_mem::{
    pack_kew_from_memory_with_context, pack_kew_selective_with_context, parse_byte_size, AllocateOptions, LoadOptions,
    MemConfig, MemoryManager, PackMode, PinMode, DEFAULT_MAX_SHARD_BYTES,
};

use kaze_edge_runtime::{format_json_output, round2, round3};

pub struct PackOpts<'a> {
    pub manifest: &'a Path,
    pub weights: &'a Path,
    pub draft_weights: Option<&'a Path>,
    pub weight_overlays: &'a [(String, std::path::PathBuf)],
    pub out: &'a Path,
    pub machine: Option<&'a Path>,
    pub only_tier: Option<ArenaTier>,
    pub run_derive: bool,
    pub kernels: Option<&'a Path>,
    pub gpu: u32,
    pub gpu_ordinals: &'a [u32],
    pub ram_budget: Option<&'a str>,
    pub nvme_dir: &'a Path,
    pub json: bool,
}

pub fn parse_arena_tier(raw: &str) -> Result<ArenaTier, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "vram_static" => Ok(ArenaTier::VramStatic),
        "vram_vmm" => Ok(ArenaTier::VramVmm),
        "host_pinned" => Ok(ArenaTier::HostPinned),
        "host_mapped" => Ok(ArenaTier::HostMapped),
        "nvme_direct" => Ok(ArenaTier::NvmeDirect),
        other => Err(format!(
            "unknown arena tier `{other}` (expected one of: vram_static, vram_vmm, host_pinned, host_mapped, nvme_direct)"
        )),
    }
}

pub fn run(opts: PackOpts<'_>) -> Result<(), String> {
    if opts.run_derive && opts.only_tier.is_some() {
        return Err(
            "`--run-derive` cannot be combined with `--only-tier`: post-derive `.kew` caches must pack all finalized `weight` buffers (omit `--only-tier` or pass `--all`)"
                .to_string(),
        );
    }
    let manifest_bytes =
        std::fs::read(opts.manifest).map_err(|e| format!("read manifest `{}`: {e}", opts.manifest.display()))?;
    let m = Manifest::from_json_str(
        std::str::from_utf8(&manifest_bytes).map_err(|e| format!("manifest utf-8 error: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let machine = match opts.machine {
        Some(path) => Some(MachineConfig::from_file(path).map_err(|e| e.to_string())?),
        None => None,
    };
    let verified = verify_with_gpu_ordinals(&m, machine.as_ref(), opts.gpu_ordinals).map_err(|r| r.to_string())?;

    let mode = match opts.only_tier {
        Some(tier) => PackMode::OnlyTier(tier),
        None => PackMode::All,
    };

    let resolved_calib: BTreeMap<String, ConstValue> = if let Some(ref cfg) = machine {
        cfg.resolve_calib(&m.calib).map_err(|e| e.to_string())?
    } else {
        m.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect()
    };
    let source_digest =
        safetensors_sources_digest_with_overlays(Some(opts.weights), opts.draft_weights, opts.weight_overlays)?;
    let kew_ctx =
        KewFingerprintContext { resolved_calib: Some(&resolved_calib), source_digest: source_digest.as_deref() };

    let t0 = Instant::now();
    let mut overlays: Vec<(&str, &Path)> = Vec::new();
    if let Some(d) = opts.draft_weights {
        overlays.push(("draft::", d));
    }
    for (prefix, dir) in opts.weight_overlays {
        overlays.push((prefix.as_str(), dir.as_path()));
    }

    let primary_gpu = opts.gpu_ordinals.first().copied().unwrap_or(opts.gpu);
    let idx = if opts.run_derive {
        let kernels_dir = opts.kernels.ok_or_else(|| {
            "`--run-derive` requires `--kernels <DIR>` to execute `derive: true` programs on GPU".to_string()
        })?;
        let ram_budget_bytes = match opts.ram_budget {
            Some(s) => parse_byte_size(s).map_err(|e| e.to_string())?,
            None => machine.as_ref().map(|cfg| cfg.host.ram_budget_mib * 1024 * 1024).unwrap_or(0),
        };
        let gpu_numa_node = machine
            .as_ref()
            .map(|cfg| cfg.gpu_by_index(primary_gpu).map_or(cfg.gpu.numa_node, |g| g.numa_node))
            .unwrap_or(-1);
        let mem_cfg = MemConfig { ram_budget_bytes, gpu_numa_node };

        let alloc_opts = AllocateOptions {
            pin_mode: PinMode::PinAfterFill,
            skip_source_buffers: false,
            uma_unified_budget_bytes: None,
            gpu_ordinals: opts.gpu_ordinals.to_vec(),
        };
        let mut mgr = MemoryManager::allocate_with_options(
            primary_gpu as i32,
            &verified,
            mem_cfg,
            &resolved_calib,
            None,
            alloc_opts,
        )
        .map_err(|e| e.to_string())?;
        mgr.set_nvme_spill_dir(opts.nvme_dir.to_path_buf());
        let load_opts = LoadOptions { pin_mode: PinMode::PinAfterFill, pre_evict_page_cache: false, num_threads: None };
        if overlays.is_empty() {
            mgr.load_weights_with_options(&verified, opts.weights, load_opts)
                .map_err(|e| format!("weight load before derive failed: {e}"))?;
        } else {
            mgr.load_weights_with_overlays(&verified, opts.weights, &overlays, load_opts)
                .map_err(|e| format!("weight load (overlay) before derive failed: {e}"))?;
        }
        mgr.pin_all_host_pinned().map_err(|e| e.to_string())?;

        let shared = SharedMemoryManager::new(mgr);
        let mut engine = Engine::init_with_options(
            verified,
            machine.clone(),
            primary_gpu,
            kernels_dir,
            Box::new(shared.clone()),
            EngineOptions::default(),
        )
        .map_err(|e| e.to_string())?;
        engine.run_derive_programs(false).map_err(|e| format!("derive execution failed: {e}"))?;

        let guard = shared.0.read().map_err(|_| "SharedMemoryManager lock poisoned".to_string())?;
        let packed = pack_kew_from_memory_with_context(
            engine.verified(),
            &guard,
            opts.out,
            DEFAULT_MAX_SHARD_BYTES,
            mode,
            true,
            &kew_ctx,
        )
        .map_err(|e| format!("pack (post-derive) failed: {e}"))?;
        drop(guard);
        drop(engine);
        packed
    } else {
        pack_kew_selective_with_context(
            &verified,
            machine.as_ref(),
            opts.weights,
            &overlays,
            opts.out,
            DEFAULT_MAX_SHARD_BYTES,
            mode,
            &kew_ctx,
        )
        .map_err(|e| format!("pack failed: {e}"))?
    };

    let elapsed_s = t0.elapsed().as_secs_f64();
    let total_bytes: u64 = idx.buffers.values().map(|b| b.logical_bytes).sum();
    let total_gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let throughput_gib_s = if elapsed_s > 0.0 { total_gib / elapsed_s } else { 0.0 };
    let all_4k_aligned = idx.buffers.values().all(|b| b.offset % 4096 == 0 && b.disk_bytes % 4096 == 0);
    let report = serde_json::json!({
        "pass": true,
        "status": "ok",
        "out": opts.out.display().to_string(),
        "mode": match opts.only_tier {
            Some(t) => format!("only_tier:{t}"),
            None => "all".to_string(),
        },
        "partial": idx.partial,
        "derive_completed": idx.derive_completed,
        "manifest_sha256": idx.manifest_sha256,
        "shards": idx.shards.len(),
        "buffers": idx.buffers.len(),
        "total_bytes": total_bytes,
        "total_gib": round3(total_gib),
        "all_4k_aligned": all_4k_aligned,
        "elapsed_ms": round2(elapsed_s * 1e3),
        "throughput_gib_s": round3(throughput_gib_s),
    });
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_rejects_run_derive_combined_with_only_tier_fail_closed() {
        let dummy = Path::new("/nonexistent");
        let err = run(PackOpts {
            manifest: dummy,
            weights: dummy,
            draft_weights: None,
            weight_overlays: &[],
            out: dummy,
            machine: None,
            only_tier: Some(ArenaTier::NvmeDirect),
            run_derive: true,
            kernels: Some(dummy),
            gpu: 0,
            gpu_ordinals: &[0],
            ram_budget: None,
            nvme_dir: dummy,
            json: false,
        })
        .unwrap_err();
        assert!(err.contains("--run-derive") && err.contains("--only-tier"), "unexpected error: {err}");
    }

    #[test]
    fn parse_arena_tier_parses_all_five_tiers_and_rejects_unknown() {
        assert_eq!(parse_arena_tier("vram_static").unwrap(), ArenaTier::VramStatic);
        assert_eq!(parse_arena_tier("vram_vmm").unwrap(), ArenaTier::VramVmm);
        assert_eq!(parse_arena_tier("host_pinned").unwrap(), ArenaTier::HostPinned);
        assert_eq!(parse_arena_tier("host_mapped").unwrap(), ArenaTier::HostMapped);
        assert_eq!(parse_arena_tier("nvme_direct").unwrap(), ArenaTier::NvmeDirect);
        assert!(parse_arena_tier("unknown_tier").is_err());
    }
}
