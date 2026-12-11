//! `kern-edge pack`: materializes 4096B-aligned local `.kew` cache shards from HuggingFace
//! `.safetensors` (+ optional draft overlays), supporting selective `--only-tier <tier>`
//! packing and `--run-derive` post-derive layout caching.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use kern_edge_exec::{sha256_hex, Engine, EngineOptions, SharedMemoryManager};
use kern_edge_manifest::{verify, ArenaTier, ConstValue, MachineConfig, Manifest};
use kern_edge_mem::{
    pack_kew_from_memory, pack_kew_selective, parse_byte_size, LoadOptions, MemConfig, MemoryManager, PackMode,
    PinMode, DEFAULT_MAX_SHARD_BYTES,
};

use crate::common::{round2, round3};

pub struct PackOpts<'a> {
    pub manifest: &'a Path,
    pub weights: &'a Path,
    pub draft_weights: Option<&'a Path>,
    pub out: &'a Path,
    pub machine: Option<&'a Path>,
    pub only_tier: Option<ArenaTier>,
    pub run_derive: bool,
    pub kernels: Option<&'a Path>,
    pub gpu: u32,
    pub ram_budget: Option<&'a str>,
    pub nvme_dir: &'a Path,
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
    let manifest_bytes =
        std::fs::read(opts.manifest).map_err(|e| format!("read manifest `{}`: {e}", opts.manifest.display()))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let m = Manifest::from_json_str(
        std::str::from_utf8(&manifest_bytes).map_err(|e| format!("manifest utf-8 error: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let machine = match opts.machine {
        Some(path) => Some(MachineConfig::from_file(path).map_err(|e| e.to_string())?),
        None => None,
    };
    let verified = verify(&m, machine.as_ref()).map_err(|r| r.to_string())?;

    let mode = match opts.only_tier {
        Some(tier) => PackMode::OnlyTier(tier),
        None => PackMode::All,
    };

    let t0 = Instant::now();
    let overlays: Vec<(&str, &Path)> = opts.draft_weights.map(|d| vec![("draft::", d)]).unwrap_or_default();

    let idx = if opts.run_derive {
        let kernels_dir = opts.kernels.ok_or_else(|| {
            "`--run-derive` requires `--kernels <DIR>` to execute `derive: true` programs on GPU".to_string()
        })?;
        let resolved_calib: BTreeMap<String, ConstValue> = if let Some(ref cfg) = machine {
            cfg.resolve_calib(&m.calib).map_err(|e| e.to_string())?
        } else {
            m.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect()
        };
        let ram_budget_bytes = match opts.ram_budget {
            Some(s) => parse_byte_size(s).map_err(|e| e.to_string())?,
            None => machine.as_ref().map(|cfg| cfg.host.ram_budget_mib * 1024 * 1024).unwrap_or(0),
        };
        let gpu_numa_node = machine.as_ref().map(|cfg| cfg.gpu.numa_node).unwrap_or(-1);
        let mem_cfg = MemConfig { ram_budget_bytes, gpu_numa_node };

        let mut mgr = MemoryManager::allocate_with_pin_mode(
            opts.gpu as i32,
            &verified,
            mem_cfg,
            &resolved_calib,
            None,
            PinMode::PinAfterFill,
        )
        .map_err(|e| e.to_string())?;
        mgr.set_nvme_spill_dir(opts.nvme_dir.to_path_buf());
        let load_opts = LoadOptions {
            pin_mode: PinMode::PinAfterFill,
            pre_evict_page_cache: false,
            num_threads: None,
            manifest_sha256: Some(manifest_sha256.clone()),
        };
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
            opts.gpu,
            kernels_dir,
            Box::new(shared.clone()),
            EngineOptions::default(),
        )
        .map_err(|e| e.to_string())?;
        engine.run_derive_programs(false).map_err(|e| format!("derive execution failed: {e}"))?;

        let guard = shared.0.read().map_err(|_| "SharedMemoryManager lock poisoned".to_string())?;
        let packed = pack_kew_from_memory(
            engine.verified(),
            &guard,
            opts.out,
            DEFAULT_MAX_SHARD_BYTES,
            mode,
            true,
            Some(manifest_sha256),
        )
        .map_err(|e| format!("pack (post-derive) failed: {e}"))?;
        drop(guard);
        drop(engine);
        packed
    } else {
        pack_kew_selective(
            &verified,
            machine.as_ref(),
            opts.weights,
            &overlays,
            opts.out,
            DEFAULT_MAX_SHARD_BYTES,
            mode,
            Some(manifest_sha256),
        )
        .map_err(|e| format!("pack failed: {e}"))?
    };

    let elapsed_s = t0.elapsed().as_secs_f64();
    let total_bytes: u64 = idx.buffers.values().map(|b| b.logical_bytes).sum();
    let total_gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let throughput_gib_s = if elapsed_s > 0.0 { total_gib / elapsed_s } else { 0.0 };
    let all_4k_aligned = idx.buffers.values().all(|b| b.offset % 4096 == 0 && b.disk_bytes % 4096 == 0);
    println!(
        "{}",
        serde_json::json!({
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
        })
    );
    Ok(())
}
