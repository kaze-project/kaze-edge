//! `kaze-edge calibrate`: probes GPU, NUMA, DRAM, PCIe, P2P, UMA, and NVMe hardware into `machine.toml`.

use std::fmt::Write as _;
use std::path::Path;

use kaze_edge_exec::calibrate_machine;
use kaze_edge_manifest::MachineConfig;

use kaze_edge_runtime::format_json_output;

/// Builds the JSON summary emitted by `kaze-edge calibrate`.
pub(crate) fn build_calibrate_summary(cfg: &MachineConfig, out_path: &Path) -> serde_json::Value {
    serde_json::json!({
        "pass": true,
        "status": "ok",
        "out": out_path.display().to_string(),
        "gpu_index": cfg.gpu.index,
        "gpu": cfg.gpu.name,
        "sm": cfg.gpu.sm,
        "vram_mib": cfg.gpu.vram_mib,
        "integrated": cfg.gpu.integrated,
        "is_uma": cfg.is_uma(),
        "pcie_gen": cfg.gpu.pcie_gen,
        "pcie_lanes": cfg.gpu.pcie_lanes,
        "numa_node": cfg.gpu.numa_node,
        "max_shared_mem_bytes": cfg.gpu.max_shared_mem_bytes,
        "supports_memop_u64": cfg.gpu.supports_memop_u64,
        "supports_vmm": cfg.gpu.supports_vmm,
        "isa": cfg.host.isa,
        "cpu_features": cfg.host.cpu_features,
        "total_ram_mib": cfg.host.total_ram_mib,
        "available_ram_mib": cfg.host.available_ram_mib,
        "pinned_limit_mib": cfg.host.pinned_limit_mib,
        "numa_nodes": cfg.host.numa_nodes,
        "gpu_local_cores": cfg.host.gpu_local_cores,
        "gpus": cfg.gpus,
        "p2p_links": cfg.p2p_links,
        "bandwidth": {
            "vram_gbps": cfg.bandwidth.vram_gbps,
            "dram_gpu_local_gbps": cfg.bandwidth.dram_gpu_local_gbps,
            "dram_all_numa_gbps": cfg.bandwidth.dram_all_numa_gbps,
            "pcie_h2d_solo_gbps": cfg.bandwidth.pcie_h2d_solo_gbps,
            "pcie_h2d_overlap_gbps": cfg.bandwidth.pcie_h2d_overlap_gbps,
            "cpu_moe_overlap_gbps": cfg.bandwidth.cpu_moe_overlap_gbps,
            "nvme_odirect_read_gbps": cfg.bandwidth.nvme_odirect_read_gbps,
            "nvme_odirect_write_gbps": cfg.bandwidth.nvme_odirect_write_gbps,
        },
        "calib": cfg.calib,
        "calib_roles": cfg.calib_roles,
    })
}

/// Formats a concise human-readable hardware calibration summary (covering UMA/integrated GPUs,
/// live `available_ram_mib`, multi-GPU inventory, and pairwise P2P links).
pub(crate) fn format_calibrate_human(cfg: &MachineConfig, out_path: &Path) -> String {
    let mut out = String::new();
    let mode = if cfg.gpu.integrated { "UMA/integrated" } else { "discrete" };
    let _ = writeln!(
        out,
        "calibrated machine -> {} | primary gpu[{}]: {} ({}, {} MiB VRAM, {}, PCIe Gen{}x{}, NUMA {}, VMM={}, MemOp64={})",
        out_path.display(),
        cfg.gpu.index,
        cfg.gpu.name,
        cfg.gpu.sm,
        cfg.gpu.vram_mib,
        mode,
        cfg.gpu.pcie_gen,
        cfg.gpu.pcie_lanes,
        cfg.gpu.numa_node,
        cfg.gpu.supports_vmm,
        cfg.gpu.supports_memop_u64,
    );
    let _ = writeln!(
        out,
        "  host: isa={} total_ram={} MiB available_ram={} MiB pinned_limit={} MiB numa_nodes={} uma={}",
        cfg.host.isa,
        cfg.host.total_ram_mib,
        cfg.host.available_ram_mib,
        cfg.host.pinned_limit_mib,
        cfg.host.numa_nodes,
        cfg.is_uma(),
    );
    if !cfg.gpus.is_empty() {
        let _ = writeln!(out, "  gpus ({}):", cfg.gpus.len());
        for g in &cfg.gpus {
            let gmode = if g.integrated { "UMA/integrated" } else { "discrete" };
            let _ = writeln!(
                out,
                "    gpu[{}]: {} ({}, {} MiB VRAM, {}, PCIe Gen{}x{}, NUMA {})",
                g.index, g.name, g.sm, g.vram_mib, gmode, g.pcie_gen, g.pcie_lanes, g.numa_node
            );
        }
    }
    if !cfg.p2p_links.is_empty() {
        let _ = writeln!(out, "  p2p_links ({}):", cfg.p2p_links.len());
        for link in &cfg.p2p_links {
            let _ = writeln!(
                out,
                "    gpu[{}] -> gpu[{}]: p2p_accessible={} bw={:.2} GB/s",
                link.src_device, link.dst_device, link.p2p_accessible, link.bandwidth_gbps
            );
        }
    }
    let (solo_lbl, ov_lbl) = if cfg.gpu.integrated { ("uma_h2d_copy", "uma_h2d_ov") } else { ("pcie_solo", "pcie_ov") };
    let _ = write!(
        out,
        "  bw (GB/s): vram={:.1} dram_local={:.1} dram_all={:.1} {solo_lbl}={:.1} {ov_lbl}={:.1} cpu_ov={:.1} nvme_r={:.1} nvme_w={:.1}",
        cfg.bandwidth.vram_gbps,
        cfg.bandwidth.dram_gpu_local_gbps,
        cfg.bandwidth.dram_all_numa_gbps,
        cfg.bandwidth.pcie_h2d_solo_gbps,
        cfg.bandwidth.pcie_h2d_overlap_gbps,
        cfg.bandwidth.cpu_moe_overlap_gbps,
        cfg.bandwidth.nvme_odirect_read_gbps,
        cfg.bandwidth.nvme_odirect_write_gbps,
    );
    out
}

pub fn run(gpu: u32, nvme_dir: Option<&Path>, out_path: &Path, json: bool) -> Result<(), String> {
    let cfg = calibrate_machine(gpu, nvme_dir).map_err(|e| e.to_string())?;
    let toml_text = cfg.to_toml_string().map_err(|e| e.to_string())?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir `{}`: {e}", parent.display()))?;
        }
    }
    std::fs::write(out_path, &toml_text).map_err(|e| format!("write `{}`: {e}", out_path.display()))?;
    if !json {
        eprintln!("{}", format_calibrate_human(&cfg, out_path));
    }
    let summary = build_calibrate_summary(&cfg, out_path);
    println!("{}", format_json_output(&summary, json)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_manifest::{BandwidthInfo, GpuInfo, HostInfo, P2pLinkInfo, MACHINE_SCHEMA_VERSION};
    use std::collections::BTreeMap;

    fn sample_gpu(index: u32, name: &str, sm: &str, vram_mib: u64, integrated: bool) -> GpuInfo {
        GpuInfo {
            index,
            name: name.to_string(),
            sm: sm.to_string(),
            vram_mib,
            pcie_gen: if integrated { 0 } else { 5 },
            pcie_lanes: if integrated { 0 } else { 16 },
            numa_node: 0,
            supports_memop_u64: true,
            supports_vmm: true,
            supports_tma: true,
            supports_pdl: true,
            integrated,
            max_shared_mem_bytes: Some(232_448),
        }
    }

    fn sample_bw() -> BandwidthInfo {
        BandwidthInfo {
            vram_gbps: 1200.0,
            dram_gpu_local_gbps: 240.0,
            dram_all_numa_gbps: 240.0,
            pcie_h2d_solo_gbps: 52.0,
            pcie_h2d_overlap_gbps: 38.0,
            cpu_moe_overlap_gbps: 180.0,
            nvme_odirect_read_gbps: 7.2,
            nvme_odirect_write_gbps: 5.5,
        }
    }

    #[test]
    fn calibrate_formatting_prints_uma_integrated_and_available_ram() {
        let gpu0 = sample_gpu(0, "Unified SoC GPU", "sm_121", 122_880, true);
        let cfg = MachineConfig {
            schema_version: MACHINE_SCHEMA_VERSION,
            gpu: gpu0.clone(),
            host: HostInfo {
                total_ram_mib: 131_072,
                available_ram_mib: 118_400,
                pinned_limit_mib: 122_880,
                numa_nodes: 1,
                gpu_local_cores: vec![0, 1, 2, 3],
                isa: "neon".to_string(),
                cpu_features: vec!["neon".to_string()],
                ram_budget_mib: 0,
            },
            bandwidth: sample_bw(),
            calib: BTreeMap::new(),
            calib_roles: BTreeMap::new(),
            gpus: vec![gpu0],
            p2p_links: Vec::new(),
        };

        let human = format_calibrate_human(&cfg, Path::new("machine.toml"));
        assert!(human.contains("UMA/integrated"), "human output must flag UMA/integrated: {human}");
        assert!(human.contains("available_ram=118400 MiB"), "human output must print available_ram_mib: {human}");
        assert!(human.contains("uma=true"), "human output must show uma=true: {human}");

        let json = build_calibrate_summary(&cfg, Path::new("machine.toml"));
        assert_eq!(json["integrated"], serde_json::json!(true));
        assert_eq!(json["is_uma"], serde_json::json!(true));
        assert_eq!(json["available_ram_mib"], serde_json::json!(118_400));
        assert_eq!(json["gpus"].as_array().unwrap().len(), 1);
        assert_eq!(json["gpus"][0]["integrated"], serde_json::json!(true));
        assert!(json["p2p_links"].as_array().unwrap().is_empty());
    }

    #[test]
    fn calibrate_formatting_prints_multi_gpu_inventory_and_p2p_links() {
        let gpu0 = sample_gpu(0, "Workstation GPU A", "sm_120", 32_768, false);
        let gpu1 = sample_gpu(1, "Workstation GPU B", "sm_89", 24_576, false);
        let cfg = MachineConfig {
            schema_version: MACHINE_SCHEMA_VERSION,
            gpu: gpu0.clone(),
            host: HostInfo {
                total_ram_mib: 262_144,
                available_ram_mib: 210_000,
                pinned_limit_mib: 245_760,
                numa_nodes: 2,
                gpu_local_cores: vec![0, 1, 2, 3],
                isa: "avx512_bf16".to_string(),
                cpu_features: vec!["avx2".to_string(), "avx512f".to_string(), "avx512_bf16".to_string()],
                ram_budget_mib: 0,
            },
            bandwidth: sample_bw(),
            calib: BTreeMap::new(),
            calib_roles: BTreeMap::new(),
            gpus: vec![gpu0, gpu1],
            p2p_links: vec![
                P2pLinkInfo { src_device: 0, dst_device: 1, p2p_accessible: true, bandwidth_gbps: 48.5 },
                P2pLinkInfo { src_device: 1, dst_device: 0, p2p_accessible: false, bandwidth_gbps: 24.2 },
            ],
        };

        let human = format_calibrate_human(&cfg, Path::new("/tmp/machine.toml"));
        assert!(human.contains("gpus (2):"), "must list 2 GPUs: {human}");
        assert!(human.contains("gpu[0]: Workstation GPU A"), "missing gpu[0]: {human}");
        assert!(human.contains("gpu[1]: Workstation GPU B"), "missing gpu[1]: {human}");
        assert!(human.contains("p2p_links (2):"), "must list 2 P2P links: {human}");
        assert!(human.contains("gpu[0] -> gpu[1]: p2p_accessible=true bw=48.50 GB/s"), "missing link 0->1: {human}");
        assert!(human.contains("gpu[1] -> gpu[0]: p2p_accessible=false bw=24.20 GB/s"), "missing link 1->0: {human}");

        let json = build_calibrate_summary(&cfg, Path::new("/tmp/machine.toml"));
        assert_eq!(json["integrated"], serde_json::json!(false));
        assert_eq!(json["is_uma"], serde_json::json!(false));
        assert_eq!(json["available_ram_mib"], serde_json::json!(210_000));
        assert_eq!(json["gpus"].as_array().unwrap().len(), 2);
        assert_eq!(json["gpus"][1]["index"], serde_json::json!(1));
        assert_eq!(json["gpus"][1]["sm"], serde_json::json!("sm_89"));
        assert_eq!(json["p2p_links"].as_array().unwrap().len(), 2);
        assert_eq!(json["p2p_links"][0]["p2p_accessible"], serde_json::json!(true));
        assert_eq!(json["p2p_links"][1]["src_device"], serde_json::json!(1));
        assert_eq!(json["p2p_links"][1]["dst_device"], serde_json::json!(0));
    }
}
