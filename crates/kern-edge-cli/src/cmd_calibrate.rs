//! `kern-edge calibrate`: probes GPU, NUMA, DRAM, PCIe, and NVMe hardware into `machine.toml`.

use std::path::Path;

use kern_edge_exec::calibrate_machine;

pub fn run(gpu: u32, nvme_dir: Option<&Path>, out_path: &Path) -> Result<(), String> {
    let cfg = calibrate_machine(gpu, nvme_dir).map_err(|e| e.to_string())?;
    let toml_text = cfg.to_toml_string().map_err(|e| e.to_string())?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir `{}`: {e}", parent.display()))?;
        }
    }
    std::fs::write(out_path, &toml_text).map_err(|e| format!("write `{}`: {e}", out_path.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "status": "ok",
            "out": out_path.display().to_string(),
            "gpu": cfg.gpu.name,
            "sm": cfg.gpu.sm,
            "vram_mib": cfg.gpu.vram_mib,
            "pcie_gen": cfg.gpu.pcie_gen,
            "pcie_lanes": cfg.gpu.pcie_lanes,
            "numa_node": cfg.gpu.numa_node,
            "max_shared_mem_bytes": cfg.gpu.max_shared_mem_bytes,
            "supports_memop_u64": cfg.gpu.supports_memop_u64,
            "supports_vmm": cfg.gpu.supports_vmm,
            "isa": cfg.host.isa,
            "total_ram_mib": cfg.host.total_ram_mib,
            "pinned_limit_mib": cfg.host.pinned_limit_mib,
            "numa_nodes": cfg.host.numa_nodes,
            "gpu_local_cores": cfg.host.gpu_local_cores,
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
    );
    Ok(())
}
