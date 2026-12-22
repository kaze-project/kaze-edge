//! Platform-agnostic NUMA, page-alignment, and byte-size parsing helpers.
//!
//! Raw platform syscalls live in [`crate::os`] (`os/linux.rs` on Linux).

pub use crate::os::{
    advise_dontneed, advise_hugepage, advise_random, cached_numa_topology, detect_gpu_numa_node, detect_numa_topology,
    fadvise_dontneed, mbind_pages, mmap_anonymous, mmap_file_readonly, munmap_region, numa_node_physical_cores,
    numa_nodes_by_distance, page_align_up, page_size, parse_cpulist, parse_mem_available_bytes,
    parse_numa_distances_for_online_nodes, parse_pcie_link_speed_gen, physical_cores_from_cpus,
    pin_current_thread_to_cpu, probe_cpu_features, probe_cpu_features_from_cpuinfo, probe_cpu_isa, probe_host_ram,
    probe_mem_available_bytes, probe_pcie_link, probe_pcie_link_in_dir, query_page_numa_node, read_exact_at,
    read_proc_mem_status, DynLib, HostRamInfo, NumaBindTarget, NumaTopology, PcieLinkInfo, ProcMemStatus,
};
use crate::MemError;

/// Parses human-readable byte size strings like `"32G"`, `"32GiB"`, `"1024M"`, `"65536"`.
pub fn parse_byte_size(input: &str) -> Result<u64, MemError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(MemError::InvalidArgument("empty byte size string".into()));
    }
    let split_idx = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let num_str = &s[..split_idx];
    let unit = s[split_idx..].trim().to_ascii_lowercase();
    let val: u64 = num_str.parse().map_err(|_| MemError::InvalidArgument(format!("invalid byte size `{input}`")))?;
    let mult: u64 = match unit.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        "t" | "tb" | "tib" => 1024 * 1024 * 1024 * 1024,
        _ => return Err(MemError::InvalidArgument(format!("unknown byte size unit `{unit}` in `{input}`"))),
    };
    val.checked_mul(mult).ok_or_else(|| MemError::InvalidArgument(format!("byte size `{input}` overflows u64")))
}
