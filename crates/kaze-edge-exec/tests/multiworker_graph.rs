//! End-to-end multi-worker single-graph CUDA Graph integration test:
//! Proves `active_workers = ["cpu_worker", "dma_moe", "nvme_ngram"]` running concurrently inside
//! ONE captured CUDA Graph (`graph_captures == 1`, `host_func_calls == 0`) with:
//! - `workers(device="cpu")`: `cpu_cabi` `.so` (`parallel_steal`, `nonzero_u64` + `clear_on_ack`),
//! - `workers(device="dma")`: dedicated Copy Engine stream (`extern:dma_gather_batch`, `cuMemcpyHtoDAsync_v2` + `cuStreamWriteValue32_v2`),
//! - `workers(device="nvme")`: `--ram-budget` NVMe overflow (`extern:nvme_gather_fixed`, 4096B `O_DIRECT` + `io_uring`/AIO, `cancelable: true`),
//! - `update_on: ["max_ctx"]` with `buckets: [2048, 4096, 8192]`: live in-place
//!   `cuGraphExecKernelNodeSetParams_v2` updates + bucket snapping across 10 replays,
//! - `fill: "offload_policy"` updated live outside CUDA Graph (zero recapture),
//! - Per-step 4-engine `StepTelemetry` (`gpu_compute_ms`, `pcie_bytes`, `cpu_dispatches`, `nvme_bytes`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use kaze_edge_exec::cuda_driver::{
    CudaDriver, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
};
use kaze_edge_exec::{sha256_hex, Engine, EngineOptions};
use kaze_edge_manifest::{verify, verify_artifacts, Manifest};
use kaze_edge_mem::{
    plan_staged_derive_deferred_weights, LoadOptions, MemConfig, MemoryManager, PinMode, WeightLoadFilter,
};

const CUDA_SRC: &str = r#"
#include <stdint.h>

extern "C" __global__ void mw_publish_cpu(
    const uint32_t* __restrict__ step_in,
    uint32_t* __restrict__ mb_cpu_in,
    uint64_t* __restrict__ mb_cpu_done,
    uint64_t* __restrict__ mb_cpu_ready)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t s = step_in[0];
        mb_cpu_in[0] = s;
        mb_cpu_done[0] = 0ULL;
        __threadfence_system();
        mb_cpu_ready[0] = (1ULL << 32) | (uint64_t)s;
    }
}

extern "C" __global__ void mw_publish_dma(
    const uint32_t* __restrict__ step_in,
    uint64_t* __restrict__ mb_dma_plan,
    uint32_t* __restrict__ mb_dma_done,
    uint32_t* __restrict__ mb_dma_ready)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t s = step_in[0];
        // DMA plan: 2 x 4096B chunks from ram.experts -> expert_cache
        mb_dma_plan[0] = 2ULL;
        mb_dma_plan[1] = (uint64_t)(s & 3u) * 4096ULL;
        mb_dma_plan[2] = 0ULL;
        mb_dma_plan[3] = 4096ULL;
        mb_dma_plan[4] = (uint64_t)((s + 1u) & 3u) * 4096ULL;
        mb_dma_plan[5] = 4096ULL;
        mb_dma_plan[6] = 4096ULL;
        mb_dma_done[0] = 0u;
        __threadfence_system();
        mb_dma_ready[0] = 1u;
    }
}

extern "C" __global__ void mw_publish_nvme(
    const uint32_t* __restrict__ step_in,
    uint64_t* __restrict__ mb_ngram_ids,
    uint32_t* __restrict__ mb_ngram_done,
    uint32_t* __restrict__ mb_ngram_req)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t s = step_in[0];
        // NVMe gather request: 4 rows x 128 B from overflowed ram.ngram_table -> ram.ngram_stage
        mb_ngram_ids[0] = (128ULL << 32) | 4ULL;
        mb_ngram_ids[1] = (uint64_t)((s * 17u) % 2048u) * 128ULL;
        mb_ngram_ids[2] = (uint64_t)((s * 31u + 5u) % 2048u) * 128ULL;
        mb_ngram_ids[3] = (uint64_t)((s * 53u + 11u) % 2048u) * 128ULL;
        mb_ngram_ids[4] = (uint64_t)((s * 71u + 29u) % 2048u) * 128ULL;
        mb_ngram_done[0] = 0u;
        __threadfence_system();
        mb_ngram_req[0] = 1u;
    }
}

extern "C" __global__ void mw_combine(
    const uint8_t* __restrict__ expert_cache,
    const uint8_t* __restrict__ ngram_stage,
    const uint32_t* __restrict__ mb_cpu_out,
    const uint32_t* __restrict__ offload_policy,
    uint32_t* __restrict__ out_vram,
    uint32_t max_ctx_snapped)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        uint32_t dma_sum = 0u;
        for (int i = 0; i < 64; ++i) {
            dma_sum += (uint32_t)expert_cache[i] + (uint32_t)expert_cache[4096 + i];
        }
        uint32_t nvme_sum = 0u;
        for (int i = 0; i < 4 * 128; ++i) {
            nvme_sum += (uint32_t)ngram_stage[i];
        }
        out_vram[0] = dma_sum;
        out_vram[1] = nvme_sum;
        out_vram[2] = mb_cpu_out[0];
        out_vram[3] = max_ctx_snapped;
        out_vram[4] = gridDim.x;
        out_vram[5] = offload_policy[0];
        out_vram[6] = offload_policy[1];
    }
}
"#;

const CPU_SRC: &str = r#"
#include <stdint.h>
#include <stddef.h>
#include "kaze_edge_cpu_abi.h"

struct CpuArgs {
    const uint32_t* in_ptr;
    uint32_t* out_ptr;
    uint64_t watch_value;
};

struct TaskCtx {
    uint32_t step;
    uint32_t partials[16];
};

static void cpu_chunk_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    struct TaskCtx* tc = (struct TaskCtx*)user_ctx;
    tc->partials[chunk_id] = (chunk_id + 1u) * (tc->step + 3u);
}

uint32_t kaze_edge_cpu_abi_version(void) {
    return KAZE_EDGE_CPU_ABI_VERSION;
}

int32_t mw_cpu_op(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx) {
    if (args_size < sizeof(struct CpuArgs) || !ctx || ctx->abi_version != KAZE_EDGE_CPU_ABI_VERSION
        || ctx->struct_size < sizeof(KazeCpuCtx) || ((uintptr_t)args_pack % 8u) != 0u) {
        return -1;
    }
    const struct CpuArgs* a = (const struct CpuArgs*)args_pack;
    struct TaskCtx tc;
    tc.step = a->in_ptr[0];
    for (int i = 0; i < 16; ++i) tc.partials[i] = 0u;
    ctx->parallel_steal(ctx->pool_handle, 16u, cpu_chunk_task, &tc);
    uint32_t acc = 0u;
    for (int i = 0; i < 16; ++i) acc += tc.partials[i];
    a->out_ptr[0] = acc + (uint32_t)(a->watch_value & 0xFFFFu);
    return 0;
}
"#;

fn write_two_tensor_safetensors(dir: &Path, experts: &[u8], ngram: &[u8]) {
    std::fs::create_dir_all(dir).expect("mkdir weights");
    let header = format!(
        r#"{{"experts.weight":{{"dtype":"U8","shape":[4,4096],"data_offsets":[0,{e}]}},"ngram.weight":{{"dtype":"U8","shape":[2048,128],"data_offsets":[{e},{t}]}}}}"#,
        e = experts.len(),
        t = experts.len() + ngram.len(),
    );
    let mut hbytes = header.into_bytes();
    while hbytes.len() % 8 != 0 {
        hbytes.push(b' ');
    }
    let mut file = Vec::with_capacity(8 + hbytes.len() + experts.len() + ngram.len());
    file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&hbytes);
    file.extend_from_slice(experts);
    file.extend_from_slice(ngram);
    std::fs::write(dir.join("model.safetensors"), file).expect("write safetensors");
}

fn test_gpu_index() -> i32 {
    std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

fn detect_cuda_arch(gpu_index: i32) -> String {
    if let Ok(arch) = std::env::var("KAZE_EDGE_CUDA_ARCH") {
        let trimmed = arch.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let drv = CudaDriver::global().expect("load libcuda.so.1 to detect GPU compute capability");
    let mut dev = 0;
    // SAFETY: `&mut dev` is valid writable storage for `cuDeviceGet`.
    drv.check(unsafe { (drv.cuDeviceGet)(&mut dev, gpu_index) }, "cuDeviceGet").expect("resolve CUDA device");
    let major = drv
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .expect("query GPU compute capability major");
    let minor = drv
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .expect("query GPU compute capability minor");
    format!("sm_{major}{minor}")
}

fn find_nvcc_bin() -> PathBuf {
    if let Some(cuda_home) = std::env::var_os("CUDA_HOME") {
        let cand = PathBuf::from(cuda_home).join("bin").join("nvcc");
        if cand.is_file() {
            return cand;
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("nvcc");
            if cand.is_file() {
                return cand;
            }
        }
    }
    let fallback = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if fallback.is_file() {
        fallback
    } else {
        PathBuf::from("nvcc")
    }
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn three_workers_single_graph_and_update_node_replay() {
    let gpu = test_gpu_index();
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!("kaze_edge_multiworker_it_{pid}"));
    let spill_base = std::env::var_os("KAZE_EDGE_SPILL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kaze-edge-spill"));
    let spill_dir = spill_base.join(format!("multiworker_it_{pid}"));
    let _ = std::fs::remove_dir_all(&work_dir);
    let _ = std::fs::remove_dir_all(&spill_dir);
    std::fs::create_dir_all(&work_dir).expect("mkdir work_dir");

    let cu_path = work_dir.join("multiworker_it.cu");
    let cubin_path = work_dir.join("multiworker_it.cubin");
    let c_path = work_dir.join("multiworker_cpu.c");
    let so_path = work_dir.join("multiworker_cpu.so");
    std::fs::write(&cu_path, CUDA_SRC).expect("write cu");
    std::fs::write(&c_path, CPU_SRC).expect("write c");

    let cuda_arch = detect_cuda_arch(gpu);
    let nvcc_bin = find_nvcc_bin();
    let nvcc_status = Command::new(&nvcc_bin)
        .args([
            format!("-arch={cuda_arch}").as_str(),
            "-cubin",
            "-O3",
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke nvcc");
    assert!(nvcc_status.success(), "nvcc failed");

    let inc_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("include");
    let gcc_status = Command::new("gcc")
        .args([
            "-O2",
            "-shared",
            "-fPIC",
            "-I",
            inc_dir.to_str().unwrap(),
            c_path.to_str().unwrap(),
            "-o",
            so_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke gcc");
    assert!(gcc_status.success(), "gcc failed");

    let cubin_sha = sha256_hex(&std::fs::read(&cubin_path).expect("read cubin"));
    let so_sha = sha256_hex(&std::fs::read(&so_path).expect("read so"));

    // Prepare deterministic weight data:
    // - ram.experts (16 KiB = 4 x 4096 B) -> fits in 64 KiB RAM budget (host_pinned)
    // - ram.ngram_table (256 KiB = 2048 x 128 B) -> overflows 64 KiB RAM budget to ssd_ro (O_DIRECT NVMe)
    let mut experts = vec![0u8; 4 * 4096];
    for chunk in 0..4usize {
        for i in 0..4096usize {
            experts[chunk * 4096 + i] = ((chunk * 19 + i * 7) & 0xFF) as u8;
        }
    }
    let mut ngram = vec![0u8; 2048 * 128];
    for row in 0..2048usize {
        for col in 0..128usize {
            ngram[row * 128 + col] = ((row * 13 + col * 5 + 1) & 0xFF) as u8;
        }
    }
    let wdir = work_dir.join("weights");
    write_two_tensor_safetensors(&wdir, &experts, &ngram);

    let manifest_str = format!(
        r#"{{
        "schema_version": "edge-1",
        "model": "multiworker-3-engine-integration",
        "vars": {{
            "tokens":  {{ "max": 1, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1] }},
            "max_ctx": {{ "max": 8192, "role": "max_context", "graph_mode": "update_node", "buckets": [2048, 4096, 8192] }}
        }},
        "arenas": {{
            "vram":     {{ "tier": "vram_static" }},
            "elastic":  {{ "tier": "vram_vmm", "chunk_mib": 64 }},
            "ram_pool": {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": true }},
            "ssd_ro":   {{ "tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096 }},
            "mailbox":  {{ "tier": "host_mapped", "numa": "gpu_local", "coherent": true }}
        }},
        "states": {{
            "expert_cache": {{ "arena": "elastic", "kind": "byte_pool", "min_bytes": 2097152, "shrink_tail_first": true }}
        }},
        "buffers": {{
            "step_in":         {{ "arena": "vram",     "dtype": "u32", "shape": ["tokens"],  "kind": "input" }},
            "offload_policy":  {{ "arena": "vram",     "dtype": "u32", "shape": [2],         "kind": "input", "fill": "offload_policy" }},
            "out_vram":        {{ "arena": "vram",     "dtype": "u32", "shape": [8],         "kind": "output" }},
            "ram.experts":     {{ "arena": "ram_pool", "dtype": "u8",  "shape": [4, 4096],   "kind": "weight", "bind": ["experts.weight"] }},
            "ram.ngram_table": {{ "arena": "ram_pool", "dtype": "u8",  "shape": [2048, 128], "kind": "weight", "overflow_arena": "ssd_ro", "bind": ["ngram.weight"] }},
            "ram.ngram_stage": {{ "arena": "ram_pool", "dtype": "u8",  "shape": [4, 128],    "kind": "workspace" }},
            "mb.cpu_in":       {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64 }},
            "mb.cpu_out":      {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64 }},
            "mb.dma_plan":     {{ "arena": "mailbox",  "dtype": "u64", "shape": [16],        "kind": "workspace", "align": 64 }},
            "mb.ngram_ids":    {{ "arena": "mailbox",  "dtype": "u64", "shape": [16],        "kind": "workspace", "align": 64 }},
            "mb.cpu_ready":    {{ "arena": "mailbox",  "dtype": "u64", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.cpu_done":     {{ "arena": "mailbox",  "dtype": "u64", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.dma_ready":    {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.dma_done":     {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.ngram_req":    {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.ngram_done":   {{ "arena": "mailbox",  "dtype": "u32", "shape": [1],         "kind": "workspace", "align": 64, "reset_before_exec": 0 }}
        }},
        "modules": {{
            "gpu_mod": {{ "target": "cubin",    "source": "multiworker_it.cubin", "sha256": "{cubin_sha}" }},
            "cpu_mod": {{ "target": "cpu_cabi", "source": "multiworker_cpu.so",   "sha256": "{so_sha}" }}
        }},
        "ops": {{
            "publish_cpu": {{
                "params": [
                    "in buffer<u32>@vram",
                    "out buffer<u32>@mailbox",
                    "out buffer<u64>@mailbox",
                    "out buffer<u64>@mailbox"
                ],
                "impl": {{
                    "launches": [{{
                        "module": "gpu_mod",
                        "entry": "mw_publish_cpu",
                        "grid": [1, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }},
            "publish_dma": {{
                "params": [
                    "in buffer<u32>@vram",
                    "out buffer<u64>@mailbox",
                    "out buffer<u32>@mailbox",
                    "out buffer<u32>@mailbox"
                ],
                "impl": {{
                    "launches": [{{
                        "module": "gpu_mod",
                        "entry": "mw_publish_dma",
                        "grid": [1, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }},
            "publish_nvme": {{
                "params": [
                    "in buffer<u32>@vram",
                    "out buffer<u64>@mailbox",
                    "out buffer<u32>@mailbox",
                    "out buffer<u32>@mailbox"
                ],
                "impl": {{
                    "launches": [{{
                        "module": "gpu_mod",
                        "entry": "mw_publish_nvme",
                        "grid": [1, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }},
            "cpu_compute": {{
                "params": ["in buffer<u32>@mailbox", "out buffer<u32>@mailbox", "u64"],
                "impl": {{
                    "launches": [{{ "module": "cpu_mod", "entry": "mw_cpu_op" }}]
                }}
            }},
            "wait_u64": {{
                "params": ["in buffer<u64>@mailbox", "u64"],
                "impl": {{ "launches": [{{ "entry": "memop:wait_u64_ge" }}] }}
            }},
            "wait_u32": {{
                "params": ["in buffer<u32>@mailbox", "u32"],
                "impl": {{ "launches": [{{ "entry": "memop:wait_u32_ge" }}] }}
            }},
            "combine_all": {{
                "params": [
                    "in state@elastic",
                    "in buffer<u8>@ram_pool",
                    "in buffer<u32>@mailbox",
                    "in buffer<u32>@vram",
                    "out buffer<u32>@vram",
                    "u32"
                ],
                "impl": {{
                    "launches": [{{
                        "module": "gpu_mod",
                        "entry": "mw_combine",
                        "grid": [{{ "ceil_div": ["max_ctx", 2048] }}, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }}
        }},
        "workers": {{
            "cpu_worker": {{
                "device": "cpu",
                "numa": "gpu_local",
                "threads": 4,
                "spin_budget": 4096,
                "watch":  {{ "buf": "mb.cpu_ready", "mode": "nonzero_u64", "clear_on_ack": true }},
                "reads":  ["mb.cpu_in"],
                "writes": ["mb.cpu_out"],
                "op":     "cpu_compute",
                "args":   [{{ "buf": "mb.cpu_in" }}, {{ "buf": "mb.cpu_out" }}, {{ "watch_value": true }}],
                "signal": {{ "buf": "mb.cpu_done", "mode": "store_release_u64", "value": 1 }}
            }},
            "dma_moe": {{
                "device": "dma",
                "spin_budget": 4096,
                "watch":  {{ "buf": "mb.dma_ready", "mode": "monotonic_u32" }},
                "reads":  ["ram.experts", "mb.dma_plan"],
                "writes": ["expert_cache"],
                "op":     "extern:dma_gather_batch",
                "args":   [{{ "buf": "ram.experts" }}, {{ "state": "expert_cache" }}, {{ "buf": "mb.dma_plan" }}, {{ "watch_value": true }}],
                "signal": {{ "buf": "mb.dma_done", "mode": "stream_write_u32", "value": "watch_seq" }}
            }},
            "nvme_ngram": {{
                "device": "nvme",
                "queue_depth": 64,
                "cancelable": true,
                "spin_budget": 4096,
                "watch":  {{ "buf": "mb.ngram_req", "mode": "monotonic_u32" }},
                "reads":  ["ram.ngram_table", "mb.ngram_ids"],
                "writes": ["ram.ngram_stage"],
                "op":     "extern:nvme_gather_fixed",
                "args":   [{{ "buf": "ram.ngram_table" }}, {{ "buf": "mb.ngram_ids" }}, {{ "buf": "ram.ngram_stage" }}, {{ "u64": 128 }}],
                "signal": {{ "buf": "mb.ngram_done", "mode": "store_release_u32", "value": "watch_seq" }}
            }}
        }},
        "programs": {{
            "decode": {{
                "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                "graph": true,
                "active_workers": ["cpu_worker", "dma_moe", "nvme_ngram"],
                "calls": [
                    {{
                        "label": "pub_cpu",
                        "op": "publish_cpu",
                        "triggers_worker": "cpu_worker",
                        "bypass_signals": ["mb.cpu_done"],
                        "args": [
                            {{ "buf": "step_in" }},
                            {{ "buf": "mb.cpu_in" }},
                            {{ "buf": "mb.cpu_done" }},
                            {{ "buf": "mb.cpu_ready" }}
                        ]
                    }},
                    {{
                        "label": "pub_dma",
                        "op": "publish_dma",
                        "triggers_worker": "dma_moe",
                        "bypass_signals": ["mb.dma_done"],
                        "args": [
                            {{ "buf": "step_in" }},
                            {{ "buf": "mb.dma_plan" }},
                            {{ "buf": "mb.dma_done" }},
                            {{ "buf": "mb.dma_ready" }}
                        ]
                    }},
                    {{
                        "label": "pub_nvme",
                        "op": "publish_nvme",
                        "triggers_worker": "nvme_ngram",
                        "bypass_signals": ["mb.ngram_done"],
                        "args": [
                            {{ "buf": "step_in" }},
                            {{ "buf": "mb.ngram_ids" }},
                            {{ "buf": "mb.ngram_done" }},
                            {{ "buf": "mb.ngram_req" }}
                        ]
                    }},
                    {{
                        "label": "wait_dma",
                        "op": "wait_u32",
                        "args": [{{ "buf": "mb.dma_done" }}, {{ "u32": 1 }}]
                    }},
                    {{
                        "label": "wait_nvme",
                        "op": "wait_u32",
                        "args": [{{ "buf": "mb.ngram_done" }}, {{ "u32": 1 }}]
                    }},
                    {{
                        "label": "wait_cpu",
                        "op": "wait_u64",
                        "args": [{{ "buf": "mb.cpu_done" }}, {{ "u64": 1 }}]
                    }},
                    {{
                        "label": "combine",
                        "op": "combine_all",
                        "update_on": ["max_ctx"],
                        "args": [
                            {{ "state": "expert_cache" }},
                            {{ "buf": "ram.ngram_stage" }},
                            {{ "buf": "mb.cpu_out" }},
                            {{ "buf": "offload_policy" }},
                            {{ "buf": "out_vram" }},
                            {{ "var": "max_ctx" }}
                        ]
                    }}
                ]
            }}
        }}
    }}"#
    );

    let manifest = Manifest::from_json_str(&manifest_str).expect("parse 3-worker manifest");
    let verified = verify(&manifest, None).expect("all 8 fail-closed verify rules must PASS");
    verify_artifacts(&verified, Some(&work_dir), None).expect("SHA-256 artifacts verify must PASS");

    let mem_cfg = MemConfig {
        ram_budget_bytes: 64 * 1024, // ram.experts (16 KiB) + stage (512 B) fit; ram.ngram_table (256 KiB) overflows to NVMe
        gpu_numa_node: -1,
    };
    let mut mgr =
        MemoryManager::allocate_with_pin_mode(gpu, &verified, mem_cfg, &BTreeMap::new(), None, PinMode::PinAfterFill)
            .expect("allocate MemoryManager");
    mgr.set_nvme_spill_dir(spill_dir.clone());
    assert!(!mgr.is_overflowed("ram.experts"), "ram.experts should fit in RAM");
    assert!(mgr.is_overflowed("ram.ngram_table"), "ram.ngram_table must overflow to NVMe");

    mgr.load_weights_with_options(
        &verified,
        &wdir,
        LoadOptions { pin_mode: PinMode::PinAfterFill, pre_evict_page_cache: false, num_threads: Some(2) },
    )
    .expect("load weights with NVMe overflow");
    mgr.pin_all_host_pinned().expect("pin host_pinned");

    let mut engine =
        Engine::init_with_options(verified, None, gpu as u32, &work_dir, Box::new(mgr), EngineOptions::default())
            .expect("init Engine with 3 active workers");

    // Raw max_ctx values that snap into [2048, 4096, 8192]:
    // Transitions: 2048 -> 4096 (step 2) -> 8192 (step 4) -> 2048 (step 7) => exactly 3 node updates.
    let raw_ctx_seq: [(u64, u32); 10] = [
        (512, 2048),
        (1800, 2048),
        (2500, 4096),
        (4096, 4096),
        (5000, 8192),
        (7900, 8192),
        (8192, 8192),
        (100, 2048),
        (2048, 2048),
        (1024, 2048),
    ];
    for (step, &(raw_ctx, expected_snapped)) in raw_ctx_seq.iter().enumerate() {
        let s = (step + 1) as u32;
        let expected_frac = 65_536u32 - (step as u32) * 1024;
        let expected_promote = (step as u32) % 3;
        engine.set_offload_policy(expected_frac, expected_promote);
        engine.memory_mut().copy_h2d("step_in", &s.to_le_bytes()).expect("write step_in");
        let mut vars = BTreeMap::new();
        vars.insert("tokens".to_string(), 1);
        vars.insert("max_ctx".to_string(), raw_ctx);

        engine.run_program("decode", &vars).expect("run 3-worker graph");

        let mut out_raw = [0u8; 32];
        engine.memory().copy_d2h("out_vram", &mut out_raw).expect("read out_vram");
        let out_u32: Vec<u32> = out_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

        // Compute exact expected values from all 3 workers + update_node max_ctx + offload_policy.
        let c0 = (s & 3) as usize;
        let c1 = ((s + 1) & 3) as usize;
        let exp_dma_sum: u32 =
            (0..64usize).map(|i| (experts[c0 * 4096 + i] as u32) + (experts[c1 * 4096 + i] as u32)).sum();
        let rows = [
            ((s * 17) % 2048) as usize,
            ((s * 31 + 5) % 2048) as usize,
            ((s * 53 + 11) % 2048) as usize,
            ((s * 71 + 29) % 2048) as usize,
        ];
        let exp_nvme_sum: u32 =
            rows.iter().flat_map(|&r| ngram[r * 128..(r + 1) * 128].iter().map(|&b| b as u32)).sum();
        let exp_cpu_sum: u32 = (0..16u32).map(|k| (k + 1) * (s + 3)).sum::<u32>() + s;

        assert_eq!(out_u32[0], exp_dma_sum, "step {step}: DMA Copy Engine result mismatch");
        assert_eq!(out_u32[1], exp_nvme_sum, "step {step}: NVMe O_DIRECT result mismatch");
        assert_eq!(out_u32[2], exp_cpu_sum, "step {step}: CPU parallel_steal result mismatch");
        assert_eq!(out_u32[3], expected_snapped, "step {step}: update_node snapped max_ctx arg mismatch");
        assert_eq!(out_u32[4], expected_snapped / 2048, "step {step}: update_node gridDim.x mismatch");
        assert_eq!(out_u32[5], expected_frac, "step {step}: fill=offload_policy frac_q16 mismatch");
        assert_eq!(out_u32[6], expected_promote, "step {step}: fill=offload_policy promote_min_k mismatch");

        let tel = engine.last_telemetry();
        assert!(tel.step_wall_ms > 0.0, "step {step}: step_wall_ms must be positive");
        assert!(tel.pcie_transfer_ms > 0.0, "step {step}: hardware CUDA event pcie_transfer_ms must be positive");
        assert_eq!(tel.pcie_bytes, 8192, "step {step}: per-step pcie_bytes must equal 8192");
        assert!(tel.pcie_gbps > 0.0, "step {step}: pcie_gbps must be positive");
        assert_eq!(tel.cpu_dispatches, 1, "step {step}: per-step cpu_dispatches must equal 1");
        assert!(tel.nvme_bytes > 0, "step {step}: per-step nvme_bytes must be positive");
        assert!(tel.vram_vmm_mib > 0.0, "step {step}: vram_vmm_mib must be positive");
        assert!(tel.rss_hwm_mib > 0.0, "step {step}: rss_hwm_mib must be positive");
    }

    let st = engine.stats();
    assert_eq!(st.graph_captures, 1, "must capture ONE single CUDA Graph");
    assert_eq!(st.graph_launches, 10, "must replay single CUDA Graph 10 times");
    assert_eq!(st.host_func_calls, 0, "must have ZERO cuLaunchHostFunc calls");
    assert_eq!(
        st.node_updates, 3,
        "must perform 3 in-place cuGraphExecKernelNodeSetParams_v2 updates (2048->4096->8192->2048)"
    );
    assert_eq!(st.worker_dispatches, 30, "3 workers x 10 steps = 30 dispatches");
    assert_eq!(st.dma_bytes_transferred, 10 * 8192, "DMA Copy Engine transferred 8192 B/step");
    assert!(st.nvme_unique_sectors > 0, "NVMe worker performed real O_DIRECT sector reads");
    assert!(st.nvme_bytes_read > 0, "NVMe worker performed real O_DIRECT byte reads");

    assert_eq!(engine.manifest().model, "multiworker-3-engine-integration");

    drop(engine);
    let _ = std::fs::remove_dir_all(&work_dir);
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn derive_releases_source_buffers_and_reset_zeros_full_host_backing() {
    let gpu = test_gpu_index();
    let manifest_str = r#"{
        "schema_version": "edge-1",
        "model": "derive-reset-state-it",
        "arenas": {
            "vram":     { "tier": "vram_static" },
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 2 },
            "ram_pool": { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }
        },
        "states": {
            "kv_cache": {
                "arena": "elastic",
                "kind": "paged_tokens",
                "page_tokens": 16,
                "bytes_per_token": 131072,
                "initial_pages": 1,
                "backing_arena": "ram_pool",
                "backing_pages": 3
            }
        },
        "buffers": {
            "src.raw":  { "arena": "vram",     "dtype": "u8", "shape": [4096], "kind": "source", "bind": ["src.raw"] },
            "wt.out":   { "arena": "vram",     "dtype": "u8", "shape": [4096], "kind": "weight" },
            "host.src": { "arena": "ram_pool", "dtype": "u8", "shape": [4096], "kind": "input" }
        },
        "modules": {},
        "ops": {
            "copy_buf": {
                "params": ["in buffer<u8>@vram", "out buffer<u8>@vram"],
                "impl": { "launches": [{ "entry": "extern:dma_gather_2d" }] }
            },
            "stage_host_to_kv": {
                "params": ["in buffer<u8>@ram_pool", "out state@vram_vmm", "u64"],
                "impl": { "launches": [{ "entry": "extern:dma_gather_2d" }] }
            }
        },
        "programs": {
            "derive_weights": {
                "derive": true,
                "calls": [{ "op": "copy_buf", "args": [{ "buf": "src.raw" }, { "buf": "wt.out" }] }]
            },
            "sync_kv": {
                "graph": true,
                "calls": [{ "op": "stage_host_to_kv", "args": [{ "buf": "host.src" }, { "state": "kv_cache" }, { "u64": 4096 }] }]
            }
        }
    }"#;
    let manifest = Manifest::from_json_str(manifest_str).expect("parse derive/reset manifest");
    let verified = verify(&manifest, None).expect("verify derive/reset manifest");

    let mut mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("allocate MemoryManager");
    mgr.pin_all_host_pinned().expect("pin host_pinned");
    let pattern: Vec<u8> = (0..4096usize).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
    mgr.copy_to_buffer("src.raw", &pattern).expect("populate src.raw");

    let mut engine = Engine::init(verified, None, gpu as u32, Path::new("."), Box::new(mgr)).expect("init Engine");
    assert!(engine.memory().buffer("src.raw").is_some(), "source buffer exists before derive");

    let ran = engine.run_derive_programs(false).expect("run derive program");
    assert_eq!(ran, 1);
    assert!(engine.memory().buffer("src.raw").is_none(), "source buffer must be freed after derive");

    let mut derived = vec![0u8; 4096];
    engine.memory().copy_d2h("wt.out", &mut derived).expect("read derived wt.out");
    assert_eq!(derived, pattern, "derive program output must match source pattern");

    // Verify P0-3 (`sync_kv` graph: host_pinned -> state@vram_vmm captures & executes HtoD cleanly,
    // without leaking `backing_host_ptr` into a host-to-host copy!) AND P1 #10 (`reset_sequence_state`
    // zeroes full `backing_bytes`, including pages beyond `active_bytes`).
    engine.memory_mut().copy_h2d("host.src", &pattern).expect("populate host.src");
    let st = engine.memory().state("kv_cache").expect("kv_cache state");
    assert!(
        st.backing_bytes > st.active_bytes,
        "test requires backing_bytes ({}) > active_bytes ({})",
        st.backing_bytes,
        st.active_bytes
    );
    let hptr = st.backing_host_ptr.expect("kv_cache has host backing");
    // SAFETY: `hptr` owns `st.backing_bytes` writable host bytes and GPU is idle.
    unsafe {
        std::ptr::write_bytes(hptr, 0x5A, 4096);
        std::ptr::write_bytes(hptr.add(st.active_bytes as usize), 0xCD, 4096);
        std::ptr::write_bytes(hptr.add((st.backing_bytes - 4096) as usize), 0xEF, 4096);
    }

    engine.run_program("sync_kv", &BTreeMap::new()).expect("graph HtoD from host.src to state@vram_vmm");
    // Backing head must still hold 0x5A (proving sync_kv wrote to GPU VRAM, NOT host backing!).
    // SAFETY: GPU is synchronized and `hptr` owns `st.backing_bytes` bytes.
    let backing_untouched = unsafe { std::slice::from_raw_parts(hptr, 4096).iter().all(|&b| b == 0x5A) };
    assert!(backing_untouched, "primary VRAM state DMA must NOT overwrite backing_host_ptr");

    engine.reset_sequence_state(false).expect("reset_sequence_state");

    // SAFETY: GPU is synchronized after `reset_sequence_state` and `hptr` owns `st.backing_bytes` bytes.
    let (head_zero, mid_zero, tail_zero) = unsafe {
        let head = std::slice::from_raw_parts(hptr, 4096);
        let mid = std::slice::from_raw_parts(hptr.add(st.active_bytes as usize), 4096);
        let tail = std::slice::from_raw_parts(hptr.add((st.backing_bytes - 4096) as usize), 4096);
        (head.iter().all(|&b| b == 0), mid.iter().all(|&b| b == 0), tail.iter().all(|&b| b == 0))
    };
    assert!(head_zero, "backing head [0..4096) must be zeroed on reset");
    assert!(mid_zero, "backing region at active_bytes must be zeroed on reset");
    assert!(tail_zero, "backing tail beyond active_bytes must be zeroed on reset");
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn lazy_paged_backing_cuda_graph_transition_and_staged_derive_post_loader() {
    let gpu = test_gpu_index();
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!("kaze_edge_lazy_staged_it_{pid}"));
    let st_dir = work_dir.join("weights");
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&st_dir).expect("mkdir st_dir");

    // Part 1: Real `.cubin` kernel verifying lazy `PagedTokens` `backing_arena`:
    // - Captures CUDA Graph while `kv_host == nullptr` (0 B host backing RSS, `page < live_vram_pages`),
    // - Lazily pins on overflow via `ensure_state_backing_pinned`, invalidates graph, and recaptures
    //   with live `kv_host != nullptr` so overflow `page >= live_vram_pages` writes DRAM backing cleanly!
    let cu_src = r#"
#include <stdint.h>

extern "C" __global__ void paged_kv_probe(
    const int32_t* __restrict__ in_tok,
    const int32_t* __restrict__ page_tbl,
    const uint64_t* __restrict__ kv_cap,
    uint32_t* __restrict__ kv_vram,
    uint32_t* __restrict__ kv_host,
    float* __restrict__ logits_out,
    uint32_t max_ctx)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint64_t page_bytes = 2097152ULL; // 2 MiB per page
        const uint64_t live_vram_pages = kv_cap[0] / page_bytes;
        const uint64_t page = (uint64_t)page_tbl[0];
        uint32_t* tier = (page < live_vram_pages)
            ? (kv_vram + page * (page_bytes / sizeof(uint32_t)))
            : (kv_host + (page - live_vram_pages) * (page_bytes / sizeof(uint32_t)));
        tier[0] = (page < live_vram_pages) ? 0x11223344u : 0x55667788u;
        logits_out[0] = (page < live_vram_pages) ? (1.0f + (float)in_tok[0]) : (float)max_ctx;
    }
}
"#;
    let cu_path = work_dir.join("lazy_kv.cu");
    let cubin_path = work_dir.join("lazy_kv.cubin");
    std::fs::write(&cu_path, cu_src).expect("write lazy_kv.cu");
    let cuda_arch = detect_cuda_arch(gpu);
    let nvcc_bin = find_nvcc_bin();
    let nvcc_status = Command::new(&nvcc_bin)
        .args([
            format!("-arch={cuda_arch}").as_str(),
            "-cubin",
            "-O3",
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke nvcc");
    assert!(nvcc_status.success(), "nvcc lazy_kv failed");
    let cubin_sha = sha256_hex(&std::fs::read(&cubin_path).expect("read lazy_kv.cubin"));

    let lazy_manifest_str = format!(
        r#"{{
        "schema_version": "edge-1",
        "model": "lazy-paged-backing-it",
        "constants": {{ "VOCAB": 4 }},
        "vars": {{
            "T": {{ "max": 1, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1] }},
            "max_ctx": {{ "max": 64, "role": "max_context", "graph_mode": "update_node" }}
        }},
        "arenas": {{
            "vram":     {{ "tier": "vram_static" }},
            "elastic":  {{ "tier": "vram_vmm", "chunk_mib": 2 }},
            "ram_pool": {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }}
        }},
        "states": {{
            "kv_cache": {{
                "arena": "elastic",
                "kind": "paged_tokens",
                "page_tokens": 16,
                "bytes_per_token": 131072,
                "initial_pages": 1,
                "max_pages": 1,
                "backing_arena": "ram_pool",
                "backing_pages": 2
            }}
        }},
        "buffers": {{
            "in.tok":    {{ "arena": "vram", "dtype": "i32", "shape": ["T"], "kind": "input", "fill": "input_tokens" }},
            "in.pt":     {{ "arena": "vram", "dtype": "i32", "shape": [4],   "kind": "input", "fill": "page_table" }},
            "in.kv_cap": {{ "arena": "vram", "dtype": "u64", "shape": [1],   "kind": "input", "fill": "state_capacity", "domain": {{ "capacity_of": "kv_cache" }} }},
            "out.logits": {{ "arena": "vram", "dtype": "f32", "shape": ["T", "VOCAB"], "kind": "output", "fill": "logits" }}
        }},
        "modules": {{
            "m": {{ "target": "cubin", "source": "lazy_kv.cubin", "sha256": "{cubin_sha}" }}
        }},
        "ops": {{
            "probe": {{
                "params": ["in buffer<i32>@vram", "in buffer<i32>@vram", "in buffer<u64>@vram", "inout state@vram_vmm", "inout state@ram_pool", "out buffer<f32>@vram", "u32"],
                "impl": {{
                    "launches": [{{
                        "module": "m",
                        "entry": "paged_kv_probe",
                        "grid": [1, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }}
        }},
        "programs": {{
            "decode": {{
                "graph": true,
                "step": {{ "max_seqs": 1, "tokens_per_seq": 1 }},
                "calls": [{{
                    "op": "probe",
                    "update_on": ["max_ctx"],
                    "args": [
                        {{ "buf": "in.tok" }},
                        {{ "buf": "in.pt" }},
                        {{ "buf": "in.kv_cap" }},
                        {{ "state": "kv_cache" }},
                        {{ "state": "kv_cache" }},
                        {{ "buf": "out.logits" }},
                        {{ "var": "max_ctx" }}
                    ]
                }}]
            }}
        }}
    }}"#
    );
    let lm = Manifest::from_json_str(&lazy_manifest_str).expect("parse lazy manifest");
    let lv = verify(&lm, None).expect("verify lazy manifest");
    verify_artifacts(&lv, Some(&work_dir), None).expect("verify lazy cubin");

    let lmgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &lv,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("allocate lazy MemoryManager");
    assert_eq!(lmgr.state("kv_cache").unwrap().backing_dev_ptr, 0, "kv_cache backing must start lazily unpinned");
    assert_eq!(lmgr.tier_bytes_breakdown().host_pinned, 0, "0 pinned host bytes before overflow");

    let mut leng = Engine::init(lv, None, gpu as u32, &work_dir, Box::new(lmgr)).expect("init lazy Engine");
    let vars_in_vram = BTreeMap::from([("T".to_string(), 1u64), ("max_ctx".to_string(), 16u64)]);

    // Step 1 (page 0 < live_vram_pages=1, max_ctx=16 <= 16): captures CUDA Graph while `backing_dev_ptr == 0`!
    leng.memory_mut().copy_h2d("in.pt", &0i32.to_le_bytes()).expect("set page=0");
    leng.run_program("decode", &vars_in_vram).expect("capture graph with lazy null kv_host");
    assert_eq!(leng.stats().graph_captures, 1);
    assert_eq!(leng.memory().state("kv_cache").unwrap().backing_dev_ptr, 0, "must remain unpinned on VRAM-only step");

    // Step 2 (overflow page 1 >= live_vram_pages=1, max_ctx=17 > 16): `Engine::run_program` itself
    // auto-pins `kv_cache` backing via `MaxContext` overflow detection, clears graph, and recaptures!
    let vars_overflow = BTreeMap::from([("T".to_string(), 1u64), ("max_ctx".to_string(), 17u64)]);
    leng.memory_mut().copy_h2d("in.pt", &1i32.to_le_bytes()).expect("set page=1 overflow");
    leng.run_program("decode", &vars_overflow).expect("auto-pin and recapture graph with live pinned kv_host");
    assert_ne!(
        leng.memory().state("kv_cache").unwrap().backing_dev_ptr,
        0,
        "MaxContext overflow must auto-pin backing"
    );
    assert!(!leng.ensure_state_backing_pinned("kv_cache").expect("already auto-pinned -> idempotent false"));
    assert_eq!(leng.stats().graph_captures, 2, "must recapture graph after lazy backing pin");

    let mut page1_out = vec![0u8; 2 * 1024 * 1024];
    leng.copy_state_pages_d2h("kv_cache", &[1], &mut page1_out).expect("read overflow page 1");
    let got_word = u32::from_le_bytes(page1_out[0..4].try_into().unwrap());
    assert_eq!(got_word, 0x55667788u32, "overflow GPU kernel must write live DRAM backing page");

    // Step 3 (max_ctx=18, already pinned): updates graph node in-place without recapturing!
    let vars_overflow_next = BTreeMap::from([("T".to_string(), 1u64), ("max_ctx".to_string(), 18u64)]);
    leng.run_program("decode", &vars_overflow_next).expect("replay recaptured graph with update_node");
    assert_eq!(leng.stats().graph_captures, 2, "must reuse recaptured graph via update_node");
    let mut logits_bytes = [0u8; 16];
    leng.memory().copy_d2h("out.logits", &mut logits_bytes).expect("read out.logits");
    let logit0 = f32::from_le_bytes(logits_bytes[0..4].try_into().unwrap());
    assert_eq!(logit0, 18.0f32, "update_node must pass updated max_ctx=18");

    // Part 2: Two-phase `Engine::init_with_post_derive_loader`:
    // Verifies `Source` is freed BEFORE deferred host weight loads, `run_derive_programs` is
    // idempotent after staged init, AND resident DMA worker receives final pinned pointer!
    let src_pat: Vec<u8> = (0..4096usize).map(|i| ((i * 31 + 17) & 0xFF) as u8).collect();
    let def_pat: Vec<u8> = (0..4096usize).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
    // Write single `.safetensors` file with both tensors.
    let header_json = r#"{"src_t":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]},"def_t":{"dtype":"U8","shape":[4096],"data_offsets":[4096,8192]}}"#;
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(header_json.as_bytes());
    st_bytes.extend_from_slice(&src_pat);
    st_bytes.extend_from_slice(&def_pat);
    std::fs::write(st_dir.join("model.safetensors"), &st_bytes).expect("write staged safetensors");

    let staged_manifest_str = r#"{
        "schema_version": "edge-1",
        "model": "staged-derive-post-loader-it",
        "arenas": {
            "vram":     { "tier": "vram_static" },
            "ram_pin":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" },
            "mailbox":  { "tier": "host_mapped", "numa": "gpu_local", "coherent": true }
        },
        "buffers": {
            "src.in":       { "arena": "ram_pin", "dtype": "u8",  "shape": [4096], "kind": "source", "bind": ["src_t"] },
            "wt.derived":   { "arena": "vram",    "dtype": "u8",  "shape": [4096], "kind": "weight" },
            "ram.deferred": { "arena": "ram_pin", "dtype": "u8",  "shape": [4096], "kind": "weight", "bind": ["def_t"] },
            "vram.dst":     { "arena": "vram",    "dtype": "u8",  "shape": [4096], "kind": "output" },
            "mb.plan":      { "arena": "mailbox", "dtype": "u64", "shape": [8],    "align": 64, "kind": "input" },
            "mb.req":       { "arena": "mailbox", "dtype": "u32", "shape": [1],    "align": 64, "reset_before_exec": 0, "kind": "workspace" },
            "mb.done":      { "arena": "mailbox", "dtype": "u32", "shape": [1],    "align": 64, "reset_before_exec": 0, "kind": "workspace" }
        },
        "modules": {},
        "ops": {
            "cp": {
                "params": ["in buffer<u8>@ram_pin", "out buffer<u8>@vram"],
                "impl": { "launches": [{ "entry": "extern:dma_gather_2d" }] }
            },
            "ring": {
                "params": ["out buffer<u32>@mailbox"],
                "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            },
            "wait": {
                "params": ["in buffer<u32>@mailbox"],
                "impl": { "launches": [{ "entry": "memop:wait_u32_ge", "args": [{ "param": 0 }, { "u32": 1 }] }] }
            }
        },
        "workers": {
            "dma_w": {
                "device": "dma",
                "watch":  { "buf": "mb.req", "mode": "monotonic_u32" },
                "reads":  ["ram.deferred", "mb.plan"],
                "writes": ["vram.dst"],
                "op":     "extern:dma_gather_batch",
                "args":   [{ "buf": "ram.deferred" }, { "buf": "vram.dst" }, { "buf": "mb.plan" }],
                "signal": { "buf": "mb.done", "mode": "stream_write_u32", "value": "watch_seq" }
            }
        },
        "programs": {
            "derive_weights": {
                "derive": true,
                "calls": [{ "op": "cp", "args": [{ "buf": "src.in" }, { "buf": "wt.derived" }] }]
            },
            "fetch_deferred": {
                "graph": true,
                "active_workers": ["dma_w"],
                "calls": [
                    { "op": "ring", "triggers_worker": "dma_w", "bypass_signals": ["mb.done"], "args": [{ "buf": "mb.req" }] },
                    { "op": "wait", "args": [{ "buf": "mb.done" }] }
                ]
            }
        }
    }"#;
    let sm = Manifest::from_json_str(staged_manifest_str).expect("parse staged manifest");
    let sv = verify(&sm, None).expect("verify staged manifest");
    let deferred = plan_staged_derive_deferred_weights(&sm);
    assert!(deferred.contains("ram.deferred"));

    let mut smgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &sv,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("alloc staged MemoryManager");
    let load_opts = LoadOptions { pin_mode: PinMode::PinAfterFill, pre_evict_page_cache: false, num_threads: Some(2) };
    smgr.load_weights_hybrid_filtered(
        &sv,
        &st_dir,
        &[],
        None,
        load_opts.clone(),
        None,
        WeightLoadFilter::Exclude(&deferred),
    )
    .expect("phase 1 load");
    smgr.pin_host_pinned_excluding(&deferred).expect("phase 1 pin");
    assert_eq!(smgr.buffer("ram.deferred").unwrap().dev_ptr, 0, "deferred weight must remain unpinned before derive");

    let sv_clone = sv.clone();
    let (mut seng, ()) = Engine::init_with_post_derive_loader(
        sv,
        None,
        gpu as u32,
        &work_dir,
        smgr,
        EngineOptions::default(),
        |mgr_mut| {
            // Proves `Source` was ALREADY freed by `derive_weights` BEFORE Phase 2 loads `ram.deferred`!
            assert!(mgr_mut.buffer("src.in").is_none(), "Source must be released before Phase 2 host weight load");
            assert_eq!(mgr_mut.buffer("ram.deferred").unwrap().dev_ptr, 0);
            mgr_mut
                .load_weights_hybrid_filtered(
                    &sv_clone,
                    &st_dir,
                    &[],
                    None,
                    load_opts,
                    None,
                    WeightLoadFilter::Only(&deferred),
                )
                .map_err(|e| kaze_edge_exec::ExecError::InvalidArg(e.to_string()))?;
            mgr_mut.pin_all_host_pinned().map_err(|e| kaze_edge_exec::ExecError::InvalidArg(e.to_string()))?;
            Ok(())
        },
    )
    .expect("staged init_with_post_derive_loader");

    // Calling `run_derive_programs` again MUST be an idempotent no-op!
    assert_eq!(seng.run_derive_programs(false).expect("idempotent derive"), 0);

    // Verify `wt.derived` matches `src_pat` AND resident `dma_w` fetches `ram.deferred` (`def_pat`)!
    let mut got_derived = vec![0u8; 4096];
    seng.memory().copy_d2h("wt.derived", &mut got_derived).expect("read wt.derived");
    assert_eq!(got_derived, src_pat);

    let plan: [u64; 4] = [1, 0, 0, 4096];
    let mut plan_bytes = [0u8; 32];
    for (i, v) in plan.iter().enumerate() {
        plan_bytes[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
    seng.memory_mut().copy_h2d("mb.plan", &plan_bytes).expect("write dma plan");
    seng.run_program("fetch_deferred", &BTreeMap::new()).expect("run dma worker on Phase-2 pinned buffer");
    let mut got_def = vec![0u8; 4096];
    seng.memory().copy_d2h("vram.dst", &mut got_def).expect("read vram.dst");
    assert_eq!(got_def, def_pat, "resident DMA worker must read final Phase-2 pinned deferred weight");

    let _ = std::fs::remove_dir_all(&work_dir);
}
