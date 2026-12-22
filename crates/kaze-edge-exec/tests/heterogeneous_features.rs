//! End-to-end GPU and C-ABI integration tests for `kaze-edge-exec`:
//! - 112-byte `KazeCpuCtx` NUMA callbacks (`worker_numa_node`, `parallel_for_numa`) and `WorkerSpec::scratch_bytes`,
//! - Automatic `transient_vmm_states` borrow & zero-leak reclaim on success (eager + graph) and error,
//! - Per-architecture `ModuleSpec::arch_sources` selection & fallback,
//! - `Engine::{reset_state_slot, copy_state_pages_d2h, copy_state_pages_h2d, state_min_bytes, buffer_device, state_device}`
//!   and sub-byte (`fp4e2m1`/`i4`/`u4`) op-private scratch allocation.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use kaze_edge_exec::cuda_driver::{
    CudaContext, CudaDriver, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
};
use kaze_edge_exec::{sha256_hex, Engine, EngineOptions, ModuleRegistry};
use kaze_edge_manifest::{verify, verify_artifacts, Manifest};
use kaze_edge_mem::{MemConfig, MemoryManager, PinMode};

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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
    let drv = CudaDriver::global().expect("load libcuda.so.1");
    let mut dev = 0;
    // SAFETY: `&mut dev` is valid writable storage for `cuDeviceGet`.
    drv.check(unsafe { (drv.cuDeviceGet)(&mut dev, gpu_index) }, "cuDeviceGet").expect("cuDeviceGet");
    let major = drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).expect("cc major");
    let minor = drv.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).expect("cc minor");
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

fn compile_cubin(gpu: i32, dir: &Path, name: &str, src: &str) -> (PathBuf, String) {
    let cu_path = dir.join(format!("{name}.cu"));
    let cubin_path = dir.join(format!("{name}.cubin"));
    std::fs::write(&cu_path, src).expect("write .cu");
    let arch = detect_cuda_arch(gpu);
    let nvcc = find_nvcc_bin();
    let status = Command::new(&nvcc)
        .args([
            format!("-arch={arch}").as_str(),
            "-cubin",
            "-O3",
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke nvcc");
    assert!(status.success(), "nvcc failed for {name}");
    let sha = sha256_hex(&std::fs::read(&cubin_path).expect("read .cubin"));
    (cubin_path, sha)
}

fn compile_cpu_so(dir: &Path, name: &str, src: &str) -> (PathBuf, String) {
    let c_path = dir.join(format!("{name}.c"));
    let so_path = dir.join(format!("{name}.so"));
    std::fs::write(&c_path, src).expect("write .c");
    let inc_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("include");
    let status = Command::new("gcc")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            &format!("-I{}", inc_dir.display()),
            c_path.to_str().unwrap(),
            "-o",
            so_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke gcc");
    assert!(status.success(), "gcc failed for {name}");
    let sha = sha256_hex(&std::fs::read(&so_path).expect("read .so"));
    (so_path, sha)
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn cpu_cabi_112b_numa_callbacks_and_worker_scratch_bytes() {
    let gpu = test_gpu_index();
    let dir = std::env::temp_dir().join(format!("kaze_edge_cpu_112b_numa_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());

    let c_src = r#"
#include "kaze_edge_cpu_abi.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

uint32_t kaze_edge_cpu_abi_version(void) { return KAZE_EDGE_CPU_ABI_VERSION; }

typedef struct {
    uint64_t* out;
} ProbeArgs;

typedef struct {
    const KazeCpuCtx* ctx;
    uint32_t expected_node;
    int check_node;
    _Atomic uint32_t chunks_done;
    _Atomic uint32_t node_mismatches;
} NumaTaskState;

static void numa_chunk_fn(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)chunk_id;
    NumaTaskState* st = (NumaTaskState*)user_ctx;
    uint32_t wn = st->ctx->worker_numa_node(st->ctx->pool_handle, worker_idx);
    if (st->check_node && wn != st->expected_node) {
        atomic_fetch_add_explicit(&st->node_mismatches, 1u, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&st->chunks_done, 1u, memory_order_relaxed);
}

int32_t cpu_probe_numa_scratch(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx) {
    if (args_size < sizeof(ProbeArgs) || ctx == NULL) {
        return -1;
    }
    if (ctx->abi_version != KAZE_EDGE_CPU_ABI_VERSION || ctx->struct_size < sizeof(KazeCpuCtx)) {
        return -2;
    }
    if (ctx->worker_numa_node == NULL || ctx->parallel_for_numa == NULL || ctx->thread_scratch == NULL) {
        return -3;
    }
    const ProbeArgs* a = (const ProbeArgs*)args_pack;
    size_t scratch_sz = 0;
    void* sc = ctx->thread_scratch(ctx->pool_handle, 0u, &scratch_sz);
    if (sc == NULL || ((uintptr_t)sc % 64u) != 0u) {
        return -4;
    }
    uint32_t last_worker = (ctx->num_workers > 0u) ? (ctx->num_workers - 1u) : 0u;
    uint32_t target_node = ctx->worker_numa_node(ctx->pool_handle, last_worker);

    NumaTaskState st_target = { ctx, target_node, 1, 0u, 0u };
    ctx->parallel_for_numa(ctx->pool_handle, target_node, 15u, numa_chunk_fn, &st_target);

    NumaTaskState st_fallback = { ctx, 9999u, 0, 0u, 0u };
    ctx->parallel_for_numa(ctx->pool_handle, 9999u, 9u, numa_chunk_fn, &st_fallback);

    a->out[0] = (uint64_t)ctx->struct_size;
    a->out[1] = (uint64_t)scratch_sz;
    a->out[2] = (uint64_t)atomic_load_explicit(&st_target.chunks_done, memory_order_acquire);
    a->out[3] = (uint64_t)atomic_load_explicit(&st_target.node_mismatches, memory_order_acquire);
    a->out[4] = (uint64_t)atomic_load_explicit(&st_fallback.chunks_done, memory_order_acquire);
    a->out[5] = (uint64_t)target_node;
    return 0;
}
"#;
    let (_, so_sha) = compile_cpu_so(&dir, "numa_probe", c_src);

    let manifest_json = format!(
        r#"{{
      "schema_version": "edge-1",
      "model": "test-cpu-112b-numa-scratch",
      "constants": {{ "CUSTOM_SCRATCH": 65536 }},
      "arenas": {{
        "mb": {{ "tier": "host_mapped", "coherent": true }}
      }},
      "buffers": {{
        "out_explicit": {{ "arena": "mb", "dtype": "u64", "shape": [6], "kind": "output",    "align": 64 }},
        "out_default":  {{ "arena": "mb", "dtype": "u64", "shape": [6], "kind": "output",    "align": 64 }},
        "r_exp":        {{ "arena": "mb", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
        "d_exp":        {{ "arena": "mb", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
        "r_def":        {{ "arena": "mb", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
        "d_def":        {{ "arena": "mb", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }}
      }},
      "modules": {{
        "cpu_m": {{ "target": "cpu_cabi", "source": "numa_probe.so", "sha256": "{so_sha}" }}
      }},
      "ops": {{
        "probe_op": {{
          "params": ["out buffer<u64>@mb"],
          "impl": {{ "launches": [{{ "module": "cpu_m", "entry": "cpu_probe_numa_scratch" }}] }}
        }},
        "mb_write": {{
          "params": ["out buffer<u64>@mb", "u64"],
          "impl": {{ "launches": [{{ "entry": "memop:write_u64" }}] }}
        }},
        "mb_wait": {{
          "params": ["in buffer<u64>@mb", "u64"],
          "impl": {{ "launches": [{{ "entry": "memop:wait_u64_ge" }}] }}
        }}
      }},
      "workers": {{
        "w_explicit": {{
          "device": "cpu",
          "threads": 4,
          "numa": "numa_tp",
          "scratch_bytes": "CUSTOM_SCRATCH",
          "watch":  {{ "buf": "r_exp", "mode": "nonzero_u64", "clear_on_ack": true }},
          "reads":  [],
          "writes": ["out_explicit"],
          "op":     "probe_op",
          "args":   [{{ "buf": "out_explicit" }}],
          "signal": {{ "buf": "d_exp", "mode": "store_release_u64", "value": 1 }}
        }},
        "w_default": {{
          "device": "cpu",
          "threads": 2,
          "numa": "gpu_local",
          "watch":  {{ "buf": "r_def", "mode": "nonzero_u64", "clear_on_ack": true }},
          "reads":  [],
          "writes": ["out_default"],
          "op":     "probe_op",
          "args":   [{{ "buf": "out_default" }}],
          "signal": {{ "buf": "d_def", "mode": "store_release_u64", "value": 1 }}
        }}
      }},
      "programs": {{
        "run_both": {{
          "graph": true,
          "active_workers": ["w_explicit", "w_default"],
          "calls": [
            {{ "op": "mb_write", "triggers_worker": "w_explicit", "args": [{{ "buf": "r_exp" }}, {{ "u64": 1 }}] }},
            {{ "op": "mb_wait",  "args": [{{ "buf": "d_exp" }}, {{ "u64": 1 }}] }},
            {{ "op": "mb_write", "triggers_worker": "w_default",  "args": [{{ "buf": "r_def" }}, {{ "u64": 1 }}] }},
            {{ "op": "mb_wait",  "args": [{{ "buf": "d_def" }}, {{ "u64": 1 }}] }}
          ]
        }}
      }}
    }}"#
    );

    let m = Manifest::from_json_str(&manifest_json).expect("parse manifest");
    let verified = verify(&m, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&dir), None).expect("verify artifacts");

    let mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("allocate memory");
    let opts = EngineOptions { cpu_scratch_bytes: Some(131_072), ..EngineOptions::default() };
    let mut engine =
        Engine::init_with_options(verified, None, gpu as u32, &dir, Box::new(mgr), opts).expect("init engine");

    engine.run_program("run_both", &BTreeMap::new()).expect("run_both");

    let read_u64s = |eng: &Engine, name: &str| -> Vec<u64> {
        let mut raw = vec![0u8; 6 * 8];
        eng.memory().copy_d2h(name, &mut raw).expect("copy_d2h");
        raw.chunks_exact(8).map(|c| u64::from_ne_bytes(c.try_into().unwrap())).collect()
    };

    let exp = read_u64s(&engine, "out_explicit");
    assert_eq!(exp[0], 112, "KazeCpuCtx::struct_size must be 112");
    assert_eq!(exp[1], 65_536, "w_explicit must receive WorkerSpec::scratch_bytes (65536)");
    assert_eq!(exp[2], 15, "parallel_for_numa target must execute all 15 chunks");
    assert_eq!(exp[3], 0, "parallel_for_numa must dispatch strictly onto matching NUMA node workers");
    assert_eq!(exp[4], 9, "parallel_for_numa fallback must execute all 9 chunks");

    let def = read_u64s(&engine, "out_default");
    assert_eq!(def[0], 112, "KazeCpuCtx::struct_size must be 112");
    assert_eq!(def[1], 131_072, "w_default must inherit EngineOptions::cpu_scratch_bytes (131072)");
    assert_eq!(def[2], 15);
    assert_eq!(def[3], 0);
    assert_eq!(def[4], 9);
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn transient_vmm_borrow_and_reclaim_on_success_and_error() {
    let gpu = test_gpu_index();
    let dir = std::env::temp_dir().join(format!("kaze_edge_transient_vmm_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());

    let cu_src = r#"
#include <stdint.h>
extern "C" __global__ void use_transient_vmm(
    uint32_t* ws_state,
    uint32_t* kv_state,
    const uint64_t* cap_kv,
    uint64_t* out_report
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ws_state[0] = 0x12340000u;
        kv_state[0] = 0x00005678u;
        out_report[0] = (uint64_t)(ws_state[0] | kv_state[0]);
        out_report[1] = cap_kv[0];
    }
}
"#;
    let (_, cubin_sha) = compile_cubin(gpu, &dir, "transient_k", cu_src);

    let fail_c_src = r#"
#include "kaze_edge_cpu_abi.h"
#include <stdint.h>
uint32_t kaze_edge_cpu_abi_version(void) { return KAZE_EDGE_CPU_ABI_VERSION; }
int32_t always_fail_op(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx) {
    (void)args_pack; (void)args_size; (void)ctx;
    return -7;
}
"#;
    let (_, fail_so_sha) = compile_cpu_so(&dir, "fail_cpu", fail_c_src);

    let manifest_json = format!(
        r#"{{
      "schema_version": "edge-1",
      "model": "test-transient-vmm",
      "arenas": {{
        "vram":    {{ "tier": "vram_static" }},
        "elastic": {{ "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0 }},
        "mb":      {{ "tier": "host_mapped", "coherent": true }}
      }},
      "states": {{
        "vision_ws": {{
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 0,
          "max_bytes": 4194304
        }},
        "vision_kv": {{
          "arena": "elastic",
          "kind": "paged_tokens",
          "bytes_per_token": 1024,
          "page_tokens": 16,
          "min_pages": 0,
          "max_pages": 128
        }}
      }},
      "buffers": {{
        "cap_kv":     {{ "arena": "vram", "dtype": "u64", "shape": [1], "kind": "input",  "fill": "state_capacity", "domain": {{ "capacity_of": "vision_kv" }} }},
        "out_report": {{ "arena": "vram", "dtype": "u64", "shape": [2], "kind": "output" }},
        "dummy_mb":   {{ "arena": "mb",   "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64 }}
      }},
      "modules": {{
        "g": {{ "target": "cubin",    "source": "transient_k.cubin", "sha256": "{cubin_sha}" }},
        "c": {{ "target": "cpu_cabi", "source": "fail_cpu.so",       "sha256": "{fail_so_sha}" }}
      }},
      "ops": {{
        "run_vit": {{
          "params": ["inout state@elastic", "inout state@elastic", "in buffer<u64>@vram", "out buffer<u64>@vram"],
          "impl": {{ "launches": [{{ "module": "g", "entry": "use_transient_vmm", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
        }},
        "fail_cpu": {{
          "params": ["inout buffer<u64>@mb"],
          "impl": {{ "launches": [{{ "module": "c", "entry": "always_fail_op" }}] }}
        }}
      }},
      "programs": {{
        "encode_vision_eager": {{
          "role": "encode_vision",
          "graph": false,
          "transient_vmm_states": ["vision_ws", "vision_kv"],
          "calls": [{{
            "op": "run_vit",
            "args": [{{ "state": "vision_ws" }}, {{ "state": "vision_kv" }}, {{ "buf": "cap_kv" }}, {{ "buf": "out_report" }}]
          }}]
        }},
        "encode_vision_graph": {{
          "graph": true,
          "transient_vmm_states": ["vision_ws", "vision_kv"],
          "calls": [{{
            "op": "run_vit",
            "args": [{{ "state": "vision_ws" }}, {{ "state": "vision_kv" }}, {{ "buf": "cap_kv" }}, {{ "buf": "out_report" }}]
          }}]
        }},
        "encode_vision_fail": {{
          "graph": false,
          "transient_vmm_states": ["vision_ws", "vision_kv"],
          "calls": [
            {{ "op": "run_vit",  "args": [{{ "state": "vision_ws" }}, {{ "state": "vision_kv" }}, {{ "buf": "cap_kv" }}, {{ "buf": "out_report" }}] }},
            {{ "op": "fail_cpu", "args": [{{ "buf": "dummy_mb" }}] }}
          ]
        }}
      }}
    }}"#
    );

    let m = Manifest::from_json_str(&manifest_json).expect("parse transient VMM manifest");
    let verified = verify(&m, None).expect("verify transient VMM manifest");
    verify_artifacts(&verified, Some(&dir), None).expect("verify artifacts");

    let mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("alloc transient VMM");
    let mut engine = Engine::init(verified, None, gpu as u32, &dir, Box::new(mgr)).expect("init engine");

    assert_eq!(engine.state_min_bytes("vision_ws"), Some(0));
    assert_eq!(engine.state_min_bytes("vision_kv"), Some(0));
    assert_eq!(
        engine.memory().state("vision_ws").unwrap().active_bytes,
        0,
        "transient BytePool vision_ws must start at 0 mapped bytes in Pass B"
    );
    assert_eq!(engine.memory().state("vision_kv").unwrap().active_bytes, 0);

    let read_u64 = |eng: &Engine, buf: &str, count: usize| -> Vec<u64> {
        let mut raw = vec![0u8; count * 8];
        eng.memory().copy_d2h(buf, &mut raw).expect("copy_d2h");
        raw.chunks_exact(8).map(|c| u64::from_ne_bytes(c.try_into().unwrap())).collect()
    };

    // 1. Eager run: borrows transient states -> kernel observes mapped VRAM & live `cap_kv` -> shrinks back to 0.
    engine.run_program("encode_vision_eager", &BTreeMap::new()).expect("eager transient run");
    let rep = read_u64(&engine, "out_report", 2);
    assert_eq!(rep[0], 0x1234_5678);
    assert!(rep[1] >= 2 * 1024 * 1024, "kernel must observe grown state_capacity >= 2 MiB, got {}", rep[1]);
    assert_eq!(engine.memory().state("vision_ws").unwrap().active_bytes, 0, "vision_ws must reclaim to 0");
    assert_eq!(engine.memory().state("vision_kv").unwrap().active_bytes, 0, "vision_kv must reclaim to 0");
    assert_eq!(engine.memory().vram_vmm_active_bytes(), 0);
    assert_eq!(read_u64(&engine, "cap_kv", 1)[0], 0, "cap_kv must re-sync back to 0 post-reclaim");

    // 2. CUDA Graph capture + cached replay (2 runs): VA-invariant grow/shrink works across graph replays.
    for run in 0..2 {
        engine.run_program("encode_vision_graph", &BTreeMap::new()).expect("graph transient run");
        let rep = read_u64(&engine, "out_report", 2);
        assert_eq!(rep[0], 0x1234_5678, "graph run {run} output mismatch");
        assert!(rep[1] >= 2 * 1024 * 1024, "graph run {run} state_capacity mismatch");
        assert_eq!(engine.memory().state("vision_ws").unwrap().active_bytes, 0);
        assert_eq!(engine.memory().state("vision_kv").unwrap().active_bytes, 0);
        assert_eq!(read_u64(&engine, "cap_kv", 1)[0], 0);
    }
    assert_eq!(engine.stats().graph_captures, 1);
    assert_eq!(engine.stats().graph_launches, 2);

    // 3. Pre-active keep-and-reclaim: if caller already grew `vision_kv` to 2 MiB, keep during exec and shrink to 0 after.
    let pre_active = engine.set_state_active_bytes("vision_kv", 2 * 1024 * 1024).expect("pre-grow vision_kv");
    assert!(pre_active >= 2 * 1024 * 1024);
    engine.run_program("encode_vision_eager", &BTreeMap::new()).expect("pre-active run");
    assert_eq!(engine.memory().state("vision_kv").unwrap().active_bytes, 0);
    assert_eq!(engine.memory().state("vision_ws").unwrap().active_bytes, 0);

    // 4. Error path: program errors after borrowing -> RAII reclaim MUST still shrink both states back to 0!
    let err = engine.run_program("encode_vision_fail", &BTreeMap::new()).expect_err("must propagate cpu error");
    assert!(err.to_string().contains("-7"), "unexpected error: {err}");
    assert_eq!(engine.memory().state("vision_ws").unwrap().active_bytes, 0, "vision_ws must reclaim to 0 on error");
    assert_eq!(engine.memory().state("vision_kv").unwrap().active_bytes, 0, "vision_kv must reclaim to 0 on error");
    assert_eq!(engine.memory().vram_vmm_active_bytes(), 0);
    assert_eq!(read_u64(&engine, "cap_kv", 1)[0], 0, "cap_kv must re-sync to 0 on error");
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn transient_byte_pool_skips_pass_b_and_borrows_from_expert_cache_via_ledger() {
    let gpu = test_gpu_index();
    let dir = std::env::temp_dir().join(format!("kaze_edge_transient_expert_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());

    let cu_src = r#"
#include <stdint.h>
extern "C" __global__ void observe_transient_borrow(
    uint32_t* vision_ws,
    const uint64_t* cap_expert,
    const uint64_t* cap_vision,
    uint64_t* out_report
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        vision_ws[0] = 0xCAFE0001u;
        out_report[0] = (uint64_t)vision_ws[0];
        out_report[1] = cap_expert[0];
        out_report[2] = cap_vision[0];
    }
}
"#;
    let (_, cubin_sha) = compile_cubin(gpu, &dir, "transient_exp_k", cu_src);

    let manifest_json = format!(
        r#"{{
      "schema_version": "edge-1",
      "model": "test-transient-expert-borrow",
      "arenas": {{
        "vram":    {{ "tier": "vram_static" }},
        "elastic": {{ "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0 }}
      }},
      "states": {{
        "expert_cache": {{
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 2097152,
          "max_bytes": 12582912
        }},
        "vision_ws": {{
          "arena": "elastic",
          "kind": "byte_pool",
          "min_bytes": 0,
          "max_bytes": 4194304
        }}
      }},
      "buffers": {{
        "cap_expert": {{ "arena": "vram", "dtype": "u64", "shape": [1], "kind": "input", "fill": "state_capacity", "domain": {{ "capacity_of": "expert_cache" }} }},
        "cap_vision": {{ "arena": "vram", "dtype": "u64", "shape": [1], "kind": "input", "fill": "state_capacity", "domain": {{ "capacity_of": "vision_ws" }} }},
        "out_report": {{ "arena": "vram", "dtype": "u64", "shape": [3], "kind": "output" }}
      }},
      "modules": {{
        "g": {{ "target": "cubin", "source": "transient_exp_k.cubin", "sha256": "{cubin_sha}" }}
      }},
      "ops": {{
        "run_vit": {{
          "params": ["inout state@elastic", "in buffer<u64>@vram", "in buffer<u64>@vram", "out buffer<u64>@vram"],
          "impl": {{ "launches": [{{ "module": "g", "entry": "observe_transient_borrow", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
        }}
      }},
      "programs": {{
        "encode_vision": {{
          "role": "encode_vision",
          "graph": false,
          "transient_vmm_states": ["vision_ws"],
          "calls": [{{
            "op": "run_vit",
            "args": [{{ "state": "vision_ws" }}, {{ "buf": "cap_expert" }}, {{ "buf": "cap_vision" }}, {{ "buf": "out_report" }}]
          }}]
        }}
      }}
    }}"#
    );

    let m = Manifest::from_json_str(&manifest_json).expect("parse manifest");
    let verified = verify(&m, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&dir), None).expect("verify artifacts");

    let mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        Some(12 * 1024 * 1024),
        PinMode::PinAfterFill,
    )
    .expect("allocate");
    let mut engine = Engine::init(verified, None, gpu as u32, &dir, Box::new(mgr)).expect("init engine");

    // Pass B MUST skip transient `vision_ws` (0 mapped bytes) and give full 12 MiB to `expert_cache`.
    assert_eq!(engine.memory().state("expert_cache").unwrap().active_bytes, 12 * 1024 * 1024);
    assert_eq!(engine.memory().state("vision_ws").unwrap().active_bytes, 0);

    // Simulate tight VRAM (0 free slack): ElasticVmmLedger MUST shrink `expert_cache` (12 -> 8 MiB)
    // BEFORE growing `vision_ws` (0 -> 4 MiB), update both `state_capacity` scalars, and restore
    // `expert_cache` back to 12 MiB (and `vision_ws` to 0) on completion!
    engine.set_transient_vmm_free_headroom_override(Some(0));
    engine.run_program("encode_vision", &BTreeMap::new()).expect("tight-VRAM transient borrow");

    let read_u64 = |eng: &Engine, buf: &str, count: usize| -> Vec<u64> {
        let mut raw = vec![0u8; count * 8];
        eng.memory().copy_d2h(buf, &mut raw).expect("copy_d2h");
        raw.chunks_exact(8).map(|c| u64::from_ne_bytes(c.try_into().unwrap())).collect()
    };
    let rep = read_u64(&engine, "out_report", 3);
    assert_eq!(rep[0], 0xCAFE_0001);
    assert_eq!(rep[1], 8 * 1024 * 1024, "kernel must see expert_cache shrunk from 12 MiB -> 8 MiB during borrow");
    assert_eq!(rep[2], 4 * 1024 * 1024, "kernel must see vision_ws grown to 4 MiB during borrow");
    assert_eq!(engine.memory().state("vision_ws").unwrap().active_bytes, 0, "vision_ws must reclaim to 0");
    assert_eq!(
        engine.memory().state("expert_cache").unwrap().active_bytes,
        12 * 1024 * 1024,
        "expert_cache must re-grow back to 12 MiB after reclaim"
    );
    assert_eq!(read_u64(&engine, "cap_expert", 1)[0], 12 * 1024 * 1024);
    assert_eq!(read_u64(&engine, "cap_vision", 1)[0], 0);
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn module_arch_sources_selects_native_sm_and_falls_back() {
    let gpu = test_gpu_index();
    let dir = std::env::temp_dir().join(format!("kaze_edge_arch_sources_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());

    let arch = detect_cuda_arch(gpu);
    let fb_src = r#"
#include <stdint.h>
extern "C" __global__ void arch_tag(uint32_t* out) {
    if (threadIdx.x == 0) out[0] = 0x11112222u;
}
"#;
    let native_src = r#"
#include <stdint.h>
extern "C" __global__ void arch_tag(uint32_t* out) {
    if (threadIdx.x == 0) out[0] = 0xAAAABBBBu;
}
"#;
    let (_, fb_sha) = compile_cubin(gpu, &dir, "fallback", fb_src);
    let (_, native_sha) = compile_cubin(gpu, &dir, "native", native_src);

    let manifest_json = format!(
        r#"{{
      "schema_version": "edge-1",
      "model": "test-arch-sources",
      "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
      "buffers": {{ "out": {{ "arena": "vram", "dtype": "u32", "shape": [1], "kind": "output" }} }},
      "modules": {{
        "m": {{
          "target": "cubin",
          "source": "fallback.cubin",
          "sha256": "{fb_sha}",
          "arch_sources": {{
            "{arch}": {{ "source": "native.cubin", "sha256": "{native_sha}" }}
          }}
        }}
      }},
      "ops": {{
        "tag_op": {{
          "params": ["out buffer<u32>@vram"],
          "impl": {{ "launches": [{{ "module": "m", "entry": "arch_tag", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
        }}
      }},
      "programs": {{
        "p": {{ "calls": [{{ "op": "tag_op", "args": [{{ "buf": "out" }}] }}] }}
      }}
    }}"#
    );
    let m = Manifest::from_json_str(&manifest_json).expect("parse arch_sources manifest");
    let verified = verify(&m, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&dir), None).expect("verify artifacts");

    // Verify unmatched arch cleanly falls back to primary `fallback.cubin`.
    {
        let ctx = std::sync::Arc::new(CudaContext::retain(gpu as u32).expect("retain ctx"));
        let reg_fb = ModuleRegistry::load_and_verify_for_arch(ctx, &verified, &dir, Some("sm_999"))
            .expect("load fallback cubin");
        assert!(
            reg_fb.cubins["m"].path.ends_with("fallback.cubin"),
            "unmatched arch must load fallback.cubin, got {}",
            reg_fb.cubins["m"].path.display()
        );
    }

    // Verify Engine automatically selects `arch_sources[ctx.arch_sm()]` -> `native.cubin`.
    let mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("alloc arch_sources");
    let mut engine = Engine::init(verified, None, gpu as u32, &dir, Box::new(mgr)).expect("init engine");
    engine.run_program("p", &BTreeMap::new()).expect("run arch_sources program");
    let mut out = [0u8; 4];
    engine.memory().copy_d2h("out", &mut out).expect("read out");
    assert_eq!(u32::from_ne_bytes(out), 0xAAAA_BBBB, "Engine must execute native arch_sources cubin");
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn engine_reset_state_slot_copy_state_pages_and_sub_byte_scratch() {
    let gpu = test_gpu_index();
    let dir = std::env::temp_dir().join(format!("kaze_edge_slot_pages_subbyte_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());

    let cu_src = r#"
#include <stdint.h>
extern "C" __global__ void touch_fp4_scratch(
    uint8_t* scratch_fp4,
    uint8_t* scratch_i4,
    uint8_t* recurrent_st,
    uint8_t* kv_st,
    uint32_t* out
) {
    (void)recurrent_st;
    (void)kv_st;
    if (threadIdx.x == 0) {
        scratch_fp4[0] = 0x5Au;
        scratch_fp4[127] = 0xA5u;
        scratch_i4[255] = 0x3Cu;
        out[0] = ((uint32_t)scratch_fp4[0] << 16)
               | ((uint32_t)scratch_fp4[127] << 8)
               | (uint32_t)scratch_i4[255];
    }
}
"#;
    let (_, cubin_sha) = compile_cubin(gpu, &dir, "subbyte_k", cu_src);

    let manifest_json = format!(
        r#"{{
      "schema_version": "edge-1",
      "model": "test-slot-pages-subbyte",
      "arenas": {{
        "vram":    {{ "tier": "vram_static" }},
        "elastic": {{ "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0 }}
      }},
      "states": {{
        "recurrent": {{
          "arena": "vram",
          "kind": "per_seq",
          "bytes_per_seq": 4096,
          "initial_seqs": 3,
          "max_seqs": 4
        }},
        "kv": {{
          "arena": "elastic",
          "kind": "paged_tokens",
          "bytes_per_token": 64,
          "page_tokens": 16,
          "min_pages": 0,
          "initial_pages": 8,
          "max_pages": 16
        }}
      }},
      "buffers": {{
        "out": {{ "arena": "vram", "dtype": "u32", "shape": [1], "kind": "output" }}
      }},
      "modules": {{
        "g": {{ "target": "cubin", "source": "subbyte_k.cubin", "sha256": "{cubin_sha}" }}
      }},
      "ops": {{
        "fp4_op": {{
          "params": ["inout state@vram", "inout state@elastic", "out buffer<u32>@vram"],
          "scratch": {{
            "q_fp4": {{ "arena": "vram", "dtype": "fp4e2m1", "shape": [256] }},
            "q_i4":  {{ "arena": "vram", "dtype": "i4",      "shape": [16, 32] }}
          }},
          "impl": {{
            "launches": [{{
              "module": "g",
              "entry": "touch_fp4_scratch",
              "params": ["inout buffer<fp4e2m1>@vram", "inout buffer<i4>@vram", "inout state@vram", "inout state@elastic", "out buffer<u32>@vram"],
              "args": [{{ "scratch": "q_fp4" }}, {{ "scratch": "q_i4" }}, {{ "param": 0 }}, {{ "param": 1 }}, {{ "param": 2 }}],
              "grid": [1, 1, 1],
              "block": [32, 1, 1]
            }}]
          }}
        }}
      }},
      "programs": {{
        "p": {{ "calls": [{{ "op": "fp4_op", "args": [{{ "state": "recurrent" }}, {{ "state": "kv" }}, {{ "buf": "out" }}] }}] }}
      }}
    }}"#
    );
    let m = Manifest::from_json_str(&manifest_json).expect("parse manifest");
    let verified = verify(&m, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&dir), None).expect("verify artifacts");

    let mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("alloc");
    let mut engine = Engine::init(verified, None, gpu as u32, &dir, Box::new(mgr)).expect("init engine");

    // 1. Device & min-bytes metadata queries.
    assert_eq!(engine.buffer_device("out"), Some(0));
    assert_eq!(engine.state_device("recurrent"), Some(0));
    assert_eq!(engine.state_device("kv"), Some(0));
    assert_eq!(engine.state_min_bytes("kv"), Some(0));

    // 2. Sub-byte op scratch execution (`fp4e2m1` [256] -> 128 B rounded to >= 256 B; `i4` [16, 32] -> 256 B).
    engine.run_program("p", &BTreeMap::new()).expect("run sub-byte scratch op");
    let mut out = [0u8; 4];
    engine.memory().copy_d2h("out", &mut out).expect("read out");
    assert_eq!(u32::from_ne_bytes(out), 0x005A_A53C);

    // 3. Per-slot reset on `PerSeq` state (`recurrent`, 4096 B/slot): zero slot 1 only, leave slots 0 & 2 intact.
    let slot_bytes = 4096usize;
    let mut init_rec = vec![0u8; 3 * slot_bytes];
    init_rec[0..slot_bytes].fill(0x11);
    init_rec[slot_bytes..2 * slot_bytes].fill(0x22);
    init_rec[2 * slot_bytes..3 * slot_bytes].fill(0x33);
    engine.memory_mut().copy_state_h2d("recurrent", &init_rec).expect("seed recurrent");

    engine.reset_state_slot("recurrent", 1).expect("reset slot 1");

    let mut back_rec = vec![0xFFu8; 3 * slot_bytes];
    engine.memory().copy_state_d2h("recurrent", &mut back_rec).expect("read recurrent");
    assert!(back_rec[0..slot_bytes].iter().all(|&b| b == 0x11), "slot 0 must stay intact");
    assert!(back_rec[slot_bytes..2 * slot_bytes].iter().all(|&b| b == 0x00), "slot 1 must be zeroed");
    assert!(back_rec[2 * slot_bytes..3 * slot_bytes].iter().all(|&b| b == 0x33), "slot 2 must stay intact");

    // 4. Discontiguous multi-page transfer on `PagedTokens` state (`kv`, 1024 B/page).
    let page_bytes = 1024usize;
    let mut page_in = vec![0u8; 3 * page_bytes];
    page_in[0..page_bytes].fill(0xA5);
    page_in[page_bytes..2 * page_bytes].fill(0xB6);
    page_in[2 * page_bytes..3 * page_bytes].fill(0xC7);
    engine.copy_state_pages_h2d("kv", &[5, 1, 6], &page_in).expect("copy_state_pages_h2d");

    let mut page_out = vec![0u8; 3 * page_bytes];
    engine.copy_state_pages_d2h("kv", &[6, 5, 1], &mut page_out).expect("copy_state_pages_d2h reordered");
    assert!(page_out[0..page_bytes].iter().all(|&b| b == 0xC7), "page 6 mismatch");
    assert!(page_out[page_bytes..2 * page_bytes].iter().all(|&b| b == 0xA5), "page 5 mismatch");
    assert!(page_out[2 * page_bytes..3 * page_bytes].iter().all(|&b| b == 0xB6), "page 1 mismatch");

    let mut untouched = vec![0xFFu8; 2 * page_bytes];
    engine.copy_state_pages_d2h("kv", &[0, 2], &mut untouched).expect("read untouched pages");
    assert!(untouched.iter().all(|&b| b == 0x00), "unwritten pages 0 and 2 must remain zero");

    // 5. On-GPU D2D page CoW/compaction (`copy_state_pages_d2d`) and slot compaction
    //    (`copy_state_slices_d2d`), plus fail-closed overlap / OOB checks through `Engine`.
    engine.copy_state_pages_d2d("kv", &[(5, 3), (6, 4), (1, 1)]).expect("engine copy_state_pages_d2d");
    let mut d2d_pages = vec![0u8; 4 * page_bytes];
    engine.copy_state_pages_d2h("kv", &[3, 4, 0, 2], &mut d2d_pages).expect("read D2D compacted pages");
    assert!(d2d_pages[0..page_bytes].iter().all(|&b| b == 0xA5), "D2D page 5 -> 3 mismatch");
    assert!(d2d_pages[page_bytes..2 * page_bytes].iter().all(|&b| b == 0xC7), "D2D page 6 -> 4 mismatch");
    assert!(d2d_pages[2 * page_bytes..4 * page_bytes].iter().all(|&b| b == 0x00), "untouched pages mutated");

    engine
        .copy_state_slices_d2d("recurrent", &[((2 * slot_bytes) as u64, slot_bytes as u64, slot_bytes as u64)])
        .expect("engine copy_state_slices_d2d");
    engine.reset_state_slot("recurrent", 2).expect("reset old slot 2 after D2D compaction");
    let mut rec_compacted = vec![0xFFu8; 3 * slot_bytes];
    engine.memory().copy_state_d2h("recurrent", &mut rec_compacted).expect("read compacted recurrent");
    assert!(rec_compacted[0..slot_bytes].iter().all(|&b| b == 0x11), "slot 0 untouched");
    assert!(rec_compacted[slot_bytes..2 * slot_bytes].iter().all(|&b| b == 0x33), "slot 2 -> 1 mismatch");
    assert!(rec_compacted[2 * slot_bytes..3 * slot_bytes].iter().all(|&b| b == 0x00), "old slot 2 reset");

    // Fail-closed checks through `Engine`.
    assert!(engine.copy_state_slices_d2d("recurrent", &[(0, 64, 128)]).is_err(), "overlapping D2D slice must fail");
    assert!(engine.copy_state_pages_d2d("kv", &[(9999, 0)]).is_err(), "OOB D2D page must fail");
    assert!(engine.copy_state_pages_d2d("recurrent", &[(0, 1)]).is_err(), "wrong state kind must fail");
}
