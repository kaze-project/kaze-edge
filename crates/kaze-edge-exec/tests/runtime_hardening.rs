//! First-principles runtime hardening GPU integration tests for `kaze-edge-exec`.
//!
//! Covers live GPU + CPU + DMA + cuBLASLt + VMM + `compute-sanitizer` verification of:
//! cubin launch parameter validation, op-private scratch initialization, bucket/partial
//! graph node updates, derive VRAM reclamation, async fill staging, `MADV_DONTNEED` resets,
//! worker concurrency/telemetry/cancellation, unpinned DMA rejection, and cuBLASLt prewarm isolation.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use kaze_edge_exec::cuda_driver::{
    CudaDriver, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
};
use kaze_edge_exec::{sha256_hex, Engine, EngineOptions};
use kaze_edge_manifest::{verify, verify_artifacts, Manifest};
use kaze_edge_mem::{read_proc_mem_status, MemConfig, MemoryManager, PinMode};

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
    assert!(status.success(), "gcc failed for {name}");
    let sha = sha256_hex(&std::fs::read(&so_path).expect("read .so"));
    (so_path, sha)
}

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn cubin_params_scratch_bucket_and_partial_update_node() {
    let gpu = test_gpu_index();
    let work_dir = std::env::temp_dir().join(format!("kaze_edge_cubin_params_update_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).expect("mkdir");
    let _guard = TempDirGuard(work_dir.clone());

    let cuda_src = r#"
#include <stdint.h>

// Reads zero-initialized op-private VRAM scratch on a non-blocking stream and writes a 64-bit arg.
extern "C" __global__ void write_u64_and_check_scratch(
    uint64_t* __restrict__ out,
    uint32_t* __restrict__ scratch,
    uint64_t val64)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t non_zero = 0u;
        for (int i = 0; i < 64; ++i) {
            if (scratch[i] != 0u) non_zero += 1u;
            scratch[i] = (uint32_t)(i + 1);
        }
        out[0] = val64;
        out[1] = (uint64_t)non_zero;
    }
}

extern "C" __global__ void write_u64_pair(
    uint64_t* __restrict__ out,
    uint64_t val64)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[2] = val64;
    }
}

extern "C" __global__ void record_update_val(
    uint32_t* __restrict__ out,
    uint32_t slot,
    uint32_t v)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[slot] = v;
        out[slot + 2] = gridDim.x;
    }
}
"#;
    let (_, cubin_sha) = compile_cubin(gpu, &work_dir, "params_update", cuda_src);

    let manifest_str = format!(
        r#"{{
        "schema_version": "edge-1",
        "model": "test-cubin-params-update",
        "vars": {{
            "tokens": {{ "max": 8, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 8] }},
            "ctx_a":  {{ "max": 4096, "graph_mode": "update_node", "buckets": [1024, 2048, 4096] }},
            "ctx_b":  {{ "max": 4096, "graph_mode": "update_node", "buckets": [1024, 2048, 4096] }}
        }},
        "arenas": {{
            "vram":    {{ "tier": "vram_static" }},
            "mailbox": {{ "tier": "host_mapped", "coherent": true }}
        }},
        "buffers": {{
            "out64":   {{ "arena": "vram",    "dtype": "u64", "shape": [4], "kind": "output" }},
            "out_upd": {{ "arena": "vram",    "dtype": "u32", "shape": [4], "kind": "output" }},
            "mb.sig":  {{ "arena": "mailbox", "dtype": "u32", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }}
        }},
        "modules": {{
            "g": {{ "target": "cubin", "source": "params_update.cubin", "sha256": "{cubin_sha}" }}
        }},
        "ops": {{
            "op_args_some_params_none": {{
                "params": ["out buffer<u64>@vram", "u64"],
                "scratch": {{ "s": {{ "dtype": "u32", "shape": [64], "arena": "vram" }} }},
                "impl": {{
                    "launches": [{{
                        "module": "g",
                        "entry": "write_u64_and_check_scratch",
                        "params": ["out buffer<u64>@vram", "inout buffer<u32>@vram", "u64"],
                        "grid": [1, 1, 1],
                        "block": [32, 1, 1],
                        "args": [{{ "param": 0 }}, {{ "scratch": "s" }}, {{ "param": 1 }}]
                    }}]
                }}
            }},
            "op_args_none_params_some": {{
                "params": ["out buffer<u64>@vram", "u64"],
                "impl": {{
                    "launches": [{{
                        "module": "g",
                        "entry": "write_u64_pair",
                        "params": ["out buffer<u64>@vram", "u64"],
                        "grid": ["tokens", 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }},
            "op_update_mixed": {{
                "params": ["out buffer<u32>@vram", "out buffer<u32>@mailbox", "u32", "u32"],
                "impl": {{
                    "launches": [
                        {{
                            "module": "g",
                            "entry": "record_update_val",
                            "params": ["out buffer<u32>@vram", "u32", "u32"],
                            "grid": [{{ "ceil_div": ["ctx_a", 1024] }}, 1, 1],
                            "block": [32, 1, 1],
                            "args": [{{ "param": 0 }}, {{ "param": 2 }}, {{ "param": 3 }}]
                        }},
                        {{
                            "entry": "memop:write_u32",
                            "args": [{{ "param": 1 }}, {{ "u32": 77 }}]
                        }}
                    ]
                }}
            }},
            "op_update_b": {{
                "params": ["out buffer<u32>@vram", "u32", "u32"],
                "impl": {{
                    "launches": [{{
                        "module": "g",
                        "entry": "record_update_val",
                        "grid": [{{ "ceil_div": ["ctx_b", 1024] }}, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }}
        }},
        "programs": {{
            "step_prog": {{
                "graph": true,
                "calls": [
                    {{
                        "label": "check_args_and_scratch",
                        "op": "op_args_some_params_none",
                        "args": [{{ "buf": "out64" }}, {{ "u64": 4886718345 }}]
                    }},
                    {{
                        "label": "check_params_only",
                        "op": "op_args_none_params_some",
                        "args": [{{ "buf": "out64" }}, {{ "u64": 11472285441 }}]
                    }},
                    {{
                        "label": "upd_a_mixed",
                        "op": "op_update_mixed",
                        "update_on": ["ctx_a"],
                        "args": [{{ "buf": "out_upd" }}, {{ "buf": "mb.sig" }}, {{ "u32": 0 }}, {{ "var": "ctx_a" }}]
                    }},
                    {{
                        "label": "upd_b",
                        "op": "op_update_b",
                        "update_on": ["ctx_b"],
                        "args": [{{ "buf": "out_upd" }}, {{ "u32": 1 }}, {{ "var": "ctx_b" }}]
                    }}
                ]
            }}
        }}
    }}"#
    );

    let manifest = Manifest::from_json_str(&manifest_str).expect("parse manifest");
    let verified = verify(&manifest, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&work_dir), None).expect("verify artifacts");

    let mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("allocate");
    let mut engine = Engine::init(verified, None, gpu as u32, &work_dir, Box::new(mgr)).expect("init engine");

    // Unsnapped bucket var (`tokens = 3` not in `[1, 8]`) MUST fail closed on `graph: true`.
    let mut bad_vars = BTreeMap::new();
    bad_vars.insert("tokens".to_string(), 3);
    bad_vars.insert("ctx_a".to_string(), 1024);
    bad_vars.insert("ctx_b".to_string(), 1024);
    let err = engine.run_program("step_prog", &bad_vars).expect_err("unsnapped bucket var must fail closed");
    assert!(err.to_string().contains("tokens"), "unexpected error: {err}");
    assert_eq!(engine.stats().graph_captures, 0);

    // Step 1: initial capture with ctx_a=1024, ctx_b=1024.
    let mut vars = BTreeMap::new();
    vars.insert("tokens".to_string(), 1);
    vars.insert("ctx_a".to_string(), 1024);
    vars.insert("ctx_b".to_string(), 1024);
    engine.run_program("step_prog", &vars).expect("step 1 capture & run");
    assert_eq!(engine.stats().graph_captures, 1);
    assert_eq!(engine.stats().node_updates, 0);

    let mut out64_bytes = [0u8; 32];
    engine.memory().copy_d2h("out64", &mut out64_bytes).expect("read out64");
    let out64: Vec<u64> = out64_bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(out64[0], 4_886_718_345u64, "64-bit arg (ml.args: Some) mismatch");
    assert_eq!(out64[1], 0u64, "op-private VRAM scratch must be zero-initialized before non-blocking launch");
    assert_eq!(out64[2], 11_472_285_441u64, "64-bit arg (ml.args: None, ml.params: Some) mismatch");

    let mut sig_bytes = [0u8; 4];
    engine.memory().copy_d2h("mb.sig", &mut sig_bytes).expect("read mb.sig");
    assert_eq!(u32::from_le_bytes(sig_bytes), 77, "static memop inside update_on must execute");

    // Step 2: change ONLY ctx_a (1024 -> 2048). Must update ONLY node A (`node_updates`: 0 -> 1, NOT 2)!
    vars.insert("ctx_a".to_string(), 2048);
    engine.run_program("step_prog", &vars).expect("step 2 update ctx_a only");
    assert_eq!(engine.stats().graph_captures, 1);
    assert_eq!(engine.stats().node_updates, 1, "must update ONLY nodes declaring changed var ctx_a");

    let mut upd_bytes = [0u8; 16];
    engine.memory().copy_d2h("out_upd", &mut upd_bytes).expect("read out_upd");
    let upd: Vec<u32> = upd_bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(upd, vec![2048, 1024, 2, 1]);

    // Step 3: change ONLY ctx_b (1024 -> 4096). Must update ONLY node B (`node_updates`: 1 -> 2)!
    vars.insert("ctx_b".to_string(), 4096);
    engine.run_program("step_prog", &vars).expect("step 3 update ctx_b only");
    assert_eq!(engine.stats().node_updates, 2, "must update ONLY nodes declaring changed var ctx_b");

    engine.memory().copy_d2h("out_upd", &mut upd_bytes).expect("read out_upd");
    let upd: Vec<u32> = upd_bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(upd, vec![2048, 4096, 2, 4]);
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn derive_reclaim_async_fills_offset_read_and_dontneed_reset() {
    let gpu = test_gpu_index();
    let work_dir = std::env::temp_dir().join(format!("kaze_edge_derive_async_reset_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).expect("mkdir");
    let _guard = TempDirGuard(work_dir.clone());

    let cuda_src = r#"
#include <stdint.h>
extern "C" __global__ void add_policy(
    const uint32_t* __restrict__ inp,
    const uint32_t* __restrict__ policy,
    const uint64_t* __restrict__ cap,
    uint32_t* __restrict__ out)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = inp[0] + policy[0];
        out[1] = policy[1];
        out[2] = (uint32_t)(cap[0] & 0xFFFFFFFFULL);
        out[3] = inp[1];
    }
}
"#;
    let (_, cubin_sha) = compile_cubin(gpu, &work_dir, "async_fills", cuda_src);
    let cpu_noop_src = r#"
#include <stdint.h>
uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
int32_t noop_touch(const uint8_t* args, uint32_t sz, const void* ctx) { (void)args; (void)sz; (void)ctx; return 0; }
"#;
    let (_, noop_so_sha) = compile_cpu_so(&work_dir, "cpu_noop", cpu_noop_src);

    let manifest_str = format!(
        r#"{{
        "schema_version": "edge-1",
        "model": "test-derive-async-reset",
        "arenas": {{
            "vram":       {{ "tier": "vram_static" }},
            "elastic":    {{ "tier": "vram_vmm", "chunk_mib": 2 }},
            "ram_unpin":  {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "none" }}
        }},
        "states": {{
            "expert_cache": {{ "arena": "elastic", "kind": "byte_pool", "min_bytes": 2097152, "max_bytes": 8388608, "shrink_tail_first": true }}
        }},
        "buffers": {{
            "src.big":        {{ "arena": "vram",      "dtype": "u8",  "shape": [16777216], "kind": "source", "bind": ["src.big"] }},
            "wt.out":         {{ "arena": "vram",      "dtype": "u8",  "shape": [4096],     "kind": "weight" }},
            "inp":            {{ "arena": "vram",      "dtype": "u32", "shape": [2],        "kind": "input" }},
            "offload_policy": {{ "arena": "vram",      "dtype": "u32", "shape": [2],        "kind": "input", "fill": "offload_policy" }},
            "cache_cap":      {{ "arena": "vram",      "dtype": "u64", "shape": [1],        "kind": "input", "fill": "state_capacity", "domain": {{ "capacity_of": "expert_cache" }} }},
            "out":            {{ "arena": "vram",      "dtype": "u32", "shape": [4],        "kind": "output" }},
            "big_unpinned":   {{ "arena": "ram_unpin", "dtype": "u8",  "shape": [67108864], "kind": "workspace" }}
        }},
        "modules": {{
            "g": {{ "target": "cubin",    "source": "async_fills.cubin", "sha256": "{cubin_sha}" }},
            "c": {{ "target": "cpu_cabi", "source": "cpu_noop.so",       "sha256": "{noop_so_sha}" }}
        }},
        "ops": {{
            "derive_copy": {{
                "params": ["in buffer<u8>@vram", "out buffer<u8>@vram", "u64"],
                "impl": {{ "launches": [{{ "entry": "extern:dma_gather_2d" }}] }}
            }},
            "step_op": {{
                "params": ["in buffer<u32>@vram", "in buffer<u32>@vram", "in buffer<u64>@vram", "out buffer<u32>@vram"],
                "impl": {{
                    "launches": [{{
                        "module": "g",
                        "entry": "add_policy",
                        "grid": [1, 1, 1],
                        "block": [32, 1, 1]
                    }}]
                }}
            }},
            "touch_unpin": {{
                "params": ["inout buffer<u8>@ram_unpin"],
                "impl": {{ "launches": [{{ "module": "c", "entry": "noop_touch" }}] }}
            }}
        }},
        "programs": {{
            "derive_p": {{
                "derive": true,
                "calls": [{{ "op": "derive_copy", "args": [{{ "buf": "src.big" }}, {{ "buf": "wt.out" }}, {{ "u64": 4096 }}] }}]
            }},
            "step_p": {{
                "graph": true,
                "calls": [{{
                    "op": "step_op",
                    "args": [{{ "buf": "inp" }}, {{ "buf": "offload_policy" }}, {{ "buf": "cache_cap" }}, {{ "buf": "out" }}]
                }}]
            }},
            "noop_cpu": {{
                "graph": false,
                "calls": [{{ "op": "touch_unpin", "args": [{{ "buf": "big_unpinned" }}] }}]
            }}
        }}
    }}"#
    );

    let manifest = Manifest::from_json_str(&manifest_str).expect("parse manifest");
    let verified = verify(&manifest, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&work_dir), None).expect("verify artifacts");

    let mut mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("allocate");
    let pat: Vec<u8> = (0..4096usize).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    // Write into first 4 KiB of src.big via copy_to_buffer_offset or full pattern (only 4 KiB copied).
    let mut big_src = vec![0u8; 4096];
    big_src.copy_from_slice(&pat);
    mgr.copy_to_buffer("src.big", &big_src).expect("populate src.big head");

    let mut engine = Engine::init(verified, None, gpu as u32, &work_dir, Box::new(mgr)).expect("init engine");

    // `run_derive_programs` frees `src.big` and invokes `reclaim_free_vram_for_byte_pools()`.
    let ran = engine.run_derive_programs(false).expect("run derive");
    assert_eq!(ran, 1);
    assert!(engine.memory().buffer("src.big").is_none(), "Source buffer must be released");
    let vmm_map = engine.memory().query_vmm_active_bytes();
    assert!(vmm_map.get("expert_cache").copied().unwrap_or(0) >= 2 * 1024 * 1024);

    // `tier_bytes_breakdown` reports non-zero `vram_static` & `vram_vmm`.
    let breakdown = engine.memory().tier_bytes_breakdown();
    assert!(breakdown.vram_static > 0);
    assert!(breakdown.vram_vmm >= 2 * 1024 * 1024);

    // `copy_state_slice_h2d` / `copy_state_slice_d2h` + `copy_d2h_offset` round-trip.
    let slice_pat: Vec<u8> = (0..512usize).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
    engine.memory_mut().copy_state_slice_h2d("expert_cache", 4096, &slice_pat).expect("state slice h2d");
    let mut slice_back = vec![0u8; 512];
    engine.memory().copy_state_slice_d2h("expert_cache", 4096, &mut slice_back).expect("state slice d2h");
    assert_eq!(slice_back, slice_pat);

    let mut wt_off = vec![0u8; 256];
    engine.memory().copy_d2h_offset("wt.out", 1024, &mut wt_off).expect("copy_d2h_offset");
    assert_eq!(wt_off, pat[1024..1280]);

    // Async fill staging + dirty-tracked `offload_policy` across steady-state graph replays.
    engine.set_offload_policy(12345, 7);
    for step in 1..=5u32 {
        let pair = [step * 10, step * 100];
        let mut raw = [0u8; 8];
        raw[0..4].copy_from_slice(&pair[0].to_le_bytes());
        raw[4..8].copy_from_slice(&pair[1].to_le_bytes());
        engine.stage_fills_async(&[("inp", &raw)]).expect("stage_fills_async");
        engine.run_program("step_p", &BTreeMap::new()).expect("run step_p");

        let mut out_raw = [0u8; 16];
        engine.memory().copy_d2h("out", &mut out_raw).expect("read out");
        let out: Vec<u32> = out_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(out[0], step * 10 + 12345);
        assert_eq!(out[1], 7);
        assert_eq!(out[2], engine.memory().state("expert_cache").unwrap().active_bytes as u32);
        assert_eq!(out[3], step * 100);
        assert!(engine.last_telemetry().step_wall_ms > 0.0);
    }
    assert_eq!(engine.stats().graph_captures, 1);
    let (vmm_mib, rss_mib) = engine.sample_memory_telemetry();
    assert!(vmm_mib >= 2.0 && rss_mib > 0.0);

    // `reset_sequence_state` uses `zero_buffer` (`MADV_DONTNEED`) on 64 MiB `pin_strategy: "none"` buffer
    // — zeros touched head page WITHOUT faulting the untouched 64 MiB into VmRSS!
    let big_addr = engine.memory().buffer("big_unpinned").expect("big_unpinned");
    let big_ptr = big_addr.host_ptr.expect("host_ptr");
    // Touch ONLY the first 4 KiB page.
    // SAFETY: `big_ptr` owns 64 MiB writable host bytes and GPU is idle.
    unsafe {
        std::ptr::write_bytes(big_ptr, 0xAB, 4096);
    }
    let rss_before = read_proc_mem_status().rss_bytes;
    engine.reset_sequence_state(true).expect("reset_sequence_state");
    let rss_after = read_proc_mem_status().rss_bytes;
    let rss_growth = rss_after.saturating_sub(rss_before);
    assert!(
        rss_growth < 16 * 1024 * 1024,
        "MADV_DONTNEED reset must NOT fault 64 MiB untouched pages into RSS (growth={} MiB)",
        rss_growth / (1024 * 1024)
    );
    // SAFETY: `big_ptr` owns 64 MiB readable host bytes and GPU is synchronized.
    let head_zeroed = unsafe { std::slice::from_raw_parts(big_ptr, 4096).iter().all(|&b| b == 0) };
    assert!(head_zeroed, "touched head page must read back as zero after reset");
}

#[test]
#[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
fn workers_telemetry_and_prewarm_isolation() {
    let gpu = test_gpu_index();
    let work_dir = std::env::temp_dir().join(format!("kaze_edge_workers_prewarm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).expect("mkdir");
    let _guard = TempDirGuard(work_dir.clone());

    let cuda_src = r#"
#include <stdint.h>

extern "C" __global__ void copy_u32_buf(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void trig_one_cpu(
    uint64_t* __restrict__ mb_done,
    uint64_t* __restrict__ mb_ready,
    uint64_t ready_val)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        mb_done[0] = 0ULL;
        __threadfence_system();
        mb_ready[0] = ready_val;
    }
}

extern "C" __global__ void trig_one_dma(
    uint64_t* __restrict__ mb_plan,
    uint32_t* __restrict__ mb_done,
    uint32_t* __restrict__ mb_ready)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        mb_done[0] = 0u;
        mb_plan[0] = 1ULL;
        mb_plan[1] = 0ULL;
        mb_plan[2] = 0ULL;
        mb_plan[3] = 1048576ULL;
        __threadfence_system();
        mb_ready[0] = 1u;
    }
}
"#;
    let (_, cubin_sha) = compile_cubin(gpu, &work_dir, "workers_prewarm", cuda_src);

    let cpu_src = r#"
#include <stdint.h>
#include <stddef.h>
#include <time.h>
#include "kaze_edge_cpu_abi.h"

struct ProbeArgs {
    uint32_t* out_info;
};

uint32_t kaze_edge_cpu_abi_version(void) {
    return KAZE_EDGE_CPU_ABI_VERSION;
}

int32_t cpu_sleep_and_probe(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx) {
    if (args_size < sizeof(struct ProbeArgs) || !ctx || !ctx->cancel_flag) return -1;
    const struct ProbeArgs* a = (const struct ProbeArgs*)args_pack;
    size_t scratch_sz = 0;
    void* sc = ctx->thread_scratch(ctx->pool_handle, 0u, &scratch_sz);
    if (!sc) return -2;
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 10000000L; // 10 ms sleep to verify `gpu_wait_ms` vs `gpu_active_ms`
    nanosleep(&ts, NULL);
    a->out_info[0] = ctx->num_workers;
    a->out_info[1] = (uint32_t)scratch_sz;
    a->out_info[2] = (uint32_t)(*ctx->cancel_flag);
    a->out_info[3] = (uint32_t)ctx->watch_value;
    return 0;
}

int32_t cpu_fast_probe(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx) {
    if (args_size < sizeof(struct ProbeArgs) || !ctx || !ctx->cancel_flag) return -1;
    const struct ProbeArgs* a = (const struct ProbeArgs*)args_pack;
    size_t scratch_sz = 0;
    void* sc = ctx->thread_scratch(ctx->pool_handle, 0u, &scratch_sz);
    if (!sc) return -2;
    a->out_info[0] = ctx->num_workers;
    a->out_info[1] = (uint32_t)scratch_sz;
    a->out_info[2] = (uint32_t)(*ctx->cancel_flag);
    a->out_info[3] = 0xCAFEu;
    return 0;
}
"#;
    let (_, so_sha) = compile_cpu_so(&work_dir, "cpu_probe", cpu_src);

    let manifest_str = format!(
        r#"{{
        "schema_version": "edge-1",
        "model": "test-workers-telemetry-prewarm",
        "calib": {{
            "CPU_WORKERS": {{ "dtype": "u32", "role": "cpu_workers", "default": 2, "min": 1, "max": 2 }}
        }},
        "arenas": {{
            "vram":    {{ "tier": "vram_static" }},
            "ram_pin": {{ "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "eager" }},
            "mailbox": {{ "tier": "host_mapped", "numa": "gpu_local", "coherent": true }}
        }},
        "buffers": {{
            "a_bf16":       {{ "arena": "vram",    "dtype": "bf16", "shape": [16, 16],  "kind": "input" }},
            "w_bf16":       {{ "arena": "vram",    "dtype": "bf16", "shape": [16, 16],  "kind": "input" }},
            "shared_ws":    {{ "arena": "vram",    "dtype": "bf16", "shape": [16, 16],  "kind": "workspace" }},
            "sentinel_out": {{ "arena": "vram",    "dtype": "bf16", "shape": [16, 16],  "kind": "output" }},
            "dma_src1":     {{ "arena": "ram_pin", "dtype": "u8",   "shape": [1048576], "kind": "input" }},
            "dma_src2":     {{ "arena": "ram_pin", "dtype": "u8",   "shape": [1048576], "kind": "input" }},
            "dma_dst1":     {{ "arena": "vram",    "dtype": "u8",   "shape": [1048576], "kind": "workspace" }},
            "dma_dst2":     {{ "arena": "vram",    "dtype": "u8",   "shape": [1048576], "kind": "workspace" }},
            "mb.c1_info":   {{ "arena": "mailbox", "dtype": "u32",  "shape": [4],       "kind": "output",    "align": 64 }},
            "mb.c2_info":   {{ "arena": "mailbox", "dtype": "u32",  "shape": [4],       "kind": "output",    "align": 64 }},
            "mb.dir_info":  {{ "arena": "mailbox", "dtype": "u32",  "shape": [4],       "kind": "output",    "align": 64 }},
            "mb.c1_ready":  {{ "arena": "mailbox", "dtype": "u64",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.c1_done":   {{ "arena": "mailbox", "dtype": "u64",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.c2_ready":  {{ "arena": "mailbox", "dtype": "u64",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.c2_done":   {{ "arena": "mailbox", "dtype": "u64",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.d1_plan":   {{ "arena": "mailbox", "dtype": "u64",  "shape": [8],       "kind": "workspace", "align": 64 }},
            "mb.d1_ready":  {{ "arena": "mailbox", "dtype": "u32",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.d1_done":   {{ "arena": "mailbox", "dtype": "u32",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.d2_plan":   {{ "arena": "mailbox", "dtype": "u64",  "shape": [8],       "kind": "workspace", "align": 64 }},
            "mb.d2_ready":  {{ "arena": "mailbox", "dtype": "u32",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
            "mb.d2_done":   {{ "arena": "mailbox", "dtype": "u32",  "shape": [1],       "kind": "workspace", "align": 64, "reset_before_exec": 0 }}
        }},
        "modules": {{
            "g": {{ "target": "cubin",    "source": "workers_prewarm.cubin", "sha256": "{cubin_sha}" }},
            "c": {{ "target": "cpu_cabi", "source": "cpu_probe.so",          "sha256": "{so_sha}" }}
        }},
        "ops": {{
            "copy_ws": {{
                "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32"],
                "impl": {{ "launches": [{{ "module": "g", "entry": "copy_u32_buf", "grid": [4, 1, 1], "block": [32, 1, 1] }}] }}
            }},
            "gemm_bf16": {{
                "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<bf16>@vram", "u64", "u64", "u64"],
                "impl": {{ "launches": [{{ "entry": "extern:cublaslt_bf16_tn" }}] }}
            }},
            "gemm_bf16_acc": {{
                "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "inout buffer<bf16>@vram", "u64", "u64", "u64"],
                "impl": {{ "launches": [{{ "entry": "extern:cublaslt_bf16_tn_acc" }}] }}
            }},
            "cpu_sleep": {{
                "params": ["out buffer<u32>@mailbox"],
                "impl": {{ "launches": [{{ "module": "c", "entry": "cpu_sleep_and_probe" }}] }}
            }},
            "cpu_fast": {{
                "params": ["out buffer<u32>@mailbox"],
                "impl": {{ "launches": [{{ "module": "c", "entry": "cpu_fast_probe" }}] }}
            }},
            "trig_cpu": {{
                "params": ["out buffer<u64>@mailbox", "out buffer<u64>@mailbox", "u64"],
                "impl": {{ "launches": [{{ "module": "g", "entry": "trig_one_cpu", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
            }},
            "trig_dma": {{
                "params": ["out buffer<u64>@mailbox", "out buffer<u32>@mailbox", "out buffer<u32>@mailbox"],
                "impl": {{ "launches": [{{ "module": "g", "entry": "trig_one_dma", "grid": [1, 1, 1], "block": [32, 1, 1] }}] }}
            }},
            "wait_u64": {{
                "params": ["in buffer<u64>@mailbox", "u64"],
                "impl": {{ "launches": [{{ "entry": "memop:wait_u64_ge" }}] }}
            }},
            "wait_u32": {{
                "params": ["in buffer<u32>@mailbox", "u32"],
                "impl": {{ "launches": [{{ "entry": "memop:wait_u32_ge" }}] }}
            }}
        }},
        "workers": {{
            "w_fixed": {{
                "device": "cpu",
                "numa": "gpu_local",
                "threads": 1,
                "watch":  {{ "buf": "mb.c1_ready", "mode": "nonzero_u64", "clear_on_ack": true }},
                "reads":  [],
                "writes": ["mb.c1_info"],
                "op":     "cpu_sleep",
                "args":   [{{ "buf": "mb.c1_info" }}],
                "signal": {{ "buf": "mb.c1_done", "mode": "store_release_u64", "value": 1 }}
            }},
            "w_scaled": {{
                "device": "cpu",
                "numa": "gpu_local",
                "threads": {{ "calib": "CPU_WORKERS" }},
                "watch":  {{ "buf": "mb.c2_ready", "mode": "nonzero_u64", "clear_on_ack": true }},
                "reads":  [],
                "writes": ["mb.c2_info"],
                "op":     "cpu_fast",
                "args":   [{{ "buf": "mb.c2_info" }}],
                "signal": {{ "buf": "mb.c2_done", "mode": "store_release_u64", "value": 1 }}
            }},
            "dma1": {{
                "device": "dma",
                "watch":  {{ "buf": "mb.d1_ready", "mode": "monotonic_u32" }},
                "reads":  ["dma_src1", "mb.d1_plan"],
                "writes": ["dma_dst1"],
                "op":     "extern:dma_gather_batch",
                "args":   [{{ "buf": "dma_src1" }}, {{ "buf": "dma_dst1" }}, {{ "buf": "mb.d1_plan" }}],
                "signal": {{ "buf": "mb.d1_done", "mode": "stream_write_u32", "value": "watch_seq" }}
            }},
            "dma2": {{
                "device": "dma",
                "watch":  {{ "buf": "mb.d2_ready", "mode": "monotonic_u32" }},
                "reads":  ["dma_src2", "mb.d2_plan"],
                "writes": ["dma_dst2"],
                "op":     "extern:dma_gather_batch",
                "args":   [{{ "buf": "dma_src2" }}, {{ "buf": "dma_dst2" }}, {{ "buf": "mb.d2_plan" }}],
                "signal": {{ "buf": "mb.d2_done", "mode": "stream_write_u32", "value": "watch_seq" }}
            }}
        }},
        "programs": {{
            "prog_workers": {{
                "graph": true,
                "active_workers": ["w_fixed", "w_scaled", "dma1", "dma2"],
                "calls": [
                    {{ "label": "pub_c2", "op": "trig_cpu", "triggers_worker": "w_scaled", "bypass_signals": ["mb.c2_done"], "args": [{{ "buf": "mb.c2_done" }}, {{ "buf": "mb.c2_ready" }}, {{ "u64": 2 }}] }},
                    {{ "label": "pub_d1", "op": "trig_dma", "triggers_worker": "dma1",     "bypass_signals": ["mb.d1_done"], "args": [{{ "buf": "mb.d1_plan" }}, {{ "buf": "mb.d1_done" }}, {{ "buf": "mb.d1_ready" }}] }},
                    {{ "label": "pub_d2", "op": "trig_dma", "triggers_worker": "dma2",     "bypass_signals": ["mb.d2_done"], "args": [{{ "buf": "mb.d2_plan" }}, {{ "buf": "mb.d2_done" }}, {{ "buf": "mb.d2_ready" }}] }},
                    {{ "label": "pub_c1", "op": "trig_cpu", "triggers_worker": "w_fixed",  "bypass_signals": ["mb.c1_done"], "args": [{{ "buf": "mb.c1_done" }}, {{ "buf": "mb.c1_ready" }}, {{ "u64": 1 }}] }},
                    {{ "label": "wait_c1", "op": "wait_u64", "args": [{{ "buf": "mb.c1_done" }}, {{ "u64": 1 }}] }},
                    {{ "label": "wait_c2", "op": "wait_u64", "args": [{{ "buf": "mb.c2_done" }}, {{ "u64": 1 }}] }},
                    {{ "label": "wait_d1", "op": "wait_u32", "args": [{{ "buf": "mb.d1_done" }}, {{ "u32": 1 }}] }},
                    {{ "label": "wait_d2", "op": "wait_u32", "args": [{{ "buf": "mb.d2_done" }}, {{ "u32": 1 }}] }}
                ]
            }},
            "prog_direct_cpu": {{
                "graph": false,
                "calls": [{{ "op": "cpu_fast", "args": [{{ "buf": "mb.dir_info" }}] }}]
            }},
            "prog_cublas_prewarm": {{
                "graph": false,
                "calls": [
                    {{ "op": "copy_ws", "args": [{{ "buf": "shared_ws" }}, {{ "buf": "sentinel_out" }}, {{ "u32": 128 }}] }},
                    {{ "op": "gemm_bf16", "args": [{{ "buf": "a_bf16" }}, {{ "buf": "w_bf16" }}, {{ "buf": "shared_ws" }}, {{ "u64": 16 }}, {{ "u64": 16 }}, {{ "u64": 16 }}] }},
                    {{ "op": "gemm_bf16_acc", "args": [{{ "buf": "a_bf16" }}, {{ "buf": "w_bf16" }}, {{ "buf": "shared_ws" }}, {{ "u64": 16 }}, {{ "u64": 16 }}, {{ "u64": 16 }}] }}
                ]
            }}
        }}
    }}"#
    );

    let manifest = Manifest::from_json_str(&manifest_str).expect("parse manifest");
    let verified = verify(&manifest, None).expect("verify manifest");
    verify_artifacts(&verified, Some(&work_dir), None).expect("verify artifacts");

    let mut mgr = MemoryManager::allocate_with_pin_mode(
        gpu,
        &verified,
        MemConfig::default(),
        &BTreeMap::new(),
        None,
        PinMode::PinAfterFill,
    )
    .expect("allocate");
    mgr.pin_all_host_pinned().expect("pin host_pinned");

    // Populate GEMM inputs (all 1.0 bf16 -> 16x16 matmul = 16.0; + acc = 32.0) and sentinel in shared_ws.
    let ones_bf16: Vec<u8> = (0..(16 * 16)).flat_map(|_| f32_to_bf16(1.0).to_le_bytes()).collect();
    let sentinel_bf16: Vec<u8> = (0..(16 * 16)).flat_map(|i| ((0xA500u16) ^ (i as u16)).to_le_bytes()).collect();
    mgr.copy_to_buffer("a_bf16", &ones_bf16).expect("write a_bf16");
    mgr.copy_to_buffer("w_bf16", &ones_bf16).expect("write w_bf16");
    mgr.copy_to_buffer("shared_ws", &sentinel_bf16).expect("write sentinel");

    // Pass `cpu_threads_override=64` (must clamp to `calib.max=2` AND keep `w_fixed=1`)
    // and custom `cpu_scratch_bytes=96 KiB`.
    let opts =
        EngineOptions { cpu_threads_override: Some(64), cpu_scratch_bytes: Some(96 * 1024), ..Default::default() };
    let mut engine =
        Engine::init_with_options(verified, None, gpu as u32, &work_dir, Box::new(mgr), opts).expect("init engine");
    assert_eq!(
        engine.resolved_calib.get("CPU_WORKERS").and_then(|c| c.as_u64()),
        Some(2),
        "cpu_threads_override=64 must clamp strictly to calib.max=2"
    );

    // 1. Run `prog_workers` with `set_profile_gpu_waits(true)`!
    engine.set_profile_gpu_waits(true);
    engine.run_program("prog_workers", &BTreeMap::new()).expect("run prog_workers with wait profiling");
    let tel = engine.last_telemetry().clone();
    assert!(
        tel.gpu_wait_ms >= 5.0,
        "gpu_wait_ms must capture the ~10ms CPU worker sleep, got {:.3} ms (wall={:.3} ms)",
        tel.gpu_wait_ms,
        tel.gpu_stream_wall_ms
    );
    assert!(
        tel.gpu_active_ms < tel.gpu_stream_wall_ms,
        "gpu_active_ms ({:.3}) must be strictly less than gpu_stream_wall_ms ({:.3})",
        tel.gpu_active_ms,
        tel.gpu_stream_wall_ms
    );
    assert_eq!(tel.pcie_bytes, 2 * 1_048_576);
    assert!(tel.pcie_transfer_ms > 0.0 && tel.pcie_transfer_ms <= tel.pcie_transfer_sum_ms);
    let expected_gbps = (tel.pcie_bytes as f64) / (tel.pcie_transfer_ms * 1e6);
    assert!((tel.pcie_gbps - expected_gbps).abs() < 1e-6, "pcie_gbps must use max wall span");

    let mut c1_raw = [0u8; 16];
    let mut c2_raw = [0u8; 16];
    engine.memory().copy_d2h("mb.c1_info", &mut c1_raw).expect("read c1_info");
    engine.memory().copy_d2h("mb.c2_info", &mut c2_raw).expect("read c2_info");
    let c1: Vec<u32> = c1_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let c2: Vec<u32> = c2_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(c1[0], 1, "fixed wspec.threads=1 must NOT be overwritten by cpu_threads_override");
    assert_eq!(c2[0], 2, "CPU_WORKERS worker must clamp to calib.max=2");
    assert_eq!(c1[1], 96 * 1024, "custom cpu_scratch_bytes must propagate to thread_scratch");
    assert_eq!(c2[1], 96 * 1024);
    assert_eq!(c1[2], 0, "cancel_flag must read 0 during normal execution");
    assert_eq!(c2[2], 0);

    // 2. Direct `cpu_cabi` call records `cpu_worker_ms` & `cpu_dispatches == 1` + `cancel_flag`.
    engine.set_profile_gpu_waits(false);
    engine.run_program("prog_direct_cpu", &BTreeMap::new()).expect("run prog_direct_cpu");
    let dir_tel = engine.last_telemetry().clone();
    assert_eq!(dir_tel.cpu_dispatches, 1, "direct cpu_cabi call must increment cpu_dispatches");
    assert!(dir_tel.cpu_worker_ms > 0.0, "direct cpu_cabi call must record cpu_worker_ms");
    let mut dir_raw = [0u8; 16];
    engine.memory().copy_d2h("mb.dir_info", &mut dir_raw).expect("read dir_info");
    let dir_info: Vec<u32> = dir_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(dir_info[0], 2);
    assert_eq!(dir_info[1], 96 * 1024);
    assert_eq!(dir_info[2], 0);
    assert_eq!(dir_info[3], 0xCAFE);

    // Verify `request_cancel` / `reset_cancel` toggles shared `cancel_flag` observed by CPU op.
    engine.request_cancel();
    engine.run_program("prog_direct_cpu", &BTreeMap::new()).expect("run direct cpu with cancel=1");
    engine.memory().copy_d2h("mb.dir_info", &mut dir_raw).expect("read dir_info");
    let dir_cancel: Vec<u32> = dir_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(dir_cancel[2], 1, "request_cancel() must propagate to KazeCpuCtx::cancel_flag");
    engine.reset_cancel();

    // 3. `extern:dma_gather_2d` MUST fail closed at runtime if a `pin_after_fill` host buffer
    //    was never pinned (`dev_ptr == 0`).
    {
        let unpin_manifest_str = r#"{
            "schema_version": "edge-1",
            "model": "test-unpinned-dma",
            "arenas": {
                "vram": { "tier": "vram_static" },
                "ram":  { "tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" }
            },
            "buffers": {
                "h_src": { "arena": "ram",  "dtype": "u8", "shape": [4096], "kind": "weight", "bind": ["h_src.w"] },
                "v_dst": { "arena": "vram", "dtype": "u8", "shape": [4096], "kind": "output" }
            },
            "modules": {},
            "ops": {
                "dma2d": {
                    "params": ["in buffer<u8>@ram", "out buffer<u8>@vram", "u64"],
                    "impl": { "launches": [{ "entry": "extern:dma_gather_2d" }] }
                }
            },
            "programs": {
                "p": { "graph": false, "calls": [{ "op": "dma2d", "args": [{ "buf": "h_src" }, { "buf": "v_dst" }, { "u64": 4096 }] }] }
            }
        }"#;
        let um = Manifest::from_json_str(unpin_manifest_str).expect("parse unpinned-dma manifest");
        let uv = verify(&um, None).expect("verify unpinned-dma manifest");
        // Deliberately do NOT call `pin_all_host_pinned()` so `h_src.dev_ptr == 0`!
        let umgr = MemoryManager::allocate_with_pin_mode(
            gpu,
            &uv,
            MemConfig::default(),
            &BTreeMap::new(),
            None,
            PinMode::PinAfterFill,
        )
        .expect("alloc unpinned-dma");
        let mut ueng = Engine::init(uv, None, gpu as u32, &work_dir, Box::new(umgr)).expect("init unpinned-dma");
        assert_eq!(ueng.memory().buffer("h_src").unwrap().dev_ptr, 0, "precondition: h_src must be unpinned");
        let err = ueng
            .run_program("p", &BTreeMap::new())
            .expect_err("extern:dma_gather_2d must reject unpinned host buffer (dev_ptr == 0)");
        assert!(err.to_string().contains("dev_ptr == 0"), "unexpected error: {err}");
    }

    // 4. First-time `prog_cublas_prewarm` MUST prewarm via `PrewarmScratchGuard` without
    //    clobbering live `shared_ws` sentinel before call 0 reads it, AND execute bf16_tn + bf16_tn_acc!
    engine.run_program("prog_cublas_prewarm", &BTreeMap::new()).expect("run prog_cublas_prewarm");
    let mut sent_back = vec![0u8; sentinel_bf16.len()];
    engine.memory().copy_d2h("sentinel_out", &mut sent_back).expect("read sentinel_out");
    assert_eq!(
        sent_back, sentinel_bf16,
        "prewarm_program_cuda_state MUST NOT clobber live Workspace buffer between programs"
    );
    let mut gemm_back = vec![0u8; 16 * 16 * 2];
    engine.memory().copy_d2h("shared_ws", &mut gemm_back).expect("read shared_ws");
    for (idx, chunk) in gemm_back.chunks_exact(2).enumerate() {
        let val = bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
        assert!((val - 32.0).abs() < 1e-2, "bf16_tn + bf16_tn_acc mismatch at {idx}: got {val}, expected 32.0");
    }

    // 5. Resident CPU worker op with != 1 launch or `when` guard must fail closed at Engine::init.
    for (label, launches_json) in [
        (
            "two_launches",
            r#"[{ "module": "c", "entry": "cpu_fast_probe" }, { "module": "c", "entry": "cpu_fast_probe" }]"#,
        ),
        (
            "with_when",
            r#"[{ "module": "c", "entry": "cpu_fast_probe", "when": { "var": "tok", "min": 1, "max": 1 } }]"#,
        ),
    ] {
        let bad_manifest_str = format!(
            r#"{{
            "schema_version": "edge-1",
            "model": "test-bad-cpu-worker-{label}",
            "vars": {{ "tok": {{ "max": 2, "graph_mode": "dynamic" }} }},
            "arenas": {{ "mailbox": {{ "tier": "host_mapped", "coherent": true }} }},
            "buffers": {{
                "mb.info":  {{ "arena": "mailbox", "dtype": "u32", "shape": [4], "kind": "output",    "align": 64 }},
                "mb.ready": {{ "arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }},
                "mb.done":  {{ "arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }}
            }},
            "modules": {{ "c": {{ "target": "cpu_cabi", "source": "cpu_probe.so", "sha256": "{so_sha}" }} }},
            "ops": {{
                "bad_wop": {{
                    "params": ["out buffer<u32>@mailbox"],
                    "impl": {{ "launches": {launches_json} }}
                }}
            }},
            "workers": {{
                "w": {{
                    "device": "cpu",
                    "watch":  {{ "buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": true }},
                    "reads":  [],
                    "writes": ["mb.info"],
                    "op":     "bad_wop",
                    "args":   [{{ "buf": "mb.info" }}],
                    "signal": {{ "buf": "mb.done", "mode": "store_release_u64", "value": 1 }}
                }}
            }},
            "programs": {{
                "p": {{ "active_workers": ["w"], "calls": [] }}
            }}
        }}"#
        );
        let bad_m = Manifest::from_json_str(&bad_manifest_str).expect("parse bad cpu worker manifest");
        // If static verifier doesn't reject it, Engine::init MUST fail closed.
        if let Ok(bad_v) = verify(&bad_m, None) {
            let bad_mgr = MemoryManager::allocate_with_pin_mode(
                gpu,
                &bad_v,
                MemConfig::default(),
                &BTreeMap::new(),
                None,
                PinMode::PinAfterFill,
            )
            .expect("alloc bad cpu worker");
            assert!(
                Engine::init(bad_v, None, gpu as u32, &work_dir, Box::new(bad_mgr)).is_err(),
                "cpu worker ({label}) must fail closed"
            );
        }
    }
}
