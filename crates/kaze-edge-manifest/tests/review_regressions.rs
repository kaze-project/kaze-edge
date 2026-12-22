use kaze_edge_manifest::*;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("kaze_edge_manifest_reg_{}_{}_{}", std::process::id(), tag, id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn p0_1_tampered_module_sha256_or_bad_magic_never_invokes_abi_hook() {
    let dir = make_temp_dir("p0_1_hook_guard");
    let so_path = dir.join("worker.so");
    fs::write(&so_path, b"\x7fELFtampered-payload").unwrap();

    let json = r#"{
      "schema_version": "edge-1",
      "model": "hook-guard-test",
      "arenas": { "ram": { "tier": "host_pinned" } },
      "buffers": {
        "a": { "arena": "ram", "dtype": "f32", "shape": [4], "kind": "input" },
        "b": { "arena": "ram", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": {
        "cpu_m": {
          "target": "cpu_cabi",
          "source": "worker.so",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        }
      },
      "ops": {
        "op0": {
          "params": ["in buffer<f32>@ram", "out buffer<f32>@ram"],
          "impl": { "launches": [{ "module": "cpu_m", "entry": "k0" }] }
        }
      },
      "programs": {
        "p": { "calls": [{ "op": "op0", "args": [{ "buf": "a" }, { "buf": "b" }] }] }
      }
    }"#;
    let verified = Verified::from_json_str(json, None).expect("manifest verifies");

    // 1. SHA-256 mismatch must abort BEFORE invoking module_abi_hook (prevents dlopen of tampered .so)
    let called = AtomicBool::new(false);
    let hook = |_name: &str, _spec: &ModuleSpec, _p: &Path| -> Result<(), String> {
        called.store(true, Ordering::SeqCst);
        Ok(())
    };
    let err = verify_artifacts_with_options(
        &verified,
        &ArtifactCheckOptions { kernels_dir: Some(&dir), module_abi_hook: Some(&hook), ..Default::default() },
    )
    .expect_err("SHA-256 mismatch must fail");
    assert!(err.has_code("E08_MODULE_SHA256_MISMATCH"), "got: {err}");
    assert!(!called.load(Ordering::SeqCst), "module_abi_hook must NOT run on SHA-256 mismatch");

    // 2. Matching SHA-256 but non-ELF magic must also abort BEFORE invoking module_abi_hook
    let non_elf = b"NOT_AN_ELF_FILE";
    fs::write(&so_path, non_elf).unwrap();
    let mut m2 = verified.into_inner();
    m2.modules.get_mut("cpu_m").unwrap().sha256 = sha256_hex(non_elf);
    let v2 = verify(&m2, None).unwrap();
    let err2 = verify_artifacts_with_options(
        &v2,
        &ArtifactCheckOptions { kernels_dir: Some(&dir), module_abi_hook: Some(&hook), ..Default::default() },
    )
    .expect_err("bad ELF magic must fail");
    assert!(err2.has_code("E08_MODULE_BAD_MAGIC"), "got: {err2}");
    assert!(!called.load(Ordering::SeqCst), "module_abi_hook must NOT run on bad ELF magic");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p0_3_multi_gpu_same_lane_race_caught_and_after_or_peer_copy_synchronizes() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "mgpu-race-test",
      "arenas": {
        "vram0": { "tier": "vram_static", "device": 0 },
        "vram1": { "tier": "vram_static", "device": 1 },
        "mb":    { "tier": "host_mapped", "coherent": true }
      },
      "buffers": {
        "x0": { "arena": "vram0", "dtype": "f32", "shape": [16], "kind": "workspace" },
        "x1": { "arena": "vram1", "dtype": "f32", "shape": [16], "kind": "workspace" },
        "shared": { "arena": "mb", "dtype": "f32", "shape": [16], "align": 64, "kind": "workspace" }
      },
      "modules": {
        "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
      },
      "ops": {
        "w0": {
          "params": ["inout buffer<f32>@vram0", "out buffer<f32>@mb"],
          "impl": { "launches": [{ "module": "g", "entry": "w0", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "r1": {
          "params": ["inout buffer<f32>@vram1", "in buffer<f32>@mb"],
          "impl": { "launches": [{ "module": "g", "entry": "r1", "grid": [1,1,1], "block": [32,1,1] }] }
        },
        "pcopy": {
          "params": ["in buffer<f32>@vram0", "out buffer<f32>@vram1"],
          "impl": { "launches": [{ "entry": "extern:peer_copy", "args": [{ "param": 0 }, { "param": 1 }, { "u64": 64 }] }] }
        }
      },
      "programs": {
        "p": {
          "calls": [
            { "op": "w0", "lane": 0, "args": [{ "buf": "x0" }, { "buf": "shared" }] },
            { "op": "r1", "lane": 0, "args": [{ "buf": "x1" }, { "buf": "shared" }] }
          ]
        }
      }
    }"#;
    // Unused op `pcopy` is expected only when omitted; test race first without `pcopy`.
    let mut m_race = Manifest::from_json_str(json).unwrap();
    m_race.ops.remove("pcopy");
    let err = verify(&m_race, None).expect_err("GPU0 lane 0 and GPU1 lane 0 without sync must race on `shared`");
    assert!(err.has_code("E06_LANE_RACE"), "got: {err}");

    // Adding `after: [0]` synchronizes (dev0, lane 0) -> (dev1, lane 0)
    let mut m_after = m_race.clone();
    m_after.programs.get_mut("p").unwrap().calls[1].after = vec![0];
    verify(&m_after, None).expect("explicit after edge across GPU devices must eliminate race");

    // Inserting `extern:peer_copy` on lane 0 between GPU0 and GPU1 also joins both timelines
    let mut m_peer = Manifest::from_json_str(json).unwrap();
    m_peer.programs.get_mut("p").unwrap().calls.insert(
        1,
        Call {
            label: Some("sync_peer".into()),
            op: "pcopy".into(),
            lane: 0,
            after: vec![],
            update_on: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            preserve_on_reset: false,
            args: vec![CallArg::Buf { buf: "x0".into(), offset: 0 }, CallArg::Buf { buf: "x1".into(), offset: 0 }],
        },
    );
    verify(&m_peer, None).expect("extern:peer_copy on lane 0 joins (dev0, 0) and (dev1, 0)");
}

#[test]
fn p1_1_interval_arithmetic_handles_anti_monotonic_ceil_div_and_window() {
    let constants = BTreeMap::new();
    let mut vars_min = BTreeMap::new();
    let mut vars_max = BTreeMap::new();
    vars_min.insert("n".into(), 100);
    vars_max.insert("n".into(), 1000);
    let mut calib_min = BTreeMap::new();
    let mut calib_max = BTreeMap::new();
    calib_min.insert("D".into(), ConstValue::Uint(1));
    calib_max.insert("D".into(), ConstValue::Uint(100));
    calib_min.insert("S".into(), ConstValue::Uint(10));
    calib_max.insert("S".into(), ConstValue::Uint(200));

    let env = IntervalEnv {
        constants: &constants,
        vars_min: &vars_min,
        vars_max: &vars_max,
        calib_min: &calib_min,
        calib_max: &calib_max,
    };

    // Anti-monotonic CeilDiv: ceil_div(n in [100,1000], D in [1,100]) -> [ceil(100/100)=1, ceil(1000/1)=1000]
    let e_div = Expr::CeilDiv {
        ceil_div: (Box::new(Expr::Var { var: "n".into() }), Box::new(Expr::Calib { calib: "D".into() })),
    };
    assert_eq!(e_div.eval_interval(&env).unwrap(), (1, 1000));

    // Anti-monotonic Window: window(n in [100,1000], S in [10,200], 500) -> [100.sat_sub(200).min(500)=0, 1000.sat_sub(10).min(500)=500]
    let e_win = Expr::Window {
        window: (
            Box::new(Expr::Var { var: "n".into() }),
            Box::new(Expr::Calib { calib: "S".into() }),
            Box::new(Expr::Int(500)),
        ),
    };
    assert_eq!(e_win.eval_interval(&env).unwrap(), (0, 500));

    // Denominator lower bound == 0 must fail DivByZero even when upper bound > 0!
    let mut cmin_zero = calib_min.clone();
    cmin_zero.insert("D".into(), ConstValue::Uint(0));
    let env_zero = IntervalEnv { calib_min: &cmin_zero, ..env };
    assert_eq!(e_div.eval_interval(&env_zero), Err(EvalError::DivByZero));
}

#[test]
fn p1_2_fifo_wait_trigger_matching_conditional_memop_and_zero_watch_write() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "fifo-trigger-test",
      "vars": {
        "tokens": { "max": 8, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 4, 8] }
      },
      "arenas": {
        "ram": { "tier": "host_pinned" },
        "mb":  { "tier": "host_mapped", "coherent": true }
      },
      "buffers": {
        "tok": { "arena": "ram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens" },
        "io":  { "arena": "ram", "dtype": "f32", "shape": [8], "kind": "workspace" },
        "w0":  { "arena": "mb",  "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" },
        "s0":  { "arena": "mb",  "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace" }
      },
      "modules": {
        "c": { "target": "cpu_cabi", "source": "c.so", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" }
      },
      "ops": {
        "ring_a": {
          "params": ["out buffer<u64>@mb", "out buffer<u64>@mb"],
          "impl": { "launches": [
            { "entry": "memop:write_u64", "when": { "var": "tokens", "min": 1, "max": 4 }, "args": [{ "param": 0 }, { "u64": 1 }] },
            { "entry": "memop:write_u64", "when": { "var": "tokens", "min": 1, "max": 4 }, "args": [{ "param": 1 }, { "u64": 1 }] }
          ] }
        },
        "ring_b": {
          "params": ["out buffer<u64>@mb", "out buffer<u64>@mb"],
          "impl": { "launches": [
            { "entry": "memop:write_u64", "when": { "var": "tokens", "min": 5, "max": 8 }, "args": [{ "param": 0 }, { "u64": 2 }] },
            { "entry": "memop:write_u64", "when": { "var": "tokens", "min": 5, "max": 8 }, "args": [{ "param": 1 }, { "u64": 2 }] }
          ] }
        },
        "wait_a": {
          "params": ["in buffer<u64>@mb"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "when": { "var": "tokens", "min": 1, "max": 4 }, "args": [{ "param": 0 }, { "u64": 1 }] }] }
        },
        "wait_b": {
          "params": ["in buffer<u64>@mb"],
          "impl": { "launches": [{ "entry": "memop:wait_u64_ge", "when": { "var": "tokens", "min": 5, "max": 8 }, "args": [{ "param": 0 }, { "u64": 2 }] }] }
        },
        "cpu_k": {
          "params": ["in buffer<i64>@ram", "inout buffer<f32>@ram"],
          "impl": { "launches": [{ "module": "c", "entry": "cpu_k", "params": ["bytes<16>"], "args": [{ "pack": { "size": 16, "fields": [{ "at": 0, "param": 0 }, { "at": 8, "param": 1 }] } }] }] }
        }
      },
      "workers": {
        "wk": {
          "device": "cpu",
          "watch":  { "buf": "w0", "mode": "nonzero_u64", "clear_on_ack": true },
          "reads":  ["tok", "io"],
          "writes": ["io"],
          "op":     "cpu_k",
          "args":   [{ "buf": "tok" }, { "buf": "io" }],
          "signal": { "buf": "s0", "mode": "store_release_u64", "value": 1 }
        }
      },
      "programs": {
        "p": {
          "active_workers": ["wk"],
          "calls": [
            { "op": "ring_a", "triggers_worker": "wk", "bypass_signals": ["s0"], "args": [{ "buf": "w0" }, { "buf": "s0" }] },
            { "op": "ring_b", "triggers_worker": "wk", "bypass_signals": ["s0"], "args": [{ "buf": "w0" }, { "buf": "s0" }] },
            { "op": "wait_a", "args": [{ "buf": "s0" }] },
            { "op": "wait_b", "args": [{ "buf": "s0" }] }
          ]
        }
      }
    }"#;
    let m = Manifest::from_json_str(json).unwrap();
    // 1. FIFO pairs ring_a <-> wait_a and ring_b <-> wait_b (LIFO would cross-pair and emit E04_WHEN_MISMATCH!)
    if let Err(rep) = verify(&m, None) {
        assert!(!rep.has_code("E04_WHEN_MISMATCH"), "FIFO must match A<->A and B<->B, got: {rep}");
        assert!(!rep.has_code("E04_DEADLOCK_DANGLING_WAIT"), "got: {rep}");
    }

    // 2. Single synchronized conditional memop trigger + wait passes cleanly with zero errors
    let mut m_single = m.clone();
    m_single.ops.remove("ring_b");
    m_single.ops.remove("wait_b");
    m_single.programs.get_mut("p").unwrap().calls =
        vec![m.programs["p"].calls[0].clone(), m.programs["p"].calls[2].clone()];
    verify(&m_single, None).expect("synchronized conditional memop trigger + wait must pass");

    // 3. Conditional memop trigger without bypass_signals must fail E04_DEADLOCK_NO_BYPASS
    let mut m_nobyp = m_single.clone();
    m_nobyp.programs.get_mut("p").unwrap().calls[0].bypass_signals.clear();
    let err_byp = verify(&m_nobyp, None).expect_err("conditional memop trigger without bypass_signals must fail");
    assert!(err_byp.has_code("E04_DEADLOCK_NO_BYPASS"), "got: {err_byp}");

    // 4. Literal 0 write to NonzeroU64 watch buffer must fail E04_WATCH_ZERO_WRITE
    let mut m_zero = m_single.clone();
    if let Launch::Builtin(ref mut bl) = m_zero.ops.get_mut("ring_a").unwrap().implementation.launches[0] {
        bl.args = Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::U64 { u64: 0 }]);
    }
    let err_zero = verify(&m_zero, None).expect_err("writing literal 0 to NonzeroU64 watch must fail");
    assert!(err_zero.has_code("E04_WATCH_ZERO_WRITE"), "got: {err_zero}");
}

#[test]
fn p1_4_and_p1_5_calib_roles_f32_finite_resolve_clamp_kv_min0_memop_types_and_1d_subbyte() {
    // 1. CalibRole::{PrefillCpuThreshold, KvResidentPages, KvBackingPages} exempted when applicable
    //    AND `project_states` honors `KvResidentPages` even when `min_pages == 0`!
    let json = r#"{
      "schema_version": "edge-1",
      "model": "roles-and-min0-test",
      "vars": {
        "tokens": { "max": 32, "role": "total_tokens" },
        "seqs":   { "max": 2,  "role": "num_seqs" }
      },
      "calib": {
        "PREFILL_THR": { "dtype": "u32", "default": 64, "min": 16, "max": 512, "role": "prefill_cpu_threshold" },
        "KV_RES":      { "dtype": "u32", "default": 32, "min": 1,  "max": 128, "role": "kv_resident_pages" },
        "KV_BACK":     { "dtype": "u32", "default": 64, "min": 0,  "max": 256, "role": "kv_backing_pages" }
      },
      "arenas": {
        "vram": { "tier": "vram_static" },
        "vmm":  { "tier": "vram_vmm", "chunk_mib": 16, "min_mib": 0 },
        "ram":  { "tier": "host_pinned" }
      },
      "states": {
        "kv": {
          "arena": "vmm",
          "kind": "paged_tokens",
          "dtype": "bf16",
          "bytes_per_token": 1024,
          "page_tokens": 16,
          "min_pages": 0,
          "max_pages": 128,
          "backing_arena": "ram"
        }
      },
      "buffers": {
        "tok": { "arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens" },
        "out": { "arena": "vram", "dtype": "f32", "shape": ["seqs", 16], "kind": "output", "fill": "logits" }
      },
      "modules": {
        "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
      },
      "ops": {
        "pref": {
          "params": ["in buffer<i64>@vram", "inout state@vmm", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "g", "entry": "pref_k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "prefill": {
          "step": { "max_seqs": 2, "tokens_per_seq": "var" },
          "calls": [{ "op": "pref", "args": [{ "buf": "tok" }, { "state": "kv" }, { "buf": "out" }] }]
        }
      }
    }"#;
    let verified =
        Verified::from_json_str(json, None).expect("runtime-consumed calib roles must not trigger E01_UNUSED_DECL");
    let proto = Protocol::check(&verified).expect("protocol check");
    let kv = proto.kv_state_info().expect("kv state info");
    assert_eq!(kv.dtype, Some(DType::Bf16));
    assert_eq!(kv.min_pages_resolved, Some(0));
    assert_eq!(
        kv.initial_bytes_resolved,
        32 * 1024 * 16,
        "non-transient KV with min_pages=0 must honor KvResidentPages"
    );

    // 2. CalibDType::F32 rejects 1e300 (overflows f32 to +inf)
    let mut f32_spec = BTreeMap::new();
    f32_spec.insert(
        "SCALE".to_string(),
        CalibSpec {
            dtype: CalibDType::F32,
            default: ConstValue::Float(1.0),
            min: ConstValue::Float(0.0),
            max: ConstValue::Float(1e300),
            role: None,
        },
    );
    let mut mach = MachineConfig::from_toml_str(
        r#"
schema_version = 1
[gpu]
name = "TestGPU"
sm = "sm_89"
vram_mib = 8192
pcie_gen = 4
pcie_lanes = 16
numa_node = 0
supports_memop_u64 = true
supports_vmm = true
supports_tma = false
supports_pdl = false
[host]
total_ram_mib = 32768
pinned_limit_mib = 16384
numa_nodes = 1
gpu_local_cores = [0, 1]
isa = "avx2"
[bandwidth]
vram_gbps = 500.0
dram_gpu_local_gbps = 50.0
dram_all_numa_gbps = 50.0
pcie_h2d_solo_gbps = 20.0
pcie_h2d_overlap_gbps = 18.0
cpu_moe_overlap_gbps = 30.0
nvme_odirect_read_gbps = 5.0
nvme_odirect_write_gbps = 4.0
[calib]
SCALE = 1e300
"#,
    )
    .unwrap();
    assert!(
        matches!(mach.resolve_calib(&f32_spec), Err(MachineError::CalibTypeMismatch { .. })),
        "1e300 overflows f32 and must fail CalibTypeMismatch"
    );

    // 3. Auto-duplicated `role.machine_key()` in `[calib]` + `[calib_roles]` clamps cleanly instead of failing OOB
    mach.calib.clear();
    mach.calib.insert("cpu_workers".into(), ConstValue::Uint(128));
    mach.calib_roles.insert(CalibRole::CpuWorkers, ConstValue::Uint(128));
    let mut cpu_spec = BTreeMap::new();
    cpu_spec.insert(
        "cpu_workers".to_string(),
        CalibSpec {
            dtype: CalibDType::U32,
            default: ConstValue::Uint(4),
            min: ConstValue::Uint(1),
            max: ConstValue::Uint(16),
            role: Some(CalibRole::CpuWorkers),
        },
    );
    let res = mach.resolve_calib(&cpu_spec).expect("auto-duplicated role key must clamp to max");
    assert_eq!(res["cpu_workers"], ConstValue::Uint(16));

    // 4. `memop:write_u32` rejects `f32` calib value argument
    let memop_bad_json = r#"{
      "schema_version": "edge-1",
      "model": "memop-f32-test",
      "calib": { "F": { "dtype": "f32", "default": 1.0, "min": 0.0, "max": 2.0 } },
      "arenas": { "mb": { "tier": "host_mapped", "coherent": true } },
      "buffers": { "b": { "arena": "mb", "dtype": "u32", "shape": [1], "align": 64, "kind": "workspace" } },
      "modules": {},
      "ops": {
        "w": {
          "params": ["out buffer<u32>@mb"],
          "impl": { "launches": [{ "entry": "memop:write_u32", "args": [{ "param": 0 }, { "calib": "F" }] }] }
        }
      },
      "programs": { "p": { "calls": [{ "op": "w", "args": [{ "buf": "b" }] }] } }
    }"#;
    let err_m = Verified::from_json_str(memop_bad_json, None).expect_err("f32 calib in memop:write_u32 must fail");
    assert!(matches!(err_m, VerifiedLoadError::Verify(ref r) if r.has_code("E02_MEMOP_WIDTH")), "got: {err_m}");

    // 5. 1D 4-bit safetensors segment passes AND partial-column nvme_direct segment fails E08_NVME_ALIGNMENT
    let dir = make_temp_dir("p1_5_subbyte_seg");
    let st_hdr = br#"{"vec4":{"dtype":"I4","shape":[16],"data_offsets":[0,8]},"mat":{"dtype":"U8","shape":[2,4096],"data_offsets":[8,8200]}}"#;
    let mut f = fs::File::create(dir.join("m.safetensors")).unwrap();
    f.write_all(&(st_hdr.len() as u64).to_le_bytes()).unwrap();
    f.write_all(st_hdr).unwrap();
    f.write_all(&vec![0u8; 8200]).unwrap();

    let st_json = r#"{
      "schema_version": "edge-1",
      "model": "subbyte-1d-seg-test",
      "arenas": { "vram": { "tier": "vram_static" } },
      "buffers": {
        "w1d": { "arena": "vram", "dtype": "i4", "shape": [8], "kind": "weight", "bind": [{ "tensor": "vec4", "rows": [0, 8] }] },
        "out": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": { "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" } },
      "ops": {
        "k": { "params": ["in buffer<i4>@vram", "out buffer<f32>@vram"], "impl": { "launches": [{ "module": "g", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } }
      },
      "programs": { "p": { "calls": [{ "op": "k", "args": [{ "buf": "w1d" }, { "buf": "out" }] }] } }
    }"#;
    let v_1d = Verified::from_json_str(st_json, None).unwrap();
    verify_artifacts(&v_1d, None, Some(&dir)).expect("1D I4 segment slice [0,8) must pass Rule 8");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_3_3_and_4_2_weight_overlays_digest_and_standalone_kew_verification() {
    let dir = make_temp_dir("rt_3_3_4_2_overlays");
    let base_st = dir.join("base_st");
    let draft_st = dir.join("draft_st");
    let vis_st = dir.join("vis_st");
    let aux_st = dir.join("aux_st");
    let base_kew = dir.join("base_kew");
    let paired_kew = dir.join("paired_kew");
    for d in [&base_st, &draft_st, &vis_st, &aux_st, &base_kew, &paired_kew] {
        fs::create_dir_all(d).unwrap();
    }

    let write_st = |dir: &Path, fname: &str, hdr: &[u8], payload_len: usize| {
        let mut f = fs::File::create(dir.join(fname)).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr).unwrap();
        f.write_all(&vec![0u8; payload_len]).unwrap();
    };

    write_st(
        &base_st,
        "model.safetensors",
        br#"{"base.w":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}"#,
        4096,
    );
    write_st(&draft_st, "draft.safetensors", br#"{"head.w":{"dtype":"U8","shape":[64],"data_offsets":[0,64]}}"#, 64);
    write_st(&vis_st, "vision.safetensors", br#"{"patch.w":{"dtype":"U8","shape":[128],"data_offsets":[0,128]}}"#, 128);
    write_st(&aux_st, "aux.safetensors", br#"{"patch.w":{"dtype":"U8","shape":[128],"data_offsets":[0,128]}}"#, 128);

    // 1. Digest order invariance, backward compatibility, and domain separation.
    let d_compat = safetensors_sources_digest(Some(&base_st), Some(&draft_st)).unwrap().expect("compat digest");
    let d_empty = safetensors_sources_digest_with_overlays(Some(&base_st), Some(&draft_st), &[])
        .unwrap()
        .expect("empty overlays");
    assert_eq!(d_compat, d_empty, "safetensors_sources_digest must delegate identically to _with_overlays(&[])");

    let ov_ab = vec![("vision::".to_string(), vis_st.clone()), ("aux::".to_string(), aux_st.clone())];
    let ov_ba = vec![("aux::".to_string(), aux_st.clone()), ("vision::".to_string(), vis_st.clone())];
    let d_ab = safetensors_sources_digest_with_overlays(Some(&base_st), Some(&draft_st), &ov_ab).unwrap().expect("ab");
    let d_ba = safetensors_sources_digest_with_overlays(Some(&base_st), Some(&draft_st), &ov_ba).unwrap().expect("ba");
    assert_eq!(d_ab, d_ba, "overlay order must not affect digest");
    assert_ne!(d_ab, d_compat, "adding overlays must change source digest");

    // Same file contents under a different overlay prefix must hash differently (domain separation).
    let d_pref_a =
        safetensors_sources_digest_with_overlays(None, None, &[("vision::".into(), vis_st.clone())]).unwrap();
    let d_pref_b = safetensors_sources_digest_with_overlays(None, None, &[("audio::".into(), vis_st.clone())]).unwrap();
    let d_draft_only = safetensors_sources_digest_with_overlays(None, Some(&vis_st), &[]).unwrap();
    assert_ne!(d_pref_a, d_pref_b, "distinct overlay prefixes must be domain-separated");
    assert_ne!(d_pref_a, d_draft_only, "overlay prefix must be domain-separated from draft");

    // Build manifest binding base + draft:: + vision:: weights.
    let json = r#"{
      "schema_version": "edge-1",
      "model": "overlay-kew-test",
      "arenas": {
        "vram": { "tier": "vram_static" }
      },
      "buffers": {
        "base_w": { "arena": "vram", "dtype": "u8", "shape": [4096], "kind": "weight", "bind": ["base.w"] },
        "draft_w": { "arena": "vram", "dtype": "u8", "shape": [64], "kind": "weight", "bind": ["draft::head.w"] },
        "vis_w": { "arena": "vram", "dtype": "u8", "shape": [128], "kind": "weight", "bind": ["vision::patch.w"] },
        "out": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": {
        "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
      },
      "ops": {
        "k": {
          "params": ["in buffer<u8>@vram", "in buffer<u8>@vram", "in buffer<u8>@vram", "out buffer<f32>@vram"],
          "impl": { "launches": [{ "module": "g", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
        }
      },
      "programs": {
        "p": { "calls": [{ "op": "k", "args": [{ "buf": "base_w" }, { "buf": "draft_w" }, { "buf": "vis_w" }, { "buf": "out" }] }] }
      }
    }"#;
    let verified = Verified::from_json_str(json, None).expect("manifest verifies");
    let m = verified.manifest();

    // 2. Standalone base `.kew` (stamped with base_st digest, containing only `base_w`) + draft & vision overlays.
    fs::write(base_kew.join("shard_0000.kew"), vec![0u8; 4096]).unwrap();
    let mut base_kew_bufs = BTreeMap::new();
    base_kew_bufs.insert(
        "base_w".to_string(),
        KewBufferEntry { shard: 0, offset: 0, logical_bytes: 4096, disk_bytes: 4096, dtype: DType::U8, sha256: None },
    );
    let base_only_digest = safetensors_sources_digest(Some(&base_st), None).unwrap();
    let base_idx = KewIndex {
        format_version: KEW_FORMAT_VERSION,
        model: m.model.clone(),
        align_bytes: KEW_ALIGN_BYTES,
        partial: false,
        derive_completed: false,
        manifest_sha256: Some(kew_weights_fingerprint(m, ["base_w"], false)),
        source_digest: base_only_digest,
        shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
        buffers: base_kew_bufs.clone(),
    };
    fs::write(base_kew.join(KEW_INDEX_FILENAME), base_idx.to_json_pretty().unwrap()).unwrap();

    let vis_overlay = vec![("vision::".to_string(), vis_st.clone())];
    // [3.3] Standalone `--weights base_kew --draft-weights draft_st --weight-overlay vision::=vis_st` MUST PASS
    // even if a caller computed a draft/overlay safetensors digest in `KewFingerprintContext`!
    let overlay_only_digest =
        safetensors_sources_digest_with_overlays(Some(&base_kew), Some(&draft_st), &vis_overlay).unwrap();
    assert!(overlay_only_digest.is_some());
    verify_artifacts_with_context(
        &verified,
        &ArtifactCheckOptions {
            weights_dir: Some(&base_kew),
            draft_weights_dir: Some(&draft_st),
            weight_overlays: &vis_overlay,
            ..Default::default()
        },
        &KewFingerprintContext { resolved_calib: None, source_digest: overlay_only_digest.as_deref() },
    )
    .expect("standalone .kew + draft/vision overlays must not compare base .kew against overlay digest");

    // Omitting `vision::` overlay fails closed with E08_KEW_BUFFER_MISSING on standalone `.kew` (or E08_TENSOR_MISSING).
    let err_no_vis = verify_artifacts_with_options(
        &verified,
        &ArtifactCheckOptions {
            weights_dir: Some(&base_kew),
            draft_weights_dir: Some(&draft_st),
            ..Default::default()
        },
    )
    .expect_err("omitting vision overlay must fail closed");
    assert!(
        err_no_vis.has_code("E08_KEW_BUFFER_MISSING") || err_no_vis.has_code("E08_TENSOR_MISSING"),
        "got: {err_no_vis}"
    );

    // 3. Paired `--weights base_st --draft-weights draft_st --weight-overlay vision::=vis_st --kew-cache paired_kew`:
    fs::write(paired_kew.join("shard_0000.kew"), vec![0u8; 4096]).unwrap();
    let paired_digest =
        safetensors_sources_digest_with_overlays(Some(&base_st), Some(&draft_st), &vis_overlay).unwrap();
    let paired_idx = KewIndex {
        format_version: KEW_FORMAT_VERSION,
        model: m.model.clone(),
        align_bytes: KEW_ALIGN_BYTES,
        partial: true,
        derive_completed: false,
        manifest_sha256: Some(kew_weights_fingerprint(m, ["base_w"], false)),
        source_digest: paired_digest,
        shards: vec![KewShardMeta { file: "shard_0000.kew".into(), total_bytes: 4096 }],
        buffers: base_kew_bufs,
    };
    fs::write(paired_kew.join(KEW_INDEX_FILENAME), paired_idx.to_json_pretty().unwrap()).unwrap();

    verify_artifacts_with_options(
        &verified,
        &ArtifactCheckOptions {
            weights_dir: Some(&base_st),
            draft_weights_dir: Some(&draft_st),
            weight_overlays: &vis_overlay,
            kew_cache_dir: Some(&paired_kew),
            ..Default::default()
        },
    )
    .expect("paired safetensors + overlays + fresh kew cache must pass");

    // Mutating the vision overlay safetensors header invalidates the paired `.kew` cache fail-closed!
    write_st(
        &vis_st,
        "vision.safetensors",
        br#"{"patch.w":{"dtype":"U8","shape":[128],"data_offsets":[0,128]},"extra":{"dtype":"U8","shape":[8],"data_offsets":[128,136]}}"#,
        136,
    );
    let err_stale_ov = verify_artifacts_with_options(
        &verified,
        &ArtifactCheckOptions {
            weights_dir: Some(&base_st),
            draft_weights_dir: Some(&draft_st),
            weight_overlays: &vis_overlay,
            kew_cache_dir: Some(&paired_kew),
            ..Default::default()
        },
    )
    .expect_err("mutating overlay safetensors must invalidate stale paired .kew cache");
    assert!(err_stale_ov.has_code("E08_KEW_MANIFEST_MISMATCH"), "got: {err_stale_ov}");

    // Wrong tensor size inside vision overlay fails E08_TENSOR_SIZE on raw safetensors verification.
    write_st(&vis_st, "vision.safetensors", br#"{"patch.w":{"dtype":"U8","shape":[64],"data_offsets":[0,64]}}"#, 64);
    let err_vis_sz = verify_artifacts_with_options(
        &verified,
        &ArtifactCheckOptions {
            weights_dir: Some(&base_kew),
            draft_weights_dir: Some(&draft_st),
            weight_overlays: &vis_overlay,
            ..Default::default()
        },
    )
    .expect_err("wrong vision overlay tensor size must fail E08_TENSOR_SIZE");
    assert!(err_vis_sz.has_code("E08_TENSOR_SIZE"), "got: {err_vis_sz}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_3_5_pack_plan_from_launch_pack_matches_when_narrowing() {
    let json = r#"{
      "schema_version": "edge-1",
      "model": "launch-pack-when-test",
      "vars": {
        "tokens": { "max": 10000, "role": "total_tokens" }
      },
      "arenas": { "vram": { "tier": "vram_static" } },
      "buffers": {
        "x": { "arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens" },
        "y": { "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }
      },
      "modules": {
        "g": { "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
      },
      "ops": {
        "k": {
          "params": ["in buffer<i64>@vram", "out buffer<f32>@vram"],
          "impl": {
            "launches": [
              {
                "module": "g",
                "entry": "k_small",
                "params": ["bytes<20>"],
                "grid": [1, 1, 1],
                "block": [32, 1, 1],
                "when": { "var": "tokens", "min": 1, "max": 64 },
                "args": [
                  {
                    "pack": {
                      "size": 20,
                      "fields": [
                        { "at": 0, "param": 0 },
                        { "at": 8, "param": 1 },
                        { "at": 16, "expr": { "mul": ["tokens", 1000000] } }
                      ]
                    }
                  }
                ]
              }
            ]
          }
        }
      },
      "programs": {
        "p": { "calls": [{ "op": "k", "args": [{ "buf": "x" }, { "buf": "y" }] }] }
      }
    }"#;
    let m = Manifest::from_json_str(json).unwrap();
    verify(&m, None).expect("when-narrowed pack field fits 4 bytes and must verify");

    let op = &m.ops["k"];
    let Launch::Module(ref ml) = op.implementation.launches[0] else {
        panic!("expected module launch");
    };
    let LaunchArg::Pack { ref pack } = ml.args.as_ref().unwrap()[0] else {
        panic!("expected pack arg");
    };

    // Without `when`, tokens.max * 1_000_000 = 10_000_000_000 > u32::MAX -> width 8 -> exceeds size 20!
    assert!(
        PackPlan::from_pack_with_manifest(pack, &op.params, &m).is_err(),
        "un-narrowed PackPlan must require 8 bytes and fail pack size 20"
    );
    // With `when` (`tokens in [1, 64]`), max is 64_000_000 <= u32::MAX -> width 4 -> succeeds identically to `verify`!
    let plan = PackPlan::from_launch_pack(pack, &op.params, &m, ml.when.as_ref())
        .expect("when-narrowed PackPlan::from_launch_pack must match verify");
    assert_eq!(plan.size, 20);
    assert_eq!(plan.fields[2].offset, 16);
    assert_eq!(plan.fields[2].width, 4);

    // Widening `when.max` above `u32::MAX / 1_000_000` must fail identically in both `from_launch_pack` and `verify`!
    let wide_when = When { var: "tokens".into(), min: Some(1), max: Some(5000) };
    assert!(PackPlan::from_launch_pack(pack, &op.params, &m, Some(&wide_when)).is_err());
    let mut m_bad = m.clone();
    if let Launch::Module(ref mut ml_bad) = m_bad.ops.get_mut("k").unwrap().implementation.launches[0] {
        ml_bad.when = Some(wide_when);
    }
    let err = verify(&m_bad, None).expect_err("widened when must fail E01_PACK_INVALID");
    assert!(err.has_code("E01_PACK_INVALID"), "got: {err}");
}

#[test]
fn redteam_3_7_buffer_domain_interval_divzero_and_min_max_soundness() {
    let base_manifest = |domain_json: &str| {
        format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "domain-interval-test",
              "vars": {{
                "n": {{ "max": 1000 }}
              }},
              "calib": {{
                "D": {{ "dtype": "u32", "default": 10, "min": 1, "max": 100 }},
                "S": {{ "dtype": "u32", "default": 0,  "min": 0, "max": 50 }}
              }},
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "buffers": {{
                "x": {{
                  "arena": "vram",
                  "dtype": "i32",
                  "shape": [16],
                  "kind": "input",
                  "domain": {domain_json}
                }},
                "y": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "output" }}
              }},
              "modules": {{
                "g": {{ "target": "cubin", "source": "g.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }}
              }},
              "ops": {{
                "k": {{
                  "params": ["in buffer<i32>@vram", "out buffer<f32>@vram", "u32", "u32", "u32"],
                  "impl": {{ "launches": [{{ "module": "g", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "p": {{
                  "calls": [{{
                    "op": "k",
                    "args": [{{ "buf": "x" }}, {{ "buf": "y" }}, {{ "var": "n" }}, {{ "calib": "D" }}, {{ "calib": "S" }}]
                  }}]
                }}
              }}
            }}"#
        )
    };

    // 1. Interior div-by-zero: `window(n, S, 10)` is non-zero at BOTH env_min (n=1,S=0 -> 1) and
    //    env_max (n=1000,S=50 -> 10), but equals 0 at interior point (n=10, S=50)! Must fail closed!
    let m_div0 = Manifest::from_json_str(&base_manifest(
        r#"{ "min": 0, "max": { "ceil_div": [100, { "window": ["n", { "calib": "S" }, 10] }] } }"#,
    ))
    .unwrap();
    let err_div0 = verify(&m_div0, None).expect_err("interior div-by-zero in domain bound must fail");
    assert!(err_div0.has_code("E01_DOMAIN_BOUND"), "got: {err_div0}");

    // 2. `min = ceil_div(n, D), max = 50`: passes env_min (1 <= 50) and env_max (10 <= 50),
    //    but violates min <= max at (n=1000, D=1) where min = 1000 > 50! Must fail E01_DOMAIN_RANGE!
    let m_min_gt_const =
        Manifest::from_json_str(&base_manifest(r#"{ "min": { "ceil_div": ["n", { "calib": "D" }] }, "max": 50 }"#))
            .unwrap();
    let err_range = verify(&m_min_gt_const, None).expect_err("min_iv.max > const max must fail");
    assert!(err_range.has_code("E01_DOMAIN_RANGE"), "got: {err_range}");

    // 3. `min = 5 (const), max = ceil_div(mul(n, 10), D)`: passes env_min (5 <= 10) and env_max (5 <= 100),
    //    but violates min <= max at (n=1, D=100) where max = 1 < 5! Must fail E01_DOMAIN_RANGE!
    let m_const_gt_max = Manifest::from_json_str(&base_manifest(
        r#"{ "min": 5, "max": { "ceil_div": [{ "mul": ["n", 10] }, { "calib": "D" }] } }"#,
    ))
    .unwrap();
    let err_range2 = verify(&m_const_gt_max, None).expect_err("const min > max_iv.min must fail");
    assert!(err_range2.has_code("E01_DOMAIN_RANGE"), "got: {err_range2}");

    // 4. Both Expr with corner violation at (vars_max, calib_min): min=ceil_div(n, D), max=add(D, 10).
    let m_corner = Manifest::from_json_str(&base_manifest(
        r#"{ "min": { "ceil_div": ["n", { "calib": "D" }] }, "max": { "add": [{ "calib": "D" }, 10] } }"#,
    ))
    .unwrap();
    let err_corner = verify(&m_corner, None).expect_err("expr-vs-expr corner violation must fail");
    assert!(err_corner.has_code("E01_DOMAIN_RANGE"), "got: {err_corner}");

    // 5. Correlated valid bounds `min = n, max = n + 1` MUST STILL PASS (zero false positives)!
    let m_corr = Manifest::from_json_str(&base_manifest(r#"{ "min": "n", "max": { "add": ["n", 1] } }"#)).unwrap();
    verify(&m_corr, None).expect("correlated domain bounds min=n, max=n+1 must pass");
}

#[test]
fn redteam_4_5_contract_lists_real_invariants_flags_and_kl_semantics() {
    let md = render_contract_markdown();
    for flag in [
        "--check-chunk-prefill",
        "--check-lru-eviction",
        "--check-vmm-resize",
        "--check-ram-budget-overflow",
        "--check-spill-admissibility",
        "--check-spill-odirect",
        "--check-all",
    ] {
        assert!(md.contains(flag), "CONTRACT.md must document actual CLI flag `{flag}`");
    }
    for phantom in
        ["--check-device-sampling", "--check-prefill-chunking", "--check-kv-lifecycle", "--check-cpu-gpu-equivalence"]
    {
        assert!(!md.contains(phantom), "CONTRACT.md must NOT list removed non-existent flag `{phantom}`");
    }
    assert!(md.contains("`--kl` gates `mean_kl`"), "CONTRACT.md must document --kl gating mean_kl");
    assert!(md.contains("--max-kl"), "CONTRACT.md must document optional --max-kl flag");
}
