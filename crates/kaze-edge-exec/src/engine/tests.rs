mod reset_tests {
    use super::super::init::{
        compute_readonly_input_buffers, plan_cpu_worker_pool_groups, resolve_primary_logical_device,
    };
    use super::super::*;
    use kaze_edge_manifest::{verify, ArenaTier};

    #[test]
    fn reset_filter_uses_typed_preserve_on_reset_without_name_sniffing() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "reset-filter-unit",
          "arenas": {
            "vram": { "tier": "vram_static" }
          },
          "buffers": {
            "cache_meta_a": { "arena": "vram", "dtype": "i32", "shape": [16], "kind": "carry", "preserve_on_reset": true },
            "cache_meta_b": { "arena": "vram", "dtype": "i32", "shape": [32], "kind": "carry", "preserve_on_reset": true },
            "seq_state_a":  { "arena": "vram", "dtype": "i32", "shape": [16], "kind": "carry" },
            "seq_state_b":  { "arena": "vram", "dtype": "i32", "shape": [8],  "kind": "carry" },
            "lru.unmarked": { "arena": "vram", "dtype": "bf16", "shape": [16], "kind": "carry" }
          },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "init_cache": {
              "params": ["out buffer<i32>@vram", "out buffer<i32>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "init_cache", "grid": [1,1,1], "block": [32,1,1] }] }
            },
            "init_seq": {
              "params": ["out buffer<i32>@vram", "out buffer<i32>@vram", "out buffer<bf16>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "init_seq", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "init": {
              "init": true,
              "calls": [
                {
                  "op": "init_cache",
                  "label": "init.cache",
                  "preserve_on_reset": true,
                  "args": [{ "buf": "cache_meta_a" }, { "buf": "cache_meta_b" }]
                },
                {
                  "op": "init_seq",
                  "label": "init.seq",
                  "args": [{ "buf": "seq_state_a" }, { "buf": "seq_state_b" }, { "buf": "lru.unmarked" }]
                }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let verified = verify(&m, None).expect("verify manifest");
        let proto = Protocol::check(&verified).expect("protocol check");

        // Only carry buffers explicitly marked `preserve_on_reset: true` are preserved;
        // buffers named `lru.*` without `preserve_on_reset: true` are NOT preserved.
        assert!(proto.preserved_carry_buffers.contains("cache_meta_a"));
        assert!(proto.preserved_carry_buffers.contains("cache_meta_b"));
        assert!(!proto.preserved_carry_buffers.contains("seq_state_a"));
        assert!(!proto.preserved_carry_buffers.contains("seq_state_b"));
        assert!(!proto.preserved_carry_buffers.contains("lru.unmarked"));

        let init_prog = &m.programs["init"];
        let keep_preserved = filter_init_program_for_reset(init_prog, true);
        assert_eq!(keep_preserved.calls.len(), 1);
        assert_eq!(keep_preserved.calls[0].op, "init_seq");

        let reset_all = filter_init_program_for_reset(init_prog, false);
        assert_eq!(reset_all.calls.len(), 2);
        assert_eq!(reset_all.calls[0].op, "init_cache");
        assert_eq!(reset_all.calls[1].op, "init_seq");
    }

    #[test]
    fn checked_pack_slice_rejects_overflow_and_oob() {
        let mut buf = [0u8; 16];
        assert!(checked_pack_slice(&mut buf, 8, 8).is_ok());
        assert!(checked_pack_slice(&mut buf, 12, 8).is_err());
        assert!(checked_pack_slice(&mut buf, usize::MAX - 2, 4).is_err());
    }

    #[test]
    fn default_init_vars_uses_roles_not_magic_names() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "var-role-unit",
          "vars": {
            "n_tok":   { "max": 8, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 8] },
            "tokens":  { "max": 8, "graph_mode": "dynamic" },
            "seqs":    { "max": 4, "graph_mode": "dynamic" },
            "ctx_len": { "max": 8192, "role": "max_context", "graph_mode": "update_node", "buckets": [1024, 8192] }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": ["n_tok", "tokens", "seqs"], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "op0": {
              "params": ["out buffer<u32>@vram", "u32"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "init": {
              "init": true,
              "calls": [{ "op": "op0", "args": [{ "buf": "b" }, { "var": "ctx_len" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let v = verify(&m, None).expect("verify manifest");
        let proto = Protocol::check(&v).expect("protocol check");
        let init_vars = default_init_vars(&m, Some(&proto));
        assert_eq!(init_vars.get("n_tok"), Some(&1));
        assert_eq!(init_vars.get("ctx_len"), Some(&1024));
        // Unroled vars named "tokens" and "seqs" must NOT be sniffed to 1.
        assert_eq!(init_vars.get("tokens"), Some(&0));
        assert_eq!(init_vars.get("seqs"), Some(&0));
    }

    #[derive(Default)]
    struct MockMem {
        buffers: BTreeMap<String, crate::memory::BufferAddr>,
        states: BTreeMap<String, crate::memory::StateRegion>,
    }

    impl ExecMemory for MockMem {
        fn buffer(&self, name: &str) -> Option<crate::memory::BufferAddr> {
            self.buffers.get(name).copied()
        }
        fn state(&self, name: &str) -> Option<crate::memory::StateRegion> {
            self.states.get(name).copied()
        }
        fn set_state_active_bytes(&mut self, _name: &str, active_bytes: u64) -> Result<u64, ExecError> {
            Ok(active_bytes)
        }
        fn reset_mailboxes(&self) {}
        fn copy_h2d(&mut self, _buf_name: &str, _data: &[u8]) -> Result<(), ExecError> {
            Ok(())
        }
        fn copy_d2h(&self, _buf_name: &str, _out: &mut [u8]) -> Result<(), ExecError> {
            Ok(())
        }
        fn buffer_names(&self) -> Vec<String> {
            self.buffers.keys().cloned().collect()
        }
        unsafe fn nvme_gather_fixed(
            &self,
            _buf_name: &str,
            _byte_offsets: &[u64],
            _row_bytes: usize,
            _dst_host_ptr: *mut u8,
            _cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<crate::memory::NvmeGatherStats, ExecError> {
            Err(ExecError::Unsupported("mock".into()))
        }
    }

    #[test]
    fn rval_write_bytes_enforces_widths_64bit_and_pointer_rules() {
        let mut buf = [0u8; 8];

        // 1B / 2B / 4B / 8B scalar writes including > u32::MAX values without truncation.
        RVal::U8(0xAB).write_bytes(1, false, &mut buf[..1]).unwrap();
        assert_eq!(buf[0], 0xAB);

        RVal::U64(0x1234).write_bytes(2, false, &mut buf[..2]).unwrap();
        assert_eq!(u16::from_ne_bytes(buf[..2].try_into().unwrap()), 0x1234);

        RVal::I32(-42).write_bytes(4, false, &mut buf[..4]).unwrap();
        assert_eq!(i32::from_ne_bytes(buf[..4].try_into().unwrap()), -42);

        let big_u64 = 0x1234_5678_9ABC_DEF0u64;
        RVal::U64(big_u64).write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), big_u64);

        let neg_i64 = -0x0001_0000_0000_0005i64;
        RVal::I64(neg_i64).write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(i64::from_ne_bytes(buf), neg_i64);

        RVal::F32(3.5).write_bytes(4, false, &mut buf[..4]).unwrap();
        assert_eq!(f32::from_ne_bytes(buf[..4].try_into().unwrap()), 3.5);
        assert!(RVal::F32(3.5).write_bytes(8, false, &mut buf).is_err());
        assert!(RVal::F32(3.5).write_bytes(2, false, &mut buf[..2]).is_err());
        assert!(RVal::F32(3.5).write_bytes(1, false, &mut buf[..1]).is_err());

        // Unsupported widths (0, 3, 5, 16) and undersized dst fail closed.
        for bad_w in [0usize, 3, 5, 16] {
            assert!(RVal::U64(1).write_bytes(bad_w, false, &mut [0u8; 16]).is_err());
        }
        assert!(RVal::U64(1).write_bytes(8, false, &mut [0u8; 4]).is_err());

        // Pointer rules: width strictly 8, respects use_host_ptr, rejects missing host_ptr.
        let mut dummy = 0u64;
        let hp = (&mut dummy as *mut u64).cast::<u8>();
        let ptr_both =
            RVal::Ptr { dev_ptr: 0xDEAD_BEEF_1234_5678, host_ptr: Some(hp), bytes: 64, allow_null_dev_ptr: false };
        ptr_both.write_bytes(8, false, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), 0xDEAD_BEEF_1234_5678);
        ptr_both.write_bytes(8, true, &mut buf).unwrap();
        assert_eq!(u64::from_ne_bytes(buf), hp as u64);
        assert!(ptr_both.write_bytes(4, false, &mut buf[..4]).is_err());
        assert!(ptr_both.write_bytes(4, true, &mut buf[..4]).is_err());
        assert!(ptr_both.write_bytes(1, false, &mut buf[..1]).is_err());

        let ptr_dev_only = RVal::Ptr { dev_ptr: 0x1000, host_ptr: None, bytes: 64, allow_null_dev_ptr: false };
        assert!(ptr_dev_only.write_bytes(8, true, &mut buf).is_err());
    }

    #[test]
    fn materialize_pack_preserves_64bit_fields_and_rejects_narrow_pointers() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "pack64-unit",
          "constants": {
            "BIG_CONST": 5000000000
          },
          "calib": {
            "BIG_CALIB": { "dtype": "u64", "default": 6000000000, "min": 1, "max": 9000000000 }
          },
          "vars": {
            "big_var": { "max": 8000000000, "graph_mode": "dynamic" }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u8", "shape": [64], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "pack_op": {
              "params": ["out buffer<u8>@vram"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k",
                  "params": ["bytes<48>"],
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1],
                  "args": [{
                    "pack": {
                      "size": 48,
                      "fields": [
                        { "at": 0,  "param": 0 },
                        { "at": 8,  "calib": "BIG_CALIB" },
                        { "at": 16, "constant": "BIG_CONST" },
                        { "at": 24, "var": "big_var" },
                        { "at": 32, "expr": { "add": ["BIG_CONST", "big_var"] } },
                        { "at": 40, "f32": 2.25 },
                        { "at": 44, "u8": 7 }
                      ]
                    }
                  }]
                }]
              }
            }
          },
          "programs": {
            "p": {
              "calls": [{ "op": "pack_op", "args": [{ "buf": "b" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse pack64 manifest");
        let _verified = verify(&m, None).expect("verify pack64 manifest");
        let op = &m.ops["pack_op"];
        let Launch::Module(ml) = &op.implementation.launches[0] else {
            panic!("expected module launch");
        };
        let Some([LaunchArg::Pack { pack }]) = ml.args.as_deref() else {
            panic!("expected pack launch arg");
        };

        let mut vars = BTreeMap::new();
        vars.insert("big_var".to_string(), 7_000_000_000u64);
        let mut calib = BTreeMap::new();
        calib.insert("BIG_CALIB".to_string(), ConstValue::Uint(6_500_000_000u64));
        let env = EvalEnv { constants: &m.constants, vars: &vars, calib: &calib };
        let rvals =
            [RVal::Ptr { dev_ptr: 0x0000_7FFF_1122_3344, host_ptr: None, bytes: 64, allow_null_dev_ptr: false }];

        let img = materialize_pack_with(&m, &BTreeMap::new(), "pack_op", op, None, pack, &rvals, &env, false)
            .expect("materialize 64-bit pack");
        assert_eq!(img.len(), 48);
        assert_eq!(u64::from_ne_bytes(img[0..8].try_into().unwrap()), 0x0000_7FFF_1122_3344);
        assert_eq!(u64::from_ne_bytes(img[8..16].try_into().unwrap()), 6_500_000_000u64);
        assert_eq!(u64::from_ne_bytes(img[16..24].try_into().unwrap()), 5_000_000_000u64);
        assert_eq!(u64::from_ne_bytes(img[24..32].try_into().unwrap()), 7_000_000_000u64);
        assert_eq!(u64::from_ne_bytes(img[32..40].try_into().unwrap()), 12_000_000_000u64);
        assert_eq!(f32::from_ne_bytes(img[40..44].try_into().unwrap()), 2.25);
        assert_eq!(img[44], 7);

        // Explicitly narrowing a pointer field to width 4 must fail closed.
        let mut bad_pack = pack.clone();
        bad_pack.fields[0].width = Some(4);
        assert!(
            materialize_pack_with(&m, &BTreeMap::new(), "pack_op", op, None, &bad_pack, &rvals, &env, false).is_err()
        );
    }

    #[test]
    fn compile_worker_pack_template_preserves_64bit_and_rejects_non_pack_args() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "worker-pack64-unit",
          "constants": { "BIG_C": 5000000000 },
          "calib": {
            "BIG_K": { "dtype": "u64", "default": 6000000000, "min": 1, "max": 9000000000 }
          },
          "arenas": {
            "mailbox": { "tier": "host_mapped", "coherent": true }
          },
          "buffers": {
            "mb.data":  { "arena": "mailbox", "dtype": "u64", "shape": [4], "kind": "workspace", "align": 64 },
            "mb.ready": { "arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 },
            "mb.done":  { "arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0 }
          },
          "modules": {
            "c": { "target": "cpu_cabi", "source": "c.so", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "wop": {
              "params": ["inout buffer<u64>@mailbox", "u64"],
              "impl": {
                "launches": [{
                  "module": "c",
                  "entry": "wop_fn",
                  "params": ["bytes<32>"],
                  "args": [{
                    "pack": {
                      "size": 32,
                      "fields": [
                        { "at": 0,  "param": 0 },
                        { "at": 8,  "param": 1 },
                        { "at": 16, "calib": "BIG_K" },
                        { "at": 24, "constant": "BIG_C" }
                      ]
                    }
                  }]
                }]
              }
            }
          },
          "workers": {
            "w": {
              "device": "cpu",
              "watch":  { "buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": true },
              "reads":  ["mb.data"],
              "writes": ["mb.data"],
              "op":     "wop",
              "args":   [{ "buf": "mb.data" }, { "watch_value": true }],
              "signal": { "buf": "mb.done", "mode": "store_release_u64", "value": 1 }
            }
          },
          "programs": {
            "p": { "active_workers": ["w"], "calls": [] }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse worker-pack64 manifest");
        let mut storage = [0u64; 4];
        let mut mem = MockMem::default();
        mem.buffers.insert(
            "mb.data".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0x1000,
                host_ptr: Some(storage.as_mut_ptr().cast::<u8>()),
                bytes: 32,
                tier: ArenaTier::HostMapped,
                align: 64,
                reset_before_exec: None,
            },
        );
        let mut calib = BTreeMap::new();
        calib.insert("BIG_K".to_string(), ConstValue::Uint(6_123_456_789u64));
        let op = &m.ops["wop"];
        let Launch::Module(ml) = &op.implementation.launches[0] else {
            panic!("expected module launch");
        };
        let tmpl = compile_worker_pack_template(&m, &calib, &mem, &m.workers["w"], op, ml)
            .expect("compile 64-bit worker pack");
        let mut out = AlignedPackBuf::with_byte_capacity(32);
        tmpl.materialize(0xABCD_EF01_2345_6789, &mut out);
        let b = out.as_bytes();
        assert_eq!(u64::from_ne_bytes(b[0..8].try_into().unwrap()), storage.as_mut_ptr() as u64);
        assert_eq!(u64::from_ne_bytes(b[8..16].try_into().unwrap()), 0xABCD_EF01_2345_6789);
        assert_eq!(u64::from_ne_bytes(b[16..24].try_into().unwrap()), 6_123_456_789u64);
        assert_eq!(u64::from_ne_bytes(b[24..32].try_into().unwrap()), 5_000_000_000u64);

        // Non-pack explicit launch args on cpu_cabi must fail closed.
        let mut bad_ml = ml.clone();
        bad_ml.args = Some(vec![LaunchArg::Param { param: 0 }]);
        assert!(compile_worker_pack_template(&m, &calib, &mem, &m.workers["w"], op, &bad_ml).is_err());
    }

    #[test]
    fn normalize_vars_snaps_update_node_buckets_and_preserves_other_vars() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "norm-vars-unit",
          "vars": {
            "tokens":    { "max": 64,   "graph_mode": "bucket",      "buckets": [1, 16, 64] },
            "max_ctx":   { "max": 8192, "graph_mode": "update_node", "buckets": [1024, 4096, 8192] },
            "raw_dyn":   { "max": 256,  "graph_mode": "update_node" }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } },
          "ops": { "op": { "params": ["out buffer<u32>@vram"], "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] } } },
          "programs": { "p": { "calls": [{ "op": "op", "args": [{ "buf": "b" }] }] } }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse norm-vars manifest");
        let mut vars = BTreeMap::new();
        vars.insert("tokens".to_string(), 5);
        vars.insert("max_ctx".to_string(), 1500);
        vars.insert("raw_dyn".to_string(), 77);
        let norm = normalize_vars(&m, &vars, false);
        assert_eq!(norm.get("tokens"), Some(&5), "Bucket var must not be altered when for_graph=false");
        assert_eq!(norm.get("max_ctx"), Some(&4096), "UpdateNode var with buckets must snap to ceiling");
        assert_eq!(norm.get("raw_dyn"), Some(&77), "Unbucketed UpdateNode var must keep exact value");

        let norm_graph = normalize_vars(&m, &vars, true);
        assert_eq!(norm_graph.get("tokens"), Some(&16), "Bucket var must snap when for_graph=true");

        // Missing bucketed UpdateNode var defaults to snap_bucket(1).
        let empty_norm = normalize_vars(&m, &BTreeMap::new(), false);
        assert_eq!(empty_norm.get("max_ctx"), Some(&1024));
    }

    #[test]
    fn when_guard_transition_fails_closed() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "when-guard-unit",
          "vars": {
            "tokens": { "max": 8, "graph_mode": "bucket", "buckets": [1, 8] }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": { "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } },
          "ops": {
            "guarded": {
              "params": ["out buffer<u32>@vram"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k",
                  "grid": [1,1,1],
                  "block": [32,1,1],
                  "when": { "var": "tokens", "min": 1, "max": 1 }
                }]
              }
            }
          },
          "programs": {
            "p": { "calls": [{ "op": "guarded", "args": [{ "buf": "b" }] }] }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse when-guard manifest");
        let prog = &m.programs["p"];
        let guards = vec![(0usize, 0usize, true)];

        let mut same = BTreeMap::new();
        same.insert("tokens".to_string(), 1);
        assert!(check_when_guards_unchanged(&m, prog, &guards, &same).is_ok());

        let mut flipped = BTreeMap::new();
        flipped.insert("tokens".to_string(), 8);
        let err = check_when_guards_unchanged(&m, prog, &guards, &flipped)
            .expect_err("when guard transition must fail closed");
        assert!(matches!(err, ExecError::GraphCapture(_)), "expected GraphCapture, got {err:?}");
    }

    #[test]
    fn resolve_one_call_arg_state_never_leaks_backing_host_ptr_and_matches_by_tier() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "state-resolve-unit",
          "arenas": {
            "elastic":  { "tier": "vram_vmm", "chunk_mib": 64 },
            "ram_pool": { "tier": "host_pinned" }
          },
          "states": {
            "kv_cache": {
              "arena": "elastic",
              "kind": "paged_tokens",
              "page_tokens": 16,
              "bytes_per_token": 64,
              "initial_pages": 4,
              "backing_arena": "ram_pool",
              "backing_pages": 2
            }
          },
          "buffers": {},
          "modules": {},
          "ops": {},
          "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse state manifest");
        let mut backing_slab = vec![0u8; 2048];
        let backing_ptr = backing_slab.as_mut_ptr();
        let mut mem = MockMem::default();
        // Deliberately set active_bytes (4096) > backing_bytes (2048) to mirror the elastic VMM growth case.
        mem.states.insert(
            "kv_cache".to_string(),
            crate::memory::StateRegion {
                base_dev_ptr: 0x1000_0000,
                reserved_bytes: 8192,
                active_bytes: 4096,
                backing_host_ptr: Some(backing_ptr),
                backing_dev_ptr: 0x3000_0000,
                backing_bytes: 2048,
            },
        );
        let empty_vars = BTreeMap::new();
        let empty_calib = BTreeMap::new();
        let env = EvalEnv { constants: &m.constants, vars: &empty_vars, calib: &empty_calib };
        let arg = CallArg::State { state: "kv_cache".to_string(), offset: 256 };

        // 1. Primary arena by name (`state@elastic`), by tier (`state@vram_vmm`), or unconstrained (`state`):
        //    MUST ALWAYS return `host_ptr == None` and VRAM `active_bytes`.
        for ptype in [
            Some(ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some("elastic".to_string()) }),
            Some(ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some("vram_vmm".to_string()) }),
            Some(ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: None }),
            None,
        ] {
            let rv = resolve_one_call_arg(&m, &mem, &arg, ptype.as_ref(), &env).expect("resolve primary state");
            match rv {
                RVal::Ptr { dev_ptr, host_ptr, bytes, .. } => {
                    assert_eq!(dev_ptr, 0x1000_0000 + 256);
                    assert!(host_ptr.is_none(), "primary VRAM state must NEVER leak backing_host_ptr for {ptype:?}");
                    assert_eq!(bytes, 4096 - 256);
                }
                other => panic!("expected Ptr, got {other:?}"),
            }
        }

        // 2. Backing arena matched by exact name (`state@ram_pool`) AND by tier (`state@host_pinned`).
        for req in ["ram_pool", "host_pinned"] {
            let ptype = ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some(req.to_string()) };
            let rv = resolve_one_call_arg(&m, &mem, &arg, Some(&ptype), &env).expect("resolve backing state");
            match rv {
                RVal::Ptr { dev_ptr, host_ptr, bytes, .. } => {
                    assert_eq!(dev_ptr, 0x3000_0000 + 256);
                    assert_eq!(host_ptr, Some(backing_ptr.wrapping_add(256)));
                    assert_eq!(bytes, 2048 - 256);
                }
                other => panic!("expected Ptr, got {other:?}"),
            }
        }

        // 3. Selecting backing arena when `backing_host_ptr` is None must fail closed.
        mem.states.get_mut("kv_cache").unwrap().backing_host_ptr = None;
        let ptype = ParamType::State { dir: kaze_edge_manifest::Dir::InOut, arena: Some("host_pinned".to_string()) };
        assert!(resolve_one_call_arg(&m, &mem, &arg, Some(&ptype), &env).is_err());

        // 4. Primary state offset >= active_bytes (even if < reserved_bytes) must fail closed,
        //    while offset == 0 on active_bytes == 0 remains allowed.
        let oob_eq = CallArg::State { state: "kv_cache".to_string(), offset: 4096 };
        let oob_gt = CallArg::State { state: "kv_cache".to_string(), offset: 4096 + 64 };
        assert!(resolve_one_call_arg(&m, &mem, &oob_eq, None, &env).is_err());
        assert!(resolve_one_call_arg(&m, &mem, &oob_gt, None, &env).is_err());
        mem.states.get_mut("kv_cache").unwrap().active_bytes = 0;
        let zero_off = CallArg::State { state: "kv_cache".to_string(), offset: 0 };
        assert!(resolve_one_call_arg(&m, &mem, &zero_off, None, &env).is_ok());
        let nz_off = CallArg::State { state: "kv_cache".to_string(), offset: 16 };
        assert!(resolve_one_call_arg(&m, &mem, &nz_off, None, &env).is_err());
    }

    #[test]
    fn resolve_dma_endpoint_rejects_null_dev_and_host_ptrs() {
        let mut mem = MockMem::default();
        mem.buffers.insert(
            "ssd_buf".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0,
                host_ptr: None,
                bytes: 4096,
                tier: ArenaTier::NvmeDirect,
                align: 4096,
                reset_before_exec: None,
            },
        );
        mem.states.insert(
            "null_state".to_string(),
            crate::memory::StateRegion {
                base_dev_ptr: 0,
                reserved_bytes: 4096,
                active_bytes: 4096,
                backing_host_ptr: None,
                backing_dev_ptr: 0,
                backing_bytes: 0,
            },
        );
        let mut unpinned_host = [0u8; 64];
        mem.buffers.insert(
            "unpinned_host".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0,
                host_ptr: Some(unpinned_host.as_mut_ptr()),
                bytes: 64,
                tier: kaze_edge_manifest::ArenaTier::HostPinned,
                align: 64,
                reset_before_exec: None,
            },
        );
        let empty_states = BTreeMap::new();
        let buf_arg = WorkerArg::Call(CallArg::Buf { buf: "ssd_buf".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 0, &buf_arg, &mem, true, &empty_states).is_err());
        let st_arg = WorkerArg::Call(CallArg::State { state: "null_state".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 1, &st_arg, &mem, true, &empty_states).is_err());
        // Unpinned host buffer (`dev_ptr == 0`) fails closed when `require_pinned_host == true`,
        // while NVMe staging (`require_pinned_host == false`) allows host-only buffers.
        let host_arg = WorkerArg::Call(CallArg::Buf { buf: "unpinned_host".to_string(), offset: 0 });
        assert!(resolve_dma_endpoint("dma0", 0, &host_arg, &mem, true, &empty_states).is_err());
        assert!(resolve_dma_endpoint("nvme0", 2, &host_arg, &mem, false, &empty_states).is_ok());
    }

    #[test]
    fn engine_init_fails_closed_on_invalid_step_protocol_by_default() {
        // Two decode programs (`tokens_per_seq: 1`) pass `verify()` but fail `Protocol::check_with_machine`.
        let json = r#"{
          "schema_version": "edge-1",
          "model": "bad-proto-unit",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "op": {
              "params": ["out buffer<u32>@vram"],
              "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
            }
          },
          "programs": {
            "decode_a": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{ "op": "op", "args": [{ "buf": "b" }] }]
            },
            "decode_b": {
              "step": { "max_seqs": 1, "tokens_per_seq": 1 },
              "calls": [{ "op": "op", "args": [{ "buf": "b" }] }]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse bad-proto manifest");
        let verified = verify(&m, None).expect("verify bad-proto manifest");
        let err = Engine::init_with_options(
            verified,
            None,
            0,
            std::path::Path::new("."),
            Box::new(MockMem::default()),
            EngineOptions::default(),
        )
        .err()
        .expect("Engine::init_with_options must fail closed on invalid step protocol");
        assert!(err.to_string().contains("serving Protocol check failed"), "unexpected error: {err}");
    }

    #[test]
    fn prepare_cubin_launch_params_enforces_symmetric_arity_and_width() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "cubin-params-unit",
          "vars": {
            "big_v": { "max": 8000000000, "graph_mode": "dynamic" }
          },
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": { "b": { "arena": "vram", "dtype": "u8", "shape": [64], "kind": "workspace" } },
          "modules": {
            "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
          },
          "ops": {
            "op_args_some_params_none": {
              "params": ["out buffer<u8>@vram", "u64"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k1",
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1],
                  "args": [{ "param": 0 }, { "u64": 5000000000 }]
                }]
              }
            },
            "op_args_none_params_some": {
              "params": ["out buffer<u8>@vram", "u64"],
              "impl": {
                "launches": [{
                  "module": "m",
                  "entry": "k2",
                  "params": ["out buffer<u8>@vram", "u64"],
                  "grid": [1, 1, 1],
                  "block": [32, 1, 1]
                }]
              }
            }
          },
          "programs": {
            "p": {
              "calls": [
                { "op": "op_args_some_params_none", "args": [{ "buf": "b" }, { "var": "big_v" }] },
                { "op": "op_args_none_params_some", "args": [{ "buf": "b" }, { "var": "big_v" }] }
              ]
            }
          }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let mut mem = MockMem::default();
        mem.buffers.insert(
            "b".to_string(),
            crate::memory::BufferAddr {
                dev_ptr: 0x1000_2000,
                host_ptr: None,
                bytes: 64,
                tier: ArenaTier::VramStatic,
                align: 64,
                reset_before_exec: None,
            },
        );
        let mut vars = BTreeMap::new();
        vars.insert("big_v".to_string(), 7_000_000_000u64);
        let empty_calib = BTreeMap::new();
        let env = EvalEnv { constants: &m.constants, vars: &vars, calib: &empty_calib };
        let empty_scratches = BTreeMap::new();

        // 1. Valid `ml.args: Some, ml.params: None` enforces `op.params` (8B ptr + 8B u64).
        let op1 = &m.ops["op_args_some_params_none"];
        let Launch::Module(ml1) = &op1.implementation.launches[0] else { panic!() };
        let mut rvals = Vec::new();
        let mut storage = Vec::new();
        prepare_cubin_launch_params_into(
            &m,
            &mem,
            &empty_scratches,
            "op_args_some_params_none",
            op1,
            &m.programs["p"].calls[0],
            ml1,
            &env,
            &mut rvals,
            &mut storage,
        )
        .expect("valid ml.args: Some, ml.params: None");
        assert_eq!(storage.len(), 2);
        assert_eq!(storage[0].len(), 8);
        assert_eq!(storage[1].len(), 8);
        assert_eq!(u64::from_ne_bytes(storage[1].as_slice().try_into().unwrap()), 5_000_000_000u64);

        // 1b. Arity mismatch on `ml.args: Some, ml.params: None` MUST fail closed.
        let mut bad_ml1 = ml1.clone();
        bad_ml1.args = Some(vec![LaunchArg::Param { param: 0 }]);
        assert!(
            prepare_cubin_launch_params_into(
                &m,
                &mem,
                &empty_scratches,
                "op_args_some_params_none",
                op1,
                &m.programs["p"].calls[0],
                &bad_ml1,
                &env,
                &mut rvals,
                &mut storage,
            )
            .is_err(),
            "arity mismatch on ml.args: Some must fail closed"
        );

        // 2. Valid `ml.args: None, ml.params: Some` uses `ml.params` widths (8B ptr + 8B u64).
        let op2 = &m.ops["op_args_none_params_some"];
        let Launch::Module(ml2) = &op2.implementation.launches[0] else { panic!() };
        prepare_cubin_launch_params_into(
            &m,
            &mem,
            &empty_scratches,
            "op_args_none_params_some",
            op2,
            &m.programs["p"].calls[1],
            ml2,
            &env,
            &mut rvals,
            &mut storage,
        )
        .expect("valid ml.args: None, ml.params: Some");
        assert_eq!(storage.len(), 2);
        assert_eq!(storage[1].len(), 8);
        assert_eq!(u64::from_ne_bytes(storage[1].as_slice().try_into().unwrap()), 7_000_000_000u64);

        // 2b. Arity mismatch on `ml.args: None, ml.params: Some` MUST fail closed.
        let mut bad_ml2 = ml2.clone();
        bad_ml2.params =
            Some(vec![op2.params[0].clone(), ParamType::Scalar(ScalarType::U64), ParamType::Scalar(ScalarType::U32)]);
        assert!(
            prepare_cubin_launch_params_into(
                &m,
                &mem,
                &empty_scratches,
                "op_args_none_params_some",
                op2,
                &m.programs["p"].calls[1],
                &bad_ml2,
                &env,
                &mut rvals,
                &mut storage,
            )
            .is_err(),
            "arity mismatch on ml.args: None, ml.params: Some must fail closed"
        );
    }

    #[test]
    fn validate_memop_value_enforces_signed_geq_and_u32_bounds() {
        assert!(validate_memop_value("memop:wait_u32_ge", i32::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:wait_u32_ge", (i32::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:wait_u32_eq", u32::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:wait_u32_eq", (u32::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:write_u32", u32::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:write_u32", (u32::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:wait_u64_ge", i64::MAX as u64).is_ok());
        assert!(validate_memop_value("memop:wait_u64_ge", (i64::MAX as u64) + 1).is_err());

        assert!(validate_memop_value("memop:wait_u64_eq", u64::MAX).is_ok());
        assert!(validate_memop_value("memop:write_u64", u64::MAX).is_ok());
        assert!(validate_memop_value("memop:bogus", 1).is_err());
    }

    #[test]
    fn filter_init_program_for_reset_preserves_transitive_after_edges() {
        let mk_call = |op: &str, preserve: bool, after: Vec<usize>| Call {
            label: Some(op.to_string()),
            op: op.to_string(),
            lane: 0,
            after,
            triggers_worker: None,
            bypass_signals: vec![],
            update_on: vec![],
            preserve_on_reset: preserve,
            args: vec![],
        };
        // Graph: 0(keep) -> 1(skip) -> 2(skip) -> 3(keep), plus 4(keep) -> 5(skip) -> 6(keep)
        let prog = ProgramSpec {
            derive: false,
            init: true,
            role: None,
            step: None,
            graph: true,
            active_workers: vec![],
            transient_vmm_states: vec![],
            calls: vec![
                mk_call("c0", false, vec![]),
                mk_call("c1_skip", true, vec![0]),
                mk_call("c2_skip", true, vec![1]),
                mk_call("c3", false, vec![2]),
                mk_call("c4", false, vec![]),
                mk_call("c5_skip", true, vec![0, 4]),
                mk_call("c6", false, vec![5]),
            ],
        };
        let filtered = filter_init_program_for_reset(&prog, true);
        assert!(!filtered.graph);
        let names: Vec<&str> = filtered.calls.iter().map(|c| c.op.as_str()).collect();
        assert_eq!(names, vec!["c0", "c3", "c4", "c6"]);
        assert_eq!(filtered.calls[0].after, Vec::<usize>::new());
        assert_eq!(filtered.calls[1].after, vec![0], "c3 must inherit transitive dep c0 across c1_skip->c2_skip");
        assert_eq!(filtered.calls[2].after, Vec::<usize>::new());
        assert_eq!(filtered.calls[3].after, vec![0, 2], "c6 must inherit transitive deps c0 and c4 across c5_skip");
    }

    #[test]
    fn builtin_launch_uses_update_or_dynamic_var_matches_rule7() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "builtin-update-on-unit",
          "vars": {
            "tok":     { "max": 8,    "graph_mode": "bucket",      "buckets": [1, 8] },
            "max_ctx": { "max": 4096, "graph_mode": "update_node", "buckets": [1024, 4096] },
            "dyn_v":   { "max": 64,   "graph_mode": "dynamic" }
          },
          "arenas": { "mb": { "tier": "host_mapped", "coherent": true } },
          "buffers": { "sig": { "arena": "mb", "dtype": "u32", "shape": [1], "kind": "workspace" } },
          "modules": {},
          "ops": {},
          "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let call_with_update_arg = Call {
            label: None,
            op: "mixed".to_string(),
            lane: 0,
            after: vec![],
            triggers_worker: None,
            bypass_signals: vec![],
            update_on: vec!["max_ctx".to_string()],
            preserve_on_reset: false,
            args: vec![
                CallArg::Buf { buf: "sig".to_string(), offset: 0 },
                CallArg::Var { var: "max_ctx".to_string() },
                CallArg::Var { var: "tok".to_string() },
            ],
        };
        // Static memop referencing only param 0 (`sig`) and const `1` does NOT use UpdateNode/Dynamic.
        let static_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::U32 { u32: 1 }]),
            when: None,
            algo: None,
        };
        assert!(!builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &static_bl));

        // Builtin forwarding param 2 (`tok`, Bucket) does NOT use UpdateNode/Dynamic.
        let bucket_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Param { param: 2 }]),
            when: None,
            algo: None,
        };
        assert!(!builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &bucket_bl));

        // Builtin forwarding param 1 (`max_ctx`, UpdateNode) MUST be flagged.
        let update_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Param { param: 1 }]),
            when: None,
            algo: None,
        };
        assert!(builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &update_bl));

        // Builtin referencing `dyn_v` directly MUST be flagged.
        let dyn_bl = BuiltinLaunch {
            entry: "memop:write_u32".to_string(),
            params: None,
            args: Some(vec![LaunchArg::Param { param: 0 }, LaunchArg::Var { var: "dyn_v".to_string() }]),
            when: None,
            algo: None,
        };
        assert!(builtin_launch_uses_update_or_dynamic_var(&m, &call_with_update_arg, &dyn_bl));
    }

    #[test]
    fn sub_byte_dtypes_infer_row_bytes_and_validate_peer_copy_args() {
        let json = r#"{
          "schema_version": "edge-1",
          "model": "sub-byte-row-unit",
          "arenas": { "vram": { "tier": "vram_static" } },
          "buffers": {
            "w_fp4": { "arena": "vram", "dtype": "fp4e2m1", "shape": [4, 64], "kind": "weight", "bind": ["a"] },
            "w_i4":  { "arena": "vram", "dtype": "i4",      "shape": [4, 2, 16], "kind": "weight", "bind": ["b"] },
            "w_u4":  { "arena": "vram", "dtype": "u4",      "shape": [8, 32], "kind": "weight", "bind": ["c"] }
          },
          "modules": {},
          "ops": {},
          "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse sub-byte manifest");
        let empty_vars = BTreeMap::new();
        let empty_calib = BTreeMap::new();
        let env = EvalEnv { constants: &m.constants, vars: &empty_vars, calib: &empty_calib };
        assert_eq!(infer_buffer_row_bytes(&m, "w_fp4", &env), 32);
        assert_eq!(infer_buffer_row_bytes(&m, "w_i4", &env), 16);
        assert_eq!(infer_buffer_row_bytes(&m, "w_u4", &env), 16);

        let src = RVal::Ptr { dev_ptr: 0x1000, host_ptr: None, bytes: 256, allow_null_dev_ptr: false };
        let dst = RVal::Ptr { dev_ptr: 0x2000, host_ptr: None, bytes: 256, allow_null_dev_ptr: false };
        let plan = validate_peer_copy_args(&[src, dst, RVal::U64(128)], 0, 1).expect("valid peer_copy");
        assert_eq!(plan, PeerCopyPlan { src_dev: 0, src_ptr: 0x1000, dst_dev: 1, dst_ptr: 0x2000, bytes: 128 });

        // Zero-byte copy validates cleanly.
        let zplan = validate_peer_copy_args(&[src, dst, RVal::U64(0)], 0, 1).expect("zero-byte peer_copy");
        assert_eq!(zplan.bytes, 0);

        // Negatives: wrong arity, same device, null ptr, OOB bytes.
        assert!(validate_peer_copy_args(&[src, dst], 0, 1).is_err());
        assert!(validate_peer_copy_args(&[src, dst, RVal::U64(64)], 0, 0).is_err());
        assert!(validate_peer_copy_args(
            &[RVal::Ptr { dev_ptr: 0, host_ptr: None, bytes: 256, allow_null_dev_ptr: false }, dst, RVal::U64(64)],
            0,
            1
        )
        .is_err());
        assert!(validate_peer_copy_args(&[src, dst, RVal::U64(512)], 0, 1).is_err());
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn peer_copy_multi_device_exec_path_and_cross_stream_events() {
        use kaze_edge_mem::VramBuffer;
        use std::process::Command;
        use std::sync::Mutex;

        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx0 = Arc::new(CudaContext::retain(gpu).expect("retain CUDA context"));
        let arch = ctx0.arch_sm();

        let dir = std::env::temp_dir().join(format!("kaze_edge_peer_copy_exec_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp dir");

        let cu_src = r#"
#include <stdint.h>
extern "C" __global__ void dev0_add(const uint32_t* x, uint32_t* h) {
    uint32_t i = threadIdx.x;
    if (i < 64u) {
        h[i] = x[i] + 10u;
    }
}
extern "C" __global__ void dev1_mul(const uint32_t* h, uint32_t* y) {
    uint32_t i = threadIdx.x;
    if (i < 64u) {
        y[i] = h[i] * 2u;
    }
}
"#;
        let cu_path = dir.join("peer_ops.cu");
        let cubin_path = dir.join("peer_ops.cubin");
        std::fs::write(&cu_path, cu_src).expect("write peer_ops.cu");
        let nvcc = std::env::var_os("CUDA_HOME")
            .map(|h| std::path::PathBuf::from(h).join("bin").join("nvcc"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| {
                let fb = std::path::PathBuf::from("/usr/local/cuda/bin/nvcc");
                if fb.is_file() {
                    fb
                } else {
                    std::path::PathBuf::from("nvcc")
                }
            });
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
        assert!(status.success(), "nvcc failed compiling peer_ops.cu");
        let cubin_sha = kaze_edge_manifest::sha256_hex(&std::fs::read(&cubin_path).expect("read cubin"));

        let json = format!(
            r#"{{
          "schema_version": "edge-1",
          "model": "peer-copy-exec-unit",
          "arenas": {{
            "vram0": {{ "tier": "vram_static", "device": 0 }},
            "vram1": {{ "tier": "vram_static", "device": 1 }}
          }},
          "buffers": {{
            "x0": {{ "arena": "vram0", "dtype": "u32", "shape": [64], "kind": "input" }},
            "h0": {{ "arena": "vram0", "dtype": "u32", "shape": [64], "kind": "workspace" }},
            "h1": {{ "arena": "vram1", "dtype": "u32", "shape": [64], "kind": "workspace" }},
            "y1": {{ "arena": "vram1", "dtype": "u32", "shape": [64], "kind": "output" }}
          }},
          "modules": {{
            "m": {{ "target": "cubin", "source": "peer_ops.cubin", "sha256": "{cubin_sha}" }}
          }},
          "ops": {{
            "op_dev0": {{
              "params": ["in buffer<u32>@vram0", "out buffer<u32>@vram0"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "dev0_add", "grid": [1, 1, 1], "block": [64, 1, 1] }}] }}
            }},
            "op_p2p": {{
              "params": ["in buffer<u32>@vram0", "out buffer<u32>@vram1", "u64"],
              "impl": {{ "launches": [{{ "entry": "extern:peer_copy" }}] }}
            }},
            "op_dev1": {{
              "params": ["in buffer<u32>@vram1", "out buffer<u32>@vram1"],
              "impl": {{ "launches": [{{ "module": "m", "entry": "dev1_mul", "grid": [1, 1, 1], "block": [64, 1, 1] }}] }}
            }}
          }},
          "programs": {{
            "p": {{
              "calls": [
                {{ "label": "d0",  "op": "op_dev0", "lane": 0, "args": [{{ "buf": "x0" }}, {{ "buf": "h0" }}] }},
                {{ "label": "p2p", "op": "op_p2p",  "lane": 0, "args": [{{ "buf": "h0" }}, {{ "buf": "h1" }}, {{ "u64": 256 }}] }},
                {{ "label": "d1",  "op": "op_dev1", "lane": 1, "after": [1], "args": [{{ "buf": "h1" }}, {{ "buf": "y1" }}] }}
              ]
            }}
          }}
        }}"#
        );
        let m = Manifest::from_json_str(&json).expect("parse peer-copy manifest");
        let verified = verify(&m, None).expect("verify peer-copy manifest");

        struct RecordingPeerMem {
            ctx0: Arc<CudaContext>,
            vram: BTreeMap<String, VramBuffer>,
            devices: BTreeMap<String, u32>,
            recorded_copies: Arc<Mutex<Vec<(u32, u32, usize)>>>,
        }

        impl ExecMemory for RecordingPeerMem {
            fn buffer(&self, name: &str) -> Option<crate::memory::BufferAddr> {
                let vb = self.vram.get(name)?;
                Some(crate::memory::BufferAddr {
                    dev_ptr: vb.dev_ptr(),
                    host_ptr: None,
                    bytes: vb.bytes(),
                    tier: ArenaTier::VramStatic,
                    align: 256,
                    reset_before_exec: None,
                })
            }
            fn state(&self, _name: &str) -> Option<crate::memory::StateRegion> {
                None
            }
            fn set_state_active_bytes(&mut self, _name: &str, active_bytes: u64) -> Result<u64, ExecError> {
                Ok(active_bytes)
            }
            fn reset_mailboxes(&self) {}
            fn copy_h2d(&mut self, buf_name: &str, data: &[u8]) -> Result<(), ExecError> {
                Ok(self.vram.get_mut(buf_name).unwrap().copy_from_host(0, data)?)
            }
            fn copy_d2h(&self, buf_name: &str, out: &mut [u8]) -> Result<(), ExecError> {
                Ok(self.vram.get(buf_name).unwrap().copy_to_host(0, out)?)
            }
            fn buffer_names(&self) -> Vec<String> {
                self.vram.keys().cloned().collect()
            }
            fn buffer_device(&self, name: &str) -> Option<u32> {
                self.devices.get(name).copied()
            }
            fn device_context(&self, device: u32) -> Option<Arc<CudaContext>> {
                (device == 0 || device == 1).then(|| Arc::clone(&self.ctx0))
            }
            fn device_contexts(&self) -> BTreeMap<u32, Arc<CudaContext>> {
                BTreeMap::from([(0, Arc::clone(&self.ctx0)), (1, Arc::clone(&self.ctx0))])
            }
            unsafe fn peer_copy_async(
                &self,
                dst_dev: u32,
                dst_ptr: CUdeviceptr,
                src_dev: u32,
                src_ptr: CUdeviceptr,
                bytes: usize,
                stream: CUstream,
            ) -> Result<(), ExecError> {
                self.recorded_copies.lock().unwrap().push((src_dev, dst_dev, bytes));
                let drv = self.ctx0.driver();
                // SAFETY: Both buffers are live 256B `VramBuffer`s on `ctx0` and `stream` is valid.
                let rc = unsafe { (drv.cuMemcpyDtoDAsync_v2)(dst_ptr, src_ptr, bytes, stream) };
                drv.check(rc, "cuMemcpyDtoDAsync_v2(test peer_copy_async)")?;
                Ok(())
            }
            unsafe fn nvme_gather_fixed(
                &self,
                _buf_name: &str,
                _byte_offsets: &[u64],
                _row_bytes: usize,
                _dst_host_ptr: *mut u8,
                _cancel: Option<&std::sync::atomic::AtomicBool>,
            ) -> Result<crate::memory::NvmeGatherStats, ExecError> {
                Err(ExecError::Unsupported("mock".into()))
            }
        }

        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut vram = BTreeMap::new();
        let mut devices = BTreeMap::new();
        for (name, dev) in [("x0", 0u32), ("h0", 0), ("h1", 1), ("y1", 1)] {
            vram.insert(name.to_string(), VramBuffer::alloc_zeroed(Arc::clone(&ctx0), 256).expect("alloc vram"));
            devices.insert(name.to_string(), dev);
        }
        let mem = RecordingPeerMem { ctx0: Arc::clone(&ctx0), vram, devices, recorded_copies: Arc::clone(&recorded) };

        let mut engine = Engine::init(verified, None, gpu, &dir, Box::new(mem)).expect("init multi-device engine");
        assert_eq!(engine.buffer_device("x0"), Some(0));
        assert_eq!(engine.buffer_device("y1"), Some(1));
        let input: Vec<u32> = (0..64u32).map(|i| i * 3 + 1).collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_ne_bytes()).collect();
        engine.memory_mut().copy_h2d("x0", &input_bytes).expect("copy x0");

        engine.run_program("p", &BTreeMap::new()).expect("run multi-device peer_copy program");

        let mut out_bytes = vec![0u8; 256];
        engine.memory().copy_d2h("y1", &mut out_bytes).expect("read y1");
        let output: Vec<u32> = out_bytes.chunks_exact(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        for (i, &got) in output.iter().enumerate() {
            let expected = (input[i] + 10) * 2;
            assert_eq!(got, expected, "y1[{i}] mismatch");
        }
        let copies = recorded.lock().unwrap().clone();
        assert_eq!(copies, vec![(0, 1, 256)], "extern:peer_copy must invoke peer_copy_async(0 -> 1, 256 B)");

        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn pinned_staging_slab_auto_grows_on_cumulative_wrap() {
        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = CudaContext::retain(gpu).expect("retain CUDA test device");
        let _guard = ctx.make_current_guard().expect("bind ctx");
        let drv = ctx.driver();

        // Construct a small 64 KiB slab and stage two 48 KiB fills within the same step:
        // cumulative size (`96 KiB > 64 KiB`) MUST trigger one-time auto-growth (`64 KiB -> 128 KiB`)
        // so subsequent `48 KiB + 48 KiB` steps fit without wrapping or calling `cuStreamSynchronize`!
        let mut slab = PinnedStagingSlab::new_exact_aligned(drv, 64 * 1024, None).expect("alloc 64 KiB slab");
        assert_eq!(slab.cap, 64 * 1024);

        let payload_a = vec![0x5Au8; 48 * 1024];
        let payload_b = vec![0xA5u8; 48 * 1024];
        {
            let staged_a = slab.stage_copy(std::ptr::null_mut(), &payload_a).expect("stage a");
            assert_eq!(staged_a, payload_a.as_slice());
        }
        assert_eq!(slab.cap, 64 * 1024);
        {
            let staged_b = slab.stage_copy(std::ptr::null_mut(), &payload_b).expect("stage b triggers grow");
            assert_eq!(staged_b, payload_b.as_slice());
        }
        assert!(slab.cap >= 128 * 1024, "cumulative wrap must auto-grow slab above 64 KiB (got {} B)", slab.cap);
        let cap_after_grow = slab.cap;

        // After reset_after_sync, a full `48 KiB + 48 KiB` step fits with ZERO wrap/regrowth!
        slab.reset_after_sync();
        let _ = slab.stage_copy(std::ptr::null_mut(), &payload_a).expect("steady stage a");
        let _ = slab.stage_copy(std::ptr::null_mut(), &payload_b).expect("steady stage b");
        assert_eq!(slab.cap, cap_after_grow);
        assert_eq!(slab.cursor, 96 * 1024);
    }

    #[test]
    fn state_capacity_fill_buffers_are_never_classified_as_readonly_inputs() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "state-cap-readonly-regression",
            "arenas": {
                "vram": { "tier": "vram_static" },
                "elastic": { "tier": "vram_vmm", "chunk_mib": 2, "min_mib": 0 }
            },
            "states": {
                "expert_cache": { "arena": "elastic", "kind": "byte_pool", "min_bytes": 0, "max_bytes": 8388608 }
            },
            "buffers": {
                "cap_expert_bytes": {
                    "arena": "vram",
                    "dtype": "u64",
                    "shape": [1],
                    "kind": "input",
                    "fill": "state_capacity",
                    "domain": { "capacity_of": "expert_cache" }
                },
                "pure_in": {
                    "arena": "vram",
                    "dtype": "u32",
                    "shape": [1],
                    "kind": "input"
                }
            },
            "modules": {},
            "ops": {},
            "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let state_capacity_targets = vec![("expert_cache".to_string(), "cap_expert_bytes".to_string())];
        let ro = compute_readonly_input_buffers(&m, &state_capacity_targets, &[]);
        assert!(
            !ro.contains("cap_expert_bytes"),
            "Fill::StateCapacity buffer must NEVER be treated as an immutable readonly input"
        );
        assert!(ro.contains("pure_in"), "plain unread/unwritten input buffer remains eligible for readonly dedup");
    }

    #[test]
    fn prewarm_memo_key_excludes_max_ctx_and_lru_caps_entries() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "prewarm-key-test",
            "vars": {
                "tokens": { "max": 4096, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1, 64, 512] },
                "max_ctx": { "max": 32768, "role": "max_context", "graph_mode": "update_node" }
            },
            "arenas": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": {}
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let vars_short = BTreeMap::from([("tokens".to_string(), 64), ("max_ctx".to_string(), 1024)]);
        let vars_long = BTreeMap::from([("tokens".to_string(), 64), ("max_ctx".to_string(), 16384)]);
        let k1 = build_prewarm_memo_key(0, &m, &vars_short);
        let k2 = build_prewarm_memo_key(0, &m, &vars_long);
        assert_eq!(k1, k2, "varying max_ctx must produce identical prewarm memo key");

        let mut lru = PrewarmedConfigLru::default();
        for i in 0..(PREWARMED_CONFIGS_CAP + 32) {
            lru.insert((0, vec![("tokens".to_string(), i as u64)]));
        }
        assert_eq!(lru.len(), PREWARMED_CONFIGS_CAP, "prewarmed_configs LRU must stay bounded");
        assert!(!lru.contains(&(0, vec![("tokens".to_string(), 0)])), "oldest key must be evicted");
        assert!(lru.contains(&(0, vec![("tokens".to_string(), (PREWARMED_CONFIGS_CAP + 31) as u64)])));
    }

    #[test]
    fn cpu_worker_pool_grouping_shares_mutually_exclusive_and_separates_concurrent() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "pool-group-test",
            "arenas": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": {
                "prefill": { "calls": [], "active_workers": ["w_prefill"] },
                "decode":  { "calls": [], "active_workers": ["w_decode", "w_aux_cpu"] }
            }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let specs = vec![
            ("w_prefill".to_string(), 8, NumaPolicy::GpuLocal, 65536),
            ("w_decode".to_string(), 8, NumaPolicy::GpuLocal, 65536),
            ("w_aux_cpu".to_string(), 8, NumaPolicy::GpuLocal, 65536),
        ];
        let groups = plan_cpu_worker_pool_groups(&m, &specs);
        assert_eq!(groups[0], groups[1], "mutually exclusive w_prefill and w_decode must share one CpuThreadPool");
        assert_ne!(groups[1], groups[2], "concurrent w_decode and w_aux_cpu in decode must stay disjoint");
    }

    #[test]
    fn resolve_primary_logical_device_handles_all_gpu_ordinal_mappings() {
        let requested = BTreeSet::from([0u32, 1u32]);

        // Explicit `--gpu` mappings on a `{0, 1}` multi-GPU manifest:
        // logical 0 -> gpu_ordinals[0], logical 1 -> gpu_ordinals[1], with `gpu_index = gpu_ordinals[0]`.
        for [phys0, phys1] in [[0u32, 1], [1, 2], [1, 0], [2, 3]] {
            let mem_ordinals = BTreeMap::from([(0u32, phys0), (1u32, phys1)]);
            let primary_logical = resolve_primary_logical_device(true, phys0, &requested, &mem_ordinals);
            assert_eq!(primary_logical, 0, "primary must resolve to logical 0 for --gpu {phys0},{phys1}");

            let mut all_logical: BTreeSet<u32> = requested.clone();
            all_logical.extend(mem_ordinals.keys().copied());
            let secondary_logical: BTreeSet<u32> =
                all_logical.iter().copied().filter(|&d| d != primary_logical).collect();
            assert_eq!(
                secondary_logical,
                BTreeSet::from([1u32]),
                "logical 1 must never be skipped for --gpu {phys0},{phys1}"
            );

            let primary_phys = mem_ordinals[&primary_logical];
            let secondary_phys: BTreeSet<u32> = secondary_logical.iter().map(|d| mem_ordinals[d]).collect();
            assert_eq!(primary_phys, phys0);
            assert_eq!(secondary_phys, BTreeSet::from([phys1]));
            assert!(
                !secondary_phys.contains(&primary_phys),
                "primary and secondary contexts must never alias physical GPU {primary_phys}"
            );
        }

        // Legacy `allocate_on_gpu(1)` without explicit `gpu_ordinals`: logical `{0->0, 1->1}`, `gpu_index=1`.
        let identity_ordinals = BTreeMap::from([(0u32, 0), (1u32, 1)]);
        assert_eq!(resolve_primary_logical_device(true, 1, &requested, &identity_ordinals), 1);

        // Mismatched caller `gpu_index` still prefers logical 0 present in `mem_ordinals`.
        let shifted = BTreeMap::from([(0u32, 1), (1u32, 2)]);
        assert_eq!(resolve_primary_logical_device(true, 0, &requested, &shifted), 0);

        // Empty `mem_ordinals` falls back to logical 0 if requested, else `gpu_index`.
        assert_eq!(resolve_primary_logical_device(true, 2, &requested, &BTreeMap::new()), 0);
        assert_eq!(resolve_primary_logical_device(true, 2, &BTreeSet::from([1u32, 2u32]), &BTreeMap::new()), 2);

        // Single-GPU manifest always resolves primary logical device to 0 regardless of physical `gpu_index`.
        assert_eq!(resolve_primary_logical_device(false, 2, &BTreeSet::from([0u32]), &BTreeMap::from([(0u32, 2)])), 0);
    }

    #[test]
    fn captured_graph_state_nonzero_offset_tracking_and_selective_invalidation() {
        let json = r#"{
            "schema_version": "edge-1",
            "model": "state-offset-graph-invalidation",
            "vars": {
                "mode": { "max": 2, "graph_mode": "bucket", "buckets": [1, 2] }
            },
            "arenas": {
                "vram":     { "tier": "vram_vmm", "chunk_mib": 2 },
                "ram_back": { "tier": "host_pinned" }
            },
            "states": {
                "kv": {
                    "arena": "vram",
                    "kind": "paged_tokens",
                    "page_tokens": 16,
                    "bytes_per_token": 64,
                    "initial_pages": 4,
                    "backing_arena": "ram_back",
                    "backing_pages": 4
                },
                "other": {
                    "arena": "vram",
                    "kind": "byte_pool",
                    "min_bytes": 0,
                    "max_bytes": 65536
                }
            },
            "buffers": {},
            "modules": {
                "m": { "target": "cubin", "source": "m.cubin", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }
            },
            "ops": {
                "use_primary": {
                    "params": ["inout state@vram"],
                    "impl": { "launches": [{ "module": "m", "entry": "k", "grid": [1,1,1], "block": [32,1,1] }] }
                },
                "use_backing": {
                    "params": ["inout state@ram_back"],
                    "impl": { "launches": [{ "module": "m", "entry": "kb", "grid": [1,1,1], "block": [32,1,1] }] }
                },
                "guarded_primary": {
                    "params": ["inout state@vram"],
                    "impl": { "launches": [{ "module": "m", "entry": "kg", "grid": [1,1,1], "block": [32,1,1], "when": { "var": "mode", "min": 2, "max": 2 } }] }
                }
            },
            "programs": {
                "p_zero": {
                    "calls": [
                        { "op": "use_primary", "args": [{ "state": "kv", "offset": 0 }] },
                        { "op": "use_backing", "args": [{ "state": "kv", "offset": 16384 }] }
                    ]
                },
                "p_off_4k": {
                    "calls": [
                        { "op": "use_primary", "args": [{ "state": "kv", "offset": 4096 }] },
                        { "op": "guarded_primary", "args": [{ "state": "kv", "offset": 32768 }] }
                    ]
                },
                "p_off_8k": {
                    "calls": [
                        { "op": "use_primary", "args": [{ "state": "kv", "offset": 2048 }] },
                        { "op": "use_primary", "args": [{ "state": "kv", "offset": 8192 }] }
                    ]
                },
                "p_other": {
                    "calls": [
                        { "op": "use_primary", "args": [{ "state": "other", "offset": 4096 }] }
                    ]
                }
            }
        }"#;
        let m = Manifest::from_json_str(json).expect("parse manifest");
        let vars_mode1 = BTreeMap::from([("mode".to_string(), 1u64)]);
        let vars_mode2 = BTreeMap::from([("mode".to_string(), 2u64)]);

        let off_zero = collect_captured_state_nonzero_offsets(&m, &m.programs["p_zero"], &vars_mode1);
        assert!(
            off_zero.is_empty(),
            "offset == 0 and host backing_arena offsets must NOT trigger VMM shrink invalidation"
        );

        let off_4k = collect_captured_state_nonzero_offsets(&m, &m.programs["p_off_4k"], &vars_mode1);
        assert_eq!(
            off_4k,
            BTreeMap::from([("kv".to_string(), 4096u64)]),
            "when-disabled launch must not raise recorded max offset"
        );
        let off_4k_mode2 = collect_captured_state_nonzero_offsets(&m, &m.programs["p_off_4k"], &vars_mode2);
        assert_eq!(off_4k_mode2, BTreeMap::from([("kv".to_string(), 32768u64)]));

        let off_8k = collect_captured_state_nonzero_offsets(&m, &m.programs["p_off_8k"], &vars_mode1);
        assert_eq!(off_8k, BTreeMap::from([("kv".to_string(), 8192u64)]));

        let off_other = collect_captured_state_nonzero_offsets(&m, &m.programs["p_other"], &vars_mode1);
        assert_eq!(off_other, BTreeMap::from([("other".to_string(), 4096u64)]));

        let mut cache: BTreeMap<&str, BTreeMap<String, u64>> =
            BTreeMap::from([("p_zero", off_zero), ("p_off_4k", off_4k), ("p_off_8k", off_8k), ("p_other", off_other)]);

        // 1. Shrink `kv` to 16384 (`actual > max_off` for all): zero invalidations.
        assert_eq!(retain_graphs_for_state_active_bytes(&mut cache, |v| v, "kv", 16384), 0);
        assert_eq!(cache.len(), 4);

        // 2. Shrink `kv` to 8192 (`actual == max_off` for `p_off_8k`, `actual > 4096` for `p_off_4k`):
        //    ONLY `p_off_8k` is invalidated!
        assert_eq!(retain_graphs_for_state_active_bytes(&mut cache, |v| v, "kv", 8192), 1);
        assert!(!cache.contains_key("p_off_8k"));
        assert!(cache.contains_key("p_off_4k"));
        assert!(cache.contains_key("p_zero"));
        assert!(cache.contains_key("p_other"));

        // 3. Shrink `kv` to 2048 (`actual < max_off` for `p_off_4k`): ONLY `p_off_4k` is invalidated!
        assert_eq!(retain_graphs_for_state_active_bytes(&mut cache, |v| v, "kv", 2048), 1);
        assert!(!cache.contains_key("p_off_4k"));
        assert!(cache.contains_key("p_zero"));
        assert!(cache.contains_key("p_other"));

        // 4. Shrink `kv` to 0: `p_zero` (`offset == 0`) and `p_other` remain cached!
        assert_eq!(retain_graphs_for_state_active_bytes(&mut cache, |v| v, "kv", 0), 0);
        assert!(cache.contains_key("p_zero"));
        assert!(cache.contains_key("p_other"));
    }
}
