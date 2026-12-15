//! `kern-edge verify`: pure-CPU Fail-Closed static manifest, artifact, weight, `.so` ABI, and `Protocol` verifier.

use std::collections::BTreeMap;
use std::path::Path;

use kern_edge_exec::module::LoadedCpuSo;
use kern_edge_manifest::{
    safetensors_sources_digest, sha256_hex, verify, verify_artifacts_with_context, ArtifactCheckOptions, ConstValue,
    Fill, KewFingerprintContext, Launch, LaunchArg, MachineConfig, Manifest, ModuleAbiHook, ModuleLaunch, ModuleSpec,
    ModuleTarget, OpSpec, PackPlan, Protocol,
};

use crate::common::format_json_output;

pub struct VerifyOpts<'a> {
    pub manifest: &'a Path,
    pub machine: Option<&'a Path>,
    pub kernels: Option<&'a Path>,
    pub weights: Option<&'a Path>,
    pub draft_weights: Option<&'a Path>,
    pub kew_cache: Option<&'a Path>,
    pub no_protocol: bool,
    pub json: bool,
}

fn expected_cpu_args_pack_size(
    manifest: &Manifest,
    op_name: &str,
    op: &OpSpec,
    ml: &ModuleLaunch,
) -> Result<u32, String> {
    match ml.args.as_deref() {
        Some([LaunchArg::Pack { pack }]) => {
            let plan = PackPlan::from_pack_with_manifest(pack, &op.params, manifest)
                .map_err(|e| format!("cpu_cabi op `{op_name}` pack plan error: {e}"))?;
            Ok(plan.size)
        }
        Some(_) => Err(format!("cpu_cabi op `{op_name}` launch args must be omitted or a single `pack` object")),
        None => {
            let mut size: usize = 0;
            let mut max_align: usize = 1;
            for pt in &op.params {
                let sz = pt.size_bytes() as usize;
                let align = sz.clamp(1, 8);
                max_align = max_align.max(align);
                let pad = (align - (size % align)) % align;
                size = size
                    .checked_add(pad)
                    .and_then(|v| v.checked_add(sz))
                    .ok_or_else(|| format!("cpu_cabi op `{op_name}` C-struct size overflow"))?;
            }
            let tail_pad = (max_align - (size % max_align)) % max_align;
            size =
                size.checked_add(tail_pad).ok_or_else(|| format!("cpu_cabi op `{op_name}` C-struct size overflow"))?;
            u32::try_from(size).map_err(|_| format!("cpu_cabi op `{op_name}` C-struct size {size} exceeds u32"))
        }
    }
}

/// Pure-CPU `cpu_cabi` `.so` ABI verifier hook (zero GPU required, zero `unsafe` in `kern-edge-cli`):
/// validates `kern_edge_cpu_abi_version() == 1`, resolves every manifest op entry symbol via
/// [`LoadedCpuSo`], and checks optional `<entry>__abi_args_size` against the manifest pack plan.
fn verify_cpu_cabi_module_abi(
    manifest: &Manifest,
    kernels_dir: &Path,
    mname: &str,
    mspec: &ModuleSpec,
) -> Result<(), String> {
    if mspec.target != ModuleTarget::CpuCabi {
        return Ok(());
    }
    let mut loaded = LoadedCpuSo::load(mname, mspec, kernels_dir).map_err(|e| e.to_string())?;
    for (op_name, op) in &manifest.ops {
        for launch in &op.implementation.launches {
            let Launch::Module(ml) = launch else { continue };
            if ml.module != mname {
                continue;
            }
            let _ = loaded.get_op(&ml.entry).map_err(|e| format!("op `{op_name}`: {e}"))?;
            if let Some(actual_size) = loaded.get_op_abi_args_size(&ml.entry) {
                let expected_size = expected_cpu_args_pack_size(manifest, op_name, op, ml)?;
                if actual_size != expected_size {
                    return Err(format!(
                        "op `{op_name}` ({mname}::{}): ABI pack size mismatch (manifest expects {expected_size} B, .so reports {actual_size} B)",
                        ml.entry
                    ));
                }
            }
        }
    }
    Ok(())
}

pub fn run(opts: VerifyOpts<'_>) -> Result<(), String> {
    let manifest_bytes =
        std::fs::read(opts.manifest).map_err(|e| format!("read manifest `{}`: {e}", opts.manifest.display()))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let manifest_str = std::str::from_utf8(&manifest_bytes)
        .map_err(|e| format!("manifest `{}` is not valid UTF-8: {e}", opts.manifest.display()))?;
    let m = Manifest::from_json_str(manifest_str).map_err(|e| e.to_string())?;
    let cfg = match opts.machine {
        Some(path) => Some(MachineConfig::from_file(path).map_err(|e| e.to_string())?),
        None => None,
    };

    let verified = verify(&m, cfg.as_ref()).map_err(|report| report.to_string())?;
    let proto_res = Protocol::check_with_machine(&verified, cfg.as_ref());

    let has_artifacts =
        opts.kernels.is_some() || opts.weights.is_some() || opts.draft_weights.is_some() || opts.kew_cache.is_some();
    if has_artifacts {
        let resolved_calib: BTreeMap<String, ConstValue> = match cfg.as_ref() {
            Some(c) => c.resolve_calib(&m.calib).map_err(|e| e.to_string())?,
            None => m.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect(),
        };
        let source_digest = safetensors_sources_digest(opts.weights, opts.draft_weights)?;
        let kew_ctx =
            KewFingerprintContext { resolved_calib: Some(&resolved_calib), source_digest: source_digest.as_deref() };

        let manifest_ref = verified.manifest();
        let cpu_abi_hook = |mname: &str, mspec: &ModuleSpec, _path: &Path| -> Result<(), String> {
            let Some(kdir) = opts.kernels else {
                return Ok(());
            };
            verify_cpu_cabi_module_abi(manifest_ref, kdir, mname, mspec)
        };
        let module_abi_hook: Option<&ModuleAbiHook<'_>> = opts.kernels.map(|_| &cpu_abi_hook as &ModuleAbiHook<'_>);

        verify_artifacts_with_context(
            &verified,
            &ArtifactCheckOptions {
                kernels_dir: opts.kernels,
                weights_dir: opts.weights,
                draft_weights_dir: opts.draft_weights,
                kew_cache_dir: opts.kew_cache,
                machine: cfg.as_ref(),
                manifest_sha256: Some(&manifest_sha256),
                module_abi_hook,
            },
            &kew_ctx,
        )
        .map_err(|report| report.to_string())?;
    }

    let declares_step_programs = m.programs.values().any(|p| p.step.is_some());
    if declares_step_programs && !opts.no_protocol {
        if let Err(ref proto_err) = proto_res {
            return Err(format!(
                "serving Protocol check failed (pass `--no-protocol` to skip protocol validation):\n{proto_err}"
            ));
        }
    }

    let protocol_json = match &proto_res {
        Ok(p) => serde_json::json!({
            "valid": true,
            "prefill": p.prefill.as_ref().map(|x| &x.name),
            "decode": p.decode.as_ref().map(|x| &x.name),
            "spec_decode": p.spec_decode.iter().map(|x| &x.name).collect::<Vec<_>>(),
            "draft": p.draft_program,
            "encode_vision": p.encode_vision_program,
            "auxiliary": p.auxiliary_programs,
            "logits": p.fills.get(&Fill::Logits).map(|x| &x.name),
            "total_tokens_var": p.total_tokens.as_ref().map(|v| &v.name),
            "num_seqs_var": p.num_seqs.as_ref().map(|v| &v.name),
            "max_context_var": p.max_context.as_ref().map(|v| &v.name),
            "kv_state": p.kv_state,
            "per_seq_state": p.per_seq_state,
            "byte_pool_state": p.byte_pool_state,
            "moe": p.moe,
            "chat": p.chat,
        }),
        Err(e) => serde_json::json!({
            "valid": false,
            "skipped": opts.no_protocol,
            "notes": e.errors,
        }),
    };

    let summary = serde_json::json!({
        "status": "ok",
        "schema_version": m.schema_version,
        "model": m.model,
        "manifest_sha256": manifest_sha256,
        "arenas": m.arenas.len(),
        "states": m.states.len(),
        "buffers": m.buffers.len(),
        "modules": m.modules.len(),
        "artifacts_verified": has_artifacts,
        "kew_cache_verified": opts.kew_cache.is_some(),
        "draft_weights_verified": opts.draft_weights.is_some(),
        "ops": m.ops.len(),
        "workers": m.workers.len(),
        "programs": m.programs.len(),
        "protocol": protocol_json,
    });

    println!("{}", format_json_output(&summary, opts.json)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static VERIFY_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn compile_test_so(dir: &Path, name: &str, c_src: &str) -> Option<(std::path::PathBuf, String)> {
        let c_path = dir.join(format!("{name}.c"));
        let so_path = dir.join(format!("{name}.so"));
        std::fs::write(&c_path, c_src).expect("write c source");
        let status =
            Command::new("gcc").args(["-shared", "-fPIC", "-O2", "-o"]).arg(&so_path).arg(&c_path).status().ok()?;
        if !status.success() {
            return None;
        }
        let sha = kern_edge_manifest::sha256_file(&so_path).expect("sha256 .so");
        Some((so_path, sha))
    }

    fn write_cpu_only_manifest(dir: &Path, so_file: &str, so_sha: &str) -> std::path::PathBuf {
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "verify-abi-test",
            "arenas": {
                "host": {
                    "tier": "host_pinned",
                    "numa": "gpu_local",
                    "pin_strategy": "pin_after_fill",
                    "respect_ram_budget": false
                }
            },
            "buffers": {
                "buf_in": { "arena": "host", "kind": "input", "dtype": "f32", "shape": [4] },
                "buf_out": { "arena": "host", "kind": "output", "dtype": "f32", "shape": [4] }
            },
            "modules": {
                "cpu_mod": { "target": "cpu_cabi", "source": so_file, "sha256": so_sha }
            },
            "ops": {
                "cpu_copy": {
                    "params": ["in buffer<f32>", "out buffer<f32>"],
                    "impl": {
                        "launches": [{
                            "module": "cpu_mod",
                            "entry": "cpu_copy_op"
                        }]
                    }
                }
            },
            "programs": {
                "run_cpu": {
                    "graph": false,
                    "calls": [{
                        "label": "c0",
                        "op": "cpu_copy",
                        "args": [{ "buf": "buf_in" }, { "buf": "buf_out" }]
                    }]
                }
            }
        });
        let mpath = dir.join("manifest.json");
        std::fs::write(&mpath, serde_json::to_string_pretty(&raw).unwrap()).expect("write manifest");
        mpath
    }

    #[test]
    fn verify_cpu_cabi_abi_hook_validates_version_entry_and_args_size_without_gpu() {
        let seq = VERIFY_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kern-edge-verify-abi-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        // 1. Valid `.so` with ABI v1, matching entry, and matching `__abi_args_size` (2 ptrs = 16 B).
        let Some((_, good_sha)) = compile_test_so(
            &dir,
            "good",
            r#"
            #include <stdint.h>
            uint32_t kern_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 16u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        ) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let good_manifest = write_cpu_only_manifest(&dir, "good.so", &good_sha);
        run(VerifyOpts {
            manifest: &good_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            kew_cache: None,
            no_protocol: true,
            json: true,
        })
        .expect("valid cpu_cabi .so must pass pure-CPU verify");

        // 2. Broken `.so` missing `kern_edge_cpu_abi_version`.
        let (_, missing_ver_sha) = compile_test_so(
            &dir,
            "missing_ver",
            r#"
            #include <stdint.h>
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile missing_ver");
        let mv_manifest = write_cpu_only_manifest(&dir, "missing_ver.so", &missing_ver_sha);
        let err_mv = run(VerifyOpts {
            manifest: &mv_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            kew_cache: None,
            no_protocol: true,
            json: true,
        })
        .unwrap_err();
        assert!(err_mv.contains("kern_edge_cpu_abi_version"), "expected ABI version error, got: {err_mv}");

        // 3. Broken `.so` with wrong ABI version (99).
        let (_, bad_ver_sha) = compile_test_so(
            &dir,
            "bad_ver",
            r#"
            #include <stdint.h>
            uint32_t kern_edge_cpu_abi_version(void) { return 99u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile bad_ver");
        let bv_manifest = write_cpu_only_manifest(&dir, "bad_ver.so", &bad_ver_sha);
        let err_bv = run(VerifyOpts {
            manifest: &bv_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            kew_cache: None,
            no_protocol: true,
            json: true,
        })
        .unwrap_err();
        assert!(err_bv.contains("returned 99"), "expected ABI version mismatch, got: {err_bv}");

        // 4. Broken `.so` missing declared entry symbol `cpu_copy_op`.
        let (_, missing_entry_sha) = compile_test_so(
            &dir,
            "missing_entry",
            r#"
            #include <stdint.h>
            uint32_t kern_edge_cpu_abi_version(void) { return 1u; }
            "#,
        )
        .expect("compile missing_entry");
        let me_manifest = write_cpu_only_manifest(&dir, "missing_entry.so", &missing_entry_sha);
        let err_me = run(VerifyOpts {
            manifest: &me_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            kew_cache: None,
            no_protocol: true,
            json: true,
        })
        .unwrap_err();
        assert!(err_me.contains("cpu_copy_op"), "expected missing entry error, got: {err_me}");

        // 5. Broken `.so` with mismatched `__abi_args_size` (reports 24 B vs manifest 16 B).
        let (_, bad_size_sha) = compile_test_so(
            &dir,
            "bad_size",
            r#"
            #include <stdint.h>
            uint32_t kern_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 24u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile bad_size");
        let bs_manifest = write_cpu_only_manifest(&dir, "bad_size.so", &bad_size_sha);
        let err_bs = run(VerifyOpts {
            manifest: &bs_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            kew_cache: None,
            no_protocol: true,
            json: true,
        })
        .unwrap_err();
        assert!(err_bs.contains("ABI pack size mismatch"), "expected pack size error, got: {err_bs}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
