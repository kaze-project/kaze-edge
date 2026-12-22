//! `kaze-edge verify`: pure-CPU Fail-Closed static manifest, artifact, weight, `.so` ABI, and `Protocol` verifier.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use kaze_edge_exec::module::LoadedCpuSo;
use kaze_edge_manifest::{
    safetensors_sources_digest_with_overlays, sha256_hex, verify_artifacts_detailed, verify_with_gpu_ordinals,
    AbiMismatch, Arena, ArtifactCheckOptions, ConstValue, Fill, KewFingerprintContext, Launch, LaunchArg, LogitsLayout,
    MachineConfig, Manifest, ModuleAbiHook, ModuleLaunch, ModuleSpec, ModuleTarget, OpSpec, PackPlan, Protocol,
    ProtocolError,
};

use kaze_edge_runtime::format_json_output;

pub struct VerifyOpts<'a> {
    pub gpu_ordinals: &'a [u32],
    pub manifest: &'a Path,
    pub machine: Option<&'a Path>,
    pub kernels: Option<&'a Path>,
    pub weights: Option<&'a Path>,
    pub draft_weights: Option<&'a Path>,
    pub weight_overlays: &'a [(String, PathBuf)],
    pub kew_cache: Option<&'a Path>,
    pub check_abi: bool,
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
            let plan = PackPlan::from_launch_pack(pack, &op.params, manifest, ml.when.as_ref())
                .map_err(|e| format!("cpu_cabi op `{op_name}` pack plan error: {e}"))?;
            Ok(plan.size)
        }
        Some(_) => Err(format!("cpu_cabi op `{op_name}` launch args must be omitted or a single `pack` object")),
        None => {
            let mut size: usize = 0;
            let mut max_align: usize = 1;
            for pt in &op.params {
                let sz = pt.size_bytes() as usize;
                let align = match sz {
                    0 | 1 => 1,
                    2 => 2,
                    3 | 4 => 4,
                    _ => 8,
                };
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

fn logits_layout_str(layout: LogitsLayout) -> &'static str {
    match layout {
        LogitsLayout::SingleRow => "single_row",
        LogitsLayout::PerSeqLastToken => "per_seq_last_token",
        LogitsLayout::PerToken => "per_token",
    }
}

fn host_elf_machine() -> Option<u16> {
    match std::env::consts::ARCH {
        "x86_64" => Some(62),   // EM_X86_64
        "aarch64" => Some(183), // EM_AARCH64
        _ => None,
    }
}

/// Reads the ELF `e_machine` field (bytes 18..20 in little-endian ELF) without `dlopen`.
fn read_elf_machine(path: &Path) -> Option<u16> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut hdr = [0u8; 20];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != b"\x7fELF" {
        return None;
    }
    Some(u16::from_le_bytes([hdr[18], hdr[19]]))
}

/// Pure-CPU `cpu_cabi` `.so` ABI verifier hook (zero GPU required, zero `unsafe` in `kaze-edge-cli`):
/// validates `path` directly (invoked for BOTH `mspec.source` and every `mspec.arch_sources` entry),
/// skipping cross-architecture ELF binaries with a warning, and for host-matching `.so` binaries
/// verifies `kaze_edge_cpu_abi_version() == 1`, resolves every declared op entry symbol via
/// [`LoadedCpuSo`], and checks optional `<entry>__abi_args_size` against the manifest pack plan.
fn verify_cpu_cabi_path_abi(
    manifest: &Manifest,
    mname: &str,
    mspec: &ModuleSpec,
    path: &Path,
    warnings: &RefCell<Vec<String>>,
    abi_mismatches: &RefCell<Vec<AbiMismatch>>,
) -> Result<(), String> {
    if mspec.target != ModuleTarget::CpuCabi {
        return Ok(());
    }
    if let (Some(host_em), Some(file_em)) = (host_elf_machine(), read_elf_machine(path)) {
        if file_em != host_em {
            warnings.borrow_mut().push(format!(
                "module `{mname}` (`{}`): skipped host dlopen ABI probe for cross-architecture ELF e_machine={file_em} (host={host_em})",
                path.display()
            ));
            return Ok(());
        }
    }
    let mut loaded = LoadedCpuSo::load_verified_path(mname, path).map_err(|e| e.to_string())?;
    let mut first_err: Option<String> = None;
    for (op_name, op) in &manifest.ops {
        for launch in &op.implementation.launches {
            let Launch::Module(ml) = launch else { continue };
            if ml.module != mname {
                continue;
            }
            if let Err(e) = loaded.get_op(&ml.entry) {
                let msg = format!("op `{op_name}`: {e}");
                if first_err.is_none() {
                    first_err = Some(msg);
                }
                continue;
            }
            if let Some(actual_size) = loaded.get_op_abi_args_size(&ml.entry) {
                let expected_size = expected_cpu_args_pack_size(manifest, op_name, op, ml)?;
                if actual_size != expected_size {
                    abi_mismatches.borrow_mut().push(AbiMismatch {
                        op: op_name.clone(),
                        param_idx: 0,
                        manifest_bytes: expected_size,
                        binary_bytes: actual_size,
                        offset: 0,
                    });
                    let msg = format!(
                        "op `{op_name}` ({mname}::{}): ABI pack size mismatch in `{}` (manifest expects {expected_size} B, .so reports {actual_size} B)",
                        ml.entry,
                        path.display()
                    );
                    if first_err.is_none() {
                        first_err = Some(msg);
                    }
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(())
}

fn build_verify_summary(
    m: &Manifest,
    manifest_sha256: &str,
    proto_res: &Result<Protocol, ProtocolError>,
    opts: &VerifyOpts<'_>,
    has_artifacts: bool,
) -> serde_json::Value {
    let arena_devices: BTreeSet<u32> = m.arenas.values().filter_map(Arena::device).collect();
    let manifest_transient_states: BTreeSet<&str> =
        m.programs.values().flat_map(|p| p.transient_vmm_states.iter().map(String::as_str)).collect();

    let protocol_json = match proto_res {
        Ok(p) => serde_json::json!({
            "valid": true,
            "devices": p.devices,
            "prefill": p.prefill.as_ref().map(|x| &x.name),
            "decode": p.decode.as_ref().map(|x| &x.name),
            "spec_decode": p.spec_decode.iter().map(|x| &x.name).collect::<Vec<_>>(),
            "draft": p.draft_program,
            "encode_vision": p.encode_vision_program,
            "auxiliary": p.auxiliary_programs,
            "transient_vmm_states": p.transient_vmm_states,
            "program_transient_vmm_states": p.program_transient_vmm_states,
            "logits": p.fills.get(&Fill::Logits).map(|x| &x.name),
            "logits_layout": p.logits_layout.map(logits_layout_str),
            "has_device_sampling": p.has_device_sampling,
            "per_seq_sampling": p.per_seq_sampling,
            "total_tokens_var": p.total_tokens.as_ref().map(|v| &v.name),
            "num_seqs_var": p.num_seqs.as_ref().map(|v| &v.name),
            "max_context_var": p.max_context.as_ref().map(|v| &v.name),
            "num_media_var": p.num_media.as_ref().map(|v| &v.name),
            "media_tokens_var": p.media_tokens.as_ref().map(|v| &v.name),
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

    serde_json::json!({
        "pass": true,
        "status": "ok",
        "errors": [],
        "warnings": [],
        "abi_mismatches": [],
        "schema_version": m.schema_version,
        "model": m.model,
        "manifest_sha256": manifest_sha256,
        "devices": arena_devices,
        "transient_vmm_states": manifest_transient_states,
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
    })
}

fn failure_verify_report(
    errors: Vec<String>,
    warnings: Vec<String>,
    abi_mismatches: Vec<AbiMismatch>,
) -> serde_json::Value {
    serde_json::json!({
        "pass": false,
        "status": "error",
        "errors": errors,
        "warnings": warnings,
        "abi_mismatches": abi_mismatches,
    })
}

/// Evaluates `kaze-edge verify`, returning `(exit_code, json_report)` so both pass (`0`) and fail
/// (`1`) always carry a complete structured v1 control-plane report.
pub fn evaluate_verify(opts: &VerifyOpts<'_>) -> (i32, serde_json::Value) {
    let manifest_bytes = match std::fs::read(opts.manifest) {
        Ok(b) => b,
        Err(e) => {
            return (
                1,
                failure_verify_report(
                    vec![format!("read manifest `{}`: {e}", opts.manifest.display())],
                    vec![],
                    vec![],
                ),
            );
        }
    };
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let manifest_str = match std::str::from_utf8(&manifest_bytes) {
        Ok(s) => s,
        Err(e) => {
            return (
                1,
                failure_verify_report(
                    vec![format!("manifest `{}` is not valid UTF-8: {e}", opts.manifest.display())],
                    vec![],
                    vec![],
                ),
            );
        }
    };
    let m = match Manifest::from_json_str(manifest_str) {
        Ok(m) => m,
        Err(e) => return (1, failure_verify_report(vec![e.to_string()], vec![], vec![])),
    };
    let cfg = match opts.machine {
        Some(path) => match MachineConfig::from_file(path) {
            Ok(c) => Some(c),
            Err(e) => return (1, failure_verify_report(vec![e.to_string()], vec![], vec![])),
        },
        None => None,
    };

    let verified = match verify_with_gpu_ordinals(&m, cfg.as_ref(), opts.gpu_ordinals) {
        Ok(v) => v,
        Err(report) => {
            let errs = report.errors.iter().map(ToString::to_string).collect();
            let warns = report.warnings.iter().map(ToString::to_string).collect();
            return (1, failure_verify_report(errs, warns, report.abi_mismatches));
        }
    };
    let proto_res = Protocol::check_with_machine(&verified, cfg.as_ref());

    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut abi_mismatches: Vec<AbiMismatch> = Vec::new();

    let has_artifacts = opts.kernels.is_some()
        || opts.weights.is_some()
        || opts.draft_weights.is_some()
        || !opts.weight_overlays.is_empty()
        || opts.kew_cache.is_some();
    if opts.check_abi && opts.kernels.is_none() {
        errors.push("`--check-abi` requires `--kernels <DIR>`".to_string());
    } else if has_artifacts {
        let resolved_calib: BTreeMap<String, ConstValue> = match cfg.as_ref() {
            Some(c) => match c.resolve_calib(&m.calib) {
                Ok(rc) => rc,
                Err(e) => return (1, failure_verify_report(vec![e.to_string()], vec![], vec![])),
            },
            None => m.calib.iter().map(|(k, v)| (k.clone(), v.default)).collect(),
        };
        let standalone_base_kew =
            opts.kew_cache.is_none() && opts.weights.is_some_and(|w| w.join("index.json").is_file());
        let source_digest = if standalone_base_kew {
            None
        } else {
            match safetensors_sources_digest_with_overlays(opts.weights, opts.draft_weights, opts.weight_overlays) {
                Ok(d) => d,
                Err(e) => return (1, failure_verify_report(vec![e], vec![], vec![])),
            }
        };
        let kew_ctx =
            KewFingerprintContext { resolved_calib: Some(&resolved_calib), source_digest: source_digest.as_deref() };

        let manifest_ref = verified.manifest();
        let hook_warnings = RefCell::new(Vec::<String>::new());
        let hook_abi_mismatches = RefCell::new(Vec::<AbiMismatch>::new());
        let cpu_abi_hook = |mname: &str, mspec: &ModuleSpec, path: &Path| -> Result<(), String> {
            verify_cpu_cabi_path_abi(manifest_ref, mname, mspec, path, &hook_warnings, &hook_abi_mismatches)
        };
        let module_abi_hook: Option<&ModuleAbiHook<'_>> = opts.kernels.map(|_| &cpu_abi_hook as &ModuleAbiHook<'_>);

        let art_report = verify_artifacts_detailed(
            &verified,
            &ArtifactCheckOptions {
                kernels_dir: opts.kernels,
                weights_dir: opts.weights,
                draft_weights_dir: opts.draft_weights,
                weight_overlays: opts.weight_overlays,
                kew_cache_dir: opts.kew_cache,
                machine: cfg.as_ref(),
                check_abi: opts.check_abi,
                module_abi_hook,
            },
            &kew_ctx,
        );
        errors.extend(art_report.errors.iter().map(ToString::to_string));
        warnings.extend(art_report.warnings.iter().map(ToString::to_string));
        warnings.extend(hook_warnings.into_inner());
        abi_mismatches.extend(art_report.abi_mismatches);
        abi_mismatches.extend(hook_abi_mismatches.into_inner());
    }

    let declares_step_programs = m.programs.values().any(|p| p.step.is_some());
    if declares_step_programs && !opts.no_protocol {
        if let Err(ref proto_err) = proto_res {
            errors.push(format!(
                "serving Protocol check failed (pass `--no-protocol` to skip protocol validation): {proto_err}"
            ));
        }
    }

    if !errors.is_empty() || !abi_mismatches.is_empty() {
        return (1, failure_verify_report(errors, warnings, abi_mismatches));
    }

    let mut summary = build_verify_summary(&m, &manifest_sha256, &proto_res, opts, has_artifacts);
    summary["warnings"] = serde_json::json!(warnings);
    (0, summary)
}

pub fn run(opts: VerifyOpts<'_>) -> Result<i32, String> {
    let (code, report) = evaluate_verify(&opts);
    println!("{}", format_json_output(&report, opts.json)?);
    Ok(code)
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
        let sha = kaze_edge_manifest::sha256_file(&so_path).expect("sha256 .so");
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
        let dir = std::env::temp_dir().join(format!("kaze-edge-verify-abi-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        // 1. Valid `.so` with ABI v1, matching entry, and matching `__abi_args_size` (2 ptrs = 16 B).
        let Some((_, good_sha)) = compile_test_so(
            &dir,
            "good",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 16u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        ) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let good_manifest = write_cpu_only_manifest(&dir, "good.so", &good_sha);
        let (code_ok, rep_ok) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &good_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(code_ok, 0, "valid cpu_cabi .so must pass pure-CPU verify: {rep_ok}");
        assert_eq!(rep_ok["pass"], serde_json::json!(true));
        assert_eq!(rep_ok["errors"], serde_json::json!([]));
        assert_eq!(rep_ok["abi_mismatches"], serde_json::json!([]));

        // 2. Broken `.so` missing `kaze_edge_cpu_abi_version`.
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
        let (code_mv, rep_mv) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &mv_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(code_mv, 1);
        assert_eq!(rep_mv["pass"], serde_json::json!(false));
        assert!(rep_mv["errors"].to_string().contains("kaze_edge_cpu_abi_version"), "got: {rep_mv}");

        // 3. Broken `.so` with wrong ABI version (99).
        let (_, bad_ver_sha) = compile_test_so(
            &dir,
            "bad_ver",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 99u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile bad_ver");
        let bv_manifest = write_cpu_only_manifest(&dir, "bad_ver.so", &bad_ver_sha);
        let (code_bv, rep_bv) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &bv_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(code_bv, 1);
        assert!(rep_bv["errors"].to_string().contains("returned 99"), "got: {rep_bv}");

        // 4. Broken `.so` missing declared entry symbol `cpu_copy_op`.
        let (_, missing_entry_sha) = compile_test_so(
            &dir,
            "missing_entry",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
            "#,
        )
        .expect("compile missing_entry");
        let me_manifest = write_cpu_only_manifest(&dir, "missing_entry.so", &missing_entry_sha);
        let (code_me, rep_me) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &me_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(code_me, 1);
        assert!(rep_me["errors"].to_string().contains("cpu_copy_op"), "got: {rep_me}");

        // 5. Broken `.so` with mismatched `__abi_args_size` (reports 24 B vs manifest 16 B).
        let (_, bad_size_sha) = compile_test_so(
            &dir,
            "bad_size",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 24u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile bad_size");
        let bs_manifest = write_cpu_only_manifest(&dir, "bad_size.so", &bad_size_sha);
        let (code_bs, rep_bs) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &bs_manifest,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(code_bs, 1);
        assert_eq!(rep_bs["pass"], serde_json::json!(false));
        assert!(rep_bs["errors"].to_string().contains("ABI pack size mismatch"), "got: {rep_bs}");
        assert_eq!(rep_bs["abi_mismatches"][0]["op"], "cpu_copy");
        assert_eq!(rep_bs["abi_mismatches"][0]["manifest_bytes"], 16);
        assert_eq!(rep_bs["abi_mismatches"][0]["binary_bytes"], 24);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_cpu_cabi_abi_hook_checks_both_primary_source_and_all_arch_sources() {
        let seq = VERIFY_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kaze-edge-verify-arch-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let Some((_, primary_good_sha)) = compile_test_so(
            &dir,
            "primary_good",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 16u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        ) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let (_, primary_bad_sha) = compile_test_so(
            &dir,
            "primary_bad",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 99u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile primary_bad");
        let (_, native_good_sha) = compile_test_so(
            &dir,
            "native_good",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 16u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile native_good");
        let (_, native_bad_sha) = compile_test_so(
            &dir,
            "native_bad",
            r#"
            #include <stdint.h>
            uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
            uint32_t cpu_copy_op__abi_args_size(void) { return 32u; }
            int32_t cpu_copy_op(const void* ctx, const void* args) { (void)ctx; (void)args; return 0; }
            "#,
        )
        .expect("compile native_bad");

        // Cross-arch ELF stub (e_machine = 183 on x86_64, 62 on aarch64) emits warning instead of dlopen error.
        let mut cross_elf = vec![0u8; 64];
        cross_elf[0..4].copy_from_slice(b"\x7fELF");
        cross_elf[4] = 2;
        cross_elf[5] = 1;
        let other_em: u16 = if host_elf_machine() == Some(62) { 183 } else { 62 };
        cross_elf[18..20].copy_from_slice(&other_em.to_le_bytes());
        std::fs::write(dir.join("cross_arch.so"), &cross_elf).unwrap();
        let cross_sha = sha256_hex(&cross_elf);

        let write_arch_manifest =
            |tag: &str, primary_file: &str, primary_sha: &str, arch_file: &str, arch_sha: &str| {
                let raw = serde_json::json!({
                    "schema_version": "edge-1",
                    "model": "verify-arch-sources-test",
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
                        "cpu_mod": {
                            "target": "cpu_cabi",
                            "source": primary_file,
                            "sha256": primary_sha,
                            "arch_sources": {
                                "avx2": { "source": arch_file, "sha256": arch_sha },
                                "cross": { "source": "cross_arch.so", "sha256": cross_sha }
                            }
                        }
                    },
                    "ops": {
                        "cpu_copy": {
                            "params": ["in buffer<f32>", "out buffer<f32>"],
                            "impl": {
                                "launches": [{ "module": "cpu_mod", "entry": "cpu_copy_op" }]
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
                let path = dir.join(format!("manifest_{tag}.json"));
                std::fs::write(&path, serde_json::to_string_pretty(&raw).unwrap()).expect("write manifest");
                path
            };

        // 1. Valid primary + valid arch_sources + cross-arch warning -> PASS (exit 0) with 1 warning.
        let good_m =
            write_arch_manifest("good", "primary_good.so", &primary_good_sha, "native_good.so", &native_good_sha);
        let (c1, r1) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &good_m,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(c1, 0, "valid primary + arch_sources must pass: {r1}");
        assert_eq!(r1["warnings"].as_array().unwrap().len(), 1);

        // 2. Valid primary + broken arch_sources -> FAIL with structured `abi_mismatches`.
        let bad_arch_m =
            write_arch_manifest("bad_arch", "primary_good.so", &primary_good_sha, "native_bad.so", &native_bad_sha);
        let (c2, r2) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &bad_arch_m,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(c2, 1);
        assert_eq!(r2["pass"], serde_json::json!(false));
        assert_eq!(r2["abi_mismatches"][0]["manifest_bytes"], 16);
        assert_eq!(r2["abi_mismatches"][0]["binary_bytes"], 32);

        // 3. Broken primary + valid arch_sources -> FAIL catching broken primary `source`.
        let bad_prim_m =
            write_arch_manifest("bad_prim", "primary_bad.so", &primary_bad_sha, "native_good.so", &native_good_sha);
        let (c3, r3) = evaluate_verify(&VerifyOpts {
            gpu_ordinals: &[],
            manifest: &bad_prim_m,
            machine: None,
            kernels: Some(&dir),
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: true,
            no_protocol: true,
            json: true,
        });
        assert_eq!(c3, 1);
        assert!(r3["errors"].to_string().contains("returned 99"), "broken primary must be caught: {r3}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_summary_includes_devices_logits_layout_per_seq_sampling_vision_and_transient_vmm() {
        let raw = serde_json::json!({
            "schema_version": "edge-1",
            "model": "verify-summary-test",
            "chat": {
                "tool_parser": "json_array",
                "reasoning_parser": "think_tags",
                "media_placeholder_token": "<|vision_pad|>"
            },
            "arenas": {
                "vram0": { "tier": "vram_static", "device": 0 },
                "vram1": { "tier": "vram_static", "device": 1 },
                "elastic0": { "tier": "vram_vmm", "chunk_mib": 64, "min_mib": 0, "device": 0 }
            },
            "vars": {
                "tokens": { "max": 16, "role": "total_tokens", "graph_mode": "dynamic" },
                "seqs": { "max": 4, "role": "num_seqs", "graph_mode": "bucket", "buckets": [1, 2, 4] },
                "max_ctx": { "max": 1024, "role": "max_context", "graph_mode": "dynamic" },
                "n_media": { "max": 4, "role": "num_media", "graph_mode": "dynamic" },
                "m_tokens": { "max": 16, "role": "media_tokens", "graph_mode": "dynamic" }
            },
            "states": {
                "vision_ws": { "kind": "byte_pool", "arena": "elastic0", "min_bytes": 0, "max_bytes": 67_108_864 }
            },
            "buffers": {
                "in_toks": { "arena": "vram0", "kind": "input", "dtype": "i32", "shape": ["tokens"], "fill": "input_tokens" },
                "in_pos": { "arena": "vram0", "kind": "input", "dtype": "i32", "shape": ["tokens"], "fill": "position" },
                "in_seq": { "arena": "vram0", "kind": "input", "dtype": "i32", "shape": ["seqs"], "fill": "seq_len" },
                "in_temp": { "arena": "vram0", "kind": "input", "dtype": "f32", "shape": ["seqs"], "fill": "temperature" },
                "in_topp": { "arena": "vram0", "kind": "input", "dtype": "f32", "shape": ["seqs"], "fill": "top_p" },
                "in_topk": { "arena": "vram0", "kind": "input", "dtype": "i32", "shape": ["seqs"], "fill": "top_k" },
                "in_minp": { "arena": "vram0", "kind": "input", "dtype": "f32", "shape": ["seqs"], "fill": "min_p" },
                "in_seed": { "arena": "vram0", "kind": "input", "dtype": "i64", "shape": ["seqs"], "fill": "seed" },
                "media_px": { "arena": "vram0", "kind": "input", "dtype": "u8", "shape": [64], "fill": "media_pixels" },
                "media_emb": { "arena": "vram0", "kind": "workspace", "dtype": "f16", "shape": ["m_tokens", 16], "fill": "media_embeds" },
                "dev1_buf": { "arena": "vram1", "kind": "workspace", "dtype": "f16", "shape": ["seqs", 16] },
                "out_logits": { "arena": "vram0", "kind": "output", "dtype": "f32", "shape": ["seqs", 32], "fill": "logits" },
                "out_toks": { "arena": "vram0", "kind": "output", "dtype": "i32", "shape": ["seqs"], "fill": "output_tokens" }
            },
            "modules": {
                "gpu0": { "target": "cubin", "source": "g0.cubin", "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
            },
            "ops": {
                "vis_op": {
                    "params": ["in buffer<u8>@vram0", "inout state@elastic0", "out buffer<f16>@vram0", "u32"],
                    "impl": { "launches": [{ "module": "gpu0", "entry": "vis_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                },
                "dec_op": {
                    "params": [
                        "in buffer<i32>@vram0",
                        "in buffer<i32>@vram0",
                        "in buffer<i32>@vram0",
                        "in buffer<f32>@vram0",
                        "in buffer<f32>@vram0",
                        "in buffer<i32>@vram0",
                        "in buffer<f32>@vram0",
                        "in buffer<i64>@vram0",
                        "out buffer<f32>@vram0",
                        "out buffer<i32>@vram0",
                        "u32"
                    ],
                    "impl": { "launches": [{ "module": "gpu0", "entry": "dec_k", "grid": [1, 1, 1], "block": [32, 1, 1] }] }
                },
                "peer_op": {
                    "params": ["in buffer<f16>@vram0", "out buffer<f16>@vram1", "u64"],
                    "impl": { "launches": [{ "entry": "extern:peer_copy" }] }
                }
            },
            "programs": {
                "encode_vision": {
                    "role": "encode_vision",
                    "graph": false,
                    "transient_vmm_states": ["vision_ws"],
                    "calls": [{
                        "op": "vis_op",
                        "args": [{ "buf": "media_px" }, { "state": "vision_ws" }, { "buf": "media_emb" }, { "var": "n_media" }]
                    }]
                },
                "decode": {
                    "graph": false,
                    "step": { "max_seqs": 4, "tokens_per_seq": 1 },
                    "calls": [
                        { "op": "peer_op", "args": [{ "buf": "media_emb" }, { "buf": "dev1_buf" }, { "u64": 32 }] },
                        {
                            "op": "dec_op",
                            "args": [
                                { "buf": "in_toks" },
                                { "buf": "in_pos" },
                                { "buf": "in_seq" },
                                { "buf": "in_temp" },
                                { "buf": "in_topp" },
                                { "buf": "in_topk" },
                                { "buf": "in_minp" },
                                { "buf": "in_seed" },
                                { "buf": "out_logits" },
                                { "buf": "out_toks" },
                                { "var": "max_ctx" }
                            ]
                        }
                    ]
                }
            }
        });
        let m = Manifest::from_json_str(&raw.to_string()).expect("parse manifest");
        let verified = kaze_edge_manifest::verify(&m, None).expect("verify manifest");
        let proto_res = Protocol::check(&verified);
        let opts = VerifyOpts {
            gpu_ordinals: &[],
            manifest: Path::new("manifest.json"),
            machine: None,
            kernels: None,
            weights: None,
            draft_weights: None,
            weight_overlays: &[],
            kew_cache: None,
            check_abi: false,
            no_protocol: false,
            json: true,
        };
        let summary = build_verify_summary(&m, "deadbeef", &proto_res, &opts, false);
        assert_eq!(summary["devices"], serde_json::json!([0, 1]));
        assert_eq!(summary["transient_vmm_states"], serde_json::json!(["vision_ws"]));
        assert_eq!(summary["protocol"]["valid"], serde_json::json!(true));
        assert_eq!(summary["protocol"]["devices"], serde_json::json!([0, 1]));
        assert_eq!(summary["protocol"]["logits_layout"], serde_json::json!("per_seq_last_token"));
        assert_eq!(summary["protocol"]["per_seq_sampling"], serde_json::json!(true));
        assert_eq!(summary["protocol"]["encode_vision"], serde_json::json!("encode_vision"));
        assert_eq!(summary["protocol"]["transient_vmm_states"], serde_json::json!(["vision_ws"]));
        assert_eq!(summary["protocol"]["num_media_var"], serde_json::json!("n_media"));
        assert_eq!(summary["protocol"]["media_tokens_var"], serde_json::json!("m_tokens"));
    }
}
