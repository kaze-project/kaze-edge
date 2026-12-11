//! `kern-edge verify`: pure-CPU Fail-Closed static manifest, artifact, weight, and `Protocol` verifier.

use std::path::Path;

use kern_edge_manifest::{
    sha256_hex, verify, verify_artifacts_with_options, ArtifactCheckOptions, Fill, MachineConfig, Manifest, Protocol,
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
        verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                kernels_dir: opts.kernels,
                weights_dir: opts.weights,
                draft_weights_dir: opts.draft_weights,
                kew_cache_dir: opts.kew_cache,
                machine: cfg.as_ref(),
                manifest_sha256: Some(&manifest_sha256),
                module_abi_hook: None,
            },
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
