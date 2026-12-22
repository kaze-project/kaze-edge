use super::*;

// ---------------------------------------------------------------------------
// Rule 8: Binary & Storage Reconciliation (`verify_artifacts`)
// ---------------------------------------------------------------------------

/// Hook callback type for external ABI/SASS inspection (e.g. `cuFuncGetParamInfo` or `cuobjdump`).
pub type ModuleAbiHook<'a> = dyn Fn(&str, &ModuleSpec, &Path) -> Result<(), String> + 'a;

/// Configuration for [`verify_artifacts_with_options`].
#[derive(Default)]
pub struct ArtifactCheckOptions<'a> {
    pub kernels_dir: Option<&'a Path>,
    pub weights_dir: Option<&'a Path>,
    pub draft_weights_dir: Option<&'a Path>,
    /// Optional additional named `.safetensors` weight overlays (`(prefix, dir)`, e.g. `("vision::", dir)`).
    pub weight_overlays: &'a [(String, PathBuf)],
    pub kew_cache_dir: Option<&'a Path>,
    pub machine: Option<&'a MachineConfig>,
    pub module_abi_hook: Option<&'a ModuleAbiHook<'a>>,
    /// When `true`, strictly enforce offline ELF64 `.cubin` `.nv.info.<entry>` ABI verification
    /// across both `source` and every `arch_sources` entry.
    pub check_abi: bool,
}

/// Rule 8: Verifies compiled module artifacts (existence, SHA-256, ELF magic) and
/// storage bindings (`.kew` 4096B offset/length alignment for `nvme_direct`, tensor
/// existence in `.kew` / `.safetensors` headers). Pure CPU — zero GPU calls.
pub fn verify_artifacts(
    verified: &Verified,
    kernels_dir: Option<&Path>,
    weights_dir: Option<&Path>,
) -> Result<(), VerifyReport> {
    verify_artifacts_with_options(verified, &ArtifactCheckOptions { kernels_dir, weights_dir, ..Default::default() })
}

/// Extended Rule 8 artifact verifier supporting `machine.toml`, selective `.kew` caches,
/// `draft::` weight overlays, manifest SHA-256 checks, and optional ABI/SASS hooks.
pub fn verify_artifacts_with_options(verified: &Verified, opts: &ArtifactCheckOptions<'_>) -> Result<(), VerifyReport> {
    verify_artifacts_with_context(verified, opts, &KewFingerprintContext::default())
}

/// Extended Rule 8 artifact verifier accepting an explicit [`KewFingerprintContext`] (resolved
/// calibration map and/or precomputed `.safetensors` source digest) for strict `.kew` staleness
/// checks.
pub fn verify_artifacts_with_context(
    verified: &Verified,
    opts: &ArtifactCheckOptions<'_>,
    kew_ctx: &KewFingerprintContext<'_>,
) -> Result<(), VerifyReport> {
    let report = verify_artifacts_detailed(verified, opts, kew_ctx);
    if report.is_empty() {
        Ok(())
    } else {
        Err(report)
    }
}

/// Detailed Rule 8 artifact verifier returning the complete [`VerifyReport`] (including
/// non-fatal `warnings` and structured `abi_mismatches`) on both pass and fail.
pub fn verify_artifacts_detailed(
    verified: &Verified,
    opts: &ArtifactCheckOptions<'_>,
    kew_ctx: &KewFingerprintContext<'_>,
) -> VerifyReport {
    let manifest = verified.manifest();
    let mut report = VerifyReport::new();

    // 1. Modules: existence, relative path safety, SHA-256, ELF magic, offline cubin `.nv.info` ABI, optional ABI hook
    if let Some(kdir) = opts.kernels_dir {
        verify_modules_dir(manifest, kdir, opts.module_abi_hook, opts.check_abi, &mut report);
    }

    let weights_is_kew = opts.weights_dir.is_some_and(|w| w.join(KEW_INDEX_FILENAME).is_file());
    let has_overlays = opts.draft_weights_dir.is_some() || !opts.weight_overlays.is_empty();
    let mut overlay_prefixes: Vec<&str> = Vec::new();
    if opts.draft_weights_dir.is_some() {
        overlay_prefixes.push("draft::");
    }
    for (prefix, _) in opts.weight_overlays {
        overlay_prefixes.push(prefix.as_str());
    }

    // 2. Optional selective or full `.kew` cache directory
    let mut kew_covered: BTreeSet<String> = BTreeSet::new();
    let mut kew_derive_completed = false;
    if let Some(kew_dir) = opts.kew_cache_dir {
        let idx_path = kew_dir.join(KEW_INDEX_FILENAME);
        if idx_path.is_file() {
            // When verifying a paired `--weights <st_dir> --kew-cache <kew_dir>`, compute the
            // combined `.safetensors` source digest (including draft + named overlays) whenever
            // `kew_ctx.source_digest` is unset so overlay updates invalidate stale `.kew` caches.
            let computed_source_digest = if kew_ctx.source_digest.is_none()
                && opts.weights_dir.is_some()
                && !weights_is_kew
            {
                match safetensors_sources_digest_with_overlays(
                    opts.weights_dir,
                    opts.draft_weights_dir,
                    opts.weight_overlays,
                ) {
                    Ok(d) => d,
                    Err(e) => {
                        report.push("E08_WEIGHTS_IO", "weights", format!("failed to digest source safetensors: {e}"));
                        None
                    }
                }
            } else {
                None
            };
            let cache_kew_ctx = KewFingerprintContext {
                resolved_calib: kew_ctx.resolved_calib,
                source_digest: kew_ctx.source_digest.or(computed_source_digest.as_deref()),
            };
            let summary = verify_kew_dir(
                manifest,
                kew_dir,
                opts.machine,
                &cache_kew_ctx,
                None,
                true,
                &overlay_prefixes,
                &mut report,
            );
            kew_covered.extend(summary.covered_buffers);
            kew_derive_completed |= summary.derive_completed;
        } else {
            report.push(
                "E08_KEW_INDEX",
                "kew_cache",
                format!("`.kew` cache directory `{}` does not contain `{KEW_INDEX_FILENAME}`", kew_dir.display()),
            );
        }
    }

    // 3. Base weights directory & optional `draft::` / named overlay directories
    if weights_is_kew {
        let wdir = opts.weights_dir.expect("checked is_some_and");
        // When `opts.weights_dir` is itself a standalone `.kew` directory (`kew_cache_dir` is
        // `None`) paired with `.safetensors` overlays (`draft_weights_dir` / `weight_overlays`),
        // do NOT compare the standalone base `.kew` against a `source_digest` derived from those
        // overlay `.safetensors` directories.
        let base_kew_ctx = if opts.kew_cache_dir.is_none() && has_overlays {
            KewFingerprintContext { resolved_calib: kew_ctx.resolved_calib, source_digest: None }
        } else {
            kew_ctx.clone()
        };
        // Sole `--weights` `.kew` directory has no base `.safetensors` fallback, so partial `.kew`
        // caches missing non-`nvme_direct` weight buffers must fail closed.
        let summary = verify_kew_dir(
            manifest,
            wdir,
            opts.machine,
            &base_kew_ctx,
            Some(&kew_covered),
            false,
            &overlay_prefixes,
            &mut report,
        );
        kew_covered.extend(summary.covered_buffers);
        kew_derive_completed |= summary.derive_completed;

        // If `draft_weights_dir` or `weight_overlays` were also supplied alongside a `.kew` base
        // dir, verify any uncovered overlay bindings.
        if has_overlays {
            verify_safetensors_dirs(
                manifest,
                opts.machine,
                kew_ctx.resolved_calib,
                None,
                opts.draft_weights_dir,
                opts.weight_overlays,
                &kew_covered,
                kew_derive_completed,
                &mut report,
            );
        }
    } else if opts.weights_dir.is_some() || has_overlays {
        verify_safetensors_dirs(
            manifest,
            opts.machine,
            kew_ctx.resolved_calib,
            opts.weights_dir,
            opts.draft_weights_dir,
            opts.weight_overlays,
            &kew_covered,
            kew_derive_completed,
            &mut report,
        );
    }

    report
}

fn verify_single_module_file(
    kdir: &Path,
    target: ModuleTarget,
    source: &str,
    expected_sha256: &str,
    loc: &str,
    report: &mut VerifyReport,
) -> Option<std::path::PathBuf> {
    if let Err(msg) = validate_relative_artifact_path(source) {
        report.push("E08_MODULE_PATH", loc, format!("invalid module source path `{source}`: {msg}"));
        return None;
    }
    let path = kdir.join(source);
    if !path.is_file() {
        report.push("E08_MODULE_MISSING", loc, format!("compiled module file not found: `{}`", path.display()));
        return None;
    }

    match sha256_file(&path) {
        Ok(actual) => {
            if !actual.eq_ignore_ascii_case(expected_sha256) {
                report.push(
                    "E08_MODULE_SHA256_MISMATCH",
                    loc,
                    format!(
                        "SHA-256 mismatch for `{}`: manifest expects `{expected_sha256}`, file has `{actual}`",
                        path.display(),
                    ),
                );
                return None;
            }
        }
        Err(e) => {
            report.push("E08_MODULE_IO", loc, format!("failed to hash `{}`: {e}", path.display()));
            return None;
        }
    }

    if matches!(target, ModuleTarget::Cubin | ModuleTarget::CpuCabi) {
        let mut magic = [0u8; 4];
        match File::open(&path).and_then(|mut f| f.read_exact(&mut magic)) {
            Ok(()) if &magic == b"\x7fELF" => {}
            Ok(()) => {
                report.push(
                    "E08_MODULE_BAD_MAGIC",
                    loc,
                    format!("`{}` ({target}) does not start with ELF magic \\x7fELF", path.display()),
                );
                return None;
            }
            Err(e) => {
                report.push("E08_MODULE_IO", loc, format!("failed to read header of `{}`: {e}", path.display()));
                return None;
            }
        }
    }

    Some(path)
}

fn verify_modules_dir(
    manifest: &Manifest,
    kdir: &Path,
    module_abi_hook: Option<&ModuleAbiHook<'_>>,
    check_abi: bool,
    report: &mut VerifyReport,
) {
    let run_checks = |mname: &str, mspec: &ModuleSpec, path: &Path, loc: &str, report: &mut VerifyReport| {
        if mspec.target == ModuleTarget::Cubin {
            crate::cubin_abi::verify_cubin_module_abi(manifest, mname, path, loc, check_abi, report);
        }
        if let Some(hook) = module_abi_hook {
            if let Err(msg) = hook(mname, mspec, path) {
                report.push("E08_MODULE_ABI", loc, msg);
            }
        }
    };

    for (mname, mspec) in &manifest.modules {
        let loc = format!("modules.{mname}");
        if let Some(path) = verify_single_module_file(kdir, mspec.target, &mspec.source, &mspec.sha256, &loc, report) {
            run_checks(mname, mspec, &path, &loc, report);
        }
        for (arch, arch_src) in &mspec.arch_sources {
            let aloc = format!("{loc}.arch_sources.{arch}");
            if let Some(path) =
                verify_single_module_file(kdir, mspec.target, &arch_src.source, &arch_src.sha256, &aloc, report)
            {
                run_checks(mname, mspec, &path, &aloc, report);
            }
        }
    }
}

fn sha256_file_range(path: &Path, offset: u64, len: u64) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut limited = f.take(len);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut total = 0u64;
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    if total != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("short read hashing `{}`: read {total} of {len} bytes at offset {offset}", path.display()),
        ));
    }
    Ok(hasher.finalize_hex())
}

#[derive(Default)]
struct KewVerifySummary {
    covered_buffers: BTreeSet<String>,
    derive_completed: bool,
}

#[allow(clippy::too_many_arguments)]
fn verify_kew_dir(
    manifest: &Manifest,
    wdir: &Path,
    machine: Option<&MachineConfig>,
    kew_ctx: &KewFingerprintContext<'_>,
    already_covered: Option<&BTreeSet<String>>,
    allow_partial: bool,
    overlay_fallback_prefixes: &[&str],
    report: &mut VerifyReport,
) -> KewVerifySummary {
    let mut summary = KewVerifySummary::default();
    let env_maps = match build_eval_maps(manifest, machine, false) {
        Ok(maps) => Some(maps),
        Err(e) => {
            report.push("E08_CALIB_EVAL", "weights", format!("failed to resolve calibration bounds: {e}"));
            None
        }
    };
    let kew_index_path = wdir.join(KEW_INDEX_FILENAME);

    let kew = match KewIndex::from_file(&kew_index_path) {
        Ok(idx) => idx,
        Err(e) => {
            report.push("E08_KEW_INDEX", "weights", e);
            return summary;
        }
    };
    summary.derive_completed = kew.derive_completed;

    if kew.model != manifest.model {
        report.push(
            "E08_KEW_MODEL_MISMATCH",
            "weights",
            format!(".kew model `{}` does not match manifest model `{}`", kew.model, manifest.model),
        );
    }

    // Always verify `.kew` fingerprint unconditionally (and source_digest whenever provided).
    let effective_ctx = KewFingerprintContext {
        resolved_calib: kew_ctx.resolved_calib.or_else(|| env_maps.as_ref().map(|(_, calib)| calib)),
        source_digest: kew_ctx.source_digest,
    };
    if let Err(msg) = kew_fingerprint_matches_with_context(&kew, manifest, &effective_ctx) {
        report.push("E08_KEW_MANIFEST_MISMATCH", "weights", msg);
    }

    if kew.align_bytes < KEW_ALIGN_BYTES || kew.align_bytes % KEW_ALIGN_BYTES != 0 {
        report.push(
            "E08_NVME_ALIGNMENT",
            "weights",
            format!(".kew index align_bytes ({}) must be a multiple of 4096", kew.align_bytes),
        );
    }

    let mut valid_shards = vec![false; kew.shards.len()];
    for (si, shard) in kew.shards.iter().enumerate() {
        if let Err(msg) = validate_relative_artifact_path(&shard.file) {
            report.push(
                "E08_KEW_SHARD_PATH",
                format!("weights.shards[{si}]"),
                format!("invalid shard path `{}`: {msg}", shard.file),
            );
            continue;
        }
        let spath = wdir.join(&shard.file);
        match std::fs::metadata(&spath) {
            Ok(meta) => {
                if meta.len() < shard.total_bytes {
                    report.push(
                        "E08_KEW_SHARD_SIZE",
                        format!("weights.shards[{si}]"),
                        format!(
                            "shard `{}` is {} bytes, smaller than indexed {} bytes",
                            spath.display(),
                            meta.len(),
                            shard.total_bytes
                        ),
                    );
                } else {
                    valid_shards[si] = true;
                }
            }
            Err(e) => {
                report.push(
                    "E08_KEW_SHARD_MISSING",
                    format!("weights.shards[{si}]"),
                    format!("missing shard `{}`: {e}", spath.display()),
                );
            }
        }
    }

    let derive_written = derive_written_buffers(manifest);
    for (bname, bspec) in &manifest.buffers {
        if !matches!(bspec.kind, BufferKind::Weight | BufferKind::Source) {
            continue;
        }
        let expected_in_full_kew =
            if kew.derive_completed { bspec.kind == BufferKind::Weight } else { !bspec.bind.is_empty() };
        let arena = manifest.arenas.get(&bspec.arena);
        let is_nvme = arena.is_some_and(|a| a.tier() == ArenaTier::NvmeDirect);
        let req_align = match arena {
            Some(Arena::NvmeDirect { align_bytes, .. }) => (*align_bytes).max(KEW_ALIGN_BYTES),
            _ => KEW_ALIGN_BYTES,
        };

        let Some(entry) = kew.buffers.get(bname) else {
            let matches_overlay = |t: &str| overlay_fallback_prefixes.iter().any(|p| !p.is_empty() && t.starts_with(p));
            let is_overlay_fallback_only = !overlay_fallback_prefixes.is_empty()
                && !bspec.bind.is_empty()
                && bspec.bind.iter().all(|e| match e {
                    BindEntry::Tensor(t) => matches_overlay(t),
                    BindEntry::Segment(s) => {
                        matches_overlay(&s.tensor) && s.interleave.as_ref().is_none_or(|i| matches_overlay(&i.with))
                    }
                });
            // A post-derive `.kew` cache MUST include every `derive`-written buffer, even
            // when `partial: true`, because runtime skips re-running `derive` programs.
            let must_include_derived = kew.derive_completed && derive_written.contains(bname);
            let covered_elsewhere = already_covered.is_some_and(|s| s.contains(bname))
                || (is_overlay_fallback_only && !must_include_derived);
            let partial_skip = kew.partial && allow_partial && !is_nvme && !must_include_derived;
            let required = (expected_in_full_kew || must_include_derived) && !partial_skip && !covered_elsewhere;
            if required {
                let msg = if must_include_derived {
                    format!(
                        "derive-written buffer `{bname}` is missing from post-derive `.kew` index (partial post-derive caches cannot omit derived buffers)"
                    )
                } else {
                    format!("weight buffer `{bname}` is missing from `.kew` index")
                };
                report.push("E08_KEW_BUFFER_MISSING", format!("buffers.{bname}"), msg);
            }
            continue;
        };

        summary.covered_buffers.insert(bname.clone());

        if entry.dtype != bspec.dtype {
            report.push(
                "E08_KEW_DTYPE_MISMATCH",
                format!("buffers.{bname}"),
                format!(".kew dtype `{}` does not match manifest buffer dtype `{}`", entry.dtype, bspec.dtype),
            );
        }

        if entry.offset % req_align != 0 {
            report.push(
                "E08_NVME_ALIGNMENT",
                format!("buffers.{bname}"),
                format!(
                    ".kew offset {} is not aligned to {req_align} bytes{}",
                    entry.offset,
                    if is_nvme { " (required for nvme_direct)" } else { "" }
                ),
            );
        }
        if entry.disk_bytes % req_align != 0 || entry.disk_bytes < entry.logical_bytes {
            report.push(
                "E08_NVME_ALIGNMENT",
                format!("buffers.{bname}"),
                format!(
                    ".kew disk_bytes {} must be >= logical_bytes {} and a multiple of {req_align}",
                    entry.disk_bytes, entry.logical_bytes
                ),
            );
        }
        let mut span_in_bounds = false;
        if let Some(shard) = kew.shards.get(entry.shard) {
            if entry.offset.checked_add(entry.disk_bytes).is_none_or(|end| end > shard.total_bytes) {
                report.push(
                    "E08_KEW_BOUNDS",
                    format!("buffers.{bname}"),
                    format!(
                        ".kew span [{}, +{}) exceeds shard {} length {}",
                        entry.offset, entry.disk_bytes, entry.shard, shard.total_bytes
                    ),
                );
            } else {
                span_in_bounds = true;
            }
        } else {
            report.push(
                "E08_KEW_BOUNDS",
                format!("buffers.{bname}"),
                format!(".kew shard index {} out of range", entry.shard),
            );
        }

        if let Some((vars_max, default_calib)) = &env_maps {
            let calib_ref = effective_ctx.resolved_calib.unwrap_or(default_calib);
            let env = EvalEnv { constants: &manifest.constants, vars: vars_max, calib: calib_ref };
            if let Ok(expected_bytes) = resolve_buffer_bytes(bspec, &env) {
                if entry.logical_bytes != expected_bytes {
                    report.push(
                        "E08_KEW_SIZE_MISMATCH",
                        format!("buffers.{bname}"),
                        format!(
                            ".kew logical_bytes ({}) does not match manifest buffer size ({expected_bytes})",
                            entry.logical_bytes
                        ),
                    );
                }
            }
        }

        // Verify optional per-buffer SHA-256 digest against the shard slice when present.
        if let Some(expected_sha) = entry.sha256.as_deref() {
            if span_in_bounds && valid_shards.get(entry.shard).copied().unwrap_or(false) {
                let spath = wdir.join(&kew.shards[entry.shard].file);
                match sha256_file_range(&spath, entry.offset, entry.logical_bytes) {
                    Ok(actual) => {
                        if !actual.eq_ignore_ascii_case(expected_sha) {
                            report.push(
                                "E08_KEW_SHA256_MISMATCH",
                                format!("buffers.{bname}"),
                                format!(
                                    ".kew buffer `{bname}` SHA-256 mismatch: index expects `{expected_sha}`, shard data has `{actual}`"
                                ),
                            );
                        }
                    }
                    Err(e) => {
                        report.push(
                            "E08_KEW_IO",
                            format!("buffers.{bname}"),
                            format!("failed to hash `.kew` buffer `{bname}` in `{}`: {e}", spath.display()),
                        );
                    }
                }
            }
        }
    }

    summary
}

#[derive(Debug, Clone)]
struct SafetensorsTensorHeader {
    abs_offset: u64,
    byte_len: u64,
    dtype_raw: String,
    dtype: Option<DType>,
    shape: Vec<u64>,
}

fn safetensors_shape_as_matrix(shape: &[u64]) -> Option<(u64, u64)> {
    match shape {
        [] => Some((1, 1)),
        [n] => Some((*n, 1)),
        [r, rest @ ..] => {
            let cols = rest.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
            Some((*r, cols))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_safetensors_dirs(
    manifest: &Manifest,
    machine: Option<&MachineConfig>,
    resolved_calib: Option<&BTreeMap<String, ConstValue>>,
    weights_dir: Option<&Path>,
    draft_weights_dir: Option<&Path>,
    weight_overlays: &[(String, PathBuf)],
    kew_covered: &BTreeSet<String>,
    kew_derive_completed: bool,
    report: &mut VerifyReport,
) {
    let mut headers: BTreeMap<String, SafetensorsTensorHeader> = BTreeMap::new();
    let mut base_empty = false;

    let mut overlays: Vec<(&str, &Path, String)> = Vec::new();
    if let Some(ddir) = draft_weights_dir {
        overlays.push(("draft::", ddir, "draft_weights".to_string()));
    }
    for (prefix, odir) in weight_overlays {
        overlays.push((prefix.as_str(), odir.as_path(), format!("weight_overlay.{prefix}")));
    }

    if let Some(wdir) = weights_dir {
        match scan_safetensors_headers(wdir) {
            Ok(h) => {
                base_empty = h.is_empty();
                headers.extend(h);
            }
            Err(e) => {
                report.push(
                    "E08_WEIGHTS_IO",
                    "weights",
                    format!("failed to scan weights dir `{}`: {e}", wdir.display()),
                );
                return;
            }
        }
    }

    let mut overlay_empty = Vec::with_capacity(overlays.len());
    for (prefix, odir, loc) in &overlays {
        match scan_safetensors_headers(odir) {
            Ok(oh) => {
                overlay_empty.push(oh.is_empty());
                for (name, hdr) in oh {
                    let full_name = if prefix.is_empty() { name } else { format!("{prefix}{name}") };
                    if headers.insert(full_name.clone(), hdr).is_some() {
                        report.push(
                            "E08_WEIGHTS_IO",
                            loc.as_str(),
                            format!("duplicate tensor `{full_name}` across weights/overlays"),
                        );
                        return;
                    }
                }
            }
            Err(e) => {
                let kind_label = if *loc == "draft_weights" {
                    "draft weights".to_string()
                } else {
                    format!("overlay `{prefix}` weights")
                };
                report.push(
                    "E08_WEIGHTS_IO",
                    loc.as_str(),
                    format!("failed to scan {kind_label} dir `{}`: {e}", odir.display()),
                );
                return;
            }
        }
    }

    let classify_overlay = |tname: &str| -> Option<usize> {
        overlays
            .iter()
            .enumerate()
            .filter(|(_, (prefix, _, _))| !prefix.is_empty() && tname.starts_with(prefix))
            .max_by_key(|(_, (prefix, _, _))| prefix.len())
            .map(|(idx, _)| idx)
    };

    let mut need_base_st = false;
    let mut need_overlay_st = vec![false; overlays.len()];
    let mut mark_tensor_need = |tname: &str| {
        if let Some(idx) = classify_overlay(tname) {
            need_overlay_st[idx] = true;
        } else {
            need_base_st = true;
        }
    };
    for (bname, bspec) in &manifest.buffers {
        if bspec.bind.is_empty()
            || kew_covered.contains(bname)
            || (kew_derive_completed && bspec.kind == BufferKind::Source)
        {
            continue;
        }
        for entry in &bspec.bind {
            match entry {
                BindEntry::Tensor(t) => mark_tensor_need(t),
                BindEntry::Segment(s) => {
                    mark_tensor_need(&s.tensor);
                    if let Some(inter) = &s.interleave {
                        mark_tensor_need(&inter.with);
                    }
                }
            }
        }
    }

    let mut reported_empty = false;
    let mut any_nonempty_source = false;
    if let Some(wdir) = weights_dir {
        if base_empty && need_base_st {
            report.push(
                "E08_WEIGHTS_EMPTY",
                "weights",
                format!("no `.kew` index.json or `.safetensors` files found in `{}`", wdir.display()),
            );
            reported_empty = true;
        } else if !base_empty {
            any_nonempty_source = true;
        }
    }
    for (idx, (_prefix, odir, loc)) in overlays.iter().enumerate() {
        if overlay_empty[idx] && need_overlay_st[idx] {
            report.push(
                "E08_WEIGHTS_EMPTY",
                loc.as_str(),
                format!("no `.safetensors` files found in `{}`", odir.display()),
            );
            reported_empty = true;
        } else if !overlay_empty[idx] {
            any_nonempty_source = true;
        }
    }
    if reported_empty && !any_nonempty_source {
        return;
    }

    let env_maps = match build_eval_maps(manifest, machine, false) {
        Ok(maps) => Some(maps),
        Err(e) => {
            report.push("E08_CALIB_EVAL", "weights", format!("failed to resolve calibration bounds: {e}"));
            None
        }
    };

    for (bname, bspec) in &manifest.buffers {
        if bspec.bind.is_empty() {
            continue;
        }
        // Skip buffers already satisfied by `.kew` cache (or transient sources skipped by post-derive `.kew`).
        if kew_covered.contains(bname) || (kew_derive_completed && bspec.kind == BufferKind::Source) {
            continue;
        }
        let is_nvme = manifest.arenas.get(&bspec.arena).is_some_and(|a| a.tier() == ArenaTier::NvmeDirect);
        let req_align = match manifest.arenas.get(&bspec.arena) {
            Some(Arena::NvmeDirect { align_bytes, .. }) => (*align_bytes).max(KEW_ALIGN_BYTES),
            _ => KEW_ALIGN_BYTES,
        };

        let mut total_bound_bytes = 0u64;
        let mut all_entries_checked = true;

        let check_dtype =
            |hdr: &SafetensorsTensorHeader, tname: &str, eloc: &str, report: &mut VerifyReport| match hdr.dtype {
                None => report.push(
                    "E08_TENSOR_DTYPE",
                    eloc,
                    format!("bound tensor `{tname}` has unsupported safetensors dtype `{}`", hdr.dtype_raw),
                ),
                Some(dt) if dt != bspec.dtype => report.push(
                    "E08_TENSOR_DTYPE",
                    eloc,
                    format!("bound tensor `{tname}` has dtype `{dt}`, but buffer `{bname}` expects `{}`", bspec.dtype),
                ),
                Some(_) => {}
            };

        let check_nvme_span_align = |abs_offset: u64,
                                     byte_len: u64,
                                     tname: &str,
                                     eloc: &str,
                                     report: &mut VerifyReport| {
            if is_nvme && (abs_offset % req_align != 0 || byte_len % req_align != 0) {
                report.push(
                        "E08_NVME_ALIGNMENT",
                        eloc,
                        format!(
                            "nvme_direct binding `{tname}` has safetensors file offset {abs_offset} / len {byte_len}, which is not {req_align}B aligned (pack with `kaze-edge pack --only-tier nvme_direct`)"
                        ),
                    );
            }
        };

        for (bi, entry) in bspec.bind.iter().enumerate() {
            let eloc = format!("buffers.{bname}.bind[{bi}]");
            match entry {
                BindEntry::Tensor(tname) => {
                    let ov_idx = classify_overlay(tname);
                    if weights_dir.is_none() && ov_idx.is_none() {
                        all_entries_checked = false;
                        continue;
                    }
                    let src_dir = match ov_idx {
                        Some(idx) => overlays[idx].1,
                        None => weights_dir.expect("checked weights_dir is_some"),
                    };
                    let Some(hdr) = headers.get(tname) else {
                        report.push(
                            "E08_TENSOR_MISSING",
                            &eloc,
                            format!("bound tensor `{tname}` not found in `{}`", src_dir.display()),
                        );
                        all_entries_checked = false;
                        continue;
                    };
                    check_dtype(hdr, tname, &eloc, report);
                    check_nvme_span_align(hdr.abs_offset, hdr.byte_len, tname, &eloc, report);
                    match total_bound_bytes.checked_add(hdr.byte_len) {
                        Some(v) => total_bound_bytes = v,
                        None => {
                            report.push("E08_TENSOR_SIZE", &eloc, format!("bound bytes overflow u64 for `{bname}`"));
                            all_entries_checked = false;
                        }
                    }
                }
                BindEntry::Segment(seg) => {
                    let ov_idx = classify_overlay(&seg.tensor);
                    if weights_dir.is_none() && ov_idx.is_none() {
                        all_entries_checked = false;
                        continue;
                    }
                    let src_dir = match ov_idx {
                        Some(idx) => overlays[idx].1,
                        None => weights_dir.expect("checked weights_dir is_some"),
                    };
                    let Some(hdr) = headers.get(&seg.tensor) else {
                        report.push(
                            "E08_TENSOR_MISSING",
                            &eloc,
                            format!("bound tensor `{}` not found in `{}`", seg.tensor, src_dir.display()),
                        );
                        all_entries_checked = false;
                        continue;
                    };
                    check_dtype(hdr, &seg.tensor, &eloc, report);

                    // Whole-tensor fast path (matches `safetensors.rs`, including 1D sub-byte tensors).
                    if seg.rows.is_none() && seg.cols.is_none() && seg.interleave.is_none() {
                        check_nvme_span_align(hdr.abs_offset, hdr.byte_len, &seg.tensor, &eloc, report);
                        match total_bound_bytes.checked_add(hdr.byte_len) {
                            Some(v) => total_bound_bytes = v,
                            None => {
                                report.push(
                                    "E08_TENSOR_SIZE",
                                    &eloc,
                                    format!("bound bytes overflow u64 for `{bname}`"),
                                );
                                all_entries_checked = false;
                            }
                        }
                        continue;
                    }

                    let seg_dt = hdr.dtype.unwrap_or(bspec.dtype);
                    let div = seg_dt.packing_divisor();
                    let (sel_rows, mut seg_bytes, slice_start_off, is_contiguous_slice) = if hdr.shape.len() == 1
                        && seg.cols.is_none()
                    {
                        let total_elems = hdr.shape[0];
                        let [r0, r1] = seg.rows.unwrap_or([0, total_elems]);
                        if r0 >= r1 || r1 > total_elems {
                            report.push(
                                "E08_TENSOR_SLICE",
                                &eloc,
                                format!(
                                    "1D segment `{}` slice rows=[{r0},{r1}) out of bounds for [{total_elems}]",
                                    seg.tensor
                                ),
                            );
                            all_entries_checked = false;
                            continue;
                        }
                        if div > 1 && (r0 % div != 0 || r1 % div != 0) {
                            report.push(
                                    "E08_TENSOR_SLICE",
                                    &eloc,
                                    format!(
                                        "sub-byte 1D segment `{}` ({seg_dt}) slice [{r0}, {r1}) must be aligned to {div} elements",
                                        seg.tensor
                                    ),
                                );
                            all_entries_checked = false;
                            continue;
                        }
                        let Some(len_bytes) = seg_dt.checked_bytes_for_elems(r1 - r0) else {
                            report.push(
                                "E08_TENSOR_SIZE",
                                &eloc,
                                format!("1D segment `{}` byte size error", seg.tensor),
                            );
                            all_entries_checked = false;
                            continue;
                        };
                        let start_off = seg_dt.checked_bytes_for_elems(r0).and_then(|o| hdr.abs_offset.checked_add(o));
                        (r1 - r0, len_bytes, start_off, seg.interleave.is_none())
                    } else {
                        let Some((total_rows, total_cols)) = safetensors_shape_as_matrix(&hdr.shape) else {
                            report.push(
                                "E08_TENSOR_SLICE",
                                &eloc,
                                format!("bound tensor `{}` shape {:?} overflows u64", seg.tensor, hdr.shape),
                            );
                            all_entries_checked = false;
                            continue;
                        };
                        let [r0, r1] = seg.rows.unwrap_or([0, total_rows]);
                        let [c0, c1] = seg.cols.unwrap_or([0, total_cols]);
                        if r0 >= r1 || r1 > total_rows || c0 >= c1 || c1 > total_cols {
                            report.push(
                                    "E08_TENSOR_SLICE",
                                    &eloc,
                                    format!(
                                        "segment `{}` slice rows=[{r0},{r1}) cols=[{c0},{c1}) out of bounds for [{total_rows}, {total_cols}]",
                                        seg.tensor
                                    ),
                                );
                            all_entries_checked = false;
                            continue;
                        }
                        let sel_rows = r1 - r0;
                        let sel_cols = c1 - c0;
                        if div > 1 && (total_cols % div != 0 || c0 % div != 0 || c1 % div != 0) {
                            report.push(
                                    "E08_TENSOR_SLICE",
                                    &eloc,
                                    format!(
                                        "sub-byte segment `{}` ({seg_dt}) column slice [{c0}, {c1}) (width {total_cols}) must be aligned to {div} elements",
                                        seg.tensor
                                    ),
                                );
                            all_entries_checked = false;
                            continue;
                        }
                        let len_bytes = match seg_dt.checked_bytes_for_shape(&[sel_rows, sel_cols]) {
                            Ok(v) => v,
                            Err(msg) => {
                                report.push(
                                    "E08_TENSOR_SIZE",
                                    &eloc,
                                    format!("segment `{}` byte size error: {msg}", seg.tensor),
                                );
                                all_entries_checked = false;
                                continue;
                            }
                        };
                        let is_contig = seg.interleave.is_none() && c0 == 0 && c1 == total_cols;
                        let start_off = if is_contig {
                            seg_dt
                                .checked_bytes_for_shape(&[1, total_cols])
                                .ok()
                                .and_then(|rb| r0.checked_mul(rb))
                                .and_then(|o| hdr.abs_offset.checked_add(o))
                        } else {
                            None
                        };
                        (sel_rows, len_bytes, start_off, is_contig)
                    };

                    if is_nvme {
                        if !is_contiguous_slice {
                            report.push(
                                "E08_NVME_ALIGNMENT",
                                &eloc,
                                format!(
                                    "nvme_direct segment `{}` uses column slicing or interleaving and is not contiguous on disk (pack with `kaze-edge pack --only-tier nvme_direct`)",
                                    seg.tensor
                                ),
                            );
                        } else if let Some(off) = slice_start_off {
                            check_nvme_span_align(off, seg_bytes, &seg.tensor, &eloc, report);
                        }
                    }

                    if let Some(inter) = &seg.interleave {
                        let ov_idx2 = classify_overlay(&inter.with);
                        if weights_dir.is_none() && ov_idx2.is_none() {
                            all_entries_checked = false;
                            continue;
                        }
                        let src_dir2 = match ov_idx2 {
                            Some(idx) => overlays[idx].1,
                            None => weights_dir.expect("checked weights_dir is_some"),
                        };
                        let Some(hdr2) = headers.get(&inter.with) else {
                            report.push(
                                "E08_TENSOR_MISSING",
                                &eloc,
                                format!("interleave tensor `{}` not found in `{}`", inter.with, src_dir2.display()),
                            );
                            all_entries_checked = false;
                            continue;
                        };
                        check_dtype(hdr2, &inter.with, &eloc, report);
                        if hdr2.shape != hdr.shape || hdr2.dtype != hdr.dtype {
                            report.push(
                                "E08_TENSOR_INTERLEAVE",
                                &eloc,
                                format!(
                                    "interleave tensor `{}` (shape {:?}, dtype `{}`) does not match `{}` (shape {:?}, dtype `{}`)",
                                    inter.with, hdr2.shape, hdr2.dtype_raw, seg.tensor, hdr.shape, hdr.dtype_raw
                                ),
                            );
                            all_entries_checked = false;
                        }
                        if inter.rows == 0 || sel_rows % inter.rows != 0 {
                            report.push(
                                "E08_TENSOR_INTERLEAVE",
                                &eloc,
                                format!(
                                    "interleave rows ({}) must divide selected rows ({sel_rows}) for `{}`",
                                    inter.rows, seg.tensor
                                ),
                            );
                            all_entries_checked = false;
                        }
                        match seg_bytes.checked_mul(2) {
                            Some(v) => seg_bytes = v,
                            None => {
                                report.push(
                                    "E08_TENSOR_SIZE",
                                    &eloc,
                                    format!("interleaved segment `{}` byte size overflows u64", seg.tensor),
                                );
                                all_entries_checked = false;
                                continue;
                            }
                        }
                    }

                    match total_bound_bytes.checked_add(seg_bytes) {
                        Some(v) => total_bound_bytes = v,
                        None => {
                            report.push("E08_TENSOR_SIZE", &eloc, format!("bound bytes overflow u64 for `{bname}`"));
                            all_entries_checked = false;
                        }
                    }
                }
            }
        }

        if all_entries_checked {
            if let Some((vars_max, default_calib)) = &env_maps {
                let calib_ref = resolved_calib.unwrap_or(default_calib);
                let env = EvalEnv { constants: &manifest.constants, vars: vars_max, calib: calib_ref };
                if let Ok(expected_bytes) = resolve_buffer_bytes(bspec, &env) {
                    if total_bound_bytes != expected_bytes {
                        report.push(
                            "E08_TENSOR_SIZE",
                            format!("buffers.{bname}"),
                            format!(
                                "bound safetensors total ({total_bound_bytes} B) does not match declared buffer `{bname}` size ({expected_bytes} B)"
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// Scans `.safetensors` headers (zero bulk data read!) returning validated tensor metadata.
fn scan_safetensors_headers(path: &Path) -> Result<BTreeMap<String, SafetensorsTensorHeader>, String> {
    let mut files = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else if path.is_dir() {
        for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|ext| ext == "safetensors") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        return Err(format!("path `{}` does not exist", path.display()));
    }

    let mut out = BTreeMap::new();
    for fpath in files {
        let mut f = File::open(&fpath).map_err(|e| format!("{}: {e}", fpath.display()))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len();
        let mut hdr_len_bytes = [0u8; 8];
        f.read_exact(&mut hdr_len_bytes).map_err(|e| format!("{}: header length: {e}", fpath.display()))?;
        let hdr_len = u64::from_le_bytes(hdr_len_bytes);
        if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES || hdr_len > file_len.saturating_sub(8) {
            return Err(format!(
                "{}: invalid safetensors header length {hdr_len} (file_len={file_len}, max={MAX_SAFETENSORS_HEADER_BYTES})",
                fpath.display()
            ));
        }
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr_buf).map_err(|e| format!("{}: header body: {e}", fpath.display()))?;
        let data_start =
            8u64.checked_add(hdr_len).ok_or_else(|| format!("{}: header offset overflow", fpath.display()))?;
        let parsed: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&hdr_buf).map_err(|e| format!("{}: header JSON: {e}", fpath.display()))?;
        for (name, val) in parsed {
            if name == "__metadata__" {
                continue;
            }
            let Some(arr) = val.get("data_offsets").and_then(|v| v.as_array()) else {
                return Err(format!("{}: tensor `{name}` missing `data_offsets`", fpath.display()));
            };
            if arr.len() != 2 {
                return Err(format!("{}: tensor `{name}` `data_offsets` must have 2 elements", fpath.display()));
            }
            let (Some(a), Some(b)) = (arr[0].as_u64(), arr[1].as_u64()) else {
                return Err(format!("{}: tensor `{name}` `data_offsets` must be u64 integers", fpath.display()));
            };
            if a > b {
                return Err(format!("{}: tensor `{name}` has inverted data_offsets [{a}, {b}]", fpath.display()));
            }
            let abs_offset = data_start
                .checked_add(a)
                .ok_or_else(|| format!("{}: tensor `{name}` start offset overflow", fpath.display()))?;
            let abs_end = data_start
                .checked_add(b)
                .ok_or_else(|| format!("{}: tensor `{name}` end offset overflow", fpath.display()))?;
            if abs_end > file_len {
                return Err(format!(
                    "{}: tensor `{name}` end offset {abs_end} exceeds file length {file_len}",
                    fpath.display()
                ));
            }
            let byte_len = b - a;

            let Some(dtype_raw) = val.get("dtype").and_then(|v| v.as_str()) else {
                return Err(format!("{}: tensor `{name}` missing string `dtype`", fpath.display()));
            };
            let dtype = DType::from_safetensors_str(dtype_raw);

            let Some(shape_arr) = val.get("shape").and_then(|v| v.as_array()) else {
                return Err(format!("{}: tensor `{name}` missing array `shape`", fpath.display()));
            };
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim_val in shape_arr {
                let Some(d) = dim_val.as_u64() else {
                    return Err(format!("{}: tensor `{name}` shape contains non-u64 dim", fpath.display()));
                };
                shape.push(d);
            }

            if let Some(dt) = dtype {
                let expected = dt
                    .checked_bytes_for_shape(&shape)
                    .map_err(|msg| format!("{}: tensor `{name}`: {msg}", fpath.display()))?;
                if expected != byte_len {
                    return Err(format!(
                        "{}: tensor `{name}` byte_len {byte_len} does not match shape {:?} x `{dt}` ({expected})",
                        fpath.display(),
                        shape
                    ));
                }
            }

            if out.contains_key(&name) {
                return Err(format!("{}: duplicate tensor `{name}` across safetensors files", fpath.display()));
            }
            out.insert(
                name,
                SafetensorsTensorHeader { abs_offset, byte_len, dtype_raw: dtype_raw.to_string(), dtype, shape },
            );
        }
    }
    Ok(out)
}
