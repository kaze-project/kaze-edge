use super::*;

// ---------------------------------------------------------------------------
// Rule 1a: Top-level structure, moe, constants, calib, arenas, vars
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_top_level(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;

    if manifest.schema_version != SCHEMA_VERSION {
        ctx.report.push(
            "E01_SCHEMA_VERSION",
            "schema_version",
            format!("expected `{SCHEMA_VERSION}`, found `{}`", manifest.schema_version),
        );
    }
    if manifest.model.trim().is_empty() {
        ctx.report.push("E01_MODEL_EMPTY", "model", "model name must not be empty");
    }
    if let Some(chat) = &manifest.chat {
        let delimiter_fields: [(&str, Option<&str>); 5] = [
            ("reasoning_open", chat.reasoning_open.as_deref()),
            ("reasoning_close", chat.reasoning_close.as_deref()),
            ("tool_open", chat.tool_open.as_deref()),
            ("tool_close", chat.tool_close.as_deref()),
            ("media_placeholder_token", chat.media_placeholder_token.as_deref()),
        ];
        for (field, val) in delimiter_fields {
            if let Some(s) = val {
                if s.trim().is_empty() {
                    ctx.report.push(
                        "E01_CHAT_CONFIG",
                        format!("chat.{field}"),
                        format!("chat.{field} must be a non-empty string when specified"),
                    );
                }
            }
        }
    }
    if let Some(moe) = manifest.moe {
        if moe.num_experts_per_layer == 0 || moe.top_k == 0 || moe.top_k > moe.num_experts_per_layer {
            ctx.report.push(
                "E01_MOE_CONFIG",
                "moe",
                format!(
                    "invalid moe config (num_experts_per_layer={}, top_k={}): requires num_experts_per_layer >= 1 and 1 <= top_k <= num_experts_per_layer",
                    moe.num_experts_per_layer, moe.top_k
                ),
            );
        }
    }
    if manifest.arenas.is_empty() {
        ctx.report.push("E01_NO_ARENAS", "arenas", "manifest must declare at least one arena");
    }
    if manifest.programs.is_empty() {
        ctx.report.push("E01_NO_PROGRAMS", "programs", "manifest must declare at least one program");
    }

    // Constants
    for (name, val) in &manifest.constants {
        if !is_upper_snake_case(name) {
            ctx.report.push("E01_CONST_NAME", format!("constants.{name}"), "constant names must be UPPER_SNAKE_CASE");
        }
        if manifest.vars.contains_key(name) {
            ctx.report.push(
                "E01_IDENT_COLLISION",
                format!("constants.{name}"),
                "constant name collides with a var name",
            );
        }
        if manifest.calib.contains_key(name) {
            ctx.report.push(
                "E01_IDENT_COLLISION",
                format!("constants.{name}"),
                "constant name collides with a calib name",
            );
        }
        if !val.as_f64().is_finite() {
            ctx.report.push("E01_CONST_VALUE", format!("constants.{name}"), "constant value must be finite");
        }
    }

    // Calib
    let mut seen_calib_roles: BTreeMap<CalibRole, &str> = BTreeMap::new();
    for (name, spec) in &manifest.calib {
        if !is_upper_snake_case(name) {
            ctx.report.push("E01_CALIB_NAME", format!("calib.{name}"), "calib names must be UPPER_SNAKE_CASE");
        }
        if let Err(err) = machine::validate_calib_dtype(name, spec.min, spec.dtype) {
            ctx.report.push("E01_CALIB_RANGE", format!("calib.{name}"), format!("invalid min: {err}"));
        }
        if let Err(err) = machine::validate_calib_dtype(name, spec.max, spec.dtype) {
            ctx.report.push("E01_CALIB_RANGE", format!("calib.{name}"), format!("invalid max: {err}"));
        }
        let min_le_max = spec.min.cmp_num(spec.max).is_some_and(|o| o != std::cmp::Ordering::Greater);
        if !min_le_max {
            ctx.report.push(
                "E01_CALIB_RANGE",
                format!("calib.{name}"),
                format!("min ({}) exceeds max ({})", spec.min, spec.max),
            );
        } else {
            if let Err(err) = machine::validate_calib_value(name, spec.default, spec) {
                ctx.report.push("E01_CALIB_DEFAULT", format!("calib.{name}"), err.to_string());
            }
        }
        if let Some(role) = spec.role {
            if let Some(prev) = seen_calib_roles.insert(role, name.as_str()) {
                ctx.report.push(
                    "E01_CALIB_ROLE",
                    format!("calib.{name}"),
                    format!("multiple calibs declare role `{role}`: `{prev}` and `{name}`"),
                );
            }
        }
        ctx.calib_max.insert(name.clone(), spec.max);
        ctx.calib_min.insert(name.clone(), spec.min);
    }
    if let Some(cfg) = ctx.machine {
        if let Err(err) = cfg.resolve_calib(&manifest.calib) {
            ctx.report.push("E01_MACHINE_CALIB", "calib", err.to_string());
        }
    }

    // Arenas
    for (name, arena) in &manifest.arenas {
        match arena {
            Arena::VramVmm { chunk_mib, min_mib, .. } => {
                if *chunk_mib == 0 || !chunk_mib.is_power_of_two() || chunk_mib.checked_mul(1024 * 1024).is_none() {
                    ctx.report.push(
                        "E01_ARENA_VMM_CHUNK",
                        format!("arenas.{name}"),
                        format!("vram_vmm chunk_mib ({chunk_mib}) must be a power of two >= 1 without byte overflow"),
                    );
                }
                if min_mib.checked_mul(1024 * 1024).is_none() {
                    ctx.report.push(
                        "E01_ARENA_VMM_MIN",
                        format!("arenas.{name}"),
                        format!("vram_vmm min_mib ({min_mib}) overflows u64 bytes"),
                    );
                }
            }
            Arena::NvmeDirect { align_bytes, .. }
                if *align_bytes < KEW_ALIGN_BYTES
                    || *align_bytes % KEW_ALIGN_BYTES != 0
                    || !align_bytes.is_power_of_two() =>
            {
                ctx.report.push(
                    "E01_ARENA_NVME_ALIGN",
                    format!("arenas.{name}"),
                    format!("nvme_direct align_bytes ({align_bytes}) must be a power of two >= 4096"),
                );
            }
            _ => {}
        }
    }

    // Vars
    let mut max_context_vars = Vec::new();
    for (name, v) in &manifest.vars {
        if v.max == 0 {
            ctx.report.push("E01_VAR_MAX", format!("vars.{name}"), "var max must be >= 1");
        }
        match v.role {
            Some(VarRole::TotalTokens) => ctx.total_tokens_vars.push(name.as_str()),
            Some(VarRole::NumSeqs) => ctx.num_seqs_vars.push(name.as_str()),
            Some(VarRole::MaxContext) => max_context_vars.push(name.as_str()),
            Some(VarRole::NumMedia) => ctx.num_media_vars.push(name.as_str()),
            Some(VarRole::MediaTokens) => ctx.media_tokens_vars.push(name.as_str()),
            None => {}
        }
        match v.graph_mode {
            GraphMode::Bucket => {
                if v.buckets.is_empty() {
                    ctx.report.push(
                        "E01_VAR_BUCKETS",
                        format!("vars.{name}"),
                        "graph_mode `bucket` requires at least one bucket",
                    );
                }
                check_strictly_ascending_buckets(name, v.max, &v.buckets, &mut ctx.report);
            }
            GraphMode::UpdateNode => {
                check_strictly_ascending_buckets(name, v.max, &v.buckets, &mut ctx.report);
            }
            GraphMode::Dynamic => {
                if !v.buckets.is_empty() {
                    ctx.report.push(
                        "E01_VAR_BUCKETS",
                        format!("vars.{name}"),
                        "`buckets` is only valid when graph_mode is `bucket` or `update_node`",
                    );
                }
            }
        }
        ctx.vars_max.insert(name.clone(), v.max.max(1));
        ctx.vars_min.insert(name.clone(), 1);
    }
    if ctx.total_tokens_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `total_tokens`: {:?}", ctx.total_tokens_vars),
        );
    }
    if ctx.num_seqs_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `num_seqs`: {:?}", ctx.num_seqs_vars),
        );
    }
    if max_context_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `max_context`: {max_context_vars:?}"),
        );
    }
    if ctx.num_media_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `num_media`: {:?}", ctx.num_media_vars),
        );
    }
    if ctx.media_tokens_vars.len() > 1 {
        ctx.report.push(
            "E01_VAR_ROLE",
            "vars",
            format!("multiple vars declare role `media_tokens`: {:?}", ctx.media_tokens_vars),
        );
    }
}

fn check_strictly_ascending_buckets(name: &str, max: u64, buckets: &[u64], report: &mut VerifyReport) {
    let mut prev: Option<u64> = None;
    for &b in buckets {
        if b == 0 || b > max {
            report.push("E01_VAR_BUCKETS", format!("vars.{name}"), format!("bucket {b} is outside [1, {max}]"));
        }
        if let Some(p) = prev {
            if b <= p {
                report.push(
                    "E01_VAR_BUCKETS",
                    format!("vars.{name}"),
                    format!("buckets must be strictly ascending (found {b} after {p})"),
                );
            }
        }
        prev = Some(b);
    }
}

// ---------------------------------------------------------------------------
// Rule 1b: States
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_states(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };
    let interval_env = IntervalEnv {
        constants: &manifest.constants,
        vars_min: &ctx.vars_min,
        vars_max: &ctx.vars_max,
        calib_min: &ctx.calib_min,
        calib_max: &ctx.calib_max,
    };
    let machine_calib = ctx.machine.and_then(|cfg| cfg.resolve_calib(&manifest.calib).ok());
    let env_machine =
        machine_calib.as_ref().map(|cal| EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: cal });

    let max_seqs_overall = ctx
        .num_seqs_vars
        .first()
        .and_then(|v| manifest.vars.get(*v))
        .map(|v| v.max)
        .into_iter()
        .chain(manifest.programs.values().filter_map(|p| p.step.map(|s| s.max_seqs)))
        .max()
        .unwrap_or(1)
        .max(1);

    let forbid_state_expr_vars = |expr: &Expr, loc: &str, report: &mut VerifyReport| {
        let mut evars = Vec::new();
        collect_expr_vars(expr, manifest, &mut evars);
        if !evars.is_empty() {
            report.push(
                "E01_STATE_DYNAMIC_VAR",
                loc,
                format!("state sizing expression cannot reference dynamic vars {evars:?} (use constants or calib)"),
            );
        }
    };

    for (name, st) in &manifest.states {
        let loc = format!("states.{name}");
        let primary_tier = if let Some(arena) = manifest.arenas.get(st.arena()) {
            ctx.used.arenas.insert(st.arena().to_string());
            let tier = arena.tier();
            if !matches!(tier, ArenaTier::VramStatic | ArenaTier::VramVmm) {
                ctx.report.push(
                    "E01_STATE_ARENA",
                    &loc,
                    format!(
                        "state `{name}` arena `{}` must have tier `vram_static` or `vram_vmm`, found `{tier}`",
                        st.arena()
                    ),
                );
            }
            Some(tier)
        } else {
            ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown arena `{}`", st.arena()));
            None
        };
        if let Some(ba) = st.backing_arena() {
            if let Some(arena) = manifest.arenas.get(ba) {
                ctx.used.arenas.insert(ba.to_string());
                if arena.tier() != ArenaTier::HostPinned {
                    ctx.report.push(
                        "E01_STATE_BACKING_ARENA",
                        &loc,
                        format!("backing_arena `{ba}` must have tier `host_pinned`, found `{}`", arena.tier()),
                    );
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown backing_arena `{ba}`"));
            }
        }
        if let Some(sa) = st.spill_arena() {
            if let Some(arena) = manifest.arenas.get(sa) {
                ctx.used.arenas.insert(sa.to_string());
                if arena.tier() != ArenaTier::NvmeDirect {
                    ctx.report.push(
                        "E01_STATE_SPILL_ARENA",
                        &loc,
                        format!("spill_arena `{sa}` must have tier `nvme_direct`, found `{}`", arena.tier()),
                    );
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown spill_arena `{sa}`"));
            }
        }
        match st {
            StateSpec::PagedTokens {
                bytes_per_token,
                page_tokens,
                min_pages,
                initial_pages,
                max_pages,
                backing_pages,
                backing_arena,
                ..
            } => {
                let page_bytes = if *bytes_per_token == 0 || *page_tokens == 0 {
                    ctx.report.push(
                        "E01_STATE_SIZE",
                        &loc,
                        "paged_tokens bytes_per_token and page_tokens must be >= 1",
                    );
                    None
                } else {
                    match bytes_per_token.checked_mul(*page_tokens) {
                        Some(pb) => Some(pb),
                        None => {
                            ctx.report.push(
                                "E01_STATE_OVERFLOW",
                                &loc,
                                "paged_tokens bytes_per_token * page_tokens overflows u64",
                            );
                            None
                        }
                    }
                };
                let mut min_pages_lo = None;
                let mut min_pages_hi = None;
                if let Some(expr) = min_pages {
                    let mloc = format!("{loc}.min_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval_interval(&interval_env) {
                        Ok((lo, hi)) => {
                            min_pages_lo = Some(lo);
                            min_pages_hi = Some(hi);
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(hi).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &mloc,
                                        "paged_tokens min_pages * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("min_pages failed interval check: {e}"))
                        }
                    }
                }
                let mut init_pages_lo = None;
                let mut init_pages_hi = None;
                if let Some(expr) = initial_pages {
                    let iloc = format!("{loc}.initial_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &iloc, &mut ctx.report);
                    match expr.eval_interval(&interval_env) {
                        Ok((lo, hi)) => {
                            if lo == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &iloc,
                                    "paged_tokens initial_pages lower bound must be >= 1",
                                );
                            } else {
                                init_pages_lo = Some(lo);
                            }
                            if hi == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &iloc,
                                    "paged_tokens initial_pages upper bound must be >= 1",
                                );
                            } else {
                                init_pages_hi = Some(hi);
                                if let Some(pb) = page_bytes {
                                    match pb.checked_mul(hi) {
                                        Some(total) => {
                                            if primary_tier == Some(ArenaTier::VramStatic) {
                                                ctx.state_max_bytes.insert(name.clone(), total);
                                            }
                                        }
                                        None => ctx.report.push(
                                            "E01_STATE_OVERFLOW",
                                            &iloc,
                                            "paged_tokens initial_pages * page_bytes overflows u64",
                                        ),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &iloc, format!("initial_pages failed interval check: {e}"))
                        }
                    }
                }
                let mut max_pages_lo = None;
                let mut max_pages_hi = None;
                if let Some(expr) = max_pages {
                    let mloc = format!("{loc}.max_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval_interval(&interval_env) {
                        Ok((lo, hi)) => {
                            if lo == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &mloc,
                                    "paged_tokens max_pages lower bound must be >= 1",
                                );
                            } else {
                                max_pages_lo = Some(lo);
                            }
                            if hi == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &mloc,
                                    "paged_tokens max_pages upper bound must be >= 1",
                                );
                            } else {
                                max_pages_hi = Some(hi);
                                if let Some(pb) = page_bytes {
                                    match pb.checked_mul(hi) {
                                        Some(total) => {
                                            ctx.state_max_bytes.insert(name.clone(), total);
                                        }
                                        None => ctx.report.push(
                                            "E01_STATE_OVERFLOW",
                                            &mloc,
                                            "paged_tokens max_pages * page_bytes overflows u64",
                                        ),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("max_pages failed interval check: {e}"))
                        }
                    }
                }
                let mut page_bound_checks = vec![
                    (
                        "lower",
                        min_pages.as_ref().and_then(|e| e.eval(&env_min).ok()).or(min_pages_lo),
                        initial_pages.as_ref().and_then(|e| e.eval(&env_min).ok()).or(init_pages_lo),
                        max_pages.as_ref().and_then(|e| e.eval(&env_min).ok()).or(max_pages_lo),
                    ),
                    (
                        "upper",
                        min_pages.as_ref().and_then(|e| e.eval(&env_max).ok()).or(min_pages_hi),
                        initial_pages.as_ref().and_then(|e| e.eval(&env_max).ok()).or(init_pages_hi),
                        max_pages.as_ref().and_then(|e| e.eval(&env_max).ok()).or(max_pages_hi),
                    ),
                ];
                if let Some(em) = &env_machine {
                    page_bound_checks.push((
                        "machine",
                        min_pages.as_ref().and_then(|e| e.eval(em).ok()),
                        initial_pages.as_ref().and_then(|e| e.eval(em).ok()),
                        max_pages.as_ref().and_then(|e| e.eval(em).ok()),
                    ));
                }
                for (tag, min_p, init_p, max_p) in page_bound_checks {
                    if let (Some(lo), Some(init)) = (min_p, init_p) {
                        if lo > init {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("paged_tokens min_pages ({lo}) exceeds initial_pages ({init}) at {tag} bounds"),
                            );
                        }
                    }
                    if let (Some(init), Some(hi)) = (init_p, max_p) {
                        if init > hi {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("paged_tokens initial_pages ({init}) exceeds max_pages ({hi}) at {tag} bounds"),
                            );
                        }
                    }
                    if let (Some(lo), Some(hi)) = (min_p, max_p) {
                        if lo > hi {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("paged_tokens min_pages ({lo}) exceeds max_pages ({hi}) at {tag} bounds"),
                            );
                        }
                    }
                }
                if let Some(expr) = backing_pages {
                    let bloc = format!("{loc}.backing_pages");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &bloc, &mut ctx.report);
                    if backing_arena.is_none() {
                        ctx.report.push(
                            "E01_STATE_BACKING_ARENA",
                            &bloc,
                            "paged_tokens `backing_pages` requires `backing_arena`",
                        );
                    }
                    match expr.eval_interval(&interval_env) {
                        Ok((_, hi)) => {
                            if let Some(pb) = page_bytes {
                                if pb.checked_mul(hi).is_none() {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &bloc,
                                        "paged_tokens backing_pages * page_bytes overflows u64",
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &bloc, format!("backing_pages failed interval check: {e}"))
                        }
                    }
                }
            }
            StateSpec::PerSeq { bytes_per_seq, initial_seqs, max_seqs, .. } => {
                if *bytes_per_seq == 0 {
                    ctx.report.push("E01_STATE_SIZE", &loc, "per_seq bytes_per_seq must be >= 1");
                }
                let mut init_seqs_lo = None;
                let mut init_seqs_hi = None;
                if let Some(expr) = initial_seqs {
                    let iloc = format!("{loc}.initial_seqs");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &iloc, &mut ctx.report);
                    match expr.eval_interval(&interval_env) {
                        Ok((lo, hi)) => {
                            if lo == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &iloc,
                                    "per_seq initial_seqs lower bound must be >= 1",
                                );
                            } else {
                                init_seqs_lo = Some(lo);
                            }
                            if hi == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &iloc,
                                    "per_seq initial_seqs upper bound must be >= 1",
                                );
                            } else {
                                init_seqs_hi = Some(hi);
                                if *bytes_per_seq > 0
                                    && hi.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)).is_none()
                                {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &iloc,
                                        format!("per_seq bytes_per_seq ({bytes_per_seq}) * (initial_seqs ({hi}) + 1) overflows u64"),
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &iloc, format!("initial_seqs failed interval check: {e}"))
                        }
                    }
                }
                let mut max_seqs_lo = None;
                let mut max_seqs_hi = None;
                if let Some(expr) = max_seqs {
                    let mloc = format!("{loc}.max_seqs");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval_interval(&interval_env) {
                        Ok((lo, hi)) => {
                            if lo == 0 {
                                ctx.report.push("E01_STATE_SIZE", &mloc, "per_seq max_seqs lower bound must be >= 1");
                            } else {
                                max_seqs_lo = Some(lo);
                            }
                            if hi == 0 {
                                ctx.report.push("E01_STATE_SIZE", &mloc, "per_seq max_seqs upper bound must be >= 1");
                            } else {
                                max_seqs_hi = Some(hi);
                                if *bytes_per_seq > 0
                                    && hi.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)).is_none()
                                {
                                    ctx.report.push(
                                        "E01_STATE_OVERFLOW",
                                        &mloc,
                                        format!(
                                            "per_seq bytes_per_seq ({bytes_per_seq}) * (max_seqs ({hi}) + 1) overflows u64"
                                        ),
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            ctx.report.push("E01_EXPR_EVAL", &mloc, format!("max_seqs failed interval check: {e}"))
                        }
                    }
                }
                let mut seq_bound_checks = vec![
                    (
                        "lower",
                        initial_seqs.as_ref().and_then(|e| e.eval(&env_min).ok()).or(init_seqs_lo),
                        max_seqs.as_ref().and_then(|e| e.eval(&env_min).ok()).or(max_seqs_lo),
                    ),
                    (
                        "upper",
                        initial_seqs.as_ref().and_then(|e| e.eval(&env_max).ok()).or(init_seqs_hi),
                        max_seqs.as_ref().and_then(|e| e.eval(&env_max).ok()).or(max_seqs_hi),
                    ),
                ];
                if let Some(em) = &env_machine {
                    seq_bound_checks.push((
                        "machine",
                        initial_seqs.as_ref().and_then(|e| e.eval(em).ok()),
                        max_seqs.as_ref().and_then(|e| e.eval(em).ok()),
                    ));
                }
                for (tag, init_s, max_s) in seq_bound_checks {
                    if let (Some(init), Some(hi)) = (init_s, max_s) {
                        if init > hi {
                            ctx.report.push(
                                "E01_STATE_SIZE",
                                &loc,
                                format!("per_seq initial_seqs ({init}) exceeds max_seqs ({hi}) at {tag} bounds"),
                            );
                        }
                    }
                }
                if *bytes_per_seq > 0 {
                    let eff_max =
                        max_seqs_hi.unwrap_or_else(|| init_seqs_hi.unwrap_or(max_seqs_overall).max(max_seqs_overall));
                    match eff_max.checked_add(1).and_then(|slots| bytes_per_seq.checked_mul(slots)) {
                        Some(total) => {
                            ctx.state_max_bytes.insert(name.clone(), total);
                        }
                        None => {
                            if max_seqs_hi.is_none() {
                                ctx.report.push(
                                    "E01_STATE_OVERFLOW",
                                    &loc,
                                    format!(
                                        "per_seq bytes_per_seq ({bytes_per_seq}) * (max_seqs ({eff_max}) + 1) overflows u64"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            StateSpec::BytePool { min_bytes, max_bytes, .. } => {
                if let Some(expr) = max_bytes {
                    let mloc = format!("{loc}.max_bytes");
                    ctx.used.mark_expr(expr, manifest);
                    forbid_state_expr_vars(expr, &mloc, &mut ctx.report);
                    match expr.eval_interval(&interval_env) {
                        Ok((min_v, max_v)) => {
                            if min_v == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &mloc,
                                    "byte_pool max_bytes lower bound must be >= 1",
                                );
                            } else if min_v < *min_bytes {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &mloc,
                                    format!(
                                        "byte_pool max_bytes lower bound ({min_v}) is less than min_bytes ({min_bytes})"
                                    ),
                                );
                            }
                            if max_v == 0 {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &mloc,
                                    "byte_pool max_bytes upper bound must be >= 1",
                                );
                            } else if max_v < *min_bytes {
                                ctx.report.push(
                                    "E01_STATE_SIZE",
                                    &mloc,
                                    format!(
                                        "byte_pool max_bytes upper bound ({max_v}) is less than min_bytes ({min_bytes})"
                                    ),
                                );
                            } else {
                                ctx.state_max_bytes.insert(name.clone(), max_v);
                            }
                        }
                        Err(e) => ctx.report.push(
                            "E01_EXPR_EVAL",
                            &mloc,
                            format!("byte_pool max_bytes failed interval check: {e}"),
                        ),
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1c: Buffers
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_buffers(ctx: &mut VerifyCtx<'_>) {
    let manifest = ctx.manifest;
    let env_max = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_max };
    let env_min = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_min, calib: &ctx.calib_min };
    // Minimum allocated buffer extent across all valid machine calibrations (vars at max, calib at min).
    let env_min_alloc = EvalEnv { constants: &manifest.constants, vars: &ctx.vars_max, calib: &ctx.calib_min };
    let interval_env = IntervalEnv {
        constants: &manifest.constants,
        vars_min: &ctx.vars_min,
        vars_max: &ctx.vars_max,
        calib_min: &ctx.calib_min,
        calib_max: &ctx.calib_max,
    };
    let derive_written = derive_written_buffers(manifest);

    let max_tokens =
        ctx.total_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max).unwrap_or_else(|| {
            manifest
                .programs
                .values()
                .filter_map(|p| p.step)
                .map(|s| match s.tokens_per_seq {
                    TokensPerSeq::Fixed(k) => s.max_seqs.saturating_mul(k),
                    TokensPerSeq::Var(_) => s.max_seqs.max(1),
                })
                .max()
                .unwrap_or(1)
        });
    let max_seqs = ctx
        .num_seqs_vars
        .first()
        .and_then(|v| manifest.vars.get(*v))
        .map(|v| v.max)
        .into_iter()
        .chain(manifest.programs.values().filter_map(|p| p.step.map(|s| s.max_seqs)))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_spec_k = manifest
        .programs
        .values()
        .filter_map(|p| p.step.and_then(|s| s.tokens_per_seq.fixed()))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_out_tokens_req = manifest
        .programs
        .values()
        .filter_map(|p| p.step)
        .map(|s| match s.tokens_per_seq {
            TokensPerSeq::Fixed(k) => s.max_seqs.saturating_mul(k),
            TokensPerSeq::Var(_) => s.max_seqs,
        })
        .max()
        .unwrap_or(max_seqs)
        .max(1);
    let has_prefill = manifest.programs.values().any(|p| p.step.is_some_and(|s| s.tokens_per_seq.is_var()));
    let num_media_max = ctx.num_media_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);
    let media_tokens_max = ctx.media_tokens_vars.first().and_then(|v| manifest.vars.get(*v)).map(|v| v.max);

    for (name, buf) in &manifest.buffers {
        let loc = format!("buffers.{name}");
        let arena_spec = manifest.arenas.get(&buf.arena);
        if arena_spec.is_some() {
            ctx.used.arenas.insert(buf.arena.clone());
        } else {
            ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown arena `{}`", buf.arena));
        }

        if let Some(oa) = &buf.overflow_arena {
            if let Some(oa_spec) = manifest.arenas.get(oa) {
                ctx.used.arenas.insert(oa.clone());
                if oa == &buf.arena {
                    ctx.report.push("E01_OVERFLOW_ARENA", &loc, "overflow_arena must differ from primary arena");
                }
                if oa_spec.tier() != ArenaTier::NvmeDirect {
                    ctx.report.push(
                        "E01_OVERFLOW_ARENA",
                        &loc,
                        format!("overflow_arena `{oa}` must have tier `nvme_direct`, found `{}`", oa_spec.tier()),
                    );
                }
                if let Some(primary) = arena_spec {
                    match primary {
                        Arena::HostPinned { respect_ram_budget: true, .. } => {}
                        Arena::HostPinned { respect_ram_budget: false, .. } => {
                            ctx.report.push(
                                "E01_OVERFLOW_ARENA",
                                &loc,
                                format!(
                                    "buffer `{name}` with `overflow_arena` requires primary `host_pinned` arena `{}` to set `respect_ram_budget: true`",
                                    buf.arena
                                ),
                            );
                        }
                        other => {
                            ctx.report.push(
                                "E01_OVERFLOW_ARENA",
                                &loc,
                                format!(
                                    "buffer with `overflow_arena` must have primary arena tier `host_pinned`, found `{}`",
                                    other.tier()
                                ),
                            );
                        }
                    }
                }
            } else {
                ctx.report.push("E01_UNKNOWN_ARENA", &loc, format!("unknown overflow_arena `{oa}`"));
            }
        }

        if buf.reset_before_exec.is_some() {
            if let Some(aspec) = arena_spec {
                if aspec.tier() != ArenaTier::HostMapped {
                    ctx.report.push(
                        "E01_RESET_BEFORE_EXEC_ARENA",
                        &loc,
                        format!(
                            "`reset_before_exec` is only supported on `host_mapped` buffers, found `{}` arena `{}`",
                            aspec.tier(),
                            buf.arena
                        ),
                    );
                }
            }
        }

        if buf.preserve_on_reset && buf.kind != BufferKind::Carry {
            ctx.report.push(
                "E01_PRESERVE_ON_RESET",
                &loc,
                format!("`preserve_on_reset: true` is only valid on `carry` buffers, found `{}`", buf.kind),
            );
        }

        for dim in &buf.shape {
            ctx.used.mark_dim(dim, manifest);
        }
        if let Err(err) = resolve_buffer_bytes(buf, &env_min) {
            ctx.report.push("E01_BUFFER_SIZE", &loc, format!("invalid shape or overflow at lower bounds: {err}"));
        }
        match resolve_buffer_bytes(buf, &env_max) {
            Ok(bytes) => {
                ctx.buffer_max_bytes.insert(name.clone(), bytes);
            }
            Err(err) => {
                ctx.report.push("E01_BUFFER_SIZE", &loc, format!("invalid shape or overflow at upper bounds: {err}"));
            }
        }

        if let Some(align) = buf.align {
            if align == 0 || !align.is_power_of_two() {
                ctx.report.push("E01_BUFFER_ALIGN", &loc, format!("align ({align}) must be a power of two >= 1"));
            }
        }
        if let Some(Arena::NvmeDirect { align_bytes, .. }) = arena_spec {
            let min_align = (*align_bytes).max(KEW_ALIGN_BYTES);
            if buf.align.is_some_and(|a| a < min_align) {
                ctx.report.push("E01_NVME_ALIGN", &loc, format!("nvme_direct buffer align must be >= {min_align}"));
            }
        }

        // Fill validation (kind, dtype, arena, rank & capacity at min/max)
        if let Some(fill) = buf.fill {
            let allowed_kinds = fill.allowed_buffer_kinds();
            if !allowed_kinds.contains(&buf.kind) {
                ctx.report.push(
                    "E01_FILL_KIND",
                    &loc,
                    format!("fill `{fill}` requires buffer kind in {:?}, found `{}`", allowed_kinds, buf.kind),
                );
            }
            if !fill.allowed_dtypes().contains(&buf.dtype) {
                ctx.report.push(
                    "E01_FILL_DTYPE",
                    &loc,
                    format!(
                        "fill `{fill}` does not allow dtype `{}` (allowed: {:?})",
                        buf.dtype,
                        fill.allowed_dtypes()
                    ),
                );
            }
            if arena_spec.is_some_and(|a| a.tier() == ArenaTier::NvmeDirect) || buf.overflow_arena.is_some() {
                ctx.report.push(
                    "E01_FILL_ARENA",
                    &loc,
                    format!("fill `{fill}` buffer `{name}` cannot reside in or overflow to `nvme_direct`"),
                );
            }
            if fill == Fill::StateCapacity {
                let cap_state = buf.domain.as_ref().and_then(|d| d.capacity_of.as_deref());
                if cap_state.is_none() {
                    ctx.report.push(
                        "E01_FILL_STATE_CAP",
                        &loc,
                        "fill `state_capacity` requires `domain.capacity_of` referencing a state",
                    );
                }
            }
            verify_fill_shape(
                fill,
                buf,
                manifest,
                &ctx.total_tokens_vars,
                max_tokens.max(1),
                max_seqs,
                max_spec_k,
                max_out_tokens_req,
                has_prefill,
                num_media_max,
                media_tokens_max,
                &env_min_alloc,
                &env_max,
                &loc,
                &mut ctx.report,
            );
        }

        // Domain validation
        if let Some(dom) = &buf.domain {
            verify_buffer_domain(buf, dom, manifest, &interval_env, &mut ctx.used, &loc, &mut ctx.report);
        }

        // Bind validation
        if !buf.bind.is_empty() && !matches!(buf.kind, BufferKind::Weight | BufferKind::Source) {
            ctx.report.push(
                "E01_BIND_KIND",
                &loc,
                format!("`bind` is only valid on `weight` or `source` buffers, found `{}`", buf.kind),
            );
        }
        if buf.bind.is_empty() {
            if buf.kind == BufferKind::Weight && !derive_written.contains(name.as_str()) {
                ctx.report.push(
                    "E01_UNBOUND_WEIGHT",
                    &loc,
                    format!(
                        "weight buffer `{name}` has empty `bind: []` and is not written by any `derive: true` program"
                    ),
                );
            } else if buf.kind == BufferKind::Source {
                ctx.report.push(
                    "E01_UNBOUND_WEIGHT",
                    &loc,
                    format!("source buffer `{name}` must declare non-empty `bind`"),
                );
            }
        }
        for (bi, entry) in buf.bind.iter().enumerate() {
            verify_bind_entry(entry, &format!("{loc}.bind[{bi}]"), &mut ctx.report);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_fill_shape(
    fill: Fill,
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
    max_tokens: u64,
    max_seqs: u64,
    max_spec_k: u64,
    max_out_tokens_req: u64,
    has_prefill: bool,
    num_media_max: Option<u64>,
    media_tokens_max: Option<u64>,
    env_min_alloc: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) {
    let eval_1d_min_cap = |min_required: u64, role_label: &str, rep: &mut VerifyReport| {
        if buf.shape.len() != 1 {
            rep.push(
                "E01_FILL_SHAPE",
                loc,
                format!("fill `{role_label}` requires a 1D shape (found {}D)", buf.shape.len()),
            );
            return;
        }
        if let Ok(lo) = buf.shape[0].eval(env_min_alloc) {
            if lo < min_required {
                rep.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!(
                        "fill `{role_label}` minimum allocated length ({lo}) is smaller than required capacity ({min_required})"
                    ),
                );
            }
        }
        if let Ok(hi) = buf.shape[0].eval(env_max) {
            if hi < min_required {
                rep.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!(
                        "fill `{role_label}` maximum allocated length ({hi}) is smaller than required capacity ({min_required})"
                    ),
                );
            }
        }
    };

    // Accepts `[1]` (scalar broadcast) OR `[>= min_required]` (per-sequence / batched vector).
    let eval_1d_scalar_or_min_cap = |min_required: u64, role_label: &str, rep: &mut VerifyReport| {
        if buf.shape.len() != 1 {
            rep.push(
                "E01_FILL_SHAPE",
                loc,
                format!("fill `{role_label}` requires a 1D shape (found {}D)", buf.shape.len()),
            );
            return;
        }
        for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
            if let Ok(len) = buf.shape[0].eval(env) {
                if len != 1 && len < min_required {
                    rep.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!("fill `{role_label}` {tag} allocated length ({len}) must be 1 or >= {min_required}"),
                    );
                }
            }
        }
    };

    match fill {
        Fill::InputTokens => {
            let min_req = if has_prefill { max_tokens } else { max_seqs };
            eval_1d_min_cap(min_req, "input_tokens", report);
        }
        Fill::Position => {
            verify_position_fill_shape(
                buf,
                manifest,
                total_tokens_vars,
                max_tokens,
                env_min_alloc,
                env_max,
                loc,
                report,
            );
        }
        Fill::Valid => {
            eval_1d_min_cap(max_tokens, "valid", report);
        }
        Fill::Slot => {
            eval_1d_min_cap(max_seqs, "slot", report);
        }
        Fill::SeqLen => {
            eval_1d_min_cap(max_seqs, "seq_len", report);
        }
        Fill::CuSeqlens => {
            eval_1d_min_cap(max_seqs.saturating_add(1), "cu_seqlens", report);
        }
        Fill::Temperature => {
            eval_1d_scalar_or_min_cap(max_seqs, "temperature", report);
        }
        Fill::TopK => {
            eval_1d_scalar_or_min_cap(max_seqs, "top_k", report);
        }
        Fill::TopP => {
            eval_1d_scalar_or_min_cap(max_seqs, "top_p", report);
        }
        Fill::MinP => {
            eval_1d_scalar_or_min_cap(max_seqs, "min_p", report);
        }
        Fill::Seed => {
            eval_1d_scalar_or_min_cap(max_seqs, "seed", report);
        }
        Fill::StateCapacity => {
            eval_1d_min_cap(1, "state_capacity", report);
        }
        Fill::OffloadPolicy => {
            eval_1d_min_cap(2, "offload_policy", report);
        }
        Fill::AcceptedCount => {
            eval_1d_scalar_or_min_cap(max_seqs, "accepted_count", report);
        }
        Fill::OutputTokens => match buf.shape.as_slice() {
            [d0] => {
                for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                    if let Ok(len) = d0.eval(env) {
                        if len != 1 && len < max_out_tokens_req {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "1D fill `output_tokens` {tag} length ({len}) must be 1 or >= max step tokens ({max_out_tokens_req})"
                                ),
                            );
                        }
                    }
                }
            }
            [d0, d1] => {
                for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                    if let Ok(s) = d0.eval(env) {
                        if s != 1 && s < max_seqs {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "2D fill `output_tokens` axis 0 {tag} ({s}) must be 1 or >= max_seqs ({max_seqs})"
                                ),
                            );
                        }
                    }
                    if let Ok(k) = d1.eval(env) {
                        if k < max_spec_k {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "2D fill `output_tokens` axis 1 {tag} ({k}) is smaller than max tokens_per_seq ({max_spec_k})"
                                ),
                            );
                        }
                    }
                }
            }
            _ => report.push(
                "E01_FILL_SHAPE",
                loc,
                format!("fill `output_tokens` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
            ),
        },
        Fill::Logits => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!(
                        "fill `logits` requires a 1D `[VOCAB]` or 2D `[rows, VOCAB]` shape (found {}D)",
                        buf.shape.len()
                    ),
                );
                return;
            }
            let last_dim = buf.shape.last().expect("checked non-empty");
            if let Dim::Ident(id) = last_dim {
                if manifest.vars.contains_key(id) {
                    report.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!("fill `logits` last dimension (`VOCAB`) cannot be dynamic var `{id}`"),
                    );
                }
            }
            for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                if let Ok(v) = last_dim.eval(env) {
                    if v == 0 {
                        report.push("E01_FILL_SHAPE", loc, format!("fill `logits` {tag} vocab size must be >= 1"));
                    }
                }
                if buf.shape.len() == 2 {
                    if let Ok(rows) = buf.shape[0].eval(env) {
                        if rows == 0 {
                            report.push("E01_FILL_SHAPE", loc, format!("2D fill `logits` {tag} rows must be >= 1"));
                        }
                    }
                }
            }
        }
        Fill::NgramIds => {
            verify_ngram_ids_fill_shape(
                buf,
                manifest,
                total_tokens_vars,
                max_tokens,
                env_min_alloc,
                env_max,
                loc,
                report,
            );
        }
        Fill::CacheSlotOwner => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `cache_slot_owner` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
                );
            }
        }
        Fill::PageTable => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `page_table` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
                );
                return;
            }
            for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                if let Ok(cap) = buf.shape[0].eval(env) {
                    if cap < max_seqs {
                        report.push(
                            "E01_FILL_SHAPE",
                            loc,
                            format!(
                                "fill `page_table` axis 0 {tag} ({cap}) is smaller than required num_seqs capacity ({max_seqs})"
                            ),
                        );
                    }
                }
            }
        }
        Fill::LineTable => {
            eval_1d_min_cap(max_seqs, "line_table", report);
        }
        Fill::TokenToSeq => {
            eval_1d_min_cap(max_tokens, "token_to_seq", report);
        }
        Fill::MediaPixels => {
            if buf.shape.is_empty() || buf.shape.len() > 4 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `media_pixels` requires a 1D..=4D shape (found {}D)", buf.shape.len()),
                );
            }
        }
        Fill::MediaGrid => {
            if buf.shape.is_empty() || buf.shape.len() > 2 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `media_grid` requires a 1D or 2D shape (found {}D)", buf.shape.len()),
                );
                return;
            }
            let min_req = num_media_max.unwrap_or(1).max(1);
            for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                if let Ok(cap) = buf.shape[0].eval(env) {
                    if cap < min_req {
                        report.push(
                            "E01_FILL_SHAPE",
                            loc,
                            format!("fill `media_grid` axis 0 {tag} ({cap}) is smaller than num_media max ({min_req})"),
                        );
                    }
                }
            }
        }
        Fill::MediaEmbeds => {
            if buf.shape.is_empty() || buf.shape.len() > 3 {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("fill `media_embeds` requires a 1D..=3D shape (found {}D)", buf.shape.len()),
                );
                return;
            }
            if let Some(mt_max) = media_tokens_max {
                for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
                    let elems =
                        buf.shape.iter().try_fold(1u64, |acc, d| d.eval(env).ok().and_then(|v| acc.checked_mul(v)));
                    if let Some(total) = elems {
                        if total < mt_max {
                            report.push(
                                "E01_FILL_SHAPE",
                                loc,
                                format!(
                                    "fill `media_embeds` {tag} element count ({total}) is smaller than media_tokens max ({mt_max})"
                                ),
                            );
                        }
                    }
                }
            }
        }
        Fill::MediaMask => {
            eval_1d_min_cap(max_tokens, "media_mask", report);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_position_fill_shape(
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
    max_tokens: u64,
    env_min_alloc: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) {
    if buf.shape.is_empty() || buf.shape.len() > 2 {
        report.push(
            "E01_FILL_SHAPE",
            loc,
            format!(
                "fill `position` requires a 1D `[total_tokens]` or 2D `[W, total_tokens]` shape (found {}D)",
                buf.shape.len()
            ),
        );
        return;
    }
    if buf.shape.len() == 1 {
        if let Dim::Ident(id) = &buf.shape[0] {
            if manifest.vars.contains_key(id) && !total_tokens_vars.contains(&id.as_str()) {
                report.push(
                    "E01_FILL_SHAPE",
                    loc,
                    format!("1D fill `position` var `{id}` must have role `total_tokens`"),
                );
            }
        }
        for (tag, env) in [("minimum", env_min_alloc), ("maximum", env_max)] {
            if let Ok(n) = buf.shape[0].eval(env) {
                if n < max_tokens {
                    report.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!(
                            "1D fill `position` {tag} length ({n}) is smaller than total_tokens max ({max_tokens})"
                        ),
                    );
                }
            }
        }
    } else {
        // Axis 0 MUST be a static constant W >= 2 (use 1D `[total_tokens]` for single-axis positions).
        let axis0_val = match &buf.shape[0] {
            Dim::Const(w) => Some(*w),
            Dim::Ident(id) => manifest.constants.get(id).and_then(|c| c.as_u64()),
            Dim::Calib { .. } => None,
        };
        if !axis0_val.is_some_and(|w| w >= 2) {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `position` must have shape `[W, total_tokens]` where axis 0 is a static constant `W >= 2`",
            );
        }
        // Axis 1 MUST match the `total_tokens` var or a static constant count >= max_tokens.
        let axis1_ok = match &buf.shape[1] {
            Dim::Const(n) => *n >= max_tokens,
            Dim::Ident(id) => {
                if manifest.vars.contains_key(id) {
                    total_tokens_vars.contains(&id.as_str())
                } else {
                    manifest.constants.get(id).and_then(|c| c.as_u64()).is_some_and(|n| n >= max_tokens)
                }
            }
            Dim::Calib { .. } => false,
        };
        if !axis1_ok {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                format!(
                    "2D fill `position` must have shape `[W, total_tokens]` where axis 1 matches the `total_tokens` var or a static count >= {max_tokens}"
                ),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_ngram_ids_fill_shape(
    buf: &BufferSpec,
    manifest: &Manifest,
    total_tokens_vars: &[&str],
    max_tokens: u64,
    env_min_alloc: &EvalEnv<'_>,
    env_max: &EvalEnv<'_>,
    loc: &str,
    report: &mut VerifyReport,
) {
    if buf.shape.is_empty() || buf.shape.len() > 2 {
        report.push(
            "E01_FILL_SHAPE",
            loc,
            format!(
                "fill `ngram_ids` requires a 1D `[N]` (when total_tokens max == 1) or 2D `[total_tokens, N]` shape (found {}D)",
                buf.shape.len()
            ),
        );
        return;
    }

    let dim_is_pos_const = |dim: &Dim| -> Option<u64> {
        match dim {
            Dim::Const(v) if *v >= 1 => Some(*v),
            Dim::Ident(id) => manifest.constants.get(id).and_then(|c| c.as_u64()).filter(|&v| v >= 1),
            _ => None,
        }
    };

    if buf.shape.len() == 1 {
        if max_tokens > 1 {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                format!(
                    "1D fill `ngram_ids` shape `[N]` is only valid when `total_tokens` max == 1 (found max {max_tokens}; use `[total_tokens, N]`)"
                ),
            );
        }
        if dim_is_pos_const(&buf.shape[0]).is_none() {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "1D fill `ngram_ids` shape `[N]` requires axis 0 to be a static constant `N >= 1`",
            );
        }
    } else {
        // 2D shape MUST be `[total_tokens, N]`.
        let axis0_ok = match &buf.shape[0] {
            Dim::Const(n) => *n >= max_tokens.max(1),
            Dim::Ident(id) => {
                if manifest.vars.contains_key(id) {
                    total_tokens_vars.contains(&id.as_str())
                } else {
                    manifest.constants.get(id).and_then(|c| c.as_u64()).is_some_and(|n| n >= max_tokens.max(1))
                }
            }
            Dim::Calib { .. } => false,
        };
        if !axis0_ok {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `ngram_ids` must have shape `[total_tokens, N]` where axis 0 matches the `total_tokens` var or a static count >= total_tokens.max",
            );
        }
        if dim_is_pos_const(&buf.shape[1]).is_none() {
            report.push(
                "E01_FILL_SHAPE",
                loc,
                "2D fill `ngram_ids` must have shape `[total_tokens, N]` where axis 1 is a static constant `N >= 1`",
            );
        }
        for env in [env_min_alloc, env_max] {
            if let Ok(rows) = buf.shape[0].eval(env) {
                if rows < max_tokens {
                    report.push(
                        "E01_FILL_SHAPE",
                        loc,
                        format!("2D fill `ngram_ids` rows ({rows}) is smaller than total_tokens max ({max_tokens})"),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_buffer_domain(
    buf: &BufferSpec,
    dom: &Domain,
    manifest: &Manifest,
    interval_env: &IntervalEnv<'_>,
    used: &mut UsageTracker,
    loc: &str,
    report: &mut VerifyReport,
) {
    if let Some(st_name) = &dom.capacity_of {
        if buf.fill != Some(Fill::StateCapacity) {
            report.push(
                "E01_DOMAIN_CAPACITY_OF",
                loc,
                format!("domain.capacity_of (`{st_name}`) is only valid on buffers with `fill: \"state_capacity\"`"),
            );
        }
        if manifest.states.contains_key(st_name) {
            used.states.insert(st_name.clone());
        } else {
            report.push("E01_DOMAIN_REF", loc, format!("domain.capacity_of references unknown state `{st_name}`"));
        }
    }
    if let Some(target) = &dom.index_into {
        if !buf.dtype.is_integer() || buf.dtype.is_sub_byte() {
            report.push(
                "E01_DOMAIN_DTYPE",
                loc,
                format!("domain.index_into requires a byte-addressable integer buffer dtype, found `{}`", buf.dtype),
            );
        }
        if manifest.buffers.contains_key(target) {
            used.buffers.insert(target.clone());
        } else if manifest.states.contains_key(target) {
            used.states.insert(target.clone());
        } else {
            report.push("E01_DOMAIN_REF", loc, format!("domain.index_into references unknown buffer/state `{target}`"));
        }
    }
    if let Some(0) = dom.stride {
        report.push("E01_DOMAIN_STRIDE", loc, "domain.stride must be >= 1");
    }

    let mark_bound = |b: &Bound, used: &mut UsageTracker| {
        if let Bound::Expr(e) = b {
            used.mark_expr(e, manifest);
        }
    };
    if let Some(b) = &dom.min {
        mark_bound(b, used);
    }
    if let Some(b) = &dom.max {
        mark_bound(b, used);
    }

    enum EvalDomainBound<'a> {
        Const(ConstValue),
        Expr { expr: &'a Expr, min: u64, max: u64 },
    }

    fn eval_bound<'a>(
        b: &'a Bound,
        tag: &str,
        loc: &str,
        interval_env: &IntervalEnv<'_>,
        rep: &mut VerifyReport,
    ) -> Option<EvalDomainBound<'a>> {
        match b {
            Bound::Int(v) => Some(EvalDomainBound::Const(ConstValue::Int(*v))),
            Bound::Float(v) => {
                if !v.is_finite() {
                    rep.push("E01_DOMAIN_BOUND", loc, format!("domain {tag} bound must be finite"));
                    None
                } else {
                    Some(EvalDomainBound::Const(ConstValue::Float(*v)))
                }
            }
            Bound::Expr(e) => match e.eval_interval(interval_env) {
                Ok((lo, hi)) => Some(EvalDomainBound::Expr { expr: e, min: lo, max: hi }),
                Err(err) => {
                    rep.push("E01_DOMAIN_BOUND", loc, format!("domain {tag} bound expr error: {err}"));
                    None
                }
            },
        }
    }

    let min_b = dom.min.as_ref().and_then(|b| eval_bound(b, "min", loc, interval_env, report));
    let max_b = dom.max.as_ref().and_then(|b| eval_bound(b, "max", loc, interval_env, report));

    if let (Some(lo_b), Some(hi_b)) = (min_b, max_b) {
        match (lo_b, hi_b) {
            (EvalDomainBound::Const(l), EvalDomainBound::Const(h)) => {
                if l.cmp_num(h) == Some(std::cmp::Ordering::Greater) {
                    report.push("E01_DOMAIN_RANGE", loc, format!("domain min ({l}) exceeds max ({h})"));
                }
            }
            (EvalDomainBound::Expr { max: min_hi, .. }, EvalDomainBound::Const(c)) => {
                if ConstValue::Uint(min_hi).cmp_num(c) == Some(std::cmp::Ordering::Greater) {
                    report.push(
                        "E01_DOMAIN_RANGE",
                        loc,
                        format!("domain min upper bound ({min_hi}) exceeds constant max ({c})"),
                    );
                }
            }
            (EvalDomainBound::Const(c), EvalDomainBound::Expr { min: max_lo, .. }) => {
                if c.cmp_num(ConstValue::Uint(max_lo)) == Some(std::cmp::Ordering::Greater) {
                    report.push(
                        "E01_DOMAIN_RANGE",
                        loc,
                        format!("domain constant min ({c}) exceeds max lower bound ({max_lo})"),
                    );
                }
            }
            (
                EvalDomainBound::Expr { expr: e_min, min: min_lo, max: min_hi },
                EvalDomainBound::Expr { expr: e_max, min: max_lo, max: max_hi },
            ) => {
                if min_lo > max_hi {
                    report.push(
                        "E01_DOMAIN_RANGE",
                        loc,
                        format!("domain min lower bound ({min_lo}) exceeds max upper bound ({max_hi})"),
                    );
                } else if max_lo == max_hi && min_hi > max_lo {
                    report.push(
                        "E01_DOMAIN_RANGE",
                        loc,
                        format!("domain min upper bound ({min_hi}) exceeds constant max ({max_lo})"),
                    );
                } else if min_lo == min_hi && min_lo > max_lo {
                    report.push(
                        "E01_DOMAIN_RANGE",
                        loc,
                        format!("domain constant min ({min_lo}) exceeds max lower bound ({max_lo})"),
                    );
                } else {
                    let corners = [
                        (
                            "lower",
                            EvalEnv {
                                constants: interval_env.constants,
                                vars: interval_env.vars_min,
                                calib: interval_env.calib_min,
                            },
                        ),
                        (
                            "upper",
                            EvalEnv {
                                constants: interval_env.constants,
                                vars: interval_env.vars_max,
                                calib: interval_env.calib_max,
                            },
                        ),
                        (
                            "vars_min/calib_max",
                            EvalEnv {
                                constants: interval_env.constants,
                                vars: interval_env.vars_min,
                                calib: interval_env.calib_max,
                            },
                        ),
                        (
                            "vars_max/calib_min",
                            EvalEnv {
                                constants: interval_env.constants,
                                vars: interval_env.vars_max,
                                calib: interval_env.calib_min,
                            },
                        ),
                    ];
                    for (tag, env) in corners {
                        if let (Ok(l), Ok(h)) = (e_min.eval(&env), e_max.eval(&env)) {
                            if l > h {
                                report.push(
                                    "E01_DOMAIN_RANGE",
                                    loc,
                                    format!("domain min ({l}) exceeds max ({h}) at {tag} bounds"),
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn verify_bind_entry(entry: &BindEntry, loc: &str, report: &mut VerifyReport) {
    match entry {
        BindEntry::Tensor(t) => {
            if t.trim().is_empty() {
                report.push("E01_BIND_EMPTY", loc, "bound tensor name must not be empty");
            }
        }
        BindEntry::Segment(seg) => {
            if seg.tensor.trim().is_empty() {
                report.push("E01_BIND_EMPTY", loc, "bound tensor name must not be empty");
            }
            if let Some([r0, r1]) = seg.rows {
                if r0 >= r1 {
                    report.push("E01_BIND_RANGE", loc, format!("invalid row range [{r0}, {r1})"));
                }
            }
            if let Some([c0, c1]) = seg.cols {
                if c0 >= c1 {
                    report.push("E01_BIND_RANGE", loc, format!("invalid col range [{c0}, {c1})"));
                }
            }
            if let Some(inter) = &seg.interleave {
                if inter.with.trim().is_empty() || inter.rows == 0 {
                    report.push(
                        "E01_BIND_INTERLEAVE",
                        loc,
                        "interleave requires non-empty `with` tensor and rows >= 1",
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1d: Modules
// ---------------------------------------------------------------------------

pub(super) fn verify_rule1_modules(ctx: &mut VerifyCtx<'_>) {
    for (name, mspec) in &ctx.manifest.modules {
        let loc = format!("modules.{name}");
        if let Err(msg) = validate_relative_artifact_path(&mspec.source) {
            ctx.report.push("E01_MODULE_SOURCE", &loc, msg);
        }
        if !is_valid_sha256_hex(&mspec.sha256) {
            ctx.report.push(
                "E01_MODULE_SHA256",
                &loc,
                format!("module sha256 `{}` must be 64 hex characters", mspec.sha256),
            );
        }
        for (arch, arch_src) in &mspec.arch_sources {
            let aloc = format!("{loc}.arch_sources.{arch}");
            if arch.trim().is_empty() {
                ctx.report.push("E01_MODULE_ARCH", &aloc, "arch_sources key must not be empty");
            }
            if let Err(msg) = validate_relative_artifact_path(&arch_src.source) {
                ctx.report.push("E01_MODULE_SOURCE", &aloc, msg);
            }
            if !is_valid_sha256_hex(&arch_src.sha256) {
                ctx.report.push(
                    "E01_MODULE_SHA256",
                    &aloc,
                    format!("arch module sha256 `{}` must be 64 hex characters", arch_src.sha256),
                );
            }
        }
    }
}
