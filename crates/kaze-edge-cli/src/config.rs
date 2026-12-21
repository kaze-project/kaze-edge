//! Optional workspace configuration (`kaze-edge.toml`) discovery and path resolution.
//!
//! Model repositories can drop a `kaze-edge.toml` at their root with top-level defaults,
//! an optional `[defaults]` table, and named `[targets.<name>]` profiles so CLI commands
//! can use `--target <name>` instead of repeating `--manifest` / `--kernels` / `--weights`
//! / `--machine` flags. Unknown keys fail closed via `#[serde(deny_unknown_fields)]`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::ValueEnum;
use kaze_edge_mem::PinMode;
use serde::Deserialize;

/// CLI pinning mode selector for `host_pinned` arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliPinMode {
    PinAfterFill,
    NaiveHostAlloc,
}

impl CliPinMode {
    pub fn to_mem_pin_mode(self) -> PinMode {
        match self {
            Self::PinAfterFill => PinMode::PinAfterFill,
            Self::NaiveHostAlloc => PinMode::NaiveHostAlloc,
        }
    }
}

/// Filename searched upward from the current working directory when `--config` is omitted.
pub const CONFIG_FILENAME: &str = "kaze-edge.toml";

/// Top-level `kaze-edge.toml` schema.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceConfig {
    #[serde(default)]
    pub default_target: Option<String>,
    #[serde(default)]
    pub gpu: Option<u32>,
    #[serde(default)]
    pub machine: Option<PathBuf>,
    #[serde(default)]
    pub nvme_dir: Option<PathBuf>,
    #[serde(default, alias = "kew_cache")]
    pub kew_cache_dir: Option<PathBuf>,
    #[serde(default, alias = "weights")]
    pub weights_dir: Option<PathBuf>,
    #[serde(default, alias = "tokenizer")]
    pub tokenizer_dir: Option<PathBuf>,
    #[serde(default, alias = "kernels")]
    pub kernels_dir: Option<PathBuf>,
    #[serde(default)]
    pub ram_budget: Option<String>,
    #[serde(default)]
    pub preserve_expert_cache: Option<bool>,
    #[serde(default)]
    pub defaults: DefaultsConfig,
    #[serde(default)]
    pub targets: BTreeMap<String, TargetConfig>,
}

/// Optional `[defaults]` table shared across targets in `kaze-edge.toml`.
pub type DefaultsConfig = TargetConfig;

/// Path and hardware defaults for one target profile (`[targets.<name>]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetConfig {
    #[serde(default)]
    pub gpu: Option<u32>,
    #[serde(default)]
    pub manifest: Option<PathBuf>,
    #[serde(default)]
    pub reference: Option<PathBuf>,
    #[serde(default, alias = "kernels_dir")]
    pub kernels: Option<PathBuf>,
    #[serde(default, alias = "weights_dir")]
    pub weights: Option<PathBuf>,
    #[serde(default)]
    pub draft_weights: Option<PathBuf>,
    #[serde(default, alias = "kew_cache_dir")]
    pub kew_cache: Option<PathBuf>,
    #[serde(default, alias = "tokenizer_dir")]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub machine: Option<PathBuf>,
    #[serde(default)]
    pub workload: Option<PathBuf>,
    #[serde(default)]
    pub nvme_dir: Option<PathBuf>,
    #[serde(default)]
    pub ram_budget: Option<String>,
    #[serde(default)]
    pub preserve_expert_cache: Option<bool>,
}

/// Loaded `kaze-edge.toml` paired with its base directory for relative path resolution.
#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub base_dir: PathBuf,
    pub config: WorkspaceConfig,
}

impl LoadedConfig {
    /// Loads an explicit config file path, or walks upward from `std::env::current_dir()`
    /// looking for `kaze-edge.toml`. Returns `Ok(None)` when no config file is found.
    pub fn discover(explicit: Option<&Path>) -> Result<Option<Self>, String> {
        let path = if let Some(p) = explicit {
            if !p.is_file() {
                return Err(format!("config file `{}` not found", p.display()));
            }
            p.to_path_buf()
        } else {
            let Ok(mut cur) = std::env::current_dir() else {
                return Ok(None);
            };
            let mut found = None;
            loop {
                let cand = cur.join(CONFIG_FILENAME);
                if cand.is_file() {
                    found = Some(cand);
                    break;
                }
                if !cur.pop() {
                    break;
                }
            }
            let Some(p) = found else {
                return Ok(None);
            };
            p
        };

        let raw = std::fs::read_to_string(&path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        let config: WorkspaceConfig =
            toml::from_str(&raw).map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
        let base_dir = path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
        Ok(Some(Self { base_dir, config }))
    }

    /// Resolves a merged [`TargetConfig`] for `target_name` (or `default_target`, or `"default"`
    /// if `[targets.default]` is declared), layering top-level defaults -> `[defaults]` ->
    /// `[targets.<name>]` and resolving relative paths against the directory containing `kaze-edge.toml`.
    pub fn resolve_target(&self, target_name: Option<&str>) -> Result<TargetConfig, String> {
        let selected = target_name
            .or(self.config.default_target.as_deref())
            .or_else(|| self.config.targets.contains_key("default").then_some("default"));

        let mut merged = TargetConfig {
            gpu: self.config.gpu,
            manifest: None,
            reference: None,
            kernels: self.config.kernels_dir.clone(),
            weights: self.config.weights_dir.clone(),
            draft_weights: None,
            kew_cache: self.config.kew_cache_dir.clone(),
            tokenizer: self.config.tokenizer_dir.clone(),
            machine: self.config.machine.clone(),
            workload: None,
            nvme_dir: self.config.nvme_dir.clone(),
            ram_budget: self.config.ram_budget.clone(),
            preserve_expert_cache: self.config.preserve_expert_cache,
        };

        overlay_target(&mut merged, &self.config.defaults);

        if let Some(name) = selected {
            let Some(t) = self.config.targets.get(name) else {
                let avail: Vec<&str> = self.config.targets.keys().map(String::as_str).collect();
                return Err(format!(
                    "unknown target `{name}` in `{CONFIG_FILENAME}` (available: {})",
                    if avail.is_empty() { "<none>".to_string() } else { avail.join(", ") }
                ));
            };
            overlay_target(&mut merged, t);
        }
        resolve_paths(&self.base_dir, &mut merged);
        Ok(merged)
    }
}

fn overlay_target(dst: &mut TargetConfig, src: &TargetConfig) {
    if src.gpu.is_some() {
        dst.gpu = src.gpu;
    }
    if src.manifest.is_some() {
        dst.manifest.clone_from(&src.manifest);
    }
    if src.reference.is_some() {
        dst.reference.clone_from(&src.reference);
    }
    if src.kernels.is_some() {
        dst.kernels.clone_from(&src.kernels);
    }
    if src.weights.is_some() {
        dst.weights.clone_from(&src.weights);
    }
    if src.draft_weights.is_some() {
        dst.draft_weights.clone_from(&src.draft_weights);
    }
    if src.kew_cache.is_some() {
        dst.kew_cache.clone_from(&src.kew_cache);
    }
    if src.tokenizer.is_some() {
        dst.tokenizer.clone_from(&src.tokenizer);
    }
    if src.machine.is_some() {
        dst.machine.clone_from(&src.machine);
    }
    if src.workload.is_some() {
        dst.workload.clone_from(&src.workload);
    }
    if src.nvme_dir.is_some() {
        dst.nvme_dir.clone_from(&src.nvme_dir);
    }
    if src.ram_budget.is_some() {
        dst.ram_budget.clone_from(&src.ram_budget);
    }
    if src.preserve_expert_cache.is_some() {
        dst.preserve_expert_cache = src.preserve_expert_cache;
    }
}

fn resolve_rel(base: &Path, path: &mut Option<PathBuf>) {
    if let Some(p) = path.as_mut() {
        if p.is_relative() {
            *p = base.join(&*p);
        }
    }
}

fn resolve_paths(base: &Path, cfg: &mut TargetConfig) {
    resolve_rel(base, &mut cfg.manifest);
    resolve_rel(base, &mut cfg.reference);
    resolve_rel(base, &mut cfg.kernels);
    resolve_rel(base, &mut cfg.weights);
    resolve_rel(base, &mut cfg.draft_weights);
    resolve_rel(base, &mut cfg.kew_cache);
    resolve_rel(base, &mut cfg.tokenizer);
    resolve_rel(base, &mut cfg.machine);
    resolve_rel(base, &mut cfg.workload);
    resolve_rel(base, &mut cfg.nvme_dir);
}

/// Returns the default NVMe spill directory from `$KAZE_EDGE_SPILL_DIR`, falling back to
/// `<temp_dir>/kaze-edge-spill` (never hardcodes a user-specific filesystem path).
pub fn default_nvme_dir() -> PathBuf {
    std::env::var_os("KAZE_EDGE_SPILL_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kaze-edge-spill"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_defaults_and_named_target_relative_paths() {
        let raw = r#"
default_target = "uva"
gpu = 1
ram_budget = "64G"
preserve_expert_cache = true

[defaults]
kernels = "build"
machine = "machine.toml"

[targets.uva]
manifest = "manifests/model_uva.json"
reference = "manifests/model_ref.json"
ram_budget = "48G"
preserve_expert_cache = false

[targets.dma]
gpu = 2
manifest = "manifests/model_dma.json"
kew_cache = "/abs/cache"
tokenizer = "tok"
"#;
        let cfg: WorkspaceConfig = toml::from_str(raw).expect("parse toml");
        let loaded = LoadedConfig { base_dir: PathBuf::from("/workspace/model"), config: cfg };
        let uva = loaded.resolve_target(None).expect("resolve default target");
        assert_eq!(uva.gpu, Some(1));
        assert_eq!(uva.manifest.as_deref(), Some(Path::new("/workspace/model/manifests/model_uva.json")));
        assert_eq!(uva.reference.as_deref(), Some(Path::new("/workspace/model/manifests/model_ref.json")));
        assert_eq!(uva.kernels.as_deref(), Some(Path::new("/workspace/model/build")));
        assert_eq!(uva.ram_budget.as_deref(), Some("48G"));
        assert_eq!(uva.preserve_expert_cache, Some(false));

        let dma = loaded.resolve_target(Some("dma")).expect("resolve dma");
        assert_eq!(dma.gpu, Some(2));
        assert_eq!(dma.kew_cache.as_deref(), Some(Path::new("/abs/cache")));
        assert_eq!(dma.tokenizer.as_deref(), Some(Path::new("/workspace/model/tok")));
        assert_eq!(dma.machine.as_deref(), Some(Path::new("/workspace/model/machine.toml")));
        assert_eq!(dma.ram_budget.as_deref(), Some("64G"));
        assert_eq!(dma.preserve_expert_cache, Some(true));
    }

    #[test]
    fn falls_back_to_default_target_and_supports_top_level_fields() {
        let raw = r#"
gpu = 0
machine = "machine.toml"
nvme_dir = "/path/to/nvme/spill"
weights_dir = "/path/to/weights"
tokenizer_dir = "/path/to/tokenizer"

[targets.default]
manifest = "manifests/model.json"
reference = "manifests/model_ref.json"
kernels = "build"
draft_weights = "/path/to/draft"
kew_cache = "/path/to/cache.kew"
"#;
        let cfg: WorkspaceConfig = toml::from_str(raw).expect("parse documented config");
        let loaded = LoadedConfig { base_dir: PathBuf::from("/repo"), config: cfg };
        let resolved = loaded.resolve_target(None).expect("auto-select [targets.default]");
        assert_eq!(resolved.gpu, Some(0));
        assert_eq!(resolved.machine.as_deref(), Some(Path::new("/repo/machine.toml")));
        assert_eq!(resolved.nvme_dir.as_deref(), Some(Path::new("/path/to/nvme/spill")));
        assert_eq!(resolved.weights.as_deref(), Some(Path::new("/path/to/weights")));
        assert_eq!(resolved.tokenizer.as_deref(), Some(Path::new("/path/to/tokenizer")));
        assert_eq!(resolved.manifest.as_deref(), Some(Path::new("/repo/manifests/model.json")));
        assert_eq!(resolved.reference.as_deref(), Some(Path::new("/repo/manifests/model_ref.json")));
        assert_eq!(resolved.draft_weights.as_deref(), Some(Path::new("/path/to/draft")));
        assert_eq!(resolved.kew_cache.as_deref(), Some(Path::new("/path/to/cache.kew")));
    }

    #[test]
    fn rejects_unknown_fields_fail_closed() {
        assert!(toml::from_str::<WorkspaceConfig>("bogus_key = 123\n").is_err());
        assert!(toml::from_str::<WorkspaceConfig>("[defaults]\nbogus = \"x\"\n").is_err());
        assert!(toml::from_str::<WorkspaceConfig>("[targets.default]\nunknown_path = \"x\"\n").is_err());
    }
}
