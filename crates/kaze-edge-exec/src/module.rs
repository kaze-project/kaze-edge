//! Module loading (`.cubin` via CUDA Driver API and `cpu_cabi` `.so` via `kaze_edge_mem::os::DynLib`)
//! with Fail-Closed SHA-256 verification and parameter ABI reconciliation.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kaze_edge_manifest::{
    abi_param_sizes, sha256_hex, validate_relative_artifact_path, Launch, LaunchArg, Manifest, ModuleLaunch,
    ModuleSpec, ModuleTarget, OpSpec, PackPlan, Verified,
};
use kaze_edge_mem::cuda_driver::{
    CUfunction, CUmodule, CudaContext, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS,
};
use kaze_edge_mem::os::DynLib;

use crate::cpu_worker::{KazeCpuOpFn, KAZE_EDGE_CPU_ABI_VERSION};
use crate::ExecError;

/// Loaded GPU `.cubin` module handle (unloaded on drop under its owning [`CudaContext`]).
pub struct LoadedCubin {
    ctx: Arc<CudaContext>,
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub module: CUmodule,
    funcs: BTreeMap<String, CUfunction>,
    configured_smem: BTreeMap<usize, u32>,
}

// SAFETY: `LoadedCubin` owns a unique `CUmodule` handle tied to `ctx` and caches immutable `CUfunction` pointers.
unsafe impl Send for LoadedCubin {}
// SAFETY: Sharing immutable `LoadedCubin` references does not mutate CUDA module state.
unsafe impl Sync for LoadedCubin {}

impl LoadedCubin {
    pub fn load(ctx: Arc<CudaContext>, name: &str, spec: &ModuleSpec, kernels_dir: &Path) -> Result<Self, ExecError> {
        Self::load_for_arch(ctx, name, spec, kernels_dir, None)
    }

    /// Loads a `.cubin` module resolving `spec.resolve_for_arch(arch)` (falling back to the
    /// primary `(source, sha256)` when `arch` is `None` or absent from `spec.arch_sources`).
    pub fn load_for_arch(
        ctx: Arc<CudaContext>,
        name: &str,
        spec: &ModuleSpec,
        kernels_dir: &Path,
        arch: Option<&str>,
    ) -> Result<Self, ExecError> {
        let (source, expected_sha) = spec.resolve_for_arch(arch);
        let path = resolve_module_path(name, kernels_dir, source)?;
        let bytes = std::fs::read(&path).map_err(|e| {
            ExecError::Module(format!("module `{name}`: failed to read cubin `{}`: {e}", path.display()))
        })?;
        let actual_sha = sha256_hex(&bytes);
        if !expected_sha.eq_ignore_ascii_case(&actual_sha) {
            return Err(ExecError::Module(format!(
                "module `{name}` ({}): SHA-256 mismatch: manifest declares {expected_sha}, file is {actual_sha}",
                path.display(),
            )));
        }

        // Copy into an 8-byte aligned buffer before passing to cuModuleLoadData.
        let mut aligned = vec![0u64; bytes.len().div_ceil(8).max(1)];
        // SAFETY: `aligned` has byte capacity `>= bytes.len()` and does not overlap `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), aligned.as_mut_ptr() as *mut u8, bytes.len());
        }

        let _ctx_guard = ctx.make_current_guard()?;
        let drv = ctx.driver();
        let mut module: CUmodule = std::ptr::null_mut();
        drv.check(
            // SAFETY: `aligned` contains the complete `.cubin` ELF image verified by SHA-256 above
            // and `ctx` is bound via `_ctx_guard`.
            unsafe { (drv.cuModuleLoadData)(&mut module, aligned.as_ptr() as *const c_void) },
            &format!("cuModuleLoadData({name}: {})", path.display()),
        )?;

        Ok(Self {
            ctx,
            name: name.to_string(),
            path,
            sha256: actual_sha,
            module,
            funcs: BTreeMap::new(),
            configured_smem: BTreeMap::new(),
        })
    }

    /// Resolves and caches a kernel entry function from this `.cubin`.
    pub fn get_function(&mut self, entry: &str) -> Result<CUfunction, ExecError> {
        if let Some(&f) = self.funcs.get(entry) {
            return Ok(f);
        }
        let cname = CString::new(entry).map_err(|e| ExecError::Module(format!("invalid entry name `{entry}`: {e}")))?;
        let _ctx_guard = self.ctx.make_current_guard()?;
        let drv = self.ctx.driver();
        let mut func: CUfunction = std::ptr::null_mut();
        drv.check(
            // SAFETY: `self.module` is loaded in `self.ctx` (bound above) and `cname` is NUL-terminated.
            unsafe { (drv.cuModuleGetFunction)(&mut func, self.module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({}::{entry})", self.name),
        )?;
        // Force eager function load under CUDA 12/13 default CUDA_MODULE_LOADING=LAZY so the
        // first cuLaunchKernel never takes the driver context write lock while a DMA worker runs.
        let mut regs: c_int = 0;
        // SAFETY: `func` was just resolved from `self.module` and `&mut regs` is valid storage.
        let _ = unsafe { (drv.cuFuncGetAttribute)(&mut regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func) };
        self.funcs.insert(entry.to_string(), func);
        Ok(func)
    }

    /// Ensures dynamic shared memory opt-in attribute is configured when `shared_bytes > 48 KiB`.
    ///
    /// # Safety
    /// `func` must be a valid `CUfunction` belonging to this loaded CUDA module.
    pub unsafe fn ensure_shared_mem(&mut self, func: CUfunction, shared_bytes: u32) -> Result<(), ExecError> {
        if shared_bytes > 48 * 1024 {
            let key = func as usize;
            if self.configured_smem.get(&key).copied().unwrap_or(0) >= shared_bytes {
                return Ok(());
            }
            let _ctx_guard = self.ctx.make_current_guard()?;
            let drv = self.ctx.driver();
            drv.check(
                // SAFETY: Caller guarantees `func` is a live `CUfunction` belonging to `self.ctx`.
                unsafe {
                    (drv.cuFuncSetAttribute)(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        shared_bytes as c_int,
                    )
                },
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
            self.configured_smem.insert(key, shared_bytes);
        }
        Ok(())
    }
}

impl Drop for LoadedCubin {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ctx_guard = self.ctx.make_current_guard();
            let drv = self.ctx.driver();
            // SAFETY: `self.module` was loaded in `self.ctx` (bound above) and is unloaded once on drop.
            unsafe {
                let _ = (drv.cuModuleUnload)(self.module);
            }
        }
    }
}

/// Loaded CPU C-ABI `.so` shared library (closed automatically on drop via [`DynLib`]).
pub struct LoadedCpuSo {
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
    lib: DynLib,
    ops: BTreeMap<String, KazeCpuOpFn>,
}

impl LoadedCpuSo {
    pub fn load(name: &str, spec: &ModuleSpec, kernels_dir: &Path) -> Result<Self, ExecError> {
        Self::load_for_arch(name, spec, kernels_dir, None)
    }

    /// Loads a `cpu_cabi` `.so` module resolving `spec.resolve_for_arch(arch)`.
    pub fn load_for_arch(
        name: &str,
        spec: &ModuleSpec,
        kernels_dir: &Path,
        arch: Option<&str>,
    ) -> Result<Self, ExecError> {
        let (source, expected_sha) = spec.resolve_for_arch(arch);
        let path = resolve_module_path(name, kernels_dir, source)?;
        let bytes = std::fs::read(&path).map_err(|e| {
            ExecError::Module(format!("module `{name}`: failed to read cpu_cabi .so `{}`: {e}", path.display()))
        })?;
        let actual_sha = sha256_hex(&bytes);
        if !expected_sha.eq_ignore_ascii_case(&actual_sha) {
            return Err(ExecError::Module(format!(
                "module `{name}` ({}): SHA-256 mismatch: manifest declares {expected_sha}, file is {actual_sha}",
                path.display(),
            )));
        }

        // Canonicalize so the path contains a directory separator and never searches LD_LIBRARY_PATH by basename.
        Self::open_verified(name, &path, actual_sha)
    }

    /// Loads an already SHA-256-verified `cpu_cabi` `.so` directly from `path` (used by
    /// offline `verify --check-abi` across both primary `source` and every `arch_sources` entry).
    pub fn load_verified_path(name: &str, path: &Path) -> Result<Self, ExecError> {
        let bytes = std::fs::read(path).map_err(|e| {
            ExecError::Module(format!("module `{name}`: failed to read cpu_cabi .so `{}`: {e}", path.display()))
        })?;
        let actual_sha = sha256_hex(&bytes);
        Self::open_verified(name, path, actual_sha)
    }

    fn open_verified(name: &str, path: &Path, actual_sha: String) -> Result<Self, ExecError> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let lib = DynLib::open(&canonical).map_err(|e| ExecError::Module(format!("module `{name}`: {e}")))?;

        // Mandatory Fail-Closed ABI version check: kaze_edge_cpu_abi_version() == KAZE_EDGE_CPU_ABI_VERSION.
        // SAFETY: `kaze_edge_cpu_abi_version` follows the C-ABI contract (`uint32_t (void)`).
        let ver_fn: unsafe extern "C" fn() -> u32 =
            unsafe { lib.symbol_opt("kaze_edge_cpu_abi_version") }.ok_or_else(|| {
                ExecError::Module(format!(
                    "module `{name}` ({}): missing mandatory symbol `kaze_edge_cpu_abi_version`",
                    canonical.display()
                ))
            })?;
        // SAFETY: Invokes the ABI version query exported by the SHA-256 verified `.so`.
        let got = unsafe { ver_fn() };
        if got != KAZE_EDGE_CPU_ABI_VERSION {
            return Err(ExecError::Module(format!(
                "module `{name}` ({}): kaze_edge_cpu_abi_version() returned {got}, expected {KAZE_EDGE_CPU_ABI_VERSION}",
                canonical.display()
            )));
        }

        Ok(Self { name: name.to_string(), path: canonical, sha256: actual_sha, lib, ops: BTreeMap::new() })
    }

    pub fn get_op(&mut self, entry: &str) -> Result<KazeCpuOpFn, ExecError> {
        if let Some(&f) = self.ops.get(entry) {
            return Ok(f);
        }
        // SAFETY: Entry point declared as `cpu_cabi` conforms to `KazeCpuOpFn` (C-ABI contract).
        let func: KazeCpuOpFn = unsafe { self.lib.symbol(entry) }.map_err(|e| {
            ExecError::Module(format!(
                "module `{}` ({}): symbol `{entry}` not found: {e}",
                self.name,
                self.path.display()
            ))
        })?;
        self.ops.insert(entry.to_string(), func);
        Ok(func)
    }

    /// Probes the optional `<entry>__abi_args_size` C-ABI symbol (`uint32_t (void)`),
    /// returning `None` if the `.so` does not export the optional pack-size query.
    pub fn get_op_abi_args_size(&self, entry: &str) -> Option<u32> {
        let sym = format!("{entry}__abi_args_size");
        // SAFETY: Optional `<entry>__abi_args_size` conforms to the `uint32_t (void)` C-ABI query contract.
        let size_fn: unsafe extern "C" fn() -> u32 = unsafe { self.lib.symbol_opt(&sym) }?;
        // SAFETY: Invokes the pack-size query exported by the SHA-256 verified `.so`.
        Some(unsafe { size_fn() })
    }
}

/// Collection of all loaded GPU and CPU modules for a manifest.
pub struct ModuleRegistry {
    pub cubins: BTreeMap<String, LoadedCubin>,
    pub cpu_libs: BTreeMap<String, LoadedCpuSo>,
}

impl ModuleRegistry {
    /// Loads every module declared in `verified.manifest().modules` (verifying SHA-256 and
    /// mandatory `cpu_cabi` ABI version) and validates every `.cubin` kernel launch's parameter
    /// count & byte sizes via `cuFuncGetParamInfo`.
    pub fn load_and_verify(ctx: Arc<CudaContext>, verified: &Verified, kernels_dir: &Path) -> Result<Self, ExecError> {
        Self::load_and_verify_for_arch(ctx, verified, kernels_dir, None)
    }

    /// Loads and ABI-verifies all modules declared in `verified.manifest().modules`, selecting
    /// matching `arch_sources` entries for `.cubin` modules (via `gpu_arch`, e.g. `Some("sm_89")`)
    /// and `cpu_cabi` modules (via probed host CPU ISA).
    pub fn load_and_verify_for_arch(
        ctx: Arc<CudaContext>,
        verified: &Verified,
        kernels_dir: &Path,
        gpu_arch: Option<&str>,
    ) -> Result<Self, ExecError> {
        Self::load_internal(ctx, verified, kernels_dir, gpu_arch, true)
    }

    /// Loads and ABI-verifies only `.cubin` modules for a secondary GPU context matching
    /// `gpu_arch` (skipping host `cpu_cabi` `.so` libraries already loaded on the primary engine).
    pub fn load_cubins_for_arch(
        ctx: Arc<CudaContext>,
        verified: &Verified,
        kernels_dir: &Path,
        gpu_arch: Option<&str>,
    ) -> Result<Self, ExecError> {
        Self::load_internal(ctx, verified, kernels_dir, gpu_arch, false)
    }

    fn load_internal(
        ctx: Arc<CudaContext>,
        verified: &Verified,
        kernels_dir: &Path,
        gpu_arch: Option<&str>,
        load_cpu_libs: bool,
    ) -> Result<Self, ExecError> {
        let manifest = verified.manifest();
        let mut cubins = BTreeMap::new();
        let mut cpu_libs = BTreeMap::new();
        let cpu_isa = load_cpu_libs.then(kaze_edge_mem::os::probe_cpu_isa);

        for (name, spec) in &manifest.modules {
            match spec.target {
                ModuleTarget::Cubin => {
                    let loaded = LoadedCubin::load_for_arch(Arc::clone(&ctx), name, spec, kernels_dir, gpu_arch)?;
                    cubins.insert(name.clone(), loaded);
                }
                ModuleTarget::CpuCabi => {
                    if load_cpu_libs {
                        let loaded = LoadedCpuSo::load_for_arch(name, spec, kernels_dir, cpu_isa.as_deref())?;
                        cpu_libs.insert(name.clone(), loaded);
                    }
                }
            }
        }

        let mut reg = Self { cubins, cpu_libs };
        reg.verify_all_op_abis(&ctx, manifest, load_cpu_libs)?;
        Ok(reg)
    }

    fn verify_all_op_abis(
        &mut self,
        ctx: &Arc<CudaContext>,
        manifest: &Manifest,
        verify_cpu_libs: bool,
    ) -> Result<(), ExecError> {
        let drv = ctx.driver();
        for (op_name, op) in &manifest.ops {
            for (launch_idx, launch) in op.implementation.launches.iter().enumerate() {
                let Launch::Module(ml) = launch else {
                    continue;
                };
                let mod_spec = manifest.modules.get(&ml.module).ok_or_else(|| {
                    ExecError::Module(format!("op `{op_name}` launch[{launch_idx}]: unknown module `{}`", ml.module))
                })?;

                match mod_spec.target {
                    ModuleTarget::Cubin => {
                        let _ctx_guard = ctx.make_current_guard()?;
                        let cubin = self
                            .cubins
                            .get_mut(&ml.module)
                            .ok_or_else(|| ExecError::Module(format!("cubin module `{}` not loaded", ml.module)))?;
                        let func = cubin.get_function(&ml.entry)?;
                        let expected_sizes: Vec<usize> =
                            abi_param_sizes(launch, op).into_iter().map(|sz| sz as usize).collect();
                        // SAFETY: `func` was just resolved from the loaded `cubin` under `ctx` above.
                        let actual_info = unsafe { drv.func_param_info(func)? };
                        let actual_sizes: Vec<usize> = actual_info.iter().map(|&(_off, sz)| sz).collect();
                        if actual_sizes != expected_sizes {
                            return Err(ExecError::AbiMismatch {
                                op: op_name.clone(),
                                module: ml.module.clone(),
                                entry: ml.entry.clone(),
                                expected: expected_sizes,
                                actual: actual_sizes,
                            });
                        }
                    }
                    ModuleTarget::CpuCabi if verify_cpu_libs => {
                        let lib = self
                            .cpu_libs
                            .get_mut(&ml.module)
                            .ok_or_else(|| ExecError::Module(format!("cpu_cabi module `{}` not loaded", ml.module)))?;
                        let _ = lib.get_op(&ml.entry)?;
                        if let Some(actual_size) = lib.get_op_abi_args_size(&ml.entry) {
                            let expected_size = expected_cpu_args_pack_size(manifest, op_name, op, ml)?;
                            if actual_size != expected_size {
                                return Err(ExecError::AbiMismatch {
                                    op: op_name.clone(),
                                    module: ml.module.clone(),
                                    entry: ml.entry.clone(),
                                    expected: vec![expected_size as usize],
                                    actual: vec![actual_size as usize],
                                });
                            }
                        }
                    }
                    ModuleTarget::CpuCabi => {}
                }
            }
        }
        Ok(())
    }

    pub fn get_cubin_func(&mut self, module: &str, entry: &str) -> Result<CUfunction, ExecError> {
        let cubin = self
            .cubins
            .get_mut(module)
            .ok_or_else(|| ExecError::Module(format!("cubin module `{module}` not loaded")))?;
        cubin.get_function(entry)
    }

    /// Ensures dynamic shared memory opt-in attribute is configured when `shared_bytes > 48 KiB`.
    ///
    /// # Safety
    /// `func` must be a valid `CUfunction` resolved from `module`.
    pub unsafe fn ensure_cubin_shared_mem(
        &mut self,
        module: &str,
        func: CUfunction,
        shared_bytes: u32,
    ) -> Result<(), ExecError> {
        let cubin = self
            .cubins
            .get_mut(module)
            .ok_or_else(|| ExecError::Module(format!("cubin module `{module}` not loaded")))?;
        // SAFETY: Caller guarantees `func` belongs to `cubin`.
        unsafe { cubin.ensure_shared_mem(func, shared_bytes) }
    }

    pub fn get_cpu_op(&mut self, module: &str, entry: &str) -> Result<KazeCpuOpFn, ExecError> {
        let lib = self
            .cpu_libs
            .get_mut(module)
            .ok_or_else(|| ExecError::Module(format!("cpu_cabi module `{module}` not loaded")))?;
        lib.get_op(entry)
    }
}

fn expected_cpu_args_pack_size(
    manifest: &Manifest,
    op_name: &str,
    op: &OpSpec,
    ml: &ModuleLaunch,
) -> Result<u32, ExecError> {
    match ml.args.as_deref() {
        Some([LaunchArg::Pack { pack }]) => {
            let plan = PackPlan::from_launch_pack(pack, &op.params, manifest, ml.when.as_ref())
                .map_err(|e| ExecError::InvalidArg(format!("cpu_cabi op `{op_name}` pack plan error: {e}")))?;
            Ok(plan.size)
        }
        Some(_) => Err(ExecError::InvalidArg(format!(
            "cpu_cabi op `{op_name}` launch args must be omitted or a single `pack` object"
        ))),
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
                    .ok_or_else(|| ExecError::InvalidArg(format!("cpu_cabi op `{op_name}` C-struct size overflow")))?;
            }
            let tail_pad = (max_align - (size % max_align)) % max_align;
            size = size
                .checked_add(tail_pad)
                .ok_or_else(|| ExecError::InvalidArg(format!("cpu_cabi op `{op_name}` C-struct size overflow")))?;
            u32::try_from(size)
                .map_err(|_| ExecError::InvalidArg(format!("cpu_cabi op `{op_name}` C-struct size {size} exceeds u32")))
        }
    }
}

fn resolve_module_path(name: &str, kernels_dir: &Path, source: &str) -> Result<PathBuf, ExecError> {
    validate_relative_artifact_path(source)
        .map_err(|msg| ExecError::Module(format!("module `{name}`: invalid module source path `{source}`: {msg}")))?;
    Ok(kernels_dir.join(source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn loaded_cpu_so_rejects_missing_and_mismatched_abi_version() {
        let dir = std::env::temp_dir().join(format!("kaze_edge_cpu_abi_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp dir");

        let cases = [
            ("no_ver.c", "no_ver.so", "int dummy_op(void) { return 0; }\n", "missing mandatory symbol"),
            (
                "bad_ver.c",
                "bad_ver.so",
                "#include <stdint.h>\nuint32_t kaze_edge_cpu_abi_version(void) { return 999u; }\n",
                "returned 999",
            ),
        ];
        for (c_name, so_name, src, expected_substr) in cases {
            let c_path = dir.join(c_name);
            let so_path = dir.join(so_name);
            std::fs::write(&c_path, src).expect("write test C source");
            let status = Command::new("gcc")
                .args(["-O2", "-shared", "-fPIC", c_path.to_str().unwrap(), "-o", so_path.to_str().unwrap()])
                .status()
                .expect("invoke gcc");
            assert!(status.success(), "gcc failed compiling {c_name}");
            let sha = sha256_hex(&std::fs::read(&so_path).expect("read .so"));
            let spec = ModuleSpec {
                target: ModuleTarget::CpuCabi,
                source: so_name.to_string(),
                sha256: sha,
                arch_sources: BTreeMap::new(),
            };
            let err = LoadedCpuSo::load("test_mod", &spec, &dir).err().expect("must fail closed");
            assert!(err.to_string().contains(expected_substr), "unexpected error for {so_name}: {err}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loaded_cpu_so_verifies_optional_abi_args_size_hook_and_rejects_traversal() {
        let dir = std::env::temp_dir().join(format!("kaze_edge_cpu_abi_args_size_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp dir");

        let c_path = dir.join("sized_op.c");
        let so_path = dir.join("sized_op.so");
        let src = r#"
#include <stdint.h>
uint32_t kaze_edge_cpu_abi_version(void) { return 1u; }
uint32_t my_op__abi_args_size(void) { return 24u; }
int32_t my_op(const uint8_t* args, uint32_t sz, const void* ctx) {
    (void)args; (void)sz; (void)ctx;
    return 0;
}
"#;
        std::fs::write(&c_path, src).expect("write sized_op.c");
        let status = Command::new("gcc")
            .args(["-O2", "-shared", "-fPIC", c_path.to_str().unwrap(), "-o", so_path.to_str().unwrap()])
            .status()
            .expect("invoke gcc");
        assert!(status.success(), "gcc failed compiling sized_op.c");
        let sha = sha256_hex(&std::fs::read(&so_path).expect("read sized_op.so"));

        // Path traversal must fail closed before opening any file.
        let bad_path_spec = ModuleSpec {
            target: ModuleTarget::CpuCabi,
            source: "../sized_op.so".to_string(),
            sha256: sha.clone(),
            arch_sources: BTreeMap::new(),
        };
        assert!(LoadedCpuSo::load("bad_path", &bad_path_spec, &dir).is_err());

        // Matching args_size (24B pack) passes; mismatched (16B pack) fails closed with AbiMismatch.
        let mk_manifest = |pack_size: u32| -> kaze_edge_manifest::Verified {
            let json = format!(
                r#"{{
                  "schema_version": "edge-1",
                  "model": "abi-args-size-unit",
                  "arenas": {{ "mb": {{ "tier": "host_mapped", "coherent": true }} }},
                  "buffers": {{ "b": {{ "arena": "mb", "dtype": "u64", "shape": [2], "kind": "workspace" }} }},
                  "modules": {{ "c": {{ "target": "cpu_cabi", "source": "sized_op.so", "sha256": "{sha}" }} }},
                  "ops": {{
                    "op0": {{
                      "params": ["inout buffer<u64>@mb"],
                      "impl": {{
                        "launches": [{{
                          "module": "c",
                          "entry": "my_op",
                          "params": ["bytes<{pack_size}>"],
                          "args": [{{
                            "pack": {{
                              "size": {pack_size},
                              "fields": [{{ "at": 0, "param": 0 }}]
                            }}
                          }}]
                        }}]
                      }}
                    }}
                  }},
                  "programs": {{
                    "p": {{ "calls": [{{ "op": "op0", "args": [{{ "buf": "b" }}] }}] }}
                  }}
                }}"#
            );
            let m = Manifest::from_json_str(&json).expect("parse manifest");
            kaze_edge_manifest::verify(&m, None).expect("verify manifest")
        };

        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = Arc::new(CudaContext::retain(gpu).expect("retain CUDA context"));
        let ok_verified = mk_manifest(24);
        ModuleRegistry::load_and_verify(Arc::clone(&ctx), &ok_verified, &dir)
            .expect("matching __abi_args_size must pass");

        let bad_verified = mk_manifest(16);
        let err = ModuleRegistry::load_and_verify(ctx, &bad_verified, &dir)
            .err()
            .expect("mismatched __abi_args_size must fail closed");
        assert!(matches!(err, ExecError::AbiMismatch { .. }), "expected AbiMismatch, got {err:?}");
        assert!(err.to_string().contains("[24]"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
