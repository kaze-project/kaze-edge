//! Module loading (`.cubin` via CUDA Driver API and `cpu_cabi` `.so` via `kern_edge_mem::os::DynLib`)
//! with Fail-Closed SHA-256 verification and parameter ABI reconciliation.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void, CString};
use std::path::{Path, PathBuf};

use kern_edge_manifest::{abi_param_sizes, sha256_hex, Launch, Manifest, ModuleSpec, ModuleTarget, Verified};
use kern_edge_mem::cuda_driver::{
    CUfunction, CUmodule, CudaDriver, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS,
};
use kern_edge_mem::os::DynLib;

use crate::cpu_worker::{KernCpuOpFn, KERN_EDGE_CPU_ABI_VERSION};
use crate::ExecError;

/// Loaded GPU `.cubin` module handle (unloaded on drop).
pub struct LoadedCubin {
    drv: &'static CudaDriver,
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub module: CUmodule,
    funcs: BTreeMap<String, CUfunction>,
    configured_smem: BTreeMap<usize, u32>,
}

// SAFETY: `LoadedCubin` owns a unique `CUmodule` handle and caches immutable `CUfunction` pointers.
unsafe impl Send for LoadedCubin {}
// SAFETY: Sharing immutable `LoadedCubin` references does not mutate CUDA module state.
unsafe impl Sync for LoadedCubin {}

impl LoadedCubin {
    pub fn load(
        drv: &'static CudaDriver,
        name: &str,
        spec: &ModuleSpec,
        kernels_dir: &Path,
    ) -> Result<Self, ExecError> {
        let path = resolve_module_path(kernels_dir, &spec.source);
        let bytes = std::fs::read(&path).map_err(|e| {
            ExecError::Module(format!("module `{name}`: failed to read cubin `{}`: {e}", path.display()))
        })?;
        let actual_sha = sha256_hex(&bytes);
        if !spec.sha256.eq_ignore_ascii_case(&actual_sha) {
            return Err(ExecError::Module(format!(
                "module `{name}` ({}): SHA-256 mismatch: manifest declares {}, file is {actual_sha}",
                path.display(),
                spec.sha256
            )));
        }

        // Copy into an 8-byte aligned buffer before passing to cuModuleLoadData.
        let mut aligned = vec![0u64; bytes.len().div_ceil(8).max(1)];
        // SAFETY: `aligned` has byte capacity `>= bytes.len()` and does not overlap `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), aligned.as_mut_ptr() as *mut u8, bytes.len());
        }

        let mut module: CUmodule = std::ptr::null_mut();
        drv.check(
            // SAFETY: `aligned` contains the complete `.cubin` ELF image verified by SHA-256 above.
            unsafe { (drv.cuModuleLoadData)(&mut module, aligned.as_ptr() as *const c_void) },
            &format!("cuModuleLoadData({name}: {})", path.display()),
        )?;

        Ok(Self {
            drv,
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
        let mut func: CUfunction = std::ptr::null_mut();
        self.drv.check(
            // SAFETY: `self.module` is loaded and `cname` is NUL-terminated.
            unsafe { (self.drv.cuModuleGetFunction)(&mut func, self.module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({}::{entry})", self.name),
        )?;
        // Force eager function load under CUDA 12/13 default CUDA_MODULE_LOADING=LAZY so the
        // first cuLaunchKernel never takes the driver context write lock while a DMA worker runs.
        let mut regs: c_int = 0;
        // SAFETY: `func` was just resolved from `self.module` and `&mut regs` is valid storage.
        let _ = unsafe { (self.drv.cuFuncGetAttribute)(&mut regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func) };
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
            self.drv.check(
                // SAFETY: Caller guarantees `func` is a live `CUfunction` in the active context.
                unsafe {
                    (self.drv.cuFuncSetAttribute)(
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
            // SAFETY: `self.module` was loaded by `cuModuleLoadData` and is unloaded once on drop.
            unsafe {
                let _ = (self.drv.cuModuleUnload)(self.module);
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
    ops: BTreeMap<String, KernCpuOpFn>,
}

impl LoadedCpuSo {
    pub fn load(name: &str, spec: &ModuleSpec, kernels_dir: &Path) -> Result<Self, ExecError> {
        let path = resolve_module_path(kernels_dir, &spec.source);
        let bytes = std::fs::read(&path).map_err(|e| {
            ExecError::Module(format!("module `{name}`: failed to read cpu_cabi .so `{}`: {e}", path.display()))
        })?;
        let actual_sha = sha256_hex(&bytes);
        if !spec.sha256.eq_ignore_ascii_case(&actual_sha) {
            return Err(ExecError::Module(format!(
                "module `{name}` ({}): SHA-256 mismatch: manifest declares {}, file is {actual_sha}",
                path.display(),
                spec.sha256
            )));
        }

        // Canonicalize so the path contains a directory separator and never searches LD_LIBRARY_PATH by basename.
        let canonical = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let lib = DynLib::open(&canonical).map_err(|e| ExecError::Module(format!("module `{name}`: {e}")))?;

        // Mandatory Fail-Closed ABI version check: kern_edge_cpu_abi_version() == KERN_EDGE_CPU_ABI_VERSION.
        // SAFETY: `kern_edge_cpu_abi_version` follows the C-ABI contract (`uint32_t (void)`).
        let ver_fn: unsafe extern "C" fn() -> u32 =
            unsafe { lib.symbol_opt("kern_edge_cpu_abi_version") }.ok_or_else(|| {
                ExecError::Module(format!(
                    "module `{name}` ({}): missing mandatory symbol `kern_edge_cpu_abi_version`",
                    canonical.display()
                ))
            })?;
        // SAFETY: Invokes the ABI version query exported by the SHA-256 verified `.so`.
        let got = unsafe { ver_fn() };
        if got != KERN_EDGE_CPU_ABI_VERSION {
            return Err(ExecError::Module(format!(
                "module `{name}` ({}): kern_edge_cpu_abi_version() returned {got}, expected {KERN_EDGE_CPU_ABI_VERSION}",
                canonical.display()
            )));
        }

        Ok(Self { name: name.to_string(), path: canonical, sha256: actual_sha, lib, ops: BTreeMap::new() })
    }

    pub fn get_op(&mut self, entry: &str) -> Result<KernCpuOpFn, ExecError> {
        if let Some(&f) = self.ops.get(entry) {
            return Ok(f);
        }
        // SAFETY: Entry point declared as `cpu_cabi` conforms to `KernCpuOpFn` (C-ABI contract).
        let func: KernCpuOpFn = unsafe { self.lib.symbol(entry) }.map_err(|e| {
            ExecError::Module(format!(
                "module `{}` ({}): symbol `{entry}` not found: {e}",
                self.name,
                self.path.display()
            ))
        })?;
        self.ops.insert(entry.to_string(), func);
        Ok(func)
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
    /// count & byte sizes via `cuFuncGetParamInfo`!
    pub fn load_and_verify(
        drv: &'static CudaDriver,
        verified: &Verified,
        kernels_dir: &Path,
    ) -> Result<Self, ExecError> {
        let manifest = verified.manifest();
        let mut cubins = BTreeMap::new();
        let mut cpu_libs = BTreeMap::new();

        for (name, spec) in &manifest.modules {
            match spec.target {
                ModuleTarget::Cubin => {
                    let loaded = LoadedCubin::load(drv, name, spec, kernels_dir)?;
                    cubins.insert(name.clone(), loaded);
                }
                ModuleTarget::CpuCabi => {
                    let loaded = LoadedCpuSo::load(name, spec, kernels_dir)?;
                    cpu_libs.insert(name.clone(), loaded);
                }
                other => {
                    return Err(ExecError::Module(format!(
                        "module `{name}`: target `{other}` is not supported on this CUDA+{} host",
                        std::env::consts::ARCH
                    )));
                }
            }
        }

        let mut reg = Self { cubins, cpu_libs };
        reg.verify_all_op_abis(drv, manifest)?;
        Ok(reg)
    }

    fn verify_all_op_abis(&mut self, drv: &'static CudaDriver, manifest: &Manifest) -> Result<(), ExecError> {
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
                        let cubin = self
                            .cubins
                            .get_mut(&ml.module)
                            .ok_or_else(|| ExecError::Module(format!("cubin module `{}` not loaded", ml.module)))?;
                        let func = cubin.get_function(&ml.entry)?;
                        let expected_sizes: Vec<usize> =
                            abi_param_sizes(launch, op).into_iter().map(|sz| sz as usize).collect();
                        // SAFETY: `func` was just resolved from the loaded `cubin` above.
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
                    ModuleTarget::CpuCabi => {
                        let lib = self
                            .cpu_libs
                            .get_mut(&ml.module)
                            .ok_or_else(|| ExecError::Module(format!("cpu_cabi module `{}` not loaded", ml.module)))?;
                        let _ = lib.get_op(&ml.entry)?;
                    }
                    _ => {}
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

    pub fn get_cpu_op(&mut self, module: &str, entry: &str) -> Result<KernCpuOpFn, ExecError> {
        let lib = self
            .cpu_libs
            .get_mut(module)
            .ok_or_else(|| ExecError::Module(format!("cpu_cabi module `{module}` not loaded")))?;
        lib.get_op(entry)
    }
}

fn resolve_module_path(kernels_dir: &Path, source: &str) -> PathBuf {
    let p = Path::new(source);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        kernels_dir.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn loaded_cpu_so_rejects_missing_and_mismatched_abi_version() {
        let dir = std::env::temp_dir().join(format!("kern_edge_cpu_abi_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp dir");

        let cases = [
            ("no_ver.c", "no_ver.so", "int dummy_op(void) { return 0; }\n", "missing mandatory symbol"),
            (
                "bad_ver.c",
                "bad_ver.so",
                "#include <stdint.h>\nuint32_t kern_edge_cpu_abi_version(void) { return 999u; }\n",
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
            let spec = ModuleSpec { target: ModuleTarget::CpuCabi, source: so_name.to_string(), sha256: sha };
            let err = LoadedCpuSo::load("test_mod", &spec, &dir).err().expect("must fail closed");
            assert!(err.to_string().contains(expected_substr), "unexpected error for {so_name}: {err}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
