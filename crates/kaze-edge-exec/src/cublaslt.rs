//! Pure-Rust dynamic (`DynLib`) bindings to `libcublasLt.so.13` (fallback `libcublasLt.so`)
//! implementing `extern:cublaslt_bf16_tn*` and `extern:cublaslt_fp8_tn*` GEMMs.

#![allow(non_camel_case_types, non_snake_case)]

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_int, c_void};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use kaze_edge_manifest::GemmAlgo;
use kaze_edge_mem::cuda_driver::{CUdeviceptr, CUstream, CudaContext};
use kaze_edge_mem::os::DynLib;

use crate::ExecError;

pub type cublasStatus_t = c_int;
pub type cublasLtHandle_t = *mut c_void;
pub type cublasLtMatmulDesc_t = *mut c_void;
pub type cublasLtMatrixLayout_t = *mut c_void;
pub type cublasLtMatmulPreference_t = *mut c_void;
pub type cublasComputeType_t = c_int;
pub type cudaDataType_t = c_int;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;

pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

pub const CUDA_R_32F: cudaDataType_t = 0;
pub const CUDA_R_16BF: cudaDataType_t = 14;
pub const CUDA_R_8F_E4M3: cudaDataType_t = 28;

pub const CUBLAS_COMPUTE_32F: cublasComputeType_t = 68;

// cublasLtMatmulDescAttributes_t
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;

// cublasLtMatmulPreferenceAttributes_t
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

// cublasLtMatmulAlgoConfigAttributes_t
pub const CUBLASLT_ALGO_CONFIG_TILE_ID: c_int = 1;
pub const CUBLASLT_ALGO_CONFIG_SPLITK_NUM: c_int = 2;
pub const CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME: c_int = 3;
pub const CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING: c_int = 4;
pub const CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION: c_int = 5;
pub const CUBLASLT_ALGO_CONFIG_STAGES_ID: c_int = 6;
pub const CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID: c_int = 7;
pub const CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID: c_int = 8;

/// Exact CUDA 13 `cublasLtMatmulAlgo_t` (64 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct cublasLtMatmulAlgo_t {
    pub data: [u64; 8],
}

/// Exact CUDA 13 `cublasLtMatmulHeuristicResult_t` (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct cublasLtMatmulHeuristicResult_t {
    pub algo: cublasLtMatmulAlgo_t,
    pub workspaceSize: usize,
    pub state: cublasStatus_t,
    pub wavesCount: f32,
    pub reserved: [c_int; 4],
}

pub struct CublasLtLib {
    _lib: DynLib,
    pub cublasLtCreate: unsafe extern "C" fn(handle: *mut cublasLtHandle_t) -> cublasStatus_t,
    pub cublasLtDestroy: unsafe extern "C" fn(handle: cublasLtHandle_t) -> cublasStatus_t,
    pub cublasLtMatmulDescCreate: unsafe extern "C" fn(
        matmulDesc: *mut cublasLtMatmulDesc_t,
        computeType: cublasComputeType_t,
        scaleType: cudaDataType_t,
    ) -> cublasStatus_t,
    pub cublasLtMatmulDescDestroy: unsafe extern "C" fn(matmulDesc: cublasLtMatmulDesc_t) -> cublasStatus_t,
    pub cublasLtMatmulDescSetAttribute: unsafe extern "C" fn(
        matmulDesc: cublasLtMatmulDesc_t,
        attr: c_int,
        buf: *const c_void,
        sizeInBytes: usize,
    ) -> cublasStatus_t,
    pub cublasLtMatrixLayoutCreate: unsafe extern "C" fn(
        matLayout: *mut cublasLtMatrixLayout_t,
        dataType: cudaDataType_t,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> cublasStatus_t,
    pub cublasLtMatrixLayoutDestroy: unsafe extern "C" fn(matLayout: cublasLtMatrixLayout_t) -> cublasStatus_t,
    pub cublasLtMatmulPreferenceCreate: unsafe extern "C" fn(pref: *mut cublasLtMatmulPreference_t) -> cublasStatus_t,
    pub cublasLtMatmulPreferenceDestroy: unsafe extern "C" fn(pref: cublasLtMatmulPreference_t) -> cublasStatus_t,
    pub cublasLtMatmulPreferenceSetAttribute: unsafe extern "C" fn(
        pref: cublasLtMatmulPreference_t,
        attr: c_int,
        buf: *const c_void,
        sizeInBytes: usize,
    ) -> cublasStatus_t,
    pub cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
        lightHandle: cublasLtHandle_t,
        operationDesc: cublasLtMatmulDesc_t,
        Adesc: cublasLtMatrixLayout_t,
        Bdesc: cublasLtMatrixLayout_t,
        Cdesc: cublasLtMatrixLayout_t,
        Ddesc: cublasLtMatrixLayout_t,
        preference: cublasLtMatmulPreference_t,
        requestedAlgoCount: c_int,
        heuristicResultsArray: *mut cublasLtMatmulHeuristicResult_t,
        returnAlgoCount: *mut c_int,
    ) -> cublasStatus_t,
    pub cublasLtMatmulAlgoInit: unsafe extern "C" fn(
        lightHandle: cublasLtHandle_t,
        computeType: cublasComputeType_t,
        scaleType: cudaDataType_t,
        Atype: cudaDataType_t,
        Btype: cudaDataType_t,
        Ctype: cudaDataType_t,
        Dtype: cudaDataType_t,
        algoId: c_int,
        algo: *mut cublasLtMatmulAlgo_t,
    ) -> cublasStatus_t,
    pub cublasLtMatmulAlgoConfigSetAttribute: unsafe extern "C" fn(
        algo: *mut cublasLtMatmulAlgo_t,
        attr: c_int,
        buf: *const c_void,
        sizeInBytes: usize,
    ) -> cublasStatus_t,
    pub cublasLtMatmulAlgoCheck: unsafe extern "C" fn(
        lightHandle: cublasLtHandle_t,
        operationDesc: cublasLtMatmulDesc_t,
        Adesc: cublasLtMatrixLayout_t,
        Bdesc: cublasLtMatrixLayout_t,
        Cdesc: cublasLtMatrixLayout_t,
        Ddesc: cublasLtMatrixLayout_t,
        algo: *const cublasLtMatmulAlgo_t,
        result: *mut cublasLtMatmulHeuristicResult_t,
    ) -> cublasStatus_t,
    pub cublasLtMatmul: unsafe extern "C" fn(
        lightHandle: cublasLtHandle_t,
        computeDesc: cublasLtMatmulDesc_t,
        alpha: *const c_void,
        A: *const c_void,
        Adesc: cublasLtMatrixLayout_t,
        B: *const c_void,
        Bdesc: cublasLtMatrixLayout_t,
        beta: *const c_void,
        C: *const c_void,
        Cdesc: cublasLtMatrixLayout_t,
        D: *mut c_void,
        Ddesc: cublasLtMatrixLayout_t,
        algo: *const cublasLtMatmulAlgo_t,
        workspace: *mut c_void,
        workspaceSizeInBytes: usize,
        stream: CUstream,
    ) -> cublasStatus_t,
}

// SAFETY: `CublasLtLib` holds immutable C function pointers loaded once via `OnceLock`.
unsafe impl Send for CublasLtLib {}
// SAFETY: Sharing immutable `CublasLtLib` function tables across threads is safe.
unsafe impl Sync for CublasLtLib {}

static CUBLASLT: OnceLock<Result<CublasLtLib, String>> = OnceLock::new();

macro_rules! load_lt {
    ($lib:expr, $name:literal) => {{
        // SAFETY: Symbol name and `CublasLtLib` field signature match CUDA 12/13 `cublasLt.h`.
        unsafe { $lib.symbol($name)? }
    }};
}

impl CublasLtLib {
    pub fn global() -> Result<&'static CublasLtLib, ExecError> {
        let res = CUBLASLT.get_or_init(Self::load);
        match res {
            Ok(lib) => Ok(lib),
            Err(msg) => Err(ExecError::CublasLt(msg.clone())),
        }
    }

    fn load() -> Result<Self, String> {
        let cuda_home = std::env::var("CUDA_HOME").ok();
        let cuda_path = std::env::var("CUDA_PATH").ok();
        let candidates = cublaslt_candidate_paths(cuda_home.as_deref(), cuda_path.as_deref());
        let candidate_refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
        let lib = DynLib::open_first(&candidate_refs)?;

        Ok(CublasLtLib {
            cublasLtCreate: load_lt!(lib, "cublasLtCreate"),
            cublasLtDestroy: load_lt!(lib, "cublasLtDestroy"),
            cublasLtMatmulDescCreate: load_lt!(lib, "cublasLtMatmulDescCreate"),
            cublasLtMatmulDescDestroy: load_lt!(lib, "cublasLtMatmulDescDestroy"),
            cublasLtMatmulDescSetAttribute: load_lt!(lib, "cublasLtMatmulDescSetAttribute"),
            cublasLtMatrixLayoutCreate: load_lt!(lib, "cublasLtMatrixLayoutCreate"),
            cublasLtMatrixLayoutDestroy: load_lt!(lib, "cublasLtMatrixLayoutDestroy"),
            cublasLtMatmulPreferenceCreate: load_lt!(lib, "cublasLtMatmulPreferenceCreate"),
            cublasLtMatmulPreferenceDestroy: load_lt!(lib, "cublasLtMatmulPreferenceDestroy"),
            cublasLtMatmulPreferenceSetAttribute: load_lt!(lib, "cublasLtMatmulPreferenceSetAttribute"),
            cublasLtMatmulAlgoGetHeuristic: load_lt!(lib, "cublasLtMatmulAlgoGetHeuristic"),
            cublasLtMatmulAlgoInit: load_lt!(lib, "cublasLtMatmulAlgoInit"),
            cublasLtMatmulAlgoConfigSetAttribute: load_lt!(lib, "cublasLtMatmulAlgoConfigSetAttribute"),
            cublasLtMatmulAlgoCheck: load_lt!(lib, "cublasLtMatmulAlgoCheck"),
            cublasLtMatmul: load_lt!(lib, "cublasLtMatmul"),
            _lib: lib,
        })
    }
}

/// Builds ordered `libcublasLt` search candidates, prepending `$CUDA_HOME` and `$CUDA_PATH`
/// before standard dynamic-linker sonames and `/usr/local/cuda` fallbacks.
pub(crate) fn cublaslt_candidate_paths(cuda_home: Option<&str>, cuda_path: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<String>, s: String| {
        if !list.contains(&s) {
            list.push(s);
        }
    };

    #[cfg(target_arch = "x86_64")]
    const TARGET_DIRS: &[&str] = &["targets/x86_64-linux/lib"];
    #[cfg(target_arch = "aarch64")]
    const TARGET_DIRS: &[&str] = &["targets/sbsa-linux/lib", "targets/aarch64-linux/lib"];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const TARGET_DIRS: &[&str] = &[];

    const SONAMES: &[&str] = &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"];

    for raw in [cuda_home, cuda_path].into_iter().flatten() {
        let root = raw.trim().trim_end_matches('/');
        if root.is_empty() {
            continue;
        }
        for soname in SONAMES {
            push_unique(&mut out, format!("{root}/lib64/{soname}"));
            for tdir in TARGET_DIRS {
                push_unique(&mut out, format!("{root}/{tdir}/{soname}"));
            }
        }
    }

    for soname in ["libcublasLt.so.13", "libcublasLt.so.12"] {
        push_unique(&mut out, soname.to_string());
        push_unique(&mut out, format!("/usr/local/cuda/lib64/{soname}"));
        for tdir in TARGET_DIRS {
            push_unique(&mut out, format!("/usr/local/cuda/{tdir}/{soname}"));
        }
    }
    push_unique(&mut out, "libcublasLt.so".to_string());
    out
}

fn check_lt(status: cublasStatus_t, ctx: &str) -> Result<(), ExecError> {
    if status == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(ExecError::CublasLt(format!("{ctx} failed with cublasStatus_t={status}")))
    }
}

/// Cache key for cuBLASLt heuristic selection, pinned-algo validation caching, and lazy pre-warming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CublasAlgoKey {
    pub is_fp8: bool,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub ldc: u64,
    pub a_stride: u64,
    pub f32_out: bool,
    pub beta_nonzero: bool,
    pub pinned: Option<GemmAlgo>,
}

type GemmAlgoTuple = (i32, u32, u32, i32, u32, u32, u32, u16, u16);

impl CublasAlgoKey {
    fn pinned_tuple(pinned: Option<GemmAlgo>) -> Option<GemmAlgoTuple> {
        pinned.map(|p| {
            (p.id, p.tile, p.stages, p.split_k, p.reduction, p.swizzle, p.custom, p.inner_shape, p.cluster_shape)
        })
    }

    fn sort_tuple(&self) -> (bool, u64, u64, u64, u64, u64, bool, bool, Option<GemmAlgoTuple>) {
        (
            self.is_fp8,
            self.m,
            self.n,
            self.k,
            self.ldc,
            self.a_stride,
            self.f32_out,
            self.beta_nonzero,
            Self::pinned_tuple(self.pinned),
        )
    }
}

impl Ord for CublasAlgoKey {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.sort_tuple().cmp(&other.sort_tuple())
    }
}

impl PartialOrd for CublasAlgoKey {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Hash for CublasAlgoKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.sort_tuple().hash(state);
    }
}

/// Maximum number of heuristic algorithms requested from `cublasLtMatmulAlgoGetHeuristic`.
const HEURISTIC_ALGO_CANDIDATES: usize = 8;

/// Outcome of heuristic candidate selection across `HEURISTIC_ALGO_CANDIDATES` results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeuristicChoice {
    algo: Option<cublasLtMatmulAlgo_t>,
    used_small_batch_path: bool,
    fallback_default: bool,
}

/// Pure candidate selector over `results[..found]` enforcing `state == CUBLAS_STATUS_SUCCESS`
/// and `workspaceSize <= max_workspace_bytes`.
///
/// For small-batch shapes (`m < 8`), scans all returned candidates (up to 8) preferring a
/// ranked Tensor Core / HMMA candidate (`wavesCount > 0.0`, finite) over unranked candidates
/// before falling back to the first valid candidate or explicit default-kernel fallback.
fn select_heuristic_candidate(
    results: &[cublasLtMatmulHeuristicResult_t],
    found: usize,
    m: u64,
    max_workspace_bytes: usize,
) -> HeuristicChoice {
    let valid_slice = &results[..found.min(results.len())];
    let mut first_valid: Option<&cublasLtMatmulHeuristicResult_t> = None;
    let mut best_small_m: Option<&cublasLtMatmulHeuristicResult_t> = None;

    for cand in valid_slice {
        if cand.state != CUBLAS_STATUS_SUCCESS || cand.workspaceSize > max_workspace_bytes {
            continue;
        }
        if first_valid.is_none() {
            first_valid = Some(cand);
        }
        if m < 8 && best_small_m.is_none() && cand.wavesCount.is_finite() && cand.wavesCount > 0.0 {
            best_small_m = Some(cand);
        }
    }

    let picked = if m < 8 { best_small_m.or(first_valid) } else { first_valid };
    match picked {
        Some(res) => HeuristicChoice { algo: Some(res.algo), used_small_batch_path: m < 8, fallback_default: false },
        None => HeuristicChoice { algo: None, used_small_batch_path: m < 8, fallback_default: true },
    }
}

/// Pre-built cuBLASLt descriptors, layouts, and chosen algorithm cached per [`CublasAlgoKey`],
/// eliminating per-GEMM descriptor create/destroy overhead on the hot path.
struct CachedMatmulPlan {
    desc: cublasLtMatmulDesc_t,
    layout_w: cublasLtMatrixLayout_t,
    layout_a: cublasLtMatrixLayout_t,
    layout_c: cublasLtMatrixLayout_t,
    algo: Option<cublasLtMatmulAlgo_t>,
    last_scales: Option<(CUdeviceptr, CUdeviceptr)>,
    fallback_default: bool,
}

impl CachedMatmulPlan {
    unsafe fn destroy(&mut self, lib: &CublasLtLib) {
        // SAFETY: Caller owns this plan exclusively and destroys each non-null descriptor once.
        unsafe {
            if !self.layout_c.is_null() {
                let _ = (lib.cublasLtMatrixLayoutDestroy)(self.layout_c);
                self.layout_c = std::ptr::null_mut();
            }
            if !self.layout_a.is_null() {
                let _ = (lib.cublasLtMatrixLayoutDestroy)(self.layout_a);
                self.layout_a = std::ptr::null_mut();
            }
            if !self.layout_w.is_null() {
                let _ = (lib.cublasLtMatrixLayoutDestroy)(self.layout_w);
                self.layout_w = std::ptr::null_mut();
            }
            if !self.desc.is_null() {
                let _ = (lib.cublasLtMatmulDescDestroy)(self.desc);
                self.desc = std::ptr::null_mut();
            }
        }
    }
}

struct CublasCacheInner {
    plans: BTreeMap<CublasAlgoKey, CachedMatmulPlan>,
    /// Prewarm override keys recorded when oversized-output prewarm fell back to `warm_m = 1`
    /// (lives inside the same single lock; never touched on steady-state hot GEMM execution).
    warmed_overrides: BTreeSet<CublasAlgoKey>,
}

/// Per-stream cuBLASLt handle plus dedicated pre-allocated 32 MiB device workspace and single
/// unified descriptor+layout+algorithm cache, bound to an owning [`CudaContext`].
pub struct CublasLtStreamCtx {
    pub lib: &'static CublasLtLib,
    ctx: Arc<CudaContext>,
    pub handle: cublasLtHandle_t,
    pub workspace: CUdeviceptr,
    pub workspace_bytes: usize,
    cache: Mutex<CublasCacheInner>,
}

// SAFETY: `CublasLtStreamCtx` owns its cuBLASLt handle, workspace, and cached descriptors under `Mutex`.
unsafe impl Send for CublasLtStreamCtx {}
// SAFETY: Shared references serialize plan cache access and descriptor updates via `self.cache`.
unsafe impl Sync for CublasLtStreamCtx {}

impl CublasLtStreamCtx {
    pub const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, ExecError> {
        let _ctx_guard = ctx.make_current_guard()?;
        let drv = ctx.driver();
        let lib = CublasLtLib::global()?;
        let mut handle: cublasLtHandle_t = std::ptr::null_mut();
        // SAFETY: `&mut handle` is valid writable storage for `cublasLtCreate` under active `ctx`.
        check_lt(unsafe { (lib.cublasLtCreate)(&mut handle) }, "cublasLtCreate")?;

        let mut ws: CUdeviceptr = 0;
        if let Err(e) = drv.check(
            // SAFETY: Active CUDA context (`_ctx_guard`) and valid `&mut ws` out-pointer.
            unsafe { (drv.cuMemAlloc_v2)(&mut ws, Self::WORKSPACE_BYTES) },
            "cuMemAlloc_v2(cublasLt workspace)",
        ) {
            // SAFETY: Destroys `handle` created above on workspace allocation error.
            unsafe {
                let _ = (lib.cublasLtDestroy)(handle);
            }
            return Err(e.into());
        }

        Ok(Self {
            lib,
            ctx,
            handle,
            workspace: ws,
            workspace_bytes: Self::WORKSPACE_BYTES,
            cache: Mutex::new(CublasCacheInner { plans: BTreeMap::new(), warmed_overrides: BTreeSet::new() }),
        })
    }

    pub fn is_warmed(&self, key: CublasAlgoKey) -> bool {
        let inner = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        inner.plans.contains_key(&key) || inner.warmed_overrides.contains(&key)
    }

    pub fn mark_warmed(&self, key: CublasAlgoKey) {
        let mut inner = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.plans.contains_key(&key) {
            inner.warmed_overrides.insert(key);
        }
    }

    pub fn algo_cache_len(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).plans.len()
    }

    pub fn warmed_count(&self) -> usize {
        let inner = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        inner.plans.len() + inner.warmed_overrides.len()
    }

    pub fn fallback_count(&self) -> usize {
        let inner = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        inner.plans.values().filter(|p| p.fallback_default).count()
    }

    fn build_pinned_algo(
        &self,
        a_type: cudaDataType_t,
        b_type: cudaDataType_t,
        c_type: cudaDataType_t,
        algo: &GemmAlgo,
    ) -> Result<cublasLtMatmulAlgo_t, ExecError> {
        let mut raw = cublasLtMatmulAlgo_t::default();
        check_lt(
            // SAFETY: `self.handle` is a valid cuBLASLt handle and `&mut raw` is writable.
            unsafe {
                (self.lib.cublasLtMatmulAlgoInit)(
                    self.handle,
                    CUBLAS_COMPUTE_32F,
                    CUDA_R_32F,
                    a_type,
                    b_type,
                    c_type,
                    c_type,
                    algo.id,
                    &mut raw,
                )
            },
            "cublasLtMatmulAlgoInit",
        )?;

        unsafe fn set_cfg<T>(
            lib: &CublasLtLib,
            raw: &mut cublasLtMatmulAlgo_t,
            attr: c_int,
            val: &T,
            name: &str,
        ) -> Result<(), ExecError> {
            check_lt(
                // SAFETY: Caller passes an initialized `raw` algo and matching attribute value `val`.
                unsafe {
                    (lib.cublasLtMatmulAlgoConfigSetAttribute)(
                        raw,
                        attr,
                        val as *const T as *const c_void,
                        std::mem::size_of::<T>(),
                    )
                },
                name,
            )
        }

        // SAFETY: `raw` was initialized by `cublasLtMatmulAlgoInit` and each attribute matches its field type.
        unsafe {
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_TILE_ID, &algo.tile, "tile")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_STAGES_ID, &algo.stages, "stages")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &algo.split_k, "split_k")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &algo.reduction, "reduction")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &algo.swizzle, "swizzle")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &algo.custom, "custom")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &algo.inner_shape, "inner_shape")?;
            set_cfg(self.lib, &mut raw, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &algo.cluster_shape, "cluster_shape")?;
        }
        Ok(raw)
    }

    unsafe fn set_fp8_scale_ptrs(
        &self,
        desc: cublasLtMatmulDesc_t,
        a_scale_ptr: CUdeviceptr,
        w_scale_ptr: CUdeviceptr,
    ) -> Result<(), ExecError> {
        // Column-major swap: cublas A = W (scale w_scale_ptr), cublas B = A (scale a_scale_ptr).
        let sw = w_scale_ptr as *const c_void;
        let sa = a_scale_ptr as *const c_void;
        // SAFETY: `desc` is a valid initialized `cublasLtMatmulDesc_t` and `&sw`/`&sa` hold pointer values.
        unsafe {
            check_lt(
                (self.lib.cublasLtMatmulDescSetAttribute)(
                    desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    &sw as *const _ as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ),
                "set A_SCALE_POINTER",
            )?;
            check_lt(
                (self.lib.cublasLtMatmulDescSetAttribute)(
                    desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    &sa as *const _ as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ),
                "set B_SCALE_POINTER",
            )?;
        }
        Ok(())
    }

    /// Builds a cached `(MatmulDesc, W/A/C MatrixLayout, MatmulAlgo)` plan once per distinct
    /// [`CublasAlgoKey`], requesting `HEURISTIC_ALGO_CANDIDATES` (8) candidates with explicit
    /// `M < 8` small-batch handling and clear diagnostics on default-kernel fallback.
    unsafe fn build_cached_plan(
        &self,
        spec: &GemmTnSpec<'_>,
        out_ty: cudaDataType_t,
        tag: &str,
    ) -> Result<CachedMatmulPlan, ExecError> {
        struct BuildGuard<'a> {
            lib: &'a CublasLtLib,
            desc: cublasLtMatmulDesc_t,
            pref: cublasLtMatmulPreference_t,
            layouts: [cublasLtMatrixLayout_t; 3],
            committed: bool,
        }
        impl Drop for BuildGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: Destroys temporary preference always, and destroys descriptors/layouts on rollback.
                unsafe {
                    if !self.pref.is_null() {
                        let _ = (self.lib.cublasLtMatmulPreferenceDestroy)(self.pref);
                    }
                    if !self.committed {
                        for l in self.layouts {
                            if !l.is_null() {
                                let _ = (self.lib.cublasLtMatrixLayoutDestroy)(l);
                            }
                        }
                        if !self.desc.is_null() {
                            let _ = (self.lib.cublasLtMatmulDescDestroy)(self.desc);
                        }
                    }
                }
            }
        }

        let mut g = BuildGuard {
            lib: self.lib,
            desc: std::ptr::null_mut(),
            pref: std::ptr::null_mut(),
            layouts: [std::ptr::null_mut(); 3],
            committed: false,
        };

        // SAFETY: `self.handle` and `self.workspace` are valid, and `BuildGuard` cleans up on any error.
        unsafe {
            check_lt(
                (self.lib.cublasLtMatmulDescCreate)(&mut g.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                &format!("cublasLtMatmulDescCreate({tag})"),
            )?;
            let transa = CUBLAS_OP_T;
            let transb = CUBLAS_OP_N;
            check_lt(
                (self.lib.cublasLtMatmulDescSetAttribute)(
                    g.desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &transa as *const _ as *const c_void,
                    std::mem::size_of::<c_int>(),
                ),
                &format!("set TRANSA({tag})"),
            )?;
            check_lt(
                (self.lib.cublasLtMatmulDescSetAttribute)(
                    g.desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &transb as *const _ as *const c_void,
                    std::mem::size_of::<c_int>(),
                ),
                &format!("set TRANSB({tag})"),
            )?;

            if let Some((a_scale_ptr, w_scale_ptr)) = spec.scales {
                self.set_fp8_scale_ptrs(g.desc, a_scale_ptr, w_scale_ptr)?;
            }

            check_lt(
                (self.lib.cublasLtMatrixLayoutCreate)(&mut g.layouts[0], spec.in_ty, spec.k, spec.n, spec.k as i64),
                &format!("layout W({tag})"),
            )?;
            check_lt(
                (self.lib.cublasLtMatrixLayoutCreate)(
                    &mut g.layouts[1],
                    spec.in_ty,
                    spec.k,
                    spec.m,
                    spec.a_stride as i64,
                ),
                &format!("layout A({tag})"),
            )?;
            check_lt(
                (self.lib.cublasLtMatrixLayoutCreate)(&mut g.layouts[2], out_ty, spec.n, spec.m, spec.ldc as i64),
                &format!("layout C({tag})"),
            )?;

            let (chosen_algo, fallback_default) = if let Some(pa) = spec.pinned {
                let algo = self.build_pinned_algo(spec.in_ty, spec.in_ty, out_ty, pa)?;
                let mut res = cublasLtMatmulHeuristicResult_t::default();
                check_lt(
                    (self.lib.cublasLtMatmulAlgoCheck)(
                        self.handle,
                        g.desc,
                        g.layouts[0],
                        g.layouts[1],
                        g.layouts[2],
                        g.layouts[2],
                        &algo,
                        &mut res,
                    ),
                    &format!("cublasLtMatmulAlgoCheck({tag})"),
                )?;
                if res.state != CUBLAS_STATUS_SUCCESS {
                    return Err(ExecError::CublasLt(format!(
                        "pinned {tag} algo check failed with cublasStatus_t={}",
                        res.state
                    )));
                }
                if res.workspaceSize > self.workspace_bytes {
                    return Err(ExecError::CublasLt(format!(
                        "pinned {tag} algo workspace {} exceeds {}",
                        res.workspaceSize, self.workspace_bytes
                    )));
                }
                (Some(algo), false)
            } else {
                check_lt(
                    (self.lib.cublasLtMatmulPreferenceCreate)(&mut g.pref),
                    &format!("cublasLtMatmulPreferenceCreate({tag})"),
                )?;
                let ws_sz = self.workspace_bytes;
                check_lt(
                    (self.lib.cublasLtMatmulPreferenceSetAttribute)(
                        g.pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &ws_sz as *const _ as *const c_void,
                        std::mem::size_of::<usize>(),
                    ),
                    &format!("set MAX_WORKSPACE_BYTES({tag})"),
                )?;
                let mut results = [cublasLtMatmulHeuristicResult_t::default(); HEURISTIC_ALGO_CANDIDATES];
                let mut found: c_int = 0;
                check_lt(
                    (self.lib.cublasLtMatmulAlgoGetHeuristic)(
                        self.handle,
                        g.desc,
                        g.layouts[0],
                        g.layouts[1],
                        g.layouts[2],
                        g.layouts[2],
                        g.pref,
                        HEURISTIC_ALGO_CANDIDATES as c_int,
                        results.as_mut_ptr(),
                        &mut found,
                    ),
                    &format!("cublasLtMatmulAlgoGetHeuristic({tag})"),
                )?;
                let found_usize = usize::try_from(found).unwrap_or(0);
                let choice = select_heuristic_candidate(&results, found_usize, spec.m, self.workspace_bytes);
                if spec.require_algo && choice.algo.is_none() {
                    return Err(ExecError::CublasLt(format!(
                        "cublasLt found no valid {tag} algorithm across {found_usize}/{} candidates for m={} n={} k={} (ws={} B)",
                        HEURISTIC_ALGO_CANDIDATES, spec.m, spec.n, spec.k, self.workspace_bytes
                    )));
                }
                if choice.fallback_default {
                    let batch_hint = if choice.used_small_batch_path { "small-batch (m<8)" } else { "general" };
                    eprintln!(
                        "[kaze-edge] cublasLt {batch_hint} heuristic returned 0 valid {tag} algos ({found_usize}/{} returned, ws={} B) for m={} n={} k={} ldc={} a_stride={}; falling back to cuBLASLt default kernel",
                        HEURISTIC_ALGO_CANDIDATES,
                        self.workspace_bytes,
                        spec.m,
                        spec.n,
                        spec.k,
                        spec.ldc,
                        spec.a_stride
                    );
                }
                (choice.algo, choice.fallback_default)
            };

            g.committed = true;
            Ok(CachedMatmulPlan {
                desc: g.desc,
                layout_w: g.layouts[0],
                layout_a: g.layouts[1],
                layout_c: g.layouts[2],
                algo: chosen_algo,
                last_scales: spec.scales,
                fallback_default,
            })
        }
    }

    /// Shared row-major TN cuBLASLt execution path backing both BF16 and FP8 GEMMs.
    ///
    /// Performs a single `cache` lookup to reuse pre-built `(MatmulDesc, W/A/C MatrixLayout,
    /// MatmulAlgo)` with zero per-GEMM descriptor create/destroy overhead and zero second warm-key lock.
    ///
    /// # Safety
    /// `stream` and all device pointers (`a_ptr`, `w_ptr`, `c_ptr`, and optional scale pointers)
    /// must be valid live allocations on the active CUDA context.
    unsafe fn gemm_tn_common(&self, spec: GemmTnSpec<'_>) -> Result<(), ExecError> {
        let out_ty = if spec.f32_out { CUDA_R_32F } else { CUDA_R_16BF };
        let tag = if spec.is_fp8 { "fp8" } else { "bf16" };
        let cache_key = CublasAlgoKey {
            is_fp8: spec.is_fp8,
            m: spec.m,
            n: spec.n,
            k: spec.k,
            ldc: spec.ldc,
            a_stride: spec.a_stride,
            f32_out: spec.f32_out,
            beta_nonzero: spec.beta != 0.0,
            pinned: spec.pinned.copied(),
        };

        let mut inner = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.plans.contains_key(&cache_key) {
            // SAFETY: `self.handle` is live and active context is bound by caller.
            let plan = unsafe { self.build_cached_plan(&spec, out_ty, tag)? };
            inner.warmed_overrides.remove(&cache_key);
            inner.plans.insert(cache_key, plan);
        }
        let plan = inner.plans.get_mut(&cache_key).expect("cached plan present");
        if spec.require_algo && plan.algo.is_none() {
            return Err(ExecError::CublasLt(format!(
                "cublasLt found no {tag} algorithm for m={} n={} k={}",
                spec.m, spec.n, spec.k
            )));
        }
        if spec.scales != plan.last_scales {
            if let Some((a_scale_ptr, w_scale_ptr)) = spec.scales {
                // SAFETY: `plan.desc` is owned by `self` and locked exclusively under `inner`.
                unsafe { self.set_fp8_scale_ptrs(plan.desc, a_scale_ptr, w_scale_ptr)? };
                plan.last_scales = spec.scales;
            }
        }

        let alpha: f32 = 1.0;
        let algo_ptr = match &plan.algo {
            Some(a) => a as *const cublasLtMatmulAlgo_t,
            None => std::ptr::null(),
        };
        // SAFETY: Cached descriptors/layouts belong to `self.handle`, `self.workspace` is live,
        // and caller guarantees `spec.stream` and all device pointers are valid.
        unsafe {
            check_lt(
                (self.lib.cublasLtMatmul)(
                    self.handle,
                    plan.desc,
                    &alpha as *const f32 as *const c_void,
                    spec.w_ptr as *const c_void,
                    plan.layout_w,
                    spec.a_ptr as *const c_void,
                    plan.layout_a,
                    &spec.beta as *const f32 as *const c_void,
                    spec.c_ptr as *const c_void,
                    plan.layout_c,
                    spec.c_ptr as *mut c_void,
                    plan.layout_c,
                    algo_ptr,
                    self.workspace as *mut c_void,
                    self.workspace_bytes,
                    spec.stream,
                ),
                &format!("cublasLtMatmul {tag}_tn(m={}, n={}, k={}, f32_out={})", spec.m, spec.n, spec.k, spec.f32_out),
            )
        }
    }

    /// Row-major `C[m, n] = A[m, k] @ W[n, k]^T` (or `+ C` when `beta == 1.0`),
    /// BF16 operands, FP32 accumulate, BF16 or FP32 output.
    ///
    /// Column-major mapping: `C_cm[n, m] = W_cm[k, n]^T @ A_cm[k, m]`.
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` (or null), and `a_ptr`, `w_ptr`, `c_ptr` must be valid
    /// device pointers sized for `[m, a_stride]`, `[n, k]`, and `[m, ldc]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_tn(
        &self,
        stream: CUstream,
        a_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        a_stride: u64,
        f32_out: bool,
        beta: f32,
        pinned: Option<&GemmAlgo>,
    ) -> Result<(), ExecError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if ldc < n {
            return Err(ExecError::InvalidArg(format!("cublaslt_bf16_tn: ldc ({ldc}) < n ({n})")));
        }
        if a_stride < k {
            return Err(ExecError::InvalidArg(format!("cublaslt_bf16_tn: a_stride ({a_stride}) < k ({k})")));
        }
        // SAFETY: Caller guarantees `stream` and all device pointers are valid for `[m, n, k]`.
        unsafe {
            self.gemm_tn_common(GemmTnSpec {
                stream,
                a_ptr,
                w_ptr,
                c_ptr,
                m,
                n,
                k,
                ldc,
                a_stride,
                in_ty: CUDA_R_16BF,
                f32_out,
                is_fp8: false,
                require_algo: false,
                scales: None,
                beta,
                pinned,
            })
        }
    }

    /// Row-major `C[m, n] = (a_scale * w_scale) * A[m, k] @ W[n, k]^T`,
    /// FP8 E4M3 operands (Tensor Core), FP32 accumulate, BF16 or FP32 output.
    /// `a_scale` and `w_scale` are device pointers to F32 scalar scales.
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` (or null), and all device pointers (`a_ptr`, `w_ptr`,
    /// `c_ptr`, `a_scale_ptr`, `w_scale_ptr`) must be valid allocations of sufficient size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fp8_tn(
        &self,
        stream: CUstream,
        a_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        a_scale_ptr: CUdeviceptr,
        w_scale_ptr: CUdeviceptr,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        f32_out: bool,
        beta: f32,
        pinned: Option<&GemmAlgo>,
    ) -> Result<(), ExecError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if ldc < n {
            return Err(ExecError::InvalidArg(format!("cublaslt_fp8_tn: ldc ({ldc}) < n ({n})")));
        }
        if k % 16 != 0 {
            return Err(ExecError::InvalidArg(format!("cublaslt_fp8_tn: k ({k}) must be a multiple of 16")));
        }
        // SAFETY: Caller guarantees `stream` and all device/scale pointers are valid for `[m, n, k]`.
        unsafe {
            self.gemm_tn_common(GemmTnSpec {
                stream,
                a_ptr,
                w_ptr,
                c_ptr,
                m,
                n,
                k,
                ldc,
                a_stride: k,
                in_ty: CUDA_R_8F_E4M3,
                f32_out,
                is_fp8: true,
                require_algo: true,
                scales: Some((a_scale_ptr, w_scale_ptr)),
                beta,
                pinned,
            })
        }
    }
}

struct GemmTnSpec<'a> {
    stream: CUstream,
    a_ptr: CUdeviceptr,
    w_ptr: CUdeviceptr,
    c_ptr: CUdeviceptr,
    m: u64,
    n: u64,
    k: u64,
    ldc: u64,
    a_stride: u64,
    in_ty: cudaDataType_t,
    f32_out: bool,
    is_fp8: bool,
    require_algo: bool,
    scales: Option<(CUdeviceptr, CUdeviceptr)>,
    beta: f32,
    pinned: Option<&'a GemmAlgo>,
}

impl Drop for CublasLtStreamCtx {
    fn drop(&mut self) {
        let _ctx_guard = self.ctx.make_current_guard();
        let drv = self.ctx.driver();
        // Destroy all cached descriptors/layouts BEFORE freeing workspace VRAM and destroying handle.
        let inner = self.cache.get_mut().unwrap_or_else(|e| e.into_inner());
        for (_, mut plan) in std::mem::take(&mut inner.plans) {
            // SAFETY: `self` is dropping exclusively and each plan owns its cuBLASLt descriptors.
            unsafe { plan.destroy(self.lib) };
        }
        // SAFETY: Frees owned workspace VRAM and cuBLASLt handle once on drop under `self.ctx`.
        unsafe {
            if self.workspace != 0 {
                let _ = (drv.cuMemFree_v2)(self.workspace);
            }
            if !self.handle.is_null() {
                let _ = (self.lib.cublasLtDestroy)(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_edge_mem::cuda_driver::{
        CUgraph, CUgraphExec, CUstream, CudaContext, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING,
    };

    #[test]
    fn cublaslt_struct_sizes_match_cuda13_abi() {
        assert_eq!(std::mem::size_of::<cublasLtMatmulAlgo_t>(), 64);
        assert_eq!(std::mem::align_of::<cublasLtMatmulAlgo_t>(), 8);
        assert_eq!(std::mem::size_of::<cublasLtMatmulHeuristicResult_t>(), 96);
    }

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    #[cfg_attr(not(feature = "cuda-tests"), ignore = "requires CUDA")]
    fn cublaslt_bf16_tn_and_fp8_tn_gpu_smoke() {
        let gpu: u32 = std::env::var("KAZE_EDGE_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ctx = Arc::new(CudaContext::retain(gpu).expect("retain test GPU"));
        let drv = ctx.driver();
        let blt = CublasLtStreamCtx::new(Arc::clone(&ctx)).expect("init cublasLt");

        let mut stream: CUstream = std::ptr::null_mut();
        drv.check(
            // SAFETY: Active GPU context and valid `&mut stream`.
            unsafe { (drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "stream",
        )
        .unwrap();

        // Test 1: BF16 TN C[m=4, n=16] = A[4, 32] @ W[16, 32]^T (f32_out=false and f32_out=true)
        let (m, n, k) = (4usize, 16usize, 32usize);
        let mut a_host = vec![0u16; m * k];
        let mut w_host = vec![0u16; n * k];
        for i in 0..m {
            for j in 0..k {
                a_host[i * k + j] = f32_to_bf16(((i + 1) as f32) * 0.25 + (j as f32) * 0.03125);
            }
        }
        for i in 0..n {
            for j in 0..k {
                w_host[i * k + j] = f32_to_bf16(((i % 5) as f32) * 0.5 - (j as f32) * 0.015625);
            }
        }
        let mut expected = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += bf16_to_f32(a_host[i * k + p]) * bf16_to_f32(w_host[j * k + p]);
                }
                expected[i * n + j] = acc;
            }
        }

        let mut d_a = 0u64;
        let mut d_w = 0u64;
        let mut d_c_bf16 = 0u64;
        let mut d_c_f32 = 0u64;
        // SAFETY: All allocations and H2D transfers match host slice byte lengths.
        unsafe {
            drv.check((drv.cuMemAlloc_v2)(&mut d_a, m * k * 2), "alloc A").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_w, n * k * 2), "alloc W").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_c_bf16, m * n * 2), "alloc C bf16").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_c_f32, m * n * 4), "alloc C f32").unwrap();
            drv.check((drv.cuMemcpyHtoD_v2)(d_a, a_host.as_ptr() as *const c_void, m * k * 2), "h2d A").unwrap();
            drv.check((drv.cuMemcpyHtoD_v2)(d_w, w_host.as_ptr() as *const c_void, n * k * 2), "h2d W").unwrap();
        }

        // SAFETY: `stream`, `d_a`, `d_w`, `d_c_bf16`, `d_c_f32` are valid live CUDA allocations.
        unsafe {
            blt.gemm_bf16_tn(
                stream, d_a, d_w, d_c_bf16, m as u64, n as u64, k as u64, n as u64, k as u64, false, 0.0, None,
            )
            .expect("bf16_tn -> bf16");
            blt.gemm_bf16_tn(
                stream, d_a, d_w, d_c_f32, m as u64, n as u64, k as u64, n as u64, k as u64, true, 0.0, None,
            )
            .expect("bf16_tn -> f32");
        }
        assert_eq!(blt.algo_cache_len(), 2);
        assert_eq!(blt.warmed_count(), 2);
        // Repeat identical shape to prove cache reuse does not add duplicate entries.
        // SAFETY: Same live device buffers and stream as above.
        unsafe {
            blt.gemm_bf16_tn(
                stream, d_a, d_w, d_c_f32, m as u64, n as u64, k as u64, n as u64, k as u64, true, 0.0, None,
            )
            .expect("bf16_tn -> f32 cached replay");
        }
        assert_eq!(blt.algo_cache_len(), 2);
        assert_eq!(blt.warmed_count(), 2);
        // SAFETY: `stream` is live.
        drv.check(unsafe { (drv.cuStreamSynchronize)(stream) }, "sync bf16").unwrap();

        let mut got_bf16 = vec![0u16; m * n];
        let mut got_f32 = vec![0.0f32; m * n];
        // SAFETY: Device buffers completed above and host slices match byte sizes.
        unsafe {
            drv.check((drv.cuMemcpyDtoH_v2)(got_bf16.as_mut_ptr() as *mut c_void, d_c_bf16, m * n * 2), "d2h bf16")
                .unwrap();
            drv.check((drv.cuMemcpyDtoH_v2)(got_f32.as_mut_ptr() as *mut c_void, d_c_f32, m * n * 4), "d2h f32")
                .unwrap();
        }
        for i in 0..(m * n) {
            assert!(
                (got_f32[i] - expected[i]).abs() < 1e-3,
                "bf16->f32 mismatch at {i}: got {}, exp {}",
                got_f32[i],
                expected[i]
            );
            assert!(
                (bf16_to_f32(got_bf16[i]) - expected[i]).abs() < 0.25,
                "bf16->bf16 mismatch at {i}: got {}, exp {}",
                bf16_to_f32(got_bf16[i]),
                expected[i]
            );
        }

        // Test 2: FP8 E4M3 TN GEMM: A[16, 32] (all 1.0 = 0x38) @ W[16, 32]^T (all 2.0 = 0x40),
        // scales sa=0.5, sw=0.25 -> every element = 32 * 1.0 * 2.0 * 0.5 * 0.25 = 8.0
        let (fm, fn_, fk) = (16usize, 16usize, 32usize);
        let a_fp8 = vec![0x38u8; fm * fk]; // 1.0 in E4M3
        let w_fp8 = vec![0x40u8; fn_ * fk]; // 2.0 in E4M3
        let sa_val = 0.5f32;
        let sw_val = 0.25f32;
        let mut d_fa = 0u64;
        let mut d_fw = 0u64;
        let mut d_fc = 0u64;
        let mut d_sa = 0u64;
        let mut d_sw = 0u64;
        // SAFETY: Allocations and H2D copies match FP8 tensor sizes and scalar scale sizes.
        unsafe {
            drv.check((drv.cuMemAlloc_v2)(&mut d_fa, fm * fk), "alloc fa").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_fw, fn_ * fk), "alloc fw").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_fc, fm * fn_ * 2), "alloc fc").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_sa, 4), "alloc sa").unwrap();
            drv.check((drv.cuMemAlloc_v2)(&mut d_sw, 4), "alloc sw").unwrap();
            drv.check((drv.cuMemcpyHtoD_v2)(d_fa, a_fp8.as_ptr() as *const c_void, fm * fk), "h2d fa").unwrap();
            drv.check((drv.cuMemcpyHtoD_v2)(d_fw, w_fp8.as_ptr() as *const c_void, fn_ * fk), "h2d fw").unwrap();
            drv.check((drv.cuMemcpyHtoD_v2)(d_sa, &sa_val as *const f32 as *const c_void, 4), "h2d sa").unwrap();
            drv.check((drv.cuMemcpyHtoD_v2)(d_sw, &sw_val as *const f32 as *const c_void, 4), "h2d sw").unwrap();
        }
        // SAFETY: All FP8 device pointers and `stream` are valid live allocations.
        unsafe {
            blt.gemm_fp8_tn(
                stream, d_fa, d_fw, d_fc, d_sa, d_sw, fm as u64, fn_ as u64, fk as u64, fn_ as u64, false, 0.0, None,
            )
            .expect("fp8_tn -> bf16");
        }
        // SAFETY: `stream` is live.
        drv.check(unsafe { (drv.cuStreamSynchronize)(stream) }, "sync fp8").unwrap();

        let mut got_fp8 = vec![0u16; fm * fn_];
        // SAFETY: `d_fc` completed above and `got_fp8` has matching byte size.
        unsafe {
            drv.check((drv.cuMemcpyDtoH_v2)(got_fp8.as_mut_ptr() as *mut c_void, d_fc, fm * fn_ * 2), "d2h fp8")
                .unwrap();
        }
        for (i, &bits) in got_fp8.iter().enumerate() {
            let v = bf16_to_f32(bits);
            assert!((v - 8.0).abs() < 1e-2, "fp8_tn mismatch at {i}: got {v}, expected 8.0");
        }

        // Test 3: m=1 decode GEMV via cublaslt_bf16_tn captured inside a CUDA Graph + replayed twice!
        drv.check(
            // SAFETY: `d_c_f32` owns `m * n * 4` bytes.
            unsafe { (drv.cuMemsetD8_v2)(d_c_f32, 0, m * n * 4) },
            "zero C f32",
        )
        .unwrap();
        drv.check(
            // SAFETY: `stream` is live and non-blocking.
            unsafe { (drv.cuStreamBeginCapture_v2)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "begin capture cublaslt",
        )
        .unwrap();
        // SAFETY: All device pointers and capturing `stream` are valid.
        unsafe {
            blt.gemm_bf16_tn(stream, d_a, d_w, d_c_f32, 1, n as u64, k as u64, n as u64, k as u64, true, 0.0, None)
                .expect("capture m=1 bf16_tn");
        }
        let mut graph: CUgraph = std::ptr::null_mut();
        drv.check(
            // SAFETY: Ends capture begun above on `stream`.
            unsafe { (drv.cuStreamEndCapture)(stream, &mut graph) },
            "end capture cublaslt",
        )
        .unwrap();
        let mut exec: CUgraphExec = std::ptr::null_mut();
        drv.check(
            // SAFETY: `graph` was just captured by `cuStreamEndCapture`.
            unsafe { (drv.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) },
            "instantiate cublaslt graph",
        )
        .unwrap();
        for _ in 0..2 {
            // SAFETY: `exec` and `stream` are live.
            drv.check(unsafe { (drv.cuGraphLaunch)(exec, stream) }, "launch cublaslt graph").unwrap();
            // SAFETY: `stream` is live.
            drv.check(unsafe { (drv.cuStreamSynchronize)(stream) }, "sync cublaslt graph").unwrap();
        }
        let mut row0 = vec![0.0f32; n];
        // SAFETY: Reads back completed output and destroys graph handles once.
        unsafe {
            drv.check((drv.cuMemcpyDtoH_v2)(row0.as_mut_ptr() as *mut c_void, d_c_f32, n * 4), "d2h row0").unwrap();
            let _ = (drv.cuGraphExecDestroy)(exec);
            let _ = (drv.cuGraphDestroy)(graph);
        }
        for j in 0..n {
            assert!(
                (row0[j] - expected[j]).abs() < 1e-3,
                "captured m=1 bf16->f32 mismatch at {j}: got {}, exp {}",
                row0[j],
                expected[j]
            );
        }

        // SAFETY: Frees all test CUDA allocations and destroys `stream` once.
        unsafe {
            let _ = (drv.cuMemFree_v2)(d_a);
            let _ = (drv.cuMemFree_v2)(d_w);
            let _ = (drv.cuMemFree_v2)(d_c_bf16);
            let _ = (drv.cuMemFree_v2)(d_c_f32);
            let _ = (drv.cuMemFree_v2)(d_fa);
            let _ = (drv.cuMemFree_v2)(d_fw);
            let _ = (drv.cuMemFree_v2)(d_fc);
            let _ = (drv.cuMemFree_v2)(d_sa);
            let _ = (drv.cuMemFree_v2)(d_sw);
            let _ = (drv.cuStreamDestroy_v2)(stream);
        }
    }

    #[test]
    fn cublaslt_candidate_paths_prepends_cuda_home_and_cuda_path() {
        let paths = cublaslt_candidate_paths(Some("/opt/cuda-12.8/"), Some("/srv/cuda-alt"));
        assert!(paths[0].starts_with("/opt/cuda-12.8/lib64/libcublasLt.so"), "got {:?}", &paths[..4]);
        let pos_home = paths.iter().position(|p| p.starts_with("/opt/cuda-12.8/")).unwrap();
        let pos_path = paths.iter().position(|p| p.starts_with("/srv/cuda-alt/")).unwrap();
        let pos_bare = paths.iter().position(|p| p == "libcublasLt.so.13").unwrap();
        let pos_default = paths.iter().position(|p| p.starts_with("/usr/local/cuda/")).unwrap();
        assert!(pos_home < pos_path && pos_path < pos_bare && pos_bare < pos_default);
    }

    #[test]
    fn cublas_algo_key_distinguishes_beta_nonzero_and_full_gemm_algo() {
        let base = CublasAlgoKey {
            is_fp8: false,
            m: 1,
            n: 4096,
            k: 4096,
            ldc: 4096,
            a_stride: 4096,
            f32_out: false,
            beta_nonzero: false,
            pinned: None,
        };
        let mut with_beta = base;
        with_beta.beta_nonzero = true;
        assert_ne!(base, with_beta);

        let a1 = GemmAlgo {
            id: 7,
            tile: 12,
            stages: 3,
            split_k: 1,
            reduction: 0,
            swizzle: 0,
            custom: 0,
            inner_shape: 0,
            cluster_shape: 0,
        };
        let a2 = GemmAlgo {
            id: 7,
            tile: 12,
            stages: 4,
            split_k: 1,
            reduction: 0,
            swizzle: 0,
            custom: 0,
            inner_shape: 0,
            cluster_shape: 0,
        };
        let mut k1 = base;
        k1.pinned = Some(a1);
        let mut k2 = base;
        k2.pinned = Some(a2);
        assert_ne!(k1, k2, "distinct GemmAlgo sub-fields with same algo id must not collide");

        let mut map = BTreeMap::new();
        map.insert(base, 0usize);
        map.insert(with_beta, 1usize);
        map.insert(k1, 2usize);
        map.insert(k2, 3usize);
        assert_eq!(map.len(), 4);
    }

    #[test]
    fn select_heuristic_candidate_scans_8_candidates_and_handles_small_m() {
        let mut results = [cublasLtMatmulHeuristicResult_t::default(); HEURISTIC_ALGO_CANDIDATES];
        // Candidate 0: fails state check; Candidate 1: exceeds workspace; Candidate 2: valid but wavesCount=0;
        // Candidate 3: valid with positive wavesCount (preferred on M < 8).
        results[0].state = 15;
        results[0].algo.data[0] = 10;
        results[1].state = CUBLAS_STATUS_SUCCESS;
        results[1].workspaceSize = 64 * 1024 * 1024;
        results[1].algo.data[0] = 20;
        results[2].state = CUBLAS_STATUS_SUCCESS;
        results[2].workspaceSize = 0;
        results[2].wavesCount = 0.0;
        results[2].algo.data[0] = 30;
        results[3].state = CUBLAS_STATUS_SUCCESS;
        results[3].workspaceSize = 4096;
        results[3].wavesCount = 1.5;
        results[3].algo.data[0] = 40;

        let small = select_heuristic_candidate(&results, 4, 4, 32 * 1024 * 1024);
        assert_eq!(small.algo.unwrap().data[0], 40);
        assert!(small.used_small_batch_path);
        assert!(!small.fallback_default);

        let large = select_heuristic_candidate(&results, 4, 16, 32 * 1024 * 1024);
        assert_eq!(large.algo.unwrap().data[0], 30);
        assert!(!large.used_small_batch_path);
        assert!(!large.fallback_default);

        // When no candidate fits workspace or succeeds, explicitly flag fallback_default.
        let empty = select_heuristic_candidate(&results, 2, 1, 32 * 1024 * 1024);
        assert!(empty.algo.is_none());
        assert!(empty.fallback_default);
        assert!(empty.used_small_batch_path);
    }
}
