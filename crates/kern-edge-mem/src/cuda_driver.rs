//! Zero-link-dependency dynamic (`DynLib`) CUDA Driver API (`libcuda.so.1`) bindings
//! and RAII [`CudaContext`] shared across `kern-edge-mem` and `kern-edge-exec`.
//!
//! All versioned symbols strictly resolve the `_v2` variants required by CUDA 12/13+
//! (where `NVreg_EnableStreamMemOPs=0` disables v1 MemOp symbols while `_v2` 64-bit/32-bit
//! MemOps work natively inside CUDA Graphs).
//!
//! Deliberately omits `cuLaunchHostFunc` / `cudaLaunchHostFunc` so the runtime
//! structurally enforces zero host-callback graph breaks.

#![allow(non_camel_case_types, non_snake_case)]

use crate::os::DynLib;
use crate::MemError;
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};
use std::sync::{Arc, OnceLock};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUmemGenericAllocationHandle = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_PEER_ACCESS_UNSUPPORTED: CUresult = 217;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult = 704;
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;

// Stream & Event flags
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

// Host memory allocation / registration flags
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 4;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 2;

// Stream MemOp v2 wait/write flags (NEVER pass FLUSH when CAN_FLUSH_REMOTE_WRITES == 0!)
pub const CU_STREAM_WAIT_VALUE_GEQ: c_uint = 0;
pub const CU_STREAM_WAIT_VALUE_EQ: c_uint = 1;
pub const CU_STREAM_WAIT_VALUE_AND: c_uint = 2;
pub const CU_STREAM_WAIT_VALUE_NOR: c_uint = 3;
pub const CU_STREAM_WRITE_VALUE_DEFAULT: c_uint = 0;
pub const CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER: c_uint = 1;

// Stream capture modes & statuses
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
pub const CU_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
pub const CU_STREAM_CAPTURE_STATUS_INVALIDATED: c_int = 2;

// Graph node types
pub const CU_GRAPH_NODE_TYPE_KERNEL: c_int = 0;
pub const CU_GRAPH_NODE_TYPE_MEMCPY: c_int = 1;
pub const CU_GRAPH_NODE_TYPE_MEMSET: c_int = 2;
pub const CU_GRAPH_NODE_TYPE_HOST: c_int = 3;
pub const CU_GRAPH_NODE_TYPE_GRAPH: c_int = 4;
pub const CU_GRAPH_NODE_TYPE_EMPTY: c_int = 5;
pub const CU_GRAPH_NODE_TYPE_WAIT_EVENT: c_int = 6;
pub const CU_GRAPH_NODE_TYPE_EVENT_RECORD: c_int = 7;

// Function attributes
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

// Device attributes (verified against CUDA 12/13 LP64 headers)
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: c_int = 2;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: c_int = 5;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: c_int = 19;
pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: c_int = 41;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: c_int = 92;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1: c_int = 93;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES: c_int = 98;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub const CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH: c_int = 120;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS: c_int = 122;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR: c_int = 123;

// VMM constants
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_HANDLE_TYPE_NONE: c_int = 0;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;

// Memory types for CUDA_MEMCPY2D
pub const CU_MEMORYTYPE_HOST: c_int = 1;
pub const CU_MEMORYTYPE_DEVICE: c_int = 2;

/// Exact CUDA 12/13 `CUDA_MEMCPY2D` (`v2`, 128 bytes on LP64 Linux).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUDA_MEMCPY2D {
    pub srcXInBytes: usize,
    pub srcY: usize,
    pub srcMemoryType: c_int,
    pub srcHost: *const c_void,
    pub srcDevice: CUdeviceptr,
    pub srcArray: *mut c_void,
    pub srcPitch: usize,
    pub dstXInBytes: usize,
    pub dstY: usize,
    pub dstMemoryType: c_int,
    pub dstHost: *mut c_void,
    pub dstDevice: CUdeviceptr,
    pub dstArray: *mut c_void,
    pub dstPitch: usize,
    pub WidthInBytes: usize,
    pub Height: usize,
}

impl Default for CUDA_MEMCPY2D {
    fn default() -> Self {
        Self {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: CU_MEMORYTYPE_HOST,
            srcHost: std::ptr::null(),
            srcDevice: 0,
            srcArray: std::ptr::null_mut(),
            srcPitch: 0,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: 0,
            dstArray: std::ptr::null_mut(),
            dstPitch: 0,
            WidthInBytes: 0,
            Height: 0,
        }
    }
}

/// Exact CUDA 12/13 `CUDA_KERNEL_NODE_PARAMS` (`v2`, 72 bytes on LP64 Linux).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUDA_KERNEL_NODE_PARAMS {
    pub func: CUfunction,
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub kernelParams: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: CUcontext,
}

impl Default for CUDA_KERNEL_NODE_PARAMS {
    fn default() -> Self {
        Self {
            func: std::ptr::null_mut(),
            gridDimX: 1,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: 1,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            kernelParams: std::ptr::null_mut(),
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        }
    }
}

/// Exact 8-byte `CUmemLocation`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUmemLocation {
    pub type_: c_int,
    pub id: c_int,
}

/// Exact 32-byte `CUmemAllocationProp` (CUDA 12/13 LP64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUmemAllocationProp {
    pub type_: c_int,
    pub requestedHandleTypes: c_int,
    pub location: CUmemLocation,
    pub win32HandleMetaData: *mut c_void,
    pub allocFlags_compressionType: u8,
    pub allocFlags_gpuDirectRDMACapable: u8,
    pub allocFlags_usage: u16,
    pub allocFlags_reserved: [u8; 4],
}

/// Exact 12-byte `CUmemAccessDesc`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

/// Dynamically loaded CUDA Driver API table (`libcuda.so.1`).
pub struct CudaDriver {
    _lib: DynLib,

    // Init / Error / Device / Context
    pub cuInit: unsafe extern "C" fn(flags: c_uint) -> CUresult,
    pub cuDriverGetVersion: unsafe extern "C" fn(version: *mut c_int) -> CUresult,
    pub cuGetErrorName: unsafe extern "C" fn(err: CUresult, name: *mut *const c_char) -> CUresult,
    pub cuGetErrorString: unsafe extern "C" fn(err: CUresult, s: *mut *const c_char) -> CUresult,

    pub cuDeviceGetCount: unsafe extern "C" fn(count: *mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(dev: *mut CUdevice, ordinal: c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(bytes: *mut usize, dev: CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult,
    pub cuDeviceGetPCIBusId: unsafe extern "C" fn(pci_bus_id: *mut c_char, len: c_int, dev: CUdevice) -> CUresult,

    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(pctx: *mut CUcontext, dev: CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(dev: CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(ctx: CUcontext) -> CUresult,
    pub cuCtxGetCurrent: unsafe extern "C" fn(pctx: *mut CUcontext) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,

    // Multi-GPU peer-to-peer access & copies (optional symbols for broad driver compatibility)
    pub cuDeviceCanAccessPeer:
        Option<unsafe extern "C" fn(canAccessPeer: *mut c_int, dev: CUdevice, peerDev: CUdevice) -> CUresult>,
    pub cuCtxEnablePeerAccess: Option<unsafe extern "C" fn(peerContext: CUcontext, flags: c_uint) -> CUresult>,
    pub cuMemcpyPeerAsync: Option<
        unsafe extern "C" fn(
            dstDevice: CUdeviceptr,
            dstContext: CUcontext,
            srcDevice: CUdeviceptr,
            srcContext: CUcontext,
            byteCount: usize,
            hStream: CUstream,
        ) -> CUresult,
    >,

    // Streams & Events
    pub cuStreamCreate: unsafe extern "C" fn(phStream: *mut CUstream, flags: c_uint) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(hStream: CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(hStream: CUstream) -> CUresult,
    pub cuStreamQuery: unsafe extern "C" fn(hStream: CUstream) -> CUresult,
    pub cuStreamWaitEvent: unsafe extern "C" fn(hStream: CUstream, hEvent: CUevent, flags: c_uint) -> CUresult,

    pub cuEventCreate: unsafe extern "C" fn(phEvent: *mut CUevent, flags: c_uint) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(hEvent: CUevent, hStream: CUstream) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(hEvent: CUevent) -> CUresult,
    pub cuEventElapsedTime_v2:
        unsafe extern "C" fn(pMilliseconds: *mut f32, hStart: CUevent, hEnd: CUevent) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(hEvent: CUevent) -> CUresult,

    // Device & Host Memory (_v2)
    pub cuMemGetInfo_v2: unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult,
    pub cuMemcpyHtoD_v2:
        unsafe extern "C" fn(dstDevice: CUdeviceptr, srcHost: *const c_void, byteCount: usize) -> CUresult,
    pub cuMemcpyDtoH_v2:
        unsafe extern "C" fn(dstHost: *mut c_void, srcDevice: CUdeviceptr, byteCount: usize) -> CUresult,
    pub cuMemcpyDtoD_v2:
        unsafe extern "C" fn(dstDevice: CUdeviceptr, srcDevice: CUdeviceptr, byteCount: usize) -> CUresult,
    pub cuMemcpyHtoDAsync_v2: unsafe extern "C" fn(
        dstDevice: CUdeviceptr,
        srcHost: *const c_void,
        byteCount: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuMemcpyDtoHAsync_v2: unsafe extern "C" fn(
        dstHost: *mut c_void,
        srcDevice: CUdeviceptr,
        byteCount: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuMemcpyDtoDAsync_v2: unsafe extern "C" fn(
        dstDevice: CUdeviceptr,
        srcDevice: CUdeviceptr,
        byteCount: usize,
        hStream: CUstream,
    ) -> CUresult,
    pub cuMemcpy2DAsync_v2: unsafe extern "C" fn(pCopy: *const CUDA_MEMCPY2D, hStream: CUstream) -> CUresult,
    pub cuMemsetD8_v2: unsafe extern "C" fn(dstDevice: CUdeviceptr, uc: u8, N: usize) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(dstDevice: CUdeviceptr, uc: u8, N: usize, hStream: CUstream) -> CUresult,

    pub cuMemHostAlloc: unsafe extern "C" fn(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(p: *mut c_void) -> CUresult,
    pub cuMemHostRegister_v2: unsafe extern "C" fn(p: *mut c_void, bytesize: usize, flags: c_uint) -> CUresult,
    pub cuMemHostUnregister: unsafe extern "C" fn(p: *mut c_void) -> CUresult,
    pub cuMemHostGetDevicePointer_v2:
        unsafe extern "C" fn(pdptr: *mut CUdeviceptr, p: *mut c_void, flags: c_uint) -> CUresult,

    // CUDA VMM
    pub cuMemGetAllocationGranularity:
        unsafe extern "C" fn(granularity: *mut usize, prop: *const CUmemAllocationProp, option: c_int) -> CUresult,
    pub cuMemAddressReserve: unsafe extern "C" fn(
        ptr: *mut CUdeviceptr,
        size: usize,
        alignment: usize,
        addr: CUdeviceptr,
        flags: c_ulonglong,
    ) -> CUresult,
    pub cuMemAddressFree: unsafe extern "C" fn(ptr: CUdeviceptr, size: usize) -> CUresult,
    pub cuMemCreate: unsafe extern "C" fn(
        handle: *mut CUmemGenericAllocationHandle,
        size: usize,
        prop: *const CUmemAllocationProp,
        flags: c_ulonglong,
    ) -> CUresult,
    pub cuMemRelease: unsafe extern "C" fn(handle: CUmemGenericAllocationHandle) -> CUresult,
    pub cuMemMap: unsafe extern "C" fn(
        ptr: CUdeviceptr,
        size: usize,
        offset: usize,
        handle: CUmemGenericAllocationHandle,
        flags: c_ulonglong,
    ) -> CUresult,
    pub cuMemUnmap: unsafe extern "C" fn(ptr: CUdeviceptr, size: usize) -> CUresult,
    pub cuMemSetAccess:
        unsafe extern "C" fn(ptr: CUdeviceptr, size: usize, desc: *const CUmemAccessDesc, count: usize) -> CUresult,

    // Stream MemOps v2 (works even when NVreg_EnableStreamMemOPs=0)
    pub cuStreamWriteValue64_v2:
        unsafe extern "C" fn(stream: CUstream, addr: CUdeviceptr, value: u64, flags: c_uint) -> CUresult,
    pub cuStreamWaitValue64_v2:
        unsafe extern "C" fn(stream: CUstream, addr: CUdeviceptr, value: u64, flags: c_uint) -> CUresult,
    pub cuStreamWriteValue32_v2:
        unsafe extern "C" fn(stream: CUstream, addr: CUdeviceptr, value: u32, flags: c_uint) -> CUresult,
    pub cuStreamWaitValue32_v2:
        unsafe extern "C" fn(stream: CUstream, addr: CUdeviceptr, value: u32, flags: c_uint) -> CUresult,

    // CUDA Graph capture, instantiation, upload, replay, and node parameter updates
    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(hStream: CUstream, mode: c_int) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(hStream: CUstream, phGraph: *mut CUgraph) -> CUresult,
    pub cuStreamGetCaptureInfo_v2: unsafe extern "C" fn(
        hStream: CUstream,
        captureStatus_out: *mut c_int,
        id_out: *mut u64,
        graph_out: *mut CUgraph,
        dependencies_out: *mut *const CUgraphNode,
        numDependencies_out: *mut usize,
    ) -> CUresult,
    pub cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(phGraphExec: *mut CUgraphExec, hGraph: CUgraph, flags: c_ulonglong) -> CUresult,
    pub cuGraphUpload: unsafe extern "C" fn(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(hGraph: CUgraph) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(hGraphExec: CUgraphExec) -> CUresult,
    pub cuGraphGetNodes:
        unsafe extern "C" fn(hGraph: CUgraph, nodes: *mut CUgraphNode, numNodes: *mut usize) -> CUresult,
    pub cuGraphNodeGetType: unsafe extern "C" fn(hNode: CUgraphNode, nodeType: *mut c_int) -> CUresult,
    pub cuGraphKernelNodeGetParams_v2:
        unsafe extern "C" fn(hNode: CUgraphNode, nodeParams: *mut CUDA_KERNEL_NODE_PARAMS) -> CUresult,
    pub cuGraphExecKernelNodeSetParams_v2: unsafe extern "C" fn(
        hGraphExec: CUgraphExec,
        hNode: CUgraphNode,
        nodeParams: *const CUDA_KERNEL_NODE_PARAMS,
    ) -> CUresult,

    // Modules & kernels
    pub cuModuleLoadData: unsafe extern "C" fn(module: *mut CUmodule, image: *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(hmod: CUmodule) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char) -> CUresult,
    pub cuFuncGetParamInfo: unsafe extern "C" fn(
        func: CUfunction,
        paramIndex: usize,
        paramOffset: *mut usize,
        paramSize: *mut usize,
    ) -> CUresult,
    pub cuFuncGetParamCount: Option<unsafe extern "C" fn(func: CUfunction, paramCount: *mut usize) -> CUresult>,
    pub cuFuncGetAttribute: unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, hfunc: CUfunction) -> CUresult,
    pub cuFuncSetAttribute: unsafe extern "C" fn(hfunc: CUfunction, attrib: c_int, value: c_int) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        f: CUfunction,
        gridDimX: c_uint,
        gridDimY: c_uint,
        gridDimZ: c_uint,
        blockDimX: c_uint,
        blockDimY: c_uint,
        blockDimZ: c_uint,
        sharedMemBytes: c_uint,
        hStream: CUstream,
        kernelParams: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult,
}

// SAFETY: `CudaDriver` stores immutable function pointers loaded once from `libcuda.so.1`
// via `OnceLock`; CUDA Driver API entry points are thread-safe to invoke.
unsafe impl Send for CudaDriver {}
// SAFETY: Sharing immutable `CudaDriver` function tables across threads is safe.
unsafe impl Sync for CudaDriver {}

static DRIVER: OnceLock<Result<CudaDriver, String>> = OnceLock::new();

macro_rules! load_cuda_sym {
    ($lib:expr, $name:literal) => {{
        // SAFETY: Symbol name and field signature in `CudaDriver` match CUDA 12/13 Driver API headers.
        unsafe { $lib.symbol($name)? }
    }};
}

impl CudaDriver {
    /// Dynamically loads `libcuda.so.1` (once per process) and calls `cuInit(0)`.
    pub fn load() -> Result<&'static Self, MemError> {
        let res = DRIVER.get_or_init(Self::load_and_init);
        match res {
            Ok(drv) => Ok(drv),
            Err(msg) => {
                Err(MemError::CudaDriver { op: "CudaDriver::load".to_string(), code: -1, message: msg.clone() })
            }
        }
    }

    /// Alias of [`CudaDriver::load`] returning the process-wide CUDA Driver API handle.
    pub fn global() -> Result<&'static Self, MemError> {
        Self::load()
    }

    fn load_and_init() -> Result<Self, String> {
        let lib = DynLib::open_first(&["libcuda.so.1", "libcuda.so"])?;

        let drv = CudaDriver {
            cuInit: load_cuda_sym!(lib, "cuInit"),
            cuDriverGetVersion: load_cuda_sym!(lib, "cuDriverGetVersion"),
            cuGetErrorName: load_cuda_sym!(lib, "cuGetErrorName"),
            cuGetErrorString: load_cuda_sym!(lib, "cuGetErrorString"),

            cuDeviceGetCount: load_cuda_sym!(lib, "cuDeviceGetCount"),
            cuDeviceGet: load_cuda_sym!(lib, "cuDeviceGet"),
            cuDeviceGetName: load_cuda_sym!(lib, "cuDeviceGetName"),
            cuDeviceTotalMem_v2: load_cuda_sym!(lib, "cuDeviceTotalMem_v2"),
            cuDeviceGetAttribute: load_cuda_sym!(lib, "cuDeviceGetAttribute"),
            cuDeviceGetPCIBusId: load_cuda_sym!(lib, "cuDeviceGetPCIBusId"),

            cuDevicePrimaryCtxRetain: load_cuda_sym!(lib, "cuDevicePrimaryCtxRetain"),
            cuDevicePrimaryCtxRelease_v2: load_cuda_sym!(lib, "cuDevicePrimaryCtxRelease_v2"),
            cuCtxSetCurrent: load_cuda_sym!(lib, "cuCtxSetCurrent"),
            cuCtxGetCurrent: load_cuda_sym!(lib, "cuCtxGetCurrent"),
            cuCtxSynchronize: load_cuda_sym!(lib, "cuCtxSynchronize"),

            // SAFETY: P2P Driver API signatures match CUDA 4.0+/12/13 LP64 headers.
            cuDeviceCanAccessPeer: unsafe { lib.symbol_opt("cuDeviceCanAccessPeer") },
            // SAFETY: P2P Driver API signatures match CUDA 4.0+/12/13 LP64 headers.
            cuCtxEnablePeerAccess: unsafe { lib.symbol_opt("cuCtxEnablePeerAccess") },
            // SAFETY: P2P Driver API signatures match CUDA 4.0+/12/13 LP64 headers.
            cuMemcpyPeerAsync: unsafe { lib.symbol_opt("cuMemcpyPeerAsync") },

            cuStreamCreate: load_cuda_sym!(lib, "cuStreamCreate"),
            cuStreamDestroy_v2: load_cuda_sym!(lib, "cuStreamDestroy_v2"),
            cuStreamSynchronize: load_cuda_sym!(lib, "cuStreamSynchronize"),
            cuStreamQuery: load_cuda_sym!(lib, "cuStreamQuery"),
            cuStreamWaitEvent: load_cuda_sym!(lib, "cuStreamWaitEvent"),

            cuEventCreate: load_cuda_sym!(lib, "cuEventCreate"),
            cuEventRecord: load_cuda_sym!(lib, "cuEventRecord"),
            cuEventSynchronize: load_cuda_sym!(lib, "cuEventSynchronize"),
            // SAFETY: Both `cuEventElapsedTime_v2` (CUDA 12.8+) and `cuEventElapsedTime` (CUDA 2.0+)
            // share the identical LP64 signature `(float*, CUevent, CUevent) -> CUresult`.
            cuEventElapsedTime_v2: match unsafe { lib.symbol_opt("cuEventElapsedTime_v2") } {
                Some(sym) => sym,
                None => load_cuda_sym!(lib, "cuEventElapsedTime"),
            },
            cuEventDestroy_v2: load_cuda_sym!(lib, "cuEventDestroy_v2"),

            cuMemGetInfo_v2: load_cuda_sym!(lib, "cuMemGetInfo_v2"),
            cuMemAlloc_v2: load_cuda_sym!(lib, "cuMemAlloc_v2"),
            cuMemFree_v2: load_cuda_sym!(lib, "cuMemFree_v2"),
            cuMemcpyHtoD_v2: load_cuda_sym!(lib, "cuMemcpyHtoD_v2"),
            cuMemcpyDtoH_v2: load_cuda_sym!(lib, "cuMemcpyDtoH_v2"),
            cuMemcpyDtoD_v2: load_cuda_sym!(lib, "cuMemcpyDtoD_v2"),
            cuMemcpyHtoDAsync_v2: load_cuda_sym!(lib, "cuMemcpyHtoDAsync_v2"),
            cuMemcpyDtoHAsync_v2: load_cuda_sym!(lib, "cuMemcpyDtoHAsync_v2"),
            cuMemcpyDtoDAsync_v2: load_cuda_sym!(lib, "cuMemcpyDtoDAsync_v2"),
            cuMemcpy2DAsync_v2: load_cuda_sym!(lib, "cuMemcpy2DAsync_v2"),
            cuMemsetD8_v2: load_cuda_sym!(lib, "cuMemsetD8_v2"),
            cuMemsetD8Async: load_cuda_sym!(lib, "cuMemsetD8Async"),

            cuMemHostAlloc: load_cuda_sym!(lib, "cuMemHostAlloc"),
            cuMemFreeHost: load_cuda_sym!(lib, "cuMemFreeHost"),
            cuMemHostRegister_v2: load_cuda_sym!(lib, "cuMemHostRegister_v2"),
            cuMemHostUnregister: load_cuda_sym!(lib, "cuMemHostUnregister"),
            cuMemHostGetDevicePointer_v2: load_cuda_sym!(lib, "cuMemHostGetDevicePointer_v2"),

            cuMemGetAllocationGranularity: load_cuda_sym!(lib, "cuMemGetAllocationGranularity"),
            cuMemAddressReserve: load_cuda_sym!(lib, "cuMemAddressReserve"),
            cuMemAddressFree: load_cuda_sym!(lib, "cuMemAddressFree"),
            cuMemCreate: load_cuda_sym!(lib, "cuMemCreate"),
            cuMemRelease: load_cuda_sym!(lib, "cuMemRelease"),
            cuMemMap: load_cuda_sym!(lib, "cuMemMap"),
            cuMemUnmap: load_cuda_sym!(lib, "cuMemUnmap"),
            cuMemSetAccess: load_cuda_sym!(lib, "cuMemSetAccess"),

            cuStreamWriteValue64_v2: load_cuda_sym!(lib, "cuStreamWriteValue64_v2"),
            cuStreamWaitValue64_v2: load_cuda_sym!(lib, "cuStreamWaitValue64_v2"),
            cuStreamWriteValue32_v2: load_cuda_sym!(lib, "cuStreamWriteValue32_v2"),
            cuStreamWaitValue32_v2: load_cuda_sym!(lib, "cuStreamWaitValue32_v2"),

            cuStreamBeginCapture_v2: load_cuda_sym!(lib, "cuStreamBeginCapture_v2"),
            cuStreamEndCapture: load_cuda_sym!(lib, "cuStreamEndCapture"),
            cuStreamGetCaptureInfo_v2: load_cuda_sym!(lib, "cuStreamGetCaptureInfo_v2"),
            cuGraphInstantiateWithFlags: load_cuda_sym!(lib, "cuGraphInstantiateWithFlags"),
            cuGraphUpload: load_cuda_sym!(lib, "cuGraphUpload"),
            cuGraphLaunch: load_cuda_sym!(lib, "cuGraphLaunch"),
            cuGraphDestroy: load_cuda_sym!(lib, "cuGraphDestroy"),
            cuGraphExecDestroy: load_cuda_sym!(lib, "cuGraphExecDestroy"),
            cuGraphGetNodes: load_cuda_sym!(lib, "cuGraphGetNodes"),
            cuGraphNodeGetType: load_cuda_sym!(lib, "cuGraphNodeGetType"),
            cuGraphKernelNodeGetParams_v2: load_cuda_sym!(lib, "cuGraphKernelNodeGetParams_v2"),
            cuGraphExecKernelNodeSetParams_v2: load_cuda_sym!(lib, "cuGraphExecKernelNodeSetParams_v2"),

            cuModuleLoadData: load_cuda_sym!(lib, "cuModuleLoadData"),
            cuModuleUnload: load_cuda_sym!(lib, "cuModuleUnload"),
            cuModuleGetFunction: load_cuda_sym!(lib, "cuModuleGetFunction"),
            cuFuncGetParamInfo: load_cuda_sym!(lib, "cuFuncGetParamInfo"),
            // SAFETY: `cuFuncGetParamCount` signature matches CUDA 13.2+ Driver API headers.
            cuFuncGetParamCount: unsafe { lib.symbol_opt("cuFuncGetParamCount") },
            cuFuncGetAttribute: load_cuda_sym!(lib, "cuFuncGetAttribute"),
            cuFuncSetAttribute: load_cuda_sym!(lib, "cuFuncSetAttribute"),
            cuLaunchKernel: load_cuda_sym!(lib, "cuLaunchKernel"),
            _lib: lib,
        };

        // SAFETY: `cuInit(0)` is safe to invoke once after opening `libcuda.so.1`.
        let rc = unsafe { (drv.cuInit)(0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit(0) failed: {} ({rc})", drv.error_name(rc)));
        }
        Ok(drv)
    }

    pub fn error_name(&self, code: CUresult) -> String {
        let mut ptr: *const c_char = std::ptr::null();
        // SAFETY: `cuGetErrorName` writes a static NUL-terminated string pointer into `&mut ptr`.
        if unsafe { (self.cuGetErrorName)(code, &mut ptr) } == CUDA_SUCCESS && !ptr.is_null() {
            // SAFETY: Non-null pointer returned by `cuGetErrorName` is a static C string.
            unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
        } else {
            format!("CUDA_ERROR_{code}")
        }
    }

    pub fn check(&self, code: CUresult, op: &str) -> Result<(), MemError> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(MemError::CudaDriver { op: op.to_string(), code, message: self.error_name(code) })
        }
    }

    pub fn device_count(&self) -> Result<u32, MemError> {
        let mut count: c_int = 0;
        self.check(
            // SAFETY: `&mut count` is valid writable storage for `cuDeviceGetCount`.
            unsafe { (self.cuDeviceGetCount)(&mut count) },
            "cuDeviceGetCount",
        )?;
        u32::try_from(count).map_err(|_| MemError::InvalidArgument(format!("negative CUDA device count {count}")))
    }

    pub fn device_attribute(&self, dev: CUdevice, attr: c_int) -> Result<c_int, MemError> {
        let mut v: c_int = 0;
        self.check(
            // SAFETY: `&mut v` is valid writable storage for `cuDeviceGetAttribute`.
            unsafe { (self.cuDeviceGetAttribute)(&mut v, attr, dev) },
            "cuDeviceGetAttribute",
        )?;
        Ok(v)
    }

    /// Queries whether CUDA device `src_dev` can directly access memory on peer device `dst_dev`.
    pub fn can_access_peer(&self, src_dev: u32, dst_dev: u32) -> Result<bool, MemError> {
        let Some(f) = self.cuDeviceCanAccessPeer else {
            return Err(MemError::CudaDriver {
                op: "cuDeviceCanAccessPeer".to_string(),
                code: CUDA_ERROR_NOT_SUPPORTED,
                message: self.error_name(CUDA_ERROR_NOT_SUPPORTED),
            });
        };
        let count = self.device_count()?;
        if src_dev >= count {
            return Err(MemError::InvalidArgument(format!(
                "source CUDA device {src_dev} out of range (device_count={count})"
            )));
        }
        if dst_dev >= count {
            return Err(MemError::InvalidArgument(format!(
                "destination CUDA device {dst_dev} out of range (device_count={count})"
            )));
        }
        let src_ord = c_int::try_from(src_dev)
            .map_err(|_| MemError::InvalidArgument(format!("CUDA device ordinal {src_dev} exceeds c_int")))?;
        let dst_ord = c_int::try_from(dst_dev)
            .map_err(|_| MemError::InvalidArgument(format!("CUDA device ordinal {dst_dev} exceeds c_int")))?;
        let mut dev_src: CUdevice = 0;
        let mut dev_dst: CUdevice = 0;
        self.check(
            // SAFETY: `&mut dev_src` is valid writable storage for `cuDeviceGet`.
            unsafe { (self.cuDeviceGet)(&mut dev_src, src_ord) },
            "cuDeviceGet(src)",
        )?;
        self.check(
            // SAFETY: `&mut dev_dst` is valid writable storage for `cuDeviceGet`.
            unsafe { (self.cuDeviceGet)(&mut dev_dst, dst_ord) },
            "cuDeviceGet(dst)",
        )?;
        let mut can: c_int = 0;
        self.check(
            // SAFETY: `dev_src` and `dev_dst` are valid `CUdevice` handles and `&mut can` is writable.
            unsafe { f(&mut can, dev_src, dev_dst) },
            "cuDeviceCanAccessPeer",
        )?;
        Ok(can != 0)
    }

    /// Enables direct peer memory access from `src_ctx` to `dst_ctx` (idempotent).
    ///
    /// Returns `Ok(true)` when P2P access is active (including same-device or already-enabled),
    /// `Ok(false)` when the hardware topology does not support direct P2P between the two devices,
    /// and `Err` on unexpected driver failures. Restores the caller's thread CUDA context on return.
    pub fn enable_peer_access(&self, src_ctx: &CudaContext, dst_ctx: &CudaContext) -> Result<bool, MemError> {
        if src_ctx.device_ordinal() == dst_ctx.device_ordinal() {
            return Ok(true);
        }
        let Some(f) = self.cuCtxEnablePeerAccess else {
            return Ok(false);
        };
        if !self.can_access_peer(src_ctx.device_ordinal(), dst_ctx.device_ordinal())? {
            return Ok(false);
        }
        let _guard = src_ctx.make_current_guard()?;
        // SAFETY: `src_ctx` is current on this thread and `dst_ctx.raw_ctx()` is a live retained context.
        let rc = unsafe { f(dst_ctx.raw_ctx(), 0) };
        match rc {
            CUDA_SUCCESS | CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => Ok(true),
            CUDA_ERROR_PEER_ACCESS_UNSUPPORTED => Ok(false),
            other => {
                self.check(other, "cuCtxEnablePeerAccess")?;
                Ok(false)
            }
        }
    }

    /// Issues an asynchronous peer-to-peer (or driver-staged cross-device) copy of `bytes` from
    /// `(src_ctx, src_ptr)` to `(dst_ctx, dst_ptr)` on `stream`.
    ///
    /// # Safety
    /// `src_ptr` must be valid for `bytes` readable bytes in `src_ctx`, `dst_ptr` must be valid
    /// for `bytes` writable bytes in `dst_ctx`, and `stream` must be a valid `CUstream` (or null).
    pub unsafe fn memcpy_peer_async(
        &self,
        dst_ptr: CUdeviceptr,
        dst_ctx: &CudaContext,
        src_ptr: CUdeviceptr,
        src_ctx: &CudaContext,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), MemError> {
        if bytes == 0 {
            return Ok(());
        }
        let Some(f) = self.cuMemcpyPeerAsync else {
            return Err(MemError::CudaDriver {
                op: "cuMemcpyPeerAsync".to_string(),
                code: CUDA_ERROR_NOT_SUPPORTED,
                message: self.error_name(CUDA_ERROR_NOT_SUPPORTED),
            });
        };
        self.check(
            // SAFETY: Caller guarantees device pointers, byte length, and stream validity; both
            // `dst_ctx` and `src_ctx` hold live retained CUDA primary contexts.
            unsafe { f(dst_ptr, dst_ctx.raw_ctx(), src_ptr, src_ctx.raw_ctx(), bytes, stream) },
            "cuMemcpyPeerAsync",
        )
    }

    pub fn device_pci_bus_id(&self, dev: CUdevice) -> Result<String, MemError> {
        let mut buf = [0u8; 64];
        self.check(
            // SAFETY: `buf` has 64 writable bytes for `cuDeviceGetPCIBusId`.
            unsafe { (self.cuDeviceGetPCIBusId)(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev) },
            "cuDeviceGetPCIBusId",
        )?;
        let s = CStr::from_bytes_until_nul(&buf)
            .map_err(|e| MemError::InvalidArgument(format!("invalid PCI bus id string: {e}")))?
            .to_string_lossy()
            .to_ascii_lowercase();
        Ok(s)
    }

    pub fn device_name(&self, dev: CUdevice) -> Result<String, MemError> {
        let mut buf = [0u8; 256];
        self.check(
            // SAFETY: `buf` has 256 writable bytes for `cuDeviceGetName`.
            unsafe { (self.cuDeviceGetName)(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev) },
            "cuDeviceGetName",
        )?;
        let s = CStr::from_bytes_until_nul(&buf)
            .map_err(|e| MemError::InvalidArgument(format!("invalid device name: {e}")))?
            .to_string_lossy()
            .into_owned();
        Ok(s)
    }

    /// Queries all kernel parameter `(offset, size)` pairs via `cuFuncGetParamCount` +
    /// `cuFuncGetParamInfo` (avoiding out-of-bounds probe errors under `compute-sanitizer`).
    ///
    /// # Safety
    /// `func` must be a valid `CUfunction` handle belonging to a loaded CUDA module in the active context.
    pub unsafe fn func_param_info(&self, func: CUfunction) -> Result<Vec<(usize, usize)>, MemError> {
        if let Some(get_count) = self.cuFuncGetParamCount {
            let mut count = 0usize;
            // SAFETY: Caller guarantees `func` is a valid `CUfunction` and `&mut count` is writable.
            self.check(unsafe { get_count(func, &mut count) }, "cuFuncGetParamCount")?;
            let mut out = Vec::with_capacity(count);
            for idx in 0..count {
                let mut off = 0usize;
                let mut sz = 0usize;
                self.check(
                    // SAFETY: Caller guarantees `func` is valid and `idx < count`.
                    unsafe { (self.cuFuncGetParamInfo)(func, idx, &mut off, &mut sz) },
                    "cuFuncGetParamInfo",
                )?;
                out.push((off, sz));
            }
            return Ok(out);
        }
        let mut out = Vec::new();
        loop {
            let mut off = 0usize;
            let mut sz = 0usize;
            // SAFETY: Caller guarantees `func` is a valid `CUfunction`; driver returns `INVALID_VALUE` at end.
            let rc = unsafe { (self.cuFuncGetParamInfo)(func, out.len(), &mut off, &mut sz) };
            if rc == CUDA_ERROR_INVALID_VALUE {
                return Ok(out);
            }
            self.check(rc, "cuFuncGetParamInfo")?;
            out.push((off, sz));
        }
    }
}

/// Lightweight RAII guard binding a [`CudaContext`] to the calling thread and restoring
/// the previously current CUDA context on drop.
pub struct CudaContextGuard {
    driver: &'static CudaDriver,
    prev_ctx: CUcontext,
    changed: bool,
}

impl Drop for CudaContextGuard {
    fn drop(&mut self) {
        if self.changed {
            // SAFETY: `self.prev_ctx` was queried from `cuCtxGetCurrent` on this thread and
            // restoring it reverses our context switch cleanly.
            unsafe {
                let _ = (self.driver.cuCtxSetCurrent)(self.prev_ctx);
            }
        }
    }
}

/// RAII guard to a GPU device's retained CUDA primary context.
pub struct CudaContext {
    driver: &'static CudaDriver,
    device_ordinal: u32,
    device: CUdevice,
    ctx: CUcontext,
    pci_bus_id: String,
    numa_node: i32,
    is_integrated: bool,
    compute_capability: (i32, i32),
}

// SAFETY: CUDA primary contexts are thread-safe to retain/bind across threads via `cuCtxSetCurrent`.
unsafe impl Send for CudaContext {}
// SAFETY: Shared references to `CudaContext` only issue thread-safe CUDA Driver API calls.
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Retains the primary CUDA context for `device_ordinal` and binds it to the calling thread.
    /// Automatically releases the retained primary context if `cuCtxSetCurrent` fails.
    pub fn retain(device_ordinal: u32) -> Result<Self, MemError> {
        let driver = CudaDriver::load()?;
        let count = driver.device_count()?;
        if device_ordinal >= count {
            return Err(MemError::InvalidArgument(format!(
                "CUDA device {device_ordinal} out of range (device_count={count})"
            )));
        }
        let dev_idx = c_int::try_from(device_ordinal)
            .map_err(|_| MemError::InvalidArgument(format!("CUDA device ordinal {device_ordinal} exceeds c_int")))?;
        let mut device: CUdevice = 0;
        driver.check(
            // SAFETY: `driver` is initialized and `&mut device` is valid writable storage.
            unsafe { (driver.cuDeviceGet)(&mut device, dev_idx) },
            "cuDeviceGet",
        )?;

        let mut ctx: CUcontext = std::ptr::null_mut();
        driver.check(
            // SAFETY: `device` is a valid `CUdevice` handle from `cuDeviceGet`.
            unsafe { (driver.cuDevicePrimaryCtxRetain)(&mut ctx, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        // SAFETY: `ctx` was just retained by `cuDevicePrimaryCtxRetain`.
        if let Err(e) = driver.check(unsafe { (driver.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent") {
            // SAFETY: Balances the successful `cuDevicePrimaryCtxRetain` above on error.
            unsafe {
                let _ = (driver.cuDevicePrimaryCtxRelease_v2)(device);
            }
            return Err(e);
        }

        let pci_bus_id = driver.device_pci_bus_id(device).unwrap_or_default();
        let numa_node = if pci_bus_id.is_empty() { -1 } else { crate::os::detect_gpu_numa_node(&pci_bus_id) };
        let is_integrated = driver.device_attribute(device, CU_DEVICE_ATTRIBUTE_INTEGRATED).unwrap_or(0) != 0;
        let cc_major = driver.device_attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap_or(0);
        let cc_minor = driver.device_attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap_or(0);

        Ok(Self {
            driver,
            device_ordinal,
            device,
            ctx,
            pci_bus_id,
            numa_node,
            is_integrated,
            compute_capability: (cc_major, cc_minor),
        })
    }

    /// Retains the primary CUDA context for `device_index` wrapped in an `Arc`.
    pub fn new(device_index: i32) -> Result<Arc<Self>, MemError> {
        let ordinal = u32::try_from(device_index)
            .map_err(|_| MemError::InvalidArgument(format!("negative CUDA device index {device_index}")))?;
        Ok(Arc::new(Self::retain(ordinal)?))
    }

    pub fn driver(&self) -> &'static CudaDriver {
        self.driver
    }

    pub fn device_ordinal(&self) -> u32 {
        self.device_ordinal
    }

    pub fn device(&self) -> CUdevice {
        self.device
    }

    pub fn raw_ctx(&self) -> CUcontext {
        self.ctx
    }

    pub fn pci_bus_id(&self) -> &str {
        &self.pci_bus_id
    }

    /// Detected NUMA node of the GPU's PCIe Root Complex (`-1` if non-NUMA / unknown).
    pub fn numa_node(&self) -> i32 {
        self.numa_node
    }

    /// Returns `true` when this GPU is integrated with host memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED`).
    pub fn is_integrated(&self) -> bool {
        self.is_integrated
    }

    /// Returns `(major, minor)` CUDA compute capability (e.g. `(8, 9)` or `(12, 0)`).
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Returns the CUDA target architecture tag (e.g. `"sm_89"`, `"sm_120"`).
    pub fn arch_sm(&self) -> String {
        let (major, minor) = self.compute_capability;
        format!("sm_{major}{minor}")
    }

    /// Ensures this CUDA context is current on the calling OS thread.
    pub fn set_current(&self) -> Result<(), MemError> {
        self.driver.check(
            // SAFETY: `self.ctx` remains retained for the lifetime of `self`.
            unsafe { (self.driver.cuCtxSetCurrent)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }

    /// Alias of [`CudaContext::set_current`] ensuring this CUDA context is current on the calling OS thread.
    pub fn bind(&self) -> Result<(), MemError> {
        self.set_current()
    }

    /// Alias of [`CudaContext::set_current`] ensuring this CUDA context is current on the calling thread.
    pub fn bind_to_thread(&self) -> Result<(), MemError> {
        self.set_current()
    }

    /// Temporarily makes this CUDA context current on the calling thread and returns an RAII
    /// [`CudaContextGuard`] restoring the caller's prior context on drop.
    pub fn make_current_guard(&self) -> Result<CudaContextGuard, MemError> {
        let mut prev_ctx: CUcontext = std::ptr::null_mut();
        self.driver.check(
            // SAFETY: `&mut prev_ctx` is valid writable storage for `cuCtxGetCurrent`.
            unsafe { (self.driver.cuCtxGetCurrent)(&mut prev_ctx) },
            "cuCtxGetCurrent",
        )?;
        let changed = prev_ctx != self.ctx;
        if changed {
            self.set_current()?;
        }
        Ok(CudaContextGuard { driver: self.driver, prev_ctx, changed })
    }

    /// Queries whether this device can directly access peer GPU `peer_device`.
    pub fn can_access_peer(&self, peer_device: u32) -> Result<bool, MemError> {
        self.driver.can_access_peer(self.device_ordinal, peer_device)
    }

    /// Enables direct peer access from this context to `peer_ctx` (idempotent).
    pub fn enable_peer_access(&self, peer_ctx: &CudaContext) -> Result<bool, MemError> {
        self.driver.enable_peer_access(self, peer_ctx)
    }

    /// Issues an asynchronous peer copy from `(self, src_ptr)` to `(dst_ctx, dst_ptr)` on `stream`.
    ///
    /// # Safety
    /// Same safety contract as [`CudaDriver::memcpy_peer_async`].
    pub unsafe fn memcpy_peer_async(
        &self,
        dst_ptr: CUdeviceptr,
        dst_ctx: &CudaContext,
        src_ptr: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), MemError> {
        // SAFETY: Caller upholds all `CudaDriver::memcpy_peer_async` pointer and stream invariants.
        unsafe { self.driver.memcpy_peer_async(dst_ptr, dst_ctx, src_ptr, self, bytes, stream) }
    }

    pub fn device_attribute(&self, attr: c_int) -> Result<i32, MemError> {
        self.driver.device_attribute(self.device, attr)
    }

    pub fn device_name(&self) -> Result<String, MemError> {
        self.driver.device_name(self.device)
    }

    pub fn total_mem(&self) -> Result<u64, MemError> {
        let mut total: usize = 0;
        self.driver.check(
            // SAFETY: `self.device` is valid and `&mut total` is valid writable storage.
            unsafe { (self.driver.cuDeviceTotalMem_v2)(&mut total, self.device) },
            "cuDeviceTotalMem_v2",
        )?;
        Ok(total as u64)
    }

    pub fn mem_info(&self) -> Result<(u64, u64), MemError> {
        let _guard = self.make_current_guard()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.driver.check(
            // SAFETY: Context is bound above and `&mut free`/`&mut total` are valid writable storage.
            unsafe { (self.driver.cuMemGetInfo_v2)(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free as u64, total as u64))
    }

    pub fn synchronize(&self) -> Result<(), MemError> {
        let _guard = self.make_current_guard()?;
        self.driver.check(
            // SAFETY: Context is bound on the calling thread above.
            unsafe { (self.driver.cuCtxSynchronize)() },
            "cuCtxSynchronize",
        )
    }
}

impl std::fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaContext")
            .field("device_ordinal", &self.device_ordinal)
            .field("device", &self.device)
            .field("pci_bus_id", &self.pci_bus_id)
            .field("numa_node", &self.numa_node)
            .field("is_integrated", &self.is_integrated)
            .field("compute_capability", &self.compute_capability)
            .finish()
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: Balances the `cuDevicePrimaryCtxRetain` performed in `CudaContext::retain`.
        unsafe {
            let _ = (self.driver.cuDevicePrimaryCtxRelease_v2)(self.device);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_abi_struct_layouts_match_cuda12_13_lp64() {
        assert_eq!(std::mem::size_of::<CUDA_KERNEL_NODE_PARAMS>(), 72);
        assert_eq!(std::mem::size_of::<CUDA_MEMCPY2D>(), 128);
        assert_eq!(std::mem::offset_of!(CUDA_MEMCPY2D, srcHost), 24);
        assert_eq!(std::mem::offset_of!(CUDA_MEMCPY2D, srcDevice), 32);
        assert_eq!(std::mem::offset_of!(CUDA_MEMCPY2D, dstMemoryType), 72);
        assert_eq!(std::mem::offset_of!(CUDA_MEMCPY2D, dstHost), 80);
        assert_eq!(std::mem::offset_of!(CUDA_MEMCPY2D, WidthInBytes), 112);
        assert_eq!(std::mem::offset_of!(CUDA_MEMCPY2D, Height), 120);
        assert_eq!(std::mem::size_of::<CUmemLocation>(), 8);
        assert_eq!(std::mem::size_of::<CUmemAllocationProp>(), 32);
        assert_eq!(std::mem::size_of::<CUmemAccessDesc>(), 12);
    }
}
