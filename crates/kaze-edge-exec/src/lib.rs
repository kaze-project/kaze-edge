//! Pure-Rust heterogeneous execution engine for `kaze-edge`:
//! - Unified dynamic (`DynLib`) CUDA Driver API (`_v2` MemOps, Graphs, VMM, `cuFuncGetParamInfo`)
//!   re-exported from `kaze-edge-mem`, plus `libcublasLt` (`extern:cublaslt_bf16_tn*`,
//!   `extern:cublaslt_fp8_tn*`).
//! - SHA-256 verified `.cubin` and `cpu_cabi` `.so` module loader.
//! - Resident NUMA-pinned CPU worker reactor implementing `KazeCpuCtx` (`include/kaze_edge_cpu_abi.h`).
//! - Single-Graph CUDA Graph capture/replay with multi-lane events, `update_node` partial
//!   parameter updates, zero `cudaLaunchHostFunc`, and the 5-step execution lifecycle.
//! - Hardware calibrator (`calibrate_machine`) generating `machine.toml`.

pub mod calibrate;
pub mod cpu_worker;
pub mod cublaslt;
pub mod dma_worker;
pub mod engine;
pub mod memory;
pub mod module;
pub mod nvme_worker;

pub use calibrate::calibrate_machine;
pub use cpu_worker::{AlignedPackBuf, KazeCpuCtx, KazeCpuOpFn, KazeCpuTaskFn, KAZE_EDGE_CPU_ABI_VERSION};
pub use dma_worker::{DmaEndpoint, DmaWorkerConfig, DmaWorkerOp, DmaWorkerReactor};
pub use engine::{Engine, EngineOptions, ExecStats, StepTelemetry, MAX_STEP_LATENCIES_HISTORY};
pub use kaze_edge_manifest::{sha256_file, sha256_hex, Sha256};
pub use kaze_edge_mem::cuda_driver;
pub use kaze_edge_mem::{
    CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUmodule, CUresult,
    CUstream, CudaContext, CudaDriver, CUDA_KERNEL_NODE_PARAMS, CUDA_MEMCPY2D, CUDA_SUCCESS,
};
pub use memory::{
    BufferAddr, ExecMemory, NvmeGatherStats, SharedExec, SharedExecMemory, SharedMemoryManager, StateRegion,
    TierBytesBreakdown,
};
pub use module::ModuleRegistry;
pub use nvme_worker::{NvmeWorkerConfig, NvmeWorkerReactor};

use kaze_edge_mem::MemError;
use thiserror::Error;

/// Errors returned during lowering, module loading, graph capture, calibration, or execution.
#[derive(Debug, Error)]
pub enum ExecError {
    #[error("memory error: {0}")]
    Mem(#[from] MemError),
    #[error("CUDA Driver error: {0}")]
    Cuda(String),
    #[error("cuBLASLt error: {0}")]
    CublasLt(String),
    #[error("module loading error: {0}")]
    Module(String),
    #[error(
        "ABI parameter mismatch in op `{op}` ({module}::{entry}): manifest expects {expected:?}, cubin has {actual:?}"
    )]
    AbiMismatch { op: String, module: String, entry: String, expected: Vec<usize>, actual: Vec<usize> },
    #[error("worker reactor error: {0}")]
    Worker(String),
    #[error("CUDA Graph capture error: {0}")]
    GraphCapture(String),
    #[error("invalid argument or manifest lowering error: {0}")]
    InvalidArg(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("unsupported execution operation: {0}")]
    Unsupported(String),
}
