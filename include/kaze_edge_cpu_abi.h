#ifndef KAZE_EDGE_CPU_ABI_H
#define KAZE_EDGE_CPU_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KAZE_EDGE_CPU_ABI_VERSION 1u

// Per-chunk work callback invoked by `parallel_for` and `parallel_steal`.
// Signature: task_fn(worker_idx, chunk_id, user_ctx).
typedef void (*kaze_cpu_task_fn_t)(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx);

// Resident physical-core thread-pool context passed to CPU kernels (zero-allocation, spin-wake).
typedef struct KazeCpuCtx {
    uint32_t abi_version;    // Must equal KAZE_EDGE_CPU_ABI_VERSION.
    uint32_t struct_size;    // sizeof(KazeCpuCtx) set by the runtime for forward extensibility.
    uint32_t num_workers;    // Active physical worker threads for this dispatch.
    uint32_t numa_node;      // NUMA node ID bound to this worker pool.
    uint32_t num_numa_nodes; // Total NUMA nodes participating when `numa_tp` is enabled.
    uint32_t flags;          // Reserved dispatch flags (0 in ABI v1).
    uint64_t step_id;        // Monotonic step counter (diagnostics only; never affect numerics).
    uint64_t watch_value;    // 64-bit doorbell payload that triggered this dispatch.
    void* pool_handle;       // Opaque runtime-owned thread-pool handle.
    // Optional cooperative cancellation flag (non-zero => abort early; may be NULL).
    const volatile uint32_t* cancel_flag;
    uint64_t reserved[2]; // Reserved for future ABI v1 extensions (zero-initialized).

    // Static contiguous work partitioning for uniform workloads.
    // Non-reentrant: nested calls from inside a running task_fn fall back to inline serial
    // execution on the calling worker thread (preventing pool barrier deadlock).
    void (*parallel_for)(void* pool_handle, uint32_t total_chunks, kaze_cpu_task_fn_t fn, void* user_ctx);

    // Lock-free atomic work stealing (`fetch_add(1)`) for skewed workloads such as routed MoE.
    // Non-reentrant: nested calls from inside a running task_fn fall back to inline serial
    // execution on the calling worker thread (preventing pool barrier deadlock).
    void (*parallel_steal)(void* pool_handle, uint32_t total_chunks, kaze_cpu_task_fn_t fn, void* user_ctx);

    // Returns a 64B-aligned per-worker L1/L2-hot scratch buffer (e.g. for activation quant or partial sums).
    void* (*thread_scratch)(void* pool_handle, uint32_t worker_idx, size_t* out_bytes);

    // Returns the OS NUMA node ID bound to `worker_idx` (useful when `numa_tp` spans multiple sockets).
    uint32_t (*worker_numa_node)(void* pool_handle, uint32_t worker_idx);

    // Static contiguous work partitioning restricted to worker threads pinned to `numa_node`.
    // Non-reentrant: nested calls from inside a running task_fn fall back to inline serial
    // execution on the calling worker thread (preventing pool barrier deadlock).
    void (*parallel_for_numa)(void* pool_handle, uint32_t numa_node, uint32_t total_chunks, kaze_cpu_task_fn_t fn,
                              void* user_ctx);
} KazeCpuCtx;

#if defined(__cplusplus)
static_assert(sizeof(KazeCpuCtx) == 112, "KazeCpuCtx ABI v1 size must be 112 bytes");
static_assert(offsetof(KazeCpuCtx, worker_numa_node) == 96, "KazeCpuCtx::worker_numa_node must sit at offset 96");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(KazeCpuCtx) == 112, "KazeCpuCtx ABI v1 size must be 112 bytes");
_Static_assert(offsetof(KazeCpuCtx, worker_numa_node) == 96, "KazeCpuCtx::worker_numa_node must sit at offset 96");
#endif

// Standard CPU kernel entry signature:
// - args_pack: read-only byte slice packed by the manifest `pack` layout (pointers, scalars, calib values).
//              Guaranteed to be at least 8-byte aligned by the runtime.
// - args_size: byte length of `args_pack` (equals manifest `pack.size`, or C-struct size when `pack` is omitted).
// - ctx:       runtime-owned resident thread-pool context (`ctx->struct_size >= sizeof(KazeCpuCtx)`).
// Returns 0 on success, non-zero on error.
typedef int32_t (*kaze_cpu_op_fn_t)(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx);

// MANDATORY symbol exported by every `cpu_cabi` `.so` module for fail-closed ABI version checking
// at load time. Modules missing this symbol or returning a value != KAZE_EDGE_CPU_ABI_VERSION are
// rejected at load time.
uint32_t kaze_edge_cpu_abi_version(void);

// OPTIONAL per-entry ABI verification symbol checked by `kaze-edge verify --check-abi` and at
// module load time: export `uint32_t <entry>__abi_args_size(void)` returning `sizeof(<ArgsStruct>)`
// so manifest `pack.size` mismatches are caught offline before execution.

#ifdef __cplusplus
}
#endif

#endif // KAZE_EDGE_CPU_ABI_H
