# CPU Kernel C-ABI Contract

[`include/kaze_edge_cpu_abi.h`](../include/kaze_edge_cpu_abi.h) is the **C-ABI contract** for CPU kernels. Every `target: "cpu_cabi"` `.so` module compiled by a model repository links against this single C11/C++17 header — zero Python, zero `DLTensor` allocation, and zero per-module thread pools.

---

## 1. Entry Point Signature & `KazeCpuCtx` Layout

```c
#define KAZE_EDGE_CPU_ABI_VERSION 1u

typedef void (*kaze_cpu_task_fn_t)(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx);

typedef struct KazeCpuCtx {
    uint32_t abi_version;    // Must equal KAZE_EDGE_CPU_ABI_VERSION (1u).
    uint32_t struct_size;    // sizeof(KazeCpuCtx) (112 bytes on LP64, forward-extensible).
    uint32_t num_workers;    // Active physical worker threads for this dispatch.
    uint32_t numa_node;      // NUMA node ID bound to this worker pool.
    uint32_t num_numa_nodes; // Total NUMA nodes participating when `numa_tp` is enabled.
    uint32_t flags;          // Reserved dispatch flags (0 in ABI v1).
    uint64_t step_id;        // Monotonic step counter (diagnostics only; never affect numerics).
    uint64_t watch_value;    // 64-bit doorbell payload that triggered this dispatch.
    void* pool_handle;       // Opaque runtime-owned thread-pool handle.
    const volatile uint32_t* cancel_flag; // Optional cooperative cancel flag (non-zero => abort; may be NULL).
    uint64_t reserved[2];    // Reserved for future ABI v1 extensions (zero-initialized).

    void (*parallel_for)(void* pool_handle, uint32_t total_chunks, kaze_cpu_task_fn_t fn, void* user_ctx);
    void (*parallel_steal)(void* pool_handle, uint32_t total_chunks, kaze_cpu_task_fn_t fn, void* user_ctx);
    void* (*thread_scratch)(void* pool_handle, uint32_t worker_idx, size_t* out_bytes);
    uint32_t (*worker_numa_node)(void* pool_handle, uint32_t worker_idx);
    void (*parallel_for_numa)(void* pool_handle, uint32_t numa_node, uint32_t total_chunks, kaze_cpu_task_fn_t fn,
                              void* user_ctx);
} KazeCpuCtx;

typedef int32_t (*kaze_cpu_op_fn_t)(const uint8_t* args_pack,
                                    uint32_t args_size,
                                    const KazeCpuCtx* ctx);

uint32_t kaze_edge_cpu_abi_version(void);
```

- **`args_pack` / `args_size`**: Read-only byte slice packed using the same manifest `bytes<n>` + `pack` layout rules as GPU `.cubin` kernels (host pointers, scalars, `calib` constants, and the triggering `watch_value`). Guaranteed to be **at least 8-byte aligned** by the runtime (`AlignedPackBuf`), with `args_size` equal to the manifest `pack.size` (or C-struct size when `pack` is omitted).
- **`ctx`**: Runtime-owned resident physical-core thread-pool context (`sizeof(KazeCpuCtx) == 112` on LP64, zero implicit padding, `offsetof(KazeCpuCtx, worker_numa_node) == 96`, enforced by C11 `_Static_assert` and C++17 `static_assert`). `KAZE_EDGE_CPU_ABI_VERSION` remains `1u` and extends forward cleanly via `struct_size`: kernels must check `ctx->abi_version == KAZE_EDGE_CPU_ABI_VERSION` and `ctx->struct_size >= sizeof(KazeCpuCtx)` (older 96-byte ABI v1 binaries remain binary-compatible because `112 >= 96`). Kernels may poll `ctx->cancel_flag` (when non-`NULL`; `NULL` for `cpu` workers while `cancelable: true` is restricted to `nvme` workers) for cooperative early abort.
- **Return value**: `0` on success, non-zero error code on failure.
- **Mandatory version symbol**: `uint32_t kaze_edge_cpu_abi_version(void);` is declared in `include/kaze_edge_cpu_abi.h` under `extern "C"` and **must** be exported by every `cpu_cabi` `.so` module returning `KAZE_EDGE_CPU_ABI_VERSION`. `kaze-edge-exec` (and offline `kaze-edge verify --kernels`) rejects any module missing this symbol or returning a mismatched version fail-closed at `dlopen` time.

---

## 2. Resident Thread Pool, Scratch & NUMA Callbacks

`KazeCpuCtx` exposes five zero-allocation runtime primitives:

1. **`parallel_for(pool_handle, total_chunks, fn, user_ctx)`**: Static contiguous work partitioning for uniform workloads.
2. **`parallel_steal(pool_handle, total_chunks, fn, user_ctx)`**: Lock-free atomic dynamic work stealing (`fetch_add(1)`). Eliminates straggler latency on skewed workloads such as routed MoE (e.g., a merged Gate+Up pass followed by a merged Down pass requires only 2 thread barriers per layer).
3. **`thread_scratch(pool_handle, worker_idx, &out_bytes)`**: Per-worker 64B-aligned L1/L2-hot scratch memory for activation quantization or partial-sum accumulation. Sized declaratively by `WorkerSpec::scratch_bytes` (`4096 B` to `64 MiB`; defaults to `256 KiB` when omitted).
4. **`worker_numa_node(pool_handle, worker_idx)`**: Returns the OS NUMA node ID pinned to `worker_idx`, allowing multi-socket `numa_tp` kernels to route work onto socket-local memory without querying OS syscalls.
5. **`parallel_for_numa(pool_handle, numa_node, total_chunks, fn, user_ctx)`**: Static contiguous work partitioning restricted strictly to worker threads pinned to `numa_node` (falling back cleanly to the pool when no dedicated workers exist on `numa_node`).

> **Non-reentrancy guarantee**: `parallel_for`, `parallel_steal`, and `parallel_for_numa` are **not re-entrant**. Calling any of them recursively from inside an active task callback `fn` never deadlocks the pool barrier: the runtime detects re-entry via a thread-local guard and executes the inner chunks inline serially on the calling worker thread.

---

## 3. Rules for Model-Repo CPU Kernels

1. **Single-Copy Weights**: Read GPU-native weights directly from `host_pinned` (`ram_pool`) using SIMD (AVX2 / AVX-VNNI / AVX-512 / NEON). Never allocate duplicate repacked copies in DRAM.
2. **Never Spawn Threads**: Always dispatch through `ctx->parallel_for`, `ctx->parallel_steal`, or `ctx->parallel_for_numa`. `kaze-edge-exec` pins worker threads to the GPU-local NUMA node (or `numa_tp` sockets), excludes auxiliary DMA/NVMe reactor cores to avoid contention, and manages spin-to-sleep parking via `spin_budget`.
3. **Deterministic Numerics**: Use `ctx->step_id` only for diagnostics or counters; never introduce scheduling-order nondeterminism into floating-point reductions.
4. **C/C++ Hygiene**: Model-repo `.c`/`.cpp` sources should pass `clang-format`, `clang-tidy` ([`.clang-tidy`](../.clang-tidy)), and compile cleanly with `-Wall -Wextra -Werror`.
