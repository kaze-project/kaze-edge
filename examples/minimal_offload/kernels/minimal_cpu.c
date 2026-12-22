#include "kaze_edge_cpu_abi.h"
#include <stddef.h>
#include <stdint.h>

typedef struct MinimalCpuArgs {
    const float* ram_w;
    const float* io_x;
    float* io_y;
    uint64_t watch_value;
    uint32_t frac_q16;
    uint32_t _pad;
} MinimalCpuArgs;

typedef struct StealCtx {
    const float* w_row;
    const float* io_x;
    float* io_y;
    uint32_t layer;
    uint32_t dim;
    uint32_t chunk_elems;
    const KazeCpuCtx* cpu_ctx;
} StealCtx;

static void minimal_steal_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    const StealCtx* s = (const StealCtx*)user_ctx;
    uint32_t start = chunk_id * s->chunk_elems;
    uint32_t end = start + s->chunk_elems;
    if (end > s->dim) {
        end = s->dim;
    }

    // Exercise 64B-aligned per-thread scratch buffer from KazeCpuCtx.
    size_t scratch_bytes = 0;
    float* scratch = (float*)s->cpu_ctx->thread_scratch(s->cpu_ctx->pool_handle, worker_idx, &scratch_bytes);
    uint32_t count = end - start;
    float bias = (float)(s->layer + 1) * 0.25f;

    if (scratch != NULL && (((uintptr_t)scratch & 63u) == 0u) && scratch_bytes >= (size_t)count * sizeof(float)) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t col = start + i;
            scratch[i] = s->io_x[col] * s->w_row[col] + bias;
        }
        for (uint32_t i = 0; i < count; ++i) {
            s->io_y[start + i] = scratch[i];
        }
    } else {
        for (uint32_t col = start; col < end; ++col) {
            s->io_y[col] = s->io_x[col] * s->w_row[col] + bias;
        }
    }
}

uint32_t kaze_edge_cpu_abi_version(void) {
    return KAZE_EDGE_CPU_ABI_VERSION;
}

uint32_t kaze_cpu_minimal_op__abi_args_size(void) {
    return (uint32_t)sizeof(MinimalCpuArgs);
}

int32_t kaze_cpu_minimal_op(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx) {
    if (args_pack == NULL || ctx == NULL) {
        return -1;
    }
    if (ctx->abi_version != KAZE_EDGE_CPU_ABI_VERSION || ctx->struct_size < sizeof(KazeCpuCtx)) {
        return -2;
    }
    if (args_size < sizeof(MinimalCpuArgs)) {
        return -3;
    }
    const MinimalCpuArgs* a = (const MinimalCpuArgs*)args_pack;
    if (a->watch_value != ctx->watch_value) {
        return -4;
    }

    uint32_t layer_plus_1 = (uint32_t)(ctx->watch_value >> 32);
    uint32_t dim = (uint32_t)(ctx->watch_value & 0xFFFFFFFFu);
    if (layer_plus_1 == 0 || dim == 0) {
        return -5;
    }
    uint32_t layer = layer_plus_1 - 1;
    uint32_t chunk_elems = 32;
    uint32_t total_chunks = (dim + chunk_elems - 1) / chunk_elems;

    StealCtx s;
    s.w_row = a->ram_w + (size_t)layer * (size_t)dim;
    s.io_x = a->io_x;
    s.io_y = a->io_y;
    s.layer = layer;
    s.dim = dim;
    s.chunk_elems = chunk_elems;
    s.cpu_ctx = ctx;

    ctx->parallel_steal(ctx->pool_handle, total_chunks, minimal_steal_task, &s);
    return 0;
}
