#include <stdint.h>

extern "C" {

// Packed launch struct for `embed_step` (tests `update_node` via `max_ctx` + `state_capacity`).
struct EmbedArgs {
    const int64_t* token_ids;
    const int32_t* position;
    const uint64_t* expert_cap;
    uint64_t* expert_cache;
    float* x_buf;
    uint32_t dim;
    uint32_t max_ctx;
};

__global__ void init_ram_weights(float* ram_w, uint32_t num_layers, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_layers * dim;
    if (idx < total) {
        uint32_t layer = idx / dim;
        uint32_t col = idx % dim;
        ram_w[idx] = (float)(layer + 1) * 0.5f + (float)(col % 7) * 0.125f;
    }
}

__global__ void embed_step(EmbedArgs a) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        // Verify VMM state base pointer & live state_capacity buffer are readable/writable.
        a.expert_cache[0] = a.expert_cap[0];
    }
    if (idx < a.dim) {
        int64_t tok = a.token_ids[0];
        int32_t pos = a.position[0];
        a.x_buf[idx] = (float)(tok + (int64_t)pos) * 0.01f + (float)idx * 0.001f + (float)a.max_ctx * 0.0001f;
    }
}

// Packed launch struct for `publish_layer` (1-block GPU->CPU doorbell publisher).
struct PublishArgs {
    const float* x_buf;
    float* gpu_out;
    float* mb_io_x;
    uint64_t* mb_done;
    uint64_t* mb_ready;
    uint32_t layer;
    uint32_t dim;
    uint32_t frac_q16;
    uint32_t _pad;
};

__global__ void publish_layer(PublishArgs a) {
    // Runs as a single block so __syncthreads() guarantees all payload writes complete
    // before __threadfence_system() + doorbell write!
    float gpu_scale = 1.0f + 0.25f * (float)(a.layer + 1);
    for (uint32_t i = threadIdx.x; i < a.dim; i += blockDim.x) {
        float v = a.x_buf[i];
        a.gpu_out[i] = v * gpu_scale;
        a.mb_io_x[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Reset completion flag BEFORE publishing doorbell, with system-scope memory fence.
        *((volatile uint64_t*)a.mb_done) = 0ULL;
        __threadfence_system();
        if (a.dim == 0) {
            // Empty-work bypass path (`bypass_signals: ["mb.done"]`).
            *((volatile uint64_t*)a.mb_done) = 1ULL;
        } else {
            // Encode (layer + 1) in high 32 bits so layer 0 is strictly non-zero!
            uint64_t payload = (((uint64_t)(a.layer + 1)) << 32) | (uint64_t)a.dim;
            *((volatile uint64_t*)a.mb_ready) = payload;
        }
    }
}

// Runs concurrently on side lane 1!
__global__ void shared_branch(const float* x_buf, float* shared_out, uint32_t layer, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) {
        shared_out[idx] = x_buf[idx] * 0.5f + (float)(layer + 1);
    }
}

// Combines GPU + CPU (`mb_io_y`) + Lane-1 shared branch into `x_buf`.
__global__ void combine_layer(const float* gpu_out, const float* mb_io_y, const float* shared_out, float* x_out,
                              uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) {
        x_out[idx] = gpu_out[idx] + mb_io_y[idx] + shared_out[idx];
    }
}

__global__ void copy_output(const float* x_buf, float* out_y, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) {
        out_y[idx] = x_buf[idx];
    }
}

} // extern "C"
