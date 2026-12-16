#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr int QK_K = 256;
static constexpr int BLOCK_Q4_K_BYTES = 144;
static constexpr int BLOCK_IQ3_S_BYTES = 110;
static constexpr uint32_t TTYPE_Q4_K = 12;
static constexpr uint32_t TTYPE_IQ3_S = 21;
static constexpr int MAX_EXPERTS_K = 16;

struct OxideExpertArgs {
    const uint8_t* ptrs[MAX_EXPERTS_K];
    float weights[MAX_EXPERTS_K];
};

__constant__ uint32_t d_iq3s_grid[512];

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot_row_q4_k_warp(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q4_K_BYTES;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * QK_K;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const float d1 = d * (float)sc1;
            const float min1 = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float min2 = dmin * (float)m2;

            const uint8_t q = qs[chunk * 32 + lane];
            const float w_lo = d1 * (float)(q & 0x0Fu) - min1;
            const float w_hi = d2 * (float)(q >> 4) - min2;

            sum = fmaf(w_lo, xb[chunk * 64 + lane], sum);
            sum = fmaf(w_hi, xb[chunk * 64 + 32 + lane], sum);
        }
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_iq3_s_warp(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int quad = lane >> 2;
    const int sub_shift = (lane & 3) * 8;
    const int sign_byte_off = lane >> 3;
    const uint8_t sign_mask = (uint8_t)(1u << (lane & 7));

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_IQ3_S_BYTES;
        const float d = load_f16_le(blk);
        if (d == 0.0f) continue;

        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;
        const float* xb = x + b * QK_K;

        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t sc_byte = scales[sb >> 1];
            const int sc = (sb & 1) == 0 ? (sc_byte & 0x0F) : (sc_byte >> 4);
            const float db = d * (float)(1 + 2 * sc);

            const uint8_t qh_byte = qh[sb];
            const uint32_t g_idx = (uint32_t)qs[sb * 8 + quad] | (((uint32_t)(qh_byte >> quad) & 1u) << 8);
            const uint32_t g = s_grid[g_idx];
            const float mag = (float)((g >> sub_shift) & 0xFFu);
            const float sgn = (signs[sb * 4 + sign_byte_off] & sign_mask) ? -1.0f : 1.0f;

            sum = fmaf(db * mag * sgn, xb[sb * 32 + lane], sum);
        }
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_dispatch(
    const uint8_t* __restrict__ row_ptr,
    uint32_t ttype,
    const float* __restrict__ x,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane
) {
    if (ttype == TTYPE_IQ3_S) {
        return dot_row_iq3_s_warp(row_ptr, x, s_grid, n_blocks, lane);
    }
    return dot_row_q4_k_warp(row_ptr, x, n_blocks, lane);
}

// Kernel 1: Fused Gate + Up + SiLU for all K active experts.
// Each block has 256 threads = 8 warps = 8 output rows of inter_dim.
// Collaboratively caches `x` AND `iq3s_grid[512]` in shared memory (eliminating
// __constant__ cache serialization across divergent warp grid lookups!).
// Grid: (ceil(inter_dim / 8), k)
__global__ void moe_gate_up_silu_kernel(
    OxideExpertArgs args,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    int hidden_dim,
    int inter_dim,
    uint32_t gate_ttype,
    uint32_t up_ttype,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t up_offset
) {
    __shared__ uint32_t s_grid[512];
    extern __shared__ float s_x[];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_grid[i] = d_iq3s_grid[i];
    }
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        s_x[i] = x[i];
    }
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    const int e = blockIdx.y;
    if (row >= inter_dim) return;

    const uint8_t* blob = args.ptrs[e];
    const int n_blocks = hidden_dim / QK_K;

    const float g_val = dot_row_dispatch(blob + (size_t)row * gate_row_bytes, gate_ttype, s_x, s_grid, n_blocks, lane);
    const float u_val = dot_row_dispatch(blob + up_offset + (size_t)row * up_row_bytes, up_ttype, s_x, s_grid, n_blocks, lane);

    if (lane == 0) {
        const float silu_g = g_val / (1.0f + expf(-g_val));
        act_out[(size_t)e * inter_dim + row] = silu_g * u_val;
    }
}

// Kernel 2: Fused Down projection + weighted reduction across all K experts.
// Each block has 256 threads = 8 warps = 8 output rows of hidden_dim.
// Collaboratively caches `act_in` AND `iq3s_grid[512]` in shared memory.
// Grid: (ceil(hidden_dim / 8), 1)
__global__ void moe_down_reduce_kernel(
    OxideExpertArgs args,
    const float* __restrict__ act_in,
    float* __restrict__ out,
    int k,
    int hidden_dim,
    int inter_dim,
    uint32_t down_ttype,
    size_t down_row_bytes,
    size_t down_offset
) {
    __shared__ uint32_t s_grid[512];
    extern __shared__ float s_act[];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_grid[i] = d_iq3s_grid[i];
    }
    const int total_act = k * inter_dim;
    for (int i = threadIdx.x; i < total_act; i += blockDim.x) {
        s_act[i] = act_in[i];
    }
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= hidden_dim) return;

    const int n_blocks = inter_dim / QK_K;
    float acc = 0.0f;

    for (int e = 0; e < k; ++e) {
        const uint8_t* down_row = args.ptrs[e] + down_offset + (size_t)row * down_row_bytes;
        const float* act_e = s_act + (size_t)e * inter_dim;
        const float d_val = dot_row_dispatch(down_row, down_ttype, act_e, s_grid, n_blocks, lane);
        if (lane == 0) {
            acc = fmaf(args.weights[e], d_val, acc);
        }
    }

    if (lane == 0) {
        out[row] = acc;
    }
}

struct OxideCudaMoeCtx {
    uint8_t* d_slab = nullptr;
    size_t slot_stride = 0;
    size_t num_slots = 0;

    float* d_x = nullptr;
    float* d_act = nullptr;
    float* d_out = nullptr;
    const uint8_t** d_ptrs = nullptr;
    float* d_weights = nullptr;

    // Pinned host staging buffers for zero-stall small copies (x, out, ptrs, weights)
    float* h_x = nullptr;
    float* h_out = nullptr;
    const uint8_t** h_ptrs = nullptr;
    float* h_weights = nullptr;

    size_t max_hidden = 0;
    size_t max_inter = 0;
    cudaStream_t stream = nullptr;
};

static size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

extern "C" {

OxideCudaMoeCtx* oxide_cuda_moe_create(
    const uint32_t* iq3s_grid_512,
    size_t num_slots,
    size_t max_expert_bytes,
    size_t max_hidden,
    size_t max_inter
) {
    if (!iq3s_grid_512 || num_slots == 0 || max_expert_bytes == 0 || max_hidden == 0 || max_inter == 0) {
        return nullptr;
    }
    if (cudaMemcpyToSymbol(d_iq3s_grid, iq3s_grid_512, 512 * sizeof(uint32_t)) != cudaSuccess) {
        return nullptr;
    }

    auto* ctx = new OxideCudaMoeCtx();
    ctx->slot_stride = align_up(max_expert_bytes, 256);
    ctx->num_slots = num_slots;
    ctx->max_hidden = max_hidden;
    ctx->max_inter = max_inter;

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }

    bool ok = true;
    ok = ok && (cudaMalloc(&ctx->d_slab, ctx->slot_stride * ctx->num_slots) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_x, max_hidden * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_act, MAX_EXPERTS_K * max_inter * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_out, max_hidden * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_ptrs, MAX_EXPERTS_K * sizeof(const uint8_t*)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_weights, MAX_EXPERTS_K * sizeof(float)) == cudaSuccess);

    ok = ok && (cudaHostAlloc(&ctx->h_x, max_hidden * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_out, max_hidden * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_ptrs, MAX_EXPERTS_K * sizeof(const uint8_t*), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_weights, MAX_EXPERTS_K * sizeof(float), cudaHostAllocDefault) == cudaSuccess);

    if (!ok) {
        if (ctx->d_slab) cudaFree(ctx->d_slab);
        if (ctx->d_x) cudaFree(ctx->d_x);
        if (ctx->d_act) cudaFree(ctx->d_act);
        if (ctx->d_out) cudaFree(ctx->d_out);
        if (ctx->d_ptrs) cudaFree(ctx->d_ptrs);
        if (ctx->d_weights) cudaFree(ctx->d_weights);
        if (ctx->h_x) cudaFreeHost(ctx->h_x);
        if (ctx->h_out) cudaFreeHost(ctx->h_out);
        if (ctx->h_ptrs) cudaFreeHost(ctx->h_ptrs);
        if (ctx->h_weights) cudaFreeHost(ctx->h_weights);
        if (ctx->stream) cudaStreamDestroy(ctx->stream);
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void oxide_cuda_moe_destroy(OxideCudaMoeCtx* ctx) {
    if (!ctx) return;
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream);
        cudaStreamDestroy(ctx->stream);
    }
    if (ctx->d_slab) cudaFree(ctx->d_slab);
    if (ctx->d_x) cudaFree(ctx->d_x);
    if (ctx->d_act) cudaFree(ctx->d_act);
    if (ctx->d_out) cudaFree(ctx->d_out);
    if (ctx->d_ptrs) cudaFree(ctx->d_ptrs);
    if (ctx->d_weights) cudaFree(ctx->d_weights);
    if (ctx->h_x) cudaFreeHost(ctx->h_x);
    if (ctx->h_out) cudaFreeHost(ctx->h_out);
    if (ctx->h_ptrs) cudaFreeHost(ctx->h_ptrs);
    if (ctx->h_weights) cudaFreeHost(ctx->h_weights);
    delete ctx;
}

bool oxide_cuda_moe_upload_slot(
    OxideCudaMoeCtx* ctx,
    size_t slot_idx,
    const uint8_t* host_data,
    size_t bytes
) {
    if (!ctx || !host_data || slot_idx >= ctx->num_slots || bytes > ctx->slot_stride) {
        return false;
    }
    uint8_t* dst = ctx->d_slab + slot_idx * ctx->slot_stride;
    return cudaMemcpyAsync(dst, host_data, bytes, cudaMemcpyHostToDevice, ctx->stream) == cudaSuccess;
}

bool oxide_cuda_moe_launch_async(
    OxideCudaMoeCtx* ctx,
    const uint32_t* slot_indices,
    const float* weights,
    int k,
    const float* x_host,
    int hidden_dim,
    int inter_dim,
    uint32_t gate_ttype,
    uint32_t up_ttype,
    uint32_t down_ttype,
    size_t gate_len,
    size_t up_len
) {
    if (!ctx || k <= 0 || k > MAX_EXPERTS_K || (size_t)hidden_dim > ctx->max_hidden || (size_t)inter_dim > ctx->max_inter) {
        return false;
    }
    OxideExpertArgs args{};
    for (int e = 0; e < k; ++e) {
        if (slot_indices[e] >= ctx->num_slots) return false;
        args.ptrs[e] = ctx->d_slab + (size_t)slot_indices[e] * ctx->slot_stride;
        args.weights[e] = weights[e];
    }
    memcpy(ctx->h_x, x_host, (size_t)hidden_dim * sizeof(float));

    if (cudaMemcpyAsync(ctx->d_x, ctx->h_x, (size_t)hidden_dim * sizeof(float), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return false;

    const size_t gate_row_bytes = (size_t)(hidden_dim / QK_K) * (gate_ttype == TTYPE_IQ3_S ? BLOCK_IQ3_S_BYTES : BLOCK_Q4_K_BYTES);
    const size_t up_row_bytes = (size_t)(hidden_dim / QK_K) * (up_ttype == TTYPE_IQ3_S ? BLOCK_IQ3_S_BYTES : BLOCK_Q4_K_BYTES);
    const size_t down_row_bytes = (size_t)(inter_dim / QK_K) * (down_ttype == TTYPE_IQ3_S ? BLOCK_IQ3_S_BYTES : BLOCK_Q4_K_BYTES);

    dim3 grid1((inter_dim + 7) / 8, k, 1);
    const size_t smem1 = (size_t)hidden_dim * sizeof(float);
    moe_gate_up_silu_kernel<<<grid1, 256, smem1, ctx->stream>>>(
        args,
        ctx->d_x,
        ctx->d_act,
        hidden_dim,
        inter_dim,
        gate_ttype,
        up_ttype,
        gate_row_bytes,
        up_row_bytes,
        gate_len
    );

    dim3 grid2((hidden_dim + 7) / 8, 1, 1);
    const size_t smem2 = (size_t)k * (size_t)inter_dim * sizeof(float);
    moe_down_reduce_kernel<<<grid2, 256, smem2, ctx->stream>>>(
        args,
        ctx->d_act,
        ctx->d_out,
        k,
        hidden_dim,
        inter_dim,
        down_ttype,
        down_row_bytes,
        gate_len + up_len
    );

    if (cudaMemcpyAsync(ctx->h_out, ctx->d_out, (size_t)hidden_dim * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return false;
    return true;
}

bool oxide_cuda_moe_finish(
    OxideCudaMoeCtx* ctx,
    float* out_host,
    int hidden_dim,
    bool accumulate
) {
    if (!ctx || !out_host || (size_t)hidden_dim > ctx->max_hidden) {
        return false;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return false;
    if (accumulate) {
        for (int i = 0; i < hidden_dim; ++i) {
            out_host[i] += ctx->h_out[i];
        }
    } else {
        memcpy(out_host, ctx->h_out, (size_t)hidden_dim * sizeof(float));
    }
    return true;
}

bool oxide_cuda_moe_forward(
    OxideCudaMoeCtx* ctx,
    const uint32_t* slot_indices,
    const float* weights,
    int k,
    const float* x_host,
    float* out_host,
    int hidden_dim,
    int inter_dim,
    uint32_t gate_ttype,
    uint32_t up_ttype,
    uint32_t down_ttype,
    size_t gate_len,
    size_t up_len
) {
    if (!oxide_cuda_moe_launch_async(
            ctx, slot_indices, weights, k, x_host, hidden_dim, inter_dim,
            gate_ttype, up_ttype, down_ttype, gate_len, up_len)) {
        return false;
    }
    return oxide_cuda_moe_finish(ctx, out_host, hidden_dim, false);
}

} // extern "C"
