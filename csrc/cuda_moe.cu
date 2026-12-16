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
static constexpr int MAX_BATCH_T = 16;
static constexpr int MAX_UNIQUE_E = 128;
static constexpr int MAX_BATCH_PAIRS = MAX_BATCH_T * MAX_EXPERTS_K;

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

// Compact Q8_1 block for 32 activations (40 bytes vs 128 bytes FP32 -> 3.2x smaller smem!)
struct alignas(4) BlockQ8_1 {
    int32_t qs[8]; // 32 packed int8_t values for hardware __dp4a
    float d;       // scale = max(|x|) / 127.0
    float s;       // d * sum(qs[0..31]) for Q4_K min-term
};

// Collaboratively quantize `n_elems` FP32 values into `n_elems / 32` BlockQ8_1 blocks in smem.
// Assumes blockDim.x is a multiple of 32 (256 = 8 warps).
__device__ __forceinline__ void quantize_f32_to_q8_1_smem(
    const float* __restrict__ src,
    BlockQ8_1* __restrict__ dst,
    int n_elems
) {
    const int n_groups = n_elems >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int g = warp_id; g < n_groups; g += n_warps) {
        const float v = src[(g << 5) + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;

        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        }

        // Pack 4 consecutive lanes into 1 int32_t via warp shuffles
        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3) == 0) {
            dst[g].qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0) {
            dst[g].d = d;
            dst[g].s = d * (float)sum_q;
        }
    }
}

__device__ __forceinline__ float dot_row_q4_k_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int chunk = lane >> 3; // 0..3 (4 chunks of 64 weights handled in parallel!)
    const int quad = lane & 7;   // 0..7 (4 bytes = 4 lo + 4 hi nibbles)

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q4_K_BYTES;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;

        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);

        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qs + chunk * 32 + quad * 4);
        const int32_t w_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
        const int32_t w_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);

        const BlockQ8_1& g_lo = x_q8[b * 8 + chunk * 2];
        const BlockQ8_1& g_hi = x_q8[b * 8 + chunk * 2 + 1];

        const int32_t dot_lo = __dp4a(w_lo, g_lo.qs[quad], 0);
        const int32_t dot_hi = __dp4a(w_hi, g_hi.qs[quad], 0);

        sum = fmaf(d * (float)sc1 * g_lo.d, (float)dot_lo, sum);
        sum = fmaf(d * (float)sc2 * g_hi.d, (float)dot_hi, sum);
        if (quad == 0) {
            sum = fmaf(-dmin * (float)m1, g_lo.s, sum);
            sum = fmaf(-dmin * (float)m2, g_hi.s, sum);
        }
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_iq3_s_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int sb_lo = lane >> 3; // 0..3
    const int quad = lane & 7;   // 0..7
    const int sign_off = quad >> 1;
    const int sign_shift = (quad & 1) << 2;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_IQ3_S_BYTES;
        const float d = load_f16_le(blk);
        if (d == 0.0f) continue;

        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int sb = half * 4 + sb_lo;
            const uint8_t sc_byte = scales[sb >> 1];
            const int sc = (sb & 1) == 0 ? (sc_byte & 0x0F) : (sc_byte >> 4);
            const float db = d * (float)(1 + 2 * sc);

            const uint32_t g_idx = (uint32_t)qs[sb * 8 + quad]
                                 | (((uint32_t)(qh[sb] >> quad) & 1u) << 8);
            const uint32_t mag4 = s_grid[g_idx];
            const uint8_t s4 = (signs[sb * 4 + sign_off] >> sign_shift) & 0x0Fu;

            // Pure-register SWAR branchless 4-byte two's complement negation (ZERO __constant__ serialization!)
            const uint32_t add_mask = ((uint32_t)s4 * 0x00204081u) & 0x01010101u;
            const uint32_t xor_mask = add_mask * 0xFFu;
            const int32_t w4 = (int32_t)((mag4 ^ xor_mask) + add_mask);

            const BlockQ8_1& g = x_q8[b * 8 + sb];
            const int32_t dot = __dp4a(w4, g.qs[quad], 0);
            sum = fmaf(db * g.d, (float)dot, sum);
        }
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_q8_1_dispatch(
    const uint8_t* __restrict__ row_ptr,
    uint32_t ttype,
    const BlockQ8_1* __restrict__ x_q8,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane
) {
    if (ttype == TTYPE_IQ3_S) {
        return dot_row_iq3_s_q8_1_dp4a(row_ptr, x_q8, s_grid, n_blocks, lane);
    }
    return dot_row_q4_k_q8_1_dp4a(row_ptr, x_q8, n_blocks, lane);
}

struct OxideExpertArgs {
    const uint8_t* ptrs[MAX_EXPERTS_K];
    float weights[MAX_EXPERTS_K];
};

struct OxideBatchMeta {
    const uint8_t* u_ptrs[MAX_UNIQUE_E];
    uint16_t u_tok_mask[MAX_UNIQUE_E];
    uint16_t u_pair_off[MAX_UNIQUE_E];
    float pair_weights[MAX_BATCH_PAIRS];
    uint8_t pair_toks[MAX_BATCH_PAIRS];
};

// Tiny dedicated kernel: quantize `n_elems` FP32 activations into `n_elems / 32` BlockQ8_1
// ONCE per layer (instead of redundantly inside all 256+ thread blocks!).
__global__ void quantize_f32_to_q8_1_kernel(
    const float* __restrict__ src,
    BlockQ8_1* __restrict__ dst,
    int n_elems
) {
    const int n_groups = n_elems >> 5;
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;

    const float v = src[(g << 5) + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }

    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
    if ((lane & 3) == 0) {
        dst[g].qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst[g].d = d;
        dst[g].s = d * (float)sum_q;
    }
}

static inline void quantize_f32_to_q8_1_host(const float* src, BlockQ8_1* dst, int n_elems) {
    const int n_groups = n_elems >> 5;
    for (int g = 0; g < n_groups; ++g) {
        const float* x = src + (g << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = x[i] < 0.0f ? -x[i] : x[i];
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
        int8_t q[32];
        for (int i = 0; i < 32; ++i) {
            int qi = (int)lrintf(x[i] * inv_d);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[i] = (int8_t)qi;
            sum_q += qi;
        }
        memcpy(dst[g].qs, q, 32);
        dst[g].d = d;
        dst[g].s = d * (float)sum_q;
    }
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

// Kernel 1: Fused Gate + Up + SiLU for all K active experts using smem Q8_1 + Ada __dp4a.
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
    extern __shared__ BlockQ8_1 s_x_q8[];
    if (gate_ttype == TTYPE_IQ3_S || up_ttype == TTYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid[i] = d_iq3s_grid[i];
        }
    }
    quantize_f32_to_q8_1_smem(x, s_x_q8, hidden_dim);
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    const int e = blockIdx.y;
    if (row >= inter_dim) return;

    const uint8_t* blob = args.ptrs[e];
    const int n_blocks = hidden_dim / QK_K;

    const float g_val = dot_row_q8_1_dispatch(blob + (size_t)row * gate_row_bytes, gate_ttype, s_x_q8, s_grid, n_blocks, lane);
    const float u_val = dot_row_q8_1_dispatch(blob + up_offset + (size_t)row * up_row_bytes, up_ttype, s_x_q8, s_grid, n_blocks, lane);

    if (lane == 0) {
        const float silu_g = g_val / (1.0f + expf(-g_val));
        act_out[(size_t)e * inter_dim + row] = silu_g * u_val;
    }
}

// Kernel 2: Fused Down projection + weighted reduction using smem Q8_1 + Ada __dp4a.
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
    extern __shared__ BlockQ8_1 s_act_q8[];
    if (down_ttype == TTYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid[i] = d_iq3s_grid[i];
        }
    }
    quantize_f32_to_q8_1_smem(act_in, s_act_q8, k * inter_dim);
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= hidden_dim) return;

    const int n_blocks = inter_dim / QK_K;
    const int groups_per_expert = inter_dim >> 5;
    float acc = 0.0f;

    for (int e = 0; e < k; ++e) {
        const uint8_t* down_row = args.ptrs[e] + down_offset + (size_t)row * down_row_bytes;
        const BlockQ8_1* act_e = s_act_q8 + (size_t)e * groups_per_expert;
        const float d_val = dot_row_q8_1_dispatch(down_row, down_ttype, act_e, s_grid, n_blocks, lane);
        if (lane == 0) {
            acc = fmaf(args.weights[e], d_val, acc);
        }
    }

    if (lane == 0) {
        out[row] = acc;
    }
}

__device__ __forceinline__ void dot_row_q4_k_warp_4way(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    int m,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q4_K_BYTES;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const int b_off = b * QK_K;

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
            const int off_lo = b_off + chunk * 64 + lane;
            const int off_hi = off_lo + 32;

            s0 = fmaf(w_lo, __ldg(x0 + off_lo), s0);
            s0 = fmaf(w_hi, __ldg(x0 + off_hi), s0);
            if (m > 1) {
                s1 = fmaf(w_lo, __ldg(x1 + off_lo), s1);
                s1 = fmaf(w_hi, __ldg(x1 + off_hi), s1);
            }
            if (m > 2) {
                s2 = fmaf(w_lo, __ldg(x2 + off_lo), s2);
                s2 = fmaf(w_hi, __ldg(x2 + off_hi), s2);
            }
            if (m > 3) {
                s3 = fmaf(w_lo, __ldg(x3 + off_lo), s3);
                s3 = fmaf(w_hi, __ldg(x3 + off_hi), s3);
            }
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_iq3_s_warp_4way(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    int m,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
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
        const int b_off = b * QK_K;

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
            const float w = db * mag * sgn;
            const int x_off = b_off + sb * 32 + lane;

            s0 = fmaf(w, __ldg(x0 + x_off), s0);
            if (m > 1) s1 = fmaf(w, __ldg(x1 + x_off), s1);
            if (m > 2) s2 = fmaf(w, __ldg(x2 + x_off), s2);
            if (m > 3) s3 = fmaf(w, __ldg(x3 + x_off), s3);
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_dispatch_4way(
    const uint8_t* __restrict__ row_ptr,
    uint32_t ttype,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    int m,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    if (ttype == TTYPE_IQ3_S) {
        dot_row_iq3_s_warp_4way(row_ptr, x0, x1, x2, x3, m, s_grid, n_blocks, lane, s0, s1, s2, s3);
    } else {
        dot_row_q4_k_warp_4way(row_ptr, x0, x1, x2, x3, m, n_blocks, lane, s0, s1, s2, s3);
    }
}

// Batched Kernel 1: Zero-stack 4-way register-blocked Gate + Up + SiLU across T tokens.
// Grid: (ceil(inter_dim / 8), num_unique_experts, 1), Block: 256 threads (8 warps).
__global__ void moe_gate_up_silu_batched_kernel(
    const OxideBatchMeta* __restrict__ meta,
    const float* __restrict__ x_batched,
    float* __restrict__ act_batched,
    int hidden_dim,
    int inter_dim,
    uint32_t gate_ttype,
    uint32_t up_ttype,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t up_offset
) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_grid[i] = d_iq3s_grid[i];
    }
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    const int u = blockIdx.y;
    if (row >= inter_dim) return;

    const uint16_t mask = meta->u_tok_mask[u];
    const int total_m = __popc((unsigned int)mask);
    if (total_m == 0) return;

    const int pair_off = (int)meta->u_pair_off[u];
    const uint8_t* blob = meta->u_ptrs[u];
    const uint8_t* gate_row = blob + (size_t)row * gate_row_bytes;
    const uint8_t* up_row = blob + up_offset + (size_t)row * up_row_bytes;
    const int n_blocks = hidden_dim / QK_K;

    for (int base = 0; base < total_m; base += 4) {
        const int m = (total_m - base) < 4 ? (total_m - base) : 4;
        const float* x0 = x_batched + (size_t)meta->pair_toks[pair_off + base] * hidden_dim;
        const float* x1 = (m > 1) ? (x_batched + (size_t)meta->pair_toks[pair_off + base + 1] * hidden_dim) : x0;
        const float* x2 = (m > 2) ? (x_batched + (size_t)meta->pair_toks[pair_off + base + 2] * hidden_dim) : x0;
        const float* x3 = (m > 3) ? (x_batched + (size_t)meta->pair_toks[pair_off + base + 3] * hidden_dim) : x0;

        float g0, g1, g2, g3;
        float u0, u1, u2, u3;
        dot_row_dispatch_4way(gate_row, gate_ttype, x0, x1, x2, x3, m, s_grid, n_blocks, lane, g0, g1, g2, g3);
        dot_row_dispatch_4way(up_row, up_ttype, x0, x1, x2, x3, m, s_grid, n_blocks, lane, u0, u1, u2, u3);

        if (lane == 0) {
            act_batched[(size_t)(pair_off + base) * inter_dim + row] = (g0 / (1.0f + expf(-g0))) * u0;
            if (m > 1) act_batched[(size_t)(pair_off + base + 1) * inter_dim + row] = (g1 / (1.0f + expf(-g1))) * u1;
            if (m > 2) act_batched[(size_t)(pair_off + base + 2) * inter_dim + row] = (g2 / (1.0f + expf(-g2))) * u2;
            if (m > 3) act_batched[(size_t)(pair_off + base + 3) * inter_dim + row] = (g3 / (1.0f + expf(-g3))) * u3;
        }
    }
}

// Batched Kernel 2: Zero-stack 4-way register-blocked Down projection + reduction across T tokens.
// Grid: (ceil(hidden_dim / 8), 1, 1), Block: 256 threads (8 warps).
__global__ void moe_down_reduce_batched_kernel(
    const OxideBatchMeta* __restrict__ meta,
    const float* __restrict__ act_batched,
    float* __restrict__ out_batched,
    int num_unique,
    int n_tokens,
    int hidden_dim,
    int inter_dim,
    uint32_t down_ttype,
    size_t down_row_bytes,
    size_t down_offset
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_out[8][MAX_BATCH_T];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_grid[i] = d_iq3s_grid[i];
    }
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane < MAX_BATCH_T) {
        s_out[warp_in_block][lane] = 0.0f;
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= hidden_dim) return;

    const int n_blocks = inter_dim / QK_K;

    for (int u = 0; u < num_unique; ++u) {
        const uint16_t mask = meta->u_tok_mask[u];
        const int total_m = __popc((unsigned int)mask);
        if (total_m == 0) continue;
        const int pair_off = (int)meta->u_pair_off[u];
        const uint8_t* down_row = meta->u_ptrs[u] + down_offset + (size_t)row * down_row_bytes;

        for (int base = 0; base < total_m; base += 4) {
            const int m = (total_m - base) < 4 ? (total_m - base) : 4;
            const float* a0 = act_batched + (size_t)(pair_off + base) * inter_dim;
            const float* a1 = (m > 1) ? (act_batched + (size_t)(pair_off + base + 1) * inter_dim) : a0;
            const float* a2 = (m > 2) ? (act_batched + (size_t)(pair_off + base + 2) * inter_dim) : a0;
            const float* a3 = (m > 3) ? (act_batched + (size_t)(pair_off + base + 3) * inter_dim) : a0;

            float d0, d1, d2, d3;
            dot_row_dispatch_4way(down_row, down_ttype, a0, a1, a2, a3, m, s_grid, n_blocks, lane, d0, d1, d2, d3);

            if (lane == 0) {
                const int t0 = (int)meta->pair_toks[pair_off + base];
                s_out[warp_in_block][t0] = fmaf(meta->pair_weights[pair_off + base], d0, s_out[warp_in_block][t0]);
                if (m > 1) {
                    const int t1 = (int)meta->pair_toks[pair_off + base + 1];
                    s_out[warp_in_block][t1] = fmaf(meta->pair_weights[pair_off + base + 1], d1, s_out[warp_in_block][t1]);
                }
                if (m > 2) {
                    const int t2 = (int)meta->pair_toks[pair_off + base + 2];
                    s_out[warp_in_block][t2] = fmaf(meta->pair_weights[pair_off + base + 2], d2, s_out[warp_in_block][t2]);
                }
                if (m > 3) {
                    const int t3 = (int)meta->pair_toks[pair_off + base + 3];
                    s_out[warp_in_block][t3] = fmaf(meta->pair_weights[pair_off + base + 3], d3, s_out[warp_in_block][t3]);
                }
            }
        }
    }

    if (lane < n_tokens) {
        out_batched[(size_t)lane * hidden_dim + row] = s_out[warp_in_block][lane];
    }
}

struct OxideCudaMoeCtx {
    uint8_t* d_slab = nullptr;
    size_t slot_stride = 0;
    size_t num_slots = 0;

    float* d_x = nullptr;
    float* d_act = nullptr;
    BlockQ8_1* d_x_q8 = nullptr;
    BlockQ8_1* d_act_q8 = nullptr;
    float* d_out = nullptr;
    const uint8_t** d_ptrs = nullptr;
    float* d_weights = nullptr;
    OxideBatchMeta* d_batch_meta = nullptr;

    // Pinned host staging buffers for zero-stall small copies (x, x_q8, out, ptrs, weights, batch_meta)
    float* h_x = nullptr;
    BlockQ8_1* h_x_q8 = nullptr;
    float* h_out = nullptr;
    const uint8_t** h_ptrs = nullptr;
    float* h_weights = nullptr;
    OxideBatchMeta* h_batch_meta = nullptr;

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
    ok = ok && (cudaMalloc(&ctx->d_x, MAX_BATCH_T * max_hidden * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_act, MAX_BATCH_PAIRS * max_inter * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_x_q8, (max_hidden / 32) * sizeof(BlockQ8_1)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_act_q8, MAX_EXPERTS_K * (max_inter / 32) * sizeof(BlockQ8_1)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_out, MAX_BATCH_T * max_hidden * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_ptrs, MAX_EXPERTS_K * sizeof(const uint8_t*)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_weights, MAX_EXPERTS_K * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_batch_meta, sizeof(OxideBatchMeta)) == cudaSuccess);

    ok = ok && (cudaHostAlloc(&ctx->h_x, MAX_BATCH_T * max_hidden * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_x_q8, (max_hidden / 32) * sizeof(BlockQ8_1), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_out, MAX_BATCH_T * max_hidden * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_ptrs, MAX_EXPERTS_K * sizeof(const uint8_t*), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_weights, MAX_EXPERTS_K * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_batch_meta, sizeof(OxideBatchMeta), cudaHostAllocDefault) == cudaSuccess);

    if (!ok) {
        if (ctx->d_slab) cudaFree(ctx->d_slab);
        if (ctx->d_x) cudaFree(ctx->d_x);
        if (ctx->d_act) cudaFree(ctx->d_act);
        if (ctx->d_x_q8) cudaFree(ctx->d_x_q8);
        if (ctx->d_act_q8) cudaFree(ctx->d_act_q8);
        if (ctx->d_out) cudaFree(ctx->d_out);
        if (ctx->d_ptrs) cudaFree(ctx->d_ptrs);
        if (ctx->d_weights) cudaFree(ctx->d_weights);
        if (ctx->d_batch_meta) cudaFree(ctx->d_batch_meta);
        if (ctx->h_x) cudaFreeHost(ctx->h_x);
        if (ctx->h_x_q8) cudaFreeHost(ctx->h_x_q8);
        if (ctx->h_out) cudaFreeHost(ctx->h_out);
        if (ctx->h_ptrs) cudaFreeHost(ctx->h_ptrs);
        if (ctx->h_weights) cudaFreeHost(ctx->h_weights);
        if (ctx->h_batch_meta) cudaFreeHost(ctx->h_batch_meta);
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
    if (ctx->d_x_q8) cudaFree(ctx->d_x_q8);
    if (ctx->d_act_q8) cudaFree(ctx->d_act_q8);
    if (ctx->d_out) cudaFree(ctx->d_out);
    if (ctx->d_ptrs) cudaFree(ctx->d_ptrs);
    if (ctx->d_weights) cudaFree(ctx->d_weights);
    if (ctx->d_batch_meta) cudaFree(ctx->d_batch_meta);
    if (ctx->h_x) cudaFreeHost(ctx->h_x);
    if (ctx->h_x_q8) cudaFreeHost(ctx->h_x_q8);
    if (ctx->h_out) cudaFreeHost(ctx->h_out);
    if (ctx->h_ptrs) cudaFreeHost(ctx->h_ptrs);
    if (ctx->h_weights) cudaFreeHost(ctx->h_weights);
    if (ctx->h_batch_meta) cudaFreeHost(ctx->h_batch_meta);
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
    const size_t smem1 = (size_t)(hidden_dim / 32) * sizeof(BlockQ8_1);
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
    const size_t smem2 = (size_t)k * (size_t)(inter_dim / 32) * sizeof(BlockQ8_1);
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

bool oxide_cuda_moe_launch_batched_async(
    OxideCudaMoeCtx* ctx,
    const uint32_t* unique_slots,
    const uint16_t* unique_tok_masks,
    const uint16_t* unique_pair_offs,
    int num_unique,
    const uint8_t* pair_toks,
    const float* pair_weights,
    int num_pairs,
    const float* x_batched_host,
    int n_tokens,
    int hidden_dim,
    int inter_dim,
    uint32_t gate_ttype,
    uint32_t up_ttype,
    uint32_t down_ttype,
    size_t gate_len,
    size_t up_len
) {
    if (!ctx || num_unique <= 0 || num_unique > MAX_UNIQUE_E ||
        num_pairs <= 0 || num_pairs > MAX_BATCH_PAIRS ||
        n_tokens <= 0 || n_tokens > MAX_BATCH_T ||
        (size_t)hidden_dim > ctx->max_hidden || (size_t)inter_dim > ctx->max_inter) {
        return false;
    }

    OxideBatchMeta* m = ctx->h_batch_meta;
    for (int u = 0; u < num_unique; ++u) {
        if (unique_slots[u] >= ctx->num_slots) return false;
        m->u_ptrs[u] = ctx->d_slab + (size_t)unique_slots[u] * ctx->slot_stride;
        m->u_tok_mask[u] = unique_tok_masks[u];
        m->u_pair_off[u] = unique_pair_offs[u];
    }
    memcpy(m->pair_toks, pair_toks, (size_t)num_pairs * sizeof(uint8_t));
    memcpy(m->pair_weights, pair_weights, (size_t)num_pairs * sizeof(float));

    const size_t x_bytes = (size_t)n_tokens * (size_t)hidden_dim * sizeof(float);
    memcpy(ctx->h_x, x_batched_host, x_bytes);

    if (cudaMemcpyAsync(ctx->d_batch_meta, ctx->h_batch_meta, sizeof(OxideBatchMeta), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ctx->d_x, ctx->h_x, x_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return false;

    const size_t gate_row_bytes = (size_t)(hidden_dim / QK_K) * (gate_ttype == TTYPE_IQ3_S ? BLOCK_IQ3_S_BYTES : BLOCK_Q4_K_BYTES);
    const size_t up_row_bytes = (size_t)(hidden_dim / QK_K) * (up_ttype == TTYPE_IQ3_S ? BLOCK_IQ3_S_BYTES : BLOCK_Q4_K_BYTES);
    const size_t down_row_bytes = (size_t)(inter_dim / QK_K) * (down_ttype == TTYPE_IQ3_S ? BLOCK_IQ3_S_BYTES : BLOCK_Q4_K_BYTES);

    dim3 grid1((inter_dim + 7) / 8, num_unique, 1);
    moe_gate_up_silu_batched_kernel<<<grid1, 256, 0, ctx->stream>>>(
        ctx->d_batch_meta,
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
    moe_down_reduce_batched_kernel<<<grid2, 256, 0, ctx->stream>>>(
        ctx->d_batch_meta,
        ctx->d_act,
        ctx->d_out,
        num_unique,
        n_tokens,
        hidden_dim,
        inter_dim,
        down_ttype,
        down_row_bytes,
        gate_len + up_len
    );

    if (cudaMemcpyAsync(ctx->h_out, ctx->d_out, x_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return false;
    return true;
}

bool oxide_cuda_moe_finish_batched(
    OxideCudaMoeCtx* ctx,
    float* out_batched_host,
    int n_tokens,
    int hidden_dim,
    bool accumulate
) {
    if (!ctx || !out_batched_host || n_tokens <= 0 || n_tokens > MAX_BATCH_T || (size_t)hidden_dim > ctx->max_hidden) {
        return false;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return false;
    const size_t total = (size_t)n_tokens * (size_t)hidden_dim;
    if (accumulate) {
        for (size_t i = 0; i < total; ++i) {
            out_batched_host[i] += ctx->h_out[i];
        }
    } else {
        memcpy(out_batched_host, ctx->h_out, total * sizeof(float));
    }
    return true;
}

} // extern "C"
