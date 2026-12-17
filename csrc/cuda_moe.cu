#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr int QK_K = 256;
static constexpr int BLOCK_Q3_K_BYTES = 110;
static constexpr int BLOCK_Q4_K_BYTES = 144;
static constexpr int BLOCK_Q5_K_BYTES = 176;
static constexpr int BLOCK_Q6_K_BYTES = 210;
static constexpr int BLOCK_IQ3_S_BYTES = 110;
static constexpr int BLOCK_IQ4_XS_BYTES = 136;
static constexpr int BLOCK_Q8_0_BYTES = 34;
static constexpr int QK8_0 = 32;
static constexpr uint32_t TTYPE_Q3_K = 11;
static constexpr uint32_t TTYPE_Q4_K = 12;
static constexpr uint32_t TTYPE_Q5_K = 13;
static constexpr uint32_t TTYPE_Q6_K = 14;
static constexpr uint32_t TTYPE_IQ3_S = 21;
static constexpr uint32_t TTYPE_IQ4_XS = 23;
static constexpr uint32_t TTYPE_Q8_0 = 8;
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

// Safe unaligned little-endian loads (Q3_K/Q5_K/Q6_K block sizes are only
// 2-byte aligned: 110 and 210 are not multiples of 4).
__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ int32_t pack_i8x4(int a, int b, int c, int d) {
    return (int32_t)((uint32_t)(uint8_t)(int8_t)a
                   | ((uint32_t)(uint8_t)(int8_t)b << 8)
                   | ((uint32_t)(uint8_t)(int8_t)c << 16)
                   | ((uint32_t)(uint8_t)(int8_t)d << 24));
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

// IQ4_XS 16-entry lookup table packed into four uint32_t immediates:
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
// Loaded once per block into __shared__ int8_t s_iq4nl[16] so the inner loops
// never touch __constant__ memory (which serializes on divergent indices).
__device__ __forceinline__ int8_t iq4nl_table_value(int idx) {
    const uint32_t w = (idx < 4)  ? 0xBFAD9881u
                     : (idx < 8)  ? 0xF6EADDCFu
                     : (idx < 12) ? 0x26190D01u
                                  : 0x71594535u;
    return (int8_t)(uint8_t)(w >> ((idx & 3) * 8));
}

__device__ __forceinline__ void load_iq4nl_smem(int8_t* s_iq4nl) {
    if (threadIdx.x < 16) {
        s_iq4nl[threadIdx.x] = iq4nl_table_value((int)threadIdx.x);
    }
}

// Pack the 4 nibbles of `nibs` (8 bits each in the low nibble) through the
// shared IQ4NL table into 4 signed int8 bytes for __dp4a.
__device__ __forceinline__ int32_t iq4nl_pack4(const int8_t* __restrict__ s_iq4nl, uint32_t nibs) {
    uint32_t v = (uint32_t)(uint8_t)s_iq4nl[nibs & 0xFu];
    v |= ((uint32_t)(uint8_t)s_iq4nl[(nibs >> 8) & 0xFu]) << 8;
    v |= ((uint32_t)(uint8_t)s_iq4nl[(nibs >> 16) & 0xFu]) << 16;
    v |= ((uint32_t)(uint8_t)s_iq4nl[(nibs >> 24) & 0xFu]) << 24;
    return (int32_t)v;
}

// Safely load 4 bytes from a 2-byte aligned address (BLOCK_Q8_0_BYTES = 34).
__device__ __forceinline__ int32_t load_i8x4_unaligned(const uint8_t* q) {
    const uint32_t lo = (uint32_t)q[0] | ((uint32_t)q[1] << 8);
    const uint32_t hi = (uint32_t)q[2] | ((uint32_t)q[3] << 8);
    return (int32_t)(lo | (hi << 16));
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

__device__ __forceinline__ float dot_row_iq4_xs_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    const int8_t* __restrict__ s_iq4nl,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int ib = lane >> 2;   // 0..7 sub-blocks of 32 weights
    const int quad = lane & 3;  // 0..3 four-byte chunks inside each 16-byte half

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_IQ4_XS_BYTES;
        const uint64_t hdr = *reinterpret_cast<const uint64_t*>(blk);
        const uint16_t d_bits = (uint16_t)(hdr & 0xFFFFu);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint32_t scales_h = (uint32_t)((hdr >> 16) & 0xFFFFu);
        const uint32_t scales_l = (uint32_t)(hdr >> 32);
        const int ls = (int)(((scales_l >> (4 * ib)) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float)(ls - 32);

        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + quad * 4);
        const int32_t w_lo = iq4nl_pack4(s_iq4nl, q4 & 0x0F0F0F0Fu);
        const int32_t w_hi = iq4nl_pack4(s_iq4nl, (q4 >> 4) & 0x0F0F0F0Fu);

        const BlockQ8_1& g = x_q8[b * 8 + ib];
        const int32_t dot = __dp4a(w_lo, g.qs[quad], 0) + __dp4a(w_hi, g.qs[quad + 4], 0);
        sum = fmaf(dl * g.d, (float)dot, sum);
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_q8_0_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    int n_groups,
    int lane
) {
    float sum = 0.0f;
    const int sub = lane >> 3;   // 0..3 blocks processed per loop step
    const int quad = lane & 7;   // 0..7 four-byte chunks inside each 32-weight block

    for (int base = 0; base < n_groups; base += 4) {
        const int g = base + sub;
        if (g >= n_groups) continue;
        const uint8_t* blk = row_ptr + (size_t)g * BLOCK_Q8_0_BYTES;
        const float d = load_f16_le(blk);
        if (d == 0.0f) continue;

        const int32_t w = load_i8x4_unaligned(blk + 2 + quad * 4);
        const BlockQ8_1& a = x_q8[g];
        const int32_t dot = __dp4a(w, a.qs[quad], 0);
        sum = fmaf(d * a.d, (float)dot, sum);
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ void acc_q8_1_pair(
    const BlockQ8_1& g,
    int32_t w0,
    int32_t w1,
    int word,
    float scale,
    float& acc
) {
    const int32_t dot = __dp4a(w0, g.qs[word], 0) + __dp4a(w1, g.qs[word + 1], 0);
    acc = fmaf(scale, (float)dot, acc);
}

__device__ __forceinline__ float dot_row_q3_k_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int half = lane >> 4;
    const int p = lane & 15;
    const int gi = p >> 1;
    const int sub = gi & 1;
    const int j = gi >> 1;
    const int within = (p & 1) * 8;
    const int q_off = 32 + half * 32 + sub * 16 + within;
    const int hm_off = sub * 16 + within;
    const int shift = 2 * j;
    const uint32_t mbit = 1u << (j + 4 * half);
    const int is = half * 8 + gi;
    const int word = 4 * sub + (p & 1) * 2;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q3_K_BYTES;
        const float d = load_f16_le(blk + 108);
        if (d == 0.0f) continue;

        const uint32_t r0 = load_u32_unaligned(blk + 96);
        const uint32_t r1 = load_u32_unaligned(blk + 100);
        const uint32_t tmp = load_u32_unaligned(blk + 104);
        const uint32_t a0 = (r0 & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        const uint32_t a1 = (r1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const uint32_t a2 = ((r0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        const uint32_t a3 = ((r1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        const uint32_t sw = (is < 4) ? a0 : (is < 8) ? a1 : (is < 12) ? a2 : a3;
        const int sc = (int)((sw >> (8 * (is & 3))) & 0xFFu) - 32;

        const uint32_t qlo = load_u32_unaligned(blk + q_off);
        const uint32_t qhi = load_u32_unaligned(blk + q_off + 4);
        const uint32_t hlo = load_u32_unaligned(blk + hm_off);
        const uint32_t hhi = load_u32_unaligned(blk + hm_off + 4);
        int32_t w0 = 0;
        int32_t w1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sh = (k & 3) * 8;
            const uint32_t qw = (k < 4) ? qlo : qhi;
            const uint32_t hw = (k < 4) ? hlo : hhi;
            const int qv = (int)(((qw >> sh) & 0xFFu) >> shift) & 3;
            const int sub4 = (((hw >> sh) & 0xFFu) & mbit) ? 0 : 4;
            const uint32_t byte = (uint32_t)(uint8_t)(int8_t)(qv - sub4);
            if (k < 4) w0 |= (int32_t)(byte << sh);
            else w1 |= (int32_t)(byte << sh);
        }

        const BlockQ8_1& g = x_q8[b * 8 + half * 4 + j];
        acc_q8_1_pair(g, w0, w1, word, d * (float)sc * g.d, sum);
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_q5_k_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int gi = lane >> 2;   // 0..7 groups of 32 weights
    const int quad = lane & 3;  // 0..3 eight-weight chunks
    const int nibble_shift = (gi & 1) * 4;
    const uint32_t bit = 1u << gi;
    const int qs_off = 48 + (gi >> 1) * 32 + quad * 8;
    const int qh_off = 16 + quad * 8;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q5_K_BYTES;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc, mn;
        get_scale_min_k4_dev(gi, blk + 4, sc, mn);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)mn;

        const uint32_t qlo = load_u32_unaligned(blk + qs_off);
        const uint32_t qhi = load_u32_unaligned(blk + qs_off + 4);
        const uint32_t hlo = load_u32_unaligned(blk + qh_off);
        const uint32_t hhi = load_u32_unaligned(blk + qh_off + 4);
        int32_t w0 = 0;
        int32_t w1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sh = (k & 3) * 8;
            const uint32_t qw = (k < 4) ? qlo : qhi;
            const uint32_t hw = (k < 4) ? hlo : hhi;
            const int nib = (int)(((qw >> sh) & 0xFFu) >> nibble_shift) & 0xF;
            const int hi = ((((hw >> sh) & 0xFFu) & bit) != 0) ? 16 : 0;
            const uint32_t byte = (uint32_t)(uint8_t)(int8_t)(nib + hi - 16);
            if (k < 4) w0 |= (int32_t)(byte << sh);
            else w1 |= (int32_t)(byte << sh);
        }

        const BlockQ8_1& g = x_q8[b * 8 + gi];
        acc_q8_1_pair(g, w0, w1, quad * 2, d1 * g.d, sum);
        if (quad == 0) {
            sum = fmaf(16.0f * d1 - m1, g.s, sum);
        }
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_q6_k_q8_1_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x_q8,
    int n_blocks,
    int lane
) {
    float sum = 0.0f;
    const int half = lane >> 4;
    const int p = lane & 15;
    const int qd = p >> 2;
    const int r = p & 3;
    const int ql_off = half * 64 + (qd & 1) * 32 + r * 8;
    const int qh_off = 128 + half * 32 + r * 8;
    const int nib_shift = (qd >= 2) ? 4 : 0;
    const int h_shift = 2 * qd;
    const int sc_idx = half * 8 + (r >> 1) + 2 * qd;
    const int word = r * 2;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q6_K_BYTES;
        const float d = load_f16_le(blk + 208);
        if (d == 0.0f) continue;
        const float scv = (float)(int8_t)blk[192 + sc_idx];

        const uint32_t qlo = load_u32_unaligned(blk + ql_off);
        const uint32_t qhi = load_u32_unaligned(blk + ql_off + 4);
        const uint32_t hlo = load_u32_unaligned(blk + qh_off);
        const uint32_t hhi = load_u32_unaligned(blk + qh_off + 4);
        int32_t w0 = 0;
        int32_t w1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sh = (k & 3) * 8;
            const uint32_t qw = (k < 4) ? qlo : qhi;
            const uint32_t hw = (k < 4) ? hlo : hhi;
            const int qb = (int)(((qw >> sh) & 0xFFu) >> nib_shift) & 0xF;
            const int hb = (int)(((hw >> sh) & 0xFFu) >> h_shift) & 3;
            const uint32_t byte = (uint32_t)(uint8_t)(int8_t)((qb | (hb << 4)) - 32);
            if (k < 4) w0 |= (int32_t)(byte << sh);
            else w1 |= (int32_t)(byte << sh);
        }

        const BlockQ8_1& g = x_q8[b * 8 + half * 4 + qd];
        acc_q8_1_pair(g, w0, w1, word, d * scv * g.d, sum);
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_row_q8_1_dispatch(
    const uint8_t* __restrict__ row_ptr,
    uint32_t ttype,
    const BlockQ8_1* __restrict__ x_q8,
    const uint32_t* __restrict__ s_grid,
    const int8_t* __restrict__ s_iq4nl,
    int n_blocks,
    int lane
) {
    switch (ttype) {
        case TTYPE_Q3_K:
            return dot_row_q3_k_q8_1_dp4a(row_ptr, x_q8, n_blocks, lane);
        case TTYPE_Q5_K:
            return dot_row_q5_k_q8_1_dp4a(row_ptr, x_q8, n_blocks, lane);
        case TTYPE_Q6_K:
            return dot_row_q6_k_q8_1_dp4a(row_ptr, x_q8, n_blocks, lane);
        case TTYPE_IQ3_S:
            return dot_row_iq3_s_q8_1_dp4a(row_ptr, x_q8, s_grid, n_blocks, lane);
        case TTYPE_IQ4_XS:
            return dot_row_iq4_xs_q8_1_dp4a(row_ptr, x_q8, s_iq4nl, n_blocks, lane);
        case TTYPE_Q8_0:
            return dot_row_q8_0_q8_1_dp4a(row_ptr, x_q8, n_blocks * 8, lane);
        case TTYPE_Q4_K:
        default:
            return dot_row_q4_k_q8_1_dp4a(row_ptr, x_q8, n_blocks, lane);
    }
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

__device__ __forceinline__ void dot_row_q4_k_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    const int chunk = lane >> 3;
    const int quad = lane & 7;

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

        const int g_lo = b * 8 + chunk * 2;
        const int g_hi = g_lo + 1;
        const float d_lo = d * (float)sc1;
        const float d_hi = d * (float)sc2;
        const float min_lo = -dmin * (float)m1;
        const float min_hi = -dmin * (float)m2;

        {
            const BlockQ8_1& gl = x0[g_lo];
            const BlockQ8_1& gh = x0[g_hi];
            s0 = fmaf(d_lo * gl.d, (float)__dp4a(w_lo, gl.qs[quad], 0), s0);
            s0 = fmaf(d_hi * gh.d, (float)__dp4a(w_hi, gh.qs[quad], 0), s0);
            if (quad == 0) {
                s0 = fmaf(min_lo, gl.s, s0);
                s0 = fmaf(min_hi, gh.s, s0);
            }
        }
        if (m > 1) {
            const BlockQ8_1& gl = x1[g_lo];
            const BlockQ8_1& gh = x1[g_hi];
            s1 = fmaf(d_lo * gl.d, (float)__dp4a(w_lo, gl.qs[quad], 0), s1);
            s1 = fmaf(d_hi * gh.d, (float)__dp4a(w_hi, gh.qs[quad], 0), s1);
            if (quad == 0) {
                s1 = fmaf(min_lo, gl.s, s1);
                s1 = fmaf(min_hi, gh.s, s1);
            }
        }
        if (m > 2) {
            const BlockQ8_1& gl = x2[g_lo];
            const BlockQ8_1& gh = x2[g_hi];
            s2 = fmaf(d_lo * gl.d, (float)__dp4a(w_lo, gl.qs[quad], 0), s2);
            s2 = fmaf(d_hi * gh.d, (float)__dp4a(w_hi, gh.qs[quad], 0), s2);
            if (quad == 0) {
                s2 = fmaf(min_lo, gl.s, s2);
                s2 = fmaf(min_hi, gh.s, s2);
            }
        }
        if (m > 3) {
            const BlockQ8_1& gl = x3[g_lo];
            const BlockQ8_1& gh = x3[g_hi];
            s3 = fmaf(d_lo * gl.d, (float)__dp4a(w_lo, gl.qs[quad], 0), s3);
            s3 = fmaf(d_hi * gh.d, (float)__dp4a(w_hi, gh.qs[quad], 0), s3);
            if (quad == 0) {
                s3 = fmaf(min_lo, gl.s, s3);
                s3 = fmaf(min_hi, gh.s, s3);
            }
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_iq3_s_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    const uint32_t* __restrict__ s_grid,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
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
            const uint32_t s4 = (signs[sb * 4 + sign_off] >> sign_shift) & 0x0Fu;

            // Pure-register SWAR branchless 4-byte two's complement negation
            const uint32_t add_mask = (s4 * 0x00204081u) & 0x01010101u;
            const uint32_t xor_mask = add_mask * 0xFFu;
            const int32_t w4 = (int32_t)((mag4 ^ xor_mask) + add_mask);

            const int g = b * 8 + sb;
            {
                const BlockQ8_1& grp = x0[g];
                s0 = fmaf(db * grp.d, (float)__dp4a(w4, grp.qs[quad], 0), s0);
            }
            if (m > 1) {
                const BlockQ8_1& grp = x1[g];
                s1 = fmaf(db * grp.d, (float)__dp4a(w4, grp.qs[quad], 0), s1);
            }
            if (m > 2) {
                const BlockQ8_1& grp = x2[g];
                s2 = fmaf(db * grp.d, (float)__dp4a(w4, grp.qs[quad], 0), s2);
            }
            if (m > 3) {
                const BlockQ8_1& grp = x3[g];
                s3 = fmaf(db * grp.d, (float)__dp4a(w4, grp.qs[quad], 0), s3);
            }
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_iq4_xs_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    const int8_t* __restrict__ s_iq4nl,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    const int ib = lane >> 2;   // 0..7 sub-blocks
    const int quad = lane & 3;  // 0..3 four-byte chunks

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_IQ4_XS_BYTES;
        const uint64_t hdr = *reinterpret_cast<const uint64_t*>(blk);
        const uint16_t d_bits = (uint16_t)(hdr & 0xFFFFu);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint32_t scales_h = (uint32_t)((hdr >> 16) & 0xFFFFu);
        const uint32_t scales_l = (uint32_t)(hdr >> 32);
        const int ls = (int)(((scales_l >> (4 * ib)) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float)(ls - 32);

        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + quad * 4);
        const int32_t w_lo = iq4nl_pack4(s_iq4nl, q4 & 0x0F0F0F0Fu);
        const int32_t w_hi = iq4nl_pack4(s_iq4nl, (q4 >> 4) & 0x0F0F0F0Fu);

        const int g = b * 8 + ib;
        {
            const BlockQ8_1& grp = x0[g];
            const int32_t dot = __dp4a(w_lo, grp.qs[quad], 0) + __dp4a(w_hi, grp.qs[quad + 4], 0);
            s0 = fmaf(dl * grp.d, (float)dot, s0);
        }
        if (m > 1) {
            const BlockQ8_1& grp = x1[g];
            const int32_t dot = __dp4a(w_lo, grp.qs[quad], 0) + __dp4a(w_hi, grp.qs[quad + 4], 0);
            s1 = fmaf(dl * grp.d, (float)dot, s1);
        }
        if (m > 2) {
            const BlockQ8_1& grp = x2[g];
            const int32_t dot = __dp4a(w_lo, grp.qs[quad], 0) + __dp4a(w_hi, grp.qs[quad + 4], 0);
            s2 = fmaf(dl * grp.d, (float)dot, s2);
        }
        if (m > 3) {
            const BlockQ8_1& grp = x3[g];
            const int32_t dot = __dp4a(w_lo, grp.qs[quad], 0) + __dp4a(w_hi, grp.qs[quad + 4], 0);
            s3 = fmaf(dl * grp.d, (float)dot, s3);
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_q8_0_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    int n_groups,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    const int sub = lane >> 3;   // 0..3 blocks per loop step
    const int quad = lane & 7;   // 0..7 four-byte chunks

    for (int base = 0; base < n_groups; base += 4) {
        const int g = base + sub;
        if (g >= n_groups) continue;
        const uint8_t* blk = row_ptr + (size_t)g * BLOCK_Q8_0_BYTES;
        const float d = load_f16_le(blk);
        if (d == 0.0f) continue;

        const int32_t w = load_i8x4_unaligned(blk + 2 + quad * 4);
        {
            const BlockQ8_1& a = x0[g];
            s0 = fmaf(d * a.d, (float)__dp4a(w, a.qs[quad], 0), s0);
        }
        if (m > 1) {
            const BlockQ8_1& a = x1[g];
            s1 = fmaf(d * a.d, (float)__dp4a(w, a.qs[quad], 0), s1);
        }
        if (m > 2) {
            const BlockQ8_1& a = x2[g];
            s2 = fmaf(d * a.d, (float)__dp4a(w, a.qs[quad], 0), s2);
        }
        if (m > 3) {
            const BlockQ8_1& a = x3[g];
            s3 = fmaf(d * a.d, (float)__dp4a(w, a.qs[quad], 0), s3);
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_q3_k_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    const int half = lane >> 4;
    const int p = lane & 15;
    const int gi = p >> 1;
    const int sub = gi & 1;
    const int j = gi >> 1;
    const int within = (p & 1) * 8;
    const int q_off = 32 + half * 32 + sub * 16 + within;
    const int hm_off = sub * 16 + within;
    const int shift = 2 * j;
    const uint32_t mbit = 1u << (j + 4 * half);
    const int is = half * 8 + gi;
    const int word = 4 * sub + (p & 1) * 2;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q3_K_BYTES;
        const float d = load_f16_le(blk + 108);
        if (d == 0.0f) continue;

        const uint32_t r0 = load_u32_unaligned(blk + 96);
        const uint32_t r1 = load_u32_unaligned(blk + 100);
        const uint32_t tmp = load_u32_unaligned(blk + 104);
        const uint32_t a0 = (r0 & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        const uint32_t a1 = (r1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const uint32_t a2 = ((r0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        const uint32_t a3 = ((r1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        const uint32_t sw = (is < 4) ? a0 : (is < 8) ? a1 : (is < 12) ? a2 : a3;
        const int sc = (int)((sw >> (8 * (is & 3))) & 0xFFu) - 32;

        const uint32_t qlo = load_u32_unaligned(blk + q_off);
        const uint32_t qhi = load_u32_unaligned(blk + q_off + 4);
        const uint32_t hlo = load_u32_unaligned(blk + hm_off);
        const uint32_t hhi = load_u32_unaligned(blk + hm_off + 4);
        int32_t w0 = 0;
        int32_t w1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sh = (k & 3) * 8;
            const uint32_t qw = (k < 4) ? qlo : qhi;
            const uint32_t hw = (k < 4) ? hlo : hhi;
            const int qv = (int)(((qw >> sh) & 0xFFu) >> shift) & 3;
            const int sub4 = (((hw >> sh) & 0xFFu) & mbit) ? 0 : 4;
            const uint32_t byte = (uint32_t)(uint8_t)(int8_t)(qv - sub4);
            if (k < 4) w0 |= (int32_t)(byte << sh);
            else w1 |= (int32_t)(byte << sh);
        }

        const int gidx = b * 8 + half * 4 + j;
        const float scf = d * (float)sc;
        {
            const BlockQ8_1& g = x0[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s0);
        }
        if (m > 1) {
            const BlockQ8_1& g = x1[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s1);
        }
        if (m > 2) {
            const BlockQ8_1& g = x2[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s2);
        }
        if (m > 3) {
            const BlockQ8_1& g = x3[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s3);
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_q5_k_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    const int gi = lane >> 2;
    const int quad = lane & 3;
    const int nibble_shift = (gi & 1) * 4;
    const uint32_t bit = 1u << gi;
    const int qs_off = 48 + (gi >> 1) * 32 + quad * 8;
    const int qh_off = 16 + quad * 8;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q5_K_BYTES;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc, mn;
        get_scale_min_k4_dev(gi, blk + 4, sc, mn);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)mn;
        const float corr = 16.0f * d1 - m1;

        const uint32_t qlo = load_u32_unaligned(blk + qs_off);
        const uint32_t qhi = load_u32_unaligned(blk + qs_off + 4);
        const uint32_t hlo = load_u32_unaligned(blk + qh_off);
        const uint32_t hhi = load_u32_unaligned(blk + qh_off + 4);
        int32_t w0 = 0;
        int32_t w1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sh = (k & 3) * 8;
            const uint32_t qw = (k < 4) ? qlo : qhi;
            const uint32_t hw = (k < 4) ? hlo : hhi;
            const int nib = (int)(((qw >> sh) & 0xFFu) >> nibble_shift) & 0xF;
            const int hi = ((((hw >> sh) & 0xFFu) & bit) != 0) ? 16 : 0;
            const uint32_t byte = (uint32_t)(uint8_t)(int8_t)(nib + hi - 16);
            if (k < 4) w0 |= (int32_t)(byte << sh);
            else w1 |= (int32_t)(byte << sh);
        }

        const int gidx = b * 8 + gi;
        {
            const BlockQ8_1& g = x0[gidx];
            acc_q8_1_pair(g, w0, w1, quad * 2, d1 * g.d, s0);
            if (quad == 0) s0 = fmaf(corr, g.s, s0);
        }
        if (m > 1) {
            const BlockQ8_1& g = x1[gidx];
            acc_q8_1_pair(g, w0, w1, quad * 2, d1 * g.d, s1);
            if (quad == 0) s1 = fmaf(corr, g.s, s1);
        }
        if (m > 2) {
            const BlockQ8_1& g = x2[gidx];
            acc_q8_1_pair(g, w0, w1, quad * 2, d1 * g.d, s2);
            if (quad == 0) s2 = fmaf(corr, g.s, s2);
        }
        if (m > 3) {
            const BlockQ8_1& g = x3[gidx];
            acc_q8_1_pair(g, w0, w1, quad * 2, d1 * g.d, s3);
            if (quad == 0) s3 = fmaf(corr, g.s, s3);
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_q6_k_q8_1_dp4a_4way(
    const uint8_t* __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    const int half = lane >> 4;
    const int p = lane & 15;
    const int qd = p >> 2;
    const int r = p & 3;
    const int ql_off = half * 64 + (qd & 1) * 32 + r * 8;
    const int qh_off = 128 + half * 32 + r * 8;
    const int nib_shift = (qd >= 2) ? 4 : 0;
    const int h_shift = 2 * qd;
    const int sc_idx = half * 8 + (r >> 1) + 2 * qd;
    const int word = r * 2;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * BLOCK_Q6_K_BYTES;
        const float d = load_f16_le(blk + 208);
        if (d == 0.0f) continue;
        const float scv = (float)(int8_t)blk[192 + sc_idx];

        const uint32_t qlo = load_u32_unaligned(blk + ql_off);
        const uint32_t qhi = load_u32_unaligned(blk + ql_off + 4);
        const uint32_t hlo = load_u32_unaligned(blk + qh_off);
        const uint32_t hhi = load_u32_unaligned(blk + qh_off + 4);
        int32_t w0 = 0;
        int32_t w1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sh = (k & 3) * 8;
            const uint32_t qw = (k < 4) ? qlo : qhi;
            const uint32_t hw = (k < 4) ? hlo : hhi;
            const int qb = (int)(((qw >> sh) & 0xFFu) >> nib_shift) & 0xF;
            const int hb = (int)(((hw >> sh) & 0xFFu) >> h_shift) & 3;
            const uint32_t byte = (uint32_t)(uint8_t)(int8_t)((qb | (hb << 4)) - 32);
            if (k < 4) w0 |= (int32_t)(byte << sh);
            else w1 |= (int32_t)(byte << sh);
        }

        const int gidx = b * 8 + half * 4 + qd;
        const float scf = d * scv;
        {
            const BlockQ8_1& g = x0[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s0);
        }
        if (m > 1) {
            const BlockQ8_1& g = x1[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s1);
        }
        if (m > 2) {
            const BlockQ8_1& g = x2[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s2);
        }
        if (m > 3) {
            const BlockQ8_1& g = x3[gidx];
            acc_q8_1_pair(g, w0, w1, word, scf * g.d, s3);
        }
    }
    s0 = warp_reduce_sum(s0);
    if (m > 1) s1 = warp_reduce_sum(s1);
    if (m > 2) s2 = warp_reduce_sum(s2);
    if (m > 3) s3 = warp_reduce_sum(s3);
}

__device__ __forceinline__ void dot_row_q8_1_dispatch_4way(
    const uint8_t* __restrict__ row_ptr,
    uint32_t ttype,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3,
    int m,
    const uint32_t* __restrict__ s_grid,
    const int8_t* __restrict__ s_iq4nl,
    int n_blocks,
    int lane,
    float& s0, float& s1, float& s2, float& s3
) {
    switch (ttype) {
        case TTYPE_Q3_K:
            dot_row_q3_k_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, n_blocks, lane, s0, s1, s2, s3);
            break;
        case TTYPE_Q5_K:
            dot_row_q5_k_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, n_blocks, lane, s0, s1, s2, s3);
            break;
        case TTYPE_Q6_K:
            dot_row_q6_k_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, n_blocks, lane, s0, s1, s2, s3);
            break;
        case TTYPE_IQ3_S:
            dot_row_iq3_s_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, s_grid, n_blocks, lane, s0, s1, s2, s3);
            break;
        case TTYPE_IQ4_XS:
            dot_row_iq4_xs_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, s_iq4nl, n_blocks, lane, s0, s1, s2, s3);
            break;
        case TTYPE_Q8_0:
            dot_row_q8_0_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, n_blocks * 8, lane, s0, s1, s2, s3);
            break;
        case TTYPE_Q4_K:
        default:
            dot_row_q4_k_q8_1_dp4a_4way(row_ptr, x0, x1, x2, x3, m, n_blocks, lane, s0, s1, s2, s3);
            break;
    }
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
    __shared__ int8_t s_iq4nl[16];
    extern __shared__ BlockQ8_1 s_x_q8[];
    if (gate_ttype == TTYPE_IQ3_S || up_ttype == TTYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid[i] = d_iq3s_grid[i];
        }
    }
    if (gate_ttype == TTYPE_IQ4_XS || up_ttype == TTYPE_IQ4_XS) {
        load_iq4nl_smem(s_iq4nl);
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

    const float g_val = dot_row_q8_1_dispatch(blob + (size_t)row * gate_row_bytes, gate_ttype, s_x_q8, s_grid, s_iq4nl, n_blocks, lane);
    const float u_val = dot_row_q8_1_dispatch(blob + up_offset + (size_t)row * up_row_bytes, up_ttype, s_x_q8, s_grid, s_iq4nl, n_blocks, lane);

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
    __shared__ int8_t s_iq4nl[16];
    extern __shared__ BlockQ8_1 s_act_q8[];
    if (down_ttype == TTYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid[i] = d_iq3s_grid[i];
        }
    }
    if (down_ttype == TTYPE_IQ4_XS) {
        load_iq4nl_smem(s_iq4nl);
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
        const float d_val = dot_row_q8_1_dispatch(down_row, down_ttype, act_e, s_grid, s_iq4nl, n_blocks, lane);
        if (lane == 0) {
            acc = fmaf(args.weights[e], d_val, acc);
        }
    }

    if (lane == 0) {
        out[row] = acc;
    }
}

// Batched Kernel 1: Zero-stack 4-way register-blocked Gate + Up + SiLU across T tokens.
// Activations are quantized to Q8_1 in shared memory per 4-token group so the
// 4-way __dp4a inner loops amortize weight decode across up to 4 tokens.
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
    __shared__ int8_t s_iq4nl[16];
    extern __shared__ BlockQ8_1 s_xq[];
    if (gate_ttype == TTYPE_IQ3_S || up_ttype == TTYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid[i] = d_iq3s_grid[i];
        }
    }
    if (gate_ttype == TTYPE_IQ4_XS || up_ttype == TTYPE_IQ4_XS) {
        load_iq4nl_smem(s_iq4nl);
    }
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    const int u = blockIdx.y;
    const uint16_t mask = meta->u_tok_mask[u];
    const int total_m = __popc((unsigned int)mask);
    if (total_m == 0) return;

    const bool active = row < inter_dim;
    const int srow = active ? row : 0;
    const int pair_off = (int)meta->u_pair_off[u];
    const uint8_t* blob = meta->u_ptrs[u];
    const uint8_t* gate_row = blob + (size_t)srow * gate_row_bytes;
    const uint8_t* up_row = blob + up_offset + (size_t)srow * up_row_bytes;
    const int n_blocks = hidden_dim / QK_K;
    const int n_q8_groups = hidden_dim >> 5;

    for (int base = 0; base < total_m; base += 4) {
        const int m = (total_m - base) < 4 ? (total_m - base) : 4;
        for (int j = 0; j < m; ++j) {
            const int tok = (int)meta->pair_toks[pair_off + base + j];
            quantize_f32_to_q8_1_smem(x_batched + (size_t)tok * hidden_dim,
                                      s_xq + (size_t)j * n_q8_groups, hidden_dim);
        }
        __syncthreads();
        if (active) {
            const BlockQ8_1* q0 = s_xq;
            const BlockQ8_1* q1 = (m > 1) ? (s_xq + (size_t)1 * n_q8_groups) : q0;
            const BlockQ8_1* q2 = (m > 2) ? (s_xq + (size_t)2 * n_q8_groups) : q0;
            const BlockQ8_1* q3 = (m > 3) ? (s_xq + (size_t)3 * n_q8_groups) : q0;

            float g0, g1, g2, g3;
            float u0, u1, u2, u3;
            dot_row_q8_1_dispatch_4way(gate_row, gate_ttype, q0, q1, q2, q3, m, s_grid, s_iq4nl, n_blocks, lane, g0, g1, g2, g3);
            dot_row_q8_1_dispatch_4way(up_row, up_ttype, q0, q1, q2, q3, m, s_grid, s_iq4nl, n_blocks, lane, u0, u1, u2, u3);

            if (lane == 0) {
                act_batched[(size_t)(pair_off + base) * inter_dim + row] = (g0 / (1.0f + expf(-g0))) * u0;
                if (m > 1) act_batched[(size_t)(pair_off + base + 1) * inter_dim + row] = (g1 / (1.0f + expf(-g1))) * u1;
                if (m > 2) act_batched[(size_t)(pair_off + base + 2) * inter_dim + row] = (g2 / (1.0f + expf(-g2))) * u2;
                if (m > 3) act_batched[(size_t)(pair_off + base + 3) * inter_dim + row] = (g3 / (1.0f + expf(-g3))) * u3;
            }
        }
        __syncthreads();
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
    __shared__ int8_t s_iq4nl[16];
    __shared__ float s_out[8][MAX_BATCH_T];
    extern __shared__ BlockQ8_1 s_act_q8[];
    if (down_ttype == TTYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid[i] = d_iq3s_grid[i];
        }
    }
    if (down_ttype == TTYPE_IQ4_XS) {
        load_iq4nl_smem(s_iq4nl);
    }
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane < MAX_BATCH_T) {
        s_out[warp_in_block][lane] = 0.0f;
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp_in_block;
    const bool active = row < hidden_dim;
    const int srow = active ? row : 0;
    const int n_blocks = inter_dim / QK_K;
    const int n_q8_groups = inter_dim >> 5;

    for (int u = 0; u < num_unique; ++u) {
        const uint16_t mask = meta->u_tok_mask[u];
        const int total_m = __popc((unsigned int)mask);
        if (total_m == 0) continue;
        const int pair_off = (int)meta->u_pair_off[u];
        const uint8_t* down_row = meta->u_ptrs[u] + down_offset + (size_t)srow * down_row_bytes;

        for (int base = 0; base < total_m; base += 4) {
            const int m = (total_m - base) < 4 ? (total_m - base) : 4;
            for (int j = 0; j < m; ++j) {
                quantize_f32_to_q8_1_smem(act_batched + (size_t)(pair_off + base + j) * inter_dim,
                                          s_act_q8 + (size_t)j * n_q8_groups, inter_dim);
            }
            __syncthreads();
            if (active) {
                const BlockQ8_1* a0 = s_act_q8;
                const BlockQ8_1* a1 = (m > 1) ? (s_act_q8 + (size_t)1 * n_q8_groups) : a0;
                const BlockQ8_1* a2 = (m > 2) ? (s_act_q8 + (size_t)2 * n_q8_groups) : a0;
                const BlockQ8_1* a3 = (m > 3) ? (s_act_q8 + (size_t)3 * n_q8_groups) : a0;

                float d0, d1, d2, d3;
                dot_row_q8_1_dispatch_4way(down_row, down_ttype, a0, a1, a2, a3, m, s_grid, s_iq4nl, n_blocks, lane, d0, d1, d2, d3);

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
            __syncthreads();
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
    float* d_out = nullptr;
    const uint8_t** d_ptrs = nullptr;
    float* d_weights = nullptr;
    OxideBatchMeta* d_batch_meta = nullptr;

    // Pinned host staging buffers for zero-stall small copies (x, out, ptrs, weights, batch_meta)
    float* h_x = nullptr;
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

static size_t row_bytes_for_ttype(uint32_t ttype, int n_cols) {
    switch (ttype) {
        case TTYPE_Q3_K: return (size_t)(n_cols / QK_K) * BLOCK_Q3_K_BYTES;
        case TTYPE_Q5_K: return (size_t)(n_cols / QK_K) * BLOCK_Q5_K_BYTES;
        case TTYPE_Q6_K: return (size_t)(n_cols / QK_K) * BLOCK_Q6_K_BYTES;
        case TTYPE_IQ3_S: return (size_t)(n_cols / QK_K) * BLOCK_IQ3_S_BYTES;
        case TTYPE_IQ4_XS: return (size_t)(n_cols / QK_K) * BLOCK_IQ4_XS_BYTES;
        case TTYPE_Q8_0: return (size_t)(n_cols / QK8_0) * BLOCK_Q8_0_BYTES;
        default: return (size_t)(n_cols / QK_K) * BLOCK_Q4_K_BYTES;
    }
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
    ok = ok && (cudaMalloc(&ctx->d_out, MAX_BATCH_T * max_hidden * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_ptrs, MAX_EXPERTS_K * sizeof(const uint8_t*)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_weights, MAX_EXPERTS_K * sizeof(float)) == cudaSuccess);
    ok = ok && (cudaMalloc(&ctx->d_batch_meta, sizeof(OxideBatchMeta)) == cudaSuccess);

    ok = ok && (cudaHostAlloc(&ctx->h_x, MAX_BATCH_T * max_hidden * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_out, MAX_BATCH_T * max_hidden * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_ptrs, MAX_EXPERTS_K * sizeof(const uint8_t*), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_weights, MAX_EXPERTS_K * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&ctx->h_batch_meta, sizeof(OxideBatchMeta), cudaHostAllocDefault) == cudaSuccess);

    if (ok) {
        // Batched kernels hold 4 tokens of Q8_1 activations in shared memory; opt in
        // to >48 KiB dynamic shared memory when the model dimensions require it.
        const size_t smem_batched_gu = (size_t)4 * (max_hidden >> 5) * sizeof(BlockQ8_1);
        const size_t smem_batched_dn = (size_t)4 * (max_inter >> 5) * sizeof(BlockQ8_1);
        if (smem_batched_gu > 48 * 1024) {
            cudaFuncSetAttribute(moe_gate_up_silu_batched_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_batched_gu);
        }
        if (smem_batched_dn > 48 * 1024) {
            cudaFuncSetAttribute(moe_down_reduce_batched_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_batched_dn);
        }
    }

    if (!ok) {
        if (ctx->d_slab) cudaFree(ctx->d_slab);
        if (ctx->d_x) cudaFree(ctx->d_x);
        if (ctx->d_act) cudaFree(ctx->d_act);
        if (ctx->d_out) cudaFree(ctx->d_out);
        if (ctx->d_ptrs) cudaFree(ctx->d_ptrs);
        if (ctx->d_weights) cudaFree(ctx->d_weights);
        if (ctx->d_batch_meta) cudaFree(ctx->d_batch_meta);
        if (ctx->h_x) cudaFreeHost(ctx->h_x);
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
    if (ctx->d_out) cudaFree(ctx->d_out);
    if (ctx->d_ptrs) cudaFree(ctx->d_ptrs);
    if (ctx->d_weights) cudaFree(ctx->d_weights);
    if (ctx->d_batch_meta) cudaFree(ctx->d_batch_meta);
    if (ctx->h_x) cudaFreeHost(ctx->h_x);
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

    const size_t gate_row_bytes = row_bytes_for_ttype(gate_ttype, hidden_dim);
    const size_t up_row_bytes = row_bytes_for_ttype(up_ttype, hidden_dim);
    const size_t down_row_bytes = row_bytes_for_ttype(down_ttype, inter_dim);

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
    if (cudaGetLastError() != cudaSuccess) return false;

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

    const size_t gate_row_bytes = row_bytes_for_ttype(gate_ttype, hidden_dim);
    const size_t up_row_bytes = row_bytes_for_ttype(up_ttype, hidden_dim);
    const size_t down_row_bytes = row_bytes_for_ttype(down_ttype, inter_dim);

    dim3 grid1((inter_dim + 7) / 8, num_unique, 1);
    const size_t smem_b1 = (size_t)4 * (size_t)(hidden_dim >> 5) * sizeof(BlockQ8_1);
    moe_gate_up_silu_batched_kernel<<<grid1, 256, smem_b1, ctx->stream>>>(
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
    const size_t smem_b2 = (size_t)4 * (size_t)(inter_dim >> 5) * sizeof(BlockQ8_1);
    moe_down_reduce_batched_kernel<<<grid2, 256, smem_b2, ctx->stream>>>(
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
    if (cudaGetLastError() != cudaSuccess) return false;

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

size_t oxide_cuda_free_vram_bytes() {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return 0;
    }
    return free_bytes;
}

} // extern "C"
